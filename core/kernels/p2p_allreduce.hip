// core/kernels/p2p_allreduce.hip — Graph-safe 2-rank one-shot PCIe P2P-BAR AllReduce (BF16 / FP32).
//
// Protocol, memory model and hard rules: see `p2p_allreduce.hpp`.
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) via `cmake/HipR9700.cmake`.
// Register-only per-thread state (fully unrolled constant indexing) -> PRIV=0, VSP=0, SSP=0.

#include "p2p_allreduce.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace magneto::k_p2p {

namespace {

// ============================================================================
// Device helpers
// ============================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t h) {
    return __uint_as_float((h & 0xFFFFu) << 16);
}

// Round-to-nearest-even FP32 -> BF16 bits; NaN stays a quiet NaN (sign preserved), branchless.
__device__ __forceinline__ uint32_t f32_to_bf16_bits_rne(float f) {
    const uint32_t u    = __float_as_uint(f);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne) & 0xFFFFu;
}

// 8 / 16 / 32 B aligned vector load/store as 32-bit words (constant-indexed, fully unrolled).
template <uint32_t kBytes>
__device__ __forceinline__ void ld_words(const uint8_t* p, uint32_t (&w)[kBytes / 4u]) {
    if constexpr (kBytes == 8u) {
        const uint2 t = *reinterpret_cast<const uint2*>(p);
        w[0] = t.x; w[1] = t.y;
    } else if constexpr (kBytes == 16u) {
        const uint4 t = *reinterpret_cast<const uint4*>(p);
        w[0] = t.x; w[1] = t.y; w[2] = t.z; w[3] = t.w;
    } else {
        static_assert(kBytes == 32u, "ld_words: 8 / 16 / 32 B only");
        const uint4 t0 = reinterpret_cast<const uint4*>(p)[0];
        const uint4 t1 = reinterpret_cast<const uint4*>(p)[1];
        w[0] = t0.x; w[1] = t0.y; w[2] = t0.z; w[3] = t0.w;
        w[4] = t1.x; w[5] = t1.y; w[6] = t1.z; w[7] = t1.w;
    }
}

template <uint32_t kBytes>
__device__ __forceinline__ void st_words(uint8_t* p, const uint32_t (&w)[kBytes / 4u]) {
    if constexpr (kBytes == 8u) {
        *reinterpret_cast<uint2*>(p) = make_uint2(w[0], w[1]);
    } else if constexpr (kBytes == 16u) {
        *reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
        static_assert(kBytes == 32u, "st_words: 8 / 16 / 32 B only");
        reinterpret_cast<uint4*>(p)[0] = make_uint4(w[0], w[1], w[2], w[3]);
        reinterpret_cast<uint4*>(p)[1] = make_uint4(w[4], w[5], w[6], w[7]);
    }
}

template <bool kBf16, uint32_t kVec>
__device__ __forceinline__ void load_f32(const uint8_t* base, uint64_t vec_idx, float (&x)[kVec]) {
    constexpr uint32_t kBytes = kVec * (kBf16 ? 2u : 4u);
    uint32_t w[kBytes / 4u];
    ld_words<kBytes>(base + vec_idx * kBytes, w);
    if constexpr (kBf16) {
#pragma unroll
        for (uint32_t j = 0; j < kVec / 2u; ++j) {
            x[2u * j]      = bf16_bits_to_f32(w[j]);
            x[2u * j + 1u] = bf16_bits_to_f32(w[j] >> 16);
        }
    } else {
#pragma unroll
        for (uint32_t j = 0; j < kVec; ++j) x[j] = __uint_as_float(w[j]);
    }
}

template <bool kBf16, uint32_t kVec>
__device__ __forceinline__ void store_f32(uint8_t* base, uint64_t vec_idx, const float (&x)[kVec]) {
    constexpr uint32_t kBytes = kVec * (kBf16 ? 2u : 4u);
    uint32_t w[kBytes / 4u];
    if constexpr (kBf16) {
#pragma unroll
        for (uint32_t j = 0; j < kVec / 2u; ++j) {
            w[j] = f32_to_bf16_bits_rne(x[2u * j]) | (f32_to_bf16_bits_rne(x[2u * j + 1u]) << 16);
        }
    } else {
#pragma unroll
        for (uint32_t j = 0; j < kVec; ++j) w[j] = __float_as_uint(x[j]);
    }
    st_words<kBytes>(base + vec_idx * kBytes, w);
}

template <bool kBf16>
__device__ __forceinline__ float load_scalar_f32(const uint8_t* base, uint64_t i) {
    if constexpr (kBf16) {
        return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(base)[i]);
    } else {
        return reinterpret_cast<const float*>(base)[i];
    }
}

template <bool kBf16>
__device__ __forceinline__ void store_scalar_f32(uint8_t* base, uint64_t i, float v) {
    if constexpr (kBf16) {
        reinterpret_cast<uint16_t*>(base)[i] = static_cast<uint16_t>(f32_to_bf16_bits_rne(v));
    } else {
        reinterpret_cast<float*>(base)[i] = v;
    }
}

// Per-wave SYSTEM-scope release (this wave's P2P posted writes are complete and visible system-wide),
// then a pure LDS-only workgroup barrier (`s_wait_dscnt 0` + `s_barrier_signal/wait`, no global_inv).
__device__ __forceinline__ void release_system_then_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // "" = system scope: s_wait_storecnt 0 + global_wb SYS
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__HIP_DEVICE_COMPILE__)
    // other amdgcn targets: the same LDS-only fence + `s_barrier` sequence
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    // host pass: never executed
#endif
}

// Largest block any kernel here is launched with (single-block states use kP2PTinyThreads, others kP2PBlockThreads).
constexpr uint32_t kP2PMaxThreads = kP2PTinyThreads;

// SYSTEM-scope acquire fence: paired with a preceding (relaxed) atomic read of the peer's RELEASE flag store
// (fence-atomic synchronization), it makes the peer's payload visible to the calling wave.
__device__ __forceinline__ void p2p_acquire_system() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope
#else
    __threadfence_system();
#endif
}

// Spins on the LOCAL flag until it reaches `epoch`. Every poll is a RELAXED system-scope load (fine-grained VRAM: no
// cache invalidate per poll). `sleep` (MAGNETO_Q4_P2P_SPIN_SLEEP, a uniform kernel argument -> SGPR, scalar branch):
//   0 (default): back-to-back polls (the loop period is the load round trip; minimal wake latency);
//   1          : `s_sleep(1)` (~64 clk) after every failed poll on gfx1200 / gfx1201 (yields issue slots to co-resident
//                waves and lowers the poll rate; at most ~64 clk of added detection latency).
// `spin_limit` counts failed polls exactly as before, independent of `sleep` (with sleep = 0 the same limit is a shorter
// wall-clock bound, still >= spin_limit load round trips). NO acquire here (see p2p_wait_flag). Returns false (and sets
// kP2PErrSpinTimeout) when `spin_limit` polls were exhausted.
__device__ __forceinline__ bool p2p_spin_flag(uint64_t* flag, uint64_t epoch, uint64_t spin_limit, uint32_t sleep,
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
            return false;  // protocol broken: caller skips its output
        }
    }
    return true;
}

// Relaxed spin, then ONE system acquire once flag >= epoch. Returns false on spin timeout (no acquire issued).
__device__ __forceinline__ bool p2p_wait_flag(uint64_t* flag, uint64_t epoch, uint64_t spin_limit, uint32_t sleep,
                                              uint32_t* err) {
    if (!p2p_spin_flag(flag, epoch, spin_limit, sleep, err)) return false;
    p2p_acquire_system();
    return true;
}

// Per-wave acquire after thread 0 (wave 0) of the block observed flag >= epoch and published that through an LDS-only
// barrier (which orders LDS only). Call AFTER that barrier:
//   - wave 0: its lane 0's relaxed read of the peer's RELEASE store already precedes this point in the wave's program
//     order (the loop exit depends on the loaded value, and the barrier follows it), so the wave only issues its
//     SYSTEM acquire fence (wave-wide s_wait + global_inv) -- no second poll;
//   - waves 1..7: their own relaxed read of the (monotonic, already >= epoch) flag returns on the first poll by
//     coherence, and the fence then synchronizes-with the peer's RELEASE store for THAT wave (an LDS-only barrier does
//     not carry global visibility across the CUs of a WGP, so every wave invalidates for its own CU).
// The fences of all waves run concurrently (wave 0's is deliberately after the barrier, not before it). No spin_limit
// exit on purpose: LDS barriers follow, so a wave-divergent return would hang the block (the observe loop cannot spin:
// the flag is monotonic and already >= epoch).
__device__ __forceinline__ void p2p_acquire_observed_flag(uint64_t* flag, uint64_t epoch, uint32_t wave) {
    if (wave != 0u) {
        while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    p2p_acquire_system();
}

// [P18-W4] Two-flag form (1wg shard): thread 0 of wave 0 observed BOTH flags >= epoch before the barrier; waves 1..7 observe both
// themselves (monotone flags: each loop exits on its first poll), then every wave issues its ONE system acquire.
__device__ __forceinline__ void p2p_acquire_observed_flag2(uint64_t* f0, uint64_t* f1, uint64_t epoch, uint32_t wave) {
    if (wave != 0u) {
        while (__hip_atomic_load(f0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
        while (__hip_atomic_load(f1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    p2p_acquire_system();
}

// Pure LDS-only workgroup barrier (`s_wait_dscnt 0` + `s_barrier`, no global_inv).
__device__ __forceinline__ void p2p_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    // host pass: never executed
#endif
}

// wave32 xor butterfly, identical to `kernels::wave32_sum` (core/kernels/common.cuh): xor 1, 2, 4, 8, 16.
__device__ __forceinline__ float p2p_wave32_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

struct BlockSlice {
    uint64_t beg;
    uint64_t end;
};

// Block-contiguous range [beg, end) over `n_elems`; identical on both ranks so flag[parity][b]
// guarantees peer's slice `b` has landed and enables block-level overlap of Step 1 and Step 5.
__device__ __forceinline__ BlockSlice block_contiguous_slice(uint64_t n_elems, uint32_t b, uint32_t n_blocks) {
    const uint64_t chunk = (n_elems + n_blocks - 1u) / n_blocks;
    const uint64_t off   = static_cast<uint64_t>(b) * chunk;
    const uint64_t beg   = (off < n_elems) ? off : n_elems;
    const uint64_t rem   = n_elems - beg;
    const uint64_t end   = beg + ((chunk < rem) ? chunk : rem);
    return {beg, end};
}

__device__ __forceinline__ uint2 hc_update_bf16x4(uint2 hu, float w, float y0, float y1, float y2, float y3) {
    const uint32_t p0 = f32_to_bf16_bits_rne(bf16_bits_to_f32(hu.x) + w * y0) |
                        (f32_to_bf16_bits_rne(bf16_bits_to_f32(hu.x >> 16) + w * y1) << 16);
    const uint32_t p1 = f32_to_bf16_bits_rne(bf16_bits_to_f32(hu.y) + w * y2) |
                        (f32_to_bf16_bits_rne(bf16_bits_to_f32(hu.y >> 16) + w * y3) << 16);
    return make_uint2(p0, p1);
}

__device__ __forceinline__ uint4 hc_update_bf16x8(uint4 hu, float w, float y0, float y1, float y2, float y3, float y4,
                                                  float y5, float y6, float y7) {
    const uint2 lo = hc_update_bf16x4(make_uint2(hu.x, hu.y), w, y0, y1, y2, y3);
    const uint2 hi = hc_update_bf16x4(make_uint2(hu.z, hu.w), w, y4, y5, y6, y7);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16(uint4 u0, uint4 u1) {
    return make_uint4(
        f32_to_bf16_bits_rne(__uint_as_float(u0.x)) | (f32_to_bf16_bits_rne(__uint_as_float(u0.y)) << 16),
        f32_to_bf16_bits_rne(__uint_as_float(u0.z)) | (f32_to_bf16_bits_rne(__uint_as_float(u0.w)) << 16),
        f32_to_bf16_bits_rne(__uint_as_float(u1.x)) | (f32_to_bf16_bits_rne(__uint_as_float(u1.y)) << 16),
        f32_to_bf16_bits_rne(__uint_as_float(u1.z)) | (f32_to_bf16_bits_rne(__uint_as_float(u1.w)) << 16));
}

struct P2PKernelParams {
    const uint8_t* in;           // local partial
    uint8_t*       out;
    const uint8_t* res;          // nullable (only read when kRes)
    uint8_t*       peer_recv;    // peer.recv base (P2P)
    const uint8_t* local_recv;   // own recv base (written by peer)
    uint64_t*      peer_flags;   // peer.flags base (P2P)
    uint64_t*      local_flags;  // own flags base (written by peer)
    uint64_t*      seq;          // own seq[kP2PMaxBlocks]
    uint32_t*      err;          // own error word
    uint64_t       slot_bytes;
    uint64_t       n_elems;
    uint64_t       spin_limit;   // 0 = unbounded
    uint32_t       spin_sleep;   // MAGNETO_Q4_P2P_SPIN_SLEEP: 0 = back-to-back polls, 1 = s_sleep(1) per failed poll
    uint32_t       rank;
};

// Grid: (state.num_blocks) fixed, Block: (kP2PBlockThreads).
template <bool kInBf16, bool kOutBf16, bool kRes>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_2rank(P2PKernelParams p) {
    constexpr uint32_t kInBytes = kInBf16 ? 2u : 4u;
    constexpr uint32_t kVec     = static_cast<uint32_t>(kP2PVecBytes) / kInBytes;  // 8 (BF16) | 4 (F32)

    const uint32_t   b        = blockIdx.x;
    const uint64_t   epoch    = p.seq[b] + 1u;                 // uniform across the block
    const uint64_t   parity   = epoch & 1u;
    const uint64_t   n_vec    = p.n_elems / kVec;
    const uint64_t   tail_beg = n_vec * kVec;
    const uint32_t   n_tail   = static_cast<uint32_t>(p.n_elems - tail_beg);  // < kVec, owned by block 0
    const BlockSlice slice    = block_contiguous_slice(n_vec, b, gridDim.x);

    // ---- 1. push local partial -> peer.recv[parity] (16 B coalesced posted writes) ----------------
    {
        const uint4* src = reinterpret_cast<const uint4*>(p.in);
        uint4*       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
        for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
            dst[v] = src[v];
        }
        if (b == 0u && threadIdx.x < n_tail) {
            const uint64_t i = tail_beg + threadIdx.x;
            if constexpr (kInBf16) {
                reinterpret_cast<uint16_t*>(p.peer_recv + parity * p.slot_bytes)[i] =
                    reinterpret_cast<const uint16_t*>(p.in)[i];
            } else {
                reinterpret_cast<float*>(p.peer_recv + parity * p.slot_bytes)[i] =
                    reinterpret_cast<const float*>(p.in)[i];
            }
        }
    }

    // ---- 2. release (per wave, system scope) + LDS-only barrier ------------------------------------
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance local epoch ------------------------------------------------------
    if (threadIdx.x == 0u) {
        uint64_t* flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;  // every wave already read seq[b] before the barrier
    }

    // ---- 4. wait (every wave acquires for itself; local VRAM spin) ---------------------------------
    {
        uint64_t* flag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        if (!p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;  // skip the output (no barriers below)
    }

    // ---- 5. fixed-order FP32 reduction: out = (x_rank0 + x_rank1) [+ residual] ---------------------
    const bool     r0   = (p.rank == 0u);
    const uint8_t* recv = p.local_recv + parity * p.slot_bytes;
    for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
        float xl[kVec];
        float xp[kVec];
        load_f32<kInBf16, kVec>(p.in, v, xl);
        load_f32<kInBf16, kVec>(recv, v, xp);
        float s[kVec];
#pragma unroll
        for (uint32_t j = 0; j < kVec; ++j) {
            const float x0 = r0 ? xl[j] : xp[j];
            const float x1 = r0 ? xp[j] : xl[j];
            s[j] = x0 + x1;
        }
        if constexpr (kRes) {
            float r[kVec];
            load_f32<kOutBf16, kVec>(p.res, v, r);
#pragma unroll
            for (uint32_t j = 0; j < kVec; ++j) s[j] = s[j] + r[j];
        }
        store_f32<kOutBf16, kVec>(p.out, v, s);
    }
    if (b == 0u && threadIdx.x < n_tail) {
        const uint64_t i  = tail_beg + threadIdx.x;
        const float    xl = load_scalar_f32<kInBf16>(p.in, i);
        const float    xp = load_scalar_f32<kInBf16>(recv, i);
        float          s  = (r0 ? xl : xp) + (r0 ? xp : xl);
        if constexpr (kRes) s = s + load_scalar_f32<kOutBf16>(p.res, i);
        store_scalar_f32<kOutBf16>(p.out, i, s);
    }
}

// Block size is a function of the state's grid only (single-block states run one 512-thread block).
constexpr uint32_t block_threads_for(uint32_t num_blocks) noexcept {
    return num_blocks == 1u ? kP2PTinyThreads : kP2PBlockThreads;
}

template <bool kInBf16, bool kOutBf16, bool kRes>
void launch_variant(hipStream_t stream, uint32_t num_blocks, const P2PKernelParams& prm) {
    hipLaunchKernelGGL((k_p2p_allreduce_2rank<kInBf16, kOutBf16, kRes>),
                       dim3(num_blocks), dim3(block_threads_for(num_blocks)), 0, stream, prm);
}

template <bool kInBf16, bool kOutBf16>
void launch_res(hipStream_t stream, uint32_t num_blocks, const P2PKernelParams& prm, bool res) {
    if (res) {
        launch_variant<kInBf16, kOutBf16, true>(stream, num_blocks, prm);
    } else {
        launch_variant<kInBf16, kOutBf16, false>(stream, num_blocks, prm);
    }
}

void launch_dispatch(hipStream_t stream, uint32_t num_blocks, const P2PKernelParams& prm,
                     P2PDType in, P2PDType out, bool res) {
    const bool ib = (in == P2PDType::BF16);
    const bool ob = (out == P2PDType::BF16);
    if (ib && ob)       launch_res<true, true>(stream, num_blocks, prm, res);
    else if (ib)        launch_res<true, false>(stream, num_blocks, prm, res);
    else if (ob)        launch_res<false, true>(stream, num_blocks, prm, res);
    else                launch_res<false, false>(stream, num_blocks, prm, res);
}

// ============================================================================
// Host helpers
// ============================================================================

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const std::string& what) {
    return Status::Err(ErrorCode::InvalidArgument, "p2p_allreduce: " + what);
}

// Switches the calling thread's current device for the duration of a launch (restores on exit).
class ScopedDevice {
public:
    explicit ScopedDevice(int32_t target) noexcept {
        if (target < 0) return;
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess && cur != target && hipSetDevice(target) == hipSuccess) {
            prev_     = cur;
            switched_ = true;
        }
    }
    ~ScopedDevice() noexcept {
        if (switched_) (void)hipSetDevice(prev_);
    }
    ScopedDevice(const ScopedDevice&)            = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

private:
    int  prev_     = -1;
    bool switched_ = false;
};

// [P16-W7] The state's PRIVATE mode-4 copy stream: a non-blocking stream of one device, so the SDMA chunk copies + post kernels
// of a prefill call share no queue with the KV-cache snapshot drains, DFlash or the loaders (all users of the device's shared
// `transfer_stream()`), and never block them. Only the operations the mode-4 pipeline needs are implemented (peer / d2d copy,
// memset, event record / wait, synchronize); host transfers and graph capture report Unsupported. The destructor drains the
// stream and destroys it on its own device.
class P2POwnedStream final : public HipStream {
public:
    static std::unique_ptr<HipStream> create(int32_t dev) {
        if (dev < 0) return nullptr;
        ScopedDevice guard(dev);
        hipStream_t  h = nullptr;
        if (hipStreamCreateWithFlags(&h, hipStreamNonBlocking) != hipSuccess || h == nullptr) {
            (void)hipGetLastError();
            return nullptr;
        }
        return std::unique_ptr<HipStream>(new P2POwnedStream(dev, h));
    }
    ~P2POwnedStream() override {
        ScopedDevice guard(device_id_);
        (void)hipStreamSynchronize(h_);
        (void)hipStreamDestroy(h_);
    }
    P2POwnedStream(const P2POwnedStream&)            = delete;
    P2POwnedStream& operator=(const P2POwnedStream&) = delete;

    void*   native_handle() const noexcept override { return h_; }
    int32_t device_id() const noexcept override { return device_id_; }

    Status upload_sync(const void*, const DeviceView&, uint64_t) override { return unsupported("upload_sync"); }
    Status upload_async(const PinnedView&, const DeviceView&, uint64_t) override { return unsupported("upload_async"); }
    Status download_sync(const DeviceView&, void*, uint64_t) override { return unsupported("download_sync"); }
    Status download_async(const DeviceView&, const PinnedView&, uint64_t) override { return unsupported("download_async"); }

    Status copy_d2d_async(const DeviceView& src, const DeviceView& dst, uint64_t bytes) override {
        if (bytes == 0u) return Status::Ok();
        if (src.dev_ptr == nullptr || dst.dev_ptr == nullptr || bytes > src.size || bytes > dst.size) {
            return bad("copy stream: copy_d2d_async: bad view");
        }
        return hip_err(hipMemcpyAsync(dst.dev_ptr, src.dev_ptr, static_cast<size_t>(bytes), hipMemcpyDeviceToDevice, h_),
                       "copy stream: hipMemcpyAsync");
    }
    Status copy_peer_async(const DeviceView& src, int32_t src_device_id, const DeviceView& dst, int32_t dst_device_id,
                           uint64_t bytes) override {
        if (bytes == 0u) return Status::Ok();
        if (src.dev_ptr == nullptr || dst.dev_ptr == nullptr || bytes > src.size || bytes > dst.size) {
            return bad("copy stream: copy_peer_async: bad view");
        }
        return hip_err(hipMemcpyPeerAsync(dst.dev_ptr, dst_device_id, src.dev_ptr, src_device_id, static_cast<size_t>(bytes), h_),
                       "copy stream: hipMemcpyPeerAsync");
    }
    Status memset_async(const DeviceView& dst, uint8_t value, uint64_t bytes) override {
        if (bytes == 0u) return Status::Ok();
        if (dst.dev_ptr == nullptr || bytes > dst.size) return bad("copy stream: memset_async: bad view");
        return hip_err(hipMemsetAsync(dst.dev_ptr, static_cast<int>(value), static_cast<size_t>(bytes), h_),
                       "copy stream: hipMemsetAsync");
    }

    Status record_event(const HipEvent& ev) override {
        auto* raw = static_cast<hipEvent_t>(ev.native_handle());
        if (raw == nullptr) return bad("copy stream: record_event: null event");
        ScopedDevice guard(device_id_);
        return hip_err(hipEventRecord(raw, h_), "copy stream: hipEventRecord");
    }
    Status wait_event(const HipEvent& ev) override {
        auto* raw = static_cast<hipEvent_t>(ev.native_handle());
        if (raw == nullptr) return bad("copy stream: wait_event: null event");
        ScopedDevice guard(device_id_);
        return hip_err(hipStreamWaitEvent(h_, raw, 0), "copy stream: hipStreamWaitEvent");
    }
    Status synchronize() override {
        ScopedDevice guard(device_id_);
        return hip_err(hipStreamSynchronize(h_), "copy stream: hipStreamSynchronize");
    }

    Status begin_capture() override { return unsupported("begin_capture"); }
    Status end_capture(std::unique_ptr<HipGraphExec>*) override { return unsupported("end_capture"); }
    bool   is_capturing() const noexcept override { return false; }
    Status launch_graph(const HipGraphExec&) override { return unsupported("launch_graph"); }

private:
    P2POwnedStream(int32_t dev, hipStream_t h) noexcept : device_id_(dev), h_(h) {}
    static Status unsupported(const char* op) {
        return Status::Err(ErrorCode::Unsupported, std::string("p2p_allreduce copy stream: ") + op + " is not supported");
    }

    int32_t     device_id_;
    hipStream_t h_;
};

bool aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (kP2PVecBytes - 1u)) == 0u;
}

bool overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return an != 0u && bn != 0u && a0 < b0 + bn && b0 < a0 + an;
}

// MAGNETO_Q4_P2P_1WG test override: -1 = env / default (2), 0 = off, 1 = 1 WG / token, 2 = 2 WGs / token (T <= 16),
// 4 = 4 WGs / token (T <= 8).
std::atomic<int> g_p2p_1wg_override{-1};
// [P23] MAGNETO_Q4_DEC_MHC_P2P_P23 test override (-1 = env / default on, 0 = off, 1 = on) + warm-up launch counter.
std::atomic<int>      g_p2p_dec_mhc_p2p_p23_override{-1};
std::atomic<uint64_t> g_p2p_dec_mhc_p2p_p23_warm_launches{0u};
// MAGNETO_Q4_P2P_PIPE_CHUNKS test override: -1 = env / default (2), 2 | 4 = that chunk count.
std::atomic<int> g_p2p_pipe_chunks_override{-1};
// MAGNETO_Q4_P2P_SPIN_SLEEP test override: -1 = env / default (0), 0 = no sleep, 1 = s_sleep(1) per failed poll.
std::atomic<int> g_p2p_spin_sleep_override{-1};
// MAGNETO_Q4_P2P_PREFILL_MODE test override: -1 = env / default (3), 0 / 1 / 2 / 3 / 4 / 5 = that mode.
std::atomic<int> g_p2p_prefill_mode_override{-1};
// [P16-W8] MAGNETO_Q4_P2P_BULK_OPT test override: -1 = env / default (off since [P16-W9]), 0 = legacy mode-3 sequence, 1 = fused turbo path.
std::atomic<int> g_p2p_bulk_opt_override{-1};
// [P17-W2] MAGNETO_Q4_P2P_SDMA_BULK_P17 test override: -1 = env / default (on), 0 = off, 1 = on.
std::atomic<int> g_p2p_sdma_bulk_p17_override{-1};
// MAGNETO_Q4_P2P_1WG_PREFETCH test override: -1 = env / default (off), 0 = off, 1 = on.
std::atomic<int> g_p2p_1wg_prefetch_override{-1};
// [P16-W15] MAGNETO_Q4_P2P_DEFER_PREFILL_W15 test override: -1 = env / default (on), 0 = off, 1 = on.
std::atomic<int> g_p2p_defer_prefill_w15_override{-1};
std::atomic<int> g_p2p_pf_sdma_wht6_override{-1};  // [P17-W1] MAGNETO_Q4_PF_SDMA_WHT6_P17 test override
std::atomic<int> g_p2p_1wg_shard_override{-1};     // [P18-W4] MAGNETO_Q4_P2P_1WG_SHARD_P18 test override (-1 env / default on)
std::atomic<int> g_p2p_vec8_chunk_override{-1};    // [P18-W4] MAGNETO_Q4_P2P_VEC8_CHUNK_P18 test override (-1 env / default on)
std::atomic<int> g_p2p_bulk_attn_p19_override{-1};  // [P19-W2] MAGNETO_Q4_P2P_BULK_ATTN_P19 test override (-1 env / default on)
std::atomic<int> g_p2p_1wg_wide_p20_override{-1};   // [P20-W4] MAGNETO_Q4_P2P_1WG_WIDE_P20 test override (-1 env / default on)
std::atomic<int> g_p2p_8k_bulk_p20_override{-1};    // [P20-W4] MAGNETO_Q4_P2P_8K_BULK_P20 test override (-1 env / default on)
std::atomic<int>      g_p2p_hc_norm_p25_override{-1};   // [P25] MAGNETO_P2P_HC_NORM_P25 test override (-1 env / default on)
std::atomic<uint64_t> g_p2p_hc_norm_p25_launches{0u};   // [P25] k_p2p_allreduce_hc_write_norm_1wg_p25 enqueues
std::atomic<int>      g_p2p_1wg_opt_p29_override{-1};   // [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 test override (-1 env / default on)
std::atomic<uint64_t> g_p2p_1wg_opt_p29_launches{0u};   // [P29] k_p2p_allreduce_hc_write_norm_1wg_shard_p29 enqueues
std::atomic<int>      g_p2p_1wg_g1_p29w2_override{-1};  // [P29-W2] MAGNETO_Q4_P2P_1WG_G1_P29W2 test override (-1 env / default on)
std::atomic<uint64_t> g_p2p_1wg_g1_p29w2_launches{0u};  // [P29-W2] k_p2p_allreduce_hc_write_norm_1wg_opt_p29w2 enqueues
std::atomic<int>      g_p2p_vec8_fast_p32_override{-1};   // [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32 test override (-1 env / default on)
std::atomic<uint64_t> g_p2p_vec8_fast_p32_launches{0u};   // [P32] k_p2p_allreduce_hc_write_1wg_p32 enqueues
std::atomic<uint64_t> g_p2p_vec8_fast_p32_reroutes{0u};   // [P32] vec8 calls rerouted to BulkF32 / Vec8Chunked
std::atomic<int>      g_p2p_1wg_opt_p32_override{-1};     // [P32] MAGNETO_Q4_P2P_1WG_OPT_P32 test override (-1 env / opt-in default off)
std::atomic<uint64_t> g_p2p_1wg_opt_p32_launches{0u};     // [P32] k_p2p_allreduce_hc_write_norm_1wg<..., kP32> enqueues
// [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_P31 (-1 env / default 1, 0 off, 1 exact wire, 2 compact INT8 wire) + enqueue counters.
std::atomic<int>      g_p2p_pf_bulk_all_p31_override{-1};
std::atomic<uint64_t> g_p2p_pf_bulk_all_p31_launches{0u};
std::atomic<uint64_t> g_p2p_pf_bulk_all_p31_f32_launches{0u};
std::atomic<uint64_t> g_p2p_pf_bulk_all_p31_bf16_launches{0u};
std::atomic<uint64_t> g_p2p_pf_bulk_all_p31_i8_launches{0u};
// [P31] MAGNETO_Q4_DEC_P2P_MWG_P31 (-1 env / default on, 0 off, 1 forced) + min-T override (<= 0 env / default) + enqueue counter.
std::atomic<int>      g_p2p_dec_mwg_p31_override{-1};
std::atomic<int>      g_p2p_dec_mwg_p31_min_t_override{-1};
std::atomic<uint64_t> g_p2p_dec_mwg_p31_launches{0u};

// [P31W1 pruned] opt-in default 0 (Slot 1 A/B neutral on PF): "1" -> 1, "2" -> 2, else 0. Read once.
int p2p_pf_bulk_all_p31_env() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_P2P_BULK_ALL_P31");
        if (e == nullptr || *e == '\0') return 0;
        const std::string_view v(e);
        if (v == "0") return 0;
        if (v == "2") return 2;
        return 1;
    }();
    return mode;
}

// [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_MIN_T_P31 (default kP2PPrefillMinTokens; clamped to >= kP2PChunks). Read once.
uint32_t p2p_pf_bulk_all_p31_min_t_env() noexcept {
    static const uint32_t t = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_Q4_PF_P2P_BULK_ALL_MIN_T_P31");
        if (e == nullptr || *e == '\0') return kP2PPrefillMinTokens;
        char*                    end = nullptr;
        const unsigned long long v   = std::strtoull(e, &end, 10);
        if (end == e) return kP2PPrefillMinTokens;
        return v < kP2PChunks ? kP2PChunks : (v > 65536ULL ? 65536u : static_cast<uint32_t>(v));
    }();
    return t;
}

// [P31] MAGNETO_Q4_DEC_P2P_MWG_P31 env value (default ON; exactly "0" disables). Read once.
// [P31W1 pruned] opt-in default 0 (Slot 1 A/B: mwg 62% slower than 1wg, -12.8 b4 / -15.9 df lru).
bool p2p_dec_mwg_p31_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_DEC_P2P_MWG_P31");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return on;
}

// [P31] MAGNETO_Q4_DEC_P2P_MWG_MIN_T_P31 env value (default kP2PMwgDefaultMinTokens, clamped 1..kP2PMwgMaxTokens). Read once.
uint32_t p2p_dec_mwg_p31_min_t_env() noexcept {
    static const uint32_t t = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_Q4_DEC_P2P_MWG_MIN_T_P31");
        if (e == nullptr || *e == '\0') return kP2PMwgDefaultMinTokens;
        char*                    end = nullptr;
        const unsigned long long v   = std::strtoull(e, &end, 10);
        if (end == e) return kP2PMwgDefaultMinTokens;
        return v < 1ULL ? 1u : (v > kP2PMwgMaxTokens ? kP2PMwgMaxTokens : static_cast<uint32_t>(v));
    }();
    return t;
}

bool p2p_hc_norm_p25_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_P2P_HC_NORM_P25");
        return e != nullptr && !std::string_view(e).empty() && std::string_view(e) != "0";
    }();
    return on;
}

// [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 env value (default ON: unset / empty / anything but exactly "0"). Read once and cached.
bool p2p_1wg_opt_p29_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG_OPT_P29");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

// [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32 (default ON: anything but exactly "0") / MAGNETO_Q4_P2P_1WG_OPT_P32 (opt-in default OFF after P32 Slot 1: only "1").
bool p2p_vec8_fast_p32_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_VEC8_FAST_P32");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

bool p2p_1wg_opt_p32_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG_OPT_P32");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}

// [P29-W2] MAGNETO_Q4_P2P_1WG_G1_P29W2 env value (opt-in default OFF after P29-W2 A/B: exactly "1" enables). Read once and cached.
bool p2p_1wg_g1_p29w2_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG_G1_P29W2");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on;
}

// Chunk-flag bank (mode 1) and bulk flag bank / ctrl line (mode 2) live in the tail of flags / ctrl: every state made by
// p2p_allreduce_create carries them; checked anyway (identical on both ranks: equal creation code).
bool has_chunk_channel(const P2PAllReduceState& s) noexcept {
    return s.flags.size() >= kP2PFlagsBytes && s.peer_flags.size >= kP2PFlagsBytes && s.ctrl.size() >= kP2PCtrlBytes;
}

// Mode-2 buffers on BOTH ranks (connect sets `bulk_connected` only when both allocated them) + the flag / ctrl tails.
bool has_bulk_channel(const P2PAllReduceState& s) noexcept {
    const uint64_t need = 3u * s.slot_bytes + kP2P1wgRecvBytes;
    return s.bulk_connected && s.bulk_capable() && s.peer_recv.size >= need && has_chunk_channel(s);
}

// Under HipGraph capture (or when the query fails: assume the worst) the legacy kernel is always used.
bool stream_capturing(HipStream& stream) noexcept {
    if (stream.is_capturing()) return true;
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(static_cast<hipStream_t>(stream.native_handle()), &cs) != hipSuccess) {
        (void)hipGetLastError();
        return true;
    }
    return cs != hipStreamCaptureStatusNone;
}

// Both ranks of a state were made by p2p_allreduce_create, so both carry the appended 1wg channel; checked anyway so a
// hand-built state can never index past its buffers (the decision is identical on both ranks: equal slot_bytes).
bool has_1wg_channel(const P2PAllReduceState& s) noexcept {
    const uint64_t need = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    return s.recv.size() >= need && s.peer_recv.size >= need && s.flags.size() >= kP2PFlagsBytes &&
           s.peer_flags.size >= kP2PFlagsBytes && s.ctrl.size() >= kP2PCtrlBytes;
}

// [P31] the mwg sub-channel on BOTH ranks (`mwg_connected` is set by connect only when both allocated it: symmetric decision).
bool has_mwg_channel(const P2PAllReduceState& s) noexcept {
    return s.mwg_connected && s.mwg.valid() && s.mwg.size() >= kP2PMwgBytes && s.peer_mwg.valid() &&
           s.peer_mwg.size >= kP2PMwgBytes;
}

// [SubFrame] disjoint single-flag bulk P2P receive ring on BOTH ranks (symmetric decision).
bool has_sf_channel(const P2PAllReduceState& s) noexcept {
    const uint64_t need = 2ULL * s.slot_bytes;
    return s.sf_connected && has_chunk_channel(s) && s.sf_recv.valid() && s.sf_recv.size() >= need &&
           s.peer_sf_recv.valid() && s.peer_sf_recv.size >= need;
}

bool p2p_sf_channel_requested() noexcept {
    if (p2p_single_flag_enabled()) return true;
    static const bool sp2_env = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_SP2");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return sp2_env;
}

Status zero_sync_state(HipStream& stream, P2PAllReduceState& s) {
    if (Status st = stream.memset_async(s.flags.view(), 0u, s.flags.size()); !st.ok()) return st;
    if (Status st = stream.memset_async(s.ctrl.view(), 0u, s.ctrl.size()); !st.ok()) return st;
    // [P31] mwg sub-channel: flag + seq words (the data slots need no reset: every read is behind a flag of the same epoch).
    if (s.mwg.valid() && s.mwg.size() >= kP2PMwgDataOffset) {
        if (Status st = stream.memset_async(s.mwg.view(0, kP2PMwgDataOffset), 0u, kP2PMwgDataOffset); !st.ok()) return st;
    }
    return Status::Ok();
}

struct P2PHcWriteParams {
    const float*   in;
    uint16_t*      h;
    const float*   inj;
    uint8_t*       peer_recv;
    const uint8_t* local_recv;
    uint64_t*      peer_flags;
    uint64_t*      local_flags;
    uint64_t*      seq;
    uint32_t*      err;
    uint64_t       slot_bytes;
    uint64_t       n_vec;  // (num_tokens * hidden) / 4
    uint64_t       spin_limit;
    uint32_t       spin_sleep;  // MAGNETO_Q4_P2P_SPIN_SLEEP (0 | 1)
    uint32_t       rank;
    uint32_t       hidden;
    uint32_t       hc;
};

template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write(P2PHcWriteParams p) {
    const uint32_t   b      = blockIdx.x;
    const uint64_t   epoch  = p.seq[b] + 1u;
    const uint64_t   parity = epoch & 1u;
    const BlockSlice slice  = block_contiguous_slice(p.n_vec, b, gridDim.x);

    // ---- 1. push local F32 partial -> peer.recv[parity] ----
    {
        const uint4* src = reinterpret_cast<const uint4*>(p.in);
        uint4*       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
        for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
            dst[v] = src[v];
        }
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance local epoch ----
    if (threadIdx.x == 0u) {
        uint64_t* flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    // ---- 4. wait on local flags ----
    {
        uint64_t* flag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        if (!p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;
    }

    // ---- 5. fixed-order FP32 reduction + optional 1x BF16 cast + h = bf16(h + inj * y) ----
    const bool     r0    = (p.rank == 0u);
    const uint4*   inl   = reinterpret_cast<const uint4*>(p.in);
    const uint4*   recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes);
    const uint32_t H     = kHidden2048 ? 2048u : p.hidden;
    const uint32_t HC    = kHc4 ? 4u : p.hc;

    for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
        const uint4 ul = inl[v];
        const uint4 up = recvl[v];
        const float l0 = __uint_as_float(ul.x), l1 = __uint_as_float(ul.y), l2 = __uint_as_float(ul.z), l3 = __uint_as_float(ul.w);
        const float q0 = __uint_as_float(up.x), q1 = __uint_as_float(up.y), q2 = __uint_as_float(up.z), q3 = __uint_as_float(up.w);
        float y0 = (r0 ? l0 : q0) + (r0 ? q0 : l0);
        float y1 = (r0 ? l1 : q1) + (r0 ? q1 : l1);
        float y2 = (r0 ? l2 : q2) + (r0 ? q2 : l2);
        float y3 = (r0 ? l3 : q3) + (r0 ? q3 : l3);
        if constexpr (kRoundBf16) {
            y0 = bf16_bits_to_f32(f32_to_bf16_bits_rne(y0));
            y1 = bf16_bits_to_f32(f32_to_bf16_bits_rne(y1));
            y2 = bf16_bits_to_f32(f32_to_bf16_bits_rne(y2));
            y3 = bf16_bits_to_f32(f32_to_bf16_bits_rne(y3));
        }

        const uint64_t t = kHidden2048 ? (v >> 9) : ((v * 4u) / H);
        const uint64_t d = kHidden2048 ? ((v & 511u) << 2) : ((v * 4u) - t * H);

        if constexpr (kHc4) {
            const float4    inj4 = *reinterpret_cast<const float4*>(p.inj + t * 4u);
            const uint64_t  base = t * 4u * H + d;
            uint16_t* const hp0  = p.h + base;
            uint16_t* const hp1  = p.h + base + uint64_t(1u) * H;
            uint16_t* const hp2  = p.h + base + uint64_t(2u) * H;
            uint16_t* const hp3  = p.h + base + uint64_t(3u) * H;
            const uint2     hu0  = *reinterpret_cast<const uint2*>(hp0);
            const uint2     hu1  = *reinterpret_cast<const uint2*>(hp1);
            const uint2     hu2  = *reinterpret_cast<const uint2*>(hp2);
            const uint2     hu3  = *reinterpret_cast<const uint2*>(hp3);
            const uint2     o0   = hc_update_bf16x4(hu0, inj4.x, y0, y1, y2, y3);
            const uint2     o1   = hc_update_bf16x4(hu1, inj4.y, y0, y1, y2, y3);
            const uint2     o2   = hc_update_bf16x4(hu2, inj4.z, y0, y1, y2, y3);
            const uint2     o3   = hc_update_bf16x4(hu3, inj4.w, y0, y1, y2, y3);
            *reinterpret_cast<uint2*>(hp0) = o0;
            *reinterpret_cast<uint2*>(hp1) = o1;
            *reinterpret_cast<uint2*>(hp2) = o2;
            *reinterpret_cast<uint2*>(hp3) = o3;
        } else {
            const uint64_t base = t * HC * H + d;
            for (uint32_t st = 0u; st < HC; ++st) {
                uint16_t*   hp = p.h + base + uint64_t(st) * H;
                const uint2 hu = *reinterpret_cast<const uint2*>(hp);
                *reinterpret_cast<uint2*>(hp) = hc_update_bf16x4(hu, p.inj[t * HC + st], y0, y1, y2, y3);
            }
        }
    }
}

template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write_vec8(P2PHcWriteParams p) {
    const uint32_t   b      = blockIdx.x;
    const uint64_t   epoch  = p.seq[b] + 1u;
    const uint64_t   parity = epoch & 1u;
    const uint64_t   n_vec2 = p.n_vec >> 1;
    const BlockSlice slice  = block_contiguous_slice(n_vec2, b, gridDim.x);

    // ---- 1. push local F32 partial -> peer.recv[parity] (matching [2*beg, 2*end) so flag[b] covers Step 5) ----
    {
        const uint4*   src   = reinterpret_cast<const uint4*>(p.in);
        uint4*         dst   = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
        const uint64_t u_beg = slice.beg * 2u;
        const uint64_t u_end = slice.end * 2u;
        for (uint64_t u = u_beg + threadIdx.x; u < u_end; u += blockDim.x) {
            dst[u] = src[u];
        }
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance local epoch ----
    if (threadIdx.x == 0u) {
        uint64_t* flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    // ---- 4. wait on local flags ----
    {
        uint64_t* flag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        if (!p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;
    }

    // ---- 5. fixed-order FP32 reduction + 16 B uint4 RMW into h (0-bit-diff vs k_p2p_allreduce_hc_write) ----
    const bool     r0    = (p.rank == 0u);
    const uint4*   inl   = reinterpret_cast<const uint4*>(p.in);
    const uint4*   recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes);
    const uint32_t H     = kHidden2048 ? 2048u : p.hidden;
    const uint32_t HC    = kHc4 ? 4u : p.hc;

    for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
        const uint4 ul0 = inl[2u * v];
        const uint4 ul1 = inl[2u * v + 1u];
        const uint4 up0 = recvl[2u * v];
        const uint4 up1 = recvl[2u * v + 1u];

        auto red4 = [&](uint4 u, uint4 q, float (&y)[4]) {
            const float l0 = __uint_as_float(u.x), l1 = __uint_as_float(u.y), l2 = __uint_as_float(u.z), l3 = __uint_as_float(u.w);
            const float q0 = __uint_as_float(q.x), q1 = __uint_as_float(q.y), q2 = __uint_as_float(q.z), q3 = __uint_as_float(q.w);
            y[0] = (r0 ? l0 : q0) + (r0 ? q0 : l0);
            y[1] = (r0 ? l1 : q1) + (r0 ? q1 : l1);
            y[2] = (r0 ? l2 : q2) + (r0 ? q2 : l2);
            y[3] = (r0 ? l3 : q3) + (r0 ? q3 : l3);
            if constexpr (kRoundBf16) {
                y[0] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[0]));
                y[1] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[1]));
                y[2] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[2]));
                y[3] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[3]));
            }
        };
        float y0[4], y1[4];
        red4(ul0, up0, y0);
        red4(ul1, up1, y1);

        const uint64_t t = kHidden2048 ? (v >> 8) : ((v * 8u) / H);
        const uint64_t d = kHidden2048 ? ((v & 255u) << 3) : ((v * 8u) - t * H);

        if constexpr (kHc4) {
            const float4    inj4 = *reinterpret_cast<const float4*>(p.inj + t * 4u);
            const uint64_t  base = t * 4u * H + d;
            uint16_t* const hp0  = p.h + base;
            uint16_t* const hp1  = p.h + base + uint64_t(1u) * H;
            uint16_t* const hp2  = p.h + base + uint64_t(2u) * H;
            uint16_t* const hp3  = p.h + base + uint64_t(3u) * H;
            const uint4     hu0  = *reinterpret_cast<const uint4*>(hp0);
            const uint4     hu1  = *reinterpret_cast<const uint4*>(hp1);
            const uint4     hu2  = *reinterpret_cast<const uint4*>(hp2);
            const uint4     hu3  = *reinterpret_cast<const uint4*>(hp3);
            const uint4     o0   = hc_update_bf16x8(hu0, inj4.x, y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]);
            const uint4     o1   = hc_update_bf16x8(hu1, inj4.y, y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]);
            const uint4     o2   = hc_update_bf16x8(hu2, inj4.z, y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]);
            const uint4     o3   = hc_update_bf16x8(hu3, inj4.w, y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]);
            *reinterpret_cast<uint4*>(hp0) = o0;
            *reinterpret_cast<uint4*>(hp1) = o1;
            *reinterpret_cast<uint4*>(hp2) = o2;
            *reinterpret_cast<uint4*>(hp3) = o3;
        } else {
            const uint64_t base = t * HC * H + d;
            for (uint32_t st = 0u; st < HC; ++st) {
                uint16_t*   hp = p.h + base + uint64_t(st) * H;
                const uint4 hu = *reinterpret_cast<const uint4*>(hp);
                *reinterpret_cast<uint4*>(hp) =
                    hc_update_bf16x8(hu, p.inj[t * HC + st], y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]);
            }
        }
    }
}

template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write_wbf16(P2PHcWriteParams p) {
    const uint32_t   b      = blockIdx.x;
    const uint64_t   epoch  = p.seq[b] + 1u;
    const uint64_t   parity = epoch & 1u;
    const uint64_t   n_vec2 = p.n_vec >> 1;  // 8 elements (16 B BF16) per step
    const BlockSlice slice  = block_contiguous_slice(n_vec2, b, gridDim.x);

    // ---- 1. pack local F32 -> BF16 (uint4 = 8 BF16s) -> peer.recv[parity] ----
    {
        const uint4* inl = reinterpret_cast<const uint4*>(p.in);
        uint4*       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
        for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
            const uint4 u0 = inl[2u * v];
            const uint4 u1 = inl[2u * v + 1u];
            dst[v]         = pack_f32x8_to_bf16(u0, u1);
        }
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance local epoch ----
    if (threadIdx.x == 0u) {
        uint64_t* flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    // ---- 4. wait on local flags ----
    {
        uint64_t* flag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        if (!p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;
    }

    // ---- 5. fixed-order reduction of symmetric BF16-rounded partials + h = bf16(h + inj * y) ----
    const bool     r0    = (p.rank == 0u);
    const uint4*   inl   = reinterpret_cast<const uint4*>(p.in);
    const uint4*   recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes);
    const uint32_t H     = kHidden2048 ? 2048u : p.hidden;
    const uint32_t HC    = kHc4 ? 4u : p.hc;

    for (uint64_t v = slice.beg + threadIdx.x; v < slice.end; v += blockDim.x) {
        const uint4 u0 = inl[2u * v];
        const uint4 u1 = inl[2u * v + 1u];
        const uint4 up = recvl[v];
        const uint4 lx = pack_f32x8_to_bf16(u0, u1);

        auto add2 = [&](uint32_t lw, uint32_t pw, float& o0, float& o1) {
            const float la = bf16_bits_to_f32(lw), lb = bf16_bits_to_f32(lw >> 16);
            const float pa = bf16_bits_to_f32(pw), pb = bf16_bits_to_f32(pw >> 16);
            o0 = (r0 ? la : pa) + (r0 ? pa : la);
            o1 = (r0 ? lb : pb) + (r0 ? pb : lb);
            if constexpr (kRoundBf16) {
                o0 = bf16_bits_to_f32(f32_to_bf16_bits_rne(o0));
                o1 = bf16_bits_to_f32(f32_to_bf16_bits_rne(o1));
            }
        };
        float y[8];
        add2(lx.x, up.x, y[0], y[1]);
        add2(lx.y, up.y, y[2], y[3]);
        add2(lx.z, up.z, y[4], y[5]);
        add2(lx.w, up.w, y[6], y[7]);

        const uint64_t t = kHidden2048 ? (v >> 8) : ((v * 8u) / H);
        const uint64_t d = kHidden2048 ? ((v & 255u) << 3) : ((v * 8u) - t * H);

        if constexpr (kHc4) {
            const float4    inj4 = *reinterpret_cast<const float4*>(p.inj + t * 4u);
            const uint64_t  base = t * 4u * H + d;
            uint16_t* const hp0  = p.h + base;
            uint16_t* const hp1  = p.h + base + uint64_t(1u) * H;
            uint16_t* const hp2  = p.h + base + uint64_t(2u) * H;
            uint16_t* const hp3  = p.h + base + uint64_t(3u) * H;
            const uint4     hu0  = *reinterpret_cast<const uint4*>(hp0);
            const uint4     hu1  = *reinterpret_cast<const uint4*>(hp1);
            const uint4     hu2  = *reinterpret_cast<const uint4*>(hp2);
            const uint4     hu3  = *reinterpret_cast<const uint4*>(hp3);
            const uint4     o0   = hc_update_bf16x8(hu0, inj4.x, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            const uint4     o1   = hc_update_bf16x8(hu1, inj4.y, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            const uint4     o2   = hc_update_bf16x8(hu2, inj4.z, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            const uint4     o3   = hc_update_bf16x8(hu3, inj4.w, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            *reinterpret_cast<uint4*>(hp0) = o0;
            *reinterpret_cast<uint4*>(hp1) = o1;
            *reinterpret_cast<uint4*>(hp2) = o2;
            *reinterpret_cast<uint4*>(hp3) = o3;
        } else {
            const uint64_t base = t * HC * H + d;
            for (uint32_t st = 0u; st < HC; ++st) {
                uint16_t*   hp = p.h + base + uint64_t(st) * H;
                const uint4 hu = *reinterpret_cast<const uint4*>(hp);
                *reinterpret_cast<uint4*>(hp) =
                    hc_update_bf16x8(hu, p.inj[t * HC + st], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            }
        }
    }
}

// ============================================================================
// [P16-W4] Prefill hc_write: mode 1 (chunked wbf16) and mode 2 (copy-engine bulk channel)
//
// Both share `hcw_wbf16_vec8`, whose expressions are `k_p2p_allreduce_hc_write_wbf16` step 5 VERBATIM (the legacy kernel
// above is untouched and is the 0-bit-diff reference): y = fixed-order (x_rank0 + x_rank1) of the BF16-rounded partials
// [+ 1x BF16 RNE]; h = bf16(bf16(h) + inj * y).
// ============================================================================

// h update of the 8 elements of vector `v` from the reduced y[8] (shared by the BF16 and the INT8 wire reduce kernels).
template <bool kHc4, bool kHidden2048>
__device__ __forceinline__ void hcw_apply_y(const P2PHcWriteParams& p, uint64_t v, const float (&y)[8]);

// 8 elements (one 16 B BF16 vector `v` of the [T, H] payload): `lx` = this rank's partial packed to BF16, `up` = the peer's.
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__device__ __forceinline__ void hcw_wbf16_vec8(const P2PHcWriteParams& p, bool r0, uint64_t v, uint4 lx, uint4 up) {
    auto add2 = [&](uint32_t lw, uint32_t pw, float& o0, float& o1) {
        const float la = bf16_bits_to_f32(lw), lb = bf16_bits_to_f32(lw >> 16);
        const float pa = bf16_bits_to_f32(pw), pb = bf16_bits_to_f32(pw >> 16);
        o0 = (r0 ? la : pa) + (r0 ? pa : la);
        o1 = (r0 ? lb : pb) + (r0 ? pb : lb);
        if constexpr (kRoundBf16) {
            o0 = bf16_bits_to_f32(f32_to_bf16_bits_rne(o0));
            o1 = bf16_bits_to_f32(f32_to_bf16_bits_rne(o1));
        }
    };
    float y[8];
    add2(lx.x, up.x, y[0], y[1]);
    add2(lx.y, up.y, y[2], y[3]);
    add2(lx.z, up.z, y[4], y[5]);
    add2(lx.w, up.w, y[6], y[7]);
    hcw_apply_y<kHc4, kHidden2048>(p, v, y);
}

template <bool kHc4, bool kHidden2048>
__device__ __forceinline__ void hcw_apply_y(const P2PHcWriteParams& p, uint64_t v, const float (&y)[8]) {
    const uint32_t H  = kHidden2048 ? 2048u : p.hidden;
    const uint32_t HC = kHc4 ? 4u : p.hc;
    const uint64_t t  = kHidden2048 ? (v >> 8) : ((v * 8u) / H);
    const uint64_t d  = kHidden2048 ? ((v & 255u) << 3) : ((v * 8u) - t * H);

    if constexpr (kHc4) {
        const float4    inj4 = *reinterpret_cast<const float4*>(p.inj + t * 4u);
        const uint64_t  base = t * 4u * H + d;
        uint16_t* const hp0  = p.h + base;
        uint16_t* const hp1  = p.h + base + uint64_t(1u) * H;
        uint16_t* const hp2  = p.h + base + uint64_t(2u) * H;
        uint16_t* const hp3  = p.h + base + uint64_t(3u) * H;
        const uint4     hu0  = *reinterpret_cast<const uint4*>(hp0);
        const uint4     hu1  = *reinterpret_cast<const uint4*>(hp1);
        const uint4     hu2  = *reinterpret_cast<const uint4*>(hp2);
        const uint4     hu3  = *reinterpret_cast<const uint4*>(hp3);
        const uint4     o0   = hc_update_bf16x8(hu0, inj4.x, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        const uint4     o1   = hc_update_bf16x8(hu1, inj4.y, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        const uint4     o2   = hc_update_bf16x8(hu2, inj4.z, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        const uint4     o3   = hc_update_bf16x8(hu3, inj4.w, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        *reinterpret_cast<uint4*>(hp0) = o0;
        *reinterpret_cast<uint4*>(hp1) = o1;
        *reinterpret_cast<uint4*>(hp2) = o2;
        *reinterpret_cast<uint4*>(hp3) = o3;
    } else {
        const uint64_t base = t * HC * H + d;
        for (uint32_t st = 0u; st < HC; ++st) {
            uint16_t*   hp = p.h + base + uint64_t(st) * H;
            const uint4 hu = *reinterpret_cast<const uint4*>(hp);
            *reinterpret_cast<uint4*>(hp) =
                hc_update_bf16x8(hu, p.inj[t * HC + st], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        }
    }
}

// ---- mode 1 ----------------------------------------------------------------------------------------------------------

struct P2PHcChunkParams {
    P2PHcWriteParams base;
    uint64_t*        peer_cflags;   // peer chunk-flag bank [kP2PMaxBlocks][kP2PChunks] (64 B words)
    uint64_t*        local_cflags;  // own chunk-flag bank
};

// Chunk c of a block's slice: [beg + c * csz, min(beg + (c + 1) * csz, end)), clamped (empty chunks are legal).
__device__ __forceinline__ BlockSlice chunk_range(BlockSlice s, uint64_t csz, uint32_t c) {
    const uint64_t lo  = s.beg + uint64_t(c) * csz;
    const uint64_t b0  = (lo < s.end) ? lo : s.end;
    const uint64_t hi  = b0 + csz;
    return {b0, (hi < s.end) ? hi : s.end};
}

// F32 -> BF16 (uint4 = 8 BF16) over the vectors of `r`, posted to the peer.
__device__ __forceinline__ void p2p_push_pack_range(const uint4* inl, uint4* dst, BlockSlice r) {
    for (uint64_t v = r.beg + threadIdx.x; v < r.end; v += blockDim.x) {
        dst[v] = pack_f32x8_to_bf16(inl[2u * v], inl[2u * v + 1u]);
    }
}

// Grid: (state.num_blocks) fixed (like the legacy kernel), Block: block_threads_for(num_blocks). ONE epoch per call
// (seq[b] advances once, parity alternates per call exactly like every other main-channel kernel). Each block pushes its
// slice in kP2PChunks chunks; the peer's push of chunk c + 1 is in flight (PCIe posted writes) while this block waits for
// chunk c's flag and reduces + hc_writes chunk c; chunk c is re-read from `in` right after its push (L2-hot when the
// per-chunk working set of the whole grid fits the L2). Chunk flags are monotone epoch words (bank 2), one per (block,
// chunk); a stale value from an earlier call is always < epoch, and the peer is at most one call ahead (it cannot pass
// call e + 1 without our e + 1 chunk-0 flag), so `>= epoch` is exact and no parity is needed. Deadlock freedom: our
// flag c + 1 is signalled after reduce c, which needs the peer's flag c, which the peer signalled before ITS wait c
// (flag 0 before the loop). No wave returns before a barrier: a timed-out wave only drops its `ok` bit (error word set).
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write_wbf16_chunked(P2PHcChunkParams q) {
    const P2PHcWriteParams& p = q.base;
    const uint32_t   b      = blockIdx.x;
    const uint64_t   epoch  = p.seq[b] + 1u;  // every wave reads seq[b] before the first barrier
    const uint64_t   parity = epoch & 1u;
    const uint64_t   n_vec2 = p.n_vec >> 1;   // 8 elements (16 B BF16) per step
    const BlockSlice slice  = block_contiguous_slice(n_vec2, b, gridDim.x);
    const uint64_t   csz    = ((slice.end - slice.beg) + (kP2PChunks - 1u)) / kP2PChunks;
    const bool       r0     = (p.rank == 0u);
    const uint4*     inl    = reinterpret_cast<const uint4*>(p.in);
    uint4*           dst    = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
    const uint4*     recvl  = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes);

    // chunk 0: push, release, signal (+ advance the local epoch)
    p2p_push_pack_range(inl, dst, chunk_range(slice, csz, 0u));
    release_system_then_lds_barrier();
    if (threadIdx.x == 0u) {
        __hip_atomic_store(q.peer_cflags + (uint64_t(b) * kP2PChunks) * kP2PFlagStrideU64, epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    bool ok = true;
    for (uint32_t c = 0u; c < kP2PChunks; ++c) {
        // 1) start the PCIe push of the NEXT chunk (posted writes: no wait here) ...
        if (c + 1u < kP2PChunks) p2p_push_pack_range(inl, dst, chunk_range(slice, csz, c + 1u));
        // 2) ... then wait for the peer's chunk c (acquire per wave) and reduce + hc_write it while the push is in flight.
        if (ok) {
            uint64_t* const flag = q.local_cflags + (uint64_t(b) * kP2PChunks + c) * kP2PFlagStrideU64;
            ok = p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err);
        }
        if (ok) {
            const BlockSlice r = chunk_range(slice, csz, c);
            for (uint64_t v = r.beg + threadIdx.x; v < r.end; v += blockDim.x) {
                const uint4 lx = pack_f32x8_to_bf16(inl[2u * v], inl[2u * v + 1u]);
                hcw_wbf16_vec8<kRoundBf16, kHc4, kHidden2048>(p, r0, v, lx, recvl[v]);
            }
        }
        // 3) release the pushed chunk + signal it.
        if (c + 1u < kP2PChunks) {
            release_system_then_lds_barrier();
            if (threadIdx.x == 0u) {
                __hip_atomic_store(q.peer_cflags + (uint64_t(b) * kP2PChunks + c + 1u) * kP2PFlagStrideU64, epoch,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// ---- mode 2 ----------------------------------------------------------------------------------------------------------

// Local-only kernels: grid-stride over the payload, 240 blocks x 256 threads = 1920 waves (outside the 2048 * k +- 64
// wave dispatch-stall bands for every T >= kP2PPrefillMinTokens, where the vector count / 256 >= 240 anyway).
constexpr uint32_t kBulkThreads = 256;
constexpr uint32_t kBulkBlocks  = 240;
// [P16-W8] Wave count of every mode-2 / 3 grid (pack, reduce): 240 blocks x (256 / 32) waves = 1920 waves, 128 below the 2048
// boundary (ROCm/TheRock#8634 stall bands are 2048 k +- 64): (1920 + 64) % 2048 = 1984 >= 128 keeps it outside every band.
static_assert((kBulkBlocks * (kBulkThreads / 32u) + 64u) % 2048u >= 128u,
              "bulk grids: total waves must stay out of the 2048 * k +- 64 dispatch-stall bands");

// [P16-W7] Mode-4 writer-side GATE fused into the INT8 pack kernel (`enable == 0` -> legacy mode 3 / the BF16 pack: the gate
// fields are never dereferenced, the kernel is spin-free). [P16-W8] Mode 3 under MAGNETO_Q4_P2P_BULK_OPT uses the SAME gate with
// q0 = 0, nq = kP2PChunks: it then waits for exactly what `k_p2p_bulk_ctl<0>` waited for (peer's mode-2 / 3 ack >= the bulk
// call counter, peer's pipe ack[c] >= the pipe counter for every quarter c; the order of the two waits is irrelevant: the flags
// are monotone). Block 0 thread 0 waits, AFTER its block finished packing its own share,
// for the peer's ack of call n - 1 on every quarter [q0, q0 + nq) of the chunk (it has finished reading the region our copy is
// about to overwrite) and for the peer's mode-2 / 3 ack. Packing into OUR `local_send` never needs the peer's ack (the ack only
// protects the PEER's region from our copy), and the copy runs on the copy stream behind `pack_ev[c]`, recorded after this
// kernel COMPLETED: the kernel completion is what orders the copy after the observed ack.
struct P2PBulkPipeGate {
    uint32_t        enable;       // 0 = no gate (legacy mode 3 / BF16 pack)
    uint32_t        q0;           // first quarter of the chunk
    uint32_t        nq;           // quarters of the chunk (kP2PChunks / C)
    uint32_t        spin_sleep;
    uint64_t*       ack_flags;    // own pipe bank ACK words: ack[q] = ack_flags + q * kP2PFlagStrideU64 (written by the peer)
    const uint64_t* pipe_seq;     // own pipe call counter (ctrl line word 0)
    const uint64_t* m3_ack;       // own mode-2 / 3 bulk flag word [1] (the peer's ack of mode-2 / 3 calls)
    const uint64_t* m3_seq;       // own mode-2 / 3 bulk call counter
    uint32_t*       err;
    uint64_t        spin_limit;
};

struct P2PBulkPackParams {
    const float*    in;      // local F32 partial [n_vec2 * 8]
    uint8_t*        send;    // local_send (BF16)
    uint64_t        n_vec2;  // 8-element vectors
    P2PBulkPipeGate gate;    // INT8 pack only (mode 4); zero-initialized = disabled
};

struct P2PHcBulkParams {
    P2PHcWriteParams base;  // local_recv = the BULK recv region base (no parity); n_vec = elements / 4
    const uint8_t*   send;  // local_send (BF16 pack of `in`)
};

struct P2PBulkCtlParams {
    uint64_t* peer_flags;   // peer bulk flag words: [0] = data, [1] = ack (64 B words)
    uint64_t* local_flags;  // own bulk flag words (written by the peer)
    uint64_t* seq;          // own bulk call counter (ctrl line), advanced by the ack phase only
    uint32_t* err;
    uint64_t  spin_limit;
    uint32_t  spin_sleep;
    // [P16-W6] cross-mode guard (gate only): the peer's mode-4 ACK words (own pipe bank, kP2PChunks words, 64 B stride) and
    // the own pipe call counter: a mode-2 / 3 copy must not overwrite a bulk region the peer may still read for a mode-4 call.
    uint64_t*       pipe_ack_flags;
    const uint64_t* pipe_seq;
};

__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_pack(P2PBulkPackParams p) {
    const uint4*   inl    = reinterpret_cast<const uint4*>(p.in);
    uint4*         dst    = reinterpret_cast<uint4*>(p.send);
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.n_vec2; v += stride) {
        dst[v] = pack_f32x8_to_bf16(inl[2u * v], inl[2u * v + 1u]);
    }
}

// One-thread flag kernels of the bulk channel (grid 1). n = bulk counter + 1 is the call number of this channel.
//   kPhase 0 (gate)  : wait for the PEER's ack of call n - 1 (it finished reading our previous bulk payload), so the copy
//                      engine may overwrite the peer's single bulk region. Trivially true for the first call.
//   kPhase 1 (rdy)   : after the copy completed (stream order): post data flag = n to the peer, wait for the peer's data
//                      flag >= n (its payload landed in OUR bulk region; wait = relaxed polls + one SYSTEM acquire).
//   kPhase 2 (ack)   : after the reduce kernel: post ack = n to the peer (we are done reading our bulk region), counter = n.
// Both ranks post before they wait (K1 data / K2 ack), and rank r's gate waits for an ack the peer posts after a reduce that
// needed only data we posted in the previous call -> no wait cycle, for any enqueue order across the two host streams.
template <uint32_t kPhase>
__global__ __launch_bounds__(32) void k_p2p_bulk_ctl(P2PBulkCtlParams p) {
    if (threadIdx.x != 0u) return;
    const uint64_t n = p.seq[0] + 1u;
    if constexpr (kPhase == 0u) {
        (void)p2p_spin_flag(p.local_flags + kP2PFlagStrideU64, n - 1u, p.spin_limit, p.spin_sleep, p.err);
        // [P16-W6] ... and for the peer's ack of every chunk of our last mode-4 call (trivially true when none was made).
        const uint64_t pn = __hip_atomic_load(const_cast<uint64_t*>(p.pipe_seq), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
        for (uint32_t c = 0u; c < kP2PChunks; ++c) {
            (void)p2p_spin_flag(p.pipe_ack_flags + uint64_t(c) * kP2PFlagStrideU64, pn, p.spin_limit, p.spin_sleep, p.err);
        }
    } else if constexpr (kPhase == 1u) {
        __hip_atomic_store(p.peer_flags, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        (void)p2p_wait_flag(p.local_flags, n, p.spin_limit, p.spin_sleep, p.err);
    } else {
        __hip_atomic_store(p.peer_flags + kP2PFlagStrideU64, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[0] = n;
    }
}

// ---- mode 4 (pipelined INT8 bulk channel) flag kernels ---------------------------------------------------------------------
//
// [P16-W7] n = pipe call counter + 1 = the call number of the mode-4 channel; the data words (per chunk INDEX) and the ack
// words (per QUARTER) are monotone call numbers in the pipe flag bank. A call with C chunks launches, per chunk c:
//   gate  (fused into `k_p2p_bulk_pack_i8`, launch stream): wait for the peer's ack[q] >= n - 1 for every quarter q of the chunk
//                    + its mode-2 / 3 ack (cross-mode guard). No spin on the copy stream, ever.
//   post  (`k_p2p_bulk_pipe_ctl<1>`, copy stream): after the chunk copy (stream order): data[c] = n to the peer. NO wait.
//   wait  (`k_p2p_bulk_pipe_ctl<2>`, launch stream, chunk 0 only): wait for the peer's data[0] >= n.
//   ack   (fused into `k_p2p_bulk_pipe_i8_hc_write`, last arriving block): ack[q] = n for every quarter q of chunk c; the last
//                    chunk (advance) also stores the call counter = n (only after the `copy_stream` work of this call finished);
//                    chunks c + 1 < C: the same block then waits for data[c + 1] (relay).
// Deadlock-freedom (any host enqueue order, incl. rank-major): pack(c, n) waits for the peer's ack of call n - 1, which the peer
// posts at the end of its reduce of chunk c of call n - 1, which needs only OUR data[c] of call n - 1, posted by our copy stream
// in call n - 1 and depending only on OUR pack_ev of call n - 1 (the gates of call n - 1 wait for call n - 2 acks, ...). No cycle.
struct P2PBulkPipeCtlParams {
    uint64_t*       peer_flags;   // peer pipe bank base: data[c] = +c * kP2PFlagStrideU64, ack[q] = +(kP2PChunks + q) * stride
    uint64_t*       local_flags;  // own pipe bank (written by the peer)
    uint64_t*       seq;          // own pipe ctrl line, word 0 = call counter
    uint32_t*       err;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;
    uint32_t        chunk;        // 0 .. kP2PChunks - 1
};

template <uint32_t kPhase>
__global__ __launch_bounds__(32) void k_p2p_bulk_pipe_ctl(P2PBulkPipeCtlParams p) {
    static_assert(kPhase == 1u || kPhase == 2u, "pipe ctl: 1 = post (copy stream), 2 = wait (launch stream)");
    if (threadIdx.x != 0u) return;
    const uint64_t n        = __hip_atomic_load(p.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    const uint64_t data_off = uint64_t(p.chunk) * kP2PFlagStrideU64;
    if constexpr (kPhase == 1u) {
        __hip_atomic_store(p.peer_flags + data_off, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        (void)p2p_wait_flag(p.local_flags + data_off, n, p.spin_limit, p.spin_sleep, p.err);
    }
}

// Local reduce + hc_write: h = bf16(h + inj * (bf16(x_rank0) + bf16(x_rank1))) from `send` (own BF16 pack) and the bulk
// recv region (peer's BF16 pack). Skips its output when an earlier flag kernel timed out (error word set). Every wave
// issues its own SYSTEM acquire before the first read of the fine-grained bulk region (the wait kernel's acquire only
// covered its own CU and ended with that kernel).
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_hc_write(P2PHcBulkParams q) {
    const P2PHcWriteParams& p = q.base;
    if (__hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;  // uniform, no barrier below
    p2p_acquire_system();
    const bool     r0     = (p.rank == 0u);
    const uint4*   sendl  = reinterpret_cast<const uint4*>(q.send);
    const uint4*   recvl  = reinterpret_cast<const uint4*>(p.local_recv);
    const uint64_t n_vec2 = p.n_vec >> 1;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += stride) {
        hcw_wbf16_vec8<kRoundBf16, kHc4, kHidden2048>(p, r0, v, sendl[v], recvl[v]);
    }
}

// [P19-W2] F32-wire bulk reduce (MAGNETO_Q4_P2P_BULK_ATTN_P19): the wire is the EXACT F32 partial (own `p.in`, peer's copy-engine
// payload in the bulk region `p.local_recv`), so this is `k_p2p_allreduce_hc_write_vec8` step 5 VERBATIM (same fixed-order
// `(r0 ? l : q) + (r0 ? q : l)` per element, same optional 1x BF16 RNE, same `hcw_apply_y` == vec8's hc_update_bf16x8 stores):
// h is 0-bit-diff vs the vec8 / vec8_chunked kernels. Local-only kernel (no flag wait: the `k_p2p_bulk_ctl<1>` launched before it
// already observed the peer's data flag); every wave issues its own SYSTEM acquire before the first read of the bulk region.
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_f32_hc_write(P2PHcBulkParams q) {
    const P2PHcWriteParams& p = q.base;
    if (__hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;  // uniform, no barrier below
    p2p_acquire_system();
    const bool     r0     = (p.rank == 0u);
    const uint4*   inl    = reinterpret_cast<const uint4*>(p.in);
    const uint4*   recvl  = reinterpret_cast<const uint4*>(p.local_recv);
    const uint64_t n_vec2 = p.n_vec >> 1;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += stride) {
        const uint4 ul0 = inl[2u * v];
        const uint4 ul1 = inl[2u * v + 1u];
        const uint4 up0 = recvl[2u * v];
        const uint4 up1 = recvl[2u * v + 1u];
        float       y[8];
        auto        red4 = [&](uint4 u, uint4 w, float* o) {
            const float l0 = __uint_as_float(u.x), l1 = __uint_as_float(u.y), l2 = __uint_as_float(u.z), l3 = __uint_as_float(u.w);
            const float q0 = __uint_as_float(w.x), q1 = __uint_as_float(w.y), q2 = __uint_as_float(w.z), q3 = __uint_as_float(w.w);
            o[0] = (r0 ? l0 : q0) + (r0 ? q0 : l0);
            o[1] = (r0 ? l1 : q1) + (r0 ? q1 : l1);
            o[2] = (r0 ? l2 : q2) + (r0 ? q2 : l2);
            o[3] = (r0 ? l3 : q3) + (r0 ? q3 : l3);
            if constexpr (kRoundBf16) {
                o[0] = bf16_bits_to_f32(f32_to_bf16_bits_rne(o[0]));
                o[1] = bf16_bits_to_f32(f32_to_bf16_bits_rne(o[1]));
                o[2] = bf16_bits_to_f32(f32_to_bf16_bits_rne(o[2]));
                o[3] = bf16_bits_to_f32(f32_to_bf16_bits_rne(o[3]));
            }
        };
        red4(ul0, up0, y);
        red4(ul1, up1, y + 4);
        hcw_apply_y<kHc4, kHidden2048>(p, v, y);
    }
}

// ---- mode 3 (INT8 wire, eager prefill only) -----------------------------------------------------------------------------
//
// Wire blob (same bulk channel / handshake as mode 2): [ne x int8 q][ne / 64 x fp16 scale], ne = T * hidden, hidden % 64 == 0
// (so a 64-element group never straddles two tokens). Per group g = elements [64 g, 64 g + 64): amax over the |x| of the
// group, sc = fp16(amax / 127) rounded UP (so amax / sc <= 127), clamped to 65504; q = rint(x / sc) in [-127, 127],
// dequantized as q * sc (int8 * fp16 is exact in F32). amax == 0 (or sc underflow of a sub-denormal amax) -> q = 0 (sc = 0 or
// the smallest fp16 denormal, inv = 0 / finite): never a NaN from 0 * inf. A group holding ANY non-finite element (the
// exponent bits are all ones) gets scale = fp16 NaN and q = 0: the whole group dequantizes to NaN (non-finite propagates).
// BOTH ranks reduce from the dequantized INT8 payloads (own from `local_send`, peer's from the bulk region) in the fixed
// x_rank0 + x_rank1 order -> bit-identical h on both ranks (the INT8 mode is lossy vs F32 but never rank-asymmetric).

constexpr uint32_t kQ8NanScale = 0x7E00u;  // fp16 quiet NaN
constexpr uint32_t kQ8MaxScale = 0x7BFFu;  // fp16 65504 (largest finite)

__device__ __forceinline__ uint32_t f32_to_f16_bits_rne(float f) {
    return static_cast<uint32_t>(__builtin_bit_cast(uint16_t, static_cast<_Float16>(f)));
}

__device__ __forceinline__ float f16_bits_to_f32(uint32_t b) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(b & 0xFFFFu)));
}

// One 8-lane group (lanes 8 k .. 8 k + 7 of a wave32, each owning 8 consecutive elements of ONE 64-element group; every lane of
// the group must take the same loop trip, so the shuffles below never see a partially active group): the 8 F32 elements
// (u0, u1) of this lane -> 8 INT8 (packed into the returned uint2) + the group's fp16 scale bits (`sb`, identical on all 8
// lanes). Shared by `k_p2p_bulk_pack_i8` (mode 3 / 4) and `k_p2p_allreduce_hc_write_wi8` ([P16-W9] mode 5), so the wire bytes of
// both are bit-identical.
__device__ __forceinline__ uint2 q8_quant8(uint4 u0, uint4 u1, uint32_t& sb_out) {
    const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    uint32_t mb = 0u;  // max |x| bit pattern (non-negative floats order like their bits; NaN > inf > finite)
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) mb = max(mb, w[j] & 0x7FFFFFFFu);
    mb = max(mb, static_cast<uint32_t>(__shfl_xor(static_cast<int>(mb), 1, 32)));
    mb = max(mb, static_cast<uint32_t>(__shfl_xor(static_cast<int>(mb), 2, 32)));
    mb = max(mb, static_cast<uint32_t>(__shfl_xor(static_cast<int>(mb), 4, 32)));
    const bool nonfinite = (mb >= 0x7F800000u);
    uint32_t   sb  = 0u;     // fp16 scale bits
    float      inv = 0.0f;
    if (nonfinite) {
        sb = kQ8NanScale;
    } else if (mb != 0u) {
        const float amax = __uint_as_float(mb);
        float       s    = amax / 127.0f;
        s                = fminf(s, 65504.0f);
        sb               = f32_to_f16_bits_rne(s);
        if (sb < kQ8MaxScale && f16_bits_to_f32(sb) * 127.0f < amax) ++sb;  // round up: amax / sc <= 127
        const float sc = f16_bits_to_f32(sb);
        inv            = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    uint32_t q[2] = {0u, 0u};
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        float t = __uint_as_float(w[j]) * inv;
        t       = nonfinite ? 0.0f : fminf(fmaxf(t, -127.0f), 127.0f);  // clamp before the int conversion (no UB)
        const int qi = static_cast<int>(__builtin_rintf(t));
        q[j >> 2] |= (static_cast<uint32_t>(qi) & 0xFFu) << ((j & 3u) * 8u);
    }
    sb_out = sb;
    return make_uint2(q[0], q[1]);
}

// 8-lane group (see `q8_quant8`): F32 -> INT8 + fp16 scale.
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_pack_i8(P2PBulkPackParams p) {
    const uint4*   inl     = reinterpret_cast<const uint4*>(p.in);
    uint2*         dst     = reinterpret_cast<uint2*>(p.send);
    uint16_t*      scl     = reinterpret_cast<uint16_t*>(p.send + p.n_vec2 * 8u);  // n_vec2 * 8 = ne bytes of q first
    const uint64_t stride  = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.n_vec2; v += stride) {
        const uint4 u0 = inl[2u * v];
        const uint4 u1 = inl[2u * v + 1u];
        uint32_t    sb = 0u;
        dst[v]         = q8_quant8(u0, u1, sb);
        if ((v & 7u) == 0u) scl[v >> 3] = static_cast<uint16_t>(sb);
    }
    // [P16-W7] mode-4 gate (see P2PBulkPipeGate): ONE thread spins, after its block packed its own share; nothing in the block
    // depends on the result (no barrier follows), and the error word is set on a timeout.
    if (p.gate.enable != 0u && blockIdx.x == 0u && threadIdx.x == 0u) {
        const P2PBulkPipeGate& g = p.gate;
        const uint64_t n = __hip_atomic_load(const_cast<uint64_t*>(g.pipe_seq), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        bool ok = true;
        for (uint32_t i = 0u; ok && i < g.nq; ++i) {
            ok = p2p_spin_flag(g.ack_flags + uint64_t(g.q0 + i) * kP2PFlagStrideU64, n - 1u, g.spin_limit, g.spin_sleep, g.err);
        }
        if (ok) {
            const uint64_t mn = __hip_atomic_load(const_cast<uint64_t*>(g.m3_seq), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            ok = p2p_spin_flag(const_cast<uint64_t*>(g.m3_ack), mn, g.spin_limit, g.spin_sleep, g.err);
        }
        if (ok) p2p_acquire_system();
    }
}

// 8 dequantized elements of vector `v` from a q blob `qb` (+ scales `sc` after ne bytes).
__device__ __forceinline__ void q8_dequant8(const uint8_t* __restrict__ blob, uint64_t ne, uint64_t v, float (&x)[8]) {
    const uint2    qw = *reinterpret_cast<const uint2*>(blob + v * 8u);
    const uint32_t sb = *reinterpret_cast<const uint16_t*>(blob + ne + (v >> 3) * 2u);
    const float    sc = f16_bits_to_f32(sb);
    const uint32_t w[2] = {qw.x, qw.y};
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const int32_t qi = static_cast<int8_t>(static_cast<uint8_t>(w[j >> 2] >> ((j & 3u) * 8u)));
        x[j]             = static_cast<float>(qi) * sc;
    }
}

// Local reduce + hc_write of mode 3: y = fixed-order (dq(x_rank0) + dq(x_rank1)) [+ 1x BF16 RNE], then the shared h update.
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_i8_hc_write(P2PHcBulkParams q) {
    const P2PHcWriteParams& p = q.base;
    if (__hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;  // uniform, no barrier below
    p2p_acquire_system();
    const bool     r0     = (p.rank == 0u);
    const uint64_t n_vec2 = p.n_vec >> 1;
    const uint64_t ne     = n_vec2 * 8u;
    const uint8_t* sendl  = q.send;
    const uint8_t* recvl  = p.local_recv;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += stride) {
        float a[8], b[8], y[8];
        q8_dequant8(sendl, ne, v, a);
        q8_dequant8(recvl, ne, v, b);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            y[j] = (r0 ? a[j] : b[j]) + (r0 ? b[j] : a[j]);
            if constexpr (kRoundBf16) y[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[j]));
        }
        hcw_apply_y<kHc4, kHidden2048>(p, v, y);
    }
}

// ---- [P16-W7] mode 4: fused reduce + hc_write + ack (+ relay wait for the next chunk) ------------------------------------
//
// One launch per chunk on the launch stream: grid kPipeBlocks x kPipeThreads = 240 x 256 = 1920 waves (outside the 2048 * k
// +- 64 wave dispatch-stall bands). Only ONE block of the whole GPU ever spins (never every block): see the relay below.
constexpr uint32_t kPipeThreads = 256;
constexpr uint32_t kPipeBlocks  = 240;
static_assert((kPipeBlocks * (kPipeThreads / 32u) + 64u) % 2048u >= 128u,
              "mode-4 fused kernel: total waves must stay out of the 2048 * k +- 64 dispatch-stall bands");

// The h rows (inj + the 4 stream rows) of ONE 8-element vector, loaded ahead of the compute so that two vectors per thread are
// in flight at once (kHc4 path of the fused kernel). `hcw4_store` is `hcw_apply_y`'s kHc4 branch verbatim (same
// hc_update_bf16x8 expressions on the same operands) -> bit-identical h.
struct HcwRow4 {
    uint4  hu[4];
    float4 inj;
};

template <bool kHidden2048>
__device__ __forceinline__ void hcw4_load(const P2PHcWriteParams& p, uint64_t v, HcwRow4& r) {
    const uint32_t H    = kHidden2048 ? 2048u : p.hidden;
    const uint64_t t    = kHidden2048 ? (v >> 8) : ((v * 8u) / H);
    const uint64_t d    = kHidden2048 ? ((v & 255u) << 3) : ((v * 8u) - t * H);
    const uint64_t base = t * 4u * H + d;
    r.inj               = *reinterpret_cast<const float4*>(p.inj + t * 4u);
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) r.hu[s] = *reinterpret_cast<const uint4*>(p.h + base + uint64_t(s) * H);
}

template <bool kHidden2048>
__device__ __forceinline__ void hcw4_store(const P2PHcWriteParams& p, uint64_t v, const HcwRow4& r, const float (&y)[8]) {
    const uint32_t H    = kHidden2048 ? 2048u : p.hidden;
    const uint64_t t    = kHidden2048 ? (v >> 8) : ((v * 8u) / H);
    const uint64_t d    = kHidden2048 ? ((v & 255u) << 3) : ((v * 8u) - t * H);
    const uint64_t base = t * 4u * H + d;
    const uint4    o0   = hc_update_bf16x8(r.hu[0], r.inj.x, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    const uint4    o1   = hc_update_bf16x8(r.hu[1], r.inj.y, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    const uint4    o2   = hc_update_bf16x8(r.hu[2], r.inj.z, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    const uint4    o3   = hc_update_bf16x8(r.hu[3], r.inj.w, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    *reinterpret_cast<uint4*>(p.h + base)                      = o0;
    *reinterpret_cast<uint4*>(p.h + base + uint64_t(1u) * H) = o1;
    *reinterpret_cast<uint4*>(p.h + base + uint64_t(2u) * H) = o2;
    *reinterpret_cast<uint4*>(p.h + base + uint64_t(3u) * H) = o3;
}

struct P2PPipeReduceParams {
    P2PHcBulkParams bulk;         // base.local_recv = chunk's region of the bulk recv region, base.n_vec = chunk elems / 4,
                                  // base.h / inj pre-offset to the chunk's first token; send = chunk's local_send
    uint64_t*       peer_flags;   // peer pipe bank (acks: + (kP2PChunks + q) * kP2PFlagStrideU64)
    uint64_t*       local_flags;  // own pipe bank (data: + c * kP2PFlagStrideU64)
    uint64_t*       seq;          // own pipe ctrl line, word 0 = call counter
    uint32_t*       arrive;       // THIS chunk's block-arrival counter (u32, zero between kernels)
    uint32_t        ack_q0;       // first quarter of this chunk
    uint32_t        ack_nq;       // quarters of this chunk (acked)
    uint32_t        next_chunk;   // data word to wait for after the acks (valid when has_next)
    uint32_t        has_next;     // c + 1 < C
    uint32_t        advance;      // c == C - 1: store the call counter = n
};

// Per chunk: y = fixed-order (dq(x_rank0) + dq(x_rank1)) [+ 1x BF16 RNE] and h = hc_write(h, y), exactly the arithmetic of
// `k_p2p_bulk_i8_hc_write` (0-bit-diff h vs mode 3), two vectors per thread per trip (all q / scale / h loads of both vectors
// are issued before the compute, then both stores) with a tail for the second vector. Then the RELAY:
//   - every wave acquires (SYSTEM) first: the fine-grained bulk region was written by the peer's SDMA, and the previous kernel's
//     acquire covered only its own CU. An error word already set (an earlier wait / gate timed out) skips the reduce work, but
//     EVERY block still does the arrival below, so the arrival counter always returns to 0 (no early return before the barrier).
//   - `release_system_then_lds_barrier()`: every wave's loads of the bulk region have returned and its h stores are released.
//     Thread 0 then bumps arrive[c] (ACQ_REL, agent). The LAST block to arrive (old == gridDim.x - 1; all other blocks are done
//     reading the region and have released their h) (1) resets arrive[c] = 0 (the next user is a later kernel on this stream),
//     (2) posts ack[q] = n for every quarter of the chunk to the PEER (the peer's gate may now let its copy overwrite our region
//     again), (3) on the last chunk stores the pipe call counter n (the only writer; other blocks never read it),
//     (4) if a next chunk exists, spins on data[c + 1] >= n + one SYSTEM acquire, so ONE block of the GPU occupies a slot while
//     waiting and the next fused kernel starts exactly when chunk c + 1 landed. The acks are posted BEFORE the spin.
// n = pipe counter + 1 is read lazily by the last block only: the counter is written by the last block of the LAST chunk's kernel
// after every block of that kernel arrived (so nobody can observe a stale or half-advanced value).
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kPipeThreads) void k_p2p_bulk_pipe_i8_hc_write(P2PPipeReduceParams q) {
    const P2PHcWriteParams& p = q.bulk.base;
    p2p_acquire_system();
    if (__hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
        const bool     r0     = (p.rank == 0u);
        const uint64_t n_vec2 = p.n_vec >> 1;
        const uint64_t ne     = n_vec2 * 8u;
        const uint8_t* sendl  = q.bulk.send;
        const uint8_t* recvl  = p.local_recv;
        const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
        uint64_t       v      = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if constexpr (kHc4) {
            for (; v < n_vec2; v += 2u * stride) {
                const uint64_t v1  = v + stride;
                const bool     two = (v1 < n_vec2);
                const uint64_t vb  = two ? v1 : v;  // tail: a harmless in-bounds re-read, never stored
                float          a0[8], b0[8], a1[8], b1[8];
                q8_dequant8(sendl, ne, v, a0);
                q8_dequant8(recvl, ne, v, b0);
                q8_dequant8(sendl, ne, vb, a1);
                q8_dequant8(recvl, ne, vb, b1);
                HcwRow4 row0, row1;
                hcw4_load<kHidden2048>(p, v, row0);
                hcw4_load<kHidden2048>(p, vb, row1);
                float y0[8], y1[8];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    y0[j] = (r0 ? a0[j] : b0[j]) + (r0 ? b0[j] : a0[j]);
                    y1[j] = (r0 ? a1[j] : b1[j]) + (r0 ? b1[j] : a1[j]);
                    if constexpr (kRoundBf16) {
                        y0[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y0[j]));
                        y1[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y1[j]));
                    }
                }
                hcw4_store<kHidden2048>(p, v, row0, y0);
                if (two) hcw4_store<kHidden2048>(p, vb, row1, y1);
            }
        } else {
            for (; v < n_vec2; v += stride) {
                float a[8], b[8], y[8];
                q8_dequant8(sendl, ne, v, a);
                q8_dequant8(recvl, ne, v, b);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    y[j] = (r0 ? a[j] : b[j]) + (r0 ? b[j] : a[j]);
                    if constexpr (kRoundBf16) y[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[j]));
                }
                hcw_apply_y<kHc4, kHidden2048>(p, v, y);
            }
        }
    }
    release_system_then_lds_barrier();  // uniform: every wave of every block gets here
    if (threadIdx.x == 0u) {
        const uint32_t old = __hip_atomic_fetch_add(q.arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == gridDim.x - 1u) {
            __hip_atomic_store(q.arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t n = __hip_atomic_load(q.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            for (uint32_t i = 0u; i < q.ack_nq; ++i) {
                __hip_atomic_store(q.peer_flags + uint64_t(kP2PChunks + q.ack_q0 + i) * kP2PFlagStrideU64, n, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            if (q.advance != 0u) __hip_atomic_store(q.seq, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (q.has_next != 0u && __hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                if (p2p_spin_flag(q.local_flags + uint64_t(q.next_chunk) * kP2PFlagStrideU64, n, p.spin_limit, p.spin_sleep,
                                  p.err)) {
                    p2p_acquire_system();
                }
            }
        }
    }
}

// ---- [P16-W8] mode 3 turbo (MAGNETO_Q4_P2P_BULK_OPT = 1): fused reduce + ack ----------------------------------------------
//
// `k_p2p_bulk_ctl<2>` folded into the reduce kernel, plus the mode-4 two-vectors-per-thread software pipeline and one scale load
// per 8-lane group. Grid / block = kBulkBlocks x kBulkThreads (1920 waves, outside the 2048 k +- 64 stall bands, see above).
//   - Arithmetic: the expressions of `k_p2p_bulk_i8_hc_write` verbatim (q * sc, (r0 ? a : b) + (r0 ? b : a), 1x BF16 RNE, then
//     `hcw4_store` == `hcw_apply_y`'s kHc4 branch) -> 0-bit-diff h vs BULK_OPT = 0.
//   - Ack: like the mode-4 fused kernel. EVERY block (also when an earlier wait timed out: the error word skips only the reduce
//     work, so the legacy `ctl<2>` behaviour "ack + counter advance even on error" is preserved and the arrival counter always
//     returns to 0) runs `release_system_then_lds_barrier()` (every wave's loads of the bulk region have RETURNED and its h stores
//     are released), then thread 0 bumps the arrival counter (ACQ_REL, agent). The LAST block to arrive (old == gridDim.x - 1:
//     every other block is done reading the region) (1) resets the counter to 0 (the next user is a later kernel on this stream),
//     (2) posts ack = n to the PEER (RELEASE, SYSTEM: its next copy may overwrite our region), (3) stores the bulk call counter
//     n = counter + 1 (only this block reads / writes it during this kernel). Works for any gridDim.x >= 1 (old == 0 == gridDim.x -
//     1 for a single block). No spin, no relay: nothing here waits on another block or on the peer, so no co-residency is needed.
//   - Scales: every 8 consecutive lanes (threadIdx.x & ~7 .. | 7) own the 8 vectors of ONE 64-element group (v = 8 g + (lane & 7):
//     the base v of a lane group is a multiple of 8 because blockDim.x, the grid stride and every step are; n_vec2 % 8 == 0 in
//     mode 3 because hidden % 64 == 0 -> a group never straddles a row, a scale block or the end of the data, and either all or
//     none of its 8 lanes are in the loop). Lane 0 of the group loads the fp16 scale, the others take it with `__shfl(.., 0, 8)`.
//     Guarded by the uniform `shfl_ok = (n_vec2 % 8 == 0)` (unreachable as false in mode 3: it would fall back to per-lane loads).
//     Tail of the 2-vector loop: lanes without a second vector re-read vector v (in bounds, never stored); `two` is group-uniform,
//     so a shuffle never sources from a lane that kept a different vector.
struct P2PBulkFusedParams {
    P2PHcBulkParams bulk;        // base.local_recv = the bulk recv region base, base.n_vec = elements / 4, send = local_send
    uint64_t*       peer_flags;  // peer bulk flag words: [1] = ack (64 B words)
    uint64_t*       seq;         // own bulk call counter (ctrl bulk line, word 0)
    uint32_t*       arrive;      // block-arrival counter (ctrl bulk line + kP2PBulkArriveOffset; u32, zero between kernels)
};

// fp16 scale bits of the 64-element group of vector v (see "Scales" above).
__device__ __forceinline__ uint32_t q8_scale_bits(const uint8_t* __restrict__ blob, uint64_t ne, uint64_t v, bool shfl_ok) {
    uint32_t sb = 0u;
    if (!shfl_ok || (threadIdx.x & 7u) == 0u) sb = *reinterpret_cast<const uint16_t*>(blob + ne + (v >> 3) * 2u);
    if (shfl_ok) sb = static_cast<uint32_t>(__shfl(static_cast<int>(sb), 0, 8));
    return sb;
}

// `q8_dequant8` with the shared-scale load above (same values, same expression).
__device__ __forceinline__ void q8_dequant8_g(const uint8_t* __restrict__ blob, uint64_t ne, uint64_t v, bool shfl_ok,
                                              float (&x)[8]) {
    const uint2    qw = *reinterpret_cast<const uint2*>(blob + v * 8u);
    const float    sc = f16_bits_to_f32(q8_scale_bits(blob, ne, v, shfl_ok));
    const uint32_t w[2] = {qw.x, qw.y};
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const int32_t qi = static_cast<int8_t>(static_cast<uint8_t>(w[j >> 2] >> ((j & 3u) * 8u)));
        x[j]             = static_cast<float>(qi) * sc;
    }
}

template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_i8_hc_write_fused(P2PBulkFusedParams q) {
    const P2PHcWriteParams& p = q.bulk.base;
    p2p_acquire_system();
    if (__hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
        const bool     r0      = (p.rank == 0u);
        const uint64_t n_vec2  = p.n_vec >> 1;
        const uint64_t ne      = n_vec2 * 8u;
        const bool     shfl_ok = ((n_vec2 & 7u) == 0u);  // uniform
        const uint8_t* sendl   = q.bulk.send;
        const uint8_t* recvl   = p.local_recv;
        const uint64_t stride  = uint64_t(gridDim.x) * blockDim.x;
        uint64_t       v       = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if constexpr (kHc4) {
            for (; v < n_vec2; v += 2u * stride) {
                const uint64_t v1  = v + stride;
                const bool     two = (v1 < n_vec2);
                const uint64_t vb  = two ? v1 : v;  // tail: a harmless in-bounds re-read, never stored
                float          a0[8], b0[8], a1[8], b1[8];
                q8_dequant8_g(sendl, ne, v, shfl_ok, a0);
                q8_dequant8_g(recvl, ne, v, shfl_ok, b0);
                q8_dequant8_g(sendl, ne, vb, shfl_ok, a1);
                q8_dequant8_g(recvl, ne, vb, shfl_ok, b1);
                HcwRow4 row0, row1;
                hcw4_load<kHidden2048>(p, v, row0);
                hcw4_load<kHidden2048>(p, vb, row1);
                float y0[8], y1[8];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    y0[j] = (r0 ? a0[j] : b0[j]) + (r0 ? b0[j] : a0[j]);
                    y1[j] = (r0 ? a1[j] : b1[j]) + (r0 ? b1[j] : a1[j]);
                    if constexpr (kRoundBf16) {
                        y0[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y0[j]));
                        y1[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y1[j]));
                    }
                }
                hcw4_store<kHidden2048>(p, v, row0, y0);
                if (two) hcw4_store<kHidden2048>(p, vb, row1, y1);
            }
        } else {
            for (; v < n_vec2; v += stride) {
                float a[8], b[8], y[8];
                q8_dequant8_g(sendl, ne, v, shfl_ok, a);
                q8_dequant8_g(recvl, ne, v, shfl_ok, b);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    y[j] = (r0 ? a[j] : b[j]) + (r0 ? b[j] : a[j]);
                    if constexpr (kRoundBf16) y[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[j]));
                }
                hcw_apply_y<kHc4, kHidden2048>(p, v, y);
            }
        }
    }
    release_system_then_lds_barrier();  // uniform: every wave of every block gets here (also after an error-skipped body)
    if (threadIdx.x == 0u) {
        const uint32_t old = __hip_atomic_fetch_add(q.arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == gridDim.x - 1u) {
            __hip_atomic_store(q.arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t n = __hip_atomic_load(q.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            __hip_atomic_store(q.peer_flags + kP2PFlagStrideU64, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(q.seq, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ---- [P16-W15] mode-3 INT8 bulk AllReduce into y_out (no hc_write): fused reduce + store + ack -------------------------------
//
// `k_p2p_bulk_i8_hc_write_fused` with the h read-modify-write replaced by a plain store of the reduced y:
//   - Arithmetic: q8_dequant8_g of both blobs (own = `send`, peer = the bulk recv region), y = (r0 ? a : b) + (r0 ? b : a) in F32
//     (IEEE-strict TU, no contraction), then kBf16Out: the BF16 RNE bits `f32_to_bf16_bits_rne(y)` (== the kRoundBf16 value the
//     hc_write kernels apply, bit for bit), else the F32 y itself. => y_out is exactly the y `k_p2p_bulk_i8_hc_write[_fused]`
//     would apply to h, so launch_hc_write(h, y_out) reproduces its h (the hc_write expressions are the shared ones of [5b-3]).
//   - Two vectors per thread per trip (all q / scale loads of both in flight), the tail re-reads vector v (never stored); the
//     shared-scale shuffle needs the group-uniform trip structure described above `P2PBulkFusedParams` (n_vec2 % 8 == 0 here).
//   - Ack exactly like `k_p2p_bulk_i8_hc_write_fused`: EVERY block (also when the error word skipped the body) runs
//     `release_system_then_lds_barrier()` (bulk-region loads returned, y_out stores released), then thread 0 bumps the arrival
//     counter; the LAST block resets it, posts ack = n to the peer and stores the bulk call counter n. Same flag words / counter /
//     arrival word as the mode-3 kernels => interleaves with every other mode on the state, interoperates per call with a peer
//     running the hc_write variant.
// Grid / block = kBulkBlocks x kBulkThreads (1920 waves, outside the 2048 k +- 64 stall bands).
struct P2PBulkOutFusedParams {
    const uint8_t* send;        // local_send: own INT8 blob [ne q][ne / 64 fp16 scale]
    const uint8_t* recv;        // bulk recv region base: the peer's INT8 blob (same layout)
    void*          y_out;       // BF16 / F32 [n_vec2 * 8] (16 B aligned)
    uint64_t       n_vec2;      // ne / 8 (multiple of 8: hidden % 64 == 0)
    uint32_t*      err;         // state error word
    uint64_t*      peer_flags;  // peer bulk flag words: [1] = ack (64 B words)
    uint64_t*      seq;         // own bulk call counter (ctrl bulk line, word 0)
    uint32_t*      arrive;      // block-arrival counter (ctrl bulk line + kP2PBulkArriveOffset; zero between kernels)
    uint32_t       rank;        // 0 | 1 (fixed reduction order)
};

template <bool kBf16Out>
__device__ __forceinline__ void bulk_out_store8(void* y_out, uint64_t v, const float (&y)[8]) {
    if constexpr (kBf16Out) {
        uint4 o;
        o.x = f32_to_bf16_bits_rne(y[0]) | (f32_to_bf16_bits_rne(y[1]) << 16);
        o.y = f32_to_bf16_bits_rne(y[2]) | (f32_to_bf16_bits_rne(y[3]) << 16);
        o.z = f32_to_bf16_bits_rne(y[4]) | (f32_to_bf16_bits_rne(y[5]) << 16);
        o.w = f32_to_bf16_bits_rne(y[6]) | (f32_to_bf16_bits_rne(y[7]) << 16);
        reinterpret_cast<uint4*>(y_out)[v] = o;
    } else {
        uint4* p = reinterpret_cast<uint4*>(y_out) + 2u * v;
        p[0]     = make_uint4(__float_as_uint(y[0]), __float_as_uint(y[1]), __float_as_uint(y[2]), __float_as_uint(y[3]));
        p[1]     = make_uint4(__float_as_uint(y[4]), __float_as_uint(y[5]), __float_as_uint(y[6]), __float_as_uint(y[7]));
    }
}

// kFusedAck == true : the MAGNETO_Q4_P2P_BULK_OPT = 1 kernel described above (reduce + store + last-block ack / counter advance).
// kFusedAck == false: the legacy (BULK_OPT = 0) reduce, like `k_p2p_bulk_i8_hc_write`: an error word already set returns before
//                     anything (uniform, no barrier in this variant), every wave acquires, same reduce + store body; NO barrier,
//                     NO arrival counter -- the separate 1-thread `k_p2p_bulk_ctl<2>` that follows on the stream posts the ack and
//                     advances the bulk call counter (also after an error, exactly like the legacy mode-3 sequence).
// `peer_flags` / `seq` / `arrive` are never dereferenced when !kFusedAck.
template <bool kBf16Out, bool kFusedAck>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_i8_reduce_out_fused(P2PBulkOutFusedParams q) {
    if constexpr (!kFusedAck) {
        if (__hip_atomic_load(q.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;  // uniform, no barrier below
    }
    p2p_acquire_system();
    if (__hip_atomic_load(q.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
        const bool     r0      = (q.rank == 0u);
        const uint64_t n_vec2  = q.n_vec2;
        const uint64_t ne      = n_vec2 * 8u;
        const bool     shfl_ok = ((n_vec2 & 7u) == 0u);  // uniform
        const uint64_t stride  = uint64_t(gridDim.x) * blockDim.x;
        for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += 2u * stride) {
            const uint64_t v1  = v + stride;
            const bool     two = (v1 < n_vec2);
            const uint64_t vb  = two ? v1 : v;  // tail: a harmless in-bounds re-read, never stored
            float          a0[8], b0[8], a1[8], b1[8];
            q8_dequant8_g(q.send, ne, v, shfl_ok, a0);
            q8_dequant8_g(q.recv, ne, v, shfl_ok, b0);
            q8_dequant8_g(q.send, ne, vb, shfl_ok, a1);
            q8_dequant8_g(q.recv, ne, vb, shfl_ok, b1);
            float y0[8], y1[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                y0[j] = (r0 ? a0[j] : b0[j]) + (r0 ? b0[j] : a0[j]);
                y1[j] = (r0 ? a1[j] : b1[j]) + (r0 ? b1[j] : a1[j]);
            }
            bulk_out_store8<kBf16Out>(q.y_out, v, y0);
            if (two) bulk_out_store8<kBf16Out>(q.y_out, vb, y1);
        }
    }
    if constexpr (kFusedAck) {  // legacy (!kFusedAck): the ack is the separate k_p2p_bulk_ctl<2> launch
        release_system_then_lds_barrier();  // uniform: every wave of every block gets here (also after an error-skipped body)
        if (threadIdx.x == 0u) {
            const uint32_t old = __hip_atomic_fetch_add(q.arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (old == gridDim.x - 1u) {
                __hip_atomic_store(q.arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const uint64_t n = __hip_atomic_load(q.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                __hip_atomic_store(q.peer_flags + kP2PFlagStrideU64, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(q.seq, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// ---- [P21] MAGNETO_Q4_P2P_PIPE_MHC_P21: per-chunk reduce into y_out + quarter ack (pipe channel, NO relay wait) ------------------
//
// `k_p2p_bulk_i8_reduce_out_fused<kBf16Out, true>`'s reduce + store body verbatim on ONE chunk (q8_dequant8_g of the chunk's own blob
// in `local_send` quarter q and of the peer's blob in bulk-region quarter q, y = (r0 ? a : b) + (r0 ? b : a) in F32, bulk_out_store8)
// => y_out rows of the chunk are 0-bit-diff vs the unpipelined call. Epilogue = `k_p2p_bulk_pipe_i8_hc_write`'s WITHOUT the relay:
// every block (also after an error-skipped body) runs release_system_then_lds_barrier(), thread 0 bumps the chunk's arrival counter;
// the LAST block resets it, posts ACK[quarter q] = n (n = pipe counter + 1) to the peer and, on the last chunk (advance), stores the
// pipe counter n. Nothing here waits (the next chunk's 1-wave wait kernel is enqueued by the next chunk_reduce, after the caller's
// consumer), so the kernel completes as soon as its chunk is reduced. Grid / block = kBulkBlocks x kBulkThreads (1920 waves).
struct P2PPipeOutParams {
    P2PBulkOutFusedParams out;         // send / recv = the chunk's quarter, y_out pre-offset to the chunk's first row, n_vec2 = chunk
                                       // elements / 8 (multiple of 8), err, rank; out.peer_flags / seq / arrive are unused
    uint64_t*             peer_flags;  // peer PIPE bank base (ACK of quarter q at + (kP2PChunks + q) * kP2PFlagStrideU64)
    uint64_t*             seq;         // own pipe call counter (ctrl pipe line, word 0)
    uint32_t*             arrive;      // THIS chunk's u32 block-arrival counter (pipe line + kP2PPipeArriveOffset + 4 q)
    uint32_t              ack_q0;      // first quarter acked (== chunk index)
    uint32_t              ack_nq;      // quarters acked (1)
    uint32_t              advance;     // 1 on the last chunk: store the pipe counter
};

template <bool kBf16Out>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_pipe_i8_reduce_out(P2PPipeOutParams p) {
    const P2PBulkOutFusedParams& q = p.out;
    p2p_acquire_system();
    if (__hip_atomic_load(q.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
        const bool     r0      = (q.rank == 0u);
        const uint64_t n_vec2  = q.n_vec2;
        const uint64_t ne      = n_vec2 * 8u;
        const bool     shfl_ok = ((n_vec2 & 7u) == 0u);  // uniform
        const uint64_t stride  = uint64_t(gridDim.x) * blockDim.x;
        for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += 2u * stride) {
            const uint64_t v1  = v + stride;
            const bool     two = (v1 < n_vec2);
            const uint64_t vb  = two ? v1 : v;  // tail: a harmless in-bounds re-read, never stored
            float          a0[8], b0[8], a1[8], b1[8];
            q8_dequant8_g(q.send, ne, v, shfl_ok, a0);
            q8_dequant8_g(q.recv, ne, v, shfl_ok, b0);
            q8_dequant8_g(q.send, ne, vb, shfl_ok, a1);
            q8_dequant8_g(q.recv, ne, vb, shfl_ok, b1);
            float y0[8], y1[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                y0[j] = (r0 ? a0[j] : b0[j]) + (r0 ? b0[j] : a0[j]);
                y1[j] = (r0 ? a1[j] : b1[j]) + (r0 ? b1[j] : a1[j]);
            }
            bulk_out_store8<kBf16Out>(q.y_out, v, y0);
            if (two) bulk_out_store8<kBf16Out>(q.y_out, vb, y1);
        }
    }
    release_system_then_lds_barrier();  // uniform: every wave of every block gets here (also after an error-skipped body)
    if (threadIdx.x == 0u) {
        const uint32_t old = __hip_atomic_fetch_add(p.arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == gridDim.x - 1u) {
            __hip_atomic_store(p.arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t n = __hip_atomic_load(p.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            for (uint32_t i = 0u; i < p.ack_nq; ++i) {
                __hip_atomic_store(p.peer_flags + uint64_t(kP2PChunks + p.ack_q0 + i) * kP2PFlagStrideU64, n, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            if (p.advance != 0u) __hip_atomic_store(p.seq, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ---- [P17-W1] WHT6 wire (eager prefill only) ------------------------------------------------------------------------------
//
// WHT6 = 64-point (2^6) orthonormal Walsh-Hadamard rotation of every 64-element group followed by SYMMETRIC 6-bit quantization:
//   y = H64 x / 8  (Sylvester H64, self-inverse after the 1/8: x = H64 y / 8),
//   sc = fp16(max|y| / 31) rounded UP (so max|y| / sc <= 31; clamped to 65504), q = rint(y / sc) in [-31, 31], dequantized q * sc.
// The rotation spreads outliers over the group, so a 6-bit code resolves the group about as well as plain INT8 does on the raw x
// (error ~ sc / sqrt(12) on every y, hence on every x since the transform is orthonormal).
// Wire blob of ne = 64 G elements (hidden % 64 == 0 so a group never straddles tokens): [G x 48 B codes][G x fp16 scale] = 50 B per
// group (INT8 wire: 66 B, BF16: 128 B). Codes of group g: pair j = (2 j, 2 j + 1 of the 32 lanes) holds elements 4 j .. 4 j + 3 as
// 4 x 6-bit two's-complement fields, P_j = c(4 j) | c(4 j + 1) << 6 | c(4 j + 2) << 12 | c(4 j + 3) << 18, stored little-endian at
// bytes 3 j .. 3 j + 2 of the group's 48 B (so bytes [3 j, 3 j + 3) <-> elements [4 j, 4 j + 4)). A group with ANY non-finite element
// (before or after the rotation) gets scale = fp16 NaN and q = 0: the whole group dequantizes to NaN, like the INT8 wire.
// One wave32 per group: lane l owns elements 2 l, 2 l + 1; the 6 butterfly levels are 1 in-lane + 5 `__shfl_xor` levels.
constexpr uint32_t kWht6GroupBytes = 48u;  // 64 x 6 bit
constexpr uint32_t kWht6Levels     = 31u;  // |q| <= 31

__device__ __forceinline__ uint32_t wht6_wave_umax(uint32_t v) {
    v = max(v, static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 1, 32)));
    v = max(v, static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 2, 32)));
    v = max(v, static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 4, 32)));
    v = max(v, static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 8, 32)));
    v = max(v, static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 16, 32)));
    return v;
}

// In-place orthonormal 64-point WHT of the group whose elements (2 lane, 2 lane + 1) this lane holds (all 32 lanes must call).
__device__ __forceinline__ void wht64_wave(float& x0, float& x1, uint32_t lane) {
    const float a = x0 + x1;
    const float b = x0 - x1;
    x0            = a;
    x1            = b;
#pragma unroll
    for (uint32_t s = 1u; s < 32u; s <<= 1) {
        const float p0 = __shfl_xor(x0, static_cast<int>(s), 32);
        const float p1 = __shfl_xor(x1, static_cast<int>(s), 32);
        const bool  up = (lane & s) != 0u;  // the upper element of the pair gets (lower - upper)
        x0             = up ? (p0 - x0) : (x0 + p0);
        x1             = up ? (p1 - x1) : (x1 + p1);
    }
    x0 *= 0.125f;
    x1 *= 0.125f;
}

struct P2PWht6PackParams {
    const float* in;      // F32 [groups * 64] (16 B aligned)
    uint8_t*     blob;    // [groups * 48 codes][groups * 2 fp16 scales]
    uint64_t     groups;  // ne / 64
};

// Grid-stride over groups, one wave per group (wave-uniform trips: every shuffle sees all 32 lanes).
__global__ __launch_bounds__(kBulkThreads) void k_p2p_wht6_pack(P2PWht6PackParams p) {
    const uint32_t lane   = threadIdx.x & 31u;
    const uint64_t wpb    = blockDim.x >> 5;
    const uint64_t stride = uint64_t(gridDim.x) * wpb;
    for (uint64_t g = uint64_t(blockIdx.x) * wpb + (threadIdx.x >> 5); g < p.groups; g += stride) {
        const float2 xv = *reinterpret_cast<const float2*>(p.in + g * 64u + lane * 2u);
        float        x0 = xv.x;
        float        x1 = xv.y;
        const uint32_t mb_in = wht6_wave_umax(max(__float_as_uint(x0) & 0x7FFFFFFFu, __float_as_uint(x1) & 0x7FFFFFFFu));
        wht64_wave(x0, x1, lane);
        const uint32_t mb_y = wht6_wave_umax(max(__float_as_uint(x0) & 0x7FFFFFFFu, __float_as_uint(x1) & 0x7FFFFFFFu));
        const bool     nonfinite = (mb_in >= 0x7F800000u) || (mb_y >= 0x7F800000u);
        uint32_t       sb  = 0u;  // fp16 scale bits
        float          inv = 0.0f;
        if (nonfinite) {
            sb = kQ8NanScale;
        } else if (mb_y != 0u) {
            const float amax = __uint_as_float(mb_y);
            float       s    = amax / static_cast<float>(kWht6Levels);
            s                = fminf(s, 65504.0f);
            sb               = f32_to_f16_bits_rne(s);
            if (sb < kQ8MaxScale && f16_bits_to_f32(sb) * static_cast<float>(kWht6Levels) < amax) ++sb;  // round up
            const float sc = f16_bits_to_f32(sb);
            inv            = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
        float t0 = x0 * inv;
        float t1 = x1 * inv;
        t0       = nonfinite ? 0.0f : fminf(fmaxf(t0, -31.0f), 31.0f);  // clamp before the int conversion (no UB)
        t1       = nonfinite ? 0.0f : fminf(fmaxf(t1, -31.0f), 31.0f);
        const int      q0 = static_cast<int>(__builtin_rintf(t0));
        const int      q1 = static_cast<int>(__builtin_rintf(t1));
        const uint32_t f  = (static_cast<uint32_t>(q0) & 0x3Fu) | ((static_cast<uint32_t>(q1) & 0x3Fu) << 6);
        const uint32_t fo = static_cast<uint32_t>(__shfl_xor(static_cast<int>(f), 1, 32));
        const uint32_t pj = f | (fo << 12);  // valid on the even lane 2 j of pair j
        // 12 lanes assemble the 12 x 32-bit words of the 48 B payload from the 16 pair words.
        uint32_t word = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t b  = min(4u * lane + i, kWht6GroupBytes - 1u);  // lanes >= 12: clamped, never stored
            const uint32_t j  = b / 3u;
            const uint32_t r  = b % 3u;
            const uint32_t pw = static_cast<uint32_t>(__shfl(static_cast<int>(pj), static_cast<int>(2u * j), 32));
            word |= ((pw >> (8u * r)) & 0xFFu) << (8u * i);
        }
        if (lane < kWht6GroupBytes / 4u) reinterpret_cast<uint32_t*>(p.blob + g * kWht6GroupBytes)[lane] = word;
        if (lane == 0u) reinterpret_cast<uint16_t*>(p.blob + p.groups * kWht6GroupBytes)[g] = static_cast<uint16_t>(sb);
    }
}

// Dequantized elements (2 lane, 2 lane + 1) of group g of a WHT6 blob (all 32 lanes must call).
__device__ __forceinline__ void wht6_dequant_group(const uint8_t* __restrict__ blob, uint64_t groups, uint64_t g,
                                                   uint32_t lane, float& o0, float& o1) {
    const uint8_t* pb = blob + g * kWht6GroupBytes + (lane >> 1) * 3u;
    const uint32_t pj = static_cast<uint32_t>(pb[0]) | (static_cast<uint32_t>(pb[1]) << 8) | (static_cast<uint32_t>(pb[2]) << 16);
    const uint32_t f  = (pj >> (12u * (lane & 1u))) & 0xFFFu;
    const int32_t  c0 = static_cast<int32_t>((f & 0x3Fu) << 26) >> 26;         // sign-extend the 6-bit field
    const int32_t  c1 = static_cast<int32_t>(((f >> 6) & 0x3Fu) << 26) >> 26;
    const uint32_t sb = *reinterpret_cast<const uint16_t*>(blob + groups * kWht6GroupBytes + g * 2u);
    const float    sc = f16_bits_to_f32(sb);
    o0                = static_cast<float>(c0) * sc;  // NaN scale -> NaN (0 * NaN)
    o1                = static_cast<float>(c1) * sc;
    wht64_wave(o0, o1, lane);
}

struct P2PWht6OutParams {
    const uint8_t* send;    // own blob (rank `rank`'s)
    const uint8_t* recv;    // the other rank's blob
    void*          y_out;   // BF16 / F32 [groups * 64] (16 B aligned)
    uint64_t       groups;
    uint32_t*      err;     // state error word (nullptr: standalone primitive, no timeout skipping)
    uint32_t       rank;    // 0 | 1: y = dq(rank 0's) + dq(rank 1's) in this FIXED order on both ranks
};

// y = dq(x_rank0) + dq(x_rank1) (+ 1x BF16 RNE for kBf16Out), one wave per group. Legacy-reduce contract (no barrier, no ack inside):
// an error word set by an earlier flag kernel skips everything (uniform), every wave acquires before the first read of the
// fine-grained bulk region.
template <bool kBf16Out>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_wht6_unpack_add(P2PWht6OutParams q) {
    if (q.err != nullptr && __hip_atomic_load(q.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;
    p2p_acquire_system();
    const bool     r0     = (q.rank == 0u);
    const uint32_t lane   = threadIdx.x & 31u;
    const uint64_t wpb    = blockDim.x >> 5;
    const uint64_t stride = uint64_t(gridDim.x) * wpb;
    for (uint64_t g = uint64_t(blockIdx.x) * wpb + (threadIdx.x >> 5); g < q.groups; g += stride) {
        float a0, a1, b0, b1;
        wht6_dequant_group(q.send, q.groups, g, lane, a0, a1);
        wht6_dequant_group(q.recv, q.groups, g, lane, b0, b1);
        const float y0 = (r0 ? a0 : b0) + (r0 ? b0 : a0);
        const float y1 = (r0 ? a1 : b1) + (r0 ? b1 : a1);
        if constexpr (kBf16Out) {
            reinterpret_cast<uint32_t*>(q.y_out)[g * 32u + lane] = f32_to_bf16_bits_rne(y0) | (f32_to_bf16_bits_rne(y1) << 16);
        } else {
            reinterpret_cast<float2*>(q.y_out)[g * 32u + lane] = make_float2(y0, y1);
        }
    }
}

// Flag kernels of the SDMA side-stream sequences below (one thread / one wave, bulk flag words, n = bulk counter + 1):
//   kPhase 1 (post, copy stream): data flag = n to the peer (after the stream-ordered copy landed). NO wait.
//   kPhase 2 (wait, launch stream): wait for the peer's data flag >= n (relaxed polls with s_sleep + one SYSTEM acquire).
// The ack / counter advance stay in `k_p2p_bulk_ctl<2>`. The epoch (`seq`) is device-resident, so the wait cannot be a
// host-immediate stream memory op (hipStreamWaitValue): it is a one-wave kernel that sleeps between polls.
template <uint32_t kPhase>
__global__ __launch_bounds__(32) void k_p2p_wht6_ctl(P2PBulkCtlParams p) {
    static_assert(kPhase == 1u || kPhase == 2u, "wht6 ctl: 1 = post (copy stream), 2 = wait (launch stream)");
    if (threadIdx.x != 0u) return;
    const uint64_t n = __hip_atomic_load(p.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if constexpr (kPhase == 1u) {
        __hip_atomic_store(p.peer_flags, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        (void)p2p_wait_flag(p.local_flags, n, p.spin_limit, p.spin_sleep, p.err);
    }
}

struct P2PRowCopyParams {
    const uint8_t* src;     // bulk recv region (peer's rows)
    uint8_t*       dst;     // local rows (16 B aligned)
    uint64_t       n_vec;   // bytes / 16
    uint32_t*      err;
};

// Local copy of the peer's rows from the fine-grained bulk region into the caller's buffer (legacy-reduce contract: error skip,
// per-wave SYSTEM acquire, no barrier; the separate `k_p2p_bulk_ctl<2>` acks afterwards).
__global__ __launch_bounds__(kBulkThreads) void k_p2p_rows_copy(P2PRowCopyParams q) {
    if (__hip_atomic_load(q.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;
    p2p_acquire_system();
    const uint4*   s      = reinterpret_cast<const uint4*>(q.src);
    uint4*         d      = reinterpret_cast<uint4*>(q.dst);
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.n_vec; v += stride) d[v] = s[v];
}

// ---- [P16-W9] mode 5: direct BAR1 INT8 posted-write fused single-kernel AllReduce + hc_write (MAIN channel) -----------------
//
// MAGNETO_Q4_P2P_PREFILL_MODE=5 (opt-in). Mode 3's INT8 wire blob ([ne x int8 q][ne / 64 x fp16 scale], same quantization groups,
// same bytes as `k_p2p_bulk_pack_i8`) but delivered like the legacy kernels: the kernel itself posts the blob into the PEER's main
// channel slot peer.recv[parity] with plain 8 B / 2 B stores (PCIe posted writes, no SDMA copy, no gate / ready / ack kernels), then
// runs the main-channel handshake (flag[parity][b], seq[b]) and reduces. ONE launch per call, ONE epoch per call: grid =
// state.num_blocks (every block handshakes, also a block with no groups), block = block_threads_for(num_blocks), so seq[b] and the
// data parity advance in lockstep with every other main-channel kernel and mode 5 interleaves freely with modes 0 / 1 / 2 / 3 / 4 and
// the 1wg channel. The bulk channel (recv bulk region, bulk flag / ctrl words, pipe words) is NEVER touched.
//   - Partition: G = ne / 64 groups; block b owns the contiguous groups [g0, g1) = [G b / nb, G (b + 1) / nb) (identical on both
//     ranks), so flag[b] covers exactly what the peer's block b reads, and the stores of a block form contiguous write-combining bursts.
//   - Pack: 8-lane segment `sub` (threadIdx.x >> 3) walks the groups g0 + sub, g0 + sub + num_subs, ...; lane `lane8` owns vector
//     v = 8 g + lane8 (8 elements). `q8_quant8` (the quantizer of mode 3) -> the q word goes to peer.recv[parity] AND to our own
//     `local_send`; lane 0 of the segment also stores the fp16 scale to both. Each thread later re-reads exactly what it wrote
//     (same mapping), the peer's blob comes from our local recv[parity].
//   - Sync: per-wave SYSTEM release + LDS-only barrier (the posted stores are complete), thread 0 posts the peer flag (RELEASE,
//     SYSTEM) and seq[b] = epoch, every wave spins on the local flag + issues its own SYSTEM acquire (p2p_wait_flag). No __syncthreads.
//   - Reduce: per vector exactly the expressions of `k_p2p_bulk_i8_hc_write_fused` (q * sc, fixed rank order, 1x BF16 RNE, then
//     `hcw_apply_y`, which is the `hcw4_*` path for hc == 4) -> h is 0-bit-diff vs mode 3 (either BULK_OPT setting).
// `local_send` (plain VRAM, also the mode-2 / 3 / 4 pack buffer) is only used by kernels / copies on THIS stream (mode 4's `cs` readers
// are done before its last fused kernel, which waits for `copy_done_ev`), so reusing it here is race-free by stream order.
struct P2PHcWi8Params {
    P2PHcWriteParams base;  // MAIN channel pointers (peer_recv / local_recv are the channel bases, parity applied in the kernel)
    uint8_t*         send;  // local_send: this rank's own blob [ne q][ne / 64 fp16 scale] (written here, read back here)
};

template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write_wi8(P2PHcWi8Params q) {
    const P2PHcWriteParams& p = q.base;
    const uint32_t   b      = blockIdx.x;
    const uint64_t   epoch  = p.seq[b] + 1u;  // every wave reads seq[b] before the first barrier
    const uint64_t   parity = epoch & 1u;
    const uint64_t   ne     = p.n_vec * 4u;   // multiple of 64 (hidden % 64 == 0, checked by the host)
    const uint64_t   G      = ne >> 6;
    const uint32_t   nb     = gridDim.x;
    const uint64_t   g0     = (G * b) / nb;
    const uint64_t   g1     = (G * (b + 1u)) / nb;
    const uint32_t   lane8  = threadIdx.x & 7u;
    const uint32_t   sub    = threadIdx.x >> 3;
    const uint32_t   nsubs  = blockDim.x >> 3;

    // ---- 1. quantize + post the blob to peer.recv[parity] (and keep our own copy in local_send) ----
    {
        const uint4* inl  = reinterpret_cast<const uint4*>(p.in);
        uint8_t*     dstp = p.peer_recv + parity * p.slot_bytes;
        uint8_t*     dsts = q.send;
        for (uint64_t g = g0 + sub; g < g1; g += nsubs) {
            const uint64_t v  = g * 8u + lane8;
            const uint4    u0 = inl[2u * v];
            const uint4    u1 = inl[2u * v + 1u];
            uint32_t       sb = 0u;
            const uint2    qw = q8_quant8(u0, u1, sb);
            *reinterpret_cast<uint2*>(dstp + v * 8u) = qw;
            *reinterpret_cast<uint2*>(dsts + v * 8u) = qw;
            if (lane8 == 0u) {
                *reinterpret_cast<uint16_t*>(dstp + ne + g * 2u) = static_cast<uint16_t>(sb);
                *reinterpret_cast<uint16_t*>(dsts + ne + g * 2u) = static_cast<uint16_t>(sb);
            }
        }
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance local epoch ----
    if (threadIdx.x == 0u) {
        uint64_t* flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    // ---- 4. wait on local flags (every wave acquires for itself) ----
    {
        uint64_t* flag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        if (!p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;  // skip the output (no barriers below)
    }

    // ---- 5. dequantize both blobs, fixed-order reduction, h = hc_write(h, y) ----
    const bool     r0    = (p.rank == 0u);
    const uint8_t* sendl = q.send;
    const uint8_t* recvl = p.local_recv + parity * p.slot_bytes;
    for (uint64_t g = g0 + sub; g < g1; g += nsubs) {
        const uint64_t v = g * 8u + lane8;
        float a[8], c[8], y[8];
        q8_dequant8_g(sendl, ne, v, true, a);  // the 8 lanes of a segment share one scale (lane 0 loads, __shfl(.., 0, 8))
        q8_dequant8_g(recvl, ne, v, true, c);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            y[j] = (r0 ? a[j] : c[j]) + (r0 ? c[j] : a[j]);
            if constexpr (kRoundBf16) y[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[j]));
        }
        hcw_apply_y<kHc4, kHidden2048>(p, v, y);
    }
}

// ============================================================================
// Fused AllReduce + hc_write + zero-centered RMSNorm (H == 2048, hc == 4, T <= 16)
// ============================================================================

struct P2PHcNormParams {
    const float*    in;           // local F32 partial [T * 2048]
    uint16_t*       h;            // BF16 [T, 4, 2048], in place
    const float*    inj;          // F32 [T, 4]
    const uint16_t* norm_w;       // BF16 [4 * 2048]
    float*          hn;           // F32 [T, 4, 2048]
    uint32_t*       done;         // optional 64 x u32 hc_ws done[] slice, zeroed by block 0 (nullptr = off)
    uint8_t*        peer_recv;
    const uint8_t*  local_recv;
    uint64_t*       peer_flags;
    uint64_t*       local_flags;
    uint64_t*       seq;
    uint32_t*       err;
    uint64_t        slot_bytes;
    uint64_t        spin_limit;
    uint32_t        spin_sleep;   // MAGNETO_Q4_P2P_SPIN_SLEEP (0 | 1)
    uint32_t        prefetch;     // MAGNETO_Q4_P2P_1WG_PREFETCH (0 | 1): only read by the 1wg kernel
    float           eps;
    uint32_t        rank;
    uint32_t        num_tokens;
    // [P23] L2 warm-up ranges (MAGNETO_Q4_DEC_MHC_P2P_P23; 1wg kernel only): 128 B line-aligned bases + whole-line counts. Zero
    // lines (the value-initialized default) = no warm-up block is ever launched.
    const uint8_t*  warm0;
    uint64_t        warm0_lines;
    const uint8_t*  warm1;
    uint64_t        warm1_lines;
};

// y[0..8) = fixed-order (x_rank0 + x_rank1) of 8 F32 partials [+ 1x BF16 RNE].
template <bool kRoundBf16>
__device__ __forceinline__ float p2p_sum_f32(bool r0, uint32_t lu, uint32_t qu) {
    const float l = __uint_as_float(lu);
    const float q = __uint_as_float(qu);
    float       v = (r0 ? l : q) + (r0 ? q : l);
    if constexpr (kRoundBf16) v = bf16_bits_to_f32(f32_to_bf16_bits_rne(v));
    return v;
}

template <bool kRoundBf16>
__device__ __forceinline__ void p2p_reduce8_f32(bool r0, uint4 l0, uint4 l1, uint4 q0, uint4 q1, float (&y)[8]) {
    y[0] = p2p_sum_f32<kRoundBf16>(r0, l0.x, q0.x);
    y[1] = p2p_sum_f32<kRoundBf16>(r0, l0.y, q0.y);
    y[2] = p2p_sum_f32<kRoundBf16>(r0, l0.z, q0.z);
    y[3] = p2p_sum_f32<kRoundBf16>(r0, l0.w, q0.w);
    y[4] = p2p_sum_f32<kRoundBf16>(r0, l1.x, q1.x);
    y[5] = p2p_sum_f32<kRoundBf16>(r0, l1.y, q1.y);
    y[6] = p2p_sum_f32<kRoundBf16>(r0, l1.z, q1.z);
    y[7] = p2p_sum_f32<kRoundBf16>(r0, l1.w, q1.w);
}

// BF16-wire flavour: `lx` = this rank's partial already RNE-rounded to BF16, `up` = the peer's (BF16 on the wire).
template <bool kRoundBf16>
__device__ __forceinline__ void p2p_add2_bf16(bool r0, uint32_t lw, uint32_t pw, float& o0, float& o1) {
    const float la = bf16_bits_to_f32(lw), lb = bf16_bits_to_f32(lw >> 16);
    const float pa = bf16_bits_to_f32(pw), pb = bf16_bits_to_f32(pw >> 16);
    o0 = (r0 ? la : pa) + (r0 ? pa : la);
    o1 = (r0 ? lb : pb) + (r0 ? pb : lb);
    if constexpr (kRoundBf16) {
        o0 = bf16_bits_to_f32(f32_to_bf16_bits_rne(o0));
        o1 = bf16_bits_to_f32(f32_to_bf16_bits_rne(o1));
    }
}

template <bool kRoundBf16>
__device__ __forceinline__ void p2p_reduce8_wire(bool r0, uint4 lx, uint4 up, float (&y)[8]) {
    p2p_add2_bf16<kRoundBf16>(r0, lx.x, up.x, y[0], y[1]);
    p2p_add2_bf16<kRoundBf16>(r0, lx.y, up.y, y[2], y[3]);
    p2p_add2_bf16<kRoundBf16>(r0, lx.z, up.z, y[4], y[5]);
    p2p_add2_bf16<kRoundBf16>(r0, lx.w, up.w, y[6], y[7]);
}

// Forces the (global-load) value into registers right here (the wave waits for its outstanding loads), via empty asm on
// scalar uint32_t temporaries (a uint4 vector member is not a valid asm lvalue on every ROCm). Pins a prefetch before a barrier.
__device__ __forceinline__ void p2p_pin_u4(uint4& v) {
    uint32_t a = v.x, b = v.y, c = v.z, d = v.w;
    asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
    v = make_uint4(a, b, c, d);
}

// [P23] L2 warm-up block wb (0 .. kP2PL2WarmBlocks - 1) of a 1wg hc_write_norm launch: line li of the concatenated ranges
// [warm0, warm0 + 128 warm0_lines) ++ [warm1, warm1 + 128 warm1_lines) is touched by thread (li mod 256) of block
// (li / 256) mod kP2PL2WarmBlocks: ONE 4 B load per 128 B line (the L2 line), XOR-folded and consumed by an empty asm so the
// loads are not dead. Read-only, no LDS, no barrier, no protocol state: the caller returns right after.
__device__ __forceinline__ void p2p_l2_warm(const P2PHcNormParams& p, uint32_t wb, uint32_t tid) {
    const uint64_t n0   = p.warm0_lines;
    const uint64_t nall = n0 + p.warm1_lines;
    const uint64_t step = uint64_t(kP2PL2WarmBlocks) * kP2P1wgThreads;
    uint32_t       acc  = 0u;
    for (uint64_t li = uint64_t(wb) * kP2P1wgThreads + tid; li < nall; li += step) {
        const uint8_t* a = (li < n0) ? (p.warm0 + li * 128u) : (p.warm1 + (li - n0) * 128u);
        acc ^= *reinterpret_cast<const uint32_t*>(a);
    }
    asm volatile("" : "+v"(acc));
}

// ---- [P18-W4] chunked F32 vec8 (MAGNETO_Q4_P2P_VEC8_CHUNK_P18) --------------------------------------------------------------

// Verbatim copy of 16 B vectors [2 * r.beg, 2 * r.end) (r is in 32 B / 8-element `v` units): posted to the peer.
__device__ __forceinline__ void p2p_push_copy_range_v8(const uint4* inl, uint4* dst, BlockSlice r) {
    for (uint64_t u = 2u * r.beg + threadIdx.x; u < 2u * r.end; u += blockDim.x) dst[u] = inl[u];
}

// F32-wire twin of `k_p2p_allreduce_hc_write_wbf16_chunked` (same protocol / flag bank 2 / epoch rules, see the comment there):
// the block's `k_p2p_allreduce_hc_write_vec8` slice [beg, end) of 8-element vectors is pushed + reduced in kP2PChunks chunks, so the
// PCIe push of chunk c + 1 overlaps the reduce + hc_write of chunk c. The reduce of vector v is `k_p2p_allreduce_hc_write_vec8`
// step 5 expression for expression (p2p_sum_f32 == red4: (r0 ? l : q) + (r0 ? q : l) [+ 1x BF16 RNE], then hcw_apply_y ==
// hc_update_bf16x8 on the same y / inj / h loads), so h is 0-bit-diff vs the vec8 kernel; both ranks stay bit-identical. ONE
// epoch per call (seq[b] advances once, parity alternates exactly like every other main-channel kernel), so it interleaves freely
// with every other main-channel call (and with the wbf16 chunked kernel: same bank, same `>= epoch` rule). Grid: num_blocks,
// Block: block_threads_for(num_blocks). PRIV = 0 (every private array is indexed by unrolled constants).
template <bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write_vec8_chunked(P2PHcChunkParams q) {
    const P2PHcWriteParams& p = q.base;
    const uint32_t   b      = blockIdx.x;
    const uint64_t   epoch  = p.seq[b] + 1u;  // every wave reads seq[b] before the first barrier
    const uint64_t   parity = epoch & 1u;
    const uint64_t   n_vec2 = p.n_vec >> 1;   // 8 elements (two 16 B F32 vectors) per step
    const BlockSlice slice  = block_contiguous_slice(n_vec2, b, gridDim.x);
    const uint64_t   csz    = ((slice.end - slice.beg) + (kP2PChunks - 1u)) / kP2PChunks;
    const bool       r0     = (p.rank == 0u);
    const uint4*     inl    = reinterpret_cast<const uint4*>(p.in);
    uint4*           dst    = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
    const uint4*     recvl  = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes);

    // chunk 0: push, release, signal (+ advance the local epoch)
    p2p_push_copy_range_v8(inl, dst, chunk_range(slice, csz, 0u));
    release_system_then_lds_barrier();
    if (threadIdx.x == 0u) {
        __hip_atomic_store(q.peer_cflags + (uint64_t(b) * kP2PChunks) * kP2PFlagStrideU64, epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    bool ok = true;
    for (uint32_t c = 0u; c < kP2PChunks; ++c) {
        // 1) start the PCIe push of the NEXT chunk (posted writes: no wait here) ...
        if (c + 1u < kP2PChunks) p2p_push_copy_range_v8(inl, dst, chunk_range(slice, csz, c + 1u));
        // 2) ... then wait for the peer's chunk c (acquire per wave) and reduce + hc_write it while the push is in flight.
        if (ok) {
            uint64_t* const flag = q.local_cflags + (uint64_t(b) * kP2PChunks + c) * kP2PFlagStrideU64;
            ok = p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err);
        }
        if (ok) {
            const BlockSlice r = chunk_range(slice, csz, c);
            for (uint64_t v = r.beg + threadIdx.x; v < r.end; v += blockDim.x) {
                float y[8];
                p2p_reduce8_f32<kRoundBf16>(r0, inl[2u * v], inl[2u * v + 1u], recvl[2u * v], recvl[2u * v + 1u], y);
                hcw_apply_y<kHc4, kHidden2048>(p, v, y);
            }
        }
        // 3) release the pushed chunk + signal it.
        if (c + 1u < kP2PChunks) {
            release_system_then_lds_barrier();
            if (threadIdx.x == 0u) {
                __hip_atomic_store(q.peer_cflags + (uint64_t(b) * kP2PChunks + c + 1u) * kP2PFlagStrideU64, epoch,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// 8 elements of hn = (h * inv_rms) * (1 + norm_w): the k_rmsnorm expression, verbatim (no contraction).
__device__ __forceinline__ void p2p_hn8(uint4 hv, uint4 nw, float inv_r, float4& x0, float4& x1) {
    x0 = make_float4((bf16_bits_to_f32(hv.x) * inv_r) * (1.0f + bf16_bits_to_f32(nw.x)),
                     (bf16_bits_to_f32(hv.x >> 16) * inv_r) * (1.0f + bf16_bits_to_f32(nw.x >> 16)),
                     (bf16_bits_to_f32(hv.y) * inv_r) * (1.0f + bf16_bits_to_f32(nw.y)),
                     (bf16_bits_to_f32(hv.y >> 16) * inv_r) * (1.0f + bf16_bits_to_f32(nw.y >> 16)));
    x1 = make_float4((bf16_bits_to_f32(hv.z) * inv_r) * (1.0f + bf16_bits_to_f32(nw.z)),
                     (bf16_bits_to_f32(hv.z >> 16) * inv_r) * (1.0f + bf16_bits_to_f32(nw.z >> 16)),
                     (bf16_bits_to_f32(hv.w) * inv_r) * (1.0f + bf16_bits_to_f32(nw.w)),
                     (bf16_bits_to_f32(hv.w >> 16) * inv_r) * (1.0f + bf16_bits_to_f32(nw.w >> 16)));
}

// Work partition: block b owns the tokens b, b + nb, ... (identical on both ranks => peer flag[b] covers every
// byte this block reads). After the wait there is NO workgroup barrier: one wave owns one (token, stream) unit
// (T * 4 units over the block's waves), so a timed-out wave can simply return.
//
// Unit = 2048 elements of h'[t, s, :]. Lane L owns, for k = 0..7, the 8 contiguous elements 256 k + 8 L .. + 8
// (one 16 B vector per k). In the k_rmsnorm<256> order virtual thread v = 32 w + l (w = wave, l = lane) sums the
// elements 256 k + v, k ascending, with fmaf: element 256 k + 8 L + i belongs to w = L >> 2, l = 8 (L & 3) + i, so
// lane L accumulates its 8 virtual lanes ss[i] in registers. wave32_sum's butterfly is the tree
// (((v0+v1)+(v2+v3))+((v4+v5)+(v6+v7)))  over l & 7, then +(l ^ 8), +(l ^ 16) over the 4 lanes of a group (physical
// xor 1, xor 2) -- reproduced here exactly (IEEE add is commutative, so every lane of the butterfly holds the same
// bits). The 8 wave sums (lane 4 w) are then added in ascending w by every lane. PRIV = 0: every private array is
// indexed by unrolled constants.
template <bool kRoundBf16, bool kWireBf16>
__global__ __launch_bounds__(kP2PMaxThreads) void k_p2p_allreduce_hc_write_norm(P2PHcNormParams p) {
    constexpr uint32_t kPushVecs = kWireBf16 ? 256u : 512u;  // uint4 per token on the wire

    const uint32_t b      = blockIdx.x;
    const uint32_t nb     = gridDim.x;
    const uint64_t epoch  = p.seq[b] + 1u;
    const uint64_t parity = epoch & 1u;

    // ---- 0. optional: zero the caller's 256 B hc_ws done[] slice (block 0, threads 0..63; first, so a later
    //         spin timeout cannot skip it; no barrier, no extra launch) ----
    if (p.done != nullptr && b == 0u && threadIdx.x < 64u) p.done[threadIdx.x] = 0u;

    // ---- 1. push the local partial of this block's tokens -> peer.recv[parity] ----
    {
        const uint4* src = reinterpret_cast<const uint4*>(p.in);
        uint4*       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
        for (uint32_t t = b; t < p.num_tokens; t += nb) {
            for (uint32_t v = threadIdx.x; v < kPushVecs; v += blockDim.x) {
                if constexpr (kWireBf16) {
                    dst[uint64_t(t) * 256u + v] =
                        pack_f32x8_to_bf16(src[uint64_t(t) * 512u + 2u * v], src[uint64_t(t) * 512u + 2u * v + 1u]);
                } else {
                    dst[uint64_t(t) * 512u + v] = src[uint64_t(t) * 512u + v];
                }
            }
        }
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance local epoch ----
    if (threadIdx.x == 0u) {
        uint64_t* flag = p.peer_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[b] = epoch;
    }

    // ---- 4. wait on the local flag (every wave acquires for itself; no barrier follows) ----
    {
        uint64_t* flag = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        if (!p2p_wait_flag(flag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;
    }

    // ---- 5. per (token, stream) unit: reduce + h' = bf16(h + inj * y) + exact RMSNorm + hn ----
    const bool     r0        = (p.rank == 0u);
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t nwaves    = blockDim.x >> 5;
    const uint32_t my_tokens = (p.num_tokens > b) ? ((p.num_tokens - b + nb - 1u) / nb) : 0u;
    const uint4*   inl       = reinterpret_cast<const uint4*>(p.in);
    const uint4*   recvl     = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes);

    for (uint32_t unit = wave; unit < my_tokens * 4u; unit += nwaves) {
        const uint32_t t   = b + (unit >> 2) * nb;
        const uint32_t s   = unit & 3u;
        const uint64_t row = uint64_t(t) * 4u + s;
        const float    g   = p.inj[row];
        uint4* const   hrow = reinterpret_cast<uint4*>(p.h + row * 2048u);

        uint4 hv[8];
        float ss[8];
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) ss[i] = 0.0f;

#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float y[8];
            if constexpr (kWireBf16) {
                const uint64_t li = uint64_t(t) * 512u + 64u * k + 2u * lane;
                const uint4    lx = pack_f32x8_to_bf16(inl[li], inl[li + 1u]);
                const uint4    up = recvl[uint64_t(t) * 256u + 32u * k + lane];
                p2p_reduce8_wire<kRoundBf16>(r0, lx, up, y);
            } else {
                const uint64_t vi = uint64_t(t) * 512u + 64u * k + 2u * lane;
                p2p_reduce8_f32<kRoundBf16>(r0, inl[vi], inl[vi + 1u], recvl[vi], recvl[vi + 1u], y);
            }
            const uint4 hnew = hc_update_bf16x8(hrow[32u * k + lane], g, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            hrow[32u * k + lane] = hnew;
            hv[k]                = hnew;
            const float e0 = bf16_bits_to_f32(hnew.x), e1 = bf16_bits_to_f32(hnew.x >> 16);
            const float e2 = bf16_bits_to_f32(hnew.y), e3 = bf16_bits_to_f32(hnew.y >> 16);
            const float e4 = bf16_bits_to_f32(hnew.z), e5 = bf16_bits_to_f32(hnew.z >> 16);
            const float e6 = bf16_bits_to_f32(hnew.w), e7 = bf16_bits_to_f32(hnew.w >> 16);
            ss[0] = fmaf(e0, e0, ss[0]);
            ss[1] = fmaf(e1, e1, ss[1]);
            ss[2] = fmaf(e2, e2, ss[2]);
            ss[3] = fmaf(e3, e3, ss[3]);
            ss[4] = fmaf(e4, e4, ss[4]);
            ss[5] = fmaf(e5, e5, ss[5]);
            ss[6] = fmaf(e6, e6, ss[6]);
            ss[7] = fmaf(e7, e7, ss[7]);
        }

        // wave32_sum tree over the virtual lanes (in-lane levels xor 1/2/4, cross-lane levels xor 8/16).
        const float a0 = ss[0] + ss[1];
        const float a1 = ss[2] + ss[3];
        const float a2 = ss[4] + ss[5];
        const float a3 = ss[6] + ss[7];
        float       c  = (a0 + a1) + (a2 + a3);
        c += __shfl_xor(c, 1, 32);
        c += __shfl_xor(c, 2, 32);
        // c == the wave sum of virtual wave (lane >> 2): add the 8 wave sums in ascending order.
        float sum = __shfl(c, 0, 32);
        sum += __shfl(c, 4, 32);
        sum += __shfl(c, 8, 32);
        sum += __shfl(c, 12, 32);
        sum += __shfl(c, 16, 32);
        sum += __shfl(c, 20, 32);
        sum += __shfl(c, 24, 32);
        sum += __shfl(c, 28, 32);
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);

        const uint4*  nwp = reinterpret_cast<const uint4*>(p.norm_w + uint64_t(s) * 2048u);
        float4* const hnp = reinterpret_cast<float4*>(p.hn + row * 2048u);
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float4 x0, x1;
            p2p_hn8(hv[k], nwp[32u * k + lane], inv_r, x0, x1);
            hnp[2u * (32u * k + lane)]      = x0;
            hnp[2u * (32u * k + lane) + 1u] = x1;
        }
    }
}

// [P15-W4] 1wg-channel fused AllReduce + hc_write + zero-centered RMSNorm, kWgPerTok (1 | 2 | 4) workgroups per token
// (`P2PHcNormParams` pointers are pre-offset by the host: peer_recv / local_recv -> 1wg recv region, peer_flags /
// local_flags -> flags bank 1, seq -> seq1wg, slot_bytes = kP2P1wgSlotBytes). Grid: (T * kWgPerTok),
// Block: (kP2P1wgThreads).
//
// Block i is 1wg-channel INDEX i: it owns data region i (kP2P1wgTokenBytes at i * kP2P1wgTokenBytes of each parity),
// flag i and seq1wg[i] -- a fixed map, so each index runs the one-block parity protocol on its own (one flag per block,
// no cross-WG traffic) and T / kWgPerTok may vary between calls (graphs captured at different T or mode). Which token /
// streams an index carries is decided per call: token t = i / kWgPerTok, streams s0 .. s0 + kSpw - 1 with
// s0 = (i % kWgPerTok) * kSpw, kSpw = 4 / kWgPerTok. kWgPerTok == 2 (MAGNETO_Q4_P2P_1WG=2, T <= kP2P1wg2MaxTokens)
// splits a token's 4 streams over 2 WGs; EACH WG pushes / reduces the FULL token partial (2x wire bytes per token) so
// it never needs its sibling's flag, and each stream's sum of squares stays inside one WG in the unchanged order ->
// h' and hn are 0-bit-diff vs kWgPerTok == 1. [P16-W7] kWgPerTok == 4 (MAGNETO_Q4_P2P_1WG=4, T <= kP2P1wg4MaxTokens, up to
// 32 indices) gives each WG ONE stream (kSpw == 1: one `inj` scalar, one 4 KiB LDS row, same per-stream reduction order); every WG again pushes the
// full token partial and never waits on a sibling. Thread tid owns the 8 contiguous elements d = 8 tid .. 8 tid + 7 of
// y[t] and of every owned stream h[t, s, :], i.e. exactly the k_hc_norm_w32_x (s, t) block thread mapping, so the
// h' / inv_rms / hn expressions and reduction orders below are that kernel's (and k_rmsnorm<256>'s) verbatim:
//   1. push    : F32 wire: dst[tid], dst[tid + 256] (2 uint4 / thread, every store instruction 512 B contiguous);
//                BF16 wire: dst[tid] = bf16x8(src[2 tid], src[2 tid + 1]) (1 uint4 / thread).
//   2. release : per-wave SYSTEM release + LDS-only barrier.
//   3. signal  : thread 0: peer flag[parity][i] = epoch (RELEASE, SYSTEM), seq1wg[i] = epoch.
//   4. wait    : thread 0 alone polls local flag[parity][i] (relaxed; s_sleep(1) per poll only if
//                MAGNETO_Q4_P2P_SPIN_SLEEP=1) and publishes ok / timeout in LDS; LDS-only barrier; timeout -> the whole
//                block returns (uniform, no barrier follows); else wave 0 issues its SYSTEM acquire directly (lane 0
//                already observed the flag) and waves 1..7 observe (one poll that hits) + acquire
//                (p2p_acquire_observed_flag).
//   5. reduce  : y = x_rank0 + x_rank1 (fixed rank order) [+ 1x BF16 RNE] -- p2p_reduce8_f32 / p2p_reduce8_wire, the
//                expressions of k_p2p_allreduce_hc_write_vec8 / _wbf16.
//   6. hc_write: h'[t, s, d..d+8) = hc_update_bf16x8(h, inj[t, s], y) for the kSpw owned streams (uint4 RMW / thread /
//                stream, in registers) -> stored to h and staged in LDS s_h[s - s0][tid] (kSpw * 4 KiB).
//   7. norm    : LDS-only barrier; per stream s, ss_s = fmaf chain over hs[s][256 k + tid], k = 0..7 ascending (the
//                k_rmsnorm<256> virtual-thread order); wave32 xor butterfly; lane 0 -> s_rms[s][wave]; LDS-only
//                barrier; sum_s = s_rms[s][0] + s_rms[s][1] + ... + s_rms[s][7] (ascending);
//                inv_r_s = 1 / sqrtf(sum_s / 2048 + eps).
//   8. hn      : hn[t, s, d..d+8) = (h' * inv_r_s) * (1 + norm_w[s, d..d+8)) (p2p_hn8 == hc_hn8), 2 float4 / stream.
// Optional done_buf: zeroed first by block 0 threads 0..63 (plain stores; also on a later timeout).
// Zero global atomics on the success path (the timeout path ORs the error word, as every kernel here).
// LDS: kWgPerTok == 1: 16 KiB s_h + 128 B s_rms + 4 B s_ok; kWgPerTok == 2: 8 KiB + 64 B + 4 B; kWgPerTok == 4: 4 KiB + 32 B + 4 B.
// PRIV = 0: every private array is indexed by unrolled constants.
//
// [P18-W4] kShard (MAGNETO_Q4_P2P_1WG_SHARD_P18, kWgPerTok == 2 only, ALL T = 1..16): the two WGs of a token do NOT each push the
// full partial. Index i = 2 t + sub (sub = i & 1) pushes ONLY its half of y_local[t, :] (F32: uint4 [256 sub, 256 sub + 256) = 4 KiB;
// BF16 wire: the 128 thread-packed uint4 of threads [128 sub, 128 sub + 128) = 2 KiB) to the peer's TOKEN region t (byte
// t * kP2P1wgTokenBytes of the parity slot, half at sub * half) -> 1x PCIe wire bytes instead of 2x. Each WG signals ITS flag i;
// both WGs wait for BOTH flags {2 t, 2 t + 1} (so the full 8 KiB token region t has landed), acquire once, then read the whole
// token region (local VRAM / L2) and reduce + RMSNorm their own 2 streams exactly as the non-shard kernel (same expressions,
// same LDS order -> h' / hn 0-bit-diff). Lockstep invariant: seq_shard[2 t] == seq_shard[2 t + 1] on every call. The shard kernel runs
// on its OWN sub-channel (host side: recv shard slots [kP2P1wgShardSlotBytes per parity, region t at t * kP2P1wgTokenBytes], flag
// bank 5, seq line kP2PCtrlSeq1wgShardOffset; the P2PHcNormParams pointers are pre-offset), which only shard calls (always 2 WGs /
// token) ever touch, so the pair always advances together and the sibling's parity equals ours -- whatever legacy 1wg (mode 1 / 2 / 4)
// or main-channel calls are interleaved on the state, with NO `p2p_allreduce_reset` needed.
// Reuse safety: a peer block can only start its call e + 1 after BOTH our flags of e + 1 were posted, and those are posted after
// our call e (kernel boundary) finished reading region t of parity e.
// [P32] kP32 (MAGNETO_Q4_P2P_1WG_OPT_P32, non-shard only): waves 1..7 ALWAYS prefetch h / norm_w (as the P16-W4 prefetch knob) AND the
// per-token `inj` scalars and, F32 wire, this rank's partial of the 8 owned elements, all before the flag-poll barrier (plain loads of
// bytes no peer writes, pinned ahead of the barrier); wave 0 (the poller) keeps its post-acquire loads. Wire protocol, LDS barriers and
// every arithmetic expression are unchanged -> h' / hn 0-bit-diff, interleaves freely with legacy calls.
template <bool kRoundBf16, bool kWireBf16, uint32_t kWgPerTok, bool kShard = false, bool kP32 = false>
__global__ __launch_bounds__(kP2P1wgThreads) void k_p2p_allreduce_hc_write_norm_1wg(P2PHcNormParams p) {
    static_assert(kWgPerTok == 1u || kWgPerTok == 2u || kWgPerTok == 4u, "1wg kernel: 1, 2 or 4 workgroups per token");
    static_assert(!kShard || kWgPerTok == 2u, "1wg shard: exactly 2 workgroups per token");
    static_assert(!(kShard && kP32), "P32 1wg opt: non-shard kernels only");
    constexpr uint32_t kSpw    = kP2PNormHc / kWgPerTok;  // streams per WG: 4 | 2 | 1
    constexpr uint32_t kWaves1 = kP2P1wgThreads / 32u;    // 8
    __shared__ uint4    s_h[kSpw * kP2P1wgThreads];  // kSpw * 4 KiB: h'[t, s0 + s, :] BF16, s-major
    __shared__ float    s_rms[kSpw * kWaves1];
    __shared__ uint32_t s_ok;

    // [P23] trailing L2 warm-up blocks (only launched when the caller set P2PHcWriteNormArgs::l2_warm*): block-uniform exit BEFORE
    // any seq / flag / recv / h access and before every barrier -- the channel blocks [0, T * G) are untouched.
    if (blockIdx.x >= p.num_tokens * kWgPerTok) {
        p2p_l2_warm(p, blockIdx.x - p.num_tokens * kWgPerTok, threadIdx.x);
        return;
    }

    const uint32_t idx    = blockIdx.x;                // 1wg channel index (region / flag / seq1wg)
    const uint32_t t      = idx / kWgPerTok;           // token
    const uint32_t s0     = (idx % kWgPerTok) * kSpw;  // first owned stream (0 when kWgPerTok == 1)
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[idx] + 1u;  // every wave reads seq1wg[idx] before the barrier below
    const uint64_t parity = epoch & 1u;

    // ---- 0. optional: zero the caller's 256 B done[] slice (first, so a later spin timeout cannot skip it) ----
    if (p.done != nullptr && idx == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- 1. push y_local[t, :] (the FULL token, also when kWgPerTok == 2) -> peer 1wg recv[parity][idx] ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;  // F32 [2048] = 512 uint4
    // data region: index i (legacy) | token t (kShard: both WGs of the token share the token's region)
    const uint64_t     reg = kShard ? uint64_t(t) : uint64_t(idx);
    uint4* const       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + reg * kP2P1wgTokenBytes);
    [[maybe_unused]] uint4 lx = make_uint4(0u, 0u, 0u, 0u);  // BF16 wire: this rank's RNE-rounded partial (reused in 5.)
    if constexpr (kWireBf16) {
        lx = pack_f32x8_to_bf16(inl[2u * tid], inl[2u * tid + 1u]);
        if constexpr (kShard) {
            if ((tid >> 7) == (idx & 1u)) dst[tid] = lx;  // threads [128 sub, 128 sub + 128): this WG's half (2 KiB)
        } else {
            dst[tid] = lx;
        }
    } else if constexpr (kShard) {
        const uint32_t u = (idx & 1u) * (kP2P1wgThreads) + tid;  // uint4 [256 sub, 256 sub + 256): this WG's half (4 KiB)
        dst[u]           = inl[u];
    } else {
        dst[tid]                  = inl[tid];
        dst[tid + kP2P1wgThreads] = inl[tid + kP2P1wgThreads];
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 2b. [P16-W4] waves 1..7 prefetch h[t, owned streams, 8 tid ..] and norm_w while wave 0 signals + polls ----
    // h is only ever touched by this block (earlier kernels are complete; the peer writes recv, never h) and norm_w is a
    // constant weight, so the values are valid before the peer flag; the loads are issued AFTER the release fence (whose
    // load wait they would otherwise join) and pinned before the LDS barrier below, so they land while the barrier
    // waits for wave 0's flag. Wave 0 (the poller) loads after its acquire exactly as without the knob (its h load
    // overlaps its recv load there). Same bits either way (plain loads of the same bytes).
    uint4* const hrow =
        reinterpret_cast<uint4*>(p.h + uint64_t(t) * (kP2PNormHc * kP2PNormHidden)) + uint64_t(s0) * 256u + tid;
    const uint4* const nwp = reinterpret_cast<const uint4*>(p.norm_w) + uint64_t(s0) * 256u + tid;
    // [P18-W4] kShard always prefetches (the sharded wait covers two PCIe flags, so waves 1..7 have the longest idle window).
    const bool         pre = (kShard || kP32 || p.prefetch != 0u) && (wave != 0u);  // wave-uniform
    [[maybe_unused]] const bool pre32 = kP32 && pre;  // [P32] also prefetch inj (waves 1..7)
    uint4 hpre[kSpw];
    uint4 nwpre[kSpw];
    [[maybe_unused]] float gpre[kSpw];  // [P32] inj[t, s0 + s]
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hpre[s]  = make_uint4(0u, 0u, 0u, 0u);
        nwpre[s] = make_uint4(0u, 0u, 0u, 0u);
        gpre[s]  = 0.0f;
    }
    if (pre) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) {
            hpre[s]  = hrow[s * 256u];
            nwpre[s] = nwp[s * 256u];
        }
        if constexpr (kP32) {
#pragma unroll
            for (uint32_t s = 0u; s < kSpw; ++s) gpre[s] = p.inj[uint64_t(t) * kP2PNormHc + s0 + s];
        }
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) {
            p2p_pin_u4(hpre[s]);
            p2p_pin_u4(nwpre[s]);
        }
        if constexpr (kP32) {
#pragma unroll
            for (uint32_t s = 0u; s < kSpw; ++s) asm volatile("" : "+v"(gpre[s]));
        }
    }

    // ---- 3. signal peer + advance seq1wg[idx]; 4. thread 0 is the only poller ----
    uint64_t* const lflag = p.local_flags + (parity * kP2P1wgMaxIndices + idx) * kP2PFlagStrideU64;
    [[maybe_unused]] uint64_t* const lflag2 =
        p.local_flags + (parity * kP2P1wgMaxIndices + (idx ^ 1u)) * kP2PFlagStrideU64;  // kShard: the sibling WG's flag
    if (tid == 0u) {
        uint64_t* const pflag = p.peer_flags + (parity * kP2P1wgMaxIndices + idx) * kP2PFlagStrideU64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[idx] = epoch;
        bool ok    = p2p_spin_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err);
        if constexpr (kShard) {  // [P18-W4] the sibling WG's half must have landed too (flag of index idx ^ 1)
            ok = ok && p2p_spin_flag(lflag2, epoch, p.spin_limit, p.spin_sleep, p.err);
        }
        s_ok = ok ? 1u : 0u;
    }
    p2p_lds_barrier();
    if (s_ok == 0u) return;  // block-uniform: timed out (error word set), skip h / hn
    if constexpr (kShard) {
        p2p_acquire_observed_flag2(lflag, lflag2, epoch, wave);  // wave 0: fence only; waves 1..7: observe both + fence
    } else {
        p2p_acquire_observed_flag(lflag, epoch, wave);  // wave 0: fence only; waves 1..7: observe + fence
    }

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements ----
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes + reg * kP2P1wgTokenBytes);
    float        y[8];
    if constexpr (kWireBf16) {
        p2p_reduce8_wire<kRoundBf16>(r0, lx, recvl[tid], y);
    } else {
        const uint4 la = inl[2u * tid];
        const uint4 lb = inl[2u * tid + 1u];
        p2p_reduce8_f32<kRoundBf16>(r0, la, lb, recvl[2u * tid], recvl[2u * tid + 1u], y);
    }

    // ---- 6. h' = bf16(h + inj[t, s] * y) for the kSpw owned streams (registers) -> h, LDS ----
    float g[kSpw];
    if (pre32) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) g[s] = gpre[s];
    } else if constexpr (kSpw == 4u) {
        const float4 g4 = *reinterpret_cast<const float4*>(p.inj + uint64_t(t) * kP2PNormHc);
        g[0] = g4.x;
        g[1] = g4.y;
        g[2] = g4.z;
        g[3] = g4.w;
    } else if constexpr (kSpw == 2u) {
        // s0 is even -> 8 B aligned (inj is 16 B aligned).
        const float2 g2 = *reinterpret_cast<const float2*>(p.inj + uint64_t(t) * kP2PNormHc + s0);
        g[0] = g2.x;
        g[1] = g2.y;
    } else {
        // [P16-W7] kWgPerTok == 4: one owned stream s0 = idx % 4.
        g[0] = p.inj[uint64_t(t) * kP2PNormHc + s0];
    }
    if (!pre) {  // wave 0, or the prefetch knob off: load h here (post-acquire), as before the knob
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) hpre[s] = hrow[s * 256u];
    }
    uint4 hv[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hv[s] = hc_update_bf16x8(hpre[s], g[s], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    }
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hrow[s * 256u]                = hv[s];
        s_h[s * kP2P1wgThreads + tid] = hv[s];
    }
    p2p_lds_barrier();

    // ---- 7. exact zero-centered RMSNorm statistics per stream (k_hc_norm_w32_x / k_rmsnorm<256> order) ----
    const uint16_t* const hs = reinterpret_cast<const uint16_t*>(&s_h[0]);
    float                 ss[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        float a = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf16_bits_to_f32(hs[s * kP2PNormHidden + k * 256u + tid]);
            a             = fmaf(v, v, a);
        }
        ss[s] = p2p_wave32_sum(a);
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) s_rms[s * kWaves1 + wave] = ss[s];
    }
    p2p_lds_barrier();

    // ---- 8. hn = (h' * inv_rms_s) * (1 + norm_w[s]) -> F32 ----
    if (!pre) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) nwpre[s] = nwp[s * 256u];
    }
    float* const hnrw =
        p.hn + uint64_t(t) * (kP2PNormHc * kP2PNormHidden) + uint64_t(s0) * kP2PNormHidden + tid * 8u;
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        float sum = s_rms[s * kWaves1];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves1; ++w) sum += s_rms[s * kWaves1 + w];
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
        float4      x0, x1;
        p2p_hn8(hv[s], nwpre[s], inv_r, x0, x1);
        float* const xp                     = hnrw + s * kP2PNormHidden;
        *reinterpret_cast<float4*>(xp)      = x0;
        *reinterpret_cast<float4*>(xp + 4u) = x1;
    }
}

// ==== [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32: 1 WG / token F32-wire hc_write on the MAIN channel (T = 1..16, H = 2048, hc = 4) ===========
// Replaces k_p2p_allreduce_hc_write_vec8 for small T (route Vec8FastP32). Grid: T workgroups x kP2P1wgThreads (256). Workgroup t owns
// token t: thread tid pushes uint4 tid and tid + 256 of x_local[t, :] (2 x 512 B-contiguous stores per wave) and later reduces +
// hc_writes the 8 contiguous elements 8 tid .. 8 tid + 7 of the 4 streams.
// LOCKSTEP (main-channel protocol of vec8, unchanged): vec8 / chunked / wbf16 / norm kernels launch s.num_blocks blocks, so EVERY
// seq[b], b < num_blocks, advances once per call and all indices share one parity (that alternation is what keeps the peer's call e + 1
// off the recv[parity] region this call still reads). This kernel launches only T <= num_blocks workgroups, so workgroup t takes over
// the indices b = t + j T < num_blocks (thread j, one per index): after the release barrier it posts the peer flag
// flags[parity(b)][b] = seq[b] + 1 (RELEASE, SYSTEM) and advances seq[b]. Only index t carries data (token t at byte t * hidden * 4 of
// recv[parity]); the other indices are pure epoch advances (no reader waits for them; flags are monotone, waits use `>=`).
// Every wave reads seq[t] (and its owned seq) BEFORE the barrier; seq words are written only after it. The set of seq words each
// workgroup reads / writes is disjoint from every other workgroup's.
// Wait: every thread polls flag t (relaxed SYSTEM loads) then each wave issues ONE SYSTEM acquire (vec8's p2p_wait_flag); h rows, `inj`
// and this rank's partial are prefetched before the poll (bytes no peer writes). Timeout: error word set, thread returns (no barrier follows).
// Numerics: p2p_reduce8_f32 (== vec8 red4, the fixed rank order) + hc_update_bf16x8 on the same elements -> 0-bit-diff vs vec8.
// PRIV = 0 (constant-indexed registers), LDS-only barrier (release_system_then_lds_barrier), no extra global_inv.
struct P2PHcWrite1wgP32Params {
    P2PHcWriteParams base;
    uint32_t         num_blocks;  // the state's block count (indices owned: every b < num_blocks)
};

template <bool kRoundBf16>
__global__ __launch_bounds__(kP2P1wgThreads) void k_p2p_allreduce_hc_write_1wg_p32(P2PHcWrite1wgP32Params q) {
    static_assert(kP2P1wgThreads == 256u, "1wg p32: 256 threads x 8 elements = H 2048");
    const P2PHcWriteParams& p = q.base;
    constexpr uint32_t      H = 2048u;
    const uint32_t          t = blockIdx.x;  // token == main-channel index t
    const uint32_t          T = gridDim.x;
    const uint32_t          tid = threadIdx.x;
    const uint64_t          epoch  = p.seq[t] + 1u;
    const uint64_t          parity = epoch & 1u;
    const uint32_t          ob     = t + tid * T;  // owned index of this thread (tid * T <= 255 * 16: no overflow)
    const bool              own    = ob < q.num_blocks;
    const uint64_t          epoch_o = own ? (p.seq[ob] + 1u) : 0u;

    // ---- 1. push x_local[t, :] -> peer.recv[parity] token region t ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;
    {
        uint4* const dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + uint64_t(t) * (H * 4u));
        dst[tid]        = inl[tid];
        dst[tid + 256u] = inl[tid + 256u];
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 3. signal peer + advance every owned seq word (index t included: thread 0 owns b = t) ----
    if (own) {
        __hip_atomic_store(p.peer_flags + ((epoch_o & 1u) * kP2PMaxBlocks + ob) * kP2PFlagStrideU64, epoch_o, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[ob] = epoch_o;
    }

    // ---- 4. prefetch (bytes no peer writes), then wait on flag t ----
    uint4* const hrow = reinterpret_cast<uint4*>(p.h + uint64_t(t) * 4u * H) + tid;  // stream s at + s * 256 uint4
    const uint4  l0   = inl[2u * tid];
    const uint4  l1   = inl[2u * tid + 1u];
    const uint4  h0   = hrow[0u];
    const uint4  h1   = hrow[256u];
    const uint4  h2   = hrow[512u];
    const uint4  h3   = hrow[768u];
    const float4 inj4 = *reinterpret_cast<const float4*>(p.inj + uint64_t(t) * 4u);
    asm volatile("" ::: "memory");  // compiler-only: the prefetch loads stay ahead of the poll loop
    uint64_t* const lflag = p.local_flags + (parity * kP2PMaxBlocks + t) * kP2PFlagStrideU64;
    if (!p2p_wait_flag(lflag, epoch, p.spin_limit, p.spin_sleep, p.err)) return;

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements ----
    const uint4* const recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes + uint64_t(t) * (H * 4u));
    float              y[8];
    p2p_reduce8_f32<kRoundBf16>(p.rank == 0u, l0, l1, recvl[2u * tid], recvl[2u * tid + 1u], y);

    // ---- 6. h' = bf16(h + inj[t, s] * y) for the 4 streams (16 B RMW) ----
    hrow[0u]   = hc_update_bf16x8(h0, inj4.x, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    hrow[256u] = hc_update_bf16x8(h1, inj4.y, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    hrow[512u] = hc_update_bf16x8(h2, inj4.z, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    hrow[768u] = hc_update_bf16x8(h3, inj4.w, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
}

void launch_hc_write_1wg_p32_dispatch(hipStream_t stream, uint32_t num_tokens, const P2PHcWrite1wgP32Params& q, bool round_bf16) {
    if (round_bf16) {
        hipLaunchKernelGGL((k_p2p_allreduce_hc_write_1wg_p32<true>), dim3(num_tokens), dim3(kP2P1wgThreads), 0, stream, q);
    } else {
        hipLaunchKernelGGL((k_p2p_allreduce_hc_write_1wg_p32<false>), dim3(num_tokens), dim3(kP2P1wgThreads), 0, stream, q);
    }
}

// ==== [P31] MAGNETO_Q4_DEC_P2P_MWG_P31: 4 WGs / token (one mHC stream each) fused AllReduce + hc_write + RMSNorm =================
// See the header block in p2p_allreduce.hpp. `P2PHcNormParams` is pre-offset by the host onto the state's `mwg` buffer:
// local_flags / peer_flags = flag words [kP2PMwgIndices] (64 B stride, no parity), seq = local seq words, local_recv / peer_recv =
// the data slots (slot_bytes = kP2PMwgSlotBytes per parity, token region t at t * kP2P1wgTokenBytes).
// Grid: num_tokens * 4 channel blocks (+ kP2PL2WarmBlocks trailing warm-up blocks), Block: kP2P1wgThreads (256).
// Steps 5..8 are the kWgPerTok == 4 (kSpw == 1) body of k_p2p_allreduce_hc_write_norm_1wg VERBATIM (same thread -> element map,
// same expressions, same LDS-staged sum-of-squares order) -> h' / hn 0-bit-diff vs every legacy 1wg / multi-block kernel.
// 4 LDS-only barriers (release, ok publish, h' staged, wave sums), zero global atomics on the success path, no global_inv barrier.
template <bool kRoundBf16, bool kWireBf16>
__global__ __launch_bounds__(kP2P1wgThreads) void k_p2p_allreduce_hc_write_norm_mwg_p31(P2PHcNormParams p) {
    constexpr uint32_t kWaves1 = kP2P1wgThreads / 32u;  // 8
    __shared__ uint4    s_h[kP2P1wgThreads];             // h'[t, j, :] BF16 (4 KiB)
    __shared__ float    s_rms[kWaves1];
    __shared__ uint32_t s_ok;

    // [P23] trailing L2 warm-up blocks: block-uniform exit before any channel / h access and before every barrier.
    if (blockIdx.x >= p.num_tokens * kP2PMwgWgPerTok) {
        p2p_l2_warm(p, blockIdx.x - p.num_tokens * kP2PMwgWgPerTok, threadIdx.x);
        return;
    }

    const uint32_t idx    = blockIdx.x;   // mwg channel index (flag / seq word) = 4 t + j
    const uint32_t t      = idx >> 2;     // token
    const uint32_t j      = idx & 3u;     // owned stream == pushed quarter
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint64_t epoch  = p.seq[idx] + 1u;  // every wave reads seq[idx] before the first barrier
    const uint64_t parity = epoch & 1u;       // == the parity of the 3 sibling WGs (lockstep seq words)

    // ---- 0. optional: zero the caller's 256 B done[] slice (first, so a later spin timeout cannot skip it) ----
    if (p.done != nullptr && idx == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- 1. push quarter j of y_local[t, :] -> the peer's token region t (parity slot) ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;  // F32 [2048] = 512 uint4
    uint4* const       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
    [[maybe_unused]] uint4 lx = make_uint4(0u, 0u, 0u, 0u);  // BF16 wire: this rank's RNE-rounded partial (reused in 5.)
    if constexpr (kWireBf16) {
        lx = pack_f32x8_to_bf16(inl[2u * tid], inl[2u * tid + 1u]);
        if ((tid >> 6) == j) dst[tid] = lx;  // threads [64 j, 64 j + 64): 1 KiB of the 4 KiB BF16 token
    } else if (tid < 128u) {
        const uint32_t u = j * 128u + tid;   // uint4 [128 j, 128 j + 128): 2 KiB of the 8 KiB F32 token
        dst[u]           = inl[u];
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 2b. waves 1..7 prefetch h[t, j, 8 tid ..] and norm_w[j, 8 tid ..] while thread 0 signals + polls (valid before the flag:
    //          only this block ever touches h[t, j, :] in this kernel; norm_w is a constant weight) ----
    uint4* const       hrow = reinterpret_cast<uint4*>(p.h + uint64_t(t) * (kP2PNormHc * kP2PNormHidden)) + uint64_t(j) * 256u + tid;
    const uint4* const nwp  = reinterpret_cast<const uint4*>(p.norm_w) + uint64_t(j) * 256u + tid;
    const bool         pre  = (wave != 0u);  // wave-uniform
    uint4              hpre  = make_uint4(0u, 0u, 0u, 0u);
    uint4              nwpre = make_uint4(0u, 0u, 0u, 0u);
    if (pre) {
        hpre  = *hrow;
        nwpre = *nwp;
        p2p_pin_u4(hpre);
        p2p_pin_u4(nwpre);
    }

    // ---- 3. signal peer flag[idx] + advance seq[idx]; 4. thread 0 polls the 4 flags of token t ----
    uint64_t* const lf = p.local_flags + uint64_t(4u * t) * kP2PFlagStrideU64;
    if (tid == 0u) {
        __hip_atomic_store(p.peer_flags + uint64_t(idx) * kP2PFlagStrideU64, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[idx] = epoch;
        bool ok = true;
#pragma unroll
        for (uint32_t qq = 0u; qq < kP2PMwgWgPerTok; ++qq) {
            ok = ok && p2p_spin_flag(lf + uint64_t(qq) * kP2PFlagStrideU64, epoch, p.spin_limit, p.spin_sleep, p.err);
        }
        s_ok = ok ? 1u : 0u;
    }
    p2p_lds_barrier();
    if (s_ok == 0u) return;  // block-uniform: timed out (error word set), skip h / hn
    if (wave != 0u) {        // waves 1..7 observe the 4 monotone flags themselves (each loop exits on its first poll)
#pragma unroll
        for (uint32_t qq = 0u; qq < kP2PMwgWgPerTok; ++qq) {
            while (__hip_atomic_load(lf + uint64_t(qq) * kP2PFlagStrideU64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
            }
        }
    }
    p2p_acquire_system();  // every wave: one SYSTEM acquire

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements (full token region t) ----
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
    float        y[8];
    if constexpr (kWireBf16) {
        p2p_reduce8_wire<kRoundBf16>(r0, lx, recvl[tid], y);
    } else {
        p2p_reduce8_f32<kRoundBf16>(r0, inl[2u * tid], inl[2u * tid + 1u], recvl[2u * tid], recvl[2u * tid + 1u], y);
    }

    // ---- 6. h' = bf16(h + inj[t, j] * y) -> h, LDS ----
    const float g = p.inj[uint64_t(t) * kP2PNormHc + j];
    if (!pre) hpre = *hrow;  // wave 0: post-acquire load
    const uint4 hv = hc_update_bf16x8(hpre, g, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    *hrow          = hv;
    s_h[tid]       = hv;
    p2p_lds_barrier();

    // ---- 7. exact zero-centered RMSNorm statistics (k_hc_norm_w32_x / k_rmsnorm<256> order) ----
    const uint16_t* const hs = reinterpret_cast<const uint16_t*>(&s_h[0]);
    float                 a  = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = bf16_bits_to_f32(hs[k * 256u + tid]);
        a             = fmaf(v, v, a);
    }
    const float ss = p2p_wave32_sum(a);
    if (lane == 0u) s_rms[wave] = ss;
    p2p_lds_barrier();

    // ---- 8. hn = (h' * inv_rms) * (1 + norm_w[j]) -> F32 ----
    if (!pre) nwpre = *nwp;
    float sum = s_rms[0];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves1; ++w) sum += s_rms[w];
    const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
    float4      x0, x1;
    p2p_hn8(hv, nwpre, inv_r, x0, x1);
    float* const xp = p.hn + uint64_t(t) * (kP2PNormHc * kP2PNormHidden) + uint64_t(j) * kP2PNormHidden + tid * 8u;
    *reinterpret_cast<float4*>(xp)      = x0;
    *reinterpret_cast<float4*>(xp + 4u) = x1;
}

// ==== [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_P31: device side of the 4-chunk pipelined hc_write (mode-4 protocol, F32 / BF16 wire) ======
// Writer-side gate of one chunk: the gate block of `k_p2p_bulk_pack_i8` VERBATIM (one thread; peer's ack of every quarter of the chunk
// for call n - 1, then the peer's mode-2 / 3 ack; SYSTEM acquire on success; the error word on a timeout).
__device__ __forceinline__ void p31_bulk_pipe_gate(const P2PBulkPipeGate& g) {
    const uint64_t n = __hip_atomic_load(const_cast<uint64_t*>(g.pipe_seq), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    bool           ok = true;
    for (uint32_t i = 0u; ok && i < g.nq; ++i) {
        ok = p2p_spin_flag(g.ack_flags + uint64_t(g.q0 + i) * kP2PFlagStrideU64, n - 1u, g.spin_limit, g.spin_sleep, g.err);
    }
    if (ok) {
        const uint64_t mn = __hip_atomic_load(const_cast<uint64_t*>(g.m3_seq), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        ok                = p2p_spin_flag(const_cast<uint64_t*>(g.m3_ack), mn, g.spin_limit, g.spin_sleep, g.err);
    }
    if (ok) p2p_acquire_system();
}

// BF16 wire: k_p2p_bulk_pack's F32 -> BF16 loop (pack_f32x8_to_bf16, the wbf16 kernels' wire bytes) + the chunk gate (block 0 thread 0,
// after its own share; nothing in the block depends on it).
__global__ __launch_bounds__(kBulkThreads) void k_p2p_bulk_pack_bf16_gated_p31(P2PBulkPackParams p) {
    const uint4*   inl    = reinterpret_cast<const uint4*>(p.in);
    uint4*         dst    = reinterpret_cast<uint4*>(p.send);
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.n_vec2; v += stride) {
        dst[v] = pack_f32x8_to_bf16(inl[2u * v], inl[2u * v + 1u]);
    }
    if (p.gate.enable != 0u && blockIdx.x == 0u && threadIdx.x == 0u) p31_bulk_pipe_gate(p.gate);
}

// F32 wire: no pack (the copy engine reads `in` itself) -> a 1-wave gate-only kernel.
__global__ __launch_bounds__(32) void k_p2p_bulk_gate_p31(P2PBulkPackParams p) {
    if (p.gate.enable != 0u && threadIdx.x == 0u) p31_bulk_pipe_gate(p.gate);
}

// The ack / counter / relay tail of `k_p2p_bulk_pipe_i8_hc_write` VERBATIM (call after release_system_then_lds_barrier()).
__device__ __forceinline__ void p31_pipe_ack_relay(const P2PPipeReduceParams& q) {
    const P2PHcWriteParams& p = q.bulk.base;
    if (threadIdx.x != 0u) return;
    const uint32_t old = __hip_atomic_fetch_add(q.arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old != gridDim.x - 1u) return;
    __hip_atomic_store(q.arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t n = __hip_atomic_load(q.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    for (uint32_t i = 0u; i < q.ack_nq; ++i) {
        __hip_atomic_store(q.peer_flags + uint64_t(kP2PChunks + q.ack_q0 + i) * kP2PFlagStrideU64, n, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (q.advance != 0u) __hip_atomic_store(q.seq, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (q.has_next != 0u && __hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
        if (p2p_spin_flag(q.local_flags + uint64_t(q.next_chunk) * kP2PFlagStrideU64, n, p.spin_limit, p.spin_sleep, p.err)) {
            p2p_acquire_system();
        }
    }
}

// Per chunk (grid kPipeBlocks x kPipeThreads): y + h update, then the mode-4 relay tail.
//   kWireBf16: hcw_wbf16_vec8 on (own BF16 pack, peer's BF16 pack) == k_p2p_bulk_hc_write / k_p2p_allreduce_hc_write_wbf16 step 5;
//   F32 wire : p2p_reduce8_f32 on (own F32 partial `in`, peer's F32 partial) + hcw_apply_y == k_p2p_bulk_f32_hc_write / the vec8 kernel.
// Every block arrives (an earlier timeout only skips the reduce work), so the arrival counter always returns to 0.
template <bool kWireBf16, bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kPipeThreads) void k_p2p_bulk_pipe_p31_hc_write(P2PPipeReduceParams q) {
    const P2PHcWriteParams& p = q.bulk.base;
    p2p_acquire_system();
    if (__hip_atomic_load(p.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
        const bool     r0     = (p.rank == 0u);
        const uint64_t n_vec2 = p.n_vec >> 1;
        const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
        const uint4*   recvl  = reinterpret_cast<const uint4*>(p.local_recv);
        if constexpr (kWireBf16) {
            const uint4* sendl = reinterpret_cast<const uint4*>(q.bulk.send);
            for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += stride) {
                hcw_wbf16_vec8<kRoundBf16, kHc4, kHidden2048>(p, r0, v, sendl[v], recvl[v]);
            }
        } else {
            const uint4* inl = reinterpret_cast<const uint4*>(p.in);
            for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < n_vec2; v += stride) {
                float y[8];
                p2p_reduce8_f32<kRoundBf16>(r0, inl[2u * v], inl[2u * v + 1u], recvl[2u * v], recvl[2u * v + 1u], y);
                hcw_apply_y<kHc4, kHidden2048>(p, v, y);
            }
        }
    }
    release_system_then_lds_barrier();  // uniform: every wave of every block gets here
    p31_pipe_ack_relay(q);
}

// [P20-W4] Per-wave acquire after thread 0 observed flag f0 >= e0 (and, kTwo, f1 >= e1) and published it through an LDS-only
// barrier: wave 0 issues its SYSTEM acquire fence directly (its lane 0's relaxed reads precede this point in program order); waves
// 1..15 first observe the monotone flag(s) themselves (each loop exits on its first poll by coherence), then fence -- exactly
// `p2p_acquire_observed_flag` / `_flag2`, with one epoch per flag (the two indices of a wide G = 2 block may sit at different epochs).
template <bool kTwo>
__device__ __forceinline__ void p2p_acquire_observed_flags_p20(uint64_t* f0, uint64_t e0, uint64_t* f1, uint64_t e1, uint32_t wave) {
    if (wave != 0u) {
        while (__hip_atomic_load(f0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < e0) {
        }
        if constexpr (kTwo) {
            while (__hip_atomic_load(f1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < e1) {
            }
        }
    }
    if constexpr (!kTwo) {
        (void)f1;
        (void)e1;
    }
    p2p_acquire_system();
}

// [P20-W4] MAGNETO_Q4_P2P_1WG_WIDE_P20: 1wg-channel fused AllReduce + hc_write + zero-centered RMSNorm with ONE 512-thread block per
// token (`P2PHcNormParams` pre-offset by the host exactly like the legacy non-shard 1wg kernel: recv / flags bank 1 / seq1wg,
// slot_bytes = kP2P1wgSlotBytes). Grid: (T), Block: (kP2P1wgWideThreads = 512 = two 256-thread HALVES).
//
// Channel accounting == the legacy kernel with G = kIdxPerTok WGs / token, index for index: block t owns indices i0 = G t .. G t + G - 1;
// e_j = seq1wg[i0 + j] + 1 (every wave reads them at kernel start, before the release fence below), the data travels in region i0
// (parity of e_0), thread 0 posts peer flag[parity(e_j)][i0 + j] = e_j (RELEASE, SYSTEM) and seq1wg[i0 + j] = e_j for EVERY j, then is
// the only poller of every local flag[parity(e_j)][i0 + j] >= e_j. Each index therefore keeps its one-block parity protocol (region
// i0 + 1 is unused: nobody pushes or reads it), so wide / legacy 1wg (modes 1 / 2 / 4) / shard / main-channel calls interleave on a live
// state with no reset, and both ranks (same knob) run the same kernel.
//
// Thread tid: half h = tid >> 8 owns streams s0 = 2 h, 2 h + 1; ltid = tid & 255 owns the 8 contiguous elements d = 8 ltid .. + 7 of
// y[t] and of both owned streams. Half h is the legacy mode-2 sub-WG h VERBATIM (same push-free reduce expressions, same hc_update, same
// LDS order: per stream an fmaf chain over hs[s][256 k + ltid], k = 0..7 ascending; p2p_wave32_sum; the 8 wave sums of THAT half added
// in ascending order), so h' / hn are 0-bit-diff vs the 1 / 2 / 4 WG kernels and the multi-block kernel, and the per-token tree does
// not depend on T.
//   1. push    : F32 wire: dst[tid] = src[tid] (512 x 16 B = the full 8 KiB token, one store per thread, consecutive lanes ->
//                consecutive 16 B BAR addresses); BF16 wire: every thread packs lx = bf16x8(src[2 ltid], src[2 ltid + 1]) (reused in
//                step 5), the half whose quarter it is ((ltid >> 7) == h) posts dst[ltid] = lx (4 KiB, 16 B stores).
//   2. release : per-wave SYSTEM release + LDS-only barrier (all 16 waves).
//   3. signal  : thread 0 posts the G peer flags + seq1wg words; 4. wait: thread 0 polls the G local flags, publishes ok in LDS;
//                LDS-only barrier; timeout -> the whole block returns (uniform); else every wave acquires (above).
//   5-8.       : reduce, h' = bf16(h + inj * y) for the 2 owned streams (registers) -> h and LDS s_h[s0 + s][ltid], LDS barrier,
//                per-stream sum of squares -> s_rms[s][wave & 7], LDS barrier, inv_rms, hn = (h' * inv_r) * (1 + norm_w).
// Optional done_buf zeroed first by block 0 threads 0..63. LDS: 16 KiB s_h + 128 B s_rms + 4 B. PRIV = 0: every private array
// (y, g, hv, hpre, nwpre, ss) is indexed by unrolled constants; the half only enters through pointer / LDS offsets.
template <bool kRoundBf16, bool kWireBf16, uint32_t kIdxPerTok>
__global__ __launch_bounds__(kP2P1wgWideThreads) void k_p2p_allreduce_hc_write_norm_1wg_wide(P2PHcNormParams p) {
    static_assert(kIdxPerTok == 1u || kIdxPerTok == 2u, "1wg wide: 1 or 2 legacy channel indices per token");
    static_assert(kP2P1wgWideThreads == 2u * kP2P1wgThreads && kP2PNormHc == 4u && kP2PNormHidden == 8u * kP2P1wgThreads,
                  "1wg wide: two 256-thread halves x 2 streams, 8 elements of H = 2048 per thread");
    constexpr uint32_t kSpw    = 2u;                     // streams per half
    constexpr uint32_t kWaves1 = kP2P1wgThreads / 32u;   // 8 waves per half
    __shared__ uint4    s_h[kP2PNormHc * kP2P1wgThreads];  // 16 KiB: h'[t, s, :] BF16, s-major (all 4 streams)
    __shared__ float    s_rms[kP2PNormHc * kWaves1];       // per (stream, wave-of-half) sum of squares
    __shared__ uint32_t s_ok;
    static_assert(sizeof(uint4) * kP2PNormHc * kP2P1wgThreads + sizeof(float) * kP2PNormHc * kWaves1 + sizeof(uint32_t) <= 65536u,
                  "1wg wide: static LDS must fit the 64 KiB of a gfx1201 workgroup");

    const uint32_t t    = blockIdx.x;                      // token
    const uint32_t i0   = t * kIdxPerTok;                  // first owned 1wg channel index (data region i0)
    const uint32_t tid  = threadIdx.x;
    const uint32_t hsel = tid >> 8;                        // half: 0 | 1
    const uint32_t ltid = tid & (kP2P1wgThreads - 1u);     // thread within the half (the legacy `tid`)
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;                        // 0..15 (wave 0 = thread 0's wave = the poller)
    const uint32_t wh   = wave & (kWaves1 - 1u);           // wave within the half (the legacy `wave`)
    const uint32_t s0   = hsel * kSpw;                     // first owned stream
    // Every wave reads its epochs BEFORE the release fence (thread 0 overwrites seq1wg after the barrier).
    const uint64_t e0   = p.seq[i0] + 1u;
    uint64_t       e1   = 0u;
    if constexpr (kIdxPerTok == 2u) e1 = p.seq[i0 + 1u] + 1u;
    const uint64_t par0 = e0 & 1u;
    const uint64_t par1 = e1 & 1u;
    uint64_t* const lflag0 = p.local_flags + (par0 * kP2P1wgMaxIndices + i0) * kP2PFlagStrideU64;
    uint64_t* const lflag1 =
        (kIdxPerTok == 2u) ? p.local_flags + (par1 * kP2P1wgMaxIndices + i0 + 1u) * kP2PFlagStrideU64 : lflag0;

    // ---- 0. optional: zero the caller's 256 B done[] slice (first, so a later spin timeout cannot skip it) ----
    if (p.done != nullptr && t == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- 1. push y_local[t, :] ONCE (both halves share the stores) -> peer 1wg recv[par0][region i0] ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;  // F32 [2048] = 512 uint4
    uint4* const       dst = reinterpret_cast<uint4*>(p.peer_recv + par0 * p.slot_bytes + uint64_t(i0) * kP2P1wgTokenBytes);
    [[maybe_unused]] uint4 lx = make_uint4(0u, 0u, 0u, 0u);  // BF16 wire: this rank's RNE-rounded partial (reused in 5.)
    if constexpr (kWireBf16) {
        lx = pack_f32x8_to_bf16(inl[2u * ltid], inl[2u * ltid + 1u]);
        if ((ltid >> 7) == hsel) dst[ltid] = lx;  // half 0: quarter-vectors [0, 128), half 1: [128, 256) -> 4 KiB, once
    } else {
        dst[tid] = inl[tid];                       // 512 x 16 B = the full F32 token, once
    }

    // ---- 2. release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 2b. waves 1..15 prefetch h[t, owned streams, 8 ltid ..] and norm_w while wave 0 signals + polls (MAGNETO_Q4_P2P_1WG_PREFETCH,
    //          same contract as the legacy kernel: plain loads of the same bytes, pinned before the LDS barrier) ----
    uint4* const hrow =
        reinterpret_cast<uint4*>(p.h + uint64_t(t) * (kP2PNormHc * kP2PNormHidden)) + uint64_t(s0) * 256u + ltid;
    const uint4* const nwp = reinterpret_cast<const uint4*>(p.norm_w) + uint64_t(s0) * 256u + ltid;
    const bool         pre = (p.prefetch != 0u) && (wave != 0u);  // wave-uniform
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
            p2p_pin_u4(hpre[s]);
            p2p_pin_u4(nwpre[s]);
        }
    }

    // ---- 3. signal every owned index + advance its seq1wg word; 4. thread 0 is the only poller ----
    if (tid == 0u) {
        __hip_atomic_store(p.peer_flags + (par0 * kP2P1wgMaxIndices + i0) * kP2PFlagStrideU64, e0, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[i0] = e0;
        if constexpr (kIdxPerTok == 2u) {
            __hip_atomic_store(p.peer_flags + (par1 * kP2P1wgMaxIndices + i0 + 1u) * kP2PFlagStrideU64, e1, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            p.seq[i0 + 1u] = e1;
        }
        bool ok = p2p_spin_flag(lflag0, e0, p.spin_limit, p.spin_sleep, p.err);
        if constexpr (kIdxPerTok == 2u) ok = ok && p2p_spin_flag(lflag1, e1, p.spin_limit, p.spin_sleep, p.err);
        s_ok = ok ? 1u : 0u;
    }
    p2p_lds_barrier();
    if (s_ok == 0u) return;  // block-uniform: timed out (error word set), skip h / hn
    p2p_acquire_observed_flags_p20<kIdxPerTok == 2u>(lflag0, e0, lflag1, e1, wave);

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements (both halves: same elements, same bits) ----
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + par0 * p.slot_bytes + uint64_t(i0) * kP2P1wgTokenBytes);
    float        y[8];
    if constexpr (kWireBf16) {
        p2p_reduce8_wire<kRoundBf16>(r0, lx, recvl[ltid], y);
    } else {
        p2p_reduce8_f32<kRoundBf16>(r0, inl[2u * ltid], inl[2u * ltid + 1u], recvl[2u * ltid], recvl[2u * ltid + 1u], y);
    }

    // ---- 6. h' = bf16(h + inj[t, s] * y) for the 2 owned streams (registers) -> h, LDS ----
    float g[kSpw];
    {
        // s0 is even -> 8 B aligned (inj is 16 B aligned).
        const float2 g2 = *reinterpret_cast<const float2*>(p.inj + uint64_t(t) * kP2PNormHc + s0);
        g[0] = g2.x;
        g[1] = g2.y;
    }
    if (!pre) {  // wave 0, or the prefetch knob off: load h here (post-acquire)
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) hpre[s] = hrow[s * 256u];
    }
    uint4 hv[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hv[s] = hc_update_bf16x8(hpre[s], g[s], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    }
    uint4* const sh_row = &s_h[uint64_t(s0) * kP2P1wgThreads + ltid];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hrow[s * 256u]             = hv[s];
        sh_row[s * kP2P1wgThreads] = hv[s];
    }
    p2p_lds_barrier();

    // ---- 7. exact zero-centered RMSNorm statistics per owned stream (k_hc_norm_w32_x / k_rmsnorm<256> order, per half) ----
    const uint16_t* const hs = reinterpret_cast<const uint16_t*>(&s_h[0]) + uint64_t(s0) * kP2PNormHidden;
    float                 ss[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        float a = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf16_bits_to_f32(hs[s * kP2PNormHidden + k * 256u + ltid]);
            a             = fmaf(v, v, a);
        }
        ss[s] = p2p_wave32_sum(a);
    }
    float* const rms_row = &s_rms[s0 * kWaves1];
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) rms_row[s * kWaves1 + wh] = ss[s];
    }
    p2p_lds_barrier();

    // ---- 8. hn = (h' * inv_rms_s) * (1 + norm_w[s]) -> F32 ----
    if (!pre) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) nwpre[s] = nwp[s * 256u];
    }
    float* const hnrw =
        p.hn + uint64_t(t) * (kP2PNormHc * kP2PNormHidden) + uint64_t(s0) * kP2PNormHidden + ltid * 8u;
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        float sum = rms_row[s * kWaves1];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves1; ++w) sum += rms_row[s * kWaves1 + w];
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
        float4      x0, x1;
        p2p_hn8(hv[s], nwpre[s], inv_r, x0, x1);
        float* const xp                     = hnrw + s * kP2PNormHidden;
        *reinterpret_cast<float4*>(xp)      = x0;
        *reinterpret_cast<float4*>(xp + 4u) = x1;
    }
}

// [P20-W4] Grid = num_tokens x kP2P1wgWideThreads; idx_per_tok = the legacy G (1 | 2) whose channel indices the blocks own.
void launch_hc_norm_1wg_wide_dispatch(hipStream_t stream, uint32_t num_tokens, uint32_t idx_per_tok, const P2PHcNormParams& prm,
                                      bool round_bf16, bool wire_bf16) {
#define Q4_P2P_HNW(R, W, G)                                                                                     \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg_wide<R, W, G>), dim3(num_tokens),                     \
                       dim3(kP2P1wgWideThreads), 0, stream, prm)
    if (idx_per_tok == 2u) {
        if (round_bf16) {
            if (wire_bf16) Q4_P2P_HNW(true, true, 2u);
            else           Q4_P2P_HNW(true, false, 2u);
        } else {
            if (wire_bf16) Q4_P2P_HNW(false, true, 2u);
            else           Q4_P2P_HNW(false, false, 2u);
        }
        return;
    }
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_HNW(true, true, 1u);
        else           Q4_P2P_HNW(true, false, 1u);
    } else {
        if (wire_bf16) Q4_P2P_HNW(false, true, 1u);
        else           Q4_P2P_HNW(false, false, 1u);
    }
#undef Q4_P2P_HNW
}

// [P25] MAGNETO_P2P_HC_NORM_P25 (default 1; "0" disables): lower-latency 2-WG/token x 512-thread fused AllReduce + hc_write +
// zero-centered RMSNorm on the dedicated shard sub-channel (kP2P1wgShardRecvOffset, flags bank 5, seq1wg_shard, grid = 2 * T,
// T = 1..16 -> 2..32 WGs x 16 waves = 32..512 waves, 100% co-resident on 64 CUs, clear of the 2048-wave stall).
//   * Single-copy push: ONLY block `sub = idx & 1 == 0` pushes the full token ONCE (512 x 16 B coalesced uint4 stores for F32
//     wire, 256 x 16 B for BF16 wire) and posts ONE peer flag (`2 * t`), halving PCIe bandwidth vs legacy G = 2 and halving
//     flag waits vs P18 shard (1 flag instead of 2).
//   * 4x finer stream parallelism vs legacy G = 1 at T = 5..16: each 256-thread half owns ONE stream (`st = sub * 2 + hsel`,
//     kSpw = 1, 8.1 KiB LDS), and waves 1..15 prefetch `h`, `norm_w`, and `inl` into registers while wave 0 polls the local flag.
//   * Strict SYSTEM-scope release/acquire pairing (`__HIP_MEMORY_SCOPE_SYSTEM`), LDS-only workgroup barriers, exact fixed-order
//     FP32 reduction + `hc_update_bf16x8` + `k_rmsnorm<256>` order -> 0-bit-diff vs legacy 1wg and multi-block kernels, PRIV = 0.
template <bool kRoundBf16, bool kWireBf16>
__global__ __launch_bounds__(kP2P1wgWideThreads) void k_p2p_allreduce_hc_write_norm_1wg_p25(P2PHcNormParams p) {
    static_assert(kP2P1wgWideThreads == 2u * kP2P1wgThreads && kP2PNormHc == 4u && kP2PNormHidden == 8u * kP2P1wgThreads,
                  "1wg p25: two 256-thread halves x 1 stream each, 8 elements of H = 2048 per thread");
    constexpr uint32_t kWaves1 = kP2P1wgThreads / 32u;  // 8 waves per half
    __shared__ uint4    s_h[2u * kP2P1wgThreads];       // 8,192 B: h'[t, 2*sub + hsel, :] BF16
    __shared__ float    s_rms[2u * kWaves1];            //    64 B: per-(half, wave-of-half) sum of squares
    __shared__ uint64_t s_epoch;
    __shared__ uint32_t s_ok;

    const uint32_t idx    = blockIdx.x;                  // shard sub-channel index: 2 * t + sub
    const uint32_t t      = idx >> 1;                    // token 0 .. T - 1
    const uint32_t sub    = idx & 1u;                    // 0 = pusher + streams {0, 1}; 1 = receiver + streams {2, 3}
    const uint32_t tid    = threadIdx.x;
    const uint32_t hsel   = tid >> 8;                    // half 0 | 1
    const uint32_t ltid   = tid & (kP2P1wgThreads - 1u);
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;                    // 0..15 (wave 0 = poller)
    const uint32_t wh     = wave & (kWaves1 - 1u);       // 0..7 (wave within the half)
    const uint32_t st     = sub * 2u + hsel;             // the ONE owned stream (0..3)
    // Only waves that actually push into peer_recv (data-dependent on parity -> completed before s_wait_storecnt 0 in
    // release_system_then_lds_barrier) and tid == 0 ever read p.seq[idx]. All other waves (sub == 1 waves 1..15 and
    // sub == 0 kWireBf16 non-pushing waves 4..11) never read p.seq[idx] and receive epoch via s_epoch after p2p_lds_barrier
    // -> WAR race on p.seq[idx] is impossible for every wave in both F32 and BF16 wire modes.
    const bool     does_push = (sub == 0u) && (!kWireBf16 || ((ltid >> 7) == hsel));
    uint64_t       epoch     = (does_push || tid == 0u) ? (p.seq[idx] + 1u) : 0u;
    uint64_t       parity    = epoch & 1u;

    // ---- 0. optional: zero the caller's 256 B done[] slice ----
    if (p.done != nullptr && idx == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- 1. single-copy coalesced uint4 push (sub == 0 ONLY) ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;
    [[maybe_unused]] uint4 lx = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kWireBf16) {
        lx = pack_f32x8_to_bf16(inl[2u * ltid], inl[2u * ltid + 1u]);
        if (does_push) {
            uint4* const dst =
                reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
            dst[ltid] = lx;  // 256 x 16 B = 4 KiB pushed once
        }
    } else if (does_push) {
        uint4* const dst =
            reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
        dst[tid] = inl[tid];  // 512 x 16 B = 8 KiB pushed once
    }

    // ---- 2. release (system scope) + LDS-only barrier (sub == 0 ONLY) ----
    if (sub == 0u) release_system_then_lds_barrier();

    // ---- 2b. waves 1..15 prefetch h, norm_w, and (F32 wire) local partial into registers during PCIe RTT ----
    uint4* const hrow =
        reinterpret_cast<uint4*>(p.h + uint64_t(t) * (kP2PNormHc * kP2PNormHidden)) + uint64_t(st) * 256u + ltid;
    const uint4* const nwp   = reinterpret_cast<const uint4*>(p.norm_w) + uint64_t(st) * 256u + ltid;
    uint4              hpre  = make_uint4(0u, 0u, 0u, 0u);
    uint4              nwpre = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint4 l0 = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint4 l1 = make_uint4(0u, 0u, 0u, 0u);
    if (wave != 0u) {  // wave-uniform: wave 0 signals/polls without waiting on these loads
        hpre  = *hrow;
        nwpre = *nwp;
        if constexpr (!kWireBf16) {
            l0 = inl[2u * ltid];
            l1 = inl[2u * ltid + 1u];
            p2p_pin_u4(l0);
            p2p_pin_u4(l1);
        }
        p2p_pin_u4(hpre);
        p2p_pin_u4(nwpre);
    }

    // ---- 3. sub == 0 signals ONE peer flag (index 2 * t); 4. thread 0 polls ONE local flag ----
    const uint32_t fidx = t * 2u;
    if (tid == 0u) {
        if (sub == 0u) {
            uint64_t* const pflag = p.peer_flags + (parity * kP2P1wgMaxIndices + fidx) * kP2PFlagStrideU64;
            __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        s_epoch    = epoch;  // broadcast to all waves via LDS across p2p_lds_barrier
        p.seq[idx] = epoch;  // pushing waves finished via release_system_then_lds_barrier; non-pushing waves never read p.seq
        uint64_t* const lflag0 = p.local_flags + (parity * kP2P1wgMaxIndices + fidx) * kP2PFlagStrideU64;
        s_ok = p2p_spin_flag(lflag0, epoch, p.spin_limit, p.spin_sleep, p.err) ? 1u : 0u;
    }
    p2p_lds_barrier();
    if (s_ok == 0u) return;  // block-uniform: spin timeout (error word set), skip h / hn
    epoch  = s_epoch;
    parity = epoch & 1u;
    uint64_t* const lflag = p.local_flags + (parity * kP2P1wgMaxIndices + fidx) * kP2PFlagStrideU64;
    p2p_acquire_observed_flag(lflag, epoch, wave);  // wave 0: fence only; waves 1..15: observe 1 flag + fence

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements ----
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
    float        y[8];
    if constexpr (kWireBf16) {
        p2p_reduce8_wire<kRoundBf16>(r0, lx, recvl[ltid], y);
    } else {
        if (wave == 0u) {
            l0 = inl[2u * ltid];
            l1 = inl[2u * ltid + 1u];
        }
        p2p_reduce8_f32<kRoundBf16>(r0, l0, l1, recvl[2u * ltid], recvl[2u * ltid + 1u], y);
    }

    // ---- 6. h' = bf16(h + inj[t, st] * y) for the ONE owned stream -> h, LDS ----
    const float g = p.inj[uint64_t(t) * kP2PNormHc + st];
    if (wave == 0u) hpre = *hrow;
    const uint4 hv = hc_update_bf16x8(hpre, g, y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    *hrow                                = hv;
    s_h[hsel * kP2P1wgThreads + ltid]    = hv;
    p2p_lds_barrier();

    // ---- 7. exact zero-centered RMSNorm statistics for stream st (k_rmsnorm<256> order) ----
    const uint16_t* const hs = reinterpret_cast<const uint16_t*>(&s_h[hsel * kP2P1wgThreads]);
    float                 a  = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = bf16_bits_to_f32(hs[k * 256u + ltid]);
        a             = fmaf(v, v, a);
    }
    const float ss = p2p_wave32_sum(a);
    if (lane == 0u) s_rms[hsel * kWaves1 + wh] = ss;
    p2p_lds_barrier();

    // ---- 8. hn = (h' * inv_rms_st) * (1 + norm_w[st]) -> F32 ----
    if (wave == 0u) nwpre = *nwp;
    float sum = s_rms[hsel * kWaves1];
#pragma unroll
    for (uint32_t w = 1u; w < kWaves1; ++w) sum += s_rms[hsel * kWaves1 + w];
    const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
    float4      x0, x1;
    p2p_hn8(hv, nwpre, inv_r, x0, x1);
    float* const xp =
        p.hn + uint64_t(t) * (kP2PNormHc * kP2PNormHidden) + uint64_t(st) * kP2PNormHidden + ltid * 8u;
    *reinterpret_cast<float4*>(xp)      = x0;
    *reinterpret_cast<float4*>(xp + 4u) = x1;
}

void launch_hc_norm_1wg_p25_dispatch(hipStream_t stream, uint32_t num_tokens, const P2PHcNormParams& prm, bool round_bf16,
                                     bool wire_bf16) {
#define Q4_P2P_HNP25(R, W)                                                                                        \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg_p25<R, W>), dim3(num_tokens * 2u),                      \
                       dim3(kP2P1wgWideThreads), 0, stream, prm)
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_HNP25(true, true);
        else           Q4_P2P_HNP25(true, false);
    } else {
        if (wire_bf16) Q4_P2P_HNP25(false, true);
        else           Q4_P2P_HNP25(false, false);
    }
#undef Q4_P2P_HNP25
}

// [P29] Wave-private LDS hand-off: a region written and read by ONE wave only (DS ops of one wave execute in order). Wavefront-scope
// compiler fences on both sides + wave_barrier: no s_barrier, no global_inv (the qwen4_mhc.hip `q4_wave_lds_fence` pattern).
__device__ __forceinline__ void p2p_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#endif
}

// =====================================================================================================================
// [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 (default 1; exactly "0" = the legacy k_p2p_allreduce_hc_write_norm_1wg<R, W, 2, true>): a
// barrier-lean twin of the [P18-W4] 1wg SHARD kernel (2 WGs / token x 256 threads, T = 1..16, H = 2048, hc = 4; same grid incl. the
// [P23] trailing L2 warm-up blocks; `P2PHcNormParams` pre-offset to the shard sub-channel by the host exactly as for legacy).
// WIRE PROTOCOL == legacy shard, byte for byte: same sub-channel (shard data slots, flag bank 5, seq line), same half pushed by the
// same threads with the same 16 B stores, same flag index / epoch / parity, same seq advance, SYSTEM release before the signal and
// SYSTEM acquire after the wait. So a P29 rank interoperates with a legacy rank call by call, and P29 / legacy calls interleave on
// one live state with no reset (the knob is still meant to be identical on both ranks: same process env).
// Workgroup barriers: 2 (legacy: 4).
//   B1 release_system_then_lds_barrier(): KEPT (protocol: every wave's posted writes complete before thread 0 signals).
//   -- thread-0 poll + s_ok publish barrier: REMOVED. Every wave polls BOTH local flags itself (relaxed SYSTEM loads, p2p_spin_flag:
//      identical spin_limit / spin_sleep semantics) and issues its own SYSTEM acquire (== p2p_wait_flag, as the multi-block kernel).
//      The flags are monotone, so a value >= epoch seen by one wave is seen by every later poll (coherence): in production
//      (spin_limit = 0) all waves succeed. A bounded-spin timeout of ANY wave (error word set by that wave) is published at B2
//      (s_wok) and the whole block then skips its h / hn stores (block-uniform, every wave still reaches B2: no divergent return
//      before a barrier). The h' global store is therefore issued after B2 (h is read-modify-written by this block only).
//   -- s_h staging barrier: REMOVED by a thread -> data PERMUTATION. The k_rmsnorm<256> / k_hc_norm_w32_x order needs, per stream,
//      virtual thread v = 32 w + l to run the fmaf chain over elements 256 k + v (k = 0..7 ascending), the wave32 xor 1, 2, 4, 8, 16
//      butterfly over l, then the 8 wave sums added in ascending w. Legacy thread tid owns elements 8 tid .. 8 tid + 7, so element
//      256 k + v lives in PHYSICAL wave k: every chain crosses all 8 waves (=> LDS transpose + barrier). Here wave w, lane
//      L = 4 kq + jq owns the 16 B vector u = 32 kq + 4 w + jq, i.e. elements 8 u + i = 256 kq + 32 w + 8 jq + i (i < 8): wave w
//      owns exactly the 256 elements of VIRTUAL wave w (all 8 k), so the transpose is WAVE-PRIVATE: lane L stores its h' vector at
//      uint4 slot L of its wave's LDS row (BF16 index 8 L + i = 32 kq + 8 jq + i), p2p_wave_lds_fence orders the wave's own DS ops,
//      and lane l' reads BF16 index 32 k + l' == element 256 k + 32 w + l' == legacy virtual thread v = 32 w + l' at chain step k.
//      Same element set, same fmaf order, same butterfly lanes => the same per-wave sums, bit for bit.
//   B2 p2p_lds_barrier(): publishes s_rms (+ s_wok); the 8 wave sums are added ascending from s_rms[s][0] (== legacy); inv_rms and
//      hn verbatim.
// Element-wise math = the legacy expressions on the same elements (p2p_reduce8_f32 / p2p_reduce8_wire in the fixed rank order,
// hc_update_bf16x8, p2p_hn8) => h' / hn are 0-bit-diff vs legacy and rank0 == rank1 bit-exact. Every wave prefetches its h rows,
// norm_w and its local partial right after B1 (plain loads of bytes no peer writes; a compiler-only memory clobber keeps them ahead
// of the poll loop), so only the recv loads follow the acquire. LDS 8 KiB + 96 B. PRIV = 0: every private array is indexed by
// unrolled constants.
template <bool kRoundBf16, bool kWireBf16>
__global__ __launch_bounds__(kP2P1wgThreads) void k_p2p_allreduce_hc_write_norm_1wg_shard_p29(P2PHcNormParams p) {
    static_assert(kP2P1wgThreads == 256u && kP2PNormHc == 4u && kP2PNormHidden == 8u * kP2P1wgThreads,
                  "1wg shard p29: 8 waves x 32 lanes x 8 elements of H = 2048, 2 streams per WG");
    constexpr uint32_t kSpw    = 2u;                    // streams per WG (shard: 2 WGs / token)
    constexpr uint32_t kWaves1 = kP2P1wgThreads / 32u;  // 8
    __shared__ uint4    s_t[kWaves1][kSpw][32];         // 8 KiB: wave-private h' rows (BF16), [wave][stream][lane]
    __shared__ float    s_rms[kSpw][kWaves1];           // per (stream, wave) sum of squares
    __shared__ uint32_t s_wok[kWaves1];                 // per-wave flag-wait outcome (1 = ok)

    // [P23] trailing L2 warm-up blocks: block-uniform exit before any seq / flag / recv / h access and before every barrier.
    if (blockIdx.x >= p.num_tokens * 2u) {
        p2p_l2_warm(p, blockIdx.x - p.num_tokens * 2u, threadIdx.x);
        return;
    }

    const uint32_t idx    = blockIdx.x;  // shard sub-channel index 2 t + sub (flag / seq word)
    const uint32_t t      = idx >> 1;    // token
    const uint32_t sub    = idx & 1u;    // pushed half + owned streams {2 sub, 2 sub + 1}
    const uint32_t s0     = sub * kSpw;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t u      = 32u * (lane >> 2) + 4u * wave + (lane & 3u);  // owned 16 B vector: elements 8 u .. 8 u + 7
    const uint64_t epoch  = p.seq[idx] + 1u;  // every wave reads seq_shard[idx] before B1 (thread 0 overwrites it after B1)
    const uint64_t parity = epoch & 1u;

    // ---- 0. optional: zero the caller's 256 B done[] slice (first, so a later spin timeout cannot skip it) ----
    if (p.done != nullptr && idx == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- 1. push this WG's half of y_local[t, :] -> the peer's token region t (the legacy shard mapping, verbatim) ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;  // F32 [2048] = 512 uint4
    uint4* const dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
    if constexpr (kWireBf16) {
        // threads [128 sub, 128 sub + 128): this WG's half (2 KiB)
        if ((tid >> 7) == sub) dst[tid] = pack_f32x8_to_bf16(inl[2u * tid], inl[2u * tid + 1u]);
    } else {
        const uint32_t v = sub * kP2P1wgThreads + tid;  // uint4 [256 sub, 256 sub + 256): this WG's half (4 KiB)
        dst[v]           = inl[v];
    }

    // ---- B1: release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 2. thread 0 signals ITS flag (index idx) + advances seq_shard[idx] ----
    if (tid == 0u) {
        __hip_atomic_store(p.peer_flags + (parity * kP2P1wgMaxIndices + idx) * kP2PFlagStrideU64, epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[idx] = epoch;
    }

    // ---- 3. prefetch (every wave): h[t, s0 + s, 8 u ..], norm_w[s0 + s, 8 u ..] and this rank's partial of the 8 owned elements ----
    uint4* const hrow =
        reinterpret_cast<uint4*>(p.h + uint64_t(t) * (kP2PNormHc * kP2PNormHidden)) + uint64_t(s0) * 256u + u;
    const uint4* const nwp = reinterpret_cast<const uint4*>(p.norm_w) + uint64_t(s0) * 256u + u;
    uint4 hpre[kSpw];
    uint4 nwpre[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hpre[s]  = hrow[s * 256u];
        nwpre[s] = nwp[s * 256u];
    }
    const uint4 l0 = inl[2u * u];
    const uint4 l1 = inl[2u * u + 1u];
    asm volatile("" ::: "memory");  // compiler-only: the prefetch loads stay ahead of the poll loop (no wait is inserted here)

    // ---- 4. per-wave wait on BOTH flags of token t (its own index + the sibling WG's), then ONE SYSTEM acquire per wave ----
    uint64_t* const lf0 = p.local_flags + (parity * kP2P1wgMaxIndices + idx) * kP2PFlagStrideU64;
    uint64_t* const lf1 = p.local_flags + (parity * kP2P1wgMaxIndices + (idx ^ 1u)) * kP2PFlagStrideU64;
    bool ok = p2p_spin_flag(lf0, epoch, p.spin_limit, p.spin_sleep, p.err);
    ok      = ok && p2p_spin_flag(lf1, epoch, p.spin_limit, p.spin_sleep, p.err);
    p2p_acquire_system();  // unconditional (wave-uniform): harmless after a timed-out wait, whose results are never stored

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements (x_rank0 + x_rank1 on BOTH ranks) ----
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes + uint64_t(t) * kP2P1wgTokenBytes);
    float        y[8];
    if constexpr (kWireBf16) {
        p2p_reduce8_wire<kRoundBf16>(r0, pack_f32x8_to_bf16(l0, l1), recvl[u], y);  // == legacy lx of vector u
    } else {
        p2p_reduce8_f32<kRoundBf16>(r0, l0, l1, recvl[2u * u], recvl[2u * u + 1u], y);
    }

    // ---- 6. h' = bf16(h + inj[t, s] * y) for the 2 owned streams (registers; the global store waits for B2) ----
    const float2 g2       = *reinterpret_cast<const float2*>(p.inj + uint64_t(t) * kP2PNormHc + s0);  // s0 even: 8 B aligned
    const float  g[kSpw]  = {g2.x, g2.y};
    uint4        hv[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hv[s] = hc_update_bf16x8(hpre[s], g[s], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    }

    // ---- 7. wave-private transpose + the exact k_rmsnorm<256> chain of virtual thread v = 32 wave + lane, per stream ----
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) s_t[wave][s][lane] = hv[s];
    p2p_wave_lds_fence();
    float ss[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        const uint16_t* const tr = reinterpret_cast<const uint16_t*>(&s_t[wave][s][0]);
        float                 a  = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf16_bits_to_f32(tr[k * 32u + lane]);  // element 256 k + 32 wave + lane
            a             = fmaf(v, v, a);
        }
        ss[s] = p2p_wave32_sum(a);
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) s_rms[s][wave] = ss[s];
        s_wok[wave] = ok ? 1u : 0u;
    }

    // ---- B2: LDS-only barrier (publishes s_rms / s_wok) ----
    p2p_lds_barrier();
    bool all_ok = true;
#pragma unroll
    for (uint32_t w = 0u; w < kWaves1; ++w) all_ok = all_ok && (s_wok[w] != 0u);
    if (!all_ok) return;  // block-uniform: a bounded wait timed out (error word set) -> h / hn untouched (no barrier follows)

    // ---- 8. h' -> h, hn = (h' * inv_rms_s) * (1 + norm_w[s]) -> F32 (sum of the 8 wave sums in ascending order) ----
    float* const hnrw =
        p.hn + uint64_t(t) * (kP2PNormHc * kP2PNormHidden) + uint64_t(s0) * kP2PNormHidden + uint64_t(u) * 8u;
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hrow[s * 256u] = hv[s];
        float sum      = s_rms[s][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves1; ++w) sum += s_rms[s][w];
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
        float4      x0, x1;
        p2p_hn8(hv[s], nwpre[s], inv_r, x0, x1);
        float* const xp                     = hnrw + s * kP2PNormHidden;
        *reinterpret_cast<float4*>(xp)      = x0;
        *reinterpret_cast<float4*>(xp + 4u) = x1;
    }
}

// [P29] Grid = num_tokens * 2 (+ [P23] warm_blocks) x kP2P1wgThreads: the legacy shard grid exactly.
void launch_hc_norm_1wg_shard_p29_dispatch(hipStream_t stream, uint32_t num_tokens, const P2PHcNormParams& prm, bool round_bf16,
                                           bool wire_bf16, uint32_t warm_blocks) {
#define Q4_P2P_HNS29(R, W)                                                                                        \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg_shard_p29<R, W>), dim3(num_tokens * 2u + warm_blocks), \
                       dim3(kP2P1wgThreads), 0, stream, prm)
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_HNS29(true, true);
        else           Q4_P2P_HNS29(true, false);
    } else {
        if (wire_bf16) Q4_P2P_HNS29(false, true);
        else           Q4_P2P_HNS29(false, false);
    }
#undef Q4_P2P_HNS29
}

// =====================================================================================================================
// [P29-W2] MAGNETO_Q4_P2P_1WG_G1_P29W2 (default 1; exactly "0" = the legacy k_p2p_allreduce_hc_write_norm_1wg<R, W, kG, false>): a
// barrier-lean twin of the NON-shard 1wg kernel for kG = 1 (one 256-thread WG owns all 4 streams of token t, kSpw = 4) and kG = 2 (WG
// idx owns streams s0 = (idx % 2) * 2 + {0, 1} of token t = idx / 2, kSpw = 2). This is the production TP = 2 decode / verify slot
// (P25 / WIDE_P20 / SHARD_P18 opt-in): T = 1..4 -> kG = 2 (1wg mode 2), T = 5..16 (and every mode-1 T) -> kG = 1. Same grid as legacy
// (T * kG [+ the P23 trailing L2 warm-up blocks]) and `P2PHcNormParams` pre-offset to the legacy non-shard 1wg channel by the host.
// WIRE PROTOCOL == legacy non-shard, byte for byte: block idx pushes the FULL token partial with the legacy thread -> 16 B store mapping
// (F32: dst[tid], dst[tid + 256]; BF16: dst[tid] = bf16x8(src[2 tid], src[2 tid + 1])) into data region idx of parity(epoch), epoch =
// seq1wg[idx] + 1 (read by every wave before B1), SYSTEM release before thread 0 posts peer flag[parity][idx] = epoch (RELEASE, SYSTEM)
// and stores seq1wg[idx] = epoch (also on a later timeout, as legacy), SYSTEM acquire after the wait. So P29W2 and legacy calls (and
// wide / mode-4 / main-channel calls) interleave on one live state with no reset, and a P29W2 rank interoperates with a legacy rank.
// Workgroup barriers: 2 (legacy: 4).
//   B1 release_system_then_lds_barrier(): KEPT (every wave's posted writes complete before thread 0 signals).
//   -- thread-0 poll + s_ok publish barrier: REMOVED. Every wave polls local flag idx itself (relaxed SYSTEM loads, p2p_spin_flag: the
//      same spin_limit / spin_sleep semantics) and issues its own SYSTEM acquire. The flag is monotone, so in production (spin_limit 0)
//      every wave succeeds; a bounded-spin timeout of ANY wave (error word set by that wave) is published at B2 (s_wok) and the whole
//      block skips its h / hn stores (block-uniform; every wave still reaches B2). The h' global store is issued after B2.
//   -- s_h staging barrier: REMOVED by the [P29] thread -> vector PERMUTATION: wave w, lane L = 4 kq + jq owns the 16 B vector
//      u = 32 kq + 4 w + jq (elements 256 kq + 32 w + 8 jq + i), i.e. exactly the 256 elements of VIRTUAL wave w of the
//      k_rmsnorm<256> order (virtual thread v = 32 w + l runs the fmaf chain over elements 256 k + v, k = 0..7 ascending), so the
//      transpose through s_t[wave][s][lane] is wave-private (p2p_wave_lds_fence, no s_barrier) and lane l' reads BF16 index 32 k + l'
//      == element 256 k + 32 w + l' == legacy virtual thread v = 32 w + l' at chain step k: same element set, same fmaf order, same
//      butterfly lanes => the same per-wave sums, bit for bit. NOTE: the legacy ownership tid -> elements 8 tid .. 8 tid + 7 would put
//      element 256 k + v into PHYSICAL wave k, i.e. every chain would cross all 8 waves; keeping x in registers without this
//      permutation would need either a cross-wave LDS transpose + barrier or a different summation order (not bit-exact).
//   B2 p2p_lds_barrier(): publishes s_rms (+ s_wok); per stream the 8 wave sums are added ascending from s_rms[s][0] (== legacy);
//      inv_rms and hn verbatim.
// Element-wise math = the legacy expressions on the same elements (p2p_reduce8_f32 / p2p_reduce8_wire in the fixed rank order x_rank0 +
// x_rank1 [+ 1x BF16 RNE], hc_update_bf16x8, p2p_hn8) => h' / hn 0-bit-diff vs legacy (and vs every other 1wg / multi-block kernel),
// rank0 == rank1 bit-exact, rows_exact (the per-token tree does not depend on T or kG). Every wave prefetches its h rows, norm_w and
// its local partial right after B1 (plain loads of bytes no peer writes; a compiler-only memory clobber keeps them ahead of the poll
// loop), so only the recv loads follow the acquire. LDS: kSpw * 4 KiB + kSpw * 32 B + 32 B (kG = 1: 16.2 KiB, kG = 2: 8.1 KiB).
// Registers: kG = 1 holds hpre / nwpre / hv (3 x 4 uint4 = 48 VGPRs), l0 / l1 (8), y (8), g (4) + addresses: ~90 VGPRs, under the
// 256-VGPR ceiling of __launch_bounds__(256). PRIV = 0: every private array is indexed by unrolled constants.
template <bool kRoundBf16, bool kWireBf16, uint32_t kG>
__global__ __launch_bounds__(kP2P1wgThreads) void k_p2p_allreduce_hc_write_norm_1wg_opt_p29w2(P2PHcNormParams p) {
    static_assert(kG == 1u || kG == 2u, "1wg opt p29w2: 1 or 2 workgroups per token (non-shard)");
    static_assert(kP2P1wgThreads == 256u && kP2PNormHc == 4u && kP2PNormHidden == 8u * kP2P1wgThreads,
                  "1wg opt p29w2: 8 waves x 32 lanes x 8 elements of H = 2048");
    constexpr uint32_t kSpw    = kP2PNormHc / kG;        // streams per WG: 4 | 2
    constexpr uint32_t kWaves1 = kP2P1wgThreads / 32u;  // 8
    __shared__ uint4    s_t[kWaves1][kSpw][32];         // kSpw * 4 KiB: wave-private h' rows (BF16), [wave][stream][lane]
    __shared__ float    s_rms[kSpw][kWaves1];           // per (stream, wave) sum of squares
    __shared__ uint32_t s_wok[kWaves1];                 // per-wave flag-wait outcome (1 = ok)

    // [P23] trailing L2 warm-up blocks: block-uniform exit before any seq / flag / recv / h access and before every barrier.
    if (blockIdx.x >= p.num_tokens * kG) {
        p2p_l2_warm(p, blockIdx.x - p.num_tokens * kG, threadIdx.x);
        return;
    }

    const uint32_t idx    = blockIdx.x;          // 1wg channel index (data region / flag / seq1wg word)
    const uint32_t t      = idx / kG;            // token
    const uint32_t s0     = (idx % kG) * kSpw;   // first owned stream (0 when kG == 1)
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t u      = 32u * (lane >> 2) + 4u * wave + (lane & 3u);  // owned 16 B vector: elements 8 u .. 8 u + 7
    const uint64_t epoch  = p.seq[idx] + 1u;  // every wave reads seq1wg[idx] before B1 (thread 0 overwrites it after B1)
    const uint64_t parity = epoch & 1u;

    // ---- 0. optional: zero the caller's 256 B done[] slice (first, so a later spin timeout cannot skip it) ----
    if (p.done != nullptr && idx == 0u && tid < 64u) p.done[tid] = 0u;

    // ---- 1. push y_local[t, :] (the FULL token, also when kG == 2) -> peer 1wg recv[parity][idx] (legacy mapping, verbatim) ----
    const uint4* const inl = reinterpret_cast<const uint4*>(p.in) + uint64_t(t) * 512u;  // F32 [2048] = 512 uint4
    uint4* const dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes + uint64_t(idx) * kP2P1wgTokenBytes);
    if constexpr (kWireBf16) {
        dst[tid] = pack_f32x8_to_bf16(inl[2u * tid], inl[2u * tid + 1u]);
    } else {
        dst[tid]                  = inl[tid];
        dst[tid + kP2P1wgThreads] = inl[tid + kP2P1wgThreads];
    }

    // ---- B1: release (system scope) + LDS-only barrier ----
    release_system_then_lds_barrier();

    // ---- 2. thread 0 signals flag idx + advances seq1wg[idx] ----
    if (tid == 0u) {
        __hip_atomic_store(p.peer_flags + (parity * kP2P1wgMaxIndices + idx) * kP2PFlagStrideU64, epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        p.seq[idx] = epoch;
    }

    // ---- 3. prefetch (every wave): h[t, s0 + s, 8 u ..], norm_w[s0 + s, 8 u ..] and this rank's partial of the 8 owned elements ----
    uint4* const hrow =
        reinterpret_cast<uint4*>(p.h + uint64_t(t) * (kP2PNormHc * kP2PNormHidden)) + uint64_t(s0) * 256u + u;
    const uint4* const nwp = reinterpret_cast<const uint4*>(p.norm_w) + uint64_t(s0) * 256u + u;
    uint4 hpre[kSpw];
    uint4 nwpre[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hpre[s]  = hrow[s * 256u];
        nwpre[s] = nwp[s * 256u];
    }
    const uint4 l0 = inl[2u * u];
    const uint4 l1 = inl[2u * u + 1u];
    asm volatile("" ::: "memory");  // compiler-only: the prefetch loads stay ahead of the poll loop (no wait is inserted here)

    // ---- 4. per-wave wait on flag idx, then ONE SYSTEM acquire per wave ----
    uint64_t* const lf = p.local_flags + (parity * kP2P1wgMaxIndices + idx) * kP2PFlagStrideU64;
    const bool      ok = p2p_spin_flag(lf, epoch, p.spin_limit, p.spin_sleep, p.err);
    p2p_acquire_system();  // unconditional (wave-uniform): harmless after a timed-out wait, whose results are never stored

    // ---- 5. fixed-order FP32 reduction of the 8 owned elements (x_rank0 + x_rank1 on BOTH ranks) ----
    const bool   r0    = (p.rank == 0u);
    const uint4* recvl = reinterpret_cast<const uint4*>(p.local_recv + parity * p.slot_bytes + uint64_t(idx) * kP2P1wgTokenBytes);
    float        y[8];
    if constexpr (kWireBf16) {
        p2p_reduce8_wire<kRoundBf16>(r0, pack_f32x8_to_bf16(l0, l1), recvl[u], y);  // == legacy lx of vector u
    } else {
        p2p_reduce8_f32<kRoundBf16>(r0, l0, l1, recvl[2u * u], recvl[2u * u + 1u], y);
    }

    // ---- 6. h' = bf16(h + inj[t, s] * y) for the kSpw owned streams (registers; the global store waits for B2) ----
    float g[kSpw];
    if constexpr (kSpw == 4u) {
        const float4 g4 = *reinterpret_cast<const float4*>(p.inj + uint64_t(t) * kP2PNormHc);
        g[0] = g4.x;
        g[1] = g4.y;
        g[2] = g4.z;
        g[3] = g4.w;
    } else {
        const float2 g2 = *reinterpret_cast<const float2*>(p.inj + uint64_t(t) * kP2PNormHc + s0);  // s0 even: 8 B aligned
        g[0] = g2.x;
        g[1] = g2.y;
    }
    uint4 hv[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hv[s] = hc_update_bf16x8(hpre[s], g[s], y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    }

    // ---- 7. wave-private transpose + the exact k_rmsnorm<256> chain of virtual thread v = 32 wave + lane, per stream ----
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) s_t[wave][s][lane] = hv[s];
    p2p_wave_lds_fence();
    float ss[kSpw];
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        const uint16_t* const tr = reinterpret_cast<const uint16_t*>(&s_t[wave][s][0]);
        float                 a  = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = bf16_bits_to_f32(tr[k * 32u + lane]);  // element 256 k + 32 wave + lane
            a             = fmaf(v, v, a);
        }
        ss[s] = p2p_wave32_sum(a);
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t s = 0u; s < kSpw; ++s) s_rms[s][wave] = ss[s];
        s_wok[wave] = ok ? 1u : 0u;
    }

    // ---- B2: LDS-only barrier (publishes s_rms / s_wok) ----
    p2p_lds_barrier();
    bool all_ok = true;
#pragma unroll
    for (uint32_t w = 0u; w < kWaves1; ++w) all_ok = all_ok && (s_wok[w] != 0u);
    if (!all_ok) return;  // block-uniform: a bounded wait timed out (error word set) -> h / hn untouched (no barrier follows)

    // ---- 8. h' -> h, hn = (h' * inv_rms_s) * (1 + norm_w[s]) -> F32 (sum of the 8 wave sums in ascending order) ----
    float* const hnrw =
        p.hn + uint64_t(t) * (kP2PNormHc * kP2PNormHidden) + uint64_t(s0) * kP2PNormHidden + uint64_t(u) * 8u;
#pragma unroll
    for (uint32_t s = 0u; s < kSpw; ++s) {
        hrow[s * 256u] = hv[s];
        float sum      = s_rms[s][0];
#pragma unroll
        for (uint32_t w = 1u; w < kWaves1; ++w) sum += s_rms[s][w];
        const float inv_r = 1.0f / sqrtf(sum / 2048.0f + p.eps);
        float4      x0, x1;
        p2p_hn8(hv[s], nwpre[s], inv_r, x0, x1);
        float* const xp                     = hnrw + s * kP2PNormHidden;
        *reinterpret_cast<float4*>(xp)      = x0;
        *reinterpret_cast<float4*>(xp + 4u) = x1;
    }
}

// [P29-W2] Grid = num_tokens * wg_per_tok (+ [P23] warm_blocks) x kP2P1wgThreads: the legacy non-shard grid exactly (wg_per_tok 1 | 2).
void launch_hc_norm_1wg_opt_p29w2_dispatch(hipStream_t stream, uint32_t num_tokens, uint32_t wg_per_tok, const P2PHcNormParams& prm,
                                           bool round_bf16, bool wire_bf16, uint32_t warm_blocks) {
#define Q4_P2P_HN29W2(R, W, G)                                                                                       \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg_opt_p29w2<R, W, G>), dim3(num_tokens * (G) + warm_blocks), \
                       dim3(kP2P1wgThreads), 0, stream, prm)
    if (wg_per_tok == 2u) {
        if (round_bf16) {
            if (wire_bf16) Q4_P2P_HN29W2(true, true, 2u);
            else           Q4_P2P_HN29W2(true, false, 2u);
        } else {
            if (wire_bf16) Q4_P2P_HN29W2(false, true, 2u);
            else           Q4_P2P_HN29W2(false, false, 2u);
        }
        return;
    }
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_HN29W2(true, true, 1u);
        else           Q4_P2P_HN29W2(true, false, 1u);
    } else {
        if (wire_bf16) Q4_P2P_HN29W2(false, true, 1u);
        else           Q4_P2P_HN29W2(false, false, 1u);
    }
#undef Q4_P2P_HN29W2
}

// [P25] / [P29] The P25 1wg kernel choice of launch_p2p_allreduce_hc_write_norm for a 1wg dispatch with the given shard / wide
// decisions (moved here verbatim so the launcher and p2p_hc_write_norm_uses_1wg_opt_p29 share ONE expression).
bool p2p_p25_1wg_selected(bool use_shard, bool use_wide) noexcept {
    const int  ov_p25     = g_p2p_hc_norm_p25_override.load(std::memory_order_relaxed);
    const bool legacy_pin = use_shard || use_wide || p2p_1wg_mode() != 2 || p2p_1wg_prefetch() ||
                            p2p_dec_mhc_p2p_p23_enabled() ||
                            g_p2p_1wg_override.load(std::memory_order_relaxed) >= 0 ||
                            g_p2p_1wg_shard_override.load(std::memory_order_relaxed) >= 0 ||
                            g_p2p_1wg_wide_p20_override.load(std::memory_order_relaxed) >= 0 ||
                            g_p2p_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed) >= 0 ||
                            g_p2p_1wg_opt_p32_override.load(std::memory_order_relaxed) >= 0 ||
                            g_p2p_1wg_prefetch_override.load(std::memory_order_relaxed) >= 0;
    return (ov_p25 > 0) || (ov_p25 < 0 && p2p_hc_norm_p25_env() && !legacy_pin);
}

// Grid = num_tokens * wg_per_tok (wg_per_tok = 1 | 2 | 4, decided ONCE per launch by the caller).
// `shard` ([P18-W4], wg_per_tok == 2 only): the half-push kernel (same grid).
// [P23] warm_blocks (0 or kP2PL2WarmBlocks): trailing L2 warm-up blocks appended after the T * G channel blocks.
void launch_hc_norm_1wg_dispatch(hipStream_t stream, uint32_t num_tokens, uint32_t wg_per_tok, const P2PHcNormParams& prm,
                                 bool round_bf16, bool wire_bf16, bool shard, uint32_t warm_blocks) {
#define Q4_P2P_HN1(R, W, G)                                                                                     \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg<R, W, G>), dim3(num_tokens * (G) + warm_blocks),      \
                       dim3(kP2P1wgThreads), 0, stream, prm)
#define Q4_P2P_HN1S(R, W)                                                                                       \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg<R, W, 2u, true>), dim3(num_tokens * 2u + warm_blocks), \
                       dim3(kP2P1wgThreads), 0, stream, prm)
    if (shard && wg_per_tok == 2u) {
        if (round_bf16) {
            if (wire_bf16) Q4_P2P_HN1S(true, true);
            else           Q4_P2P_HN1S(true, false);
        } else {
            if (wire_bf16) Q4_P2P_HN1S(false, true);
            else           Q4_P2P_HN1S(false, false);
        }
        return;
    }
    if (wg_per_tok == 4u) {
        if (round_bf16) {
            if (wire_bf16) Q4_P2P_HN1(true, true, 4u);
            else           Q4_P2P_HN1(true, false, 4u);
        } else {
            if (wire_bf16) Q4_P2P_HN1(false, true, 4u);
            else           Q4_P2P_HN1(false, false, 4u);
        }
        return;
    }
    if (wg_per_tok == 2u) {
        if (round_bf16) {
            if (wire_bf16) Q4_P2P_HN1(true, true, 2u);
            else           Q4_P2P_HN1(true, false, 2u);
        } else {
            if (wire_bf16) Q4_P2P_HN1(false, true, 2u);
            else           Q4_P2P_HN1(false, false, 2u);
        }
        return;
    }
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_HN1(true, true, 1u);
        else           Q4_P2P_HN1(true, false, 1u);
    } else {
        if (wire_bf16) Q4_P2P_HN1(false, true, 1u);
        else           Q4_P2P_HN1(false, false, 1u);
    }
#undef Q4_P2P_HN1S
#undef Q4_P2P_HN1
}

// [P32] MAGNETO_Q4_P2P_1WG_OPT_P32: the kP32 instantiation of the legacy NON-shard kernel (same grid as launch_hc_norm_1wg_dispatch).
void launch_hc_norm_1wg_p32_dispatch(hipStream_t stream, uint32_t num_tokens, uint32_t wg_per_tok, const P2PHcNormParams& prm,
                                     bool round_bf16, bool wire_bf16, uint32_t warm_blocks) {
#define Q4_P2P_HN32(R, W, G)                                                                                            \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_1wg<R, W, G, false, true>), dim3(num_tokens * (G) + warm_blocks), \
                       dim3(kP2P1wgThreads), 0, stream, prm)
#define Q4_P2P_HN32G(G)                                      \
    if (round_bf16) {                                        \
        if (wire_bf16) Q4_P2P_HN32(true, true, G);           \
        else           Q4_P2P_HN32(true, false, G);          \
    } else {                                                 \
        if (wire_bf16) Q4_P2P_HN32(false, true, G);          \
        else           Q4_P2P_HN32(false, false, G);         \
    }
    if (wg_per_tok == 4u) {
        Q4_P2P_HN32G(4u)
    } else if (wg_per_tok == 2u) {
        Q4_P2P_HN32G(2u)
    } else {
        Q4_P2P_HN32G(1u)
    }
#undef Q4_P2P_HN32G
#undef Q4_P2P_HN32
}

// [P31] mwg kernel dispatch: grid = num_tokens * kP2PMwgWgPerTok channel blocks + warm_blocks (0 or kP2PL2WarmBlocks).
void launch_hc_norm_mwg_p31_dispatch(hipStream_t stream, uint32_t num_tokens, const P2PHcNormParams& prm, bool round_bf16,
                                     bool wire_bf16, uint32_t warm_blocks) {
#define Q4_P2P_MWG31(R, W)                                                                                             \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm_mwg_p31<R, W>), dim3(num_tokens * kP2PMwgWgPerTok + warm_blocks), \
                       dim3(kP2P1wgThreads), 0, stream, prm)
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_MWG31(true, true);
        else           Q4_P2P_MWG31(true, false);
    } else {
        if (wire_bf16) Q4_P2P_MWG31(false, true);
        else           Q4_P2P_MWG31(false, false);
    }
#undef Q4_P2P_MWG31
}

// [P31] The mwg decision of ONE 1wg dispatch (inputs = the launcher's own wg_per_tok / shard / wide / P25 decisions, so the
// launcher and p2p_hc_write_norm_uses_mwg_p31 share this expression). Identical on both ranks (knobs, T, symmetric channel).
bool mwg_p31_selected(const P2PAllReduceState& s, uint32_t num_tokens, uint32_t wg_per_tok, bool use_shard, bool use_wide,
                      bool use_p25) noexcept {
    if (wg_per_tok == 0u || num_tokens == 0u || num_tokens > kP2PMwgMaxTokens) return false;
    if (num_tokens < p2p_dec_mwg_p31_min_tokens() || !has_mwg_channel(s)) return false;
    const int ov = g_p2p_dec_mwg_p31_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return true;  // forced: precedence over every 1wg kernel
    if (!p2p_dec_mwg_p31_env()) return false;
    // env / default: only the legacy NON-shard G = 1 / 2 production slot, and never while a 1wg-family test override is pinned.
    if (use_shard || use_wide || use_p25 || (wg_per_tok != 1u && wg_per_tok != 2u)) return false;
    if (p2p_1wg_g1_p29w2_enabled()) return false;
    const bool pinned = g_p2p_1wg_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_1wg_shard_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_1wg_wide_p20_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_hc_norm_p25_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_1wg_opt_p29_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_1wg_g1_p29w2_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_1wg_opt_p32_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_1wg_prefetch_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed) >= 0;
    return !pinned;
}

// [P31] The [P23] warm-up setup of the 1wg launcher (same 128 B whole-line rule), for the mwg launch.
uint32_t p31_setup_l2_warm(P2PHcNormParams& prm, const P2PHcWriteNormArgs& a) noexcept {
    if (!p2p_dec_mhc_p2p_p23_enabled()) return 0u;
    auto lines = [](const void* ptr, uint64_t bytes, const uint8_t*& base) -> uint64_t {
        base = nullptr;
        if (ptr == nullptr || bytes < 128u) return 0u;
        const uintptr_t b0  = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t beg = (b0 + 127u) & ~uintptr_t(127u);
        const uintptr_t end = b0 + bytes;
        if (end <= beg) return 0u;
        base = reinterpret_cast<const uint8_t*>(beg);
        return uint64_t(end - beg) / 128u;
    };
    prm.warm0_lines = lines(a.l2_warm0, a.l2_warm0_bytes, prm.warm0);
    prm.warm1_lines = lines(a.l2_warm1, a.l2_warm1_bytes, prm.warm1);
    return (prm.warm0_lines + prm.warm1_lines != 0u) ? kP2PL2WarmBlocks : 0u;
}

void launch_hc_norm_dispatch(hipStream_t stream, uint32_t num_blocks, const P2PHcNormParams& prm, bool round_bf16,
                             bool wire_bf16) {
#define Q4_P2P_HN(R, W)                                                                                         \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_norm<R, W>), dim3(num_blocks),                                 \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
    if (round_bf16) {
        if (wire_bf16) Q4_P2P_HN(true, true);
        else           Q4_P2P_HN(true, false);
    } else {
        if (wire_bf16) Q4_P2P_HN(false, true);
        else           Q4_P2P_HN(false, false);
    }
#undef Q4_P2P_HN
}

void launch_hc_write_dispatch(hipStream_t stream, uint32_t num_blocks, const P2PHcWriteParams& prm, bool round_bf16,
                              bool wire_bf16) {
    const bool hc4   = (prm.hc == 4u);
    const bool h2048 = (prm.hidden == 2048u);
#define Q4_P2P_HC(R, HC4, H2K)                                                                                  \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write<R, HC4, H2K>), dim3(num_blocks),                               \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
#define Q4_P2P_HC_V8(R, HC4, H2K)                                                                               \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_vec8<R, HC4, H2K>), dim3(num_blocks),                          \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
#define Q4_P2P_HC_WB(R, HC4, H2K)                                                                               \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_wbf16<R, HC4, H2K>), dim3(num_blocks),                         \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
    if (wire_bf16) {
        if (round_bf16) {
            if (hc4 && h2048) Q4_P2P_HC_WB(true, true, true);
            else if (hc4)     Q4_P2P_HC_WB(true, true, false);
            else              Q4_P2P_HC_WB(true, false, false);
        } else {
            if (hc4 && h2048) Q4_P2P_HC_WB(false, true, true);
            else if (hc4)     Q4_P2P_HC_WB(false, true, false);
            else              Q4_P2P_HC_WB(false, false, false);
        }
        return;
    }
    if ((prm.hidden & 7u) == 0u) {
        if (round_bf16) {
            if (hc4 && h2048) Q4_P2P_HC_V8(true, true, true);
            else if (hc4)     Q4_P2P_HC_V8(true, true, false);
            else              Q4_P2P_HC_V8(true, false, false);
        } else {
            if (hc4 && h2048) Q4_P2P_HC_V8(false, true, true);
            else if (hc4)     Q4_P2P_HC_V8(false, true, false);
            else              Q4_P2P_HC_V8(false, false, false);
        }
        return;
    }
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC(true, true, true);
        else if (hc4)     Q4_P2P_HC(true, true, false);
        else              Q4_P2P_HC(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC(false, true, true);
        else if (hc4)     Q4_P2P_HC(false, true, false);
        else              Q4_P2P_HC(false, false, false);
    }
#undef Q4_P2P_HC_WB
#undef Q4_P2P_HC_V8
#undef Q4_P2P_HC
}

// [P16-W4] mode 1: chunked wbf16 (same grid / block size as the legacy wbf16 kernel on this state).
void launch_hc_write_chunked_dispatch(hipStream_t stream, uint32_t num_blocks, const P2PHcChunkParams& prm,
                                      bool round_bf16) {
    const bool hc4   = (prm.base.hc == 4u);
    const bool h2048 = (prm.base.hidden == 2048u);
#define Q4_P2P_HC_CK(R, HC4, H2K)                                                                               \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_wbf16_chunked<R, HC4, H2K>), dim3(num_blocks),                 \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_CK(true, true, true);
        else if (hc4)     Q4_P2P_HC_CK(true, true, false);
        else              Q4_P2P_HC_CK(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_CK(false, true, true);
        else if (hc4)     Q4_P2P_HC_CK(false, true, false);
        else              Q4_P2P_HC_CK(false, false, false);
    }
#undef Q4_P2P_HC_CK
}

// [P18-W4] chunked F32 vec8 (requires hidden % 8 == 0): same grid / block size as the legacy vec8 kernel on this state.
void launch_hc_write_vec8_chunked_dispatch(hipStream_t stream, uint32_t num_blocks, const P2PHcChunkParams& prm,
                                           bool round_bf16) {
    const bool hc4   = (prm.base.hc == 4u);
    const bool h2048 = (prm.base.hidden == 2048u);
#define Q4_P2P_HC_CV8(R, HC4, H2K)                                                                              \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_vec8_chunked<R, HC4, H2K>), dim3(num_blocks),                  \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_CV8(true, true, true);
        else if (hc4)     Q4_P2P_HC_CV8(true, true, false);
        else              Q4_P2P_HC_CV8(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_CV8(false, true, true);
        else if (hc4)     Q4_P2P_HC_CV8(false, true, false);
        else              Q4_P2P_HC_CV8(false, false, false);
    }
#undef Q4_P2P_HC_CV8
}

// [P16-W4] mode 2 / [P16-W5] mode 3 (`int8`) reduce kernel dispatch (local-only grid: kBulkBlocks x kBulkThreads).
void launch_hc_write_bulk_reduce_dispatch(hipStream_t stream, const P2PHcBulkParams& prm, bool round_bf16, bool int8) {
    const bool hc4   = (prm.base.hc == 4u);
    const bool h2048 = (prm.base.hidden == 2048u);
#define Q4_P2P_HC_BK(R, HC4, H2K)                                                                               \
    do {                                                                                                        \
        if (int8) {                                                                                             \
            hipLaunchKernelGGL((k_p2p_bulk_i8_hc_write<R, HC4, H2K>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, \
                               stream, prm);                                                                    \
        } else {                                                                                                \
            hipLaunchKernelGGL((k_p2p_bulk_hc_write<R, HC4, H2K>), dim3(kBulkBlocks), dim3(kBulkThreads), 0,    \
                               stream, prm);                                                                    \
        }                                                                                                       \
    } while (0)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_BK(true, true, true);
        else if (hc4)     Q4_P2P_HC_BK(true, true, false);
        else              Q4_P2P_HC_BK(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_BK(false, true, true);
        else if (hc4)     Q4_P2P_HC_BK(false, true, false);
        else              Q4_P2P_HC_BK(false, false, false);
    }
#undef Q4_P2P_HC_BK
}

// [P19-W2] F32-wire bulk reduce dispatch (local-only grid: kBulkBlocks x kBulkThreads, same shape as the mode-2 reduce).
void launch_hc_write_bulk_f32_reduce_dispatch(hipStream_t stream, const P2PHcBulkParams& prm, bool round_bf16) {
    const bool hc4   = (prm.base.hc == 4u);
    const bool h2048 = (prm.base.hidden == 2048u);
#define Q4_P2P_HC_BF32(R, HC4, H2K)                                                                             \
    hipLaunchKernelGGL((k_p2p_bulk_f32_hc_write<R, HC4, H2K>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, stream, prm)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_BF32(true, true, true);
        else if (hc4)     Q4_P2P_HC_BF32(true, true, false);
        else              Q4_P2P_HC_BF32(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_BF32(false, true, true);
        else if (hc4)     Q4_P2P_HC_BF32(false, true, false);
        else              Q4_P2P_HC_BF32(false, false, false);
    }
#undef Q4_P2P_HC_BF32
}

// [P16-W8] mode-3 turbo (BULK_OPT = 1) fused reduce + ack kernel dispatch (grid kBulkBlocks x kBulkThreads, INT8 wire only).
void launch_bulk_fused_reduce_dispatch(hipStream_t stream, const P2PBulkFusedParams& prm, bool round_bf16) {
    const bool hc4   = (prm.bulk.base.hc == 4u);
    const bool h2048 = (prm.bulk.base.hidden == 2048u);
#define Q4_P2P_HC_BF(R, HC4, H2K)                                                                               \
    hipLaunchKernelGGL((k_p2p_bulk_i8_hc_write_fused<R, HC4, H2K>), dim3(kBulkBlocks), dim3(kBulkThreads), 0,   \
                       stream, prm)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_BF(true, true, true);
        else if (hc4)     Q4_P2P_HC_BF(true, true, false);
        else              Q4_P2P_HC_BF(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_BF(false, true, true);
        else if (hc4)     Q4_P2P_HC_BF(false, true, false);
        else              Q4_P2P_HC_BF(false, false, false);
    }
#undef Q4_P2P_HC_BF
}

// [P16-W9] mode-5 (direct BAR1 INT8 posted-write, main channel) kernel dispatch: the same grid / block as every main-channel kernel.
void launch_hc_write_wi8_dispatch(hipStream_t stream, uint32_t num_blocks, const P2PHcWi8Params& prm, bool round_bf16) {
    const bool hc4   = (prm.base.hc == 4u);
    const bool h2048 = (prm.base.hidden == 2048u);
#define Q4_P2P_HC_W8(R, HC4, H2K)                                                                               \
    hipLaunchKernelGGL((k_p2p_allreduce_hc_write_wi8<R, HC4, H2K>), dim3(num_blocks),                           \
                       dim3(block_threads_for(num_blocks)), 0, stream, prm)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_W8(true, true, true);
        else if (hc4)     Q4_P2P_HC_W8(true, true, false);
        else              Q4_P2P_HC_W8(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_W8(false, true, true);
        else if (hc4)     Q4_P2P_HC_W8(false, true, false);
        else              Q4_P2P_HC_W8(false, false, false);
    }
#undef Q4_P2P_HC_W8
}

// [P16-W7] mode-4 fused wait-free reduce + ack kernel dispatch (grid kPipeBlocks x kPipeThreads).
void launch_pipe_reduce_dispatch(hipStream_t stream, const P2PPipeReduceParams& prm, bool round_bf16) {
    const bool hc4   = (prm.bulk.base.hc == 4u);
    const bool h2048 = (prm.bulk.base.hidden == 2048u);
#define Q4_P2P_HC_PR(R, HC4, H2K)                                                                               \
    hipLaunchKernelGGL((k_p2p_bulk_pipe_i8_hc_write<R, HC4, H2K>), dim3(kPipeBlocks), dim3(kPipeThreads), 0,    \
                       stream, prm)
    if (round_bf16) {
        if (hc4 && h2048) Q4_P2P_HC_PR(true, true, true);
        else if (hc4)     Q4_P2P_HC_PR(true, true, false);
        else              Q4_P2P_HC_PR(true, false, false);
    } else {
        if (hc4 && h2048) Q4_P2P_HC_PR(false, true, true);
        else if (hc4)     Q4_P2P_HC_PR(false, true, false);
        else              Q4_P2P_HC_PR(false, false, false);
    }
#undef Q4_P2P_HC_PR
}

// [P16-W4] mode 2 on `stream` (eager only): pack -> gate -> copy_peer_async -> signal + wait -> reduce -> ack, all on the one
// stream (no cross-device event). `wire_bytes` = num_elems * 2 <= slot_bytes (validated by the caller); `prm` has `in`, `h`,
// `inj`, `n_vec`, `hidden`, `hc`, `rank`, `err`, `spin_*` set; `local_recv` is overwritten with the bulk region.
// [P16-W5] `int8` = mode 3: the same six steps with the INT8 + fp16-scale pack / reduce kernels (`wire_bytes` =
// ne + ne / 32 <= slot_bytes, ne % 64 == 0: validated by the caller).
// [P16-W8] int8 && p2p_bulk_opt() (opt-in since [P16-W9]: MAGNETO_Q4_P2P_BULK_OPT=1): steps 2 and 6 are folded into the pack / reduce kernels (4 launches + the copy instead
// of 6): same flag words, same counters, 0-bit-diff h; this is also the path a mode-4 call takes when it demotes to mode 3.
Status launch_hc_write_bulk(HipStream& stream, const P2PAllReduceState& s, P2PHcWriteParams prm, bool round_bf16,
                            uint64_t wire_bytes, bool int8) {
    const hipStream_t hs        = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    bulk_off  = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    const uint64_t    n_vec2    = prm.n_vec >> 1;
    prm.local_recv              = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;

    P2PBulkCtlParams cp{};
    cp.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkFlagsOffsetU64;
    cp.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64;
    cp.seq         = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlBulkOffset);
    cp.err         = prm.err;
    cp.spin_limit  = prm.spin_limit;
    cp.spin_sleep  = prm.spin_sleep;
    // [P16-W6] cross-mode guard: the gate also waits for the peer's mode-4 acks (trivially true while no mode-4 call ran).
    cp.pipe_ack_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64 +
                        uint64_t(kP2PChunks) * kP2PFlagStrideU64;
    cp.pipe_seq       = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlBulkPipeOffset);

    P2PBulkPackParams pk{};
    pk.in     = prm.in;
    pk.send   = static_cast<uint8_t*>(s.local_send.dev_ptr());
    pk.n_vec2 = n_vec2;

    P2PHcBulkParams bp{};
    bp.base = prm;
    bp.send = static_cast<const uint8_t*>(s.local_send.dev_ptr());

    // [P16-W8] MAGNETO_Q4_P2P_BULK_OPT (read once per call; INT8 wire only): the gate rides in the pack kernel and the ack in the
    // reduce kernel (2 fewer launches, same flag words / counters -> interoperates with a peer on the legacy sequence).
    const bool opt = int8 && p2p_bulk_opt();

    // 1. local pack F32 -> BF16 (independent of the peer; overlaps the peer's own reduce of the previous call)
    if (opt) {
        // The gate of step 2 folded into the pack (the mode-4 gate over ALL kP2PChunks quarters): block 0 thread 0 waits, after its
        // block packed, for the peer's mode-2 / 3 ack >= our bulk counter and every pipe ack >= our pipe counter -- the waits of
        // `k_p2p_bulk_ctl<0>`. The copy of step 3 is enqueued behind this kernel on the same stream, so it starts only after the
        // kernel COMPLETED (every block, incl. the one that observed the acks). Only one wave of the grid ever spins and no other
        // block depends on it (the other blocks pack independently): no co-residency needs, loopback / rank-major safe.
        pk.gate.enable     = 1u;
        pk.gate.q0         = 0u;
        pk.gate.nq         = kP2PChunks;
        pk.gate.spin_sleep = prm.spin_sleep;
        pk.gate.ack_flags  = cp.pipe_ack_flags;
        pk.gate.pipe_seq   = cp.pipe_seq;
        pk.gate.m3_ack     = cp.local_flags + kP2PFlagStrideU64;
        pk.gate.m3_seq     = cp.seq;
        pk.gate.err        = prm.err;
        pk.gate.spin_limit = prm.spin_limit;
    }
    if (int8) {
        hipLaunchKernelGGL(k_p2p_bulk_pack_i8, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
    } else {
        hipLaunchKernelGGL(k_p2p_bulk_pack, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
    }
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk pack)"); !st.ok()) return st;
    // 2. gate: the peer must have finished reading our previous payload before the copy engine overwrites its region
    if (!opt) {
        hipLaunchKernelGGL((k_p2p_bulk_ctl<0u>), dim3(1), dim3(32), 0, hs, cp);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk gate)"); !st.ok()) return st;
    }
    // 3. peer copy (SDMA / blit, stream-ordered): local_send -> peer bulk region
    if (Status st = stream.copy_peer_async(s.local_send.view(0, wire_bytes), s.device_id,
                                           s.peer_recv.slice(bulk_off, wire_bytes), s.peer_device_id, wire_bytes);
        !st.ok()) {
        return st;
    }
    // 4. signal "payload landed" to the peer, wait for the peer's
    hipLaunchKernelGGL((k_p2p_bulk_ctl<1u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk ready)"); !st.ok()) return st;
    // 5. local reduce + hc_write
    if (opt) {
        // [P16-W8] fused reduce + ack (step 6 happens inside the kernel, in its last-arriving block)
        P2PBulkFusedParams fp{};
        fp.bulk       = bp;
        fp.peer_flags = cp.peer_flags;
        fp.seq        = cp.seq;
        fp.arrive     = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(cp.seq) + kP2PBulkArriveOffset);
        launch_bulk_fused_reduce_dispatch(hs, fp, round_bf16);
        return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk fused reduce + ack)");
    }
    launch_hc_write_bulk_reduce_dispatch(hs, bp, round_bf16, int8);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk reduce)"); !st.ok()) return st;
    // 6. ack: our bulk region is free again
    hipLaunchKernelGGL((k_p2p_bulk_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk ack)");
}

// [P16-W15] Mode-3 INT8 bulk AllReduce into y_out (validated by launch_p2p_allreduce_bulk_i8_out): the mode-3 launch sequence of
// `launch_hc_write_bulk` verbatim, honouring MAGNETO_Q4_P2P_BULK_OPT exactly like it (read once per call):
//   opt (= 1): gated INT8 pack (block 0 thread 0 waits, after its block packed, for the peer's mode-2 / 3 ack >= our bulk counter
//              and every pipe ack >= our pipe counter), SDMA copy, ready (`k_p2p_bulk_ctl<1>`), reduce + y_out store + ack
//              (`k_p2p_bulk_i8_reduce_out_fused<*, true>`, last-arriving block): 4 launches + 1 copy;
//   !opt (= 0, default): INT8 pack (no gate), `k_p2p_bulk_ctl<0>` gate, SDMA copy, ready, reduce + y_out store
//              (`k_p2p_bulk_i8_reduce_out_fused<*, false>`), `k_p2p_bulk_ctl<2>` ack: 5 launches + 1 copy.
// Same flag words / counters in both (the arrival word only in opt), so either interoperates per call with a peer running either
// sequence (or the hc_write variant). All on `stream`.
Status enqueue_sdma_exchange(HipStream& stream, const P2PAllReduceState& s, const DeviceView& src, uint64_t wire_bytes,
                             const char* what);  // [P17-W1] defined below

Status launch_bulk_i8_out_seq(HipStream& stream, const P2PAllReduceState& s, const float* in, void* y_out, uint64_t ne,
                              bool bf16_out) {
    const hipStream_t hs         = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    bulk_off   = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    const uint64_t    n_vec2     = ne / 8u;
    const uint64_t    wire_bytes = ne + ne / 32u;
    auto* const       ctrl       = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    uint32_t* const   err        = reinterpret_cast<uint32_t*>(ctrl + kP2PCtrlSeqBytes);
    const uint32_t    spin_sleep = p2p_spin_sleep();

    P2PBulkCtlParams cp{};
    cp.peer_flags     = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkFlagsOffsetU64;
    cp.local_flags    = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64;
    cp.seq            = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlBulkOffset);
    cp.err            = err;
    cp.spin_limit     = s.spin_limit;
    cp.spin_sleep     = spin_sleep;
    cp.pipe_ack_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64 +
                        uint64_t(kP2PChunks) * kP2PFlagStrideU64;
    cp.pipe_seq       = reinterpret_cast<const uint64_t*>(ctrl + kP2PCtrlBulkPipeOffset);

    // MAGNETO_Q4_P2P_BULK_OPT (read once per call, like launch_hc_write_bulk): opt = gate fused into the pack + ack fused into the
    // reduce (4 launches + copy); !opt = the legacy mode-3 sequence (pack, ctl<0>, copy, ctl<1>, reduce, ctl<2>: 5 launches + copy).
    const bool opt = p2p_bulk_opt();

    P2PBulkOutFusedParams fp{};
    fp.send       = static_cast<const uint8_t*>(s.local_send.dev_ptr());
    fp.recv       = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;
    fp.y_out      = y_out;
    fp.n_vec2     = n_vec2;
    fp.err        = err;
    fp.peer_flags = cp.peer_flags;
    fp.seq        = cp.seq;
    fp.arrive     = reinterpret_cast<uint32_t*>(ctrl + kP2PCtrlBulkOffset + kP2PBulkArriveOffset);
    fp.rank       = static_cast<uint32_t>(s.rank);

    // 1. INT8 pack (opt: with the gate of `k_p2p_bulk_ctl<0>` over all kP2PChunks quarters + the mode-2 / 3 ack folded in)
    P2PBulkPackParams pk{};
    pk.in     = in;
    pk.send   = static_cast<uint8_t*>(s.local_send.dev_ptr());
    pk.n_vec2 = n_vec2;
    // [P17-W2] MAGNETO_Q4_P2P_SDMA_BULK_P17 (default ON): the copy / post / wait of steps 2-3 run through `enqueue_sdma_exchange` (the
    // path the P17-W1 SDMA side-stream sequences use): ZERO-CU peer copy on the state's PRIVATE copy stream + 1-thread data-flag post
    // there, ONE sleeping wave on `stream` for the peer's flag and copy_done_ev before the reduce (it falls back to the mode-3
    // in-stream copy when the state has no pipe / `stream` is the copy stream). The reduce carries the ack (fused), so the sequence is
    // pack, gate, [side: copy + post], wait, reduce + ack. Same flag words / values / counters => 0-bit-diff y_out, interoperates per
    // call with a peer on any other sequence. The ack / counter advance is enqueued after copy_done_ev, so the copy stream's last read
    // of `seq` / `local_send` precedes the advance and the next call's pack.
    if (p2p_sdma_bulk_p17()) {
        hipLaunchKernelGGL(k_p2p_bulk_pack_i8, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(sdma pack)"); !st.ok()) return st;
        if (Status st = enqueue_sdma_exchange(stream, s, s.local_send.view(0, wire_bytes), wire_bytes,
                                              "launch_p2p_allreduce_bulk_i8_out(sdma exchange)");
            !st.ok()) {
            return st;
        }
        if (bf16_out) {
            hipLaunchKernelGGL((k_p2p_bulk_i8_reduce_out_fused<true, true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, fp);
        } else {
            hipLaunchKernelGGL((k_p2p_bulk_i8_reduce_out_fused<false, true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, fp);
        }
        return hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(sdma fused reduce + ack)");
    }
    if (opt) {
        pk.gate.enable     = 1u;
        pk.gate.q0         = 0u;
        pk.gate.nq         = kP2PChunks;
        pk.gate.spin_sleep = spin_sleep;
        pk.gate.ack_flags  = cp.pipe_ack_flags;
        pk.gate.pipe_seq   = cp.pipe_seq;
        pk.gate.m3_ack     = cp.local_flags + kP2PFlagStrideU64;
        pk.gate.m3_seq     = cp.seq;
        pk.gate.err        = err;
        pk.gate.spin_limit = s.spin_limit;
    }
    hipLaunchKernelGGL(k_p2p_bulk_pack_i8, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(pack)"); !st.ok()) return st;
    // 1b. !opt: the separate gate (the peer must have finished reading our previous bulk payload before the copy overwrites it)
    if (!opt) {
        hipLaunchKernelGGL((k_p2p_bulk_ctl<0u>), dim3(1), dim3(32), 0, hs, cp);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(gate)"); !st.ok()) return st;
    }
    // 2. peer copy (SDMA / blit, stream-ordered behind the gate): local_send -> peer bulk region
    if (Status st = stream.copy_peer_async(s.local_send.view(0, wire_bytes), s.device_id,
                                           s.peer_recv.slice(bulk_off, wire_bytes), s.peer_device_id, wire_bytes);
        !st.ok()) {
        return st;
    }
    // 3. post "payload landed" to the peer, wait for the peer's
    hipLaunchKernelGGL((k_p2p_bulk_ctl<1u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(ready)"); !st.ok()) return st;
    // 4. reduce + y_out store (opt: + ack in the last-arriving block; !opt: then the separate ack ctl<2>)
    if (opt) {
        if (bf16_out) {
            hipLaunchKernelGGL((k_p2p_bulk_i8_reduce_out_fused<true, true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, fp);
        } else {
            hipLaunchKernelGGL((k_p2p_bulk_i8_reduce_out_fused<false, true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, fp);
        }
        return hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(fused reduce + ack)");
    }
    if (bf16_out) {
        hipLaunchKernelGGL((k_p2p_bulk_i8_reduce_out_fused<true, false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, fp);
    } else {
        hipLaunchKernelGGL((k_p2p_bulk_i8_reduce_out_fused<false, false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, fp);
    }
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(reduce)"); !st.ok()) return st;
    // 5. !opt: ack (our bulk region is free again) + bulk counter advance
    hipLaunchKernelGGL((k_p2p_bulk_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce_bulk_i8_out(ack)");
}

// [P17-W1] Shared head of the SDMA side-stream bulk sequences (eager only, never inside a capture): enqueues on `stream`
//   gate (`k_p2p_bulk_ctl<0>`: the peer finished reading our previous bulk payload) -> peer copy `src` -> peer bulk region ->
//   post "landed" -> wait for the peer's post.
// When the state carries its same-device pipe events + PRIVATE copy stream (`pipe_capable() && pipe_connected`) the copy is a ZERO-CU
// SDMA transfer on that side stream: hs records `pack_ev[0]` (after the gate), the copy stream waits it (same-device event), copies,
// posts the data flag with a 1-thread kernel and records `copy_done_ev`; hs waits with ONE sleeping wave (`k_p2p_wht6_ctl<2>`) and then
// `copy_done_ev` (so the copy stream's last reads of `seq` / `src` are done before the caller's ack advances the counter and before
// the next call's pack overwrites `local_send`). Otherwise the whole thing runs on `stream` exactly like mode 3 (`k_p2p_bulk_ctl<1>`).
// The caller enqueues its consume kernel and then `k_p2p_bulk_ctl<2>` (ack + counter advance) with `bulk_ctl_params(s)`.
P2PBulkCtlParams bulk_ctl_params(const P2PAllReduceState& s) {
    auto* const      ctrl = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    P2PBulkCtlParams cp{};
    cp.peer_flags     = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkFlagsOffsetU64;
    cp.local_flags    = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64;
    cp.seq            = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlBulkOffset);
    cp.err            = reinterpret_cast<uint32_t*>(ctrl + kP2PCtrlSeqBytes);
    cp.spin_limit     = s.spin_limit;
    cp.spin_sleep     = p2p_spin_sleep();
    cp.pipe_ack_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64 +
                        uint64_t(kP2PChunks) * kP2PFlagStrideU64;
    cp.pipe_seq       = reinterpret_cast<const uint64_t*>(ctrl + kP2PCtrlBulkPipeOffset);
    return cp;
}

Status enqueue_sdma_exchange(HipStream& stream, const P2PAllReduceState& s, const DeviceView& src, uint64_t wire_bytes,
                             const char* what) {
    const hipStream_t hs       = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    bulk_off = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    P2PBulkCtlParams  cp       = bulk_ctl_params(s);
    hipLaunchKernelGGL((k_p2p_bulk_ctl<0u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), what); !st.ok()) return st;
    const bool side = s.pipe_connected && s.pipe_capable() && s.copy_stream != nullptr &&
                      s.copy_stream->native_handle() != stream.native_handle();
    if (!side) {
        if (Status st = stream.copy_peer_async(src, s.device_id, s.peer_recv.slice(bulk_off, wire_bytes), s.peer_device_id,
                                               wire_bytes);
            !st.ok()) {
            return st;
        }
        hipLaunchKernelGGL((k_p2p_bulk_ctl<1u>), dim3(1), dim3(32), 0, hs, cp);
        return hip_err(hipGetLastError(), what);
    }
    HipStream&        cs   = *s.copy_stream;
    const hipStream_t cs_h = static_cast<hipStream_t>(cs.native_handle());
    if (Status st = stream.record_event(*s.pack_ev[0]); !st.ok()) return st;
    if (Status st = cs.wait_event(*s.pack_ev[0]); !st.ok()) return st;
    if (Status st = cs.copy_peer_async(src, s.device_id, s.peer_recv.slice(bulk_off, wire_bytes), s.peer_device_id, wire_bytes);
        !st.ok()) {
        return st;
    }
    hipLaunchKernelGGL((k_p2p_wht6_ctl<1u>), dim3(1), dim3(32), 0, cs_h, cp);
    if (Status st = hip_err(hipGetLastError(), what); !st.ok()) return st;
    if (Status st = cs.record_event(*s.copy_done_ev); !st.ok()) return st;
    cp.spin_sleep = 1u;  // the one waiting wave sleeps between polls (no busy CU)
    hipLaunchKernelGGL((k_p2p_wht6_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), what); !st.ok()) return st;
    return stream.wait_event(*s.copy_done_ev);
}

// [P17-W1] WHT6 AllReduce into y_out on the mode-3 bulk channel (same flag words / counters / buffers, so it interleaves with every
// other bulk call on the state): WHT6 pack -> gate -> SDMA copy -> post / wait -> unpack_add (y = dq(x_rank0) + dq(x_rank1), fixed
// order on both ranks: bit-identical y) -> ack. Validated by launch_p2p_allreduce_wht6_out.
Status launch_wht6_out_seq(HipStream& stream, const P2PAllReduceState& s, const float* in, void* y_out, uint64_t ne,
                           bool bf16_out) {
    const hipStream_t hs       = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    bulk_off = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    const uint64_t    groups   = ne / 64u;
    const uint64_t    wire     = groups * (kWht6GroupBytes + 2u);
    P2PBulkCtlParams  cp       = bulk_ctl_params(s);

    P2PWht6PackParams pk{};
    pk.in     = in;
    pk.blob   = static_cast<uint8_t*>(s.local_send.dev_ptr());
    pk.groups = groups;
    hipLaunchKernelGGL(k_p2p_wht6_pack, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_wht6_out(pack)"); !st.ok()) return st;
    if (Status st = enqueue_sdma_exchange(stream, s, s.local_send.view(0, wire), wire, "launch_p2p_allreduce_wht6_out(exchange)");
        !st.ok()) {
        return st;
    }
    P2PWht6OutParams q{};
    q.send   = static_cast<const uint8_t*>(s.local_send.dev_ptr());
    q.recv   = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;
    q.y_out  = y_out;
    q.groups = groups;
    q.err    = cp.err;
    q.rank   = static_cast<uint32_t>(s.rank);
    if (bf16_out) {
        hipLaunchKernelGGL((k_p2p_wht6_unpack_add<true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, q);
    } else {
        hipLaunchKernelGGL((k_p2p_wht6_unpack_add<false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, q);
    }
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_wht6_out(unpack_add)"); !st.ok()) return st;
    hipLaunchKernelGGL((k_p2p_bulk_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce_wht6_out(ack)");
}

// [P17-W1] Row exchange (sequence-parallel prefill HC): our `send_bytes` of rows -> the peer's bulk region -> the peer copies them
// into ITS destination rows (`recv_bytes` = what OUR peer sent us lands in `dst`). The bulk-region staging + ack (instead of a
// direct copy into the peer's tensor) keeps the single-bulk-region WAR protocol: the peer's tensor is never written by us, and a
// call can only overwrite the peer's bulk region after the peer copied the previous call's rows out.
Status launch_rows_exchange_seq(HipStream& stream, const P2PAllReduceState& s, const DeviceView& send, uint64_t send_bytes,
                                void* dst, uint64_t recv_bytes) {
    const hipStream_t hs       = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    bulk_off = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    P2PBulkCtlParams  cp       = bulk_ctl_params(s);
    if (Status st = enqueue_sdma_exchange(stream, s, send, send_bytes, "launch_p2p_exchange_rows_bf16(exchange)"); !st.ok()) {
        return st;
    }
    P2PRowCopyParams q{};
    q.src   = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;
    q.dst   = static_cast<uint8_t*>(dst);
    q.n_vec = recv_bytes / 16u;
    q.err   = cp.err;
    hipLaunchKernelGGL(k_p2p_rows_copy, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, q);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_exchange_rows_bf16(copy)"); !st.ok()) return st;
    hipLaunchKernelGGL((k_p2p_bulk_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    return hip_err(hipGetLastError(), "launch_p2p_exchange_rows_bf16(ack)");
}

// [P16-W6 / W7] mode 4: mode 3 (INT8 wire, same bulk buffers, same 64-element quantization groups, same reduce arithmetic ->
// 0-bit-diff h vs mode 3) with the T tokens split into C = p2p_pipe_chunks() (2 | 4) contiguous token chunks pipelined over
// two streams of ONE device: `hs` (the caller's stream: gated pack, one wait, fused reduce + ack) and `cs` (the state's
// PRIVATE copy stream: SDMA copy + post). Region layout: 4 fixed quarters of qstride = (slot / 4) & ~255; chunk c of a C-chunk
// call starts at quarter c * QPC (QPC = 4 / C), capacity QPC * qstride; see the HARD RULES in the header for the flag
// protocol (data per chunk INDEX, acks per QUARTER, every call acks all 4 quarters). The enqueue order below is fixed:
//   1. hs: gatedpack(0), rec pack_ev[0], ..., gatedpack(C-1), rec pack_ev[C-1]   (ALL packs + records before any wait kernel)
//   2. cs: for c: wait pack_ev[c], copy(c), post(c); then rec copy_done_ev
//   3. hs: wait(data[0]); for c: [c == C-1: wait copy_done_ev] fused K(c) = reduce + arrive + (last block: acks, counter, relay
//          wait for data[c+1])
// Launches per call: C packs + 1 wait + C fused on hs, C posts on cs = 3C + 1 kernels: C = 2 -> 7 (the P16-W6 pipeline
// needed 6 * 4 = 24: pack, gate, post, wait, reduce, ack per chunk).
// Hazards: (a) `local_send` is read by the copies on `cs` and by the reduces on `hs`; the next call's pack overwrites it only
// after this call's last fused kernel, which runs after `copy_done_ev` (so every `cs` reader of `seq[0]` and of `local_send` is
// done) and after every earlier reduce (stream order). (b) The peer's bulk chunk is overwritten by our copy only after the
// peer's ack of EVERY quarter it overlaps for the previous call (the gate fused into the pack, observed by a kernel that completed
// before pack_ev[c] was recorded), which it posts after reading that region in its reduce -- so C = 2 <-> C = 4 switching and
// growing T never overwrite unread data. (c) The cross-mode guards (gate waits for the peer's mode-2 / 3 ack, the mode-2 / 3
// gate for the peer's pipe acks) keep the single bulk region safe when modes interleave. Only same-device events (never a
// cross-device event).
// Deadlock-freedom: gatedpack(c, n) waits for the peer's ack of call n - 1, which the peer posts at the end of its fused kernel
// of chunk c of call n - 1, which needs only OUR data[c] of call n - 1, posted by OUR `cs` in call n - 1 behind our pack_ev of
// call n - 1 (whose gates wait for call n - 2 acks, ...) -> no wait cycle for ANY host enqueue order across the two ranks (the
// tests enqueue "rank-major": all of rank 0's calls, then all of rank 1's). Nothing on `hs` blocks `cs` except pack_ev[c], and
// all C are recorded (step 1) before the first wait kernel of step 3 is enqueued, so loopback (peer == self, same device) works
// as well. The last fused kernel waits for `copy_done_ev`, whose `cs` work depends only on previous-call peer acks. Only ONE
// block / wave of a GPU ever spins at a time (gate: block 0 thread 0 of a pack; wait: one wave; relay: the last block), so
// the copy / post kernels of either rank always find a free slot.
// Handoff audit (what could serialize across ranks, and why it no longer does): (1) no spin kernel is ever enqueued on the
// copy stream (the P16-W6 gate kernels waited there for the PEER; a slow peer stalled our copies + posts behind them) -- the
// copy stream now only runs `wait same-device event -> SDMA copy -> 1-thread post`; (2) that stream is private to the state
// (the shared `transfer_stream()` also carries the KV-cache snapshot drains, DFlash and loaders: their big copies delayed our
// chunk copies and our spinning gates blocked them -> rep-to-rep jitter); (3) pack_ev[c] is re-recorded every call but each
// copy-stream wait binds the record that precedes it at enqueue time (hipStreamWaitEvent semantics), and copy_done_ev is
// waited on by exactly one stream (hs) once per call; (4) the pipe counter is read by the post / wait / fused kernels and
// written only by the last fused kernel after copy_done_ev, so no kernel can observe a half-advanced call number; (5) one
// fewer handoff per chunk: the gate (a cross-stream wait) is folded into the pack, the ack into the reduce.
// Demotes to mode 3 (`launch_hc_write_bulk`) when the state cannot pipe or the chunking does not fit; every input of that
// decision is a function of (state, T, hidden, C) identical on both ranks.
Status launch_hc_write_bulk_pipe(HipStream& stream, const P2PAllReduceState& s, P2PHcWriteParams prm, bool round_bf16,
                                 uint32_t num_tokens, uint32_t hidden) {
    const uint64_t ne_all   = uint64_t(num_tokens) * hidden;
    const uint64_t wire_all = ne_all + ne_all / 32u;
    // C = chunk count of THIS call (read once; identical on both ranks by contract). The arrays are sized by the max kP2PChunks.
    const uint32_t C   = p2p_pipe_chunks();
    const uint32_t QPC = kP2PChunks / C;  // quarters per chunk
    // Contiguous token chunks: nt[c] = T / C (+1 for the first T % C chunks); chunk 0 is the largest.
    uint32_t       nt[kP2PChunks] = {};
    uint32_t       t0[kP2PChunks] = {};
    const uint32_t base = num_tokens / C;
    const uint32_t rem  = num_tokens % C;
    uint32_t       acc  = 0u;
    for (uint32_t c = 0u; c < C; ++c) {
        nt[c] = base + (c < rem ? 1u : 0u);
        t0[c] = acc;
        acc += nt[c];
    }
    const uint64_t ne0   = uint64_t(nt[0]) * hidden;  // multiple of 64 (hidden % 64 == 0)
    const uint64_t wire0 = ne0 + ne0 / 32u;
    // Fixed per-state quarter stride: the bulk region / local_send are 4 fixed quarters; chunk c of a C-chunk call occupies
    // quarters [c * QPC, (c + 1) * QPC). The peer acks every quarter of every chunk (header HARD RULES), so a later call with a
    // different C / larger T never overwrites a quarter the peer has not finished reading.
    const uint64_t qstride = (s.slot_bytes / kP2PChunks) & ~uint64_t(255u);
    if (!s.pipe_connected || num_tokens < C || s.copy_stream == nullptr || qstride == 0u || wire0 > uint64_t(QPC) * qstride) {
        return launch_hc_write_bulk(stream, s, prm, round_bf16, wire_all, true);
    }
    HipStream& cs = *s.copy_stream;
    if (stream.native_handle() == cs.native_handle()) {
        return bad("launch_hc_write: the launch stream must not be the state's copy (transfer) stream in prefill mode 4");
    }

    const hipStream_t hs       = static_cast<hipStream_t>(stream.native_handle());
    const hipStream_t cs_h     = static_cast<hipStream_t>(cs.native_handle());
    const uint64_t    bulk_off = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    uint8_t* const    send_base = static_cast<uint8_t*>(s.local_send.dev_ptr());
    const uint8_t*    bulk_base = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;

    uint64_t* const        peer_pipe  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkPipeFlagsOffsetU64;
    uint64_t* const        local_pipe = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64;
    uint8_t* const         pipe_ctrl  = static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlBulkPipeOffset;
    uint64_t* const        pipe_seq   = reinterpret_cast<uint64_t*>(pipe_ctrl);
    uint32_t* const        arrive     = reinterpret_cast<uint32_t*>(pipe_ctrl + kP2PPipeArriveOffset);

    P2PBulkPipeCtlParams cp{};
    cp.peer_flags  = peer_pipe;
    cp.local_flags = local_pipe;
    cp.seq         = pipe_seq;
    cp.err         = prm.err;
    cp.spin_limit  = prm.spin_limit;
    cp.spin_sleep  = prm.spin_sleep;

    // 1. gated pack of every chunk on the launch stream, then the per-chunk "packed" event right behind it
    for (uint32_t c = 0u; c < C; ++c) {
        const uint64_t ne_c = uint64_t(nt[c]) * hidden;
        P2PBulkPackParams pk{};
        pk.in     = prm.in + uint64_t(t0[c]) * hidden;
        pk.send   = send_base + uint64_t(c) * QPC * qstride;
        pk.n_vec2 = ne_c / 8u;
        pk.gate.enable     = 1u;
        pk.gate.q0         = c * QPC;
        pk.gate.nq         = QPC;
        pk.gate.spin_sleep = prm.spin_sleep;
        pk.gate.ack_flags  = local_pipe + uint64_t(kP2PChunks) * kP2PFlagStrideU64;
        pk.gate.pipe_seq   = pipe_seq;
        pk.gate.m3_ack     = static_cast<const uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64 + kP2PFlagStrideU64;
        pk.gate.m3_seq     = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlBulkOffset);
        pk.gate.err        = prm.err;
        pk.gate.spin_limit = prm.spin_limit;
        hipLaunchKernelGGL(k_p2p_bulk_pack_i8, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(pipe pack)"); !st.ok()) return st;
        if (Status st = stream.record_event(*s.pack_ev[c]); !st.ok()) return st;
    }
    // 2. copy stream (never spins on the peer): per chunk wait the same-device pack event -> SDMA copy -> post data flag;
    //    then "all copies done"
    for (uint32_t c = 0u; c < C; ++c) {
        const uint64_t ne_c   = uint64_t(nt[c]) * hidden;
        const uint64_t wire_c = ne_c + ne_c / 32u;
        const uint64_t off_c  = uint64_t(c) * QPC * qstride;
        if (Status st = cs.wait_event(*s.pack_ev[c]); !st.ok()) return st;
        if (Status st = cs.copy_peer_async(s.local_send.view(off_c, wire_c), s.device_id,
                                           s.peer_recv.slice(bulk_off + off_c, wire_c), s.peer_device_id, wire_c);
            !st.ok()) {
            return st;
        }
        cp.chunk = c;
        hipLaunchKernelGGL((k_p2p_bulk_pipe_ctl<1u>), dim3(1), dim3(32), 0, cs_h, cp);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(pipe post)"); !st.ok()) return st;
    }
    if (Status st = cs.record_event(*s.copy_done_ev); !st.ok()) return st;
    // 3. launch stream: ONE 1-wave wait for chunk 0, then the fused reduce + ack kernels (each waits for the next chunk itself)
    cp.chunk = 0u;
    hipLaunchKernelGGL((k_p2p_bulk_pipe_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(pipe wait)"); !st.ok()) return st;
    for (uint32_t c = 0u; c < C; ++c) {
        const uint64_t ne_c = uint64_t(nt[c]) * hidden;
        if (c + 1u == C) {
            // every `cs` reader of seq[0] / local_send of this call must be done before the counter advances (the last fused
            // kernel stores it)
            if (Status st = stream.wait_event(*s.copy_done_ev); !st.ok()) return st;
        }
        P2PPipeReduceParams rp{};
        rp.bulk.base            = prm;
        rp.bulk.base.h          = prm.h + uint64_t(t0[c]) * prm.hc * hidden;
        rp.bulk.base.inj        = prm.inj + uint64_t(t0[c]) * prm.hc;
        rp.bulk.base.n_vec      = ne_c / 4u;
        rp.bulk.base.local_recv = bulk_base + uint64_t(c) * QPC * qstride;
        rp.bulk.send            = send_base + uint64_t(c) * QPC * qstride;
        rp.peer_flags           = peer_pipe;
        rp.local_flags          = local_pipe;
        rp.seq                  = pipe_seq;
        rp.arrive               = arrive + c;
        rp.ack_q0               = c * QPC;
        rp.ack_nq               = QPC;
        rp.next_chunk           = c + 1u;
        rp.has_next             = (c + 1u < C) ? 1u : 0u;
        rp.advance              = (c + 1u == C) ? 1u : 0u;
        launch_pipe_reduce_dispatch(hs, rp, round_bf16);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(pipe fused reduce)"); !st.ok()) return st;
    }
    return Status::Ok();
}

// [P19-W2] Exact F32-wire AllReduce + hc_write on the bulk channel (MAGNETO_Q4_P2P_BULK_ATTN_P19; eager only). The 4 B / element
// F32 partial `input` is the wire itself, so there is NO pack kernel: gate (`k_p2p_bulk_ctl<0>`: the peer finished reading our previous
// bulk payload) -> copy-engine peer copy of `input` straight into the peer's bulk region -> post / wait (`k_p2p_bulk_ctl<1>`) -> local
// reduce + hc_write (`k_p2p_bulk_f32_hc_write`, vec8 step 5 verbatim => h 0-bit-diff vs the F32 vec8 / vec8_chunked kernels) -> ack
// (`k_p2p_bulk_ctl<2>`). Same flag words / counters / bulk region as modes 2 / 3 / 4, so it interleaves freely with every other bulk
// call on the state and a peer may run ANY sequence of the same call number. `wire_bytes` = ne * 4 <= slot_bytes (validated).
Status launch_hc_write_bulk_f32(HipStream& stream, const P2PAllReduceState& s, P2PHcWriteParams prm, const DeviceView& input,
                                bool round_bf16, uint64_t wire_bytes) {
    const hipStream_t hs       = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    bulk_off = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    prm.local_recv             = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;
    const P2PBulkCtlParams cp  = bulk_ctl_params(s);
    P2PHcBulkParams        bp{};
    bp.base = prm;
    bp.send = nullptr;  // unused: the F32 wire is read from `base.in`

    hipLaunchKernelGGL((k_p2p_bulk_ctl<0u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk f32 gate)"); !st.ok()) return st;
    if (Status st = stream.copy_peer_async(input.slice(0, wire_bytes), s.device_id, s.peer_recv.slice(bulk_off, wire_bytes),
                                           s.peer_device_id, wire_bytes);
        !st.ok()) {
        return st;
    }
    hipLaunchKernelGGL((k_p2p_bulk_ctl<1u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk f32 ready)"); !st.ok()) return st;
    launch_hc_write_bulk_f32_reduce_dispatch(hs, bp, round_bf16);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk f32 reduce)"); !st.ok()) return st;
    hipLaunchKernelGGL((k_p2p_bulk_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(bulk f32 ack)");
}

// ---- [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_P31 host side (see the header block) ----------------------------------------------------
constexpr int kP31WireF32  = 0;
constexpr int kP31WireBf16 = 1;
constexpr int kP31WireI8   = 2;

// The mode of an UNPINNED dispatch: the test override when set, else the env / default unless a legacy prefill-route test override is
// pinned (then 0: the pre-P31 suites keep their exact routes).
int p31_bulk_mode_for_dispatch() noexcept {
    const int ov = g_p2p_pf_bulk_all_p31_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    const bool pinned = g_p2p_prefill_mode_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_bulk_opt_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_sdma_bulk_p17_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_vec8_chunk_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_bulk_attn_p19_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_8k_bulk_p20_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_pipe_chunks_override.load(std::memory_order_relaxed) >= 0;
    return pinned ? 0 : p2p_pf_bulk_all_p31_env();
}

uint64_t p31_wire_bytes64(int wire, uint64_t ne) noexcept {
    return wire == kP31WireF32 ? ne * 4u : (wire == kP31WireBf16 ? ne * 2u : ne + ne / 32u);
}

// The P31 wire of this call (0 F32 / 1 BF16 / 2 INT8) or -1 when the P31 route is not taken. A pure function of (knobs, args, the
// symmetric state, the stream's capture status / identity): identical on both ranks.
int p31_route_wire(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a, bool capturing) noexcept {
    const int mode = p31_bulk_mode_for_dispatch();
    if (mode == 0 || capturing || a.recurrent || a.num_tokens == 0u) return -1;
    if (a.num_tokens < p2p_pf_p2p_bulk_all_p31_min_tokens() || a.num_tokens < kP2PChunks) return -1;
    if (a.hidden == 0u || (a.hidden & 7u) != 0u || a.hc == 0u) return -1;
    if (!s.connected() || !has_bulk_channel(s) || !s.pipe_connected || !s.pipe_capable() || s.copy_stream == nullptr) return -1;
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return -1;
    if (stream.native_handle() == s.copy_stream->native_handle()) return -1;
    int wire = kP31WireF32;
    if (a.wire_bf16) wire = (mode >= 2 && (a.hidden & 63u) == 0u) ? kP31WireI8 : kP31WireBf16;
    // Chunk 0 is the largest (ceil(T / 4) tokens) and must fit ONE fixed bulk quarter.
    const uint64_t qstride = (s.slot_bytes / kP2PChunks) & ~uint64_t(255u);
    const uint64_t nt0     = (uint64_t(a.num_tokens) + kP2PChunks - 1u) / kP2PChunks;
    if (qstride == 0u || p31_wire_bytes64(wire, nt0 * a.hidden) > qstride) return -1;
    return wire;
}

// [P31] fused per-chunk reduce + hc_write + ack (+ relay) dispatch for the F32 / BF16 wire (grid kPipeBlocks x kPipeThreads).
void launch_pipe_p31_reduce_dispatch(hipStream_t stream, const P2PPipeReduceParams& prm, bool round_bf16, bool wire_bf16) {
    const bool hc4   = (prm.bulk.base.hc == 4u);
    const bool h2048 = (prm.bulk.base.hidden == 2048u);
#define Q4_P2P_P31R(W, R, HC4, H2K)                                                                             \
    hipLaunchKernelGGL((k_p2p_bulk_pipe_p31_hc_write<W, R, HC4, H2K>), dim3(kPipeBlocks), dim3(kPipeThreads), 0, \
                       stream, prm)
#define Q4_P2P_P31R_W(W)                                          \
    do {                                                          \
        if (round_bf16) {                                         \
            if (hc4 && h2048) Q4_P2P_P31R(W, true, true, true);   \
            else if (hc4)     Q4_P2P_P31R(W, true, true, false);  \
            else              Q4_P2P_P31R(W, true, false, false); \
        } else {                                                  \
            if (hc4 && h2048) Q4_P2P_P31R(W, false, true, true);  \
            else if (hc4)     Q4_P2P_P31R(W, false, true, false); \
            else              Q4_P2P_P31R(W, false, false, false);\
        }                                                         \
    } while (0)
    if (wire_bf16) {
        Q4_P2P_P31R_W(true);
    } else {
        Q4_P2P_P31R_W(false);
    }
#undef Q4_P2P_P31R_W
#undef Q4_P2P_P31R
}

// [P31] The mode-4 pipe sequence of `launch_hc_write_bulk_pipe` with C = kP2PChunks = 4 (QPC = 1: chunk c <-> quarter c) and a
// selectable wire. Per call (eager only, `stream` != the copy stream; both validated by p31_route_wire):
//   hs : per chunk c: gate (+ pack for BF16 / INT8) -> record pack_ev[c]          (ALL before any wait kernel: loopback-safe)
//   cs : per chunk c: wait pack_ev[c] -> SDMA copy of chunk c into the peer's quarter c -> 1-thread post DATA[c] = n; copy_done_ev
//        (the F32 wire copies straight from `input`; the copy stream never spins on the peer)
//   hs : ONE 1-wave wait for DATA[0]; per chunk c: [last: wait copy_done_ev] fused reduce + hc_write + ACK[c] (+ relay wait DATA[c+1];
//        the last chunk advances the pipe counter).
// Deadlock-freedom is mode 4's (gate(c, n) waits only for the peer's ACK of call n - 1, posted by its reduces of call n - 1, which
// need only our DATA of call n - 1, posted by our copy stream behind our pack events of call n - 1).
Status launch_hc_write_bulk_pipe_p31(HipStream& stream, const P2PAllReduceState& s, P2PHcWriteParams prm, bool round_bf16,
                                     uint32_t num_tokens, uint32_t hidden, int wire, const DeviceView& input) {
    constexpr uint32_t C = kP2PChunks;
    uint32_t           nt[C] = {};
    uint32_t           t0[C] = {};
    {
        const uint32_t base = num_tokens / C;
        const uint32_t rem  = num_tokens % C;
        uint32_t       acc  = 0u;
        for (uint32_t c = 0u; c < C; ++c) {
            nt[c] = base + (c < rem ? 1u : 0u);
            t0[c] = acc;
            acc += nt[c];
        }
    }
    const uint64_t qstride = (s.slot_bytes / kP2PChunks) & ~uint64_t(255u);
    HipStream&     cs      = *s.copy_stream;

    const hipStream_t hs        = static_cast<hipStream_t>(stream.native_handle());
    const hipStream_t cs_h      = static_cast<hipStream_t>(cs.native_handle());
    const uint64_t    bulk_off  = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    uint8_t* const    send_base = static_cast<uint8_t*>(s.local_send.dev_ptr());
    const uint8_t*    bulk_base = static_cast<const uint8_t*>(s.recv.dev_ptr()) + bulk_off;
    uint64_t* const   peer_pipe  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkPipeFlagsOffsetU64;
    uint64_t* const   local_pipe = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64;
    uint8_t* const    pipe_ctrl  = static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlBulkPipeOffset;
    uint64_t* const   pipe_seq   = reinterpret_cast<uint64_t*>(pipe_ctrl);
    uint32_t* const   arrive     = reinterpret_cast<uint32_t*>(pipe_ctrl + kP2PPipeArriveOffset);

    P2PBulkPipeCtlParams cp{};
    cp.peer_flags  = peer_pipe;
    cp.local_flags = local_pipe;
    cp.seq         = pipe_seq;
    cp.err         = prm.err;
    cp.spin_limit  = prm.spin_limit;
    cp.spin_sleep  = prm.spin_sleep;

    // 1. per chunk: gate (+ pack) on the launch stream, then its "packed" event
    for (uint32_t c = 0u; c < C; ++c) {
        const uint64_t ne_c = uint64_t(nt[c]) * hidden;
        P2PBulkPackParams pk{};
        pk.in              = prm.in + uint64_t(t0[c]) * hidden;
        pk.send            = send_base + uint64_t(c) * qstride;
        pk.n_vec2          = ne_c / 8u;
        pk.gate.enable     = 1u;
        pk.gate.q0         = c;
        pk.gate.nq         = 1u;
        pk.gate.spin_sleep = prm.spin_sleep;
        pk.gate.ack_flags  = local_pipe + uint64_t(kP2PChunks) * kP2PFlagStrideU64;
        pk.gate.pipe_seq   = pipe_seq;
        pk.gate.m3_ack     = static_cast<const uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64 + kP2PFlagStrideU64;
        pk.gate.m3_seq     = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlBulkOffset);
        pk.gate.err        = prm.err;
        pk.gate.spin_limit = prm.spin_limit;
        if (wire == kP31WireI8) {
            hipLaunchKernelGGL(k_p2p_bulk_pack_i8, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
        } else if (wire == kP31WireBf16) {
            hipLaunchKernelGGL(k_p2p_bulk_pack_bf16_gated_p31, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
        } else {
            hipLaunchKernelGGL(k_p2p_bulk_gate_p31, dim3(1), dim3(32), 0, hs, pk);
        }
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(p31 gate / pack)"); !st.ok()) return st;
        if (Status st = stream.record_event(*s.pack_ev[c]); !st.ok()) return st;
    }
    // 2. copy stream: wait the same-device pack event -> SDMA copy -> post DATA[c]; then "all copies done"
    for (uint32_t c = 0u; c < C; ++c) {
        const uint64_t ne_c   = uint64_t(nt[c]) * hidden;
        const uint64_t wire_c = p31_wire_bytes64(wire, ne_c);
        const uint64_t off_c  = uint64_t(c) * qstride;
        if (Status st = cs.wait_event(*s.pack_ev[c]); !st.ok()) return st;
        const DeviceView src = (wire == kP31WireF32) ? input.slice(uint64_t(t0[c]) * hidden * 4u, wire_c)
                                                     : s.local_send.view(off_c, wire_c);
        if (Status st = cs.copy_peer_async(src, s.device_id, s.peer_recv.slice(bulk_off + off_c, wire_c), s.peer_device_id, wire_c);
            !st.ok()) {
            return st;
        }
        cp.chunk = c;
        hipLaunchKernelGGL((k_p2p_bulk_pipe_ctl<1u>), dim3(1), dim3(32), 0, cs_h, cp);
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(p31 post)"); !st.ok()) return st;
    }
    if (Status st = cs.record_event(*s.copy_done_ev); !st.ok()) return st;
    // 3. launch stream: ONE 1-wave wait for chunk 0, then the fused reduce + ack kernels (each relays to the next chunk itself)
    cp.chunk = 0u;
    hipLaunchKernelGGL((k_p2p_bulk_pipe_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(p31 wait)"); !st.ok()) return st;
    for (uint32_t c = 0u; c < C; ++c) {
        const uint64_t ne_c = uint64_t(nt[c]) * hidden;
        if (c + 1u == C) {
            // every copy-stream reader of this call (pipe seq, local_send / input) is done before the counter advances
            if (Status st = stream.wait_event(*s.copy_done_ev); !st.ok()) return st;
        }
        P2PPipeReduceParams rp{};
        rp.bulk.base            = prm;
        rp.bulk.base.in         = prm.in + uint64_t(t0[c]) * hidden;
        rp.bulk.base.h          = prm.h + uint64_t(t0[c]) * prm.hc * hidden;
        rp.bulk.base.inj        = prm.inj + uint64_t(t0[c]) * prm.hc;
        rp.bulk.base.n_vec      = ne_c / 4u;
        rp.bulk.base.local_recv = bulk_base + uint64_t(c) * qstride;
        rp.bulk.send            = send_base + uint64_t(c) * qstride;
        rp.peer_flags           = peer_pipe;
        rp.local_flags          = local_pipe;
        rp.seq                  = pipe_seq;
        rp.arrive               = arrive + c;
        rp.ack_q0               = c;
        rp.ack_nq               = 1u;
        rp.next_chunk           = c + 1u;
        rp.has_next             = (c + 1u < C) ? 1u : 0u;
        rp.advance              = (c + 1u == C) ? 1u : 0u;
        if (wire == kP31WireI8) {
            launch_pipe_reduce_dispatch(hs, rp, round_bf16);  // the mode-4 INT8 kernel (h 0-bit-diff vs mode 3)
        } else {
            launch_pipe_p31_reduce_dispatch(hs, rp, round_bf16, wire == kP31WireBf16);
        }
        if (Status st = hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(p31 fused reduce)"); !st.ok()) return st;
    }
    return Status::Ok();
}

// [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32 as applied by the routing decision: the test override wins; the env / default value yields while any
// legacy route test override is pinned (so the pre-P32 route suites keep their exact routes).
bool p32_route_active() noexcept {
    const int ov = g_p2p_vec8_fast_p32_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (!p2p_vec8_fast_p32_env()) return false;
    const bool pinned = g_p2p_prefill_mode_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_bulk_opt_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_sdma_bulk_p17_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_vec8_chunk_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_bulk_attn_p19_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_8k_bulk_p20_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_pf_bulk_all_p31_override.load(std::memory_order_relaxed) >= 0 ||
                        g_p2p_pipe_chunks_override.load(std::memory_order_relaxed) >= 0;
    return !pinned;
}

constexpr uint32_t kP32BulkF32MinTokens = 256u;  // [P32] eager F32-wire calls from here on may take the copy-engine BulkF32 route

// [P32] `p2p_hc_write_bulk_f32_supported` with the kP32BulkF32MinTokens floor (same checks, same order).
bool p32_bulk_f32_ok(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden) noexcept {
    if (!p2p_bulk_attn_p19() || num_tokens < kP32BulkF32MinTokens) return false;
    if (hidden == 0u || (hidden & 7u) != 0u) return false;
    if (!s.connected() || !has_bulk_channel(s)) return false;
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return false;
    return uint64_t(num_tokens) * hidden * 4u <= s.slot_bytes;  // the caller already established !capturing
}

// [P32] the 1wg main-channel kernel's shape gate (never reads the capture status: eager == captured). Needs a multi-block state
// (single-block `ar_tiny_` states keep vec8) and T workgroups <= the state's blocks (every seq word is advanced by an owner).
bool p32_1wg_eligible(const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a) noexcept {
    return a.hidden == 2048u && a.hc == 4u && a.num_tokens >= 1u && a.num_tokens <= kP2P1wgMaxTokens && s.num_blocks > 1u &&
           a.num_tokens <= s.num_blocks && uint64_t(a.num_tokens) * 2048u * 4u <= s.slot_bytes;
}

// [P20-W4] The ONE routing function of `launch_p2p_allreduce_hc_write` (the launch switches on its result; `p2p_hc_write_route`
// exposes it). With `a.recurrent == false` and MAGNETO_Q4_P2P_8K_BULK_P20 = 0 it is the pre-P20 decision chain verbatim:
// prefill modes (wire_bf16, T >= kP2PPrefillMinTokens) -> [P19-W2] bulk F32 -> [P18-W4] vec8 chunked -> legacy main-channel kernels.
P2PHcWriteRoute hc_write_route_impl(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a,
                                    bool capturing, bool allow_p32 = true) noexcept {
    using R = P2PHcWriteRoute;
    if (a.num_tokens == 0u) return R::None;
    // [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_P31: every eligible eager prefill call (F32 or BF16 wire) takes the 4-chunk pipe first.
    if (p31_route_wire(stream, s, a, capturing) >= 0) return R::BulkPipeP31;
    const uint64_t ne            = uint64_t(a.num_tokens) * a.hidden;
    const bool     h8            = (a.hidden & 7u) == 0u;
    const bool     use_wire_bf16 = a.wire_bf16 && h8;
    // [P20-W4] a recurrent (decode / verify) call never takes a prefill mode, whatever its T (eager == captured dispatch).
    if (use_wire_bf16 && a.num_tokens >= kP2PPrefillMinTokens && !a.recurrent) {
        const int      mode    = p2p_hc_write_prefill_mode(s, a.num_tokens, true, capturing);
        const uint64_t wire_i8 = ne + (ne / 32u);
        if (mode == 5) {
            if ((a.hidden & 63u) == 0u && wire_i8 <= s.slot_bytes && s.local_send.valid() && s.local_send.size() >= wire_i8) {
                return R::Wi8;
            }
            if (has_bulk_channel(s)) return R::BulkBf16;
            // no bulk channel: the legacy main-channel kernel below
        }
        if (mode == 3 || mode == 4) {
            if ((a.hidden & 63u) == 0u && wire_i8 <= s.slot_bytes) return mode == 4 ? R::BulkPipeI8 : R::BulkI8;
            return R::BulkBf16;
        }
        if (mode == 2) return R::BulkBf16;
        if (mode == 1) return R::Wbf16Chunked;
    }
    if (p2p_hc_write_bulk_f32_supported(stream, s, a.num_tokens, a.hidden, a.wire_bf16)) return R::BulkF32;
    if (!use_wire_bf16 && h8 && a.num_tokens >= kP2PVec8ChunkMinTokens && p2p_vec8_chunk_p18() && has_chunk_channel(s) &&
        !capturing) {
        return R::Vec8Chunked;
    }
    // [P20-W4] MAGNETO_Q4_P2P_8K_BULK_P20: the bulk F32 route was rejected although its knob is on (no symmetric bulk channel /
    // payload > bulk slot): keep the exact F32 wire but overlap the PCIe push of chunk c + 1 with the reduce of chunk c.
    if (!use_wire_bf16 && h8 && a.num_tokens >= kP2PBulkF32MinTokens && p2p_8k_bulk_p20() && p2p_bulk_attn_p19() &&
        has_chunk_channel(s) && !capturing) {
        return R::Vec8Chunked;
    }
    // [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32: take vec8's remaining F32-wire calls off the single-slice main-channel kernel.
    if (allow_p32 && !use_wire_bf16 && h8 && p32_route_active()) {
        if (!capturing && a.num_tokens >= kP2PVec8ChunkMinTokens) {
            if (p32_bulk_f32_ok(stream, s, a.num_tokens, a.hidden)) return R::BulkF32;
            if (has_chunk_channel(s)) return R::Vec8Chunked;
        }
        if (p32_1wg_eligible(s, a)) return R::Vec8FastP32;
    }
    if (use_wire_bf16) return R::Wbf16;
    return h8 ? R::Vec8 : R::Scalar;
}

// [P20-W4] Why a large F32-wire call (T >= kP2PBulkF32MinTokens) did not take the [P19-W2] bulk F32 route (first failing reason of
// `p2p_hc_write_bulk_f32_supported`, in its order). Index into kBulkF32Why.
constexpr const char* kBulkF32Why[] = {"bulk_attn_p19_off", "hidden_align", "not_connected", "no_bulk_channel_local",
                                       "no_bulk_channel_peer_or_flags", "stream_device", "captured", "payload_exceeds_slot",
                                       "unknown"};
constexpr uint32_t    kBulkF32WhyCount = sizeof(kBulkF32Why) / sizeof(kBulkF32Why[0]);
static_assert(kBulkF32WhyCount <= 16u, "two bits per reason in the 32-bit seen mask");
uint32_t bulk_f32_reject_reason(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden) noexcept {
    if (!p2p_bulk_attn_p19()) return 0u;
    if (hidden == 0u || (hidden & 7u) != 0u) return 1u;
    if (!s.connected()) return 2u;
    if (!s.bulk_capable()) return 3u;          // this rank's bulk allocation failed (or the state was created with prefill mode < 2)
    if (!has_bulk_channel(s)) return 4u;       // the peer lacks it (bulk_connected false) or the flag / ctrl tails are missing
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return 5u;
    if (stream_capturing(stream)) return 6u;
    if (uint64_t(num_tokens) * hidden * 4u > s.slot_bytes) return 7u;
    return 8u;
}

bool route_log_p20_enabled() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_ROUTE_LOG_P20");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

// [P32] MAGNETO_Q4_P2P_ROUTE_LOG_P20=1 (exactly "1"; unlike the P20 line this one is OFF by default): ONE stderr line per distinct (T,
// wire_bf16, recurrent, capturing, route) of every call that still reaches Vec8 / Vec8FastP32 (Slot 1 reads the exact T distribution).
// Host side only, bounded (256 distinct keys), never perturbs the launch sequence.
void log_vec8_p32_route_once(const P2PAllReduceHcWriteArgs& a, bool capturing, P2PHcWriteRoute r) noexcept {
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_ROUTE_LOG_P20");
        return e != nullptr && std::string_view(e) == "1";
    }();
    if (!on) return;
    static std::mutex                                       mu;
    static std::set<std::tuple<uint32_t, int, int, int, int>> seen;
    const std::tuple<uint32_t, int, int, int, int>          key(a.num_tokens, a.wire_bf16 ? 1 : 0, a.recurrent ? 1 : 0,
                                                       capturing ? 1 : 0, static_cast<int>(r));
    {
        std::lock_guard<std::mutex> lk(mu);
        if (seen.size() >= 256u || !seen.insert(key).second) return;
    }
    std::fprintf(stderr, "[p2p_allreduce] route-log P32: T=%u wire_bf16=%d recurrent=%d capturing=%d route=%s\n", a.num_tokens,
                 a.wire_bf16 ? 1 : 0, a.recurrent ? 1 : 0, capturing ? 1 : 0, p2p_hc_write_route_name(r));
}

// ONE stderr line per distinct (reason, vec8 flavour) per process; a pure host-side diagnostic (no device state, no enqueue), so it
// never perturbs the launch sequence (both ranks still take the identical route).
void log_f32_vec8_route_once(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a, P2PHcWriteRoute r) noexcept {
    if (!route_log_p20_enabled()) return;
    const uint32_t                 why  = bulk_f32_reject_reason(stream, s, a.num_tokens, a.hidden);
    const uint32_t                 bit  = 1u << (2u * why + (r == P2PHcWriteRoute::Vec8Chunked ? 1u : 0u));
    static std::atomic<uint32_t>   seen{0u};
    if ((seen.fetch_or(bit, std::memory_order_relaxed) & bit) != 0u) return;
    std::fprintf(stderr,
                 "[p2p_allreduce] F32-wire hc_write T=%u hidden=%u (rank %d, slot %llu B, bulk_connected=%d) took %s: the [P19-W2] bulk "
                 "F32 route was rejected (%s)\n",
                 a.num_tokens, a.hidden, int(s.rank), static_cast<unsigned long long>(s.slot_bytes), s.bulk_connected ? 1 : 0,
                 p2p_hc_write_route_name(r), kBulkF32Why[why < kBulkF32WhyCount ? why : kBulkF32WhyCount - 1u]);
}

// ---- [P21] MAGNETO_Q4_P2P_PIPE_MHC_P21 host side (see the header block) ----------------------------------------------------------
std::atomic<int>      g_p2p_pipe_mhc_p21_override{-1};
std::atomic<uint64_t> g_p2p_pipe_mhc_p21_launches{0u};

// Pipe-channel pointers of a state (the mode-4 layout of `launch_hc_write_bulk_pipe`, chunk q <-> quarter q).
struct PipeMhcPtrs {
    uint64_t       bulk_off;    // byte offset of the bulk region in recv / peer_recv
    uint64_t       qstride;     // quarter stride of the bulk region / local_send
    uint8_t*       send_base;   // local_send
    const uint8_t* bulk_base;   // own bulk recv region (written by the peer's copies)
    uint64_t*      peer_pipe;   // peer pipe flag bank (DATA[q] at + q * stride, ACK[q] at + (kP2PChunks + q) * stride)
    uint64_t*      local_pipe;  // own pipe flag bank (written by the peer)
    uint64_t*      pipe_seq;    // own pipe call counter
    uint32_t*      arrive;      // own per-chunk arrival counters [kP2PChunks]
    uint32_t*      err;         // own error word
};

PipeMhcPtrs pipe_mhc_ptrs(const P2PAllReduceState& s) noexcept {
    auto* const ctrl = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    PipeMhcPtrs p{};
    p.bulk_off   = 2u * s.slot_bytes + kP2P1wgRecvBytes;
    p.qstride    = (s.slot_bytes / kP2PChunks) & ~uint64_t(255u);
    p.send_base  = static_cast<uint8_t*>(s.local_send.dev_ptr());
    p.bulk_base  = static_cast<const uint8_t*>(s.recv.dev_ptr()) + p.bulk_off;
    p.peer_pipe  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PBulkPipeFlagsOffsetU64;
    p.local_pipe = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PBulkPipeFlagsOffsetU64;
    p.pipe_seq   = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlBulkPipeOffset);
    p.arrive     = reinterpret_cast<uint32_t*>(ctrl + kP2PCtrlBulkPipeOffset + kP2PPipeArriveOffset);
    p.err        = reinterpret_cast<uint32_t*>(ctrl + kP2PCtrlSeqBytes);
    return p;
}

// prepare: (1) `stream`: gated INT8 pack of every chunk + its pack_ev[q] record (ALL before any wait kernel: loopback-safe);
// (2) copy stream: per chunk wait pack_ev[q] -> SDMA copy into the peer's quarter q -> 1-thread DATA[q] post; then copy_done_ev.
// The gate of pack(q) is the mode-4 gate of quarter q (peer's ACK[q] >= n - 1) + the cross-mode guard (peer's mode-2 / 3 ack >= our
// mode-2 / 3 counter).
Status pipe_mhc_prepare_seq(HipStream& stream, const P2PAllReduceState& s, const float* in, uint32_t hidden,
                            const std::array<uint32_t, kP2PChunks>& tok_off, const std::array<uint32_t, kP2PChunks>& tok_cnt) {
    const PipeMhcPtrs pp = pipe_mhc_ptrs(s);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    HipStream&        cs = *s.copy_stream;
    const hipStream_t cs_h = static_cast<hipStream_t>(cs.native_handle());
    const uint32_t    spin_sleep = p2p_spin_sleep();
    auto* const       ctrl = static_cast<const uint8_t*>(s.ctrl.dev_ptr());

    for (uint32_t c = 0u; c < kP2PPipeMhcChunks; ++c) {
        const uint64_t    ne_c = uint64_t(tok_cnt[c]) * hidden;
        P2PBulkPackParams pk{};
        pk.in              = in + uint64_t(tok_off[c]) * hidden;
        pk.send            = pp.send_base + uint64_t(c) * pp.qstride;
        pk.n_vec2          = ne_c / 8u;
        pk.gate.enable     = 1u;
        pk.gate.q0         = c;
        pk.gate.nq         = 1u;
        pk.gate.spin_sleep = spin_sleep;
        pk.gate.ack_flags  = pp.local_pipe + uint64_t(kP2PChunks) * kP2PFlagStrideU64;
        pk.gate.pipe_seq   = pp.pipe_seq;
        pk.gate.m3_ack     = static_cast<const uint64_t*>(s.flags.dev_ptr()) + kP2PBulkFlagsOffsetU64 + kP2PFlagStrideU64;
        pk.gate.m3_seq     = reinterpret_cast<const uint64_t*>(ctrl + kP2PCtrlBulkOffset);
        pk.gate.err        = pp.err;
        pk.gate.spin_limit = s.spin_limit;
        hipLaunchKernelGGL(k_p2p_bulk_pack_i8, dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, pk);
        if (Status st = hip_err(hipGetLastError(), "bulk_i8_pipe(pack)"); !st.ok()) return st;
        if (Status st = stream.record_event(*s.pack_ev[c]); !st.ok()) return st;
    }
    P2PBulkPipeCtlParams cp{};
    cp.peer_flags  = pp.peer_pipe;
    cp.local_flags = pp.local_pipe;
    cp.seq         = pp.pipe_seq;
    cp.err         = pp.err;
    cp.spin_limit  = s.spin_limit;
    cp.spin_sleep  = spin_sleep;
    for (uint32_t c = 0u; c < kP2PPipeMhcChunks; ++c) {
        const uint64_t ne_c   = uint64_t(tok_cnt[c]) * hidden;
        const uint64_t wire_c = ne_c + ne_c / 32u;
        const uint64_t off_c  = uint64_t(c) * pp.qstride;
        if (Status st = cs.wait_event(*s.pack_ev[c]); !st.ok()) return st;
        if (Status st = cs.copy_peer_async(s.local_send.view(off_c, wire_c), s.device_id,
                                           s.peer_recv.slice(pp.bulk_off + off_c, wire_c), s.peer_device_id, wire_c);
            !st.ok()) {
            return st;
        }
        cp.chunk = c;
        hipLaunchKernelGGL((k_p2p_bulk_pipe_ctl<1u>), dim3(1), dim3(32), 0, cs_h, cp);
        if (Status st = hip_err(hipGetLastError(), "bulk_i8_pipe(post)"); !st.ok()) return st;
    }
    return cs.record_event(*s.copy_done_ev);
}

// chunk q: ONE 1-wave wait for the peer's DATA[q] on `stream`, [last: wait copy_done_ev -- every copy-stream reader of the pipe counter /
// local_send of this call is done before the counter advances and before the next call's pack], then the reduce + ACK[q] kernel.
Status pipe_mhc_chunk_seq(HipStream& stream, const P2PAllReduceState& s, void* y_out, bool bf16_out, uint32_t hidden, uint32_t q,
                          uint32_t tok_off, uint32_t tok_cnt, bool last) {
    const PipeMhcPtrs pp = pipe_mhc_ptrs(s);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    P2PBulkPipeCtlParams cp{};
    cp.peer_flags  = pp.peer_pipe;
    cp.local_flags = pp.local_pipe;
    cp.seq         = pp.pipe_seq;
    cp.err         = pp.err;
    cp.spin_limit  = s.spin_limit;
    cp.spin_sleep  = p2p_spin_sleep();
    cp.chunk       = q;
    hipLaunchKernelGGL((k_p2p_bulk_pipe_ctl<2u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "bulk_i8_pipe(wait)"); !st.ok()) return st;
    if (last) {
        if (Status st = stream.wait_event(*s.copy_done_ev); !st.ok()) return st;
    }
    const uint64_t   ne_q = uint64_t(tok_cnt) * hidden;
    const uint64_t   eb   = bf16_out ? 2u : 4u;
    P2PPipeOutParams rp{};
    rp.out.send   = pp.send_base + uint64_t(q) * pp.qstride;
    rp.out.recv   = pp.bulk_base + uint64_t(q) * pp.qstride;
    rp.out.y_out  = static_cast<uint8_t*>(y_out) + uint64_t(tok_off) * hidden * eb;
    rp.out.n_vec2 = ne_q / 8u;
    rp.out.err    = pp.err;
    rp.out.rank   = static_cast<uint32_t>(s.rank);
    rp.peer_flags = pp.peer_pipe;
    rp.seq        = pp.pipe_seq;
    rp.arrive     = pp.arrive + q;
    rp.ack_q0     = q;
    rp.ack_nq     = 1u;
    rp.advance    = last ? 1u : 0u;
    if (bf16_out) {
        hipLaunchKernelGGL((k_p2p_bulk_pipe_i8_reduce_out<true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, rp);
    } else {
        hipLaunchKernelGGL((k_p2p_bulk_pipe_i8_reduce_out<false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, rp);
    }
    return hip_err(hipGetLastError(), "bulk_i8_pipe(reduce + ack)");
}

// ---- [P30] MAGNETO_Q4_P2P_SDMA_PULL_P30: lossless zero-CU PULL SDMA AllReduce (see the header block) --------------------------------
// Own channel: flag bank 6 (READY, ACK; 64 B words written only by the peer) + the pull call counter in the error line
// (ctrl + kP2PCtrlPullP30Offset). n = counter + 1 is the call number; every flag value is a monotone call number (waits are >= n).
struct P2PPullCtlParams {
    uint64_t* peer_flags;   // PEER bank 6: [0] = READY, [kP2PFlagStrideU64] = ACK
    uint64_t* local_flags;  // own bank 6 (written by the peer)
    uint64_t* seq;          // own pull call counter
    uint32_t* err;          // own error word
    uint64_t  spin_limit;
};

// One-thread flag kernels (grid 1 x 32; only thread 0 works, no barrier):
//   kPhase 0 (K_ready, launch stream): SYSTEM release, then peer.READY = n ("my partial is complete in VRAM"). Post only.
//   kPhase 1 (K_wait,  launch stream): wait own READY >= n (relaxed SYSTEM polls, s_sleep(1) per failed poll, one SYSTEM acquire).
//   kPhase 2 (K_ack,   COPY stream)  : peer.ACK = n ("I finished reading your partial"; the copies precede it in stream order). Post
//                                      only: the copy stream NEVER waits on the peer.
//   kPhase 3 (K_fin,   launch stream): wait own ACK >= n (the peer finished reading OUR partial), then counter = n (also after a
//                                      timeout, so both ranks stay in lockstep).
template <uint32_t kPhase>
__global__ __launch_bounds__(32) void k_p2p_pull_ctl_p30(P2PPullCtlParams p) {
    static_assert(kPhase <= 3u, "pull ctl: 0 = ready, 1 = wait ready, 2 = ack (copy stream), 3 = wait ack + advance");
    if (threadIdx.x != 0u) return;
    const uint64_t n = __hip_atomic_load(p.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if constexpr (kPhase == 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // "" = system scope: earlier stores of the stream visible to the peer's SDMA
#endif
        __hip_atomic_store(p.peer_flags, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else if constexpr (kPhase == 1u) {
        (void)p2p_wait_flag(p.local_flags, n, p.spin_limit, 1u, p.err);
    } else if constexpr (kPhase == 2u) {
        __hip_atomic_store(p.peer_flags + kP2PFlagStrideU64, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        (void)p2p_spin_flag(p.local_flags + kP2PFlagStrideU64, n, p.spin_limit, 1u, p.err);
        __hip_atomic_store(p.seq, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

struct P2PPullReduceParams {
    const uint8_t* own;    // own partial, slice base
    const uint8_t* peer;   // landing (the pulled peer partial), slice base; may equal y_out exactly (in-place, same element size)
    uint8_t*       y_out;  // slice base
    uint64_t       n_vec;  // 8-element vectors of the slice
    uint32_t*      err;
    uint32_t       rank;   // 0 | 1: y = x_rank0 + x_rank1 in this FIXED order on both ranks
};

// y = f32(x_rank0) + f32(x_rank1) (+ 1x RNE to BF16), 8 elements per thread, grid-stride. Same element -> same thread, so the
// in-place form (peer == y_out) is race-free. Legacy-reduce contract: an earlier timeout (error word) skips everything (uniform);
// every wave acquires (SYSTEM) before reading the SDMA-written landing buffer.
template <bool kInBf16, bool kOutBf16>
__global__ __launch_bounds__(kBulkThreads) void k_p2p_pull_reduce_p30(P2PPullReduceParams q) {
    if (__hip_atomic_load(q.err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) return;
    p2p_acquire_system();
    const bool     r0     = (q.rank == 0u);
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.n_vec; v += stride) {
        float a[8];
        float b[8];
        float y[8];
        load_f32<kInBf16, 8u>(q.own, v, a);
        load_f32<kInBf16, 8u>(q.peer, v, b);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) y[j] = (r0 ? a[j] : b[j]) + (r0 ? b[j] : a[j]);
        store_f32<kOutBf16, 8u>(q.y_out, v, y);
    }
}

std::atomic<int>      g_p2p_sdma_pull_p30_override{-1};  // MAGNETO_Q4_P2P_SDMA_PULL_P30 test override (-1 env / default on)
std::atomic<uint64_t> g_p2p_sdma_pull_p30_launches{0u};  // successful pull calls (begin)

P2PPullCtlParams pull_ctl_params(const P2PAllReduceState& s) {
    auto* const      ctrl = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    P2PPullCtlParams p{};
    p.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PPullFlagsOffsetU64;
    p.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PPullFlagsOffsetU64;
    p.seq         = reinterpret_cast<uint64_t*>(ctrl + kP2PCtrlPullP30Offset);
    p.err         = reinterpret_cast<uint32_t*>(ctrl + kP2PCtrlSeqBytes);
    p.spin_limit  = s.spin_limit;
    return p;
}

} // namespace

// ============================================================================
// Public host API
// ============================================================================

Status p2p_allreduce_create(HipDevice& dev, int32_t rank, uint64_t max_payload_bytes, uint32_t num_blocks,
                            P2PAllReduceState* out) {
    if (out == nullptr) return bad("create: out is null");
    if (rank != 0 && rank != 1) return bad("create: rank must be 0 or 1, got " + std::to_string(rank));
    if (num_blocks == 0u) num_blocks = kP2PDefaultBlocks;
    if (num_blocks > kP2PMaxBlocks) {
        return bad("create: num_blocks " + std::to_string(num_blocks) + " exceeds kP2PMaxBlocks (64)");
    }
    if (max_payload_bytes == 0u || max_payload_bytes > (1ULL << 40)) {
        return bad("create: max_payload_bytes must be in (0, 1 TiB]");
    }
    const uint64_t slot = (max_payload_bytes + kP2PSlotAlign - 1u) & ~(kP2PSlotAlign - 1u);

    P2PAllReduceState s;
    s.rank       = rank;
    s.device_id  = dev.caps().device_id;
    s.num_blocks = num_blocks;
    s.slot_bytes = slot;
    // [2][slot] main channel + [2][kP2P1wgSlotBytes] 1wg channel (+ one `slot` bulk region for mode 2; all written only by
    // the peer). [P16-W4] The mode-2 buffers (bulk recv region + local_send, +2 * slot per rank) are allocated only when
    // the requested prefill mode is >= 2 (mode 3 = INT8 wire on the same bulk channel, mode 4 = its pipelined variant) and
    // the slot can hold a T >= kP2PPrefillMinTokens payload; ANY failure to get them silently degrades this state to mode 1
    // (never fails create).
    bool bulk = false;
    if (const int pm = p2p_prefill_mode(); pm >= 2 && slot >= kP2PBulkMinSlotBytes) {
        if (dev.alloc_finegrained(3u * slot + kP2P1wgRecvBytes, &s.recv).ok() &&
            dev.alloc_device(slot, &s.local_send).ok()) {
            bulk = true;
        } else {
            s.recv.reset();
            s.local_send.reset();
            (void)hipGetLastError();  // a failed hipMalloc leaves a sticky error that later launches would report
        }
    }
    if (!bulk) {
        if (Status st = dev.alloc_finegrained(2u * slot + kP2P1wgRecvBytes, &s.recv); !st.ok()) return st;
    }
    if (Status st = dev.alloc_finegrained(kP2PFlagsBytes, &s.flags); !st.ok()) return st;
    if (Status st = dev.alloc_device(kP2PCtrlBytes, &s.ctrl); !st.ok()) return st;
    // [P31] mwg sub-channel (fine-grained: its flag and data words are written by the peer). Non-fatal: a failure leaves the buffer
    // empty, `mwg_connected` then stays false on BOTH ranks and the decode dispatch keeps the 1wg kernels.
    if (!dev.alloc_finegrained(kP2PMwgBytes, &s.mwg).ok()) {
        s.mwg.reset();
        (void)hipGetLastError();
    }
    // [SubFrame] disjoint single-flag receive ring ([2][slot_bytes] fine-grained). Allocated ONLY when opted in
    // (`MAGNETO_Q4_P2P_SINGLE_FLAG=1`, `MAGNETO_Q4_PF_SP2=1`, or test override); non-fatal on allocation failure.
    if (p2p_sf_channel_requested()) {
        if (!dev.alloc_finegrained(2u * slot, &s.sf_recv).ok()) {
            s.sf_recv.reset();
            (void)hipGetLastError();
        }
    }

    HipStream& stream = dev.compute_stream();
    if (Status st = stream.memset_async(s.recv.view(), 0u, s.recv.size()); !st.ok()) return st;
    if (s.sf_recv.valid()) {
        if (Status st = stream.memset_async(s.sf_recv.view(), 0u, s.sf_recv.size()); !st.ok()) return st;
    }
    if (Status st = zero_sync_state(stream, s); !st.ok()) return st;
    if (Status st = stream.synchronize(); !st.ok()) return st;

    // [P16-W6 / W7] mode-4 pipeline: a PRIVATE non-blocking copy stream of this device (isolated from the shared
    // `transfer_stream()`; falls back to it only if the creation fails: still correct, just not isolated) + same-device events
    // (bound to this device by the stream's create_event). Any failure leaves the state bulk-capable but not pipe-capable
    // (mode 4 then runs as mode 3). `copy_stream` points at the heap object, so the later move of `s` keeps it valid.
    if (bulk) {
        s.own_copy_stream = P2POwnedStream::create(s.device_id);
        s.copy_stream     = s.own_copy_stream ? s.own_copy_stream.get() : &dev.transfer_stream();
    } else {
        s.copy_stream = &dev.transfer_stream();
    }
    if (bulk) {
        bool events_ok = true;
        for (uint32_t c = 0u; c < kP2PChunks && events_ok; ++c) {
            events_ok = stream.create_event(false, &s.pack_ev[c]).ok();
        }
        if (events_ok) events_ok = stream.create_event(false, &s.copy_done_ev).ok();
        if (!events_ok) {
            for (std::unique_ptr<HipEvent>& e : s.pack_ev) e.reset();
            s.copy_done_ev.reset();
            (void)hipGetLastError();
        }
    }

    *out = std::move(s);
    return Status::Ok();
}

Status p2p_allreduce_connect(P2PAllReduceState& a, P2PAllReduceState& b) {
    if (&a == &b) return bad("connect: use p2p_allreduce_connect_loopback for a self-peer");
    if (!a.created() || !b.created()) return bad("connect: both states must be created first");
    if (a.rank == b.rank) return bad("connect: ranks must differ (0 <-> 1)");
    if (a.slot_bytes != b.slot_bytes) return bad("connect: slot_bytes mismatch between ranks");
    if (a.num_blocks != b.num_blocks) return bad("connect: num_blocks mismatch between ranks");
    a.peer_recv      = b.recv.view();
    a.peer_flags     = b.flags.view();
    a.peer_device_id = b.device_id;
    b.peer_recv      = a.recv.view();
    b.peer_flags     = a.flags.view();
    b.peer_device_id = a.device_id;
    // Mode 2 needs the buffers on BOTH ranks (symmetric decision).
    a.bulk_connected = b.bulk_connected = (a.bulk_capable() && b.bulk_capable());
    // Mode 4 additionally needs the copy stream + events on BOTH ranks (symmetric decision).
    a.pipe_connected = b.pipe_connected = (a.pipe_capable() && b.pipe_capable());
    // [P31] mwg sub-channel on BOTH ranks (symmetric decision).
    const bool mwg_ok = a.mwg.valid() && b.mwg.valid() && a.mwg.size() >= kP2PMwgBytes && b.mwg.size() >= kP2PMwgBytes;
    a.peer_mwg        = mwg_ok ? b.mwg.view() : DeviceView{};
    b.peer_mwg        = mwg_ok ? a.mwg.view() : DeviceView{};
    a.mwg_connected = b.mwg_connected = mwg_ok;
    // [SubFrame] single-flag disjoint receive ring on BOTH ranks (symmetric decision).
    const bool sf_ok = a.sf_capable() && b.sf_capable();
    a.peer_sf_recv   = sf_ok ? b.sf_recv.view() : DeviceView{};
    b.peer_sf_recv   = sf_ok ? a.sf_recv.view() : DeviceView{};
    a.sf_connected = b.sf_connected = sf_ok;
    return Status::Ok();
}

Status p2p_allreduce_connect_loopback(P2PAllReduceState& s) {
    if (!s.created()) return bad("connect_loopback: state must be created first");
    s.peer_recv      = s.recv.view();
    s.peer_flags     = s.flags.view();
    s.peer_device_id = s.device_id;
    s.bulk_connected = s.bulk_capable();
    s.pipe_connected = s.pipe_capable();
    // [P31] mwg sub-channel: the peer is this rank itself.
    s.mwg_connected = s.mwg.valid() && s.mwg.size() >= kP2PMwgBytes;
    s.peer_mwg      = s.mwg_connected ? s.mwg.view() : DeviceView{};
    // [SubFrame] single-flag disjoint receive ring: the peer is this rank itself.
    s.sf_connected  = s.sf_capable();
    s.peer_sf_recv  = s.sf_connected ? s.sf_recv.view() : DeviceView{};
    return Status::Ok();
}

Status p2p_allreduce_reset(HipStream& stream_a, P2PAllReduceState& a, HipStream& stream_b, P2PAllReduceState& b) {
    if (!a.created() || !b.created()) return bad("reset: both states must be created");
    if (stream_a.device_id() >= 0 && stream_a.device_id() != a.device_id) return bad("reset: stream_a is on the wrong device");
    if (stream_b.device_id() >= 0 && stream_b.device_id() != b.device_id) return bad("reset: stream_b is on the wrong device");
    if (Status st = stream_a.synchronize(); !st.ok()) return st;
    if (Status st = stream_b.synchronize(); !st.ok()) return st;
    // [P16-W6 / W7] the mode-4 copy streams (the states' private streams) must be idle too (syncing one twice is harmless).
    if (a.copy_stream != nullptr) {
        ScopedDevice guard(a.device_id);
        if (Status st = a.copy_stream->synchronize(); !st.ok()) return st;
    }
    if (&b != &a && b.copy_stream != nullptr) {
        ScopedDevice guard(b.device_id);
        if (Status st = b.copy_stream->synchronize(); !st.ok()) return st;
    }
    if (Status st = zero_sync_state(stream_a, a); !st.ok()) return st;
    if (&b != &a) {
        if (Status st = zero_sync_state(stream_b, b); !st.ok()) return st;
    }
    if (Status st = stream_a.synchronize(); !st.ok()) return st;
    return stream_b.synchronize();
}

Status p2p_allreduce_read_error(HipStream& stream, const P2PAllReduceState& s, uint32_t* out_err) {
    if (out_err == nullptr) return bad("read_error: out_err is null");
    if (!s.created()) return bad("read_error: state not created");
    *out_err = 0u;
    return stream.download_sync(s.ctrl.view(kP2PCtrlSeqBytes, sizeof(uint32_t)), out_err, sizeof(uint32_t));
}

Status launch_p2p_allreduce(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceArgs& a) {
    if (!s.connected()) return bad("launch: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("launch: stream device " + std::to_string(stream.device_id()) + " != state device " +
                   std::to_string(s.device_id));
    }
    if (a.num_elems == 0u) return Status::Ok();  // symmetric no-op: no epoch advance on either rank
    const uint64_t in_b  = p2p_dtype_bytes(a.in_dtype);
    const uint64_t out_b = p2p_dtype_bytes(a.out_dtype);
    if (a.num_elems > s.slot_bytes / in_b) {
        return bad("launch: payload of " + std::to_string(a.num_elems) + " elems exceeds slot_bytes " +
                   std::to_string(s.slot_bytes));
    }
    const uint64_t in_bytes  = a.num_elems * in_b;
    const uint64_t out_bytes = a.num_elems * out_b;
    if (!a.input.valid() || a.input.size < in_bytes) return bad("launch: input view too small");
    if (!a.output.valid() || a.output.size < out_bytes) return bad("launch: output view too small");
    const bool has_res = (a.residual.dev_ptr != nullptr);
    if (has_res && a.residual.size < out_bytes) return bad("launch: residual view too small");
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.output.dev_ptr) ||
        (has_res && !aligned16(a.residual.dev_ptr))) {
        return bad("launch: input / output / residual must be 16 B aligned");
    }
    // Element-wise in-place is safe only for identical element mappings (same base + same dtype).
    if (overlaps(a.input.dev_ptr, in_bytes, a.output.dev_ptr, out_bytes) &&
        !(a.input.dev_ptr == a.output.dev_ptr && a.in_dtype == a.out_dtype)) {
        return bad("launch: output may alias input only exactly and with in_dtype == out_dtype");
    }
    if (has_res && overlaps(a.residual.dev_ptr, out_bytes, a.output.dev_ptr, out_bytes) &&
        a.residual.dev_ptr != a.output.dev_ptr) {
        return bad("launch: output may alias residual only exactly");
    }
    if (has_res && overlaps(a.residual.dev_ptr, out_bytes, a.input.dev_ptr, in_bytes) &&
        !(a.residual.dev_ptr == a.input.dev_ptr && a.in_dtype == a.out_dtype)) {
        return bad("launch: residual may alias input only exactly and with in_dtype == out_dtype");
    }

    P2PKernelParams prm{};
    prm.in          = static_cast<const uint8_t*>(a.input.dev_ptr);
    prm.out         = static_cast<uint8_t*>(a.output.dev_ptr);
    prm.res         = has_res ? static_cast<const uint8_t*>(a.residual.dev_ptr) : nullptr;
    prm.peer_recv   = static_cast<uint8_t*>(s.peer_recv.dev_ptr);
    prm.local_recv  = static_cast<const uint8_t*>(s.recv.dev_ptr());
    prm.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr);
    prm.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr());
    prm.seq         = static_cast<uint64_t*>(s.ctrl.dev_ptr());
    prm.err         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeqBytes);
    prm.slot_bytes  = s.slot_bytes;
    prm.n_elems     = a.num_elems;
    prm.spin_limit  = s.spin_limit;
    prm.spin_sleep  = p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(s.rank);

    ScopedDevice dev_guard(s.device_id);
    launch_dispatch(static_cast<hipStream_t>(stream.native_handle()), s.num_blocks, prm, a.in_dtype,
                    a.out_dtype, has_res);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce(hipLaunchKernelGGL)");
}

Status launch_p2p_allreduce_hc_write(HipStream& stream, const P2PAllReduceState& s,
                                     const P2PAllReduceHcWriteArgs& a) {
    if (!s.connected()) return bad("launch_hc_write: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("launch_hc_write: stream device != state device");
    }
    if (a.num_tokens == 0u) return Status::Ok();
    if (a.hidden == 0u || (a.hidden & 3u) != 0u || a.hc == 0u) {
        return bad("launch_hc_write: hidden must be a non-zero multiple of 4 and hc > 0");
    }
    const uint64_t ne = uint64_t(a.num_tokens) * a.hidden;
    // wire_bf16 (any T >= 1, hidden % 8 == 0) puts only 2 B / element on the wire.
    const bool use_wire_bf16 = a.wire_bf16 && ((a.hidden & 7u) == 0u);
    if (ne > s.slot_bytes / (use_wire_bf16 ? 2u : 4u)) return bad("launch_hc_write: payload exceeds slot_bytes");
    const uint64_t in_bytes  = ne * 4u;
    const uint64_t h_bytes   = ne * a.hc * 2u;
    const uint64_t inj_bytes = uint64_t(a.num_tokens) * a.hc * 4u;
    if (!a.input.valid() || a.input.size < in_bytes) return bad("launch_hc_write: input view too small");
    if (!a.h.valid() || a.h.size < h_bytes) return bad("launch_hc_write: h view too small");
    if (!a.inj.valid() || a.inj.size < inj_bytes) return bad("launch_hc_write: inj view too small");
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.h.dev_ptr) || !aligned16(a.inj.dev_ptr)) {
        return bad("launch_hc_write: input / h / inj must be 16 B aligned");
    }
    if (overlaps(a.input.dev_ptr, in_bytes, a.h.dev_ptr, h_bytes) ||
        overlaps(a.input.dev_ptr, in_bytes, a.inj.dev_ptr, inj_bytes) ||
        overlaps(a.h.dev_ptr, h_bytes, a.inj.dev_ptr, inj_bytes)) {
        return bad("launch_hc_write: overlapping views");
    }

    P2PHcWriteParams prm{};
    prm.in          = static_cast<const float*>(a.input.dev_ptr);
    prm.h           = static_cast<uint16_t*>(a.h.dev_ptr);
    prm.inj         = static_cast<const float*>(a.inj.dev_ptr);
    prm.peer_recv   = static_cast<uint8_t*>(s.peer_recv.dev_ptr);
    prm.local_recv  = static_cast<const uint8_t*>(s.recv.dev_ptr());
    prm.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr);
    prm.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr());
    prm.seq         = static_cast<uint64_t*>(s.ctrl.dev_ptr());
    prm.err         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeqBytes);
    prm.slot_bytes  = s.slot_bytes;
    prm.n_vec       = ne / 4u;
    prm.spin_limit  = s.spin_limit;
    prm.spin_sleep  = p2p_spin_sleep();
    prm.rank        = static_cast<uint32_t>(s.rank);
    prm.hidden      = a.hidden;
    prm.hc          = a.hc;

    ScopedDevice dev_guard(s.device_id);
    // [P20-W4] ONE routing decision (hc_write_route_impl, also exposed as p2p_hc_write_route): a pure function of (knobs, T, hidden,
    // wire, recurrent, capture status, symmetric state), identical on both ranks. With recurrent == false and
    // MAGNETO_Q4_P2P_8K_BULK_P20 = 0 it is the pre-P20 inline chain verbatim:
    //   [P16-W4] large wire_bf16 eager calls: MAGNETO_Q4_P2P_PREFILL_MODE (0 legacy / 1 chunked / 2 copy-engine BF16 / 3 copy-engine
    //   INT8 [P16-W5] / 4 pipelined copy-engine INT8 [P16-W6] / 5 direct BAR1 INT8 posted writes on the main channel [P16-W9]);
    //   [P16-W9] mode 5 needs hidden % 64 == 0, the blob ne + ne / 32 inside slot_bytes and `local_send` (else mode 2, or without the
    //   bulk channel the legacy kernel); [P16-W5] modes 3 / 4 need hidden % 64 == 0 and the blob inside slot_bytes (else mode 2; mode 4
    //   demotes to mode 3 inside launch_hc_write_bulk_pipe); [P19-W2] eager F32-wire T >= kP2PBulkF32MinTokens calls on a state with
    //   the bulk channel -> copy-engine exact F32; [P18-W4] MAGNETO_Q4_P2P_VEC8_CHUNK_P18 -> chunked vec8 (main channel, one epoch,
    //   chunk flag bank 2); else the legacy wbf16 / vec8 / scalar main-channel kernel.
    const bool            capturing = stream_capturing(stream);
    if (p2p_single_flag_enabled() && !a.recurrent && !capturing && a.num_tokens >= kP2PPrefillMinTokens &&
        (a.hidden & 7u) == 0u && has_sf_channel(s)) {
        return launch_p2p_single_flag_allreduce_hc_write(stream, s, a);
    }
    const P2PHcWriteRoute route     = hc_write_route_impl(stream, s, a, capturing);
    if ((route == P2PHcWriteRoute::BulkF32 || route == P2PHcWriteRoute::Vec8Chunked) && p32_route_active() &&
        hc_write_route_impl(stream, s, a, capturing, /*allow_p32=*/false) == P2PHcWriteRoute::Vec8) {
        g_p2p_vec8_fast_p32_reroutes.fetch_add(1u, std::memory_order_relaxed);  // [P32] a vec8 call this knob rerouted (host enqueue)
    }
    if (!use_wire_bf16 && a.num_tokens >= kP2PBulkF32MinTokens &&
        (route == P2PHcWriteRoute::Vec8 || route == P2PHcWriteRoute::Vec8Chunked)) {
        log_f32_vec8_route_once(stream, s, a, route);  // [P20-W4] diagnostic only (host side, once per reason)
    }
    if (route == P2PHcWriteRoute::Vec8 || route == P2PHcWriteRoute::Vec8FastP32) {
        log_vec8_p32_route_once(a, capturing, route);  // [P32] exact (T, wire, recurrent, capturing, route), MAGNETO_Q4_P2P_ROUTE_LOG_P20=1
    }
    const hipStream_t hs      = static_cast<hipStream_t>(stream.native_handle());
    const uint64_t    wire_i8 = ne + (ne / 32u);
    switch (route) {
        case P2PHcWriteRoute::None:
            return Status::Ok();
        case P2PHcWriteRoute::BulkPipeP31: {
            const int wire = p31_route_wire(stream, s, a, capturing);  // same pure inputs as the routing decision
            if (wire < 0) return bad("launch_hc_write: P31 route without a P31 wire (internal)");
            Status st = launch_hc_write_bulk_pipe_p31(stream, s, prm, a.round_bf16, a.num_tokens, a.hidden, wire, a.input);
            if (st.ok()) {
                g_p2p_pf_bulk_all_p31_launches.fetch_add(1u, std::memory_order_relaxed);
                (wire == kP31WireF32    ? g_p2p_pf_bulk_all_p31_f32_launches
                 : wire == kP31WireBf16 ? g_p2p_pf_bulk_all_p31_bf16_launches
                                        : g_p2p_pf_bulk_all_p31_i8_launches)
                    .fetch_add(1u, std::memory_order_relaxed);
            }
            return st;
        }
        case P2PHcWriteRoute::Wi8: {
            P2PHcWi8Params wp{};
            wp.base = prm;
            wp.send = static_cast<uint8_t*>(s.local_send.dev_ptr());
            launch_hc_write_wi8_dispatch(hs, s.num_blocks, wp, a.round_bf16);
            return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(wi8, hipLaunchKernelGGL)");
        }
        case P2PHcWriteRoute::BulkPipeI8:
            return launch_hc_write_bulk_pipe(stream, s, prm, a.round_bf16, a.num_tokens, a.hidden);
        case P2PHcWriteRoute::BulkI8:
            return launch_hc_write_bulk(stream, s, prm, a.round_bf16, wire_i8, true);
        case P2PHcWriteRoute::BulkBf16:
            return launch_hc_write_bulk(stream, s, prm, a.round_bf16, ne * 2u, false);
        case P2PHcWriteRoute::Wbf16Chunked: {
            P2PHcChunkParams cprm{};
            cprm.base         = prm;
            cprm.peer_cflags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PChunkFlagsOffsetU64;
            cprm.local_cflags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PChunkFlagsOffsetU64;
            launch_hc_write_chunked_dispatch(hs, s.num_blocks, cprm, a.round_bf16);
            return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(chunked, hipLaunchKernelGGL)");
        }
        case P2PHcWriteRoute::BulkF32:
            return launch_hc_write_bulk_f32(stream, s, prm, a.input, a.round_bf16, ne * 4u);
        case P2PHcWriteRoute::Vec8Chunked: {
            P2PHcChunkParams cprm{};
            cprm.base         = prm;
            cprm.peer_cflags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PChunkFlagsOffsetU64;
            cprm.local_cflags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PChunkFlagsOffsetU64;
            launch_hc_write_vec8_chunked_dispatch(hs, s.num_blocks, cprm, a.round_bf16);
            return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(vec8 chunked, hipLaunchKernelGGL)");
        }
        case P2PHcWriteRoute::Vec8FastP32: {
            P2PHcWrite1wgP32Params q{};
            q.base       = prm;
            q.num_blocks = s.num_blocks;
            launch_hc_write_1wg_p32_dispatch(hs, a.num_tokens, q, a.round_bf16);
            const hipError_t e32 = hipGetLastError();
            if (e32 == hipSuccess) g_p2p_vec8_fast_p32_launches.fetch_add(1u, std::memory_order_relaxed);
            return hip_err(e32, "launch_p2p_allreduce_hc_write(vec8 fast p32, hipLaunchKernelGGL)");
        }
        case P2PHcWriteRoute::Scalar:
        case P2PHcWriteRoute::Vec8:
        case P2PHcWriteRoute::Wbf16:
            break;
    }
    launch_hc_write_dispatch(hs, s.num_blocks, prm, a.round_bf16, use_wire_bf16);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write(hipLaunchKernelGGL)");
}

P2PHcWriteRoute p2p_hc_write_route(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a) noexcept {
    return hc_write_route_impl(stream, s, a, stream_capturing(stream));
}

const char* p2p_hc_write_route_name(P2PHcWriteRoute r) noexcept {
    switch (r) {
        case P2PHcWriteRoute::None: return "none";
        case P2PHcWriteRoute::Scalar: return "k_p2p_allreduce_hc_write";
        case P2PHcWriteRoute::Vec8: return "k_p2p_allreduce_hc_write_vec8";
        case P2PHcWriteRoute::Vec8Chunked: return "k_p2p_allreduce_hc_write_vec8_chunked";
        case P2PHcWriteRoute::BulkF32: return "bulk_f32";
        case P2PHcWriteRoute::Wbf16: return "k_p2p_allreduce_hc_write_wbf16";
        case P2PHcWriteRoute::Wbf16Chunked: return "k_p2p_allreduce_hc_write_wbf16_chunked";
        case P2PHcWriteRoute::BulkBf16: return "bulk_bf16";
        case P2PHcWriteRoute::BulkI8: return "bulk_i8";
        case P2PHcWriteRoute::BulkPipeI8: return "bulk_pipe_i8";
        case P2PHcWriteRoute::Wi8: return "wi8";
        case P2PHcWriteRoute::BulkPipeP31: return "bulk_pipe_p31";
        case P2PHcWriteRoute::Vec8FastP32: return "k_p2p_allreduce_hc_write_1wg_p32";
    }
    return "?";
}

Status launch_p2p_allreduce_hc_write_norm(HipStream& stream, const P2PAllReduceState& s,
                                          const P2PHcWriteNormArgs& a) {
    if (!s.connected()) return bad("launch_hc_write_norm: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("launch_hc_write_norm: stream device != state device");
    }
    if (a.num_tokens == 0u) return Status::Ok();  // symmetric no-op: no epoch advance on either rank
    if (a.hidden != kP2PNormHidden || a.hc != kP2PNormHc) {
        return bad("launch_hc_write_norm: only hidden == 2048 and hc == 4 are supported");
    }
    if (a.num_tokens > kP2PNormMaxTokens) {
        return bad("launch_hc_write_norm: num_tokens " + std::to_string(a.num_tokens) + " > " +
                   std::to_string(kP2PNormMaxTokens));
    }
    const uint64_t T          = a.num_tokens;
    const uint64_t ne         = T * kP2PNormHidden;
    const uint64_t wire_bytes = ne * (a.wire_bf16 ? 2u : 4u);
    if (wire_bytes > s.slot_bytes) return bad("launch_hc_write_norm: payload exceeds slot_bytes");
    const uint64_t in_bytes  = ne * 4u;
    const uint64_t h_bytes   = ne * kP2PNormHc * 2u;
    const uint64_t inj_bytes = T * kP2PNormHc * 4u;
    const uint64_t nw_bytes  = uint64_t(kP2PNormHc) * kP2PNormHidden * 2u;
    const uint64_t hn_bytes  = ne * kP2PNormHc * 4u;
    if (!a.input.valid() || a.input.size < in_bytes) return bad("launch_hc_write_norm: input view too small");
    if (!a.h.valid() || a.h.size < h_bytes) return bad("launch_hc_write_norm: h view too small");
    if (!a.inj.valid() || a.inj.size < inj_bytes) return bad("launch_hc_write_norm: inj view too small");
    if (!a.norm_w.valid() || a.norm_w.size < nw_bytes) return bad("launch_hc_write_norm: norm_w view too small");
    if (!a.hn.valid() || a.hn.size < hn_bytes) return bad("launch_hc_write_norm: hn view too small");
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.h.dev_ptr) || !aligned16(a.inj.dev_ptr) ||
        !aligned16(a.norm_w.dev_ptr) || !aligned16(a.hn.dev_ptr)) {
        return bad("launch_hc_write_norm: input / h / inj / norm_w / hn must be 16 B aligned");
    }
    // h and hn are written: neither may overlap any other view (h is read-modify-write in place, once).
    if (overlaps(a.h.dev_ptr, h_bytes, a.hn.dev_ptr, hn_bytes) ||
        overlaps(a.h.dev_ptr, h_bytes, a.input.dev_ptr, in_bytes) ||
        overlaps(a.h.dev_ptr, h_bytes, a.inj.dev_ptr, inj_bytes) ||
        overlaps(a.h.dev_ptr, h_bytes, a.norm_w.dev_ptr, nw_bytes) ||
        overlaps(a.hn.dev_ptr, hn_bytes, a.input.dev_ptr, in_bytes) ||
        overlaps(a.hn.dev_ptr, hn_bytes, a.inj.dev_ptr, inj_bytes) ||
        overlaps(a.hn.dev_ptr, hn_bytes, a.norm_w.dev_ptr, nw_bytes)) {
        return bad("launch_hc_write_norm: h / hn must not overlap any other view");
    }
    if (a.done_buf != nullptr) {
        if ((reinterpret_cast<uintptr_t>(a.done_buf) & 3u) != 0u) return bad("launch_hc_write_norm: done_buf not 4 B aligned");
        if (overlaps(a.done_buf, kP2PDoneBytes, a.h.dev_ptr, h_bytes) ||
            overlaps(a.done_buf, kP2PDoneBytes, a.hn.dev_ptr, hn_bytes) ||
            overlaps(a.done_buf, kP2PDoneBytes, a.input.dev_ptr, in_bytes) ||
            overlaps(a.done_buf, kP2PDoneBytes, a.inj.dev_ptr, inj_bytes) ||
            overlaps(a.done_buf, kP2PDoneBytes, a.norm_w.dev_ptr, nw_bytes)) {
            return bad("launch_hc_write_norm: done_buf must not overlap any other view");
        }
    }

    P2PHcNormParams prm{};
    prm.in          = static_cast<const float*>(a.input.dev_ptr);
    prm.h           = static_cast<uint16_t*>(a.h.dev_ptr);
    prm.inj         = static_cast<const float*>(a.inj.dev_ptr);
    prm.norm_w      = static_cast<const uint16_t*>(a.norm_w.dev_ptr);
    prm.hn          = static_cast<float*>(a.hn.dev_ptr);
    prm.done        = static_cast<uint32_t*>(a.done_buf);
    prm.peer_recv   = static_cast<uint8_t*>(s.peer_recv.dev_ptr);
    prm.local_recv  = static_cast<const uint8_t*>(s.recv.dev_ptr());
    prm.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr);
    prm.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr());
    prm.seq         = static_cast<uint64_t*>(s.ctrl.dev_ptr());
    prm.err         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeqBytes);
    prm.slot_bytes  = s.slot_bytes;
    prm.spin_limit  = s.spin_limit;
    prm.spin_sleep  = p2p_spin_sleep();
    prm.prefetch    = p2p_1wg_prefetch() ? 1u : 0u;
    prm.eps         = a.eps;
    prm.rank        = static_cast<uint32_t>(s.rank);
    prm.num_tokens  = a.num_tokens;

    ScopedDevice dev_guard(s.device_id);
    // The 1wg decision (mode + T + state) is taken exactly ONCE per launch and used for both the grid and the kernel.
    const uint32_t wg_per_tok =
        has_1wg_channel(s) ? p2p_hc_write_norm_1wg_effective_blocks_per_token(a.num_tokens) : 0u;
    if (wg_per_tok != 0u) {
        // [P18-W4] shard decision (identical on both ranks: knob + mode + T): the half-push kernel on ITS OWN sub-channel
        // (shard data slots / flag bank 5 / seq line), so its 2 t / 2 t + 1 seq words only ever advance on shard calls.
        const bool use_shard = (wg_per_tok == 2u) && p2p_1wg_mode() == 2 && p2p_1wg_shard_p18();
        // [P20-W4] MAGNETO_Q4_P2P_1WG_WIDE_P20: a non-shard G = 1 / 2 dispatch runs ONE 512-thread block per token that owns the same
        // G legacy channel indices (same seq1wg / flag / region accounting, see k_p2p_allreduce_hc_write_norm_1wg_wide).
        const bool use_wide = !use_shard && (wg_per_tok == 1u || wg_per_tok == 2u) && p2p_1wg_wide_p20();
        // [P25] MAGNETO_P2P_HC_NORM_P25 (default 1): 2-WG/token x 512-thread single-copy push / single-flag wait on the shard
        // sub-channel (0-bit-diff). With override == -1, yields when an explicit legacy 1wg test override or opt-in mode is pinned.
        const bool use_p25_1wg = p2p_p25_1wg_selected(use_shard, use_wide);
        // [P31] MAGNETO_Q4_DEC_P2P_MWG_P31: 4 WGs / token on the state's own mwg sub-channel (h' / hn 0-bit-diff vs every 1wg kernel).
        if (mwg_p31_selected(s, a.num_tokens, wg_per_tok, use_shard, use_wide, use_p25_1wg)) {
            P2PHcNormParams mp = prm;
            uint8_t* const  lm = static_cast<uint8_t*>(s.mwg.dev_ptr());
            uint8_t* const  pm = static_cast<uint8_t*>(s.peer_mwg.dev_ptr);
            mp.peer_recv       = pm + kP2PMwgDataOffset;
            mp.local_recv      = lm + kP2PMwgDataOffset;
            mp.peer_flags      = reinterpret_cast<uint64_t*>(pm);
            mp.local_flags     = reinterpret_cast<uint64_t*>(lm);
            mp.seq             = reinterpret_cast<uint64_t*>(lm + kP2PMwgSeqOffset);
            mp.slot_bytes      = kP2PMwgSlotBytes;
            const uint32_t wb  = p31_setup_l2_warm(mp, a);
            launch_hc_norm_mwg_p31_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, mp, a.round_bf16,
                                            a.wire_bf16, wb);
            const hipError_t e31 = hipGetLastError();
            if (e31 == hipSuccess) {
                g_p2p_dec_mwg_p31_launches.fetch_add(1u, std::memory_order_relaxed);
                if (wb != 0u) g_p2p_dec_mhc_p2p_p23_warm_launches.fetch_add(1u, std::memory_order_relaxed);
            }
            return hip_err(e31, "launch_p2p_allreduce_hc_write_norm(mwg p31, hipLaunchKernelGGL)");
        }
        if (use_p25_1wg) {
            prm.peer_recv   = static_cast<uint8_t*>(s.peer_recv.dev_ptr) + 2u * s.slot_bytes + kP2P1wgShardRecvOffset;
            prm.local_recv  = static_cast<const uint8_t*>(s.recv.dev_ptr()) + 2u * s.slot_bytes + kP2P1wgShardRecvOffset;
            prm.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2P1wgShardFlagsOffsetU64;
            prm.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2P1wgShardFlagsOffsetU64;
            prm.seq         = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeq1wgShardOffset);
            prm.slot_bytes  = kP2P1wgShardSlotBytes;
            launch_hc_norm_1wg_p25_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, prm, a.round_bf16,
                                            a.wire_bf16);
            g_p2p_hc_norm_p25_launches.fetch_add(1u, std::memory_order_relaxed);
            return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write_norm(1wg p25, hipLaunchKernelGGL)");
        }
        if (use_shard) {
            prm.peer_recv   = static_cast<uint8_t*>(s.peer_recv.dev_ptr) + 2u * s.slot_bytes + kP2P1wgShardRecvOffset;
            prm.local_recv  = static_cast<const uint8_t*>(s.recv.dev_ptr()) + 2u * s.slot_bytes + kP2P1wgShardRecvOffset;
            prm.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2P1wgShardFlagsOffsetU64;
            prm.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2P1wgShardFlagsOffsetU64;
            prm.seq         = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeq1wgShardOffset);
            prm.slot_bytes  = kP2P1wgShardSlotBytes;
        } else {
            // [P15-W4] 1wg channel: disjoint from the main channel (recv tail, flags bank 1, seq1wg), grid = T * wg_per_tok.
            prm.peer_recv   = static_cast<uint8_t*>(s.peer_recv.dev_ptr) + 2u * s.slot_bytes;
            prm.local_recv  = static_cast<const uint8_t*>(s.recv.dev_ptr()) + 2u * s.slot_bytes;
            prm.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2P1wgFlagsOffsetU64;
            prm.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2P1wgFlagsOffsetU64;
            prm.seq         = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(s.ctrl.dev_ptr()) + kP2PCtrlSeq1wgOffset);
            prm.slot_bytes  = kP2P1wgSlotBytes;
        }
        if (use_wide) {
            launch_hc_norm_1wg_wide_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, wg_per_tok, prm,
                                             a.round_bf16, a.wire_bf16);
            return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write_norm(1wg wide, hipLaunchKernelGGL)");
        }
        // [P23] optional L2 warm-up of the next kernels' weights (MAGNETO_Q4_DEC_MHC_P2P_P23): 128 B-aligned whole lines only.
        uint32_t warm_blocks = 0u;
        if (p2p_dec_mhc_p2p_p23_enabled()) {
            auto lines = [](const void* ptr, uint64_t bytes, const uint8_t*& base) -> uint64_t {
                base = nullptr;
                if (ptr == nullptr || bytes < 128u) return 0u;
                const uintptr_t b0  = reinterpret_cast<uintptr_t>(ptr);
                const uintptr_t beg = (b0 + 127u) & ~uintptr_t(127u);
                const uintptr_t end = b0 + bytes;
                if (end <= beg) return 0u;
                base = reinterpret_cast<const uint8_t*>(beg);
                return uint64_t(end - beg) / 128u;
            };
            prm.warm0_lines = lines(a.l2_warm0, a.l2_warm0_bytes, prm.warm0);
            prm.warm1_lines = lines(a.l2_warm1, a.l2_warm1_bytes, prm.warm1);
            if (prm.warm0_lines + prm.warm1_lines != 0u) warm_blocks = kP2PL2WarmBlocks;
        }
        // [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 (default 1): the barrier-lean shard kernel (same sub-channel, wire protocol and grid as
        // the legacy shard instantiation below; h' / hn 0-bit-diff). Non-shard 1wg dispatches are unaffected.
        if (use_shard && p2p_1wg_opt_p29_enabled()) {
            launch_hc_norm_1wg_shard_p29_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, prm,
                                                  a.round_bf16, a.wire_bf16, warm_blocks);
            const hipError_t e29 = hipGetLastError();
            if (e29 == hipSuccess) {
                g_p2p_1wg_opt_p29_launches.fetch_add(1u, std::memory_order_relaxed);
                if (warm_blocks != 0u) g_p2p_dec_mhc_p2p_p23_warm_launches.fetch_add(1u, std::memory_order_relaxed);
            }
            return hip_err(e29, "launch_p2p_allreduce_hc_write_norm(1wg shard p29, hipLaunchKernelGGL)");
        }
        // [P29-W2] MAGNETO_Q4_P2P_1WG_G1_P29W2 (default 1): the barrier-lean NON-shard kernel (same 1wg channel, wire protocol and grid
        // as the legacy G = 1 / 2 instantiation below; h' / hn 0-bit-diff). P25 / wide / shard keep precedence (already returned or
        // excluded above); G = 4 (1wg mode 4, T <= kP2P1wg4MaxTokens) keeps the legacy kernel.
        if (!use_shard && (wg_per_tok == 1u || wg_per_tok == 2u) && p2p_1wg_g1_p29w2_enabled()) {
            launch_hc_norm_1wg_opt_p29w2_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, wg_per_tok, prm,
                                                  a.round_bf16, a.wire_bf16, warm_blocks);
            const hipError_t e29w2 = hipGetLastError();
            if (e29w2 == hipSuccess) {
                g_p2p_1wg_g1_p29w2_launches.fetch_add(1u, std::memory_order_relaxed);
                if (warm_blocks != 0u) g_p2p_dec_mhc_p2p_p23_warm_launches.fetch_add(1u, std::memory_order_relaxed);
            }
            return hip_err(e29w2, "launch_p2p_allreduce_hc_write_norm(1wg opt p29w2, hipLaunchKernelGGL)");
        }
        // [P32] MAGNETO_Q4_P2P_1WG_OPT_P32 (opt-in default 0 after P32 Slot 1 showed +2.7 us regression): prefetch-lean instantiation of the legacy NON-shard kernel (same channel / wire
        // protocol / grid; h' / hn 0-bit-diff). Shard (P29 off) keeps the legacy kernel.
        if (!use_shard && p2p_1wg_opt_p32_enabled()) {
            launch_hc_norm_1wg_p32_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, wg_per_tok, prm,
                                            a.round_bf16, a.wire_bf16, warm_blocks);
            const hipError_t e32 = hipGetLastError();
            if (e32 == hipSuccess) {
                g_p2p_1wg_opt_p32_launches.fetch_add(1u, std::memory_order_relaxed);
                if (warm_blocks != 0u) g_p2p_dec_mhc_p2p_p23_warm_launches.fetch_add(1u, std::memory_order_relaxed);
            }
            return hip_err(e32, "launch_p2p_allreduce_hc_write_norm(1wg opt p32, hipLaunchKernelGGL)");
        }
        launch_hc_norm_1wg_dispatch(static_cast<hipStream_t>(stream.native_handle()), a.num_tokens, wg_per_tok, prm,
                                    a.round_bf16, a.wire_bf16, use_shard, warm_blocks);
        if (warm_blocks != 0u) g_p2p_dec_mhc_p2p_p23_warm_launches.fetch_add(1u, std::memory_order_relaxed);
        return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write_norm(1wg, hipLaunchKernelGGL)");
    }
    launch_hc_norm_dispatch(static_cast<hipStream_t>(stream.native_handle()), s.num_blocks, prm, a.round_bf16,
                            a.wire_bf16);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce_hc_write_norm(hipLaunchKernelGGL)");
}

int p2p_1wg_mode() noexcept {
    const int ov = g_p2p_1wg_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG");
        if (e == nullptr || *e == '\0') return 2;  // [P16-W7] default: 2 WGs / token for T <= 16
        const std::string_view v(e);
        if (v == "0") return 0;
        if (v == "1") return 1;
        if (v == "2") return 2;
        if (v == "4") return 4;
        return 1;  // any other value keeps the one-WG-per-token kernel
    }();
    return mode;
}

bool p2p_1wg_enabled() noexcept {
    return p2p_1wg_mode() != 0;
}

void p2p_set_1wg_override_for_test(int mode) noexcept {
    g_p2p_1wg_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : (mode == 2 ? 2 : (mode == 4 ? 4 : 1))), std::memory_order_relaxed);
}

uint32_t p2p_hc_write_norm_1wg_blocks_per_token(uint32_t num_tokens) noexcept {
    if (num_tokens < 1u || num_tokens > kP2P1wgMaxTokens) return 0u;
    const int mode = p2p_1wg_mode();  // read once
    if (mode == 0) return 0u;
    if (mode == 4) return (num_tokens <= kP2P1wg4MaxTokens) ? 4u : 1u;
    return (mode == 2 && num_tokens <= kP2P1wg2MaxTokens) ? 2u : 1u;
}

uint32_t p2p_hc_write_norm_1wg_effective_blocks_per_token(uint32_t num_tokens) noexcept {
    if (num_tokens < 1u || num_tokens > kP2P1wgMaxTokens) return 0u;
    // [P18-W4] mode 2 + MAGNETO_Q4_P2P_1WG_SHARD_P18: the half-push shard kernel serves EVERY T = 1..16 with 2 WGs / token.
    if (p2p_1wg_mode() == 2 && p2p_1wg_shard_p18()) return 2u;
    return p2p_hc_write_norm_1wg_blocks_per_token(num_tokens);
}

bool p2p_1wg_shard_p18() noexcept {
    const int ov = g_p2p_1wg_shard_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG_SHARD_P18");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

void p2p_set_1wg_shard_override_for_test(int mode) noexcept {
    g_p2p_1wg_shard_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : 1), std::memory_order_relaxed);
}

bool p2p_bulk_attn_p19() noexcept {
    const int ov = g_p2p_bulk_attn_p19_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_BULK_ATTN_P19");
        return !(e != nullptr && std::string_view(e) == "0");  // [P19-W2] default ON; "0" disables
    }();
    return on;
}

void p2p_set_bulk_attn_p19_override_for_test(int mode) noexcept {
    g_p2p_bulk_attn_p19_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool p2p_1wg_wide_p20() noexcept {
    const int ov = g_p2p_1wg_wide_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG_WIDE_P20");
        return e != nullptr && std::string_view(e) == "1";  // [P20 pruned] opt-in only ("1" enables)
    }();
    return on;
}

void p2p_set_1wg_wide_p20_override_for_test(int mode) noexcept {
    g_p2p_1wg_wide_p20_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool p2p_hc_write_norm_uses_1wg_wide(const P2PAllReduceState& s, uint32_t num_tokens) noexcept {
    // Mirrors launch_p2p_allreduce_hc_write_norm: 1wg channel, effective G, shard exclusion, knob.
    if (!has_1wg_channel(s)) return false;
    const uint32_t g = p2p_hc_write_norm_1wg_effective_blocks_per_token(num_tokens);
    if (g != 1u && g != 2u) return false;
    if (g == 2u && p2p_1wg_mode() == 2 && p2p_1wg_shard_p18()) return false;
    return p2p_1wg_wide_p20();
}

bool p2p_8k_bulk_p20() noexcept {
    const int ov = g_p2p_8k_bulk_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_8K_BULK_P20");
        return e != nullptr && std::string_view(e) == "1";  // [P20 pruned] opt-in only ("1" enables)
    }();
    return on;
}

void p2p_set_8k_bulk_p20_override_for_test(int mode) noexcept {
    g_p2p_8k_bulk_p20_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool p2p_hc_write_bulk_f32_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden,
                                     bool wire_bf16) noexcept {
    if (!p2p_bulk_attn_p19()) return false;
    if (wire_bf16 || num_tokens < kP2PBulkF32MinTokens) return false;  // wire_bf16 calls keep their (mode 3) INT8 / BF16 wire
    if (hidden == 0u || (hidden & 7u) != 0u) return false;
    if (!s.connected() || !has_bulk_channel(s)) return false;
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return false;
    if (stream_capturing(stream)) return false;  // eager only: the peer copy is never captured
    return uint64_t(num_tokens) * hidden * 4u <= s.slot_bytes;
}

bool p2p_vec8_chunk_p18() noexcept {
    const int ov = g_p2p_vec8_chunk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_VEC8_CHUNK_P18");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

void p2p_set_vec8_chunk_override_for_test(int mode) noexcept {
    g_p2p_vec8_chunk_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : 1), std::memory_order_relaxed);
}

uint32_t p2p_pipe_chunks() noexcept {
    const int ov = g_p2p_pipe_chunks_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 4 ? 4u : 2u;
    static const uint32_t chunks = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_PIPE_CHUNKS");
        return (e != nullptr && std::string_view(e) == "4") ? 4u : 2u;  // [P16-W7] default 2
    }();
    return chunks;
}

void p2p_set_pipe_chunks_override_for_test(int c) noexcept {
    g_p2p_pipe_chunks_override.store(c < 0 ? -1 : (c == 4 ? 4 : 2), std::memory_order_relaxed);
}

bool p2p_hc_write_norm_uses_1wg(uint32_t num_tokens) noexcept {
    return p2p_hc_write_norm_1wg_blocks_per_token(num_tokens) != 0u;
}

bool p2p_hc_write_norm_uses_1wg(const P2PAllReduceState& s, uint32_t num_tokens) noexcept {
    return p2p_hc_write_norm_uses_1wg(num_tokens) && has_1wg_channel(s);
}

uint32_t p2p_spin_sleep() noexcept {
    const int ov = g_p2p_spin_sleep_override.load(std::memory_order_relaxed);
    if (ov >= 0) return static_cast<uint32_t>(ov);
    static const uint32_t sleep = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_SPIN_SLEEP");
        return (e == nullptr || *e == '\0' || std::string_view(e) == "0") ? 0u : 1u;
    }();
    return sleep;
}

void p2p_set_spin_sleep_override_for_test(int mode) noexcept {
    g_p2p_spin_sleep_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_prefill_mode() noexcept {
    const int ov = g_p2p_prefill_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_PREFILL_MODE");
        if (e == nullptr || *e == '\0') return 3;  // [P16-W8] default: INT8 copy-engine channel (mode 4 = opt-in pipelined variant)
        const std::string_view v(e);
        if (v == "1") return 1;
        if (v == "2") return 2;
        if (v == "3") return 3;
        if (v == "4") return 4;
        if (v == "5") return 5;  // [P16-W9] opt-in: direct BAR1 INT8 posted-write fused kernel on the main channel
        return 0;  // "0" or unrecognized falls back safely to mode 0
    }();
    return mode;
}

void p2p_set_prefill_mode_override_for_test(int mode) noexcept {
    g_p2p_prefill_mode_override.store(
        mode < 0 ? -1 : (mode == 0 ? 0 : (mode == 1 ? 1 : (mode == 2 ? 2 : (mode == 3 ? 3 : (mode == 4 ? 4 : 5))))),
        std::memory_order_relaxed);
}

int p2p_hc_write_prefill_mode(const P2PAllReduceState& s, uint32_t num_tokens, bool wire_bf16, bool capturing) noexcept {
    if (!wire_bf16 || num_tokens < kP2PPrefillMinTokens || capturing) return 0;
    int mode = p2p_prefill_mode();  // read once
    // Modes 2, 3 and 4 share the bulk channel. [P16-W9] Mode 5 only needs `local_send` (its wire rides the MAIN channel), but that
    // buffer is allocated together with the bulk ones and the decision must be identical on both ranks (`bulk_connected` is,
    // a per-rank `local_send.valid()` is not): same fallback to mode 1 (or 0 without the chunk-flag bank).
    if (mode >= 2 && !has_bulk_channel(s)) mode = 1;
    if (mode == 4 && !s.pipe_connected) mode = 3;     // [P16-W6] no symmetric pipe (events / copy stream): INT8 mode 3
    if (mode == 1 && !has_chunk_channel(s)) mode = 0;
    return mode;
}

bool p2p_bulk_opt() noexcept {
    const int ov = g_p2p_bulk_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_BULK_OPT");
        return e != nullptr && std::string_view(e) == "1";  // [P16-W9] default OFF (legacy mode 3); opt in with "1"
    }();
    return on;
}

void p2p_set_bulk_opt_override_for_test(int mode) noexcept {
    g_p2p_bulk_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// ---- [P23] MAGNETO_Q4_DEC_MHC_P2P_P23 (p2p_allreduce.hpp; opt-in `=1`, pruned default `0` after TP=2 A/B regression) ----
bool p2p_dec_mhc_p2p_p23_enabled() noexcept {
    const int ov = g_p2p_dec_mhc_p2p_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_DEC_MHC_P2P_P23");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return on;
}

void p2p_set_dec_mhc_p2p_p23_override_for_test(int mode) noexcept {
    g_p2p_dec_mhc_p2p_p23_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint64_t p2p_dec_mhc_p2p_p23_warm_launches_for_test() noexcept {
    return g_p2p_dec_mhc_p2p_p23_warm_launches.load(std::memory_order_relaxed);
}

void p2p_reset_dec_mhc_p2p_p23_warm_launches_for_test() noexcept {
    g_p2p_dec_mhc_p2p_p23_warm_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P25] MAGNETO_P2P_HC_NORM_P25 (default 1; "0" disables) ----
bool p2p_hc_norm_p25_enabled() noexcept {
    const int ov = g_p2p_hc_norm_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return p2p_hc_norm_p25_env();
}

void p2p_set_hc_norm_p25_override_for_test(int mode) noexcept {
    g_p2p_hc_norm_p25_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_get_hc_norm_p25_override_for_test() noexcept {
    return g_p2p_hc_norm_p25_override.load(std::memory_order_relaxed);
}

uint64_t p2p_hc_norm_p25_launches_for_test() noexcept {
    return g_p2p_hc_norm_p25_launches.load(std::memory_order_relaxed);
}

void p2p_reset_hc_norm_p25_launches_for_test() noexcept {
    g_p2p_hc_norm_p25_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 (default 1; exactly "0" disables; p2p_allreduce.hpp) ----
bool p2p_1wg_opt_p29_enabled() noexcept {
    const int ov = g_p2p_1wg_opt_p29_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return p2p_1wg_opt_p29_env();
}

void p2p_set_1wg_opt_p29_override_for_test(int mode) noexcept {
    g_p2p_1wg_opt_p29_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_get_1wg_opt_p29_override_for_test() noexcept {
    return g_p2p_1wg_opt_p29_override.load(std::memory_order_relaxed);
}

uint64_t p2p_1wg_opt_p29_launches_for_test() noexcept {
    return g_p2p_1wg_opt_p29_launches.load(std::memory_order_relaxed);
}

void p2p_reset_1wg_opt_p29_launches_for_test() noexcept {
    g_p2p_1wg_opt_p29_launches.store(0u, std::memory_order_relaxed);
}

bool p2p_hc_write_norm_uses_1wg_opt_p29(const P2PAllReduceState& s, uint32_t num_tokens) noexcept {
    // Mirrors launch_p2p_allreduce_hc_write_norm: 1wg channel, effective G == 2 via the shard decision, P25 precedence, knob.
    if (!has_1wg_channel(s)) return false;
    if (p2p_hc_write_norm_1wg_effective_blocks_per_token(num_tokens) != 2u) return false;
    if (!(p2p_1wg_mode() == 2 && p2p_1wg_shard_p18())) return false;  // use_shard (=> use_wide == false)
    if (p2p_p25_1wg_selected(/*use_shard=*/true, /*use_wide=*/false)) return false;
    return p2p_1wg_opt_p29_enabled();
}

// ---- [P29-W2] MAGNETO_Q4_P2P_1WG_G1_P29W2 (default 1; exactly "0" disables; p2p_allreduce.hpp) ----
// ---- [P32] MAGNETO_Q4_P2P_VEC8_FAST_P32 (default 1; "0" disables) / MAGNETO_Q4_P2P_1WG_OPT_P32 (opt-in default 0; "1" enables; p2p_allreduce.hpp) ----
bool p2p_vec8_fast_p32() noexcept {
    const int ov = g_p2p_vec8_fast_p32_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return p2p_vec8_fast_p32_env();
}

void p2p_set_vec8_fast_p32_override_for_test(int mode) noexcept {
    g_p2p_vec8_fast_p32_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_get_vec8_fast_p32_override_for_test() noexcept {
    return g_p2p_vec8_fast_p32_override.load(std::memory_order_relaxed);
}

uint64_t p2p_vec8_fast_p32_launches_for_test() noexcept {
    return g_p2p_vec8_fast_p32_launches.load(std::memory_order_relaxed);
}

void p2p_reset_vec8_fast_p32_launches_for_test() noexcept {
    g_p2p_vec8_fast_p32_launches.store(0u, std::memory_order_relaxed);
}

uint64_t p2p_vec8_fast_p32_reroutes_for_test() noexcept {
    return g_p2p_vec8_fast_p32_reroutes.load(std::memory_order_relaxed);
}

void p2p_reset_vec8_fast_p32_reroutes_for_test() noexcept {
    g_p2p_vec8_fast_p32_reroutes.store(0u, std::memory_order_relaxed);
}

bool p2p_1wg_opt_p32_enabled() noexcept {
    const int ov = g_p2p_1wg_opt_p32_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return p2p_1wg_opt_p32_env();
}

void p2p_set_1wg_opt_p32_override_for_test(int mode) noexcept {
    g_p2p_1wg_opt_p32_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_get_1wg_opt_p32_override_for_test() noexcept {
    return g_p2p_1wg_opt_p32_override.load(std::memory_order_relaxed);
}

uint64_t p2p_1wg_opt_p32_launches_for_test() noexcept {
    return g_p2p_1wg_opt_p32_launches.load(std::memory_order_relaxed);
}

void p2p_reset_1wg_opt_p32_launches_for_test() noexcept {
    g_p2p_1wg_opt_p32_launches.store(0u, std::memory_order_relaxed);
}

bool p2p_1wg_g1_p29w2_enabled() noexcept {
    const int ov = g_p2p_1wg_g1_p29w2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return p2p_1wg_g1_p29w2_env();
}

void set_p2p_1wg_g1_p29w2_override_for_test(int mode) noexcept {
    g_p2p_1wg_g1_p29w2_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int get_p2p_1wg_g1_p29w2_override_for_test() noexcept {
    return g_p2p_1wg_g1_p29w2_override.load(std::memory_order_relaxed);
}

uint64_t p2p_1wg_g1_p29w2_launches_for_test() noexcept {
    return g_p2p_1wg_g1_p29w2_launches.load(std::memory_order_relaxed);
}

void reset_p2p_1wg_g1_p29w2_launches_for_test() noexcept {
    g_p2p_1wg_g1_p29w2_launches.store(0u, std::memory_order_relaxed);
}

bool p2p_hc_write_norm_uses_1wg_g1_p29w2(const P2PAllReduceState& s, uint32_t num_tokens) noexcept {
    // Mirrors launch_p2p_allreduce_hc_write_norm: 1wg channel, effective G in {1, 2}, not shard, not wide, P25 precedence, knob.
    // (num_tokens == 0 / > kP2P1wgMaxTokens: effective G == 0 -> false, as the launcher's no-op / main-channel paths.)
    if (!has_1wg_channel(s)) return false;
    const uint32_t g = p2p_hc_write_norm_1wg_effective_blocks_per_token(num_tokens);
    if (g != 1u && g != 2u) return false;
    const bool use_shard = (g == 2u) && p2p_1wg_mode() == 2 && p2p_1wg_shard_p18();
    if (use_shard) return false;
    const bool use_wide = p2p_1wg_wide_p20();  // (g == 1 || g == 2) && !use_shard already hold
    if (use_wide) return false;
    if (p2p_p25_1wg_selected(/*use_shard=*/false, /*use_wide=*/false)) return false;
    return p2p_1wg_g1_p29w2_enabled();
}

bool p2p_sdma_bulk_p17() noexcept {
    const int ov = g_p2p_sdma_bulk_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_SDMA_BULK_P17");
        return e != nullptr && e[0] == '1';  // opt-in ("1" = enable; pruned -18% TP=2 prefill regression)
    }();
    return on;
}

void p2p_set_sdma_bulk_p17_override_for_test(int mode) noexcept {
    g_p2p_sdma_bulk_p17_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool p2p_1wg_prefetch() noexcept {
    const int ov = g_p2p_1wg_prefetch_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_1WG_PREFETCH");
        return e != nullptr && std::string_view(e) == "1";  // [P16-W5] default OFF; opt in with "1"
    }();
    return on;
}

void p2p_set_1wg_prefetch_override_for_test(int mode) noexcept {
    g_p2p_1wg_prefetch_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool p2p_defer_prefill_w15() noexcept {
    const int ov = g_p2p_defer_prefill_w15_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_DEFER_PREFILL_W15");
        return !(e != nullptr && std::string_view(e) == "0");  // [P16-W15] default ON; "0" disables
    }();
    return on;
}

void p2p_set_defer_prefill_w15_override_for_test(int mode) noexcept {
    g_p2p_defer_prefill_w15_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool p2p_bulk_i8_out_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden,
                               bool wire_bf16) noexcept {
    if (!p2p_defer_prefill_w15()) return false;
    if (!wire_bf16 || num_tokens < kP2PPrefillMinTokens) return false;
    if (hidden == 0u || (hidden & 63u) != 0u) return false;  // whole 64-element quantization groups per token
    if (!s.connected()) return false;
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return false;
    // The mode `launch_p2p_allreduce_hc_write` would take for this call (same resolver, same inputs): only the INT8-wire modes
    // (3 = default, 4 / 5 are bitwise equal on h) are routed through the mode-3 bulk protocol; 0 / 1 / 2 (incl. capture) never.
    const int mode = p2p_hc_write_prefill_mode(s, num_tokens, /*wire_bf16=*/true, stream_capturing(stream));
    if (mode < 3 || mode > 5) return false;
    if (!has_bulk_channel(s)) return false;  // implied by the resolver for modes >= 2; re-checked (both ranks)
    const uint64_t ne   = uint64_t(num_tokens) * hidden;
    const uint64_t wire = ne + ne / 32u;
    // ne * 2 <= slot: the wire_bf16 payload precondition of launch_p2p_allreduce_hc_write (so `supported` never accepts a call
    // the hc_write path would reject); the INT8 blob itself must fit the bulk region / local_send (slot_bytes each).
    return ne * 2u <= s.slot_bytes && wire <= s.slot_bytes && s.local_send.size() >= wire;
}

Status launch_p2p_allreduce_bulk_i8_out(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& a) {
    if (!s.connected()) return bad("bulk_i8_out: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return bad("bulk_i8_out: stream device != state device");
    if (a.num_tokens == 0u) return Status::Ok();  // symmetric no-op (no launch, no counter advance)
    if (a.hidden == 0u || (a.hidden & 63u) != 0u) return bad("bulk_i8_out: hidden must be a non-zero multiple of 64");
    const uint64_t ne        = uint64_t(a.num_tokens) * a.hidden;
    const uint64_t in_bytes  = ne * 4u;
    const uint64_t out_bytes = ne * (a.round_bf16 ? 2u : 4u);
    if (!a.input.valid() || a.input.size < in_bytes) return bad("bulk_i8_out: input view too small");
    if (!a.y_out.valid() || a.y_out.size < out_bytes) return bad("bulk_i8_out: y_out view too small");
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.y_out.dev_ptr)) return bad("bulk_i8_out: input / y_out must be 16 B aligned");
    // y_out may start exactly at `input` (the gated pack reads all of `input` before the reduce kernel stores y_out: same stream);
    // any other overlap is rejected. y_out must never overlap the state's own wire buffers.
    if (a.y_out.dev_ptr != a.input.dev_ptr && overlaps(a.input.dev_ptr, in_bytes, a.y_out.dev_ptr, out_bytes)) {
        return bad("bulk_i8_out: y_out partially overlaps input");
    }
    if (overlaps(a.y_out.dev_ptr, out_bytes, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.y_out.dev_ptr, out_bytes, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(a.input.dev_ptr, in_bytes, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.input.dev_ptr, in_bytes, s.recv.dev_ptr(), s.recv.size())) {
        return bad("bulk_i8_out: input / y_out overlap the state's wire buffers");
    }
    if (!p2p_bulk_i8_out_supported(stream, s, a.num_tokens, a.hidden, /*wire_bf16=*/true)) {
        return Status::Err(ErrorCode::Unsupported,
                           "p2p_allreduce: bulk_i8_out: call not eligible (knob off, T < kP2PPrefillMinTokens, capturing, "
                           "non-INT8 prefill mode, no bulk channel or blob > slot); nothing was enqueued");
    }
    ScopedDevice dev_guard(s.device_id);
    return launch_bulk_i8_out_seq(stream, s, static_cast<const float*>(a.input.dev_ptr), a.y_out.dev_ptr, ne, a.round_bf16);
}

// ---- [P17-W1] WHT6 wire + SDMA side-stream sequences + row exchange -------------------------------------------------------------

bool p2p_pf_sdma_wht6_enabled() noexcept {
    const int ov = g_p2p_pf_sdma_wht6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_SDMA_WHT6_P17");
        return e != nullptr && std::string_view(e) == "1";  // [P17-W1 pruned: KL drift] opt-in only ("1" enables)
    }();
    return on;
}

void p2p_set_pf_sdma_wht6_override_for_test(int mode) noexcept {
    g_p2p_pf_sdma_wht6_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_p2p_wht6_pack(HipStream& stream, const DeviceView& in_f32, const DeviceView& blob, uint64_t ne) {
    if (ne == 0u) return Status::Ok();
    if ((ne & 63u) != 0u) return bad("wht6_pack: ne must be a multiple of 64");
    if (!in_f32.valid() || in_f32.size < ne * 4u || !aligned16(in_f32.dev_ptr)) return bad("wht6_pack: input too small / unaligned");
    if (!blob.valid() || blob.size < p2p_wht6_wire_bytes(ne) || !aligned16(blob.dev_ptr)) return bad("wht6_pack: blob too small / unaligned");
    if (overlaps(in_f32.dev_ptr, ne * 4u, blob.dev_ptr, p2p_wht6_wire_bytes(ne))) return bad("wht6_pack: input overlaps blob");
    P2PWht6PackParams pk{};
    pk.in     = static_cast<const float*>(in_f32.dev_ptr);
    pk.blob   = static_cast<uint8_t*>(blob.dev_ptr);
    pk.groups = ne / 64u;
    hipLaunchKernelGGL(k_p2p_wht6_pack, dim3(kBulkBlocks), dim3(kBulkThreads), 0, static_cast<hipStream_t>(stream.native_handle()), pk);
    return hip_err(hipGetLastError(), "launch_p2p_wht6_pack");
}

Status launch_p2p_wht6_unpack_add(HipStream& stream, const DeviceView& blob_rank0, const DeviceView& blob_rank1,
                                  const DeviceView& y_out, uint64_t ne, bool bf16_out) {
    if (ne == 0u) return Status::Ok();
    if ((ne & 63u) != 0u) return bad("wht6_unpack_add: ne must be a multiple of 64");
    const uint64_t wire = p2p_wht6_wire_bytes(ne);
    const uint64_t outb = ne * (bf16_out ? 2u : 4u);
    if (!blob_rank0.valid() || blob_rank0.size < wire || !blob_rank1.valid() || blob_rank1.size < wire) {
        return bad("wht6_unpack_add: blob too small");
    }
    if (!y_out.valid() || y_out.size < outb || !aligned16(y_out.dev_ptr)) return bad("wht6_unpack_add: y_out too small / unaligned");
    if (overlaps(y_out.dev_ptr, outb, blob_rank0.dev_ptr, wire) || overlaps(y_out.dev_ptr, outb, blob_rank1.dev_ptr, wire)) {
        return bad("wht6_unpack_add: y_out overlaps a blob");
    }
    P2PWht6OutParams q{};
    q.send   = static_cast<const uint8_t*>(blob_rank0.dev_ptr);  // rank 0 view: y = dq(send) + dq(recv) = dq(rank 0) + dq(rank 1)
    q.recv   = static_cast<const uint8_t*>(blob_rank1.dev_ptr);
    q.y_out  = y_out.dev_ptr;
    q.groups = ne / 64u;
    q.err    = nullptr;
    q.rank   = 0u;
    const auto hs = static_cast<hipStream_t>(stream.native_handle());
    if (bf16_out) {
        hipLaunchKernelGGL((k_p2p_wht6_unpack_add<true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, q);
    } else {
        hipLaunchKernelGGL((k_p2p_wht6_unpack_add<false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, q);
    }
    return hip_err(hipGetLastError(), "launch_p2p_wht6_unpack_add");
}

bool p2p_wht6_out_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden) noexcept {
    if (!p2p_pf_sdma_wht6_enabled()) return false;
    if (num_tokens < kP2PPrefillMinTokens) return false;
    if (hidden == 0u || (hidden & 63u) != 0u) return false;
    if (!s.connected() || !has_bulk_channel(s)) return false;
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return false;
    if (stream_capturing(stream)) return false;  // eager only: the copy / events are never captured
    if (s.copy_stream != nullptr && s.copy_stream->native_handle() == stream.native_handle()) return false;
    const uint64_t wire = p2p_wht6_wire_bytes(uint64_t(num_tokens) * hidden);
    return wire <= s.slot_bytes && s.local_send.size() >= wire;
}

Status launch_p2p_allreduce_wht6_out(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& a) {
    if (!s.connected()) return bad("wht6_out: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return bad("wht6_out: stream device != state device");
    if (a.num_tokens == 0u) return Status::Ok();  // symmetric no-op (no launch, no counter advance)
    if (a.hidden == 0u || (a.hidden & 63u) != 0u) return bad("wht6_out: hidden must be a non-zero multiple of 64");
    const uint64_t ne        = uint64_t(a.num_tokens) * a.hidden;
    const uint64_t in_bytes  = ne * 4u;
    const uint64_t out_bytes = ne * (a.round_bf16 ? 2u : 4u);
    if (!a.input.valid() || a.input.size < in_bytes) return bad("wht6_out: input view too small");
    if (!a.y_out.valid() || a.y_out.size < out_bytes) return bad("wht6_out: y_out view too small");
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.y_out.dev_ptr)) return bad("wht6_out: input / y_out must be 16 B aligned");
    // y_out may start exactly at `input` (the pack reads all of `input` before the unpack kernel stores y_out: same stream).
    if (a.y_out.dev_ptr != a.input.dev_ptr && overlaps(a.input.dev_ptr, in_bytes, a.y_out.dev_ptr, out_bytes)) {
        return bad("wht6_out: y_out partially overlaps input");
    }
    if (overlaps(a.y_out.dev_ptr, out_bytes, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.y_out.dev_ptr, out_bytes, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(a.input.dev_ptr, in_bytes, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.input.dev_ptr, in_bytes, s.recv.dev_ptr(), s.recv.size())) {
        return bad("wht6_out: input / y_out overlap the state's wire buffers");
    }
    if (!p2p_wht6_out_supported(stream, s, a.num_tokens, a.hidden)) {
        return Status::Err(ErrorCode::Unsupported,
                           "p2p_allreduce: wht6_out: call not eligible (knob off, T < kP2PPrefillMinTokens, capturing, no bulk "
                           "channel or blob > slot); nothing was enqueued");
    }
    ScopedDevice dev_guard(s.device_id);
    return launch_wht6_out_seq(stream, s, static_cast<const float*>(a.input.dev_ptr), a.y_out.dev_ptr, ne, a.round_bf16);
}

bool p2p_rows_exchange_supported(HipStream& stream, const P2PAllReduceState& s, uint64_t send_bytes,
                                 uint64_t recv_bytes) noexcept {
    if (!s.connected() || !has_bulk_channel(s)) return false;
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return false;
    if (stream_capturing(stream)) return false;
    if (s.copy_stream != nullptr && s.copy_stream->native_handle() == stream.native_handle()) return false;
    if (send_bytes == 0u || recv_bytes == 0u || (send_bytes & 15u) != 0u || (recv_bytes & 15u) != 0u) return false;
    return send_bytes <= s.slot_bytes && recv_bytes <= s.slot_bytes;
}

Status launch_p2p_exchange_rows_bf16(HipStream& stream, const P2PAllReduceState& s, const P2PRowExchangeArgs& a) {
    if (!s.connected()) return bad("exchange_rows: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return bad("exchange_rows: stream device != state device");
    if (a.send_bytes == 0u && a.recv_bytes == 0u) return Status::Ok();  // symmetric no-op
    if (!a.send.valid() || a.send.size < a.send_bytes || !aligned16(a.send.dev_ptr)) return bad("exchange_rows: send view too small / unaligned");
    if (!a.recv_dst.valid() || a.recv_dst.size < a.recv_bytes || !aligned16(a.recv_dst.dev_ptr)) {
        return bad("exchange_rows: recv_dst view too small / unaligned");
    }
    if (overlaps(a.send.dev_ptr, a.send_bytes, a.recv_dst.dev_ptr, a.recv_bytes)) return bad("exchange_rows: send / recv_dst overlap");
    if (overlaps(a.send.dev_ptr, a.send_bytes, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(a.recv_dst.dev_ptr, a.recv_bytes, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(a.recv_dst.dev_ptr, a.recv_bytes, s.local_send.dev_ptr(), s.local_send.size())) {
        return bad("exchange_rows: views overlap the state's wire buffers");
    }
    if (!p2p_rows_exchange_supported(stream, s, a.send_bytes, a.recv_bytes)) {
        return Status::Err(ErrorCode::Unsupported,
                           "p2p_allreduce: exchange_rows: call not eligible (no bulk channel, capturing, empty / unaligned / "
                           "oversized rows); nothing was enqueued");
    }
    ScopedDevice dev_guard(s.device_id);
    return launch_rows_exchange_seq(stream, s, a.send.slice(0, a.send_bytes), a.send_bytes, a.recv_dst.dev_ptr, a.recv_bytes);
}

// ---- [P21] MAGNETO_Q4_P2P_PIPE_MHC_P21 ------------------------------------------------------------------------------------------

bool p2p_pipe_mhc_p21_enabled() noexcept {
    const int ov = g_p2p_pipe_mhc_p21_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_PIPE_MHC_P21");
        return !(e != nullptr && std::string_view(e) == "0");  // default ON; "0" disables
    }();
    return on;
}

namespace {
std::atomic<int> g_p2p_pipe_mhc_4k_override{-1};
}  // namespace

uint32_t p2p_pipe_mhc_min_tokens() noexcept {
    const int ov = g_p2p_pipe_mhc_4k_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0 ? kP2PPipeMhcMinTokens4K : kP2PPipeMhcMinTokens;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_W10_P2P_PIPE_4K");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return on ? kP2PPipeMhcMinTokens4K : kP2PPipeMhcMinTokens;
}

void set_p2p_pipe_mhc_4k_override(int mode) noexcept {
    g_p2p_pipe_mhc_4k_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void set_p2p_pipe_mhc_p21_override(int mode) noexcept {
    g_p2p_pipe_mhc_p21_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      get_p2p_pipe_mhc_p21_override() noexcept { return g_p2p_pipe_mhc_p21_override.load(std::memory_order_relaxed); }
uint64_t get_p2p_pipe_mhc_p21_launches() noexcept { return g_p2p_pipe_mhc_p21_launches.load(std::memory_order_relaxed); }
void     reset_p2p_pipe_mhc_p21_launches() noexcept { g_p2p_pipe_mhc_p21_launches.store(0u, std::memory_order_relaxed); }

bool p2p_bulk_i8_pipe_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden,
                                bool wire_bf16) noexcept {
    if (!p2p_pipe_mhc_p21_enabled()) return false;
    if (num_tokens < p2p_pipe_mhc_min_tokens() || (num_tokens % kP2PPipeMhcChunks) != 0u) return false;
    // knob W15, INT8 prefill mode (3 / 4 / 5), eager (not capturing), stream device, connected bulk channel, hidden % 64 == 0, sizes
    if (!p2p_bulk_i8_out_supported(stream, s, num_tokens, hidden, wire_bf16)) return false;
    if (!s.pipe_connected || !s.pipe_capable()) return false;  // symmetric pipe: copy stream + same-device events on both ranks
    if (s.copy_stream->native_handle() == stream.native_handle()) return false;
    const uint64_t qstride = (s.slot_bytes / kP2PChunks) & ~uint64_t(255u);
    const uint64_t ne_c    = uint64_t(num_tokens / kP2PPipeMhcChunks) * hidden;
    const uint64_t wire_c  = ne_c + ne_c / 32u;
    return qstride != 0u && wire_c <= qstride && s.local_send.size() >= uint64_t(kP2PChunks) * qstride;
}

Status launch_p2p_bulk_i8_pipe_prepare(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& a,
                                       P2PBulkPipeHandle* handle) {
    if (handle == nullptr) return bad("bulk_i8_pipe: null handle");
    *handle = P2PBulkPipeHandle{};
    // Argument checks of launch_p2p_allreduce_bulk_i8_out (same contract), then the pipe predicate; nothing is enqueued on failure.
    if (!s.connected()) return bad("bulk_i8_pipe: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return bad("bulk_i8_pipe: stream device != state device");
    if (a.num_tokens == 0u) return bad("bulk_i8_pipe: num_tokens == 0 (use launch_p2p_allreduce_bulk_i8_out)");
    if (a.hidden == 0u || (a.hidden & 63u) != 0u) return bad("bulk_i8_pipe: hidden must be a non-zero multiple of 64");
    const uint64_t ne        = uint64_t(a.num_tokens) * a.hidden;
    const uint64_t in_bytes  = ne * 4u;
    const uint64_t out_bytes = ne * (a.round_bf16 ? 2u : 4u);
    if (!a.input.valid() || a.input.size < in_bytes) return bad("bulk_i8_pipe: input view too small");
    if (!a.y_out.valid() || a.y_out.size < out_bytes) return bad("bulk_i8_pipe: y_out view too small");
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.y_out.dev_ptr)) return bad("bulk_i8_pipe: input / y_out must be 16 B aligned");
    // y_out may start exactly at `input` (F32: all four packs read `input` on `stream` before the first reduce stores y_out).
    if (a.y_out.dev_ptr != a.input.dev_ptr && overlaps(a.input.dev_ptr, in_bytes, a.y_out.dev_ptr, out_bytes)) {
        return bad("bulk_i8_pipe: y_out partially overlaps input");
    }
    if (overlaps(a.y_out.dev_ptr, out_bytes, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.y_out.dev_ptr, out_bytes, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(a.input.dev_ptr, in_bytes, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.input.dev_ptr, in_bytes, s.recv.dev_ptr(), s.recv.size())) {
        return bad("bulk_i8_pipe: input / y_out overlap the state's wire buffers");
    }
    if (!p2p_bulk_i8_pipe_supported(stream, s, a.num_tokens, a.hidden, /*wire_bf16=*/true)) {
        return Status::Err(ErrorCode::Unsupported,
                           "p2p_allreduce: bulk_i8_pipe: call not eligible (knob off, T < kP2PPipeMhcMinTokens or T % 4 != 0, "
                           "bulk_i8_out not eligible, no symmetric pipe, launch stream == copy stream or chunk blob > quarter); "
                           "nothing was enqueued");
    }
    P2PBulkPipeHandle h;
    h.state      = &s;
    h.stream     = stream.native_handle();
    h.y_out      = a.y_out.dev_ptr;
    h.num_tokens = a.num_tokens;
    h.hidden     = a.hidden;
    h.chunks     = kP2PPipeMhcChunks;
    h.next       = 0u;
    h.round_bf16 = a.round_bf16;
    const uint32_t per = a.num_tokens / kP2PPipeMhcChunks;  // T % 4 == 0 (predicate)
    for (uint32_t q = 0u; q < kP2PPipeMhcChunks; ++q) {
        h.tok_off[q] = q * per;
        h.tok_cnt[q] = per;
    }
    ScopedDevice dev_guard(s.device_id);
    if (Status st = pipe_mhc_prepare_seq(stream, s, static_cast<const float*>(a.input.dev_ptr), a.hidden, h.tok_off, h.tok_cnt);
        !st.ok()) {
        return st;
    }
    h.active = true;
    *handle  = h;
    g_p2p_pipe_mhc_p21_launches.fetch_add(1u, std::memory_order_relaxed);
    return Status::Ok();
}

Status launch_p2p_bulk_i8_pipe_chunk_reduce(HipStream& stream, const P2PAllReduceState& s, P2PBulkPipeHandle& h, uint32_t q) {
    if (!h.active || h.state != &s) return bad("bulk_i8_pipe: chunk_reduce on an inactive handle / a different state");
    if (h.stream != stream.native_handle()) return bad("bulk_i8_pipe: chunk_reduce must use the prepare stream");
    if (q >= h.chunks || q != h.next) return bad("bulk_i8_pipe: chunks must be reduced in order 0 .. chunks - 1");
    ScopedDevice dev_guard(s.device_id);
    if (Status st = pipe_mhc_chunk_seq(stream, s, h.y_out, h.round_bf16, h.hidden, q, h.tok_off[q], h.tok_cnt[q],
                                       q + 1u == h.chunks);
        !st.ok()) {
        return st;
    }
    ++h.next;
    return Status::Ok();
}

Status launch_p2p_bulk_i8_pipe_finish(HipStream& stream, const P2PAllReduceState& s, P2PBulkPipeHandle& h) {
    if (!h.active) return Status::Ok();
    if (h.state != &s) return bad("bulk_i8_pipe: finish on a different state");
    while (h.next < h.chunks) {
        if (Status st = launch_p2p_bulk_i8_pipe_chunk_reduce(stream, s, h, h.next); !st.ok()) return st;
    }
    h.active = false;
    return Status::Ok();
}

// ---- [P30] MAGNETO_Q4_P2P_SDMA_PULL_P30 ------------------------------------------------------------------------------------------

bool p2p_sdma_pull_p30_enabled() noexcept {
    const int ov = g_p2p_sdma_pull_p30_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_SDMA_PULL_P30");
        return e != nullptr && e[0] != '\0' && e[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return on;
}
void p2p_set_sdma_pull_p30_override_for_test(int mode) noexcept {
    g_p2p_sdma_pull_p30_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      p2p_get_sdma_pull_p30_override_for_test() noexcept { return g_p2p_sdma_pull_p30_override.load(std::memory_order_relaxed); }
uint64_t p2p_sdma_pull_p30_launches_for_test() noexcept { return g_p2p_sdma_pull_p30_launches.load(std::memory_order_relaxed); }
void     p2p_reset_sdma_pull_p30_launches_for_test() noexcept { g_p2p_sdma_pull_p30_launches.store(0u, std::memory_order_relaxed); }

bool p2p_pull_sdma_p30_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden) noexcept {
    if (!p2p_sdma_pull_p30_enabled()) return false;
    if (num_tokens == 0u || hidden == 0u || (hidden & 7u) != 0u) return false;
    if (!s.connected() || !has_chunk_channel(s)) return false;  // flag bank 6 + ctrl on BOTH ranks (kP2PFlagsBytes / kP2PCtrlBytes)
    if (!s.pipe_connected || !s.pipe_capable() || s.copy_stream == nullptr) return false;  // private copy stream + same-device events
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return false;
    if (stream_capturing(stream)) return false;  // eager only: the copies / events are never captured
    return s.copy_stream->native_handle() != stream.native_handle();
}

Status launch_p2p_pull_sdma_p30_begin(HipStream& stream, const P2PAllReduceState& s, const P2PPullSdmaArgs& a,
                                      P2PPullSdmaHandle* handle) {
    if (handle == nullptr) return bad("pull_sdma_p30: handle is null");
    *handle = P2PPullSdmaHandle{};
    if (!s.connected()) return bad("pull_sdma_p30: state is not created + connected");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) return bad("pull_sdma_p30: stream device != state device");
    if (a.num_tokens == 0u) return Status::Ok();  // symmetric no-op (no launch, no counter advance; the handle stays inactive)
    if (a.hidden == 0u || (a.hidden & 7u) != 0u) return bad("pull_sdma_p30: hidden must be a non-zero multiple of 8");
    const bool     in_bf16  = (a.in_dtype == P2PDType::BF16);
    const uint64_t ne       = uint64_t(a.num_tokens) * a.hidden;
    const uint64_t in_size  = ne * (in_bf16 ? 2u : 4u);
    const uint64_t out_size = ne * (a.out_bf16 ? 2u : 4u);
    if (!a.input.valid() || a.input.size < in_size || !aligned16(a.input.dev_ptr)) return bad("pull_sdma_p30: input too small / unaligned");
    if (!a.peer_input.valid() || a.peer_input.size < in_size || !aligned16(a.peer_input.dev_ptr)) {
        return bad("pull_sdma_p30: peer_input too small / unaligned");
    }
    if (!a.y_out.valid() || a.y_out.size < out_size || !aligned16(a.y_out.dev_ptr)) return bad("pull_sdma_p30: y_out too small / unaligned");
    DeviceView landing = a.landing;
    if (!landing.valid()) {
        if (in_bf16 != a.out_bf16) return bad("pull_sdma_p30: a null landing view needs in / out of the same element size");
        landing = a.y_out;
    } else {
        if (landing.size < in_size || !aligned16(landing.dev_ptr)) return bad("pull_sdma_p30: landing too small / unaligned");
        const bool exact_inplace = landing.dev_ptr == a.y_out.dev_ptr && in_bf16 == a.out_bf16;
        if (!exact_inplace && overlaps(landing.dev_ptr, in_size, a.y_out.dev_ptr, out_size)) {
            return bad("pull_sdma_p30: landing partially overlaps y_out");
        }
    }
    // The peer may read `input` until K_fin, i.e. after our reduces stored y_out: input must not overlap y_out / landing.
    if (overlaps(a.input.dev_ptr, in_size, a.y_out.dev_ptr, out_size) || overlaps(a.input.dev_ptr, in_size, landing.dev_ptr, in_size)) {
        return bad("pull_sdma_p30: input overlaps y_out / landing");
    }
    if (overlaps(landing.dev_ptr, in_size, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(landing.dev_ptr, in_size, s.local_send.dev_ptr(), s.local_send.size()) ||
        overlaps(a.y_out.dev_ptr, out_size, s.recv.dev_ptr(), s.recv.size()) ||
        overlaps(a.y_out.dev_ptr, out_size, s.local_send.dev_ptr(), s.local_send.size())) {
        return bad("pull_sdma_p30: landing / y_out overlap the state's wire buffers");
    }
    if (!p2p_pull_sdma_p30_supported(stream, s, a.num_tokens, a.hidden)) {
        return Status::Err(ErrorCode::Unsupported,
                           "p2p_allreduce: pull_sdma_p30: call not eligible (knob off, capturing, no private copy stream / events, "
                           "stream == copy stream, or bad hidden); nothing was enqueued");
    }
    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs   = static_cast<hipStream_t>(stream.native_handle());
    HipStream&        cs   = *s.copy_stream;
    const hipStream_t cs_h = static_cast<hipStream_t>(cs.native_handle());
    const P2PPullCtlParams cp = pull_ctl_params(s);

    // hs: K_ready (post, never waits) -> K_wait (one sleeping wave) -> record pack_ev[0]
    hipLaunchKernelGGL((k_p2p_pull_ctl_p30<0u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "pull_sdma_p30(ready)"); !st.ok()) return st;
    hipLaunchKernelGGL((k_p2p_pull_ctl_p30<1u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "pull_sdma_p30(wait ready)"); !st.ok()) return st;
    if (Status st = stream.record_event(*s.pack_ev[0]); !st.ok()) return st;

    // cs: wait pack_ev[0] (same device) -> pull slice 0 -> record pack_ev[1] -> pull slice 1 -> K_ack (post only) -> copy_done_ev
    P2PPullSdmaHandle h;
    h.state      = &s;
    h.stream     = stream.native_handle();
    h.input      = a.input.dev_ptr;
    h.landing    = landing.dev_ptr;
    h.y_out      = a.y_out.dev_ptr;
    h.num_tokens = a.num_tokens;
    h.hidden     = a.hidden;
    h.in_bf16    = in_bf16;
    h.out_bf16   = a.out_bf16;
    h.tok_off[0] = 0u;
    h.tok_cnt[0] = (a.num_tokens + 1u) / 2u;
    h.tok_off[1] = h.tok_cnt[0];
    h.tok_cnt[1] = a.num_tokens - h.tok_cnt[0];
    const uint64_t row_bytes = uint64_t(a.hidden) * (in_bf16 ? 2u : 4u);
    if (Status st = cs.wait_event(*s.pack_ev[0]); !st.ok()) return st;
    for (uint32_t q = 0u; q < kP2PPullSlices; ++q) {
        const uint64_t off   = uint64_t(h.tok_off[q]) * row_bytes;
        const uint64_t bytes = uint64_t(h.tok_cnt[q]) * row_bytes;
        if (bytes != 0u) {
            if (Status st = cs.copy_peer_async(a.peer_input.slice(off, bytes), s.peer_device_id, landing.slice(off, bytes), s.device_id,
                                               bytes);
                !st.ok()) {
                return st;
            }
        }
        if (q == 0u) {
            if (Status st = cs.record_event(*s.pack_ev[1]); !st.ok()) return st;
        }
    }
    hipLaunchKernelGGL((k_p2p_pull_ctl_p30<2u>), dim3(1), dim3(32), 0, cs_h, cp);
    if (Status st = hip_err(hipGetLastError(), "pull_sdma_p30(ack)"); !st.ok()) return st;
    if (Status st = cs.record_event(*s.copy_done_ev); !st.ok()) return st;

    h.next   = 0u;
    h.active = true;
    *handle  = h;
    g_p2p_sdma_pull_p30_launches.fetch_add(1u, std::memory_order_relaxed);
    return Status::Ok();
}

Status launch_p2p_pull_sdma_p30_slice(HipStream& stream, const P2PAllReduceState& s, P2PPullSdmaHandle& h, uint32_t q) {
    if (!h.active) return Status::Ok();  // T == 0 no-op handle
    if (h.state != &s) return bad("pull_sdma_p30: slice on a different state");
    if (h.stream != stream.native_handle()) return bad("pull_sdma_p30: slice must use the begin stream");
    if (q >= kP2PPullSlices || q != h.next) return bad("pull_sdma_p30: slices must be reduced in order 0, 1");
    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    // Same-device events only: slice 0 landed (pack_ev[1]) / every copy + the ACK post done (copy_done_ev).
    if (Status st = stream.wait_event(q == 0u ? *s.pack_ev[1] : *s.copy_done_ev); !st.ok()) return st;
    if (h.tok_cnt[q] != 0u) {
        const uint64_t      e0 = uint64_t(h.tok_off[q]) * h.hidden;
        const uint64_t      ib = h.in_bf16 ? 2u : 4u;
        const uint64_t      ob = h.out_bf16 ? 2u : 4u;
        P2PPullReduceParams rp{};
        rp.own   = static_cast<const uint8_t*>(h.input) + e0 * ib;
        rp.peer  = static_cast<const uint8_t*>(h.landing) + e0 * ib;
        rp.y_out = static_cast<uint8_t*>(h.y_out) + e0 * ob;
        rp.n_vec = (uint64_t(h.tok_cnt[q]) * h.hidden) / 8u;
        rp.err   = pull_ctl_params(s).err;
        rp.rank  = static_cast<uint32_t>(s.rank);
        if (h.in_bf16 && h.out_bf16) {
            hipLaunchKernelGGL((k_p2p_pull_reduce_p30<true, true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, rp);
        } else if (h.in_bf16) {
            hipLaunchKernelGGL((k_p2p_pull_reduce_p30<true, false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, rp);
        } else if (h.out_bf16) {
            hipLaunchKernelGGL((k_p2p_pull_reduce_p30<false, true>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, rp);
        } else {
            hipLaunchKernelGGL((k_p2p_pull_reduce_p30<false, false>), dim3(kBulkBlocks), dim3(kBulkThreads), 0, hs, rp);
        }
        if (Status st = hip_err(hipGetLastError(), "pull_sdma_p30(reduce)"); !st.ok()) return st;
    }
    h.next = q + 1u;
    return Status::Ok();
}

Status launch_p2p_pull_sdma_p30_finish(HipStream& stream, const P2PAllReduceState& s, P2PPullSdmaHandle& h) {
    if (!h.active) return Status::Ok();
    if (h.state != &s) return bad("pull_sdma_p30: finish on a different state");
    if (h.stream != stream.native_handle()) return bad("pull_sdma_p30: finish must use the begin stream");
    Status first = Status::Ok();
    for (uint32_t q = h.next; q < kP2PPullSlices; ++q) {
        Status sr = launch_p2p_pull_sdma_p30_slice(stream, s, h, q);
        if (!sr.ok()) {
            if (first.ok()) first = sr;
            h.next = q + 1u;  // keep going: K_fin below must still be enqueued (channel lockstep)
        }
    }
    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    // The copy stream's work of this call (landing writes, the ACK post, its reads of the counter) precedes K_fin's counter advance and
    // the caller's next use of `landing` (idempotent if slice 1 already waited it).
    if (Status st = stream.wait_event(*s.copy_done_ev); !st.ok() && first.ok()) first = st;
    const P2PPullCtlParams cp = pull_ctl_params(s);
    hipLaunchKernelGGL((k_p2p_pull_ctl_p30<3u>), dim3(1), dim3(32), 0, hs, cp);
    if (Status st = hip_err(hipGetLastError(), "pull_sdma_p30(wait ack + advance)"); !st.ok() && first.ok()) first = st;
    h.active = false;
    return first;
}

Status launch_p2p_allreduce_pull_sdma_bf16_p30(HipStream& stream, const P2PAllReduceState& s, const P2PPullSdmaArgs& args) {
    P2PPullSdmaHandle h;
    if (Status st = launch_p2p_pull_sdma_p30_begin(stream, s, args, &h); !st.ok()) return st;
    Status first = Status::Ok();
    for (uint32_t q = 0u; q < kP2PPullSlices; ++q) {
        Status sr = launch_p2p_pull_sdma_p30_slice(stream, s, h, q);
        if (!sr.ok()) {
            first = sr;
            break;
        }
    }
    Status sf = launch_p2p_pull_sdma_p30_finish(stream, s, h);
    return first.ok() ? sf : first;
}

// ---- [P31] public knobs / counters / predicates ----------------------------------------------------------------------------------
int p2p_pf_p2p_bulk_all_p31_mode() noexcept { return p31_bulk_mode_for_dispatch(); }

void p2p_set_pf_p2p_bulk_all_p31_override_for_test(int mode) noexcept {
    g_p2p_pf_bulk_all_p31_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : (mode == 1 ? 1 : 2)), std::memory_order_relaxed);
}
int p2p_get_pf_p2p_bulk_all_p31_override_for_test() noexcept {
    return g_p2p_pf_bulk_all_p31_override.load(std::memory_order_relaxed);
}
uint32_t p2p_pf_p2p_bulk_all_p31_min_tokens() noexcept { return p2p_pf_bulk_all_p31_min_t_env(); }
uint64_t p2p_pf_p2p_bulk_all_p31_launches_for_test() noexcept {
    return g_p2p_pf_bulk_all_p31_launches.load(std::memory_order_relaxed);
}
uint64_t p2p_pf_p2p_bulk_all_p31_wire_launches_for_test(uint32_t wire) noexcept {
    if (wire == 0u) return g_p2p_pf_bulk_all_p31_f32_launches.load(std::memory_order_relaxed);
    if (wire == 1u) return g_p2p_pf_bulk_all_p31_bf16_launches.load(std::memory_order_relaxed);
    if (wire == 2u) return g_p2p_pf_bulk_all_p31_i8_launches.load(std::memory_order_relaxed);
    return 0u;
}
void p2p_reset_pf_p2p_bulk_all_p31_launches_for_test() noexcept {
    g_p2p_pf_bulk_all_p31_launches.store(0u, std::memory_order_relaxed);
    g_p2p_pf_bulk_all_p31_f32_launches.store(0u, std::memory_order_relaxed);
    g_p2p_pf_bulk_all_p31_bf16_launches.store(0u, std::memory_order_relaxed);
    g_p2p_pf_bulk_all_p31_i8_launches.store(0u, std::memory_order_relaxed);
}
int p2p_hc_write_p31_wire(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a) noexcept {
    return p31_route_wire(stream, s, a, stream_capturing(stream));
}

bool p2p_dec_mwg_p31_enabled() noexcept {
    const int ov = g_p2p_dec_mwg_p31_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return p2p_dec_mwg_p31_env();
}
void p2p_set_dec_mwg_p31_override_for_test(int mode) noexcept {
    g_p2p_dec_mwg_p31_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int p2p_get_dec_mwg_p31_override_for_test() noexcept { return g_p2p_dec_mwg_p31_override.load(std::memory_order_relaxed); }
uint32_t p2p_dec_mwg_p31_min_tokens() noexcept {
    const int ov = g_p2p_dec_mwg_p31_min_t_override.load(std::memory_order_relaxed);
    if (ov > 0) return ov > int(kP2PMwgMaxTokens) ? kP2PMwgMaxTokens : static_cast<uint32_t>(ov);
    return p2p_dec_mwg_p31_min_t_env();
}
void p2p_set_dec_mwg_p31_min_tokens_for_test(int t) noexcept {
    g_p2p_dec_mwg_p31_min_t_override.store(t <= 0 ? -1 : t, std::memory_order_relaxed);
}
uint64_t p2p_dec_mwg_p31_launches_for_test() noexcept { return g_p2p_dec_mwg_p31_launches.load(std::memory_order_relaxed); }
void     p2p_reset_dec_mwg_p31_launches_for_test() noexcept { g_p2p_dec_mwg_p31_launches.store(0u, std::memory_order_relaxed); }

bool p2p_hc_write_norm_uses_mwg_p31(const P2PAllReduceState& s, uint32_t num_tokens) noexcept {
    // Mirrors launch_p2p_allreduce_hc_write_norm: the 1wg dispatch decision, then the shard / wide / P25 decisions, then mwg.
    const uint32_t wg_per_tok = has_1wg_channel(s) ? p2p_hc_write_norm_1wg_effective_blocks_per_token(num_tokens) : 0u;
    if (wg_per_tok == 0u) return false;
    const bool use_shard = (wg_per_tok == 2u) && p2p_1wg_mode() == 2 && p2p_1wg_shard_p18();
    const bool use_wide  = !use_shard && (wg_per_tok == 1u || wg_per_tok == 2u) && p2p_1wg_wide_p20();
    return mwg_p31_selected(s, num_tokens, wg_per_tok, use_shard, use_wide, p2p_p25_1wg_selected(use_shard, use_wide));
}

// ============================================================================
// [SubFrame] Single System-Scope Release P2P Bulk Push (MAGNETO_Q4_P2P_SINGLE_FLAG=1)
// ============================================================================
namespace {

std::atomic<int>      g_p2p_single_flag_override{-1};
std::atomic<uint64_t> g_p2p_single_flag_launches{0u};

constexpr uint32_t kSfThreads   = 256u;  // 8 x wave32
constexpr uint32_t kSfMaxBlocks = 64u;   // <= 64 CUs -> max 512 waves (well below 2048 stall band)

// Per-WG AGENT-scope release fence + LDS-only barrier (NO system flush per WG!).
__device__ __forceinline__ void sf_release_agent_then_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

// Single SYSTEM-scope release fence executed ONLY by the last finishing WG.
__device__ __forceinline__ void sf_release_system() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#else
    __threadfence_system();
#endif
}

struct P2PSfPushParams {
    const uint8_t* in;
    uint8_t*       peer_recv;
    uint8_t*       local_q_copy;  // optional for INT8_G64
    uint64_t*      peer_sf_flags; // bank 7 [parity 0, parity 1] (stride kP2PFlagStrideU64)
    uint64_t*      sf_epoch;      // ctrl + kP2PCtrlSfEpochOffset
    uint32_t*      sf_done;       // ctrl + kP2PCtrlSfDoneOffset
    uint64_t       slot_bytes;
    uint64_t       num_elems;
};

// Shared last-WG completion tail: agent fence + device atomicAdd -> ONLY last WG resets counter,
// issues ONE system-scope release fence, advances sf_epoch, and publishes ONE peer flag.
__device__ __forceinline__ void sf_last_wg_publish(const P2PSfPushParams& p, uint64_t ep, uint64_t parity) {
    sf_release_agent_then_lds_barrier();
    if (threadIdx.x == 0u) {
        const uint32_t old = __hip_atomic_fetch_add(p.sf_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == gridDim.x - 1u) {
            __hip_atomic_store(p.sf_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            sf_release_system();
            __hip_atomic_store(p.sf_epoch, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            uint64_t* pf = p.peer_sf_flags + parity * kP2PFlagStrideU64;
            __hip_atomic_store(pf, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Push kernel: kWire == 0 (F32, 4 B/elem), 1 (BF16, 2 B/elem), 2 (INT8_G64, ne + ne/32 B).
template <uint32_t kWire, bool kInBf16>
__global__ __launch_bounds__(kSfThreads) void k_p2p_sf_push_signal(P2PSfPushParams p) {
    const uint64_t ep     = __hip_atomic_load(p.sf_epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    const uint64_t parity = ep & 1u;
    uint8_t*       dst    = p.peer_recv + parity * p.slot_bytes;
    const uint32_t tid    = threadIdx.x;
    const uint32_t nb     = gridDim.x;
    const uint32_t b      = blockIdx.x;

    if constexpr (kWire == 0u) {
        // Exact F32 (4 B/elem) -> 16 B uint4 stores (4 floats / vec)
        const uint64_t n_vec = p.num_elems >> 2;
        const uint64_t beg   = (n_vec * b) / nb;
        const uint64_t end   = (n_vec * (b + 1u)) / nb;
        const uint4*   src   = reinterpret_cast<const uint4*>(p.in);
        uint4*         d4    = reinterpret_cast<uint4*>(dst);
        for (uint64_t v = beg + tid; v < end; v += blockDim.x) {
            d4[v] = src[v];
        }
    } else if constexpr (kWire == 1u) {
        // BF16 wire (2 B/elem) -> 16 B uint4 stores (8 BF16 / vec)
        const uint64_t n_vec = p.num_elems >> 3;
        const uint64_t beg   = (n_vec * b) / nb;
        const uint64_t end   = (n_vec * (b + 1u)) / nb;
        uint4*         d4    = reinterpret_cast<uint4*>(dst);
        if constexpr (kInBf16) {
            const uint4* src = reinterpret_cast<const uint4*>(p.in);
            for (uint64_t v = beg + tid; v < end; v += blockDim.x) {
                d4[v] = src[v];
            }
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(p.in);
            for (uint64_t v = beg + tid; v < end; v += blockDim.x) {
                const uint4 u0 = src[2u * v];
                const uint4 u1 = src[2u * v + 1u];
                const float f0 = __uint_as_float(u0.x);
                const float f1 = __uint_as_float(u0.y);
                const float f2 = __uint_as_float(u0.z);
                const float f3 = __uint_as_float(u0.w);
                const float f4 = __uint_as_float(u1.x);
                const float f5 = __uint_as_float(u1.y);
                const float f6 = __uint_as_float(u1.z);
                const float f7 = __uint_as_float(u1.w);
                uint4 o;
                o.x   = f32_to_bf16_bits_rne(f0) | (f32_to_bf16_bits_rne(f1) << 16);
                o.y   = f32_to_bf16_bits_rne(f2) | (f32_to_bf16_bits_rne(f3) << 16);
                o.z   = f32_to_bf16_bits_rne(f4) | (f32_to_bf16_bits_rne(f5) << 16);
                o.w   = f32_to_bf16_bits_rne(f6) | (f32_to_bf16_bits_rne(f7) << 16);
                d4[v] = o;
            }
        }
    } else {
        // INT8 per-64 F16 scale blob: [ne int8][ne / 64 fp16]
        const uint64_t ne    = p.num_elems;
        const uint64_t G     = ne >> 6;
        const uint64_t g0    = (G * b) / nb;
        const uint64_t g1    = (G * (b + 1u)) / nb;
        const uint32_t lane8 = tid & 7u;
        const uint32_t sub   = tid >> 3;
        const uint32_t nsubs = blockDim.x >> 3;
        const uint4*   inl   = reinterpret_cast<const uint4*>(p.in);
        for (uint64_t g = g0 + sub; g < g1; g += nsubs) {
            const uint64_t v  = g * 8u + lane8;
            uint4          u0, u1;
            if constexpr (kInBf16) {
                const uint4 b4 = inl[v];
                u0             = make_uint4((b4.x & 0xFFFFu) << 16, b4.x & 0xFFFF0000u,
                                            (b4.y & 0xFFFFu) << 16, b4.y & 0xFFFF0000u);
                u1             = make_uint4((b4.z & 0xFFFFu) << 16, b4.z & 0xFFFF0000u,
                                            (b4.w & 0xFFFFu) << 16, b4.w & 0xFFFF0000u);
            } else {
                u0 = inl[2u * v];
                u1 = inl[2u * v + 1u];
            }
            uint32_t    sb = 0u;
            const uint2 qw = q8_quant8(u0, u1, sb);
            *reinterpret_cast<uint2*>(dst + v * 8u) = qw;
            if (p.local_q_copy != nullptr) *reinterpret_cast<uint2*>(p.local_q_copy + v * 8u) = qw;
            if (lane8 == 0u) {
                *reinterpret_cast<uint16_t*>(dst + ne + g * 2u) = static_cast<uint16_t>(sb);
                if (p.local_q_copy != nullptr) {
                    *reinterpret_cast<uint16_t*>(p.local_q_copy + ne + g * 2u) = static_cast<uint16_t>(sb);
                }
            }
        }
    }

    sf_last_wg_publish(p, ep, parity);
}

struct P2PSfWaitReduceParams {
    const uint8_t* local_in;
    const uint8_t* local_recv;
    uint8_t*       out;
    const uint8_t* res;
    uint64_t*      local_sf_flags;
    const uint64_t* sf_epoch;
    uint32_t*      err;
    uint64_t       slot_bytes;
    uint64_t       num_elems;
    uint64_t       spin_limit;
    uint32_t       spin_sleep;
    uint32_t       rank;
};

// Receiver helper: thread 0 relaxed spin-wait + LDS broadcast + single SYSTEM acquire per wave.
__device__ __forceinline__ bool sf_wait_flag_block(uint64_t* local_sf_flags, uint64_t ep, uint64_t spin_limit,
                                                   uint32_t spin_sleep, uint32_t* err, uint32_t& s_ok) {
    const uint64_t parity = ep & 1u;
    uint64_t*      lflag  = local_sf_flags + parity * kP2PFlagStrideU64;
    if (threadIdx.x == 0u) {
        s_ok = p2p_spin_flag(lflag, ep, spin_limit, spin_sleep, err) ? 1u : 0u;
    }
    p2p_lds_barrier();
    if (s_ok == 0u) return false;
    p2p_acquire_observed_flag(lflag, ep, threadIdx.x >> 5);
    return true;
}

template <uint32_t kWire, bool kOutBf16, bool kHasRes, bool kLocalIsQ8>
__global__ __launch_bounds__(kSfThreads) void k_p2p_sf_wait_reduce(P2PSfWaitReduceParams p) {
    __shared__ uint32_t s_ok;
    const uint64_t ep = __hip_atomic_load(const_cast<uint64_t*>(p.sf_epoch), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (!sf_wait_flag_block(p.local_sf_flags, ep, p.spin_limit, p.spin_sleep, p.err, s_ok)) return;

    const uint64_t parity = ep & 1u;
    const uint8_t* recvl  = p.local_recv + parity * p.slot_bytes;
    const bool     r0     = (p.rank == 0u);
    const uint32_t tid    = threadIdx.x;
    const uint32_t nb     = gridDim.x;
    const uint32_t b      = blockIdx.x;

    if constexpr (kWire == 2u) {
        // INT8_G64 wire
        const uint64_t ne    = p.num_elems;
        const uint64_t G     = ne >> 6;
        const uint64_t g0    = (G * b) / nb;
        const uint64_t g1    = (G * (b + 1u)) / nb;
        const uint32_t lane8 = tid & 7u;
        const uint32_t sub   = tid >> 3;
        const uint32_t nsubs = blockDim.x >> 3;
        for (uint64_t g = g0 + sub; g < g1; g += nsubs) {
            const uint64_t v = g * 8u + lane8;
            float          a[8], c[8], y[8];
            if constexpr (kLocalIsQ8) {
                q8_dequant8_g(p.local_in, ne, v, true, a);
            } else {
                load_f32<false, 8u>(p.local_in, v, a);
            }
            q8_dequant8_g(recvl, ne, v, true, c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                y[j] = (r0 ? a[j] : c[j]) + (r0 ? c[j] : a[j]);
            }
            if constexpr (kHasRes) {
                float rv[8];
                load_f32<kOutBf16, 8u>(p.res, v, rv);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) y[j] += rv[j];
            }
            store_f32<kOutBf16, 8u>(p.out, v, y);
        }
    } else {
        // F32 (kWire == 0) or BF16 (kWire == 1) wire, 8 elements per vector
        constexpr bool kWireBf16 = (kWire == 1u);
        const uint64_t n_vec     = p.num_elems >> 3;
        const uint64_t beg       = (n_vec * b) / nb;
        const uint64_t end       = (n_vec * (b + 1u)) / nb;
        for (uint64_t v = beg + tid; v < end; v += blockDim.x) {
            float a[8], c[8], y[8];
            load_f32<false, 8u>(p.local_in, v, a);
            // BF16 output: round the local half like the peer's, so both ranks of an AllReduce get identical bits.
            // F32 output (row-disjoint reduce-scatter only): keep it exact; rounding it would only add error to `y`.
            if constexpr (kWireBf16 && kOutBf16) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) a[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(a[j]));
            }
            load_f32<kWireBf16, 8u>(recvl, v, c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                y[j] = (r0 ? a[j] : c[j]) + (r0 ? c[j] : a[j]);
            }
            if constexpr (kHasRes) {
                float rv[8];
                load_f32<kOutBf16, 8u>(p.res, v, rv);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) y[j] += rv[j];
            }
            store_f32<kOutBf16, 8u>(p.out, v, y);
        }
    }
}

template <uint32_t kWire>
__global__ __launch_bounds__(kSfThreads) void k_p2p_sf_wait_unpack(P2PSfWaitReduceParams p) {
    __shared__ uint32_t s_ok;
    const uint64_t ep = __hip_atomic_load(const_cast<uint64_t*>(p.sf_epoch), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (!sf_wait_flag_block(p.local_sf_flags, ep, p.spin_limit, p.spin_sleep, p.err, s_ok)) return;

    const uint64_t parity = ep & 1u;
    const uint8_t* recvl  = p.local_recv + parity * p.slot_bytes;
    const uint32_t tid    = threadIdx.x;
    const uint32_t nb     = gridDim.x;
    const uint32_t b      = blockIdx.x;

    if constexpr (kWire == 2u) {
        const uint64_t ne    = p.num_elems;
        const uint64_t G     = ne >> 6;
        const uint64_t g0    = (G * b) / nb;
        const uint64_t g1    = (G * (b + 1u)) / nb;
        const uint32_t lane8 = tid & 7u;
        const uint32_t sub   = tid >> 3;
        const uint32_t nsubs = blockDim.x >> 3;
        for (uint64_t g = g0 + sub; g < g1; g += nsubs) {
            const uint64_t v = g * 8u + lane8;
            float          c[8];
            q8_dequant8_g(recvl, ne, v, true, c);
            store_f32<true, 8u>(p.out, v, c);
        }
    } else {
        // Direct BF16 copy (16 B = 8 BF16 per vector)
        const uint64_t n_vec = p.num_elems >> 3;
        const uint64_t beg   = (n_vec * b) / nb;
        const uint64_t end   = (n_vec * (b + 1u)) / nb;
        const uint4*   s4    = reinterpret_cast<const uint4*>(recvl);
        uint4*         d4    = reinterpret_cast<uint4*>(p.out);
        for (uint64_t v = beg + tid; v < end; v += blockDim.x) {
            d4[v] = s4[v];
        }
    }
}

struct P2PSfHcWriteParams {
    P2PHcWriteParams base;
    uint64_t*        local_sf_flags;
    const uint64_t*  sf_epoch;
};

template <bool kWireBf16, bool kRoundBf16, bool kHc4, bool kHidden2048>
__global__ __launch_bounds__(kSfThreads) void k_p2p_sf_wait_hc_write(P2PSfHcWriteParams q) {
    __shared__ uint32_t s_ok;
    const P2PHcWriteParams& p  = q.base;
    const uint64_t          ep = __hip_atomic_load(const_cast<uint64_t*>(q.sf_epoch), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (!sf_wait_flag_block(q.local_sf_flags, ep, p.spin_limit, p.spin_sleep, p.err, s_ok)) return;

    const uint64_t parity = ep & 1u;
    const uint8_t* recvl  = p.local_recv + parity * p.slot_bytes;
    const bool     r0     = (p.rank == 0u);
    const uint64_t n_vec2 = p.n_vec >> 1;  // 8 elements per vec
    const uint64_t beg    = (n_vec2 * blockIdx.x) / gridDim.x;
    const uint64_t end    = (n_vec2 * (blockIdx.x + 1u)) / gridDim.x;
    for (uint64_t v = beg + threadIdx.x; v < end; v += blockDim.x) {
        float a[8], c[8], y[8];
        load_f32<false, 8u>(reinterpret_cast<const uint8_t*>(p.in), v, a);
        if constexpr (kWireBf16) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) a[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(a[j]));
        }
        load_f32<kWireBf16, 8u>(recvl, v, c);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            y[j] = (r0 ? a[j] : c[j]) + (r0 ? c[j] : a[j]);
            if constexpr (kRoundBf16) y[j] = bf16_bits_to_f32(f32_to_bf16_bits_rne(y[j]));
        }
        hcw_apply_y<kHc4, kHidden2048>(p, v, y);
    }
}

uint32_t sf_grid_blocks(uint64_t work_items) noexcept {
    if (work_items == 0u) return 1u;
    const uint64_t want = (work_items + 255u) / 256u;
    return want > kSfMaxBlocks ? kSfMaxBlocks : (want < 1u ? 1u : static_cast<uint32_t>(want));
}

}  // namespace

bool p2p_single_flag_enabled() noexcept {
    const int ov = g_p2p_single_flag_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_SINGLE_FLAG");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

void p2p_set_single_flag_override_for_test(int mode) noexcept {
    g_p2p_single_flag_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_get_single_flag_override_for_test() noexcept {
    return g_p2p_single_flag_override.load(std::memory_order_relaxed);
}

uint64_t p2p_single_flag_launches_for_test() noexcept {
    return g_p2p_single_flag_launches.load(std::memory_order_relaxed);
}

void p2p_reset_single_flag_launches_for_test() noexcept {
    g_p2p_single_flag_launches.store(0u, std::memory_order_relaxed);
}

std::unique_ptr<HipStream> p2p_create_nonblocking_stream(int32_t device_id) {
    return P2POwnedStream::create(device_id);
}

Status p2p_allreduce_alloc_sf_channel(HipDevice& dev, P2PAllReduceState& s) {
    if (!s.created()) return bad("alloc_sf_channel: state must be created first");
    if (dev.caps().device_id != s.device_id) return bad("alloc_sf_channel: device mismatch");
    if (s.sf_capable()) return Status::Ok();
    if (Status st = dev.alloc_finegrained(2u * s.slot_bytes, &s.sf_recv); !st.ok()) {
        s.sf_recv.reset();
        (void)hipGetLastError();
        return st;
    }
    HipStream& stream = dev.compute_stream();
    if (Status st = stream.memset_async(s.sf_recv.view(), 0u, s.sf_recv.size()); !st.ok()) return st;
    return stream.synchronize();
}

Status launch_p2p_sf_push_signal(HipStream& stream, const P2PAllReduceState& s, const P2PSingleFlagPushArgs& a) {
    if (!s.connected()) return bad("sf_push_signal: state is not created + connected");
    if (!has_sf_channel(s)) return bad("sf_push_signal: single-flag channel not connected (disjoint sf_recv required)");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("sf_push_signal: stream device != state device");
    }
    if (a.num_elems == 0u) return Status::Ok();
    const uint64_t in_elem_b = a.in_is_bf16 ? 2u : 4u;
    const uint64_t in_bytes  = a.num_elems * in_elem_b;
    uint64_t       wire_bytes = 0u;
    if (a.wire == P2PSfWire::F32) {
        if (a.in_is_bf16) return bad("sf_push_signal: F32 wire requires F32 input");
        if ((a.num_elems & 3u) != 0u) return bad("sf_push_signal: F32 wire requires num_elems % 4 == 0");
        wire_bytes = a.num_elems * 4u;
    } else if (a.wire == P2PSfWire::BF16) {
        if ((a.num_elems & 7u) != 0u) return bad("sf_push_signal: BF16 wire requires num_elems % 8 == 0");
        wire_bytes = a.num_elems * 2u;
    } else {
        if ((a.num_elems & 63u) != 0u) return bad("sf_push_signal: INT8_G64 wire requires num_elems % 64 == 0");
        wire_bytes = a.num_elems + (a.num_elems >> 5);
        if (a.local_q_copy.valid() && (a.local_q_copy.size < wire_bytes || !aligned16(a.local_q_copy.dev_ptr))) {
            return bad("sf_push_signal: local_q_copy too small or unaligned");
        }
    }
    if (wire_bytes > s.slot_bytes) return bad("sf_push_signal: payload exceeds slot_bytes");
    if (!a.input.valid() || a.input.size < in_bytes || !aligned16(a.input.dev_ptr)) {
        return bad("sf_push_signal: input invalid, too small, or unaligned");
    }

    auto* const ctrl_b = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    P2PSfPushParams prm{};
    prm.in            = static_cast<const uint8_t*>(a.input.dev_ptr);
    prm.peer_recv     = static_cast<uint8_t*>(s.peer_sf_recv.dev_ptr);
    prm.local_q_copy  = a.local_q_copy.valid() ? static_cast<uint8_t*>(a.local_q_copy.dev_ptr) : nullptr;
    prm.peer_sf_flags = static_cast<uint64_t*>(s.peer_flags.dev_ptr) + kP2PSfFlagsOffsetU64;
    prm.sf_epoch      = reinterpret_cast<uint64_t*>(ctrl_b + kP2PCtrlSfEpochOffset);
    prm.sf_done       = reinterpret_cast<uint32_t*>(ctrl_b + kP2PCtrlSfDoneOffset);
    prm.slot_bytes    = s.slot_bytes;
    prm.num_elems     = a.num_elems;

    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t    nb = sf_grid_blocks(a.wire == P2PSfWire::F32 ? (a.num_elems >> 2) : (a.num_elems >> 3));
    if (a.wire == P2PSfWire::F32) {
        hipLaunchKernelGGL((k_p2p_sf_push_signal<0u, false>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
    } else if (a.wire == P2PSfWire::BF16) {
        if (a.in_is_bf16) {
            hipLaunchKernelGGL((k_p2p_sf_push_signal<1u, true>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        } else {
            hipLaunchKernelGGL((k_p2p_sf_push_signal<1u, false>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        }
    } else {
        if (a.in_is_bf16) {
            hipLaunchKernelGGL((k_p2p_sf_push_signal<2u, true>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        } else {
            hipLaunchKernelGGL((k_p2p_sf_push_signal<2u, false>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        }
    }
    const Status st = hip_err(hipGetLastError(), "launch_p2p_sf_push_signal");
    if (st.ok()) g_p2p_single_flag_launches.fetch_add(1u, std::memory_order_relaxed);
    return st;
}

Status launch_p2p_sf_wait_reduce(HipStream& stream, const P2PAllReduceState& s, const P2PSingleFlagReduceArgs& a) {
    if (!s.connected()) return bad("sf_wait_reduce: state is not created + connected");
    if (!has_sf_channel(s)) return bad("sf_wait_reduce: single-flag channel not connected (disjoint sf_recv required)");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("sf_wait_reduce: stream device != state device");
    }
    if (a.num_elems == 0u) return Status::Ok();
    const bool     use_i8   = (a.wire == P2PSfWire::INT8_G64);
    const uint64_t out_b    = a.out_bf16 ? 2u : 4u;
    const uint64_t out_sz   = a.num_elems * out_b;
    const uint64_t wire_sz  = use_i8 ? (a.num_elems + (a.num_elems >> 5))
                                     : (a.wire == P2PSfWire::BF16 ? a.num_elems * 2u : a.num_elems * 4u);
    const uint64_t local_sz = (use_i8 && a.local_is_q8) ? wire_sz : (a.num_elems * 4u);
    if (use_i8 ? ((a.num_elems & 63u) != 0u) : ((a.num_elems & 7u) != 0u)) {
        return bad("sf_wait_reduce: num_elems alignment requirement failed");
    }
    if (wire_sz > s.slot_bytes) return bad("sf_wait_reduce: wire payload exceeds slot_bytes");
    if (!a.local_in.valid() || a.local_in.size < local_sz || !aligned16(a.local_in.dev_ptr)) {
        return bad("sf_wait_reduce: local_in invalid");
    }
    if (!a.output.valid() || a.output.size < out_sz || !aligned16(a.output.dev_ptr)) {
        return bad("sf_wait_reduce: output invalid");
    }
    const bool has_res = a.residual.valid();
    if (has_res && (a.residual.size < out_sz || !aligned16(a.residual.dev_ptr))) {
        return bad("sf_wait_reduce: residual invalid");
    }

    auto* const ctrl_b = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    P2PSfWaitReduceParams prm{};
    prm.local_in       = static_cast<const uint8_t*>(a.local_in.dev_ptr);
    prm.local_recv     = static_cast<const uint8_t*>(s.sf_recv.dev_ptr());
    prm.out            = static_cast<uint8_t*>(a.output.dev_ptr);
    prm.res            = has_res ? static_cast<const uint8_t*>(a.residual.dev_ptr) : nullptr;
    prm.local_sf_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PSfFlagsOffsetU64;
    prm.sf_epoch       = reinterpret_cast<const uint64_t*>(ctrl_b + kP2PCtrlSfEpochOffset);
    prm.err            = reinterpret_cast<uint32_t*>(ctrl_b + kP2PCtrlSeqBytes);
    prm.slot_bytes     = s.slot_bytes;
    prm.num_elems      = a.num_elems;
    prm.spin_limit     = s.spin_limit;
    prm.spin_sleep     = p2p_spin_sleep();
    prm.rank           = static_cast<uint32_t>(s.rank);

    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t    nb = sf_grid_blocks(a.num_elems >> 3);
    auto disp = [&]<uint32_t kW, bool kQ8>() {
        if (a.out_bf16) {
            if (has_res) hipLaunchKernelGGL((k_p2p_sf_wait_reduce<kW, true, true, kQ8>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
            else         hipLaunchKernelGGL((k_p2p_sf_wait_reduce<kW, true, false, kQ8>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        } else {
            if (has_res) hipLaunchKernelGGL((k_p2p_sf_wait_reduce<kW, false, true, kQ8>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
            else         hipLaunchKernelGGL((k_p2p_sf_wait_reduce<kW, false, false, kQ8>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        }
    };
    if (a.wire == P2PSfWire::F32) {
        disp.template operator()<0u, false>();
    } else if (a.wire == P2PSfWire::BF16) {
        disp.template operator()<1u, false>();
    } else if (a.local_is_q8) {
        disp.template operator()<2u, true>();
    } else {
        disp.template operator()<2u, false>();
    }
    return hip_err(hipGetLastError(), "launch_p2p_sf_wait_reduce");
}

Status launch_p2p_sf_wait_unpack(HipStream& stream, const P2PAllReduceState& s, const P2PSingleFlagUnpackArgs& a) {
    if (!s.connected()) return bad("sf_wait_unpack: state is not created + connected");
    if (!has_sf_channel(s)) return bad("sf_wait_unpack: single-flag channel not connected (disjoint sf_recv required)");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("sf_wait_unpack: stream device != state device");
    }
    if (a.num_elems == 0u) return Status::Ok();
    if (a.wire == P2PSfWire::F32) return bad("sf_wait_unpack: only BF16 or INT8_G64 wire supported");
    const bool     use_i8  = (a.wire == P2PSfWire::INT8_G64);
    const uint64_t wire_sz = use_i8 ? (a.num_elems + (a.num_elems >> 5)) : (a.num_elems * 2u);
    const uint64_t dst_sz  = a.num_elems * 2u;
    if (use_i8 ? ((a.num_elems & 63u) != 0u) : ((a.num_elems & 7u) != 0u)) {
        return bad("sf_wait_unpack: num_elems alignment requirement failed");
    }
    if (wire_sz > s.slot_bytes) return bad("sf_wait_unpack: wire payload exceeds slot_bytes");
    if (!a.dst.valid() || a.dst.size < dst_sz || !aligned16(a.dst.dev_ptr)) {
        return bad("sf_wait_unpack: dst invalid, too small, or unaligned");
    }

    auto* const ctrl_b = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    P2PSfWaitReduceParams prm{};
    prm.local_recv     = static_cast<const uint8_t*>(s.sf_recv.dev_ptr());
    prm.out            = static_cast<uint8_t*>(a.dst.dev_ptr);
    prm.local_sf_flags = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PSfFlagsOffsetU64;
    prm.sf_epoch       = reinterpret_cast<const uint64_t*>(ctrl_b + kP2PCtrlSfEpochOffset);
    prm.err            = reinterpret_cast<uint32_t*>(ctrl_b + kP2PCtrlSeqBytes);
    prm.slot_bytes     = s.slot_bytes;
    prm.num_elems      = a.num_elems;
    prm.spin_limit     = s.spin_limit;
    prm.spin_sleep     = p2p_spin_sleep();
    prm.rank           = static_cast<uint32_t>(s.rank);

    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t    nb = sf_grid_blocks(a.num_elems >> 3);
    if (use_i8) {
        hipLaunchKernelGGL((k_p2p_sf_wait_unpack<2u>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
    } else {
        hipLaunchKernelGGL((k_p2p_sf_wait_unpack<1u>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
    }
    return hip_err(hipGetLastError(), "launch_p2p_sf_wait_unpack");
}

Status launch_p2p_single_flag_allreduce(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceArgs& a) {
    if (a.num_elems == 0u) return Status::Ok();
    if (a.in_dtype != P2PDType::F32 || (a.num_elems & 7u) != 0u) {
        return launch_p2p_allreduce(stream, s, a);
    }
    P2PSingleFlagPushArgs pa{};
    pa.input      = a.input;
    pa.num_elems  = a.num_elems;
    pa.wire       = (a.out_dtype == P2PDType::BF16) ? P2PSfWire::BF16 : P2PSfWire::F32;
    pa.in_is_bf16 = false;
    if (Status st = launch_p2p_sf_push_signal(stream, s, pa); !st.ok()) return st;

    P2PSingleFlagReduceArgs ra{};
    ra.local_in    = a.input;
    ra.output      = a.output;
    ra.residual    = a.residual;
    ra.num_elems   = a.num_elems;
    ra.wire        = pa.wire;
    ra.out_bf16    = (a.out_dtype == P2PDType::BF16);
    ra.local_is_q8 = false;
    return launch_p2p_sf_wait_reduce(stream, s, ra);
}

Status launch_p2p_single_flag_allreduce_hc_write(HipStream& stream, const P2PAllReduceState& s,
                                                 const P2PAllReduceHcWriteArgs& a) {
    if (!s.connected()) return bad("sf_hc_write: state is not created + connected");
    if (!has_sf_channel(s)) return bad("sf_hc_write: single-flag channel not connected (disjoint sf_recv required)");
    if (stream.device_id() >= 0 && stream.device_id() != s.device_id) {
        return bad("sf_hc_write: stream device != state device");
    }
    if (a.num_tokens == 0u) return Status::Ok();
    if (a.hidden == 0u || (a.hidden & 7u) != 0u || a.hc == 0u) {
        return bad("sf_hc_write: hidden must be non-zero multiple of 8 and hc > 0");
    }
    const uint64_t ne        = uint64_t(a.num_tokens) * a.hidden;
    const bool     use_bf16  = a.wire_bf16;
    const uint64_t wire_b    = ne * (use_bf16 ? 2u : 4u);
    if (wire_b > s.slot_bytes) return bad("sf_hc_write: payload exceeds slot_bytes");
    if (!a.input.valid() || a.input.size < ne * 4u || !a.h.valid() || a.h.size < ne * a.hc * 2u ||
        !a.inj.valid() || a.inj.size < uint64_t(a.num_tokens) * a.hc * 4u) {
        return bad("sf_hc_write: view too small");
    }
    if (!aligned16(a.input.dev_ptr) || !aligned16(a.h.dev_ptr) || !aligned16(a.inj.dev_ptr)) {
        return bad("sf_hc_write: views must be 16 B aligned");
    }

    P2PSingleFlagPushArgs pa{};
    pa.input      = a.input;
    pa.num_elems  = ne;
    pa.wire       = use_bf16 ? P2PSfWire::BF16 : P2PSfWire::F32;
    pa.in_is_bf16 = false;
    if (Status st = launch_p2p_sf_push_signal(stream, s, pa); !st.ok()) return st;

    auto* const ctrl_b = static_cast<uint8_t*>(s.ctrl.dev_ptr());
    P2PSfHcWriteParams prm{};
    prm.base.in          = static_cast<const float*>(a.input.dev_ptr);
    prm.base.h           = static_cast<uint16_t*>(a.h.dev_ptr);
    prm.base.inj         = static_cast<const float*>(a.inj.dev_ptr);
    prm.base.peer_recv   = static_cast<uint8_t*>(s.peer_sf_recv.dev_ptr);
    prm.base.local_recv  = static_cast<const uint8_t*>(s.sf_recv.dev_ptr());
    prm.base.peer_flags  = static_cast<uint64_t*>(s.peer_flags.dev_ptr);
    prm.base.local_flags = static_cast<uint64_t*>(s.flags.dev_ptr());
    prm.base.seq         = static_cast<uint64_t*>(s.ctrl.dev_ptr());
    prm.base.err         = reinterpret_cast<uint32_t*>(ctrl_b + kP2PCtrlSeqBytes);
    prm.base.slot_bytes  = s.slot_bytes;
    prm.base.n_vec       = ne / 4u;
    prm.base.spin_limit  = s.spin_limit;
    prm.base.spin_sleep  = p2p_spin_sleep();
    prm.base.rank        = static_cast<uint32_t>(s.rank);
    prm.base.hidden      = a.hidden;
    prm.base.hc          = a.hc;
    prm.local_sf_flags   = static_cast<uint64_t*>(s.flags.dev_ptr()) + kP2PSfFlagsOffsetU64;
    prm.sf_epoch         = reinterpret_cast<const uint64_t*>(ctrl_b + kP2PCtrlSfEpochOffset);

    ScopedDevice      dev_guard(s.device_id);
    const hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t    nb = sf_grid_blocks(ne >> 3);
    auto disp = [&]<bool kW, bool kR>() {
        if (a.hc == 4u && a.hidden == 2048u) {
            hipLaunchKernelGGL((k_p2p_sf_wait_hc_write<kW, kR, true, true>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        } else if (a.hc == 4u) {
            hipLaunchKernelGGL((k_p2p_sf_wait_hc_write<kW, kR, true, false>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        } else {
            hipLaunchKernelGGL((k_p2p_sf_wait_hc_write<kW, kR, false, false>), dim3(nb), dim3(kSfThreads), 0, hs, prm);
        }
    };
    if (use_bf16) {
        if (a.round_bf16) disp.template operator()<true, true>();
        else              disp.template operator()<true, false>();
    } else {
        if (a.round_bf16) disp.template operator()<false, true>();
        else              disp.template operator()<false, false>();
    }
    return hip_err(hipGetLastError(), "launch_p2p_single_flag_allreduce_hc_write");
}

} // namespace magneto::k_p2p
