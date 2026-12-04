// core/kernels/p2p_allreduce.hip — Graph-safe 2-rank one-shot PCIe P2P-BAR AllReduce (BF16 / FP32).
//
// Protocol, memory model and hard rules: see `p2p_allreduce.hpp`.
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) via `cmake/HipR9700.cmake`.
// Register-only per-thread state (fully unrolled constant indexing) -> PRIV=0, VSP=0, SSP=0.

#include "p2p_allreduce.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <utility>

namespace magneto::k_p2p {

namespace {

// ============================================================================
// Device helpers
// ============================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t h) {
    return __uint_as_float((h & 0xFFFFu) << 16);
}

// Round-to-nearest-even FP32 -> BF16 bits; NaN stays a quiet NaN (sign preserved).
__device__ __forceinline__ uint32_t f32_to_bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ((u >> 16) | 0x0040u) & 0xFFFFu;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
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
#else
    __threadfence_system();
    __syncthreads();
#endif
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
    uint32_t       rank;
};

// Grid: (state.num_blocks) fixed, Block: (kP2PBlockThreads).
template <bool kInBf16, bool kOutBf16, bool kRes>
__global__ __launch_bounds__(kP2PBlockThreads) void k_p2p_allreduce_2rank(P2PKernelParams p) {
    constexpr uint32_t kInBytes = kInBf16 ? 2u : 4u;
    constexpr uint32_t kVec     = static_cast<uint32_t>(kP2PVecBytes) / kInBytes;  // 8 (BF16) | 4 (F32)

    const uint32_t b        = blockIdx.x;
    const uint64_t epoch    = p.seq[b] + 1u;                 // uniform across the block
    const uint64_t parity   = epoch & 1u;
    const uint64_t n_vec    = p.n_elems / kVec;
    const uint64_t tail_beg = n_vec * kVec;
    const uint32_t n_tail   = static_cast<uint32_t>(p.n_elems - tail_beg);  // < kVec, owned by block 0
    const uint64_t stride   = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t gtid     = static_cast<uint64_t>(b) * blockDim.x + threadIdx.x;

    // ---- 1. push local partial -> peer.recv[parity] (16 B coalesced posted writes) ----------------
    {
        const uint4* src = reinterpret_cast<const uint4*>(p.in);
        uint4*       dst = reinterpret_cast<uint4*>(p.peer_recv + parity * p.slot_bytes);
        for (uint64_t v = gtid; v < n_vec; v += stride) {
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
        uint64_t* flag  = p.local_flags + (parity * kP2PMaxBlocks + b) * kP2PFlagStrideU64;
        uint64_t  spins = 0;
        while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
            __builtin_amdgcn_s_sleep(1);
            if (p.spin_limit != 0u && ++spins >= p.spin_limit) {
                if ((threadIdx.x & 31u) == 0u) {
                    __hip_atomic_fetch_or(p.err, kP2PErrSpinTimeout, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                return;  // protocol broken: skip the output (no further barriers below)
            }
        }
    }

    // ---- 5. fixed-order FP32 reduction: out = (x_rank0 + x_rank1) [+ residual] ---------------------
    const bool     r0   = (p.rank == 0u);
    const uint8_t* recv = p.local_recv + parity * p.slot_bytes;
    for (uint64_t v = gtid; v < n_vec; v += stride) {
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

template <bool kInBf16, bool kOutBf16, bool kRes>
void launch_variant(hipStream_t stream, uint32_t num_blocks, const P2PKernelParams& prm) {
    hipLaunchKernelGGL((k_p2p_allreduce_2rank<kInBf16, kOutBf16, kRes>),
                       dim3(num_blocks), dim3(kP2PBlockThreads), 0, stream, prm);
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
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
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

bool aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (kP2PVecBytes - 1u)) == 0u;
}

bool overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) noexcept {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return an != 0u && bn != 0u && a0 < b0 + bn && b0 < a0 + an;
}

Status zero_sync_state(HipStream& stream, P2PAllReduceState& s) {
    if (Status st = stream.memset_async(s.flags.view(), 0u, s.flags.size()); !st.ok()) return st;
    if (Status st = stream.memset_async(s.ctrl.view(), 0u, s.ctrl.size()); !st.ok()) return st;
    return Status::Ok();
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
    if (Status st = dev.alloc_finegrained(2u * slot, &s.recv); !st.ok()) return st;
    if (Status st = dev.alloc_finegrained(kP2PFlagsBytes, &s.flags); !st.ok()) return st;
    if (Status st = dev.alloc_device(kP2PCtrlBytes, &s.ctrl); !st.ok()) return st;

    HipStream& stream = dev.compute_stream();
    if (Status st = stream.memset_async(s.recv.view(), 0u, s.recv.size()); !st.ok()) return st;
    if (Status st = zero_sync_state(stream, s); !st.ok()) return st;
    if (Status st = stream.synchronize(); !st.ok()) return st;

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
    return Status::Ok();
}

Status p2p_allreduce_connect_loopback(P2PAllReduceState& s) {
    if (!s.created()) return bad("connect_loopback: state must be created first");
    s.peer_recv      = s.recv.view();
    s.peer_flags     = s.flags.view();
    s.peer_device_id = s.device_id;
    return Status::Ok();
}

Status p2p_allreduce_reset(HipStream& stream_a, P2PAllReduceState& a, HipStream& stream_b, P2PAllReduceState& b) {
    if (!a.created() || !b.created()) return bad("reset: both states must be created");
    if (stream_a.device_id() >= 0 && stream_a.device_id() != a.device_id) return bad("reset: stream_a is on the wrong device");
    if (stream_b.device_id() >= 0 && stream_b.device_id() != b.device_id) return bad("reset: stream_b is on the wrong device");
    if (Status st = stream_a.synchronize(); !st.ok()) return st;
    if (Status st = stream_b.synchronize(); !st.ok()) return st;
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
    prm.rank        = static_cast<uint32_t>(s.rank);

    ScopedDevice dev_guard(s.device_id);
    launch_dispatch(static_cast<hipStream_t>(stream.native_handle()), s.num_blocks, prm, a.in_dtype,
                    a.out_dtype, has_res);
    return hip_err(hipGetLastError(), "launch_p2p_allreduce(hipLaunchKernelGGL)");
}

} // namespace magneto::k_p2p
