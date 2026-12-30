#pragma once

// include/magneto/hip_ctx.hpp — Frozen Pure-C++20 Discrete-VRAM ROCm/HIP HAL
//
// ZERO HIP runtime / hipBLASLt header LEAKAGE:
//   Every host `.cpp` file compiles cleanly without ROCm headers. All HIP / hipBLASLt API calls
//   are encapsulated inside `core/hip/` (and device kernels inside `core/kernels/` + per-arch kernel dirs).
//
// DISCRETE-VRAM TYPE SAFETY:
//   - `DeviceView` / `DeviceBuffer` expose ONLY device VRAM pointers (`void* dev_ptr`) — NO `host_ptr`!
//   - `PinnedView` / `PinnedBuffer` expose ONLY page-locked host pointers (`void* host_ptr`) bounded
//     by `PinnedPool` (hard 512 MiB default cap).
//   - Host <-> Device transfers are always explicit through `HipStream::upload_*` / `download_*`;
//     device <-> device (PCIe Gen5 P2P) through `HipStream::copy_peer_async`.
//
// PER-DEVICE OWNERSHIP: every buffer, arena, stream, graph cache and BLASLt context is bound to one
// explicit `HipDevice(device_id)`; there are no process-global GPU singletons (DP=2 / EP=2 rely on this).

#include "magneto/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

namespace magneto {

inline constexpr uint64_t kDeviceArenaAlign           = 256;                // 256 B VRAM cacheline / DMA alignment
inline constexpr uint64_t kDefaultPinnedCapBytes      = 512ULL << 20;       // 512 MiB hard pinned-RAM cap
inline constexpr uint64_t kDefaultBlasLtWorkspaceSize = 64ULL << 20;        // 64 MiB hipBLASLt workspace
inline constexpr uint32_t kStepParamsRingDepth        = 64;                 // 64 x 4 KiB staging ring
inline constexpr uint32_t kTokenFeedbackRingDepth     = 64;                 // 64 x 64 B pinned feedback ring

// ============================================================================
// 1. Device VRAM Views & RAII Buffers (ZERO host_ptr!)
// ============================================================================
struct DeviceView {
    void*    dev_ptr = nullptr; // Exclusively device VRAM address (NEVER dereference on CPU!)
    uint64_t size    = 0;

    bool valid() const noexcept { return dev_ptr != nullptr && size > 0; }

    uint64_t gpu_addr() const noexcept {
        return reinterpret_cast<uintptr_t>(dev_ptr);
    }

    DeviceView slice(uint64_t rel_offset, uint64_t len) const noexcept {
        if (!dev_ptr || rel_offset > size) return DeviceView{};
        uint64_t clamped = (len > size - rel_offset) ? (size - rel_offset) : len;
        return DeviceView{
            static_cast<uint8_t*>(dev_ptr) + rel_offset,
            clamped,
        };
    }

    template <typename T>
    T* as() const noexcept {
        return static_cast<T*>(dev_ptr);
    }
};

// Move-only RAII wrapper owning a `hipMalloc` VRAM allocation. Implemented in `core/hip/`.
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    bool     valid() const noexcept { return dev_ptr_ != nullptr && size_ > 0; }
    void*    dev_ptr() const noexcept { return dev_ptr_; }
    uint64_t size() const noexcept { return size_; }
    int32_t  device_id() const noexcept { return device_id_; }

    DeviceView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept {
        if (!dev_ptr_ || off > size_) return DeviceView{};
        uint64_t actual = (len == UINT64_MAX || len > size_ - off) ? (size_ - off) : len;
        return DeviceView{
            static_cast<uint8_t*>(dev_ptr_) + off,
            actual,
        };
    }

    void reset() noexcept;

    // Internal factory used by `core/hip/` only.
    static DeviceBuffer adopt(void* dev_ptr, uint64_t bytes, int32_t device_id) noexcept;

private:
    void*    dev_ptr_   = nullptr;
    uint64_t size_      = 0;
    int32_t  device_id_ = -1;
};

// ============================================================================
// 2. Page-Locked Host Pinned Views, RAII Buffers & Bounded PinnedPool (<=512 MiB)
// ============================================================================
struct PinnedView {
    void*    host_ptr = nullptr; // Page-locked host RAM pointer (`hipHostMalloc`)
    uint64_t size     = 0;

    bool valid() const noexcept { return host_ptr != nullptr && size > 0; }

    PinnedView slice(uint64_t rel_offset, uint64_t len) const noexcept {
        if (!host_ptr || rel_offset > size) return PinnedView{};
        uint64_t clamped = (len > size - rel_offset) ? (size - rel_offset) : len;
        return PinnedView{
            static_cast<uint8_t*>(host_ptr) + rel_offset,
            clamped,
        };
    }

    template <typename T>
    T* as() const noexcept {
        return static_cast<T*>(host_ptr);
    }
};

class PinnedPool;

// Move-only RAII wrapper owning a `hipHostMalloc` buffer accounted against `PinnedPool`.
class PinnedBuffer {
public:
    PinnedBuffer() noexcept = default;
    ~PinnedBuffer();

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;

    bool     valid() const noexcept { return host_ptr_ != nullptr && size_ > 0; }
    void*    host_ptr() const noexcept { return host_ptr_; }
    uint64_t size() const noexcept { return size_; }

    PinnedView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept {
        if (!host_ptr_ || off > size_) return PinnedView{};
        uint64_t actual = (len == UINT64_MAX || len > size_ - off) ? (size_ - off) : len;
        return PinnedView{
            static_cast<uint8_t*>(host_ptr_) + off,
            actual,
        };
    }

    void reset() noexcept;

    // Internal factory used by `core/hip/` only.
    static PinnedBuffer adopt(void* host_ptr, uint64_t bytes, PinnedPool* pool) noexcept;

private:
    void*       host_ptr_ = nullptr;
    uint64_t    size_     = 0;
    PinnedPool* pool_     = nullptr;
};

// Enforces the strict startup cap (default 512 MiB) on all `hipHostMalloc` pinned staging buffers.
class PinnedPool {
public:
    virtual ~PinnedPool() = default;

    static Status create(uint64_t cap_bytes, std::unique_ptr<PinnedPool>* out);

    // Allocates `bytes` of page-locked host memory; returns ErrorCode::OutOfMemory if cap exceeded.
    virtual Status   alloc(uint64_t bytes, PinnedBuffer* out) = 0;
    virtual uint64_t used_bytes() const noexcept = 0;
    virtual uint64_t peak_bytes() const noexcept = 0;
    virtual uint64_t capacity_bytes() const noexcept = 0;

    // Internal accounting hook invoked by `PinnedBuffer::reset()`.
    virtual void release_accounting(uint64_t bytes) noexcept = 0;
};

// Move-only RAII wrapper around `hipHostRegister(..., hipHostRegisterMapped | hipHostRegisterPortable)`
// + `hipHostUnregister` on destruction. Maps caller-owned host RAM into GPU address space for direct
// zero-copy PCIe reads without consuming discrete VRAM or `PinnedPool` quota. The caller MUST keep the
// underlying host allocation alive until this registration is reset or destroyed.
class HostMappedRegistration {
public:
    HostMappedRegistration() noexcept = default;
    ~HostMappedRegistration();

    HostMappedRegistration(const HostMappedRegistration&) = delete;
    HostMappedRegistration& operator=(const HostMappedRegistration&) = delete;

    HostMappedRegistration(HostMappedRegistration&& other) noexcept;
    HostMappedRegistration& operator=(HostMappedRegistration&& other) noexcept;

    // Registers `[host_ptr, host_ptr + bytes)` as GPU-mapped host memory.
    // Returns Unsupported on HIP-off builds, or BackendError/OutOfMemory if registration fails.
    static Status register_host(const void* host_ptr, uint64_t bytes, HostMappedRegistration* out);

    // Resolves the GPU-accessible DeviceView for `device_id` (`hipHostGetDevicePointer`).
    Status device_view_for(int32_t device_id, DeviceView* out) const;

    bool     valid() const noexcept { return host_ptr_ != nullptr && size_ > 0; }
    uint64_t size() const noexcept { return size_; }
    void     reset() noexcept;

private:
    void*    host_ptr_ = nullptr;
    uint64_t size_     = 0;
};

// ============================================================================
// 3. Static Pre-Allocated DeviceArena (Bump Allocator, 256 B Aligned)
// ============================================================================
class HipDevice;

class DeviceArena {
public:
    virtual ~DeviceArena() = default;

    static Status create(HipDevice& device, uint64_t capacity_bytes, std::unique_ptr<DeviceArena>* out);

    virtual Status     alloc(uint64_t bytes, uint64_t alignment, DeviceView* out) = 0;
    virtual uint64_t   mark() const noexcept = 0;
    virtual void       rewind(uint64_t saved_mark) noexcept = 0;
    virtual void       reset() noexcept = 0;
    virtual uint64_t   used_bytes() const noexcept = 0;
    virtual uint64_t   peak_bytes() const noexcept = 0;
    virtual uint64_t   capacity_bytes() const noexcept = 0;
    virtual DeviceView base_view() const noexcept = 0;
};

// ============================================================================
// 4. HIP Events, Streams, Graph Capture/Replay & Graph Cache
// ============================================================================
class HipEvent {
public:
    virtual ~HipEvent() = default;

    // Creates the event on the CALLING THREAD'S CURRENT HIP device (legacy semantics, unchanged).
    // Multi-GPU code should prefer `HipStream::create_event()` / `create_on_device()`, which bind the
    // event to an explicit device so an event recorded on a GPU 1 stream is never a GPU 0 event.
    static Status create(bool enable_timing, std::unique_ptr<HipEvent>* out);

    // Creates the event on `device_id` (temporarily switching the current device, then restoring it).
    // `device_id < 0` falls back to `create()` (current device).
    static Status create_on_device(int32_t device_id, bool enable_timing, std::unique_ptr<HipEvent>* out);

    virtual Status  synchronize() const = 0;
    virtual bool    query_complete() const noexcept = 0;
    virtual void*   native_handle() const noexcept = 0; // hipEvent_t cast to void*
    virtual int32_t device_id() const noexcept { return -1; } // owning HIP device (-1 = unknown / fake)

    static Status elapsed_ms(const HipEvent& start, const HipEvent& end, float* out_ms);
};

class HipGraphExec {
public:
    virtual ~HipGraphExec() = default;

    virtual bool     valid() const noexcept = 0;
    virtual uint32_t node_count() const noexcept = 0;
    virtual void*    native_handle() const noexcept = 0; // hipGraphExec_t cast to void*
};

// Values 0..5 frozen; new modes are appended only.
enum class GraphMode : uint8_t {
    Decode        = 0,  // R=1 plain decode
    VerifyChain   = 1,  // R=2..16 linear speculative verify
    VerifyTree    = 2,  // R=2..16 speculative tree verify
    BatchedDecode = 3,  // B=2..16 continuous-batch decode
    DFlashDraft   = 4,  // inkling2 QAT DFlash2 block-diffusion draft
    Custom        = 5,
    MtpDraft      = 6,  // qwen4 native MTP head draft step
};

// `HipGraphKey::extra` bit allocation (layout of the key itself is frozen):
//   bits [31:24]  model arch      (`static_cast<uint8_t>(ModelArch)`, see `model.hpp`)
//   bits [23:16]  EP rank         (0 = GPU 0 graph `g0`, 1 = GPU 1 graph `g1` under EP=2; 0 otherwise)
//   bits [15:0]   slot / batch discriminator (arch-defined; 0 if unused)
// Under EP=2 each step launches a PAIR of single-device graphs (`g0`, `g1`) that differ only in EP rank;
// they never contain cross-device `hipEvent` nodes.
inline constexpr uint32_t kGraphKeyExtraArchShift   = 24;
inline constexpr uint32_t kGraphKeyExtraEpRankShift = 16;
inline constexpr uint32_t kGraphKeyExtraDiscMask    = 0xFFFFu;

constexpr uint32_t make_graph_key_extra(uint8_t arch, uint8_t ep_rank, uint16_t discriminator = 0) noexcept {
    return (static_cast<uint32_t>(arch) << kGraphKeyExtraArchShift) |
           (static_cast<uint32_t>(ep_rank) << kGraphKeyExtraEpRankShift) |
           static_cast<uint32_t>(discriminator);
}
constexpr uint8_t  graph_key_extra_arch(uint32_t extra) noexcept {
    return static_cast<uint8_t>(extra >> kGraphKeyExtraArchShift);
}
constexpr uint8_t  graph_key_extra_ep_rank(uint32_t extra) noexcept {
    return static_cast<uint8_t>((extra >> kGraphKeyExtraEpRankShift) & 0xFFu);
}
constexpr uint16_t graph_key_extra_discriminator(uint32_t extra) noexcept {
    return static_cast<uint16_t>(extra & kGraphKeyExtraDiscMask);
}

struct HipGraphKey {
    GraphMode mode           = GraphMode::Decode;
    uint16_t  num_rows       = 1;
    uint16_t  split_k_bucket = 0;
    uint8_t   head_mode      = 0;  // 0=full, 1=head_screen, 2=sampled
    uint8_t   temp_zero      = 1;  // 1 if T==0 greedy, 0 if T>0 sampled
    uint8_t   kv_dtype       = 0;  // KVDtype
    uint8_t   flags          = 0;  // bit0=open_verify, bit1=macro_fused, bit2=grammar_active
    uint32_t  extra          = 0;  // {arch, ep_rank, slot/batch discriminator}: see make_graph_key_extra()

    bool operator==(const HipGraphKey&) const noexcept = default;
};

struct HipGraphKeyHash {
    size_t operator()(const HipGraphKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.mode) << 56) |
                     (static_cast<uint64_t>(k.num_rows) << 40) |
                     (static_cast<uint64_t>(k.split_k_bucket) << 24) |
                     (static_cast<uint64_t>(k.head_mode) << 16) |
                     (static_cast<uint64_t>(k.temp_zero) << 8) |
                     static_cast<uint64_t>(k.kv_dtype);
        uint64_t h2 = (static_cast<uint64_t>(k.flags) << 32) | static_cast<uint64_t>(k.extra);
        h ^= h2 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

class HipGraphCache {
public:
    virtual ~HipGraphCache() = default;

    static std::unique_ptr<HipGraphCache> create();

    virtual const HipGraphExec* find(const HipGraphKey& key) noexcept = 0;
    virtual const HipGraphExec* insert(const HipGraphKey& key, std::unique_ptr<HipGraphExec> exec) = 0;
    virtual bool                erase(const HipGraphKey& key) = 0;
    virtual void                clear() = 0;
    virtual size_t              size() const noexcept = 0;
    virtual uint64_t            hits() const noexcept = 0;
    virtual uint64_t            misses() const noexcept = 0;
};

class HipStream {
public:
    virtual ~HipStream() = default;

    virtual void*   native_handle() const noexcept = 0; // hipStream_t cast to void*
    virtual int32_t device_id() const noexcept = 0;     // HIP device that owns this stream

    // Creates an event bound to THIS stream's device (safe to `record_event` on this stream regardless
    // of the calling thread's current device). Multi-GPU loaders (safetensors streaming to GPU 1, EP/TP
    // peers) must use this instead of `HipEvent::create()`. Test doubles may override it.
    virtual Status create_event(bool enable_timing, std::unique_ptr<HipEvent>* out) const {
        return HipEvent::create_on_device(device_id(), enable_timing, out);
    }

    // Explicit host <-> device and device <-> device transfers
    virtual Status upload_sync(const void* host_src, const DeviceView& dst, uint64_t bytes) = 0;
    virtual Status upload_async(const PinnedView& src, const DeviceView& dst, uint64_t bytes) = 0;
    virtual Status download_sync(const DeviceView& src, void* host_dst, uint64_t bytes) = 0;
    virtual Status download_async(const DeviceView& src, const PinnedView& dst, uint64_t bytes) = 0;
    virtual Status copy_d2d_async(const DeviceView& src, const DeviceView& dst, uint64_t bytes) = 0;
    virtual Status copy_peer_async(const DeviceView& /*src*/, int32_t /*src_device_id*/,
                                   const DeviceView& /*dst*/, int32_t /*dst_device_id*/,
                                   uint64_t /*bytes*/) {
        return Status::Err(ErrorCode::Unsupported, "HipStream::copy_peer_async: unsupported");
    }
    virtual Status memset_async(const DeviceView& dst, uint8_t value, uint64_t bytes) = 0;

    // Events & synchronization
    virtual Status record_event(const HipEvent& ev) = 0;
    virtual Status wait_event(const HipEvent& ev) = 0;
    virtual Status synchronize() = 0;
    // [P28] Low-latency wait for SHORT tails (small D2H readbacks): polls stream completion for up to `max_spin_us`
    // microseconds before falling back to the blocking `synchronize()`; 0 => `synchronize()` directly. Same error
    // contract as `synchronize()`. Test doubles / other backends inherit the plain-synchronize fallback.
    virtual Status synchronize_spin(uint32_t max_spin_us = 2000u) {
        (void)max_spin_us;
        return synchronize();
    }

    // HIP Graph stream capture & replay
    virtual Status begin_capture() = 0;
    virtual Status end_capture(std::unique_ptr<HipGraphExec>* out_exec) = 0;
    virtual bool   is_capturing() const noexcept = 0;
    virtual Status launch_graph(const HipGraphExec& exec) = 0;
};

// ============================================================================
// 5. Deterministic hipBLASLt Context (Pinned Algos + 64 MiB Workspace)
// ============================================================================
// Row-major matrix contract:
//   - A is [M, K] row-major (or [K, M] if trans_a == true)
//   - B is [K, N] row-major (or [N, K] if trans_b == true — standard weight layout [out, in])
//   - C is [M, N] row-major
//   - Compute type is ALWAYS `HIPBLAS_COMPUTE_32F`.
//   - Selected `hipblasLtMatmulAlgo_t` handles are pinned in a cache to prevent cross-process drift.
class HipBlasLtContext {
public:
    virtual ~HipBlasLtContext() = default;

    virtual Status gemm_bf16_to_bf16(HipStream& stream,
                                     const DeviceView& a,
                                     const DeviceView& b,
                                     const DeviceView& c_out,
                                     uint32_t m, uint32_t n, uint32_t k,
                                     bool trans_a, bool trans_b,
                                     float alpha = 1.0f, float beta = 0.0f) = 0;

    virtual Status gemm_bf16_to_f32(HipStream& stream,
                                    const DeviceView& a,
                                    const DeviceView& b,
                                    const DeviceView& c_out,
                                    uint32_t m, uint32_t n, uint32_t k,
                                    bool trans_a, bool trans_b,
                                    float alpha = 1.0f, float beta = 0.0f) = 0;

    // FP8 E4M3 x FP8 E4M3 -> BF16/F32 with device F32 scale pointers (scalar or per-row as supported).
    virtual Status gemm_fp8_to_bf16(HipStream& stream,
                                    const DeviceView& a,
                                    const DeviceView& b,
                                    const DeviceView& scale_a,
                                    const DeviceView& scale_b,
                                    const DeviceView& c_out,
                                    uint32_t m, uint32_t n, uint32_t k,
                                    bool trans_a, bool trans_b,
                                    float alpha = 1.0f, float beta = 0.0f,
                                    uint32_t ldc_elems = 0) = 0;

    virtual Status gemm_fp8_to_f32(HipStream& stream,
                                   const DeviceView& a,
                                   const DeviceView& b,
                                   const DeviceView& scale_a,
                                   const DeviceView& scale_b,
                                   const DeviceView& c_out,
                                   uint32_t m, uint32_t n, uint32_t k,
                                   bool trans_a, bool trans_b,
                                   float alpha = 1.0f, float beta = 0.0f,
                                   uint32_t ldc_elems = 0) = 0;

    // Strided-batched BF16 GEMM (useful for grouped MoE prefill tiles).
    virtual Status gemm_bf16_to_bf16_strided_batched(HipStream& stream,
                                                     const DeviceView& a, uint64_t stride_a_elems,
                                                     const DeviceView& b, uint64_t stride_b_elems,
                                                     const DeviceView& c_out, uint64_t stride_c_elems,
                                                     uint32_t m, uint32_t n, uint32_t k,
                                                     uint32_t batch_count,
                                                     bool trans_a, bool trans_b,
                                                     float alpha = 1.0f, float beta = 0.0f) = 0;

    // FP16 x FP16 -> FP16 / F32 (EXL3 prefill: reconstructed FP16 weights x FP16 activations).
    // `ldc_elems` = row stride of C in elements (0 => n, contiguous); lets a caller write an N-slice of a wider
    // row-major [M, N_total] output (e.g. lm_head N-chunks) without a 2D copy.
    virtual Status gemm_f16_to_f16(HipStream& stream,
                                   const DeviceView& a,
                                   const DeviceView& b,
                                   const DeviceView& c_out,
                                   uint32_t m, uint32_t n, uint32_t k,
                                   bool trans_a, bool trans_b,
                                   float alpha = 1.0f, float beta = 0.0f,
                                   uint32_t ldc_elems = 0) = 0;

    virtual Status gemm_f16_to_f32(HipStream& stream,
                                   const DeviceView& a,
                                   const DeviceView& b,
                                   const DeviceView& c_out,
                                   uint32_t m, uint32_t n, uint32_t k,
                                   bool trans_a, bool trans_b,
                                   float alpha = 1.0f, float beta = 0.0f,
                                   uint32_t ldc_elems = 0) = 0;

    virtual size_t cached_algo_count() const noexcept = 0;
};

// ============================================================================
// 6. Top-Level HipDevice Context (Per-Card Ownership, DP=2 / EP=2 Ready)
// ============================================================================
struct HipDeviceCapabilities {
    int32_t     device_id              = 0;
    std::string name;
    std::string gcn_arch_name;          // e.g. "gfx1201"
    uint64_t    total_global_mem_bytes = 0;
    uint32_t    multi_processor_count  = 0; // 64 CUs on R9700
    uint32_t    warp_size              = 32; // wave32 on gfx1201
    uint32_t    shared_mem_per_block   = 65536; // 64 KB LDS
    uint32_t    max_threads_per_block  = 1024;
    int32_t     hip_runtime_version    = 0;
    int32_t     hip_driver_version     = 0;
    bool        is_gfx1201             = false;
};

struct HipMemInfo {
    uint64_t free_bytes                = 0;
    uint64_t total_bytes               = 0;
    uint64_t allocated_by_engine_bytes = 0;
    uint64_t pinned_used_bytes         = 0;
    uint64_t pinned_cap_bytes          = 0;
};

// Single-process multi-GPU contract (DP=2 / EP=2 / TP=2 on `tatooine`):
//   `magneto` drives BOTH R9700s from ONE process. There are deliberately NO IPC mem-handle helpers:
//   after `a.enable_peer_access(b.id)` (and the reverse for bidirectional traffic), a device pointer
//   owned by GPU b (e.g. a `DeviceBuffer` from `b.alloc_finegrained()`) is directly dereferenceable by
//   kernels running on GPU a through the unified virtual address space — just pass `DeviceBuffer::view()`
//   of the peer's buffer as a kernel argument. Recommended order: (1) `enable_peer_access` in both
//   directions, (2) allocate peer-visible buffers, (3) exchange `DeviceView`s (e.g. `P2PAllReduceState`).
//   Cross-device synchronization inside HipGraphs uses `__HIP_MEMORY_SCOPE_SYSTEM` posted-write flags in
//   fine-grained memory, never cross-device `hipEvent` nodes.
class HipDevice {
public:
    virtual ~HipDevice() = default;

    static Status create(int32_t device_id = 0,
                         uint64_t pinned_cap_bytes = kDefaultPinnedCapBytes,
                         std::unique_ptr<HipDevice>* out = nullptr);

    virtual const HipDeviceCapabilities& caps() const noexcept = 0;
    virtual Status                       mem_info(HipMemInfo* out) const = 0;
    virtual Status                       set_current() const = 0;
    virtual Status                       enable_peer_access(int32_t /*peer_device_id*/) {
        return Status::Err(ErrorCode::Unsupported, "HipDevice::enable_peer_access: unsupported");
    }
    // Reports whether this device can map `peer_device_id` memory (`hipDeviceCanAccessPeer`).
    // `peer_device_id == caps().device_id` reports true.
    virtual Status                       can_access_peer(int32_t /*peer_device_id*/, bool* out) const {
        if (out != nullptr) *out = false;
        return Status::Err(ErrorCode::Unsupported, "HipDevice::can_access_peer: unsupported");
    }

    virtual Status alloc_device(uint64_t bytes, DeviceBuffer* out) = 0;
    virtual Status alloc_pinned(uint64_t bytes, PinnedBuffer* out) = 0;

    // Fine-grained (coherent, uncached-across-PCIe) device VRAM via
    // `hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` on this device. Same ownership, >= 256 B
    // alignment and per-device VRAM accounting as `alloc_device` (freed by `DeviceBuffer::reset`).
    // Required for PCIe P2P posted-write payload slots and `__HIP_MEMORY_SCOPE_SYSTEM` flag words that a
    // peer GPU writes and this GPU spin-reads (see `core/kernels/p2p_allreduce.hpp`).
    virtual Status alloc_finegrained(uint64_t /*bytes*/, DeviceBuffer* out) {
        if (out != nullptr) out->reset();
        return Status::Err(ErrorCode::Unsupported, "HipDevice::alloc_finegrained: unsupported");
    }

    virtual PinnedPool&       pinned_pool() noexcept = 0;
    virtual HipStream&        compute_stream() noexcept = 0;
    virtual HipStream&        transfer_stream() noexcept = 0;
    virtual HipBlasLtContext& blaslt() noexcept = 0;
    virtual Status            synchronize_device() = 0;
};

// ============================================================================
// 7. Graph-Invariant Fixed-Address StepParams & TokenFeedbackSlot PODs
// ============================================================================
enum StepParamFlags : uint32_t {
    kStepFlagNone          = 0,
    kStepFlagOpenVerify    = 1u << 0,
    kStepFlagIsVerify      = 1u << 1,
    kStepFlagGrammarActive = 1u << 2,
    kStepFlagHeadScreen    = 1u << 3,
    kStepFlagTreeMode      = 1u << 4,
    kStepFlagExactRows     = 1u << 5,
};

// Fixed device address updated via one async H2D memcpy before `hipGraphLaunch` — zero graph re-capture!
struct alignas(64) StepParams {
    uint32_t pos0;              // Base committed token position of lane 0
    uint32_t seq_len;           // Total active sequence length
    uint32_t num_rows;          // R in [1..64] (decode=1, verify=2..16, batched<=64)
    uint32_t draft_k;           // Number of proposed draft tokens (0..16)
    uint64_t rng_seed;          // Philox4x32-10 PRNG seed for T > 0 sampling
    float    temperature;       // 0.0f = exact greedy argmax
    float    top_p;
    int32_t  top_k;
    float    min_p;
    uint32_t ignore_eos;        // 0 or 1 (explicit width for host/device ABI stability)
    uint32_t flags;             // StepParamFlags bitmask
    uint32_t seq_id;
    uint32_t step_index;
    uint32_t split_k_parts;
    uint32_t reserved0;
    uint32_t ancestor_mask[16]; // Tree/chain visibility mask per lane (0 = causal chain)
    uint32_t pos_lane[16];      // Per-lane absolute token position
    int32_t  token_ids[64];     // Input token IDs for current step / batch
    int32_t  draft_ids[16];     // Proposed draft token IDs for verify step
    float    draft_probs[16];   // Proposed draft probabilities for T > 0 rejection
};
static_assert(sizeof(StepParams) == 576, "StepParams POD frozen at 576 B (9 x 64 B cache lines)");
static_assert(std::is_trivially_copyable_v<StepParams>, "StepParams must be trivially copyable for H2D memcpy");

// 64 B cache-line aligned POD written by sampler/verify kernel and downloaded to pinned host ring.
struct alignas(64) TokenFeedbackSlot {
    int32_t  token_ids[kMaxSpecEmitTokens]; // Up to 8 accepted+bonus tokens per verify step
    uint32_t num_emitted;                    // 1..8
    uint32_t seq_id;
    uint32_t step_index;
    uint32_t flags;                          // bit 0 = EOS hit, bit 1 = ready
    uint64_t gpu_timestamp_ns;
};
static_assert(kMaxSpecEmitTokens == 8, "TokenFeedbackSlot layout assumes 8 emitted tokens");
static_assert(sizeof(TokenFeedbackSlot) == 64, "TokenFeedbackSlot fits in one 64 B cache line");
static_assert(std::is_trivially_copyable_v<TokenFeedbackSlot>, "TokenFeedbackSlot must be trivially copyable");

} // namespace magneto
