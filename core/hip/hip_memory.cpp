// core/hip/hip_memory.cpp — DeviceBuffer, PinnedBuffer, PinnedPool, and DeviceArena.

#include "hip_internal.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace magneto {

namespace hip_detail {

namespace {
std::array<std::atomic<uint64_t>, kMaxTrackedHipDevices> g_device_allocated_bytes{};
} // namespace

void add_device_accounting(int32_t device_id, uint64_t bytes) noexcept {
    if (device_id < 0 || device_id >= kMaxTrackedHipDevices || bytes == 0) return;
    g_device_allocated_bytes[static_cast<size_t>(device_id)].fetch_add(
        bytes, std::memory_order_acq_rel);
}

void release_device_accounting(int32_t device_id, uint64_t bytes) noexcept {
    if (device_id < 0 || device_id >= kMaxTrackedHipDevices || bytes == 0) return;
    auto& counter = g_device_allocated_bytes[static_cast<size_t>(device_id)];
    uint64_t cur = counter.load(std::memory_order_relaxed);
    while (cur > 0) {
        uint64_t next = (cur >= bytes) ? (cur - bytes) : 0;
        if (counter.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

uint64_t get_device_accounting(int32_t device_id) noexcept {
    if (device_id < 0 || device_id >= kMaxTrackedHipDevices) return 0;
    return g_device_allocated_bytes[static_cast<size_t>(device_id)].load(std::memory_order_acquire);
}

} // namespace hip_detail

// ============================================================================
// DeviceBuffer (RAII hipMalloc / hipFree, move-only, ZERO host_ptr)
// ============================================================================
DeviceBuffer::~DeviceBuffer() {
    reset();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : dev_ptr_(std::exchange(other.dev_ptr_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      device_id_(std::exchange(other.device_id_, -1)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        dev_ptr_ = std::exchange(other.dev_ptr_, nullptr);
        size_ = std::exchange(other.size_, 0);
        device_id_ = std::exchange(other.device_id_, -1);
    }
    return *this;
}

void DeviceBuffer::reset() noexcept {
    if (dev_ptr_ != nullptr) {
#ifdef MAGNETO_ENABLE_HIP
        if (device_id_ >= 0) {
            hip_detail::ScopedHipDevice dev_guard(device_id_);
            (void)hipFree(dev_ptr_);
        }
#endif
        hip_detail::release_device_accounting(device_id_, size_);
        dev_ptr_ = nullptr;
        size_ = 0;
        device_id_ = -1;
    } else {
        size_ = 0;
        device_id_ = -1;
    }
}

DeviceBuffer DeviceBuffer::adopt(void* dev_ptr, uint64_t bytes, int32_t device_id) noexcept {
    DeviceBuffer buf;
    buf.dev_ptr_ = dev_ptr;
    buf.size_ = (dev_ptr != nullptr) ? bytes : 0;
    buf.device_id_ = (dev_ptr != nullptr) ? device_id : -1;
    return buf;
}

// ============================================================================
// PinnedBuffer (RAII hipHostMalloc / hipHostFree, accounted against PinnedPool)
// ============================================================================
PinnedBuffer::~PinnedBuffer() {
    reset();
}

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
    : host_ptr_(std::exchange(other.host_ptr_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      pool_(std::exchange(other.pool_, nullptr)) {}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        host_ptr_ = std::exchange(other.host_ptr_, nullptr);
        size_ = std::exchange(other.size_, 0);
        pool_ = std::exchange(other.pool_, nullptr);
    }
    return *this;
}

void PinnedBuffer::reset() noexcept {
    if (host_ptr_ != nullptr) {
#ifdef MAGNETO_ENABLE_HIP
        if (pool_ != nullptr) {
            (void)hipHostFree(host_ptr_);
        }
#endif
        if (pool_ != nullptr) {
            pool_->release_accounting(size_);
        }
        host_ptr_ = nullptr;
        size_ = 0;
        pool_ = nullptr;
    } else {
        size_ = 0;
        pool_ = nullptr;
    }
}

PinnedBuffer PinnedBuffer::adopt(void* host_ptr, uint64_t bytes, PinnedPool* pool) noexcept {
    PinnedBuffer buf;
    buf.host_ptr_ = host_ptr;
    buf.size_ = (host_ptr != nullptr) ? bytes : 0;
    buf.pool_ = (host_ptr != nullptr) ? pool : nullptr;
    return buf;
}

// ============================================================================
// PinnedPool (Hard cap on hipHostMalloc pinned RAM, default 512 MiB)
// ============================================================================
#ifdef MAGNETO_ENABLE_HIP

namespace {

class PinnedPoolImpl final : public PinnedPool {
public:
    explicit PinnedPoolImpl(uint64_t cap_bytes) noexcept : cap_bytes_(cap_bytes) {}

    Status alloc(uint64_t bytes, PinnedBuffer* out) override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "PinnedPool::alloc: out is null");
        }
        if (bytes == 0) {
            out->reset();
            return Status::Ok();
        }

        // Atomic overflow-safe reservation against hard cap_bytes_.
        uint64_t cur = used_bytes_.load(std::memory_order_relaxed);
        uint64_t next = 0;
        for (;;) {
            if (bytes > cap_bytes_ || cur > cap_bytes_ - bytes) {
                return Status::Err(
                    ErrorCode::OutOfMemory,
                    "PinnedPool::alloc: requested " + std::to_string(bytes) +
                        " B exceeds cap (" + std::to_string(cur) + " / " +
                        std::to_string(cap_bytes_) + " B used)");
            }
            next = cur + bytes;
            if (used_bytes_.compare_exchange_weak(
                    cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                break;
            }
        }

        void* ptr = nullptr;
        hipError_t err = hipHostMalloc(&ptr, static_cast<size_t>(bytes), hipHostMallocDefault);
        if (err != hipSuccess || ptr == nullptr) {
            release_accounting(bytes);
            if (err != hipSuccess) {
                return hip_detail::hip_status(err, "hipHostMalloc");
            }
            return Status::Err(ErrorCode::OutOfMemory, "hipHostMalloc returned null pointer");
        }

        // Update peak watermark atomically.
        uint64_t prev_peak = peak_bytes_.load(std::memory_order_relaxed);
        while (next > prev_peak &&
               !peak_bytes_.compare_exchange_weak(
                   prev_peak, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }

        *out = PinnedBuffer::adopt(ptr, bytes, this);
        return Status::Ok();
    }

    uint64_t used_bytes() const noexcept override {
        return used_bytes_.load(std::memory_order_acquire);
    }

    uint64_t peak_bytes() const noexcept override {
        return peak_bytes_.load(std::memory_order_acquire);
    }

    uint64_t capacity_bytes() const noexcept override {
        return cap_bytes_;
    }

    void release_accounting(uint64_t bytes) noexcept override {
        if (bytes == 0) return;
        uint64_t cur = used_bytes_.load(std::memory_order_relaxed);
        while (cur > 0) {
            uint64_t next = (cur >= bytes) ? (cur - bytes) : 0;
            if (used_bytes_.compare_exchange_weak(
                    cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                break;
            }
        }
    }

private:
    const uint64_t        cap_bytes_;
    std::atomic<uint64_t> used_bytes_{0};
    std::atomic<uint64_t> peak_bytes_{0};
};

} // namespace

Status PinnedPool::create(uint64_t cap_bytes, std::unique_ptr<PinnedPool>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "PinnedPool::create: out is null");
    }
    *out = std::make_unique<PinnedPoolImpl>(cap_bytes);
    return Status::Ok();
}

#else

Status PinnedPool::create(uint64_t /*cap_bytes*/, std::unique_ptr<PinnedPool>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "PinnedPool::create: out is null");
    }
    out->reset();
    return hip_detail::unsupported_hip_status("PinnedPool::create");
}

#endif // MAGNETO_ENABLE_HIP

// ============================================================================
// HostMappedRegistration (RAII hipHostRegister / hipHostUnregister for zero-copy reads)
// ============================================================================
HostMappedRegistration::~HostMappedRegistration() {
    reset();
}

HostMappedRegistration::HostMappedRegistration(HostMappedRegistration&& other) noexcept
    : host_ptr_(std::exchange(other.host_ptr_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

HostMappedRegistration& HostMappedRegistration::operator=(HostMappedRegistration&& other) noexcept {
    if (this != &other) {
        reset();
        host_ptr_ = std::exchange(other.host_ptr_, nullptr);
        size_     = std::exchange(other.size_, 0);
    }
    return *this;
}

void HostMappedRegistration::reset() noexcept {
    if (host_ptr_ != nullptr) {
#ifdef MAGNETO_ENABLE_HIP
        (void)hipHostUnregister(host_ptr_);
#endif
        host_ptr_ = nullptr;
        size_     = 0;
    } else {
        size_ = 0;
    }
}

Status HostMappedRegistration::register_host(const void* host_ptr, uint64_t bytes, HostMappedRegistration* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HostMappedRegistration::register_host: out is null");
    }
    out->reset();
    if (host_ptr == nullptr || bytes == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "HostMappedRegistration::register_host: null pointer or zero size");
    }
#ifdef MAGNETO_ENABLE_HIP
    void* p = const_cast<void*>(host_ptr);
    hipError_t err = hipHostRegister(p, static_cast<size_t>(bytes), hipHostRegisterMapped | hipHostRegisterPortable);
    if (err == hipErrorInvalidValue || err == hipErrorNotSupported) {
        (void)hipGetLastError();
        err = hipHostRegister(p, static_cast<size_t>(bytes), hipHostRegisterMapped);
    }
    if (err != hipSuccess) {
        return hip_detail::hip_status(err, "hipHostRegister");
    }
    out->host_ptr_ = p;
    out->size_     = bytes;
    return Status::Ok();
#else
    (void)host_ptr;
    (void)bytes;
    return hip_detail::unsupported_hip_status("HostMappedRegistration::register_host");
#endif
}

Status HostMappedRegistration::device_view_for(int32_t device_id, DeviceView* out) const {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HostMappedRegistration::device_view_for: out is null");
    }
    *out = DeviceView{};
    if (!valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "HostMappedRegistration::device_view_for: registration not active");
    }
#ifdef MAGNETO_ENABLE_HIP
    hip_detail::ScopedHipDevice dev_guard(device_id);
    void* dev_ptr = nullptr;
    hipError_t err = hipHostGetDevicePointer(&dev_ptr, host_ptr_, 0);
    if (err != hipSuccess || dev_ptr == nullptr) {
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipHostGetDevicePointer");
        }
        return Status::Err(ErrorCode::BackendError, "hipHostGetDevicePointer returned null pointer");
    }
    *out = DeviceView{dev_ptr, size_};
    return Status::Ok();
#else
    (void)device_id;
    return hip_detail::unsupported_hip_status("HostMappedRegistration::device_view_for");
#endif
}

// ============================================================================
// DeviceArena (Static pre-allocated VRAM bump allocator, 256 B default align)
// ============================================================================
#ifdef MAGNETO_ENABLE_HIP

namespace {

class DeviceArenaImpl final : public DeviceArena {
public:
    explicit DeviceArenaImpl(DeviceBuffer&& buf) noexcept : buf_(std::move(buf)) {}

    Status alloc(uint64_t bytes, uint64_t alignment, DeviceView* out) override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "DeviceArena::alloc: out is null");
        }
        if (alignment == 0) {
            alignment = kDeviceArenaAlign;
        }
        if ((alignment & (alignment - 1)) != 0) {
            return Status::Err(
                ErrorCode::InvalidArgument,
                "DeviceArena::alloc: alignment must be power of two, got " +
                    std::to_string(alignment));
        }

        const uint64_t cap = buf_.size();
        const uint64_t cur_addr = buf_.view().gpu_addr() + offset_;
        const uint64_t mask = alignment - 1;
        const uint64_t rem = cur_addr & mask;
        const uint64_t pad = (rem == 0) ? 0 : (alignment - rem);

        if (pad > cap - offset_ || bytes > (cap - offset_ - pad)) {
            return Status::Err(
                ErrorCode::OutOfMemory,
                "DeviceArena::alloc: requested " + std::to_string(bytes) +
                    " B (align " + std::to_string(alignment) + ") exceeds arena (" +
                    std::to_string(offset_) + " / " + std::to_string(cap) + " B used)");
        }

        const uint64_t aligned_off = offset_ + pad;
        const uint64_t new_off = aligned_off + bytes;
        offset_ = new_off;
        if (new_off > peak_) {
            peak_ = new_off;
        }

        *out = buf_.view(aligned_off, bytes);
        return Status::Ok();
    }

    uint64_t mark() const noexcept override {
        return offset_;
    }

    void rewind(uint64_t saved_mark) noexcept override {
        if (saved_mark <= offset_) {
            offset_ = saved_mark;
        }
    }

    void reset() noexcept override {
        offset_ = 0;
    }

    uint64_t used_bytes() const noexcept override {
        return offset_;
    }

    uint64_t peak_bytes() const noexcept override {
        return peak_;
    }

    uint64_t capacity_bytes() const noexcept override {
        return buf_.size();
    }

    DeviceView base_view() const noexcept override {
        return buf_.view();
    }

private:
    DeviceBuffer buf_;
    uint64_t     offset_ = 0;
    uint64_t     peak_   = 0;
};

} // namespace

Status DeviceArena::create(HipDevice& device,
                           uint64_t capacity_bytes,
                           std::unique_ptr<DeviceArena>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "DeviceArena::create: out is null");
    }
    if (capacity_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "DeviceArena::create: capacity_bytes must be > 0");
    }
    DeviceBuffer buf;
    Status st = device.alloc_device(capacity_bytes, &buf);
    if (!st.ok()) {
        out->reset();
        return st;
    }
    *out = std::make_unique<DeviceArenaImpl>(std::move(buf));
    return Status::Ok();
}

#else

Status DeviceArena::create(HipDevice& /*device*/,
                           uint64_t capacity_bytes,
                           std::unique_ptr<DeviceArena>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "DeviceArena::create: out is null");
    }
    if (capacity_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "DeviceArena::create: capacity_bytes must be > 0");
    }
    out->reset();
    return hip_detail::unsupported_hip_status("DeviceArena::create");
}

#endif // MAGNETO_ENABLE_HIP

} // namespace magneto
