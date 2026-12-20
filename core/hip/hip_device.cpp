// core/hip/hip_device.cpp — Top-level HipDevice per-card owner (caps, mem_info, streams, PinnedPool, hipBLASLt).

#include "hip_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace magneto {

#ifdef MAGNETO_ENABLE_HIP

namespace {

std::string bounded_cstr(const char* s, size_t max_len) {
    if (s == nullptr) return {};
    size_t len = 0;
    while (len < max_len && s[len] != '\0') {
        ++len;
    }
    return std::string(s, len);
}

bool arch_is_gfx1201(const std::string& arch) noexcept {
    // ROCm reports either "gfx1201" or "gfx1201:sramecc-:xnack-".
    constexpr const char kTarget[] = "gfx1201";
    constexpr size_t kLen = sizeof(kTarget) - 1;
    if (arch.size() < kLen) return false;
    if (arch.compare(0, kLen, kTarget) != 0) return false;
    return (arch.size() == kLen || arch[kLen] == ':');
}

class HipDeviceImpl final : public HipDevice {
public:
    HipDeviceImpl() = default;

    // Explicit member destruction order (reverse of declaration):
    //   1. blaslt_ (frees workspace DeviceBuffer & destroys hipblasLtHandle_t first)
    //   2. transfer_stream_, compute_stream_ (destroys hipStream_t)
    //   3. pinned_pool_ (destroyed last)
    ~HipDeviceImpl() override = default;

    Status init(int32_t device_id, uint64_t pinned_cap_bytes) {
        int device_count = 0;
        hipError_t err = hipGetDeviceCount(&device_count);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipGetDeviceCount");
        }
        if (device_id < 0 || device_id >= device_count) {
            return Status::Err(
                ErrorCode::InvalidArgument,
                "HipDevice::create: device_id " + std::to_string(device_id) +
                    " out of range [0, " + std::to_string(device_count) + ")");
        }

        err = hipSetDevice(device_id);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipSetDevice");
        }

        hipDeviceProp_t prop{};
        err = hipGetDeviceProperties(&prop, device_id);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipGetDeviceProperties");
        }

        int rt_ver = 0;
        int drv_ver = 0;
        (void)hipRuntimeGetVersion(&rt_ver);
        (void)hipDriverGetVersion(&drv_ver);

        caps_.device_id = device_id;
        caps_.name = bounded_cstr(prop.name, sizeof(prop.name));
        caps_.gcn_arch_name = bounded_cstr(prop.gcnArchName, sizeof(prop.gcnArchName));
        caps_.total_global_mem_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        caps_.multi_processor_count = static_cast<uint32_t>(prop.multiProcessorCount);
        caps_.warp_size = static_cast<uint32_t>(prop.warpSize);
        caps_.shared_mem_per_block = static_cast<uint32_t>(prop.sharedMemPerBlock);
        caps_.max_threads_per_block = static_cast<uint32_t>(prop.maxThreadsPerBlock);
        caps_.hip_runtime_version = rt_ver;
        caps_.hip_driver_version = drv_ver;
        caps_.is_gfx1201 = arch_is_gfx1201(caps_.gcn_arch_name);

        Status st = PinnedPool::create(pinned_cap_bytes, &pinned_pool_);
        if (!st.ok()) return st;

        st = hip_detail::create_hip_stream(device_id, &compute_stream_);
        if (!st.ok()) return st;

        st = hip_detail::create_hip_stream(device_id, &transfer_stream_);
        if (!st.ok()) return st;

        st = hip_detail::create_hip_blaslt_context(*this, kDefaultBlasLtWorkspaceSize, &blaslt_);
        if (!st.ok()) return st;

        return Status::Ok();
    }

    const HipDeviceCapabilities& caps() const noexcept override {
        return caps_;
    }

    Status mem_info(HipMemInfo* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipDevice::mem_info: out is null");
        }
        hip_detail::ScopedHipDevice dev_guard(caps_.device_id);
        size_t free_b = 0;
        size_t total_b = 0;
        hipError_t err = hipMemGetInfo(&free_b, &total_b);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipMemGetInfo");
        }
        out->free_bytes = static_cast<uint64_t>(free_b);
        out->total_bytes = static_cast<uint64_t>(total_b);
        out->allocated_by_engine_bytes = hip_detail::get_device_accounting(caps_.device_id);
        out->pinned_used_bytes = pinned_pool_->used_bytes();
        out->pinned_cap_bytes = pinned_pool_->capacity_bytes();
        return Status::Ok();
    }

    Status set_current() const override {
        return hip_detail::hip_status(hipSetDevice(caps_.device_id), "hipSetDevice");
    }

    Status enable_peer_access(int32_t peer_device_id) override {
        if (peer_device_id == caps_.device_id) return Status::Ok();
        hip_detail::ScopedHipDevice dev_guard(caps_.device_id);
        int can = 0;
        hipError_t err = hipDeviceCanAccessPeer(&can, caps_.device_id, peer_device_id);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipDeviceCanAccessPeer");
        }
        if (can == 0) {
            return Status::Err(ErrorCode::Unsupported,
                               "HipDevice::enable_peer_access: P2P not supported between dev " +
                                   std::to_string(caps_.device_id) + " and dev " +
                                   std::to_string(peer_device_id));
        }
        err = hipDeviceEnablePeerAccess(peer_device_id, 0);
        if (err == hipErrorPeerAccessAlreadyEnabled) {
            (void)hipGetLastError();
            return Status::Ok();
        }
        return hip_detail::hip_status(err, "hipDeviceEnablePeerAccess");
    }

    Status can_access_peer(int32_t peer_device_id, bool* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipDevice::can_access_peer: out is null");
        }
        *out = false;
        if (peer_device_id == caps_.device_id) {
            *out = true;
            return Status::Ok();
        }
        int can = 0;
        const hipError_t err = hipDeviceCanAccessPeer(&can, caps_.device_id, peer_device_id);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipDeviceCanAccessPeer");
        }
        *out = (can != 0);
        return Status::Ok();
    }

    Status alloc_finegrained(uint64_t bytes, DeviceBuffer* out) override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipDevice::alloc_finegrained: out is null");
        }
        if (bytes == 0) {
            out->reset();
            return Status::Ok();
        }
        hip_detail::ScopedHipDevice dev_guard(caps_.device_id);
        void* ptr = nullptr;
        hipError_t err = hipExtMallocWithFlags(&ptr, static_cast<size_t>(bytes), hipDeviceMallocFinegrained);
        if (err != hipSuccess || ptr == nullptr) {
            if (err != hipSuccess) {
                return hip_detail::hip_status(err, "hipExtMallocWithFlags(hipDeviceMallocFinegrained)");
            }
            return Status::Err(ErrorCode::OutOfMemory, "hipExtMallocWithFlags returned null pointer");
        }
        if ((reinterpret_cast<uintptr_t>(ptr) & (kDeviceArenaAlign - 1u)) != 0u) {
            (void)hipFree(ptr);
            return Status::Err(ErrorCode::BackendError,
                               "HipDevice::alloc_finegrained: allocation is not 256 B aligned");
        }
        hip_detail::add_device_accounting(caps_.device_id, bytes);
        *out = DeviceBuffer::adopt(ptr, bytes, caps_.device_id);  // freed via hipFree in DeviceBuffer::reset
        return Status::Ok();
    }

    Status alloc_device(uint64_t bytes, DeviceBuffer* out) override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipDevice::alloc_device: out is null");
        }
        if (bytes == 0) {
            out->reset();
            return Status::Ok();
        }
        hip_detail::ScopedHipDevice dev_guard(caps_.device_id);
        void* ptr = nullptr;
        hipError_t err = hipMalloc(&ptr, static_cast<size_t>(bytes));
        if (err != hipSuccess || ptr == nullptr) {
            if (err != hipSuccess) {
                return hip_detail::hip_status(err, "hipMalloc");
            }
            return Status::Err(ErrorCode::OutOfMemory, "hipMalloc returned null pointer");
        }
        hip_detail::add_device_accounting(caps_.device_id, bytes);
        *out = DeviceBuffer::adopt(ptr, bytes, caps_.device_id);
        return Status::Ok();
    }

    Status alloc_pinned(uint64_t bytes, PinnedBuffer* out) override {
        return pinned_pool_->alloc(bytes, out);
    }

    PinnedPool& pinned_pool() noexcept override {
        return *pinned_pool_;
    }

    HipStream& compute_stream() noexcept override {
        return *compute_stream_;
    }

    HipStream& transfer_stream() noexcept override {
        return *transfer_stream_;
    }

    HipBlasLtContext& blaslt() noexcept override {
        return *blaslt_;
    }

    Status synchronize_device() override {
        hip_detail::ScopedHipDevice dev_guard(caps_.device_id);
        return hip_detail::hip_status(hipDeviceSynchronize(), "hipDeviceSynchronize");
    }

private:
    HipDeviceCapabilities             caps_{};
    std::unique_ptr<PinnedPool>       pinned_pool_;
    std::unique_ptr<HipStream>        compute_stream_;
    std::unique_ptr<HipStream>        transfer_stream_;
    std::unique_ptr<HipBlasLtContext> blaslt_;
};

} // namespace

Status HipDevice::create(int32_t device_id,
                         uint64_t pinned_cap_bytes,
                         std::unique_ptr<HipDevice>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipDevice::create: out is null");
    }
    auto dev = std::make_unique<HipDeviceImpl>();
    Status st = dev->init(device_id, pinned_cap_bytes);
    if (!st.ok()) {
        out->reset();
        return st;
    }
    *out = std::move(dev);
    return Status::Ok();
}

#else

Status HipDevice::create(int32_t /*device_id*/,
                         uint64_t /*pinned_cap_bytes*/,
                         std::unique_ptr<HipDevice>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipDevice::create: out is null");
    }
    out->reset();
    return hip_detail::unsupported_hip_status("HipDevice::create");
}

#endif // MAGNETO_ENABLE_HIP

} // namespace magneto
