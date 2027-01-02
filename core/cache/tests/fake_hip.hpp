#pragma once

// core/cache/tests/fake_hip.hpp — CPU fake HipDevice / HipStream / PinnedPool shared by the deterministic CPU tests, with
// injectable DMA failures. DeviceBuffer uses device_id = -1 and PinnedBuffer uses pool = nullptr, so reset() never invokes
// hipFree / hipHostFree even in MAGNETO_ENABLE_HIP=1 CPU-only containers.

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

namespace magneto::testing {

class FakePinnedPool final : public PinnedPool {
public:
    explicit FakePinnedPool(uint64_t cap_bytes) noexcept : cap_bytes_(cap_bytes) {}

    Status alloc(uint64_t bytes, PinnedBuffer* out) override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "null out");
        if (bytes == 0) {
            out->reset();
            return Status::Ok();
        }
        if (bytes > cap_bytes_ || used_bytes_ > cap_bytes_ - bytes) {
            return Status::Err(ErrorCode::OutOfMemory, "FakePinnedPool cap exceeded");
        }
        auto slab = std::make_unique<uint8_t[]>(static_cast<size_t>(bytes));
        std::memset(slab.get(), 0, static_cast<size_t>(bytes));
        uint8_t* ptr = slab.get();
        slabs_.push_back(std::move(slab));
        used_bytes_ += bytes;
        if (used_bytes_ > peak_bytes_) peak_bytes_ = used_bytes_;
        *out = PinnedBuffer::adopt(ptr, bytes, nullptr);
        return Status::Ok();
    }

    uint64_t used_bytes() const noexcept override { return used_bytes_; }
    uint64_t peak_bytes() const noexcept override { return peak_bytes_; }
    uint64_t capacity_bytes() const noexcept override { return cap_bytes_; }
    void     release_accounting(uint64_t) noexcept override {}

private:
    uint64_t                                 cap_bytes_  = 0;
    uint64_t                                 used_bytes_ = 0;
    uint64_t                                 peak_bytes_ = 0;
    std::vector<std::unique_ptr<uint8_t[]>>  slabs_;
};

class FakeHipStream final : public HipStream {
public:
    int fail_upload_after   = -1;
    int fail_download_after = -1;
    int fail_d2d_after      = -1;
    // Called for every upload_sync that succeeds (there is no device memory behind the fake addresses).
    std::function<void(const void* src, const DeviceView& dst, uint64_t bytes)> on_upload_sync;

    void*   native_handle() const noexcept override { return nullptr; }
    int32_t device_id() const noexcept override { return -1; }

    Status create_event(bool, std::unique_ptr<HipEvent>*) const override {
        return Status::Err(ErrorCode::Unsupported, "fake stream: no events");
    }
    Status upload_sync(const void* src, const DeviceView& dst, uint64_t bytes) override {
        Status st = step_fail(&fail_upload_after);
        if (st.ok() && on_upload_sync) on_upload_sync(src, dst, bytes);
        return st;
    }
    Status upload_async(const PinnedView&, const DeviceView&, uint64_t) override {
        return step_fail(&fail_upload_after);
    }
    Status download_sync(const DeviceView&, void* host_dst, uint64_t bytes) override {
        Status st = step_fail(&fail_download_after);
        if (st.ok() && host_dst != nullptr && bytes > 0) std::memset(host_dst, 0x5A, static_cast<size_t>(bytes));
        return st;
    }
    Status download_async(const DeviceView&, const PinnedView& dst, uint64_t bytes) override {
        Status st = step_fail(&fail_download_after);
        if (st.ok() && dst.host_ptr != nullptr && bytes > 0) {
            std::memset(dst.host_ptr, 0x5A, static_cast<size_t>(std::min(bytes, dst.size)));
        }
        return st;
    }
    Status copy_d2d_async(const DeviceView&, const DeviceView&, uint64_t) override { return step_fail(&fail_d2d_after); }
    Status memset_async(const DeviceView&, uint8_t, uint64_t) override { return Status::Ok(); }
    Status record_event(const HipEvent&) override { return Status::Err(ErrorCode::Unsupported, "no event"); }
    Status wait_event(const HipEvent&) override { return Status::Err(ErrorCode::Unsupported, "no event"); }
    Status synchronize() override { return Status::Ok(); }
    Status begin_capture() override { return Status::Err(ErrorCode::Unsupported, "no capture"); }
    Status end_capture(std::unique_ptr<HipGraphExec>*) override {
        return Status::Err(ErrorCode::Unsupported, "no capture");
    }
    bool   is_capturing() const noexcept override { return false; }
    Status launch_graph(const HipGraphExec&) override { return Status::Err(ErrorCode::Unsupported, "no graph"); }

    // `*counter` = operations that still succeed before one injected failure (-1 = never fail).
    static Status step_fail(int* counter) noexcept {
        if (*counter < 0) return Status::Ok();
        if (*counter == 0) {
            *counter = -1;
            return Status::Err(ErrorCode::BackendError, "injected FakeHipStream DMA error");
        }
        --(*counter);
        return Status::Ok();
    }
};

class FakeBlasLt final : public HipBlasLtContext {
public:
    Status gemm_bf16_to_bf16(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&, uint32_t, uint32_t,
                             uint32_t, bool, bool, float, float) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    Status gemm_bf16_to_f32(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&, uint32_t, uint32_t,
                            uint32_t, bool, bool, float, float) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    Status gemm_fp8_to_bf16(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&, const DeviceView&,
                            const DeviceView&, uint32_t, uint32_t, uint32_t, bool, bool, float, float,
                            uint32_t) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    Status gemm_fp8_to_f32(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&, const DeviceView&,
                           const DeviceView&, uint32_t, uint32_t, uint32_t, bool, bool, float, float,
                           uint32_t) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    Status gemm_bf16_to_bf16_strided_batched(HipStream&, const DeviceView&, uint64_t, const DeviceView&, uint64_t,
                                             const DeviceView&, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, bool,
                                             bool, float, float) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    Status gemm_f16_to_f16(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&, uint32_t, uint32_t,
                           uint32_t, bool, bool, float, float, uint32_t) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    Status gemm_f16_to_f32(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&, uint32_t, uint32_t,
                           uint32_t, bool, bool, float, float, uint32_t) override {
        return Status::Err(ErrorCode::Unsupported, "fake");
    }
    size_t cached_algo_count() const noexcept override { return 0; }
};

class FakeHipDevice final : public HipDevice {
public:
    explicit FakeHipDevice(uint64_t pinned_cap = 8ULL << 20) : pool_(pinned_cap) {
        caps_.device_id = -1;
        caps_.name      = "FakeCpuDevice";
    }

    const HipDeviceCapabilities& caps() const noexcept override { return caps_; }
    Status                       mem_info(HipMemInfo* out) const override {
        if (out != nullptr) {
            *out              = HipMemInfo{};
            out->free_bytes   = 4ULL << 30;
            out->total_bytes  = 4ULL << 30;
            out->pinned_cap_bytes  = pool_.capacity_bytes();
            out->pinned_used_bytes = pool_.used_bytes();
        }
        return Status::Ok();
    }
    mutable int fail_set_current_after = -1;
    Status      set_current() const override {
        return FakeHipStream::step_fail(&fail_set_current_after);
    }

    Status alloc_device(uint64_t bytes, DeviceBuffer* out) override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "null out");
        if (bytes == 0) {
            out->reset();
            return Status::Ok();
        }
        void* p = reinterpret_cast<void*>(next_addr_);
        next_addr_ += (std::max<uint64_t>(bytes, 256ULL) + 255ULL) & ~255ULL;
        *out = DeviceBuffer::adopt(p, bytes, -1);
        return Status::Ok();
    }

    Status alloc_pinned(uint64_t bytes, PinnedBuffer* out) override { return pool_.alloc(bytes, out); }

    PinnedPool&       pinned_pool() noexcept override { return pool_; }
    HipStream&        compute_stream() noexcept override { return compute_; }
    HipStream&        transfer_stream() noexcept override { return transfer_; }
    HipBlasLtContext& blaslt() noexcept override { return blaslt_; }
    Status            synchronize_device() override { return Status::Ok(); }

    FakeHipStream& fake_compute_stream() noexcept { return compute_; }

private:
    HipDeviceCapabilities caps_{};
    uintptr_t             next_addr_ = 0x10000000ULL;
    FakePinnedPool        pool_;
    FakeHipStream         compute_;
    FakeHipStream         transfer_;
    FakeBlasLt            blaslt_;
};

} // namespace magneto::testing
