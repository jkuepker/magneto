// core/hip/hip_stream.cpp — HipEvent, HipGraphExec, HipGraphCache, and HipStream.

#include "hip_internal.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>  // _mm_pause (HipStreamImpl::synchronize_spin)
#endif

namespace magneto {

// ============================================================================
// HipGraphCache (Pure C++20 thread-safe hash map; works with or without HIP)
// ============================================================================
namespace {

class HipGraphCacheImpl final : public HipGraphCache {
public:
    const HipGraphExec* find(const HipGraphKey& key) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            hits_.fetch_add(1, std::memory_order_relaxed);
            return it->second.get();
        }
        misses_.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    const HipGraphExec* insert(const HipGraphKey& key,
                               std::unique_ptr<HipGraphExec> exec) override {
        if (!exec) return nullptr;
        std::lock_guard<std::mutex> lock(mu_);
        auto& slot = cache_[key];
        slot = std::move(exec);
        return slot.get();
    }

    bool erase(const HipGraphKey& key) override {
        std::lock_guard<std::mutex> lock(mu_);
        return cache_.erase(key) > 0;
    }

    void clear() override {
        std::lock_guard<std::mutex> lock(mu_);
        cache_.clear();
    }

    size_t size() const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        return cache_.size();
    }

    uint64_t hits() const noexcept override {
        return hits_.load(std::memory_order_acquire);
    }

    uint64_t misses() const noexcept override {
        return misses_.load(std::memory_order_acquire);
    }

private:
    mutable std::mutex                                                             mu_;
    std::unordered_map<HipGraphKey, std::unique_ptr<HipGraphExec>, HipGraphKeyHash> cache_;
    std::atomic<uint64_t>                                                          hits_{0};
    std::atomic<uint64_t>                                                          misses_{0};
};

} // namespace

std::unique_ptr<HipGraphCache> HipGraphCache::create() {
    return std::make_unique<HipGraphCacheImpl>();
}

#ifdef MAGNETO_ENABLE_HIP

// ============================================================================
// HipEvent
// ============================================================================
namespace {

class HipEventImpl final : public HipEvent {
public:
    HipEventImpl(hipEvent_t ev, int32_t device_id) noexcept
        : ev_(ev), device_id_(device_id) {}

    ~HipEventImpl() override {
        if (ev_ != nullptr) {
            hip_detail::ScopedHipDevice dev_guard(device_id_);
            (void)hipEventDestroy(ev_);
            ev_ = nullptr;
        }
    }

    Status synchronize() const override {
        return hip_detail::hip_status(hipEventSynchronize(ev_), "hipEventSynchronize");
    }

    bool query_complete() const noexcept override {
        return hipEventQuery(ev_) == hipSuccess;
    }

    void* native_handle() const noexcept override {
        return static_cast<void*>(ev_);
    }

    int32_t device_id() const noexcept override {
        return device_id_;
    }

private:
    hipEvent_t ev_        = nullptr;
    int32_t    device_id_ = -1;
};

// ============================================================================
// HipGraphExec
// ============================================================================
class HipGraphExecImpl final : public HipGraphExec {
public:
    HipGraphExecImpl(hipGraphExec_t exec, uint32_t node_count, int32_t device_id) noexcept
        : exec_(exec), node_count_(node_count), device_id_(device_id) {}

    ~HipGraphExecImpl() override {
        if (exec_ != nullptr) {
            hip_detail::ScopedHipDevice dev_guard(device_id_);
            (void)hipGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
    }

    bool valid() const noexcept override {
        return exec_ != nullptr;
    }

    uint32_t node_count() const noexcept override {
        return node_count_;
    }

    void* native_handle() const noexcept override {
        return static_cast<void*>(exec_);
    }

private:
    hipGraphExec_t exec_       = nullptr;
    uint32_t       node_count_ = 0;
    int32_t        device_id_  = -1;
};

// ============================================================================
// HipStream
// ============================================================================
class HipStreamImpl final : public HipStream {
public:
    HipStreamImpl(hipStream_t stream, int32_t device_id) noexcept
        : stream_(stream), device_id_(device_id) {}

    ~HipStreamImpl() override {
        if (stream_ != nullptr) {
            hip_detail::ScopedHipDevice dev_guard(device_id_);
            (void)hipStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    void* native_handle() const noexcept override {
        return static_cast<void*>(stream_);
    }

    int32_t device_id() const noexcept override {
        return device_id_;
    }

    Status upload_sync(const void* host_src, const DeviceView& dst, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (host_src == nullptr || dst.dev_ptr == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::upload_sync: null pointer");
        }
        if (bytes > dst.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::upload_sync: bytes exceeds dst size");
        }
        hipError_t err = hipMemcpyAsync(
            dst.dev_ptr, host_src, static_cast<size_t>(bytes), hipMemcpyHostToDevice, stream_);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "HipStream::upload_sync(hipMemcpyAsync)");
        }
        return hip_detail::hip_status(hipStreamSynchronize(stream_),
                                      "HipStream::upload_sync(hipStreamSynchronize)");
    }

    Status upload_async(const PinnedView& src, const DeviceView& dst, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (src.host_ptr == nullptr || dst.dev_ptr == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::upload_async: null pointer");
        }
        if (bytes > src.size || bytes > dst.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::upload_async: bytes exceeds view size");
        }
        return hip_detail::hip_status(
            hipMemcpyAsync(dst.dev_ptr, src.host_ptr, static_cast<size_t>(bytes),
                           hipMemcpyHostToDevice, stream_),
            "HipStream::upload_async");
    }

    Status download_sync(const DeviceView& src, void* host_dst, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (src.dev_ptr == nullptr || host_dst == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::download_sync: null pointer");
        }
        if (bytes > src.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::download_sync: bytes exceeds src size");
        }
        hipError_t err = hipMemcpyAsync(
            host_dst, src.dev_ptr, static_cast<size_t>(bytes), hipMemcpyDeviceToHost, stream_);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "HipStream::download_sync(hipMemcpyAsync)");
        }
        return hip_detail::hip_status(hipStreamSynchronize(stream_),
                                      "HipStream::download_sync(hipStreamSynchronize)");
    }

    Status download_async(const DeviceView& src, const PinnedView& dst, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (src.dev_ptr == nullptr || dst.host_ptr == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::download_async: null pointer");
        }
        if (bytes > src.size || bytes > dst.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::download_async: bytes exceeds view size");
        }
        return hip_detail::hip_status(
            hipMemcpyAsync(dst.host_ptr, src.dev_ptr, static_cast<size_t>(bytes),
                           hipMemcpyDeviceToHost, stream_),
            "HipStream::download_async");
    }

    Status copy_d2d_async(const DeviceView& src, const DeviceView& dst, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (src.dev_ptr == nullptr || dst.dev_ptr == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::copy_d2d_async: null pointer");
        }
        if (bytes > src.size || bytes > dst.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::copy_d2d_async: bytes exceeds view size");
        }
        return hip_detail::hip_status(
            hipMemcpyAsync(dst.dev_ptr, src.dev_ptr, static_cast<size_t>(bytes),
                           hipMemcpyDeviceToDevice, stream_),
            "HipStream::copy_d2d_async");
    }

    Status copy_peer_async(const DeviceView& src, int32_t src_device_id,
                           const DeviceView& dst, int32_t dst_device_id,
                           uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (src.dev_ptr == nullptr || dst.dev_ptr == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::copy_peer_async: null pointer");
        }
        if (bytes > src.size || bytes > dst.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::copy_peer_async: bytes exceeds view size");
        }
        return hip_detail::hip_status(
            hipMemcpyPeerAsync(dst.dev_ptr, dst_device_id, src.dev_ptr, src_device_id,
                               static_cast<size_t>(bytes), stream_),
            "HipStream::copy_peer_async");
    }

    Status memset_async(const DeviceView& dst, uint8_t value, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (dst.dev_ptr == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::memset_async: null dst pointer");
        }
        if (bytes > dst.size) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::memset_async: bytes exceeds dst size");
        }
        return hip_detail::hip_status(
            hipMemsetAsync(dst.dev_ptr, static_cast<int>(value), static_cast<size_t>(bytes), stream_),
            "HipStream::memset_async");
    }

    Status record_event(const HipEvent& ev) override {
        auto* raw = static_cast<hipEvent_t>(ev.native_handle());
        if (raw == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::record_event: null event handle");
        }
        return hip_detail::hip_status(hipEventRecord(raw, stream_), "hipEventRecord");
    }

    Status wait_event(const HipEvent& ev) override {
        auto* raw = static_cast<hipEvent_t>(ev.native_handle());
        if (raw == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::wait_event: null event handle");
        }
        return hip_detail::hip_status(hipStreamWaitEvent(stream_, raw, 0), "hipStreamWaitEvent");
    }

    Status synchronize() override {
        return hip_detail::hip_status(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    }

    // [P28] Polls `hipStreamQuery` (with `_mm_pause` on x86-64) for up to `max_spin_us`, then blocks in
    // `hipStreamSynchronize`. hipSuccess => Ok; any error other than hipErrorNotReady is returned like `synchronize()`
    // returns its own (`hip_status`). Device binding: like `synchronize()`, a stream query needs no current device.
    Status synchronize_spin(uint32_t max_spin_us) override {
        if (max_spin_us == 0u) return synchronize();
        hipError_t q = hipStreamQuery(stream_);
        if (q == hipSuccess) return Status::Ok();
        if (q != hipErrorNotReady) return hip_detail::hip_status(q, "hipStreamQuery");
        const auto t0    = std::chrono::steady_clock::now();
        const auto limit = std::chrono::microseconds(max_spin_us);
        for (;;) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
            q = hipStreamQuery(stream_);
            if (q == hipSuccess) return Status::Ok();
            if (q != hipErrorNotReady) return hip_detail::hip_status(q, "hipStreamQuery");
            if (std::chrono::steady_clock::now() - t0 >= limit) break;
        }
        return synchronize();
    }

    Status begin_capture() override {
        if (capturing_) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "HipStream::begin_capture: stream is already capturing");
        }
        hipError_t err = hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal);
        if (err != hipSuccess) {
            return hip_detail::hip_status(err, "hipStreamBeginCapture");
        }
        capturing_ = true;
        return Status::Ok();
    }

    Status end_capture(std::unique_ptr<HipGraphExec>* out_exec) override {
        if (!capturing_) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "HipStream::end_capture: stream is not capturing");
        }
        hipGraph_t graph = nullptr;
        hipError_t err = hipStreamEndCapture(stream_, &graph);
        capturing_ = false;
        if (err != hipSuccess) {
            if (graph != nullptr) (void)hipGraphDestroy(graph);
            return hip_detail::hip_status(err, "hipStreamEndCapture");
        }
        if (graph == nullptr) {
            return Status::Err(ErrorCode::BackendError, "hipStreamEndCapture returned null graph");
        }
        if (out_exec == nullptr) {
            (void)hipGraphDestroy(graph);
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::end_capture: out_exec is null");
        }

        size_t num_nodes = 0;
        err = hipGraphGetNodes(graph, nullptr, &num_nodes);
        if (err != hipSuccess) {
            (void)hipGraphDestroy(graph);
            return hip_detail::hip_status(err, "hipGraphGetNodes");
        }

        hipGraphExec_t exec = nullptr;
        err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        if (err != hipSuccess || exec == nullptr) {
            if (err != hipSuccess) {
                return hip_detail::hip_status(err, "hipGraphInstantiate");
            }
            return Status::Err(ErrorCode::BackendError, "hipGraphInstantiate returned null exec");
        }

        *out_exec = std::make_unique<HipGraphExecImpl>(
            exec, static_cast<uint32_t>(num_nodes), device_id_);
        return Status::Ok();
    }

    bool is_capturing() const noexcept override {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream_, &status) == hipSuccess) {
            return status == hipStreamCaptureStatusActive;
        }
        return capturing_;
    }

    Status launch_graph(const HipGraphExec& exec) override {
        auto* raw = static_cast<hipGraphExec_t>(exec.native_handle());
        if (!exec.valid() || raw == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "HipStream::launch_graph: invalid HipGraphExec");
        }
        return hip_detail::hip_status(hipGraphLaunch(raw, stream_), "hipGraphLaunch");
    }

private:
    hipStream_t stream_    = nullptr;
    int32_t     device_id_ = -1;
    bool        capturing_ = false;
};

} // namespace

Status HipEvent::create(bool enable_timing, std::unique_ptr<HipEvent>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::create: out is null");
    }
    int cur_dev = -1;
    (void)hipGetDevice(&cur_dev);
    unsigned int flags = enable_timing ? hipEventDefault : hipEventDisableTiming;
    hipEvent_t ev = nullptr;
    hipError_t err = hipEventCreateWithFlags(&ev, flags);
    if (err != hipSuccess) {
        out->reset();
        return hip_detail::hip_status(err, "hipEventCreateWithFlags");
    }
    *out = std::make_unique<HipEventImpl>(ev, cur_dev);
    return Status::Ok();
}

Status HipEvent::create_on_device(int32_t device_id, bool enable_timing, std::unique_ptr<HipEvent>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::create_on_device: out is null");
    }
    if (device_id < 0) {
        return HipEvent::create(enable_timing, out);
    }
    // hipEventCreate binds the event to the CURRENT device: switch to `device_id` for the call only.
    hip_detail::ScopedHipDevice dev_guard(device_id);
    int cur_dev = -1;
    hipError_t err = hipGetDevice(&cur_dev);
    if (err != hipSuccess || cur_dev != device_id) {
        out->reset();
        if (err != hipSuccess) return hip_detail::hip_status(err, "hipGetDevice");
        return Status::Err(ErrorCode::InvalidArgument,
                           "HipEvent::create_on_device: cannot select device " + std::to_string(device_id));
    }
    const unsigned int flags = enable_timing ? hipEventDefault : hipEventDisableTiming;
    hipEvent_t ev = nullptr;
    err = hipEventCreateWithFlags(&ev, flags);
    if (err != hipSuccess) {
        out->reset();
        return hip_detail::hip_status(err, "hipEventCreateWithFlags");
    }
    *out = std::make_unique<HipEventImpl>(ev, device_id);
    return Status::Ok();
}

Status HipEvent::elapsed_ms(const HipEvent& start, const HipEvent& end, float* out_ms) {
    if (out_ms == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::elapsed_ms: out_ms is null");
    }
    auto* s = static_cast<hipEvent_t>(start.native_handle());
    auto* e = static_cast<hipEvent_t>(end.native_handle());
    if (s == nullptr || e == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::elapsed_ms: null event handle");
    }
    float ms = 0.0f;
    hipError_t err = hipEventElapsedTime(&ms, s, e);
    if (err != hipSuccess) {
        return hip_detail::hip_status(err, "hipEventElapsedTime");
    }
    *out_ms = ms;
    return Status::Ok();
}

namespace hip_detail {

Status create_hip_stream(int32_t device_id, std::unique_ptr<HipStream>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "create_hip_stream: out is null");
    }
    ScopedHipDevice dev_guard(device_id);
    hipStream_t stream = nullptr;
    hipError_t err = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
    if (err != hipSuccess) {
        out->reset();
        return hip_status(err, "hipStreamCreateWithFlags");
    }
    *out = std::make_unique<HipStreamImpl>(stream, device_id);
    return Status::Ok();
}

} // namespace hip_detail

#else

Status HipEvent::create(bool /*enable_timing*/, std::unique_ptr<HipEvent>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::create: out is null");
    }
    out->reset();
    return hip_detail::unsupported_hip_status("HipEvent::create");
}

Status HipEvent::create_on_device(int32_t /*device_id*/, bool /*enable_timing*/, std::unique_ptr<HipEvent>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::create_on_device: out is null");
    }
    out->reset();
    return hip_detail::unsupported_hip_status("HipEvent::create_on_device");
}

Status HipEvent::elapsed_ms(const HipEvent& /*start*/, const HipEvent& /*end*/, float* out_ms) {
    if (out_ms == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "HipEvent::elapsed_ms: out_ms is null");
    }
    return hip_detail::unsupported_hip_status("HipEvent::elapsed_ms");
}

namespace hip_detail {

Status create_hip_stream(int32_t /*device_id*/, std::unique_ptr<HipStream>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "create_hip_stream: out is null");
    }
    out->reset();
    return unsupported_hip_status("create_hip_stream");
}

} // namespace hip_detail

#endif // MAGNETO_ENABLE_HIP

} // namespace magneto
