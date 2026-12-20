#pragma once

// core/hip/hip_internal.hpp — Internal ROCm/HIP HAL helpers (NEVER installed or exposed in include/magneto/).

#include "magneto/hip_ctx.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#ifdef MAGNETO_ENABLE_HIP
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#endif

namespace magneto::hip_detail {

inline constexpr int32_t kMaxTrackedHipDevices = 64;

// Per-device engine VRAM byte accounting (lock-free, no dangling HipDevice pointers on late free).
void     add_device_accounting(int32_t device_id, uint64_t bytes) noexcept;
void     release_device_accounting(int32_t device_id, uint64_t bytes) noexcept;
uint64_t get_device_accounting(int32_t device_id) noexcept;

// Internal factory functions connecting HipDevice with HipStream and HipBlasLtContext.
Status create_hip_stream(int32_t device_id, std::unique_ptr<HipStream>* out);
Status create_hip_blaslt_context(HipDevice& device,
                                 uint64_t workspace_bytes,
                                 std::unique_ptr<HipBlasLtContext>* out);

inline Status unsupported_hip_status(const char* op) {
    return Status::Err(
        ErrorCode::Unsupported,
        std::string(op) + ": built without ROCm/HIP support (MAGNETO_ENABLE_HIP=0)");
}

#ifdef MAGNETO_ENABLE_HIP

inline ErrorCode hip_error_to_code(hipError_t err) noexcept {
    if (err == hipSuccess) return ErrorCode::Ok;
    if (err == hipErrorMemoryAllocation || err == hipErrorOutOfMemory) {
        return ErrorCode::OutOfMemory;
    }
    if (err == hipErrorInvalidValue) {
        return ErrorCode::InvalidArgument;
    }
    return ErrorCode::BackendError;
}

inline Status hip_status(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    const char* desc = hipGetErrorString(err);
    std::string msg = std::string(op) + " failed: " +
                      (name ? name : "unknown") + " (" +
                      (desc ? desc : "no description") + ")";
    return Status::Err(hip_error_to_code(err), std::move(msg));
}

inline const char* hipblas_status_name(hipblasStatus_t st) noexcept {
    switch (st) {
        case HIPBLAS_STATUS_SUCCESS:           return "HIPBLAS_STATUS_SUCCESS";
        case HIPBLAS_STATUS_NOT_INITIALIZED:   return "HIPBLAS_STATUS_NOT_INITIALIZED";
        case HIPBLAS_STATUS_ALLOC_FAILED:      return "HIPBLAS_STATUS_ALLOC_FAILED";
        case HIPBLAS_STATUS_INVALID_VALUE:     return "HIPBLAS_STATUS_INVALID_VALUE";
        case HIPBLAS_STATUS_MAPPING_ERROR:     return "HIPBLAS_STATUS_MAPPING_ERROR";
        case HIPBLAS_STATUS_EXECUTION_FAILED:  return "HIPBLAS_STATUS_EXECUTION_FAILED";
        case HIPBLAS_STATUS_INTERNAL_ERROR:    return "HIPBLAS_STATUS_INTERNAL_ERROR";
        case HIPBLAS_STATUS_NOT_SUPPORTED:     return "HIPBLAS_STATUS_NOT_SUPPORTED";
        case HIPBLAS_STATUS_ARCH_MISMATCH:     return "HIPBLAS_STATUS_ARCH_MISMATCH";
        case HIPBLAS_STATUS_HANDLE_IS_NULLPTR: return "HIPBLAS_STATUS_HANDLE_IS_NULLPTR";
        case HIPBLAS_STATUS_INVALID_ENUM:      return "HIPBLAS_STATUS_INVALID_ENUM";
        case HIPBLAS_STATUS_UNKNOWN:           return "HIPBLAS_STATUS_UNKNOWN";
        default:                               return "HIPBLAS_STATUS_UNRECOGNIZED";
    }
}

inline Status hipblas_status(hipblasStatus_t st, const char* op) {
    if (st == HIPBLAS_STATUS_SUCCESS) return Status::Ok();
    ErrorCode code = ErrorCode::BackendError;
    if (st == HIPBLAS_STATUS_ALLOC_FAILED) {
        code = ErrorCode::OutOfMemory;
    } else if (st == HIPBLAS_STATUS_INVALID_VALUE || st == HIPBLAS_STATUS_INVALID_ENUM) {
        code = ErrorCode::InvalidArgument;
    } else if (st == HIPBLAS_STATUS_NOT_SUPPORTED) {
        code = ErrorCode::Unsupported;
    }
    return Status::Err(code, std::string(op) + " failed: " + hipblas_status_name(st));
}

// Scoped device guard that switches device only if needed and restores the prior device on exit.
class ScopedHipDevice {
public:
    explicit ScopedHipDevice(int32_t target_device) noexcept {
        if (target_device < 0) return;
        int prev = -1;
        if (hipGetDevice(&prev) == hipSuccess) {
            if (prev != target_device) {
                if (hipSetDevice(target_device) == hipSuccess) {
                    prev_device_ = prev;
                    switched_ = true;
                }
            }
        } else {
            (void)hipSetDevice(target_device);
        }
    }

    ~ScopedHipDevice() noexcept {
        if (switched_ && prev_device_ >= 0) {
            (void)hipSetDevice(prev_device_);
        }
    }

    ScopedHipDevice(const ScopedHipDevice&) = delete;
    ScopedHipDevice& operator=(const ScopedHipDevice&) = delete;

private:
    int  prev_device_ = -1;
    bool switched_    = false;
};

#endif // MAGNETO_ENABLE_HIP

} // namespace magneto::hip_detail
