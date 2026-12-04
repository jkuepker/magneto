// models/qwen4/kernels/qwen4_rmsnorm.hip — Qwen4 RMSNorm variants (§3.2), gfx1201 wave32, IEEE-strict.
//
//   zero-centered (Qwen4MoeTextRMSNorm):       y = x * rsqrt(mean_g(x^2) + eps) * (1 + w[(g % weight_groups) * gs + c])
//   one-centered gated (Qwen4MoeTextRMSNormGated): y = (x * rsqrt(mean_g(x^2) + eps) * w) * sigmoid(z)
//
// One workgroup per group: a single wave32 for group_size <= 256, an 8-wave block above (LDS reduction in
// fixed wave order). Every element of a group is read and written by the same thread, so x/y may alias,
// and the reduction order depends only on group_size (rows_exact). Zero private arrays (PRIV=0).

#include "qwen4_kernels.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::f2bf_rne;
using kernels::wave32_sum;

// LDS-only workgroup barrier (`s_wait_dscnt 0; s_barrier`, no global_inv): only LDS is exchanged.
__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float ld_f(const uint16_t* p, uint64_t i) { return bf2f(p[i]); }
__device__ __forceinline__ float ld_f(const float* p, uint64_t i) { return p[i]; }
__device__ __forceinline__ void  st_f(uint16_t* p, uint64_t i, float v) { p[i] = f2bf_rne(v); }
__device__ __forceinline__ void  st_f(float* p, uint64_t i, float v) { p[i] = v; }

// Deterministic block sum: wave32 butterfly, then waves summed in ascending order by every thread.
// Ends with a barrier so `red` can be reused immediately.
template <uint32_t kThreads>
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = wave32_sum(v);
    if constexpr (kThreads == 32u) {
        return v;
    } else {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t wid  = threadIdx.x >> 5;
        if (lane == 0u) red[wid] = v;
        q4_lds_barrier();
        float s = red[0];
#pragma unroll
        for (uint32_t i = 1u; i < kThreads / 32u; ++i) s += red[i];
        q4_lds_barrier();
        return s;
    }
}

template <typename TIn, typename TOut, uint32_t kThreads, bool kGated>
__global__ __launch_bounds__(kThreads) void k_rmsnorm(const TIn* x, const uint16_t* __restrict__ z,
                                                      const uint16_t* __restrict__ w, TOut* y,
                                                      uint32_t num_groups, uint32_t group_size, float eps,
                                                      uint32_t weight_groups) {
    __shared__ float red[kThreads / 32u];
    const uint32_t gidx = blockIdx.x;
    if (gidx >= num_groups) return;
    const uint64_t base  = uint64_t(gidx) * group_size;
    const uint64_t wbase = uint64_t(gidx % weight_groups) * group_size; // w[(group % weight_groups) * gs + c]

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < group_size; c += kThreads) {
        const float v = ld_f(x, base + c);
        ss = fmaf(v, v, ss);
    }
    ss = block_sum<kThreads>(ss, red);
    const float r = 1.0f / sqrtf(ss / float(group_size) + eps);

    for (uint32_t c = threadIdx.x; c < group_size; c += kThreads) {
        const float v = ld_f(x, base + c);
        float o;
        if constexpr (kGated) {
            const float zz = bf2f(z[base + c]);
            const float sg = 1.0f / (1.0f + expf(-zz));
            o = ((v * r) * bf2f(w[wbase + c])) * sg;
        } else {
            o = (v * r) * (1.0f + bf2f(w[wbase + c]));
        }
        st_f(y, base + c, o);
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_rmsnorm: ") + what);
}

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

template <typename TIn, typename TOut, bool kGated>
void launch_rms(hipStream_t st, const void* x, const void* z, const void* w, void* y,
                uint32_t num_groups, uint32_t group_size, float eps, uint32_t weight_groups) {
    const auto* xp = static_cast<const TIn*>(x);
    const auto* zp = static_cast<const uint16_t*>(z);
    const auto* wp = static_cast<const uint16_t*>(w);
    auto*       yp = static_cast<TOut*>(y);
    if (group_size <= 256u) {
        hipLaunchKernelGGL((k_rmsnorm<TIn, TOut, 32u, kGated>), dim3(num_groups), dim3(32), 0, st,
                           xp, zp, wp, yp, num_groups, group_size, eps, weight_groups);
    } else {
        hipLaunchKernelGGL((k_rmsnorm<TIn, TOut, 256u, kGated>), dim3(num_groups), dim3(256), 0, st,
                           xp, zp, wp, yp, num_groups, group_size, eps, weight_groups);
    }
}

} // namespace

Status launch_zero_centered_rmsnorm(HipStream& stream, const DeviceView& x, Q4DType x_dtype,
                                    const DeviceView& w, const DeviceView& y, Q4DType y_dtype,
                                    uint32_t num_groups, uint32_t group_size, float eps, uint32_t weight_groups) {
    if (num_groups == 0u) return Status::Ok();
    if (group_size == 0u) return bad("group_size == 0");
    if (weight_groups == 0u) return bad("weight_groups == 0");
    const uint64_t n = uint64_t(num_groups) * group_size;
    if (!fits(x, n * q4_dtype_bytes(x_dtype))) return bad("x too small");
    if (!fits(y, n * q4_dtype_bytes(y_dtype))) return bad("y too small");
    if (!fits(w, uint64_t(weight_groups) * group_size * 2u)) return bad("w too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (x_dtype == Q4DType::BF16) {
        if (y_dtype == Q4DType::BF16) launch_rms<uint16_t, uint16_t, false>(st, x.dev_ptr, nullptr, w.dev_ptr, y.dev_ptr, num_groups, group_size, eps, weight_groups);
        else                          launch_rms<uint16_t, float, false>(st, x.dev_ptr, nullptr, w.dev_ptr, y.dev_ptr, num_groups, group_size, eps, weight_groups);
    } else {
        if (y_dtype == Q4DType::BF16) launch_rms<float, uint16_t, false>(st, x.dev_ptr, nullptr, w.dev_ptr, y.dev_ptr, num_groups, group_size, eps, weight_groups);
        else                          launch_rms<float, float, false>(st, x.dev_ptr, nullptr, w.dev_ptr, y.dev_ptr, num_groups, group_size, eps, weight_groups);
    }
    return hip_err(hipGetLastError(), "launch_zero_centered_rmsnorm");
}

Status launch_zero_centered_rmsnorm_bf16(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                         const DeviceView& y, uint32_t num_groups, uint32_t group_size, float eps,
                                         uint32_t weight_groups) {
    return launch_zero_centered_rmsnorm(stream, x, Q4DType::BF16, w, y, Q4DType::BF16, num_groups, group_size, eps,
                                        weight_groups);
}

Status launch_zero_centered_rmsnorm_f32(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& y_f32, uint32_t num_groups, uint32_t group_size,
                                        float eps, uint32_t weight_groups) {
    return launch_zero_centered_rmsnorm(stream, x, Q4DType::BF16, w, y_f32, Q4DType::F32, num_groups, group_size,
                                        eps, weight_groups);
}

Status launch_gated_rmsnorm_bf16(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                 const DeviceView& w, const DeviceView& y, uint32_t num_groups,
                                 uint32_t group_size, float eps) {
    if (num_groups == 0u) return Status::Ok();
    if (group_size == 0u) return bad("group_size == 0");
    const uint64_t bytes = uint64_t(num_groups) * group_size * 2u;
    if (!fits(x, bytes) || !fits(z, bytes) || !fits(y, bytes)) return bad("x/z/y too small");
    if (!fits(w, uint64_t(group_size) * 2u)) return bad("w too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    launch_rms<uint16_t, uint16_t, true>(st, x.dev_ptr, z.dev_ptr, w.dev_ptr, y.dev_ptr, num_groups, group_size, eps, 1u);
    return hip_err(hipGetLastError(), "launch_gated_rmsnorm_bf16");
}

} // namespace magneto::qwen4
