// models/muse_glimmer/kernels/mg_ops.hip — Muse-Glimmer-1.5-30B-NVFP4 gfx1201 wave32 IEEE-strict HIP kernels.
// Compiled without fast-math (`-fno-fast-math -ffp-contract=off`), PRIV=0, explicit __launch_bounds__,
// avoid_2048_wave_stall on grids, and direct ModelOpt `weight_scale_2` multiplication.

#include "mg_ops.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace magneto::muse_glimmer {
namespace {

using kernels::bf2f;
using kernels::f2bf_rne;
using kernels::fp8_e4m3_to_f32;
using kernels::nv_e2m1_to_f32;
using kernels::wave32_sum;

constexpr uint32_t kMgWave = 32u;

__device__ __forceinline__ void mg_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float mg_block_sum_256(float lane_val, float* lds_waves) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float wsum = wave32_sum(lane_val);
    if (lane == 0u) lds_waves[wave] = wsum;
    mg_lds_barrier();
    float total = (lane < 8u) ? lds_waves[lane] : 0.0f;
    total = wave32_sum(total);
    return total;
}

// ============================================================================
// Kernels
// ============================================================================

// `x` and `out` may alias for in-place RMSNorm (no `__restrict__`).
__global__ __launch_bounds__(256) void mg_rmsnorm_noscale_kernel(
    const uint16_t* x, uint16_t* out,
    uint32_t rows, uint32_t cols, float eps, float scale) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;
    uint16_t*       o_row = out + static_cast<size_t>(r) * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf2f(x_row[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = (1.0f / sqrtf(total / static_cast<float>(cols) + eps)) * scale;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        o_row[c] = f2bf_rne(bf2f(x_row[c]) * inv_rms);
    }
}

__global__ __launch_bounds__(256) void mg_centered_rmsnorm_kernel(
    const uint16_t* x, const uint16_t* __restrict__ w,
    uint16_t* out, uint32_t rows, uint32_t cols, float eps, bool add_to_out) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;
    uint16_t*       o_row = out + static_cast<size_t>(r) * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf2f(x_row[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float normed = (bf2f(x_row[c]) * inv_rms) * (1.0f + bf2f(w[c]));
        const float res    = add_to_out ? (bf2f(o_row[c]) + normed) : normed;
        o_row[c] = f2bf_rne(res);
    }
}

__global__ __launch_bounds__(256) void mg_standard_rmsnorm_kernel(
    const uint16_t* x, const uint16_t* __restrict__ w,
    uint16_t* out, uint32_t rows, uint32_t cols, float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float lds[8];
    const uint16_t* x_row = x + static_cast<size_t>(r) * cols;
    uint16_t*       o_row = out + static_cast<size_t>(r) * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf2f(x_row[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = mg_block_sum_256(sum_sq, lds);
    const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        o_row[c] = f2bf_rne((bf2f(x_row[c]) * inv_rms) * bf2f(w[c]));
    }
}

// Pure FP32 IEEE-strict QK RMSNorm + conditional NeoX RoPE (zero FP64 ops, PRIV=0 on gfx1201).
__global__ __launch_bounds__(128) void mg_qk_norm_rope_kernel(
    uint16_t* __restrict__ x, uint32_t rows, uint32_t num_heads, uint32_t head_dim,
    uint32_t pos0, float eps, float qk_scale, float log_rope_theta, bool apply_rope) {
    const uint32_t total_heads = rows * num_heads;
    const uint32_t flat = blockIdx.x;
    if (flat >= total_heads) return;
    const uint32_t r    = flat / num_heads;
    const uint32_t h    = flat % num_heads;
    const uint32_t half = head_dim >> 1;
    uint16_t* head = x + (static_cast<size_t>(r) * num_heads + h) * head_dim;

    __shared__ float lds_w[4];
    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += 128u) {
        const float v = bf2f(head[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float ws = wave32_sum(sum_sq);
    if (lane == 0u) lds_w[wave] = ws;
    mg_lds_barrier();
    float tot = (lane < 4u) ? lds_w[lane] : 0.0f;
    tot = wave32_sum(tot);
    const float inv_rms = (1.0f / sqrtf(tot / static_cast<float>(head_dim) + eps)) * qk_scale;

    if (!apply_rope) {
        for (uint32_t d = threadIdx.x; d < head_dim; d += 128u) {
            head[d] = f2bf_rne(bf2f(head[d]) * inv_rms);
        }
        return;
    }

    const float pos = static_cast<float>(pos0 + r);
    const float inv_head_dim = 2.0f / static_cast<float>(head_dim);
    for (uint32_t i = threadIdx.x; i < half; i += 128u) {
        const float exponent = static_cast<float>(i) * inv_head_dim;
        const float inv_freq = expf(-exponent * log_rope_theta);
        const float angle    = pos * inv_freq;
        const float c        = cosf(angle);
        const float s        = sinf(angle);
        const float x0       = bf2f(head[i]) * inv_rms;
        const float x1       = bf2f(head[i + half]) * inv_rms;
        head[i]        = f2bf_rne(fmaf(x0, c, -(x1 * s)));
        head[i + half] = f2bf_rne(fmaf(x1, c, x0 * s));
    }
}

__global__ __launch_bounds__(256) void mg_gated_sigmoid_mul_kernel(
    const uint16_t* attn, const uint16_t* gate,
    uint16_t* out, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const float a = bf2f(attn[i]);
    const float g = bf2f(gate[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[i] = f2bf_rne(a * sig);
}

__global__ __launch_bounds__(256) void mg_swiglu_kernel(
    const uint16_t* gate, const uint16_t* up,
    uint16_t* out, uint32_t count) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const float g = bf2f(gate[i]);
    const float u = bf2f(up[i]);
    const float silu = g / (1.0f + expf(-g));
    out[i] = f2bf_rne(silu * u);
}

__global__ __launch_bounds__(256) void mg_logit_softcap_kernel(
    const float* logits, float* out,
    uint32_t count, float output_multiplier, float softcap) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const float inv_cap = output_multiplier / softcap;
    out[i] = softcap * tanhf(logits[i] * inv_cap);
}

__global__ __launch_bounds__(256) void mg_nvfp4_gemv_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ block_scale, float weight_scale_2,
    void* __restrict__ out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + wave;
    const uint32_t m    = blockIdx.y;
    if (n >= out_n || m >= rows_m) return;

    const uint32_t w_cols = in_k >> 1;
    const uint32_t s_cols = in_k >> 4;
    const uint16_t* x_row = x + static_cast<size_t>(m) * in_k;
    const uint8_t*  w_row = weight + static_cast<size_t>(n) * w_cols;
    const uint8_t*  s_row = block_scale + static_cast<size_t>(n) * s_cols;

    float acc = 0.0f;
    for (uint32_t g = lane; g < s_cols; g += kMgWave) {
        const float sc = fp8_e4m3_to_f32(s_row[g]) * weight_scale_2;
        const uint32_t k0 = g << 4;
        const uint32_t b0 = g << 3;
        float grp_acc = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t packed = w_row[b0 + j];
            const float   w0     = nv_e2m1_to_f32(packed & 0xFu);
            const float   w1     = nv_e2m1_to_f32((packed >> 4) & 0xFu);
            const float   x0     = bf2f(x_row[k0 + (j << 1)]);
            const float   x1     = bf2f(x_row[k0 + (j << 1) + 1u]);
            grp_acc = fmaf(w0, x0, grp_acc);
            grp_acc = fmaf(w1, x1, grp_acc);
        }
        acc = fmaf(grp_acc, sc, acc);
    }
    const float total = wave32_sum(acc);
    if (lane == 0u) {
        const size_t idx = static_cast<size_t>(m) * out_n + n;
        if (out_is_f32) {
            static_cast<float*>(out_buf)[idx] = total;
        } else {
            static_cast<uint16_t*>(out_buf)[idx] = f2bf_rne(total);
        }
    }
}

Status hip_check_launch(const char* name) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + hipGetErrorString(err));
    }
    return Status::Ok();
}

hipStream_t raw_stream(HipStream& stream) noexcept {
    return static_cast<hipStream_t>(stream.native_handle());
}

} // namespace

// ============================================================================
// Host Launchers
// ============================================================================

Status launch_mg_rmsnorm_noscale(HipStream& stream, DeviceView x_bf16, DeviceView out_bf16,
                                 uint32_t rows, uint32_t cols, float eps, float scale) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !out_bf16.dev_ptr || x_bf16.size < bytes || out_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_rmsnorm_noscale: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_rmsnorm_noscale_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, cols, eps, scale);
    return hip_check_launch("mg_rmsnorm_noscale_kernel");
}

Status launch_mg_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !out_bf16.dev_ptr ||
        x_bf16.size < bytes || out_bf16.size < bytes || w_bf16.size < static_cast<uint64_t>(cols) * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_centered_rmsnorm: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_centered_rmsnorm_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), rows, cols, eps, false);
    return hip_check_launch("mg_centered_rmsnorm_kernel");
}

Status launch_mg_residual_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                           DeviceView h_bf16, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !h_bf16.dev_ptr ||
        x_bf16.size < bytes || h_bf16.size < bytes || w_bf16.size < static_cast<uint64_t>(cols) * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_residual_centered_rmsnorm: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_centered_rmsnorm_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<uint16_t*>(h_bf16.dev_ptr), rows, cols, eps, true);
    return hip_check_launch("mg_residual_centered_rmsnorm_kernel");
}

Status launch_mg_standard_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !out_bf16.dev_ptr ||
        x_bf16.size < bytes || out_bf16.size < bytes || w_bf16.size < static_cast<uint64_t>(cols) * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_standard_rmsnorm: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_standard_rmsnorm_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint16_t*>(w_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), rows, cols, eps);
    return hip_check_launch("mg_standard_rmsnorm_kernel");
}

Status launch_mg_qk_norm_rope(HipStream& stream, DeviceView x_bf16, uint32_t rows, uint32_t num_heads,
                              uint32_t head_dim, uint32_t pos0, float eps, float qk_scale,
                              float rope_theta, bool apply_rope) {
    if (rows == 0u || num_heads == 0u) return Status::Ok();
    if (head_dim == 0u || (head_dim & 1u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: head_dim must be positive even");
    }
    if (apply_rope && (!std::isfinite(rope_theta) || !(rope_theta > 0.0f))) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: rope_theta must be finite > 0");
    }
    const uint64_t total_heads_u64 = static_cast<uint64_t>(rows) * num_heads;
    if (total_heads_u64 > std::numeric_limits<uint32_t>::max()) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: rows * num_heads overflow");
    }
    const uint64_t bytes = total_heads_u64 * head_dim * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || x_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_qk_norm_rope: buffer too small");
    }
    const float log_rope_theta = apply_rope ? std::log(rope_theta) : 0.0f;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(total_heads_u64), 1u, 128u);
    hipLaunchKernelGGL(mg_qk_norm_rope_kernel, dim3(gx), dim3(128u), 0, raw_stream(stream),
                       static_cast<uint16_t*>(x_bf16.dev_ptr), rows, num_heads, head_dim, pos0,
                       eps, qk_scale, log_rope_theta, apply_rope);
    return hip_check_launch("mg_qk_norm_rope_kernel");
}

Status launch_mg_gated_sigmoid_mul(HipStream& stream, DeviceView attn_bf16, DeviceView gate_bf16,
                                   DeviceView out_bf16, uint32_t count) {
    if (count == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(uint16_t);
    if (!attn_bf16.dev_ptr || !gate_bf16.dev_ptr || !out_bf16.dev_ptr ||
        attn_bf16.size < bytes || gate_bf16.size < bytes || out_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_gated_sigmoid_mul: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_gated_sigmoid_mul_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(attn_bf16.dev_ptr), static_cast<const uint16_t*>(gate_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), count);
    return hip_check_launch("mg_gated_sigmoid_mul_kernel");
}

Status launch_mg_swiglu(HipStream& stream, DeviceView gate_bf16, DeviceView up_bf16,
                        DeviceView out_bf16, uint32_t count) {
    if (count == 0u) return Status::Ok();
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(uint16_t);
    if (!gate_bf16.dev_ptr || !up_bf16.dev_ptr || !out_bf16.dev_ptr ||
        gate_bf16.size < bytes || up_bf16.size < bytes || out_bf16.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_swiglu: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_swiglu_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(gate_bf16.dev_ptr), static_cast<const uint16_t*>(up_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr), count);
    return hip_check_launch("mg_swiglu_kernel");
}

Status launch_mg_logit_softcap(HipStream& stream, DeviceView logits_f32, DeviceView out_f32,
                               uint32_t count, float output_multiplier, float softcap) {
    if (count == 0u) return Status::Ok();
    if (!std::isfinite(softcap) || !(softcap > 0.0f) || !std::isfinite(output_multiplier)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_logit_softcap: softcap/multiplier must be finite > 0");
    }
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(float);
    if (!logits_f32.dev_ptr || !out_f32.dev_ptr || logits_f32.size < bytes || out_f32.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_logit_softcap: buffer too small");
    }
    const uint64_t blocks = (static_cast<uint64_t>(count) + 255ULL) / 256ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks), 1u, 256u);
    hipLaunchKernelGGL(mg_logit_softcap_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr), static_cast<float*>(out_f32.dev_ptr),
                       count, output_multiplier, softcap);
    return hip_check_launch("mg_logit_softcap_kernel");
}

Status launch_mg_nvfp4_gemv(HipStream& stream, DeviceView x_bf16, DeviceView weight_u8,
                            DeviceView block_scale_f8, float weight_scale_2, DeviceView out_buf,
                            uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32) {
    if (rows_m == 0u || out_n == 0u) return Status::Ok();
    if (in_k == 0u || (in_k % 16u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: in_k must be a positive multiple of 16");
    }
    if (!std::isfinite(weight_scale_2) || !(weight_scale_2 > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: weight_scale_2 must be finite > 0");
    }
    const uint64_t x_bytes = static_cast<uint64_t>(rows_m) * in_k * sizeof(uint16_t);
    const uint64_t w_bytes = static_cast<uint64_t>(out_n) * (in_k / 2u);
    const uint64_t s_bytes = static_cast<uint64_t>(out_n) * (in_k / 16u);
    const uint64_t o_bytes = static_cast<uint64_t>(rows_m) * out_n * (out_is_f32 ? sizeof(float) : sizeof(uint16_t));
    if (!x_bf16.dev_ptr || !weight_u8.dev_ptr || !block_scale_f8.dev_ptr || !out_buf.dev_ptr ||
        x_bf16.size < x_bytes || weight_u8.size < w_bytes || block_scale_f8.size < s_bytes ||
        out_buf.size < o_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_nvfp4_gemv: buffer too small");
    }
    const uint64_t blocks_n = (static_cast<uint64_t>(out_n) + 7ULL) / 8ULL;
    const uint32_t gx = kernels::avoid_2048_wave_stall(static_cast<uint32_t>(blocks_n), rows_m, 256u);
    hipLaunchKernelGGL(mg_nvfp4_gemv_kernel, dim3(gx, rows_m), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr), static_cast<const uint8_t*>(weight_u8.dev_ptr),
                       static_cast<const uint8_t*>(block_scale_f8.dev_ptr), weight_scale_2,
                       out_buf.dev_ptr, rows_m, out_n, in_k, out_is_f32);
    return hip_check_launch("mg_nvfp4_gemv_kernel");
}

} // namespace magneto::muse_glimmer
