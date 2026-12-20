// models/qwen4/kernels/qwen4_calib.hip — Offline BF16 Gram / Hessian accumulation kernels for calibration (gfx1201).
//
// Builds into `magneto_model_qwen4_device`. Never called during serving (only when `magneto-bench calib-hessian` enables
// `Qwen4Graph::enable_hessian_calib()`).
//   * launch_q4_calib_gram_bf16          : H[dim, dim] += X^T @ X   (X BF16 [rows, dim], F32 accumulation)
//   * launch_q4_calib_moe_down_gram_bf16 : H[e][I, I]  += M_e^T @ M_e and counts[e] += (offs[e+1] - offs[e]),
//                                          stitching mid0 [pairs, I_local] and optional mid1 [pairs, I_local].
//
// gfx1201 hygiene: wave32, PRIV=0, VSP=0, SSP=0, LDS-only barriers (`global_inv = 0`), avoid 2048*k +- 64 wave stall.

#include "qwen4_kernels.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;

constexpr uint32_t kCalibTile  = 16u;
constexpr uint32_t kCalibKTile = 32u;
constexpr uint32_t kCalibThreads = 256u; // 16 x 16 = 256 -> 1 output element / thread, 8 wave32 / WG
constexpr uint32_t kCalibWaves = kCalibThreads / 32u;

__device__ __forceinline__ void calib_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

inline bool valid_align16(const DeviceView& v) noexcept {
    return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u;
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

__device__ __forceinline__ void decode_upper_tri(uint32_t pair_idx, uint32_t nt, uint32_t& ti, uint32_t& tj) {
    uint32_t i   = 0u;
    uint32_t rem = pair_idx;
    uint32_t len = nt;
    while (rem >= len) {
        rem -= len;
        ++i;
        --len;
    }
    ti = i;
    tj = i + rem;
}

__device__ __forceinline__ float read_col_half_bf16(const uint16_t* __restrict__ m0,
                                                    const uint16_t* __restrict__ m1,
                                                    uint32_t row, uint32_t col,
                                                    uint32_t half_dim) {
    if (m1 != nullptr && col >= half_dim) {
        return bf2f(m1[uint64_t(row) * half_dim + (col - half_dim)]);
    }
    return bf2f(m0[uint64_t(row) * half_dim + col]);
}

// One WG computes one 16x16 upper-triangle tile (ti <= tj) of H += X^T @ X and mirrors (ti != tj) into the lower triangle.
__global__ __launch_bounds__(256) void k_calib_gram_bf16(const uint16_t* __restrict__ x,
                                                         float* __restrict__ h_out,
                                                         uint32_t rows, uint32_t dim, uint32_t nt,
                                                         uint32_t num_pairs) {
    const uint32_t pidx = blockIdx.x;
    if (pidx >= num_pairs) return;

    __shared__ float sA[kCalibKTile][kCalibTile + 1u];
    __shared__ float sB[kCalibKTile][kCalibTile + 1u];

    uint32_t ti = 0u, tj = 0u;
    decode_upper_tri(pidx, nt, ti, tj);

    const uint32_t tid   = threadIdx.x;
    const uint32_t ty    = tid >> 4;
    const uint32_t tx    = tid & 15u;
    const uint32_t col_a = ti * kCalibTile + tx;
    const uint32_t col_b = tj * kCalibTile + tx;

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < rows; k0 += kCalibKTile) {
        const uint32_t r0 = k0 + ty;
        const uint32_t r1 = k0 + ty + 16u;
        sA[ty][tx]       = (r0 < rows) ? bf2f(x[uint64_t(r0) * dim + col_a]) : 0.0f;
        sA[ty + 16u][tx] = (r1 < rows) ? bf2f(x[uint64_t(r1) * dim + col_a]) : 0.0f;
        if (ti != tj) {
            sB[ty][tx]       = (r0 < rows) ? bf2f(x[uint64_t(r0) * dim + col_b]) : 0.0f;
            sB[ty + 16u][tx] = (r1 < rows) ? bf2f(x[uint64_t(r1) * dim + col_b]) : 0.0f;
        }
        calib_lds_barrier();

        const uint32_t lim = (rows - k0 < kCalibKTile) ? (rows - k0) : kCalibKTile;
        if (ti == tj) {
            for (uint32_t k = 0u; k < lim; ++k) {
                acc = fmaf(sA[k][ty], sA[k][tx], acc);
            }
        } else {
            for (uint32_t k = 0u; k < lim; ++k) {
                acc = fmaf(sA[k][ty], sB[k][tx], acc);
            }
        }
        calib_lds_barrier();
    }

    const uint32_t out_r = ti * kCalibTile + ty;
    const uint32_t out_c = tj * kCalibTile + tx;
    h_out[uint64_t(out_r) * dim + out_c] += acc;
    if (ti != tj) {
        h_out[uint64_t(out_c) * dim + out_r] += acc;
    }
}

// One WG computes (expert = blockIdx.y, tile_pair = blockIdx.x) of H[e] += M_e^T @ M_e and updates counts[e].
__global__ __launch_bounds__(256) void k_calib_moe_down_gram_bf16(const uint16_t* __restrict__ mid0,
                                                                  const uint16_t* __restrict__ mid1,
                                                                  const uint32_t* __restrict__ offs,
                                                                  const uint32_t* __restrict__ sorted,
                                                                  float* __restrict__ h_out,
                                                                  uint64_t* __restrict__ counts,
                                                                  uint32_t num_experts, uint32_t half_dim,
                                                                  uint32_t full_dim, uint32_t nt,
                                                                  uint32_t num_pairs) {
    const uint32_t pidx = blockIdx.x;
    const uint32_t e    = blockIdx.y;
    if (pidx >= num_pairs || e >= num_experts) return;

    const uint32_t row_beg = offs[e];
    const uint32_t row_end = offs[e + 1u];
    const uint32_t tid     = threadIdx.x;
    if (pidx == 0u && tid == 0u && row_end > row_beg) {
        counts[e] += static_cast<uint64_t>(row_end - row_beg);
    }
    if (row_end <= row_beg) return;

    __shared__ float sA[kCalibKTile][kCalibTile + 1u];
    __shared__ float sB[kCalibKTile][kCalibTile + 1u];

    uint32_t ti = 0u, tj = 0u;
    decode_upper_tri(pidx, nt, ti, tj);

    const uint32_t ty    = tid >> 4;
    const uint32_t tx    = tid & 15u;
    const uint32_t col_a = ti * kCalibTile + tx;
    const uint32_t col_b = tj * kCalibTile + tx;
    const uint32_t cnt   = row_end - row_beg;

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < cnt; k0 += kCalibKTile) {
        const uint32_t p0 = (k0 + ty < cnt) ? sorted[row_beg + k0 + ty] : 0u;
        const uint32_t p1 = (k0 + ty + 16u < cnt) ? sorted[row_beg + k0 + ty + 16u] : 0u;
        sA[ty][tx]       = (k0 + ty < cnt) ? read_col_half_bf16(mid0, mid1, p0, col_a, half_dim) : 0.0f;
        sA[ty + 16u][tx] = (k0 + ty + 16u < cnt) ? read_col_half_bf16(mid0, mid1, p1, col_a, half_dim) : 0.0f;
        if (ti != tj) {
            sB[ty][tx]       = (k0 + ty < cnt) ? read_col_half_bf16(mid0, mid1, p0, col_b, half_dim) : 0.0f;
            sB[ty + 16u][tx] = (k0 + ty + 16u < cnt) ? read_col_half_bf16(mid0, mid1, p1, col_b, half_dim) : 0.0f;
        }
        calib_lds_barrier();

        const uint32_t lim = (cnt - k0 < kCalibKTile) ? (cnt - k0) : kCalibKTile;
        if (ti == tj) {
            for (uint32_t k = 0u; k < lim; ++k) {
                acc = fmaf(sA[k][ty], sA[k][tx], acc);
            }
        } else {
            for (uint32_t k = 0u; k < lim; ++k) {
                acc = fmaf(sA[k][ty], sB[k][tx], acc);
            }
        }
        calib_lds_barrier();
    }

    const uint64_t e_base = uint64_t(e) * full_dim * full_dim;
    const uint32_t out_r  = ti * kCalibTile + ty;
    const uint32_t out_c  = tj * kCalibTile + tx;
    h_out[e_base + uint64_t(out_r) * full_dim + out_c] += acc;
    if (ti != tj) {
        h_out[e_base + uint64_t(out_c) * full_dim + out_r] += acc;
    }
}

} // namespace

Status launch_q4_calib_gram_bf16(HipStream& stream, const DeviceView& x_bf16, const DeviceView& out_h_f32,
                                 uint32_t rows, uint32_t dim) {
    if (rows == 0u) return Status::Ok();
    if (dim == 0u || (dim % kCalibTile) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_gram_bf16: dim must be a non-zero multiple of 16");
    }
    if (!x_bf16.valid() || x_bf16.size < uint64_t(rows) * dim * 2u || !valid_align16(x_bf16)) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_gram_bf16: x_bf16 too small or unaligned");
    }
    if (!out_h_f32.valid() || out_h_f32.size < uint64_t(dim) * dim * 4u || !valid_align16(out_h_f32)) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_gram_bf16: out_h_f32 too small or unaligned");
    }
    const uint32_t nt        = dim / kCalibTile;
    const uint32_t num_pairs = (nt * (nt + 1u)) / 2u;
    const uint32_t gx        = detail::moe_grid_avoid_stall(1u, num_pairs, kCalibWaves);
    const auto     st        = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_calib_gram_bf16, dim3(gx), dim3(kCalibThreads), 0, st,
                       static_cast<const uint16_t*>(x_bf16.dev_ptr),
                       static_cast<float*>(out_h_f32.dev_ptr), rows, dim, nt, num_pairs);
    return hip_err(hipGetLastError(), "launch_q4_calib_gram_bf16");
}

Status launch_q4_calib_moe_down_gram_bf16(HipStream& stream, const DeviceView& mid0_bf16,
                                          const DeviceView& mid1_bf16, const DeviceView& offs_u32,
                                          const DeviceView& sorted_u32, const DeviceView& out_h_f32,
                                          const DeviceView& out_counts_u64, uint32_t num_experts,
                                          uint32_t inter_local) {
    if (num_experts == 0u) return Status::Ok();
    if (inter_local == 0u || (inter_local % kCalibTile) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_moe_down_gram_bf16: inter_local must be multiple of 16");
    }
    const bool     has_mid1 = mid1_bf16.dev_ptr != nullptr;
    const uint32_t full_dim = has_mid1 ? (2u * inter_local) : inter_local;
    if (!mid0_bf16.valid() || !offs_u32.valid() || !sorted_u32.valid() || !out_h_f32.valid() || !out_counts_u64.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_moe_down_gram_bf16: null device view");
    }
    if (has_mid1 && mid1_bf16.size < mid0_bf16.size) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_moe_down_gram_bf16: mid1 smaller than mid0");
    }
    if (offs_u32.size < uint64_t(num_experts + 1u) * 4u) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_moe_down_gram_bf16: offs_u32 too small");
    }
    if (out_h_f32.size < uint64_t(num_experts) * full_dim * full_dim * 4u) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_moe_down_gram_bf16: out_h_f32 too small");
    }
    if (out_counts_u64.size < uint64_t(num_experts) * 8u) {
        return Status::Err(ErrorCode::InvalidArgument, "calib_moe_down_gram_bf16: out_counts_u64 too small");
    }
    const uint32_t nt        = full_dim / kCalibTile;
    const uint32_t num_pairs = (nt * (nt + 1u)) / 2u;
    const uint32_t gy        = detail::moe_grid_avoid_stall(num_pairs, num_experts, kCalibWaves);
    const auto     st        = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_calib_moe_down_gram_bf16, dim3(num_pairs, gy), dim3(kCalibThreads), 0, st,
                       static_cast<const uint16_t*>(mid0_bf16.dev_ptr),
                       has_mid1 ? static_cast<const uint16_t*>(mid1_bf16.dev_ptr) : nullptr,
                       static_cast<const uint32_t*>(offs_u32.dev_ptr),
                       static_cast<const uint32_t*>(sorted_u32.dev_ptr),
                       static_cast<float*>(out_h_f32.dev_ptr),
                       static_cast<uint64_t*>(out_counts_u64.dev_ptr),
                       num_experts, inter_local, full_dim, nt, num_pairs);
    return hip_err(hipGetLastError(), "launch_q4_calib_moe_down_gram_bf16");
}

} // namespace magneto::qwen4
