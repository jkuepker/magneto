// models/qwen4/kernels/qwen4_mhc.hip — Qwen4 4-stream manifold hyper-connections (mHC, §3.3), gfx1201 wave32.
//
//   enter : h[t, s, :] = x[t, :]
//   read  : hn = hc_norm(h) (FP32, per-stream w[s*H + c], `launch_zero_centered_rmsnorm`, weight_groups = hc), d = silu((W_down hn) / hc),
//           a = sigmoid(W_up d), x = mean_s(a[s] * hn[s]) -> BF16; inj = 2 sigmoid((W_inj hn) / hc) -> F32
//   write : h = bf16(h + inj[s] * y)  (in place)
//   mixer : read without inj (exit `hyper_connection_mixer`, use_combine = False)
//
// Clean multi-kernel form with a tiny FP32 workspace (hn, d). Every GEMV is one wave per output row with a
// fixed per-lane 8-element stride-256 walk and one butterfly reduction, so a token row's result is
// independent of the batch size (rows_exact) and no kernel holds a private array (PRIV = 0). No LDS.
// (The fused hc_norm + W_down + W_up prologue / inj epilogue of §3.3 is a later optimization.)

#include "qwen4_kernels.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::f2bf_rne;
using kernels::wave32_sum;

constexpr uint32_t kWaves   = 8u;
constexpr uint32_t kThreads = kWaves * 32u;

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + expf(-v)); }

// Per-lane partial of (BF16 row w) . (F32 vector x) over [0, len), lane-strided by 8 elements x 32 lanes.
__device__ __forceinline__ float lane_dot_bf16_f32(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                   uint32_t len, uint32_t lane) {
    float a = 0.0f;
    for (uint32_t c = lane * 8u; c < len; c += 256u) {
        const uint4  wv = *reinterpret_cast<const uint4*>(w + c);
        const float4 x0 = *reinterpret_cast<const float4*>(x + c);
        const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4u);
        a = fmaf(bf_lo(wv.x), x0.x, a);
        a = fmaf(bf_hi(wv.x), x0.y, a);
        a = fmaf(bf_lo(wv.y), x0.z, a);
        a = fmaf(bf_hi(wv.y), x0.w, a);
        a = fmaf(bf_lo(wv.z), x1.x, a);
        a = fmaf(bf_hi(wv.z), x1.y, a);
        a = fmaf(bf_lo(wv.w), x1.z, a);
        a = fmaf(bf_hi(wv.w), x1.w, a);
    }
    return a;
}

// enter: thread -> one element of h.
__global__ __launch_bounds__(256) void k_hc_enter(const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                                  uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n      = uint64_t(num_tokens) * hc * hidden;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t t = i / (uint64_t(hc) * hidden);
        const uint64_t d = i % hidden;
        h[i] = x[t * hidden + d];
    }
}

// down (+ inj): grid (ceil(rows / 8), T), rows = lowrank (+ hc). wave -> row r.
//   r <  lowrank : dws[t, r]           = silu((W_down[r] . hn[t]) / hc)
//   r >= lowrank : inj[t, r - lowrank] = 2 sigmoid((W_inj[r - lowrank] . hn[t]) / hc)
__global__ __launch_bounds__(kThreads) void k_hc_down(const float* __restrict__ hn,
                                                      const uint16_t* __restrict__ w_down,
                                                      const uint16_t* __restrict__ w_inj,
                                                      float* __restrict__ dws, float* __restrict__ inj,
                                                      uint32_t hidden, uint32_t hc, uint32_t lowrank,
                                                      uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (r >= rows) return;
    const uint32_t  K    = hc * hidden;
    const float*    xr   = hn + uint64_t(t) * K;
    const uint16_t* wrow = (r < lowrank) ? (w_down + uint64_t(r) * K) : (w_inj + uint64_t(r - lowrank) * K);
    const float     dot  = wave32_sum(lane_dot_bf16_f32(wrow, xr, K, lane));
    if (lane != 0u) return;
    const float z = dot / float(hc);
    if (r < lowrank) {
        dws[uint64_t(t) * lowrank + r] = silu_f32(z);
    } else {
        inj[uint64_t(t) * hc + (r - lowrank)] = 2.0f * sigmoid_f32(z);
    }
}

// up + mix: grid (ceil(H / 8), T); wave -> hidden index d.
//   x[t, d] = bf16( (sum_s sigmoid(W_up[s*H + d] . dws[t]) * hn[t, s*H + d]) / hc )
__global__ __launch_bounds__(kThreads) void k_hc_up_mix(const float* __restrict__ hn, const float* __restrict__ dws,
                                                        const uint16_t* __restrict__ w_up,
                                                        uint16_t* __restrict__ x_out,
                                                        uint32_t hidden, uint32_t hc, uint32_t lowrank) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (d >= hidden) return;
    const float* dr  = dws + uint64_t(t) * lowrank;
    const float* hnr = hn + uint64_t(t) * hc * hidden;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc; ++s) {
        const uint32_t row = s * hidden + d;
        const float    a   = sigmoid_f32(wave32_sum(lane_dot_bf16_f32(w_up + uint64_t(row) * lowrank, dr, lowrank, lane)));
        acc = fmaf(a, hnr[row], acc);
    }
    if (lane == 0u) x_out[uint64_t(t) * hidden + d] = f2bf_rne(acc / float(hc));
}

// write: thread -> one element of h (in place).
template <bool kYBf16>
__global__ __launch_bounds__(256) void k_hc_write(uint16_t* __restrict__ h, const void* __restrict__ y,
                                                  const float* __restrict__ inj, uint32_t num_tokens,
                                                  uint32_t hidden, uint32_t hc) {
    const uint64_t n      = uint64_t(num_tokens) * hc * hidden;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t ts = i / hidden;  // t * hc + s
        const uint64_t t  = ts / hc;
        const uint64_t d  = i % hidden;
        float yv;
        if constexpr (kYBf16) yv = bf2f(static_cast<const uint16_t*>(y)[t * hidden + d]);
        else                  yv = static_cast<const float*>(y)[t * hidden + d];
        h[i] = f2bf_rne(bf2f(h[i]) + inj[ts] * yv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_mhc: ") + what); }

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

uint32_t elementwise_blocks(uint64_t n) {
    const uint64_t b = (n + 255u) / 256u;
    return static_cast<uint32_t>(b < 8192u ? b : 8192u);
}

// Shared body of launch_hc_read (with_inj) and launch_hc_mixer.
Status hc_collapse(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                   const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = w.hidden;
    const uint32_t S = w.hc;
    const uint32_t R = w.lowrank;
    if (H == 0u || S == 0u || R == 0u || ((S * H) % 8u) != 0u || (R % 8u) != 0u) {
        return bad("hidden * hc and lowrank must be non-zero multiples of 8");
    }
    if (num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    const uint64_t K = uint64_t(S) * H;
    if (!fits(h, uint64_t(num_tokens) * K * 2u)) return bad("h too small");
    if (!fits(x_out, uint64_t(num_tokens) * H * 2u)) return bad("x_out too small");
    if (!fits(w.norm_w, uint64_t(S) * H * 2u)) return bad("norm_w too small (need [hc * H] BF16)");
    if (!fits(w.w_down, uint64_t(R) * K * 2u) || !aligned16(w.w_down)) return bad("w_down too small / unaligned");
    if (!fits(w.w_up, K * R * 2u) || !aligned16(w.w_up)) return bad("w_up too small / unaligned");
    if (inj_out != nullptr) {
        if (!fits(w.w_inj, uint64_t(S) * K * 2u) || !aligned16(w.w_inj)) return bad("w_inj too small / unaligned");
        if (!fits(*inj_out, uint64_t(num_tokens) * S * 4u)) return bad("inj_out too small");
    }
    if (!fits(workspace, hc_workspace_bytes(num_tokens, H, S, R)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    const uint64_t hn_bytes = q4_align256(uint64_t(num_tokens) * K * 4u);
    const DeviceView hn  = workspace.slice(0, hn_bytes);
    auto*            dws = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) + hn_bytes);

    Status s = launch_zero_centered_rmsnorm(stream, h, Q4DType::BF16, w.norm_w, hn, Q4DType::F32,
                                            num_tokens * S, H, eps, /*weight_groups=*/S);
    if (!s.ok()) return s;

    const auto     st   = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t rows = R + (inj_out != nullptr ? S : 0u);
    float*         inj  = (inj_out != nullptr) ? static_cast<float*>(inj_out->dev_ptr) : nullptr;
    const uint16_t* wi  = (inj_out != nullptr) ? static_cast<const uint16_t*>(w.w_inj.dev_ptr) : nullptr;
    hipLaunchKernelGGL(k_hc_down, dim3((rows + kWaves - 1u) / kWaves, num_tokens), dim3(kThreads), 0, st,
                       static_cast<const float*>(hn.dev_ptr), static_cast<const uint16_t*>(w.w_down.dev_ptr), wi,
                       dws, inj, H, S, R, rows);
    s = hip_err(hipGetLastError(), "hc_collapse(down)");
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_hc_up_mix, dim3((H + kWaves - 1u) / kWaves, num_tokens), dim3(kThreads), 0, st,
                       static_cast<const float*>(hn.dev_ptr), static_cast<const float*>(dws),
                       static_cast<const uint16_t*>(w.w_up.dev_ptr), static_cast<uint16_t*>(x_out.dev_ptr), H, S, R);
    return hip_err(hipGetLastError(), "hc_collapse(up_mix)");
}

} // namespace

Status launch_hc_enter(HipStream& stream, const DeviceView& x, const DeviceView& h, uint32_t num_tokens,
                       uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(x, uint64_t(num_tokens) * hidden * 2u) || !fits(h, n * 2u)) return bad("enter x/h too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_hc_enter, dim3(elementwise_blocks(n)), dim3(256), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<uint16_t*>(h.dev_ptr),
                       num_tokens, hidden, hc);
    return hip_err(hipGetLastError(), "launch_hc_enter");
}

Status launch_hc_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                      const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse(stream, w, h, x_out, &inj_out, workspace, num_tokens, eps);
}

Status launch_hc_mixer(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                       const DeviceView& workspace, uint32_t num_tokens, float eps) {
    return hc_collapse(stream, w, h, x_out, nullptr, workspace, num_tokens, eps);
}

Status launch_hc_write(HipStream& stream, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                       const DeviceView& inj, uint32_t num_tokens, uint32_t hidden, uint32_t hc) {
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (n == 0u) return Status::Ok();
    if (!fits(h, n * 2u)) return bad("write h too small");
    if (!fits(y, uint64_t(num_tokens) * hidden * q4_dtype_bytes(y_dtype))) return bad("write y too small");
    if (!fits(inj, uint64_t(num_tokens) * hc * 4u)) return bad("write inj too small");
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    if (y_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_hc_write<true>), dim3(elementwise_blocks(n)), dim3(256), 0, st,
                           static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                           static_cast<const float*>(inj.dev_ptr), num_tokens, hidden, hc);
    } else {
        hipLaunchKernelGGL((k_hc_write<false>), dim3(elementwise_blocks(n)), dim3(256), 0, st,
                           static_cast<uint16_t*>(h.dev_ptr), static_cast<const void*>(y.dev_ptr),
                           static_cast<const float*>(inj.dev_ptr), num_tokens, hidden, hc);
    }
    return hip_err(hipGetLastError(), "launch_hc_write");
}

} // namespace magneto::qwen4
