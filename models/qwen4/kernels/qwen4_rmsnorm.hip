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
#include "exl3_device.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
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

// Greedy argmax over one F32 logits row per workgroup (512 threads = 16 waves, deterministic).
//   - NaN -> -inf (exactly `Qwen4Graph::greedy()`'s `sane()`), so finite values always beat NaN.
//   - Ties resolve to the lowest index: per-thread ascending scan + (value, then lower index) merges.
//   - An all-(-inf / NaN) row returns index 0, like the host loop.
__device__ __forceinline__ bool q4_arg_better(float v, uint32_t i, float bv, uint32_t bi) {
    return (v > bv) || (v == bv && i < bi);
}

__global__ __launch_bounds__(512) void k_q4_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                                       float* __restrict__ out_vals, uint32_t num_rows,
                                                       uint32_t vocab_local) {
    __shared__ float    s_v[16];
    __shared__ uint32_t s_i[16];
    const uint32_t row = blockIdx.x;
    if (row >= num_rows) return;
    const float* p = logits + uint64_t(row) * vocab_local;

    float    bv = -__builtin_inff();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t j = threadIdx.x; j < vocab_local; j += 512u) {
        float v = p[j];
        v = (v != v) ? -__builtin_inff() : v;
        if (q4_arg_better(v, j, bv, bi)) {
            bv = v;
            bi = j;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor(bv, off, 32);
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (q4_arg_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    q4_lds_barrier();
    if (threadIdx.x == 0u) {
        float    gv = s_v[0];
        uint32_t gi = s_i[0];
        for (uint32_t w = 1u; w < 16u; ++w) {
            if (q4_arg_better(s_v[w], s_i[w], gv, gi)) {
                gv = s_v[w];
                gi = s_i[w];
            }
        }
        out_ids[row]  = int32_t(gi == 0xFFFFFFFFu ? 0u : gi);
        out_vals[row] = gv;
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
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

Status launch_q4_argmax_f32(HipStream& stream, const DeviceView& logits_f32, const DeviceView& out_ids,
                            const DeviceView& out_vals, uint32_t num_rows, uint32_t vocab_local) {
    if (num_rows == 0u) return Status::Ok();
    if (vocab_local == 0u) return bad("argmax: vocab_local == 0");
    if (!fits(logits_f32, uint64_t(num_rows) * vocab_local * 4u)) return bad("argmax: logits too small");
    if (!fits(out_ids, uint64_t(num_rows) * 4u) || !fits(out_vals, uint64_t(num_rows) * 4u)) {
        return bad("argmax: output too small");
    }
    hipLaunchKernelGGL(k_q4_argmax_f32, dim3(num_rows), dim3(512), 0, static_cast<hipStream_t>(stream.native_handle()),
                       static_cast<const float*>(logits_f32.dev_ptr), static_cast<int32_t*>(out_ids.dev_ptr),
                       static_cast<float*>(out_vals.dev_ptr), num_rows, vocab_local);
    return hip_err(hipGetLastError(), "launch_q4_argmax_f32");
}

namespace {

// One thread per (token, element). mode: 0 copy [T, H], 1 stream 0 of [T, hc, H], 2 RNE bf16 of the F32 stream mean.
// Streams are summed in ascending order (deterministic); no private arrays.
__global__ void k_q4_capture_tap(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint32_t T, uint32_t H,
                                 uint32_t hc, uint32_t num_taps, uint32_t tap_idx, uint32_t mode) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= uint64_t(T) * H) return;
    const uint64_t t = i / H, c = i % H;
    uint16_t       v = 0;
    if (mode == 0u) {
        v = src[t * H + c];
    } else if (mode == 1u) {
        v = src[t * hc * H + c];
    } else {
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) acc += bf2f(src[(t * hc + s) * H + c]);
        v = f2bf_rne(acc / float(hc));
    }
    dst[(t * num_taps + tap_idx) * H + c] = v;
}

} // namespace

Status launch_q4_capture_tap_bf16(HipStream& stream, const DeviceView& src, const DeviceView& dst, uint32_t num_tokens,
                                  uint32_t hidden, uint32_t hc, uint32_t num_taps, uint32_t tap_idx, Q4TapSrc mode) {
    if (num_tokens == 0u) return Status::Ok();
    if (hidden == 0u || hc == 0u || num_taps == 0u || tap_idx >= num_taps) return bad("capture_tap: bad geometry");
    const uint64_t src_elems = uint64_t(num_tokens) * hidden * (mode == Q4TapSrc::Copy ? 1u : hc);
    if (!fits(src, src_elems * 2u)) return bad("capture_tap: src too small");
    if (!fits(dst, uint64_t(num_tokens) * num_taps * hidden * 2u)) return bad("capture_tap: dst too small");
    const uint64_t n = uint64_t(num_tokens) * hidden;
    hipLaunchKernelGGL(k_q4_capture_tap, dim3(uint32_t((n + 255u) / 256u)), dim3(256), 0,
                       static_cast<hipStream_t>(stream.native_handle()), static_cast<const uint16_t*>(src.dev_ptr),
                       static_cast<uint16_t*>(dst.dev_ptr), num_tokens, hidden, hc, num_taps, tap_idx, uint32_t(mode));
    return hip_err(hipGetLastError(), "launch_q4_capture_tap_bf16");
}

namespace {

std::atomic<int>      g_gated_rms_hadq_w14_override{-1};
std::atomic<uint64_t> g_gated_rms_hadq_w14_launches{0};

constexpr float kW4AmaxMax = 1.0e20f;

__device__ __forceinline__ void q4_w4_quant_scales(float amax, float& out_inv_s, float& out_scale) {
    const bool ok = kernels::ink_isfinite(amax) && (amax > 0.0f) && (amax <= kW4AmaxMax);
    out_inv_s     = ok ? (127.0f / amax) : 0.0f;
    out_scale     = (kernels::ink_isfinite(amax) && amax <= kW4AmaxMax) ? (amax / 127.0f) : 0.0f;
}

__device__ __forceinline__ int8_t q4_w4_quant_elem(float v, float inv_s) {
    int32_t q = static_cast<int32_t>(rintf(v * inv_s));
    q         = (q > 127) ? 127 : ((q < -127) ? -127 : q);
    return static_cast<int8_t>(q);
}

// [P16-W14] Fused Gated RMSNorm (group_size = 128, nv in {16, 32}) + WHT-128 + INT8 quantize directly into
// `DenseWs` (`a_i8`, `a_scale`, `done`), zero-`sum_a` (`codebook == 3` / `mul24` only — `sum_a` is never written):
//   - `kPack == true`  (T == 1): writes `k_exl3_w4a8_had_quant_m1<false>` pre-packed words for `gemv_m1_preq`.
//   - `kPack == false` (T >= 2): writes `k_exl3_w4a8_had_quant_nosum_reg` plain row-major words.
// 0-bit-diff vs `launch_gated_rmsnorm_bf16` + `launch_exl3_w4a8_preq`. LDS-only barrier (`g_inv = 0`), `PRIV = 0`.
template <uint32_t kHeadsPerWave, bool kPack>
__global__ __launch_bounds__(256, 2) void k_gated_rmsnorm_had_quant_w14(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ z, const uint16_t* __restrict__ w,
    const __half* __restrict__ suh_f16, int8_t* __restrict__ a_i8, float* __restrict__ a_scale,
    uint32_t* __restrict__ done, uint32_t T, float eps) {
    static_assert(kHeadsPerWave == 2u || kHeadsPerWave == 4u, "nv must be 16 or 32");
    __shared__ float s_wmax[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m    = blockIdx.x;
    if (done != nullptr && m == 0u) done[tid] = 0u;
    if (m >= T) return;

    constexpr uint32_t kNv = kHeadsPerWave * 8u;
    constexpr uint32_t kK  = kNv * 128u;

    float4 hr[kHeadsPerWave];
    float  am = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < kHeadsPerWave; ++c) {
        const uint32_t h    = wave + c * 8u;
        const uint64_t base = (static_cast<uint64_t>(m) * kNv + h) * 128u;

        // Exact `k_rmsnorm<uint16_t, uint16_t, 32u, true>` reduction order (`c = lane + k * 32`).
        float ss = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float v = bf2f(x[base + lane + k * 32u]);
            ss            = fmaf(v, v, ss);
        }
        ss            = wave32_sum(ss);
        const float r = 1.0f / sqrtf(ss / 128.0f + eps);

        uint16_t yb[4];
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t col = lane + k * 32u;
            const float    v   = bf2f(x[base + col]);
            const float    zz  = bf2f(z[base + col]);
            const float    sg  = 1.0f / (1.0f + expf(-zz));
            const float    o   = ((v * r) * bf2f(w[col])) * sg;
            yb[k]              = f2bf_rne(o);
        }

        // Transpose wave32 layout from {lane, lane+32, lane+64, lane+96} to {4*lane + 0..3} for WHT-128.
        const uint32_t p01  = static_cast<uint32_t>(yb[0]) | (static_cast<uint32_t>(yb[1]) << 16);
        const uint32_t p23  = static_cast<uint32_t>(yb[2]) | (static_cast<uint32_t>(yb[3]) << 16);
        const int      sb   = static_cast<int>((lane & 7u) * 4u);
        const uint32_t a0   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 0, 32));
        const uint32_t a1   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 1, 32));
        const uint32_t a2   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 2, 32));
        const uint32_t a3   = static_cast<uint32_t>(__shfl(static_cast<int>(p01), sb + 3, 32));
        const uint32_t b0   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 0, 32));
        const uint32_t b1   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 1, 32));
        const uint32_t b2   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 2, 32));
        const uint32_t b3   = static_cast<uint32_t>(__shfl(static_cast<int>(p23), sb + 3, 32));
        const bool     hi_q = (lane & 16u) != 0u;
        const uint32_t sh   = (lane & 8u) ? 16u : 0u;
        const float4   xv   = make_float4(
            bf2f(static_cast<uint16_t>(((hi_q ? b0 : a0) >> sh) & 0xFFFFu)),
            bf2f(static_cast<uint16_t>(((hi_q ? b1 : a1) >> sh) & 0xFFFFu)),
            bf2f(static_cast<uint16_t>(((hi_q ? b2 : a2) >> sh) & 0xFFFFu)),
            bf2f(static_cast<uint16_t>(((hi_q ? b3 : a3) >> sh) & 0xFFFFu)));

        const uint32_t c4 = h * 128u + lane * 4u;
        const float4   sv = kernels::exl3_dev::ld_f16x4(suh_f16 + c4);
        hr[c]             = kernels::exl3_dev::had128_sg(make_float4(xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w), lane);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(hr[c].x), fabsf(hr[c].y)), fmaxf(fabsf(hr[c].z), fabsf(hr[c].w))));
    }

    if (!kernels::ink_isfinite(am)) am = __builtin_inff();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
    if (lane == 0u) s_wmax[wave] = am;
    q4_lds_barrier();

    float ram = s_wmax[0];
#pragma unroll
    for (uint32_t ww = 1u; ww < 8u; ++ww) ram = fmaxf(ram, s_wmax[ww]);
    float inv_s = 0.0f;
    float sc    = 0.0f;
    q4_w4_quant_scales(ram, inv_s, sc);

    uint32_t* const dst_u32 = reinterpret_cast<uint32_t*>(a_i8 + static_cast<uint64_t>(m) * kK);
#pragma unroll
    for (uint32_t c = 0u; c < kHeadsPerWave; ++c) {
        const uint32_t h  = wave + c * 8u;
        const int8_t   q0 = q4_w4_quant_elem(hr[c].x, inv_s);
        const int8_t   q1 = q4_w4_quant_elem(hr[c].y, inv_s);
        const int8_t   q2 = q4_w4_quant_elem(hr[c].z, inv_s);
        const int8_t   q3 = q4_w4_quant_elem(hr[c].w, inv_s);
        const uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        if constexpr (kPack) {
            const uint32_t rk    = lane & 3u;
            const uint32_t other = static_cast<uint32_t>(__shfl_xor(static_cast<int>(pk), 2, 32));
            if (rk < 2u) {
                const uint32_t kt                = h * 8u + (lane >> 2);
                dst_u32[kt * 4u + rk * 2u]       = (pk & 0xFFFFu) | ((other & 0xFFFFu) << 16);
                dst_u32[kt * 4u + rk * 2u + 1u]  = (pk >> 16) | (other & 0xFFFF0000u);
            }
        } else {
            dst_u32[h * 32u + lane] = pk;
        }
    }
    if (tid == 0u) a_scale[m] = sc;
}

} // namespace

void q4_gated_rms_hadq_set_w14_override_for_test(int mode) {
    g_gated_rms_hadq_w14_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gated_rms_hadq_w14_enabled() noexcept {
    const int ov = g_gated_rms_hadq_w14_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GATED_RMS_HADQ_W14");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

uint64_t q4_gated_rms_hadq_w14_launches_for_test() noexcept {
    return g_gated_rms_hadq_w14_launches.load(std::memory_order_relaxed);
}

Status launch_gated_rmsnorm_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                          const DeviceView& w, const DeviceView& suh_f16, const DeviceView& dense_ws,
                                          uint32_t T, uint32_t nv, float eps, uint64_t a_i8_off, uint64_t a_scale_off,
                                          uint64_t done_off, uint64_t done_bytes) {
    if (T == 0u) return Status::Ok();
    if (nv != 16u && nv != 32u) return bad("gated_rmsnorm_had_quant_w14: nv must be 16 or 32");
    const uint32_t K          = nv * kQ4GdnHeadDim;
    const uint64_t bf16_bytes = uint64_t(T) * K * 2u;
    if (!fits(x, bf16_bytes) || !fits(z, bf16_bytes)) return bad("gated_rmsnorm_had_quant_w14: x/z too small");
    if (!fits(w, uint64_t(kQ4GdnHeadDim) * 2u)) return bad("gated_rmsnorm_had_quant_w14: w too small");
    if (!fits(suh_f16, uint64_t(K) * 2u)) return bad("gated_rmsnorm_had_quant_w14: suh_f16 too small");
    if (dense_ws.dev_ptr == nullptr || (reinterpret_cast<uintptr_t>(dense_ws.dev_ptr) & 3u) != 0u) {
        return bad("gated_rmsnorm_had_quant_w14: dense_ws null or unaligned");
    }
    const uint64_t a_i8_bytes    = uint64_t(T) * K;
    const uint64_t a_scale_bytes = uint64_t(T) * 4u;
    if (done_off != 0u || done_bytes != 1024u || dense_ws.size < 1024u) {
        return bad("gated_rmsnorm_had_quant_w14: requires done_off == 0 && done_bytes == 1024");
    }
    if (a_i8_off < 1024u || (a_i8_off & 3u) != 0u || a_i8_off > dense_ws.size ||
        a_i8_bytes > dense_ws.size - a_i8_off) {
        return bad("gated_rmsnorm_had_quant_w14: a_i8 slice out of range");
    }
    if (a_scale_off < 1024u || (a_scale_off & 3u) != 0u || a_scale_off > dense_ws.size ||
        a_scale_bytes > dense_ws.size - a_scale_off) {
        return bad("gated_rmsnorm_had_quant_w14: a_scale slice out of range");
    }
    if (a_i8_off < a_scale_off + a_scale_bytes && a_scale_off < a_i8_off + a_i8_bytes) {
        return bad("gated_rmsnorm_had_quant_w14: a_i8 and a_scale slices overlap");
    }

    auto* const     ws_base = static_cast<uint8_t*>(dense_ws.dev_ptr);
    int8_t* const   a_i8    = reinterpret_cast<int8_t*>(ws_base + a_i8_off);
    float* const    a_scale = reinterpret_cast<float*>(ws_base + a_scale_off);
    uint32_t* const done    = reinterpret_cast<uint32_t*>(ws_base);
    const uint32_t  gq      = kernels::avoid_2048_wave_stall(T, 1u, 256u);
    const auto      st      = static_cast<hipStream_t>(stream.native_handle());
    const uint16_t* xp      = static_cast<const uint16_t*>(x.dev_ptr);
    const uint16_t* zp      = static_cast<const uint16_t*>(z.dev_ptr);
    const uint16_t* wp      = static_cast<const uint16_t*>(w.dev_ptr);
    const __half*   sp      = static_cast<const __half*>(suh_f16.dev_ptr);
    if (nv == 16u) {
        if (T == 1u) {
            hipLaunchKernelGGL((k_gated_rmsnorm_had_quant_w14<2u, true>), dim3(gq), dim3(256), 0, st, xp, zp, wp, sp,
                               a_i8, a_scale, done, T, eps);
        } else {
            hipLaunchKernelGGL((k_gated_rmsnorm_had_quant_w14<2u, false>), dim3(gq), dim3(256), 0, st, xp, zp, wp, sp,
                               a_i8, a_scale, done, T, eps);
        }
    } else {
        if (T == 1u) {
            hipLaunchKernelGGL((k_gated_rmsnorm_had_quant_w14<4u, true>), dim3(gq), dim3(256), 0, st, xp, zp, wp, sp,
                               a_i8, a_scale, done, T, eps);
        } else {
            hipLaunchKernelGGL((k_gated_rmsnorm_had_quant_w14<4u, false>), dim3(gq), dim3(256), 0, st, xp, zp, wp, sp,
                               a_i8, a_scale, done, T, eps);
        }
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_gated_rms_hadq_w14_launches.fetch_add(1u, std::memory_order_relaxed);
    return hip_err(err, "launch_gated_rmsnorm_had_quant_w14");
}

// ---------------------------------------------------------------------------------------------------------------------
// [P17-W4] Fused GDN Gated RMSNorm (group_size = 128, nv in {16, 32}) + FITQ `R_in` (rot_in = 2048) + A8 quantize.
// 0-bit-diff (a8 / amax / sum_a) vs `launch_gated_rmsnorm_bf16` -> `launch_fitq_rotate_quant_a8(K = nv * 128, rot_in = 2048)`
// (`k_fitq_rotate_quant_a8_fast2048<K / 2048>`): wave `w` normalizes heads {2w, 2w+1} of every 2048-block with the exact
// `k_rmsnorm<.., 32u, true>` math, stages the BF16-rounded result in LDS, then runs the fast2048 body verbatim.
// ---------------------------------------------------------------------------------------------------------------------
void q4_set_gdn_rms_fitq_p17_override_for_test(int mode);
bool q4_gdn_rms_fitq_p17_enabled() noexcept;
Status launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                                  const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                                  const DeviceView& a_i8_out, const DeviceView& amax_out,
                                                  const DeviceView& suma_out, uint32_t T, uint32_t nv, float eps);

namespace {

std::atomic<int> g_gdn_rms_fitq_p17_override{-1};

template <uint32_t NBLKS>
__global__ __launch_bounds__(256, 2) void k_gdn_gated_rms_fitq_quant_p17(
    const uint16_t* __restrict__ o, const uint16_t* __restrict__ z, const uint16_t* __restrict__ w,
    const uint32_t* __restrict__ sign_in_u32, int8_t* __restrict__ a_i8_out, float* __restrict__ amax_out,
    int32_t* __restrict__ sum_a_out, uint32_t T, float eps) {
    static_assert(NBLKS == 1u || NBLKS == 2u, "nv must be 16 or 32");
    const uint32_t row = blockIdx.x;
    if (row >= T) return;

    __shared__ float    s_buf[8][256];
    __shared__ uint16_t s_y[NBLKS][8][256] __attribute__((aligned(16)));
    __shared__ float    red_f[8];
    __shared__ int32_t  red_i[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t K = NBLKS * 2048u;
    constexpr float kInvSqrt2048 = 0.02209708691207961f; // 1.0f / sqrtf(2048.0f)
    int8_t* const   ar           = a_i8_out + static_cast<uint64_t>(row) * K;

    uint32_t sw_all[NBLKS];
#pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) sw_all[blk] = sign_in_u32[(blk * 64u) + wave * 8u + (lane >> 2)];

    float wv[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) wv[k] = bf2f(w[lane + k * 32u]);

    // Phase 1: Gated RMSNorm, exact `k_rmsnorm<uint16_t, uint16_t, 32u, true>` math, one wave32 per head.
#pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t h    = blk * 16u + wave * 2u + p;
            const uint64_t base = static_cast<uint64_t>(row) * K + static_cast<uint64_t>(h) * 128u;
            float          ss   = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const float v = bf2f(o[base + lane + k * 32u]);
                ss            = fmaf(v, v, ss);
            }
            ss            = wave32_sum(ss);
            const float r = 1.0f / sqrtf(ss / 128.0f + eps);
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t col = lane + k * 32u;
                const float    v   = bf2f(o[base + col]);
                const float    zz  = bf2f(z[base + col]);
                const float    sg  = 1.0f / (1.0f + expf(-zz));
                const float    yv  = ((v * r) * wv[k]) * sg;
                s_y[blk][wave][p * 128u + col] = f2bf_rne(yv);
            }
        }
    }
    q4_lds_barrier();

    // Phase 2: `k_fitq_rotate_quant_a8_fast2048<NBLKS>` verbatim (sign flip, 256-pt register WHT, 8-wave LDS exchange).
    float y[NBLKS][8];
    float lmax = 1e-8f;
#pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&s_y[blk][wave][lane * 8u]);
        float       v[8] = {bf2f(static_cast<uint16_t>(raw.x & 0xFFFFu)), bf2f(static_cast<uint16_t>(raw.x >> 16)),
                            bf2f(static_cast<uint16_t>(raw.y & 0xFFFFu)), bf2f(static_cast<uint16_t>(raw.y >> 16)),
                            bf2f(static_cast<uint16_t>(raw.z & 0xFFFFu)), bf2f(static_cast<uint16_t>(raw.z >> 16)),
                            bf2f(static_cast<uint16_t>(raw.w & 0xFFFFu)), bf2f(static_cast<uint16_t>(raw.w >> 16))};
        const uint32_t sw = sw_all[blk] >> ((lane & 3u) << 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((sw >> j) & 1u) v[j] = -v[j];
        }
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = a + b; v[j + 1] = a - b;
        }
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[j], b0 = v[j + 2], a1 = v[j + 1], b1 = v[j + 3];
            v[j] = a0 + b0; v[j + 2] = a0 - b0;
            v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = v[j + 4];
            v[j] = a + b; v[j + 4] = a - b;
        }
#pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool hi = (lane & mask) != 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float b = __shfl_xor(v[j], static_cast<int>(mask));
                v[j] = hi ? (b - v[j]) : (v[j] + b);
            }
        }
        float* dst_s = &s_buf[wave][lane * 8u];
#pragma unroll
        for (int j = 0; j < 8; ++j) dst_s[j] = v[j];
        q4_lds_barrier();

        const float x0 = s_buf[0][tid], x1 = s_buf[1][tid], x2 = s_buf[2][tid], x3 = s_buf[3][tid];
        const float x4 = s_buf[4][tid], x5 = s_buf[5][tid], x6 = s_buf[6][tid], x7 = s_buf[7][tid];
        const float a0 = x0 + x1, a1 = x0 - x1;
        const float a2 = x2 + x3, a3 = x2 - x3;
        const float a4 = x4 + x5, a5 = x4 - x5;
        const float a6 = x6 + x7, a7 = x6 - x7;
        const float b0 = a0 + a2, b2 = a0 - a2;
        const float b1 = a1 + a3, b3 = a1 - a3;
        const float b4 = a4 + a6, b6 = a4 - a6;
        const float b5 = a5 + a7, b7 = a5 - a7;
        y[blk][0] = (b0 + b4) * kInvSqrt2048;
        y[blk][1] = (b1 + b5) * kInvSqrt2048;
        y[blk][2] = (b2 + b6) * kInvSqrt2048;
        y[blk][3] = (b3 + b7) * kInvSqrt2048;
        y[blk][4] = (b0 - b4) * kInvSqrt2048;
        y[blk][5] = (b1 - b5) * kInvSqrt2048;
        y[blk][6] = (b2 - b6) * kInvSqrt2048;
        y[blk][7] = (b3 - b7) * kInvSqrt2048;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) lmax = fmaxf(lmax, fabsf(y[blk][sb]));
        if constexpr (NBLKS > 1u) {
            if (blk + 1u < NBLKS) q4_lds_barrier();
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    q4_lds_barrier();

    float amax = red_f[0];
#pragma unroll
    for (uint32_t ww = 1u; ww < 8u; ++ww) amax = fmaxf(amax, red_f[ww]);
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
#pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
        int8_t* dst = ar + blk * 2048u;
#pragma unroll
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            int32_t qi = static_cast<int32_t>(rintf(y[blk][sb] * inv_s));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            lsum += qi;
            dst[sb * 256u + tid] = static_cast<int8_t>(qi);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
    q4_lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
#pragma unroll
        for (uint32_t ww = 0u; ww < 8u; ++ww) sum_a += red_i[ww];
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

} // namespace

void q4_set_gdn_rms_fitq_p17_override_for_test(int mode) {
    g_gdn_rms_fitq_p17_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gdn_rms_fitq_p17_enabled() noexcept {
    const int ov = g_gdn_rms_fitq_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_RMS_FITQ_P17");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

Status launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                                  const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                                  const DeviceView& a_i8_out, const DeviceView& amax_out,
                                                  const DeviceView& suma_out, uint32_t T, uint32_t nv, float eps) {
    if (T == 0u) return Status::Ok();
    if (nv != 16u && nv != 32u) return bad("gdn_rms_fitq_p17: nv must be 16 or 32");
    if (!(eps > 0.0f)) return bad("gdn_rms_fitq_p17: eps must be > 0");
    const uint32_t K          = nv * kQ4GdnHeadDim;
    const uint64_t bf16_bytes = uint64_t(T) * K * 2u;
    if (!fits(o, bf16_bytes) || !fits(z, bf16_bytes)) return bad("gdn_rms_fitq_p17: o/z too small");
    if (!fits(norm_w, uint64_t(kQ4GdnHeadDim) * 2u)) return bad("gdn_rms_fitq_p17: norm_w too small");
    if (!fits(sign_in_u32, uint64_t(K / 32u) * 4u)) return bad("gdn_rms_fitq_p17: sign_in too small");
    if (!fits(a_i8_out, uint64_t(T) * K)) return bad("gdn_rms_fitq_p17: a_i8_out too small");
    if (!fits(amax_out, uint64_t(T) * 4u) || !fits(suma_out, uint64_t(T) * 4u)) {
        return bad("gdn_rms_fitq_p17: amax/suma too small");
    }
    auto misaligned = [](const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) != 0u; };
    if (misaligned(o, 16u) || misaligned(z, 16u) || misaligned(norm_w, 16u) || misaligned(a_i8_out, 16u)) {
        return bad("gdn_rms_fitq_p17: o/z/norm_w/a_i8_out must be 16-byte aligned");
    }
    if (misaligned(sign_in_u32, 4u) || misaligned(amax_out, 4u) || misaligned(suma_out, 4u)) {
        return bad("gdn_rms_fitq_p17: sign_in/amax/suma must be 4-byte aligned");
    }
    const auto      st = static_cast<hipStream_t>(stream.native_handle());
    const uint16_t* op = static_cast<const uint16_t*>(o.dev_ptr);
    const uint16_t* zp = static_cast<const uint16_t*>(z.dev_ptr);
    const uint16_t* wp = static_cast<const uint16_t*>(norm_w.dev_ptr);
    const uint32_t* sp = static_cast<const uint32_t*>(sign_in_u32.dev_ptr);
    int8_t* const   ap = static_cast<int8_t*>(a_i8_out.dev_ptr);
    float* const    mp = static_cast<float*>(amax_out.dev_ptr);
    int32_t* const  up = static_cast<int32_t*>(suma_out.dev_ptr);
    if (nv == 16u) {
        hipLaunchKernelGGL((k_gdn_gated_rms_fitq_quant_p17<1u>), dim3(T), dim3(256), 0, st, op, zp, wp, sp, ap, mp, up, T, eps);
    } else {
        hipLaunchKernelGGL((k_gdn_gated_rms_fitq_quant_p17<2u>), dim3(T), dim3(256), 0, st, op, zp, wp, sp, ap, mp, up, T, eps);
    }
    return hip_err(hipGetLastError(), "launch_q4_gdn_gated_rmsnorm_fitq_quant_p17");
}

namespace {

// FITQ 2.0 fused GDN gated RMSNorm + `rot_in == 128` block-128 dynamic A8 quantization (`kQ4GdnHeadDim == 128`).
// Each GDN head IS one exact 128-element rotation & A8 block! 0-bit-diff vs `launch_gated_rmsnorm_bf16` +
// `launch_fitq2_rotate_quant_a8_b128` (`k_fitq2_rotate_quant_a8_b128_fast128`).
template <uint32_t NV>
__global__ __launch_bounds__(256, 4) void k_gdn_gated_rms_fitq2_quant(
    const uint16_t* __restrict__ o, const uint16_t* __restrict__ z, const uint16_t* __restrict__ w,
    const uint32_t* __restrict__ sign_in_u32, int8_t* __restrict__ a_i8_out, float* __restrict__ scale_blk_out,
    float* __restrict__ wsuma_out, uint32_t T, float eps) {
    static_assert(NV == 16u || NV == 32u, "nv must be 16 or 32");
    const uint32_t row = blockIdx.x;
    if (row >= T) return;

    __shared__ uint16_t s_head[8][128] __attribute__((aligned(16)));
    __shared__ float    s_wsuma[NV];

    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    constexpr uint32_t K    = NV * 128u;
    const float    inv_s128 = 1.0f / sqrtf(128.0f);

    float wv[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) wv[k] = bf2f(w[lane + k * 32u]);

    int8_t* const ar       = a_i8_out + static_cast<uint64_t>(row) * K;
    float* const  sc_row   = scale_blk_out + static_cast<uint64_t>(row) * NV;

    for (uint32_t h = wave; h < NV; h += 8u) {
        const uint64_t base = static_cast<uint64_t>(row) * K + static_cast<uint64_t>(h) * 128u;
        // 1. Exact `k_rmsnorm<uint16_t, uint16_t, 32u, true>` gated RMSNorm (identical lane order).
        float ss = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float v = bf2f(o[base + lane + k * 32u]);
            ss            = fmaf(v, v, ss);
        }
        ss            = wave32_sum(ss);
        const float r = 1.0f / sqrtf(ss / 128.0f + eps);
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t col = lane + k * 32u;
            const float    v   = bf2f(o[base + col]);
            const float    zz  = bf2f(z[base + col]);
            const float    sg  = 1.0f / (1.0f + expf(-zz));
            const float    yv  = ((v * r) * wv[k]) * sg;
            s_head[wave][col]  = f2bf_rne(yv);
        }
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
        asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
        // 2. Exact `fitq2_rot128_quant_b128_row` wave32 body verbatim.
        const uint2 raw = reinterpret_cast<const uint2*>(s_head[wave])[lane];
        float       v0  = bf2f(static_cast<uint16_t>(raw.x & 0xFFFFu));
        float       v1  = bf2f(static_cast<uint16_t>(raw.x >> 16));
        float       v2  = bf2f(static_cast<uint16_t>(raw.y & 0xFFFFu));
        float       v3  = bf2f(static_cast<uint16_t>(raw.y >> 16));

        const uint32_t sw = sign_in_u32[h * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        if (sw & 1u) v0 = -v0;
        if (sw & 2u) v1 = -v1;
        if (sw & 4u) v2 = -v2;
        if (sw & 8u) v3 = -v3;

        {
            const float t0 = v0 + v1, t1 = v0 - v1;
            const float t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        {
            const float t0 = v0 + v2, t2 = v0 - v2;
            const float t1 = v1 + v3, t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
#pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool  hi = (lane & mask) != 0u;
            const float b0 = __shfl_xor(v0, static_cast<int>(mask));
            const float b1 = __shfl_xor(v1, static_cast<int>(mask));
            const float b2 = __shfl_xor(v2, static_cast<int>(mask));
            const float b3 = __shfl_xor(v3, static_cast<int>(mask));
            v0 = hi ? (b0 - v0) : (v0 + b0);
            v1 = hi ? (b1 - v1) : (v1 + b1);
            v2 = hi ? (b2 - v2) : (v2 + b2);
            v3 = hi ? (b3 - v3) : (v3 + b3);
        }

        v0 *= inv_s128;
        v1 *= inv_s128;
        v2 *= inv_s128;
        v3 *= inv_s128;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax       = fmaxf(amax, 1e-8f);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));

        const float s_inv = 127.0f / amax;
        const float sc    = amax / 127.0f;

        int32_t q0 = static_cast<int32_t>(rintf(v0 * s_inv));
        int32_t q1 = static_cast<int32_t>(rintf(v1 * s_inv));
        int32_t q2 = static_cast<int32_t>(rintf(v2 * s_inv));
        int32_t q3 = static_cast<int32_t>(rintf(v3 * s_inv));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
        if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;

        const uint32_t packed = (static_cast<uint32_t>(q0 & 0xFF)) |
                                (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                (static_cast<uint32_t>(q3 & 0xFF) << 24);
        reinterpret_cast<uint32_t*>(ar + h * 128u)[lane] = packed;

        int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
        if (lane == 0u) {
            sc_row[h]  = sc;
            s_wsuma[h] = sc * static_cast<float>(lsum);
        }
    }
    q4_lds_barrier();

    if (tid == 0u) {
        float wsuma = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < NV; ++h) wsuma += s_wsuma[h];
        wsuma_out[row] = wsuma;
    }
}

} // namespace

Status launch_q4_gdn_gated_rmsnorm_fitq2_quant(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                               const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                               const DeviceView& a_i8_out, const DeviceView& scale_blk_out,
                                               const DeviceView& wsuma_out, uint32_t T, uint32_t nv, float eps) {
    if (T == 0u) return Status::Ok();
    if (nv != 16u && nv != 32u) return bad("gdn_rms_fitq2: nv must be 16 or 32");
    if (!(eps > 0.0f)) return bad("gdn_rms_fitq2: eps must be > 0");
    const uint32_t K          = nv * kQ4GdnHeadDim;
    const uint64_t bf16_bytes = uint64_t(T) * K * 2u;
    if (!fits(o, bf16_bytes) || !fits(z, bf16_bytes)) return bad("gdn_rms_fitq2: o/z too small");
    if (!fits(norm_w, uint64_t(kQ4GdnHeadDim) * 2u)) return bad("gdn_rms_fitq2: norm_w too small");
    if (!fits(sign_in_u32, uint64_t(K / 32u) * 4u)) return bad("gdn_rms_fitq2: sign_in too small");
    if (!fits(a_i8_out, uint64_t(T) * K)) return bad("gdn_rms_fitq2: a_i8_out too small");
    if (!fits(scale_blk_out, uint64_t(T) * nv * 4u) || !fits(wsuma_out, uint64_t(T) * 4u)) {
        return bad("gdn_rms_fitq2: scale_blk/wsuma too small");
    }
    auto misaligned = [](const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) != 0u; };
    if (misaligned(o, 16u) || misaligned(z, 16u) || misaligned(norm_w, 16u) || misaligned(a_i8_out, 16u)) {
        return bad("gdn_rms_fitq2: o/z/norm_w/a_i8_out must be 16-byte aligned");
    }
    if (misaligned(sign_in_u32, 4u) || misaligned(scale_blk_out, 4u) || misaligned(wsuma_out, 4u)) {
        return bad("gdn_rms_fitq2: sign_in/scale_blk/wsuma must be 4-byte aligned");
    }
    const auto      st = static_cast<hipStream_t>(stream.native_handle());
    const uint16_t* op = static_cast<const uint16_t*>(o.dev_ptr);
    const uint16_t* zp = static_cast<const uint16_t*>(z.dev_ptr);
    const uint16_t* wp = static_cast<const uint16_t*>(norm_w.dev_ptr);
    const uint32_t* sp = static_cast<const uint32_t*>(sign_in_u32.dev_ptr);
    int8_t* const   ap = static_cast<int8_t*>(a_i8_out.dev_ptr);
    float* const    sc = static_cast<float*>(scale_blk_out.dev_ptr);
    float* const    ws = static_cast<float*>(wsuma_out.dev_ptr);
    if (nv == 16u) {
        hipLaunchKernelGGL((k_gdn_gated_rms_fitq2_quant<16u>), dim3(T), dim3(256), 0, st, op, zp, wp, sp, ap, sc, ws, T, eps);
    } else {
        hipLaunchKernelGGL((k_gdn_gated_rms_fitq2_quant<32u>), dim3(T), dim3(256), 0, st, op, zp, wp, sp, ap, sc, ws, T, eps);
    }
    return hip_err(hipGetLastError(), "launch_q4_gdn_gated_rmsnorm_fitq2_quant");
}

} // namespace magneto::qwen4
