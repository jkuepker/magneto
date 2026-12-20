// models/qwen4/kernels/qwen4_ple.hip — Qwen4 per-layer n-gram embedding GPU path (`ple`, §3.4), gfx1201 wave32.
//
//   fp8_to_bf16      : e = bf16(e4m3fn(table bytes) * weight_scale)  (host-gathered rows)
//   gate_gv          : k = norm_key(key_proj e) , q = norm_query(h)  (zero-centered, per stream, BF16)
//                      g = sum(k q) / sqrt(H); g = sign(g) sqrt(max(|g|, 1e-6)); gv = sigmoid(g) v
//   dilated_conv_add : xn = norm_conv(gv); c = silu(depthwise causal conv1d(xn), K = 4, dilation 3);
//                      h = h + gv + c
//
// The conv runs one thread per (sequence, channel) over the sequence's tokens in order; the 9-row history
// window is a set of NAMED registers shifted each step (no indexed private array -> PRIV = 0) and is
// loaded from / stored to per-slot records BF16 [9, C] (oldest first). rows_exact: each token's output only
// depends on its own inputs and the history window, never on the batch shape. key_proj / value_proj run
// in hipBLASLt (qwen4_graph.cpp). The n-gram hash itself is host code (models/qwen4/src).

#include "qwen4_kernels.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::f2bf_rne;
using kernels::rA_f32;
using kernels::wave32_sum;

constexpr uint32_t kThreads = 256u;

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Exact OCP F8_E4M3FN -> FP32 (see qwen4_moe_fp8.hip): bias 7, E == 0 subnormal m * 2^-9, 0x7F/0xFF NaN.
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t u = b & 0x7Fu;
    if (u == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e == 0u) {
        const float mag = float(m) * 0.001953125f;
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + expf(-v)); }

// Deterministic 256-thread block sum (waves summed in ascending order); trailing barrier allows reuse.
__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = wave32_sum(v);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    q4_lds_barrier();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < kThreads / 32u; ++i) s += red[i];
    q4_lds_barrier();
    return s;
}

__global__ __launch_bounds__(256) void k_ple_fp8_to_bf16(const uint8_t* __restrict__ e8, uint16_t* __restrict__ out,
                                                         uint64_t n, float scale) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = f2bf_rne(fp8_e4m3fn_to_f32(e8[i]) * scale);
    }
}

// grid (hc, T), block 256: one (token, stream).
__global__ __launch_bounds__(kThreads) void k_ple_gate_gv(const uint16_t* __restrict__ kp,
                                                          const uint16_t* __restrict__ h,
                                                          const uint16_t* __restrict__ v,
                                                          const uint16_t* __restrict__ wk,
                                                          const uint16_t* __restrict__ wq,
                                                          uint16_t* __restrict__ gv,
                                                          uint32_t hidden, uint32_t hc, float eps) {
    __shared__ float red[kThreads / 32u];
    const uint32_t s    = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint64_t base = (uint64_t(t) * hc + s) * hidden;

    float ssk = 0.0f;
    float ssq = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden; c += kThreads) {
        const float a = bf2f(kp[base + c]);
        const float b = bf2f(h[base + c]);
        ssk = fmaf(a, a, ssk);
        ssq = fmaf(b, b, ssq);
    }
    ssk = block_sum256(ssk, red);
    ssq = block_sum256(ssq, red);
    const float rk = 1.0f / sqrtf(ssk / float(hidden) + eps);
    const float rq = 1.0f / sqrtf(ssq / float(hidden) + eps);

    float dot = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden; c += kThreads) {
        const float kn = rA_f32((bf2f(kp[base + c]) * rk) * (1.0f + bf2f(wk[s * hidden + c])));
        const float qn = rA_f32((bf2f(h[base + c]) * rq) * (1.0f + bf2f(wq[s * hidden + c])));
        dot = fmaf(kn, qn, dot);
    }
    dot = block_sum256(dot, red);

    const float g   = dot / sqrtf(float(hidden));
    const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    const float gs  = sgn * sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float sg  = sigmoid_f32(gs);
    const uint16_t* vr = v + uint64_t(t) * hidden;
    for (uint32_t c = threadIdx.x; c < hidden; c += kThreads) gv[base + c] = f2bf_rne(sg * bf2f(vr[c]));
}

// grid (ceil(C / 256), num_seqs), block 256: thread -> channel c of sequence s.
__global__ __launch_bounds__(256) void k_ple_conv_add(uint16_t* __restrict__ h, const uint16_t* __restrict__ gv,
                                                      const uint16_t* __restrict__ xn,
                                                      const uint16_t* __restrict__ conv_w,
                                                      uint16_t* state, uint64_t rec_elems,
                                                      const int32_t* __restrict__ cu_seqlens,
                                                      const int32_t* __restrict__ seq_in,
                                                      const int32_t* __restrict__ tok_out, uint32_t C) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C) return;
    const int32_t t0  = cu_seqlens[s];
    const int32_t t1  = cu_seqlens[s + 1u];
    const int32_t rin = seq_in[s];

    // History window x[t-9] .. x[t-1] (BF16 bits), oldest first.
    uint16_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u, h8 = 0u;
    if (rin >= 0) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems + c;
        h0 = sp[0u * C]; h1 = sp[1u * C]; h2 = sp[2u * C];
        h3 = sp[3u * C]; h4 = sp[4u * C]; h5 = sp[5u * C];
        h6 = sp[6u * C]; h7 = sp[7u * C]; h8 = sp[8u * C];
    }
    const float w0 = bf2f(conv_w[uint64_t(c) * 4u + 0u]);
    const float w1 = bf2f(conv_w[uint64_t(c) * 4u + 1u]);
    const float w2 = bf2f(conv_w[uint64_t(c) * 4u + 2u]);
    const float w3 = bf2f(conv_w[uint64_t(c) * 4u + 3u]);

    for (int32_t t = t0; t < t1; ++t) {
        const uint64_t i  = uint64_t(t) * C + c;
        const uint16_t xc = xn[i];
        // out[t] = w0 x[t-9] + w1 x[t-6] + w2 x[t-3] + w3 x[t]
        float a = w0 * bf2f(h0);
        a = fmaf(w1, bf2f(h3), a);
        a = fmaf(w2, bf2f(h6), a);
        a = fmaf(w3, bf2f(xc), a);
        const float cv = silu_f32(a);
        h[i] = f2bf_rne((bf2f(h[i]) + bf2f(gv[i])) + cv);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xc;
        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            uint16_t* op = state + uint64_t(ro) * rec_elems + c;
            op[0u * C] = h0; op[1u * C] = h1; op[2u * C] = h2;
            op[3u * C] = h3; op[4u * C] = h4; op[5u * C] = h5;
            op[6u * C] = h6; op[7u * C] = h7; op[8u * C] = h8;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_ple: ") + what); }

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

} // namespace

Status launch_ple_fp8_to_bf16(HipStream& stream, const DeviceView& e_fp8, const DeviceView& e_bf16,
                              uint64_t num_elems, float weight_scale) {
    if (num_elems == 0u) return Status::Ok();
    if (!fits(e_fp8, num_elems) || !fits(e_bf16, num_elems * 2u)) return bad("fp8_to_bf16 views too small");
    const uint64_t b      = (num_elems + 255u) / 256u;
    const uint32_t blocks = static_cast<uint32_t>(b < 8192u ? b : 8192u);
    const auto     st     = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_ple_fp8_to_bf16, dim3(blocks), dim3(256), 0, st,
                       static_cast<const uint8_t*>(e_fp8.dev_ptr), static_cast<uint16_t*>(e_bf16.dev_ptr),
                       num_elems, weight_scale);
    return hip_err(hipGetLastError(), "launch_ple_fp8_to_bf16");
}

Status launch_ple_gate_gv(HipStream& stream, const DeviceView& k_proj, const DeviceView& h,
                          const DeviceView& v, const DeviceView& norm_key_w, const DeviceView& norm_query_w,
                          const DeviceView& gv_out, uint32_t num_tokens, uint32_t hidden, uint32_t hc, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (hidden == 0u || hc == 0u) return bad("hidden / hc must be non-zero");
    if (num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    const uint64_t n = uint64_t(num_tokens) * hc * hidden;
    if (!fits(k_proj, n * 2u) || !fits(h, n * 2u) || !fits(gv_out, n * 2u)) return bad("k_proj/h/gv too small");
    if (!fits(v, uint64_t(num_tokens) * hidden * 2u)) return bad("v too small");
    const uint64_t wbytes = uint64_t(hc) * hidden * 2u; // norm_key / norm_query weights are [hc * H]
    if (!fits(norm_key_w, wbytes) || !fits(norm_query_w, wbytes)) {
        return bad("norm weights too small");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_ple_gate_gv, dim3(hc, num_tokens), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(k_proj.dev_ptr), static_cast<const uint16_t*>(h.dev_ptr),
                       static_cast<const uint16_t*>(v.dev_ptr), static_cast<const uint16_t*>(norm_key_w.dev_ptr),
                       static_cast<const uint16_t*>(norm_query_w.dev_ptr), static_cast<uint16_t*>(gv_out.dev_ptr),
                       hidden, hc, eps);
    return hip_err(hipGetLastError(), "launch_ple_gate_gv");
}

Status launch_ple_dilated_conv_add(HipStream& stream, const Q4Batch& batch, const DeviceView& h,
                                   const DeviceView& gv, const DeviceView& norm_conv_w, const DeviceView& conv_w,
                                   const SlotStateView& conv_state, const DeviceView& workspace,
                                   uint32_t hidden, uint32_t hc, float eps) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (hidden == 0u || hc == 0u) return bad("hidden / hc must be non-zero");
    if (batch.num_seqs == 0u || batch.num_seqs > 65535u) return bad("num_seqs must be in [1, 65535]");
    if (!fits(batch.cu_seqlens, uint64_t(batch.num_seqs + 1u) * 4u) ||
        !fits(batch.seq_state_in, uint64_t(batch.num_seqs) * 4u) ||
        !fits(batch.tok_state_out, uint64_t(batch.num_tokens) * 4u)) {
        return bad("batch descriptors too small");
    }
    const uint32_t C = hc * hidden;
    const uint64_t n = uint64_t(batch.num_tokens) * C;
    if (!fits(h, n * 2u) || !fits(gv, n * 2u)) return bad("h/gv too small");
    if (!fits(norm_conv_w, uint64_t(C) * 2u)) return bad("norm_conv_w too small");
    if (!fits(conv_w, uint64_t(C) * kQ4PleConvK * 2u)) return bad("conv_w too small");
    const uint64_t rec_bytes = uint64_t(kQ4PleConvHistory) * C * 2u;
    if (conv_state.base.dev_ptr == nullptr || conv_state.base.size < rec_bytes ||
        conv_state.stride_bytes < rec_bytes || (conv_state.stride_bytes % 2u) != 0u) {
        return bad("conv_state too small / bad stride");
    }
    if (!fits(workspace, ple_conv_workspace_bytes(batch.num_tokens, hidden, hc))) return bad("workspace too small");

    const DeviceView xn = workspace.slice(0, n * 2u);
    Status s = launch_zero_centered_rmsnorm_bf16(stream, gv, norm_conv_w, xn, batch.num_tokens * hc, hidden, eps,
                                              hc);
    if (!s.ok()) return s;
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_ple_conv_add, dim3((C + 255u) / 256u, batch.num_seqs), dim3(256), 0, st,
                       static_cast<uint16_t*>(h.dev_ptr), static_cast<const uint16_t*>(gv.dev_ptr),
                       static_cast<const uint16_t*>(xn.dev_ptr), static_cast<const uint16_t*>(conv_w.dev_ptr),
                       static_cast<uint16_t*>(conv_state.base.dev_ptr), conv_state.stride_bytes / 2u,
                       static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr),
                       static_cast<const int32_t*>(batch.seq_state_in.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_state_out.dev_ptr), C);
    return hip_err(hipGetLastError(), "launch_ple_dilated_conv_add");
}

} // namespace magneto::qwen4
