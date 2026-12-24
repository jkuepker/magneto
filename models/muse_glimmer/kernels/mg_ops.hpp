#pragma once

// models/muse_glimmer/kernels/mg_ops.hpp — Pure-C++20 host launcher declarations for
// Muse-Glimmer-1.5-30B-NVFP4 AMD RDNA 4 (gfx1201, wave32) IEEE-strict HIP kernels.
// Zero `<hip/hip_runtime.h>` leakage; implementations live in `mg_ops.hip`.

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::muse_glimmer {

// Weightless RMSNorm on BF16 rows: out[r, i] = bf16((x[r, i] / sqrt(mean(x^2) + eps)) * scale).
Status launch_mg_rmsnorm_noscale(HipStream& stream, DeviceView x_bf16, DeviceView out_bf16,
                                 uint32_t rows, uint32_t cols, float eps, float scale);

// Centered RMSNorm on BF16 rows: out[r, i] = bf16((x[r, i] / sqrt(mean(x^2) + eps)) * (1.0f + w[i])).
// Pass eps=1e-5 for input/pre-FFN norm, eps=1e-8 for post-attn/post-FFN norm.
Status launch_mg_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps);

// Residual add + Centered RMSNorm (fused FP32 add before BF16 RNE store):
// h[r, i] = bf16(f32(h[r, i]) + (f32(x[r, i]) / sqrt(mean(x^2) + eps)) * (1.0f + f32(w[i]))).
Status launch_mg_residual_centered_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                           DeviceView h_bf16, uint32_t rows, uint32_t cols, float eps);

// Standard RMSNorm on BF16 rows: out[r, i] = bf16((x[r, i] / sqrt(mean(x^2) + eps)) * w[i]) (final norm).
Status launch_mg_standard_rmsnorm(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t cols, float eps);

// Fused weightless QK RMSNorm (with optional qk_scale_factor on Q) + conditional NeoX RoPE (SWA layers only).
Status launch_mg_qk_norm_rope(HipStream& stream, DeviceView x_bf16, uint32_t rows, uint32_t num_heads,
                              uint32_t head_dim, uint32_t pos0, float eps, float qk_scale,
                              float rope_theta, bool apply_rope);

// Gated attention output: out[i] = bf16(f32(attn[i]) * sigmoid(f32(gate[i]))).
Status launch_mg_gated_sigmoid_mul(HipStream& stream, DeviceView attn_bf16, DeviceView gate_bf16,
                                   DeviceView out_bf16, uint32_t count);

// SwiGLU activation: out[i] = bf16(silu(f32(gate[i])) * f32(up[i])).
Status launch_mg_swiglu(HipStream& stream, DeviceView gate_bf16, DeviceView up_bf16,
                        DeviceView out_bf16, uint32_t count);

// Final logit scaling + softcap on F32 logits: out[i] = softcap * tanh(logits[i] * output_multiplier / softcap).
Status launch_mg_logit_softcap(HipStream& stream, DeviceView logits_f32, DeviceView out_f32,
                               uint32_t count, float output_multiplier, float softcap);

// Direct-multiplier ModelOpt NVFP4_G16 decode GEMV (BF16 activation x[M, K], U8 weight[N, K/2],
// F8_E4M3FN block_scale[N, K/16], F32 scalar weight_scale_2 -> BF16 or F32 output[M, N]).
// NOTE: `weight_scale_2` is multiplied directly (no `/ 2688` divisor!).
Status launch_mg_nvfp4_gemv(HipStream& stream, DeviceView x_bf16, DeviceView weight_u8,
                            DeviceView block_scale_f8, float weight_scale_2, DeviceView out_buf,
                            uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32);

} // namespace magneto::muse_glimmer
