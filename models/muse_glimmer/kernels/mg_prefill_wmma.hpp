#pragma once

// models/muse_glimmer/kernels/mg_prefill_wmma.hpp — Pure-C++20 host launcher declarations for
// Muse-Glimmer-1.5-30B-NVFP4 AMD RDNA 4 (gfx1201, wave32) fast-math BF16 WMMA prefill kernels:
//   - Fused NVFP4 W4A16 -> BF16 WMMA Prefill GEMM (`BM=64, BN=64, BK=64`)
//   - Online-Softmax BF16 WMMA FlashAttention Prefill (`BM=64, BN=32, Dh=128`, SWA + Full + fused sigmoid gate)
// Zero `<hip/hip_runtime.h>` leakage; implementations live in `mg_prefill_wmma.hip`.

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::muse_glimmer {

// Fused ModelOpt NVFP4_G16 prefill GEMM (`rows_m` activation rows x `[out_n, in_k]` NVFP4 weight):
//   x_bf16[rows_m, in_k] @ dequant(weight_u8, block_scale_f8, weight_scale_2)^T -> out_buf[rows_m, out_n]
// Uses hardware gfx1201 BF16 WMMA (16x16x16) with 4x weight reuse and 2x activation reuse per tile
// (zero VRAM dequantization round-trip). Direct `weight_scale_2` multiplication (no `/ 2688`).
Status launch_mg_nvfp4_prefill_wmma(HipStream& stream, DeviceView x_bf16, DeviceView weight_u8,
                                    DeviceView block_scale_f8, float weight_scale_2, DeviceView out_buf,
                                    uint32_t rows_m, uint32_t out_n, uint32_t in_k, bool out_is_f32);

// Online-softmax BF16 WMMA FlashAttention prefill + fused `sigmoid(gate)` output for `head_dim == 128`.
// For query row `r` (logical position `pos = pos0 + r`):
//   - Historical keys `kp < pos0` are read from `k_cache/v_cache` (`kp % cache_cap` if `!is_full`, else `kp`).
//   - Current-chunk keys `pos0 <= kp <= pos` are read from `k_step/v_step[kp - pos0]`.
//   - Causal mask: `kp <= pos`, and if `!is_full`, `pos - kp < sliding_window`.
// `head_group` (1 or 4, see `mg_c2r2_prefill_head_group`) = heads sharing one workgroup and its K / V tile.
Status launch_mg_gqa_prefill_wmma(HipStream& stream, DeviceView q_bf16, DeviceView gate_bf16,
                                  DeviceView k_step_bf16, DeviceView v_step_bf16,
                                  DeviceView k_cache_bf16, DeviceView v_cache_bf16,
                                  DeviceView out_bf16, uint32_t rows, uint32_t num_heads,
                                  uint32_t num_kv_heads, uint32_t head_dim, uint32_t pos0,
                                  uint32_t cache_cap, uint32_t sliding_window, bool is_full,
                                  uint32_t head_group = 1u);

// Per-row dynamic FP8 E4M3 quantization: q[r, i] = e4m3(x[r, i] * 448 / amax_r), scale[r] = amax_r / 448.
Status launch_mg_fp8_quant_rows(HipStream& stream, DeviceView x_bf16, DeviceView out_fp8, DeviceView out_scale_f32,
                                uint32_t rows, uint32_t cols);

// NVFP4 prefill GEMM over FP8 activations (`v_wmma_f32_16x16x16_fp8_fp8`). E2M1 weights map exactly to E4M3;
// the block-16 weight scale is applied per K=16 step in FP32. The activation quantization is lossy.
Status launch_mg_nvfp4_prefill_fp8_wmma(HipStream& stream, DeviceView x_fp8, DeviceView x_scale_f32,
                                        DeviceView weight_u8, DeviceView block_scale_f8, float weight_scale_2,
                                        DeviceView out_buf, uint32_t rows_m, uint32_t out_n, uint32_t in_k,
                                        bool out_is_f32);

} // namespace magneto::muse_glimmer
