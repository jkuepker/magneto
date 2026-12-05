#pragma once

// kernels/dense_gemv.hpp — PURE C++20 (ZERO <hip/...>) ABI for the IEEE-strict BF16 dense GEMV launcher.
// Implemented in `dense_gemv.hip`; safe to include from any host TU (e.g. models/qwen4/src).

#include "magneto/format.hpp"

#include <cstdint>

namespace magneto {
namespace kernels {

// Dense GEMV launch parameters (passed by value to HIP kernels).
struct DenseGemvParams {
    uint32_t num_rows; // M
    uint32_t out_rows; // N
    uint32_t in_cols; // K
    uint32_t flags; // bit0: fuse_gate, bit1: x_a16, bit2: w_a16, bit3: g_a16,
                    // bit4: amax_per_row, bit5: scale_per_row
    uint32_t cand_cap; // >0 HeadScreen candidate gather
    float outer_denom; // 2688.0f for NVFP4
};

// y[m, n] = sum_k x[m, k] * w[n, k] in the fixed SIMT reduction order (per-row result independent of M).
void launch_dense_gemv_bf16(void* stream, const void* w_bf16, const void* x, const void* gate,
                            void* y, bool f32_out, const DenseGemvParams& p);

// BF16 WMMA twin (`BM = 16/32/64`, `K % 64 == 0`): same y = x @ w^T contract, accumulated through WMMA.
// Declared here for host TUs (previously only defined in dense_gemv.hip).
void launch_dense_wmma_bm16_bf16(void* stream, const void* w_bf16, const void* x, const void* gate,
                                 void* y, bool f32_out, const DenseGemvParams& p);

// Exact multi-row NVFP4 HeadScreen (`R = 1..16`): startup build + per-step greedy argmax pipeline.
// `exact_qk == QuantKind::None` selects dense BF16 exact rescore (identical SIMT reduction as
// `launch_dense_gemv_bf16`, ties -> lowest id, NaN never wins). `out_max_logits` receives F32 bit patterns.
uint64_t nvhs_workspace_bytes() noexcept;

void launch_nvhs_build(void* stream, QuantKind exact_qk, const void* exact_data, const void* exact_scales,
                       bool scale_per_row, void* out_nv_data, void* out_nv_scales, void* out_row_gs,
                       void* out_beta, uint32_t vocab_size, uint32_t hidden_size);

void launch_nvhs_multi_pipeline(void* stream, const void* hidden, const void* nv_data, const void* nv_scales,
                                const void* row_gs, const void* beta, QuantKind exact_qk, const void* exact_data,
                                const void* exact_scales, bool exact_scale_per_row, void* scratch_a_bits,
                                void* scratch_ws, void* out_argmax_ids, void* out_max_logits, uint32_t num_rows,
                                uint32_t vocab_size, uint32_t hidden_size, bool ignore_eos, int32_t eos_token_id,
                                bool force_exact_fallback);

inline constexpr uint32_t kNvhsMaxRowsHost = 16u;  // == kNvhsMaxRows in dense_gemv.hip

} // namespace kernels
} // namespace magneto
