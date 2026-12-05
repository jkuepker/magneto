#pragma once

// kernels/dense_gemv.hpp — PURE C++20 (ZERO <hip/...>) ABI for the IEEE-strict BF16 dense GEMV launcher.
// Implemented in `dense_gemv.hip`; safe to include from any host TU (e.g. models/qwen4/src).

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

} // namespace kernels
} // namespace magneto
