#pragma once

// models/qwen4/kernels/qwen4_moe_internal.hpp — private glue between the IEEE-strict MoE TU
// (`qwen4_moe_fp8.hip`: router, bucketing, Class X SIMT, combine, shared expert) and the fast-math Class F TU
// (`qwen4_moe_fp8_wmma.hip`: grouped BF16 WMMA with in-register FP8 weight dequant, gate/up and down). Pure C++20
// (no HIP headers); included only by those two `.hip` TUs.

#include "qwen4_kernels.hpp"

#include <cstdint>

namespace magneto::qwen4::detail {

// Raw device pointers of one <= kQ4MoeChunkTokens chunk (all carved from the routed workspace).
struct MoeClassFArgs {
    void*           stream = nullptr;     // hipStream_t
    const uint16_t* x      = nullptr;     // BF16 [tokens, H]
    const uint32_t* cnt    = nullptr;     // [256]
    const uint32_t* offs   = nullptr;     // [257]
    const uint32_t* sorted = nullptr;     // [pairs] pair ids grouped by expert
    const void*     tiles  = nullptr;     // uint2 {expert, m0} [max_tiles]
    const uint32_t* scal   = nullptr;     // [0] = n_active, [1] = num_tiles
    const uint8_t*  gate_w = nullptr;
    const float*    gate_s = nullptr;
    const uint8_t*  up_w   = nullptr;
    const float*    up_s   = nullptr;
    const uint8_t*  down_w = nullptr;
    const float*    down_s = nullptr;
    uint16_t*       mid    = nullptr;     // BF16 [pairs, I]
    float*          part   = nullptr;     // F32 [pairs, H] unweighted down output
    uint32_t        tokens = 0, topk = 0, hidden = 0, inter = 0, num_experts = 0;
};

// Runs gate/up WMMA -> down WMMA (exact BF16 activations). Enqueue-only, capturable (fixed upper-bound grids
// with a 1-instruction early exit on the device tile count).
Status moe_class_f_run(const MoeClassFArgs& a);

// (`moe_grid_avoid_stall` lives in qwen4_kernels.hpp, namespace detail.)

} // namespace magneto::qwen4::detail
