#pragma once

// models/qwen4/kernels/qwen4_gqa_internal.hpp — private glue between the IEEE-strict GQA/QSA TU
// (`qwen4_gqa_qsa.hip`: split-K Class X decode attention, QSA) and the fast-math Class F TU
// (`qwen4_gqa_wmma.hip`: BF16 WMMA FlashAttention prefill). Pure C++20 (no HIP headers); included only by those
// two `.hip` TUs.

#include "qwen4_kernels.hpp"

#include <cstdint>

namespace magneto::qwen4::detail {

// Query rows per Class F block (one WMMA column tile).
inline constexpr uint32_t kGqaWmmaRows = 16u;

struct GqaClassFArgs {
    void*           stream     = nullptr;  // hipStream_t
    const uint16_t* q          = nullptr;  // BF16 [T, nq, 256]
    const uint16_t* gate       = nullptr;  // BF16 [T, nq, 256]
    const uint8_t*  k_cache    = nullptr;
    const uint8_t*  v_cache    = nullptr;
    const int32_t*  page_table = nullptr;
    const int32_t*  tok_pos    = nullptr;
    const int32_t*  tok_slot   = nullptr;
    const int32_t*  cu_seqlens = nullptr;  // I32 [num_seqs + 1], cu_seqlens[num_seqs] == num_tokens
    uint16_t*       out        = nullptr;  // BF16 [T, nq, 256]
    uint64_t        page_stride = 0;
    uint32_t        max_pages = 0, page_tokens = 0;
    uint32_t        num_tokens = 0, num_seqs = 0, nq = 0, nkv = 0;
};

// Dense causal BF16 WMMA attention * sigmoid(gate). Enqueue-only, capturable (fixed upper-bound grid
// ceil(T / 16) + num_seqs chunk slots with a device-side early exit).
Status gqa_class_f_run(const GqaClassFArgs& a);

} // namespace magneto::qwen4::detail
