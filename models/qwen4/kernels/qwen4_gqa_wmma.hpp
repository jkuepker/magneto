#pragma once

// models/qwen4/kernels/qwen4_gqa_wmma.hpp — public test / tuning hooks of the fast-math Class F GQA TU
// (`qwen4_gqa_wmma.hip`). Pure C++20 (no HIP headers): safe to include from host-only test TUs.

#include <cstdint>

namespace magneto::qwen4 {

// ---- [P30W2] MAGNETO_Q4_PF_QSA_P30W2 (default 1; exactly "0" disables, env read once and cached) ------------------------------
// In the W15 / W17 / P23 slot of the grouped sparse QSA prefill (reached when P20 / P21 / BQ4_P24 / P27 do not take it), with
// nq == 8 * nkv and sel / sel_count != nullptr, P30W2 issues TWO launches (disjoint tokens, host-shape grids => HipGraph-invariant):
//   * k_gqa_sparse_wmma_grouped_p23<.., kDenseOnly = true>: exact-dense 16-token chunks (pos <= 2050, full lists), bit-identical
//     to P23 -- the QSA exact-dense (<= 2051 tokens) output is unchanged;
//   * k_gqa_sparse_wmma_bq8_p30w2: sparse chunks as two 8-token blocks whose exact, deduplicated, ascending key union is built in
//     parallel through an LDS position bitmap (one token-mask byte per key position, ds_or scatter, ballot / popcount tile
//     compaction) instead of the serial wave-0 merge; BF16 WMMA (v_wmma_f32_16x16x16_bf16) + FP32 accumulation only, FP32 online
//     softmax (log2 domain), never FP8 attention math (FP8 / INT8 KV is dequantized to BF16 at staging).
// override: -1 = env / default (unpinned production dispatch only: yields to any pinned 7b / W10 / W12 / W15 / W17 / P20 / P21 /
// BQ4_P24 / P23 / P27 test override), 0 = off (P23 / W15 / W17 exactly as before), > 0 = on wherever the slot is reached and the
// geometry fits. Host-side only: must not flip while a graph of the attention is alive. The counter counts enqueue pairs /
// captures (never replays); the W15 (and W17) slot counters keep counting the slot.
void     qwen4_gqa_set_pf_qsa_p30w2_override_for_test(int mode);
int      qwen4_gqa_get_pf_qsa_p30w2_override_for_test();
bool     qwen4_gqa_pf_qsa_p30w2_env_enabled_for_test();
uint64_t qwen4_gqa_pf_qsa_p30w2_launches_for_test();
void     qwen4_gqa_reset_pf_qsa_p30w2_launches_for_test();

} // namespace magneto::qwen4
