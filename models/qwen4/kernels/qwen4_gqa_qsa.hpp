#pragma once

// models/qwen4/kernels/qwen4_gqa_qsa.hpp — public knob / test hooks of the IEEE-strict GQA / QSA TU (`qwen4_gqa_qsa.hip`) that are not
// part of qwen4_kernels.hpp. Pure C++20 (no HIP headers).
//
// ---- [P29-W6] MAGNETO_Q4_GQA_QSA_T16_P29W6 --------------------------------------------------------------------------------------------
// (default 0, opt-in: non-empty and != "0" enables; off = the pre-P29W6 dispatch byte for byte; env read ONCE, the test override wins).
// Pruned to opt-in after A/B (#19894).
// With the DFlash COPY_HYB = 2 (COPY6) policy ~60% of the 3.2bpw-moe34 decode / verify steps run at T = 16, which used to be the W12 prefill
// threshold (kW12MinT = 16): the QSA score + select tail (qsa_score_select_tail, shared by launch_qsa_index_and_select_ex and
// launch_qsa_score_select_p18) took k_qsa_score_w12 + k_qsa_select_opt (2 launches) instead of the 1-launch P22 decode fusion
// k_qsa_score_select_fused_p22 (MAGNETO_Q4_GQA_DECODE_FUSE_P22, T <= kGqaDecodeFuseP22MaxTokens = 16). With this knob on, whenever the
// fused P22 tail applies (QSA_7B_OPT on, DECODE_FUSE_P22 on, 1 <= T <= 16, max ctx > 2051) a T == 16 call runs the fused kernel
// (kW12MinT is effectively 17 there); T >= 17 keeps W12 and T < 16 is unchanged.
// k_qsa_score_select_fused_p22 is row-local and T-agnostic (grid.y = stall-padded T rows, padding rows exit; one arrival word per row,
// g_q4_qsa_arrive_p22[16]; the select of row t uses that row's own s_keys[kSelLdsCap] LDS block), its scores are k_qsa_score_opt's bits
// (== k_qsa_score_w12's, pinned by the P16-W12 suite) and its select is k_qsa_select_opt's row => scores / sel_idx / sel_count 0-bit-diff
// vs MAGNETO_Q4_GQA_QSA_T16_P29W6=0, rows_exact. PRIV = VSP = SSP = 0 and global_inv = 0 are the P22 kernel's (unchanged code).
// Precedence: an override >= 0 is final; with the override at -1 the knob yields (off) whenever the W12 test override
// (qsa_set_w12_override_for_test) is pinned (>= 0), so the P16-W12 / P22-W2 suites keep their exact pre-P29W6 routes.
// Counter: k_qsa_score_select_fused_p22 enqueues at T >= 16 taken through this slot (host enqueue counts: a captured graph counts once;
// the P22 QSA counter qwen4_gqa_decode_fuse_p22_qsa_launches_for_test counts them as well). No device state: HipGraph-invariant.

#include <cstdint>

namespace magneto::qwen4 {

bool     qwen4_gqa_qsa_t16_p29w6_enabled() noexcept;                     // override / cached env (default 0; non-empty != "0" enables)
void     qwen4_gqa_set_qsa_t16_p29w6_override_for_test(int mode) noexcept; // -1 = env / default (off), 0 = off, other = on (stored 1)
int      qwen4_gqa_get_qsa_t16_p29w6_override_for_test() noexcept;
uint64_t qwen4_gqa_qsa_t16_p29w6_launches_for_test() noexcept;           // T >= 16 fused P22 enqueues through the P29W6 slot
void     qwen4_gqa_reset_qsa_t16_p29w6_launches_for_test() noexcept;

// ---- MAGNETO_Q4_QSA_CUTOFF_1PASS (default 1, "0" disables) ---------------------------------------------------------------------------
// 1-pass sampled QSA block top-k cutoff kernel (`k_qsa_select_cutoff`): for n_c > 2048 (ctx > 8192) and n_c <= 131072, samples
// min(n_c / 8, 4096) scores to pick a 4.5-sigma cutoff guess, compacts `key >= guess` in one 4x-unrolled wave32-ballot pass into
// LDS (cap 2048), runs exact 4-pass radix select + position-ordered bitmap compaction (0-bit-diff vs `k_qsa_select`), and falls back
// seamlessly to `qsa_select_opt_row` whenever `count < K || count > 2048 || n_c > 131072`. `L <= 2051` exact-dense invariant unchanged.
bool     qwen4_qsa_cutoff_1pass_enabled() noexcept;
void     qwen4_qsa_set_cutoff_1pass_override_for_test(int mode) noexcept;  // -1 = env/default (1), 0 = off, other = on (stored 1)
int      qwen4_qsa_get_cutoff_1pass_override_for_test() noexcept;
uint64_t qwen4_qsa_cutoff_1pass_launches_for_test() noexcept;
void     qwen4_qsa_reset_cutoff_1pass_launches_for_test() noexcept;

// Direct test launchers (return 0 on hipSuccess, else hipError_t int): compare `k_qsa_select_cutoff` against `k_qsa_select` directly.
int qwen4_launch_qsa_select_ref_for_test(void* stream, const void* tok_pos, const void* tok_slot, const void* scores,
                                         uint32_t max_groups, void* sel, void* sel_count, uint32_t T) noexcept;
int qwen4_launch_qsa_select_cutoff_for_test(void* stream, const void* tok_pos, const void* tok_slot, const void* scores,
                                            uint32_t max_groups, void* sel, void* sel_count, uint32_t T) noexcept;

} // namespace magneto::qwen4
