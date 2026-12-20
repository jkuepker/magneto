#pragma once

// models/qwen4/kernels/qwen4_gdn_wmma.hpp — public test / tuning hooks of the fast-math GDN chunk-64 WY prefill TU
// (`qwen4_gdn_wmma.hip`). Pure C++20 (no HIP headers): safe to include from host-only test TUs.

#include <cstdint>

namespace magneto::qwen4 {

// ---- [P30W2] MAGNETO_Q4_PF_GDN_BF16_P30W2 (default 1; exactly "0" disables, env read once and cached) --------------------------
// launch_gdn_chunk64_prefill, W17 slots of MAGNETO_Q4_GDN_FAST_PREFILL = 4 (the default):
//   * prep: k_gdn_chunk_prep_p30w2 instead of k_gdn_chunk_prep_w10<true> -- Step 1 (L_raw = K K^T, P_raw = Q K^T) on BF16 WMMA
//     (v_wmma_f32_16x16x16_bf16, (hi, lo) 3-term products, FP32 accumulation) with operands read straight from global memory;
//     gates, beta, exp, the (I - L)^-1 inverse (FP32) and W / U (wmma3) as k_gdn_chunk_prep_p27; same F32 W / U / P workspace;
//   * scan: k_gdn_chunk_scan<6, true, true, true, false, false, /*kP30=*/true> instead of scan<6, true, true, true> -- the holder's
//     Q S moves from pow2-scaled FP16 WMMA to BF16 wmma3 (every scan product is BF16 WMMA, FP32 accumulation); S stays FP32 in
//     registers and is bit-identical to scan<6, true, true, true> for the same W / U / P.
// override: -1 = env / default (unpinned production dispatch only: yields to any stage / W15 / W16 / W17 / P20 / P22 / P23 / P27
// test override), 0 = off (w10<true> / scan<6, t, t, t> exactly as before), 1 = prep + scan, 2 = prep only, 3 = scan only (other
// values > 0 normalize to 1). Host-side only: must not flip while a graph of the prefill is alive. Counters count enqueues /
// captures (never replays); the W17 prep / scan counters keep counting their slots.
void     qwen4_gdn_set_pf_bf16_p30w2_override_for_test(int mode);
int      qwen4_gdn_get_pf_bf16_p30w2_override_for_test() noexcept;
bool     qwen4_gdn_pf_bf16_p30w2_env_enabled_for_test() noexcept;
uint64_t qwen4_gdn_pf_bf16_p30w2_prep_launches_for_test() noexcept;
uint64_t qwen4_gdn_pf_bf16_p30w2_scan_launches_for_test() noexcept;
void     qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test() noexcept;

// ---- [P31] MAGNETO_Q4_PF_GDN_P31 ([P31 pruned] opt-in: unset / "0" = off, "1" both, "2" prep only, "3" scan only; read once) ------
// launch_gdn_chunk64_prefill, W17 slots of MAGNETO_Q4_GDN_FAST_PREFILL = 4 (the default), PRIV = 0 / LDS-only-barrier kernels only:
//   * prep: k_gdn_chunk_prep_p20<false> instead of k_gdn_chunk_prep_w10<true> -- Step 1's L_raw = K K^T stays w10's exact FP32 SIMT
//     (same fma4 chains / d_a term / fast-math-pinned element formula), so A = (I - L)^-1, W and U are BIT-identical to w10<true>;
//     only the output-only P_raw = Q K^T moves to 3-term (hi, lo') FP16 WMMA (~2^-22 relative per product: FP32-SIMT class), which
//     halves Step 1's per-thread SIMT FMAs (2048 -> 1024) and LDS loads (256 -> 192 ds_load_b128). Same grid / args / F32 workspace.
//   * scan: k_gdn_chunk_scan<7, true, true, true> instead of scan<6, true, true, true> -- the scan<7> loop (output-only P v' on
//     single-pass pow2-scaled FP16 WMMA: 1 v_wmma per k-tile instead of wmma3's 3; Q S was already single-pass FP16 in scan<6>) with
//     the W17 full-chunk addressing. W S, v' = U - W S and the state update stay wmma3 / exact F32, so S is BIT-identical to
//     scan<6, t, t, t> for the same W / U (and, with the P31 prep, to the w10<true> + scan<6, t, t, t> pair); o changes only through
//     P (prep) and the two output-only FP16 products (KL21 A/B: the FP16 P v' is the W16 risk class -- mode 2 keeps scan<6>).
// override: -1 = env / default (unpinned production dispatch only: yields to any stage / W15 / W16 / W17 / P20 / P22 / P23 / P27 test
// override and to an explicit P30W2 override or env selection), 0 = off (w10<true> / scan<6, t, t, t> exactly as before), 1 = prep +
// scan, 2 = prep only, 3 = scan only (other values > 0 normalize to 1). Host-side only: must not flip while a graph of the prefill is
// alive. Counters count enqueues / captures (never replays); the W17 prep / scan counters keep counting their slots.
void     qwen4_gdn_set_pf_p31_override_for_test(int mode);
int      qwen4_gdn_get_pf_p31_override_for_test() noexcept;
int      qwen4_gdn_pf_p31_env_mode_for_test() noexcept;
uint64_t qwen4_gdn_pf_p31_prep_launches_for_test() noexcept;
uint64_t qwen4_gdn_pf_p31_scan_launches_for_test() noexcept;
void     qwen4_gdn_reset_pf_p31_launches_for_test() noexcept;
// [P31 pruned] MAGNETO_Q4_PF_GDN_P31 is opt-in (env unset -> 0): modes 1 / 3 (FP16 P v') drifted KL21 0.0233 -> 0.0290 on tatooine.

// ---- [P31W2] MAGNETO_Q4_GDN_PREP_P31W2 (default 1; exactly "0" disables) ----------------------------------------------------------
// k_gdn_chunk_prep_p20<false> in the W17 prep slot behind its own gate (== MAGNETO_Q4_PF_GDN_P31=2's prep, measured KL21 0.016651,
// 0/13, df lru 381.6): L_raw / A / W / U BIT-identical to k_gdn_chunk_prep_w10<true>, only the output-only P_raw on the exact
// 3-term (hi, lo') FP16 WMMA. Same grid / args / F32 workspace; the scan slot is untouched (scan<6, t, t, t> or the P31W2 scan).
// ---- [P31W2] MAGNETO_Q4_GDN_SCAN6_OPT_P31W2 (default 1; exactly "0" disables) -----------------------------------------------------
// k_gdn_chunk_scan<6, true, true, true> with a v-tile-major block order (blockIdx.x = vt * nv + h instead of 8 h + vt) so the 8 v-tile
// blocks of a head -- which re-read the same W / Q / k / P / g rows every chunk -- are dispatched to the same shader engine (GL1 reuse
// instead of 8x L2 traffic). Pure block -> (head, column tile) remap: S and o BIT-identical to scan<6, t, t, t>, same grid / LDS /
// barriers / VGPRs. Speed effect depends on the dispatcher's SE assignment (an assumption; rocprofv3 A/B decides).
// Both: override -1 = env / default (unpinned production dispatch only: yields to any GDN stage / W15 / W16 / W17 / P20 / P22 / P23 /
// P27 test override, a P30W2 override or env selection, and a P31 override), 0 = off, other = on (stored 1). Host-side only: must not
// flip while a graph of the prefill is alive. Counters count enqueues / captures (never replays); the W17 slot counters keep counting.
void     qwen4_gdn_set_scan6_opt_p31w2_override_for_test(int mode);
int      qwen4_gdn_get_scan6_opt_p31w2_override_for_test() noexcept;
bool     qwen4_gdn_scan6_opt_p31w2_env_enabled_for_test() noexcept;
uint64_t qwen4_gdn_scan6_opt_p31w2_launches_for_test() noexcept;
void     qwen4_gdn_reset_scan6_opt_p31w2_launches_for_test() noexcept;
void     qwen4_gdn_set_prep_p31w2_override_for_test(int mode);
int      qwen4_gdn_get_prep_p31w2_override_for_test() noexcept;
bool     qwen4_gdn_prep_p31w2_env_enabled_for_test() noexcept;
uint64_t qwen4_gdn_prep_p31w2_launches_for_test() noexcept;
void     qwen4_gdn_reset_prep_p31w2_launches_for_test() noexcept;

} // namespace magneto::qwen4
