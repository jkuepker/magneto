#pragma once

// core/kernels/fitq2_p32_decode.hpp — Pure-C++20 Host-Callable Phase 32 FITQ 2.0 Decode & P2P Fusion Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Implemented in `core/kernels/fitq2_p32_decode.hip` (dedicated IEEE-strict TU: `-O3 -fno-fast-math -ffp-contract=off`,
// filename does NOT match `(attn_prefill|_wmma|wmma_)` in `cmake/HipR9700.cmake`, LDS-only barriers `g_inv=0` on
// compute paths, `PRIV=0, VSP=0, SSP=0`, 100% HipGraph capture/replay invariant).
//
// Attacks the 3 remaining FITQ 2.0 `2x R9700 TP=2` decode bottlenecks (`T in [1..8]`, `H == 2048`, `I == 256`,
// `Is in {256, 512}`, `topk in [1..16]`, `hc == 4`, `0-bit-diff rows_exact` across `T = 1, 2, 4, 8`):
//
//   - Lever A (`MAGNETO_FITQ2_P32_W2_DEDUP`, default ON `"1"`):
//     `launch_fitq2_p32_moe_w2_dedup_dec`:
//       Wave32 `__ballot` expert-deduplicated MoE `w2` (+ co-dispatched 1-read-for-all-T `shared_down` via
//       `v_wmma_i32_16x16x16_iu8`), reading each unique colliding expert's `w2` weights ONCE via `v_wmma_i32_16x16x16_iu8`
//       (`rows >= 2`) or 2-deep NT SIMT `v_dot4` (`rows == 1`). Writes L2-resident `y_pair_bf16 [P, H]` (+ optional
//       `sh_down_f32 [T, H]`) into `scratch_ws`, then either reduces canonically (`k = 0..topk-1`, `+ sg * shared` LAST)
//       into `y_out` OR (when `skip_p2_sum == true` on TP=2) leaves the L2-hot partials for Lever C1 to consume directly!
//       0-bit-diff vs `fitq2_p31_moe` AND `rows_exact` `T=1 == T=2 == T=4 == T=8`.
//
//   - Lever B (`MAGNETO_FITQ2_P32_W13_T1`, default ON `"1"`):
//     `launch_fitq2_p32_moe_w13_t1_1launch`:
//       1-launch 64-CU-filling `T <= 2` `w13 + SwiGLU + WHT-128 + A8 quant` (+ co-dispatched FITQ2 `shared_gu + sg`)
//       using self-resetting agent-scope arrival counters at `counter_ws + kFitqSplitkCounterOffset` (`w.fitq_splitk`,
//       `>= 2 MiB`, zeroed once at startup; `g_inv = 0` via L2-coherent agent loads). Eliminates 40 `sk_p2_q128` launches
//       + full-GPU drain barriers per token at `T = 1..2`, overlapping epilogue work with straggler weight loads.
//       0-bit-diff vs `fitq2_p31_moe` (`sk_p1 + sk_p2_q128` AND `w13_dec_unified`) AND `T=1 == T=2 == T=4 == T=8`.
//
//   - Lever C1 (`MAGNETO_FITQ2_P32_W2_P2P`, default ON `"1"`):
//     `launch_fitq2_p32_w2_p2p_hc_write_norm` / `launch_fitq2_p32_w2_p2p_hc_write`:
//       Fuses `w2_p2_sum` directly into the `1wg`-channel `P2P AllReduce + hc_write (+ zero-centered RMSNorm)` kernel!
//       Reads L2-hot `y_pair_bf16` (+ optional `sh_down_f32`, `sg_f32`), computes the canonical sum in registers, pushes
//       directly over PCIe BAR on the existing `1wg` channel (zero new VRAM, interleaves freely with all `p2p_allreduce.hip`
//       calls), reduces in fixed rank order, updates `h`, and computes exact `k_rmsnorm<256>` `hn`.
//       Eliminates 40 `w2_p2_sum` launches + 40 `rt` HBM round-trips per token on TP=2 (`T = 1..8`).
//
//   - Lever C2 (`MAGNETO_FITQ2_P32_DENSE_P2P`, default ON `"1"`):
//     `launch_fitq2_p32_dense_p2p_dec`:
//       Fuses FITQ 2.0 dense decode (`gdn_out` 30L + `gqa_o_proj` 10L; `N == 2048`, `T in [1..8]`, `Packed` all 15 codes
//       or `Plain8`) directly with `P2P AllReduce + hc_write + zero-centered RMSNorm` in ONE 16-WG launch!
//       Uses indices `0..15` of the existing `1wg` channel (16 WGs <= 64 CUs: 100% co-resident, deadlock-free on 2-GPU TP=2
//       and 1-GPU loopback) + ONE self-resetting arrival counter at `counter_ws + kFitqSplitkCounterOffset` for the
//       last-WG exact `k_rmsnorm<256>` pass. Eliminates another 40 launches + 40 `y_part` HBM round-trips per token!

#include "fitq2_launchers.hpp"
#include "p2p_allreduce.hpp"

#include <cstdint>

namespace magneto::kernels {

// ---- Host Env Gates & Tunables (cached once on host, HipGraph-safe) ----
bool     fitq2_p32_w2_dedup_enabled() noexcept;   // MAGNETO_FITQ2_P32_W2_DEDUP (default ON; exact "0" disables)
uint32_t fitq2_p32_w2_dedup_min_t() noexcept;     // MAGNETO_FITQ2_P32_W2_DEDUP_MIN_T (default 5; clamped 1..8)
bool     fitq2_p32_w13_t1_enabled() noexcept;     // MAGNETO_FITQ2_P32_W13_T1   (default ON; exact "0" disables)
uint32_t fitq2_p32_w13_t1_max_t() noexcept;       // MAGNETO_FITQ2_P32_W13_T1_MAX_T (default 2; clamped 1..2)
bool     fitq2_p32_w2_p2p_enabled() noexcept;     // MAGNETO_FITQ2_P32_W2_P2P   (default ON; exact "0" disables)
bool     fitq2_p32_dense_p2p_enabled() noexcept;  // MAGNETO_FITQ2_P32_DENSE_P2P (opt-in "1"; default OFF after A/B)

// Test overrides (-1 = cached env; tests MUST restore -1).
void fitq2_p32_set_w2_dedup_override_for_test(int mode) noexcept;   // -1 / 0 / 1
void fitq2_p32_set_w13_t1_override_for_test(int mode) noexcept;     // -1 / 0 / 1
void fitq2_p32_set_w13_t1_max_t_override_for_test(int max_t) noexcept; // -1 / 1..2
void fitq2_p32_set_w2_p2p_override_for_test(int mode) noexcept;     // -1 / 0 / 1
void fitq2_p32_set_dense_p2p_override_for_test(int mode) noexcept;  // -1 / 0 / 1

// Host-side launch counters (capture-time only under HipGraph).
struct Fitq2P32DecodeCounters {
    uint64_t w13_t1_1launch        = 0u;
    uint64_t w13_t1_1launch_shared = 0u;
    uint64_t w2_dedup_p1           = 0u;
    uint64_t w2_dedup_p1_shared    = 0u;
    uint64_t w2_dedup_p2           = 0u;
    uint64_t w2_p2p_hc_write_norm  = 0u;
    uint64_t w2_p2p_hc_write       = 0u;
    uint64_t dense_p2p_hc_write_norm = 0u;
};
Fitq2P32DecodeCounters fitq2_p32_decode_counters() noexcept;
void                   fitq2_p32_decode_reset_counters_for_test() noexcept;

// ---- Scratch Layout Helper shared by Lever A (`w2_dedup`) and Lever C1 (`w2_p2p`) ----
struct Fitq2P32W2ScratchLayout {
    uint64_t y_pair_bytes   = 0u; // [T * topk, H] bf16, 256 B aligned
    uint64_t sh_down_offset = 0u; // == y_pair_bytes
    uint64_t sh_down_bytes  = 0u; // [T, H] f32 if has_shared, else 0, 256 B aligned
    uint64_t total_bytes    = 0u; // y_pair_bytes + sh_down_bytes
};
Fitq2P32W2ScratchLayout fitq2_p32_w2_scratch_layout(uint32_t T,
                                                    uint32_t topk,
                                                    uint32_t H,
                                                    bool has_shared) noexcept;

// ---- Lever B: 1-Launch 64-CU `T <= 2` `w13 + SwiGLU + WHT-128 + A8 Quant` (+ Co-Dispatched Shared) ----
// Requires `counter_ws` >= `kFitqDenseSplitkScratchBytes` (2 MiB) with zero-initialized self-resetting
// counter tail at `kFitqSplitkCounterOffset` (1536 KiB) — i.e., `w.fitq_splitk`.
// Returns `true` iff launched; `false` => nothing launched (caller falls back to `launch_fitq2_moe_w13_dec_unified`).
bool fitq2_p32_moe_w13_t1_1launch_eligible(const Fitq2MoeParams& p,
                                           uint32_t w2_rot_in,
                                           const Fitq2SharedMlpArgs* shared = nullptr) noexcept;

bool launch_fitq2_p32_moe_w13_t1_1launch(void* stream,
                                         const void* a_i8,                // [T, H] int8
                                         const void* scale_blk_f32,       // [T, H / 128] fp32
                                         const void* weighted_suma_f32,   // [T] fp32
                                         const void* expert_ids_i32,      // [T, topk] int32
                                         const void* expert_wts_f32,      // [T, topk] fp32
                                         const void* w13_streams,         // slab base u32
                                         const Fitq2ExpertDesc* w13_desc, // [E]
                                         const void* w13_srow_f32,        // [E, 2*I] fp32
                                         const void* w13_osigns_u32,      // [E, ceil(2*I/32)] or nullptr
                                         const void* w2_sign_in_u32,      // [E, ceil(I/32)] u32
                                         uint32_t w2_rot_in,              // must be 128
                                         void* mid_bf16_tmp,              // [T*topk, I] bf16 or nullptr
                                         void* mid_a8_out,                // [T*topk, I] int8
                                         void* mid_scale_blk_out,         // [T*topk, I / 128] fp32
                                         void* mid_wsuma_out,             // [T*topk] fp32
                                         const Fitq2MoeParams& p,
                                         void* counter_ws,                // persistent 2 MiB ws w/ zeroed counter tail
                                         uint64_t counter_ws_bytes,
                                         const Fitq2SharedMlpArgs* shared = nullptr);

// ---- Lever A: Expert-Deduplicated `w2` (`T in [1..8]`) + 1-Read WMMA `shared_down` ----
// When `skip_p2_sum == false` (default): launches `w2_dedup_p1` -> `scratch_ws` + L2-resident `w2_p2_sum` -> `y_out`.
// When `skip_p2_sum == true`: launches ONLY `w2_dedup_p1` -> leaves `y_pair_bf16` (at `scratch_ws`) and optional
// `sh_down_f32` (at `scratch_ws + layout.sh_down_offset`) hot in L2 for Lever C1 (`y_out` may be `nullptr`).
// Returns `true` iff launched; `false` => nothing launched (caller falls back to `launch_fitq2_moe_w2_comb_shared_dec`).
bool fitq2_p32_moe_w2_dedup_dec_eligible(const Fitq2MoeParams& p,
                                         const Fitq2SharedMlpArgs* shared = nullptr) noexcept;

bool launch_fitq2_p32_moe_w2_dedup_dec(void* stream,
                                       const void* mid_a8,             // [T*topk, I] int8
                                       const void* mid_scale_blk_f32,  // [T*topk, I / 128] fp32
                                       const void* mid_wsuma_f32,      // [T*topk] fp32
                                       const void* expert_ids_i32,     // [T, topk] int32
                                       const void* w2_streams,         // slab base u32
                                       const Fitq2ExpertDesc* w2_desc, // [E]
                                       const void* w2_srow_f32,        // [E, H] fp32
                                       const void* w2_osigns_u32,      // [E, ceil(H/32)] or nullptr
                                       void* y_out,                    // [T, H] fp32/bf16 (unused if skip_p2_sum)
                                       bool out_is_f32,
                                       const Fitq2MoeParams& p,
                                       void* scratch_ws,               // >= fitq2_p32_w2_scratch_layout().total_bytes
                                       uint64_t scratch_ws_bytes,
                                       const Fitq2SharedMlpArgs* shared = nullptr,
                                       bool skip_p2_sum = false);

// ---- Lever C1: Fused `w2_p2_sum` + `P2P AllReduce + hc_write (+ zero-centered RMSNorm)` ----
// Consumes L2-hot partials produced by `launch_fitq2_p32_moe_w2_dedup_dec(..., skip_p2_sum = true)` (or
// `fitq2_p31_moe`'s `w2_dec_p1_bf16_fast`).
struct Fitq2P32W2P2PInput {
    const void* y_pair_bf16 = nullptr; // [T * topk, 2048] bf16, 16 B aligned
    const void* sh_down_f32 = nullptr; // [T, 2048] f32, 16 B aligned, or nullptr (routed-only)
    const void* sg_f32      = nullptr; // [T] f32 (required when sh_down_f32 != nullptr)
    uint32_t    topk        = 8u;      // 1..16
};

bool fitq2_p32_w2_p2p_hc_write_norm_eligible(const k_p2p::P2PAllReduceState& p2p_state,
                                             uint32_t T,
                                             uint32_t H,
                                             uint32_t hc,
                                             uint32_t topk) noexcept;

// Fused `w2_p2_sum` + `P2P AllReduce + hc_write + zero-centered RMSNorm` on the `1wg` channel (`G = (T<=4) ? 2 : 1`).
// `p2p_args.input` is ignored (computed in registers from `w2_in`); all other `p2p_args` fields (`h`, `inj`,
// `norm_w`, `hn`, `num_tokens`, `hidden==2048`, `hc==4`, `eps`, `round_bf16`, `wire_bf16`, `done_buf`,
// `l2_warm0/1`) match `launch_p2p_allreduce_hc_write_norm` bit-for-bit!
// Returns `true` iff launched; `false` => nothing launched (caller falls back cleanly).
bool launch_fitq2_p32_w2_p2p_hc_write_norm(void* stream,
                                           const k_p2p::P2PAllReduceState& p2p_state,
                                           const k_p2p::P2PHcWriteNormArgs& p2p_args,
                                           const Fitq2P32W2P2PInput& w2_in);

// Fused `w2_p2_sum` + `P2P AllReduce + hc_write` (no next RMSNorm, e.g. final layer 39) on the `1wg` channel (`G = 1`).
// `p2p_args.input` is ignored (computed in registers from `w2_in`).
bool launch_fitq2_p32_w2_p2p_hc_write(void* stream,
                                      const k_p2p::P2PAllReduceState& p2p_state,
                                      const k_p2p::P2PAllReduceHcWriteArgs& p2p_args,
                                      const Fitq2P32W2P2PInput& w2_in);

// ---- Lever C2: Fused FITQ 2.0 Dense Decode (`gdn_out` / `gqa_o_proj`) + `P2P AllReduce + hc_write + RMSNorm` ----
// Single 16-WG launch (`N == 2048`, `M = T in [1..8]`, `Packed` all 15 codes or `Plain8`, `hc == 4`), eliminating
// the `y_part` HBM round-trip AND the separate `k_p2p_allreduce_hc_write_norm_1wg` launch!
// Uses indices `0..15` of the `1wg` channel (interleaves freely with all `p2p_allreduce.hip` calls) and ONE
// self-resetting u32 arrival counter at `counter_ws + kFitqSplitkCounterOffset` (`w.fitq_splitk`, `>= 2 MiB`).
// `p2p_args.input` is ignored (pushed directly from dense epilogue registers).
bool fitq2_p32_dense_p2p_dec_eligible(const Fitq2DenseParams& dense_p,
                                      const k_p2p::P2PAllReduceState& p2p_state,
                                      uint32_t hc) noexcept;

bool launch_fitq2_p32_dense_p2p_dec(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* wsuma_f32,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    const void* out_signs_u32,
                                    const Fitq2DenseParams& dense_p,
                                    const k_p2p::P2PAllReduceState& p2p_state,
                                    const k_p2p::P2PHcWriteNormArgs& p2p_args,
                                    void* counter_ws,
                                    uint64_t counter_ws_bytes);

} // namespace magneto::kernels
