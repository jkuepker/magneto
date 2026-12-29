#pragma once

// core/kernels/fitq2_p33_moe_dec.hpp — Pure-C++20 Host-Callable Phase 33 FITQ 2.0 MoE Decode Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`). Implemented in `core/kernels/fitq2_p33_moe_dec.hip`
// (IEEE-strict TU, LDS-only barriers, ZERO global atomics, HipGraph-safe fixed grids).
//
//   - Lever A (`MAGNETO_FITQ2_P33_W13_SPLIT2`, default ON):
//     `launch_fitq2_p33_moe_w13_split2`: drop-in replacement for `launch_fitq2_moe_w13_dec_unified` (same signature,
//     0-bit-diff outputs) for `T in [min_t..8]`. One 256T WG per `(pair, h in {0,1})` 128-col half, with the FITQ 2.0
//     shared `gate/up/silu` (one WG per 128 `Is` cols) co-dispatched in the SAME launch, followed by one tiny
//     `wsuma[p] = part[2p] + part[2p+1]` (+ `sg`) launch. Requires `splitk_ws >= 2 * T * topk` floats (16 B aligned).
//     Shared kinds accepted: gate+up both `Plain8`, both packed fq5, or both packed fq6; any other combination
//     returns `false` (caller falls back to p31).
//
//   - Lever B (`MAGNETO_FITQ2_P33_MOE_C16`, default ON):
//     `launch_fitq2_p33_moe_c16_w13` + `launch_fitq2_p33_moe_c16_w2` for `T in [min_t..16]`, `T * topk <= 128`:
//     ballot expert dedup over 128 pairs, 16-row `v_wmma_i32_16x16x16_iu8`. NO group-prep / tile-build launches.
//     Both stages index `mid_*` by ORIGINAL pair `t * topk + k` (NOT the legacy sorted slot): use BOTH or NEITHER
//     (gate with `fitq2_p33_moe_c16_eligible`). `w2` writes the final routed `[T, H]` sum directly (no scatter).

#include "fitq2_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// ---- Host env gates (read once, cached) ----
bool     fitq2_p33_w13_split2_enabled() noexcept; // MAGNETO_FITQ2_P33_W13_SPLIT2 (default ON; exact "0" disables)
uint32_t fitq2_p33_w13_split2_min_t() noexcept;   // MAGNETO_FITQ2_P33_W13_SPLIT2_MIN_T (default 3; clamped 1..8)
bool     fitq2_p33_moe_c16_enabled() noexcept;    // MAGNETO_FITQ2_P33_MOE_C16 (default ON; exact "0" disables)
uint32_t fitq2_p33_moe_c16_min_t() noexcept;      // MAGNETO_FITQ2_P33_MOE_C16_MIN_T (default 9; clamped 1..16)

// Test overrides (-1 = cached env; tests MUST restore -1).
void fitq2_p33_set_w13_split2_override_for_test(int mode) noexcept;       // -1 / 0 / 1
void fitq2_p33_set_w13_split2_min_t_override_for_test(int min_t) noexcept; // -1 / 1..8
void fitq2_p33_set_moe_c16_override_for_test(int mode) noexcept;          // -1 / 0 / 1
void fitq2_p33_set_moe_c16_min_t_override_for_test(int min_t) noexcept;    // -1 / 1..16

// Host-side launch counters (capture-time only under HipGraph).
struct Fitq2P33MoeCounters {
    uint64_t w13_split2        = 0u;
    uint64_t w13_split2_shared = 0u;
    uint64_t c16_w13           = 0u;
    uint64_t c16_w2            = 0u;
};
Fitq2P33MoeCounters fitq2_p33_moe_counters() noexcept;
void                fitq2_p33_moe_reset_counters_for_test() noexcept;

// ---- Lever A ----
// Returns `true` iff launched; `false` => nothing launched (caller keeps its fallback).
bool launch_fitq2_p33_moe_w13_split2(void* stream,
                                     const void* a_i8,              // [T, H] int8
                                     const void* scale_blk_f32,     // [T, H / 128] fp32
                                     const void* weighted_suma_f32, // [T] fp32
                                     const void* expert_ids_i32,    // [T, topk] int32 (< 0 => skipped)
                                     const void* expert_wts_f32,    // [T, topk] fp32
                                     const void* w13_streams,
                                     const Fitq2ExpertDesc* w13_desc,
                                     const void* w13_srow_f32,      // [E, 2*I] fp32
                                     const void* w13_osigns_u32,    // [E, ceil(2*I/32)] or nullptr
                                     const void* w2_sign_in_u32,    // [E, ceil(I/32)]
                                     uint32_t w2_rot_in,            // must be 128
                                     void* mid_bf16_tmp,            // [T*topk, I] bf16 or nullptr
                                     void* mid_a8_out,              // [T*topk, I] int8
                                     void* mid_scale_blk_out,       // [T*topk, I / 128] fp32
                                     void* mid_wsuma_out,           // [T*topk] fp32
                                     const Fitq2MoeParams& p,
                                     void* splitk_ws,               // >= 8 * T * topk bytes
                                     uint64_t splitk_ws_bytes,
                                     const Fitq2SharedMlpArgs* shared = nullptr);

// ---- Lever B ----
// True iff BOTH stages below will launch for these params (gate + shape; pointers are checked by the launchers).
bool fitq2_p33_moe_c16_eligible(const Fitq2MoeParams& w13, const Fitq2MoeParams& w2, uint32_t w2_rot_in) noexcept;

bool launch_fitq2_p33_moe_c16_w13(void* stream,
                                  const void* a_i8,
                                  const void* scale_blk_f32,
                                  const void* weighted_suma_f32,
                                  const void* expert_ids_i32,
                                  const void* expert_wts_f32,
                                  const void* w13_streams,
                                  const Fitq2ExpertDesc* w13_desc,
                                  const void* w13_srow_f32,
                                  const void* w13_osigns_u32,
                                  const void* w2_sign_in_u32,
                                  uint32_t w2_rot_in,
                                  void* mid_bf16_tmp, // [T*topk, I] bf16 or nullptr
                                  void* mid_a8_out,
                                  void* mid_scale_blk_out,
                                  void* mid_wsuma_out,
                                  const Fitq2MoeParams& p,
                                  void* wsuma_ws, // >= 8 * T * topk bytes, 16 B aligned
                                  uint64_t wsuma_ws_bytes);

bool launch_fitq2_p33_moe_c16_w2(void* stream,
                                 const void* mid_a8,
                                 const void* mid_scale_blk_f32,
                                 const void* mid_wsuma_f32,
                                 const void* expert_ids_i32,
                                 const void* w2_streams,
                                 const Fitq2ExpertDesc* w2_desc,
                                 const void* w2_srow_f32,   // [E, H] fp32
                                 const void* w2_osigns_u32, // [E, ceil(H/32)] or nullptr
                                 void* y_out,               // [T, H] fp32 or bf16
                                 bool out_is_f32,
                                 const Fitq2MoeParams& p,
                                 void* y_pair_ws, // >= 2 * T * topk * H bytes, 16 B aligned
                                 uint64_t y_pair_ws_bytes);

} // namespace magneto::kernels
