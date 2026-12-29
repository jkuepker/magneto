#pragma once

// core/kernels/fitq2_pf_p33_wmma.hpp — P33 FITQ 2.0 routed-MoE prefill + combine. Pure C++20: ZERO `<hip/hip_runtime.h>`.
//
// (A) `w13` INT8 v3: drop-in for `launch_fitq2_moe_w13_i8_pf_v2`. 512 threads (16 waves); waves 0..7 own `gate`,
//     waves 8..15 own `up` (16 columns x 64 rows each), so every weight tile is still decoded exactly once while each
//     wave holds one stream's accumulators instead of two.
// (B) `w2` INT8 v3: drop-in for `launch_fitq2_moe_w2_i8_pf_v2`. 256 threads, register WHT-128, hoisted sign words.
// (A)+(B): non-temporal 2-deep weight prefetch and a hot-code (`fq2p5..fq5`) specialisation selected by
//     `p.code_mask`. Same arithmetic as v2 (fast-math: results agree to rounding, not bit for bit).
// (C) Fused scatter-combine + shared-expert scale-add, 0-bit-diff vs `launch_fitq_moe_scatter_combine_bf16`
//     followed by `out = rt + sg[t] * shared[t, :]` (`launch_moe_shared_scale_add`).

#include "fitq2_moe_fp8_wmma.hpp"

#include <cstdint>

namespace magneto::kernels {

// `MAGNETO_FITQ2_MOE_I8_PF_V3` (default on; "0" disables). Read once per process.
bool fitq2_moe_i8_pf_v3_enabled();
// `MAGNETO_FITQ2_PF_COMB_SHARED_P33` (default on; "0" disables). Read once per process.
bool fitq2_pf_comb_shared_p33_enabled();

// Arguments, buffers, shape requirements (`fitq2_moe_i8_pf_v2_eligible`) and the `BM = 64` tile-list format are
// those of the `_v2` launchers, so `p.reuse_tiles` may be shared between v2 and v3. The env gate is NOT checked here.
// `p.code_mask` must cover every code present in the slab (0 selects the all-codes kernel).
bool launch_fitq2_moe_w13_i8_pf_v3(void* stream,
                                   const void* a_i8,                 // [T, H] unsorted
                                   const void* scale_blk_f32,        // [T, H / 128]
                                   const void* wsuma_f32,            // [T]
                                   const void* wts_f32,              // [P] unsorted
                                   const void* src_pair_i32,         // [P] sorted slot -> pair
                                   const void* exp_off_i32,          // [E + 1]
                                   const void* w13_streams,
                                   const Fitq2ExpertDesc* w13_desc,  // [E]
                                   const void* w13_srow_f32,         // [E, 2 * I]
                                   const void* w13_osigns_u32,       // [E, ceil(2 * I / 32)] or nullptr
                                   const void* w2_sign_in_u32,       // [E, I / 32]
                                   uint32_t w2_rot_in,
                                   void* tile_ws,
                                   void* mid_bf16_tmp,               // [P, I / 128] fp32 partials (unused if I == 128)
                                   void* mid_a8_out,                 // [P, I]
                                   void* mid_scale_blk_out,          // [P, I / 128]
                                   void* mid_wsuma_out,              // [P]
                                   uint32_t P,
                                   uint32_t T,
                                   const Fitq2MoeParams& p);

bool launch_fitq2_moe_w2_i8_pf_v3(void* stream,
                                  const void* mid_a8,               // [P, I]
                                  const void* mid_scale_blk_f32,    // [P, I / 128]
                                  const void* mid_wsuma_f32,        // [P]
                                  const void* exp_off_i32,          // [E + 1]
                                  const void* w2_streams,
                                  const Fitq2ExpertDesc* w2_desc,   // [E]
                                  const void* w2_srow_f32,          // [E, H]
                                  const void* w2_osigns_u32,        // [E, ceil(H / 32)] or nullptr
                                  void* tile_ws,
                                  void* y_pair_bf16_out,            // [P, H]
                                  bool atomic_combine,
                                  const void* src_pair_i32,
                                  void* rt_f32,                     // [T, H]
                                  bool dst_pre_seeded,
                                  uint32_t P,
                                  uint32_t T,
                                  const Fitq2MoeParams& p);

// `v[t, c] = (sum_{k < topk, pos >= 0} bf16(y_pair[pos[t, k], c])) + sg[t] * shared[t, c]`; FP32 sum in ascending
// `k`, no contraction, no reassociation. `out` receives `v` (F32) or `f2bf_rne(v)` (BF16). `out` must not overlap
// any input. Returns `false` (nothing launched) when gated off or ineligible (`H % 8 != 0`, `topk` not in 1..16,
// null / misaligned (< 16 B) buffers); the caller then runs scatter-combine + scale-add.
bool launch_fitq_moe_scatter_combine_shared_scale_add_p33(void* stream,
                                                          const void* y_pair_bf16,       // [P, H]
                                                          const void* tok_pair_pos_i32,  // [T, topk]
                                                          const void* shared_f32,        // [T, H]
                                                          const void* sg_f32,            // [T]
                                                          void* out,                     // [T, H]
                                                          uint32_t num_rows,
                                                          uint32_t topk,
                                                          uint32_t hidden_size,
                                                          bool out_is_f32);

}  // namespace magneto::kernels
