#pragma once

// kernels/fitq_p30_decode.hpp — Pure-C++20 Host-Callable P30 FITQ Decode Launchers (Phase 30 Slice B)
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Implemented in `kernels/moe_fitq.hip` (IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`, LDS-only barriers,
// zero global atomics / fences => `global_inv = 0`, zero runtime allocations, HipGraph capture/replay safe).
//
// Gates (each read ONCE from the environment on first use, default ON, `"0"` restores the exact pre-P30 dispatch;
// `*_override_for_test(-1 / 0 / 1)` = cached env / force OFF / force ON, tests MUST restore -1):
//   - `MAGNETO_FITQ_SHARED_P8_FUSE_P30` : 2-launch fused Plain8 shared expert (Launch80 / FITQ v1.0.3).
//   - `MAGNETO_FITQ_T46_DEC_OPT_P30`    : t4/t6 het-MoE decode p1 kernels (NT weight streaming + compile-time t4/t6 +
//                                         4-deep rolling prefetch) and the fused Plain8 `rot_in == 128` dense decode.

#include "fitq_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// ============================================================================
// 1. Fused Plain8 Shared Expert (`MAGNETO_FITQ_SHARED_P8_FUSE_P30`)
// ============================================================================
// Exact 0-bit-diff replacement of the Launch80 `fitq_moe_compute` shared-expert chain (qwen4_graph.cpp, rows_exact):
//   linear_fitq(x, gate, F32) ; linear_fitq(x, up, F32, reuse_quant) ; launch_moe_shared_act(gate, up, x, gate_inp)
//   ; linear_fitq(mid, down, F32) ; launch_moe_shared_scale_add(rt, down, sg, out)
// in TWO launches:
//   (1) `k_fitq_p8_shared_gu_act_p30`   (Is/4 + 1 WGs): rot128-quant of x into LDS (or a pre-quantized `a_i8` copy),
//       gate & up Plain8 GEMV (K = H), `mid = bf16(silu(g) * u)` -> `mid_bf16`, plus one WG computing
//       `sg = sigmoid(gate_inp . x)` (`k_shared_sgate` lane order) -> `sg_f32`.
//   (2) `k_fitq_p8_shared_down_add_p30` (H/16 WGs): every WG re-derives the (tiny) rot128 A8 quant of `mid` into LDS
//       (bit-identical to `k_fitq_rotate_quant_a8_fast128_anyk`; fmax / int32 reductions are order-free), runs its 16
//       down rows, and writes `out = rt + sg * down` (F32 in place over `rt` for TP=2, BF16 `y` for TP=1).
// The `mid` quantization lives in (2) (not (1)) so no cross-WG reduction / arrival counter is ever needed.
// Per-token independent => `rows_exact` (`T = 1` == `T = 2..16`).
struct FitqP8SharedP30Args {
    const void* x_bf16        = nullptr; // [T, H] BF16 MoE input (always required: sg + in-kernel quant)
    const void* a_i8          = nullptr; // optional [T, H] int8 A8 of x quantized with gate's rot_in / sign_in
    const void* amax_f32      = nullptr; // optional [T] (with a_i8)
    const void* suma_i32      = nullptr; // optional [T] (with a_i8)
    const void* gate_u8       = nullptr; // [Is, H] Plain8
    const void* gate_srow_f16 = nullptr; // [Is]
    const void* gate_sign_in  = nullptr; // [H / 32] (rot_in 128)
    const void* up_u8         = nullptr; // [Is, H] Plain8
    const void* up_srow_f16   = nullptr; // [Is]
    const void* up_sign_in    = nullptr; // MUST equal gate_sign_in (shared quantization)
    const void* down_u8       = nullptr; // [H, Is] Plain8
    const void* down_srow_f16 = nullptr; // [H]
    const void* down_sign_in  = nullptr; // [Is / 32] (rot_in 128)
    const void* gate_inp_bf16 = nullptr; // [H] BF16 shared expert gate vector
    void*       mid_bf16      = nullptr; // [T, Is] BF16 scratch
    void*       sg_f32        = nullptr; // [T] F32 scratch
    const void* rt_f32        = nullptr; // [T, H] F32 routed partial (nullptr => 0); MAY alias `out` when out_is_f32
    void*       out           = nullptr; // [T, H] F32 (out_is_f32) or BF16
    FitqStorageKind gate_kind = FitqStorageKind::Plain8;
    FitqStorageKind up_kind   = FitqStorageKind::Plain8;
    FitqStorageKind down_kind = FitqStorageKind::Plain8;
    uint32_t    gate_rot_in   = 128u, gate_rot_out = 1u;
    uint32_t    up_rot_in     = 128u, up_rot_out   = 1u;
    uint32_t    down_rot_in   = 128u, down_rot_out = 1u;
    uint32_t    Is            = 0u;      // shared intermediate (256 TP=2, 512 TP=1)
    bool        out_is_f32    = false;   // true -> F32 (TP=2), false -> BF16 (TP=1)
};

bool fitq_shared_p8_fuse_p30_enabled() noexcept;
void fitq_set_shared_p8_fuse_p30_override_for_test(int mode);
// Shape / kind / pointer / alignment / gate eligibility (`T in [1, 16]`, `H % 128 == 0`, `H <= 2048`, `Is in {256, 512}`,
// all Plain8, rot_out 1, rot_in 128 (gate only when `a_i8 == nullptr`), `gate_sign_in == up_sign_in`).
// The CALLER additionally requires its rows_exact SIMT contract (Qwen4: `ex.recurrent && d_exact`).
bool fitq_shared_p8_fuse_p30_eligible(const FitqP8SharedP30Args& a, uint32_t T, uint32_t H) noexcept;
// Returns true iff the fused 2-launch path ran (false => nothing launched; caller runs its sequential chain).
bool launch_fitq_shared_plain8_mlp_add_p30(void* stream, const FitqP8SharedP30Args& a, uint32_t T, uint32_t H);

// ============================================================================
// 2. Fast t4/t6 Decode SIMT & Plain8 rot128 Decode Squeeze (`MAGNETO_FITQ_T46_DEC_OPT_P30`)
// ============================================================================
bool fitq_t46_dec_opt_p30_enabled() noexcept;
void fitq_set_t46_dec_opt_p30_override_for_test(int mode);

// Drop-in for `launch_fitq_moe_w13_het_a8_simt` (same arguments + `splitk_ws_bytes`). P30 path when the gate is ON,
// `T <= 8`, `w13_code_mask` is a non-empty subset of {t4, t6} (0x50), SiluSwiglu, `rot_out == 128`, `w2_rot_in == 256`,
// `I in {256, 512}`, `topk == 8`, the BF16 shared co-dispatch is inactive and the split-K partials fit `splitk_ws_bytes`:
// NT + compile-time t4/t6 Split-K p1 (4-deep rolling prefetch, LDS-staged A) + the unchanged `p2_quant_rot256` epilogue
// (0-bit-diff vs the legacy Split-K AND `simt_all + rotate_quant_expert` paths). Otherwise: the legacy launcher verbatim.
void launch_fitq_moe_w13_t46_p30(void* stream,
                                 const void* a_i8,
                                 const void* amax_f32,
                                 const void* sum_a_i32,
                                 const void* expert_ids_i32,
                                 const void* expert_wts_f32,
                                 const void* w13_slab_u32,
                                 const FitqExpertDesc* w13_descs_dev,
                                 uint32_t w13_code_mask,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,
                                 void* mid_a8_out,
                                 void* mid_amax_out,
                                 void* mid_suma_out,
                                 const FitqMoeParams& p,
                                 void* splitk_ws,
                                 uint64_t splitk_ws_bytes,
                                 const FitqBf16SharedArgs* shared = nullptr);

// Drop-in for `launch_fitq_moe_w2_het_a8_simt_combine` (same arguments + `splitk_ws_bytes`). P30 path when the gate is
// ON, `T <= 8`, `w2_code_mask` is a non-empty subset of {t4, t6}, `topk == 8`, `rot_out == 128`, `w2_osigns != nullptr`,
// no BF16 shared fuse, and the partials fit: NT + compile-time t4/t6 Split-K p1 + the unchanged `p2_combine` epilogue.
void launch_fitq_moe_w2_t46_combine_p30(void* stream,
                                        const void* mid_a8,
                                        const void* mid_amax,
                                        const void* mid_suma,
                                        const void* expert_ids_i32,
                                        const void* w2_slab_u32,
                                        const FitqExpertDesc* w2_descs_dev,
                                        uint32_t w2_code_mask,
                                        const void* w2_srow_f16,
                                        const void* w2_osigns_u32,
                                        void* splitk_ws,
                                        uint64_t splitk_ws_bytes,
                                        void* out_ptr,
                                        const FitqMoeParams& p,
                                        bool out_is_f32 = false,
                                        const FitqBf16SharedArgs* shared = nullptr);

// Fused Plain8 `rot_in == 128` decode squeeze: `launch_fitq_rotate_quant_a8(x) + launch_fitq_dense_a8_simt` in ONE launch
// (in-WG rot128 A8 quant into LDS, NT `uint4` weight streaming, 2-deep rolling prefetch, exact Plain8 epilogue) when the
// gate is ON, Plain8, `rot_in == 128`, `rot_out <= 1`, `M <= 8`, `K % 128 == 0`, `K <= 4096`, no split output.
// The A8 scratch (`a_i8_ws [M, K]`, `amax_ws [M]`, `suma_ws [M]`) is ALWAYS written with bit-identical contents (WG 0 on
// the fused path), so a following `reuse_quant` consumer works unchanged. Otherwise: the legacy 2-launch sequence.
void launch_fitq_dense_p8_r128_dec_p30(void* stream,
                                       const void* x_bf16,
                                       const void* sign_in_u32,
                                       void* a_i8_ws,
                                       void* amax_ws,
                                       void* suma_ws,
                                       const void* w_payload,
                                       const void* s_row_f16,
                                       const void* out_signs_u32,
                                       void* y_out,
                                       const FitqDenseParams& p,
                                       void* splitk_scratch = nullptr);

// Test-only launch counters (number of FUSED / P30 launches issued; fallbacks do not count).
uint64_t fitq_p30_shared_fused_launches() noexcept;
uint64_t fitq_p30_t46_w13_launches() noexcept;
uint64_t fitq_p30_t46_w2_launches() noexcept;
uint64_t fitq_p30_dense_fused_launches() noexcept;
void     fitq_dec_reset_p30_counters_for_test() noexcept;

} // namespace magneto::kernels
