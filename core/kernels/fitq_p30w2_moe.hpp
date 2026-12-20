#pragma once

// kernels/fitq_p30w2_moe.hpp — Pure-C++20 Host-Callable Phase 30 Wave 2 FITQ MoE Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Kernels + launchers live in `kernels/fitq_wmma.hip` (they reuse its anonymous-namespace BM16 / BM64 MoE helpers); gates,
// test overrides, launch counters and the BF16 shared-down seed kernel live in `kernels/moe_fitq.hip`. Both TUs build
// IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`); every compute kernel uses LDS-only barriers (`g_inv = 0`).
//
// Gates (each read ONCE from the environment on first use, default ON, exactly `"0"` disables => the launchers below take
// their documented fallback verbatim; `*_override_for_test(-1 / 0 / 1)` = cached env / force OFF / force ON, tests MUST
// restore -1). Gates only select which kernels / grids are launched on the host => HipGraph-capture safe.
//
// 1. `MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2` — `launch_fitq_moe_w2_atomic_sh_p30w2`: tiled MoE `w2` (BM16 decode / BM64 prefill)
//    whose epilogue `atomicAdd`s every pair's row straight into `dst_f32[tok * H + col]` (F32, `[T, H]`): ZERO `y_pair`
//    buffer traffic, ZERO `k_fitq_moe_scatter_combine_{shared_bf16, bf16_vec8_k8}` launch. Each per-pair term is rounded to
//    BF16 first (`bf16(sign * R_out^{-1} y)`, the exact value the legacy `y_pair` holds), so vs the legacy `w2 + scatter
//    combine` the ONLY difference is the FP32 summation order (`rel_l2 ~ 1e-7`); the add is `unsafeAtomicAdd` (native
//    no-return `global_atomic_add_f32`, relaxed => no cache invalidate; `dst_f32` must be coarse-grained device memory).
//    NOTE: the routing weight is NOT applied
//    in `w2`: `w13` already folds it into `mid` (`fitq_moe_act_bf16(.., wt, ..)`), and the legacy combine sums `y_pair`
//    unweighted. `dst_f32` initialisation (HipGraph-safe, no host sync):
//      - BF16 shared expert co-dispatched by `w13` (`fitq_bf16_shared_fuse_eligible(shared)`): a 128-WG seed kernel writes
//        `dst_f32 = sg * (down_w . mid_sh)` (plain stores) BEFORE the routed atomics. Requires `shared->sh_out_is_f32` and
//        `shared->sh_out == dst_f32` (TP = 2 `m_routed`); a BF16 `sh_out` (TP = 1 `y`) is NOT eligible (returns false).
//      - otherwise: `dst_pre_seeded == false` => `hipMemsetAsync(dst_f32, 0)`; `true` => the caller guarantees `dst_f32`
//        already holds zero or a shared-expert seed (e.g. `launch_fitq_shared_plain8_mlp_add_p30` with `rt_f32 = nullptr`).
//    FP32 atomics make the cross-pair add order scheduling-dependent: NOT bit-reproducible run-to-run and NOT `rows_exact`
//    (T = 1 vs T = k) bit-identical. Callers that need `rows_exact` parity must not take this path.
// 2. `MAGNETO_FITQ_MOE_DEC_W13_P30W2` — decode / verify (`max_rows_per_expert <= 16`) `w13` for `I == 256 && w2_rot_in == 256`
//    (TP = 2): ONE 512-thread WG (16 waves x {gate, up} 16-column tile pair = the WHOLE 256-column row) per BM16 tile, so
//    the SwiGLU + R_in WHT-256 + A8 quantize epilogue (`mid_a8` / `mid_amax` / `mid_suma`) is fused (no
//    `k_fitq_rotate_quant_a8_expert_fast256` launch, no `mid_bf16` re-read) WITHOUT halving the wave count like the pruned
//    P25 q256 kernel (`MAGNETO_FITQ_BM16_W13_QUANT_P25`, opt-in, 256 threads + 4 tile streams / wave at ring depth 1).
//    Tiles with `rows <= MAGNETO_FITQ_BM16_SIMT_MAXROWS` (default 2) run a SIMT `v_dot4` K-loop over ONLY those rows (zero
//    16-row WMMA padding, 4-deep weight ring, 2 tile streams / wave); larger tiles run the BM16 WMMA K-loop. The BF16 shared
//    `gate_up` co-dispatch (P24) is kept in the same launch. Gather-fused (`sorted_src_pair`). 0-bit-diff vs the legacy
//    `tiled_gather` `w13` + `k_fitq_rotate_quant_a8_expert_fast256` (`mid_a8`, `mid_amax`, `mid_suma`, `mid_bf16`).
// 3. `MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2` — prefill (BM64 branch) `w13` / `w2` for layers holding BOTH t4 and t6 experts:
//    the default-ON P17 t4 / t6 split (`MAGNETO_FITQ_MOE_T46_PF_P17`: one launch per code type on the same tile grid, each
//    block of the wrong type exiting) is replaced by ONE `kCT = -3` launch (block-uniform 2-way t4 / t6 K-loop switch on the
//    tile's expert code type => zero divergence) plus the `kCT = -2` launch only if other code types exist. The A rows of a
//    tile are read once by the single block that owns it and there is no second sequential pass / tail wave. Also used by
//    the atomic `w2` (1) on the BM64 branch. Same tuned BM64 kernels, unchanged K-loop bodies => 0-bit-diff.

#include "fitq_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// ---- gates (`*_enabled()` = test override if >= 0, else the cached env value; default ON, `"0"` disables) ----
bool fitq_moe_w2_atomic_sh_p30w2_enabled() noexcept; // MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2
bool fitq_moe_dec_w13_p30w2_enabled() noexcept;      // MAGNETO_FITQ_MOE_DEC_W13_P30W2
bool fitq_moe_pf_unified_p30w2_enabled() noexcept;   // MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2

// Test overrides: -1 = cached env, 0 = force OFF, 1 = force ON (tests MUST restore -1).
void fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(int mode);
void fitq_set_moe_dec_w13_p30w2_override_for_test(int mode);
void fitq_set_moe_pf_unified_p30w2_override_for_test(int mode);

// Launch counters (host-side, incremented once per P30W2 kernel launch; never touched by the fallbacks).
struct FitqP30W2Counters {
    uint64_t w2_atomic      = 0u; // atomic `w2` kernel launches (all branches)
    uint64_t w2_atomic_bm16 = 0u; //   ... BM16 (decode / verify)
    uint64_t w2_atomic_bm64 = 0u; //   ... BM64 (prefill; one per code-type pass)
    uint64_t shared_seed    = 0u; // BF16 shared-down seed launches (`dst_f32 = sg * down . mid_sh`)
    uint64_t dst_memset     = 0u; // `hipMemsetAsync(dst_f32, 0)` issued by the atomic launcher
    uint64_t dec_w13        = 0u; // fused-q256 decode `w13` launches
    uint64_t dec_w13_shared = 0u; //   ... of which co-dispatch the BF16 shared `gate_up`
    uint64_t pf_w13         = 0u; // unified prefill `w13` kernel launches (one per code-type pass)
    uint64_t pf_w2          = 0u; // unified prefill BF16 `y_pair` `w2` kernel launches (one per code-type pass)
};
FitqP30W2Counters fitq_p30w2_counters() noexcept;
void fitq_reset_p30w2_counters_for_test() noexcept;

// ---- host eligibility predicates (gate + shape; the launchers additionally check their pointers) ----
// (2) `max_rows_per_expert in [1, 16]`, `inter_size == 256`, `w2_rot_in == 256`, `H % 128 == 0`, `128 <= H <= 2304`,
//     `rot_out in [1, 128]`, `topk != 0`, `num_experts in [1, 65535]`.
bool fitq_moe_dec_w13_p30w2_eligible(const FitqMoeParams& p, uint32_t w2_rot_in, uint32_t total_pairs,
                                     uint32_t max_rows_per_expert) noexcept;
// (3) ONE predicate for `w13` AND `w2` (so `reuse_tiles` stays valid in every combination): `code_mask` holds BOTH t4 and
//     t6, `max_rows_per_expert > 16`, the existing launchers take their BM64 branch (`MAGNETO_FITQ_W13_BM64` and the
//     `num_rows >= 1024 || total_pairs >= 32 * num_experts` rule, NOT BM128, NOT `MAGNETO_FITQ_MOE_BM64_1X8`), the P17 t4 / t6
//     split is ON (otherwise the legacy launch is already a single `kCT = -1` launch) and the P30 Slice C opt-in
//     (`MAGNETO_FITQ_MOE_PF_P30`) does not claim the layer.
bool fitq_moe_pf_unified_p30w2_eligible(const FitqMoeParams& p, uint32_t total_pairs,
                                        uint32_t max_rows_per_expert) noexcept;
// (1) gate ON, `total_pairs != 0`, `num_rows in [1, 65535]`, BM16 (`max_rows <= 16`) or BM64 (`max_rows > 16`, NOT BM128),
//     non-null `dst_f32` / `src_pair_i32` / `tile_ws`, and the shared contract described above.
bool fitq_moe_w2_atomic_sh_p30w2_eligible(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert,
                                          const void* dst_f32, const void* src_pair_i32, const void* tile_ws,
                                          const FitqBf16SharedArgs* shared) noexcept;

// ---- launchers ----
// Drop-in for `launch_fitq_moe_w13_t46_pf_p30` (identical arguments / output contract): (2) when eligible, else (3) when
// eligible (BM64 `kGather` path; needs `MAGNETO_FITQ_PF_P23`), else `launch_fitq_moe_w13_t46_pf_p30` verbatim. On the (2)
// path the `*_sorted` fallback scratch is not written; `mid_bf16_tmp` IS written (when non-null) with the legacy bits.
void launch_fitq_moe_w13_p30w2(void* stream,
                               const void* a_i8,                // [T, H] int8 (unsorted)
                               const void* amax_f32,            // [T]
                               const void* suma_i32,            // [T]
                               const void* expert_wts_f32,      // [T * topk]
                               const void* sorted_src_pair_i32, // [total_pairs] sorted slot -> pair
                               void* a_sorted_i8,               // fallback scratch [total_pairs, H]
                               void* amax_sorted_f32,           // fallback scratch [total_pairs]
                               void* suma_sorted_i32,           // fallback scratch [total_pairs]
                               void* wts_sorted_f32,            // fallback scratch [total_pairs]
                               const void* off_i32,
                               const void* w13_slab_u32,
                               const FitqExpertDesc* w13_descs_dev,
                               const void* w13_srow_f16,
                               const void* w13_osigns_u32,
                               const void* w2_sign_in_u32,
                               uint32_t w2_rot_in,
                               void* tile_ws,
                               void* mid_bf16_tmp,
                               void* mid_a8_out,
                               void* mid_amax_out,
                               void* mid_suma_out,
                               uint32_t total_pairs,
                               uint32_t max_rows_per_expert,
                               const FitqMoeParams& p,
                               const void* active_pairs_i32 = nullptr,
                               const FitqBf16SharedArgs* shared = nullptr);

// Drop-in for `launch_fitq_moe_w2_t46_pf_p30` (BF16 `y_pair` output): (3) when eligible, else that launcher verbatim.
void launch_fitq_moe_w2_p30w2(void* stream,
                              const void* mid_a8,
                              const void* mid_amax,
                              const void* mid_suma,
                              const void* off_i32,
                              const void* w2_slab_u32,
                              const FitqExpertDesc* w2_descs_dev,
                              const void* w2_srow_f16,
                              const void* w2_osigns_u32,
                              void* tile_ws,
                              void* y_pair_bf16_out,
                              uint32_t total_pairs,
                              uint32_t max_rows_per_expert,
                              const FitqMoeParams& p);

// (1) Explicit-`dst_f32` atomic `w2` (+ BF16 shared-down seed). Returns true iff it ran (then `dst_f32[T, H]` holds
// `shared + sum_k bf16(y_pair[pos(t, k)])` and NO scatter-combine / shared-combine launch is needed); false => NOTHING was
// launched and the caller runs its legacy `w2` + `launch_fitq_moe_scatter_combine_bf16` sequence. Reuses the BM16 / BM64
// tile list left by `w13` under exactly the legacy `p.reuse_tiles` rules.
bool launch_fitq_moe_w2_atomic_sh_p30w2(void* stream,
                                        const void* mid_a8,
                                        const void* mid_amax,
                                        const void* mid_suma,
                                        const void* off_i32,
                                        const void* w2_slab_u32,
                                        const FitqExpertDesc* w2_descs_dev,
                                        const void* w2_srow_f16,
                                        const void* w2_osigns_u32,
                                        const void* src_pair_i32, // [total_pairs] sorted slot -> pair (`tok = pair / topk`)
                                        void* tile_ws,
                                        void* dst_f32,            // [T, H] F32
                                        uint32_t total_pairs,
                                        uint32_t max_rows_per_expert,
                                        const FitqMoeParams& p,
                                        const FitqBf16SharedArgs* shared = nullptr,
                                        bool dst_pre_seeded = false);

namespace detail {
// Internal plumbing between `fitq_wmma.hip` (launchers) and `moe_fitq.hip` (gates / counters / seed kernel).
enum class FitqP30W2Event : uint32_t {
    W2AtomicBm16 = 0u,
    W2AtomicBm64,
    SharedSeed,
    DstMemset,
    DecW13,
    DecW13Shared,
    PfW13,
    PfW2,
};
void fitq_p30w2_record(FitqP30W2Event ev) noexcept;
// BF16 shared-down seed: `dst_f32[t, n] = sg[t] * sum_i down_w[n, i] * mid[t, i]` (`T <= 16`, `H % 16 == 0` handled by
// bounds checks, `Is <= 512`, `Is % 8 == 0`); plain F32 stores. Caller has checked `fitq_bf16_shared_fuse_eligible`.
void fitq_p30w2_launch_shared_seed(void* stream, const FitqBf16SharedArgs& shared, uint32_t T, uint32_t H,
                                   void* dst_f32);
} // namespace detail

} // namespace magneto::kernels
