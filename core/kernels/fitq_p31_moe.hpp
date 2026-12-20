#pragma once

// kernels/fitq_p31_moe.hpp — Pure-C++20 Host-Callable Phase 31 Wave 1 FITQ MoE Launchers
//
// ZERO `<hip/hip_runtime.h>` leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Kernels + launchers + eligibility predicates live in `kernels/fitq_wmma.hip` (appended section 8: they instantiate the
// SAME anonymous-namespace K-loop / epilogue templates as the legacy paths, which is what makes them 0-bit-diff by
// construction); gates, test overrides and launch counters live in `kernels/fitq_p31_moe.hip`. Both TUs build IEEE-strict
// (`-O3 -fno-fast-math -ffp-contract=off`); every compute kernel uses LDS-only barriers (`s_wait_dscnt 0; s_barrier`,
// `g_inv = 0`). NOTE: never rename either file to match the `_wmma` / `wmma_` fast-math rule of `cmake/HipR9700.cmake`.
//
// Gates (each read ONCE from the environment on first use, default ON, exactly `"0"` disables => the launchers below take
// their documented fallback verbatim; `fitq_p31_moe_set_*_override_for_test(-1 / 0 / 1)` = cached env / force OFF / force
// ON, tests MUST restore -1). Gates only select which kernels / grids are launched on the host => HipGraph-capture safe.
//
// `kCT` (compile-time code-type restriction, derived on the host from the layer's static `FitqMoeParams::code_mask`, which
// MUST be a superset of the real code types): 0x10 -> 4 (t4 only), 0x40 -> 6 (t6 only), 0x50 -> -3 (t4 / t6 2-way switch),
// anything else (incl. 0 = "unknown") -> -4 = ALL 7 code types in ONE launch (block-uniform switch on the tile's expert
// code type, zero divergence). Independent of `MAGNETO_FITQ_DEC_P23` / `MAGNETO_FITQ_MOE_T46_*_P17`: P31 never splits a
// stage into per-code-type passes.
//
// 1. `MAGNETO_FITQ_MOE_DEC_UNIFIED_P31` — `launch_fitq_moe_w13_p31`: decode / verify (`max_rows_per_expert <= 16`) `w13`
//    for `I == 256 && w2_rot_in == 256` (TP = 2). ONE 512-thread WG per BM16 tile (16 waves x {gate, up} 16-column tile
//    pair = the whole 256-column row) with the fused SwiGLU + WHT-256 + A8 quantize epilogue (`mid_bf16` / `mid_a8` /
//    `mid_amax` / `mid_suma`), ONE launch for every `code_mask` (kCT = -4 when other code types are present), per-tile
//    row-count specialization with a FIXED threshold (`rows == 1` / `rows == 2`: exact-row SIMT `v_dot4` K-loops over only
//    the real rows; `rows >= 3`: BM16 `v_wmma_i32_16x16x16_iu8`), and the optional BF16 shared `gate_up` co-dispatched on
//    extra WGs of the same grid (`FitqBf16SharedArgs`, identical contract to `launch_fitq_moe_w13_p30w2`). Same BM16 tile
//    list / reuse rule as the legacy launcher (=> `w2` may keep `reuse_tiles`). 0-bit-diff vs the legacy `tiled_gather`
//    `w13` + `k_fitq_rotate_quant_a8_expert` (+ shared `mid` / `sg`).
// 2. `MAGNETO_FITQ_MOE_W2_COMB_P31` — `launch_fitq_moe_w2_comb_p31`: deterministic ZERO-atomic fused `w2` + scatter-combine
//    (+ BF16 `shared_down`) for `T <= 16`. Grid `(H / 128, T)`: each WG owns (token row `t`, 128 output columns), stages the
//    `topk` sorted `mid_a8` rows of token `t` ONCE, runs one exact SIMT `v_dot4` GEMV per slot, the strict R_out^{-1}
//    Hadamard + out-signs + BF16 rounding per slot (the exact value the legacy `y_pair` holds), and sums the slots in
//    canonical order k = 0..topk-1 (skipping `pos < 0`) starting from `0.0f`, then adds `sg[t] * shared_down[t, n]` LAST
//    (`rt + sg * a`, `bf_dot8` + `wave32_sum` lane partition of `k_fitq_moe_scatter_combine_shared_bf16`). ZERO atomics,
//    ZERO `y_pair` global round trip, NO `k_fitq_moe_scatter_combine*` launch, NO tile list. Output row `t` depends only on
//    token `t`'s pairs => 0-bit-diff vs `w2` + `launch_fitq_moe_scatter_combine_bf16` AND `rows_exact` (T = 1 == T = k).
// 3. `MAGNETO_FITQ_MOE_PF_ALL_P31` — `launch_fitq_moe_w2_p31` (BF16 `y_pair`) / `launch_fitq_moe_w2_atomic_sh_p31` (F32
//    atomic, BF16-rounded terms): prefill (`max_rows_per_expert > 16`, BM64 branch) `w2` in exactly ONE launch for every
//    `code_mask` (no `kCT = -2` + `kCT = -3` double launch). Large buckets (`total_pairs >= 64 * num_experts`, i.e. an
//    average of >= 64 rows / expert; 8K prefill averages 256) run a NEW BM = 128 / BK = 128 double-buffered IU8 WMMA
//    kernel (8 N-waves x 16 cols x 8 M-tiles, empty 16-row M-sub-tiles skipped block-uniformly, LDS 37,888 B) on a freshly
//    built BM128 tile list (it IGNORES `p.reuse_tiles`: `w13` left a BM64 list); smaller buckets run the existing BM64
//    `kCT` in {4, 6, -3, -1} kernel ONCE on the (reused) BM64 list. Unchanged int32 K-tile order + verbatim epilogue =>
//    `y_pair` 0-bit-diff vs the legacy P17 split; the atomic variant differs from `y_pair + combine` only in FP32 add order
//    (exactly like `launch_fitq_moe_w2_atomic_sh_p30w2`, which it falls back to for decode / ineligible shapes).

#include "fitq_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// ---- gates (`*_enabled()` = test override if >= 0, else the cached env value; default ON, exactly `"0"` disables) ----
bool fitq_p31_moe_dec_unified_enabled() noexcept; // MAGNETO_FITQ_MOE_DEC_UNIFIED_P31
bool fitq_p31_moe_w2_comb_enabled() noexcept;     // MAGNETO_FITQ_MOE_W2_COMB_P31
bool fitq_p31_moe_pf_all_enabled() noexcept;      // MAGNETO_FITQ_MOE_PF_ALL_P31

// Test overrides: -1 = cached env, 0 = force OFF, 1 = force ON (tests MUST restore -1).
void fitq_p31_moe_set_dec_unified_override_for_test(int mode);
void fitq_p31_moe_set_w2_comb_override_for_test(int mode);
void fitq_p31_moe_set_pf_all_override_for_test(int mode);

// Launch counters (host-side, incremented once per P31 kernel launch / memset issued by a P31 launcher; never touched by
// the fallbacks). Captured launches count at capture time only (HipGraph replays never touch them).
struct FitqP31MoeCounters {
    uint64_t dec_w13         = 0u; // unified decode `w13` launches
    uint64_t dec_w13_shared  = 0u; //   ... of which co-dispatch the BF16 shared `gate_up`
    uint64_t dec_w13_all     = 0u; //   ... of which run `kCT = -4` (layer holds code types other than t4 / t6)
    uint64_t w2_comb         = 0u; // fused deterministic `w2` + combine launches
    uint64_t w2_comb_shared  = 0u; //   ... of which fuse the BF16 `shared_down`
    uint64_t pf_w2           = 0u; // single-launch prefill `w2` kernel launches (BF16 `y_pair` + atomic)
    uint64_t pf_w2_bm128     = 0u; //   ... BM128 / BK128 kernel
    uint64_t pf_w2_bm64      = 0u; //   ... BM64 kernel
    uint64_t pf_w2_atomic    = 0u; //   ... with the F32 atomic (BF16-rounded) epilogue
    uint64_t pf_tiles_bm128  = 0u; // BM128 tile-list builds issued by the PF launchers
    uint64_t pf_dst_init     = 0u; // `dst_f32` memsets / shared seeds issued by `launch_fitq_moe_w2_atomic_sh_p31`
};
FitqP31MoeCounters fitq_p31_moe_counters() noexcept;
void fitq_p31_moe_reset_counters_for_test() noexcept;

// ---- Wave 2: `MAGNETO_FITQ_MOE_W2_BM64_1PASS_P31W2` (default ON, exactly "0" disables; defined in `fitq_wmma.hip`) ----
// Prefill (BM64 branch) `w2` whose layer needs the `kCT = -2` "other" pass plus >= 1 t4 / t6 pass runs ONE `kCT = -1` launch
// on the BM64 tile list `w13` left (zero tile rebuild under the legacy `reuse_tiles` rule). Hooked INSIDE
// `launch_fitq_moe_w2_p30w2` (no caller change). 0-bit-diff (same per-expert K-loop bodies).
// NOT implemented (no profiler / compiler available in the authoring session; see STATE): MAGNETO_FITQ_MOE_BM64_DB_P31W2,
// MAGNETO_FITQ_MOE_DEC_W13_FAST_P31W2.
struct FitqP31MoeW2OnePassCounters {
    uint64_t launches = 0u; // single-launch `w2` passes issued
    uint64_t saved    = 0u; // legacy kernel launches avoided
};
bool fitq_p31_moe_w2_bm64_1pass_enabled() noexcept;
void fitq_p31_moe_set_w2_bm64_1pass_override_for_test(int mode); // -1 = env, 0 = OFF, 1 = ON
FitqP31MoeW2OnePassCounters fitq_p31_moe_w2_bm64_1pass_counters() noexcept;
void fitq_p31_moe_w2_bm64_1pass_reset_counters_for_test() noexcept;
bool fitq_moe_w2_bm64_1pass_p31w2_eligible(const FitqMoeParams& p, uint32_t total_pairs,
                                           uint32_t max_rows_per_expert) noexcept;

// ---- Phase 33 (`p33-fitq-moe-dec`): two independent gates (`comb` default ON; `w13_dec` opt-in default OFF after Slot 1 pruning) ----
// (A) `MAGNETO_FITQ_MOE_COMB_P33` (default 1; ONLY exact `"0"` disables): `k_fitq_moe_scatter_combine_shared_bf16_p33` (kernel in
//     `moe_fitq.hip`) replaces the `shared_bf16` / `shared_bf16_p25` fused scatter-combine inside
//     `launch_fitq_moe_scatter_combine_bf16` for `T <= 16, H == 2048, topk == 8, Is <= 256` (0-bit-diff, `rows_exact`).
// (B) `MAGNETO_FITQ_MOE_W13_DEC_P33` (opt-in default 0; ONLY exact `"1"` enables): `k_fitq_moe_w13_het_a8_wmma_bm16_tiled_q256_p33`
//     (kernel in `fitq_wmma.hip` section 8d, hooked at the top of `launch_fitq_moe_w13_p31`): decode `w13` (`I == 256`, `w2_rot_in == 256`,
//     t4 / t6 layers, i.e. `code_mask` 0x10 / 0x40 / 0x50) with nontemporal weight loads + 2-stage tile prefetch + the fused WHT-256 / A8
//     epilogue; 0-bit-diff vs `k_fitq_moe_w13_het_a8_wmma_bm16_tiled` + `k_fitq_rotate_quant_a8_expert_fast256`.
// Env read ONCE per process; override: -1 = cached env, 0 = force OFF, 1 = force ON (values > 1 -> 1, < -1 -> -1).
bool fitq_p33_moe_env_parse(const char* v) noexcept;    // nullptr / "" / anything but exactly "0" -> true
bool fitq_p33_moe_opt_in_parse(const char* v) noexcept; // ONLY exact "1" -> true
bool fitq_p33_moe_comb_enabled() noexcept;              // MAGNETO_FITQ_MOE_COMB_P33 (default ON)
bool fitq_p33_moe_w13_dec_enabled() noexcept;           // MAGNETO_FITQ_MOE_W13_DEC_P33 (opt-in default OFF)
void fitq_p33_moe_set_comb_override_for_test(int mode);
void fitq_p33_moe_set_w13_dec_override_for_test(int mode);
int  fitq_p33_moe_get_comb_override_for_test() noexcept;
int  fitq_p33_moe_get_w13_dec_override_for_test() noexcept;
struct FitqP33MoeCounters {
    uint64_t comb           = 0u; // P33 combine kernel launches enqueued (capture time only under a HipGraph)
    uint64_t w13_dec        = 0u; // P33 decode `w13` kernel launches enqueued
    uint64_t w13_dec_shared = 0u; //   ... of which co-dispatch the BF16 shared `gate_up`
};
FitqP33MoeCounters fitq_p33_moe_counters() noexcept;
void fitq_p33_moe_reset_counters_for_test() noexcept;
// Eligibility (gate + shape; the launchers additionally check pointers / alignment).
//   comb: gate, `fitq_bf16_shared_fuse_eligible`, `1 <= T <= 16`, `H == 2048`, `topk == 8`, `Is <= 256`, `Is % 8 == 0`.
bool fitq_moe_comb_p33_eligible(const FitqBf16SharedArgs* shared, uint32_t T, uint32_t H, uint32_t topk) noexcept;
//   w13 : gate, `max_rows_per_expert in [1, 16]`, `I == 256 == w2_rot_in`, `H % 128 == 0`, `128 <= H <= 2304`,
//         `rot_out in [1, 128]`, `topk != 0`, `num_experts in [1, 65535]`, `code_mask & 0x7F` in {0x10, 0x40, 0x50}.
bool fitq_moe_w13_dec_p33_eligible(const FitqMoeParams& p, uint32_t w2_rot_in, uint32_t total_pairs,
                                   uint32_t max_rows_per_expert) noexcept;

// ---- host eligibility predicates (gate + shape; the launchers additionally check their pointers) ----
// (1) `max_rows_per_expert in [1, 16]`, `inter_size == 256`, `w2_rot_in == 256`, `H % 128 == 0`, `128 <= H <= 2304`,
//     `rot_out in [1, 128]`, `topk != 0`, `num_experts in [1, 65535]` (the P30W2 decode shape contract).
bool fitq_moe_dec_unified_p31_eligible(const FitqMoeParams& p, uint32_t w2_rot_in, uint32_t total_pairs,
                                       uint32_t max_rows_per_expert) noexcept;
// (2) `num_rows (T) in [1, 16]`, `topk in [1, 16]`, `topk * inter_size <= 8192`, `H % 128 == 0`, `I % 128 == 0`,
//     `H, I >= 128`, `rot_out` a power of two in [1, 128], `num_experts in [1, 65535]`, `total_pairs != 0`.
bool fitq_moe_w2_comb_p31_eligible(const FitqMoeParams& p, uint32_t total_pairs) noexcept;
// (3) gate ON, `max_rows_per_expert > 16`, the legacy launchers take their BM64 branch (`fitq_moe_w13_uses_bm64`, NOT
//     BM128 (`MAGNETO_FITQ_MOE_BM128_PF_P17`), NOT `MAGNETO_FITQ_MOE_BM64_1X8`), the P30 Slice C opt-in does not claim the
//     layer, `(H | I) % 128 == 0`, `num_experts in [1, 65535]`, `topk != 0`.
bool fitq_moe_pf_all_p31_eligible(const FitqMoeParams& p, uint32_t total_pairs, uint32_t max_rows_per_expert) noexcept;
// (3) which kernel an eligible PF launch runs: true => BM128 / BK128 (`total_pairs >= 64 * num_experts`), false => BM64.
bool fitq_moe_pf_all_p31_uses_bm128(const FitqMoeParams& p, uint32_t total_pairs) noexcept;

// ---- launchers ----
// (1) Drop-in for `launch_fitq_moe_w13_p30w2` (identical arguments / output contract): the P31 unified decode `w13` when
// eligible (needs `sorted_src_pair_i32`, `tile_ws`, `off_i32`, `w2_sign_in_u32`, `mid_a8/amax/suma_out`, and
// `active_pairs_i32 == nullptr`), else `launch_fitq_moe_w13_p30w2` verbatim. On the P31 path the `*_sorted` fallback
// scratch is not written; `mid_bf16_tmp` IS written (when non-null) with the legacy bits.
void launch_fitq_moe_w13_p31(void* stream,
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

// (2) Fused deterministic `w2` + scatter-combine (+ BF16 shared down). Returns true iff it ran; then the destination holds
// EXACTLY what `w2` (BF16 `y_pair`) + `launch_fitq_moe_scatter_combine_bf16(y_pair, tok_pair_pos, out_ptr, T, topk, H,
// out_is_f32, shared)` would write:
//   - `fitq_bf16_shared_fuse_eligible(shared, T, H)`: `shared->sh_out[t, n] = rt + sg[t] * (mid_sh[t] . down_w[n])` in
//     `shared->sh_out_is_f32` format (`out_ptr` / `out_is_f32` are NOT used, like the legacy combine);
//   - otherwise `out_ptr[t, n] = rt` (F32 if `out_is_f32`, else BF16-RNE).
// false => NOTHING was launched (caller keeps its legacy `w2` + combine sequence). `p.num_rows` = T, `p.topk`, `p.num_experts`,
// `p.hidden_size`, `p.inter_size`, `p.rot_out` are used; NO tile list / `off_i32` is read (safe right after any `w13`).
bool launch_fitq_moe_w2_comb_p31(void* stream,
                                 const void* mid_a8,           // [total_pairs, I] int8 (sorted rows)
                                 const void* mid_amax,         // [total_pairs]
                                 const void* mid_suma,         // [total_pairs]
                                 const void* topk_ids_i32,     // [T * topk] expert of pair (t, k)
                                 const void* tok_pair_pos_i32, // [T * topk] sorted row of pair (t, k) (< 0 => skipped)
                                 const void* w2_slab_u32,
                                 const FitqExpertDesc* w2_descs_dev,
                                 const void* w2_srow_f16,
                                 const void* w2_osigns_u32,
                                 void* out_ptr,                // [T, H] (unused when the shared expert is fused)
                                 bool out_is_f32,
                                 uint32_t total_pairs,
                                 const FitqMoeParams& p,
                                 const FitqBf16SharedArgs* shared = nullptr);

// (3) Drop-in for `launch_fitq_moe_w2_p30w2` (BF16 `y_pair` output): the single-launch P31 prefill `w2` when eligible,
// else `launch_fitq_moe_w2_p30w2` verbatim. On the BM128 path `tile_ws` is rebuilt with a BM128 list (it then no longer
// holds the `w13` BM64 list; nothing downstream of `w2` reads it).
void launch_fitq_moe_w2_p31(void* stream,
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

// (3) Drop-in for `launch_fitq_moe_w2_atomic_sh_p30w2` (identical arguments, return value and `dst_f32` contract): on the
// PF_ALL-eligible prefill shapes the `dst_f32` init (shared seed / memset / caller pre-seeded) is followed by ONE P31
// atomic `w2` launch (BF16-rounded terms, `unsafeAtomicAdd`); everything else (decode BM16, ineligible) is forwarded to
// `launch_fitq_moe_w2_atomic_sh_p30w2` verbatim (so its gate / eligibility still decide whether anything runs).
bool launch_fitq_moe_w2_atomic_sh_p31(void* stream,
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
// Internal plumbing between `fitq_wmma.hip` (launchers) and `fitq_p31_moe.hip` (gates / counters).
enum class FitqP31MoeEvent : uint32_t {
    DecW13 = 0u,
    DecW13Shared,
    DecW13All,
    W2Comb,
    W2CombShared,
    PfW2Bm128,
    PfW2Bm64,
    PfW2Atomic,
    PfTilesBm128,
    PfDstInit,
    kCount,
};
void fitq_p31_moe_record(FitqP31MoeEvent ev) noexcept;
void fitq_p33_moe_record_comb() noexcept;
void fitq_p33_moe_record_w13_dec(bool shared) noexcept;
} // namespace detail

} // namespace magneto::kernels
