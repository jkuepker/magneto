#pragma once

// kernels/fitq_p31_dense.hpp — Pure-C++20 Host-Callable Phase 31 Wave 1 Dense FITQ Launchers (`p31w1-fitq-dense`)
//
// ZERO `<hip/hip_runtime.h>` / hipBLASLt leakage (streams are `void*`): safe to include from any pure C++20 host TU.
// Implemented in `kernels/fitq_p31_dense.hip` (its own TU, IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`: the file
// name does not match the `(attn_prefill|_wmma|wmma_)` fast-math rule of `cmake/HipR9700.cmake`). hipBLASLt is used ONLY
// inside that TU (guarded by `MAGNETO_HAS_HIPBLASLT`, which `magneto::hipblaslt` defines for the device library).
//
// Both launchers are DROP-IN replacements of the P30W2 launchers (identical leading argument lists) that self-dispatch:
// with every gate OFF (or an ineligible shape / pointer set) they call the launcher they replace VERBATIM, so swapping a
// call site reproduces today's dispatch exactly. Gates are read ONCE from the environment (test overrides aside) and only
// select which kernel / grid is launched => HipGraph capture / replay safe.
//
// Exactness contract (every P31 path is 0-bit-diff vs `launch_fitq_dense_a8_wmma`, `launch_fitq_dense_a8_simt` and
// `launch_fitq_dense_p8_p30w2`): the int32 dot products are exact (wrapping int32 sums are order-free, the WMMA K-dim is
// permuted identically on A and B) and the FP32 epilogue is the verbatim IEEE expression sequence
//     tok_s = (amax / 127.0f) * unit * (1.0f / 256.0f);  bias = float(c256) * float(suma)   (Plain8: unit 1, c256 128*256)
//     v     = (256.0f * float(acc) - bias) * tok_s * s_row  -> R_out^{-1} (wave32 WHT, 1 / sqrtf(rot_out))
//           -> * out_sign (rot_out > 1) -> F32 or BF16-RNE (`out_stride`, `split2` = `y_out2` + `split_n`).
// Every output row depends only on its own token => `rows_exact` (M = 1 == M = 2..16).
//
// 1. `MAGNETO_FITQ_P8_BLASLT_PF_P31` (default ON, ONLY the exact string "0" disables): Plain8 prefill (`M >= 256`) as
//    hipBLASLt `I8 x I8 -> I32` (`HIPBLAS_COMPUTE_32I`, TN, int32 alpha = 1 / beta = 0) + ONE fused bandwidth-bound epilogue
//    kernel per row chunk (`k_fitq_p31_dense_bl_epi`: exact int32 accumulator reconstruction, verbatim FP32 epilogue,
//    register WHT `rot_out` 1..128, out signs, BF16 / F32, `out_stride`, `split2`).
//    - Plain8 weights are UNSIGNED (`u8`, zero point 128) while hipBLASLt int8 is `s8 x s8`. The GEMM therefore consumes a
//      SIGNED copy `w_s8 = w_u8 ^ 0x80` (== `w_u8 - 128` as int8), built ONCE at load time with
//      `launch_fitq_p31_dense_p8_to_s8` (same `[N, K]` row-major layout, +N*K bytes of VRAM per matrix). The epilogue
//      recomputes the exact token row sum `rs = sum_k a_i8[m, k]` from `a_i8` itself (one WG per row, `v_dot4_i32_iu8`
//      with an all-ones operand), reconstructs `acc_u8 = acc_s8 + 128 * rs` in wrapping int32 (bit-identical to the
//      WMMA / SIMT accumulator) and then evaluates the verbatim expression above; `sum_a_i32` only enters the FP32 bias,
//      exactly as in every other FITQ kernel (no extra precondition on `sum_a_i32`).
//    - Scratch (`FitqP31DenseBlasltArgs::ws`, startup-allocated, >= 256-B aligned, never allocated here): the first
//      `kFitqP31BlasltAlgoWsBytes` (capped at `ws_bytes / 4`, 256-B rounded) are the hipBLASLt workspace, the rest holds the
//      I32 accumulator of ONE row chunk `[Mc, N]`. `Mc = min(M, rest / (N * 4))` rounded down to a multiple of 256
//      (`Mc >= 256` required, else fallback). W2: EVERY chunk height is a multiple of 256 (chunks of `Mc`, the last one
//      `(M - m0) & ~255`), so the pinned-algo key set stays bounded ({256, 512, .., Mc} per (N, K)) for arbitrary prefill
//      lengths; the `M % 256` tail rows run through the GEMM fallback (W2 GEMM or `launch_fitq_dense_p8_p30w2`, exact).
//    - Algos are selected by `hipblasLtMatmulAlgoGetHeuristic` and pinned per `(device, Mc, N, K, workspace cap)` together
//      with the descriptors / layouts (negative results are cached too). The per-device hipBLASLt handle and every cache
//      entry are created on the host ONLY outside stream capture: a cache miss while the stream is capturing falls back
//      (exact) and counts `bl_fallback`. Call `fitq_p31_dense_blaslt_prepare` at startup / warm-up for every prefill
//      `(M, N, K)` that will be captured. Replays launch exactly the captured kernels: zero allocations, zero host work.
//    - Fallback (exact, `bl_fallback` counted when the gate + shape were eligible): `w_s8 == nullptr`, `ws == nullptr`,
//      workspace too small for `Mc >= 256`, misaligned pointers (16 B for `a_i8` / `w_s8`, 256 B for `ws`), hipBLASLt
//      unsupported / failed, or a capture-time cache miss => `launch_fitq_dense_p8_p30w2` (BM 64/128 INT8 WMMA GEMM).
//    Eligible iff (`fitq_p31_dense_blaslt_pf_eligible`): gate ON, Plain8, `M >= kFitqP31BlasltMinM`, `K % 64 == 0`,
//    `K >= 64`, `N % 4 == 0`, `N >= 128`, `rot_out` a power of two in [1, 128] (+ `out_signs != nullptr` if `rot_out > 1`).
//
// 2. `MAGNETO_FITQ_DENSE_DEC_P31` (default ON, ONLY the exact string "0" disables): decode / verify `1 <= M <= 16`.
//    a) WMMA dispatch threshold 8 -> 4: `launch_fitq_p31_dense_simt` (the SIMT call-site drop-in) sends `4 <= M <= 7`
//       Plain8 AND Packed launches to the WMMA dispatcher (`launch_fitq_p31_dense_wmma`, i.e. the P31 LDS kernel below
//       when eligible, else the P30W2 / bm16 / fused-Split-K INT8 WMMA chain with the caller's Split-K scratch). INT8 WMMA
//       is integer-exact => 0-bit-diff vs SIMT A8 (`fitq_p31_dense_wmma_min_m()` reports the effective threshold).
//    b) `k_fitq_p31_dense_dec<CT, IS_P8, NW, KW, TPW, ROT>`: NO Split-K scratch, NO global atomics, NO fences (=> 0
//       `global_inv`), PRIV = 0. One workgroup owns BN = 16 * NW * TPW output columns and the WHOLE K range: NW N-waves x
//       KW K-waves, every wave owns TPW 16-column N-tiles and the interleaved 64-K chunks `kw, kw + KW, ...` with a
//       2-stage (double-buffered) register prefetch ring (chunk c + KW in flight while chunk c is multiplied; decode
//       weights streamed non-temporally). Stage 1: every K-wave stores its exact int32 WMMA tile into its OWN LDS slice
//       (plain `ds_store`, no LDS atomics, no zero-fill pass); ONE LDS-only barrier (`s_wait_dscnt 0; s_barrier`).
//       Stage 2: the fused epilogue sums the KW slices (wrapping int32 => order-free) and runs the verbatim FP32 epilogue.
//         - `rot_out > 1`  : BN = 128 (the WHT spans the 128-column group), NW 4 x KW 4 x TPW 2 = 512 threads, 33 KiB LDS.
//         - `rot_out == 1` : `N >= 4096` -> BN = 32 (NW 1 x KW 8 x TPW 2, 256 threads, 18 KiB LDS); `N < 4096` (reachable
//                            via the min-N override) -> BN = 16 (TPW 1, 10 KiB LDS) for 2x the workgroups (CU fill).
//       Plain8: 32 contiguous K bytes per lane per chunk (`uint4` x 2), WMMA step `ks` uses bytes `[32 k_half + 8 ks, +8)`
//       on A and B alike. Packed (t2..t6): non-temporal trellis tile words, register-decoded with the normative
//       `unpack_tile_16x16_regs<CT>` (A uses the decoder's permutation: bytes `[16 ks + 8 k_half, +8)`), per-code
//       `kC256` and `p.unit`. A rows `>= M` are never loaded (no 16-row padding traffic).
//       Eligible iff (`fitq_p31_dense_dec_eligible`): gate ON, Plain8 or Packed, `1 <= M <= 16`, `K % 64 == 0`, `K >= 64`,
//       `fitq_p31_dense_dec_min_n() <= N <= kFitqP31DecMaxN` (default min N 4096 = 32 column groups of 128), Packed:
//       `N % 16 == 0`, `rot_out` a power of two in [1, 128]. Launchers additionally require 16-byte aligned `a_i8`, 16-byte
//       (Plain8) / 4-byte (Packed) aligned `w_payload` and `out_signs != nullptr` when `rot_out > 1`.
//       `M in [1, 3]` stays on the SIMT A8 kernel unless `MAGNETO_FITQ_DENSE_DEC_P31_SMALL_M=1` (default OFF, opt-in: the
//       P30W2 A/B showed WMMA-for-small-M decode does not win by default) routes it to the P31 LDS kernel.
//
// ---- Wave 2 ----
// 3. `MAGNETO_FITQ_P8_PF_GEMM_W2_P31` (default ON, ONLY "0" disables): `k_fitq_p31_dense_pf_w2`, Plain8 prefill GEMM
//    BM = 128 x BN = 256 x BK = 64, 512 threads as a 4 (M) x 4 (N) wave grid (32 x 64 per wave = 8 accumulators): half
//    the LDS A-fragment reads per WMMA and ~27% fewer global bytes per MAC than `k_fitq_p8_pf_gemm_p30w2<128>`, same
//    double-buffered LDS A / 2-deep `uint4` B register ring / one LDS-only barrier per chunk / L2-swizzled padded grid,
//    LDS-staged 32 x 256 epilogue passes (verbatim FP32 epilogue, WHT, out signs, BF16 / F32, `out_stride`, `split2`).
//    0 extra VRAM, 0-bit-diff vs `launch_fitq_dense_p8_p30w2` / `launch_fitq_dense_a8_wmma`.
//    Eligible iff (`fitq_p31_dense_pf_w2_eligible`): gate ON, Plain8, `M >= 65`, `K % 64 == 0`, `K >= 64`, `N >= 1`,
//    `rot_out` power of two in [1, 128], and `ceil(M / 128) * ceil(N / 256) >= fitq_p31_dense_pf_w2_min_blocks()`
//    (default 128 = 2 WGs per CU; fewer tiles keep the BM 64 / 128 P30W2 kernel for CU fill). Launchers additionally
//    require 16-byte aligned `a_i8` / `w_payload` and `out_signs != nullptr` if `rot_out > 1`.
//    Used as the final GEMM stage of `launch_fitq_p31_dense_wmma` (and for the hipBLASLt `M % 256` tail rows).
// 4. `MAGNETO_FITQ_DENSE_DEC_P31_W2` (default ON, ONLY "0" disables; requires `MAGNETO_FITQ_DENSE_DEC_P31` ON): Plain8
//    `k_fitq_p31_dense_dec<.., kKC = 128>`: 64 contiguous K bytes per lane per weight row per chunk (2x bytes in flight
//    per wave at the same 2-stage ring, half the K-loop trips), same LDS slice reduction / epilogue => 0-bit-diff,
//    `rows_exact`. Configs: `rot_out > 1` BN 128 (4 x 4 x 2, 512 threads); `rot_out == 1` BN 16 (1 x 8 x 1) for
//    `N < kFitqP31DecW2Bn32MinN` (N = 2048: 128 WGs, 4096: 256 WGs) else BN 32 (1 x 8 x 2).
//    Eligible iff (`fitq_p31_dense_dec_w2_eligible`): both decode gates ON, Plain8, `1 <= M <= 16`, `K % 128 == 0`,
//    `N <= kFitqP31DecMaxN`, `rot_out` power of two in [1, 128], `N >= fitq_p31_dense_dec_w2_min_n()` (rot_out == 1,
//    default 2048 => takes the N = 2048 shapes from `bm16_splitk_fused`) / `N >= fitq_p31_dense_dec_w2_rot_min_n()`
//    (rot_out > 1, default 4096: below that a BN = 128 kernel has < 32 WGs). Packed keeps the W1 kernel.
//
// Fallback chains: `launch_fitq_p31_dense_wmma`: P31 blaslt prefill -> P31 W2 decode -> P31 LDS decode -> P31 W2 prefill
// GEMM -> `launch_fitq_dense_p8_p30w2`. `launch_fitq_p31_dense_simt`: (M in [4, 7] -> `launch_fitq_p31_dense_wmma`) ->
// (small-M opt-in -> P31 W2 / W1 LDS decode) -> `launch_fitq_dense_a8_simt_p30w2`.

#include "fitq_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitqP31BlasltMinM       = 256u;
inline constexpr uint32_t kFitqP31BlasltChunkAlign = 256u;          // row-chunk granularity of the I32 accumulator
inline constexpr uint64_t kFitqP31BlasltAlgoWsBytes = 32ULL << 20;  // hipBLASLt workspace cap (<= ws_bytes / 4)
// Recommended startup scratch: 32 MiB hipBLASLt workspace + 96 MiB I32 accumulator (e.g. 4096 x 6144 single chunk).
inline constexpr uint64_t kFitqP31BlasltWsBytesDefault = 128ULL << 20;
inline constexpr uint32_t kFitqP31DecMaxM          = 16u;
inline constexpr uint32_t kFitqP31DecMaxN          = 16384u;  // larger N (lm_head vocab slices) keeps its own GEMV
inline constexpr uint32_t kFitqP31DecMinNDefault   = 4096u;   // = 32 column groups of 128 (CU fill without Split-K)
inline constexpr uint32_t kFitqP31WmmaMinM         = 4u;      // lowered WMMA threshold (was 8 = `MAGNETO_FITQ_WMMA_MIN_M`)
// Wave 2
inline constexpr uint32_t kFitqP31PfW2MinM              = 65u;    // same as the P30W2 prefill GEMM
inline constexpr uint32_t kFitqP31PfW2MinBlocksDefault  = 128u;   // `MAGNETO_FITQ_P8_PF_GEMM_W2_P31_MIN_BLOCKS`
inline constexpr uint32_t kFitqP31DecW2MinNDefault      = 2048u;  // `MAGNETO_FITQ_DENSE_DEC_P31_W2_MIN_N`     (rot 1)
inline constexpr uint32_t kFitqP31DecW2RotMinNDefault   = 4096u;  // `MAGNETO_FITQ_DENSE_DEC_P31_W2_ROT_MIN_N` (rot > 1)
inline constexpr uint32_t kFitqP31DecW2Bn32MinN         = 8192u;  // rot 1: BN 16 below, BN 32 at / above

// hipBLASLt prefill inputs that the drop-in signature does not carry. All pointers are startup-allocated device memory.
struct FitqP31DenseBlasltArgs {
    const void* w_s8     = nullptr; // [N, K] int8 = w_u8 ^ 0x80 (`launch_fitq_p31_dense_p8_to_s8`), 16-B aligned; nullptr => fallback
    void*       ws       = nullptr; // scratch [hipBLASLt workspace | I32 accumulator chunk], 256-B aligned; nullptr => fallback
    uint64_t    ws_bytes = 0u;
};

// ---- gates (`*_enabled()` = test override if >= 0, else the cached env value; env exactly "0" disables) ----
bool fitq_p31_dense_blaslt_pf_enabled() noexcept;   // MAGNETO_FITQ_P8_BLASLT_PF_P31        (default ON)
bool fitq_p31_dense_dec_enabled() noexcept;         // MAGNETO_FITQ_DENSE_DEC_P31           (default ON)
bool fitq_p31_dense_dec_small_m_enabled() noexcept; // MAGNETO_FITQ_DENSE_DEC_P31_SMALL_M   (default OFF, "1" enables)

// Test overrides: -1 = cached env, 0 = force OFF, 1 = force ON (tests MUST restore -1).
void fitq_p31_dense_set_blaslt_pf_override_for_test(int mode);
void fitq_p31_dense_set_dec_override_for_test(int mode);
void fitq_p31_dense_set_dec_small_m_override_for_test(int mode);
// Effective decode min N (test override if > 0, else `MAGNETO_FITQ_DENSE_DEC_P31_MIN_N` (decimal, 0 / unparsable =
// default) else `kFitqP31DecMinNDefault`). Test override: <= 0 = env / default, > 0 = that value (tests MUST restore 0).
uint32_t fitq_p31_dense_dec_min_n() noexcept;
void     fitq_p31_dense_set_dec_min_n_override_for_test(int min_n);
// Test-only cap on the I32 accumulator chunk height (forces multi-chunk + remainder paths). <= 0 = automatic (default),
// > 0 = at most that many rows per chunk (rounded down to `kFitqP31BlasltChunkAlign`). Tests MUST restore 0.
void fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(int rows);

// Effective WMMA-vs-SIMT row threshold of the SIMT drop-in: `kFitqP31WmmaMinM` (4) when the decode gate is ON, else
// `base_min_m` (callers pass their own `fitq_wmma_min_m()`, default 8).
uint32_t fitq_p31_dense_wmma_min_m(uint32_t base_min_m) noexcept;

// Host shape / gate predicates (pointer alignment, `out_signs`, `w_s8`, scratch are checked by the launchers).
bool fitq_p31_dense_blaslt_pf_eligible(const FitqDenseParams& p) noexcept;
bool fitq_p31_dense_dec_eligible(const FitqDenseParams& p) noexcept;

// Host-only, call OUTSIDE stream capture (startup / warm-up): creates the per-device hipBLASLt handle and pins the algos
// (+ descriptors) for every row-chunk shape the launcher will use for `(M, N, K, ws_bytes)` on the stream's device.
// Returns true iff `launch_fitq_p31_dense_wmma` would then run hipBLASLt for every full chunk of that shape (false:
// gate OFF / ineligible shape / workspace too small / hipBLASLt int8 unsupported on this device / built without hipBLASLt).
bool fitq_p31_dense_blaslt_prepare(void* stream, uint32_t M, uint32_t N, uint32_t K, uint64_t ws_bytes);
// Number of pinned (device, shape) algo entries (positive + negative) — test / metrics only.
uint64_t fitq_p31_dense_blaslt_cached_algos() noexcept;

// Host-side launch counters (incremented at enqueue / capture time; graph replays never touch them).
struct FitqP31DenseCounters {
    uint64_t bl_pf       = 0u; // launcher calls that ran the hipBLASLt prefill path (>= 1 chunk)
    uint64_t bl_gemm     = 0u; //   ... hipblasLtMatmul calls (one per row chunk)
    uint64_t bl_epi      = 0u; //   ... fused epilogue launches (one per row chunk)
    uint64_t bl_rem      = 0u; //   ... remainder rows (< 256) routed to `launch_fitq_dense_p8_p30w2`
    uint64_t bl_fallback = 0u; // gate + shape eligible but fell back (no w_s8 / ws, too small, unsupported, capture miss)
    uint64_t dec         = 0u; // P31 LDS-reduction decode launches (all variants)
    uint64_t dec_rot     = 0u; //   ... of which BN = 128 (`rot_out > 1`)
    uint64_t dec_bn16    = 0u; //   ... of which BN = 16 (`rot_out == 1`, N < 4096)
    uint64_t dec_packed  = 0u; //   ... of which Packed (t2..t6)
    uint64_t dec_small_m = 0u; //   ... of which M in [1, 3] via the SIMT drop-in (opt-in)
    uint64_t lowered     = 0u; // SIMT drop-in calls with M in [4, 7] re-routed to the WMMA dispatcher
    uint64_t pf_w2       = 0u; // W2 prefill GEMM launches (`k_fitq_p31_dense_pf_w2`)
    uint64_t dec_w2      = 0u; // W2 decode launches (`kKC = 128`; ALSO counted in `dec` / `dec_rot` / `dec_small_m`)
    uint64_t dec_w2_bn16 = 0u; //   ... of which BN = 16 (`rot_out == 1`, N < kFitqP31DecW2Bn32MinN)
    uint64_t dec_small_n = 0u; // P32 small-N decode launches (ALSO counted in `dec` / `dec_rot`)
};
FitqP31DenseCounters fitq_p31_dense_counters() noexcept;
void                 fitq_p31_dense_reset_counters_for_test() noexcept;

// ---- Wave 2 gates / tunables / predicates (same override conventions as above) ----
bool     fitq_p31_dense_pf_w2_enabled() noexcept;   // MAGNETO_FITQ_P8_PF_GEMM_W2_P31 (default ON)
bool     fitq_p31_dense_dec_w2_enabled() noexcept;  // MAGNETO_FITQ_DENSE_DEC_P31_W2  (default ON)
void     fitq_p31_dense_set_pf_w2_override_for_test(int mode);
void     fitq_p31_dense_set_dec_w2_override_for_test(int mode);
uint32_t fitq_p31_dense_pf_w2_min_blocks() noexcept;  // override > 0, else env, else kFitqP31PfW2MinBlocksDefault
void     fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(int blocks);  // <= 0 = env / default
uint32_t fitq_p31_dense_dec_w2_min_n() noexcept;      // rot_out == 1 threshold
void     fitq_p31_dense_set_dec_w2_min_n_override_for_test(int min_n);       // <= 0 = env / default
uint32_t fitq_p31_dense_dec_w2_rot_min_n() noexcept;  // rot_out > 1 threshold
void     fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(int min_n);   // <= 0 = env / default
bool     fitq_p31_dense_pf_w2_eligible(const FitqDenseParams& p) noexcept;
bool     fitq_p31_dense_dec_w2_eligible(const FitqDenseParams& p) noexcept;

// ---- Phase 32 Slice 3: small-N decode (`MAGNETO_FITQ_DENSE_DEC_SMALL_N_P32`, default ON, ONLY the exact string "0" disables) ----
// Extends the zero-atomic LDS-reduction `k_fitq_p31_dense_dec` (no Split-K scratch, no global atomics / fences => 0 `global_inv`,
// PRIV = VSP = SSP = 0) to the Plain8 decode shapes that previously fell through to `k_fitq_dense_a8_wmma_bm16_splitk_fused`
// (everything the W1 / W2 gates above do not take): `rot_out == 1` with `N >= kFitqP32DecSmallNMin` (256) and `rot_out > 1`
// (N % 128 == 0) with `N >= kFitqP32DecSmallNRotMin` (1024). Configs: `rot_out == 1`: BN = 16, 1 N-wave x KW K-waves (KW = 8 when
// K / kKC >= 8 else 4; 256 / 128 threads), `rot_out > 1`: BN = 128, 4 x 4 x 2 (512 threads). kKC = 128 when `K % 128 == 0`, else 64.
// 0-bit-diff vs `bm16_splitk_fused` / SIMT A8 (same exact int32 sums + verbatim FP32 epilogue), `rows_exact`, HipGraph-invariant (the
// gate is read once; it only selects the kernel / grid). Dispatch order inside `launch_fitq_p31_dense_wmma` / the small-M opt-in:
// W2 decode -> W1 decode -> P32 small-N decode -> P30W2 chain. Eligible iff (`fitq_p31_dense_dec_small_n_eligible`): both this gate and
// `MAGNETO_FITQ_DENSE_DEC_P31` ON, Plain8, `1 <= M <= 16`, `K % 64 == 0`, `K >= 64`, `N <= kFitqP31DecMaxN`, `rot_out` power of two in
// [1, 128], N thresholds above. (Pointer alignment / `out_signs` are checked by the launcher as for W1.)
inline constexpr uint32_t kFitqP32DecSmallNMin    = 256u;
inline constexpr uint32_t kFitqP32DecSmallNRotMin = 1024u;
bool fitq_p31_dense_dec_small_n_enabled() noexcept;                    // MAGNETO_FITQ_DENSE_DEC_SMALL_N_P32 (default ON)
void fitq_p31_dense_set_dec_small_n_override_for_test(int mode);       // -1 = env, 0 = off, 1 = on (tests MUST restore -1)
bool fitq_p31_dense_dec_small_n_eligible(const FitqDenseParams& p) noexcept;

// One-time (load-time) Plain8 -> signed int8 weight copy for the hipBLASLt path: `w_s8[i] = w_u8[i] ^ 0x80`, `bytes`
// arbitrary (16-B vector body + byte tail). Stream-ordered, no allocation; `w_s8` must not alias `w_u8`.
void launch_fitq_p31_dense_p8_to_s8(void* stream, const void* w_u8, void* w_s8, uint64_t bytes);

// Drop-in for `launch_fitq_dense_p8_p30w2` (identical leading arguments; `splitk_ws` is only forwarded to the fallback).
// Use at the `!simt` call site of `Qwen4Graph::linear_fitq`. `bl == nullptr` => no hipBLASLt prefill (exact fallback).
void launch_fitq_p31_dense_wmma(void* stream,
                                const void* a_i8,
                                const void* amax_f32,
                                const void* sum_a_i32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_out,
                                const FitqDenseParams& p,
                                void* splitk_ws = nullptr,
                                const FitqP31DenseBlasltArgs* bl = nullptr);

// Drop-in for `launch_fitq_dense_a8_simt_p30w2` (identical arguments). Use at the SIMT (`m < fitq_wmma_min_m()` /
// rows_exact chunk) call site of `Qwen4Graph::linear_fitq`. `splitk_f32_scratch` (the caller's zero-initialized
// `kFitqDenseSplitkScratchBytes` FITQ Split-K scratch, or nullptr) is forwarded to whichever fallback runs.
void launch_fitq_p31_dense_simt(void* stream,
                                const void* a_i8,
                                const void* amax_f32,
                                const void* sum_a_i32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_out,
                                const FitqDenseParams& p,
                                void* splitk_f32_scratch = nullptr);

} // namespace magneto::kernels
