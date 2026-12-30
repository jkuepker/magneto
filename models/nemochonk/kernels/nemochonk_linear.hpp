#pragma once

// models/nemochonk/kernels/nemochonk_linear.hpp -- NemoChonk trunk linear ops: load-time per-row FP8 E4M3FN weight
// quantization, FP8 -> BF16 dequant (prefill scratch for hipBLASLt), the grouped multi-segment decode GEMV
// (FP8 or BF16 weights, M <= 16) and the device greedy argmax over F32 logits rows.
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header. Kernels live in nemochonk_linear.hip (NOT `*_wmma*`, so it
// compiles IEEE-strict: `-fno-fast-math -ffp-contract=off`).
//
// FP8 format: OCP E4M3FN (gfx1201 `v_cvt_pk_fp8_f32` / `v_cvt_pk_f32_fp8`, hipBLASLt `HIP_R_8F_E4M3`): 1 sign, 4 exponent
// (bias 7), 3 mantissa, no infinities, 0x7F / 0xFF = NaN, max finite 448. Weights are quantized per output row:
// scale[n] = amax_n / 448 (F32), q[n, k] = e4m3(clamp(w[n, k] * (448 / amax_n), +-448)) (RNE); amax_n == 0 -> scale 0,
// q = 0. Dequantized value = f32(q) * scale[n].
//
// Conventions: BF16 = raw uint16 bits (RNE on store, NaN -> quiet NaN); every launcher validates shapes / sizes /
// alignment and returns Status::Err(InvalidArgument) instead of aborting; zero-size work is a no-op returning Ok.
// HipGraph-safe (fixed grids from host-known shapes, no host reads of device data, no allocations).

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// ---- Load-time quantization ------------------------------------------------------------------------------------
// w_bf16 [rows, cols] -> q_fp8 [rows, cols] U8 + scale_f32 [rows]. cols % 16 == 0; w 16 B, q 16 B, scale 4 B aligned.
Status launch_nc_fp8_quantize_rows(HipStream& stream, DeviceView w_bf16, DeviceView q_fp8, DeviceView scale_f32,
                                   uint32_t rows, uint32_t cols);

// out_bf16[r, c] = bf16_rne(f32(q[r, c]) * scale[r]). cols % 16 == 0; q / out 16 B aligned.
Status launch_nc_fp8_dequant_bf16(HipStream& stream, DeviceView q_fp8, DeviceView scale_f32, DeviceView out_bf16,
                                  uint32_t rows, uint32_t cols);

// ---- Grouped decode GEMV ------------------------------------------------------------------------------------------
// One launch computes up to kNcGemvMaxSegs independent products over M activation rows: out_s[m, n] =
// sum_k W_s[n, k] * x_s[m, k] (* scale_s[n] for FP8 weights), FP32 accumulate, stored BF16 (RNE) or F32 at
// out_s + m * ldc_s + n (so a segment can write a column slice of a wider row, e.g. q | k | v of a packed qkv). Each
// segment may bring its own activation x_s [M, K_s] (BF16, row stride K_s); otherwise it uses the launch's x / K.
// A row of K_s is owned by L lanes (L = 32 if K_s >= 1536, 16 if K_s >= 512, else 8; a function of K_s only) in 16-element
// chunks c = g, g + L, ... (fixed fmaf chain), then a fixed xor butterfly over the L lanes: the arithmetic of one output
// element depends neither on M nor on the grouping / tiling, so R = 1 and R = 16 rows are bit-identical.
inline constexpr uint32_t kNcGemvMaxRows = 16u;
inline constexpr uint32_t kNcGemvMaxSegs = 10u;

struct NcGemvSeg {
    DeviceView w;              // FP8 [N, K] U8 (fp8 = true) or BF16 [N, K]
    DeviceView scale;          // F32 [N] (FP8 only)
    DeviceView out;            // BF16 / F32; must hold (M - 1) * ldc + N elements
    uint32_t   n       = 0;
    uint32_t   ldc     = 0;    // 0 => n
    bool       fp8     = false;
    bool       out_f32 = false;
    DeviceView x;              // optional per-segment activation [M, k] (invalid => the launch x)
    uint32_t   k       = 0;    // per-segment K (0 => the launch K); % 16 == 0
};

// Requires 1 <= M <= 16, K % 16 == 0, 1 <= nseg <= kNcGemvMaxSegs; x / w 16 B aligned, out 2 B (BF16) / 4 B (F32).
// The launch x may be invalid when every segment brings its own. When `active_rows_u32` is valid (4 B aligned U32 on
// device), rows `m >= *active_rows_u32` are skipped uniformly on device (HipGraph-safe Early-Reject lm_head clamping).
Status launch_nc_gemv(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, const NcGemvSeg* segs,
                      uint32_t nseg, DeviceView active_rows_u32 = {});

// ---- [W9] Fused clamped_relu2 + 0-bit activation-sparse decode GEMV (M <= 16, K % 16 == 0) -------------------------
// Computes out_bf16[m, n] = bf16_rne(sum_k W[n, k] * bf16(clamped_relu2(x_raw[m, k], clamp)) (* scale[n] if fp8)).
// Stages exact BF16 clamped_relu2(x_raw) in LDS, builds a per-16-chunk non-zero bitmask across active rows, and skips
// HBM weight loads for all-zero chunks (0-bit identical to launch_clamped_relu2_bf16 + launch_nc_gemv for all finite
// weights). Requires 1 <= M <= 16, K > 0, K % 16 == 0, N > 0, clamp > 0 finite; x_raw / w 16 B aligned, out 2 B
// aligned, scale 4 B aligned (when fp8).
Status launch_nc_gemv_relu2_sparse(HipStream& stream, DeviceView x_raw_bf16, uint32_t M, uint32_t K, DeviceView w,
                                   DeviceView scale_f32, DeviceView out_bf16, uint32_t N, bool fp8, float clamp);

// ---- Residual adds (single-stream MTP layer) ------------------------------------------------------------------------
// out[i] = bf16_rne(f32(a[i]) + (f32(b[i]) + f32(c[i])))   (c invalid: out[i] = bf16_rne(f32(a[i]) + f32(b[i])))
// FP32, IEEE-strict, element-wise (out may alias a). uint4 path when n % 8 == 0 and every pointer is 16 B aligned.
Status launch_nc_add_bf16(HipStream& stream, DeviceView a_bf16, DeviceView b_bf16, DeviceView c_bf16,
                          DeviceView out_bf16, uint64_t n);

// ---- Device greedy argmax ---------------------------------------------------------------------------------------
// Per row r < rows of logits_f32 [rows, ld] (first `cols` entries): (id, value) of the maximum with NaN treated as -inf
// and the LOWEST index winning ties (an all -inf / NaN row returns id 0, value -inf). out_ids I32 [rows],
// out_vals F32 [rows]. One 512-thread block per row. When `active_rows_u32` is valid (4 B aligned U32 on device),
// blocks with `row >= *active_rows_u32` write `(id = 0, val = -inf)` and early-exit without reading `logits_f32`.
Status launch_nc_argmax_f32(HipStream& stream, DeviceView logits_f32, uint32_t rows, uint32_t cols, uint32_t ld,
                            DeviceView out_ids_i32, DeviceView out_vals_f32, DeviceView active_rows_u32 = {});

// ---- [W6 Research] HipGraph-Safe 0-Bit-Exact Speculative Prefix Early-Rejection lm_head -------------------------
// Zero extra weight VRAM, 0% overflow, 100.00000% 0-bit-diff greedy equivalence (`spec=off == spec=mtp`).
// During greedy (`T == 0`) MTP verification of `R = 1 + K_drafts` rows (`1 <= R <= 4`), evaluates up to
// `kNcEarlyRejectMaxSeeds` (64) seed vocab IDs plus `draft_ids[0 .. R - 2]` across rows `m = 0 .. R - 2` using the
// exact `launch_nc_gemv` FP8 / BF16 FMA & butterfly order.
//   * If `out_summary_u4` is valid (>= 64 B, 16 B aligned): writes `uint4[4]` per-rank summary
//     `{best_seed_global_id, bits(best_seed_val), owned_draft_global_id, bits(draft_val)}` for `m = 0..3`.
//   * If `out_active_rows_u32` is valid (>= 4 B, 4 B aligned): directly writes `*out_active_rows_u32 = m_first + 1`
//     (`1 <= active_rows <= R`), where `m_first` is the first row `m < R - 1` whose draft token is beaten by a seed
//     token (`val > draft_val || (val == draft_val && seed_gid < draft_gid)`) or out of `[vocab_begin, +V_local)`.
// On TP = 2, pass `out_summary_u4` into `launch_nc_p2p_early_reject_2rank` to combine both shards over P2P.
inline constexpr uint32_t kNcEarlyRejectMaxRows      = 4u;
inline constexpr uint32_t kNcEarlyRejectMaxSeeds     = 64u;
inline constexpr uint32_t kNcEarlyRejectMaxK         = 4096u;
inline constexpr uint32_t kNcEarlyRejectSummaryBytes = 64u;

// MAGNETO_NC_EARLY_REJECT_LM (default 1; "0" disables). Test override: -1 = env / default, 0 = off, other = on.
bool nc_early_reject_lm_enabled() noexcept;
void nc_set_early_reject_lm_override_for_test(int mode) noexcept;

Status launch_nc_lmhead_early_reject_seed(HipStream& stream, DeviceView x_bf16, uint32_t R, uint32_t K,
                                          DeviceView w_lm, DeviceView w_scale_f32, uint32_t vocab_begin,
                                          uint32_t V_local, DeviceView draft_ids_i32, DeviceView seed_ids_i32,
                                          uint32_t num_seeds, DeviceView out_summary_u4,
                                          DeviceView out_active_rows_u32);

// ---- [W5] Rigorous FP8 HeadScreen (greedy argmax over a per-row FP8 lm_head) -------------------------------------
// Result contract: out_ids I32 [M] / out_vals F32 [M] are bit-identical to launch_nc_gemv(FP8 lm_head, out_f32) +
// launch_nc_argmax_f32 over the same V rows. Ids are LOCAL to the rows passed in (under TP = 2 each rank passes its
// vocab shard, and the outputs plug straight into launch_nc_p2p_argmax_2rank).
//
// Table (built once at load): per row v a 2-bit affine code of the FP8 VALUES q = f32(w_q[v, :]),
//   w_approx[v, k] = scale[v] * (lo[v] + step[v] * code[v, k]),   code in {0, 1, 2, 3},
// (lo, step) least-squares fitted per row, plus eps_row[v] >= ||scale[v] * q - w_approx[v]||_2 (rounded up) and a
// screening coefficient bound[v] = eps_row[v] + kappa * (...) that also covers the FP32 rounding of BOTH the exact GEMV
// chain and the approximate score. Per step: ub[m, v] = s_hat + bound[v] * ||x[m]||; lb[m] = max(best approximate
// lower bound, EXACT logit of that row); rows with !(ub < lb) are rescored exactly. More than kNcHsCandCap candidates
// (or a non-finite / tiny / huge ||x[m]||) sets overflow[m] and row m is computed by the full exact scan instead.
//
// WHEN IT PRUNES (read before enabling): the bound is Cauchy-Schwarz, and a 2-bit code leaves eps_row around 0.35 ||w||
// on Gaussian rows. Pruning therefore needs a winner whose cos(x, w_top) stands about 0.4 above the bulk of the rows.
// Below that every row is a candidate, overflow is set, and the screen is pure overhead on top of the full scan.
inline constexpr uint32_t kNcHsMaxRows      = 4u;
inline constexpr uint32_t kNcHsCandCap      = 64u;
inline constexpr uint32_t kNcHsMaxK         = 4096u;  // x [M, K] is staged in LDS
inline constexpr uint32_t kNcHsScanBlocks   = 288u;
inline constexpr uint32_t kNcHsFilterBlocks = 64u;

constexpr uint64_t nc_hs_align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

// Table byte offsets: codes U32 [V][K / 16] (element j = 4 i + b of a 16-chunk: byte b, bits 2i), meta F32x4 [V]
// {lo, step, bound, scale}, eps F32 [V] (eps_row, dequantized units; +inf for a row with NaN codes / non-finite scale).
struct NcFp8HsTableLayout {
    uint64_t codes = 0, meta = 0, eps = 0, bytes = 0;
};
constexpr NcFp8HsTableLayout nc_fp8_hs_table_layout(uint32_t V, uint32_t K) noexcept {
    NcFp8HsTableLayout l{};
    l.codes = 0u;
    l.meta  = l.codes + nc_hs_align256(uint64_t(V) * (K / 4u));
    l.eps   = l.meta + nc_hs_align256(uint64_t(V) * 16u);
    l.bytes = l.eps + nc_hs_align256(uint64_t(V) * 4u);
    return l;
}
constexpr uint64_t nc_fp8_hs_table_bytes(uint32_t V, uint32_t K) noexcept { return nc_fp8_hs_table_layout(V, K).bytes; }

// Per-step scratch byte offsets (every region is rewritten by each step). overflow U32 [4] (1 = row used the full scan)
// and count U32 [4] (candidates that passed the filter; meaningless when x was rejected or the screen is disabled) sit
// at fixed offsets for stats / tests.
struct NcFp8HsScratchLayout {
    uint64_t overflow = 0, count = 0, lb = 0, xinfo = 0, seed = 0, cand = 0, cand_val = 0, bcount = 0, blist = 0,
             ub = 0, logits = 0, bytes = 0;
};
constexpr NcFp8HsScratchLayout nc_fp8_hs_scratch_layout(uint32_t M, uint32_t V) noexcept {
    NcFp8HsScratchLayout l{};
    l.overflow = 0u;
    l.count    = 16u;
    l.lb       = 32u;
    l.xinfo    = 64u;
    l.seed     = 256u;
    l.cand     = l.seed + nc_hs_align256(uint64_t(kNcHsScanBlocks) * kNcHsMaxRows * 8u);
    l.cand_val = l.cand + nc_hs_align256(uint64_t(kNcHsMaxRows) * kNcHsCandCap * 4u);
    l.bcount   = l.cand_val + nc_hs_align256(uint64_t(kNcHsMaxRows) * kNcHsCandCap * 4u);
    l.blist    = l.bcount + nc_hs_align256(uint64_t(kNcHsFilterBlocks) * kNcHsMaxRows * 4u);
    l.ub       = l.blist + nc_hs_align256(uint64_t(kNcHsFilterBlocks) * kNcHsMaxRows * kNcHsCandCap * 4u);
    l.logits   = l.ub + nc_hs_align256(uint64_t(M) * V * 4u);
    l.bytes    = l.logits + nc_hs_align256(uint64_t(M) * V * 4u);
    return l;
}
constexpr uint64_t nc_fp8_hs_scratch_bytes(uint32_t M_max, uint32_t V) noexcept {
    return nc_fp8_hs_scratch_layout(M_max, V).bytes;
}

// Load-time build. w_q U8 [V, K] (16 B aligned), w_scale F32 [V], table >= nc_fp8_hs_table_bytes(V, K) (16 B aligned).
// K % 16 == 0, K <= kNcHsMaxK.
Status launch_nc_fp8_hs_build(HipStream& stream, DeviceView w_q, DeviceView w_scale, uint32_t V, uint32_t K,
                              DeviceView table);

// Per-step screened argmax. x_bf16 [M, K] (16 B aligned), 1 <= M <= kNcHsMaxRows (M == 0: no-op), the same w_q /
// w_scale the table was built from, scratch >= nc_fp8_hs_scratch_bytes(M, V) (16 B aligned). Capturable: fixed grids
// from (M, K, V), no host reads of device data, no allocations. With the screen disabled (knob below) every row takes
// the full exact scan and `table` is not used (may be invalid).
Status launch_nc_fp8_head_screen_argmax(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, DeviceView w_q,
                                        DeviceView w_scale, uint32_t V, DeviceView table, DeviceView scratch,
                                        DeviceView out_ids_i32, DeviceView out_vals_f32);

// MAGNETO_NC_HEAD_SCREEN_W5 (opt-in default off; "1" = on; pruned in W5 A/B: 2-bit CS bound overflows on real
// NemoChonk hidden states). Test override: -1 = env / default, 0 = off, 1 = on.
bool nc_head_screen_w5_enabled() noexcept;
void nc_set_head_screen_w5_override_for_test(int mode) noexcept;

} // namespace magneto::nemochonk
