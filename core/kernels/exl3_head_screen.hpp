#pragma once

// kernels/exl3_head_screen.hpp — Exact 0-Bit-Diff EXL3 `HeadScreen` + Fast Top-16 for DFlash2 (`gfx1201`).
// Pure C++20: ZERO `<hip/...>` headers. Implemented in `core/kernels/exl3_head_screen.hip`.
//
// Supports `k_bits` {4, 5, 6, 8} x `codebook` {2 = mul1, 3 = mul24 (EXL3-INT8)} via `Exl3LinearView`.
// Builds a compact asymmetric 4-bit group-32 table (+ optional 2-bit table for M=1..16) over `W_eff` reconstructed
// via `launch_exl3_reconstruct_had_f16`. For every token row `m`:
//   - `launch_exl3_hs_pipeline` computes rigorous per-row upper bounds `u_r >= exact_exl3_logit(r)` and exact
//     per-block seed values via `exl3_gemv_mr` formula, filters `!(u_r < seed_best)`, and rescores candidates
//     using the exact `exl3_mul1_simt.hip` (`v_dot2_f32_f16` + `H128_N` + `svh`) formula on ONLY candidate
//     128-column blocks. Returns 0-bit-diff `(id, val)` identical to full `launch_exl3_gemv_mr` + argmax!
//     [12-9A] The rescore evaluates each distinct (row, block) once on a load-balanced flat grid (see
//     `exl3_hs_set_dedup_override_for_test` below for the mode / env switches).
//   - `launch_exl3_hs_top16_wmma` computes 4-bit IU8 WMMA approximate scores + exact EXL3 rescore of top-64
//     candidates into `[M, 16]` descending exact logits (for `Qwen4DFlashDrafter`).

#include "exl3_mul1_launchers.hpp"
#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kExl3HsMaxRows = 16u;
inline constexpr uint32_t kExl3HsMaxK    = 8192u;

struct Exl3HsTableSizes {
    uint64_t q4_bytes     = 0; // V * (K / 2), 256 B aligned
    uint64_t gscale_bytes = 0; // V * (K / 32) * 2 (`[lo, span]` u8 pair), 256 B aligned
    uint64_t beta_bytes   = 0; // V * 8 * sizeof(uint16_t) (normalized segment error norms), 256 B aligned
    uint64_t srow_bytes   = 0; // V * sizeof(float) (max_abs / 1.0f row scale), 256 B aligned
    uint64_t wl2_bytes    = 0; // V * sizeof(uint16_t) (normalized ||W_eff||_2 & ||W_rot||_2), 256 B aligned
    uint64_t total_bytes  = 0;
};

struct Exl3Hs2TableSizes {
    // [P13-W2] ONE buffer: `[V][K / 4]` packed 2-bit payload (256 B aligned) followed by `[V][K / 32]` u8 per-group
    // Lloyd-Max step codes (256 B aligned): levels `s * {-1.5, -.5, .5, 1.5}`, `s = code / 382.5`. The 4-bit `gscale`
    // table is NOT used by any 2-bit decoder any more. Costs ~ +V * K / 32 bytes over the old payload-only table
    // (+12.5 %; ~16 MB at V = 248,320, K = 2048). Callers must allocate `q2_bytes` (from this function) for the q2 buffer.
    uint64_t q2_bytes    = 0; // align256(V * (K / 4)) + align256(V * (K / 32))
    uint64_t beta_bytes  = 0; // V * 8 * sizeof(uint16_t), 256 B aligned
    uint64_t total_bytes = 0;
};

Exl3HsTableSizes  exl3_hs_table_sizes(uint32_t V, uint32_t K) noexcept;
Exl3Hs2TableSizes exl3_hs2_table_sizes(uint32_t V, uint32_t K) noexcept;
uint64_t          exl3_hs_workspace_bytes(uint32_t M = kExl3HsMaxRows, uint32_t V = 0u) noexcept;

// Startup table build: streams `w` in `N`-chunks of `chunk_n` (multiples of 128) through `chunk_w_f16_scratch`
// (size >= w.K * min(w.N, chunk_n) * 2 B). Populates q4, gscale, beta, srow, wl2 (and q2/beta2 if non-null).
void launch_exl3_hs_build(void* stream,
                          const Exl3LinearView& w,
                          void* chunk_w_f16_scratch,
                          uint32_t chunk_n,
                          void* q4_out,
                          void* gscale_u8_out,
                          void* beta_f16_out,
                          void* srow_f32_out,
                          void* wl2_f16_out,
                          void* q2_out = nullptr,
                          void* beta2_f16_out = nullptr);

// Exact HeadScreen pipeline (`1 <= M <= 16` per chunk, `x_bf16` [M, K] BF16, `x_rot_f16` [M, K] FP16 scratch).
// `full_gemv_splitk_ws` is optional (only needed if `w.N <= 4096`, always null for `lm_head` since V >> 4096).
void launch_exl3_hs_pipeline(void* stream,
                             const void* x_bf16,
                             const Exl3LinearView& w,
                             const void* q4_data,
                             const void* gscale_u8,
                             const void* beta_f16,
                             const void* srow_f32,
                             const void* wl2_f16,
                             void* ws_dev,
                             void* x_rot_f16_scratch,
                             void* out_ids_i32,
                             void* out_vals_f32,
                             uint32_t M,
                             const void* q2_data = nullptr,
                             const void* beta2_f16 = nullptr,
                             void* full_logits_fb_scratch = nullptr);

bool exl3_hs_top16_supported(uint32_t M, uint32_t V, uint32_t K) noexcept;

struct Exl3HsRowStats {
    uint32_t cand_cnt  = 0;
    uint32_t need_fb   = 0;
    uint32_t late_fb   = 0;
    uint32_t uniq_blks = 0; // [12-9A] distinct 128-column blocks the dedup rescore evaluated for this row
                            // (0 for fallback rows and whenever the dedup rescore is not the active mode)
};

// Synchronizing diagnostic helper (never call inside HipGraph capture): reads row `row` stats from `ws_dev`.
void exl3_hs_read_row_stats(void* stream, const void* ws_dev, uint32_t V, uint32_t row, Exl3HsRowStats* out);

// Fast 4-bit IU8 WMMA Top-16 screen + exact EXL3 rescore of top-64 candidates into `[M, 16]` descending exact logits.
void launch_exl3_hs_top16_wmma(void* stream,
                               const void* x_bf16,
                               const Exl3LinearView& w,
                               const void* q4_data,
                               const void* gscale_u8,
                               const void* srow_f32,
                               void* ws_dev,
                               void* x_rot_f16_scratch,
                               void* out_ids_i32,
                               void* out_vals_f32,
                               uint32_t M,
                               const void* q2_data = nullptr);

// True iff `w` can be decoded by every HeadScreen launcher: `codebook` in {2 (mul1), 3 (mul24)}, `k_bits` in
// {4, 5, 6, 8}, non-null trellis/svh, `K`/`N` multiples of 128, `K <= kExl3HsMaxK`. The launchers above are `void`
// and return WITHOUT launching anything when this is false (they never reinterpret an unknown `k_bits` as another
// width), so callers should check it up front.
bool exl3_hs_view_supported(const Exl3LinearView& w) noexcept;

// Test hook: -1 = env/default, 0 = force off, 1 = force on. `top16_2bit` gates the 2-bit path of
// `launch_exl3_hs_top16_wmma` (needs `q2_data != nullptr`; unset-env default is vocab-aware, see
// `exl3_hs_top16_2bit_for_vocab`: ON for V >= 200000, OFF below; env `MAGNETO_EXL3_HS_TOP16_2BIT` "0" / "1" forces it).
// `multi_2bit` selects the multi-row (M >= 2) 2-bit screen in `launch_exl3_hs_pipeline` (active for every chunk with
// `mc >= 2` whenever q2/beta2 are passed and K <= 2048; env `MAGNETO_EXL3_HS_2BIT_MULTI` in {0, 1, 2}, default 1):
//   0 = off (4-bit screens), 1 = 1-pass signed-int8 WMMA screen over the [P13-W2] Lloyd-Max table (zero-shuffle q2
//   unpack, `2 q - 3` signed B operand = the -1.5 * sum(x) bias folded into the integer dot, i32 code fold),
//   2 = legacy LDS-transpose / FP32-fold kernel (A/B twin, same decode).
// The single-row (chunk `mc == 1`) 2-bit screen is DECOUPLED from the multi-row one: it runs only with
// `MAGNETO_EXL3_HS_2BIT_M1=1` (default 0; see `exl3_hs_set_w2_override_for_test`) or when the 4-bit tables are absent;
// otherwise a single row uses the 4-bit screen. 2-bit screens feed a 4-bit refine filter (when q4/beta4 are also
// passed), so candidates are admitted at 4-bit precision (exactness is unaffected either way). The top-16 path
// (`launch_exl3_hs_top16_wmma`: top-240 approximate -> exact rescore of 64 [4-bit screen] or of ALL 240 [2-bit screen;
// width `MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE` in [64, 240], default 240] -> top-16) is untouched by `multi_2bit`.
// The 2-bit screen is ~5x noisier than the 4-bit one, so a true top-16 token often sits at approximate rank 17..100;
// a 64-wide rescore measured 96.6 % top-16 recall, the 240-wide one is meant to restore >= 99.9 %.
// Host-side only; call between launches.
void exl3_hs_set_mode_override_for_test(int top16_2bit, int multi_2bit) noexcept;

// [P13-W2] Test hook for the two new switches (-1 = env/default, 0 = force off, 1 = force on; host-side only, call
// between launches, never while a captured graph of the pipeline exists):
//   `m1_2bit`    `MAGNETO_EXL3_HS_2BIT_M1` (default 0): use the single-row 2-bit SIMT screen for `mc == 1` chunks.
//   `xrow_dedup` `MAGNETO_EXL3_HS_XROW_DEDUP` (default 1): cross-row block dedup in the dedup rescore for `mc >= 2`
//                chunks: the unique 128-column blocks of ALL rows are queued once with a u16 row mask, each block's
//                trellis tiles are decoded once and every row in the mask is scored through its own `fdot2` chain
//                (per-row bit-identical to `hs_exact_dot` -> 0-bit-diff vs the per-row dedup and the legacy rescore).
//                `Exl3HsRowStats::uniq_blks` keeps its per-row meaning in both modes. Needs the dedup rescore.
void exl3_hs_set_w2_override_for_test(int m1_2bit, int xrow_dedup) noexcept;

// [12-9A] Exact-rescore mode of `launch_exl3_hs_pipeline` (the stage after the candidate filter).
//   Default (env `MAGNETO_EXL3_HS_DEDUP`, default 1): block-deduplicated + load-balanced rescore. Every distinct
//   (row, 128-column block) holding at least one candidate is evaluated ONCE, on one flat grid whose blocks pull
//   tasks off a shared queue, instead of one full block evaluation per candidate token on a fixed per-row grid.
//   `MAGNETO_EXL3_HS_DEDUP=0`: legacy per-candidate rescore (A/B twin). Both return bit-identical `(id, val)`.
//   `MAGNETO_EXL3_HS_DEDUP_GRID` (default 480, clamped to [1, 512] and stepped out of the `2048 k +- 64` wave
//   dispatch-stall bands): flat rescore grid in 256-thread blocks; affects speed only, never the result.
//   Vocabularies with more than 8192 128-column blocks (V > 1,048,576) always take the legacy rescore.
// Both env vars are read once per process (HipGraph-capture invariant). The dedup state lives in the HeadScreen
// workspace: `exl3_hs_workspace_bytes` grows by 66,048 B + `align256(64 * min(8192, V / 128))` B (190,208 B =
// 185.75 KiB at V = 248,320), allocated once at startup with the rest of the workspace. [P13-W2] The per-row candidate
// list cap `kHsCandCap` is now 8192 (was 4096): `cand_ids` grows from 256 KiB to 512 KiB (`exl3_hs_workspace_bytes`
// accounts for it); a row only falls back to the full-vocabulary scan above 8192 candidates.
//
// Test hook: `dedup` -1 = env/default, 0 = force legacy, 1 = force dedup; `grid_blocks` 0 = env/default, > 0 = forced
// flat grid (same clamp). Host-side only; call between launches, never while a captured graph of the pipeline exists.
void exl3_hs_set_dedup_override_for_test(int dedup, int grid_blocks = 0) noexcept;

// [P15-W3] OPT HeadScreen kernels (`MAGNETO_EXL3_HS_OPT`, default 0 = the [P14-W3] kernels; "1" opts in). Bit-identical outputs
// (ids, value bits, `u_buf`, per-block seeds, candidate counts) in both modes:
//   * 4-bit WMMA bound screen + DFlash2 top-16 screen (`k_exl3_hs_screen_wmma_opt`, `k_exl3_hs_top16_wmma_opt`): uint4
//     K-tile loads with a half-wave fragment exchange, two row tiles per wave iteration sharing one activation fetch,
//     a double-buffered (tile pair, chunk) prefetch stage, and no accumulator work for rows beyond the active M
//     (Mact <= 4). Same grid and row-tile -> block assignment as before. `MAGNETO_EXL3_HS_WMMA_DIRECT=0` still forces
//     the legacy LDS-transpose twins (it takes precedence over this switch).
//   * cross-row dedup rescore (`k_exl3_hs_rescore_dedup_p1_x_pf`): next-task prefetch overlapping the block dot, 8-row
//     accumulators when the chunk has mc <= 8 rows.
// The env var is read ONCE per process (HipGraph-capture invariant). Test hook: -1 = env/default, 0 = force off,
// 1 = force on. Host-side only; call between launches, never while a captured graph of the pipeline exists.
void exl3_hs_set_opt_override_for_test(int opt) noexcept;
// Whether the OPT kernels are currently selected (override, else env/default).
bool exl3_hs_opt_active() noexcept;
// [P15-W3] `MAGNETO_EXL3_HS_WMMA_TUNED` (default 1): JM-trimmed direct WMMA screens; -1 env/default, 0 off, 1 on.
void exl3_hs_set_wmma_tuned_override_for_test(int v) noexcept;

// [P16-W3] `MAGNETO_EXL3_HS_WMMA_V2` (default 1; "0" = the [P14-W3] direct kernel): the 4-bit WMMA bound screen runs
// `k_exl3_hs_screen_wmma_v2<JM>` (uint4 weight loads + half-wave exchange, double-buffered weight / activation reads,
// accumulators trimmed to JM = 4 for Mact <= 4). Bit-identical `u_buf`, seeds, ids and values either way. Precedence:
// `MAGNETO_EXL3_HS_WMMA_DIRECT=0` > `MAGNETO_EXL3_HS_OPT=1` > WMMA_V2 > the [P14-W3] kernel. Env read once per process;
// test hook: -1 = env/default, 0 = off, 1 = on (host-side, between launches, never with a live captured graph).
void exl3_hs_set_wmma_v2_override_for_test(int v) noexcept;
bool exl3_hs_wmma_v2_active() noexcept;

// [P16-W10] `MAGNETO_EXL3_HS_TOP16_DEDUP` (default 1; "0" = the per-candidate `k_exl3_hs_top16_rescore_blocks`): the exact
// rescore of `launch_exl3_hs_top16_wmma` for `2 <= M <= 16` and `V / 128 <= 8160` decodes every DISTINCT 128-column block
// holding at least one candidate of ANY row exactly once (`k_exl3_hs_top16_dedup_compact` builds the unique-block worklist
// in LDS, `k_exl3_hs_top16_rescore_dedup` decodes each block once, scores every row of its row mask through its own
// `fdot2` chain and scatters the scores back to each `(row, candidate)` slot). Per-row op order is the one of
// `hs_exact_dot` -> bit-identical scores / ids / values vs the legacy kernel. The worklist lives in `HsWs` regions that are
// dead during the top-16 path (`seed_ids`, `seed_approx`, `dd_bits`, `dd_cur`): `exl3_hs_workspace_bytes` is UNCHANGED.
// Launch grids depend only on `(M, V, n_resc)` (HipGraph-capture safe). Env read once per process; test hook: -1 =
// env/default, 0 = off, 1 = on (host-side, between launches, never with a live captured graph of the top-16 path).
void exl3_hs_set_top16_dedup_override_for_test(int v) noexcept;
bool exl3_hs_top16_dedup_active() noexcept;

// [P16-W10] `MAGNETO_EXL3_HS_SCREEN_W10` (default 1; "0" = `k_exl3_hs_screen_wmma_v2` / `k_exl3_hs_top16_wmma`): covers BOTH
// `k_exl3_hs_screen_wmma_w10` (bound screen) and `k_exl3_hs_top16_wmma_w10` (4-bit top-16 screen, `launch_exl3_hs_top16_wmma`
// when WMMA_DIRECT=1, HS_OPT=0, not 2-bit) for `Mact <= 8`. Both stage the int8 activations ONCE per block in LDS
// (`uint4 s_a[64][2][8]`, 16 KiB; zero rows for m >= Mact) instead of re-reading them from global memory (8 KiB row stride)
// in every (tile, chunk), which drops V2's two live activation-fragment copies (`an` / `av`, 32 VGPRs of live set), keep a
// 3-deep uint4 weight prefetch ring and fetch the per-tile `s_row` (and, for the bound screen, `beta16` / `wl2`) ahead of
// the chunk loop. Same grid, tile order and per-row op sequence -> bit-identical `u_buf`, seeds and outputs. Precedence in
// `hs_launch_screen`: WMMA_DIRECT=0 > HS_OPT=1 > (WMMA_V2 && SCREEN_W10) > WMMA_V2 > the [P14-W3] kernel. Register counts
// are not yet measured. Env read once per process; test hook as above.
void exl3_hs_set_screen_w10_override_for_test(int v) noexcept;
bool exl3_hs_screen_w10_active() noexcept;

// [P21-W2] `MAGNETO_EXL3_HS_OCC_P21` (default 1; "0" = `k_exl3_hs_screen_wmma_v2`): the V2 branch of the 4-bit WMMA bound screen
// (`hs_launch_screen`: `Mact >= MAGNETO_EXL3_HS_WMMA_MIN_M`, `K % 128 == 0`, `K <= 2048`, `Mact <= 16`) runs the register-lean
// `k_exl3_hs_screen_wmma_p21<JM>` (JM = 4 for `Mact <= 4` with WMMA_TUNED, else 8; same grid / tile assignment): 1-deep uint4 weight
// prefetch (V2: 2-deep), a single activation-fragment buffer per chunk (V2: double-buffered `an` / `av`), one WMMA group's operands live
// at a time (`sched_barrier` per group), `__launch_bounds__(256, 4)` (2 workgroups / WGP), V2's 5,888 B static LDS, no main-loop barrier.
// Every FP expression / its order and the epilogue are V2's -> bit-identical `u_buf`, per-block seeds, ids and values. Precedence in
// `hs_launch_screen`: WMMA_DIRECT=0 > HS_OPT=1 > (WMMA_V2 && SCREEN_W10, Mact <= 8) > (WMMA_V2 && OCC_P21) > WMMA_V2 > the [P14-W3]
// kernel, i.e. an explicit W10 / OPT / V2=0 pin keeps its kernel. Env read once per process (HipGraph-capture invariant); test hook:
// -1 = env/default, 0 = off, > 0 = on (host-side, between launches, never with a live captured graph). The counter is the number of
// P21 screen launches issued so far (host-side, monotonically increasing; `reset` zeroes it).
void     exl3_hs_set_occ_p21_override_for_test(int v) noexcept;
bool     exl3_hs_occ_p21_active() noexcept;
uint64_t exl3_hs_occ_p21_launch_count_for_test() noexcept;
void     exl3_hs_reset_occ_p21_launch_count_for_test() noexcept;

// Whether the 2-bit top-16 path is enabled by override / env only (NO vocab policy: unset env -> false); prefer
// `exl3_hs_top16_2bit_for_vocab`. It still needs `q2_data != nullptr` at the call site.
bool exl3_hs_top16_2bit_active() noexcept;
// [P16-W7] Vocab-aware 2-bit top-16 policy for a rank-local vocabulary of `vocab_local` rows. Precedence: the
// `exl3_hs_set_mode_override_for_test` override (0 off / 1 on) > explicit env `MAGNETO_EXL3_HS_TOP16_2BIT` ("0" off,
// any other non-empty value on) > default `vocab_local >= 200000` (ON at the 1x 248,320-row shard, OFF at the TP=2
// 124,160-row shard). `launch_exl3_hs_top16_wmma` and the Qwen4Graph q2-table allocation / build both use it. It still
// needs `q2_data != nullptr` at the launch site, so a null q2 buffer (TP=2 default) silently keeps the 4-bit screen.
bool exl3_hs_top16_2bit_for_vocab(uint32_t vocab_local) noexcept;

} // namespace magneto::kernels
