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

// =====================================================================================================================================
// [P29-W2] `MAGNETO_EXL3_HS_P2P_SEED_P29W2` (default 1; exactly "0" disables): TP = 2 cross-rank seed-threshold exchange.
//
// Under TP = 2 the vocabulary is sharded contiguously (rank 0 owns global ids [0, V / 2), rank 1 owns [V / 2, V)) and each rank runs
// `launch_exl3_hs_pipeline` on its own shard. The shard WITHOUT the dominant token has a low local seed and its candidate filter admits
// thousands of tail tokens. With a valid `Exl3HsP2PSeed`, right after the exact top-8 seed evaluation every rank posts its per-row
// exact local best seed value (`<= 16` floats) into the peer's `local_seed_buf` (PCIe P2P posted write + SYSTEM release flag), waits
// (bounded) for the peer's values and uses
//     thr[m] = (peer_ok && local_ok && isfinite(peer[m]) && peer[m] > local[m]) ? peer[m] : local[m]     (IEEE float `>`, never uint32)
// as the candidate filter / rescore membership threshold `!(u < thr[m])`, while the rank's OWN `(seed_bits[m], seed_uid[m])` stay its
// local argmax fallback. Cross-rank argmax exactness (0-bit diff of the TP = 2 merge `(id, value bits)` vs `p2p_seed == nullptr`):
//   * a token v with exact(v) >= thr[m] has u(v) >= exact(v) >= thr[m] -> admitted and rescored with the unchanged exact formula, so the
//     rank holding the global maximum G >= thr[m] (thr[m] is the exact logit of a REAL token of one of the two ranks) returns exactly its
//     local argmax (incl. the lowest-id tie break), and every cross-rank tie at G is found on both ranks;
//   * a rank whose every token is < thr[m] returns some value < thr[m] <= G, which the merge discards anyway.
// `thr[m] >= local[m]` always (the exchange can only TIGHTEN the filter): per-rank `cand_cnt` / `uniq_blks` never grow. A peer timeout
// (`spin_limit` polls exhausted), a non-finite peer value or a fallback row keeps `thr[m] = local[m]` (the pre-P29-W2 behaviour bit for bit).
// The per-rank `(id, value)` of the rank WITHOUT the global maximum may differ from the non-exchanged run (it is < G): only the merged
// TP = 2 argmax is the contract.
//
// Buffers (allocate with `HipDevice::alloc_finegrained`, i.e. coherent fine-grained VRAM; zero them once at startup, never between steps):
//   local_seed_buf [2 * max_rows] u32 on this GPU  (written by the PEER: ping-pong slot `seq & 1`, IEEE-754 float32 bits)
//   peer_seed_buf  = the PEER's `local_seed_buf` (P2P-mapped; `enable_peer_access` in both directions first)
//   local_flag     [2] u64 on this GPU (written by the peer), peer_flag = the PEER's `local_flag`
//   seq_dev        [1] u64 on this GPU: per-exchange epoch, incremented ON THE DEVICE by every exchange (HipGraph-replay invariant)
// EPOCH CONTRACT (caller): both ranks must issue exactly the same sequence of exchange-active pipeline chunks (same M, same `max_rows`,
// same knob state, same graph replays). An asymmetric call shifts one rank's `seq_dev` and later exchanges would pair different steps.
// The kernel accepts a peer value only when the peer's flag equals this exchange's epoch EXACTLY (an older flag is waited for, a newer one
// falls back to the local seed), but a consistently shifted pair cannot be detected and would void the exactness argument above.
// Active per chunk iff knob on && `p2p_seed != nullptr` && `p2p_seed->valid()` && chunk rows `mc <= max_rows` (and the screen path runs);
// then ONE extra `dim3(1) x dim3(32)` kernel `k_exl3_hs_p2p_seed_max` sits between the exact seed evaluation and the filter.
// Workspace: the threshold lives in spare words 16..31 of the existing 256 B `seed_bits` slot -> `exl3_hs_workspace_bytes` and every
// region offset are byte-identical with the knob on or off.
struct Exl3HsP2PSeed {
    uint32_t* local_seed_buf = nullptr; // [2 * max_rows] on local GPU (ping-pong by seq & 1; stores IEEE-754 float32 seed bits)
    uint32_t* peer_seed_buf  = nullptr; // [2 * max_rows] peer BAR pointer on peer GPU (mapped for posted writes from local GPU)
    uint64_t* local_flag     = nullptr; // [2] on local GPU (0-init at startup; poll target for ping-pong slot)
    uint64_t* peer_flag      = nullptr; // [2] peer BAR pointer on peer GPU
    uint64_t* seq_dev        = nullptr; // [1] on local GPU (0-init at startup; device-side monotonically incremented per call, HipGraph-invariant!)
    uint32_t  rank           = 0u;      // 0 or 1
    uint32_t  max_rows       = 16u;     // >= chunk mc (e.g. kExl3HsMaxRows)
    uint64_t  spin_limit     = 0ull;    // 0 = default bounded spin (~2e8 polls); >0 = custom poll bound (graceful fallback to local seed on timeout)
    bool      valid() const noexcept {
        return local_seed_buf != nullptr && peer_seed_buf != nullptr && local_flag != nullptr &&
               peer_flag != nullptr && seq_dev != nullptr && max_rows > 0u;
    }
};

// Knob / test hooks. The env var is read ONCE per process (HipGraph-capture invariant). Override: -1 = env/default, 0 = force off,
// any other value = force on (the getter reports the normalized -1 / 0 / 1). Host-side only, between launches, never while a captured
// graph of the pipeline is alive. The counter is the number of `k_exl3_hs_p2p_seed_max` host enqueues (a captured graph counts its
// launches once, at capture; `reset` zeroes it).
void     exl3_hs_set_p2p_seed_p29w2_override_for_test(int v) noexcept;
int      exl3_hs_get_p2p_seed_p29w2_override_for_test() noexcept;
bool     exl3_hs_p2p_seed_p29w2_active() noexcept;
uint64_t exl3_hs_p2p_seed_p29w2_launches_for_test() noexcept;
void     exl3_hs_reset_p2p_seed_p29w2_launches_for_test() noexcept;

// Exact HeadScreen pipeline (`1 <= M <= 16` per chunk, `x_bf16` [M, K] BF16, `x_rot_f16` [M, K] FP16 scratch).
// `full_gemv_splitk_ws` is optional (only needed if `w.N <= 4096`, always null for `lm_head` since V >> 4096).
// [P29-W2] `p2p_seed` (optional, default null = single-rank behaviour): TP = 2 cross-rank seed-threshold exchange, see above.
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
                             void* full_logits_fb_scratch = nullptr,
                             const Exl3HsP2PSeed* p2p_seed = nullptr);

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
// `exl3_hs_top16_2bit_for_vocab`: [P29-W4] ON for V >= 100000, OFF below; env `MAGNETO_EXL3_HS_TOP16_2BIT` "0" / "1" forces it).
// `multi_2bit` selects the multi-row (M >= 2) 2-bit screen in `launch_exl3_hs_pipeline` (active for every chunk with
// `mc >= 2` whenever q2/beta2 are passed and K <= 2048; env `MAGNETO_EXL3_HS_2BIT_MULTI` in {0, 1, 2}, default 1):
//   0 = off (4-bit screens), 1 = 1-pass signed-int8 WMMA screen over the [P13-W2] Lloyd-Max table (zero-shuffle q2
//   unpack, `2 q - 3` signed B operand = the -1.5 * sum(x) bias folded into the integer dot, i32 code fold),
//   2 = legacy LDS-transpose / FP32-fold kernel (A/B twin, same decode).
// The single-row (chunk `mc == 1`) 2-bit screen is DECOUPLED from the multi-row one: it runs only with
// `MAGNETO_EXL3_HS_2BIT_M1=1` (default 0; see `exl3_hs_set_w2_override_for_test`) or when the 4-bit tables are absent;
// otherwise a single row uses the 4-bit screen. 2-bit screens feed a 4-bit refine filter (when q4/beta4 are also
// passed), so candidates are admitted at 4-bit precision (exactness is unaffected either way). The top-16 path
// (`launch_exl3_hs_top16_wmma`: top-240 approximate -> exact rescore of 64 [4-bit screen] or of the best N [2-bit screen;
// width `MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE` in [64, 240], [P29-W4] default 96 (was 240)] -> top-16) is untouched by
// `multi_2bit`. The 2-bit screen is ~5x noisier than the 4-bit one, so a true top-16 token often sits at approximate rank
// 17..100; a 64-wide rescore measured 96.6 % top-16 recall (240 = the whole pick pool).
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
// any other non-empty value on) > default `vocab_local >= 100000` ([P29-W4], was 200000: ON at the 1x 248,320-row shard
// AND at the TP=2 124,160-row shard). `launch_exl3_hs_top16_wmma` and the Qwen4Graph q2-table allocation / build both use
// it. It still needs `q2_data != nullptr` at the launch site, so a null q2 buffer silently keeps the 4-bit screen.
bool exl3_hs_top16_2bit_for_vocab(uint32_t vocab_local) noexcept;

// =====================================================================================================================================
// [P29-W4] DFlash2 top-16 selection (`launch_exl3_hs_top16_wmma`).
//
// (a) 2-bit exact-rescore width: `MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE` (clamped to [64, 240], read once per process), unset-env
//     default 64 ([P29-W5], was 96 in P29-W4, 240 before). `exl3_hs_top16_rescore2()` reports the effective width; the test override
//     `n > 0` forces `n` (same clamp), `n <= 0` = env/default (host-side, between launches, never with a live captured graph of the
//     top-16 path). [P29-W5] The finish kernel `k_exl3_hs_top16_finish<NJ>` runs NJ = 2 (n_resc <= 64), 3 (<= 96), 4 (<= 128)
//     or 8 (else) 32-slot rows per lane (was 2 / 8 only); all NJ with 32 * NJ >= n_resc are bit-identical.
// (b) `MAGNETO_EXL3_HS_TOP16_FUSE_P29W4` (default 1; exactly "0" = the legacy kernels): `k_exl3_hs_top16_pick_p29w4` (each wave
//     extracts its top-16 with register shuffles, ONE LDS barrier, wave 0 merges the 8 x 16 survivors) replaces
//     `k_exl3_hs_top16_pick` (33 barriers), and the 240 -> n_resc sort runs on one wave per row in registers (the legacy bitonic
//     network, stage for stage): fused with the cross-row dedup compaction (`k_exl3_hs_top16_sort_compact_p29w4`, ONE launch
//     instead of `k_exl3_hs_top16_sort` + `k_exl3_hs_top16_dedup_compact`) whenever the dedup rescore runs (2 <= M <= 16,
//     `MAGNETO_EXL3_HS_TOP16_DEDUP` on, V / 128 <= 8160), else as `k_exl3_hs_top16_sort_p29w4` (M == 1 / dedup off; zero
//     barriers). Bit-identical candidate ids / pick score bits / worklist `tasks` / `offs` / queue length and therefore
//     bit-identical `[M, 16]` ids / values vs `0` (the item order INSIDE one block's range is LDS-atomic order in both, as before).
//     Env read once per process. Override: -1 = env/default, 0 = off, other = on (getter returns the normalized -1 / 0 / 1).
//     Counter: host enqueues of P29W4 kernels (pick + sort / sort_compact; graph capture counts once).
void     exl3_hs_set_top16_rescore2_override_for_test(int n) noexcept;
uint32_t exl3_hs_top16_rescore2() noexcept;
void     exl3_hs_set_top16_fuse_p29w4_override_for_test(int v) noexcept;
int      exl3_hs_get_top16_fuse_p29w4_override_for_test() noexcept;
bool     exl3_hs_top16_fuse_p29w4_active() noexcept;
uint64_t exl3_hs_top16_fuse_p29w4_launch_count_for_test() noexcept;
void     exl3_hs_reset_top16_fuse_p29w4_launch_count_for_test() noexcept;

// Test-only access to the top-16 selection stage on a caller-written approximate-score buffer. Byte offsets inside a HeadScreen
// workspace bound for (V, M) (`exl3_hs_workspace_bytes(M, V)`): `u_buf` [M][Vp] FP32 approximate scores (input),
// `cand_ids` [16][cand_stride] u32 (row m: ids at [0, pool), pick score bits at [256, 256 + pool)), dedup worklist `tasks` /
// `offs` / `items` (u32) and `dd_cur` ([0] pop cursor, [1] number of unique blocks).
struct Exl3HsTop16WsOffsets {
    uint64_t u_buf = 0, cand_ids = 0, tasks = 0, offs = 0, items = 0, dd_cur = 0;
    uint32_t Vp = 0, cand_stride = 0, pool = 0;
};
Exl3HsTop16WsOffsets exl3_hs_top16_ws_offsets_for_test(uint32_t V, uint32_t M) noexcept;
// Runs exactly the selection `launch_exl3_hs_top16_wmma` would run after its screen for (M, V, n_resc) -- pick, sort when
// n_resc < 240, and the dedup compaction when the dedup rescore applies -- with `fuse` (-1 = knob, 0 = legacy, 1 = P29W4).
// Stream-ordered, no sync. Returns 1 if the dedup worklist was built, 0 if not, -1 on invalid arguments (nothing launched):
// M in [1, 16], V >= 128 and V % 128 == 0, n_resc in [1, 240].
int exl3_hs_top16_select_for_test(void* stream, void* ws_dev, uint32_t V, uint32_t M, uint32_t n_resc, int fuse);
// [P29-W5] Runs the top-16 finish (`k_exl3_hs_top16_finish<NJ>`) on caller-written `cand_ids` (row m: exact-score candidate ids at
// [0, n_resc), FP32 value bits at [256, 256 + n_resc); see `Exl3HsTop16WsOffsets`), writing `out_ids_i32` [M][16] / `out_vals_f32`
// [M][16]. `nj == 0` = the production bucket for n_resc; `nj in {2, 3, 4, 8}` forces that instantiation. Stream-ordered, no sync.
// Returns 0 on launch, -1 on invalid arguments / an `nj` that is not instantiated or with 32 * nj < n_resc (nothing launched).
int exl3_hs_top16_finish_for_test(void* stream, void* ws_dev, uint32_t V, uint32_t M, uint32_t n_resc, uint32_t nj,
                                  void* out_ids_i32, void* out_vals_f32);

// =====================================================================================================================================
// [P28] `MAGNETO_EXL3_HS_MALL_P28` (default 1; exactly "0" disables = the pre-P28 pipeline, bit for bit). Two levers, BOTH confined to
// `launch_exl3_hs_pipeline` (`launch_exl3_hs_top16_wmma` keeps its FP32 approximate scores: `k_exl3_hs_top16_pick` RANKS them, so any
// rounding there would change the picks):
//
//   (1) FP16 bound buffer. Every bound screen of the pipeline (SIMT `k_exl3_hs_screen<MT, NI>`, every 4-bit WMMA twin, the 2-bit
//       `k_exl3_hs2_screen_m1` / `k_exl3_hs_screen2_wmma[_lds]`) computes the SAME FP32 upper bound `u` as before and stores
//       `exl3_hs_f16_ceil_bits(u)` -- IEEE round-toward-+inf to binary16 -- so `half(u16) >= u` for every input. The filters
//       (`k_exl3_hs_filter`, `k_exl3_hs_filter_refine4`) and the rescore read the FP16 values back (exact widening). `u_buf` shrinks from
//       16 x Vp x 4 B = 15.9 MB to 7.9 MB at V = 248,320 (fits the R9700's 64 MB Infinity Cache next to the screen tables' stream).
//       The FP16 data occupies the FIRST HALF of the unchanged FP32 `u_buf` region: `exl3_hs_workspace_bytes` and every region offset
//       are byte-identical in both modes. Exactness: a token r is a candidate iff `!(half(u16[r]) < seed)`; `half(u16) >= u >= exact(r)`
//       means the candidate set is a SUPERSET of the FP32 one, which already contains the true argmax (`u(a*) >= exact(a*) >= seed`),
//       and every candidate is rescored with the unchanged exact `hs_exact_dot` formula -> the returned `(id, value bits)` equal the
//       pre-P28 pipeline and the dense `launch_exl3_gemv_mr` argmax (0-bit diff). `cand_cnt` may grow (never shrink) by the FP16
//       rounding slack. The 2-bit -> 4-bit refine filter keeps its FP32 4-bit test and marks a 2-bit survivor the 4-bit bound rejects with
//       FP16 -inf (0xFC00), so the rescore membership stays exactly the appended set.
//
//   (2) Single-pass exact rescore (`k_exl3_hs_rescore_p28`, used whenever the block-deduplicated rescore is active, i.e. V / 128 <= 8192
//       and `MAGNETO_EXL3_HS_DEDUP` != 0). It REPLACES the `compact[_x] -> dedup_p1[_x] -> dedup_p2` launch chain (3 kernels -> 1) for
//       every chunk, whatever `cand_cnt` is (<= 256 "easy" steps and > 256 / > kHsCandCap "hard" steps alike): grid block b statically
//       owns the 128-column blocks nb = b, b + grid, ... (<= ceil(V / 128 / grid) = 5 blocks at V = 248,320 and the default grid 480,
//       the same per-block worst case the atomic queue had), builds the cross-row mask of each nb directly from the filters' `dd_bflag`
//       bytes (no compaction kernel, no task queue, no atomic cursor), decodes each flagged block ONCE for all rows of the mask
//       (`hs_exact_dot_rows`, per-row op order == `hs_exact_dot`) and merges the predicate members per row. A last-arriver ticket
//       (agent-scope release fence + relaxed fetch-add, NO acquire fence -> `global_inv = 0`; the last block reads the partials through
//       agent-scope atomic loads; the counter self-resets to 0) then performs `dedup_p2`'s per-row reduction + seed merge in the same
//       launch. No host readback, launch grid = the process-constant dedup grid -> HipGraph-capture invariant. Fallback rows
//       (`need_fb | late_fb`) are skipped exactly like before and still finish in `k_exl3_hs_fallback_p1 / p2`.
//       `Exl3HsRowStats::uniq_blks` keeps its meaning (distinct 128-column blocks evaluated for the row).
//
// Mapping of the Phase-28 work items onto this pipeline (documented, nothing hidden):
//   * "precomputed rot_stats (xnorm, gsum32, gsum128)": already computed ONCE per row by `k_exl3_hs_prep_a` (`a_gsum` = exact group-32
//     sums, `a_seg` = segment L2 norms, `m_scal` = {scale_a, sum_a, slop_d, ex_margin}) and read (not recomputed) by every screen block;
//     P28 does not duplicate them.
//   * "zero-LDS screen_x16 / LDS-deduplicated head_screen_argmax": no kernels of those names exist; the screen-side change of P28 is (1)
//     (store width only, identical FP32 math and grids), the argmax-side change is (2) (cross-row dedup from the flag bytes, no LDS
//     compaction table). No new screen kernel is introduced (an unmeasured screen would gamble with the ~0.55 ms production screen).
//
// The env var is read ONCE per process (HipGraph-capture invariant). Test hook: -1 = env/default, 0 = off, 1 = on (host-side only,
// between launches, never while a captured graph of the pipeline is alive).
void     exl3_hs_set_mall_p28_override_for_test(int v) noexcept;
bool     exl3_hs_mall_p28_active() noexcept;
// Host enqueue count of `k_exl3_hs_rescore_p28` (a captured graph counts its launches once at capture).
uint64_t exl3_hs_p28_rescore_launch_count_for_test() noexcept;
void     exl3_hs_reset_p28_rescore_launch_count_for_test() noexcept;

// IEEE-754 binary32 -> binary16 conversion rounding toward +infinity, on raw bit patterns (pure integer math: independent of the FP
// rounding / denormal modes of whatever executes it; implicitly host + device under HIP since it is constexpr). Guarantees, for every
// input bit pattern `u` with value x:
//   * x finite:  half(result) >= x, and result is the SMALLEST binary16 with that property (tight: 1 ulp-of-half at most above x);
//                in particular x > 65504 -> +inf (0x7C00), -65504 >= x > -inf -> -65504 (0xFBFF) or tighter (NEVER -inf for finite x),
//                +/-0 -> +/-0, f32 subnormals > 0 -> the smallest positive binary16 subnormal 0x0001, f32 values in (-2^-24, 0) -> -0.
//   * x = +inf -> +inf, x = -inf -> -inf (exact), x = NaN -> +inf (0x7C00: a NaN bound conservatively admits the token).
constexpr uint16_t exl3_hs_f16_ceil_bits(uint32_t u) noexcept {
    const uint32_t s = u >> 31;
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return 0x7C00u;                                       // NaN -> +inf
    if (a == 0x7F800000u) return s != 0u ? 0xFC00u : 0x7C00u;                  // +-inf exact
    if (a >= 0x477FF000u) return s != 0u ? 0xFBFFu : 0x7C00u;                  // |x| >= 65520 (> 65504): -65504 / +inf
    // Magnitude truncated toward zero onto the binary16 grid (`t`) and the inexact flag.
    uint32_t t = 0u;
    bool     inexact = false;
    const uint32_t e = a >> 23;
    if (e >= 113u) {                                                            // binary16 normal range (|x| >= 2^-14)
        t       = ((e - 112u) << 10) | ((a & 0x007FFFFFu) >> 13);
        inexact = (a & 0x1FFFu) != 0u;
    } else if (e >= 1u) {                                                       // binary16 subnormal (or underflow) range
        const uint32_t mant  = 0x00800000u | (a & 0x007FFFFFu);
        const uint32_t shift = 126u - e;                                        // >= 14
        t       = (shift >= 32u) ? 0u : (mant >> shift);
        inexact = (shift >= 32u) ? true : ((mant & ((1u << shift) - 1u)) != 0u);
    } else {                                                                    // +-0 or f32 subnormal: |x| < 2^-126
        t       = 0u;
        inexact = a != 0u;
    }
    // Positive: round the magnitude UP when inexact (0x3FF + 1 = smallest normal, 0x7BFF + 1 = +inf: both correct ceilings).
    // Negative: the truncated magnitude IS the ceiling (moving toward zero increases the value).
    return s != 0u ? static_cast<uint16_t>(0x8000u | t) : static_cast<uint16_t>(t + (inexact ? 1u : 0u));
}
static_assert(exl3_hs_f16_ceil_bits(0x3F800000u) == 0x3C00u, "P28: 1.0 exact");
static_assert(exl3_hs_f16_ceil_bits(0x3F800001u) == 0x3C01u, "P28: 1.0 + 1 ulp(f32) rounds up");
static_assert(exl3_hs_f16_ceil_bits(0xBF800001u) == 0xBC00u, "P28: -(1.0 + ulp) rounds toward +inf = -1.0");
static_assert(exl3_hs_f16_ceil_bits(0x477FE000u) == 0x7BFFu, "P28: 65504 exact");
static_assert(exl3_hs_f16_ceil_bits(0x477FE001u) == 0x7C00u, "P28: just above 65504 -> +inf");
static_assert(exl3_hs_f16_ceil_bits(0xC77FE001u) == 0xFBFFu, "P28: just below -65504 -> -65504, never -inf");
static_assert(exl3_hs_f16_ceil_bits(0xC788B800u) == 0xFBFFu, "P28: -70000 -> -65504 (0xFBFF)");
static_assert(exl3_hs_f16_ceil_bits(0x47800000u) == 0x7C00u, "P28: 65536 -> +inf");
static_assert(exl3_hs_f16_ceil_bits(0x00000000u) == 0x0000u && exl3_hs_f16_ceil_bits(0x80000000u) == 0x8000u, "P28: +-0");
static_assert(exl3_hs_f16_ceil_bits(0x00000001u) == 0x0001u, "P28: smallest f32 subnormal -> smallest f16 subnormal");
static_assert(exl3_hs_f16_ceil_bits(0x80000001u) == 0x8000u, "P28: tiny negative -> -0");
static_assert(exl3_hs_f16_ceil_bits(0x33800000u) == 0x0001u, "P28: 2^-24 exact");
static_assert(exl3_hs_f16_ceil_bits(0x387FC000u) == 0x03FFu, "P28: largest f16 subnormal exact");
static_assert(exl3_hs_f16_ceil_bits(0x387FC001u) == 0x0400u, "P28: above the largest subnormal -> smallest normal");
static_assert(exl3_hs_f16_ceil_bits(0x7FC00000u) == 0x7C00u && exl3_hs_f16_ceil_bits(0xFF800000u) == 0xFC00u,
              "P28: NaN -> +inf, -inf exact");

// Device check of the converter: `out_u16[i] = exl3_hs_f16_ceil_bits(in_f32_bits[i])` computed by a kernel (the device instance of the
// very function the screens use). Grid-stride, `n` elements, stream-ordered, no synchronization.
void exl3_hs_f16_ceil_for_test(void* stream, const void* in_f32_bits, void* out_u16, uint32_t n);

} // namespace magneto::kernels
