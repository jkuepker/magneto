#pragma once

// kernels/fitq_head_screen.hpp — Pure-C++20 Host-Callable ABI for Exact 0-Bit-Diff FITQ Plain8 HeadScreen v2
// & Fused Plain8 Coalesced Argmax (`gfx1201`). Implemented in `core/kernels/fitq_head_screen.hip`.
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
//
// HeadScreen v2 = 2-pass top-1-seeded streaming exact screen (no LDS sort, no top-64 merge):
//   build   : asymmetric 4-bit group-32 table  (per group `[lo, span]` u8 pair, 8 per-row segment error norms, FP16)
//   prep_a  : per token row group sums, 8 segment L2 norms (rounded up), L1, rounding slack
//   pass 1  : stream the table ONCE, per row r and token m compute a rigorous upper bound `u_r >= exact_logit_r`
//             (Cauchy-Schwarz per segment + FP32 rounding slop) and the best approximate row (seed) per block
//   seeds   : the per-block seeds are rescored EXACTLY -> `seed_best` (a true lower bound of the row maximum)
//   pass 2  : every row with `!(u_r < seed_best)` becomes a candidate (cap 4096), rescored EXACTLY
//   fallback: rows whose candidate list overflows (or with invalid `amax`) take an exact device-side vocabulary
//             argmax; every kernel early-exits when no row needs it (zero host syncs, HipGraph-safe).
//             [P17-W1] On overflow the fallback is PRUNED with the screen's own bounds: rows with `u_r < seed_best`
//             (the very filter predicate, so still exact / 0-bit-diff) are skipped without reading their Plain8 row;
//             only a row with no valid seed (invalid `amax`, no screen table) scans the whole vocabulary. A shard whose
//             maximum sits in the bulk of the logit distribution (TP=2 rank 1) overflows the 4096 candidate cap on
//             most calls; it now costs one `u` scan + the surviving rows instead of the full shard.
//
// Contract (all launchers are 100% HipGraph-safe: ZERO host syncs, fixed grids, device-side fallback):
//   * `launch_fitq_plain8_hs_build` quantizes a Plain8 `[V, K]` unembed (`p8_u8`) into the 4-bit group-32
//     screening table: `q4_data` (`V * K/2` B, interleaved nibbles), `gscale_u8` (`V * K/32` x 2 B `[lo, span]`) and
//     `beta_f16` (`V * 8` x FP16 segment error norms, rounded up). `s_row_f16` is accepted for ABI stability.
//   * `launch_fitq_plain8_hs_pipeline` returns the argmax of the EXACT Plain8 logits
//     (`k_fitq_plain8_coalesced<true>` formula, lowest-id tie-break, NaN never wins) for `M` rows
//     bit-for-bit: rows that cannot be certified by the screen are resolved by an exact on-device fallback.
//     Unsupported shapes (`K % 32 != 0`, `K > kFitqPlain8HsMaxK`, missing table) run the exact fallback directly.
//   * `launch_fitq_plain8_coalesced_argmax` is the exact fused `M == 1` Plain8 GEMV + argmax (no screen table).

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitqPlain8HsMaxRows = 16u;
inline constexpr uint32_t kFitqPlain8HsTopK    = 64u;
// Largest `K` handled by the screen path (larger `K` runs the exact fallback over the full vocabulary).
inline constexpr uint32_t kFitqPlain8HsMaxK    = 8192u;

struct FitqPlain8HsTableSizes {
    uint64_t q4_bytes     = 0; // V * (K / 2), 256 B aligned
    uint64_t gscale_bytes = 0; // V * (K / 32) * 2 (`[lo, span]` u8 pair per group), 256 B aligned
    uint64_t beta_bytes   = 0; // V * 8 * sizeof(uint16_t) (8 FP16 segment error norms per row), 256 B aligned
    uint64_t total_bytes  = 0; // sum of 256-B-aligned slices if packed into one slab
};

struct FitqPlain8Hs2TableSizes {
    uint64_t q2_bytes    = 0; // V * (K / 4), 256 B aligned (shares `gscale_u8` from 4-bit build)
    uint64_t beta_bytes  = 0; // V * 8 * sizeof(uint16_t), 256 B aligned
    uint64_t total_bytes = 0;
};

FitqPlain8HsTableSizes fitq_plain8_hs_table_sizes(uint32_t V, uint32_t K) noexcept;
FitqPlain8Hs2TableSizes fitq_plain8_hs2_table_sizes(uint32_t V, uint32_t K) noexcept;
uint64_t fitq_plain8_hs_table_bytes(uint32_t V, uint32_t K) noexcept;
// Pipeline workspace for up to `M` token rows per chunk (`M` is clamped to `[1, kFitqPlain8HsMaxRows]`; larger `M`
// runs in chunks of 16 rows that reuse the same workspace) and vocabulary size `V` (`V == 0` -> 262144).
// The caller MUST pass the same `V` (and an `M` >= its largest chunk) to `launch_fitq_plain8_hs_pipeline`.
uint64_t fitq_plain8_hs_workspace_bytes(uint32_t M = kFitqPlain8HsMaxRows, uint32_t V = 0u) noexcept;
// Fixed workspace of the fused argmax (argument ignored); always `<= fitq_plain8_hs_workspace_bytes()`.
uint64_t fitq_plain8_argmax_workspace_bytes(uint32_t N = 0u) noexcept;

void launch_fitq_plain8_hs_build(void* stream,
                                 const void* p8_u8,
                                 const void* s_row_f16,
                                 void* q4_out,
                                 void* gscale_u8_out,
                                 void* beta_f16_out,
                                 uint32_t V,
                                 uint32_t K);

// Build 2-bit group-32 table sharing `gscale_u8` (`[lo, span]` per group) with the 4-bit table.
void launch_fitq_plain8_hs2_build(void* stream,
                                  const void* p8_u8,
                                  const void* gscale_u8,
                                  void* q2_out,
                                  void* beta2_f16_out,
                                  uint32_t V,
                                  uint32_t K);

// =====================================================================================================================================
// [P30] Rank-local exact argmax contract (the DFlash2 greedy head, `Qwen4Graph::project_lm_head_argmax_fitq_rank`):
//   `launch_fitq_plain8_hs_pipeline` on ONE rank's contiguous vocab shard `[V, K]` (rank-local rows) with `1 <= M <= 16`
//   (k = 1..15 greedy rows + the anchor row fit ONE chunk: the workspace of `fitq_plain8_hs_workspace_bytes(16, V)` is
//   reused, no chunk loop) writes `M` rank-LOCAL I32 ids in `[0, V)` and `M` raw EXACT F32 logits (the
//   `k_fitq_plain8_coalesced<true>` formula bit for bit, ties -> lower id, NaN never wins) on `stream` only: zero host
//   syncs, fixed grids, device-side fallback => HipGraph-capturable; every compute kernel is PRIV=0 / VSP=0 / SSP=0 and
//   uses LDS-only barriers. `fitq_plain8_hs_argmax_supported` is true when the SCREEN path serves the shape (the
//   pipeline is exact for any shape, but `K % 32 != 0` / `K > kFitqPlain8HsMaxK` would scan the whole shard per row).
bool fitq_plain8_hs_argmax_supported(uint32_t M, uint32_t V, uint32_t K) noexcept;

// =====================================================================================================================================
// [P30] `MAGNETO_FITQ_HS_P2P_SEED_P30` (default 1; exactly "0" disables): TP = 2 cross-rank seed-threshold exchange, the FITQ
// twin of `Exl3HsP2PSeed` (exl3_head_screen.hpp, P29-W2) with the identical protocol and exactness argument:
//   right after the exact seed evaluation (`k_fitq_plain8_hs_eval_seeds`) ONE extra `dim3(1) x dim3(32)` kernel per chunk
//   merges the row's local exact seed (bit-identical to the filter's own merge), posts it into the peer's `local_seed_buf`
//   (PCIe P2P posted write + SYSTEM release flag `peer_flag[seq & 1] = seq`, device-side epoch `seq = ++*seq_dev`), waits
//   (bounded, `spin_limit` polls, 0 = default) for the peer's flag == seq EXACTLY and stores
//       thr[m] = (peer_ok && local_ok && isfinite(peer[m]) && peer[m] > local[m]) ? peer[m] : local[m]   (IEEE float `>`)
//   in spare words 16..31 of the 256 B `seed_bits` workspace slot (=> `fitq_plain8_hs_workspace_bytes` and every region offset
//   are byte-identical with the exchange on or off). ONLY the pass-2 candidate filter uses `!(u < thr[m])`; the rescore still
//   merges the LOCAL exact seed, and the (pruned) device fallback still prunes with the LOCAL seed.
//   Exactness of the TP = 2 merge (larger value, ties -> lower global id): every token with exact >= thr[m] is admitted
//   (u >= exact), thr[m] is the exact logit of a real token of one rank (<= the global max G), so the rank holding G returns its
//   exact local argmax (incl. lowest-id ties, and cross-rank ties at G are found on both ranks); a rank whose every token is
//   < thr[m] returns its local seed (< thr[m] <= G) which the merge discards. thr[m] >= local[m]: candidate counts never grow.
//   Timeout / desynchronized epoch / non-finite peer / fallback row => thr[m] = local[m] (pre-P30 behaviour bit for bit).
//   Only this communication kernel uses SYSTEM-scope fences / atomics (it is the ONLY kernel of the pipeline with an acquire,
//   i.e. the only one that may emit a cache invalidate); every compute kernel is unchanged in that respect.
//   ZERO cross-device hipEvent: the two ranks run paired single-device graphs (or eager streams) synchronized by the slot flags.
// Buffers (`HipDevice::alloc_finegrained`, zeroed ONCE at startup, never between steps): local_seed_buf [2 * max_rows] u32 (written
// by the PEER), peer_seed_buf = the peer's local_seed_buf (P2P-mapped), local_flag / peer_flag [2] u64, seq_dev [1] u64 (local).
// EPOCH CONTRACT (caller): both ranks issue exactly the same sequence of exchange-active chunks (same M, max_rows, knob state,
// graph replays). Active per chunk iff knob on && `p2p_seed != nullptr` && `p2p_seed->valid()` && chunk rows `mc <= max_rows` &&
// the screen path runs.
struct FitqHsP2PSeed {
    uint32_t* local_seed_buf = nullptr; // [2 * max_rows] on the local GPU (ping-pong by seq & 1; IEEE-754 float32 bits)
    uint32_t* peer_seed_buf  = nullptr; // [2 * max_rows] the PEER's local_seed_buf (P2P-mapped posted writes)
    uint64_t* local_flag     = nullptr; // [2] on the local GPU (written by the peer)
    uint64_t* peer_flag      = nullptr; // [2] the PEER's local_flag
    uint64_t* seq_dev        = nullptr; // [1] on the local GPU (device-side epoch, HipGraph-replay invariant)
    uint32_t  rank           = 0u;      // 0 or 1 (diagnostic only)
    uint32_t  max_rows       = kFitqPlain8HsMaxRows; // slot stride of the seed buffers (>= chunk mc)
    uint64_t  spin_limit     = 0ull;    // 0 = default bounded spin; > 0 = custom poll bound (graceful local fallback)
    bool      valid() const noexcept {
        return local_seed_buf != nullptr && peer_seed_buf != nullptr && local_flag != nullptr && peer_flag != nullptr &&
               seq_dev != nullptr && max_rows > 0u;
    }
};

// Knob / test hooks (env read ONCE per process). Override: -1 = env/default, 0 = force off, any other value = force on (the getter
// reports the normalized -1 / 0 / 1). Host-side only, between launches. The counter is the number of `k_fitq_plain8_hs_p2p_seed_max`
// host enqueues (a captured graph counts its launches once, at capture).
void     fitq_hs_set_p2p_seed_p30_override_for_test(int v) noexcept;
int      fitq_hs_get_p2p_seed_p30_override_for_test() noexcept;
bool     fitq_hs_p2p_seed_p30_active() noexcept;
uint64_t fitq_hs_p2p_seed_p30_launches_for_test() noexcept;
void     fitq_hs_reset_p2p_seed_p30_launches_for_test() noexcept;

// [P33] `MAGNETO_FITQ_HS_2BIT_WMMA_P33` (opt-in default 0 after Slot 1 pruning; ONLY exact "1" enables; env read ONCE per process).
// When on, the Plain8 HS build tail-packs the 2-bit table (q2 payload + beta2) after the 4-bit table inside `q4_bytes`. Override: -1 = env/default, 0/1 forced.
constexpr bool fitq_hs_2bit_wmma_p33_parse(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
static_assert(!fitq_hs_2bit_wmma_p33_parse(nullptr) && !fitq_hs_2bit_wmma_p33_parse("") && fitq_hs_2bit_wmma_p33_parse("1") &&
                  !fitq_hs_2bit_wmma_p33_parse("00") && !fitq_hs_2bit_wmma_p33_parse("0") && !fitq_hs_2bit_wmma_p33_parse("11"),
              "P33: MAGNETO_FITQ_HS_2BIT_WMMA_P33 is opt-in default OFF (only exact 1 enables)");
bool     fitq_hs_2bit_wmma_p33_enabled() noexcept;
void     fitq_hs_set_2bit_wmma_p33_override_for_test(int v) noexcept;
int      fitq_hs_get_2bit_wmma_p33_override_for_test() noexcept;
uint64_t fitq_hs_2bit_wmma_p33_launches_for_test() noexcept;
void     fitq_hs_reset_2bit_wmma_p33_launches_for_test() noexcept;

// =====================================================================================================================================
// [P31W1] `MAGNETO_Q4_FITQ_DF_ARGMAX_P31` (default 1; exactly "0" disables; env read ONCE per process => HipGraph-invariant; the test
// override wins: -1 = env / default, 0 = off, anything else = on; the getter reports the normalized -1 / 0 / 1).
// The FITQ twin of the EXL3 P29-W2 DFlash2 argmax head:
//   (a) `Qwen4DFlashDrafter` (models/qwen4/src/qwen4_dflash.cpp, `argmax_head_kind`) may select the target's FITQ exact argmax
//       head (`Qwen4Graph::project_lm_head_argmax_fitq_rank` = rotate_quant_a8 + `launch_fitq_plain8_hs_pipeline`) when this knob
//       is on (the P30 opt-in MAGNETO_Q4_DF_FITQ_ARGMAX_P30 still works as before);
//   (b) the drafter enqueues that head inside a `FitqDfArgmaxP31Scope` (host-only, thread-local, nests; like the mHC tail Scopes):
//       while a scope armed with `tp2 == true` is open on the enqueueing thread AND the knob is on, every
//       `launch_fitq_plain8_hs_pipeline` chunk that receives a valid `p2p_seed` runs the P30 cross-rank seed-threshold exchange
//       (`k_fitq_plain8_hs_p2p_seed_max`, the exact protocol documented above) even when MAGNETO_FITQ_HS_P2P_SEED_P30 is off.
//       That is exactly what the EXL3 argmax head does by default (MAGNETO_EXL3_HS_P2P_SEED_P29W2 = 1): rank 1 of a TP = 2 vocab
//       split, whose row maximum usually sits in the bulk of the logit distribution, overflows the 4096-candidate cap on most calls
//       and pays a pruned device fallback; with the peer's exact seed as filter threshold its candidate list collapses
//       (candidate counts never grow, see the exactness argument above => ids / values stay 0-bit-diff vs the local pipeline).
//       The TARGET's own argmax (verify, `hs_seed_tgt_bufs_`) never opens the scope, so its behaviour is unchanged.
//   Pure host decision at enqueue / capture time: no new device code, no new kernel (=> no new PRIV / VSP / SSP / global_inv surface).
//   EPOCH CONTRACT (caller): both ranks open the scope around the SAME sequence of pipeline calls (the drafter's TP == 2 greedy head
//   calls `call_rank_argmax` for rank 1 and rank 0 with the same k inside one scope each).
// Counter: `k_fitq_plain8_hs_p2p_seed_max` enqueues that ran ONLY because of this scope (the P30 knob was off); the P30 launch
// counter keeps counting every exchange launch.
bool     fitq_df_argmax_p31_enabled() noexcept;
void     fitq_set_df_argmax_p31_override_for_test(int v) noexcept;
int      fitq_get_df_argmax_p31_override_for_test() noexcept;
uint64_t fitq_df_argmax_p31_seed_launches_for_test() noexcept;
void     fitq_reset_df_argmax_p31_seed_launches_for_test() noexcept;
// Default ON unless exactly "0" (unset / empty / anything else => ON). Exposed for the CPU tests.
constexpr bool fitq_df_argmax_p31_parse(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }
static_assert(fitq_df_argmax_p31_parse(nullptr) && fitq_df_argmax_p31_parse("") && fitq_df_argmax_p31_parse("1") &&
                  fitq_df_argmax_p31_parse("00") && !fitq_df_argmax_p31_parse("0"),
              "P31W1: MAGNETO_Q4_FITQ_DF_ARGMAX_P31 is on unless exactly 0");
// True while a scope with tp2 == true is open on the calling thread and the knob is on (what the pipeline launcher consults).
bool     fitq_df_argmax_p31_scope_active() noexcept;
class FitqDfArgmaxP31Scope {
public:
    explicit FitqDfArgmaxP31Scope(bool tp2) noexcept;
    ~FitqDfArgmaxP31Scope();
    FitqDfArgmaxP31Scope(const FitqDfArgmaxP31Scope&)            = delete;
    FitqDfArgmaxP31Scope& operator=(const FitqDfArgmaxP31Scope&) = delete;

private:
    bool prev_;
};

// [P30] `p2p_seed` (optional, default null = single-rank behaviour, every pre-P30 call site unchanged): see above.
// [P31W1] Also exchanges (valid `p2p_seed` only) inside an active `FitqDfArgmaxP31Scope`, see above.
void launch_fitq_plain8_hs_pipeline(void* stream,
                                    const void* a_i8,
                                    const void* amax_f32,
                                    const void* sum_a_i32,
                                    const void* p8_u8,
                                    const void* s_row_f16,
                                    const void* q4_data,
                                    const void* gscale_u8,
                                    const void* beta_f16,
                                    void* ws_dev,
                                    void* out_ids_i32,
                                    void* out_vals_f32,
                                    uint32_t M,
                                    uint32_t V,
                                    uint32_t K,
                                    const void* q2_data = nullptr,
                                    const void* beta2_f16 = nullptr,
                                    const FitqHsP2PSeed* p2p_seed = nullptr);

// 4-bit WMMA Top-16 approximate screen + exact Plain8 rescore of top-64 candidates into `[M, 16]`
// descending exact logits (ties -> lowest id). Supported for `1 <= M <= 16`, `K <= 2048`, `K % 128 == 0`, `V >= 16`.
bool fitq_plain8_hs_top16_supported(uint32_t M, uint32_t V, uint32_t K) noexcept;
void launch_fitq_plain8_hs_top16_wmma(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* p8_u8,
                                      const void* s_row_f16,
                                      const void* q4_data,
                                      const void* gscale_u8,
                                      void* ws_dev,
                                      void* out_ids_i32,
                                      void* out_vals_f32,
                                      uint32_t M,
                                      uint32_t V,
                                      uint32_t K);

void launch_fitq_plain8_coalesced_argmax(void* stream,
                                         const void* a_i8,
                                         const void* amax_f32,
                                         const void* sum_a_i32,
                                         const void* p8_u8,
                                         const void* s_row_f16,
                                         void* ws_dev,
                                         void* out_id_i32,
                                         void* out_val_f32,
                                         uint32_t N,
                                         uint32_t K);

} // namespace magneto::kernels
