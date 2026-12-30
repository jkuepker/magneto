#pragma once

// models/qwen4/kernels/qwen4_gdn.hpp -- [P22-W4] GDN chunk-64 prefill: slice-span policy (Lever a) + 0-bit-diff prep / scan
// kernels (Lever b), both behind MAGNETO_Q4_GDN_SCAN_P22.
// Pure C++20 (NO HIP / ROCm headers): included by qwen4_gdn_wmma.hip (definitions) and by the GPU test
// models/qwen4/tests/test_p22_w4_gdn_prefill.inc (declarations of the test hooks).
//
// ---- Lever (a): slice span ----
// launch_gdn_chunk64_prefill (qwen4_kernels.hpp) runs prep (W / U / P, F32, 1280 B per (token, v-head)) and then the sequential
// state scan. qwen4_graph.cpp hands it `w.g_chunk_ws.slice(0, gdn_chunk64_workspace_bytes(T, d))`, i.e. a workspace that ALWAYS
// holds the full-T un-sliced F32 layout (carved once at start-up for max_tokens). Since Phase 10A-4 / P19-W2 a long
// single-sequence prefill is processed in fixed 1024-token slices (prep, scan, prep, scan, ...; the scan carries the exact F32 S
// between slices through a [nv, 128, 128] buffer placed after the slice inside the same workspace). The slicing exists only for
// Infinity-Cache locality of W / U / P, never for workspace capacity.
// P22 replaces the fixed 1024-token default with a byte-budgeted, balanced slice span:
//   * max span S(nv) = the largest 1024 * 2^k (<= kQ4GdnP22MaxSpan) whose W / U / P slice footprint
//     S * nv * 1280 B stays <= kQ4GdnP22SliceBudgetBytes (80 MiB): nv = 32 (TP=1) -> 2048, nv = 16 (TP=2) -> 4096,
//     nv = 8 -> 8192. The TP=2 slice then has the same footprint as the TP=1 one.
//   * T <= S: ONE prep + ONE scan over the whole prefill (the un-sliced path: no carry round trip at all).
//   * T >  S: n = ceil(T / S) slices of round_up_64(ceil(T / n)) tokens (the last one shorter): never a tiny tail slice,
//     never more slices than the fixed-span split, and slice + carry always fits a gdn_chunk64_workspace_bytes(T) workspace
//     (T - slice >= T / 2 - 64 >= 52 rows = the 2 MiB carry at any nv, for every T > S >= 1024).
//   Slices start on multiples of 64 tokens, so every chunk-64 boundary -- and therefore every FP32 / WMMA operation, the
//   output o and the final S -- is bit-identical to P22 = 0 and to the un-sliced path (the existing 0-bit slice invariance).
//   Launches per 8K single-sequence prefill and GDN layer (prep + scan pairs): P22 = 0 -> 8; P22 = 1 -> 4 (TP=1) / 2 (TP=2).
//   Engagement: only where the P19 1024-token AUTO default would apply (no explicit MAGNETO_Q4_GDN_PREFILL_SUBCHUNK value or
//   subchunk test override, P19 on), single-sequence batches only. Explicit sizes (including "0" = no slicing) always win.
//
// ---- Lever (b): kernels (both in the W17 slot of the FAST_PREFILL=4 dispatch; W / U / P / o / S 0-bit vs the W17 kernels) ----
//   prep: k_gdn_chunk_prep_p22_pair = k_gdn_chunk_prep_w13_pair (one block per KV-head pair; the exact FP32 Step 1
//         L_raw = K K^T / P_raw = Q K^T and the Q / K tile loads done ONCE for v-heads 2j, 2j + 1, whose q / k rows are bit copies
//         under GdnDims::qk_repeated_by_ratio -- what qwen4_graph.cpp sets) + W17's two 0-bit changes per head (diagonal-block-only
//         Am zeroing on full chunks; the V column tile requested before the four W stores). Used when qk_repeated_by_ratio,
//         nv == 2 * nk and the launch has >= kQ4GdnP22PairMinBlocks pair blocks (chunks * nk; 64 CUs keep >= 2 blocks each);
//         otherwise k_gdn_chunk_prep_w10<true> (W17) runs unchanged.
//   scan: k_gdn_chunk_scan<6, true, true, true, false, true> = scan<6, true, true, true> whose Q S holder waves read their Q row
//         ONCE (8 x 32 B fragments kept in registers for the |max| scale and the FP16 WMMAs) instead of twice (W8's two-pass
//         form): same values, same fmaxf / fmaf order -> o and S 0-bit. Register cost: the pre-W8 scan<6, true> holder branch
//         (~218 VGPRs, an estimate; the ISA dump decides) with a compiler fence between its two 4-slice WMMA groups.
// The P22 kernels engage on the unpinned production dispatch (no GDN stage / W15 / W16 / W17 / P20 test override set), or wherever
// their slot is reached when the P22 test override is set explicitly. They count as W17-slot launches as well.
//
// ---- MAGNETO_Q4_GDN_SCAN_P22 modes (env read once and cached; test override wins) ----
//   0 off (P19 slicing, W17 kernels) | 1 span + prep + scan (DEFAULT) | 2 span only | 3 prep + scan with P19 slicing |
//   4 span + prep | 5 span + scan | >= 64: explicit max span (clamped to [1024, 65536], multiple of 64) + prep + scan.
//   Unset / empty / non-numeric / 6..63 -> 1; negative -> 0.
// The knob is host-side only: the slice plan and the kernel choice depend on host shapes only and are baked into captured graphs.
//
// ---- [P25] Multi-branch speculative tree verify (`dflash-tree`, c = 1, T = 0) ----
// The device tree descriptor + every tree-mode launcher (PLE dilated conv, GDN conv + recurrent step, GQA q/k RoPE + KV write,
// QSA index / score / select, GQA attention, post-commit KV + QSA compaction) are declared at the end of this header (pure C++,
// shared by qwen4_gdn.hip, qwen4_gqa_qsa.hip, qwen4_graph.cpp and the GPU tests). See "[P25]" below.

#include "qwen4_kernels.hpp"

#include <array>
#include <cstdint>

namespace magneto::qwen4 {

// [Q4-W10] MAGNETO_NO_Q4_W10_GDN_OPT=1 disables: the AUTO prefill slice is kQ4W10GdnSubchunk tokens for nv <= kQ4W10GdnMaxVHeads
// (TP = 2) instead of 1024. Explicit MAGNETO_Q4_GDN_PREFILL_SUBCHUNK / P22 spans keep precedence.
inline constexpr uint32_t kQ4W10GdnSubchunk  = 2048u;
inline constexpr uint32_t kQ4W10GdnMaxVHeads = 16u;
void     qwen4_gdn_set_w10_opt_override_for_test(int mode);  // -1 = env / default (on), 0 = off, other = on
uint64_t qwen4_gdn_w10_engaged_for_test() noexcept;          // launches that used the W10 slice size

inline constexpr uint32_t kQ4GdnP22MinSpan           = 1024u;        // never finer than the P19 default
inline constexpr uint32_t kQ4GdnP22MaxSpan           = 65536u;       // > any T (check_batch caps T at 65535)
inline constexpr uint64_t kQ4GdnP22SliceBudgetBytes  = 80ull << 20;  // W / U / P bytes of one slice (default policy)
inline constexpr uint32_t kQ4GdnP22BytesPerTokenHead = 1280u;        // F32 W (128) + U (128) + P (64) per (token, v-head)
inline constexpr uint32_t kQ4GdnP22PairMinBlocks     = 128u;         // pair prep only with >= 2 blocks per CU on 64 CUs

inline constexpr int kQ4GdnP22ModeOff         = 0;
inline constexpr int kQ4GdnP22ModeAll         = 1;
inline constexpr int kQ4GdnP22ModeSpanOnly    = 2;
inline constexpr int kQ4GdnP22ModeKernelsOnly = 3;
inline constexpr int kQ4GdnP22ModeSpanPrep    = 4;
inline constexpr int kQ4GdnP22ModeSpanScan    = 5;

// Raw knob / override value -> normalized mode (0..5, or an explicit span in [kQ4GdnP22MinSpan, kQ4GdnP22MaxSpan]).
constexpr int gdn_p22_norm_mode(long long v) noexcept {
    if (v <= 0) return kQ4GdnP22ModeOff;
    if (v <= 5) return static_cast<int>(v);
    if (v < 64) return kQ4GdnP22ModeAll;
    if (v < static_cast<long long>(kQ4GdnP22MinSpan)) v = kQ4GdnP22MinSpan;
    if (v > static_cast<long long>(kQ4GdnP22MaxSpan)) v = kQ4GdnP22MaxSpan;
    return static_cast<int>(static_cast<uint32_t>(v) & ~63u);
}
constexpr bool gdn_p22_mode_has_span(int m) noexcept { return m == 1 || m == 2 || m == 4 || m == 5 || m >= 64; }
constexpr bool gdn_p22_mode_has_prep(int m) noexcept { return m == 1 || m == 3 || m == 4 || m >= 64; }
constexpr bool gdn_p22_mode_has_scan(int m) noexcept { return m == 1 || m == 3 || m == 5 || m >= 64; }

// Default max slice span for `nv` v-heads (see above). nv == 0 is not a valid GdnDims; it maps to the minimum span.
constexpr uint32_t gdn_p22_default_span(uint32_t nv) noexcept {
    if (nv == 0u) return kQ4GdnP22MinSpan;
    uint32_t span = kQ4GdnP22MinSpan;
    while (span < kQ4GdnP22MaxSpan &&
           uint64_t(span) * 2u * nv * kQ4GdnP22BytesPerTokenHead <= kQ4GdnP22SliceBudgetBytes) {
        span *= 2u;
    }
    return span;
}

// Max slice span of normalized mode m for nv v-heads; 0 = no P22 slice policy (P19 slicing).
constexpr uint32_t gdn_p22_mode_span(int m, uint32_t nv) noexcept {
    if (!gdn_p22_mode_has_span(m)) return 0u;
    return m >= 64 ? static_cast<uint32_t>(m) : gdn_p22_default_span(nv);
}

// Balanced slice size (tokens, a multiple of 64 unless the whole prefill is one slice) for T tokens and max span `span`
// (a multiple of 64, >= 64). T <= span: one slice of T tokens.
constexpr uint32_t gdn_p22_slice_tokens(uint32_t T, uint32_t span) noexcept {
    if (span < 64u || T <= span) return T;
    const uint32_t n   = (T + span - 1u) / span;
    const uint32_t per = (T + n - 1u) / n;
    return (per + 63u) & ~63u;
}

// Number of prep (= scan) launches the policy issues for one single-sequence prefill of T >= 1 tokens.
constexpr uint32_t gdn_p22_num_slices(uint32_t T, uint32_t span) noexcept {
    const uint32_t sl = gdn_p22_slice_tokens(T, span);
    return sl == 0u ? 0u : (T + sl - 1u) / sl;
}

// Pair-prep occupancy gate: `chunks` real chunk-64 slots of one prep launch, nk KV heads (one pair block each).
constexpr bool gdn_p22_pair_fills_gpu(uint32_t chunks, uint32_t nk) noexcept {
    return uint64_t(chunks) * nk >= kQ4GdnP22PairMinBlocks;
}

static_assert(gdn_p22_default_span(32u) == 2048u, "P22: TP=1 (nv = 32) span");
static_assert(gdn_p22_default_span(16u) == 4096u, "P22: TP=2 (nv = 16) span");
static_assert(gdn_p22_default_span(8u) == 8192u, "P22: nv = 8 span");
static_assert(gdn_p22_default_span(64u) == 1024u, "P22: wide heads never go below the P19 span");
static_assert(uint64_t(gdn_p22_default_span(32u)) * 32u * kQ4GdnP22BytesPerTokenHead <= kQ4GdnP22SliceBudgetBytes,
              "P22: the TP=1 slice respects the byte budget");
static_assert(gdn_p22_slice_tokens(8192u, 2048u) == 2048u && gdn_p22_num_slices(8192u, 2048u) == 4u, "P22: 8K TP=1");
static_assert(gdn_p22_slice_tokens(8192u, 4096u) == 4096u && gdn_p22_num_slices(8192u, 4096u) == 2u, "P22: 8K TP=2");
static_assert(gdn_p22_slice_tokens(2048u, 2048u) == 2048u && gdn_p22_num_slices(2048u, 2048u) == 1u, "P22: T == span");
static_assert(gdn_p22_slice_tokens(2049u, 2048u) == 1088u && gdn_p22_num_slices(2049u, 2048u) == 2u, "P22: balanced tail");
static_assert(gdn_p22_slice_tokens(8193u, 2048u) == 1664u && gdn_p22_num_slices(8193u, 2048u) == 5u, "P22: 8K + 1");
static_assert(gdn_p22_slice_tokens(65535u, 1024u) == 1024u && gdn_p22_num_slices(65535u, 1024u) == 64u, "P22: max T");
static_assert((gdn_p22_slice_tokens(3001u, 1024u) % 64u) == 0u && gdn_p22_slice_tokens(3001u, 1024u) <= 1024u,
              "P22: slices stay 64-aligned and within the span");
// Slice + carry fit (per v-head, in bytes: slice * 1280 + 65536 <= T * 1280) at the tightest legal point, T = span + 1:
static_assert(uint64_t(gdn_p22_slice_tokens(1025u, 1024u)) * kQ4GdnP22BytesPerTokenHead + 128u * 128u * 4u <=
                  uint64_t(1025u) * kQ4GdnP22BytesPerTokenHead,
              "P22: slice + carry fits the full-T workspace at T = span + 1");
static_assert(gdn_p22_norm_mode(-3) == 0 && gdn_p22_norm_mode(0) == 0 && gdn_p22_norm_mode(1) == 1 &&
                  gdn_p22_norm_mode(5) == 5 && gdn_p22_norm_mode(6) == 1 && gdn_p22_norm_mode(63) == 1 &&
                  gdn_p22_norm_mode(64) == 1024 && gdn_p22_norm_mode(5000) == 4992 && gdn_p22_norm_mode(1ll << 40) == 65536,
              "P22: mode normalization");
static_assert(gdn_p22_mode_span(1, 32u) == 2048u && gdn_p22_mode_span(3, 32u) == 0u && gdn_p22_mode_span(0, 32u) == 0u &&
                  gdn_p22_mode_span(4096, 32u) == 4096u,
              "P22: mode -> span");
static_assert(!gdn_p22_mode_has_prep(2) && !gdn_p22_mode_has_scan(2) && gdn_p22_mode_has_prep(4) &&
                  !gdn_p22_mode_has_scan(4) && !gdn_p22_mode_has_prep(5) && gdn_p22_mode_has_scan(5) &&
                  gdn_p22_mode_has_prep(1024) && gdn_p22_mode_has_scan(1024) && !gdn_p22_mode_has_span(3),
              "P22: mode -> levers");
static_assert(gdn_p22_pair_fills_gpu(16u, 8u) && !gdn_p22_pair_fills_gpu(15u, 8u) && gdn_p22_pair_fills_gpu(8u, 16u),
              "P22: pair occupancy gate");

// ---- Test / introspection hooks (defined in qwen4_gdn_wmma.hip). Host-side only; must not flip while a graph that contains
// a prefill is being captured. ----
// Override: -1 = MAGNETO_Q4_GDN_SCAN_P22 env / default (mode 1); any other value is normalized by gdn_p22_norm_mode.
void     qwen4_gdn_set_scan_p22_override_for_test(int mode);
// Mode in effect (normalized): 0..5 or the explicit max span.
int      qwen4_gdn_scan_p22_mode_for_test() noexcept;
// Max slice span the policy uses for `nv` v-heads (0 when the mode has no span policy).
uint32_t qwen4_gdn_p22_span_for_test(uint32_t nv) noexcept;
// Host enqueue counters of launch_gdn_chunk64_prefill (every prep / scan launch, any kernel variant, any slice policy; a
// captured graph counts its launches once at capture, replays never touch them -- no device-side counters exist).
uint64_t qwen4_gdn_p22_prep_launches_for_test() noexcept;
uint64_t qwen4_gdn_p22_scan_launches_for_test() noexcept;
// Enqueues of the Lever (b) kernels: k_gdn_chunk_prep_p22_pair / k_gdn_chunk_scan<6, true, true, true, false, true>.
uint64_t qwen4_gdn_p22_prep_kernel_launches_for_test() noexcept;
uint64_t qwen4_gdn_p22_scan_kernel_launches_for_test() noexcept;
// launch_gdn_chunk64_prefill calls whose slicing was decided by the P22 policy.
uint64_t qwen4_gdn_p22_engaged_for_test() noexcept;
// Slice size (tokens) of the most recent launch_gdn_chunk64_prefill call that enqueued work; 0 = un-sliced (one prep + scan).
uint32_t qwen4_gdn_p22_last_slice_tokens_for_test() noexcept;
void     qwen4_gdn_reset_p22_launches_for_test() noexcept;

// ---- [P23] MAGNETO_Q4_PF_GDN_P23 (default 1; exactly "0" disables) ----------------------------------------------------------------
// Lever (b)'s PREP kernel alone: in the W17 prep slot of the FAST_PREFILL=4 dispatch, k_gdn_chunk_prep_pair_w10<true> (one block per
// KV-head pair: the exact FP32 Step 1 L_raw = K K^T / P_raw = Q K^T and the 2 x 32 KiB Q / K tile loads done ONCE for v-heads 2j and
// 2j + 1, then per head W17's sequence) replaces k_gdn_chunk_prep_w10<true> under the SAME conditions as P22's prep lever
// (qk_repeated_by_ratio, nv == 2 nk, chunks * nk >= kQ4GdnP22PairMinBlocks) but WITHOUT P22's slice-span policy and WITHOUT its
// 218-VGPR scan: the P19 1024-token slicing and the W17 scan are untouched. Why: P22 was A/B-pruned as ONE knob (span + prep + scan,
// "GDN_SCAN_P22=0"); its prep lever was never measured alone. Per 1024-token slice the pair prep halves the prep grid (512 -> 256
// blocks at TP = 1, 256 -> 128 at TP = 2) and the q / k HBM reads (the repeat_interleave copies are read once), at ~1.6-1.7x the
// per-block time (Step 1 once, Steps 2-4 twice): at the 2 blocks / WGP the 32 KiB LDS union allows, 8 -> ~6.8 (TP = 1) / 4 -> ~3.4
// (TP = 2) residency rounds per slice. W / U / P (hence o and S) are 0-bit-diff vs k_gdn_chunk_prep_w10<true> (the P22 test's
// contract). Engagement: env / default only on the unpinned production dispatch (no stage / W15 / W16 / W17 / P20 test override)
// with NO explicit P22 test override (the P22 suites pin their reference kernels through it); an explicit P23 override decides
// wherever the W17 prep slot is reached. The chunk_scan is
// NOT changed by P23 (see qwen4_gdn_wmma.hip: its 2-barrier chunk loop is at the floor every W12 / W15 / P20 / P22 variant failed
// to beat; the remaining lever is residency, capped at 3 blocks / WGP by 21 KiB LDS + ~200 VGPRs).
// Hooks (defined in qwen4_gdn_wmma.hip): override -1 = env / default, 0 = off, other = on.
void     qwen4_gdn_set_pf_p23_override_for_test(int mode);
int      qwen4_gdn_get_pf_p23_override_for_test() noexcept;
bool     qwen4_gdn_pf_p23_env_enabled_for_test() noexcept;
uint64_t qwen4_gdn_pf_p23_prep_launches_for_test() noexcept;  // pair-prep enqueues taken because of P23 (not P22)
void     qwen4_gdn_reset_pf_p23_launches_for_test() noexcept;

// ---- [P27] MAGNETO_Q4_PF_GDN_P27 (default 1; exactly "0" disables) ----------------------------------------------------------------
// The W17 prep slot's k_gdn_chunk_prep_w10<true> launch runs k_gdn_chunk_prep_p27: the same grid / block / args and every FP32 / WMMA
// operation of w10<true> in exactly 21,504 B of static LDS instead of 32 KiB (Step 1 in 4 quarter-d passes over 2 x 8 KiB K / Q tiles;
// Gs / Bs / Cs in the Am pad columns; Step 2's Ls / Ts scratch in Am's strictly-upper off-diagonal blocks; Steps 3 / 4 staged through
// an 8-row half tile in two passes), i.e. 3 resident blocks per WGP instead of 2: per 1024-token P19 slice 8 -> 6 residency rounds at
// TP = 1 (nv = 32), 5 -> 3 at TP = 2 (nv = 16). Why this lever and not the pruned ones: prep is LDS-residency bound (VGPRs would allow 3
// blocks / WGP), while P22 / P23 pair prep cut the block count (fewer, fatter blocks) and P20 shrank only the Step-1 tile. W / U / P
// (hence o and S of the unchanged scan) are 0-bit-diff vs w10<true>. The scan is NOT changed (its residency is capped by ~21 KiB LDS AND
// ~200 VGPRs together; see the P23 note above). Engagement: env / default only on the unpinned production dispatch (P23's conditions)
// with no P23 override; an explicit P27 override decides wherever the w10<true> launch is reached (an explicitly enabled P22 / P23 pair
// prep keeps precedence). Hooks (defined in qwen4_gdn_wmma.hip): override -1 = env / default, 0 = off, other = on.
void     qwen4_gdn_set_pf_p27_override_for_test(int mode);
int      qwen4_gdn_get_pf_p27_override_for_test() noexcept;
bool     qwen4_gdn_pf_p27_env_enabled_for_test() noexcept;
uint64_t qwen4_gdn_pf_p27_prep_launches_for_test() noexcept;  // k_gdn_chunk_prep_p27 enqueues (host count; captures count once)
void     qwen4_gdn_reset_pf_p27_launches_for_test() noexcept;

// =================================================================================================================================
// [P25] Tree verify (one sequence, M <= 16 nodes inside the kQ4MaxVerifyRows / BM = 16 window).
//
// Node 0 is the anchor; nodes are in topological order (0 <= parent[i] < i), depth[i] = depth[parent[i]] + 1 and
// mask[i] = (1 << i) | mask[parent[i]]. Node i is computed EXACTLY like sequential T = 1 decode of its root-to-node path:
//   * logical position  pos0 + depth[i]  (RoPE-64, QSA causal length, PLE n-gram context, GQA dense / sparse list),
//   * physical KV slot  pos0 + i         (no sibling collision; the winners are compacted after the commit),
//   * GDN / GDN-conv / PLE-conv records: row i reads the record of parent[i] (written by the same thread earlier in the
//     same launch) and writes its own record tok_state_out[i].
// The descriptor lives in the batch blob (one H2D per rank with the rest of the step descriptor; HipGraph-invariant).
// =================================================================================================================================
inline constexpr uint32_t kQ4TreeMaxNodes = 16u;

// Device descriptor layout (I32 words).
inline constexpr uint32_t kQ4TreeOffActive  = 0u;    // 1 = tree step
inline constexpr uint32_t kQ4TreeOffPos0    = 1u;    // committed length (logical / physical base)
inline constexpr uint32_t kQ4TreeOffNodes   = 2u;    // node count M
inline constexpr uint32_t kQ4TreeOffParent  = 16u;   // [16] parent (node 0: -1)
inline constexpr uint32_t kQ4TreeOffDepth   = 32u;   // [16] depth
inline constexpr uint32_t kQ4TreeOffMask    = 48u;   // [16] ancestor-or-self bit mask (u32 bits)
inline constexpr uint32_t kQ4TreeOffKvPos   = 64u;   // [16] physical KV write position pos0 + i (-1 for dummy rows)
inline constexpr uint32_t kQ4TreeOffAttnPos = 80u;   // [16] attention "position" word: kQ4TreeAttnPosList (or -1)
inline constexpr uint32_t kQ4TreeOffPath    = 96u;   // [16][16] physical position of node i's depth-d ancestor (-1 past depth)
inline constexpr uint32_t kQ4TreeDescInts   = kQ4TreeOffPath + kQ4TreeMaxNodes * kQ4TreeMaxNodes;  // 352
// Tree attention runs the explicit-list split-K path for every row. A non-negative position word that can never equal
// count - 1 (count <= 2051) keeps the kernels' "list == [0, pos]" dense-prefix shortcut off, so every list entry (a
// PHYSICAL position) is honoured; the split geometry is a function of the count only (== sequential decode).
inline constexpr int32_t  kQ4TreeAttnPosList = 0x7FFFFFF0;
static_assert(kQ4TreeDescInts % 16u == 0u, "tree descriptor is a whole number of 64 B lines");

// Pure host fill of the device descriptor `d` [kQ4TreeDescInts] for a tree of `n` nodes at committed length `pos0`
// (`parent[0..n)`). Returns false (and leaves `d` with active = 0) when the parents are not a valid topological tree.
// `dummy` (prewarm only): every position / KV word is -1 so state kernels skip the rows.
inline bool q4_tree_fill_desc(int32_t* d, uint32_t pos0, uint32_t n, const int32_t* parent, bool dummy = false) noexcept {
    if (d == nullptr) return false;
    for (uint32_t i = 0; i < kQ4TreeDescInts; ++i) d[i] = -1;
    d[kQ4TreeOffActive] = 0;
    d[kQ4TreeOffPos0]   = int32_t(pos0);
    d[kQ4TreeOffNodes]  = 0;
    if (parent == nullptr || n == 0u || n > kQ4TreeMaxNodes || parent[0] != -1) return false;
    std::array<int32_t, kQ4TreeMaxNodes>  depth{};
    std::array<uint32_t, kQ4TreeMaxNodes> mask{};
    depth[0] = 0;
    mask[0]  = 1u;
    for (uint32_t i = 1; i < n; ++i) {
        const int32_t p = parent[i];
        if (p < 0 || uint32_t(p) >= i) return false;
        depth[i] = depth[uint32_t(p)] + 1;
        mask[i]  = (1u << i) | mask[uint32_t(p)];
    }
    for (uint32_t i = 0; i < n; ++i) {
        d[kQ4TreeOffParent + i]  = parent[i];
        d[kQ4TreeOffDepth + i]   = depth[i];
        d[kQ4TreeOffMask + i]    = int32_t(mask[i]);
        d[kQ4TreeOffKvPos + i]   = dummy ? -1 : int32_t(pos0 + i);
        d[kQ4TreeOffAttnPos + i] = dummy ? -1 : kQ4TreeAttnPosList;
        // ascending bits of mask[i] == ascending depth along the root -> node path (topological order)
        uint32_t dd = 0u;
        for (uint32_t j = 0; j <= i; ++j) {
            if (((mask[i] >> j) & 1u) != 0u) d[kQ4TreeOffPath + i * kQ4TreeMaxNodes + dd++] = dummy ? -1 : int32_t(pos0 + j);
        }
    }
    d[kQ4TreeOffNodes]  = int32_t(n);
    d[kQ4TreeOffActive] = 1;
    return true;
}

// ---- launchers (tree descriptor `tree` = I32 [kQ4TreeDescInts] device view; batch = ONE sequence of M rows) ----
// PLE `launch_ple_dilated_conv_add` twin (norm_conv -> K = 4 / dilation 3 conv over the node's ancestor path -> h += gv + c).
// Same per-element FP32 expressions as qwen4_ple.hip's k_ple_conv_add (IEEE-strict TU), records per tok_state_out.
Status launch_ple_tree_conv_add_p25(HipStream& stream, const Q4Batch& batch, const DeviceView& tree, const DeviceView& h,
                                    const DeviceView& gv, const DeviceView& norm_conv_w, const DeviceView& conv_w,
                                    const SlotStateView& conv_state, const DeviceView& workspace, uint32_t hidden,
                                    uint32_t hc, float eps);
// GDN conv1d + qk-norm + recurrent step (k_gdn_fused_mt_step body, kTree): row i starts from parent[i]'s conv / S
// record. `ab_x` valid => the a / b projections are fused (k_q4_gdn_ab_mt_step_p18 body; a_raw / b_raw unused).
bool   gdn_tree_mt_step_p25_supported(const Q4Batch& batch, const GdnDims& dims) noexcept;
Status launch_gdn_tree_mt_step_p25(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& tree,
                                   const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                   const DeviceView& ab_x, const DeviceView& ab_wa, const DeviceView& ab_wb, uint32_t hidden,
                                   const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                   const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out);
// launch_gqa_split_q_gate_rope twin: RoPE at tok_pos (logical), K / V written at the tree's physical KV position.
Status launch_gqa_tree_q_gate_rope_p25(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& tree,
                                       const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                       const DeviceView& q_norm_w, const DeviceView& k_norm_w, const PagedKvView& kv,
                                       const DeviceView& q_out, const DeviceView& gate_out, float eps);
// QSA indexer for a tree step: iq / ik (ik -> `ik_tree` [16, 128], persistent per kv layer; NO pending / compress write),
// per-node scores (committed groups from ik_groups, path-completed groups from virtual keys == k_qsa_compress of the node's
// own ancestors), the unchanged top-k select on the logical position, then the list is remapped to physical positions.
// L <= 2051 rows get the dense logical list [0, pos] (remapped). Always writes sel_idx / sel_count (attention needs them).
Status launch_qsa_tree_index_select_p25(HipStream& stream, const Q4Batch& batch, const QsaDims& dims, const DeviceView& tree,
                                        const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                        const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_tree,
                                        const DeviceView& scores, const DeviceView& sel_idx, const DeviceView& sel_count,
                                        uint32_t max_ctx_tokens, float eps);
// Class X split-K attention over the per-node PHYSICAL lists produced above (stride kQ4QsaMaxSelected).
Status launch_gqa_tree_attn_gate_p25(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& tree,
                                     const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                     const DeviceView& sel_idx, const DeviceView& sel_count, const DeviceView& out,
                                     const DeviceView& workspace);

// Post-commit compaction (ONE launch per rank, eager): for every GQA layer, K / V (+ 1 B KV scales) rows of the winning
// nodes win[j] (physical pos0 + win[j]) move to pos0 + j (j = 1 .. L - 1, only where win[j] != j; topological order gives
// win[j] >= j, the kernel stages every source row before any write), then the QSA pending ring / compressed groups of
// positions pos0 .. pos0 + L - 1 are replayed in order exactly like L sequential T = 1 steps (k_qsa_compress /
// k_qsa_pending semantics) from the persistent per-layer `ik_tree` rows of the winners.
inline constexpr uint32_t kQ4TreeMaxKvLayers = 16u;
struct Q4TreeCompactLayer {
    PagedKvView kv;
    QsaBuffers  qsa;      // ik_pending / ik_groups base views of this kv layer (invalid => no QSA replay)
    DeviceView  ik_tree;  // BF16 [16, 128]
};
struct Q4TreeCompactArgs {
    uint32_t                                                num_layers = 0;
    std::array<Q4TreeCompactLayer, kQ4TreeMaxKvLayers>     layers{};
    uint32_t                                                nkv        = 0;   // local kv heads
    int32_t                                                 slot       = -1;
    uint32_t                                                pos0       = 0;
    uint32_t                                                num_kept   = 0;   // L (>= 1)
    std::array<int32_t, kQ4TreeMaxNodes>                   win{};             // win[0] = 0
    bool                                                    move_kv    = false;
    bool                                                    replay_qsa = false;
    uint32_t                                                qsa_rot    = kQ4RotaryDim;
    float                                                   qsa_theta  = kQ4RopeTheta;
};
Status launch_gqa_compact_tree_kv_p25(HipStream& stream, const Q4TreeCompactArgs& args);

// =================================================================================================================================
// [P28] MAGNETO_Q4_GDN_P28 (default 1; exactly "0" disables = the pre-P28 kernels / launch sequences, bit for bit)
//
// (a) T = 1-per-sequence decode (`launch_gdn_fused_t1_step`, `launch_gdn_ab_t1_step_p18`, both the qwen4_kernels.hpp signatures and
//     the Q4GdnPreqOut overloads below) runs k_gdn_t1_step_p28: the same per-element FP32 math as k_gdn_fused_t1_step /
//     k_q4_gdn_ab_t1_step_p18, but the k-reductions of k^T S and q^T S no longer go through the 2 x 4 KiB `red_k` / `red_o` LDS
//     tables and 2 barriers per v-head. Phase C uses k_gdn_fused_mt_step's lane map (wave = 16-column v tile, lane = (k_grp =
//     lane >> 2, v_pair = lane & 3)) and its wave-local reduction: the 8 k-group partials are summed with `__shfl` gathers from lanes
//     v_pair + 4 w, w = 0 .. 7 in ASCENDING order starting from 0.0f -- exactly the association of the LDS table sum
//     (`kvm += red_k[w]`, w ascending), so o, the S records and the conv records are 0-bit identical. (A `__shfl_xor` butterfly would
//     regroup the 8 additions and is NOT bit-exact; it is deliberately not used.) The V conv of all `ratio` heads is staged in Phase A,
//     so the kernel has ONE workgroup barrier (q / k / v staging) instead of 1 + 2 * ratio; no LDS reduction tables (static LDS
//     ~9.5 KiB -> ~4.2 KiB, the V staging sized for kQ4GdnT1P28MaxRatio heads). Applies when nv / nk <= kQ4GdnT1P28MaxRatio (fused a / b: <= 4, P18's contract); otherwise the pre-P28 kernel runs.
//     k_gdn_fused_mt_step is NOT changed: its Phase C already reduces with that ascending `__shfl` gather (zero LDS, zero barriers);
//     its LDS holds the Phase A -> C operand staging (q / k / v produced by other waves), which no shuffle can replace.
//
// (b) Q4GdnPreqOut: the o_proj W4A8 input of qwen4_graph.cpp's GDN tail, i.e. EXACTLY what
//     `launch_gated_rmsnorm_had_quant_w14(stream, o_out, z, norm_w, suh_f16, dense_ws, T, nv, eps, a_i8_off, a_scale_off, done_off,
//     done_bytes)` writes (gated RMSNorm over each 128-head -> BF16 RNE -> x suh -> WHT-128 -> per-token-row symmetric INT8 with
//     scale = amax / 127 over the whole nv * 128 row; T == 1: `gemv_m1_preq` packed words, T >= 2: row-major; the 1 KiB `done` header
//     zeroed). `o_out` (BF16) is ALWAYS written as well (it is the source of the quantizer and stays the reference output).
//     * Decode (both t1 overloads), P28 on, nv in {16, 32}, `ticket` valid: FUSED into k_gdn_t1_step_p28. The per-row INT8 scale
//       spans all nk workgroups of the token, so each workgroup release-fences its o stores at agent scope and draws a last-arriver
//       ticket (`ticket[t]`, relaxed agent-scope fetch-add, self-reset to 0 by the last arriver; NO acquire fence -> `global_inv = 0`).
//       The last arriver re-reads the row's BF16 o through agent-scope atomic loads and runs k_gated_rmsnorm_had_quant_w14's per-row
//       body verbatim (same TU flags: IEEE-strict, contraction off) -> a_i8 / a_scale / done bit-identical to the unfused pair.
//     * Otherwise (P28 off, nv not in {16, 32}, no ticket, or prefill): the GDN launch, then launch_gated_rmsnorm_had_quant_w14 (the
//       reference itself). Prefill is deliberately NOT fused into k_gdn_chunk_scan: qwen4_gdn_wmma.hip is a -ffast-math TU (nnan /
//       ninf / afn / contract=fast function attributes), under which expf / sqrtf / 1/x and the isfinite guards of the quantizer
//       cannot be guaranteed 0-bit vs the IEEE-strict reference.
//     `ticket`: U32 [num_tokens] zero-initialized ONCE (e.g. the zero-filled start-up workspace); every launch leaves it 0 again
//     (HipGraph-replay safe). A poisoned word >= nk is sanitized at entry.
// Signatures: the qwen4_kernels.hpp declarations are unchanged (existing callers compile untouched); the overloads below add a
// trailing, NON-defaulted `const Q4GdnPreqOut&` (no overload ambiguity). An invalid Q4GdnPreqOut (`dense_ws` null) == the plain call.
// =================================================================================================================================
inline constexpr uint32_t kQ4GdnT1P28MaxRatio = 6u;  // Phase A: waves 2 .. 1 + ratio stage the V heads (8 waves per workgroup)

struct Q4GdnPreqOut {
    DeviceView z;                // BF16 [T, nv * 128] output gate (`z` of the gated RMSNorm)
    DeviceView norm_w;           // BF16 [128] gated RMSNorm weight (`L.gdn_norm_w`)
    DeviceView suh_f16;          // FP16 [nv * 128] o_proj input signs / scales (`L.e_gdn_out.suh`)
    DeviceView dense_ws;         // exl3_w4a8 DenseWs (`exl3_w4a8_ws_for(...)`, size exl3_w4a8_dense_ws_bytes(T, nv * 128, N))
    uint64_t   a_i8_off    = 0;  // from exl3_w4a8_dense_ws_a_offsets(T, nv * 128, ...)
    uint64_t   a_scale_off = 0;
    uint64_t   done_off    = 0;  // must be 0 (w14 contract)
    uint64_t   done_bytes  = 0;  // must be 1024 (w14 contract)
    float      eps         = 1e-6f;
    DeviceView ticket;           // U32 [T] self-resetting arrival counters (fused decode path only; invalid -> unfused)
    bool       valid() const noexcept { return dense_ws.dev_ptr != nullptr; }
};

Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                                const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                                const DeviceView& o_out, const Q4GdnPreqOut& preq);
Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnPreqOut& preq);
// Prefill: launch_gdn_chunk64_prefill(...) then (preq valid) launch_gated_rmsnorm_had_quant_w14 (see (b): never fused, any mode).
Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& q,
                                  const DeviceView& k, const DeviceView& v, const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out, const DeviceView& workspace,
                                  const Q4GdnPreqOut& preq);

// ---- [P28] test / introspection hooks (defined in qwen4_gdn.hip; host-side only, never while a captured graph is alive) ----
// Override: -1 = MAGNETO_Q4_GDN_P28 env / default (1), 0 = off, other = on.
void     qwen4_gdn_set_p28_override_for_test(int mode);
bool     qwen4_gdn_p28_enabled() noexcept;
// Host enqueue counters: k_gdn_t1_step_p28 launches (any variant) and those that carried the fused Q4GdnPreqOut epilogue.
uint64_t qwen4_gdn_p28_t1_launches_for_test() noexcept;
uint64_t qwen4_gdn_p28_preq_fused_launches_for_test() noexcept;
void     qwen4_gdn_reset_p28_launches_for_test() noexcept;

// =================================================================================================================================
// [P29] MAGNETO_Q4_GDN_MT_PREQ_P29 (default 1; exactly "0" disables = the plain mt kernel + launch_gated_rmsnorm_had_quant_w14)
//
// The P28 (b) Q4GdnPreqOut contract for the multi-token decode / verify / MTP step: `launch_gdn_fused_mt_step` and
// `launch_gdn_ab_mt_step_p18` overloads with a trailing, NON-defaulted `const Q4GdnPreqOut&` (the qwen4_kernels.hpp declarations
// are unchanged and have no default arguments, so both forms resolve by arity, unambiguously). With a VALID Q4GdnPreqOut the call
// ALWAYS writes EXACTLY what launch_gated_rmsnorm_had_quant_w14(o_out, z, norm_w, suh_f16, dense_ws, T, nv, eps, a_i8_off,
// a_scale_off, done_off, done_bytes) writes (T >= 2: row-major a_i8; a_scale; the 1 KiB `done` header zeroed) in addition to o_out,
// the conv records and the S records (all bit-identical to the plain call):
//   * FUSED into the mt kernel (k_gdn_mt_step_preq_p29, one launch) when P29 is on, the fused-conv mt kernel would run
//     (q4_gdn_fuse_conv_mt_enabled() && gdn_fused_mt_step_supported; for the ab form its own supported() contract), ONE sequence,
//     2 <= T <= 16, nv in {16, 32}, `ticket` valid (U32 [>= T], 4 B aligned) and the descriptor passes the w14 checks. The epilogue
//     runs after the recurrent token loop (the float4 s[16] state tile is dead): per token row, every workgroup (k-head) release-
//     fences its o stores at agent scope and draws `ticket[t]` (relaxed agent-scope fetch-add, sanitized at >= nk, self-reset to 0 by
//     the last arriver; NO acquire fence -> global_inv = 0); the last arriver of row t re-reads the BF16 o row through agent-scope
//     atomic loads and runs k_gated_rmsnorm_had_quant_w14's row body verbatim (two rows per pass: waves 0-7 / 8-15) -> a_i8 / a_scale
//     / done 0-bit-diff vs the unfused pair.
//   * Otherwise (P29 off, no ticket, B > 1, T == 1, bad descriptor, or the separate conv_only + recurrent_from_conv launches): the
//     GDN launch(es), then launch_gated_rmsnorm_had_quant_w14 itself (never silently skipped; a bad descriptor is reported by it).
//   An invalid Q4GdnPreqOut (`dense_ws` null) == the plain call. The ab form returns the plain call's error when unsupported.
// `ticket`: zero-initialized ONCE; every launch leaves it 0 again (HipGraph-replay safe; the qwen4_graph.cpp P28 ticket buffer holds
// max(max_tokens, 64) >= 16 words).
// =================================================================================================================================
Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                                const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                                const DeviceView& o_out, const DeviceView& workspace, const Q4GdnPreqOut& preq);
Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnPreqOut& preq);

// ---- [P29] hooks (defined in qwen4_gdn.hip; host-side only, never while a captured graph is alive) ----
// Override: -1 = MAGNETO_Q4_GDN_MT_PREQ_P29 env / default (1), 0 = off, other = on.
void     set_qwen4_gdn_mt_preq_p29_override_for_test(int mode);
bool     qwen4_gdn_mt_preq_p29_enabled() noexcept;
// Host enqueue counter of k_gdn_mt_step_preq_p29 (mt launches that carried the fused epilogue; a captured graph counts once).
uint64_t qwen4_gdn_mt_preq_p29_launches_for_test() noexcept;
void     qwen4_gdn_reset_mt_preq_p29_launches_for_test() noexcept;

// =================================================================================================================================
// [P29W3] MAGNETO_Q4_GDN_MT_P29W3 (opt-in default 0 after P29-W3 A/B; exactly "1" enables; 0 = the P18 kernel, bit for bit)
//
// `launch_gdn_ab_mt_step_p18` (plain signature, i.e. no valid Q4GdnPreqOut) runs k_q4_gdn_ab_mt_step_p29w3 instead of
// k_q4_gdn_ab_mt_step_p18<true, kMaxT <= 8> when gdn_mt_p29w3_shape_ok(num_tokens, nk, nv) holds and the kVec8 path applies (C % 8
// == 0, 16 B aligned qkv_raw / conv_w / conv records): grid (4 x the P18 grid, num_seqs), 128 threads. Each of the 4 workgroups of a
// (k-head, sequence) recomputes the conv + qk-norm / v of all tokens into LDS (only workgroup 0 writes the conv records), its 4
// waves each stream ONE of the k-head's a / b weight rows against every token's x row (gdn_ab_dot2048_p18's exact accumulation),
// one LDS-only barrier, then the 4 waves run 4 of P18's 16 (v-head, v-tile) Phase C units with the k / q broadcasts read as float4
// LDS loads instead of __shfl. o, the S records and the conv records are 0-bit-diff vs the P18 kernel.
// In-place records (some tok_out[t] == seq_state_in of that sequence, the non-verify production layout): the sequence runs on
// workgroup 0 alone (all 16 Phase C units in 4 rounds) -- a cross-workgroup conv-record WAR would otherwise exist; decided in-kernel
// from the device descriptor, so the host shape (and a captured graph) is unaffected.
// Fallbacks (P18 / P29 path, never skipped): knob off, T == 1 or T > 8, nk not in {8, 16}, nv != 2 nk, non-vec8, valid preq.
// `launch_gdn_fused_mt_step` (a_raw / b_raw, no fused a / b projections) is NOT changed by P29W3.
// =================================================================================================================================
inline constexpr uint32_t kQ4GdnMtP29w3MaxT = 8u;  // LDS / token capacity (qs / ks [8][128], vs [2][8][128])
inline constexpr uint32_t kQ4GdnMtP29w3Subs = 4u;  // workgroups per (k-head, sequence); 4 waves each = P18's 16 Phase C units

// Host shape gate (num_tokens T, local k / v heads). The knob, kVec8 and the Q4GdnPreqOut check are applied by the launcher.
constexpr bool gdn_mt_p29w3_shape_ok(uint32_t T, uint32_t nk, uint32_t nv) noexcept {
    return T >= 2u && T <= kQ4GdnMtP29w3MaxT && (nk == 8u || nk == 16u) && nv == 2u * nk;
}
static_assert(gdn_mt_p29w3_shape_ok(2u, 8u, 16u) && gdn_mt_p29w3_shape_ok(8u, 16u, 32u), "P29W3: TP=2 / TP=1 shapes, T = 2 .. 8");
static_assert(!gdn_mt_p29w3_shape_ok(1u, 8u, 16u) && !gdn_mt_p29w3_shape_ok(9u, 8u, 16u), "P29W3: T == 1 / T > 8 fall back");
static_assert(!gdn_mt_p29w3_shape_ok(4u, 16u, 16u) && !gdn_mt_p29w3_shape_ok(4u, 4u, 8u) && !gdn_mt_p29w3_shape_ok(4u, 32u, 64u),
              "P29W3: ratio != 2 / nk not in {8, 16} fall back");

// ---- [P29W3] hooks (defined in qwen4_gdn.hip; host-side only, never while a captured graph is alive) ----
// Override: -1 = MAGNETO_Q4_GDN_MT_P29W3 env / opt-in default (0), 0 = off, other = on.
void     set_qwen4_gdn_mt_p29w3_override_for_test(int mode);
bool     qwen4_gdn_mt_p29w3_enabled() noexcept;
// Host enqueue counter of k_q4_gdn_ab_mt_step_p29w3 (a captured graph counts once; the P18 counter is bumped as well).
uint64_t qwen4_gdn_mt_p29w3_launches_for_test() noexcept;
void     qwen4_gdn_reset_mt_p29w3_launches_for_test() noexcept;

// =================================================================================================================================
// [P29W5] MAGNETO_Q4_GDN_MT_P29W5 (default 1; exactly "0" disables = the P18 kernel, bit for bit)
//
// `launch_gdn_ab_mt_step_p18` runs k_q4_gdn_ab_mt_step_p29w5<kVec8, kMaxT> instead of k_q4_gdn_ab_mt_step_p18<kVec8, kMaxT> (every token
// capacity kMaxT in {1, 4, 8, 16} and both kVec8 forms): the SAME grid (nk [+ pad], num_seqs), block (512), ONE workgroup per (k-head,
// sequence), the same Phase A (conv + qk-norm / v) / Phase B (fused a / b) / Phase C (recurrent) split behind ONE LDS-only barrier,
// with the occupancy cliffs of the P18 kernel removed (ISA audit #19866 of <true, 8> / <true, 16>: 149 VGPRs, 16,512 B LDS):
//   * LDS: the V conv outputs are exact BF16 values (gdn_conv4_reg = bf2f(f2bf_rne(.))), so vs is stored as BF16 (uint16_t) and read
//     back with bf_lo / bf_hi (identical F32 words): 12,416 B at kMaxT = 8 (<= 16 KiB), 24,832 B at kMaxT = 16 (P18: 32,896 B);
//   * VGPRs: the fused a / b pair loads x and the w_a row once and refills each w_a chunk with the w_b chunk after that chunk's a
//     partial is reduced (<= 64 instead of up to 96 operand VGPRs); Phase C reads the k / q broadcasts as float4 LDS loads of the same
//     elements (P29W3's broadcast), re-read in the second pass (no 16-VGPR kb set live across the delta step), and the float4 s[16]
//     state loads cannot be scheduled into Phase A's live range; __launch_bounds__(512, 1) (no artificial waves-per-EU pressure).
// Every FP32 instruction and order is P18's => o, the S records and the conv records are 0-bit-diff vs MAGNETO_Q4_GDN_MT_P29W5=0 (rows_exact).
// Precedence: a valid Q4GdnPreqOut that FUSES (P29, k_gdn_mt_step_preq_p29) and an enabled P29W3 whose shape fits keep their kernels;
// otherwise P29W5 runs (a valid Q4GdnPreqOut that did not fuse is then served by the unfused w14, exactly like the P18 path). With the
// override at -1 P29W5 also yields when the P29W3 override is pinned (>= 0), so the P29W3 suite keeps its exact routes; an override > 0
// forces it. The P18 launch counter keeps counting every fused-a / b mt enqueue; the P29W5 counter counts k_q4_gdn_ab_mt_step_p29w5.
// `launch_gdn_fused_mt_step` (a_raw / b_raw) is NOT changed. The tatooine ISA audit must confirm VGPR / LDS / PRIV = VSP = SSP = 0.
// =================================================================================================================================
inline constexpr uint32_t kQ4GdnMtP29w5LdsMaxT   = 8u;      // token capacities up to this one fit ...
inline constexpr uint32_t kQ4GdnMtP29w5LdsBudget = 16384u;  // ... in 16 KiB of LDS (static_assert'ed in the kernel)
// Static LDS bytes of k_q4_gdn_ab_mt_step_p29w5<., kMaxT>: qs + ks (F32 [kMaxT][128]) + vs (BF16 [2][kMaxT][128]) + bts / egs.
constexpr uint32_t q4_gdn_mt_p29w5_lds_bytes(uint32_t max_t) noexcept {
    return 2u * max_t * 128u * 4u + 2u * max_t * 128u * 2u + 2u * 2u * max_t * 4u;
}
static_assert(q4_gdn_mt_p29w5_lds_bytes(8u) == 12416u && q4_gdn_mt_p29w5_lds_bytes(8u) <= kQ4GdnMtP29w5LdsBudget,
              "P29W5: kMaxT = 8 fits in 16 KiB (P18: 16,512 B)");
static_assert(q4_gdn_mt_p29w5_lds_bytes(16u) == 24832u, "P29W5: kMaxT = 16 (P18: 32,896 B)");

// ---- [P29W5] hooks (defined in qwen4_gdn.hip; host-side only, never while a captured graph is alive) ----
// Override: -1 = MAGNETO_Q4_GDN_MT_P29W5 env / default (1), 0 = off, other = on (stored 1). enabled() reports the knob (override /
// env) without the P29W3 yield rule.
void     qwen4_gdn_set_mt_p29w5_override_for_test(int mode);
int      qwen4_gdn_get_mt_p29w5_override_for_test() noexcept;
bool     qwen4_gdn_mt_p29w5_enabled() noexcept;
// Host enqueue counter of k_q4_gdn_ab_mt_step_p29w5 (a captured graph counts once; the P18 counter is bumped as well).
uint64_t qwen4_gdn_mt_p29w5_launches_for_test() noexcept;
void     qwen4_gdn_reset_mt_p29w5_launches_for_test() noexcept;

// =================================================================================================================================
// [W9] MAGNETO_NO_Q4_W9_GDN_FITQ2_FUSE (default ON; `=1` disables = plain GDN + launch_q4_gdn_gated_rmsnorm_fitq2_quant)
//
// Fused FITQ 2.0 GDN epilogue (`o * sigmoid(z) -> rmsnorm_128 -> BF16 RNE -> sign_in * FWHT-128 -> per-head block-128
// dynamic A8 quant + scale_blk + wsuma`, 0-bit identical to `launch_q4_gdn_gated_rmsnorm_fitq2_quant`) directly inside
// `k_gdn_t1_step_fitq2_w9` (decode `T == num_seqs`) and `k_gdn_mt_step_fitq2_w9` (multi-token decode/verify `1 <= T <= 16`,
// any `num_seqs >= 1`). Uses the zero-`global_inv` self-resetting last-arriver ticket (`ticket[0..T-1]`) + coherent
// agent-scope loads of `o_out`. Eliminates 48 launches + 48 `o [T, 2048]` HBM round-trips per step on TP=2 FITQ2.
// =================================================================================================================================
struct Q4GdnFitq2PreqOut {
    DeviceView z;              // BF16 [T, nv * 128]
    DeviceView norm_w;         // BF16 [128]
    DeviceView sign_in_u32;    // U32 [nv * 4] (rot_in == 128)
    DeviceView a_i8_out;       // I8 [T, nv * 128]
    DeviceView scale_blk_out;  // F32 [T, nv]
    DeviceView wsuma_out;      // F32 [T]
    float      eps = 1e-6f;
    DeviceView ticket;         // U32 [T] self-resetting arrival counters (zero-initialized once)
    bool       valid() const noexcept { return a_i8_out.dev_ptr != nullptr; }
};

Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w,
                                const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                                const SlotStateView& state, const DeviceView& o_out, const Q4GdnFitq2PreqOut& preq);
Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnFitq2PreqOut& preq);
Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w,
                                const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                                const SlotStateView& state, const DeviceView& o_out, const DeviceView& workspace,
                                const Q4GdnFitq2PreqOut& preq);
Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnFitq2PreqOut& preq);

void     qwen4_gdn_set_w9_fitq2_fuse_override_for_test(int mode);
bool     qwen4_gdn_w9_fitq2_fuse_enabled() noexcept;
uint64_t qwen4_gdn_w9_fitq2_fuse_launches_for_test() noexcept;
void     qwen4_gdn_reset_w9_fitq2_fuse_launches_for_test() noexcept;

} // namespace magneto::qwen4
