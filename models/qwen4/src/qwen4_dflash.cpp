// models/qwen4/src/qwen4_dflash.cpp — Qwen4 DFlash2 block-diffusion drafter (FITQ 6.00bpw, Slice F3c Call 1;
// direct BF16 safetensors loader + prompt-lookup bypass hook, Phase 12 [12-4]).
// PURE C++20: no <hip/...>, no inkling2. Kernels come from `dflash_launchers.hpp` / `fitq_launchers.hpp`.

#include "qwen4_dflash.hpp"

#include "dflash_launchers.hpp"
#include "exl3_head_screen.hpp"
#include "fitq_head_screen.hpp"  // [P30] fitq_plain8_hs_argmax_supported / kFitqPlain8HsMaxRows
#include "fitq_launchers.hpp"
#include "qwen4_dflash_q8.hpp"  // [P21-W4] fused kp + dyn_conv launcher, MAGNETO_Q4_DFLASH_FUSE_P21, TP=2 runtime knob
#include "../kernels/qwen4_dflash.hpp"

#include "magneto/safetensors.hpp"

#include <simdjson.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <concepts>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace magneto::qwen4 {

namespace {

namespace dj = simdjson::dom;

// Same knobs as Qwen4Graph::linear_fitq: INT8 WMMA is integer-exact (0-bit-diff vs SIMT A8), so M >= min_m (default 8;
// M=4 stays on SIMT for c=4 throughput) takes WMMA; MAGNETO_FITQ_WMMA_ROWS_EXACT=0 restores SIMT for M <= 16.
uint32_t fitq_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 8u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 16ul));
    }();
    return v;
}

bool fitq_wmma_rows_exact_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_WMMA_ROWS_EXACT");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

constexpr uint64_t kMaxFitqHeader  = 256ULL << 20;
constexpr uint32_t kTop16Chunks    = k_dflash::kDFlashTopChunks;
constexpr uint32_t kTopK           = k_dflash::kDFlashTopK;
constexpr uint32_t kMaxAttnSplits  = 16;  // scratch sizing for dflash_choose_attn_splits (<= 16)
constexpr uint32_t kAttnRowTiles   = 16;  // scratch sizing: query rows per (split, head) slot (T <= 16)
// The shared DFlash2 block-attention kernels (`dflash_ops.hip`: k_dflash_block_attn_s1 / _batch_s1) tile query heads
// per kv head in chunks of 4 over grid.x (gqa 8 -> 2 chunks); the 4-head WMMA path is gated to gqa <= 4.
// Qwen4's drafter is GQA-8 (16 q / 2 kv heads).
constexpr uint32_t kBlockAttnMaxGqa = 8;

// fixed-address device step block `d_step_`: [0, 128) proposal step block (one 128 B H2D per proposal, unless folded
// into the preceding ingest's H2D, [P15-W3]) | [128, 192) graphed-ingest params (pos0)
constexpr uint64_t kStepIdsOff   = sizeof(k_dflash::DFlashStepParamsDev);  // 64: I32 block ids follow the params
constexpr uint64_t kStepBytes    = 128;
constexpr uint64_t kIngStepBytes = sizeof(k_dflash::DFlashStepParamsDev);  // 64
constexpr uint64_t kStepDevBytes = kStepBytes + kIngStepBytes;             // 192

// pinned staging layout (bytes)
constexpr uint64_t kPinCandI     = 128;   // I32 [block, 16]  (<= 1024 B)
constexpr uint64_t kPinCandV     = 1152;  // F32 [block, 16]  (<= 1024 B)
constexpr uint64_t kPinStep      = 2304;  // ring of step blocks (mirrors d_step_[0, 128))
constexpr uint64_t kPinStepSlots = 8;
// Graphed ingest: ring of 256 B slots after the step ring, each mirroring d_step_[0, 192) = [next proposal's step
// block (written only when a `Qwen4DFlashStepHint` is staged) | ingest DFlashStepParamsDev (pos0) | pad]. The engine
// issues one ingest per active sequence back-to-back on stream 0 with NO sync in between, so the ring needs >=
// num_slots_ entries (one ingest per slot per step) or a pinned write could race an in-flight H2D; `create` keeps the
// graphed ingest off when num_slots_ > kPinIngSlots.
constexpr uint64_t kPinIng          = kPinStep + kPinStepSlots * kStepBytes;
constexpr uint64_t kPinIngSlots     = 64;
constexpr uint64_t kPinIngSlotBytes = 256;
// [P17-W2] +1024 B: deferred-proposal output slots (see kPinOutDef); [P25] +2048 B: the top-16 table landing slots
// (kPinTreeIdsP25 / kPinTreeValsP25 below).
constexpr uint64_t kPinBytes        = 23552;
static_assert(kPinIngSlotBytes >= kStepDevBytes, "an ingest slot mirrors d_step_[0, 192)");
static_assert(kPinIng + kPinIngSlots * kPinIngSlotBytes <= kPinBytes, "ingest step ring fits the pinned staging");
static_assert(kPinStep + kPinStepSlots * kStepBytes == kPinIng, "ingest ring follows the step ring");
static_assert(kStepBytes % 64u == 0u && kPinIng % 64u == 0u, "64 B aligned pinned / device step blocks");
// packed selector output `d_out_pack_`: [uint32 nk | int32 ids[kMaxDraftTokens] | float probs[kMaxDraftTokens]]
constexpr uint64_t kOutIdsOff   = 4;
constexpr uint64_t kOutProbsOff = kOutIdsOff + uint64_t(kMaxDraftTokens) * 4u;
constexpr uint64_t kOutPackBytes = kOutProbsOff + uint64_t(kMaxDraftTokens) * 4u;
// [P16-W8] pinned landing slot of the packed selector output (async D2H + synchronize instead of a pageable-stack
// `download_sync`): the free tail of `pin_` past the ingest-step ring, so no extra PinnedPool bytes, no overlap with
// the candidate staging / step ring / ingest ring, and only written / read by `propose_tokens` itself.
constexpr uint64_t kPinOut = kPinIng + kPinIngSlots * kPinIngSlotBytes;
static_assert(kPinOut % 64u == 0u && kPinOut % alignof(uint32_t) == 0u, "pinned selector-output slot is aligned");
static_assert(kPinOut + kOutPackBytes <= kPinBytes, "selector-output slot fits the pinned staging");
// [P17-W2] Per-proposal output slots of the two-phase (enqueue / collect) greedy proposal: one `[nk | ids]` landing slot
// per in-flight proposal (<= kMaxPendingProposals == kPinStepSlots), right after the single synchronous slot above.
constexpr uint64_t kPinOutSlotBytes = 128;  // >= kOutIdsOff + kMaxDraftTokens * 4 = 68, 64 B aligned
constexpr uint64_t kPinOutDef       = (kPinOut + kOutPackBytes + 63u) & ~uint64_t(63u);
static_assert(kOutIdsOff + uint64_t(kMaxDraftTokens) * 4u <= kPinOutSlotBytes, "deferred output slot holds [nk | ids]");
static_assert(Qwen4DFlashDrafter::kMaxPendingProposals <= kPinStepSlots, "one pinned step-block slot per pending proposal");
static_assert(kPinOutDef + Qwen4DFlashDrafter::kMaxPendingProposals * kPinOutSlotBytes <= kPinBytes,
              "deferred output slots fit the pinned staging");
// confidence cut quantum on the full-proposal path (bounded, exact graph keys): cut_q * 0.05
constexpr float    kCutStep = 0.05f;
constexpr float    kCutQuantsPerUnit = 20.0f;
static_assert(kStepIdsOff == 64u, "DFlashStepParamsDev is one 64 B cacheline");
static_assert(kStepIdsOff + uint64_t(Qwen4DFlashDrafter::kMaxBlock) * 4u <= kStepBytes, "block ids fit the step block");
static_assert(kPinStep >= kPinCandV + 1024u, "step ring after the candidate staging");
static_assert(kPinStep + kPinStepSlots * kStepBytes <= kPinBytes, "step ring fits the pinned staging");
// [P19-W3] the chain2 kernels hard-code the same step-block / packed-output layout
static_assert(k_dflash_p19::kStepIdsOffP19 == kStepIdsOff && k_dflash_p19::kStepBytesP19 == kStepBytes,
              "chain2 kernels share the step-block layout");
static_assert(k_dflash_p19::kOutIdsOffP19 == kOutIdsOff && k_dflash_p19::kOutProbsOffP19 == kOutProbsOff &&
                  kMaxDraftTokens == 16u,
              "chain2 kernels share the packed selector-output layout");
static_assert(k_dflash_p19::kChain2FlagOff >= kStepBytes && k_dflash_p19::kChain2FlagOff + 4u <= k_dflash_p19::kChain2StepBytes,
              "run_r2 flag sits past the Round-2 step block");
// [P29W2] the greedy head kernels write the packed selector output through out_k / ids / probs pointers into d_out_pack_ (rows
// <= kAmMaxRows) and receive the TP == 2 argmax return in p2p_top_recv_ (flag line + parity slots).
static_assert(k_dflash_p29w2::kAmMaxRows == kMaxDraftTokens, "greedy head rows == packed output capacity");
static_assert(k_dflash_p29w2::kAmFlagBytes == k_dflash_p2p::kFlagBytes, "argmax return shares the top-16 receive flag line");
static_assert(k_dflash_p29w2::kTop16 == k_dflash::kDFlashTopK, "fused wait + merge_top16 row width");
// [P30] the FITQ exact argmax head serves every greedy-head row count in ONE HeadScreen chunk (workspace sized for 16 rows)
static_assert(kernels::kFitqPlain8HsMaxRows >= k_dflash_p29w2::kAmMaxRows, "FITQ argmax head covers every greedy-head row count");
static_assert(Qwen4DFlashDrafter::kMaxBlock == 16u, "chain2 prep writes at most 16 block ids");
// the chain2 prep (anchor_pos word 0, anchor_tok word 2) and the fused ingest RoPE (anchor_pos word 0) read these fields raw
static_assert(offsetof(k_dflash::DFlashStepParamsDev, anchor_pos) == 0u &&
                  offsetof(k_dflash::DFlashStepParamsDev, anchor_tok) == 8u,
              "DFlashStepParamsDev field offsets used by the P19 kernels");

// MAGNETO_Q4_DFLASH_ASYNC_PIN (default 1; "0" = legacy pageable-stack `download_sync` of the selector output).
bool dflash_async_pin_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_DFLASH_ASYNC_PIN");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// [P28] MAGNETO_Q4_DF_SPIN_SYNC_P28 (default 1 = 2000 us; "0" = plain synchronize; a decimal >= 2 = that spin budget in us):
// the proposal's small D2H readback ([nk | ids] (+ top-16 table) a few us after a ~1 ms drafter chain) is waited for by polling
// the stream (`HipStream::synchronize_spin`) instead of the blocking wait's wake-up latency. Same Status on every error path.
Status df_sync_small_d2h(HipStream& s) {
    const uint32_t us = qwen4_df_spin_sync_us_p28();
    return us != 0u ? s.synchronize_spin(us) : s.synchronize();
}

// [P16-W11] MAGNETO_Q4_DFLASH_W11 (default 1; "0" = exact previous host path): trims host-only work between verify -> ingest ->
// propose -> next verify (no redundant `hipSetDevice` before a single-device graph replay, no zero-fill of the stack
// landing buffer on the pinned path, bulk draft-id extraction). Device work, graph keys and every byte uploaded are unchanged.
bool dflash_w11_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_DFLASH_W11");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

Status err(ErrorCode c, const std::string& m) { return Status::Err(c, "qwen4 dflash: " + m); }
Status bad(const std::string& m) { return err(ErrorCode::InvalidArgument, m); }
Status fmt_err(const std::string& m) { return err(ErrorCode::FormatError, m); }
// `hipGetLastError()` code returned by a `k_dflash_q8::launch_*` (0 == hipSuccess) -> Status.
Status launch_err(int32_t code, const char* what) {
    if (code == 0) return Status::Ok();
    return err(ErrorCode::BackendError, std::string(what) + ": kernel launch failed (hipError_t " + std::to_string(code) + ")");
}

// [P14-W3] Per-rank EXL3 top-16 head `Qwen4Graph::project_lm_head_top16_exl3_rank(r, hidden_bf16_r, k, out_ids,
// out_vals)` (rank r's vocab shard, hidden already resident on rank r, rank-local ids, raw logits, launches on rank r's
// compute stream only, graph-capturable). It is declared by another wave of this phase; until it exists the concept is
// false, the call below compiles to an Unsupported error and the drafter keeps the host-merge path (`init_p2p`).
// The check MUST stay inside templates with a dependent `G`: a discarded `if constexpr` branch is only skipped there.
template <class G>
concept HasExl3RankTop16 = requires(G& g, uint32_t r, const DeviceView& v) {
    { g.project_lm_head_top16_exl3_rank(r, v, r, v, v) } -> std::convertible_to<Status>;
};

template <class G>
Status call_exl3_rank_top16(G& g, uint32_t r, const DeviceView& hidden, uint32_t k, const DeviceView& ids,
                            const DeviceView& vals) {
    if constexpr (HasExl3RankTop16<G>) {
        return g.project_lm_head_top16_exl3_rank(r, hidden, k, ids, vals);
    } else {
        (void)g;
        (void)r;
        (void)hidden;
        (void)k;
        (void)ids;
        (void)vals;
        return Status::Err(ErrorCode::Unsupported, "qwen4 dflash: Qwen4Graph::project_lm_head_top16_exl3_rank unavailable");
    }
}

inline constexpr bool kHasExl3RankTop16 = HasExl3RankTop16<Qwen4Graph>;

// [P29W2] Per-rank EXL3 exact ARGMAX head `Qwen4Graph::project_lm_head_argmax_exl3_rank(r, hidden_bf16_r, k, out_ids, out_vals)`
// (the target's exact EXL3 argmax HeadScreen pipeline on rank r's vocab shard): hidden [k, H] BF16 already on rank r, writes k
// rank-LOCAL I32 ids in [0, vocab_shard_size) and k raw F32 logits (ties -> lower id), rank r's compute stream only, no host
// sync, graph-capturable. Declared by the graph owner of this wave; until it exists the concept is false and the greedy head
// needs a bound `ArgmaxProjectFn` (`argmax_head_ready`). Same dependent-`G` rule as above.
template <class G>
concept HasExl3RankArgmax = requires(G& g, uint32_t r, const DeviceView& v) {
    { g.project_lm_head_argmax_exl3_rank(r, v, r, v, v) } -> std::convertible_to<Status>;
};

template <class G>
Status call_exl3_rank_argmax(G& g, uint32_t r, const DeviceView& hidden, uint32_t k, const DeviceView& ids,
                             const DeviceView& vals) {
    if constexpr (HasExl3RankArgmax<G>) {
        return g.project_lm_head_argmax_exl3_rank(r, hidden, k, ids, vals);
    } else {
        (void)g;
        (void)r;
        (void)hidden;
        (void)k;
        (void)ids;
        (void)vals;
        return Status::Err(ErrorCode::Unsupported, "qwen4 dflash: Qwen4Graph::project_lm_head_argmax_exl3_rank unavailable");
    }
}

inline constexpr bool kHasExl3RankArgmax = HasExl3RankArgmax<Qwen4Graph>;

// [P17-W1] FITQ twin of the above: `Qwen4Graph::project_lm_head_top16_fitq_rank(r, hidden_bf16_r, k, out_ids, out_vals)`
// = rank r's Plain8 lm_head shard through `launch_fitq_rotate_quant_a8` + `launch_fitq_plain8_hs_top16_wmma` (both are
// already single-stream / single-device launchers, so no new kernel ABI is needed): rank-local ids, raw exact logits,
// rank r's compute stream only, graph-capturable, no host sync. Declared by the graph owner of this phase; until it
// exists the concept is false, the call compiles to an Unsupported error and `init_p2p` keeps the host merge.
template <class G>
concept HasFitqRankTop16 = requires(G& g, uint32_t r, const DeviceView& v) {
    { g.project_lm_head_top16_fitq_rank(r, v, r, v, v) } -> std::convertible_to<Status>;
};

template <class G>
Status call_fitq_rank_top16(G& g, uint32_t r, const DeviceView& hidden, uint32_t k, const DeviceView& ids,
                            const DeviceView& vals) {
    if constexpr (HasFitqRankTop16<G>) {
        return g.project_lm_head_top16_fitq_rank(r, hidden, k, ids, vals);
    } else {
        (void)g;
        (void)r;
        (void)hidden;
        (void)k;
        (void)ids;
        (void)vals;
        return Status::Err(ErrorCode::Unsupported, "qwen4 dflash: Qwen4Graph::project_lm_head_top16_fitq_rank unavailable");
    }
}

inline constexpr bool kHasFitqRankTop16 = HasFitqRankTop16<Qwen4Graph>;

// [P30] FITQ twin of `HasExl3RankArgmax`: `Qwen4Graph::project_lm_head_argmax_fitq_rank(r, hidden_bf16_r, k, out_ids, out_vals)`
// = rank r's Plain8 lm_head shard through `launch_fitq_rotate_quant_a8` + the EXACT `launch_fitq_plain8_hs_pipeline` (hidden
// [k, H] BF16 already on rank r, k rank-LOCAL I32 ids in [0, vocab_shard_size) + k raw exact F32 logits, ties -> lower id, rank
// r's compute stream only, no host sync, graph-capturable). Declared by the graph owner of this phase; until it exists the
// concept is false, `argmax_head_ready` never selects the FITQ argmax head and the call compiles to an Unsupported error. Same
// dependent-`G` rule as above.
template <class G>
concept HasFitqRankArgmax = requires(G& g, uint32_t r, const DeviceView& v) {
    { g.project_lm_head_argmax_fitq_rank(r, v, r, v, v) } -> std::convertible_to<Status>;
};

template <class G>
Status call_fitq_rank_argmax(G& g, uint32_t r, const DeviceView& hidden, uint32_t k, const DeviceView& ids,
                             const DeviceView& vals) {
    if constexpr (HasFitqRankArgmax<G>) {
        return g.project_lm_head_argmax_fitq_rank(r, hidden, k, ids, vals);
    } else {
        (void)g;
        (void)r;
        (void)hidden;
        (void)k;
        (void)ids;
        (void)vals;
        return Status::Err(ErrorCode::Unsupported, "qwen4 dflash: Qwen4Graph::project_lm_head_argmax_fitq_rank unavailable");
    }
}

inline constexpr bool kHasFitqRankArgmax = HasFitqRankArgmax<Qwen4Graph>;

// [P17-W1] MAGNETO_Q4_DFLASH_FITQ_P2P_P17: "0" => a FITQ target keeps the host top-16 merge (project_lm_head_f32 PCIe
// download) under TP == 2; unset / anything else => on-device P2P exchange + paired HipGraph through the per-rank FITQ
// HeadScreen top-16. The drafter's candidates only steer speculation (the target verifies exactly), so the screened
// top-16 can change the acceptance rate but never the T = 0 output.
bool fitq_p2p_p17_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_FITQ_P2P_P17");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

// Head-path env switches (read once per process).
std::atomic<int> g_q4_df_short_vocab_override{-1};
} // namespace

bool qwen4_df_short_vocab_enabled() noexcept {
    const int ov = g_q4_df_short_vocab_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_SHORT_VOCAB");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

void qwen4_set_df_short_vocab_override_for_test(int mode) noexcept {
    g_q4_df_short_vocab_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

namespace {
// [P17-W3] default ON for 1x FITQ targets (MAGNETO_Q4_DFLASH_HS_1X_P17=0 disables); a non-empty MAGNETO_Q4_DFLASH_HS
// still wins. Consumers (`head_and_top16`) additionally require the target's HeadScreen tables + shape support.
bool fitq_dflash_hs_enabled() noexcept {
    static const bool v = qwen4_dflash_fitq_hs_enabled(std::getenv("MAGNETO_Q4_DFLASH_HS"),
                                                       std::getenv("MAGNETO_Q4_DFLASH_HS_1X_P17"));
    return v;
}
// [P17-W3] MAGNETO_Q4_DFLASH_FITQ_FUSE_P17 (default ON, "0" off): FITQ q|k|v row concat + fused SwiGLU+rotate_quant.
bool fitq_dflash_fuse_p17_enabled() noexcept {
    static const bool v = qwen4_env_flag_default_on(std::getenv("MAGNETO_Q4_DFLASH_FITQ_FUSE_P17"));
    return v;
}
bool exl3_dflash_hs_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_DFLASH_HS");
        return e == nullptr || e[0] != '0';
    }();
    return v;
}

// [P17-W1] Which per-rank top-16 head serves the TP == 2 P2P exchange: the EXL3 HeadScreen (unchanged, wins when both
// were somehow built) or the FITQ Plain8 HeadScreen. `None` keeps the host merge.
enum class P2pHead : uint8_t { None = 0, Exl3 = 1, Fitq = 2 };

P2pHead p2p_head_kind(const Qwen4Graph& g) noexcept {
    if (kHasExl3RankTop16 && exl3_dflash_hs_enabled() && g.exl3_head_screen_top16_ready()) return P2pHead::Exl3;
    if (kHasFitqRankTop16 && fitq_p2p_p17_enabled() && g.fitq_head_screen_top16_ready()) return P2pHead::Fitq;
    return P2pHead::None;
}

Status call_p2p_rank_top16(Qwen4Graph& g, P2pHead kind, uint32_t r, const DeviceView& hidden, uint32_t k,
                           const DeviceView& ids, const DeviceView& vals) {
    switch (kind) {
        case P2pHead::Exl3: return call_exl3_rank_top16(g, r, hidden, k, ids, vals);
        case P2pHead::Fitq: return call_fitq_rank_top16(g, r, hidden, k, ids, vals);
        case P2pHead::None: break;
    }
    return Status::Err(ErrorCode::Unsupported, "qwen4 dflash: no per-rank top-16 head for the P2P exchange");
}

// [P30] MAGNETO_Q4_DF_FITQ_ARGMAX_P30 (pruned to opt-in, default 0: non-empty and not starting with '0' enables; a FITQ target never
// takes the greedy argmax head through THIS knob unless an ArgmaxProjectFn is bound). Read once per process (HipGraph invariance: the
// head variant is part of the graph key). [P31W1] MAGNETO_Q4_FITQ_DF_ARGMAX_P31 (default 1, kernels::fitq_df_argmax_p31_enabled) is
// the default-on successor: either knob makes the FITQ exact argmax head selectable (`fitq_df_argmax_any_enabled`).
bool fitq_df_argmax_p30_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_FITQ_ARGMAX_P30");
        return e != nullptr && e[0] != '\0' && e[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return v;
}
bool fitq_df_argmax_any_enabled() noexcept { return fitq_df_argmax_p30_enabled() || kernels::fitq_df_argmax_p31_enabled(); }

// [P30] Which per-rank exact argmax head serves the greedy DFlash2 head (`argmax_head_ready` AND `call_rank_argmax` both use this
// ONE predicate, so "ready" can never route to a head that then fails). EXL3 is checked first with EXACTLY the Phase 29 condition
// (a target carries one backend, so the two are mutually exclusive in practice); FITQ needs the graph API, the P30 knob, the
// target's FITQ HeadScreen tables and a screen-path shape (`fitq_plain8_hs_argmax_supported`). Valid for TP == 1 and TP == 2
// (rank-local ids + raw logits; the P29W2 push / merge kernels add the shard base and pick the larger value, ties -> lower id).
enum class ArgmaxHead : uint8_t { None = 0, Exl3 = 1, Fitq = 2 };

ArgmaxHead argmax_head_kind(const Qwen4Graph& g, uint32_t k, uint32_t H) noexcept {
    if (kHasExl3RankArgmax && exl3_dflash_hs_enabled() && g.exl3_head_screen_top16_ready() &&
        kernels::exl3_hs_top16_supported(k, g.vocab_shard_size(), H)) {
        return ArgmaxHead::Exl3;
    }
    if (kHasFitqRankArgmax && fitq_df_argmax_any_enabled() && g.fitq_head_screen_top16_ready() &&
        kernels::fitq_plain8_hs_argmax_supported(k, g.vocab_shard_size(), H)) {
        return ArgmaxHead::Fitq;
    }
    return ArgmaxHead::None;
}

uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::string resolve_fitq_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_regular_file(p, ec)) return path;
    if (fs::is_directory(p, ec)) {
        std::string found;
        for (const auto& e : fs::directory_iterator(p, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".fitq") {
                if (!found.empty()) return {};  // ambiguous
                found = e.path().string();
            }
        }
        return found;
    }
    return {};
}

bool pread_exact(int fd, void* dst, uint64_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, static_cast<size_t>(n), static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<uint64_t>(r);
    }
    return true;
}

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f) : fd(f) {}
    ~FdGuard() { if (fd >= 0) ::close(fd); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

// int / uint / double JSON number -> double
bool get_num(const dj::object& o, const char* key, double* out) {
    dj::element e;
    if (o[key].get(e) != simdjson::SUCCESS) return false;
    switch (e.type()) {
        case dj::element_type::INT64: { int64_t v = 0; if (e.get(v) != simdjson::SUCCESS) return false; *out = double(v); return true; }
        case dj::element_type::UINT64: { uint64_t v = 0; if (e.get(v) != simdjson::SUCCESS) return false; *out = double(v); return true; }
        case dj::element_type::DOUBLE: { double v = 0; if (e.get(v) != simdjson::SUCCESS) return false; *out = v; return true; }
        default: return false;
    }
}

// Looks up `key` in `primary`, then (if absent) in `fallback` (may be null).
bool get_num2(const dj::object& primary, const dj::object* fallback, const char* key, double* out) {
    return get_num(primary, key, out) || (fallback != nullptr && get_num(*fallback, key, out));
}

Status need_u32(const dj::object& a, const dj::object* b, const char* key, uint32_t* out) {
    double v = 0;
    if (!get_num2(a, b, key, &v) || v < 0 || v != std::floor(v) || v > 4294967295.0) {
        return fmt_err(std::string("missing / invalid integer `") + key + "` in drafter config");
    }
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

Status parse_config_object(const dj::object& cfg, Qwen4DFlashConfig* c) {
    dj::object dfc{};
    const bool have_dfc = (cfg["dflash_config"].get_object().get(dfc) == simdjson::SUCCESS);
    const dj::object* df = have_dfc ? &dfc : nullptr;

    Status st = Status::Ok();
    auto U = [&](const dj::object& a, const dj::object* b, const char* k, uint32_t* o) {
        if (st.ok()) st = need_u32(a, b, k, o);
    };
    U(cfg, nullptr, "hidden_size", &c->hidden_size);
    U(cfg, nullptr, "num_hidden_layers", &c->num_layers);
    U(cfg, nullptr, "num_attention_heads", &c->num_q_heads);
    U(cfg, nullptr, "num_key_value_heads", &c->num_kv_heads);
    U(cfg, nullptr, "head_dim", &c->head_dim);
    U(cfg, nullptr, "intermediate_size", &c->intermediate_size);
    U(cfg, nullptr, "vocab_size", &c->vocab_size);
    U(cfg, nullptr, "sliding_window", &c->sliding_window);
    U(cfg, df, "block_size", &c->block_size);
    U(cfg, df, "mask_token_id", &c->mask_token_id);
    U(cfg, df, "conv_kernel_size", &c->conv_kernel_size);
    U(cfg, df, "conv_group_size", &c->conv_group_size);
    U(cfg, df, "selector_rank", &c->selector_rank);
    U(cfg, df, "selector_top_k", &c->selector_top_k);
    if (!st.ok()) return st;

    // Newer HF configs nest the RoPE settings in `rope_parameters`; the flat keys win when both are present.
    dj::object rope{};
    const bool have_rope = (cfg["rope_parameters"].get_object().get(rope) == simdjson::SUCCESS);
    const dj::object* rp = have_rope ? &rope : nullptr;

    double v = 0;
    if (get_num(cfg, "rms_norm_eps", &v)) c->rms_norm_eps = static_cast<float>(v);
    if (get_num2(cfg, rp, "rope_theta", &v)) c->rope_theta = static_cast<float>(v);
    if (!(c->rope_theta > 1.0f) || !std::isfinite(c->rope_theta)) return fmt_err("rope_theta must be > 1");
    if (!(c->rms_norm_eps > 0.0f) || !std::isfinite(c->rms_norm_eps)) return fmt_err("rms_norm_eps must be > 0");
    if (get_num2(cfg, rp, "partial_rotary_factor", &v) && std::fabs(v - 1.0) > 1e-9) {
        return err(ErrorCode::Unsupported, "partial_rotary_factor != 1.0");
    }
    c->output_multiplier = get_num2(cfg, df, "output_multiplier", &v) ? static_cast<float>(v) : 1.0f;
    c->softcap = 0.0f;  // null / absent => none
    if (get_num2(cfg, df, "final_logit_softcapping", &v)) c->softcap = static_cast<float>(v);
    // Block attention mask: causal unless the config explicitly says otherwise (see Qwen4DFlashConfig::is_causal).
    // A key that is present but not a JSON bool is an error, never a silent fallback.
    c->is_causal     = true;
    c->causal_source = Qwen4DFlashCausalSource::Default;
    for (const char* key : {"is_causal", "causal"}) {
        for (const dj::object* o : {static_cast<const dj::object*>(&cfg), df}) {
            dj::element e;
            if (o == nullptr || (*o)[key].get(e) != simdjson::SUCCESS) continue;
            bool flag = false;
            if (e.get_bool().get(flag) != simdjson::SUCCESS) {
                return fmt_err(std::string("`") + key + "` in the drafter config must be true / false");
            }
            if (c->causal_source == Qwen4DFlashCausalSource::Default) {  // first hit wins (top level before dflash_config)
                c->is_causal     = flag;
                c->causal_source = Qwen4DFlashCausalSource::Config;
            }
        }
    }

    dj::array ids;
    bool have_ids = false;
    if (df != nullptr) have_ids = ((*df)["target_layer_ids"].get_array().get(ids) == simdjson::SUCCESS);
    if (!have_ids) have_ids = (cfg["target_layer_ids"].get_array().get(ids) == simdjson::SUCCESS);
    if (!have_ids) return fmt_err("missing dflash_config.target_layer_ids");
    uint32_t n = 0;
    for (dj::element e : ids) {
        int64_t li = 0;
        if (e.get(li) != simdjson::SUCCESS || li < 0) return fmt_err("invalid target_layer_ids entry");
        if (n >= kQ4DFlashMaxTaps) return fmt_err("too many target_layer_ids");
        c->target_layer_ids[n++] = static_cast<uint32_t>(li);
    }
    c->num_taps = n;

    // geometry the kernels support
    if (n == 0) return fmt_err("empty target_layer_ids");
    if (c->head_dim != 128u) return err(ErrorCode::Unsupported, "head_dim != 128");
    if (c->conv_group_size != 16u) return err(ErrorCode::Unsupported, "conv_group_size != 16");
    if (c->num_kv_heads == 0 || c->num_q_heads % c->num_kv_heads != 0) return fmt_err("q heads % kv heads != 0");
    if (c->hidden_size % c->conv_group_size != 0 || c->hidden_size % 32u != 0) return fmt_err("bad hidden_size");
    if (c->block_size < 2 || c->block_size > Qwen4DFlashDrafter::kMaxBlock) return fmt_err("block_size out of range");
    if (c->conv_kernel_size < 1u || c->conv_kernel_size > 2u) {
        return err(ErrorCode::Unsupported, "conv_kernel_size must be 1 or 2");
    }
    if (c->selector_rank == 0u || c->selector_rank > 256u || (c->selector_rank % 4u) != 0u) {
        return err(ErrorCode::Unsupported, "selector_rank must be a multiple of 4 in 1..256");
    }
    if (c->selector_top_k != kTopK) return err(ErrorCode::Unsupported, "selector_top_k != 16");
    if (c->sliding_window == 0u || c->sliding_window + 64u > Qwen4DFlashDrafter::kKvRingCap) {
        return err(ErrorCode::Unsupported, "sliding_window must be in 1..2048");
    }
    return Status::Ok();
}

// ---- BF16 safetensors source (layout documented at the top of qwen4_dflash.hpp) ----
constexpr uint64_t kMaxConfigJsonBytes = 16ULL << 20;
constexpr uint64_t kStStagingMax       = 64ULL << 20;   // 64 MiB pinned staging (AGENTS.md hot-path rule 5)
constexpr uint64_t kStStagingMin       = 256ULL << 10;

// Destination of one safetensors tensor inside the drafter.
enum class StSlot : uint8_t {
    Fc, HiddenNorm, FinalNorm, SelProj, PredCb, SuccCb,                                  // top level
    Ln1, Ln2, QNorm, KNorm, Q, K, V, O, Gate, Up, Down, AKp, ABase, MKp, MBase,          // per layer
};
// Every shape is checked EXACTLY ([12-6]): the kernels index these tensors with a fixed element order, so a tensor
// with the right element count but another shape (a transposed codebook, a conv kernel stored [H, Kc, 2]) would load
// "successfully" and silently draft garbage. Nothing is accepted by element count alone.
enum class StShape : uint8_t {
    Vector,         // exactly [rows] (norm weights)
    Matrix,         // exactly [rows, cols] (a linear: cols must be a multiple of 8 for the BF16 kernels)
    MatrixMinRows,  // [>= rows, cols]; only the first `rows` rows are loaded (codebooks of a padded vocab)
    ConvBase,       // exactly [2, rows, cols] = [side, tap, H] (`dflash_dyn_conv`: base[side * Kc * H + tap * H + c])
};
struct StSpec {
    StSlot      slot;
    StShape     shape;
    uint32_t    layer;
    std::string name;
    uint64_t    rows;
    uint64_t    cols;
    uint64_t bytes() const noexcept {  // BF16
        switch (shape) {
            case StShape::Vector: return rows * 2u;
            case StShape::ConvBase: return 2u * rows * cols * 2u;
            default: return rows * cols * 2u;
        }
    }
};

// THE list of tensors a safetensors drafter consists of, in load order. Shared by the header validation
// (`validate_qwen4_dflash_safetensors`, CPU-testable) and the loader, so the two can never disagree.
// Invariant the loader relies on: within a layer Q comes before K and V (Q allocates the stacked q|k|v buffer).
std::vector<StSpec> st_specs(const Qwen4DFlashConfig& c) {
    const uint64_t H = c.hidden_size, I = c.intermediate_size, hd = c.head_dim;
    const uint64_t qd = uint64_t(c.num_q_heads) * hd, kvd = uint64_t(c.num_kv_heads) * hd;
    const uint64_t kp   = 2u * uint64_t(c.conv_kernel_size) * (c.conv_group_size != 0u ? H / c.conv_group_size : 0u);
    const uint64_t Kc   = c.conv_kernel_size;
    std::vector<StSpec> v;
    v.reserve(6u + size_t(c.num_layers) * 15u);
    const auto E = [&](StSlot s, uint32_t l, std::string n, uint64_t elems) {
        v.push_back(StSpec{s, StShape::Vector, l, std::move(n), elems, 1u});
    };
    const auto M = [&](StSlot s, uint32_t l, std::string n, uint64_t rows, uint64_t cols, StShape sh = StShape::Matrix) {
        v.push_back(StSpec{s, sh, l, std::move(n), rows, cols});
    };
    const auto C = [&](StSlot s, uint32_t l, std::string n) {  // conv base kernel [2 (side), Kc (tap), H]
        v.push_back(StSpec{s, StShape::ConvBase, l, std::move(n), Kc, H});
    };
    M(StSlot::Fc, 0u, "fc.weight", H, uint64_t(c.num_taps) * H);
    E(StSlot::HiddenNorm, 0u, "hidden_norm.weight", H);
    E(StSlot::FinalNorm, 0u, "norm.weight", H);
    M(StSlot::SelProj, 0u, "candidate_selector.hidden_projection.weight", c.selector_rank, H);
    M(StSlot::PredCb, 0u, "candidate_selector.predecessor_codebook", c.vocab_size, c.selector_rank, StShape::MatrixMinRows);
    M(StSlot::SuccCb, 0u, "candidate_selector.successor_codebook", c.vocab_size, c.selector_rank, StShape::MatrixMinRows);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        E(StSlot::Ln1, l, p + "input_layernorm.weight", H);
        E(StSlot::Ln2, l, p + "post_attention_layernorm.weight", H);
        E(StSlot::QNorm, l, p + "self_attn.q_norm.weight", hd);
        E(StSlot::KNorm, l, p + "self_attn.k_norm.weight", hd);
        M(StSlot::Q, l, p + "self_attn.q_proj.weight", qd, H);
        M(StSlot::K, l, p + "self_attn.k_proj.weight", kvd, H);
        M(StSlot::V, l, p + "self_attn.v_proj.weight", kvd, H);
        M(StSlot::O, l, p + "self_attn.o_proj.weight", H, qd);
        M(StSlot::Gate, l, p + "mlp.gate_proj.weight", I, H);
        M(StSlot::Up, l, p + "mlp.up_proj.weight", I, H);
        M(StSlot::Down, l, p + "mlp.down_proj.weight", H, I);
        M(StSlot::AKp, l, p + "attention_conv.kernel_projection.weight", kp, H);
        C(StSlot::ABase, l, p + "attention_conv.base_kernel");
        M(StSlot::MKp, l, p + "mlp_conv.kernel_projection.weight", kp, H);
        C(StSlot::MBase, l, p + "mlp_conv.base_kernel");
    }
    return v;
}

std::string shape_str(const std::vector<uint64_t>& s) {
    std::string o = "[";
    for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
    return o + "]";
}

// Presence / dtype / shape check of one tensor against its spec (the ONLY acceptance test, used by both the
// validator and the loader). The index already guarantees `nbytes == numel * 2` and in-bounds offsets.
Status st_check(const SafetensorsIndex& idx, const StSpec& sp, const SafetensorsTensorInfo** out) {
    const SafetensorsTensorInfo* ti = idx.find(sp.name);
    if (ti == nullptr) return fmt_err("safetensors drafter: missing tensor '" + sp.name + "'");
    if (ti->dtype != SafetensorsDType::BF16) {
        return fmt_err("safetensors drafter: tensor '" + sp.name + "' is " +
                       std::string(safetensors_dtype_name(ti->dtype)) + ", expected BF16");
    }
    bool        ok = false;
    std::string want;
    switch (sp.shape) {
        case StShape::Vector:
            ok   = (ti->shape.size() == 1u && ti->shape[0] == sp.rows);
            want = "[" + std::to_string(sp.rows) + "]";
            break;
        case StShape::Matrix:
            ok   = (ti->shape.size() == 2u && ti->shape[0] == sp.rows && ti->shape[1] == sp.cols);
            want = "[" + std::to_string(sp.rows) + ", " + std::to_string(sp.cols) + "]";
            break;
        case StShape::MatrixMinRows:
            ok   = (ti->shape.size() == 2u && ti->shape[0] >= sp.rows && ti->shape[1] == sp.cols);
            want = "[>= " + std::to_string(sp.rows) + ", " + std::to_string(sp.cols) + "]";
            break;
        case StShape::ConvBase:
            ok   = (ti->shape.size() == 3u && ti->shape[0] == 2u && ti->shape[1] == sp.rows && ti->shape[2] == sp.cols);
            want = "[2, " + std::to_string(sp.rows) + ", " + std::to_string(sp.cols) + "] ([side, tap, hidden])";
            break;
    }
    if (!ok || sp.rows == 0u || sp.cols == 0u || ti->nbytes() < sp.bytes()) {
        return fmt_err("safetensors drafter: shape mismatch for '" + sp.name + "': got " + shape_str(ti->shape) +
                       ", expected " + want);
    }
    if (sp.shape == StShape::Matrix && (sp.cols & 7u) != 0u) {
        return err(ErrorCode::Unsupported, "safetensors drafter: linear '" + sp.name + "' needs cols % 8 == 0");
    }
    *out = ti;
    return Status::Ok();
}

// `model.safetensors` (one file) or a sharded directory (index.json / every `*.safetensors`). Header reads only.
Status open_st_index(const Qwen4DFlashSource& src, SafetensorsIndex* idx) {
    if (src.kind != Qwen4DFlashSourceKind::Safetensors || src.weights_path.empty()) {
        return bad("not a safetensors drafter source");
    }
    std::error_code ec;
    return std::filesystem::is_directory(src.weights_path, ec)
               ? SafetensorsIndex::load_directory_index(src.weights_path, idx)
               : SafetensorsIndex::load_file_header(src.weights_path, idx);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// [P21-W4] TP=2 DFlash2 host-bubble trims (MAGNETO_Q4_TP2_LAUNCH_SYNC_P21, default 1; the knob lives in qwen4_graph.cpp).
//
// ROOT-CAUSE AUDIT of the TP=2-only GPU-idle gap between a proposal's tail (`k_dflash_cand_select` -> the packed-output D2H
// `__amd_rocclr_copyBuffer`) and the next GPU work (absent at 1x), traced against the call sites:
//   (a) `forward_tokens` (verify) on spin-bounded runs (MAGNETO_Q4_P2P_SPIN_LIMIT != 0, which the TP=2 T=0 / trace runs set):
//       SIX serial pageable `p2p_allreduce_read_error` download_syncs after every forward (MAGNETO_Q4_DEV_VERIFY_P19 was pruned
//       to opt-in, which silently disabled their staging). Fixed in qwen4_graph.cpp (staged behind the body under the P21 knob).
//   (b) `propose_tokens` / `propose_collect` on the same runs: `p2p_check_errors` = hipSetDevice + a pageable 8 B
//       `download_sync` on EACH rank (+ a third hipSetDevice) after the proposal's own synchronize, with both GPUs idle. Fixed
//       here: both ctrl error words are D2H-staged into pinned memory behind the proposal (`p21_stage_ctrl_err`), the existing
//       synchronize completes rank 0's, and rank 1's (whose half retired before rank 0's merge could finish) costs one stream
//       synchronize instead of a blocking pageable copy. Same words, same verdict, same `p2p_fail` path.
//   (c) TP=2 WITHOUT the on-device P2P head (MAGNETO_Q4_DFLASH_P2P=0 / no per-rank HeadScreen): `head_and_top16` ->
//       `project_lm_head_top16_*` does `stream(0).synchronize()` before the rank-1 P2P copy, then one synchronize per rank, a host
//       merge sort and an H2D: 3 host round-trips per proposal. Not the default path (the P2P head + paired graph is); left as is.
//   (d) The every-~8-steps 230 us gap matches the engine's gated-off DFlash2 re-probe period (`kQ4DfGateOffProbeEvery` = 8 in
//       qwen4_dflash.hpp): on TP=2 the profit gate is mostly off and probes the deepest depth every 8 steps (each probe = one
//       synchronous propose + a verify of a different graph key). That is engine policy (qwen4_engine.cpp / the header), not a
//       drafter sync; KV page-table uploads (`Qwen4StatePool::ensure_capacity`: one blocking `upload_sync` PER RANK, TP=2 =>
//       two) only fire every page_tokens (256) committed tokens, i.e. ~every 50 steps at ~5 tokens / step.
//   The paired replay itself (`run_block`) stays rank 0 first, rank 1 second ON PURPOSE (see the comment there).
// ---------------------------------------------------------------------------------------------------------------------------------
std::atomic<uint64_t> g_df_p21_err_staged{0};
// pinned landing slot of the two staged ctrl error words (u64 rank 0 | u64 rank 1): the free tail of `pin_` past the deferred
// output slots (only ever written / read by the proposing thread, strictly after the stream syncs that complete the D2H).
constexpr uint64_t kPinErrP21 =
    (kPinOutDef + Qwen4DFlashDrafter::kMaxPendingProposals * kPinOutSlotBytes + 63u) & ~uint64_t(63u);
static_assert(kPinErrP21 + 16u <= kPinBytes, "staged P2P error words fit the pinned staging");
// [P23-W3] pinned landing slot of the Round-1 confidence probe's nk word (d_out_r2_[0, 4)), downloaded behind Round 1's [nk | ids]
// in the SAME synchronize; only written / read by `propose_tokens` (after that synchronize).
constexpr uint64_t kPinProbeP23 = kPinErrP21 + 64u;
static_assert(kPinProbeP23 % 64u == 0u && kPinProbeP23 + 4u <= kPinBytes, "P23 probe word fits the pinned staging");
// [P25] pinned landing slots of a greedy proposal's merged top-16 table (I32 ids [kMaxBlock, 16] | F32 logits [kMaxBlock, 16]),
// downloaded behind the proposal's [nk | ids] in the SAME synchronize; only written / read by `propose_tokens` (after it).
constexpr uint64_t kPinTreeTabBytesP25 = uint64_t(Qwen4DFlashDrafter::kMaxBlock) * kTopK * 4u;  // 1 KiB
constexpr uint64_t kPinTreeIdsP25      = kPinProbeP23 + 64u;
constexpr uint64_t kPinTreeValsP25     = kPinTreeIdsP25 + kPinTreeTabBytesP25;
static_assert(kPinTreeIdsP25 % 64u == 0u && kPinTreeValsP25 % 64u == 0u, "P25 table slots are 64 B aligned");
static_assert(kPinTreeValsP25 + kPinTreeTabBytesP25 <= kPinBytes, "P25 top-16 table slots fit the pinned staging");
static_assert(kQ4DfTreeTopK == kTopK && Qwen4DFlashDrafter::kMaxBlock <= kMaxDraftTokens,
              "P25 table rows / width match Qwen4DFlashDraft::cand_*");

// Enqueues the D2H of both ranks' ctrl[2] error words behind everything queued so far on each rank's compute stream. Leaves
// device 0 current.
Status p21_stage_ctrl_err(Qwen4Graph& g, const DeviceBuffer& ctrl0, const DeviceBuffer& ctrl1, const PinnedBuffer& pin) {
    Status st = g.device(1).set_current();
    if (st.ok()) st = g.stream(1).download_async(ctrl1.view(16u, 8u), pin.view(kPinErrP21 + 8u, 8u), 8u);
    const Status d0 = g.device(0).set_current();
    if (st.ok()) st = d0;
    if (st.ok()) st = g.stream(0).download_async(ctrl0.view(16u, 8u), pin.view(kPinErrP21, 8u), 8u);
    return st;
}

// After stream 0 has been synchronized: completes rank 1's staged word (stream-1 synchronize) and reads both. Leaves device 0
// current.
Status p21_read_ctrl_err(Qwen4Graph& g, const PinnedBuffer& pin, uint64_t* ew0, uint64_t* ew1) {
    Status st = g.device(1).set_current();
    if (st.ok()) st = g.stream(1).synchronize();
    const Status d0 = g.device(0).set_current();
    if (st.ok()) st = d0;
    if (!st.ok()) return st;
    const uint8_t* const p = static_cast<const uint8_t*>(pin.host_ptr()) + kPinErrP21;
    std::memcpy(ew0, p, 8u);
    std::memcpy(ew1, p + 8u, 8u);
    g_df_p21_err_staged.fetch_add(1u, std::memory_order_relaxed);
    return Status::Ok();
}

// [P20-W4] MAGNETO_Q4_DFLASH_DRAFT_OPT_P20 (default 1; "0" = the exact pre-P20 host path) test override: -1 = env / default.
std::atomic<int> g_df_draft_opt_p20_override{-1};

bool dflash_draft_opt_p20_enabled() noexcept {
    const int ov = g_df_draft_opt_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_DFLASH_DRAFT_OPT_P20");
        return v != nullptr && v[0] == '1' && v[1] == '\0';  // [P20 pruned] opt-in only ("1" enables)
    }();
    return enabled;
}

} // namespace

// ---- [P20-W4] MAGNETO_Q4_DFLASH_DRAFT_OPT_P20 (external linkage, declared by the tests) --------------------------------------------
// `propose_collect` (two-phase greedy proposal) host synchronization plan: the number of rank streams it drains before reading the
// pinned [nk | ids] slots. Pre-P20 TP == 2 drained BOTH ranks (2 x hipSetDevice + rank 1's synchronize per collect). Rank 1 is never
// read by the host there: its half of a paired proposal ends with the top-16 push + flag post that rank 0's merge waits on, so rank 0's
// completed download already implies every byte the host consumes; rank 1's stream is still drained where it matters (destroying a
// paired block graph: `run_block` eviction syncs stream 1 first; `p2p_check_errors` reads rank 1's ctrl with a stream-ordered
// download_sync) and every later rank-1 op is stream-ordered after its tail. The one-shot `propose_tokens` already never syncs rank 1.
// So with the knob on the plan is 1 for every TP (device 0 is still made current again on TP == 2): host-only, no device op, no graph
// key and no uploaded byte changes => draft ids are 0-bit-diff. Knob off: tp (the exact legacy plan).
uint32_t qwen4_dflash_collect_sync_streams_p20(uint32_t tp) {
    if (tp != 2u) return 1u;
    return dflash_draft_opt_p20_enabled() ? 1u : 2u;
}
void qwen4_dflash_set_draft_opt_p20_override_for_test(int v) {
    g_df_draft_opt_p20_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}
bool qwen4_dflash_draft_opt_p20_enabled_for_test() { return dflash_draft_opt_p20_enabled(); }

// [P21-W4] (declared in kernels/qwen4_dflash_q8.hpp)
uint64_t qwen4_dflash_p21_err_staged_for_test() noexcept { return g_df_p21_err_staged.load(std::memory_order_relaxed); }

// ============================================================================
// Source auto-detection / safetensors config + header validation (no VRAM)
// ============================================================================

Status resolve_qwen4_dflash_source(const std::string& path, Qwen4DFlashSource* out) {
    if (out == nullptr) return bad("null source out");
    *out = Qwen4DFlashSource{};
    if (path.empty()) return err(ErrorCode::IoError, "empty drafter path");
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    const auto fsize = [](const fs::path& f) -> uint64_t {
        std::error_code e;
        const auto n = fs::file_size(f, e);
        return e ? 0u : static_cast<uint64_t>(n);
    };
    const auto need_config = [](const fs::path& dir, Qwen4DFlashSource* s) -> Status {
        const fs::path cj = dir / "config.json";
        std::error_code e;
        if (!fs::is_regular_file(cj, e)) {
            return err(ErrorCode::IoError, "safetensors drafter needs a config.json next to the weights: " + cj.string());
        }
        s->config_path = cj.string();
        return Status::Ok();
    };

    Qwen4DFlashSource s;
    if (fs::is_regular_file(p, ec)) {
        s.weights_path  = path;
        s.weights_bytes = fsize(p);
        if (p.extension() == ".safetensors") {
            s.kind = Qwen4DFlashSourceKind::Safetensors;
            if (Status st = need_config(p.parent_path(), &s); !st.ok()) return st;
        } else {
            s.kind = Qwen4DFlashSourceKind::Fitq;  // FitqFile::open validates the container
        }
        *out = std::move(s);
        return Status::Ok();
    }
    if (!fs::is_directory(p, ec)) return err(ErrorCode::IoError, "no drafter file or directory at: " + path);

    std::vector<fs::path> fitq, st_files;
    for (const auto& e : fs::directory_iterator(p, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() == ".fitq") fitq.push_back(e.path());
        else if (e.path().extension() == ".safetensors") st_files.push_back(e.path());
    }
    if (fitq.size() > 1u) return err(ErrorCode::IoError, "no unique .fitq file at: " + path);
    if (fitq.size() == 1u) {  // FITQ wins, also next to safetensors files
        s.kind          = Qwen4DFlashSourceKind::Fitq;
        s.weights_path  = fitq.front().string();
        s.weights_bytes = fsize(fitq.front());
        *out = std::move(s);
        return Status::Ok();
    }
    if (st_files.empty()) return err(ErrorCode::IoError, "no .fitq and no *.safetensors drafter at: " + path);
    s.kind = Qwen4DFlashSourceKind::Safetensors;
    if (Status st = need_config(p, &s); !st.ok()) return st;
    const fs::path single = p / "model.safetensors";
    if (fs::is_regular_file(single, ec)) {
        s.weights_path  = single.string();
        s.weights_bytes = fsize(single);
    } else if (st_files.size() == 1u) {
        s.weights_path  = st_files.front().string();
        s.weights_bytes = fsize(st_files.front());
    } else {  // sharded checkpoint: index the directory as a whole
        s.weights_path = path;
        for (const fs::path& f : st_files) s.weights_bytes += fsize(f);
    }
    *out = std::move(s);
    return Status::Ok();
}

Status parse_safetensors_dflash_config(const std::string& config_json_path, Qwen4DFlashConfig* out) {
    if (out == nullptr) return bad("null config out");
    FdGuard fd(::open(config_json_path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + config_json_path);
    std::error_code ec;
    const auto sz = std::filesystem::file_size(config_json_path, ec);
    if (ec || sz == 0u || sz > kMaxConfigJsonBytes) return fmt_err("bad drafter config.json size: " + config_json_path);
    std::string text(static_cast<size_t>(sz), '\0');
    if (!pread_exact(fd.fd, text.data(), static_cast<uint64_t>(sz), 0ULL)) {
        return err(ErrorCode::IoError, "short read of " + config_json_path);
    }
    return parse_qwen4_dflash_config_json(text, out);
}

Status parse_qwen4_dflash_config_json(std::string_view json, Qwen4DFlashConfig* out) {
    if (out == nullptr) return bad("null config out");
    try {
        dj::parser parser;
        simdjson::padded_string padded(json.data(), json.size());
        dj::element root;
        if (parser.parse(padded).get(root) != simdjson::SUCCESS) return fmt_err("unparsable drafter config.json");
        // The HF `config.json` IS the object the FITQ header carries as `meta.drafter.source.config`.
        dj::object cfg_obj;
        if (root.get_object().get(cfg_obj) != simdjson::SUCCESS) return fmt_err("drafter config.json root is not an object");
        Qwen4DFlashConfig c{};
        Status st = parse_config_object(cfg_obj, &c);
        if (!st.ok()) return st;
        *out = c;
        return Status::Ok();
    } catch (const std::exception& e) {
        return fmt_err(std::string("config.json parse failed: ") + e.what());
    }
}

void qwen4_dflash_apply_causal_env(const char* env, Qwen4DFlashConfig* cfg) noexcept {
    if (cfg == nullptr || env == nullptr || env[0] == '\0' || env[1] != '\0') return;
    if (env[0] != '0' && env[0] != '1') return;
    cfg->is_causal     = (env[0] == '1');
    cfg->causal_source = Qwen4DFlashCausalSource::Env;
}

std::string qwen4_dflash_config_summary(const Qwen4DFlashConfig& c, std::string_view weights_tier) {
    const char* src = c.causal_source == Qwen4DFlashCausalSource::Env      ? "env"
                      : c.causal_source == Qwen4DFlashCausalSource::Config ? "config"
                                                                           : "default";
    std::string taps;
    for (uint32_t i = 0; i < c.num_taps && i < kQ4DFlashMaxTaps; ++i) {
        taps += (i ? "," : "") + std::to_string(c.target_layer_ids[i]);
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "weights=%.*s layers=%u hidden=%u inter=%u heads=%u/%u head_dim=%u vocab=%u block=%u mask=%u "
                  "window=%u causal=%d(%s) rope_theta=%.9g eps=%.9g conv=%u/%u selector=%u/%u softcap=%.9g "
                  "out_mul=%.9g taps=[%s]",
                  int(weights_tier.size()), weights_tier.data(), c.num_layers, c.hidden_size, c.intermediate_size,
                  c.num_q_heads, c.num_kv_heads, c.head_dim, c.vocab_size, c.block_size, c.mask_token_id,
                  c.sliding_window, c.is_causal ? 1 : 0, src, double(c.rope_theta), double(c.rms_norm_eps),
                  c.conv_kernel_size, c.conv_group_size, c.selector_rank, c.selector_top_k, double(c.softcap),
                  double(c.output_multiplier), taps.c_str());
    return std::string(buf);
}

Status parse_qwen4_dflash_config(const std::string& path, Qwen4DFlashConfig* out, Qwen4DFlashSource* src) {
    if (out == nullptr) return bad("null config out");
    Qwen4DFlashSource s;
    Status st = resolve_qwen4_dflash_source(path, &s);
    if (!st.ok()) return st;
    st = (s.kind == Qwen4DFlashSourceKind::Safetensors) ? parse_safetensors_dflash_config(s.config_path, out)
                                                        : parse_fitq_dflash_config(s.weights_path, out);
    if (st.ok() && src != nullptr) *src = std::move(s);
    return st;
}

Status validate_qwen4_dflash_safetensors(const Qwen4DFlashSource& src, const Qwen4DFlashConfig& cfg,
                                         uint64_t* payload_bytes) {
    SafetensorsIndex idx;
    Status st = open_st_index(src, &idx);
    if (!st.ok()) return st;
    uint64_t total = 0;
    for (const StSpec& sp : st_specs(cfg)) {
        const SafetensorsTensorInfo* ti = nullptr;
        if (!(st = st_check(idx, sp, &ti)).ok()) return st;
        total += sp.bytes();
    }
    if (payload_bytes != nullptr) *payload_bytes = total;
    return Status::Ok();
}

// ============================================================================
// Static header parser
// ============================================================================

Status parse_fitq_dflash_config(const std::string& path, Qwen4DFlashConfig* out) {
    if (out == nullptr) return bad("null config out");
    const std::string fp = resolve_fitq_path(path);
    if (fp.empty()) return err(ErrorCode::IoError, "no unique .fitq file at: " + path);
    try {
        FitqOpenOptions fo{};
        fo.verify_payload_sha256 = false;
        fo.verify_source_files   = false;
        fo.allow_partial         = false;
        fo.enforce_engine_blocks = true;
        FitqFile ff = FitqFile::open(fp, fo);
        if (ff.header_bytes() == 0 || ff.header_bytes() > kMaxFitqHeader) return fmt_err("bad .fitq header size");

        FdGuard fd(::open(fp.c_str(), O_RDONLY | O_CLOEXEC));
        if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + fp);
        std::string hdr(static_cast<size_t>(ff.header_bytes()), '\0');
        if (!pread_exact(fd.fd, hdr.data(), ff.header_bytes(), 16ULL)) return err(ErrorCode::IoError, "short read of .fitq header");

        dj::parser parser;
        simdjson::padded_string padded(hdr.data(), hdr.size());
        dj::element root;
        if (parser.parse(padded).get(root) != simdjson::SUCCESS) return fmt_err("unparsable .fitq header JSON");

        std::string_view mt;
        if (root["meta"]["drafter"]["target"]["model_type"].get(mt) != simdjson::SUCCESS) {
            return fmt_err("missing meta.drafter.target.model_type (not a DFlash2 drafter .fitq?)");
        }
        if (mt != "qwen4_moe") return fmt_err("drafter target model_type is '" + std::string(mt) + "', expected 'qwen4_moe'");

        dj::object cfg_obj;
        if (root["meta"]["drafter"]["source"]["config"].get_object().get(cfg_obj) != simdjson::SUCCESS) {
            return fmt_err("missing meta.drafter.source.config");
        }
        Qwen4DFlashConfig c{};
        Status st = parse_config_object(cfg_obj, &c);
        if (!st.ok()) return st;
        *out = c;
        return Status::Ok();
    } catch (const std::exception& e) {
        return fmt_err(std::string("parse failed: ") + e.what());
    }
}

// [P17-W2] Header-only twin of `Qwen4DFlashDrafter::load_weights`' tensor expectations (same names, same storage-class
// rule via `qwen4_dflash_classify_fitq_linear`, same shape / alignment checks). No device, no payload read.
Status validate_qwen4_dflash_fitq_layout(const std::string& path, const Qwen4DFlashConfig& cfg) {
    try {
        FitqOpenOptions fo{};
        fo.verify_payload_sha256 = false;
        fo.verify_source_files   = false;
        fo.allow_partial         = false;
        fo.enforce_engine_blocks = true;
        const FitqFile ff = FitqFile::open(path, fo);
        const uint32_t H = cfg.hidden_size, I = cfg.intermediate_size, hd = cfg.head_dim;
        const uint32_t qd = cfg.num_q_heads * hd, kvd = cfg.num_kv_heads * hd;
        const uint32_t kp = 2u * cfg.conv_kernel_size * (H / cfg.conv_group_size);

        const auto vec = [&](const std::string& name, uint64_t elems) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            if (rec.kind != FitqStorageKind::Exact || rec.exact_dtype != FitqExactDType::BF16) {
                return fmt_err("expected exact BF16 tensor: " + name);
            }
            uint64_t n = 1;
            for (const uint64_t d : rec.shape) n *= d;
            if (n != elems) return fmt_err("BF16 element-count mismatch: " + name);
            return Status::Ok();
        };
        const auto lin = [&](const std::string& name, uint32_t rows, uint32_t cols, bool allow_bf16) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            const Qwen4DFlashLinStorage cls = qwen4_dflash_classify_fitq_linear(rec.kind, rec.exact_dtype, allow_bf16);
            if (cls == Qwen4DFlashLinStorage::Reject) return fmt_err("expected packed / plain8 linear: " + name);
            if (cls == Qwen4DFlashLinStorage::ExactBf16) {
                if (!rec.shape.empty() && (rec.shape.size() != 2u || rec.shape[0] != rows || rec.shape[1] != cols)) {
                    return fmt_err("shape mismatch for exact BF16 linear: " + name);
                }
                if (cols % 8u != 0u) return fmt_err("exact BF16 linear cols not a multiple of 8: " + name);
                return Status::Ok();
            }
            if (rec.shape.size() != 2u || rec.shape[0] != rows || rec.shape[1] != cols) {
                return fmt_err("shape mismatch for linear: " + name);
            }
            if (cols % 16u != 0 || (rec.kind == FitqStorageKind::Packed && rows % 16u != 0)) {
                return fmt_err("linear dims not multiples of 16: " + name);
            }
            return Status::Ok();
        };

        Status st = lin("fc.weight", H, cfg.num_taps * H, true);
        if (!st.ok()) return st;
        if (!(st = vec("hidden_norm.weight", H)).ok()) return st;
        if (!(st = vec("norm.weight", H)).ok()) return st;
        if (!(st = lin("candidate_selector.hidden_projection.weight", cfg.selector_rank, H, true)).ok()) return st;
        const uint64_t cb = uint64_t(cfg.vocab_size) * cfg.selector_rank;
        if (!(st = vec("candidate_selector.predecessor_codebook", cb)).ok()) return st;
        if (!(st = vec("candidate_selector.successor_codebook", cb)).ok()) return st;
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            if (!(st = vec(p + "input_layernorm.weight", H)).ok()) return st;
            if (!(st = vec(p + "post_attention_layernorm.weight", H)).ok()) return st;
            if (!(st = vec(p + "self_attn.q_norm.weight", hd)).ok()) return st;
            if (!(st = vec(p + "self_attn.k_norm.weight", hd)).ok()) return st;
            if (!(st = lin(p + "self_attn.q_proj.weight", qd, H, false)).ok()) return st;
            if (!(st = lin(p + "self_attn.k_proj.weight", kvd, H, false)).ok()) return st;
            if (!(st = lin(p + "self_attn.v_proj.weight", kvd, H, false)).ok()) return st;
            if (!(st = lin(p + "self_attn.o_proj.weight", H, qd, true)).ok()) return st;
            if (!(st = lin(p + "mlp.gate_proj.weight", I, H, false)).ok()) return st;
            if (!(st = lin(p + "mlp.up_proj.weight", I, H, false)).ok()) return st;
            if (!(st = lin(p + "mlp.down_proj.weight", H, I, true)).ok()) return st;
            if (!(st = lin(p + "attention_conv.kernel_projection.weight", kp, H, true)).ok()) return st;
            if (!(st = vec(p + "attention_conv.base_kernel", uint64_t(2) * cfg.conv_kernel_size * H)).ok()) return st;
            if (!(st = lin(p + "mlp_conv.kernel_projection.weight", kp, H, true)).ok()) return st;
            if (!(st = vec(p + "mlp_conv.base_kernel", uint64_t(2) * cfg.conv_kernel_size * H)).ok()) return st;
        }
        return Status::Ok();
    } catch (const std::exception& e) {
        return fmt_err(std::string("FITQ layout check failed: ") + e.what());
    }
}

// ============================================================================
// create / destroy / weights / buffers
// ============================================================================

namespace {
// Host F32 -> BF16, round-to-nearest-even (NaN stays a quiet NaN) for the FITQ requantization decode.
uint16_t host_f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
} // namespace

// ============================================================================
// [P29W5] TP == 2 sharded body state (see MAGNETO_Q4_DF_TP2_BODY_P29W5 in qwen4_dflash.hpp)
// ============================================================================
namespace {
constexpr uint32_t kTp2PinSlotsP29W5 = 16u;  // rank-1 step-params pinned ring (>= kMaxPendingProposals x 2 rounds)
constexpr uint64_t kTp2StepBytesP29W5 = sizeof(k_dflash::DFlashStepParamsDev);
static_assert(kTp2StepBytesP29W5 == 64u, "rank-1 step params are one DFlashStepParamsDev");
} // namespace

struct Qwen4DFlashDrafter::Tp2P29W5 {
    // One quantized matrix as the sharded body reads it (Q4_0 / Q8_0 g32, the Q8Lin layout).
    struct Mat {
        const void* w    = nullptr;
        const void* s    = nullptr;
        uint32_t    rows = 0, cols = 0, bits = 8;
    };
    struct Lay {
        Mat         qkv, o, gu, down, akp, mkp;
        const void* ln1    = nullptr;
        const void* ln2    = nullptr;
        const void* q_norm = nullptr;
        const void* k_norm = nullptr;
        const void* a_base = nullptr;
        const void* m_base = nullptr;
    };
    struct Rank {
        std::vector<Lay>          layers;
        const void*               final_norm = nullptr;
        std::vector<DeviceBuffer> own;  // every buffer this rank allocated for the sharded body (weights, rings, workspaces)
        void*       kv     = nullptr;   // half rings [num_slots][L][2 (k|v)][kKvRingCap][kvd / 2]
        void*       x0     = nullptr;   // workspaces (rank 0: the drafter's own rank-0 buffers)
        void*       x1     = nullptr;
        void*       n      = nullptr;
        void*       c      = nullptr;
        void*       dyn    = nullptr;
        void*       qkv    = nullptr;
        void*       q_rot  = nullptr;
        void*       ml     = nullptr;
        void*       acc    = nullptr;
        void*       o      = nullptr;
        void*       of32   = nullptr;   // [P32] F32 [B, H] o_proj / down partial (the F32 AllReduce input); null unless tp2_f32ar_
        void*       mid    = nullptr;
        void*       up     = nullptr;
        void*       hfin   = nullptr;
        void*       a8     = nullptr;
        void*       a8s    = nullptr;
        void*       cnt    = nullptr;
        const void* ar_in0 = nullptr;   // block-input AllReduce contribution: rank 0 its embedded x0, rank 1 a zero block
        void*       step   = nullptr;   // rank 1: its DFlashStepParamsDev (rank 0 reads d_step_ / d_step_r2_)
        void*       mirror = nullptr;   // packed KV mirror staging [2 L][<= kKvRingCap][kvd / 2]
        uint64_t    a8_bytes = 0, a8s_bytes = 0, mid_bytes = 0, up_bytes = 0;
        uint32_t    cnt_cap     = 0;
        bool        p21_room    = false;  // a8 / a8s hold the P21 activation region at p21_off / p21_sof
        uint64_t    extra_bytes = 0;      // VRAM this rank added for the sharded body
    };
    std::array<Rank, 2>                     rk{};
    std::array<k_p2p::P2PAllReduceState, 2> ar{};
    std::unique_ptr<HipEvent>               ev_extract;  // device 0: the packed mirror staging is written
    std::unique_ptr<HipEvent>               ev_copied;   // device 1: the peer copy of the staging is done
    bool                                    ev_copied_live = false;
    PinnedBuffer                            pin1;        // rank-1 step-params ring (allocated on device 1)
    uint32_t                                pin1_ring = 0;
    uint32_t nq = 0, nkv = 0, qd = 0, kvd = 0, I = 0, n_ar = 0;  // per-rank heads / dims; AllReduces per block body
    uint64_t plane_bytes = 0, slot_bytes = 0, p21_off = 0, p21_sof = 0;
    int32_t  dev_id[2] = {-1, -1};
};

void Qwen4DFlashDrafter::Tp2DeleterP29W5::operator()(Tp2P29W5* p) const noexcept { delete p; }

Qwen4DFlashDrafter::~Qwen4DFlashDrafter() = default;

Status Qwen4DFlashDrafter::create(Qwen4Graph& graph, const Qwen4DFlashOptions& opts,
                                  std::unique_ptr<Qwen4DFlashDrafter>* out) {
    if (out == nullptr) return bad("null out");
    // FITQ (`.fitq`) or BF16 safetensors (`model.safetensors` + `config.json`), auto-detected.
    Qwen4DFlashSource src;
    Status st = resolve_qwen4_dflash_source(opts.fitq_path, &src);
    if (!st.ok()) return st;
    const bool from_st = (src.kind == Qwen4DFlashSourceKind::Safetensors);

    std::unique_ptr<Qwen4DFlashDrafter> d(new Qwen4DFlashDrafter(graph));
    d->opts_ = opts;
    st = from_st ? parse_safetensors_dflash_config(src.config_path, &d->cfg_)
                 : parse_fitq_dflash_config(src.weights_path, &d->cfg_);
    if (!st.ok()) return st;
    qwen4_dflash_apply_causal_env(std::getenv("MAGNETO_Q4_DFLASH_CAUSAL"), &d->cfg_);
    const Qwen4DFlashConfig& c = d->cfg_;

    const Qwen4Config& tc = graph.config();
    if (c.hidden_size != tc.hidden_size) return bad("drafter hidden_size != target hidden_size");
    if (c.vocab_size != tc.vocab_size) return bad("drafter vocab_size != target vocab_size");
    if (c.mask_token_id >= c.vocab_size) return bad("mask_token_id out of vocab");
    const Qwen4GraphOptions& go = graph.options();
    if (go.dflash_num_taps != c.num_taps) return bad("graph dflash_num_taps != drafter num_taps");
    for (uint32_t i = 0; i < c.num_taps; ++i) {
        if (go.dflash_tap_layers[i] != c.target_layer_ids[i]) return bad("graph dflash_tap_layers != drafter target_layer_ids");
    }
    if (!graph.dflash_taps_rank0().valid()) return bad("graph has no rank-0 DFlash tap buffer");
    if (c.num_q_heads / c.num_kv_heads > kBlockAttnMaxGqa) {
        return err(ErrorCode::Unsupported,
                   "block-attention kernels support gqa <= 8; drafter is gqa " +
                       std::to_string(c.num_q_heads / c.num_kv_heads));
    }
    if (graph.vocab_shard_size() == 0) return bad("graph vocab shard size is 0");

    d->tp_              = graph.tp();
    d->num_slots_       = std::max<uint32_t>(1u, std::min<uint32_t>(opts.num_slots, go.max_slots));
    // [P23-W3] Confidence-gated chain (MAGNETO_Q4_SPEC_CHAIN2_CONF_P23): TP == 1 (output_multiplier == 1, the direct head) or
    // TP == 2 (the P2P head is required per proposal: `p2p_head_ok(k1)`, else the proposal is clamped to one block). It REPLACES
    // the unconditional P19 in-graph chain when both knobs are on.
    // [P27-A] MAGNETO_Q4_DF_CHAIN2_P27 (with MAGNETO_Q4_DF_ADAPT_K_P27) drives the SAME gated split chain when P23's knob is unset
    // (an explicit P23 keeps its probe semantics): Round 2 is then decided on the host from Round 1's top-16 table, so no probe
    // selector is launched (p23_probe_q_ = 0: Round 1 is exactly the plain k1 proposal graph key). Same TP rule as P23. An explicit
    // P19 opt-in (MAGNETO_Q4_DF_CHAIN2_P19=1) keeps its fused chain wherever it can run (TP == 1, output_multiplier == 1).
    const bool p23_conf = qwen4_spec_chain2_conf_p23();
    const bool p19_wins = qwen4_df_chain2_p19() && d->tp_ == 1u && c.output_multiplier == 1.0f;
    const bool p27_conf = qwen4_df_chain2_p27() && !p19_wins;
    d->chain2_p23_ = (p23_conf || p27_conf) && c.block_size >= 2u && c.block_size <= kMaxBlock &&
                     ((d->tp_ == 1u && c.output_multiplier == 1.0f) || d->tp_ == 2u);
    d->chain2_p27_  = d->chain2_p23_ && !p23_conf;
    d->p27_tau_     = qwen4_df_chain2_tau_p27();
    d->p23_probe_q_ = (d->chain2_p23_ && !d->chain2_p27_) ? qwen4_p23_tau_quant(qwen4_spec_chain2_tau_p23()) + 1u : 0u;
    // [P19-W3] Chained DFlash2 only on the TP == 1 full-proposal path (greedy; T > 0 proposals are clamped to B - 1 later).
    d->chain2_ = !d->chain2_p23_ && qwen4_df_chain2_p19() && d->tp_ == 1u && c.output_multiplier == 1.0f &&
                 c.block_size >= 2u && c.block_size <= kMaxBlock;
    d->fuse_p19_ = q4_dflash_fuse_p19_enabled() && c.num_layers <= k_dflash_p19::kMaxLayersP19 && c.head_dim <= 128u &&
                   (c.head_dim % 32u) == 0u;
    d->max_k_ = std::max<uint32_t>(
        1u, std::min<uint32_t>({opts.max_k, qwen4_dflash_effective_max_k(c.block_size, d->chain2_ || d->chain2_p23_),
                                kMaxDraftTokens}));
    d->ingest_rows_cap_ = std::max<uint32_t>(1u, std::min<uint32_t>(opts.ingest_chunk_rows, graph.max_tokens()));
    d->eos_token_       = tc.eos_token_ids.empty() ? k_dflash::kDFlashNoEosToken : tc.eos_token_ids.front();
    d->slots_.assign(d->num_slots_, SlotState{});
    d->use_block_graphs_ = go.use_hip_graphs;
    if (const char* env_g = std::getenv("MAGNETO_Q4_DFLASH_GRAPH"); env_g != nullptr && env_g[0] == '0' && env_g[1] == '\0') {
        d->use_block_graphs_ = false;
    }
    // Replay each post-verify draft-KV ingest (fc + 5 x K/V + RoPE ring write, ~35 launches) as ONE graph by default.
    if (const char* env_i = std::getenv("MAGNETO_Q4_DFLASH_INGEST_GRAPH");
        env_i == nullptr || !(env_i[0] == '0' && env_i[1] == '\0')) {
        // Ring-size guard: more slots than pinned step-block slots could wrap inside one unsynchronized ingest batch.
        d->use_ingest_graphs_ = d->use_block_graphs_ && d->num_slots_ <= kPinIngSlots;
        if (d->use_ingest_graphs_) d->ingest_graphs_.reserve(kMaxIngestGraphs);  // no host allocation while serving
    }
    // Opt-in default OFF (`MAGNETO_Q4_DFLASH_INGEST_SLOTLESS=1`): 64-entry direct-indexed width-keyed slotless ingest cache.
    d->slotless_ingest_ = d->use_ingest_graphs_ && qwen4_dflash_ingest_slotless_enabled() &&
                          c.num_layers <= k_dflash_subframe::kSlotlessIngestMaxLayers && c.head_dim <= 128u &&
                          (c.head_dim % 32u) == 0u;

    st = graph.device(0).set_current();
    if (!st.ok()) return st;
    st = from_st ? d->load_weights_safetensors(src) : d->load_weights(src.weights_path);
    if (!st.ok()) return st;
    st = d->alloc_buffers();
    if (!st.ok()) return st;
    st = d->fuse_fitq_layers();  // [P17-W3] FITQ q|k|v row concat (no-op for BF16 / Q8_0 sources or knob = 0)
    if (!st.ok()) return st;
    st = d->init_p2p();  // [P14-W3] TP == 2 only; keeps the host merge when anything is missing
    if (!st.ok()) return st;
    st = d->init_tp2_p29w5();  // [P29W5] TP == 2 + P2P head only; keeps the rank-0 body when anything is missing
    if (!st.ok()) return st;
    // One line per drafter load (startup only): the FITQ and the BF16 safetensors source must print the same geometry.
    std::fprintf(stderr, "[qwen4_dflash] %s weight_bytes=%llu\n",
                 qwen4_dflash_config_summary(d->cfg_, d->weights_tier()).c_str(),
                 static_cast<unsigned long long>(d->weight_bytes_));
    *out = std::move(d);
    return Status::Ok();
}

// BF16 safetensors source. Every tensor of `st_specs(cfg_)` is checked (`st_check`) and then streamed with the frozen
// core contract `SafetensorsIndex::stream_tensor_to_device`: `pread` -> pinned staging (allocated from rank 0's
// PinnedPool, <= 64 MiB, double-buffered halves, released on return) -> `upload_async` (`hipMemcpyAsync`) on rank 0's
// transfer stream. Nothing is mmap'ed and no weight byte stays in host RAM. q_proj | k_proj | v_proj land in ONE
// stacked `[q_dim + 2 * kv_dim, H]` buffer per layer (see `block_body` / `ingest_body`); every other tensor gets its
// own buffer. Codebooks with more than vocab_size rows (padded vocab) upload only their first vocab_size rows.
Status Qwen4DFlashDrafter::load_weights_safetensors(const Qwen4DFlashSource& src) {
    HipDevice& dev = g_.device(0);
    const uint64_t H  = cfg_.hidden_size;
    const uint32_t qd = cfg_.num_q_heads * cfg_.head_dim, kvd = cfg_.num_kv_heads * cfg_.head_dim;
    if (cfg_.num_layers == 0u) return fmt_err("safetensors drafter: num_hidden_layers == 0");

    SafetensorsIndex idx;
    Status st = open_st_index(src, &idx);
    if (!st.ok()) return st;

    PinnedPool&    pool  = dev.pinned_pool();
    const uint64_t cap   = pool.capacity_bytes(), used = pool.used_bytes();
    const uint64_t avail = cap > used ? cap - used : 0u;
    if (avail < kStStagingMin) {
        return err(ErrorCode::OutOfMemory, "insufficient PinnedPool headroom for the safetensors drafter load");
    }
    const uint64_t stage_bytes =
        std::min<uint64_t>(kStStagingMax, std::max<uint64_t>(kStStagingMin, (avail / 2u) & ~uint64_t(4095)));
    PinnedBuffer staging;
    if (!(st = dev.alloc_pinned(stage_bytes, &staging)).ok()) return st;
    HipStream& xs = dev.transfer_stream();

    layers_.resize(cfg_.num_layers);
    const auto alloc = [&](uint64_t bytes, DeviceBuffer* o) -> Status {
        Status s = dev.alloc_device(bytes, o);
        if (s.ok()) weight_bytes_ += bytes;
        return s;
    };

    // ---- Q8_0 g32 (MAGNETO_Q4_DFLASH_Q8, default on): the big linears (q|k|v, o, gate|up, down, both conv kernel
    //      projections) are quantized on the GPU as they stream in: pread -> PinnedPool staging -> hipMemcpyAsync into ONE
    //      device scratch (largest tensor) -> quantize kernel on the same transfer stream -> int8 + fp16 scales. The BF16
    //      copy never persists. fc / selector projection / codebooks / norms / conv bases stay BF16. ----
    const uint64_t I  = cfg_.intermediate_size;
    const uint64_t kp = 2u * uint64_t(cfg_.conv_kernel_size) * (H / cfg_.conv_group_size);
    bool           q8 = qwen4_dflash_parse_q8_env(std::getenv("MAGNETO_Q4_DFLASH_Q8"));
    if (q8) {
        namespace kq = k_dflash_q8;
        q8 = kq::q8_shape_supported(uint64_t(qd) + 2u * kvd, H) && kq::q8_shape_supported(H, qd) &&
             kq::q8_shape_supported(2u * I, H) && kq::q8_shape_supported(H, I) && kq::q8_shape_supported(kp, H) &&
             (qd % 16u) == 0u && (kvd % 16u) == 0u && (I % 16u) == 0u;
        if (!q8) {
            std::fprintf(stderr, "[qwen4_dflash] Q8_0 unsupported for this geometry (needs rows %% 16 == 0, cols %% 512 == 0): "
                                 "keeping BF16 linears\n");
        }
    }
    // [P14-W3] Q4_0 g32 (MAGNETO_Q4_DFLASH_Q4, default on inside Q8_0 mode): qkv / o / gate|up / down whenever their
    // shapes pass `q4_shape_supported` (they always do when Q8_0 is supported, K % 512 == 0); each conv kernel
    // projection only when ITS K passes (spec gate K % 32 == 0 && K >= 512, plus the shared kernels' K % 512), else Q8_0.
    bool q4 = q8 && qwen4_dflash_parse_q4_env(std::getenv("MAGNETO_Q4_DFLASH_Q4"));
    if (q4) {
        namespace kq = k_dflash_q8;
        q4 = kq::q4_shape_supported(uint64_t(qd) + 2u * kvd, H) && kq::q4_shape_supported(H, qd) &&
             kq::q4_shape_supported(2u * I, H) && kq::q4_shape_supported(H, I);
        if (!q4) std::fprintf(stderr, "[qwen4_dflash] Q4_0 unsupported for this geometry: keeping Q8_0 linears\n");
    }
    const uint32_t kp_bits = (q4 && k_dflash_q8::q4_shape_supported(kp, H)) ? 4u : 8u;
    DeviceBuffer q8_scratch;
    if (q8) {
        const uint64_t max_elems = std::max<uint64_t>({uint64_t(qd) * H, uint64_t(kvd) * H, uint64_t(H) * qd, I * H, H * I, kp * H});
        if (!(st = dev.alloc_device(max_elems * 2u, &q8_scratch)).ok()) return st;
    }
    const auto q8_alloc = [&](Q8Lin* o, uint64_t rows, uint64_t cols, uint32_t bits) -> Status {
        o->rows = static_cast<uint32_t>(rows);
        o->cols = static_cast<uint32_t>(cols);
        o->bits = bits;
        Status s = alloc(rows * o->row_bytes(), &o->w);
        if (s.ok()) s = alloc(rows * (cols / k_dflash_q8::kQ8Group) * 2u, &o->s);
        return s;
    };
    const uint32_t lin_bits = q4 ? 4u : 8u;
    // Stream tensor `sp` into the scratch and quantize it into rows [row0, row0 + sp.rows) of `dst` (stream-ordered on xs).
    const auto q8_put = [&](const StSpec& sp, const SafetensorsTensorInfo* ti, Q8Lin* dst, uint32_t row0) -> Status {
        // Explicit bounds: the destination must exist, the tensor must be a whole-row, whole-group slab that fits inside
        // it ([row0, row0 + rows) x cols), and the BF16 scratch must hold the tensor.
        if (ti == nullptr || dst == nullptr) return bad("q8_put: null tensor / destination for " + sp.name);
        if (!dst->w.valid() || !dst->s.valid() || dst->rows == 0u || dst->cols == 0u) {
            return bad("q8_put: destination not allocated for " + sp.name);
        }
        if (sp.cols != dst->cols || (sp.cols % k_dflash_q8::kQ8Group) != 0u || sp.rows == 0u) {
            return bad("q8_put: cols mismatch (tensor " + std::to_string(sp.cols) + ", destination " +
                       std::to_string(dst->cols) + ") for " + sp.name);
        }
        if (uint64_t(row0) + sp.rows > dst->rows) return bad("q8_put: rows [row0, row0 + rows) exceed the destination for " + sp.name);
        const uint64_t groups  = dst->cols / k_dflash_q8::kQ8Group;
        const uint64_t w_off   = uint64_t(row0) * dst->row_bytes(), w_bytes = sp.rows * dst->row_bytes();
        const uint64_t s_off   = uint64_t(row0) * groups * 2u, s_bytes = sp.rows * groups * 2u;
        if (w_off + w_bytes > dst->w.size() || s_off + s_bytes > dst->s.size()) {
            return bad("q8_put: quantized rows overflow the destination buffers for " + sp.name);
        }
        if (sp.bytes() > q8_scratch.size()) return bad("q8_put: BF16 scratch too small for " + sp.name);
        Status s = idx.stream_tensor_to_device(*ti, xs, staging.view(), q8_scratch.view(0, sp.bytes()), 0u, sp.bytes());
        if (!s.ok()) return s;
        uint8_t* const wq = static_cast<uint8_t*>(dst->w.dev_ptr()) + w_off;
        uint8_t* const sq = static_cast<uint8_t*>(dst->s.dev_ptr()) + s_off;
        if (dst->bits == 4u) {
            return launch_err(k_dflash_q8::launch_quantize_weight_q4_0(xs.native_handle(), q8_scratch.dev_ptr(), wq, sq,
                                                                       static_cast<uint32_t>(sp.rows),
                                                                       static_cast<uint32_t>(sp.cols)),
                              "q4 weight quantize");
        }
        return launch_err(k_dflash_q8::launch_quantize_weight_q8_0(xs.native_handle(), q8_scratch.dev_ptr(), wq, sq,
                                                                   static_cast<uint32_t>(sp.rows),
                                                                   static_cast<uint32_t>(sp.cols)),
                          "q8 weight quantize");
    };
    const auto set_bf16 = [](FLin* o, const void* base, uint32_t row0, const StSpec& sp) {
        o->bf16      = base;
        o->bf16_row0 = row0;
        o->rows      = static_cast<uint32_t>(sp.rows);
        o->cols      = static_cast<uint32_t>(sp.cols);
        o->rot_in    = 1u;
        o->rot_out   = 1u;
        o->unit      = 1.0f;
        o->kind      = FitqStorageKind::Exact;
    };
    // A linear with its own buffer / a plain BF16 vector: allocate, describe, return the upload destination.
    const auto own_lin = [&](FLin* o, const StSpec& sp, DeviceView* dst) -> Status {
        Status s = alloc(sp.bytes(), &o->payload);
        if (!s.ok()) return s;
        set_bf16(o, o->payload.dev_ptr(), 0u, sp);
        *dst = o->payload.view(0, sp.bytes());
        return s;
    };
    const auto own_vec = [&](DeviceBuffer* o, const StSpec& sp, DeviceView* dst) -> Status {
        Status s = alloc(sp.bytes(), o);
        if (s.ok()) *dst = o->view(0, sp.bytes());
        return s;
    };

    for (const StSpec& sp : st_specs(cfg_)) {
        const SafetensorsTensorInfo* ti = nullptr;
        if (!(st = st_check(idx, sp, &ti)).ok()) return st;
        if (sp.layer >= layers_.size()) return bad("safetensors drafter: internal layer index out of range");
        Layer&     L = layers_[sp.layer];  // unused by the top-level slots
        DeviceView dst;
        if (q8) {
            // Q8_0 slots: stream + quantize (no BF16 payload kept); `handled` slots skip the BF16 upload below.
            bool handled = true;
            switch (sp.slot) {
                case StSlot::Q:
                    if (!(st = q8_alloc(&L.qkv8, uint64_t(qd) + 2u * kvd, H, lin_bits)).ok()) return st;
                    st = q8_put(sp, ti, &L.qkv8, 0u);
                    break;
                case StSlot::K: st = q8_put(sp, ti, &L.qkv8, qd); break;
                case StSlot::V: st = q8_put(sp, ti, &L.qkv8, qd + kvd); break;
                case StSlot::O:
                    if (!(st = q8_alloc(&L.o8, sp.rows, sp.cols, lin_bits)).ok()) return st;
                    st = q8_put(sp, ti, &L.o8, 0u);
                    break;
                case StSlot::Gate:
                    if (!(st = q8_alloc(&L.gu8, 2u * sp.rows, sp.cols, lin_bits)).ok()) return st;
                    st = q8_put(sp, ti, &L.gu8, 0u);
                    break;
                case StSlot::Up: st = q8_put(sp, ti, &L.gu8, static_cast<uint32_t>(sp.rows)); break;
                case StSlot::Down:
                    if (!(st = q8_alloc(&L.down8, sp.rows, sp.cols, lin_bits)).ok()) return st;
                    st = q8_put(sp, ti, &L.down8, 0u);
                    break;
                case StSlot::AKp:
                    if (!(st = q8_alloc(&L.akp8, sp.rows, sp.cols, kp_bits)).ok()) return st;
                    st = q8_put(sp, ti, &L.akp8, 0u);
                    break;
                case StSlot::MKp:
                    if (!(st = q8_alloc(&L.mkp8, sp.rows, sp.cols, kp_bits)).ok()) return st;
                    st = q8_put(sp, ti, &L.mkp8, 0u);
                    break;
                default: handled = false; break;
            }
            if (handled) {
                if (!st.ok()) return st;
                continue;
            }
        }
        switch (sp.slot) {
            case StSlot::Fc: st = own_lin(&fc_, sp, &dst); break;
            case StSlot::HiddenNorm: st = own_vec(&hidden_norm_, sp, &dst); break;
            case StSlot::FinalNorm: st = own_vec(&final_norm_, sp, &dst); break;
            case StSlot::SelProj: st = own_lin(&sel_proj_, sp, &dst); break;
            case StSlot::PredCb: st = own_vec(&pred_cb_, sp, &dst); break;
            case StSlot::SuccCb: st = own_vec(&succ_cb_, sp, &dst); break;
            case StSlot::Ln1: st = own_vec(&L.ln1, sp, &dst); break;
            case StSlot::Ln2: st = own_vec(&L.ln2, sp, &dst); break;
            case StSlot::QNorm: st = own_vec(&L.q_norm, sp, &dst); break;
            case StSlot::KNorm: st = own_vec(&L.k_norm, sp, &dst); break;
            case StSlot::Q:  // first of the stacked q | k | v rows: allocates the layer's shared buffer
                st = alloc((uint64_t(qd) + 2u * uint64_t(kvd)) * H * 2u, &L.qkv_bf16);
                if (st.ok()) {
                    set_bf16(&L.q, L.qkv_bf16.dev_ptr(), 0u, sp);
                    dst = L.qkv_bf16.view(0, sp.bytes());
                }
                break;
            case StSlot::K:
                set_bf16(&L.k, L.qkv_bf16.dev_ptr(), qd, sp);
                dst = L.qkv_bf16.view(uint64_t(qd) * H * 2u, sp.bytes());
                break;
            case StSlot::V:
                set_bf16(&L.v, L.qkv_bf16.dev_ptr(), qd + kvd, sp);
                dst = L.qkv_bf16.view((uint64_t(qd) + kvd) * H * 2u, sp.bytes());
                break;
            case StSlot::O: st = own_lin(&L.o, sp, &dst); break;
            case StSlot::Gate: st = own_lin(&L.gate, sp, &dst); break;
            case StSlot::Up: st = own_lin(&L.up, sp, &dst); break;
            case StSlot::Down: st = own_lin(&L.down, sp, &dst); break;
            case StSlot::AKp: st = own_lin(&L.a_kp, sp, &dst); break;
            case StSlot::ABase: st = own_vec(&L.a_base, sp, &dst); break;
            case StSlot::MKp: st = own_lin(&L.m_kp, sp, &dst); break;
            case StSlot::MBase: st = own_vec(&L.m_base, sp, &dst); break;
        }
        if (!st.ok()) return st;
        if (!dst.valid() || dst.size != sp.bytes()) return bad("safetensors drafter: bad destination for " + sp.name);
        // `sp.bytes()` <= the tensor's size (st_check); a padded codebook uploads only its leading rows.
        if (!(st = idx.stream_tensor_to_device(*ti, xs, staging.view(), dst, 0u, sp.bytes())).ok()) return st;
    }
    bf16_weights_ = true;
    q8_           = q8;
    q4_           = q4;
    if (!(st = xs.synchronize()).ok()) return st;
    q8_scratch = DeviceBuffer();  // quantization finished (startup only): release the BF16 scratch
    if (q4_) {
        std::fprintf(stderr, "[qwen4_dflash] Q4_0 g32 linears (qkv/o/gate+up/down%s), weight_bytes=%llu "
                             "(MAGNETO_Q4_DFLASH_Q4=0 keeps Q8_0)\n",
                     kp_bits == 4u ? "/conv-kp" : "; conv-kp Q8_0", static_cast<unsigned long long>(weight_bytes_));
    } else if (q8_) {
        std::fprintf(stderr, "[qwen4_dflash] Q8_0 g32 linears (qkv/o/gate+up/down/conv-kp), weight_bytes=%llu "
                             "(MAGNETO_Q4_DFLASH_Q8=0 keeps BF16)\n",
                     static_cast<unsigned long long>(weight_bytes_));
    }
    return Status::Ok();
}

Status Qwen4DFlashDrafter::load_weights(const std::string& fitq_path) {
    HipDevice& dev = g_.device(0);
    const uint32_t H = cfg_.hidden_size, I = cfg_.intermediate_size, hd = cfg_.head_dim;
    const uint32_t qd = cfg_.num_q_heads * hd, kvd = cfg_.num_kv_heads * hd;
    const uint32_t kp = 2u * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);
    // [P17-W2] Header-only layout check first (same tensor list / storage-class rule as the loads below, CPU-tested), so a
    // wrong-layout drafter fails before any VRAM is touched.
    if (Status vs = validate_qwen4_dflash_fitq_layout(fitq_path, cfg_); !vs.ok()) return vs;
    try {
        FitqOpenOptions fo{};
        fo.verify_payload_sha256 = false;
        fo.verify_source_files   = false;
        fo.allow_partial         = false;
        fo.enforce_engine_blocks = true;
        FitqFile ff = FitqFile::open(fitq_path, fo);

        // `sign_in` record name -> first uploaded copy (identical bytes for every linear referencing that record).
        std::unordered_map<std::string, const void*> sign_alias;

        auto load_bf16 = [&](const std::string& name, uint64_t elems, DeviceBuffer* o) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            if (rec.kind != FitqStorageKind::Exact || rec.exact_dtype != FitqExactDType::BF16) {
                return fmt_err("expected exact BF16 tensor: " + name);
            }
            FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, name, dev, dev.pinned_pool());
            if (tv.data.size() != elems * 2u) return fmt_err("BF16 byte-size mismatch: " + name);
            weight_bytes_ += tv.vram_bytes();
            *o = std::move(tv.data);
            return Status::Ok();
        };
        // `allow_bf16` ([P17-W2], DFlash2-FITQ-t6 layout): the candidate-selector projection and the conv kernel
        // projections are stored `exact` BF16 next to the packed / plain8 fc / attn / mlp linears. Such a record is
        // uploaded as a dense BF16 `[rows, cols]` matrix and driven by `lin()`'s BF16 branch (contiguous outputs only,
        // so only linears whose output is a plain `[M, rows]` block opt in).
        auto load_lin = [&](const std::string& name, uint32_t rows, uint32_t cols, FLin* o, bool allow_bf16 = false) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            if (qwen4_dflash_classify_fitq_linear(rec.kind, rec.exact_dtype, allow_bf16) == Qwen4DFlashLinStorage::ExactBf16) {
                if (!rec.shape.empty() && (rec.shape.size() != 2u || rec.shape[0] != rows || rec.shape[1] != cols)) {
                    return fmt_err("shape mismatch for exact BF16 linear: " + name);
                }
                if (cols % 8u != 0u) return fmt_err("exact BF16 linear cols not a multiple of 8: " + name);
                FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, name, dev, dev.pinned_pool());
                if (tv.data.size() != uint64_t(rows) * cols * 2u) return fmt_err("BF16 byte-size mismatch: " + name);
                weight_bytes_ += tv.vram_bytes();
                o->payload   = std::move(tv.data);
                o->bf16      = o->payload.dev_ptr();
                o->bf16_row0 = 0u;
                o->rows      = rows;
                o->cols      = cols;
                o->rot_in    = 1u;
                o->rot_out   = 1u;
                o->unit      = 1.0f;
                o->kind      = FitqStorageKind::Exact;
                return Status::Ok();
            }
            if (rec.kind != FitqStorageKind::Packed && rec.kind != FitqStorageKind::Plain8) {
                return fmt_err("expected packed / plain8 linear: " + name);
            }
            if (rec.shape.size() != 2u || rec.shape[0] != rows || rec.shape[1] != cols) {
                return fmt_err("shape mismatch for linear: " + name);
            }
            if (cols % 16u != 0 || (rec.kind == FitqStorageKind::Packed && rows % 16u != 0)) {
                return fmt_err("linear dims not multiples of 16: " + name);
            }
            // [P17-W1] Launch80 / DFlash2-FITQ t6+t4 records (rot_in 128 / 256, rot_out 1 / 128) need no extra check here:
            // `FitqFile::open` (fitq_reader.cpp) already enforces power-of-two rot_in / rot_out, `shape % rot == 0`,
            // sign_in <=> rot_in > 1 and, with `enforce_engine_blocks`, rot_in <= 4096 / rot_out <= 128; `lin()` forwards
            // rot_in / rot_out / code / unit untouched to the generic dense launchers (all of T2..T6 + Plain8).
            FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, name, dev, dev.pinned_pool());
            weight_bytes_ += tv.vram_bytes();
            o->payload   = std::move(tv.data);
            o->s_row     = std::move(tv.s_row);
            o->sign_in   = std::move(tv.sign_in);
            o->out_signs = std::move(tv.out_signs);
            o->sign_ptr  = o->sign_in.dev_ptr();
            if (rec.has_sign_in && !rec.sign_in.empty() && o->sign_ptr != nullptr) {
                const auto ins = sign_alias.emplace(rec.sign_in, o->sign_ptr);
                if (!ins.second) o->sign_ptr = ins.first->second;
            }
            o->rows = rows;
            o->cols = cols;
            o->rot_in = rec.rot_in;
            o->rot_out = rec.rot_out;
            o->unit = rec.unit;
            o->kind = rec.kind;
            o->code = rec.code;
            return Status::Ok();
        };

        // ---- MAGNETO_Q4_DFLASH_FITQ_Q4 (default 1): decode the FITQ linears on the host (rotations / signs removed), then
        //      BF16 -> GPU scratch -> Q4_0 (1) / Q8_0 (2) g32 quantization, exactly like `load_weights_safetensors`. This
        //      unlocks the fused Q8 pipeline (rmsnorm / dyn_conv / block-attn -> q8, swiglu q4 -> q8). Mode 0 / an
        //      unsupported geometry keeps the native FITQ linears. fc / selector projection / norms / bases stay as before
        //      (fc becomes Q8_0 when its shape passes). ----
        const int fitq_q4_mode = qwen4_dflash_fitq_q4_mode(std::getenv("MAGNETO_Q4_DFLASH_FITQ_Q4"));
        bool      q8           = fitq_q4_mode != 0;
        if (q8 && !qwen4_dflash_q8_geometry_ok(qd, kvd, H, I, kp)) {
            q8 = false;
            std::fprintf(stderr, "[qwen4_dflash] FITQ Q8_0/Q4_0 requantization unsupported for this geometry (needs rows %% 16 == 0, "
                                 "cols %% 512 == 0): keeping native FITQ linears\n");
        }
        bool q4 = q8 && fitq_q4_mode == 1;
        if (q4 && !qwen4_dflash_q4_geometry_ok(qd, kvd, H, I)) {
            q4 = false;
            std::fprintf(stderr, "[qwen4_dflash] Q4_0 unsupported for this geometry: keeping Q8_0 linears\n");
        }
        const uint32_t kp_bits  = qwen4_dflash_fitq_kp_bits(q4, kp, H);
        const uint32_t lin_bits = q4 ? 4u : 8u;
        const uint64_t fc_cols  = uint64_t(cfg_.num_taps) * H;
        const bool     fc_q8    = q8 && k_dflash_q8::q8_shape_supported(H, fc_cols);

        DeviceBuffer q8_scratch;
        HipStream&   xs = dev.transfer_stream();
        if (q8) {
            const uint64_t max_elems = std::max<uint64_t>({uint64_t(qd) * H, uint64_t(kvd) * H, uint64_t(H) * qd, uint64_t(I) * H,
                                                           uint64_t(H) * I, uint64_t(kp) * H, fc_q8 ? uint64_t(H) * fc_cols : 0u});
            Status s = dev.alloc_device(max_elems * 2u, &q8_scratch);
            if (!s.ok()) return s;
        }
        const auto q8_alloc = [&](Q8Lin* o, uint64_t rows, uint64_t cols, uint32_t bits) -> Status {
            o->rows = static_cast<uint32_t>(rows);
            o->cols = static_cast<uint32_t>(cols);
            o->bits = bits;
            Status s = dev.alloc_device(rows * o->row_bytes(), &o->w);
            if (s.ok()) weight_bytes_ += rows * o->row_bytes();
            if (s.ok()) s = dev.alloc_device(rows * (cols / k_dflash_q8::kQ8Group) * 2u, &o->s);
            if (s.ok()) weight_bytes_ += rows * (cols / k_dflash_q8::kQ8Group) * 2u;
            return s;
        };
        // Decode `name` ([rows, cols] linear, any FITQ storage class) to host BF16 (original, un-rotated weights).
        const auto decode_bf16 = [&](const std::string& name, uint64_t rows, uint64_t cols, std::vector<uint16_t>* out) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            const uint64_t          n   = rows * cols;
            if (!rec.shape.empty() && (rec.shape.size() != 2u || rec.shape[0] != rows || rec.shape[1] != cols)) {
                return fmt_err("shape mismatch for linear: " + name);
            }
            out->assign(n, 0u);
            if (rec.kind == FitqStorageKind::Exact) {
                const auto raw = ff.read_part_bytes(rec, "data");
                if (rec.exact_dtype == FitqExactDType::BF16) {
                    if (raw.size() != n * 2u) return fmt_err("BF16 byte-size mismatch: " + name);
                    std::memcpy(out->data(), raw.data(), raw.size());
                } else if (rec.exact_dtype == FitqExactDType::F32) {
                    if (raw.size() != n * 4u) return fmt_err("F32 byte-size mismatch: " + name);
                    for (uint64_t i = 0; i < n; ++i) {
                        float f;
                        std::memcpy(&f, raw.data() + i * 4u, 4u);
                        (*out)[i] = host_f32_to_bf16(f);
                    }
                } else {
                    return fmt_err("unsupported exact dtype for requantized linear: " + name);
                }
                return Status::Ok();
            }
            if (rec.kind != FitqStorageKind::Packed && rec.kind != FitqStorageKind::Plain8) {
                return fmt_err("expected exact / packed / plain8 linear: " + name);
            }
            if (rec.shape.size() != 2u) return fmt_err("linear record without a 2-D shape: " + name);
            const std::vector<float> f = rec.kind == FitqStorageKind::Plain8 ? ff.decode_plain8_original_f32(name)
                                                                             : ff.decode_packed_original_f32(name);
            if (f.size() != n) return fmt_err("decoded element-count mismatch: " + name);
            for (uint64_t i = 0; i < n; ++i) (*out)[i] = host_f32_to_bf16(f[i]);
            return Status::Ok();
        };
        // Decode `name`, upload to the scratch, quantize into rows [row0, row0 + rows) of `dst` (stream-ordered on xs).
        const auto q8_put = [&](const std::string& name, uint64_t rows, uint64_t cols, Q8Lin* dst, uint32_t row0) -> Status {
            if (dst == nullptr || !dst->valid()) return bad("q8_put: destination not allocated for " + name);
            if (cols != dst->cols || (cols % k_dflash_q8::kQ8Group) != 0u || rows == 0u) {
                return bad("q8_put: cols mismatch for " + name);
            }
            if (uint64_t(row0) + rows > dst->rows) return bad("q8_put: rows exceed the destination for " + name);
            if ((row0 % 16u) != 0u) return bad("q8_put: row0 must be a whole 16-row tile for " + name);
            if (rows * cols * 2u > q8_scratch.size()) return bad("q8_put: BF16 scratch too small for " + name);
            std::vector<uint16_t> host;
            Status                s = decode_bf16(name, rows, cols, &host);
            if (!s.ok()) return s;
            if (!(s = xs.upload_sync(host.data(), q8_scratch.view(0, rows * cols * 2u), rows * cols * 2u)).ok()) return s;
            const uint64_t groups = dst->cols / k_dflash_q8::kQ8Group;
            uint8_t* const wq     = static_cast<uint8_t*>(dst->w.dev_ptr()) + uint64_t(row0) * dst->row_bytes();
            uint8_t* const sq     = static_cast<uint8_t*>(dst->s.dev_ptr()) + uint64_t(row0) * groups * 2u;
            if (dst->bits == 4u) {
                return launch_err(k_dflash_q8::launch_quantize_weight_q4_0(xs.native_handle(), q8_scratch.dev_ptr(), wq, sq,
                                                                           static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)),
                                  "q4 weight quantize");
            }
            return launch_err(k_dflash_q8::launch_quantize_weight_q8_0(xs.native_handle(), q8_scratch.dev_ptr(), wq, sq,
                                                                       static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)),
                              "q8 weight quantize");
        };

        Status st = Status::Ok();
        if (fc_q8) {
            // fc stays Q8_0 even in Q4_0 mode: it is the only single-shot full-width projection of the ingest path.
            if (!(st = q8_alloc(&fc8_, H, fc_cols, 8u)).ok()) return st;
            if (!(st = q8_put("fc.weight", H, fc_cols, &fc8_, 0u)).ok()) return st;
        } else {
            st = load_lin("fc.weight", H, cfg_.num_taps * H, &fc_, true);
            if (!st.ok()) return st;
        }
        if (!(st = load_bf16("hidden_norm.weight", H, &hidden_norm_)).ok()) return st;
        if (!(st = load_bf16("norm.weight", H, &final_norm_)).ok()) return st;
        if (!(st = load_lin("candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, &sel_proj_, true)).ok()) return st;
        const uint64_t cb = uint64_t(cfg_.vocab_size) * cfg_.selector_rank;
        if (!(st = load_bf16("candidate_selector.predecessor_codebook", cb, &pred_cb_)).ok()) return st;
        if (!(st = load_bf16("candidate_selector.successor_codebook", cb, &succ_cb_)).ok()) return st;

        layers_.resize(cfg_.num_layers);
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& L = layers_[l];
            if (!(st = load_bf16(p + "input_layernorm.weight", H, &L.ln1)).ok()) return st;
            if (!(st = load_bf16(p + "post_attention_layernorm.weight", H, &L.ln2)).ok()) return st;
            if (!(st = load_bf16(p + "self_attn.q_norm.weight", hd, &L.q_norm)).ok()) return st;
            if (!(st = load_bf16(p + "self_attn.k_norm.weight", hd, &L.k_norm)).ok()) return st;
            if (q8) {
                if (!(st = q8_alloc(&L.qkv8, uint64_t(qd) + 2u * kvd, H, lin_bits)).ok()) return st;
                if (!(st = q8_put(p + "self_attn.q_proj.weight", qd, H, &L.qkv8, 0u)).ok()) return st;
                if (!(st = q8_put(p + "self_attn.k_proj.weight", kvd, H, &L.qkv8, qd)).ok()) return st;
                if (!(st = q8_put(p + "self_attn.v_proj.weight", kvd, H, &L.qkv8, qd + kvd)).ok()) return st;
                if (!(st = q8_alloc(&L.o8, H, qd, lin_bits)).ok()) return st;
                if (!(st = q8_put(p + "self_attn.o_proj.weight", H, qd, &L.o8, 0u)).ok()) return st;
                if (!(st = q8_alloc(&L.gu8, 2u * uint64_t(I), H, lin_bits)).ok()) return st;
                if (!(st = q8_put(p + "mlp.gate_proj.weight", I, H, &L.gu8, 0u)).ok()) return st;
                if (!(st = q8_put(p + "mlp.up_proj.weight", I, H, &L.gu8, I)).ok()) return st;
                if (!(st = q8_alloc(&L.down8, H, I, lin_bits)).ok()) return st;
                if (!(st = q8_put(p + "mlp.down_proj.weight", H, I, &L.down8, 0u)).ok()) return st;
                if (!(st = q8_alloc(&L.akp8, kp, H, kp_bits)).ok()) return st;
                if (!(st = q8_put(p + "attention_conv.kernel_projection.weight", kp, H, &L.akp8, 0u)).ok()) return st;
                if (!(st = q8_alloc(&L.mkp8, kp, H, kp_bits)).ok()) return st;
                if (!(st = q8_put(p + "mlp_conv.kernel_projection.weight", kp, H, &L.mkp8, 0u)).ok()) return st;
            } else {
                if (!(st = load_lin(p + "self_attn.q_proj.weight", qd, H, &L.q)).ok()) return st;
                if (!(st = load_lin(p + "self_attn.k_proj.weight", kvd, H, &L.k)).ok()) return st;
                if (!(st = load_lin(p + "self_attn.v_proj.weight", kvd, H, &L.v)).ok()) return st;
                if (!(st = load_lin(p + "self_attn.o_proj.weight", H, qd, &L.o, true)).ok()) return st;
                if (!(st = load_lin(p + "mlp.gate_proj.weight", I, H, &L.gate)).ok()) return st;
                if (!(st = load_lin(p + "mlp.up_proj.weight", I, H, &L.up)).ok()) return st;
                if (!(st = load_lin(p + "mlp.down_proj.weight", H, I, &L.down, true)).ok()) return st;
                if (!(st = load_lin(p + "attention_conv.kernel_projection.weight", kp, H, &L.a_kp, true)).ok()) return st;
            }
            if (!(st = load_bf16(p + "attention_conv.base_kernel", uint64_t(2) * cfg_.conv_kernel_size * H, &L.a_base)).ok()) return st;
            if (!q8 && !(st = load_lin(p + "mlp_conv.kernel_projection.weight", kp, H, &L.m_kp, true)).ok()) return st;
            if (!(st = load_bf16(p + "mlp_conv.base_kernel", uint64_t(2) * cfg_.conv_kernel_size * H, &L.m_base)).ok()) return st;
        }
        if (!(st = xs.synchronize()).ok()) return st;
        q8_scratch = DeviceBuffer();  // quantization finished (startup only): release the BF16 scratch
        // bf16_weights_ stays false (FITQ source); q8_ / q4_ carry the requantized tier (see `weights_tier`).
        q8_ = q8;
        q4_ = q4;
        if (q4_) {
            std::fprintf(stderr, "[qwen4_dflash] FITQ -> Q4_0 g32 linears (qkv/o/gate+up/down%s%s), weight_bytes=%llu "
                                 "(MAGNETO_Q4_DFLASH_FITQ_Q4=2 Q8_0, =0 native FITQ)\n",
                         kp_bits == 4u ? "/conv-kp" : "; conv-kp Q8_0", fc_q8 ? "; fc Q8_0" : "; fc native",
                         static_cast<unsigned long long>(weight_bytes_));
        } else if (q8_) {
            std::fprintf(stderr, "[qwen4_dflash] FITQ -> Q8_0 g32 linears (qkv/o/gate+up/down/conv-kp%s), weight_bytes=%llu "
                                 "(MAGNETO_Q4_DFLASH_FITQ_Q4=0 native FITQ)\n",
                         fc_q8 ? "/fc" : "", static_cast<unsigned long long>(weight_bytes_));
        }
        return Status::Ok();
    } catch (const std::exception& e) {
        return fmt_err(std::string("FITQ load failed: ") + e.what());
    }
}

Status Qwen4DFlashDrafter::alloc_buffers() {
    HipDevice& d0 = g_.device(0);
    const uint32_t H = cfg_.hidden_size, I = cfg_.intermediate_size, hd = cfg_.head_dim, B = cfg_.block_size;
    const uint32_t qd = cfg_.num_q_heads * hd, kvd = cfg_.num_kv_heads * hd;
    const uint32_t kp = 2u * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);
    const uint64_t ch = ingest_rows_cap_;

    auto A = [&](HipDevice& dev, uint64_t bytes, DeviceBuffer* o) -> Status {
        bytes = std::max<uint64_t>(bytes, 256u);
        Status s = dev.alloc_device(bytes, o);
        if (s.ok()) scratch_bytes_ += bytes;
        return s;
    };

    plane_bytes_ = uint64_t(kKvRingCap) * kvd * 2u;
    slot_bytes_  = uint64_t(cfg_.num_layers) * 2u * plane_bytes_;
    Status st = A(d0, slot_bytes_ * num_slots_, &kv_slab_);
    if (!st.ok()) return st;
    scratch_bytes_ -= std::min<uint64_t>(scratch_bytes_, slot_bytes_ * num_slots_);  // KV is reported separately

    const uint64_t rows_max = std::max<uint64_t>(ch, B);
    // widest Q8_0 linear input (fc8_ reads num_taps * H wide activations; FITQ-native / BF16 fc_ never touches a8s_)
    const uint32_t q8_k     = std::max({I, qd, H, fc8_.valid() ? fc8_.cols : 0u});
    uint64_t       a8       = std::max<uint64_t>(ch * cfg_.num_taps * H, uint64_t(B) * std::max({I, qd, H}));
    if (q8_) {  // Q8_0: int8 activations [Mpad, K] (rows padded to 16) + f32 group scales
        a8 = std::max<uint64_t>(a8, k_dflash_q8::q8_act_bytes(static_cast<uint32_t>(rows_max), q8_k));
        if (!(st = A(d0, k_dflash_q8::q8_act_scale_bytes(static_cast<uint32_t>(rows_max), q8_k), &a8s_)).ok()) return st;
    }
    struct Item { DeviceBuffer* b; uint64_t bytes; };
    const Item items[] = {
        {&a8_, a8},
        {&amax_, rows_max * 4u},
        {&suma_, rows_max * 4u},
        {&splitk_, kernels::kFitqDenseSplitkScratchBytes},
        {&h_ctx_, ch * H * 2u},
        // [P19-W3] fused ingest RoPE: one [chunk, 2 * kvd] slice per layer (every layer's k | v before ONE ring launch)
        {&kv_ingest_, ch * 2u * kvd * 2u * ((fuse_p19_ || slotless_ingest_) ? uint64_t(cfg_.num_layers) : 1u)},
        {&x_[0], uint64_t(B) * H * 2u},
        {&x_[1], uint64_t(B) * H * 2u},
        {&n_, uint64_t(B) * H * 2u},
        {&c_, uint64_t(B) * H * 2u},
        {&o_out_, uint64_t(B) * H * 2u},
        {&dyn_, uint64_t(B) * kp * 2u},
        {&dyn2_, uint64_t(B) * kp * 2u},  // [P23-W3] MEGA: the MLP conv kernels (ping-pong with dyn_, see block_body)
        {&qkv_, uint64_t(B) * (qd + 2u * kvd) * 2u},
        {&q_rot_, uint64_t(B) * qd * 2u},
        {&attn_ml_, uint64_t(kMaxAttnSplits) * cfg_.num_q_heads * kAttnRowTiles * 8u},
        {&attn_acc_, uint64_t(kMaxAttnSplits) * cfg_.num_q_heads * kAttnRowTiles * hd * 4u},
        {&attn_out_, uint64_t(B) * qd * 2u},
        {&mid_, q8_ ? std::max<uint64_t>(uint64_t(B) * I * 2u, k_dflash_q8::q8_act_bytes(B, I)) : uint64_t(B) * I * 2u},
        {&up_, q8_ ? k_dflash_q8::q8_act_scale_bytes(B, I) : uint64_t(B) * I * 2u},
        {&h_final_, uint64_t(B) * H * 2u},
        {&sel_proj_f32_, uint64_t(B) * cfg_.selector_rank * 4u},
        {&d_step_, kStepDevBytes},  // [P15-W3] step block + graphed-ingest params, one buffer (one H2D covers both)
        {&d_out_pack_, kOutPackBytes},
        {&d_step_r2_, k_dflash_p19::kChain2StepBytes},  // [P19-W3] Round-2 step block + run_r2 flag (device-written)
        {&d_out_r2_, kOutPackBytes},                     // [P19-W3] Round-2 packed selector output
        {&cand_ids_dev_, uint64_t(B) * kTopK * 4u},
        {&cand_base_dev_, uint64_t(B) * kTopK * 4u},
        // [P29W4] (1A) one-pass block attention: self-resetting u32 split-arrival counters (zeroed below, before any capture)
        {&attn_cnt_p29w4_, uint64_t(k_dflash_p29w4::p29w4_attn_counters_needed(cfg_.num_q_heads)) * 4u},
    };
    for (const Item& it : items) {
        if (!(st = A(d0, it.bytes, it.b)).ok()) return st;
    }
    if (slotless_ingest_) {
        const uint64_t sl_rows = std::min<uint64_t>(ch, kMaxSlotlessIngestGraphs);
        const uint64_t sl_taps_bytes = sl_rows * uint64_t(cfg_.num_taps) * H * 2u;
        if (!(st = A(d0, sizeof(k_dflash_subframe::DFlashSlotlessIngestArgsDev), &d_slotless_ing_args_)).ok()) return st;
        if (!(st = A(d0, sl_taps_bytes, &d_slotless_taps_)).ok()) return st;
        if (!(st = d0.alloc_pinned(kPinIngSlots * sizeof(k_dflash_subframe::DFlashSlotlessIngestArgsDev),
                                   &pin_slotless_ing_))
                 .ok()) {
            return st;
        }
        std::memset(pin_slotless_ing_.host_ptr(), 0,
                    kPinIngSlots * sizeof(k_dflash_subframe::DFlashSlotlessIngestArgsDev));
    }
    if (g_.embed_host_enabled()) {
        const uint64_t eb = uint64_t(B) * H * 2u;
        if (!(st = A(d0, eb, &d_embed_in_)).ok()) return st;
        if (!(st = d0.alloc_pinned(uint64_t(kPinStepSlots) * eb, &pin_embed_)).ok()) return st;
        // Chained Round 2 decides its anchor on device; keep single-round HipGraph-invariant path when embed_host_ is active.
        chain2_     = false;
        chain2_p23_ = false;
    }
    attn_cnt_cap_p29w4_ = k_dflash_p29w4::p29w4_attn_counters_needed(cfg_.num_q_heads);

    // [P17-W3] zero `splitk_` once: its counter tail (kFitqSplitkCounterOffset..) must start at 0 (dp.splitk_has_counters).
    // [P19-W3] the chain2 Round-2 buffers too (every proposal rewrites them before reading; zeroed for determinism only).
    if (!(st = d0.set_current()).ok()) return st;
    if (splitk_.size() > 0u && !(st = g_.stream(0).memset_async(splitk_.view(), 0, splitk_.size())).ok()) return st;
    if (!(st = g_.stream(0).memset_async(d_step_r2_.view(), 0, d_step_r2_.size())).ok()) return st;
    if (!(st = g_.stream(0).memset_async(d_out_r2_.view(), 0, d_out_r2_.size())).ok()) return st;
    // [P29W4] (1A) the one-pass attention counters MUST start at zero (each completed launch leaves them zero again).
    if (!(st = g_.stream(0).memset_async(attn_cnt_p29w4_.view(), 0, attn_cnt_p29w4_.size())).ok()) return st;
    if (!(st = g_.stream(0).synchronize()).ok()) return st;

    rs_.resize(tp_);
    for (uint32_t r = 0; r < tp_; ++r) {
        HipDevice& dev = g_.device(r);
        if (!(st = dev.set_current()).ok()) return st;
        RankScratch& s = rs_[r];
        if (!(st = A(dev, uint64_t(B) * kTop16Chunks * kTopK * 4u, &s.s1_ids)).ok()) return st;
        if (!(st = A(dev, uint64_t(B) * kTop16Chunks * kTopK * 4u, &s.s1_vals)).ok()) return st;
        if (!(st = A(dev, uint64_t(B) * kTopK * 4u, &s.cand_ids)).ok()) return st;
        if (!(st = A(dev, uint64_t(B) * kTopK * 4u, &s.cand_vals)).ok()) return st;
        h_ids_[r].assign(size_t(B) * kTopK, 0);
        h_vals_[r].assign(size_t(B) * kTopK, 0.0f);
        // [P15-W3] this rank's pinned D2H staging of the host merge: [ids B x 16 | vals B x 16] (on THIS rank's device)
        if (!(st = dev.alloc_pinned(2u * uint64_t(B) * kTopK * 4u, &pin_dl_[r])).ok()) return st;
    }
    if (!(st = d0.set_current()).ok()) return st;
    if (!(st = d0.alloc_pinned(kPinBytes, &pin_)).ok()) return st;
    std::memset(pin_.host_ptr(), 0, kPinBytes);

    m_ids_.assign(size_t(B) * kTopK, 0);
    m_vals_.assign(size_t(B) * kTopK, 0.0f);
    m_pairs_.reserve(size_t(tp_) * kTopK);
    return Status::Ok();
}

// ============================================================================
// FITQ linear on rank 0's compute stream
// ============================================================================

// [P17-W3] metadata adapter for `qwen4_fitq_can_concat_lin` (layout proof lives next to FitqLinConcatMeta).
FitqLinConcatMeta Qwen4DFlashDrafter::concat_meta(const FLin& w, bool enabled) noexcept {
    FitqLinConcatMeta m;
    m.enabled       = enabled;
    m.has_bf16      = w.bf16 != nullptr;
    m.kind          = w.kind;
    m.code          = w.code;
    m.unit          = w.unit;
    m.rows          = w.rows;
    m.cols          = w.cols;
    m.rot_in        = w.rot_in;
    m.rot_out       = w.rot_out;
    m.sign_ptr      = w.rot_in > 1u ? w.sign_ptr : nullptr;
    m.has_payload   = w.payload.dev_ptr() != nullptr;
    m.has_s_row     = w.s_row.dev_ptr() != nullptr && w.s_row.size() == uint64_t(w.rows) * 2u;
    m.has_out_signs = w.rot_out > 1u && w.out_signs.dev_ptr() != nullptr && w.out_signs.size() == uint64_t(w.rows) / 8u;
    m.payload_bytes = w.payload.size();
    return m;
}

// Row-concatenates a | b (| c) into `dst` with async D2D copies on rank 0's stream (caller synchronizes).
Status Qwen4DFlashDrafter::concat_lins(const FLin& a, const FLin& b, const FLin* c, FLin* dst) {
    HipDevice&   d0 = g_.device(0);
    const FLin*  parts[3] = {&a, &b, c};
    const size_t n = c != nullptr ? 3u : 2u;
    uint64_t     pb = 0, sb = 0, ob = 0;
    uint32_t     rows = 0;
    for (size_t i = 0; i < n; ++i) {
        pb += parts[i]->payload.size();
        sb += parts[i]->s_row.size();
        ob += parts[i]->rot_out > 1u ? parts[i]->out_signs.size() : 0u;
        rows += parts[i]->rows;
    }
    FLin f;
    Status st = d0.alloc_device(pb, &f.payload);
    if (!st.ok()) return st;
    if (!(st = d0.alloc_device(sb, &f.s_row)).ok()) return st;
    if (ob != 0u && !(st = d0.alloc_device(ob, &f.out_signs)).ok()) return st;
    uint64_t po = 0, so = 0, oo = 0;
    for (size_t i = 0; i < n; ++i) {
        const FLin& p = *parts[i];
        HipStream&  s = g_.stream(0);
        if (!(st = s.copy_d2d_async(p.payload.view(), f.payload.view(po, p.payload.size()), p.payload.size())).ok()) return st;
        if (!(st = s.copy_d2d_async(p.s_row.view(), f.s_row.view(so, p.s_row.size()), p.s_row.size())).ok()) return st;
        if (ob != 0u && !(st = s.copy_d2d_async(p.out_signs.view(), f.out_signs.view(oo, p.out_signs.size()),
                                                p.out_signs.size())).ok()) return st;
        po += p.payload.size();
        so += p.s_row.size();
        if (ob != 0u) oo += p.out_signs.size();
    }
    weight_bytes_ += pb + sb + ob;
    f.sign_ptr = a.sign_ptr;  // identical across parts (checked); `sign_in` itself stays owned by the originals
    f.rows     = rows;
    f.cols     = a.cols;
    f.rot_in   = a.rot_in;
    f.rot_out  = a.rot_out;
    f.unit     = a.unit;
    f.kind     = a.kind;
    f.code     = a.code;
    *dst       = std::move(f);
    return Status::Ok();
}

// Startup only: q|k|v (else k|v) row concatenation per layer for FITQ weights; ineligible layers keep separate launches.
Status Qwen4DFlashDrafter::fuse_fitq_layers() {
    if (bf16_weights_ || q8_ || !fitq_dflash_fuse_p17_enabled()) return Status::Ok();
    if (Status s = g_.device(0).set_current(); !s.ok()) return s;
    bool any = false;
    for (Layer& L : layers_) {
        const FitqLinConcatMeta mq = concat_meta(L.q, true), mk = concat_meta(L.k, true), mv = concat_meta(L.v, true);
        Status st = Status::Ok();
        if (qwen4_fitq_can_concat_lin(mq, mk) && qwen4_fitq_can_concat_lin(mq, mv)) {
            st = concat_lins(L.q, L.k, &L.v, &L.qkv_f);
            if (st.ok()) L.fuse_mode = 1u;
        } else if (qwen4_fitq_can_concat_lin(mk, mv)) {
            st = concat_lins(L.k, L.v, nullptr, &L.kv_f);
            if (st.ok()) L.fuse_mode = 2u;
        }
        if (!st.ok()) return st;
        any = any || L.fuse_mode != 0u;
    }
    return any ? g_.stream(0).synchronize() : Status::Ok();
}

Status Qwen4DFlashDrafter::lin(const FLin& w, const void* x, void* out, uint32_t M, bool out_f32,
                               uint32_t out_stride, uint32_t col_off, const FLin* prev_same_x) {
    if (M == 0) return Status::Ok();
    void* st = g_.stream(0).native_handle();
    if (w.bf16 != nullptr) {
        // BF16 (safetensors) linear: y[M, rows] = x @ w[bf16_row0 .., :]^T, no activation quantization / scratch.
        // The shared kernel writes a dense [M, rows] block, so stacked outputs go through one stacked-weight launch
        // instead (q|k|v in block_body / ingest_body), never through `col_off`.
        if (out_stride != w.rows || col_off != 0u) return bad("lin: BF16 linears write contiguous [M, rows] outputs");
        k_dflash::hip_launch_dflash_linear_bf16(st, x, w.bf16, out, M, w.rows, w.cols, w.bf16_row0, out_f32);
        return Status::Ok();
    }
    if (uint64_t(M) * w.cols > a8_.size() || uint64_t(M) * 4u > amax_.size() || uint64_t(M) * 4u > suma_.size()) {
        return bad("lin: rows exceed FITQ activation scratch");
    }
    const void* sgn = w.rot_in > 1u ? w.sign_ptr : nullptr;
    const bool  reuse_a8 = prev_same_x != nullptr && prev_same_x->cols == w.cols && prev_same_x->rot_in == w.rot_in &&
                           (prev_same_x->rot_in > 1u ? prev_same_x->sign_ptr : nullptr) == sgn;
    if (!reuse_a8) {
        kernels::launch_fitq_rotate_quant_a8(st, x, sgn, a8_.dev_ptr(), amax_.dev_ptr(), suma_.dev_ptr(), M, w.cols,
                                             w.rot_in);
    }
    return lin_prequant(w, out, M, out_f32, out_stride, col_off);
}

// [P17-W3] Dense FITQ GEMM on activations already rotated + quantized into a8_ / amax_ / suma_ (see `lin`).
Status Qwen4DFlashDrafter::lin_prequant(const FLin& w, void* out, uint32_t M, bool out_f32, uint32_t out_stride,
                                        uint32_t col_off) {
    if (M == 0) return Status::Ok();
    if (w.bf16 != nullptr) return bad("lin_prequant: BF16 linears are not supported");
    if (uint64_t(M) * w.cols > a8_.size() || uint64_t(M) * 4u > amax_.size() || uint64_t(M) * 4u > suma_.size()) {
        return bad("lin_prequant: rows exceed FITQ activation scratch");
    }
    void* st = g_.stream(0).native_handle();
    kernels::FitqDenseParams dp{};
    dp.M          = M;
    dp.N          = w.rows;
    dp.K          = w.cols;
    dp.rot_in     = w.rot_in;
    dp.rot_out    = w.rot_out;
    dp.unit       = w.unit;
    dp.kind       = w.kind;
    dp.code       = w.code;
    dp.out_is_f32 = out_f32;
    dp.out_stride = out_stride;
    // [P17-W3] `splitk_` is zeroed in alloc_buffers() and sized >= kFitqDenseSplitkScratchBytes (counter tail valid).
    dp.splitk_has_counters = splitk_.size() >= kernels::kFitqDenseSplitkScratchBytes;
    void* dst = static_cast<uint8_t*>(out) + uint64_t(col_off) * (out_f32 ? 4u : 2u);
    const void* osg = w.rot_out > 1u ? w.out_signs.dev_ptr() : nullptr;
    if (M < fitq_wmma_min_m() || (M <= 16u && !fitq_wmma_rows_exact_enabled())) {
        kernels::launch_fitq_dense_a8_simt(st, a8_.dev_ptr(), amax_.dev_ptr(), suma_.dev_ptr(), w.payload.dev_ptr(),
                                           w.s_row.dev_ptr(), osg, dst, dp, splitk_.dev_ptr());
    } else {
        kernels::launch_fitq_dense_a8_wmma(st, a8_.dev_ptr(), amax_.dev_ptr(), suma_.dev_ptr(), w.payload.dev_ptr(),
                                           w.s_row.dev_ptr(), osg, dst, dp, M <= 16u ? splitk_.dev_ptr() : nullptr);
    }
    return Status::Ok();
}

// ============================================================================
// Q8_0 g32 linears on rank 0's compute stream (BF16 safetensors source, `q8_` mode)
// ============================================================================

Status Qwen4DFlashDrafter::quant_act_q8(const void* x, uint32_t M, uint32_t K) {
    namespace kq = k_dflash_q8;
    if (M == 0u) return Status::Ok();
    if (!kq::q8_shape_supported(kq::kQ8MTile, K)) return bad("quant_act_q8: K must be a multiple of 512");
    if (kq::q8_act_bytes(M, K) > a8_.size() || kq::q8_act_scale_bytes(M, K) > a8s_.size()) {
        return bad("quant_act_q8: rows exceed the Q8_0 activation scratch");
    }
    return launch_err(kq::launch_quantize_act_q8_0(g_.stream(0).native_handle(), x, a8_.dev_ptr(), a8s_.dev_ptr(), M, K),
                      "q8 activation quantize");
}

Status Qwen4DFlashDrafter::linear_q8(const Q8Lin& w, uint32_t row0, uint32_t rows, void* out, uint32_t M) {
    if (M == 0u) return Status::Ok();
    if ((row0 % 16u) != 0u || (rows % 16u) != 0u || rows == 0u || uint64_t(row0) + rows > w.rows) {
        return bad("linear_q8: row range must be whole 16-row tiles inside the matrix");
    }
    const uint64_t groups = w.cols / k_dflash_q8::kQ8Group;
    const void*    wq     = static_cast<const uint8_t*>(w.w.dev_ptr()) + uint64_t(row0) * w.row_bytes();
    const void*    sq     = static_cast<const uint8_t*>(w.s.dev_ptr()) + uint64_t(row0) * groups * 2u;
    if (w.bits == 4u) {
        return launch_err(k_dflash_p29::launch_linear_q4_0_p29(g_.stream(0).native_handle(), a8_.dev_ptr(), a8s_.dev_ptr(), wq,
                                                               sq, out, M, rows, w.cols),
                          "q4 linear");
    }
    return launch_err(k_dflash_q8::launch_linear_q8_0(g_.stream(0).native_handle(), a8_.dev_ptr(), a8s_.dev_ptr(), wq, sq,
                                                      out, M, rows, w.cols),
                      "q8 linear");
}

Status Qwen4DFlashDrafter::swiglu_gu_q8(const Q8Lin& gu, void* mid, uint32_t M) {
    if (M == 0u) return Status::Ok();
    if ((gu.rows % 32u) != 0u) return bad("swiglu_gu_q8: gate|up matrix must have 2 * I rows, I % 16 == 0");
    if (gu.bits == 4u) {
        return launch_err(k_dflash_q8::launch_swiglu_gu_q4_0(g_.stream(0).native_handle(), a8_.dev_ptr(), a8s_.dev_ptr(),
                                                             gu.w.dev_ptr(), gu.s.dev_ptr(), mid, M, gu.rows / 2u, gu.cols),
                          "q4 gate|up|swiglu");
    }
    return launch_err(k_dflash_q8::launch_swiglu_gu_q8_0(g_.stream(0).native_handle(), a8_.dev_ptr(), a8s_.dev_ptr(),
                                                         gu.w.dev_ptr(), gu.s.dev_ptr(), mid, M, gu.rows / 2u, gu.cols),
                      "q8 gate|up|swiglu");
}

// ============================================================================
// ingest
// ============================================================================

Status Qwen4DFlashDrafter::ingest_rows(uint32_t slot, uint32_t pos0, uint32_t num_rows, uint32_t tap_row_offset,
                                       const Qwen4DFlashStepHint* next) {
    if (slot >= num_slots_) return bad("ingest_rows: slot out of range");
    if (num_rows == 0) return Status::Ok();
    if (pos0 > slots_[slot].kv_len) return bad("ingest_rows: pos0 > kv_len (hole in the draft KV)");
    const DeviceView taps = g_.dflash_taps_rank0();
    if (!taps.valid()) return bad("ingest_rows: no tap buffer");
    const uint32_t H = cfg_.hidden_size, nt = cfg_.num_taps;
    const uint64_t row_bytes = uint64_t(nt) * H * 2u;
    if (uint64_t(tap_row_offset) + num_rows > g_.max_tokens() ||
        (uint64_t(tap_row_offset) + num_rows) * row_bytes > taps.size) {
        return bad("ingest_rows: tap rows out of range");
    }
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;

    // Default ingest graph cache graphs only verify-sized ingests (1 + accepted <= max_k_ + 1) so prefill chunks do
    // not evict decode keys; when `MAGNETO_Q4_DFLASH_INGEST_SLOTLESS=1`, the 64-entry direct-indexed slotless cache
    // handles any chunk with `1 <= num_rows <= 64` (including short prefill chunks) with zero evictions.
    if (slotless_ingest_ && num_rows <= kMaxSlotlessIngestGraphs && num_rows <= ingest_rows_cap_ &&
        !g_.stream(0).is_capturing()) {
        if (!(st = ingest_graphed_slotless(slot, pos0, num_rows, tap_row_offset, next)).ok()) return st;
    } else if (use_ingest_graphs_ && num_rows <= max_k_ + 1u && num_rows <= ingest_rows_cap_ &&
               !g_.stream(0).is_capturing()) {
        if (!(st = ingest_graphed(slot, pos0, num_rows, tap_row_offset, next)).ok()) return st;
    } else {
        for (uint32_t off = 0; off < num_rows; off += ingest_rows_cap_) {
            const uint32_t chunk = std::min<uint32_t>(ingest_rows_cap_, num_rows - off);
            if (!(st = ingest_body(slot, pos0 + off, chunk, tap_row_offset + off, nullptr)).ok()) return st;
        }
    }
    slots_[slot].kv_len = pos0 + num_rows;
    ++stats_.ingests;
    stats_.ingested_rows += num_rows;
    // [P29W5] copy the rows this ingest wrote (at most one ring's worth: the last kKvRingCap) into both half rings.
    if (tp2_ready_) {
        const uint32_t n    = std::min<uint32_t>(num_rows, kKvRingCap);
        const uint32_t row0 = static_cast<uint32_t>((uint64_t(pos0) + num_rows - n) % kKvRingCap);
        if (!(st = tp2_mirror_p29w5(slot, row0, n)).ok()) return st;
    }
    return Status::Ok();
}

// fc -> hidden_norm -> per-layer K / V -> RoPE ring write for `chunk` tap rows [tap_row, +chunk) at positions
// [pos0, +chunk). Launches only (graph-capturable). `dsp` == nullptr: `pos0` is passed by value (eager path);
// otherwise the ring write reads the position from the fixed-address device step block (`d_step_ + 128`), so ONE
// captured graph replays correctly for every pos0 of its (slot, rows, tap_row) key (`pos0` is then ignored).
Status Qwen4DFlashDrafter::ingest_body(uint32_t slot, uint32_t pos0, uint32_t chunk, uint32_t tap_row, const void* dsp) {
    const DeviceView taps = g_.dflash_taps_rank0();
    const uint32_t   H = cfg_.hidden_size, nt = cfg_.num_taps;
    const uint64_t   row_bytes = uint64_t(nt) * H * 2u;
    void* hs = g_.stream(0).native_handle();
    const uint32_t kvd = cfg_.num_kv_heads * cfg_.head_dim;
    uint8_t* const slab = static_cast<uint8_t*>(kv_slab_.dev_ptr()) + uint64_t(slot) * slot_bytes_;
    Status st;

    const void* x = static_cast<const uint8_t*>(taps.dev_ptr) + uint64_t(tap_row) * row_bytes;
    if (q8_ && fc8_.valid()) {
        // `.fitq` source requantized to Q8_0 at load: fc -> h_ctx_ [chunk, H] BF16 (same output layout as lin()).
        if (!(st = quant_act_q8(x, chunk, fc8_.cols)).ok()) return st;
        if (!(st = linear_q8(fc8_, 0u, fc8_.rows, h_ctx_.dev_ptr(), chunk)).ok()) return st;
    } else if (!(st = lin(fc_, x, h_ctx_.dev_ptr(), chunk, false, H, 0)).ok()) {
        return st;
    }
    // [P16-W16] Q8_0: the in-place rmsnorm and the activation quantization of its output are ONE launch (bit-identical).
    const auto al16w = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const bool fing  = q8_ && q4_dflash_fuse_w16_enabled() && chunk != 0u && (H % 512u) == 0u &&
                      k_dflash_q8::q8_act_bytes(chunk, H) <= a8_.size() &&
                      k_dflash_q8::q8_act_scale_bytes(chunk, H) <= a8s_.size() && al16w(a8_.dev_ptr()) &&
                      (reinterpret_cast<uintptr_t>(a8s_.dev_ptr()) & 3u) == 0u;
    if (fing) {
        if (!(st = launch_err(k_dflash_q8::launch_dflash_rmsnorm_q8_w16(hs, h_ctx_.dev_ptr(), hidden_norm_.dev_ptr(),
                                                                        h_ctx_.dev_ptr(), a8_.dev_ptr(), a8s_.dev_ptr(),
                                                                        chunk, H, cfg_.rms_norm_eps),
                              "dflash ingest rmsnorm -> q8"))
                 .ok()) {
            return st;
        }
    } else {
        k_dflash::hip_launch_dflash_rmsnorm(hs, h_ctx_.dev_ptr(), hidden_norm_.dev_ptr(), h_ctx_.dev_ptr(), chunk, H, 0u,
                                            0u, 0u, cfg_.rms_norm_eps);
        // Q8_0: h_ctx_ is read-only from here on, so ONE activation quantization serves the k | v linear of every layer.
        if (q8_ && !(st = quant_act_q8(h_ctx_.dev_ptr(), chunk, H)).ok()) return st;
    }
    // [P22-W3] Fused all-layer ingest k|v projection + K-norm + NeoX RoPE + ring KV write.
    if (q8_ && q4_dflash_fuse_p22_enabled() && cfg_.num_layers >= 1u &&
        cfg_.num_layers <= k_dflash_p22::kP22MaxLayers &&
        k_dflash_p22::p22_qkv_rope_supported(chunk, H, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, kKvRingCap,
                                             layers_[0].qkv8.bits)) {
        const uint32_t qkv_n = (cfg_.num_q_heads + 2u * cfg_.num_kv_heads) * cfg_.head_dim;
        k_dflash_p22::IngestKvLayersP22 il{};
        bool ok = true;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const Layer& L = layers_[l];
            ok             = ok && L.qkv8.valid() && L.qkv8.bits == layers_[0].qkv8.bits && L.qkv8.cols == H &&
                 L.qkv8.rows == qkv_n;
            uint8_t* kring       = slab + uint64_t(l) * 2u * plane_bytes_;
            il.w_qkv[l]          = L.qkv8.w.dev_ptr();
            il.w_qkv_scales_f16[l] = L.qkv8.s.dev_ptr();
            il.k_norm_w_bf16[l]  = L.k_norm.dev_ptr();
            il.kv_k_ring[l]      = kring;
            il.kv_v_ring[l]      = kring + plane_bytes_;
        }
        if (ok) {
            return launch_err(k_dflash_p22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(
                                  hs, a8_.dev_ptr(), a8s_.dev_ptr(), layers_[0].qkv8.bits, il, cfg_.num_layers, chunk, H,
                                  cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, kKvRingCap, pos0,
                                  cfg_.rms_norm_eps, cfg_.rope_theta, dsp),
                              "dflash ingest kv + k_rope + ring, all layers (p22)");
        }
    }
    // [P19-W3] MAGNETO_Q4_DF_FUSE_P19: every layer's k | v lands in its own [chunk, 2 * kvd] slice of kv_ingest_, then ONE
    // launch does all layers' K-norm + RoPE + ring write (bit-identical to the per-layer core launches). The knob is read
    // once (create sized kv_ingest_ for it); the size check keeps a test override that flips it ON afterwards on the
    // per-layer path.
    const uint64_t slice_elems = uint64_t(chunk) * 2u * kvd;
    const bool     fr = fuse_p19_ && q4_dflash_fuse_p19_enabled() && cfg_.num_layers <= k_dflash_p19::kMaxLayersP19 &&
                    kv_ingest_.size() >= slice_elems * 2u * cfg_.num_layers;
    k_dflash_p19::KvRopeLayersP19 fl{};
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const Layer& L = layers_[l];
        void* const kvo = static_cast<uint8_t*>(kv_ingest_.dev_ptr()) + (fr ? uint64_t(l) * slice_elems * 2u : 0u);
        // h_ctx_ is read-only from here on (only kv_ingest_ / the ring are written), so the previous layer's v_proj
        // quantization of the same rows is still in the a8 scratch: reuse it when the input rotation matches.
        if (q8_) {
            // k | v = rows [q_dim, q_dim + 2 * kv_dim) of the stacked q|k|v matrix -> [chunk, kv_dim | kv_dim].
            if (!(st = linear_q8(L.qkv8, cfg_.num_q_heads * cfg_.head_dim, 2u * kvd, kvo, chunk)).ok()) return st;
        } else if (bf16_weights_) {
            // BF16: k | v are rows [q_dim, q_dim + 2 * kv_dim) of the layer's stacked q|k|v matrix -> ONE launch writes
            // the same [chunk, kv_dim | kv_dim] layout the two FITQ launches below produce.
            k_dflash::hip_launch_dflash_linear_bf16(hs, h_ctx_.dev_ptr(), L.qkv_bf16.dev_ptr(), kvo, chunk,
                                                    2u * kvd, H, cfg_.num_q_heads * cfg_.head_dim, false);
        } else if (L.fuse_mode == 2u) {
            // [P17-W3] k | v row-concatenated FITQ matrix: ONE launch writes the same [chunk, kvd | kvd] layout as the two below
            // (column n depends only on weight row n). `prev_k` = previous layer's v: same x / rot_in / sign_ptr => a8 reuse.
            const FLin* prev_kv = (l == 0u) ? nullptr : &layers_[l - 1u].v;
            if (!(st = lin(L.kv_f, h_ctx_.dev_ptr(), kvo, chunk, false, 2u * kvd, 0, prev_kv)).ok()) return st;
        } else {
            const FLin* prev_k = (l == 0u) ? nullptr : &layers_[l - 1u].v;
            if (!(st = lin(L.k, h_ctx_.dev_ptr(), kvo, chunk, false, 2u * kvd, 0, prev_k)).ok()) return st;
            if (!(st = lin(L.v, h_ctx_.dev_ptr(), kvo, chunk, false, 2u * kvd, kvd, &L.k)).ok()) return st;
        }
        uint8_t* kring = slab + uint64_t(l) * 2u * plane_bytes_;
        if (fr) {
            fl.k_norm[l] = L.k_norm.dev_ptr();
            fl.k_ring[l] = kring;
            fl.v_ring[l] = kring + plane_bytes_;
            continue;
        }
        k_dflash::hip_launch_dflash_qk_rope_write_ring(
            hs, kvo, L.q_norm.dev_ptr(), L.k_norm.dev_ptr(), nullptr, kring, kring + plane_bytes_, chunk,
            pos0, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, kKvRingCap,
            /*has_q=*/false, cfg_.rms_norm_eps, cfg_.rope_theta, dsp);
    }
    if (fr) {
        return launch_err(k_dflash_p19::launch_dflash_kv_rope_ring_layers_p19(
                              hs, kv_ingest_.dev_ptr(), slice_elems, fl, cfg_.num_layers, chunk, pos0, cfg_.num_kv_heads,
                              cfg_.head_dim, kKvRingCap, cfg_.rms_norm_eps, cfg_.rope_theta, dsp),
                          "dflash ingest kv rope ring (p19 fused)");
    }
    return Status::Ok();
}

// Single-chunk ingest through a per-(slot, rows, tap_row) HipGraph on rank 0 (same warm-then-capture protocol as
// run_block). One async H2D writes pos0 into `d_step_ + 128` right before the replay (stream order keeps back-to-back
// ingests of several slots exact). Bit-identical to the eager path (same kernels / args; only pos0's source differs).
// [P15-W3] With a `next` hint the SAME H2D (192 B instead of 64 B) also rewrites d_step_[0, 128) with the step block of
// the slot's next proposal, and `staged_step_` records it so `run_block` can skip its own H2D on an exact match. Safe:
// every reader of d_step_[0, 128) (block body, selector) runs on this stream after this copy, and any proposal whose
// (anchor, anchor_pos) differ re-uploads first. The ingest graph itself only reads d_step_[128, 192).
Status Qwen4DFlashDrafter::ingest_graphed(uint32_t slot, uint32_t pos0, uint32_t rows, uint32_t tap_row,
                                          const Qwen4DFlashStepHint* next) {
    HipStream& s0 = g_.stream(0);
    const uint64_t pin_off = kPinIng + uint64_t(ing_ring_++ % kPinIngSlots) * kPinIngSlotBytes;
    uint8_t* const pin_blk = static_cast<uint8_t*>(pin_.host_ptr()) + pin_off;  // mirrors d_step_[0, 192)
    k_dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos = pos0;
    std::memcpy(pin_blk + kStepBytes, &sp, sizeof(sp));
    // (`ingest_rows` only takes this path outside a capture; the explicit check keeps the mirror sound regardless.)
    const bool stage = next != nullptr && next->anchor >= 0 && static_cast<uint32_t>(next->anchor) < cfg_.vocab_size &&
                       !s0.is_capturing();
    Status     st;
    if (stage) {
        fill_step_block(pin_blk, next->anchor, next->anchor_pos);
        staged_step_.valid = false;
        st = s0.upload_async(pin_.view(pin_off, kStepDevBytes), d_step_.view(0, kStepDevBytes), kStepDevBytes);
        if (st.ok()) staged_step_ = StagedStep{true, next->anchor, next->anchor_pos};
    } else {
        st = s0.upload_async(pin_.view(pin_off + kStepBytes, kIngStepBytes), d_step_.view(kStepBytes, kIngStepBytes),
                             kIngStepBytes);
    }
    if (!st.ok()) return st;

    const void* dsp = static_cast<const uint8_t*>(d_step_.dev_ptr()) + kStepBytes;
    auto eager = [&]() -> Status {
        Status es = ingest_body(slot, pos0, rows, tap_row, dsp);
        if (es.ok()) ++stats_.ingest_eager_runs;
        return es;
    };

    const IngestGraphKey key{slot, rows, tap_row};
    IngestGraphEntry*    ent = nullptr;
    for (IngestGraphEntry& e : ingest_graphs_) {
        if (e.key == key) { ent = &e; break; }
    }
    if (ent != nullptr && ent->exec && ent->exec->valid()) {
        if (!(st = s0.launch_graph(*ent->exec)).ok()) return st;
        ++stats_.ingest_graph_launches;
        return Status::Ok();
    }
    if (ent == nullptr) {
        // Never evict: destroying an exec whose launch may still be in flight (ingests are issued back-to-back on s0
        // without a sync) is unsafe, and eviction would make a full cache thrash captures. Full => this key stays eager.
        if (ingest_graphs_.size() >= kMaxIngestGraphs) return eager();
        ingest_graphs_.push_back(IngestGraphEntry{});
        ent = &ingest_graphs_.back();
        ent->key = key;
    }
    const uint32_t warm = std::max<uint32_t>(1u, g_.options().graph_warmup_steps);
    if (ent->disabled) return eager();
    if (ent->seen < warm) {
        ++ent->seen;
        return eager();
    }

    std::unique_ptr<HipGraphExec> exec;
    Status cs = s0.begin_capture();
    if (cs.ok()) {
        const Status bs = ingest_body(slot, pos0, rows, tap_row, dsp);
        const Status es = s0.end_capture(&exec);  // always end a begun capture, even if the body failed
        cs = !bs.ok() ? bs : es;
        if (cs.ok() && (!exec || !exec->valid())) cs = Status::Err(ErrorCode::BackendError, "invalid graph exec");
    }
    if (!cs.ok()) {
        ++stats_.ingest_graph_capture_failures;
        ent->disabled = true;
        ent->exec.reset();
        return eager();  // nothing executed during capture: run this ingest eagerly (and every later one of this key)
    }
    ++stats_.ingest_graph_captures;
    ent->exec = std::move(exec);
    if (!(st = s0.launch_graph(*ent->exec)).ok()) return st;
    ++stats_.ingest_graph_launches;
    return Status::Ok();
}

// Slot-independent ingest body (graph-capturable): reads `slot`, `pos0`, `tap_row` strictly from `d_slotless_ing_args_`,
// so a single captured graph per width `rows in [1..64]` serves EVERY slot and EVERY tap offset with zero evictions.
Status Qwen4DFlashDrafter::ingest_body_slotless(uint32_t rows) {
    const uint32_t H          = cfg_.hidden_size;
    const uint32_t nt         = cfg_.num_taps;
    const uint32_t tap_row_u16 = nt * H;
    const uint32_t kvd        = cfg_.num_kv_heads * cfg_.head_dim;
    void*          hs         = g_.stream(0).native_handle();
    Status         st;

    if (!(st = launch_err(k_dflash_subframe::launch_dflash_slotless_gather_taps(
                              hs, d_slotless_ing_args_.dev_ptr(), d_slotless_taps_.dev_ptr(), rows, tap_row_u16),
                          "dflash slotless gather taps"))
             .ok()) {
        return st;
    }

    const void* x = d_slotless_taps_.dev_ptr();
    if (q8_ && fc8_.valid()) {
        if (!(st = quant_act_q8(x, rows, fc8_.cols)).ok()) return st;
        if (!(st = linear_q8(fc8_, 0u, fc8_.rows, h_ctx_.dev_ptr(), rows)).ok()) return st;
    } else if (!(st = lin(fc_, x, h_ctx_.dev_ptr(), rows, false, H, 0)).ok()) {
        return st;
    }

    const auto al16w = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const bool fing  = q8_ && q4_dflash_fuse_w16_enabled() && rows != 0u && (H % 512u) == 0u &&
                      k_dflash_q8::q8_act_bytes(rows, H) <= a8_.size() &&
                      k_dflash_q8::q8_act_scale_bytes(rows, H) <= a8s_.size() && al16w(a8_.dev_ptr()) &&
                      (reinterpret_cast<uintptr_t>(a8s_.dev_ptr()) & 3u) == 0u;
    if (fing) {
        if (!(st = launch_err(k_dflash_q8::launch_dflash_rmsnorm_q8_w16(hs, h_ctx_.dev_ptr(), hidden_norm_.dev_ptr(),
                                                                        h_ctx_.dev_ptr(), a8_.dev_ptr(), a8s_.dev_ptr(),
                                                                        rows, H, cfg_.rms_norm_eps),
                              "dflash slotless ingest rmsnorm -> q8"))
                 .ok()) {
            return st;
        }
    } else {
        k_dflash::hip_launch_dflash_rmsnorm(hs, h_ctx_.dev_ptr(), hidden_norm_.dev_ptr(), h_ctx_.dev_ptr(), rows, H, 0u,
                                            0u, 0u, cfg_.rms_norm_eps);
        if (q8_ && !(st = quant_act_q8(h_ctx_.dev_ptr(), rows, H)).ok()) return st;
    }

    const uint64_t                         slice_elems = uint64_t(rows) * 2u * kvd;
    k_dflash_subframe::DFlashSlotlessKNormPtrs kn{};
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        const Layer& L   = layers_[l];
        void* const  kvo = static_cast<uint8_t*>(kv_ingest_.dev_ptr()) + uint64_t(l) * slice_elems * 2u;
        if (q8_) {
            if (!(st = linear_q8(L.qkv8, cfg_.num_q_heads * cfg_.head_dim, 2u * kvd, kvo, rows)).ok()) return st;
        } else if (bf16_weights_) {
            k_dflash::hip_launch_dflash_linear_bf16(hs, h_ctx_.dev_ptr(), L.qkv_bf16.dev_ptr(), kvo, rows, 2u * kvd, H,
                                                    cfg_.num_q_heads * cfg_.head_dim, false);
        } else if (L.fuse_mode == 2u) {
            const FLin* prev_kv = (l == 0u) ? nullptr : &layers_[l - 1u].v;
            if (!(st = lin(L.kv_f, h_ctx_.dev_ptr(), kvo, rows, false, 2u * kvd, 0, prev_kv)).ok()) return st;
        } else {
            const FLin* prev_k = (l == 0u) ? nullptr : &layers_[l - 1u].v;
            if (!(st = lin(L.k, h_ctx_.dev_ptr(), kvo, rows, false, 2u * kvd, 0, prev_k)).ok()) return st;
            if (!(st = lin(L.v, h_ctx_.dev_ptr(), kvo, rows, false, 2u * kvd, kvd, &L.k)).ok()) return st;
        }
        kn.k_norm[l] = L.k_norm.dev_ptr();
    }

    return launch_err(k_dflash_subframe::launch_dflash_slotless_kv_rope_ring_layers(
                          hs, kv_ingest_.dev_ptr(), slice_elems, kn, cfg_.num_layers, rows, cfg_.num_kv_heads,
                          cfg_.head_dim, kKvRingCap, cfg_.rms_norm_eps, cfg_.rope_theta,
                          d_slotless_ing_args_.dev_ptr()),
                      "dflash slotless ingest kv rope ring");
}

// 64-entry direct-indexed width-keyed slotless ingest graph cache (`MAGNETO_Q4_DFLASH_INGEST_SLOTLESS=1`).
Status Qwen4DFlashDrafter::ingest_graphed_slotless(uint32_t slot, uint32_t pos0, uint32_t rows, uint32_t tap_row,
                                                   const Qwen4DFlashStepHint* next) {
    const uint32_t idx = k_dflash_subframe::slotless_ingest_cache_index(rows);
    if (idx >= kMaxSlotlessIngestGraphs) {
        return ingest_graphed(slot, pos0, rows, tap_row, next);
    }

    HipStream& s0 = g_.stream(0);
    const uint64_t arg_sz   = sizeof(k_dflash_subframe::DFlashSlotlessIngestArgsDev);
    const uint64_t ring_off = uint64_t(slotless_ing_ring_++ % kPinIngSlots) * arg_sz;
    k_dflash_subframe::DFlashSlotlessIngestArgsDev args{};
    args.tap_base_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_.dflash_taps_rank0().dev_ptr));
    args.kv_slab_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv_slab_.dev_ptr()));
    args.slot_bytes   = slot_bytes_;
    args.plane_bytes  = plane_bytes_;
    args.slot         = slot;
    args.pos0         = pos0;
    args.tap_row      = tap_row;
    args.rows         = rows;
    args.num_layers   = cfg_.num_layers;
    std::memcpy(static_cast<uint8_t*>(pin_slotless_ing_.host_ptr()) + ring_off, &args, arg_sz);
    Status st = s0.upload_async(pin_slotless_ing_.view(ring_off, arg_sz), d_slotless_ing_args_.view(0, arg_sz), arg_sz);
    if (!st.ok()) return st;

    // Preserve step-block staging hint if provided (same stream order as `ingest_graphed`).
    if (next != nullptr && next->anchor >= 0 && static_cast<uint32_t>(next->anchor) < cfg_.vocab_size &&
        !s0.is_capturing()) {
        const uint64_t pin_off = kPinIng + uint64_t(ing_ring_++ % kPinIngSlots) * kPinIngSlotBytes;
        uint8_t* const pin_blk = static_cast<uint8_t*>(pin_.host_ptr()) + pin_off;
        fill_step_block(pin_blk, next->anchor, next->anchor_pos);
        staged_step_.valid = false;
        st = s0.upload_async(pin_.view(pin_off, kStepBytes), d_step_.view(0, kStepBytes), kStepBytes);
        if (!st.ok()) return st;
        staged_step_ = StagedStep{true, next->anchor, next->anchor_pos};
    }

    auto eager = [&]() -> Status {
        Status es = ingest_body_slotless(rows);
        if (es.ok()) ++stats_.ingest_eager_runs;
        return es;
    };

    SlotlessIngestGraphEntry& ent = slotless_ingest_graphs_[idx];
    if (ent.exec && ent.exec->valid()) {
        if (!(st = s0.launch_graph(*ent.exec)).ok()) return st;
        ++stats_.ingest_graph_launches;
        return Status::Ok();
    }
    const uint32_t warm = std::max<uint32_t>(1u, g_.options().graph_warmup_steps);
    if (ent.disabled) return eager();
    if (ent.seen < warm) {
        ++ent.seen;
        return eager();
    }

    std::unique_ptr<HipGraphExec> exec;
    Status cs = s0.begin_capture();
    if (cs.ok()) {
        const Status bs = ingest_body_slotless(rows);
        const Status es = s0.end_capture(&exec);
        cs = !bs.ok() ? bs : es;
        if (cs.ok() && (!exec || !exec->valid())) cs = Status::Err(ErrorCode::BackendError, "invalid slotless ingest graph exec");
    }
    if (!cs.ok()) {
        ++stats_.ingest_graph_capture_failures;
        ent.disabled = true;
        ent.exec.reset();
        return eager();
    }
    ++stats_.ingest_graph_captures;
    ent.exec = std::move(exec);
    if (!(st = s0.launch_graph(*ent.exec)).ok()) return st;
    ++stats_.ingest_graph_launches;
    return Status::Ok();
}

void Qwen4DFlashDrafter::fill_step_block(uint8_t* dst, int32_t anchor, uint32_t anchor_pos) const noexcept {
    const uint32_t B = cfg_.block_size;
    k_dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos   = anchor_pos;
    sp.valid_pos_lo = 0u;
    sp.anchor_tok   = anchor;
    std::memcpy(dst, &sp, sizeof(sp));
    // Block ids go straight into the pinned block (no stack copy); only the unused tail past B ids is cleared, so the
    // whole 128 B block is deterministic without a full memset + overwrite.
    const int32_t  mask = static_cast<int32_t>(cfg_.mask_token_id);
    uint8_t* const idp  = dst + kStepIdsOff;
    std::memcpy(idp, &anchor, sizeof(anchor));
    for (uint32_t i = 1; i < B; ++i) std::memcpy(idp + uint64_t(i) * 4u, &mask, sizeof(mask));
    std::memset(idp + uint64_t(B) * 4u, 0, kStepBytes - kStepIdsOff - uint64_t(B) * 4u);
}

Status Qwen4DFlashDrafter::ingest(HipStream& /*stream*/, const DrafterIngest& in) {
    if (!in.slot.valid()) return bad("ingest: invalid slot");
    if (in.taps.valid() && in.taps.dev_ptr != g_.dflash_taps_rank0().dev_ptr) {
        return err(ErrorCode::Unsupported, "ingest: taps must be Qwen4Graph::dflash_taps_rank0()");
    }
    return ingest_rows(in.slot.slot_index, in.pos0, in.num_commit, in.tap_row_offset);
}

// ============================================================================
// propose
// ============================================================================

uint32_t Qwen4DFlashDrafter::block_splits(uint32_t anchor_pos) const noexcept {
    if (tp2_run_ && tp2_) return tp2_block_splits(anchor_pos);  // [P29W5] the sharded body's per-rank heads
    const uint32_t B      = cfg_.block_size;
    const uint32_t win_lo = anchor_pos > (cfg_.sliding_window - 1u) ? anchor_pos - (cfg_.sliding_window - 1u) : 0u;
    const uint32_t tot_k  = (anchor_pos + B) - win_lo;
    return k_dflash::dflash_choose_attn_splits(tot_k, B,
                                               cfg_.num_kv_heads * ((cfg_.num_q_heads / cfg_.num_kv_heads + 3u) >> 2u));
}

// [P29W5] Same bucketed selector over the per-rank heads (nq / 2 q heads, nkv / 2 kv heads: same GQA ratio).
uint32_t Qwen4DFlashDrafter::tp2_block_splits(uint32_t anchor_pos) const noexcept {
    const uint32_t B      = cfg_.block_size;
    const uint32_t nq     = tp2_ ? tp2_->nq : cfg_.num_q_heads;
    const uint32_t nkv    = tp2_ ? tp2_->nkv : cfg_.num_kv_heads;
    const uint32_t win_lo = anchor_pos > (cfg_.sliding_window - 1u) ? anchor_pos - (cfg_.sliding_window - 1u) : 0u;
    const uint32_t tot_k  = (anchor_pos + B) - win_lo;
    return k_dflash::dflash_choose_attn_splits(tot_k, B, nkv * ((nq / nkv + 3u) >> 2u));
}

Status Qwen4DFlashDrafter::run_block(uint32_t slot, int32_t anchor, uint32_t anchor_pos, bool full, bool ignore_eos,
                                     uint32_t cut_q, uint32_t chain, uint32_t probe_q, bool greedy_ok) {
    HipStream& s0 = g_.stream(0);
    const uint32_t v_short = std::min<uint32_t>(kCommonVocabIds, cfg_.vocab_size);
    short_vocab_run_ = short_vocab_req_ && qwen4_df_short_vocab_enabled() &&
                       v_short < cfg_.vocab_size && g_.short_vocab_head_supported(v_short);
    // [P29W5] ONE sharded-body decision per proposal (body, splits, graph key and head all read tp2_run_): paired full proposals
    // (TP == 2 + P2P head; never the TP == 1-only P19 chain) while the resources are up and the knob (or its override) is on.
    // Short-vocab head runs rank-0-only (skipping rank 1 & P2P head exchange), so disable tp2_run_ when short_vocab_run_ is active.
    tp2_run_ = !short_vocab_run_ && full && tp_ == 2u && chain != 1u && tp2_ready_ && tp2_ != nullptr && p2p_ &&
               qwen4_df_tp2_body_allowed_p32(qwen4_df_tp2_body_p29w5_enabled(), tp2_fitq_q4_, tp2_fitq_q4_ ? 4u : 8u,
                                             /*target_exl3=*/false, qwen4_df_tp2_body_fitq_p30w2_enabled(),
                                             qwen4_df_tp2_body_fitq_p31_enabled(),
                                             /*p32_f32_ar=*/qwen4_df_tp2_f32_ar_p32_enabled(), /*f32_ar_usable=*/tp2_f32ar_);  // [P32]
    // [P29W2] ONE head-variant decision per proposal: the body below and the graph key both read head_p29w2_.
    head_p29w2_ = (full && !short_vocab_run_) ? pick_head_p29w2(pack_k_, cut_q, chain == 0u && probe_q == 0u && greedy_ok)
                                              : kQ4DfHeadLegacyP29W2;
    // [P19-W3] chained proposals exist only on the TP == 1 full path (callers guarantee it; never paired).
    if (chain == 1u && !(full && chain2_ && tp_ == 1u && pack_k_ > single_round_k())) {
        return bad("run_block: chained proposal outside the TP == 1 greedy full path");
    }
    // [P23-W3] the gated Round 2 (pack_k_ = k2 <= k1) and the Round-1 probe (pack_k_ = k1) exist only on the greedy full path.
    if (chain == 2u && !(full && chain2_p23_ && pack_k_ >= 1u && pack_k_ <= single_round_k() &&
                         single_round_k() + pack_k_ <= kMaxDraftTokens)) {
        return bad("run_block: gated Round 2 outside the greedy full path");
    }
    if (chain > 2u || (probe_q != 0u && !(full && chain == 0u && chain2_p23_ && pack_k_ == single_round_k()))) {
        return bad("run_block: bad chain mode / confidence probe");
    }

    // ONE async H2D of the fixed-address step block: DFlashStepParamsDev (anchor_pos, valid_pos_lo = 0) followed by
    // the block ids [anchor, mask x (B - 1)]. Rotating pinned slot so a host write never races a pending copy.
    // [P15-W3] Skipped when the preceding graphed ingest already staged exactly this (anchor, anchor_pos) block: the
    // content is a pure function of those two values, so the device block is byte-identical either way.
    // Under an outer stream capture the copy is only RECORDED (never executed now), so it can neither be folded against
    // nor leave a valid mirror behind.
    // [P23-W3] The gated Round 2 (chain == 2) uploads NOTHING: it must read Round 1's still-resident d_step_ (prep kernel) and
    // writes its own d_step_r2_ on device; the staged mirror stays valid (d_step_[0, 128) is not touched).
    Status     st        = Status::Ok();
    const bool capturing = s0.is_capturing();
    const bool upload = chain != 2u;
    if (upload && !capturing && !g_.embed_host_enabled() && staged_step_.valid && staged_step_.anchor == anchor && staged_step_.anchor_pos == anchor_pos) {
        ++stats_.step_uploads_folded;
    } else if (upload) {
        const uint32_t slot_idx = step_ring_++ % kPinStepSlots;
        const uint64_t pin_off  = kPinStep + uint64_t(slot_idx) * kStepBytes;
        uint8_t* const pin_blk  = static_cast<uint8_t*>(pin_.host_ptr()) + pin_off;
        fill_step_block(pin_blk, anchor, anchor_pos);
        staged_step_.valid = false;
        st = s0.upload_async(pin_.view(pin_off, kStepBytes), d_step_.view(0, kStepBytes), kStepBytes);
        if (!st.ok()) return st;
        if (g_.embed_host_enabled()) {
            const uint32_t B = cfg_.block_size, H = cfg_.hidden_size;
            const uint64_t eb = uint64_t(B) * H * 2u;
            std::array<int32_t, kMaxBlock> blk_ids{};
            blk_ids[0] = anchor;
            for (uint32_t i = 1u; i < B; ++i) blk_ids[i] = static_cast<int32_t>(cfg_.mask_token_id);
            const uint64_t eoff = uint64_t(slot_idx) * eb;
            g_.gather_embed_host_rows(std::span<const int32_t>(blk_ids.data(), B),
                                      reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(pin_embed_.host_ptr()) + eoff));
            st = s0.upload_async(pin_embed_.view(eoff, eb), d_embed_in_.view(0, eb), eb);
            if (!st.ok()) return st;
        }
        if (!capturing) staged_step_ = StagedStep{true, anchor, anchor_pos};
    }
    // [P29W5] rank 1's own step params (it never embeds: only anchor_pos / valid_pos_lo are read), host-known for both the plain
    // block (anchor_pos) and the gated Round 2 (anchor_pos + k1, whatever its device-decided anchor id). Stream-ordered before g1 /
    // rank 1's eager body on rank 1's stream.
    if (tp2_run_) {
        st = tp2_upload_step1_p29w5(chain == 2u ? anchor_pos + single_round_k() : anchor_pos);
        if (!st.ok()) return st;
    }

    // Same bucketed selector as the eager kernel-side choice (valid_pos_lo = 0 => ctx_lo = win_lo); with device step
    // params the attention launcher takes `splits` verbatim, so it is part of the graph key.
    // [P23-W3] chain == 2: the block runs at anchor_pos + k1, so `splits` is Round 2's (== the P19 chain's splits2).
    const uint32_t splits = chain == 2u ? block_splits(anchor_pos + single_round_k()) : block_splits(anchor_pos);
    // [P19-W3] Round 2 sits at anchor_pos + (B - 1) whatever Round 1 drafts (only its ANCHOR id is device-decided), so its
    // splits are host-known too and join the key.
    const uint32_t splits2 = chain == 1u ? block_splits(anchor_pos + single_round_k()) : 0u;

    // `full`: the whole greedy proposal (TP == 1, short-vocab rank-0, or [P14-W3] TP == 2 with the P2P head = `paired`).
    const bool paired = full && tp_ == 2u && !short_vocab_run_;
    auto body = [&]() -> Status {
        if (chain == 1u) return chain2_body(slot, anchor_pos, splits, splits2, ignore_eos, cut_q);
        if (chain == 2u) return r2_body(slot, anchor_pos, splits, ignore_eos, cut_q);
        if (!full) return block_body(slot, anchor_pos, splits, d_step_.dev_ptr(), pack_k_);
        Status bs = proposal_body(slot, anchor_pos, splits, ignore_eos, cut_q);
        // [P23-W3] the probe only READS Round 1's candidates (rank 0; proposal_body left device 0 current).
        if (bs.ok() && probe_q != 0u) launch_probe(pack_k_, anchor_pos, ignore_eos, static_cast<float>(probe_q - 1u) * kCutStep);
        return bs;
    };
    auto eager = [&]() -> Status {
        Status es = body();
        if (es.ok()) ++stats_.block_eager_runs;
        return es;
    };
    if (!use_block_graphs_ || s0.is_capturing() || (paired && g_.stream(1).is_capturing())) return eager();

    // Rank 0 first, then (paired) rank 1. Both halves are always launched back-to-back with no host sync in between;
    // the SYSTEM-scope epoch flags are the only cross-rank ordering.
    // [P21-W4] Deliberately NOT moved to the concurrent rank-1 launcher (`qwen4_tp2_launch_graph_pair`, used for the target's
    // paired decode / verify / MTP graphs): (1) rank 1's half OPENS with `k_dflash_p2p_wait_flag` on the hidden-row push, which
    // rank 0 only posts after its whole 5-layer block body + selector projection (hundreds of us of GPU time), so submitting g1
    // ~one g0-launch later is never on the critical path (unlike the target graphs, whose layer-0 AllReduce needs both ranks at
    // once); (2) `p2p_replay_recover` covers exactly "g0 queued, g1 failed to launch" — a concurrent submission would add the
    // mirror case "g1 queued (spinning on a hidden epoch), g0 failed" with no recovery. The P2P head itself runs inside g0 / g1.
    // [P29W6] Under the sharded body (tp2_run_) reason (1) no longer holds: rank 1's half opens with the BLOCK-INPUT AllReduce
    // (tp2_body_p29w5: rank 0 embeds, rank 1 contributes zeros), which needs both ranks at once. Inspection of the p29w5_df_lru skew
    // (rank 1's first k_p2p_allreduce_2rank spins 152-245 us, rank 0's 7.6 us; rank 1 still waits 82.6 us at the next AllReduce):
    //   * "AR #0" is this block-input AllReduce, not o_proj's: it is g1's FIRST kernel (rank 1 spins from the instant g1 starts),
    //     while in g0 it follows one tiny embed lookup, and g0 is submitted BEFORE g1. The only drafter work ahead of AR #0 is
    //     rank 0: [step-block H2D unless folded] + embed, rank 1: [64 B step H2D], so the drafter's own launch order cannot make
    //     rank 0 ~230 us late. Rank 1 can also not run ahead of a preceding ingest: tp2_mirror_p29w5 makes s1 wait on ev_extract,
    //     recorded on s0 AFTER the rank-0 ingest + mirror extraction. The lag is therefore device-0 work queued between that event
    //     and g0 without a rank-1 counterpart (a rank-0-only epilogue of the previous target step / previous proposal head enqueued
    //     without a host drain of s0) or device-0 contention from another queue.
    //   * The 82.6 us at the NEXT AllReduce points the same way: after AR #0 both ranks run identical-shape work (rmsnorm, conv,
    //     q|k|v + RoPE, attention over nq / 2 heads, o_proj partial), so rank 0 losing another 82.6 us means device 0 was not running
    //     g0 at full speed (concurrent dispatches on another device-0 queue: target / transfer stream / SDMA), not a drafter order.
    //   No launch-order change is made here: the AllReduce count / order is the cross-rank protocol (n_ar = 1 + 2 L) and the paired
    //   replay order is what p2p_replay_recover is built for. Follow-up check (rocprofv3, all queues of agent 0): list every device-0
    //   dispatch / copy between rank 1's AR #0 start and rank 0's AR #0 start, and any non-drafter kernel overlapping AR #0 .. AR #1.
    //   The P29W6 fusions shorten rank 0's (critical) path regardless: 9 AllReduce + res_norm pairs -> 9 launches, TP == 2 SwiGLU on
    //   the P29 kernel.
    auto replay = [&](const BlockGraphEntry& e) -> Status {
        // [P16-W11] Single-device replay: `propose_tokens` / `ingest_rows` already made device 0 current and nothing since
        // switched it (only the paired path does), so the redundant `hipSetDevice` is skipped.
        Status ls = (!paired && dflash_w11_enabled()) ? Status::Ok() : g_.device(0).set_current();
        if (ls.ok()) ls = s0.launch_graph(*e.exec);
        if (ls.ok() && paired) {
            ls = g_.device(1).set_current();
            const bool r1_launched = ls.ok() && (ls = g_.stream(1).launch_graph(*e.exec1)).ok();
            if (!r1_launched) {
                // [P14-W3b] rank 0's half is queued ALONE: it pushes the hidden rows and then waits for a rank-1 top-16
                // epoch that would never come (unbounded spin with p2p_spin_limit == 0). Feed it on rank 1 first.
                if (!p2p_replay_recover().ok()) p2p_orphan_wait_ = true;
            }
            const Status d0 = g_.device(0).set_current();
            if (ls.ok()) ls = d0;
            if (!ls.ok()) (void)p2p_fail(ls);  // P2P off from now on (the recovered epochs are balanced, but be safe)
        }
        if (ls.ok()) ++stats_.block_graph_launches;
        return ls;
    };

    // Single-device graph on rank 0 (full == 0 / 1), or a PAIR g0 / g1 (full == 2). Key: everything the body bakes in by
    // value that can change between proposals — slot (KV ring addresses), attention splits (grid), pack_k (final-norm
    // rows / selector depth) and, for the full proposal, the selector's ignore_eos flag and quantized confidence cut.
    // [P23-W3] + the chain mode (2 = gated Round 2) and the Round-1 probe's tau quanta (+1).
    const BlockGraphKey key{slot,
                            splits,
                            pack_k_,
                            full && ignore_eos ? 1u : 0u,
                            full ? cut_q : 0u,
                            full ? (paired ? 2u : 1u) : 0u,
                            chain,
                            splits2,
                            probe_q,
                            head_p29w2_,
                            tp2_run_ ? 1u : 0u,
                            short_vocab_run_ ? 1u : 0u};
    BlockGraphEntry* ent = nullptr;
    for (BlockGraphEntry& e : block_graphs_) {
        if (e.key == key) { ent = &e; break; }
    }
    if (ent != nullptr && ent->exec && ent->exec->valid() && (!paired || (ent->exec1 && ent->exec1->valid()))) {
        return replay(*ent);
    }
    if (ent == nullptr) {
        if (block_graphs_.size() >= kMaxBlockGraphs) {
            // Oldest key out. A paired entry's rank-1 half may still be retiring (rank 0's last download only proves that
            // rank 1's final push landed), so drain rank 1 before destroying it.
            if (block_graphs_.front().exec1) {
                if (!(st = g_.device(1).set_current()).ok()) return st;
                if (!(st = g_.stream(1).synchronize()).ok()) return st;
                if (!(st = g_.device(0).set_current()).ok()) return st;
            }
            // [P17-W2] An enqueued-but-uncollected proposal may still be executing the oldest exec: drain before destroying it.
            if (pend_n_ > 0u && !(st = s0.synchronize()).ok()) return st;
            block_graphs_.erase(block_graphs_.begin());
        }
        block_graphs_.push_back(BlockGraphEntry{});
        ent = &block_graphs_.back();
        ent->key = key;
    }
    // Warm the shape eagerly first (same protocol as Qwen4Graph: graph_warmup_steps eager runs, then capture).
    const uint32_t warm = std::max<uint32_t>(1u, g_.options().graph_warmup_steps);
    if (ent->disabled) return eager();
    if (ent->seen < warm) {
        ++ent->seen;
        return eager();
    }

    // Capture (paired: interleaved submission on both streams; nothing executes, so the P2P spin-waits cannot hang).
    std::unique_ptr<HipGraphExec> exec, exec1;
    bool   begun1 = false;
    Status cs     = s0.begin_capture();
    const bool begun0 = cs.ok();
    if (cs.ok() && paired) {
        cs = g_.device(1).set_current();
        if (cs.ok()) cs = g_.stream(1).begin_capture();
        begun1 = cs.ok();
        const Status d0 = g_.device(0).set_current();
        if (cs.ok()) cs = d0;
    }
    if (cs.ok()) cs = body();
    // Always end every begun capture, even if the body failed.
    if (begun0) {
        (void)g_.device(0).set_current();
        const Status es = s0.end_capture(&exec);
        if (cs.ok()) cs = es;
        if (cs.ok() && (!exec || !exec->valid())) cs = Status::Err(ErrorCode::BackendError, "invalid graph exec");
    }
    if (begun1) {
        (void)g_.device(1).set_current();
        const Status es = g_.stream(1).end_capture(&exec1);
        if (cs.ok()) cs = es;
        if (cs.ok() && (!exec1 || !exec1->valid())) cs = Status::Err(ErrorCode::BackendError, "invalid rank-1 graph exec");
    }
    if (paired) {
        const Status d0 = g_.device(0).set_current();
        if (cs.ok()) cs = d0;
    }
    if (!cs.ok()) {
        // Nothing executed during capture: discard both halves and run this proposal (and every later one of this key)
        // eagerly; a single half of a pair is never launched.
        ++stats_.block_graph_capture_failures;
        ent->disabled = true;
        ent->exec.reset();
        ent->exec1.reset();
        return eager();
    }
    ++stats_.block_graph_captures;
    ent->exec  = std::move(exec);
    ent->exec1 = std::move(exec1);
    return replay(*ent);
}

Status Qwen4DFlashDrafter::block_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, const void* step_dev,
                                      uint32_t pack_k) {
    const uint32_t H = cfg_.hidden_size, I = cfg_.intermediate_size, hd = cfg_.head_dim, B = cfg_.block_size;
    const uint32_t G = H / cfg_.conv_group_size;
    const uint32_t qd = cfg_.num_q_heads * hd, kvd = cfg_.num_kv_heads * hd, qkv_n = qd + 2u * kvd;
    void* hs = g_.stream(0).native_handle();
    // Fixed-address device step params: the RoPE ring write and the block attention read anchor_pos / valid_pos_lo
    // from here (the `anchor_pos` / `valid_pos_lo` scalars below are ignored by the kernels), so a captured graph
    // replays correctly for every anchor_pos of its key. [P19-W3] `step_dev` = d_step_ or the chained Round-2 d_step_r2_.
    if (step_dev == nullptr || pack_k == 0u || pack_k >= B) return bad("block_body: bad step block / pack_k");
    const void* dsp = step_dev;
    const uint32_t valid_pos_lo = 0u;
    const DeviceView ids_view{const_cast<uint8_t*>(static_cast<const uint8_t*>(step_dev)) + kStepIdsOff, uint64_t(B) * 4u};

    Status st = (g_.embed_host_enabled() && step_dev == d_step_.dev_ptr())
                    ? g_.stream(0).copy_d2d_async(d_embed_in_.view(0, uint64_t(B) * H * 2u),
                                                  x_[0].view(0, uint64_t(B) * H * 2u), uint64_t(B) * H * 2u)
                    : g_.embed_tokens_rank0(ids_view, x_[0].view(0, uint64_t(B) * H * 2u), B);
    if (!st.ok()) return st;
    // [P16-W15] MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15: the rmsnorm / dyn_conv / dyn_conv_res_norm producers of the Q8_0 path also
    // write the a8_ / a8s_ activation their consumer linear reads (Qwen4-local k_dflash_q8::launch_dflash_*_q8, BF16 outputs
    // bit-identical to the core kernels, activation bit-identical to quant_act_q8), eliminating 4 quant_act_q8 launches per
    // layer (x 5 layers = 20 per draft step). Producer and consumer share ONE bool per site so they can never disagree; any
    // site that cannot fuse keeps the unfused launcher + quant_act_q8. The LAST layer's final res_norm writes h_final_ (read by
    // the BF16 / FP32 sel_proj_), which is not Q8-quantized, so it never fuses.
    const auto al16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const bool fq8  = q8_ && q4_dflash_fuse_actq8_w15_enabled() && (H % 512u) == 0u && H <= 2048u && G != 0u &&
                     k_dflash_q8::q8_act_bytes(B, H) <= a8_.size() && k_dflash_q8::q8_act_scale_bytes(B, H) <= a8s_.size() &&
                     al16(a8_.dev_ptr()) && (reinterpret_cast<uintptr_t>(a8s_.dev_ptr()) & 3u) == 0u;
    // [P16-W16] MAGNETO_Q4_DFLASH_FUSE_W16: the block attention writes the o_proj Q8_0 activation itself (5 launches / step).
    // Core WMMA stage 1 (!is_causal) is never fused; Qwen4 DFlash2 is causal, head_dim 128, gqa 8.
    const bool fo8_ok = q8_ && q4_dflash_fuse_w16_enabled() && cfg_.is_causal && hd == 128u && B >= 1u && B <= 16u &&
                        cfg_.num_kv_heads != 0u && (cfg_.num_q_heads % cfg_.num_kv_heads) == 0u &&
                        (cfg_.num_q_heads / cfg_.num_kv_heads) <= 8u && (qd % 512u) == 0u &&
                        k_dflash_q8::q8_act_bytes(B, qd) <= a8_.size() &&
                        k_dflash_q8::q8_act_scale_bytes(B, qd) <= a8s_.size() && al16(a8_.dev_ptr()) &&
                        (reinterpret_cast<uintptr_t>(a8s_.dev_ptr()) & 3u) == 0u;
    // [P21-W4] MAGNETO_Q4_DFLASH_FUSE_P21: the conv kernel projection linear (`akp8` / `mkp8`, [2 Kc G, H] -> dyn_, the trace's
    // `k_q4_linear<8u>`) + the W15 dyn_conv -> Q8_0 (`k_w15_dyn_conv_q8`) become ONE launch (`k_dflash_p21`, 0-bit-diff: dyn_, c_ and
    // the Q8_0 activation are byte-identical), 2 per layer = 10 launches per draft step. The fused kernel cannot quantize c_ in
    // place over a8_ (other blocks still read the projection's input activation there), so it writes the activation into a
    // DISJOINT tail region of a8_ / a8s_ (`p21_a8` / `p21_as`, past everything a B-row activation of K <= max(I, qd, H) uses) and
    // the consumer (q|k|v linear, gate|up) reads it from there: identical bytes => identical outputs. Only replaces the W15
    // pair (fq8): the projection's input activation is already in a8_ (fused producer), or is quantized right before.
    const uint64_t kmax_b  = std::max({I, qd, H});
    const uint64_t p21_off = (k_dflash_q8::q8_act_bytes(B, static_cast<uint32_t>(kmax_b)) + 255u) & ~uint64_t(255u);
    const uint64_t p21_sof = (k_dflash_q8::q8_act_scale_bytes(B, static_cast<uint32_t>(kmax_b)) + 255u) & ~uint64_t(255u);
    void* const    p21_a8  = static_cast<uint8_t*>(a8_.dev_ptr()) + p21_off;
    void* const    p21_as  = static_cast<uint8_t*>(a8s_.dev_ptr()) + p21_sof;
    const bool     p21_buf = fq8 && q4_dflash_fuse_p21_enabled() &&
                         k_dflash_p21::p21_kp_dyn_conv_supported(B, H, G, cfg_.conv_kernel_size, 4u) &&
                         p21_off + k_dflash_p21::p21_act_bytes(B, H) <= a8_.size() &&
                         p21_sof + k_dflash_p21::p21_act_scale_bytes(B, H) <= a8s_.size() &&
                         (reinterpret_cast<uintptr_t>(a8s_.dev_ptr()) & 15u) == 0u;
    const auto p21_site = [&](const Q8Lin& w, const DeviceBuffer& base) {
        return p21_buf && w.valid() && w.cols == H && w.rows == k_dflash_p21::p21_kp_rows(G, cfg_.conv_kernel_size) &&
               (w.bits == 4u || w.bits == 8u) && al16(w.w.dev_ptr()) && al16(w.s.dev_ptr()) && al16(n_.dev_ptr()) &&
               al16(base.dev_ptr()) && al16(c_.dev_ptr());
    };
    // Whole-matrix Q8_0 / Q4_0 linear on an explicit activation block (== linear_q8(w, 0, w.rows, o, B) on that block).
    const auto lin8_at = [&](const Q8Lin& w, void* o, const void* a, const void* as) -> Status {
        if (w.bits == 4u) {
            return launch_err(k_dflash_p29::launch_linear_q4_0_p29(hs, a, as, w.w.dev_ptr(), w.s.dev_ptr(), o, B, w.rows, w.cols),
                              "q4 linear (p21 act)");
        }
        return launch_err(k_dflash_q8::launch_linear_q8_0(hs, a, as, w.w.dev_ptr(), w.s.dev_ptr(), o, B, w.rows, w.cols),
                          "q8 linear (p21 act)");
    };
    // kernel projection + dyn_conv (branch 0) -> dyn_out, c_ (BF16) + the Q8_0 activation of c_ in the P21 region.
    const auto p21_kp_conv = [&](const Q8Lin& w, const DeviceBuffer& base, void* dyn_out, const char* what) -> Status {
        return launch_err(k_dflash_p21::launch_dflash_kp_dyn_conv_q8_p21(
                              hs, a8_.dev_ptr(), a8s_.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), w.bits, n_.dev_ptr(),
                              base.dev_ptr(), dyn_out, c_.dev_ptr(), p21_a8, p21_as, B, H, G, cfg_.conv_kernel_size, B),
                          what);
    };

    // [P23-W3] MAGNETO_Q4_DFLASH_MEGA_P23 (qwen4_dflash_q8.hpp (3)): a `dyn_conv_res_norm_q8` producer whose consumer is a P21 site is
    // not launched; it is DEFERRED (`pend`) and recomputed inside that consumer's launch (`launch_dflash_res_norm_kp_dyn_conv_q8_p23`,
    // 0-bit-diff on x_ / n_ / dyn / c_ / the P21 activation). The fused launch reads the PRODUCER conv's kernels while writing the
    // CONSUMER conv's, so in MEGA mode the MLP conv kernels live in `dyn2_` and the attention ones in `dyn_` (ping-pong; every reader
    // of an MLP conv's kernels -- the MLP res_norm, fused or not, and the final norm -- reads `dyn_m`). Knob off: dyn_m == dyn_ and the
    // exact P22 launch sequence.
    const bool mega = p21_buf && q4_dflash_mega_p23_enabled() && dyn2_.valid() && dyn2_.size() >= dyn_.size() &&
                      k_dflash_p23::p23_res_norm_kp_supported(B, H, G, cfg_.conv_kernel_size, 4u);
    const auto mega_site = [&](const Q8Lin& w, const DeviceBuffer& base) {
        return mega && p21_site(w, base) &&
               k_dflash_p23::p23_res_norm_kp_supported(B, H, G, cfg_.conv_kernel_size, w.bits);
    };
    struct PendRn {
        bool        on = false;
        const void* x = nullptr;
        const void* dyn = nullptr;
        const void* base = nullptr;
        const void* res = nullptr;
        const void* w = nullptr;
        void*       out_res = nullptr;
        void*       out_norm = nullptr;
    };
    PendRn pend{};
    // The deferred producer + its P21 consumer (dyn_out = the consumer conv's kernel buffer) in ONE launch.
    const auto p23_res_kp_conv = [&](const Q8Lin& w, const DeviceBuffer& base, void* dyn_out, const char* what) -> Status {
        pend.on = false;
        return launch_err(k_dflash_p23::launch_dflash_res_norm_kp_dyn_conv_q8_p23(
                              hs, pend.x, pend.dyn, pend.base, pend.res, pend.w, pend.out_res, pend.out_norm, cfg_.rms_norm_eps,
                              w.w.dev_ptr(), w.s.dev_ptr(), w.bits, base.dev_ptr(), dyn_out, c_.dev_ptr(), p21_a8, p21_as, B, H,
                              G, cfg_.conv_kernel_size, B),
                          what);
    };
    // Defensive: a deferred producer whose consumer turned out NOT to be a fusable P21 site runs unfused (== the P22 sequence).
    const auto flush_pend = [&]() -> Status {
        if (!pend.on) return Status::Ok();
        pend.on = false;
        return launch_err(k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8(
                              hs, pend.x, pend.dyn, pend.base, pend.res, pend.w, pend.out_res, pend.out_norm, a8_.dev_ptr(),
                              a8s_.dev_ptr(), B, H, G, cfg_.conv_kernel_size, 1u, B, cfg_.rms_norm_eps),
                          "dflash dyn_conv_res_norm -> q8 (p23 flush)");
    };

    // a8_ / a8s_ already hold the Q8_0 activation of the NEXT linear's input (set by a fused producer, consumed by lin8p).
    bool a8_ready = false;
    if (fq8) {
        if (!(st = launch_err(k_dflash_q8::launch_dflash_rmsnorm_q8(hs, x_[0].dev_ptr(), layers_[0].ln1.dev_ptr(),
                                                                    n_.dev_ptr(), a8_.dev_ptr(), a8s_.dev_ptr(), B, H,
                                                                    cfg_.rms_norm_eps),
                              "dflash rmsnorm -> q8"))
                 .ok()) {
            return st;
        }
        a8_ready = true;
    } else {
        k_dflash::hip_launch_dflash_rmsnorm(hs, x_[0].dev_ptr(), layers_[0].ln1.dev_ptr(), n_.dev_ptr(), B, H, 0u, 0u, 0u,
                                            cfg_.rms_norm_eps);
    }

    uint8_t* const slab = static_cast<uint8_t*>(kv_slab_.dev_ptr()) + uint64_t(slot) * slot_bytes_;

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const Layer& L = layers_[l];
        const bool last = (l + 1u == cfg_.num_layers);
        const uint32_t Kc = cfg_.conv_kernel_size;
        uint8_t* kring = slab + uint64_t(l) * 2u * plane_bytes_;
        uint8_t* vring = kring + plane_bytes_;
        const uint32_t kp = 2u * Kc * G;
        // [P23-W3] this layer's MLP conv runs P21 in MEGA mode => its kernels go to dyn2_ (see `mega` above); else dyn_.
        const bool  mega_m = mega_site(L.mkp8, L.m_base);
        void* const dyn_m  = mega_m ? dyn2_.dev_ptr() : dyn_.dev_ptr();

        // Q8_0 helper: quantize `x` [B, K] then multiply with the whole matrix (launches only, graph-capturable).
        const auto lin8 = [&](const Q8Lin& w, const void* x, void* o) -> Status {
            Status s = quant_act_q8(x, B, w.cols);
            return s.ok() ? linear_q8(w, 0u, w.rows, o, B) : s;
        };
        // [P16-W15] linear on an input whose Q8_0 activation a fused producer already left in a8_ / a8s_ (`pre`), else quantize.
        const auto lin8p = [&](const Q8Lin& w, const void* x, void* o, bool pre) -> Status {
            return pre ? linear_q8(w, 0u, w.rows, o, B) : lin8(w, x, o);
        };
        // attention conv (branch 0) on the normed input
        // [P21-W4] p21_ac: kernel projection + dyn_conv -> q8 in ONE launch (its activation lands in the P21 region).
        const bool p21_ac = q8_ && p21_site(L.akp8, L.a_base);
        // [P23-W3] a deferred MLP res_norm of the previous layer is only ever left for a MEGA-fusable attention site.
        if (pend.on && !(p21_ac && mega_site(L.akp8, L.a_base))) {
            if (!(st = flush_pend()).ok()) return st;
            a8_ready = true;
        }
        if (p21_ac && pend.on) {
            if (!(st = p23_res_kp_conv(L.akp8, L.a_base, dyn_.dev_ptr(), "dflash mlp res_norm + attn kp + dyn_conv -> q8 (p23)"))
                     .ok()) {
                return st;
            }
        } else if (p21_ac) {
            if (!a8_ready && !(st = quant_act_q8(n_.dev_ptr(), B, H)).ok()) return st;
            if (!(st = p21_kp_conv(L.akp8, L.a_base, dyn_.dev_ptr(), "dflash attn kp + dyn_conv -> q8 (p21)")).ok()) return st;
        } else if (q8_) {
            if (!(st = lin8p(L.akp8, n_.dev_ptr(), dyn_.dev_ptr(), a8_ready)).ok()) return st;
        } else if (!(st = lin(L.a_kp, n_.dev_ptr(), dyn_.dev_ptr(), B, false, kp, 0)).ok()) {
            return st;
        }
        a8_ready = false;
        const bool fuse_ac = !p21_ac && fq8 && al16(n_.dev_ptr()) && al16(L.a_base.dev_ptr()) && al16(c_.dev_ptr());
        if (fuse_ac) {
            if (!(st = launch_err(k_dflash_q8::launch_dflash_dyn_conv_q8(hs, n_.dev_ptr(), dyn_.dev_ptr(),
                                                                         L.a_base.dev_ptr(), c_.dev_ptr(), a8_.dev_ptr(),
                                                                         a8s_.dev_ptr(), B, H, G, Kc, 0u, B),
                                  "dflash attn dyn_conv -> q8"))
                     .ok()) {
                return st;
            }
        } else if (!p21_ac) {  // (p21_ac: dyn_conv already ran inside the fused launch)
            k_dflash::hip_launch_dflash_dyn_conv(hs, n_.dev_ptr(), dyn_.dev_ptr(), L.a_base.dev_ptr(), c_.dev_ptr(), B, H, G,
                                                 Kc, 0u, B);
        }
        // q / k / v -> stacked [B, qd | kvd | kvd]
        // (q, k, v all read c_: one rotate_quant_a8 when their input rotations match)
        const bool p22_qkv = q8_ && q4_dflash_fuse_p22_enabled() && L.qkv8.valid() && L.qkv8.cols == H && L.qkv8.rows == qkv_n &&
                             k_dflash_p22::p22_qkv_rope_supported(B, H, cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap,
                                                                  L.qkv8.bits);
        if (p22_qkv) {
            if (!p21_ac && !fuse_ac && !(st = quant_act_q8(c_.dev_ptr(), B, H)).ok()) return st;
            const void* qa  = p21_ac ? p21_a8 : a8_.dev_ptr();
            const void* qas = p21_ac ? p21_as : a8s_.dev_ptr();
            if (!(st = launch_err(k_dflash_p22::launch_dflash_qkv_rope_ring_q8_p22(
                                      hs, qa, qas, L.qkv8.w.dev_ptr(), L.qkv8.s.dev_ptr(), L.qkv8.bits,
                                      L.q_norm.dev_ptr(), L.k_norm.dev_ptr(), /*qkv_out=*/nullptr, q_rot_.dev_ptr(),
                                      kring, vring, B, H, cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap,
                                      anchor_pos, cfg_.rms_norm_eps, cfg_.rope_theta, dsp),
                                  "dflash qkv + qk_rope + ring (p22)"))
                     .ok()) {
                return st;
            }
        } else {
            if (q8_ && p21_ac) {
                if (!(st = lin8_at(L.qkv8, qkv_.dev_ptr(), p21_a8, p21_as)).ok()) return st;
            } else if (q8_) {
                if (!(st = lin8p(L.qkv8, c_.dev_ptr(), qkv_.dev_ptr(), fuse_ac)).ok()) return st;
            } else if (bf16_weights_) {
                // BF16: the stacked [qd + 2 * kvd, H] matrix yields the same [B, qd | kvd | kvd] block in ONE launch.
                k_dflash::hip_launch_dflash_linear_bf16(hs, c_.dev_ptr(), L.qkv_bf16.dev_ptr(), qkv_.dev_ptr(), B, qkv_n, H, 0u,
                                                        false);
            } else {
                // [P17-W3] row-concatenated FITQ matrices write the same [B, qkv_n] row-major layout (out_stride = qkv_n,
                // column offsets 0 / qd) as the separate launches for every B: column n depends only on weight row n.
                if (L.fuse_mode == 1u) {
                    if (!(st = lin(L.qkv_f, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, 0)).ok()) return st;
                } else if (L.fuse_mode == 2u) {
                    if (!(st = lin(L.q, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, 0)).ok()) return st;
                    if (!(st = lin(L.kv_f, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, qd, &L.q)).ok()) return st;
                } else {
                    if (!(st = lin(L.q, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, 0)).ok()) return st;
                    if (!(st = lin(L.k, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, qd, &L.q)).ok()) return st;
                    if (!(st = lin(L.v, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, qd + kvd, &L.k)).ok()) return st;
                }
            }
            k_dflash::hip_launch_dflash_qk_rope_write_ring(
                hs, qkv_.dev_ptr(), L.q_norm.dev_ptr(), L.k_norm.dev_ptr(), q_rot_.dev_ptr(), kring, vring, B, anchor_pos,
                cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap, /*has_q=*/true, cfg_.rms_norm_eps, cfg_.rope_theta,
                dsp);
        }
        // SWA block attention over [window | block] (`cfg_.is_causal` == true for Qwen4 DFlash2)
        // [P16-W16] fo8: stage 1 + split combine also write the Q8_0 activation L.o8 reads (a8_ / a8s_, bit-identical to
        // quant_act_q8 of the BF16 attention output); attn_out_ is not read anywhere else, so it is not written.
        const bool fo8 = fo8_ok && L.o8.cols == qd;
        if (fo8) {
            // [P29W4] (1A) one launch (s1 + in-kernel last-split combine) when MAGNETO_Q4_DF_ATTN_1PASS_P29W4 applies; otherwise
            // the launcher calls launch_dflash_block_attn_q8 unchanged (same bytes either way).
            if (!(st = launch_err(k_dflash_q8::launch_dflash_block_attn_q8_p29w4(
                                      hs, q_rot_.dev_ptr(), kring, vring, attn_ml_.dev_ptr(), attn_acc_.dev_ptr(), nullptr,
                                      a8_.dev_ptr(), a8s_.dev_ptr(), B, anchor_pos, valid_pos_lo, cfg_.num_q_heads,
                                      cfg_.num_kv_heads, hd, kKvRingCap, cfg_.sliding_window, splits, dsp,
                                      cfg_.is_causal, attn_cnt_p29w4_.dev_ptr(), attn_cnt_cap_p29w4_),
                                  "dflash block attention -> q8"))
                     .ok()) {
                return st;
            }
        } else {
            k_dflash::hip_launch_dflash_block_attn(hs, q_rot_.dev_ptr(), kring, vring, attn_ml_.dev_ptr(),
                                                   attn_acc_.dev_ptr(), attn_out_.dev_ptr(), B, anchor_pos, valid_pos_lo,
                                                   cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap,
                                                   cfg_.sliding_window, splits, dsp, cfg_.is_causal);
        }
        // o_proj + attention conv branch 1 + residual + post_attention_layernorm
        if (q8_) {
            if (!(st = lin8p(L.o8, attn_out_.dev_ptr(), o_out_.dev_ptr(), fo8)).ok()) return st;
        } else if (!(st = lin(L.o, attn_out_.dev_ptr(), o_out_.dev_ptr(), B, false, H, 0)).ok()) {
            return st;
        }
        if (fq8 && mega_m) {
            // [P23-W3] deferred: recomputed inside the MLP kp + dyn_conv launch below (reads the attention kernels in dyn_, writes
            // the MLP kernels to dyn2_).
            pend = PendRn{true,           o_out_.dev_ptr(),  dyn_.dev_ptr(),     L.a_base.dev_ptr(),
                          x_[0].dev_ptr(), L.ln2.dev_ptr(), x_[1].dev_ptr(), n_.dev_ptr()};
        } else if (fq8) {
            if (!(st = launch_err(k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8(
                                      hs, o_out_.dev_ptr(), dyn_.dev_ptr(), L.a_base.dev_ptr(), x_[0].dev_ptr(),
                                      L.ln2.dev_ptr(), x_[1].dev_ptr(), n_.dev_ptr(), a8_.dev_ptr(), a8s_.dev_ptr(), B, H,
                                      G, Kc, 1u, B, cfg_.rms_norm_eps),
                                  "dflash attn dyn_conv_res_norm -> q8"))
                     .ok()) {
                return st;
            }
        } else {
            k_dflash::hip_launch_dflash_dyn_conv_res_norm(hs, o_out_.dev_ptr(), dyn_.dev_ptr(), L.a_base.dev_ptr(),
                                                          x_[0].dev_ptr(), L.ln2.dev_ptr(), x_[1].dev_ptr(), n_.dev_ptr(),
                                                          B, H, G, Kc, 1u, B, 0u, cfg_.rms_norm_eps);
        }
        // MLP conv (branch 0) + SwiGLU MLP
        // [P21-W4] p21_mc: the input activation of mkp8 is already in a8_ (fq8: the attention res_norm wrote it).
        const bool p21_mc = q8_ && p21_site(L.mkp8, L.m_base);
        if (pend.on && !mega_m) {  // defensive (never: the attention res_norm is only deferred when mega_m)
            if (!(st = flush_pend()).ok()) return st;
        }
        if (p21_mc && pend.on) {
            if (!(st = p23_res_kp_conv(L.mkp8, L.m_base, dyn_m, "dflash attn res_norm + mlp kp + dyn_conv -> q8 (p23)")).ok()) {
                return st;
            }
        } else if (p21_mc) {
            if (!(st = p21_kp_conv(L.mkp8, L.m_base, dyn_m, "dflash mlp kp + dyn_conv -> q8 (p21)")).ok()) return st;
        } else if (q8_) {
            if (!(st = lin8p(L.mkp8, n_.dev_ptr(), dyn_.dev_ptr(), fq8)).ok()) return st;
        } else if (!(st = lin(L.m_kp, n_.dev_ptr(), dyn_.dev_ptr(), B, false, kp, 0)).ok()) {
            return st;
        }
        const bool fuse_mc = !p21_mc && fq8 && al16(n_.dev_ptr()) && al16(L.m_base.dev_ptr()) && al16(c_.dev_ptr());
        if (fuse_mc) {
            if (!(st = launch_err(k_dflash_q8::launch_dflash_dyn_conv_q8(hs, n_.dev_ptr(), dyn_.dev_ptr(),
                                                                         L.m_base.dev_ptr(), c_.dev_ptr(), a8_.dev_ptr(),
                                                                         a8s_.dev_ptr(), B, H, G, Kc, 0u, B),
                                  "dflash mlp dyn_conv -> q8"))
                     .ok()) {
                return st;
            }
        } else if (!p21_mc) {  // (p21_mc: dyn_conv already ran inside the fused launch)
            k_dflash::hip_launch_dflash_dyn_conv(hs, n_.dev_ptr(), dyn_.dev_ptr(), L.m_base.dev_ptr(), c_.dev_ptr(), B, H, G,
                                                 Kc, 0u, B);
        }
        if (q8_) {
            // gate + up + SwiGLU in ONE launch (the weights of both are read once for all B <= 16 rows), then down.
            // [P21-W4] the Q8_0 activation of c_ is in the P21 region when p21_mc, else in a8_ (fused producer or quantized here).
            if (!fuse_mc && !p21_mc && !(st = quant_act_q8(c_.dev_ptr(), B, H)).ok()) return st;
            const void* const gu_a  = p21_mc ? p21_a8 : a8_.dev_ptr();
            const void* const gu_as = p21_mc ? p21_as : a8s_.dev_ptr();
            if (q4_dflash_fuse_q8_w14_enabled() && L.gu8.bits == 4u && L.down8.bits == 4u && (I & 31u) == 0u &&
                (H & 511u) == 0u && k_dflash_q8::q8_shape_supported(k_dflash_q8::kQ8MTile, I) &&
                k_dflash_q8::q8_act_bytes(B, I) <= mid_.size() &&
                k_dflash_q8::q8_act_scale_bytes(B, I) <= up_.size()) {
                if (!(st = launch_err(k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29(
                                          hs, gu_a, gu_as, L.gu8.w.dev_ptr(), L.gu8.s.dev_ptr(),
                                          mid_.dev_ptr(), up_.dev_ptr(), B, I, H),
                                      "q4 gate|up|swiglu->q8"))
                         .ok()) {
                    return st;
                }
                if (!(st = launch_err(k_dflash_p29::launch_linear_q4_0_p29(
                                          hs, mid_.dev_ptr(), up_.dev_ptr(), L.down8.w.dev_ptr(),
                                          L.down8.s.dev_ptr(), o_out_.dev_ptr(), B, H, I),
                                      "q4 down linear (fused q8)"))
                         .ok()) {
                    return st;
                }
            } else {
                if (p21_mc) {
                    // == swiglu_gu_q8(L.gu8, mid_, B) on the P21 activation block
                    if ((L.gu8.rows % 32u) != 0u) return bad("swiglu_gu_q8: gate|up matrix must have 2 * I rows, I % 16 == 0");
                    st = L.gu8.bits == 4u
                             ? launch_err(k_dflash_q8::launch_swiglu_gu_q4_0(hs, gu_a, gu_as, L.gu8.w.dev_ptr(), L.gu8.s.dev_ptr(),
                                                                             mid_.dev_ptr(), B, L.gu8.rows / 2u, L.gu8.cols),
                                          "q4 gate|up|swiglu (p21 act)")
                             : launch_err(k_dflash_q8::launch_swiglu_gu_q8_0(hs, gu_a, gu_as, L.gu8.w.dev_ptr(), L.gu8.s.dev_ptr(),
                                                                             mid_.dev_ptr(), B, L.gu8.rows / 2u, L.gu8.cols),
                                          "q8 gate|up|swiglu (p21 act)");
                    if (!st.ok()) return st;
                } else if (!(st = swiglu_gu_q8(L.gu8, mid_.dev_ptr(), B)).ok()) {
                    return st;
                }
                if (!(st = lin8(L.down8, mid_.dev_ptr(), o_out_.dev_ptr())).ok()) return st;
            }
        } else {
            if (!(st = lin(L.gate, c_.dev_ptr(), mid_.dev_ptr(), B, false, I, 0)).ok()) return st;
            if (!(st = lin(L.up, c_.dev_ptr(), up_.dev_ptr(), B, false, I, 0, &L.gate)).ok()) return st;
            // [P17-W3] fused SwiGLU + R_in + A8 quantize (0-bit-diff vs swiglu_bf16_inplace -> rotate_quant_a8); nothing
            // reads the BF16 `mid_` after `down`, so it is not written back.
            if (fitq_dflash_fuse_p17_enabled() && L.down.bf16 == nullptr && L.down.kind != FitqStorageKind::Exact &&
                L.down.rows > 0u && L.down.cols == I && uint64_t(B) * I <= a8_.size() && uint64_t(B) * 4u <= amax_.size() &&
                uint64_t(B) * 4u <= suma_.size()) {
                kernels::launch_fitq_swiglu_rot_quant_a8(hs, mid_.dev_ptr(), up_.dev_ptr(),
                                                         L.down.rot_in > 1u ? L.down.sign_ptr : nullptr, a8_.dev_ptr(),
                                                         amax_.dev_ptr(), suma_.dev_ptr(), B, I, L.down.rot_in);
                if (!(st = lin_prequant(L.down, o_out_.dev_ptr(), B, false, H, 0)).ok()) return st;
            } else {
                kernels::launch_fitq_swiglu_bf16_inplace(hs, mid_.dev_ptr(), up_.dev_ptr(), uint64_t(B) * I);
                if (!(st = lin(L.down, mid_.dev_ptr(), o_out_.dev_ptr(), B, false, H, 0)).ok()) return st;
            }
        }
        // MLP conv branch 1 + residual + next ln1 / final norm (last layer packs rows 1..k -> h_final_[0..k))
        const void* nw = last ? final_norm_.dev_ptr() : layers_[l + 1u].ln1.dev_ptr();
        void* no = last ? h_final_.dev_ptr() : n_.dev_ptr();
        // [P23-W3] the MLP conv's kernels are in dyn_m (dyn2_ in MEGA mode). Deferred into the next layer's attention kp + dyn_conv
        // when that site is MEGA-fusable AND this layer's MLP kernels live in dyn2_ (the fused launch then reads dyn2_, writes dyn_).
        const bool defer_m = fq8 && !last && mega_m && mega_site(layers_[l + 1u].akp8, layers_[l + 1u].a_base);
        if (defer_m) {
            pend = PendRn{true, o_out_.dev_ptr(), dyn_m, L.m_base.dev_ptr(), x_[1].dev_ptr(), nw, x_[0].dev_ptr(), no};
            a8_ready = false;
        } else if (fq8 && !last) {
            // next layer's ln1 -> n_ + the Q8_0 activation its akp8 linear reads.
            if (!(st = launch_err(k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8(
                                      hs, o_out_.dev_ptr(), dyn_m, L.m_base.dev_ptr(), x_[1].dev_ptr(), nw,
                                      x_[0].dev_ptr(), no, a8_.dev_ptr(), a8s_.dev_ptr(), B, H, G, Kc, 1u, B,
                                      cfg_.rms_norm_eps),
                                  "dflash mlp dyn_conv_res_norm -> q8"))
                     .ok()) {
                return st;
            }
            a8_ready = true;
        } else {
            k_dflash::hip_launch_dflash_dyn_conv_res_norm(hs, o_out_.dev_ptr(), dyn_m, L.m_base.dev_ptr(),
                                                          x_[1].dev_ptr(), nw, x_[0].dev_ptr(), no, B, H, G, Kc, 1u, B,
                                                          last ? pack_k : 0u, cfg_.rms_norm_eps);
            a8_ready = false;
        }
    }
    // [P23-W3] never left pending after the last layer (its final norm is never deferred); defensive.
    if (Status fs = flush_pend(); !fs.ok()) return fs;
    return Status::Ok();
}

// Greedy full proposal on rank 0 (TP == 1, output_multiplier == 1): zero host syncs, launches only (graph-capturable).
// The selector reads anchor_pos / rng key only when sampling, so with T == 0 every baked argument is a function of the
// graph key (pack_k_, ignore_eos, cut_q) and the replay is exact for any anchor_pos.
Status Qwen4DFlashDrafter::proposal_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, bool ignore_eos,
                                         uint32_t cut_q) {
    const uint32_t k = pack_k_;
    Status st = block_any(slot, anchor_pos, splits, d_step_.dev_ptr(), k);  // [P29W5] sharded on both ranks when tp2_run_
    if (!st.ok()) return st;
    // [P29W2] greedy argmax head: per-rank exact argmax -> packed selector output (no sel_proj_ / top-16 / cand_select).
    if (head_p29w2_ == kQ4DfHeadGreedyP29W2) return head_greedy(k, ignore_eos);
    // TP == 1: rank-0 head. TP == 2 ([P14-W3], only reached with the P2P head): both ranks, on-device merge.
    // [P29W2] (sel_and_top16) TP == 2: the hidden push is hoisted before sel_proj_ and the rank-0 wait + merge is one launch.
    // [P29W4] (sel_top16_select) ... and with MAGNETO_Q4_DF_SEL_FAST_P29W4 the selector joins that launch.
    return sel_top16_select(k, anchor_pos, 0.0f, 0u, static_cast<float>(cut_q) * kCutStep, ignore_eos);
}

// [P19-W3] 2-round chained greedy proposal (TP == 1, output_multiplier == 1; see the notes in qwen4_dflash.hpp). Launches only,
// zero host syncs, graph-capturable: every baked argument is a function of the graph key (slot, splits, splits2, pack_k_ =
// total depth, ignore_eos, cut_q); Round 2's anchor_pos / anchor id come from d_step_r2_, written on device by the prep kernel.
// Round 1 issues exactly the launches of `proposal_body` at k1 = B - 1, so its [nk1 | ids] is the plain k1 proposal bit for bit.
Status Qwen4DFlashDrafter::chain2_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, uint32_t splits2,
                                       bool ignore_eos, uint32_t cut_q) {
    const uint32_t k1 = single_round_k();
    const uint32_t k  = pack_k_;
    if (tp_ != 1u || k <= k1 || k - k1 > k1 || k > kMaxDraftTokens) return bad("chain2_body: bad depth / TP");
    const uint32_t k2      = k - k1;
    const float    cum_cut = static_cast<float>(cut_q) * kCutStep;
    void* const    hs      = g_.stream(0).native_handle();

    // ---- Round 1: [anchor, mask x (B - 1)] at anchor_pos -> d_out_pack_ ----
    Status st = block_body(slot, anchor_pos, splits, d_step_.dev_ptr(), k1);
    if (!st.ok()) return st;
    if (!(st = sel_and_top16(k1)).ok()) return st;  // TP == 1 here: == lin(sel_proj_) + head_and_top16
    if (!(st = g_.device(0).set_current()).ok()) return st;
    launch_select(k1, anchor_pos, 0.0f, 0u, cum_cut, ignore_eos, d_step_.dev_ptr(), d_out_pack_.dev_ptr());

    // ---- prep: run_r2 + Round-2 step block (anchor_pos + k1, [d_{k1-1} | mask], or the mask anchor when !run_r2) ----
    st = launch_err(k_dflash_p19::launch_dflash_chain2_prep_p19(hs, d_step_.dev_ptr(), d_out_pack_.dev_ptr(), d_step_r2_.dev_ptr(),
                                                                cfg_.block_size, static_cast<int32_t>(cfg_.mask_token_id),
                                                                cfg_.vocab_size, ignore_eos ? 1u : 0u, eos_token_,
                                                                kTokImEnd, kTokEndOfText),
                    "dflash chain2 prep");
    if (!st.ok()) return st;

    // ---- Round 2: [anchor2, mask x (B - 1)] at anchor_pos + k1 -> d_out_r2_ (always runs: fixed graph topology) ----
    if (!(st = block_body(slot, anchor_pos + k1, splits2, d_step_r2_.dev_ptr(), k2)).ok()) return st;
    if (!(st = sel_and_top16(k2)).ok()) return st;
    if (!(st = g_.device(0).set_current()).ok()) return st;
    launch_select(k2, anchor_pos + k1, 0.0f, 0u, cum_cut, ignore_eos, d_step_r2_.dev_ptr(), d_out_r2_.dev_ptr());

    // ---- merge: run_r2 ? d_out_pack_ = [k1 + n2 | ids1, ids2] : untouched ----
    return launch_err(k_dflash_p19::launch_dflash_chain2_merge_p19(hs, d_step_r2_.dev_ptr(), d_out_pack_.dev_ptr(),
                                                                   d_out_r2_.dev_ptr(), k1, k),
                      "dflash chain2 merge");
}

// [P23-W3] Gated Round 2 as its OWN graph (TP == 1, or TP == 2 paired: exactly one P2P exchange inside). The host only launches
// it after Round 1's download passed `qwen4_p23_r2_decide`; every launch below is the P19 chain's Round 2 + merge verbatim (same
// kernels, arguments and buffers), reading the still-resident Round-1 d_step_ / d_out_pack_, so the merged d_out_pack_ is byte-for-
// byte what `chain2_body` produces for the same Round 1. Launches only, zero host syncs, graph-capturable: every baked argument is a
// function of the key (slot, splits2, pack_k_ = k2, ignore_eos, cut_q, paired).
Status Qwen4DFlashDrafter::r2_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits2, bool ignore_eos, uint32_t cut_q) {
    const uint32_t k1 = single_round_k();
    const uint32_t k2 = pack_k_;
    if (!chain2_p23_ || k2 == 0u || k2 > k1 || k1 + k2 > kMaxDraftTokens) return bad("r2_body: bad depth");
    const float cum_cut = static_cast<float>(cut_q) * kCutStep;
    void* const hs      = g_.stream(0).native_handle();

    // ---- prep: run_r2 + Round-2 step block (anchor_pos + k1, [d_{k1-1} | mask]) from Round 1's resident outputs ----
    Status st = launch_err(k_dflash_p19::launch_dflash_chain2_prep_p19(hs, d_step_.dev_ptr(), d_out_pack_.dev_ptr(),
                                                                       d_step_r2_.dev_ptr(), cfg_.block_size,
                                                                       static_cast<int32_t>(cfg_.mask_token_id), cfg_.vocab_size,
                                                                       ignore_eos ? 1u : 0u, eos_token_, kTokImEnd, kTokEndOfText),
                           "dflash p23 r2 prep");
    if (!st.ok()) return st;
    // ---- Round 2: [anchor2, mask x (B - 1)] at anchor_pos + k1 -> d_out_r2_ ----
    // [P29W5] sharded on both ranks when tp2_run_ (rank 1's params hold anchor_pos + k1, uploaded by run_block).
    if (!(st = block_any(slot, anchor_pos + k1, splits2, d_step_r2_.dev_ptr(), k2)).ok()) return st;
    // [P29W2] TP == 2: hoisted hidden push + fused wait / merge (mode >= 1); [P29W4] + the selector in that launch (1B)
    if (!(st = sel_top16_select(k2, anchor_pos + k1, 0.0f, 0u, cum_cut, ignore_eos, d_step_r2_.dev_ptr(), d_out_r2_.dev_ptr()))
             .ok()) {
        return st;
    }
    // ---- merge: d_out_pack_ = [k1 + min(nk2, k2) | ids1, ids2] (run_r2 was decided true on the host from the same bytes) ----
    return launch_err(k_dflash_p19::launch_dflash_chain2_merge_p19(hs, d_step_r2_.dev_ptr(), d_out_pack_.dev_ptr(),
                                                                   d_out_r2_.dev_ptr(), k1, k1 + k2),
                      "dflash p23 r2 merge");
}

// [P23-W3] Round-1 confidence probe: the SAME core selector launch as Round 1's (same candidates / projection / anchor), only with
// cum_cut = probe_cut and the idle d_out_r2_ as output. Greedy: the per-step argmax does not depend on the cut, so the probe's ids
// are a prefix of Round 1's and its nk is k1 exactly when the running product of the selector's per-step confidence stays >= the
// cut through all k1 steps. Reads Round 1's inputs only (d_out_pack_ untouched).
void Qwen4DFlashDrafter::launch_probe(uint32_t k1, uint32_t anchor_pos, bool ignore_eos, float probe_cut) {
    launch_select(k1, anchor_pos, 0.0f, 0u, probe_cut, ignore_eos, d_step_.dev_ptr(), d_out_r2_.dev_ptr());
}

void Qwen4DFlashDrafter::launch_select(uint32_t k, uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut,
                                       bool ignore_eos, const void* step_dev, void* out_pack,
                                       k_dflash_p29w4::DfSelArgsP29W4* args_only) {
    uint8_t* const out = static_cast<uint8_t*>(out_pack != nullptr ? out_pack : d_out_pack_.dev_ptr());
    const void* const stp = step_dev != nullptr ? step_dev : d_step_.dev_ptr();
    k_dflash::DFlashSelectorLaunchArgs sa{};
    sa.cand_ids        = cand_ids_dev_.dev_ptr();
    sa.cand_base       = cand_base_dev_.dev_ptr();
    sa.hidden_proj     = sel_proj_f32_.dev_ptr();
    sa.pred_cb         = pred_cb_.dev_ptr();
    sa.succ_cb         = succ_cb_.dev_ptr();
    sa.anchor_ids      = static_cast<const uint8_t*>(stp) + kStepIdsOff;  // block id 0 == anchor
    sa.out_ids         = out + kOutIdsOff;
    sa.out_probs       = out + kOutProbsOff;
    sa.out_k           = out;
    sa.out_cand_probs  = nullptr;
    sa.K_draft         = k;
    sa.top_k           = cfg_.selector_top_k;
    sa.rank            = cfg_.selector_rank;
    sa.batch_count     = 1u;
    sa.out_stride      = k;
    sa.eos_token_id    = eos_token_;
    sa.ignore_eos_mask = ignore_eos ? 1u : 0u;
    sa.min_draft_k     = 1u;
    sa.vocab_cb        = cfg_.vocab_size;
    sa.softcap         = cfg_.softcap > 0.0f ? cfg_.softcap : 0.0f;
    sa.step_tau        = opts_.step_tau;
    sa.cum_cut         = cum_cut;
    sa.anchor_pos[0]   = anchor_pos;
    sa.stream_temp[0]  = temperature;
    sa.seed_lo[0]      = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    sa.seed_hi[0]      = static_cast<uint32_t>(seed >> 32);
    sa.d_step_params   = nullptr;
    if (args_only != nullptr) {  // [P29W4] (1B): the fused select's arguments, nothing launched
        *args_only = k_dflash_p29w4::p29w4_sel_args_from(sa);
        return;
    }
    k_dflash::hip_launch_dflash_cand_select(g_.stream(0).native_handle(), sa);
}

// [P29W4] (1B) The fused path replaces EXACTLY sel_and_top16's hoisted TP == 2 branch (head_p29w2_ != legacy && p2p_head_ok(k)):
// same hidden push, same sel_proj_, same rank-1 exchange and rank-0 top-16, then ONE launch for wait + merge + selector instead
// of the P29W2 wait + merge followed by launch_select's cand_select. The selector arguments come from select_args (the one
// definition launch_select uses, via its args_only mode), so both paths see identical inputs.
Status Qwen4DFlashDrafter::sel_top16_select(uint32_t k, uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut,
                                            bool ignore_eos, const void* step_dev, void* out_pack) {
    namespace kw4 = k_dflash_p29w4;
    if (qwen4_df_sel_fast_p29w4_enabled() && head_p29w2_ != kQ4DfHeadLegacyP29W2 && p2p_head_ok(k)) {
        kw4::DfSelArgsP29W4 sa{};
        launch_select(k, anchor_pos, temperature, seed, cum_cut, ignore_eos, step_dev, out_pack, &sa);
        if (kw4::p29w4_sel_fast_supported(sa, k, kTopK)) {
            Status st = p2p_push_hidden(k);
            if (!st.ok()) return st;
            st = lin(sel_proj_, h_final_.dev_ptr(), sel_proj_f32_.dev_ptr(), k, true, cfg_.selector_rank, 0);
            if (!st.ok()) return p2p_fail(st);
            return head_and_top16_p2p(k, /*hid_pushed=*/true, &sa);  // leaves device 0 current
        }
    }
    Status st = sel_and_top16(k);
    if (!st.ok()) return st;
    if (!(st = g_.device(0).set_current()).ok()) return st;
    launch_select(k, anchor_pos, temperature, seed, cum_cut, ignore_eos, step_dev, out_pack);
    return Status::Ok();
}

// Target lm_head on every rank -> per-rank top-16 -> (host merge when tp > 1 / output_multiplier != 1) ->
// `cand_ids_dev_` / `cand_base_dev_` [k, 16] on rank 0 (global ids, raw pre-softcap logits).
Status Qwen4DFlashDrafter::head_and_top16(uint32_t k) {
    const uint32_t H = cfg_.hidden_size;
    if (k > g_.logits_rows_capacity()) return bad("k exceeds the graph logits rows");
    // Short-vocab head (`COMMON_IDS = 98304`, rank-0-only even under TP == 2: skips rank 1 & P2P head exchange).
    if (short_vocab_run_) {
        const uint32_t v_short = std::min<uint32_t>(kCommonVocabIds, cfg_.vocab_size);
        const bool     direct  = (cfg_.output_multiplier == 1.0f);
        DeviceView     out_i   = direct ? cand_ids_dev_.view(0, uint64_t(k) * kTopK * 4u)
                                        : rs_[0].cand_ids.view(0, uint64_t(k) * kTopK * 4u);
        DeviceView     out_v   = direct ? cand_base_dev_.view(0, uint64_t(k) * kTopK * 4u)
                                        : rs_[0].cand_vals.view(0, uint64_t(k) * kTopK * 4u);
        if (fitq_dflash_hs_enabled() && g_.fitq_head_screen_top16_ready() &&
            kernels::fitq_plain8_hs_top16_supported(k, v_short, H)) {
            Status st = g_.project_lm_head_top16_fitq_rank0_short(h_final_.view(0, uint64_t(k) * H * 2u), k, v_short,
                                                                  out_i, out_v);
            if (!st.ok()) return st;
        } else {
            DeviceView shard0{};
            Status     st = g_.project_lm_head_f32_rank0_short(h_final_.view(0, uint64_t(k) * H * 2u), k, v_short,
                                                               &shard0, /*exact=*/false);
            if (!st.ok()) return st;
            if (!(st = g_.device(0).set_current()).ok()) return st;
            if (qwen4_dflash_topk_w2_enabled()) {
                if (!(st = launch_err(k_dflash_subframe::launch_dflash_head_topk_chunked(
                                          g_.stream(0).native_handle(), shard0.dev_ptr, out_i.dev_ptr, out_v.dev_ptr,
                                          k, v_short, kTopK, 0),
                                      "dflash short head topk w2"))
                         .ok()) {
                    return st;
                }
            } else {
                RankScratch& s = rs_[0];
                k_dflash::hip_launch_dflash_top16(g_.stream(0).native_handle(), shard0.dev_ptr, nullptr,
                                                  s.s1_ids.dev_ptr(), s.s1_vals.dev_ptr(), out_i.dev_ptr, out_v.dev_ptr,
                                                  k, v_short, kTop16Chunks, 0u);
            }
        }
        if (direct) return g_.device(0).set_current();
        // Rare case: output_multiplier != 1.0f -> scale rank-0 top-16 on host and upload to cand_ids_dev_/cand_base_dev_.
        const uint64_t nb = uint64_t(k) * kTopK * 4u;
        const uint64_t vo = uint64_t(cfg_.block_size) * kTopK * 4u;
        Status         st = g_.device(0).set_current();
        if (st.ok()) st = g_.stream(0).download_async(rs_[0].cand_ids.view(0, nb), pin_dl_[0].view(0, nb), nb);
        if (st.ok()) st = g_.stream(0).download_async(rs_[0].cand_vals.view(0, nb), pin_dl_[0].view(vo, nb), nb);
        if (st.ok()) st = g_.stream(0).synchronize();
        if (!st.ok()) return st;
        const auto* ip = reinterpret_cast<const int32_t*>(pin_dl_[0].host_ptr());
        const auto* vp = reinterpret_cast<const float*>(static_cast<const uint8_t*>(pin_dl_[0].host_ptr()) + vo);
        auto*       oi = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandI);
        auto*       ov = reinterpret_cast<float*>(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandV);
        for (uint32_t idx = 0; idx < k * kTopK; ++idx) {
            oi[idx] = ip[idx];
            float v = vp[idx] * cfg_.output_multiplier;
            ov[idx] = std::isfinite(v) ? v : -3.0e38f;
        }
        if (!(st = g_.stream(0).upload_async(pin_.view(kPinCandI, nb), cand_ids_dev_.view(0, nb), nb)).ok()) return st;
        return g_.stream(0).upload_async(pin_.view(kPinCandV, nb), cand_base_dev_.view(0, nb), nb);
    }
    // [P14-W3] TP == 2: on-device P2P exchange + merge (no host sync) whenever the per-rank EXL3 head can serve k rows.
    if (p2p_head_ok(k)) return head_and_top16_p2p(k);
    const bool direct = (tp_ == 1u && cfg_.output_multiplier == 1.0f);

    const bool kDflashHs     = fitq_dflash_hs_enabled();
    const bool kExl3DflashHs = exl3_dflash_hs_enabled();
    std::array<DeviceView, kQ4MaxTpRanks> out_ids{};
    std::array<DeviceView, kQ4MaxTpRanks> out_vals{};
    for (uint32_t r = 0; r < tp_; ++r) {
        out_ids[r]  = direct ? cand_ids_dev_.view(0, uint64_t(k) * kTopK * 4u)
                             : rs_[r].cand_ids.view(0, uint64_t(k) * kTopK * 4u);
        out_vals[r] = direct ? cand_base_dev_.view(0, uint64_t(k) * kTopK * 4u)
                             : rs_[r].cand_vals.view(0, uint64_t(k) * kTopK * 4u);
    }

    if (kDflashHs && g_.fitq_head_screen_top16_ready() && kernels::fitq_plain8_hs_top16_supported(k, g_.vocab_shard_size(), H)) {
        Status st = g_.project_lm_head_top16_fitq(h_final_.view(0, uint64_t(k) * H * 2u), k, out_ids, out_vals);
        if (!st.ok()) return st;
        if (direct) return g_.device(0).set_current();
    } else if (kExl3DflashHs && g_.exl3_head_screen_top16_ready() && kernels::exl3_hs_top16_supported(k, g_.vocab_shard_size(), H)) {
        Status st = g_.project_lm_head_top16_exl3(h_final_.view(0, uint64_t(k) * H * 2u), k, out_ids, out_vals);
        if (!st.ok()) return st;
        if (direct) return g_.device(0).set_current();
    } else {
        std::array<DeviceView, kQ4MaxTpRanks> shards{};
        Status st = g_.project_lm_head_f32(h_final_.view(0, uint64_t(k) * H * 2u), k, &shards, /*exact=*/false);
        if (!st.ok()) return st;

        const uint32_t vloc = g_.vocab_shard_size();
        for (uint32_t r = 0; r < tp_; ++r) {
            if (!(st = g_.device(r).set_current()).ok()) return st;
            if (qwen4_dflash_topk_w2_enabled()) {
                if (!(st = launch_err(k_dflash_subframe::launch_dflash_head_topk_chunked(
                                          g_.stream(r).native_handle(), shards[r].dev_ptr, out_ids[r].dev_ptr,
                                          out_vals[r].dev_ptr, k, vloc, kTopK, 0),
                                      "dflash head topk w2"))
                         .ok()) {
                    return st;
                }
            } else {
                RankScratch& s = rs_[r];
                k_dflash::hip_launch_dflash_top16(g_.stream(r).native_handle(), shards[r].dev_ptr, nullptr, s.s1_ids.dev_ptr(),
                                                  s.s1_vals.dev_ptr(), out_ids[r].dev_ptr, out_vals[r].dev_ptr, k, vloc,
                                                  kTop16Chunks, 0u);
            }
        }
        if (direct) return g_.device(0).set_current();
    }

    Status     st  = Status::Ok();
    const bool w11 = dflash_w11_enabled();
    {
        // [P15-W3] Async D2H of every rank's ids | vals into THAT rank's pinned staging, highest rank first (its copy
        // overlaps rank 0's), then ONE synchronize per rank: 2 * tp download_sync -> tp synchronize (TP = 2: 4 -> 2).
        // Only this function touches `pin_dl_`, and the host reads it strictly after the rank's synchronize.
        const uint64_t nb = uint64_t(k) * kTopK * 4u;
        const uint64_t vo = uint64_t(cfg_.block_size) * kTopK * 4u;  // vals offset inside pin_dl_[r]
        for (uint32_t ri = tp_; ri-- > 0u;) {
            if (!(st = g_.device(ri).set_current()).ok()) return st;
            if (!(st = g_.stream(ri).download_async(rs_[ri].cand_ids.view(0, nb), pin_dl_[ri].view(0, nb), nb)).ok()) return st;
            if (!(st = g_.stream(ri).download_async(rs_[ri].cand_vals.view(0, nb), pin_dl_[ri].view(vo, nb), nb)).ok()) return st;
        }
        for (uint32_t r = 0; r < tp_; ++r) {
            if (!(st = g_.device(r).set_current()).ok()) return st;
            if (!(st = g_.stream(r).synchronize()).ok()) return st;
            const uint8_t* const p = static_cast<const uint8_t*>(pin_dl_[r].host_ptr());
            // [P16-W11] the merge below reads the pinned landing zone directly (no h_ids_ / h_vals_ copy).
            if (!w11) {
                std::memcpy(h_ids_[r].data(), p, nb);
                std::memcpy(h_vals_[r].data(), p + vo, nb);
            }
        }
    }
    // [P16-W11] merged rows are written straight into the pinned candidate staging (no m_ids_ / m_vals_ + memcpy).
    int32_t* const o_ids  = w11 ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandI) : m_ids_.data();
    float* const   o_vals = w11 ? reinterpret_cast<float*>(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandV) : m_vals_.data();
    for (uint32_t i = 0; i < k; ++i) {
        m_pairs_.clear();
        for (uint32_t r = 0; r < tp_; ++r) {
            const int32_t* ip = h_ids_[r].data();
            const float*   vp = h_vals_[r].data();
            if (w11) {
                const uint8_t* const p = static_cast<const uint8_t*>(pin_dl_[r].host_ptr());
                ip = reinterpret_cast<const int32_t*>(p);
                vp = reinterpret_cast<const float*>(p + uint64_t(cfg_.block_size) * kTopK * 4u);
            }
            for (uint32_t j = 0; j < kTopK; ++j) {
                const size_t o = size_t(i) * kTopK + j;
                float v = vp[o] * cfg_.output_multiplier;
                if (!std::isfinite(v)) v = -3.0e38f;
                m_pairs_.emplace_back(v, ip[o] + static_cast<int32_t>(g_.vocab_shard_begin(r)));
            }
        }
        std::sort(m_pairs_.begin(), m_pairs_.end(), [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;  // desc by logit, ties -> low id
        });
        for (uint32_t j = 0; j < kTopK; ++j) {
            o_ids[size_t(i) * kTopK + j]  = m_pairs_[j].second;
            o_vals[size_t(i) * kTopK + j] = m_pairs_[j].first;
        }
    }
    if (!(st = g_.device(0).set_current()).ok()) return st;
    const uint64_t nb = uint64_t(k) * kTopK * 4u;
    if (!w11) {
        std::memcpy(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandI, m_ids_.data(), nb);
        std::memcpy(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandV, m_vals_.data(), nb);
    }
    if (!(st = g_.stream(0).upload_async(pin_.view(kPinCandI, nb), cand_ids_dev_.view(0, nb), nb)).ok()) return st;
    return g_.stream(0).upload_async(pin_.view(kPinCandV, nb), cand_base_dev_.view(0, nb), nb);
}

// ============================================================================
// [P14-W3] TP == 2 P2P head exchange (kernels: `k_dflash_p2p` in models/qwen4/kernels/qwen4_dflash.hip)
// ============================================================================

// Startup only. Leaves `p2p_` false (host merge) when TP != 2, MAGNETO_Q4_DFLASH_P2P=0, the per-rank EXL3 top-16 API is
// not compiled in, the EXL3 DFlash head is off / not built, or fine-grained VRAM is unavailable. Real HIP errors while
// zeroing the buffers are returned.
Status Qwen4DFlashDrafter::init_p2p() {
    p2p_ = false;
    if (tp_ != 2u) return Status::Ok();
    if (!qwen4_dflash_parse_p2p_env(std::getenv("MAGNETO_Q4_DFLASH_P2P"))) return Status::Ok();
    const uint32_t B = cfg_.block_size, H = cfg_.hidden_size;
    const char*    why = nullptr;
    const P2pHead  head = p2p_head_kind(g_);
    if (head == P2pHead::None) {
        // [P17-W1] name the first missing piece of the backend the target actually uses.
        if (g_.fitq_head_screen_top16_ready()) {
            why = !kHasFitqRankTop16 ? "Qwen4Graph::project_lm_head_top16_fitq_rank not available in this build"
                                     : "MAGNETO_Q4_DFLASH_FITQ_P2P_P17=0";
        } else if (!kHasExl3RankTop16) {
            why = "Qwen4Graph::project_lm_head_top16_exl3_rank not available in this build";
        } else if (!exl3_dflash_hs_enabled()) {
            why = "MAGNETO_EXL3_DFLASH_HS=0";
        } else {
            why = "target has no EXL3 / FITQ HeadScreen top-16 tables";
        }
    } else if ((uint64_t(H) * 2u) % 16u != 0u) {
        why = "hidden row bytes not a multiple of 16";
    } else if (head == P2pHead::Fitq &&
               !kernels::fitq_plain8_hs_top16_supported(std::min<uint32_t>(B, 16u), g_.vocab_shard_size(), H)) {
        why = "FITQ HeadScreen top-16 does not support this vocab shard / hidden size";
    }
    if (why != nullptr) {
        std::fprintf(stderr, "[qwen4_dflash] TP=2 P2P head off (%s): host top-16 merge\n", why);
        return Status::Ok();
    }
    namespace kp = k_dflash_p2p;
    const uint64_t hid_bytes = kp::kFlagBytes + uint64_t(B) * H * 2u;
    const uint64_t top_bytes = kp::kFlagBytes + 2u * uint64_t(B) * kTopK * 4u;
    HipDevice&     d0        = g_.device(0);
    HipDevice&     d1        = g_.device(1);

    // rank 1 owns the hidden receive buffer (written by rank 0), rank 0 the top-16 receive buffer (written by rank 1).
    Status a = d1.set_current();
    if (!a.ok()) return a;
    a = d1.alloc_finegrained(hid_bytes, &p2p_hid_recv_);
    if (a.ok()) a = d1.alloc_device(kp::kCtrlBytes, &p2p_ctrl_[1]);
    if (a.ok()) {
        if (!(a = d0.set_current()).ok()) return a;
        a = d0.alloc_finegrained(top_bytes, &p2p_top_recv_);
        if (a.ok()) a = d0.alloc_device(kp::kCtrlBytes, &p2p_ctrl_[0]);
    }
    if (!a.ok()) {
        p2p_hid_recv_.reset();
        p2p_top_recv_.reset();
        p2p_ctrl_[0].reset();
        p2p_ctrl_[1].reset();
        std::fprintf(stderr, "[qwen4_dflash] TP=2 P2P head off (buffer allocation: %s): host top-16 merge\n",
                     a.message.c_str());
        return d0.set_current();
    }
    scratch_bytes_ += hid_bytes + top_bytes + 2u * kp::kCtrlBytes;

    // Joint zeroing of both ranks' flags / ctrl words (nothing is in flight yet).
    Status st = d1.set_current();
    if (st.ok()) st = g_.stream(1).memset_async(p2p_hid_recv_.view(0, hid_bytes), 0u, hid_bytes);
    if (st.ok()) st = g_.stream(1).memset_async(p2p_ctrl_[1].view(0, kp::kCtrlBytes), 0u, kp::kCtrlBytes);
    if (st.ok()) st = g_.stream(1).synchronize();
    if (st.ok()) st = d0.set_current();
    if (st.ok()) st = g_.stream(0).memset_async(p2p_top_recv_.view(0, top_bytes), 0u, top_bytes);
    if (st.ok()) st = g_.stream(0).memset_async(p2p_ctrl_[0].view(0, kp::kCtrlBytes), 0u, kp::kCtrlBytes);
    if (st.ok()) st = g_.stream(0).synchronize();
    if (!st.ok()) return st;
    p2p_spin_ = g_.options().p2p_spin_limit;
    p2p_      = true;
    std::fprintf(stderr, "[qwen4_dflash] TP=2 P2P head on (%s HeadScreen top-16): on-device top-16 exchange + paired "
                         "full-proposal HipGraph (MAGNETO_Q4_DFLASH_P2P=0 keeps the host merge)\n",
                 head == P2pHead::Fitq ? "FITQ" : "EXL3");
    return Status::Ok();
}

bool Qwen4DFlashDrafter::p2p_head_ok(uint32_t k) const noexcept {
    if (!(p2p_ && tp_ == 2u && k >= 1u && k <= cfg_.block_size && k <= g_.logits_rows_capacity())) return false;
    switch (p2p_head_kind(g_)) {
        case P2pHead::Exl3: return kernels::exl3_hs_top16_supported(k, g_.vocab_shard_size(), cfg_.hidden_size);
        case P2pHead::Fitq: return kernels::fitq_plain8_hs_top16_supported(k, g_.vocab_shard_size(), cfg_.hidden_size);
        case P2pHead::None: break;
    }
    return false;
}

// An enqueue / launch failed part-way. Outside a capture some P2P kernels may already be queued, so the two ranks' epoch
// counters can no longer be trusted: P2P stays off for the rest of the process (host merge from the next proposal on).
// No queued wait is left without its push:
//   * eager (`head_and_top16_p2p`): every wait is enqueued only AFTER its matching push, so a failure can at worst leave
//     a push nobody consumes;
//   * paired graph replay (`run_block`): rank 0's half is always launched first and contains a wait on rank 1's top-16
//     push; if rank 1's half then fails to launch, `p2p_replay_recover` enqueues that push (and the matching hidden wait)
//     on rank 1 before this is called. Only if even that recovery fails can rank 0 spin (unbounded with
//     p2p_spin_limit == 0); `p2p_orphan_wait_` then keeps `p2p_check_errors` from synchronizing on it.
// Inside a capture nothing executed (the capture is discarded and that graph key turns eager), so P2P stays on.
Status Qwen4DFlashDrafter::p2p_fail(const Status& why) {
    if (g_.stream(0).is_capturing() || g_.stream(1).is_capturing()) return why;
    if (p2p_) {
        p2p_       = false;
        tp2_ready_ = false;  // [P29W5] no paired proposal can run the sharded body any more: stop mirroring the half rings
        ++stats_.p2p_enqueue_failures;
        std::fprintf(stderr, "[qwen4_dflash] TP=2 P2P head disabled after an enqueue failure (%s): host top-16 merge\n",
                     why.message.c_str());
    }
    return why;
}

// [P29W2] Unchanged for the hoisted top-16 pair (same pushes / waits, only reordered on rank 0) AND for the greedy argmax pair:
// its rank 1 -> rank 0 return rides the same top-16 epoch channel (rank 0's merge_argmax waits on p2p_top_recv_'s flag with
// p2p_ctrl_[0][1]), so the stale push_top16 below completes it too (stale payload; that proposal fails and is discarded).
Status Qwen4DFlashDrafter::p2p_replay_recover() {
    namespace kp = k_dflash_p2p;
    const uint32_t k       = std::max<uint32_t>(1u, pack_k_);  // the k the paired graph was captured with
    const uint64_t top_cap = uint64_t(cfg_.block_size) * kTopK * 4u;
    uint8_t* const hid1    = static_cast<uint8_t*>(p2p_hid_recv_.dev_ptr());  // rank 1 VRAM (its inbound hidden flag)
    uint8_t* const top0    = static_cast<uint8_t*>(p2p_top_recv_.dev_ptr());  // rank 0 VRAM (its inbound top-16 flag)
    void* const    hs1     = g_.stream(1).native_handle();
    Status         st      = g_.device(1).set_current();
    if (st.ok() && !tp2_run_) {
        st = launch_err(kp::launch_dflash_p2p_wait_flag(hs1, hid1, p2p_ctrl_[1].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18()),
                        "p2p recover: wait hidden");
    }
    // [P29W5] a sharded pair: rank 0's half waits in every AllReduce of the block body (no hidden push): feed them with
    // zero-contribution AllReduces on rank 1 (stale result, the proposal is discarded), then the top-16 push below.
    if (st.ok() && tp2_run_ && tp2_) {
        st = tp2_balance_p29w5(1u, tp2_->n_ar);
        if (st.ok()) st = g_.device(1).set_current();
    }
    if (st.ok()) {
        st = launch_err(kp::launch_dflash_p2p_push_top16(hs1, rs_[1].cand_ids.dev_ptr(), rs_[1].cand_vals.dev_ptr(),
                                                         top0 + kp::kFlagBytes, top0 + kp::kFlagBytes + top_cap, k, top0,
                                                         p2p_ctrl_[1].dev_ptr()),
                        "p2p recover: push top16");
    }
    const Status d0 = g_.device(0).set_current();
    if (st.ok()) st = d0;
    if (!st.ok()) {
        std::fprintf(stderr, "[qwen4_dflash] TP=2 P2P replay recovery failed (%s): rank 0 may stay blocked\n",
                     st.message.c_str());
    }
    return st;
}

Status Qwen4DFlashDrafter::p2p_check_errors() {
    if (p2p_orphan_wait_ || !p2p_ctrl_[0].valid() || !p2p_ctrl_[1].valid()) return Status::Ok();
    uint64_t ew[2] = {0u, 0u};
    for (uint32_t r = 0; r < 2u; ++r) {
        Status st = g_.device(r).set_current();
        if (st.ok()) st = g_.stream(r).download_sync(p2p_ctrl_[r].view(16u, 8u), &ew[r], 8u);  // ctrl[2]
        // [P29W5] the sharded body's AllReduce error word (bit 1 here: an AllReduce wait timed out on this rank).
        if (st.ok() && tp2_ != nullptr && tp2_->ar[r].created()) {
            uint32_t ae = 0u;
            st = k_p2p::p2p_allreduce_read_error(g_.stream(r), tp2_->ar[r], &ae);
            if (st.ok() && ae != 0u) ew[r] |= 2u;
        }
        if (!st.ok()) {
            (void)g_.device(0).set_current();
            return st;
        }
    }
    if (Status st = g_.device(0).set_current(); !st.ok()) return st;
    if ((ew[0] | ew[1]) == 0u) return Status::Ok();
    const Status e = err(ErrorCode::BackendError, "TP=2 P2P wait timed out (ctrl error words: rank0=" +
                                                  std::to_string(ew[0]) + ", rank1=" + std::to_string(ew[1]) + ")");
    return p2p_fail(e);
}

// Launches only (graph-capturable, no host sync). Enqueue order (every wait AFTER its matching push):
//   rank 0: push h_final_[0, k) -> rank 1          (posts rank 1's hidden flag)
//   rank 1: wait hidden -> lm_head shard top-16 -> push top-16 -> rank 0   (posts rank 0's top-16 flag)
//   rank 0: lm_head shard top-16 -> wait top-16 -> merge into cand_ids_dev_ / cand_base_dev_
// Leaves device 0 current.
// [P29W2] Rank 0's hidden push (the first launch of `head_and_top16_p2p`, or hoisted before sel_proj_ by `sel_and_top16`, or the
// first launch of the TP == 2 greedy head). Leaves device 0 current.
Status Qwen4DFlashDrafter::p2p_push_hidden(uint32_t k) {
    namespace kp = k_dflash_p2p;
    // [P29W5] the sharded body left the identical final-normed rows on BOTH ranks: no push (and rank 1 skips the matching wait),
    // so the hidden epoch channel simply does not advance on either side.
    if (tp2_run_) return g_.device(0).set_current();
    const uint64_t hb   = uint64_t(k) * cfg_.hidden_size * 2u;
    uint8_t* const hid1 = static_cast<uint8_t*>(p2p_hid_recv_.dev_ptr());  // rank 1 VRAM
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;  // nothing enqueued yet
    st = launch_err(kp::launch_dflash_p2p_push_bf16(g_.stream(0).native_handle(), h_final_.dev_ptr(), hid1 + kp::kFlagBytes, hb,
                                                    hid1, p2p_ctrl_[0].dev_ptr()),
                    "p2p push hidden");
    if (!st.ok()) return p2p_fail(st);
    return Status::Ok();
}

// [P29W2] Selector projection + top-16 head. TP == 2 with the P2P head serving k and head_p29w2_ != legacy: rank 0 pushes the
// hidden rows FIRST (rank 1's lm_head shard overlaps rank 0's sel_proj_; same kernels, same buffers, same math), then the
// projection, then the rest of the exchange. A failure after the push turns P2P off (p2p_fail): the pushed epoch has no consumer.
Status Qwen4DFlashDrafter::sel_and_top16(uint32_t k) {
    Status st = Status::Ok();
    if (head_p29w2_ != kQ4DfHeadLegacyP29W2 && p2p_head_ok(k)) {
        if (!(st = p2p_push_hidden(k)).ok()) return st;
        st = lin(sel_proj_, h_final_.dev_ptr(), sel_proj_f32_.dev_ptr(), k, true, cfg_.selector_rank, 0);
        if (!st.ok()) return p2p_fail(st);
        return head_and_top16_p2p(k, /*hid_pushed=*/true);
    }
    if (!(st = lin(sel_proj_, h_final_.dev_ptr(), sel_proj_f32_.dev_ptr(), k, true, cfg_.selector_rank, 0)).ok()) return st;
    return head_and_top16(k);
}

void Qwen4DFlashDrafter::set_argmax_project_fn(ArgmaxProjectFn fn) { argmax_project_fn_ = std::move(fn); }

Status Qwen4DFlashDrafter::call_rank_argmax(uint32_t r, const DeviceView& hidden, uint32_t k, const DeviceView& ids,
                                            const DeviceView& vals) {
    Status st = g_.device(r).set_current();
    if (!st.ok()) return st;
    if (argmax_project_fn_) {
        return argmax_project_fn_(r, g_.stream(r).native_handle(), hidden.dev_ptr, ids.dev_ptr, vals.dev_ptr, k);
    }
    // [P30] FITQ exact argmax head when selected; every other case is the Phase 29 EXL3 call, byte for byte (incl. its errors).
    // [P31W1] TP == 2: inside a FitqDfArgmaxP31Scope, so the target's pipeline runs the cross-rank seed-threshold exchange for this
    // head (both ranks: head_greedy calls this for rank 1 and rank 0 with the same k => the exchange epochs stay paired).
    if (argmax_head_kind(g_, k, cfg_.hidden_size) == ArgmaxHead::Fitq) {
        const kernels::FitqDfArgmaxP31Scope p31_scope(tp_ == 2u);
        return call_fitq_rank_argmax(g_, r, hidden, k, ids, vals);
    }
    return call_exl3_rank_argmax(g_, r, hidden, k, ids, vals);
}

bool Qwen4DFlashDrafter::argmax_head_ready(uint32_t k) const noexcept {
    if (k == 0u || k > k_dflash_p29w2::kAmMaxRows || k > cfg_.block_size || k > g_.logits_rows_capacity()) return false;
    if (argmax_project_fn_) return true;
    // [P30] EXL3 (unchanged Phase 29 predicate) or the FITQ exact argmax head (MAGNETO_Q4_DF_FITQ_ARGMAX_P30).
    return argmax_head_kind(g_, k, cfg_.hidden_size) != ArgmaxHead::None;
}

bool Qwen4DFlashDrafter::greedy_tp_ready(uint32_t k) const noexcept {
    if (tp_ == 1u) return cfg_.output_multiplier == 1.0f && rs_.size() >= 1u;  // == the TP == 1 `full` condition
    if (tp_ == 2u) {
        // the P2P head is up for k rows (hidden channel + top-16 epoch channel) and both parity slots fit its payload area
        return p2p_head_ok(k) && rs_.size() >= 2u && p2p_top_recv_.valid() &&
               p2p_top_recv_.size() >= k_dflash_p2p::kFlagBytes + k_dflash_p29w2::kAmPayloadBytes;
    }
    return false;
}

uint32_t Qwen4DFlashDrafter::pick_head_p29w2(uint32_t k, uint32_t cut_q, bool single_round) const noexcept {
    const int mode = qwen4_df_head_greedy_p29w2_mode();
    if (mode <= 0) return kQ4DfHeadLegacyP29W2;
    Qwen4DfHeadCtxP29W2 c;
    c.single_round  = single_round;
    c.cut_q         = cut_q;
    c.step_tau      = opts_.step_tau;
    c.tree_tab      = tree_tab_;
    c.selector_rank = cfg_.selector_rank;
    c.softcap       = cfg_.softcap;
    c.argmax_ready  = single_round && argmax_head_ready(k);
    c.tp_ready      = single_round && greedy_tp_ready(k);
    return qwen4_df_head_variant_p29w2(mode, c);
}

// [P29W2] Greedy argmax head (head_p29w2_ == kQ4DfHeadGreedyP29W2; launches only, graph-capturable, leaves device 0 current).
//   TP == 1: rank-0 argmax -> k_dflash_greedy_finalize_p29w2 -> d_out_pack_.
//   TP == 2: rank 0 push hidden -> rank 1 wait hidden, argmax shard, push (id, val) into rank 0's top-16 receive parity slot
//            (SAME epoch channel as the top-16 return) -> rank 0 argmax shard -> wait + merge -> d_out_pack_.
// Both: [nk | ids | probs] exactly as launch_select(temp 0, cum_cut 0) on the legacy candidates (qwen4_dflash_q8.hpp (5)).
Status Qwen4DFlashDrafter::head_greedy(uint32_t k, bool ignore_eos) {
    namespace kq = k_dflash_p29w2;
    const uint64_t hb      = uint64_t(k) * cfg_.hidden_size * 2u;
    const uint64_t ob      = uint64_t(k) * 4u;
    uint8_t* const out     = static_cast<uint8_t*>(d_out_pack_.dev_ptr());
    const float    softcap = cfg_.softcap > 0.0f ? cfg_.softcap : 0.0f;  // == launch_select's
    const uint32_t ig      = ignore_eos ? 1u : 0u;
    Status         st      = Status::Ok();
    if (tp_ == 1u) {
        if (!(st = call_rank_argmax(0u, h_final_.view(0, hb), k, rs_[0].cand_ids.view(0, ob), rs_[0].cand_vals.view(0, ob))).ok()) {
            return st;
        }
        if (!(st = g_.device(0).set_current()).ok()) return st;
        return launch_err(kq::launch_dflash_greedy_finalize_p29w2(g_.stream(0).native_handle(), rs_[0].cand_ids.dev_ptr(),
                                                                  rs_[0].cand_vals.dev_ptr(),
                                                                  static_cast<int32_t>(g_.vocab_shard_begin(0)),
                                                                  cfg_.output_multiplier, softcap, cfg_.vocab_size, eos_token_, ig,
                                                                  k, out, out + kOutIdsOff, out + kOutProbsOff),
                          "dflash greedy finalize");
    }

    namespace kp = k_dflash_p2p;
    uint8_t* const hid1 = static_cast<uint8_t*>(p2p_hid_recv_.dev_ptr());  // rank 1 VRAM
    uint8_t* const top0 = static_cast<uint8_t*>(p2p_top_recv_.dev_ptr());  // rank 0 VRAM (flag line + parity slots)
    if (!(st = p2p_push_hidden(k)).ok()) return st;

    if (!(st = g_.device(1).set_current()).ok()) return p2p_fail(st);
    void* const hs1 = g_.stream(1).native_handle();
    if (!tp2_run_) {  // [P29W5] sharded body: rank 1 already holds the rows (no hidden push / wait)
        st = launch_err(kp::launch_dflash_p2p_wait_flag(hs1, hid1, p2p_ctrl_[1].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18()),
                        "p2p wait hidden");
        if (!st.ok()) return p2p_fail(st);
    }
    const DeviceView hid_r1 = tp2_run_ ? DeviceView{tp2_->rk[1].hfin, hb} : p2p_hid_recv_.view(kp::kFlagBytes, hb);
    st = call_rank_argmax(1u, hid_r1, k, rs_[1].cand_ids.view(0, ob), rs_[1].cand_vals.view(0, ob));
    if (!st.ok()) return p2p_fail(st);
    if (!(st = g_.device(1).set_current()).ok()) return p2p_fail(st);
    st = launch_err(kq::launch_dflash_p2p_push_argmax_p29w2(hs1, rs_[1].cand_ids.dev_ptr(), rs_[1].cand_vals.dev_ptr(), k, top0,
                                                            p2p_ctrl_[1].dev_ptr()),
                    "p2p push argmax");
    if (!st.ok()) return p2p_fail(st);

    st = call_rank_argmax(0u, h_final_.view(0, hb), k, rs_[0].cand_ids.view(0, ob), rs_[0].cand_vals.view(0, ob));
    if (!st.ok()) return p2p_fail(st);
    if (!(st = g_.device(0).set_current()).ok()) return p2p_fail(st);
    st = launch_err(kq::launch_dflash_p2p_merge_argmax_p29w2(
                        g_.stream(0).native_handle(), rs_[0].cand_ids.dev_ptr(), rs_[0].cand_vals.dev_ptr(),
                        static_cast<int32_t>(g_.vocab_shard_begin(0)), top0, static_cast<int32_t>(g_.vocab_shard_begin(1)),
                        p2p_ctrl_[0].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18(), cfg_.output_multiplier, softcap,
                        cfg_.vocab_size, eos_token_, ig, k, out, out + kOutIdsOff, out + kOutProbsOff),
                    "p2p merge argmax");
    if (!st.ok()) return p2p_fail(st);
    return Status::Ok();
}

Status Qwen4DFlashDrafter::head_and_top16_p2p(uint32_t k, bool hid_pushed, const k_dflash_p29w4::DfSelArgsP29W4* sel) {
    namespace kp = k_dflash_p2p;
    const uint32_t H       = cfg_.hidden_size;
    const uint64_t hb      = uint64_t(k) * H * 2u;
    const uint64_t ob      = uint64_t(k) * kTopK * 4u;
    const uint64_t top_cap = uint64_t(cfg_.block_size) * kTopK * 4u;
    uint8_t* const hid1    = static_cast<uint8_t*>(p2p_hid_recv_.dev_ptr());  // rank 1 VRAM
    uint8_t* const top0    = static_cast<uint8_t*>(p2p_top_recv_.dev_ptr());  // rank 0 VRAM
    void* const    top_ids = top0 + kp::kFlagBytes;
    void* const    top_val = top0 + kp::kFlagBytes + top_cap;
    void* const    hs0     = g_.stream(0).native_handle();
    void* const    hs1     = g_.stream(1).native_handle();

    Status st = Status::Ok();
    if (!hid_pushed && !(st = p2p_push_hidden(k)).ok()) return st;  // [P29W2] else hoisted by sel_and_top16

    if (!(st = g_.device(1).set_current()).ok()) return p2p_fail(st);
    if (!tp2_run_) {  // [P29W5] sharded body: rank 1 already holds the rows (no hidden push / wait)
        st = launch_err(kp::launch_dflash_p2p_wait_flag(hs1, hid1, p2p_ctrl_[1].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18()),
                        "p2p wait hidden");
        if (!st.ok()) return p2p_fail(st);
    }
    const P2pHead    head   = p2p_head_kind(g_);  // [P17-W1] EXL3 or FITQ per-rank top-16 (both: rank-local ids, raw logits)
    const DeviceView hid_r1 = tp2_run_ ? DeviceView{tp2_->rk[1].hfin, hb} : p2p_hid_recv_.view(kp::kFlagBytes, hb);
    st = call_p2p_rank_top16(g_, head, 1u, hid_r1, k, rs_[1].cand_ids.view(0, ob), rs_[1].cand_vals.view(0, ob));
    if (!st.ok()) return p2p_fail(st);
    if (!(st = g_.device(1).set_current()).ok()) return p2p_fail(st);
    st = launch_err(kp::launch_dflash_p2p_push_top16(hs1, rs_[1].cand_ids.dev_ptr(), rs_[1].cand_vals.dev_ptr(), top_ids,
                                                     top_val, k, top0, p2p_ctrl_[1].dev_ptr()),
                    "p2p push top16");
    if (!st.ok()) return p2p_fail(st);

    if (!(st = g_.device(0).set_current()).ok()) return p2p_fail(st);
    st = call_p2p_rank_top16(g_, head, 0u, h_final_.view(0, hb), k, rs_[0].cand_ids.view(0, ob), rs_[0].cand_vals.view(0, ob));
    if (!st.ok()) return p2p_fail(st);
    if (!(st = g_.device(0).set_current()).ok()) return p2p_fail(st);
    if (head_p29w2_ != kQ4DfHeadLegacyP29W2 && sel != nullptr) {
        // [P29W4] (1B) wait + merge + candidate selector in ONE launch (same epoch advance / error bit, same candidate table in
        // cand_ids_dev_ / cand_base_dev_, same packed selector output). The caller (sel_top16_select) checked the contract.
        st = launch_err(k_dflash_p29w4::launch_dflash_p2p_wait_merge_select_p29w4(
                            hs0, top0, p2p_ctrl_[0].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18(), rs_[0].cand_ids.dev_ptr(),
                            rs_[0].cand_vals.dev_ptr(), static_cast<int32_t>(g_.vocab_shard_begin(0)), top_ids, top_val,
                            static_cast<int32_t>(g_.vocab_shard_begin(1)), kTopK, cfg_.output_multiplier, cand_ids_dev_.dev_ptr(),
                            cand_base_dev_.dev_ptr(), k, *sel),
                        "p2p wait + merge top16 + select");
        if (!st.ok()) return p2p_fail(st);
        return Status::Ok();
    }
    if (head_p29w2_ != kQ4DfHeadLegacyP29W2) {
        // [P29W2] wait + merge in ONE single-wave launch (same epoch advance / error bit, 0-bit-diff candidates).
        st = launch_err(k_dflash_p29w2::launch_dflash_p2p_wait_merge_top16_p29w2(
                            hs0, top0, p2p_ctrl_[0].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18(), rs_[0].cand_ids.dev_ptr(),
                            rs_[0].cand_vals.dev_ptr(), static_cast<int32_t>(g_.vocab_shard_begin(0)), top_ids, top_val,
                            static_cast<int32_t>(g_.vocab_shard_begin(1)), kTopK, cfg_.output_multiplier, cand_ids_dev_.dev_ptr(),
                            cand_base_dev_.dev_ptr(), k),
                        "p2p wait + merge top16");
        if (!st.ok()) return p2p_fail(st);
        return Status::Ok();
    }
    st = launch_err(kp::launch_dflash_p2p_wait_flag(hs0, top0, p2p_ctrl_[0].dev_ptr(), p2p_spin_, qwen4_df_p2p_relax_p18()),
                    "p2p wait top16");
    if (!st.ok()) return p2p_fail(st);
    st = launch_err(kp::launch_dflash_p2p_merge_top16(hs0, rs_[0].cand_ids.dev_ptr(), rs_[0].cand_vals.dev_ptr(),
                                                      static_cast<int32_t>(g_.vocab_shard_begin(0)), top_ids, top_val,
                                                      static_cast<int32_t>(g_.vocab_shard_begin(1)), kTopK,
                                                      cfg_.output_multiplier, cand_ids_dev_.dev_ptr(),
                                                      cand_base_dev_.dev_ptr(), k),
                    "p2p merge top16");
    if (!st.ok()) return p2p_fail(st);
    return Status::Ok();
}

// ============================================================================
// [P29W5] TP == 2 sharded DFlash2 body (MAGNETO_Q4_DF_TP2_BODY_P29W5; design notes in qwen4_dflash.hpp)
// ============================================================================

Status Qwen4DFlashDrafter::init_tp2_p29w5() {
    tp2_ready_     = false;
    tp2_run_       = false;
    tp2_fitq_q4_   = false;
    tp2_fitq_kept_ = false;
    tp2_f32ar_     = false;
    tp2_.reset();
    if (tp_ != 2u || !p2p_ || !qwen4_df_tp2_body_p29w5_enabled()) return Status::Ok();
    namespace k5 = k_dflash_p29w5;
    const Qwen4DFlashConfig& c   = cfg_;
    const uint32_t           H   = c.hidden_size, I = c.intermediate_size, hd = c.head_dim;
    const uint32_t           qd  = c.num_q_heads * hd, kvd = c.num_kv_heads * hd;
    const uint32_t           G   = c.conv_group_size != 0u ? H / c.conv_group_size : 0u;
    const uint32_t           kp  = 2u * c.conv_kernel_size * G;
    const char*              why = nullptr;
    if (!q8_) {
        why = "needs the load-time Q8_0 / Q4_0 linears (native FITQ / BF16 tiers keep the rank-0 body)";
    } else if (!qwen4_df_tp2_shard_ok_p29w5(c.num_q_heads, c.num_kv_heads, hd, H, I, c.block_size)) {
        why = "unsupported shard geometry";
    } else if (c.num_layers == 0u || layers_.size() != c.num_layers || !final_norm_.valid() || G == 0u ||
               c.conv_kernel_size == 0u || rs_.size() < 2u) {
        why = "incomplete drafter state";
    } else {
        const uint32_t lb = layers_[0].qkv8.bits;
        for (const Layer& L : layers_) {
            const bool mats = L.qkv8.valid() && L.o8.valid() && L.gu8.valid() && L.down8.valid() && L.akp8.valid() &&
                              L.mkp8.valid();
            const bool dims = mats && L.qkv8.rows == qd + 2u * kvd && L.qkv8.cols == H && L.o8.rows == H && L.o8.cols == qd &&
                              L.gu8.rows == 2u * I && L.gu8.cols == H && L.down8.rows == H && L.down8.cols == I &&
                              L.akp8.rows == kp && L.akp8.cols == H && L.mkp8.rows == kp && L.mkp8.cols == H;
            const bool bits = dims && (lb == 4u || lb == 8u) && L.qkv8.bits == lb && L.o8.bits == lb && L.gu8.bits == lb &&
                              L.down8.bits == lb && (L.akp8.bits == 4u || L.akp8.bits == 8u) &&
                              (L.mkp8.bits == 4u || L.mkp8.bits == 8u);
            const bool cuts = bits && k5::p29w5_col_slice_ok(lb, H, qd, 0u, qd / 2u) &&
                              k5::p29w5_col_slice_ok(lb, H, qd, qd / 2u, qd / 2u) && k5::p29w5_col_slice_ok(lb, H, I, 0u, I / 2u) &&
                              k5::p29w5_col_slice_ok(lb, H, I, I / 2u, I / 2u) &&
                              k5::p29w5_row_slice_ok(L.qkv8.rows, qd / 2u, qd / 2u) &&
                              k5::p29w5_row_slice_ok(L.qkv8.rows, qd + kvd / 2u, kvd / 2u) &&
                              k5::p29w5_row_slice_ok(L.gu8.rows, I + I / 2u, I / 2u);
            const bool vecs = L.ln1.valid() && L.ln2.valid() && L.q_norm.valid() && L.k_norm.valid() && L.a_base.valid() &&
                              L.m_base.valid();
            if (!(cuts && vecs)) {
                why = "unexpected layer layout";
                break;
            }
        }
    }
    if (why != nullptr) {
        std::fprintf(stderr, "[qwen4_dflash] TP=2 sharded DFlash2 body off (%s): rank-0 body + P2P head\n", why);
        return Status::Ok();
    }
    // [P30W2] FITQ -> Q4_0 linears (the shipped DFlash2-FITQ-t6) on a non-EXL3 target: the sharded body measured slower (task-34235),
    // keep rank 0. tp2_fitq_q4_ marks a body built for exactly that case (opted in), so run_block re-checks the knob per proposal.
    // [P31W1] MAGNETO_Q4_DF_TP2_BODY_FITQ_P31 is a second opt-in for exactly that case (see the root-cause notes in qwen4_dflash.hpp).
    const bool target_exl3 = g_.config().is_exl3;
    const bool fitq_q4     = !bf16_weights_ && layers_[0].qkv8.bits == 4u && !target_exl3;
    const bool p30w2_in    = qwen4_df_tp2_body_fitq_p30w2_enabled();
    const bool p31_in      = qwen4_df_tp2_body_fitq_p31_enabled();
    // [P32] MAGNETO_Q4_DF_TP2_F32_AR_P32: F32 o_proj / down partials + F32 -> BF16 AllReduce. Usable when the F32-output linears cover
    // every sharded o_proj (N = H, K = qd / 2) / down (N = H, K = I / 2): M = B <= 8, K % 512, N % 16 (Q4_0 also needs the P29 knob:
    // the F32 Q4_0 linear is the P29 chain only). Latched here: the AllReduce payload and the F32 partial buffers depend on it.
    const uint32_t Bk        = c.block_size;
    const bool     f32_shape = Bk >= 1u && Bk <= 8u && (H % 16u) == 0u && ((qd / 2u) % 512u) == 0u && ((I / 2u) % 512u) == 0u &&
                               (layers_[0].qkv8.bits == 8u || k_dflash_p29::p29_linear_applies(Bk, H, qd / 2u));
    const bool     f32_usable = f32_shape && (layers_[0].qkv8.bits == 8u || q4_dflash_q4_opt_p29_enabled());
    const bool p32_on      = qwen4_df_tp2_f32_ar_p32_enabled();
    if (!qwen4_df_tp2_body_allowed_p32(true, !bf16_weights_, layers_[0].qkv8.bits, target_exl3, p30w2_in, p31_in, p32_on, f32_usable)) {
        tp2_fitq_kept_ = true;
        detail_p30w2::df_tp2_fitq_kept().fetch_add(1u, std::memory_order_relaxed);
        std::fprintf(stderr, "[qwen4_dflash] TP=2 sharded DFlash2 body off for the FITQ Q4_0 drafter (non-EXL3 target): rank-0 body + "
                             "P2P head (MAGNETO_Q4_DF_TP2_F32_AR_P32=1, MAGNETO_Q4_DF_TP2_BODY_FITQ_P31=1 or _P30W2=1 opts in)\n");
        return Status::Ok();
    }
    // [P32] the FITQ gate was lifted by F32-AR alone (neither older opt-in): counted like the P31 opt-in is not (distinct knob).
    tp2_f32ar_           = p32_on && f32_usable;
    const bool p31_optin = fitq_q4 && !p30w2_in && p31_in;  // [P31W1] built only because of the P31 opt-in (counter after success)
    std::unique_ptr<Tp2P29W5, Tp2DeleterP29W5> t(new Tp2P29W5());
    Status st = tp2_build_p29w5(*t);
    // Drain both ranks (startup copies / memsets / the AllReduce states' zeroing) whatever happened, then device 0 current.
    Status s1 = g_.device(1).set_current();
    if (s1.ok()) s1 = g_.stream(1).synchronize();
    Status s0 = g_.device(0).set_current();
    if (s0.ok()) s0 = g_.stream(0).synchronize();
    if (st.ok()) st = !s1.ok() ? s1 : s0;
    if (!st.ok()) {
        std::fprintf(stderr, "[qwen4_dflash] TP=2 sharded DFlash2 body off (setup failed: %s): rank-0 body + P2P head\n",
                     st.message.c_str());
        t.reset();
        tp2_f32ar_ = false;
        return g_.device(0).set_current();
    }
    scratch_bytes_ += t->rk[0].extra_bytes + t->rk[1].extra_bytes;
    std::fprintf(stderr,
                 "[qwen4_dflash] TP=2 sharded DFlash2 body on: %u/%u q/kv heads + I %u per rank, %u in-graph P2P AllReduces / draft "
                 "block (o/down AR %s), extra VRAM rank0 %.1f MiB / rank1 %.1f MiB (MAGNETO_Q4_DF_TP2_BODY_P29W5=0 keeps the "
                 "rank-0 body; MAGNETO_Q4_DF_TP2_F32_AR_P32=0 reduces BF16 partials)\n",
                 t->nq, t->nkv, t->I, t->n_ar, tp2_f32ar_ ? "F32->BF16" : "BF16", double(t->rk[0].extra_bytes) / 1048576.0,
                 double(t->rk[1].extra_bytes) / 1048576.0);
    tp2_         = std::move(t);
    tp2_ready_   = true;
    tp2_fitq_q4_ = fitq_q4;
    if (p31_optin) detail_p31w1::df_tp2_fitq_p31_optins().fetch_add(1u, std::memory_order_relaxed);
    return Status::Ok();
}

// Allocates every per-rank buffer, cuts the shards out of the rank-0 quantized matrices (copies on rank 0's stream; rank 1's shards
// go through a rank-0 temporary + hipMemcpyPeerAsync), replicates the small tensors to rank 1, creates + connects the AllReduce pair.
// The caller synchronizes both streams afterwards.
Status Qwen4DFlashDrafter::tp2_build_p29w5(Tp2P29W5& t) {
    namespace k5 = k_dflash_p29w5;
    namespace kq = k_dflash_q8;
    const Qwen4DFlashConfig& c  = cfg_;
    const uint32_t           H  = c.hidden_size, I = c.intermediate_size, hd = c.head_dim, B = c.block_size, L = c.num_layers;
    const uint32_t           qd = c.num_q_heads * hd, kvd = c.num_kv_heads * hd;
    const uint32_t           G  = H / c.conv_group_size, kp = 2u * c.conv_kernel_size * G;
    t.nq          = c.num_q_heads / 2u;
    t.nkv         = c.num_kv_heads / 2u;
    t.qd          = qd / 2u;
    t.kvd         = kvd / 2u;
    t.I           = I / 2u;
    t.n_ar        = 1u + 2u * L;
    t.plane_bytes = uint64_t(kKvRingCap) * t.kvd * 2u;
    t.slot_bytes  = uint64_t(L) * 2u * t.plane_bytes;
    // P21 activation region: the exact offsets block_body uses (full-model K bound => also past every shard activation).
    const uint32_t kmax_b = std::max({I, qd, H});
    t.p21_off = (kq::q8_act_bytes(B, kmax_b) + 255u) & ~uint64_t(255u);
    t.p21_sof = (kq::q8_act_scale_bytes(B, kmax_b) + 255u) & ~uint64_t(255u);
    for (uint32_t r = 0; r < 2u; ++r) t.dev_id[r] = g_.stream(r).device_id();

    const auto own = [&](uint32_t r, uint64_t bytes, void** out) -> Status {
        Status s = g_.device(r).set_current();
        if (!s.ok()) return s;
        DeviceBuffer b;
        if (!(s = g_.device(r).alloc_device(std::max<uint64_t>(bytes, 256u), &b)).ok()) return s;
        *out = b.dev_ptr();
        t.rk[r].extra_bytes += b.size();
        t.rk[r].own.push_back(std::move(b));
        return Status::Ok();
    };
    const auto mat_w_bytes = [](uint32_t bits, uint32_t rows, uint32_t cols) {
        return uint64_t(rows) * k5::p29w5_row_bytes_w(bits, cols);
    };
    const auto mat_s_bytes = [](uint32_t rows, uint32_t cols) { return uint64_t(rows) * k5::p29w5_row_bytes_s(cols); };

    // ---- 1. allocations (shard matrices, replicated tensors, half rings, staging, rank-1 workspaces) ----
    Status st = Status::Ok();
    for (uint32_t r = 0; r < 2u && st.ok(); ++r) {
        Tp2P29W5::Rank& R = t.rk[r];
        R.layers.resize(L);
        for (uint32_t l = 0; l < L && st.ok(); ++l) {
            const Layer&        S = layers_[l];
            Tp2P29W5::Lay&      Y = R.layers[l];
            const uint32_t      b = S.qkv8.bits;
            const auto shard = [&](Tp2P29W5::Mat* m, uint32_t rows, uint32_t cols) -> Status {
                m->rows = rows;
                m->cols = cols;
                m->bits = b;
                void*  w = nullptr;
                void*  s = nullptr;
                Status a = own(r, mat_w_bytes(b, rows, cols), &w);
                if (a.ok()) a = own(r, mat_s_bytes(rows, cols), &s);
                m->w = w;
                m->s = s;
                return a;
            };
            st = shard(&Y.qkv, t.qd + 2u * t.kvd, H);
            if (st.ok()) st = shard(&Y.o, H, t.qd);
            if (st.ok()) st = shard(&Y.gu, 2u * t.I, H);
            if (st.ok()) st = shard(&Y.down, H, t.I);
            if (!st.ok()) break;
            if (r == 0u) {  // rank 0 reads its replicated tensors in place
                Y.akp    = Tp2P29W5::Mat{S.akp8.w.dev_ptr(), S.akp8.s.dev_ptr(), S.akp8.rows, S.akp8.cols, S.akp8.bits};
                Y.mkp    = Tp2P29W5::Mat{S.mkp8.w.dev_ptr(), S.mkp8.s.dev_ptr(), S.mkp8.rows, S.mkp8.cols, S.mkp8.bits};
                Y.ln1    = S.ln1.dev_ptr();
                Y.ln2    = S.ln2.dev_ptr();
                Y.q_norm = S.q_norm.dev_ptr();
                Y.k_norm = S.k_norm.dev_ptr();
                Y.a_base = S.a_base.dev_ptr();
                Y.m_base = S.m_base.dev_ptr();
                continue;
            }
            const auto rep_mat = [&](Tp2P29W5::Mat* m, const Q8Lin& q) -> Status {
                *m      = Tp2P29W5::Mat{nullptr, nullptr, q.rows, q.cols, q.bits};
                void*  w = nullptr;
                void*  s = nullptr;
                Status a = own(1u, q.w.size(), &w);
                if (a.ok()) a = own(1u, q.s.size(), &s);
                m->w = w;
                m->s = s;
                return a;
            };
            const auto rep_vec = [&](const void** p, const DeviceBuffer& v) -> Status {
                void*  d = nullptr;
                Status a = own(1u, v.size(), &d);
                *p       = d;
                return a;
            };
            st = rep_mat(&Y.akp, S.akp8);
            if (st.ok()) st = rep_mat(&Y.mkp, S.mkp8);
            if (st.ok()) st = rep_vec(&Y.ln1, S.ln1);
            if (st.ok()) st = rep_vec(&Y.ln2, S.ln2);
            if (st.ok()) st = rep_vec(&Y.q_norm, S.q_norm);
            if (st.ok()) st = rep_vec(&Y.k_norm, S.k_norm);
            if (st.ok()) st = rep_vec(&Y.a_base, S.a_base);
            if (st.ok()) st = rep_vec(&Y.m_base, S.m_base);
        }
        if (!st.ok()) break;
        if (r == 0u) {
            R.final_norm = final_norm_.dev_ptr();
        } else {
            void* fnorm = nullptr;
            st          = own(1u, final_norm_.size(), &fnorm);
            R.final_norm = fnorm;
        }
        if (st.ok()) st = own(r, uint64_t(num_slots_) * t.slot_bytes, &R.kv);
        if (st.ok()) st = own(r, uint64_t(kKvRingCap) * 2u * L * t.kvd * 2u, &R.mirror);
    }
    if (!st.ok()) return st;

    // rank 0: the drafter's own rank-0 workspaces (sized for the full model, the same stream => no aliasing hazard)
    {
        Tp2P29W5::Rank& R = t.rk[0];
        R.x0        = x_[0].dev_ptr();
        R.x1        = x_[1].dev_ptr();
        R.n         = n_.dev_ptr();
        R.c         = c_.dev_ptr();
        R.dyn       = dyn_.dev_ptr();
        R.qkv       = qkv_.dev_ptr();
        R.q_rot     = q_rot_.dev_ptr();
        R.ml        = attn_ml_.dev_ptr();
        R.acc       = attn_acc_.dev_ptr();
        R.o         = o_out_.dev_ptr();
        R.mid       = mid_.dev_ptr();
        R.up        = up_.dev_ptr();
        R.hfin      = h_final_.dev_ptr();
        R.a8        = a8_.dev_ptr();
        R.a8s       = a8s_.dev_ptr();
        R.cnt       = attn_cnt_p29w4_.dev_ptr();
        R.cnt_cap   = attn_cnt_cap_p29w4_;
        R.ar_in0    = x_[0].dev_ptr();  // in place: rank 0's embedded block
        R.a8_bytes  = a8_.size();
        R.a8s_bytes = a8s_.size();
        R.mid_bytes = mid_.size();
        R.up_bytes  = up_.size();
        if (tp2_f32ar_ && !(st = own(0u, uint64_t(B) * H * 4u, &R.of32)).ok()) return st;  // [P32] F32 partial [B, H]
    }
    // rank 1: its own workspaces (shard-sized where it matters; the a8 / a8s layout mirrors rank 0's P21 offsets)
    {
        Tp2P29W5::Rank& R    = t.rk[1];
        const uint64_t  xb   = uint64_t(B) * H * 2u;
        const uint64_t  a8b  = std::max<uint64_t>(t.p21_off + k_dflash_p21::p21_act_bytes(B, H),
                                                  kq::q8_act_bytes(B, std::max({H, t.qd, t.I})));
        const uint64_t  a8sb = std::max<uint64_t>(t.p21_sof + k_dflash_p21::p21_act_scale_bytes(B, H),
                                                  kq::q8_act_scale_bytes(B, std::max({H, t.qd, t.I})));
        R.mid_bytes          = std::max<uint64_t>(uint64_t(B) * t.I * 2u, kq::q8_act_bytes(B, t.I));
        R.up_bytes           = std::max<uint64_t>(uint64_t(B) * t.I * 2u, kq::q8_act_scale_bytes(B, t.I));
        R.cnt_cap            = k_dflash_p29w4::p29w4_attn_counters_needed(t.nq);
        void* zero           = nullptr;
        const struct {
            void**   p;
            uint64_t bytes;
        } items[] = {
            {&R.x0, xb},
            {&R.x1, xb},
            {&R.n, xb},
            {&R.c, xb},
            {&R.o, xb},
            {&R.hfin, xb},
            {&zero, xb},
            {&R.dyn, uint64_t(B) * kp * 2u},
            {&R.qkv, uint64_t(B) * (t.qd + 2u * t.kvd) * 2u},
            {&R.q_rot, uint64_t(B) * t.qd * 2u},
            {&R.ml, uint64_t(kMaxAttnSplits) * t.nq * kAttnRowTiles * 8u},
            {&R.acc, uint64_t(kMaxAttnSplits) * t.nq * kAttnRowTiles * hd * 4u},
            {&R.mid, R.mid_bytes},
            {&R.up, R.up_bytes},
            {&R.a8, a8b},
            {&R.a8s, a8sb},
            {&R.cnt, uint64_t(R.cnt_cap) * 4u},
            {&R.step, 256u},
        };
        for (const auto& it : items) {
            if (!(st = own(1u, it.bytes, it.p)).ok()) return st;
        }
        R.ar_in0    = zero;
        if (tp2_f32ar_ && !(st = own(1u, uint64_t(B) * H * 4u, &R.of32)).ok()) return st;  // [P32] F32 partial [B, H]
        R.a8_bytes  = a8b;
        R.a8s_bytes = a8sb;
        // zero block (AllReduce contribution), one-pass attention counters (must start at 0), step params (deterministic)
        if (!(st = g_.device(1).set_current()).ok()) return st;
        HipStream& s1 = g_.stream(1);
        if (!(st = s1.memset_async(DeviceView{zero, xb}, 0u, xb)).ok()) return st;
        if (!(st = s1.memset_async(DeviceView{R.cnt, uint64_t(R.cnt_cap) * 4u}, 0u, uint64_t(R.cnt_cap) * 4u)).ok()) return st;
        if (!(st = s1.memset_async(DeviceView{R.step, 256u}, 0u, 256u)).ok()) return st;
        if (!(st = g_.device(1).alloc_pinned(uint64_t(kTp2PinSlotsP29W5) * kTp2StepBytesP29W5, &t.pin1)).ok()) return st;
        std::memset(t.pin1.host_ptr(), 0, t.pin1.size());
    }
    for (uint32_t r = 0; r < 2u; ++r) {
        Tp2P29W5::Rank& R = t.rk[r];
        R.p21_room        = R.a8_bytes >= t.p21_off + k_dflash_p21::p21_act_bytes(B, H) &&
                     R.a8s_bytes >= t.p21_sof + k_dflash_p21::p21_act_scale_bytes(B, H);
    }

    // ---- 2. shard / replicate (rank 0's stream; device 0 current) ----
    if (!(st = g_.device(0).set_current()).ok()) return st;
    HipStream&                s0  = g_.stream(0);
    void* const               hs0 = s0.native_handle();
    std::vector<DeviceBuffer> tmp;  // rank-0 temporaries of rank 1's shards (freed after every layer's drain)
    const auto d2d = [&](const void* src, void* dst, uint64_t bytes) -> Status {
        return s0.copy_d2d_async(DeviceView{const_cast<void*>(src), bytes}, DeviceView{dst, bytes}, bytes);
    };
    const auto peer = [&](const void* src0, void* dst1, uint64_t bytes) -> Status {
        return s0.copy_peer_async(DeviceView{const_cast<void*>(src0), bytes}, t.dev_id[0], DeviceView{dst1, bytes}, t.dev_id[1], bytes);
    };
    const auto slice2d = [&](const void* src, void* dst, const k5::Tp2SliceP29W5& sl) -> Status {
        k5::Tp2CopyRowsP29W5 a;
        a.src           = static_cast<const uint8_t*>(src) + sl.src_off;
        a.dst           = dst;
        a.src_row_pitch = sl.src_pitch;
        a.dst_row_pitch = sl.dst_pitch;
        a.row_bytes     = sl.row_bytes;
        a.rows          = sl.rows;
        a.planes        = 1u;
        return launch_err(k5::launch_dflash_tp2_copy_rows_p29w5(hs0, a), "tp2 weight column slice");
    };
    // Row ranges (row0, n) of `q` stacked into dst (w, s) on device 0.
    const auto rows_into = [&](const Q8Lin& q, std::initializer_list<std::pair<uint32_t, uint32_t>> ranges, void* dw,
                               void* ds) -> Status {
        const uint64_t rbw = k5::p29w5_row_bytes_w(q.bits, q.cols), rbs = k5::p29w5_row_bytes_s(q.cols);
        uint64_t       dr  = 0u;
        for (const auto& [r0, n] : ranges) {
            if (!k5::p29w5_row_slice_ok(q.rows, r0, n)) return bad("tp2 row slice out of range");
            Status a = d2d(static_cast<const uint8_t*>(q.w.dev_ptr()) + uint64_t(r0) * rbw, static_cast<uint8_t*>(dw) + dr * rbw,
                           uint64_t(n) * rbw);
            if (a.ok()) {
                a = d2d(static_cast<const uint8_t*>(q.s.dev_ptr()) + uint64_t(r0) * rbs, static_cast<uint8_t*>(ds) + dr * rbs,
                        uint64_t(n) * rbs);
            }
            if (!a.ok()) return a;
            dr += n;
        }
        return Status::Ok();
    };
    const auto cols_into = [&](const Q8Lin& q, uint32_t c0, uint32_t kc, void* dw, void* ds) -> Status {
        if (!k5::p29w5_col_slice_ok(q.bits, q.rows, q.cols, c0, kc)) return bad("tp2 column slice not representable");
        Status a = slice2d(q.w.dev_ptr(), dw, k5::p29w5_col_slice_w(q.bits, q.rows, q.cols, c0, kc));
        return a.ok() ? slice2d(q.s.dev_ptr(), ds, k5::p29w5_col_slice_s(q.bits, q.rows, q.cols, c0, kc)) : a;
    };
    for (uint32_t l = 0; l < L && st.ok(); ++l) {
        const Layer& S = layers_[l];
        for (uint32_t r = 0; r < 2u && st.ok(); ++r) {
            Tp2P29W5::Lay& Y = t.rk[r].layers[l];
            // Rank 0 writes its shard in place; rank 1's shard is assembled in a rank-0 temporary, then copied peer-to-peer.
            const auto put = [&](const Tp2P29W5::Mat& m, const std::function<Status(void*, void*)>& fill) -> Status {
                const uint64_t wb = mat_w_bytes(m.bits, m.rows, m.cols), sb = mat_s_bytes(m.rows, m.cols);
                if (r == 0u) return fill(const_cast<void*>(m.w), const_cast<void*>(m.s));
                DeviceBuffer tw, ts;
                Status       a = g_.device(0).alloc_device(wb, &tw);
                if (a.ok()) a = g_.device(0).alloc_device(sb, &ts);
                if (a.ok()) a = fill(tw.dev_ptr(), ts.dev_ptr());
                if (a.ok()) a = peer(tw.dev_ptr(), const_cast<void*>(m.w), wb);
                if (a.ok()) a = peer(ts.dev_ptr(), const_cast<void*>(m.s), sb);
                tmp.push_back(std::move(tw));
                tmp.push_back(std::move(ts));
                return a;
            };
            st = put(Y.qkv, [&](void* dw, void* ds) {
                return rows_into(S.qkv8, {{r * t.qd, t.qd}, {qd + r * t.kvd, t.kvd}, {qd + kvd + r * t.kvd, t.kvd}}, dw, ds);
            });
            if (st.ok()) st = put(Y.o, [&](void* dw, void* ds) { return cols_into(S.o8, r * t.qd, t.qd, dw, ds); });
            if (st.ok()) {
                st = put(Y.gu, [&](void* dw, void* ds) { return rows_into(S.gu8, {{r * t.I, t.I}, {I + r * t.I, t.I}}, dw, ds); });
            }
            if (st.ok()) st = put(Y.down, [&](void* dw, void* ds) { return cols_into(S.down8, r * t.I, t.I, dw, ds); });
            if (!st.ok() || r == 0u) continue;
            // replicated tensors -> rank 1
            st = peer(S.akp8.w.dev_ptr(), const_cast<void*>(Y.akp.w), S.akp8.w.size());
            if (st.ok()) st = peer(S.akp8.s.dev_ptr(), const_cast<void*>(Y.akp.s), S.akp8.s.size());
            if (st.ok()) st = peer(S.mkp8.w.dev_ptr(), const_cast<void*>(Y.mkp.w), S.mkp8.w.size());
            if (st.ok()) st = peer(S.mkp8.s.dev_ptr(), const_cast<void*>(Y.mkp.s), S.mkp8.s.size());
            if (st.ok()) st = peer(S.ln1.dev_ptr(), const_cast<void*>(Y.ln1), S.ln1.size());
            if (st.ok()) st = peer(S.ln2.dev_ptr(), const_cast<void*>(Y.ln2), S.ln2.size());
            if (st.ok()) st = peer(S.q_norm.dev_ptr(), const_cast<void*>(Y.q_norm), S.q_norm.size());
            if (st.ok()) st = peer(S.k_norm.dev_ptr(), const_cast<void*>(Y.k_norm), S.k_norm.size());
            if (st.ok()) st = peer(S.a_base.dev_ptr(), const_cast<void*>(Y.a_base), S.a_base.size());
            if (st.ok()) st = peer(S.m_base.dev_ptr(), const_cast<void*>(Y.m_base), S.m_base.size());
        }
        // drain before the temporaries die (startup only)
        const Status ds = s0.synchronize();
        if (st.ok()) st = ds;
        tmp.clear();
    }
    if (st.ok()) st = peer(final_norm_.dev_ptr(), const_cast<void*>(t.rk[1].final_norm), final_norm_.size());
    if (st.ok()) st = s0.synchronize();
    if (!st.ok()) return st;

    // ---- 3. the in-graph AllReduce pair (BF16 [B, H], one 512-thread block: the single-block design point at B <= 8) ----
    // [P32] tp2_f32ar_: the o_proj / down epochs carry the F32 partial (B * H * 4 B payload).
    const uint64_t payload = uint64_t(B) * H * (tp2_f32ar_ ? 4u : 2u);
    for (uint32_t r = 0; r < 2u; ++r) {
        if (!(st = g_.device(r).set_current()).ok()) return st;
        if (!(st = k_p2p::p2p_allreduce_create(g_.device(r), int32_t(r), payload, 1u, &t.ar[r])).ok()) return st;
        t.ar[r].spin_limit = p2p_spin_;
    }
    if (!(st = k_p2p::p2p_allreduce_connect(t.ar[0], t.ar[1])).ok()) return st;
    // ---- 4. mirror events (same-device record / cross-stream wait; never captured) ----
    if (!(st = g_.stream(0).create_event(false, &t.ev_extract)).ok()) return st;
    if (!(st = g_.stream(1).create_event(false, &t.ev_copied)).ok()) return st;
    return g_.device(0).set_current();
}

// Both half rings <- ring rows [row0, row0 + n) (mod kKvRingCap) of `slot`'s full rank-0 ring. Eager (never captured):
//   s0: [wait ev_copied: the previous peer copy drained the staging] copy head block 0 -> rank-0 half ring; head block 1 -> packed
//       staging; record ev_extract
//   s1: wait ev_extract; hipMemcpyPeerAsync staging -> rank-1 staging; record ev_copied; scatter -> rank-1 half ring
// Every reader of a half ring is a later kernel / graph on that rank's own stream. A failure (or an outer capture, which cannot
// carry the cross-stream event / peer copy) turns the sharded body off for good: the half rings may be stale from then on.
Status Qwen4DFlashDrafter::tp2_mirror_p29w5(uint32_t slot, uint32_t row0, uint32_t n) {
    namespace k5 = k_dflash_p29w5;
    if (!tp2_ready_ || tp2_ == nullptr || n == 0u) return Status::Ok();
    if (slot >= num_slots_ || n > kKvRingCap || row0 >= kKvRingCap) return bad("tp2 mirror: rows out of range");
    Tp2P29W5&  t  = *tp2_;
    HipStream& s0 = g_.stream(0);
    HipStream& s1 = g_.stream(1);
    if (s0.is_capturing() || s1.is_capturing()) {
        tp2_ready_ = false;
        std::fprintf(stderr, "[qwen4_dflash] TP=2 sharded DFlash2 body disabled (ingest inside a stream capture): rank-0 body\n");
        return Status::Ok();
    }
    const uint32_t planes     = 2u * cfg_.num_layers;
    const uint64_t half_row   = uint64_t(t.kvd) * 2u;
    const uint64_t full_row   = uint64_t(cfg_.num_kv_heads) * cfg_.head_dim * 2u;
    const uint64_t pack_bytes = uint64_t(planes) * n * half_row;
    uint8_t* const full       = static_cast<uint8_t*>(kv_slab_.dev_ptr()) + uint64_t(slot) * slot_bytes_;
    uint8_t* const half0      = static_cast<uint8_t*>(t.rk[0].kv) + uint64_t(slot) * t.slot_bytes;
    uint8_t* const half1      = static_cast<uint8_t*>(t.rk[1].kv) + uint64_t(slot) * t.slot_bytes;

    Status st = g_.device(0).set_current();
    if (st.ok() && t.ev_copied_live) st = s0.wait_event(*t.ev_copied);
    k5::Tp2CopyRowsP29W5 a;
    a.src              = full;
    a.src_plane_stride = plane_bytes_;
    a.src_row_pitch    = full_row;
    a.src_row0         = row0;
    a.src_ring         = kKvRingCap;
    a.row_bytes        = half_row;
    a.rows             = n;
    a.planes           = planes;
    a.src_col_off      = 0u;  // kv heads [0, nkv / 2) -> rank 0, same ring rows
    a.dst              = half0;
    a.dst_plane_stride = t.plane_bytes;
    a.dst_row_pitch    = half_row;
    a.dst_row0         = row0;
    a.dst_ring         = kKvRingCap;
    if (st.ok()) st = launch_err(k5::launch_dflash_tp2_copy_rows_p29w5(s0.native_handle(), a), "tp2 kv mirror rank 0");
    a.src_col_off      = half_row;  // kv heads [nkv / 2, nkv) -> packed staging
    a.dst              = t.rk[0].mirror;
    a.dst_plane_stride = uint64_t(n) * half_row;
    a.dst_row0         = 0u;
    a.dst_ring         = 0u;
    if (st.ok()) st = launch_err(k5::launch_dflash_tp2_copy_rows_p29w5(s0.native_handle(), a), "tp2 kv mirror pack");
    if (st.ok()) st = s0.record_event(*t.ev_extract);

    if (st.ok()) st = g_.device(1).set_current();
    if (st.ok()) st = s1.wait_event(*t.ev_extract);
    if (st.ok()) {
        st = s1.copy_peer_async(DeviceView{t.rk[0].mirror, pack_bytes}, t.dev_id[0], DeviceView{t.rk[1].mirror, pack_bytes},
                                t.dev_id[1], pack_bytes);
    }
    if (st.ok()) {
        st = s1.record_event(*t.ev_copied);
        if (st.ok()) t.ev_copied_live = true;
    }
    k5::Tp2CopyRowsP29W5 b;
    b.src              = t.rk[1].mirror;
    b.src_plane_stride = uint64_t(n) * half_row;
    b.src_row_pitch    = half_row;
    b.dst              = half1;
    b.dst_plane_stride = t.plane_bytes;
    b.dst_row_pitch    = half_row;
    b.dst_row0         = row0;
    b.dst_ring         = kKvRingCap;
    b.row_bytes        = half_row;
    b.rows             = n;
    b.planes           = planes;
    if (st.ok()) st = launch_err(k5::launch_dflash_tp2_copy_rows_p29w5(s1.native_handle(), b), "tp2 kv mirror rank 1");
    const Status d0 = g_.device(0).set_current();
    if (st.ok()) st = d0;
    if (!st.ok()) {
        tp2_ready_ = false;
        std::fprintf(stderr, "[qwen4_dflash] TP=2 sharded DFlash2 body disabled (KV mirror failed: %s): rank-0 body\n",
                     st.message.c_str());
        return st;
    }
    ++stats_.p29w5_tp2_mirrors;
    return Status::Ok();
}

Status Qwen4DFlashDrafter::tp2_upload_step1_p29w5(uint32_t anchor_pos) {
    if (tp2_ == nullptr || !tp2_->pin1.valid()) return bad("tp2 step upload: not set up");
    Tp2P29W5&      t   = *tp2_;
    const uint64_t off = uint64_t(t.pin1_ring++ % kTp2PinSlotsP29W5) * kTp2StepBytesP29W5;
    k_dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos   = anchor_pos;
    sp.valid_pos_lo = 0u;
    std::memcpy(static_cast<uint8_t*>(t.pin1.host_ptr()) + off, &sp, sizeof(sp));
    Status st = g_.device(1).set_current();
    if (st.ok()) {
        st = g_.stream(1).upload_async(t.pin1.view(off, kTp2StepBytesP29W5), DeviceView{t.rk[1].step, kTp2StepBytesP29W5},
                                       kTp2StepBytesP29W5);
    }
    const Status d0 = g_.device(0).set_current();
    return st.ok() ? d0 : st;
}

Status Qwen4DFlashDrafter::tp2_ar_p29w5(uint32_t r, const void* in, void* out) {
    const uint64_t          n = uint64_t(cfg_.block_size) * cfg_.hidden_size;
    k_p2p::P2PAllReduceArgs a;
    a.input     = DeviceView{const_cast<void*>(in), n * 2u};
    a.output    = DeviceView{out, n * 2u};
    a.num_elems = n;
    a.in_dtype  = k_p2p::P2PDType::BF16;
    a.out_dtype = k_p2p::P2PDType::BF16;
    return k_p2p::launch_p2p_allreduce(g_.stream(r), tp2_->ar[r], a);
}

// [P32] Epoch 0 (the block input) and every epoch of a !tp2_f32ar_ body: the BF16 AllReduce above. Else (o_proj / down epochs): the F32
// partial `in` ([B, H] F32) is reduced into the BF16 `out` (y = bf16(f32(p0) + f32(p1)): ONE rounding, identical on both ranks).
Status Qwen4DFlashDrafter::tp2_ar_epoch_p32(uint32_t r, uint32_t epoch, const void* in, void* out) {
    if (!tp2_f32ar_ || epoch == 0u) return tp2_ar_p29w5(r, in, out);
    const uint64_t          n = uint64_t(cfg_.block_size) * cfg_.hidden_size;
    k_p2p::P2PAllReduceArgs a;
    a.input     = DeviceView{const_cast<void*>(in), n * 4u};
    a.output    = DeviceView{out, n * 2u};
    a.num_elems = n;
    a.in_dtype  = k_p2p::P2PDType::F32;
    a.out_dtype = k_p2p::P2PDType::BF16;
    return k_p2p::launch_p2p_allreduce(g_.stream(r), tp2_->ar[r], a);
}

Status Qwen4DFlashDrafter::tp2_balance_p29w5(uint32_t r, uint32_t count, uint32_t first_epoch) {
    if (tp2_ == nullptr || count == 0u) return Status::Ok();
    Status st = g_.device(r).set_current();
    void*  o  = tp2_->rk[r].o;  // scratch in / out: the result is stale by design (the proposal is discarded)
    for (uint32_t i = 0; i < count && st.ok(); ++i) {
        // [P32] same dtype / size as the peer's call of that epoch (F32 epochs read the rank's F32 partial scratch)
        const uint32_t e = first_epoch + i;
        st = (tp2_f32ar_ && e != 0u) ? tp2_ar_epoch_p32(r, e, tp2_->rk[r].of32, o) : tp2_ar_p29w5(r, o, o);
    }
    return st;
}

// Rank 0's body, then rank 1's (each fully enqueued on its own stream; inside a paired capture nothing executes). An enqueue failure
// part-way is balanced with zero-contribution AllReduces on the rank that enqueued fewer, so no AllReduce is left waiting forever.
Status Qwen4DFlashDrafter::block_any(uint32_t slot, uint32_t anchor_pos, uint32_t splits, const void* step_dev, uint32_t pack_k) {
    if (!tp2_run_) return block_body(slot, anchor_pos, splits, step_dev, pack_k);
    uint32_t n0 = 0u, n1 = 0u;
    Status   st = tp2_body_p29w5(0u, slot, anchor_pos, splits, step_dev, pack_k, &n0);
    if (st.ok()) st = tp2_body_p29w5(1u, slot, anchor_pos, splits, step_dev, pack_k, &n1);
    if (!st.ok()) {
        const bool capturing = g_.stream(0).is_capturing() || g_.stream(1).is_capturing();
        if (!capturing && n0 != n1) {
            const Status bs = n0 > n1 ? tp2_balance_p29w5(1u, n0 - n1, n1) : tp2_balance_p29w5(0u, n1 - n0, n0);  // [P32] epoch dtype
            if (!bs.ok()) p2p_orphan_wait_ = true;
        }
        (void)g_.device(0).set_current();
        return p2p_fail(st);
    }
    ++stats_.p29w5_tp2_blocks;
    return g_.device(0).set_current();
}

// Rank r's half of the sharded block. Mirrors block_body's fused Q8_0 sequence (W15 producers, P21 kp + dyn_conv, P22 q|k|v + RoPE +
// ring, W16 / P29W4 attention -> Q8_0, P29 Q4_0 linears, W14 / [P29W6] P29 kW = 8 SwiGLU -> Q8_0, [P29W6] fused AllReduce +
// res_norm) on this rank's heads / intermediate shard; the
// replicated launches see bit-identical inputs on both ranks (every residual-stream value is an AllReduce output, identical by
// construction), so both ranks end with the same x / n / h_final.
Status Qwen4DFlashDrafter::tp2_body_p29w5(uint32_t r, uint32_t slot, uint32_t anchor_pos, uint32_t splits, const void* step_dev,
                                          uint32_t pack_k, uint32_t* n_ar) {
    namespace kq  = k_dflash_q8;
    namespace k21 = k_dflash_p21;
    namespace k22 = k_dflash_p22;
    namespace k29 = k_dflash_p29;
    using Mat     = Tp2P29W5::Mat;
    if (tp2_ == nullptr || r > 1u || n_ar == nullptr) return bad("tp2 body: not set up");
    Tp2P29W5&       t = *tp2_;
    Tp2P29W5::Rank& R = t.rk[r];
    const uint32_t  H = cfg_.hidden_size, hd = cfg_.head_dim, B = cfg_.block_size, L = cfg_.num_layers;
    const uint32_t  G = H / cfg_.conv_group_size, Kc = cfg_.conv_kernel_size;
    const uint32_t  nq = t.nq, nkv = t.nkv, Ih = t.I;
    const float     eps = cfg_.rms_norm_eps;
    if (pack_k == 0u || pack_k >= B || slot >= num_slots_ || R.layers.size() != L || step_dev == nullptr) {
        return bad("tp2 body: bad step block / pack_k / slot");
    }
    const void* const dsp = r == 0u ? step_dev : R.step;  // device anchor_pos / valid_pos_lo of this rank
    Status            st  = g_.device(r).set_current();
    if (!st.ok()) return st;
    void* const    hs = g_.stream(r).native_handle();
    const uint64_t xb = uint64_t(B) * H * 2u;

    // ---- block input: rank 0 embeds [anchor, mask x (B - 1)]; ONE AllReduce (rank 1 contributes zeros) => identical x ----
    if (r == 0u) {
        const DeviceView ids{const_cast<uint8_t*>(static_cast<const uint8_t*>(step_dev)) + kStepIdsOff, uint64_t(B) * 4u};
        st = (g_.embed_host_enabled() && step_dev == d_step_.dev_ptr())
                 ? g_.stream(0).copy_d2d_async(d_embed_in_.view(0, xb), DeviceView{R.x0, xb}, xb)
                 : g_.embed_tokens_rank0(ids, DeviceView{R.x0, xb}, B);
        if (!st.ok()) return st;
        if (!(st = g_.device(0).set_current()).ok()) return st;
    }
    if (!(st = tp2_ar_p29w5(r, R.ar_in0, R.x0)).ok()) return st;
    ++*n_ar;
    if (!(st = launch_err(kq::launch_dflash_rmsnorm_q8(hs, R.x0, R.layers[0].ln1, R.n, R.a8, R.a8s, B, H, eps), "tp2 rmsnorm -> q8"))
             .ok()) {
        return st;
    }

    uint8_t* const slab   = static_cast<uint8_t*>(R.kv) + uint64_t(slot) * t.slot_bytes;
    void* const    p21_a8 = static_cast<uint8_t*>(R.a8) + t.p21_off;
    void* const    p21_as = static_cast<uint8_t*>(R.a8s) + t.p21_sof;
    const bool     p21_on = R.p21_room && q4_dflash_fuse_p21_enabled();
    const bool     p22_on = q4_dflash_fuse_p22_enabled();
    const bool     w14_on = q4_dflash_fuse_q8_w14_enabled();

    // Whole-matrix Q4_0 / Q8_0 linear on an explicit Q8_0 activation block.
    const auto lin = [&](const Mat& m, const void* a, const void* as, void* o) -> Status {
        if (m.bits == 4u) {
            return launch_err(k29::launch_linear_q4_0_p29(hs, a, as, m.w, m.s, o, B, m.rows, m.cols), "tp2 q4 linear");
        }
        return launch_err(kq::launch_linear_q8_0(hs, a, as, m.w, m.s, o, B, m.rows, m.cols), "tp2 q8 linear");
    };
    // [P32] o_proj / down partial: F32 into R.of32 (tp2_f32ar_: the AllReduce below sums the F32 partials, ONE BF16 rounding) or the
    // BF16 R.o (the pre-P32 partial rounding). Epoch `*n_ar` is the AllReduce that consumes it.
    const auto lin_part = [&](const Mat& m, const void* a, const void* as) -> Status {
        if (!tp2_f32ar_) return lin(m, a, as, R.o);
        if (m.bits == 4u) {
            return launch_err(k29::launch_linear_q4_0_f32_p32(hs, a, as, m.w, m.s, R.of32, B, m.rows, m.cols), "tp2 q4 linear (f32)");
        }
        return launch_err(kq::launch_linear_q8_0_f32_p32(hs, a, as, m.w, m.s, R.of32, B, m.rows, m.cols), "tp2 q8 linear (f32)");
    };
    // Conv kernel projection of n (its Q8_0 activation is in a8 / a8s) + dyn_conv branch 0 -> dyn, c and c's Q8_0 activation
    // (*qa / *qas: the P21 region, or a8 / a8s when unfused).
    const auto conv = [&](const Mat& kpm, const void* base, const void** qa, const void** qas) -> Status {
        if (p21_on && k21::p21_kp_dyn_conv_supported(B, H, G, Kc, kpm.bits) && kpm.rows == k21::p21_kp_rows(G, Kc) &&
            kpm.cols == H) {
            *qa  = p21_a8;
            *qas = p21_as;
            return launch_err(k21::launch_dflash_kp_dyn_conv_q8_p21(hs, R.a8, R.a8s, kpm.w, kpm.s, kpm.bits, R.n, base, R.dyn, R.c,
                                                                    p21_a8, p21_as, B, H, G, Kc, B),
                              "tp2 kp + dyn_conv -> q8 (p21)");
        }
        Status s = lin(kpm, R.a8, R.a8s, R.dyn);
        if (!s.ok()) return s;
        *qa  = R.a8;
        *qas = R.a8s;
        return launch_err(kq::launch_dflash_dyn_conv_q8(hs, R.n, R.dyn, base, R.c, R.a8, R.a8s, B, H, G, Kc, 0u, B),
                          "tp2 dyn_conv -> q8");
    };
    // [P29W6] (8b) MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6 (opt-in, default 0): the in-place o AllReduce + conv branch 1 + residual + norm -> n (+ Q8_0) pair as
    // ONE launch (same main-channel epoch / wire / flags: interleaves with the plain AllReduces of this body, tp2_balance_p29w5 and
    // p2p_replay_recover). The reduced o is not stored (nothing reads it before the next o_proj / down overwrites R.o). One epoch
    // either way: *n_ar advances by one per pair.
    const bool fuse_ar = !tp2_f32ar_ /* [P32] the fused kernel reads the BF16 R.o */ &&
                         qwen4_df_tp2_fuse_ar_p29w6_enabled() && k_dflash_p29w6::p29w6_ar_res_norm_supported(B, H, G, Kc) &&
                         t.ar[r].connected() && t.ar[r].num_blocks == 1u && uint64_t(B) * H * 2u <= t.ar[r].slot_bytes;
    const k_dflash_p29w6::DfArP29W6 ar6 =
        fuse_ar ? k_dflash_p29w6::p29w6_ar_from_state(t.ar[r], uint64_t(k_p2p::kP2PMaxBlocks) * k_p2p::kP2PFlagStrideU64,
                                                      k_p2p::kP2PCtrlSeqBytes, k_p2p::kP2PErrSpinTimeout, k_p2p::p2p_spin_sleep())
                : k_dflash_p29w6::DfArP29W6{};
    const auto ar_res_norm = [&](const void* base, const void* residual, const void* norm_w, void* out_res,
                                 const char* what) -> Status {
        if (fuse_ar) {
            k_dflash_p29w6::DfArResNormP29W6 a;
            a.in_bf16       = R.o;
            a.x_out_bf16    = nullptr;
            a.dyn_kp_bf16   = R.dyn;
            a.base_k_bf16   = base;
            a.residual_bf16 = residual;
            a.norm_w_bf16   = norm_w;
            a.out_res_bf16  = out_res;
            a.out_norm_bf16 = R.n;
            a.a8            = R.a8;
            a.a_scales_f32  = R.a8s;
            a.T             = B;
            a.H             = H;
            a.G             = G;
            a.K_conv        = Kc;
            a.seq_len       = B;
            a.eps           = eps;
            const Status s  = launch_err(k_dflash_p29w6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, ar6, a), what);
            if (s.ok()) ++*n_ar;
            return s;
        }
        Status s = tp2_ar_epoch_p32(r, *n_ar, tp2_f32ar_ ? R.of32 : R.o, R.o);  // [P32] F32 partial -> BF16 R.o
        if (!s.ok()) return s;
        ++*n_ar;
        return launch_err(kq::launch_dflash_dyn_conv_res_norm_q8(hs, R.o, R.dyn, base, residual, norm_w, out_res, R.n, R.a8, R.a8s, B,
                                                                  H, G, Kc, 1u, B, eps),
                          what);
    };

    for (uint32_t l = 0; l < L; ++l) {
        const Tp2P29W5::Lay& Y     = R.layers[l];
        const bool           last  = l + 1u == L;
        uint8_t* const       kring = slab + uint64_t(l) * 2u * t.plane_bytes;
        uint8_t* const       vring = kring + t.plane_bytes;
        const void*          qa    = nullptr;
        const void*          qas   = nullptr;

        // attention conv, then this rank's q | k | v + q/k RMSNorm + NeoX RoPE + its half-ring write
        if (!(st = conv(Y.akp, Y.a_base, &qa, &qas)).ok()) return st;
        if (p22_on && k22::p22_qkv_rope_supported(B, H, nq, nkv, hd, kKvRingCap, Y.qkv.bits)) {
            st = launch_err(k22::launch_dflash_qkv_rope_ring_q8_p22(hs, qa, qas, Y.qkv.w, Y.qkv.s, Y.qkv.bits, Y.q_norm, Y.k_norm,
                                                                    /*qkv_out=*/nullptr, R.q_rot, kring, vring, B, H, nq, nkv, hd,
                                                                    kKvRingCap, anchor_pos, eps, cfg_.rope_theta, dsp),
                            "tp2 qkv + rope + ring (p22)");
            if (!st.ok()) return st;
        } else {
            if (!(st = lin(Y.qkv, qa, qas, R.qkv)).ok()) return st;
            k_dflash::hip_launch_dflash_qk_rope_write_ring(hs, R.qkv, Y.q_norm, Y.k_norm, R.q_rot, kring, vring, B, anchor_pos, nq, nkv,
                                                           hd, kKvRingCap, /*has_q=*/true, eps, cfg_.rope_theta, dsp);
        }
        // block attention over this rank's nq heads (its own half ring) -> the Q8_0 activation of its o_proj columns
        if (!(st = launch_err(kq::launch_dflash_block_attn_q8_p29w4(hs, R.q_rot, kring, vring, R.ml, R.acc, nullptr, R.a8, R.a8s, B,
                                                                     anchor_pos, 0u, nq, nkv, hd, kKvRingCap, cfg_.sliding_window,
                                                                     splits, dsp, cfg_.is_causal, R.cnt, R.cnt_cap),
                              "tp2 block attention -> q8"))
                 .ok()) {
            return st;
        }
        // o_proj partial over this rank's head columns -> AllReduce (both ranks: the identical full o_proj output)
        if (!(st = lin_part(Y.o, R.a8, R.a8s)).ok()) return st;
        // AllReduce, then attention conv branch 1 + residual + post_attention_layernorm -> x1, n (+ Q8_0) [P29W6: one launch]
        if (!(st = ar_res_norm(Y.a_base, R.x0, Y.ln2, R.x1, "tp2 attn allreduce + res_norm -> q8")).ok()) return st;
        // MLP conv, then gate|up|SwiGLU over this rank's I / 2 + down partial -> AllReduce
        if (!(st = conv(Y.mkp, Y.m_base, &qa, &qas)).ok()) return st;
        const bool fused = w14_on && Y.gu.bits == 4u && Y.down.bits == 4u && (Ih % 32u) == 0u && (H % 512u) == 0u &&
                           kq::q8_shape_supported(kq::kQ8MTile, Ih) && kq::q8_act_bytes(B, Ih) <= R.mid_bytes &&
                           kq::q8_act_scale_bytes(B, Ih) <= R.up_bytes;
        if (fused) {
            st = launch_err(k29::launch_swiglu_gu_q4_0_to_q8_p29(hs, qa, qas, Y.gu.w, Y.gu.s, R.mid, R.up, B, Ih, H),
                            "tp2 q4 gate|up|swiglu -> q8");
            if (st.ok()) {
                st = tp2_f32ar_ ? lin_part(Y.down, R.mid, R.up)  // [P32] F32 partial (== the P29 down chain, F32 store)
                                : launch_err(k29::launch_linear_q4_0_p29(hs, R.mid, R.up, Y.down.w, Y.down.s, R.o, B, H, Ih),
                                             "tp2 q4 down");
            }
        } else {
            st = Y.gu.bits == 4u
                     ? launch_err(kq::launch_swiglu_gu_q4_0(hs, qa, qas, Y.gu.w, Y.gu.s, R.mid, B, Ih, H), "tp2 q4 gate|up|swiglu")
                     : launch_err(kq::launch_swiglu_gu_q8_0(hs, qa, qas, Y.gu.w, Y.gu.s, R.mid, B, Ih, H), "tp2 q8 gate|up|swiglu");
            if (st.ok()) st = launch_err(kq::launch_quantize_act_q8_0(hs, R.mid, R.a8, R.a8s, B, Ih), "tp2 mid -> q8");
            if (st.ok()) st = lin_part(Y.down, R.a8, R.a8s);  // [P32]
        }
        if (!st.ok()) return st;
        // AllReduce, then MLP conv branch 1 + residual + next ln1 (-> n + Q8_0) [P29W6: one launch] / final norm (rows 1 .. pack_k
        // -> hfin[0, pack_k)) after a plain AllReduce on the last layer
        if (!last) {
            if (!(st = ar_res_norm(Y.m_base, R.x1, R.layers[l + 1u].ln1, R.x0, "tp2 mlp allreduce + res_norm -> q8")).ok()) return st;
        } else {
            if (!(st = tp2_ar_epoch_p32(r, *n_ar, tp2_f32ar_ ? R.of32 : R.o, R.o)).ok()) return st;  // [P32]
            ++*n_ar;
            k_dflash::hip_launch_dflash_dyn_conv_res_norm(hs, R.o, R.dyn, Y.m_base, R.x1, R.final_norm, R.x0, R.hfin, B, H, G, Kc, 1u,
                                                          B, pack_k, eps);
        }
    }
    return Status::Ok();
}

Status Qwen4DFlashDrafter::propose_tokens(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                          float temperature, uint64_t* rng_state, float confidence_cut,
                                          Qwen4DFlashDraft* out, bool ignore_eos) {
    if (out == nullptr) return bad("propose: null out");
    *out = Qwen4DFlashDraft{};
    if (slot >= num_slots_) return bad("propose: slot out of range");
    if (k == 0) return Status::Ok();
    k = std::min<uint32_t>(k, max_k_);
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= cfg_.vocab_size) return bad("propose: anchor token out of vocab");
    if (slots_[slot].kv_len < anchor_pos) return bad("propose: draft KV does not cover [0, anchor_pos) (missing ingest)");

    const bool     sampled = temperature > 0.0f;
    const uint32_t k1      = single_round_k();
    // [P23-W3] Confidence-gated chain: a greedy proposal deeper than one block on a gated drafter runs Round 1 (+ probe) now and
    // Round 2 only if the host decision below passes. TP == 2 needs the on-device P2P head for BOTH rounds (paired graphs).
    const bool     gated   = qwen4_p23_gated_eligible(chain2_p23_, sampled, k, k1, tp_, cfg_.output_multiplier == 1.0f,
                                                      tp_ == 2u && p2p_head_ok(k1));
    const uint32_t k_total = gated ? k : 0u;  // k <= max_k_ <= min(2 k1, 15) here
    // [P19-W3] Only a greedy TP == 1 proposal deeper than one block chains; anything else drafts at most B - 1 (every
    // per-round buffer -- h_final_, sel_proj_f32_, cand_*, top-16 scratch -- is sized for B rows).
    const bool chain = !gated && chain2_ && !sampled && k > k1;
    if (!chain) k = std::min<uint32_t>(k, k1);
    if ((chain ? k1 : k) > g_.logits_rows_capacity()) return bad("k exceeds the graph logits rows");

    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    pack_k_ = k;

    const float    cut_pos = confidence_cut > 0.0f ? confidence_cut : 0.0f;
    // Short-vocab head runs rank-0-only even under TP == 2 (no P2P head exchange needed).
    const uint32_t v_short_chk = std::min<uint32_t>(kCommonVocabIds, cfg_.vocab_size);
    const bool     want_short  = short_vocab_req_ && qwen4_df_short_vocab_enabled() &&
                                 v_short_chk < cfg_.vocab_size && g_.short_vocab_head_supported(v_short_chk);
    // TP == 1 (or short-vocab rank-0), no output multiplier, greedy: ONE rank-0 launch chain / graph.
    // [P14-W3] TP == 2 with the P2P head, greedy: ONE paired graph (the on-device merge applies output_multiplier).
    const bool     p2p_head = !chain && !want_short && p2p_head_ok(k);
    const bool     full     = chain || (!sampled && (((tp_ == 1u || want_short) && cfg_.output_multiplier == 1.0f) || p2p_head));
    // Quantized cut (0.05 steps) keeps the graph keys bounded and makes eager == graph bit for bit on this path.
    const uint32_t cut_q   = full ? static_cast<uint32_t>(std::lround(std::clamp(cut_pos, 0.0f, 1.0f) * kCutQuantsPerUnit)) : 0u;
    // [P14-W3b] Error path of a P2P proposal: read the ctrl error words (diagnostics; turns P2P off when a wait timed out).
    const auto p2p_err_path = [&](const Status& why) -> Status {
        if (p2p_head) (void)p2p_check_errors();
        return why;
    };
    if (gated) ++stats_.p23_r2_attempts;
    // (gated => full: TP == 1 direct head, or TP == 2 with p2p_head_ok(k1) == p2p_head.)
    // [P29W2] greedy_ok = !gated: the gated Round 1 keeps the top-16 head (its Round-2 decision / probe read the candidates).
    if (!(st = run_block(slot, anchor, anchor_pos, full, ignore_eos, cut_q, chain ? 1u : 0u, gated ? p23_probe_q_ : 0u, !gated))
             .ok()) {
        return p2p_err_path(st);
    }

    if (!full) {
        // selector hidden projection of the packed final-normed rows (F32 [k, rank]), TP merge, selector
        // [P29W2] eager top-16 head: TP == 2 P2P (sampled) gets the hoisted hidden push + fused wait / merge when the knob is on.
        head_p29w2_ = qwen4_df_head_greedy_p29w2_mode() > 0 ? kQ4DfHeadHoistP29W2 : kQ4DfHeadLegacyP29W2;
        if (!sampled) {
            // [P29W4] (1B) greedy: sel_and_top16 + launch_select, or their fused TP == 2 form (no rng draw either way)
            if (!(st = sel_top16_select(k, anchor_pos, temperature, 0u, cut_pos, ignore_eos)).ok()) return p2p_err_path(st);
        } else {
            if (!(st = sel_and_top16(k)).ok()) return p2p_err_path(st);
            if (!(st = g_.device(0).set_current()).ok()) return st;
            uint64_t seed = 0;
            if (rng_state != nullptr) seed = splitmix64(rng_state);
            launch_select(k, anchor_pos, temperature, seed, cut_pos, ignore_eos);
        }
    }

    // ONE download of the packed `[nk | ids | probs]` block: greedy skips probs (q == 1), sampled spans ids + probs[0..k).
    const bool         w11 = dflash_w11_enabled();
    alignas(4) uint8_t raw_stack[kOutPackBytes];
    alignas(4) uint8_t probe_stack[4] = {};  // [P23-W3] pageable fallback of the probe's nk word
    const uint8_t*     raw      = nullptr;
    uint64_t           dl_bytes = sampled ? kOutProbsOff + uint64_t(k) * 4u : kOutIdsOff + uint64_t(k) * 4u;
    HipStream& s0 = g_.stream(0);
    // [P21-W4] spin-bounded TP=2 P2P proposals: stage both ranks' ctrl error words behind the proposal (see (b) at the top of this
    // file) instead of the two pageable download_syncs of `p2p_check_errors` after it. Same words, same verdict.
    bool       err_staged = false;
    const bool pinned     = dflash_async_pin_enabled() && pin_.valid() && dl_bytes <= kOutPackBytes;
    // [P25] the merged top-16 table of this (single-round / Round-1) greedy proposal: rows 0 .. k - 1 of cand_ids_dev_ /
    // cand_base_dev_ are exactly what the selector just consumed. The P19 chained proposal reused them for Round 2.
    const uint32_t tab_rows  = (tree_tab_ && !sampled && !chain) ? std::min<uint32_t>(k, kMaxBlock) : 0u;
    // One download (+ the P2P error-word staging) of `bytes` of d_out_pack_ [+ the probe word] [+ the P25 table], ONE synchronize.
    // [P27-A] the table part lands at row `tab_off` of `out->cand_*` (Round 2's rows follow Round 1's); `tab_n` == 0 => no table.
    const auto fetch = [&](uint64_t bytes, bool with_probe, uint32_t tab_n, uint32_t tab_off) -> Status {
        err_staged = false;
        Status fs  = Status::Ok();
        if (tab_off + tab_n > kMaxDraftTokens || tab_n > kMaxBlock) tab_n = 0u;  // never past out->cand_* / the pinned slots
        const uint64_t tab_bytes = uint64_t(tab_n) * kTopK * 4u;
        const uint64_t tab_dst   = uint64_t(tab_off) * kTopK;  // element offset into out->cand_*
        if (pinned) {
            // [P16-W8] D2H straight into the pinned slot (no pageable bounce), host reads it only after the synchronize.
            if (!(fs = s0.download_async(d_out_pack_.view(0, bytes), pin_.view(kPinOut, bytes), bytes)).ok()) return fs;
            if (with_probe && !(fs = s0.download_async(d_out_r2_.view(0, 4u), pin_.view(kPinProbeP23, 4u), 4u)).ok()) return fs;
            if (tab_bytes != 0u) {
                if (!(fs = s0.download_async(cand_ids_dev_.view(0, tab_bytes), pin_.view(kPinTreeIdsP25, tab_bytes), tab_bytes)).ok()) {
                    return fs;
                }
                if (!(fs = s0.download_async(cand_base_dev_.view(0, tab_bytes), pin_.view(kPinTreeValsP25, tab_bytes), tab_bytes))
                         .ok()) {
                    return fs;
                }
            }
            if (p2p_head && p2p_spin_ != 0u && qwen4_tp2_launch_sync_p21_enabled() && !p2p_orphan_wait_ && p2p_ctrl_[0].valid() &&
                p2p_ctrl_[1].valid()) {
                if (!(fs = p21_stage_ctrl_err(g_, p2p_ctrl_[0], p2p_ctrl_[1], pin_)).ok()) return fs;
                err_staged = true;
            }
            if (!(fs = df_sync_small_d2h(s0)).ok()) return fs;  // [P28] spin-bounded (MAGNETO_Q4_DF_SPIN_SYNC_P28)
            raw = static_cast<const uint8_t*>(pin_.host_ptr()) + kPinOut;
            if (tab_bytes != 0u) {
                const uint8_t* const pb = static_cast<const uint8_t*>(pin_.host_ptr());
                std::memcpy(out->cand_ids.data() + tab_dst, pb + kPinTreeIdsP25, tab_bytes);
                std::memcpy(out->cand_logits.data() + tab_dst, pb + kPinTreeValsP25, tab_bytes);
                out->cand_rows = tab_off + tab_n;
            }
        } else {
            std::memset(raw_stack, 0, sizeof(raw_stack));
            if (!(fs = s0.download_sync(d_out_pack_.view(0, bytes), raw_stack, bytes)).ok()) return fs;
            if (with_probe && !(fs = s0.download_sync(d_out_r2_.view(0, 4u), probe_stack, 4u)).ok()) return fs;
            if (tab_bytes != 0u) {  // legacy pageable path (MAGNETO_Q4_DFLASH_ASYNC_PIN=0): A/B only
                if (!(fs = s0.download_sync(cand_ids_dev_.view(0, tab_bytes), out->cand_ids.data() + tab_dst, tab_bytes)).ok()) {
                    return fs;
                }
                if (!(fs = s0.download_sync(cand_base_dev_.view(0, tab_bytes), out->cand_logits.data() + tab_dst, tab_bytes)).ok()) {
                    return fs;
                }
                out->cand_rows = tab_off + tab_n;
            }
            raw = raw_stack;
        }
        return fs;
    };
    // [P14-W3b] Bounded waits only (p2p_spin_limit > 0, i.e. tests / debugging): a timed-out wait leaves a stale top-16, so the
    // error words are checked before a draft is used. With the production limit 0 this costs nothing.
    const auto check_p2p = [&]() -> Status {
        if (!(p2p_head && p2p_spin_ != 0u)) return Status::Ok();
        // [P29W5] the staged words do not cover the sharded body's AllReduce error words: full check (bounded runs only).
        if (!err_staged || tp2_run_) return p2p_check_errors();
        uint64_t ew0 = 0u, ew1 = 0u;
        Status   cs = p21_read_ctrl_err(g_, pin_, &ew0, &ew1);
        if (cs.ok() && (ew0 | ew1) != 0u) {
            cs = p2p_fail(err(ErrorCode::BackendError, "TP=2 P2P wait timed out (ctrl error words: rank0=" + std::to_string(ew0) +
                                                       ", rank1=" + std::to_string(ew1) + ")"));
        }
        return cs;
    };
    // [P27-A] a P27-driven gated proposal launched no probe: its Round-2 decision reads Round 1's table instead.
    const bool with_probe = gated && p23_probe_q_ != 0u;
    if (!(st = fetch(dl_bytes, with_probe, tab_rows, 0u)).ok()) return st;
    uint32_t nk = 0;
    std::memcpy(&nk, raw, sizeof(nk));

    // [P23-W3] Host Round-2 decision on Round 1's [nk | ids] + the probe's nk (see the P23 notes in qwen4_dflash.hpp).
    if (gated) {
        uint32_t nk_probe = 0u;
        if (with_probe) {
            std::memcpy(&nk_probe, pinned ? static_cast<const uint8_t*>(pin_.host_ptr()) + kPinProbeP23 : probe_stack,
                        sizeof(nk_probe));
        }
        std::array<int32_t, kMaxDraftTokens> ids1{};
        std::memcpy(ids1.data(), raw + kOutIdsOff, uint64_t(k1) * 4u);  // k == k1: dl_bytes covers k1 ids
        const int32_t           stops[kQ4DfChain2StopSlots] = {eos_token_, kTokImEnd, kTokEndOfText};
        const Qwen4DfChain2Prep pr = qwen4_dflash_chain2_prep_ref(nk, ids1.data(), cfg_.block_size, anchor_pos,
                                                                  static_cast<int32_t>(cfg_.mask_token_id), cfg_.vocab_size,
                                                                  ignore_eos, stops, uint32_t(kQ4DfChain2StopSlots));
        Qwen4P23R2Why why = Qwen4P23R2Why::LowConf;
        if (chain2_p27_) {
            // [P27-A] c_{k1-1} >= tau over Round 1's own ids, from the table fetched behind the same synchronize.
            ++stats_.p27_r2_host;
            Qwen4P27Conf conf;
            (void)qwen4_p27_row_conf(ids1.data(), k1, out->cand_ids.data(), out->cand_logits.data(), out->cand_rows,
                                     cfg_.softcap > 0.0f ? cfg_.softcap : 0.0f, cfg_.vocab_size, &conf);
            switch (qwen4_p27_r2_decide(nk, k1, pr.run_r2, conf, p27_tau_)) {
                case Qwen4P27R2Why::Run: why = Qwen4P23R2Why::Run; break;
                case Qwen4P27R2Why::Short: why = Qwen4P23R2Why::Short; break;
                case Qwen4P27R2Why::Prep: why = Qwen4P23R2Why::Prep; break;
                case Qwen4P27R2Why::NoTable: ++stats_.p27_r2_skip_notable; why = Qwen4P23R2Why::LowConf; break;
                case Qwen4P27R2Why::LowConf: why = Qwen4P23R2Why::LowConf; break;
            }
        } else {
            why = qwen4_p23_r2_decide(nk, nk_probe, k1, pr.run_r2);
        }
        switch (why) {
            case Qwen4P23R2Why::Short: ++stats_.p23_r2_skip_short; break;
            case Qwen4P23R2Why::LowConf: ++stats_.p23_r2_skip_lowconf; break;
            case Qwen4P23R2Why::Prep: ++stats_.p23_r2_skip_prep; break;
            case Qwen4P23R2Why::Run: {
                // Round 1's top-16 must not be stale before Round 2 builds on it (bounded waits only).
                if (Status ce = check_p2p(); !ce.ok()) {
                    *out = Qwen4DFlashDraft{};
                    return ce;
                }
                pack_k_ = k_total - k1;  // also what `p2p_replay_recover` re-pushes for the Round-2 paired graph
                if (!(st = run_block(slot, anchor, anchor_pos, /*full=*/true, ignore_eos, cut_q, 2u, 0u)).ok()) return p2p_err_path(st);
                dl_bytes = kOutIdsOff + uint64_t(k_total) * 4u;
                // [P25] the table stays Round 1's. [P27-A] Round 2's head just rewrote rows 0 .. k2 - 1 of the device table with
                // the distributions of drafts k1 .. k1 + k2 - 1: append them (cand_rows = k1 + k2) when Round 1's rows are present.
                const uint32_t r2_tab = (chain2_p27_ && out->cand_rows == k1) ? (k_total - k1) : 0u;
                if (!(st = fetch(dl_bytes, false, r2_tab, k1)).ok()) return st;
                stats_.p27_r2_tab_rows += out->cand_rows > k1 ? out->cand_rows - k1 : 0u;
                std::memcpy(&nk, raw, sizeof(nk));
                k = k_total;
                ++stats_.p23_r2_runs;
                const uint32_t nm = std::min<uint32_t>(nk, k_total);
                stats_.p23_r2_tokens += nm > k1 ? nm - k1 : 0u;
                break;
            }
        }
    }
    nk = std::min<uint32_t>(nk, k);
    out->num_draft = nk;
    if (w11) {
        // [P16-W11] bulk copy of the ids; `out` was value-initialised above, so ids / probs past nk stay 0 exactly as before.
        std::memcpy(out->ids.data(), raw + kOutIdsOff, uint64_t(nk) * 4u);
        if (sampled) std::memcpy(out->probs.data(), raw + kOutProbsOff, uint64_t(nk) * 4u);
        else std::fill_n(out->probs.begin(), nk, 1.0f);
    } else {
        for (uint32_t i = 0; i < nk; ++i) {
            std::memcpy(&out->ids[i], raw + kOutIdsOff + uint64_t(i) * 4u, sizeof(int32_t));
            if (sampled) std::memcpy(&out->probs[i], raw + kOutProbsOff + uint64_t(i) * 4u, sizeof(float));
            else out->probs[i] = 1.0f;
        }
    }
    // The block's speculative KV sits at >= anchor_pos; those entries are rewritten by the next ingest.
    slots_[slot].kv_len = std::min<uint32_t>(slots_[slot].kv_len, anchor_pos);
    // [P14-W3b] Bounded waits only (p2p_spin_limit > 0, i.e. tests / debugging): a timed-out wait leaves a stale top-16,
    // so the error words are checked before the draft is used. With the production limit 0 this costs nothing.
    if (Status ce = check_p2p(); !ce.ok()) {
        *out = Qwen4DFlashDraft{};
        return ce;
    }
    if (p2p_head && p2p_) ++stats_.p2p_head_runs;
    ++stats_.proposals;
    stats_.drafted_tokens += nk;
    return Status::Ok();
}

// [P17-W2] Phase 1 of the two-phase greedy proposal: exactly `propose_tokens` (temperature 0, `full` path, TP == 1)
// minus the host synchronize. The D2H lands in this proposal's own pinned slot; see the contract at the declaration.
Status Qwen4DFlashDrafter::propose_enqueue(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                           float confidence_cut, bool ignore_eos, ProposeTicket* ticket) {
    if (ticket == nullptr) return bad("propose_enqueue: null ticket");
    *ticket = ProposeTicket{};
    if (pend_n_ >= kMaxPendingProposals) return bad("propose_enqueue: too many pending proposals (collect first)");
    if (slot >= num_slots_) return bad("propose: slot out of range");
    if (k == 0) return bad("propose_enqueue: k == 0");
    k = std::min<uint32_t>(k, max_k_);
    // [P19-W3] same chaining decision as the greedy `propose_tokens` (chain2_ implies TP == 1, output_multiplier == 1).
    // [P23-W3] the gated chain needs a host decision between its rounds, which a deferred proposal cannot take: chain2_ is false
    // on a gated drafter, so k is clamped to one block here (the engine only widens synchronous proposals).
    const bool chain = chain2_ && k > single_round_k();
    if (!chain) k = std::min<uint32_t>(k, single_round_k());
    // [P18-W3] (tp_ == 1 && multiplier == 1) || p2p_head_ok(k): the same `full` condition `propose_tokens` evaluates for greedy.
    if (!propose_deferrable_k(k)) {
        return err(ErrorCode::Unsupported, "propose_enqueue: drafter is not deferrable (TP / multiplier / P2P head / pinned)");
    }
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= cfg_.vocab_size) return bad("propose: anchor token out of vocab");
    if (slots_[slot].kv_len < anchor_pos) return bad("propose: draft KV does not cover [0, anchor_pos) (missing ingest)");
    if ((chain ? single_round_k() : k) > g_.logits_rows_capacity()) return bad("k exceeds the graph logits rows");

    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    pack_k_ = k;
    const float    cut_pos = confidence_cut > 0.0f ? confidence_cut : 0.0f;
    const uint32_t cut_q   = static_cast<uint32_t>(std::lround(std::clamp(cut_pos, 0.0f, 1.0f) * kCutQuantsPerUnit));
    if (!(st = run_block(slot, anchor, anchor_pos, /*full=*/true, ignore_eos, cut_q, chain ? 1u : 0u)).ok()) {
        if (tp_ == 2u) (void)p2p_check_errors();  // [P14-W3b] same diagnostics path as `propose_tokens` (p2p_err_path)
        return st;
    }

    const uint64_t dl_bytes = kOutIdsOff + uint64_t(k) * 4u;
    const uint32_t pin_slot = pend_n_;
    const uint64_t pin_off  = kPinOutDef + uint64_t(pin_slot) * kPinOutSlotBytes;
    if (!(st = g_.stream(0).download_async(d_out_pack_.view(0, dl_bytes), pin_.view(pin_off, dl_bytes), dl_bytes)).ok()) return st;
    ++pend_n_;
    *ticket = ProposeTicket{slot, anchor_pos, k, pin_slot};
    return Status::Ok();
}

// Phase 2: ONE synchronize for the whole batch, then the same decode / bookkeeping as `propose_tokens` per ticket.
Status Qwen4DFlashDrafter::propose_collect(std::span<const ProposeTicket> tickets, std::span<Qwen4DFlashDraft> outs) {
    if (outs.size() < tickets.size()) return bad("propose_collect: outs smaller than tickets");
    for (Qwen4DFlashDraft& o : outs) o = Qwen4DFlashDraft{};
    if (tickets.empty() && pend_n_ == 0u) return Status::Ok();
    // [P21-W4] spin-bounded TP=2: stage both ranks' ctrl error words behind every queued proposal (see (b) at the top of this file).
    bool err_staged = false;
    if (tp_ == 2u && p2p_spin_ != 0u && qwen4_tp2_launch_sync_p21_enabled() && !p2p_orphan_wait_ && pin_.valid() &&
        p2p_ctrl_[0].valid() && p2p_ctrl_[1].valid()) {
        err_staged = p21_stage_ctrl_err(g_, p2p_ctrl_[0], p2p_ctrl_[1], pin_).ok();
    }
    Status sync = df_sync_small_d2h(g_.stream(0));  // [P28] spin-bounded (MAGNETO_Q4_DF_SPIN_SYNC_P28)
    if (tp_ == 2u && qwen4_dflash_collect_sync_streams_p20(tp_) == 2u) {
        // [P18-W3] TP == 2 (paired graphs): rank 1's half of every queued proposal must have retired too (its last push only
        // proves rank 0 saw the data; rank 1's own stream may still be finishing its tail), then device 0 is current again.
        Status s1 = g_.device(1).set_current();
        if (s1.ok()) s1 = g_.stream(1).synchronize();
        const Status d0 = g_.device(0).set_current();
        if (sync.ok()) sync = !s1.ok() ? s1 : d0;
    } else if (tp_ == 2u) {
        // [P20-W4] MAGNETO_Q4_DFLASH_DRAFT_OPT_P20: no rank-1 drain (see qwen4_dflash_collect_sync_streams_p20); device 0 is still
        // made current again, exactly like the legacy branch leaves it.
        const Status d0 = g_.device(0).set_current();
        if (sync.ok()) sync = d0;
    }
    pend_n_ = 0u;  // drained (also on error: nothing of the batch may stay pending)
    if (!sync.ok()) return sync;
    // [P14-W3b] bounded waits only (p2p_spin_limit > 0, tests / debugging): a timed-out wait leaves a stale top-16, so the error
    // words are checked before any draft of the batch is used. With the production limit 0 this costs nothing.
    if (tp_ == 2u && p2p_spin_ != 0u) {
        if (err_staged && !tp2_ready_) {  // [P29W5] sharded body: the AllReduce error words need the full check below
            uint64_t ew0 = 0u, ew1 = 0u;
            if (Status rs = p21_read_ctrl_err(g_, pin_, &ew0, &ew1); !rs.ok()) return rs;
            if ((ew0 | ew1) != 0u) {
                return p2p_fail(err(ErrorCode::BackendError, "TP=2 P2P wait timed out (ctrl error words: rank0=" + std::to_string(ew0) +
                                                             ", rank1=" + std::to_string(ew1) + ")"));
            }
        } else if (Status ce = p2p_check_errors(); !ce.ok()) {
            return ce;
        }
    }
    for (size_t i = 0; i < tickets.size(); ++i) {
        const ProposeTicket& t = tickets[i];
        if (t.slot >= slots_.size() || t.pin_slot >= kMaxPendingProposals) return bad("propose_collect: bad ticket");
        const uint8_t* raw = static_cast<const uint8_t*>(pin_.host_ptr()) + kPinOutDef + uint64_t(t.pin_slot) * kPinOutSlotBytes;
        uint32_t       nk  = 0;
        std::memcpy(&nk, raw, sizeof(nk));
        nk = std::min<uint32_t>(nk, t.k);
        Qwen4DFlashDraft& out = outs[i];
        out.num_draft         = nk;
        std::memcpy(out.ids.data(), raw + kOutIdsOff, uint64_t(nk) * 4u);
        std::fill_n(out.probs.begin(), nk, 1.0f);
        slots_[t.slot].kv_len = std::min<uint32_t>(slots_[t.slot].kv_len, t.anchor_pos);
        ++stats_.proposals;
        stats_.drafted_tokens += nk;
    }
    if (tp_ == 2u && p2p_) stats_.p2p_head_runs += tickets.size();
    return Status::Ok();
}

Status Qwen4DFlashDrafter::propose_sampled_cands(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                                 Qwen4DFlashDraft* out) {
    if (out == nullptr) return bad("propose_sampled_cands: null out");
    *out = Qwen4DFlashDraft{};
    if (slot >= num_slots_) return bad("propose_sampled_cands: slot out of range");
    const uint32_t k1 = single_round_k();
    k                 = std::min<uint32_t>(k, std::min<uint32_t>(max_k_, k1));
    if (k == 0u) return Status::Ok();
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= cfg_.vocab_size) return bad("propose_sampled_cands: anchor out of vocab");
    if (slots_[slot].kv_len < anchor_pos) return bad("propose_sampled_cands: draft KV does not cover [0, anchor_pos)");
    if (k > g_.logits_rows_capacity()) return bad("propose_sampled_cands: k exceeds graph logits rows");

    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    pack_k_ = k;
    if (!(st = run_block(slot, anchor, anchor_pos, /*full=*/false, /*ignore_eos=*/true, /*cut_q=*/0u, /*chain=*/0u,
                         /*probe_q=*/0u, /*greedy_ok=*/false))
             .ok()) {
        return st;
    }
    if (!(st = head_and_top16(k)).ok()) return st;
    if (!(st = g_.device(0).set_current()).ok()) return st;
    const uint64_t tab_bytes = uint64_t(k) * kTopK * 4u;
    HipStream&     s0        = g_.stream(0);
    if (dflash_async_pin_enabled() && pin_.valid()) {
        if (!(st = s0.download_async(cand_ids_dev_.view(0, tab_bytes), pin_.view(kPinTreeIdsP25, tab_bytes), tab_bytes)).ok()) return st;
        if (!(st = s0.download_async(cand_base_dev_.view(0, tab_bytes), pin_.view(kPinTreeValsP25, tab_bytes), tab_bytes)).ok()) return st;
        if (!(st = df_sync_small_d2h(s0)).ok()) return st;
        const auto* pb = static_cast<const uint8_t*>(pin_.host_ptr());
        std::memcpy(out->cand_ids.data(), pb + kPinTreeIdsP25, tab_bytes);
        std::memcpy(out->cand_logits.data(), pb + kPinTreeValsP25, tab_bytes);
    } else {
        if (!(st = s0.download_sync(cand_ids_dev_.view(0, tab_bytes), out->cand_ids.data(), tab_bytes)).ok()) return st;
        if (!(st = s0.download_sync(cand_base_dev_.view(0, tab_bytes), out->cand_logits.data(), tab_bytes)).ok()) return st;
    }
    out->cand_rows        = k;
    slots_[slot].kv_len   = std::min<uint32_t>(slots_[slot].kv_len, anchor_pos);
    ++stats_.proposals;
    return Status::Ok();
}

Status Qwen4DFlashDrafter::propose_gumbel_keyed(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                                float temperature, uint64_t seq_seed, bool ignore_eos,
                                                Qwen4DFlashDraft* out) {
    if (out == nullptr) return bad("propose_gumbel_keyed: null out");
    *out = Qwen4DFlashDraft{};
    if (slot >= num_slots_) return bad("propose_gumbel_keyed: slot out of range");
    const uint32_t k1 = single_round_k();
    k                 = std::min<uint32_t>(k, std::min<uint32_t>(max_k_, k1));
    if (k == 0u) return Status::Ok();
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= cfg_.vocab_size) return bad("propose_gumbel_keyed: anchor out of vocab");
    if (slots_[slot].kv_len < anchor_pos) return bad("propose_gumbel_keyed: draft KV does not cover [0, anchor_pos)");
    if (k > g_.logits_rows_capacity()) return bad("propose_gumbel_keyed: k exceeds graph logits rows");

    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    pack_k_ = k;
    const bool p2p_head = p2p_head_ok(k);
    const auto p2p_err_path = [&](const Status& why) -> Status {
        if (p2p_head) (void)p2p_check_errors();
        return why;
    };
    if (!(st = run_block(slot, anchor, anchor_pos, /*full=*/false, ignore_eos, /*cut_q=*/0u, /*chain=*/0u,
                         /*probe_q=*/0u, /*greedy_ok=*/false))
             .ok()) {
        return p2p_err_path(st);
    }
    head_p29w2_ = qwen4_df_head_greedy_p29w2_mode() > 0 ? kQ4DfHeadHoistP29W2 : kQ4DfHeadLegacyP29W2;
    if (!(st = sel_and_top16(k)).ok()) return p2p_err_path(st);
    if (!(st = g_.device(0).set_current()).ok()) return p2p_err_path(st);

    uint8_t* const out_dev = static_cast<uint8_t*>(d_out_pack_.dev_ptr());
    k_dflash_subframe::DFlashKeyedGumbelSelectArgs ga{};
    ga.cand_ids      = cand_ids_dev_.dev_ptr();
    ga.cand_base     = cand_base_dev_.dev_ptr();
    ga.hidden_proj   = sel_proj_f32_.dev_ptr();
    ga.pred_cb       = pred_cb_.dev_ptr();
    ga.succ_cb       = succ_cb_.dev_ptr();
    ga.anchor_id_dev = static_cast<const uint8_t*>(d_step_.dev_ptr()) + kStepIdsOff;
    ga.out_k         = out_dev;
    ga.out_ids       = out_dev + kOutIdsOff;
    ga.out_probs     = out_dev + kOutProbsOff;
    ga.K_draft       = k;
    ga.top_k         = cfg_.selector_top_k;
    ga.rank          = cfg_.selector_rank;
    ga.vocab_cb      = cfg_.vocab_size;
    ga.eos_token_id  = eos_token_;
    ga.ignore_eos    = ignore_eos ? 1u : 0u;
    ga.pos0          = static_cast<uint64_t>(anchor_pos) + 1u;
    ga.seq_seed      = seq_seed;
    ga.temperature   = temperature;
    ga.gumbel_scale  = 0.7f;
    ga.softcap       = cfg_.softcap > 0.0f ? cfg_.softcap : 0.0f;
    if (!(st = launch_err(k_dflash_subframe::launch_dflash_cand_select_gumbel_keyed(g_.stream(0).native_handle(), ga),
                          "dflash cand select gumbel keyed"))
             .ok()) {
        return p2p_err_path(st);
    }

    const uint64_t     dl_bytes = kOutProbsOff + uint64_t(k) * 4u;
    alignas(4) uint8_t raw_stack[kOutPackBytes]{};
    const uint8_t*     raw = nullptr;
    HipStream&         s0  = g_.stream(0);
    if (dflash_async_pin_enabled() && pin_.valid() && dl_bytes <= kOutPackBytes) {
        if (!(st = s0.download_async(d_out_pack_.view(0, dl_bytes), pin_.view(kPinOut, dl_bytes), dl_bytes)).ok()) {
            return p2p_err_path(st);
        }
        if (!(st = df_sync_small_d2h(s0)).ok()) return p2p_err_path(st);
        raw = static_cast<const uint8_t*>(pin_.host_ptr()) + kPinOut;
    } else {
        if (!(st = s0.download_sync(d_out_pack_.view(0, dl_bytes), raw_stack, dl_bytes)).ok()) return p2p_err_path(st);
        raw = raw_stack;
    }
    if (p2p_head && p2p_spin_ != 0u) {
        if (!(st = p2p_check_errors()).ok()) return st;
    }
    uint32_t nk = 0u;
    std::memcpy(&nk, raw, sizeof(nk));
    nk = std::min<uint32_t>(nk, k);
    out->num_draft = nk;
    if (nk > 0u) {
        std::memcpy(out->ids.data(), raw + kOutIdsOff, uint64_t(nk) * 4u);
        std::memcpy(out->probs.data(), raw + kOutProbsOff, uint64_t(nk) * 4u);
    }
    slots_[slot].kv_len = std::min<uint32_t>(slots_[slot].kv_len, anchor_pos);
    ++stats_.proposals;
    stats_.drafted_tokens += nk;
    return Status::Ok();
}

Status Qwen4DFlashDrafter::propose(HipStream& /*stream*/, const DraftRequest& req, DraftProposal* out) {
    if (out == nullptr) return bad("propose: null out");
    *out = DraftProposal{};
    if (!req.slot.valid()) return bad("propose: invalid slot");
    uint64_t rng = req.rng_seed;
    Qwen4DFlashDraft d{};
    const uint32_t k = std::min<uint32_t>(req.max_k == 0 ? max_k_ : req.max_k, max_k_);
    Status st = propose_tokens(req.slot.slot_index, req.anchor_token, req.anchor_pos, k, req.temperature, &rng,
                               req.confidence_cut, &d);
    if (!st.ok()) return st;
    out->num_draft = d.num_draft;
    out->draft_ids = d.ids;
    out->draft_probs = d.probs;
    out->on_device = false;
    return Status::Ok();
}

void Qwen4DFlashDrafter::on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) {
    note_verify(slot.slot_index, proposed, accepted);
}

void Qwen4DFlashDrafter::note_verify(uint32_t /*slot*/, uint32_t /*proposed*/, uint32_t accepted) noexcept {
    stats_.accepted_tokens += accepted;
}

// Host-side twin of `propose_tokens` for a step whose draft came from the strict 4-gram prompt lookup: same
// precondition, same `kv_len` clamp, no GPU work (full audit next to the declaration in qwen4_dflash.hpp).
bool Qwen4DFlashDrafter::note_propose_bypassed(uint32_t slot, uint32_t anchor_pos, uint32_t num_tokens) noexcept {
    if (slot >= slots_.size() || slots_[slot].kv_len < anchor_pos) return false;
    slots_[slot].kv_len = std::min<uint32_t>(slots_[slot].kv_len, anchor_pos);
    ++stats_.pl_bypass_proposals;
    stats_.pl_bypass_tokens += num_tokens;
    return true;
}

void Qwen4DFlashDrafter::rollback_slot(uint32_t slot, uint32_t committed_len) noexcept {
    if (slot >= slots_.size()) return;
    slots_[slot].kv_len = std::min<uint32_t>(slots_[slot].kv_len, committed_len);
}

Status Qwen4DFlashDrafter::export_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                                          std::vector<uint8_t>* out) const {
    if (out == nullptr) return bad("export_slot_kv: null out");
    if (slot >= slots_.size()) return bad("export_slot_kv: slot out of range");
    if (token_count == 0u || token_count > slots_[slot].kv_len) return bad("export_slot_kv: token_count exceeds kv_len");
    const uint32_t rows = std::min<uint32_t>(token_count, kKvRingCap);
    const uint64_t row_bytes = uint64_t(cfg_.num_kv_heads) * cfg_.head_dim * 2u;
    const uint64_t span_bytes = uint64_t(rows) * row_bytes;
    const uint64_t expect = prefix_kv_bytes(token_count);
    if (!stage.valid()) return bad("export_slot_kv: invalid pinned stage");

    out->clear();
    out->reserve(expect);
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    HipStream& s0 = g_.stream(0);
    const uint64_t base = uint64_t(slot) * slot_bytes_;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        for (uint32_t kv_i = 0; kv_i < 2u; ++kv_i) {
            const uint64_t plane_off = base + (uint64_t(l) * 2u + kv_i) * plane_bytes_;
            uint64_t off = 0;
            while (off < span_bytes) {
                const uint64_t n = std::min<uint64_t>(stage.size(), span_bytes - off);
                if (!(st = s0.download_async(kv_slab_.view(plane_off + off, n), stage.view(0, n), n)).ok()) return st;
                if (!(st = s0.synchronize()).ok()) return st;
                const auto* p = static_cast<const uint8_t*>(stage.host_ptr());
                out->insert(out->end(), p, p + n);
                off += n;
            }
        }
    }
    if (out->size() != expect) return bad("export_slot_kv: internal byte count mismatch");
    return Status::Ok();
}

Status Qwen4DFlashDrafter::import_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                                          std::span<const uint8_t> bytes) {
    if (slot >= slots_.size()) return bad("import_slot_kv: slot out of range");
    if (token_count == 0u) {
        slots_[slot].kv_len = 0u;
        return Status::Ok();
    }
    const uint64_t expect = prefix_kv_bytes(token_count);
    if (bytes.size() != expect) return bad("import_slot_kv: payload size mismatch");
    if (!stage.valid()) return bad("import_slot_kv: invalid pinned stage");

    const uint32_t rows = std::min<uint32_t>(token_count, kKvRingCap);
    const uint64_t row_bytes = uint64_t(cfg_.num_kv_heads) * cfg_.head_dim * 2u;
    const uint64_t span_bytes = uint64_t(rows) * row_bytes;
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    HipStream& s0 = g_.stream(0);
    const uint64_t base = uint64_t(slot) * slot_bytes_;
    uint64_t src_off = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        for (uint32_t kv_i = 0; kv_i < 2u; ++kv_i) {
            const uint64_t plane_off = base + (uint64_t(l) * 2u + kv_i) * plane_bytes_;
            uint64_t off = 0;
            while (off < span_bytes) {
                const uint64_t n = std::min<uint64_t>(stage.size(), span_bytes - off);
                std::memcpy(stage.host_ptr(), bytes.data() + src_off, n);
                if (!(st = s0.upload_async(stage.view(0, n), kv_slab_.view(plane_off + off, n), n)).ok()) return st;
                if (!(st = s0.synchronize()).ok()) return st;
                off += n;
                src_off += n;
            }
        }
    }
    if (src_off != bytes.size()) return bad("import_slot_kv: internal byte count mismatch");
    slots_[slot].kv_len = token_count;
    // [P29W5] the imported ring rows [0, rows) feed both half rings too.
    if (tp2_ready_) return tp2_mirror_p29w5(slot, 0u, rows);
    return Status::Ok();
}

} // namespace magneto::qwen4
