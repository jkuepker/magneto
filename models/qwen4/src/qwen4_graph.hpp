#pragma once

// models/qwen4/src/qwen4_graph.hpp — Qwen4 TP=1 / TP=2 forward orchestrator (Slice D1).
//
// PURE C++20 (ZERO <hip/...>): drives `HipDevice` / `HipStream` / `HipBlasLtContext`, `qwen4_kernels.hpp`
// launchers and the `core/kernels/p2p_allreduce.hpp` P2P-BAR AllReduce. Everything (weights, workspaces,
// pinned staging, per-slot state, AllReduce buffers, host scratch) is allocated in `create()`; the forward
// path performs zero device / pinned allocations.
//
// Execution model (one host thread drives every rank):
//   * Every rank runs on its device's `compute_stream()`. Work is submitted ASYNC and INTERLEAVED per
//     AllReduce segment: for each phase (PLE, mixer + AR + hc_write, MoE + AR + hc_write) rank 0 is enqueued,
//     then rank 1. A rank is therefore never more than one AllReduce segment ahead of its peer on the host,
//     so a full GPU queue can never block the host before the peer's matching AllReduce is submitted.
//   * HipGraphs (TP=2: a PAIR of single-device graphs g0 / g1, keyed together): captured by recording both
//     streams (`begin_capture` on s0 and s1, interleaved submission — nothing executes during capture, so
//     the P2P spin-waits cannot hang), `end_capture` on both, then replayed by submitting `launch_graph(g0)`
//     on s0 and `launch_graph(g1)` on s1 back-to-back BEFORE synchronizing either stream. Cross-rank sync is
//     only the AllReduce's SYSTEM-scope device flags (device seq counters) — zero cross-device hipEvent nodes.
//     If either capture fails, both are discarded and the step runs eagerly; a single graph is never launched.
//   * Dynamic per-step data stays OUTSIDE the graph body and lands in fixed device addresses before launch:
//     the ragged-batch descriptor blob (one H2D), the PLE F8 rows (one H2D per PLE layer) and the embedding
//     rows (per-token d2d copies; there is no embedding-gather kernel in `qwen4_kernels.hpp`).
//
// Logits: vocab-parallel `lm_head`; rank r owns columns [r * V / tp, (r + 1) * V / tp). The device logits shard
// is capped at `logits_rows` rows ([logits_rows, V / tp] F32 per rank — a literal [max_T, V / tp] shard would
// be ~1 GiB per card at max_T = 2048). Full-vocab per-row gathers for offline prompt logprobs / G1-Q stream
// through `Qwen4ForwardRequest::host_logits` in chunks of `logits_rows` rows. Greedy / top-K / temperature
// sampling merge the two shards on the HOST (there is no argmax / sampler kernel for Qwen4 yet).

#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"
#include "qwen4/ple_host.hpp"
#include "qwen4/weights_exl3.hpp"
#include "qwen4/weights_fitq.hpp"
#include "qwen4/weights_fitq2.hpp"
#include "qwen4/weights_qwen4.hpp"

#include "exl3_head_screen.hpp"
#include "fitq2_head_screen.hpp"
#include "fitq_head_screen.hpp"
#include "fitq_launchers.hpp"
#include "fitq2_launchers.hpp"
#include "fitq_wmma_tiles.hpp"
#include "p2p_allreduce.hpp"
#include "qwen4_embed_host.hpp"
#include "qwen4_gdn.hpp"      // [P25] tree descriptor + tree-mode launchers (pure C++)
#include "qwen4_kernels.hpp"
#include "qwen4_state.hpp"
#include "qwen4_subframe_sp_plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace magneto::qwen4 {

inline constexpr uint32_t kQ4RecurrentMaxSegment = 8;  // per-sequence rows that take the exact recurrent path
inline constexpr uint32_t kQ4GraphMaxRows        = 16; // largest captured step (decode R / batched B / verify)

// ============================================================================
// [P19-W4] Pure host policy helpers (no HIP; the CPU tests in `test_p19_w4_engine.inc` pin exactly these functions, and
// `qwen4_graph.cpp` / `qwen4_engine.cpp` call them -- there is no second copy of the logic).
// ============================================================================

// P19 env-flag rule: unset / empty / anything but the exact string "0" => ON. Callers read the env ONCE (static / member).
inline constexpr bool qwen4_p19_flag_on(const char* v) noexcept {
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

// ---- chain2 (R = 16) DFlash2 verify-depth policy ---------------------------------------------------------------------
// Legacy (chain2 off): cap = min(15, block_size - 1), request default 7, `spec_k = clamp(min(req, cap), 1, cap)` -- the exact
// pre-P19 line of `Qwen4Engine::init`. chain2 on: the verify window may grow past one drafter block, up to
// min(chain2_cap, kQ4MaxSpecRows, kQ4GraphMaxRows - 1) rows of drafts; a request of 0 ("default") then means "the whole cap".
// [P19-WIRE] `chain2_cap` is owned by the `p19-dflash-r16` drafter (qwen4_dflash.hpp); the Coordinator passes it through
// `MAGNETO_P19_HAVE_CHAIN2` / `MAGNETO_P19_CHAIN2_CAP` in `qwen4_engine.cpp` (both undefined => chain2 off => legacy).
inline constexpr uint32_t qwen4_p19_dflash_spec_k(uint32_t req_max_draft_k, uint32_t block_size, bool chain2_on,
                                                  uint32_t chain2_cap) noexcept {
    const uint32_t hw = kQ4MaxSpecRows < kQ4GraphMaxRows - 1u ? kQ4MaxSpecRows : kQ4GraphMaxRows - 1u;
    uint32_t       cap = block_size > 1u ? block_size - 1u : 1u;
    if (cap > hw) cap = hw;
    if (chain2_on) {
        const uint32_t c2 = chain2_cap < hw ? chain2_cap : hw;
        if (c2 > cap) cap = c2;
    }
    const uint32_t req = req_max_draft_k == 0u ? (chain2_on ? cap : 7u) : req_max_draft_k;
    const uint32_t k   = req < cap ? req : cap;
    return k < 1u ? 1u : k;
}

// ---- tail suffix extension of a neural draft ---------------------------------------------------------------------------
// The draft verified next step is [anchor, d_0 .. d_{m-1}]. When `m < cap` the remaining rows can be filled by prompt-lookup
// on the *tail* of the virtual sequence V = hist ++ draft (hist = the slot's accepted history whose LAST token is the anchor;
// draft = the neural ids): the last kQ4P19TailMinMatch tokens of V are searched backwards for an earlier occurrence, and the
// tokens that followed it are proposed after d_{m-1}. Pure host code, no allocation (the caller passes a stack buffer).
//   * Verified exactly like any draft (accept while target argmax == draft; emitted tokens are target tokens) => T = 0 parity.
//   * Never matches across / drafts a stop token (the suffix must not contain one; the continuation is cut BEFORE the first).
//   * `window` (> 0) bounds the backwards scan to occurrences ending in the last `window` tokens (0 = unlimited).
//   * The most recent occurrence decides; continuation length <= min(cap, kMaxDraftTokens, tokens that really exist, match_len).
inline constexpr uint32_t kQ4P19TailMinMatch    = 6u;
inline constexpr uint32_t kQ4P19TailMaxMatchLen = 64u;
inline constexpr uint32_t kQ4P19TailMaxOut      = 16u;  // == kMaxDraftTokens (include/magneto/spec.hpp)

inline uint32_t qwen4_p19_tail_ext(std::span<const int32_t> hist, std::span<const int32_t> draft, uint32_t cap,
                                   std::span<const int32_t> stop_ids, int32_t* out, size_t window = 0u,
                                   uint32_t* match_len = nullptr) noexcept {
    constexpr size_t G = kQ4P19TailMinMatch;
    if (match_len != nullptr) *match_len = 0u;
    const size_t N0 = hist.size(), N = N0 + draft.size();
    if (out == nullptr || cap == 0u || N < G + 1u) return 0u;
    const auto at = [&](size_t i) noexcept -> int32_t { return i < N0 ? hist[i] : draft[i - N0]; };
    const auto is_stop = [&](int32_t t) noexcept {
        for (const int32_t s : stop_ids) {
            if (s == t) return true;
        }
        return false;
    };
    for (size_t i = N - G; i < N; ++i) {
        if (is_stop(at(i))) return 0u;
    }
    const int32_t a1 = at(N - 1u), a2 = at(N - 2u);
    // e = index of the LAST token of an earlier occurrence, e in [e_min, N - 2] (e >= G - 1 so the G-gram fits).
    size_t e_min = G - 1u;
    if (window != 0u && N > window + G) e_min = std::max<size_t>(e_min, N - 1u - window);
    for (size_t e = N - 2u;; --e) {
        if (at(e) == a1 && at(e - 1u) == a2) {  // trailing-bigram prefilter
            bool eq = true;
            for (size_t j = 2u; j < G && eq; ++j) eq = (at(e - j) == at(N - 1u - j));
            if (eq) {
                size_t L = G;  // backwards extension, never across a stop token
                while (L < kQ4P19TailMaxMatchLen && L <= e && at(e - L) == at(N - 1u - L) && !is_stop(at(e - L))) ++L;
                const size_t   avail = N - 1u - e;  // >= 1 real continuation tokens
                const uint32_t n =
                    uint32_t(std::min<size_t>({size_t(cap), size_t(kQ4P19TailMaxOut), avail, L}));
                uint32_t w = 0u;
                for (; w < n; ++w) {
                    const int32_t t = at(e + 1u + w);
                    if (is_stop(t)) break;
                    out[w] = t;
                }
                if (match_len != nullptr) *match_len = uint32_t(L);
                return w;  // the most recent occurrence decides (0 => miss)
            }
        }
        if (e == e_min) break;
    }
    return 0u;
}

// Rows still free for a tail extension of an `m`-token draft under the cap `h_cap` (0 => no extension: empty draft, or full).
inline constexpr uint32_t qwen4_p19_tail_room(uint32_t m, uint32_t h_cap) noexcept {
    return (m >= 1u && m < h_cap) ? h_cap - m : 0u;
}

// ============================================================================
// [P25] Speculative tree (pure host; the CPU / GPU tests pin these functions, the graph and the engine call them).
// ============================================================================
static_assert(kQ4TreeMaxNodes == kQ4MaxVerifyRows, "a tree fits one verify window");

// Topological token tree of a single verify window: node 0 = the anchor (parent -1, depth 0, mask 1), 0 <= parent[i] < i,
// depth[i] = depth[parent[i]] + 1, mask[i] = (1 << i) | mask[parent[i]].
struct Qwen4TreeSpec {
    uint32_t                               num_nodes = 0;
    std::array<int32_t, kQ4TreeMaxNodes>   parent{};
    std::array<uint32_t, kQ4TreeMaxNodes>  depth{};
    std::array<uint32_t, kQ4TreeMaxNodes>  mask{};
};

// Recomputes depth / mask from `parent[0 .. num_nodes)`; false when the parents are not a valid topological tree.
inline bool qwen4_tree_finalize(Qwen4TreeSpec* t) noexcept {
    if (t == nullptr || t->num_nodes == 0u || t->num_nodes > kQ4TreeMaxNodes || t->parent[0] != -1) return false;
    t->depth[0] = 0u;
    t->mask[0]  = 1u;
    for (uint32_t i = 1; i < t->num_nodes; ++i) {
        const int32_t p = t->parent[i];
        if (p < 0 || uint32_t(p) >= i) return false;
        t->depth[i] = t->depth[uint32_t(p)] + 1u;
        t->mask[i]  = (1u << i) | t->mask[uint32_t(p)];
    }
    for (uint32_t i = t->num_nodes; i < kQ4TreeMaxNodes; ++i) {
        t->parent[i] = -1;
        t->depth[i]  = 0u;
        t->mask[i]   = 0u;
    }
    return true;
}

// Every invariant of a finalized tree (topological order, depth / mask consistency).
inline bool qwen4_tree_valid(const Qwen4TreeSpec& t) noexcept {
    if (t.num_nodes == 0u || t.num_nodes > kQ4TreeMaxNodes || t.parent[0] != -1 || t.depth[0] != 0u || t.mask[0] != 1u) {
        return false;
    }
    for (uint32_t i = 1; i < t.num_nodes; ++i) {
        const int32_t p = t.parent[i];
        if (p < 0 || uint32_t(p) >= i) return false;
        if (t.depth[i] != t.depth[uint32_t(p)] + 1u) return false;
        if (t.mask[i] != ((1u << i) | t.mask[uint32_t(p)])) return false;
    }
    return true;
}

// parent[i] == i - 1 for every node: the tree is the plain linear chain (verified with the Phase 24 linear path).
inline bool qwen4_tree_is_chain(const Qwen4TreeSpec& t) noexcept {
    for (uint32_t i = 1; i < t.num_nodes; ++i) {
        if (t.parent[i] != int32_t(i) - 1) return false;
    }
    return true;
}

// Root -> node path (node indices, ascending == ascending depth). Returns its length depth[node] + 1 (0 on a bad node).
inline uint32_t qwen4_tree_path(const Qwen4TreeSpec& t, uint32_t node, uint32_t* out) noexcept {
    if (out == nullptr || node >= t.num_nodes) return 0u;
    uint32_t n = 0u;
    for (uint32_t j = 0; j <= node; ++j) {
        if (((t.mask[node] >> j) & 1u) != 0u) out[n++] = j;
    }
    return n;
}

// The first `n` nodes of a topological tree are a valid tree (every parent precedes its child).
inline Qwen4TreeSpec qwen4_tree_truncate(const Qwen4TreeSpec& t, uint32_t n) noexcept {
    Qwen4TreeSpec r = t;
    r.num_nodes     = std::min<uint32_t>(n, t.num_nodes);
    for (uint32_t i = r.num_nodes; i < kQ4TreeMaxNodes; ++i) {
        r.parent[i] = -1;
        r.depth[i]  = 0u;
        r.mask[i]   = 0u;
    }
    return r;
}

// Greedy tree verification. `tok[i]` = token of node i (tok[0] = anchor), `target[i]` = the target's argmax AFTER node i
// (i.e. the token plain decode emits after node i's root path). Walk from the root: accept the (unique, no duplicate
// siblings) child whose token equals target[cur]; stop when none matches. `len` = accepted nodes incl. the anchor (>= 1),
// win[0 .. len) = their node indices (win[0] = 0, strictly increasing, win[j] >= j), bonus = target[win[len - 1]].
struct Qwen4TreeWalk {
    uint32_t                               len = 1;
    std::array<uint32_t, kQ4TreeMaxNodes>  win{};
    int32_t                                bonus = -1;
};
inline Qwen4TreeWalk qwen4_tree_greedy_walk(const Qwen4TreeSpec& t, const int32_t* tok, const int32_t* target) noexcept {
    Qwen4TreeWalk w;
    w.win[0] = 0u;
    if (tok == nullptr || target == nullptr || t.num_nodes == 0u) return w;
    uint32_t cur = 0u;
    for (;;) {
        uint32_t found = 0u;  // 0 = none (node 0 is never a child)
        for (uint32_t c = cur + 1u; c < t.num_nodes; ++c) {
            if (t.parent[c] == int32_t(cur) && tok[c] == target[cur]) {
                found = c;
                break;
            }
        }
        if (found == 0u) break;
        w.win[w.len++] = found;
        cur            = found;
    }
    w.bonus = target[cur];
    return w;
}

// win[j] == j for every j < len: the accepted path is the linear prefix (no KV / tap compaction needed).
inline bool qwen4_tree_win_contiguous(const uint32_t* win, uint32_t len) noexcept {
    for (uint32_t j = 0; j < len; ++j) {
        if (win[j] != j) return false;
    }
    return true;
}

// ---- TP=2 prefill AllReduce routing (attn reduce, MoE reduce, `run_body`'s defer permit all call THIS) ---------------------
// A prefill reduce phase may replace the fused AllReduce + hc_write (`launch_p2p_allreduce_hc_write`, vec8 kernel on the
// legacy path) by a bulk INT8 / WHT6 AllReduce + a deferred write into the next collapse. Every input is rank-symmetric
// (static knobs, shape, symmetric state), so both ranks decide identically BEFORE anything of the call is enqueued.
enum class Qwen4P19ReduceRoute : uint8_t { HcWrite = 0, Wht6 = 1, BulkI8 = 2 };
enum class Qwen4P19RouteWhy : uint8_t {
    Routed = 0,     // a bulk route was chosen
    NotTp2,         // single GPU
    Recurrent,      // decode / verify step (the 1wg / norm paths own it)
    DenseExact,     // rows_exact dense step
    TokenRange,     // T <= kQ4HcWriteReadMaxTokens or T > 65535
    HiddenAlign,    // hidden % 8 != 0
    NoPermit,       // MoE reduce without run_body's defer permit
    W14Off,         // q4_hc_write_down_w14_enabled() == false (A/B opt-out)
    NoClassF,       // hc_class_f_supported false (consumer cannot take the fused Class F write)
    P2pUnsupported, // neither p2p_wht6_out_supported nor p2p_bulk_i8_out_supported (mode resolves to 0/1/2, no bulk buffers, slot too small)
};
inline constexpr uint32_t kQ4P19RouteWhyCount = 10u;

struct Qwen4P19ReduceIn {
    bool     tp2         = false;
    bool     recurrent   = false;
    bool     d_exact     = false;
    bool     need_permit = false;  // MoE reduce: the consumer is the next layer's collapse, which only run_body's permit guarantees
    bool     have_permit = false;
    bool     w14         = false;
    bool     class_f     = false;
    bool     wht6        = false;  // p2p_wht6_out_supported(...)
    bool     bulk_i8     = false;  // p2p_bulk_i8_out_supported(...)
    uint32_t T           = 0;
    uint32_t hidden      = 0;
    uint32_t read_max    = 16u;    // kQ4HcWriteReadMaxTokens
};
struct Qwen4P19ReduceDecision {
    Qwen4P19ReduceRoute route = Qwen4P19ReduceRoute::HcWrite;
    Qwen4P19RouteWhy    why   = Qwen4P19RouteWhy::NotTp2;
};
// The exact legacy predicate of phase_mixer_reduce / phase_moe_reduce, plus the first failing reason (diagnostics / tests).
inline constexpr Qwen4P19ReduceDecision qwen4_p19_prefill_reduce_route(const Qwen4P19ReduceIn& in) noexcept {
    using W = Qwen4P19RouteWhy;
    if (!in.tp2) return {Qwen4P19ReduceRoute::HcWrite, W::NotTp2};
    if ((in.hidden & 7u) != 0u) return {Qwen4P19ReduceRoute::HcWrite, W::HiddenAlign};
    if (in.recurrent) return {Qwen4P19ReduceRoute::HcWrite, W::Recurrent};
    if (in.d_exact) return {Qwen4P19ReduceRoute::HcWrite, W::DenseExact};
    if (in.T <= in.read_max || in.T > 65535u) return {Qwen4P19ReduceRoute::HcWrite, W::TokenRange};
    if (in.need_permit && !in.have_permit) return {Qwen4P19ReduceRoute::HcWrite, W::NoPermit};
    if (!in.w14) return {Qwen4P19ReduceRoute::HcWrite, W::W14Off};
    if (!in.class_f) return {Qwen4P19ReduceRoute::HcWrite, W::NoClassF};
    if (in.wht6) return {Qwen4P19ReduceRoute::Wht6, W::Routed};
    if (in.bulk_i8) return {Qwen4P19ReduceRoute::BulkI8, W::Routed};
    return {Qwen4P19ReduceRoute::HcWrite, W::P2pUnsupported};
}
inline constexpr const char* qwen4_p19_route_why_name(Qwen4P19RouteWhy w) noexcept {
    switch (w) {
        case Qwen4P19RouteWhy::Routed: return "routed";
        case Qwen4P19RouteWhy::NotTp2: return "not_tp2";
        case Qwen4P19RouteWhy::Recurrent: return "recurrent";
        case Qwen4P19RouteWhy::DenseExact: return "dense_exact";
        case Qwen4P19RouteWhy::TokenRange: return "token_range";
        case Qwen4P19RouteWhy::HiddenAlign: return "hidden_align";
        case Qwen4P19RouteWhy::NoPermit: return "no_permit";
        case Qwen4P19RouteWhy::W14Off: return "w14_off";
        case Qwen4P19RouteWhy::NoClassF: return "no_class_f";
        case Qwen4P19RouteWhy::P2pUnsupported: return "p2p_unsupported";
    }
    return "?";
}

// ---- MoE routed-output zero-fill elision (exl3_moe_compute) --------------------------------------------------------------
// The SIMT w13/w2 + combine and the grouped WMMA forward OVERWRITE every [m, c] of `rt` (combine kernels write acc = 0 for rows
// whose ids are all invalid; the atomic w2 mode zeroes `y_out` inside the launcher), so a caller-side memset is dead work as
// long as the launchers do not silently no-op. They no-op exactly when a precondition below fails -- the zero-fill is kept then.
inline constexpr bool qwen4_p19_exl3_moe_fills_output(uint32_t gate_k_bits, uint32_t up_k_bits, uint32_t down_k_bits,
                                                      uint8_t gate_cb, uint8_t up_cb, uint8_t down_cb, uint32_t K,
                                                      uint32_t I, uint32_t N, uint32_t T, uint32_t topk) noexcept {
    const auto kbits_ok = [](uint32_t b) { return b == 4u || b == 5u || b == 6u; };
    const auto cb_ok    = [](uint8_t c) { return c == 2u || c == 3u; };
    const bool pair_ok  = (gate_k_bits == up_k_bits && kbits_ok(gate_k_bits)) || (gate_k_bits == 4u && up_k_bits == 5u) ||
                          (gate_k_bits == 5u && up_k_bits == 4u);
    return T != 0u && topk != 0u && K != 0u && I != 0u && N != 0u && (K & 127u) == 0u && (I & 127u) == 0u &&
           (N & 127u) == 0u && pair_ok && kbits_ok(down_k_bits) && cb_ok(gate_cb) && gate_cb == up_cb && cb_ok(down_cb);
}

// DFlash2 target-tap capture point (`MAGNETO_Q4_DFLASH_TAP_MODE`: attn_next | attn_cur | mean | stream0 | final_hc).
//   AttnNext  x = attn hc_collapse of layer l + 1 (== the collapsed residual after layer l; after the last layer: final_hc)
//   AttnCur   x = attn hc_collapse of layer l itself
//   Mean      mean of the 4 mHC streams after layer l      Stream0  mHC stream 0 after layer l
//   FinalHc   final_hc exit mixer applied to the residual after layer l
enum class Qwen4DFlashTapMode : uint8_t { AttnNext = 0, AttnCur = 1, Mean = 2, Stream0 = 3, FinalHc = 4 };
inline constexpr uint32_t kQ4DFlashMaxTaps = 8;

struct Qwen4GraphOptions {
    std::string model_dir;                       // HF dir: config.json + *.safetensors
    uint32_t    tp                    = 1;       // 1 or 2
    std::array<int32_t, kQ4MaxTpRanks> device_ids = {0, 1};
    uint32_t    max_slots             = 16;
    uint32_t    max_model_len         = 65536;
    uint32_t    max_tokens            = 2048;    // max_T: prefill chunk / workspace rows per sub-batch
    uint32_t    max_seqs_per_step     = 16;      // sequences per sub-batch
    uint32_t    logits_rows           = 64;      // device logits shard rows (>= max_seqs_per_step, >= 4)
    uint32_t    page_tokens           = 256;
    uint32_t    num_kv_pages          = 0;       // 0 => kv_budget_bytes, else auto from free VRAM
    uint64_t    kv_budget_bytes       = 0;       // per rank
    uint64_t    vram_reserve_bytes    = 1ULL << 30;
    uint32_t    spec_rows             = 0;       // K extra recurrent versions (K <= kQ4MaxSpecRows = 15); 0 = spec off
    // DFlash2 target taps (rank 0 only): after the main trunk (never the MTP layer) `dflash_taps()` holds
    // [max_tokens, dflash_num_taps * H] BF16, token-major interleaved: tap k of token t at ((t * num_taps + k) * H)
    // (see dflash_taps_rank0()).
    std::array<uint32_t, kQ4DFlashMaxTaps> dflash_tap_layers{};  // e.g. {19, 23, 27, 31, 35}
    uint32_t    dflash_num_taps       = 0;       // 0 = capture off, <= kQ4DFlashMaxTaps
    Qwen4DFlashTapMode dflash_tap_mode = Qwen4DFlashTapMode::AttnNext;
    bool        enable_snapshots      = true;
    bool        use_hip_graphs        = true;
    bool        kv_fp8                = false;   // opt-in via MAGNETO_Q4_KV_FP8=1 (E4M3 paged KV + F32 scales)
    bool        kv_q8                 = false;   // opt-in via MAGNETO_Q4_KV_Q8=1 (int8 paged KV; wins over kv_fp8)
    bool        kv_wht_q4             = false;   // opt-in via `--kv-dtype wht-q4` or MAGNETO_Q4_KV_WHT_Q4=1 (WHT-128 K8/V4)
    bool        embed_host            = false;   // opt-in via MAGNETO_Q4_EMBED_HOST=1 (keep embed_tokens in host RAM)
    bool        no_head_screen        = true;    // true (default): never build the per-rank NVFP4 lm_head HeadScreen
    bool        no_fitq_head_screen   = false;   // false (default): build the exact FITQ Plain8 lm_head HeadScreen
    uint32_t    graph_warmup_steps    = 1;       // eager executions of a graph shape before it is captured
    uint32_t    p2p_blocks            = 8;       // AllReduce blocks; 0 = k_p2p::kP2PDefaultBlocks (32)
    uint64_t    p2p_spin_limit        = 0;       // 0 = spin forever (production); tests should bound it
    uint64_t    pinned_cap_bytes      = kDefaultPinnedCapBytes; // TOTAL across ranks (split evenly per device)
    uint64_t    loader_staging_bytes  = 128ULL << 20;          // per rank, released after load
    // [P25] > 1: the engine verifies DFlash2 trees of up to this many nodes; prewarm_graphs() also captures the tree
    // verify shape (B = 1, R = tree_prewarm_nodes). 0 = no tree prewarm (tree steps still capture lazily).
    uint32_t    tree_prewarm_nodes    = 0;

    static Qwen4GraphOptions from_engine(const EngineConfig& e);
};

// FITQ matrix view (LOCAL shape, by value; the payload views point into `Qwen4FitqDeviceWeights::slabs`).
// `kind == FitqStorageKind::Exact` => the tensor is a plain BF16 `[rows, cols]` matrix in `exact_bf16`.
struct Qwen4FitqLinear {
    FitqStorageKind kind    = FitqStorageKind::Exact;
    FitqCodeType    code    = FitqCodeType::Unknown;
    float           unit    = 1.0f;
    uint32_t        rows    = 0;  // local N
    uint32_t        cols    = 0;  // local K
    uint32_t        rot_in  = 1;
    uint32_t        rot_out = 1;
    DeviceView      payload, s_row, sign_in, out_signs;
    DeviceView      exact_bf16;
    bool            valid() const noexcept { return kind == FitqStorageKind::Exact ? exact_bf16.valid() : payload.valid(); }
};

// FITQ 2.0 matrix view (LOCAL shape, by value; payload views point into `Qwen4Fitq2DeviceWeights::slabs`).
// `kind == FitqStorageKind::Exact` => plain BF16 `[rows, cols]` matrix in `exact_bf16`. `s_row` is FP32 `[rows]`.
struct Qwen4Fitq2Linear {
    FitqStorageKind kind    = FitqStorageKind::Exact;
    Fitq2CodeType   code    = Fitq2CodeType::Unknown;
    float           unit    = 1.0f;
    uint32_t        rows    = 0;  // local N
    uint32_t        cols    = 0;  // local K
    uint32_t        rot_in  = 1;
    uint32_t        rot_out = 1;
    DeviceView      payload, s_row, sign_in, out_signs;
    DeviceView      exact_bf16;
    bool            valid() const noexcept { return kind == FitqStorageKind::Exact ? exact_bf16.valid() : payload.valid(); }
};

// Resolved per-rank weight views (no string lookups on the hot path).
struct Qwen4LayerViews {
    uint32_t  layer          = 0;
    bool      full           = false;  // GQA (+QSA) vs GDN
    bool      mtp            = false;
    int32_t   linear_ordinal = -1;     // index into Qwen4StatePool::gdn_state / gdn_conv
    int32_t   kv_ordinal     = -1;     // index into Qwen4StatePool::kv / qsa (MTP layers follow the 10 GQA ones)
    int32_t   ple_ordinal    = -1;     // index into Qwen4StatePool::ple_conv / Qwen4Graph::ple_tables

    HcWeights attn_hc;
    HcWeights mlp_hc;

    DeviceView ple_key_proj, ple_value_proj, ple_conv_w, ple_norm_key, ple_norm_query, ple_norm_conv;

    DeviceView gdn_in_qkv, gdn_in_z, gdn_in_a, gdn_in_b, gdn_conv_w, gdn_A_log, gdn_dt_bias, gdn_norm_w, gdn_out_proj;

    DeviceView q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
    DeviceView idx_qk_proj, idx_q_ln, idx_k_ln;  // empty when the checkpoint has no QSA indexer

    DeviceView      router_w;                    // BF16 [E, H]
    MoeFp8Experts   experts;                     // FP8 checkpoints only
    MoeSharedExpert shared;                      // BF16 views (both formats)

    // FITQ only (`cfg.is_fitq`): quantized-or-exact projections (the BF16 DeviceViews above stay empty for these)
    // and the routed-expert slabs (points into `Qwen4Graph::fitq_[r].moe`; null on FP8 checkpoints).
    Qwen4FitqLinear f_gdn_qkv, f_gdn_z, f_gdn_qkvz, f_gdn_a, f_gdn_b, f_gdn_out;
    Qwen4FitqLinear f_q, f_k, f_v, f_o, f_idx_qk;
    Qwen4FitqLinear f_shared_gate, f_shared_up, f_shared_down;
    const Qwen4FitqMoeLayer* fitq_moe = nullptr;

    // FITQ 2.0 only (`cfg.is_fitq2`): quantized-or-exact projections (packed fq0p5..fq6 / plain8 / exact BF16,
    // FP32 `s_row`, native `input_major`) and routed-expert slabs (`Qwen4Graph::fitq2_[r].moe`).
    Qwen4Fitq2Linear f2_ple_key, f2_ple_value;
    Qwen4Fitq2Linear f2_gdn_qkv, f2_gdn_z, f2_gdn_a, f2_gdn_b, f2_gdn_out;
    Qwen4Fitq2Linear f2_q, f2_k, f2_v, f2_o, f2_idx_qk;
    Qwen4Fitq2Linear f2_shared_gate, f2_shared_up, f2_shared_down;
    const Qwen4Fitq2MoeLayer* fitq2_moe = nullptr;

    // EXL3 only (`cfg.is_exl3`): trellis-quantized-or-exact projections (the BF16 DeviceViews above stay empty for
    // these) and the routed-expert groups (points into `Qwen4Graph::exl3_[r].moe`; null otherwise). The router,
    // `shared.gate_inp`, norms and mHC / PLE tensors stay BF16 views.
    Qwen4Exl3Linear e_gdn_qkv, e_gdn_z, e_gdn_a, e_gdn_b, e_gdn_out;
    Qwen4Exl3Linear e_q, e_k, e_v, e_o, e_idx_qk;
    Qwen4Exl3Linear e_shared_gate, e_shared_up, e_shared_down;
    const Qwen4Exl3MoeLayer* exl3_moe = nullptr;
};

struct Qwen4RankViews {
    DeviceView embed_tokens;                     // BF16 [V, H] (replicated); empty on FITQ
    DeviceView lm_head;                          // BF16 [V / tp, H] (vocab-parallel); empty on FITQ
    FitqInt8RowTable f_embed;                    // FITQ / FITQ 2.0 `int8row` [V, H] (replicated)
    Qwen4FitqLinear  f_lm_head;                  // FITQ `plain8` [V / tp, H]
    Qwen4Fitq2Linear f2_lm_head;                 // FITQ 2.0 `packed` / `plain8` / `exact` [V / tp, H]
    HcWeights  final_hc;                         // model.language_model.hyper_connection_mixer
    std::vector<Qwen4LayerViews> layers;         // num_hidden_layers
    // MTP (qwen4_mtp, Slice D2b)
    std::vector<Qwen4LayerViews> mtp_layers;
    HcWeights  mtp_final_hc;
    DeviceView mtp_pre_fc_norm_embedding, mtp_fc_embedding, mtp_pre_fc_norm_hidden, mtp_fc_hidden;
    // EXL3 (`cfg.is_exl3`): `embed_tokens` stays a BF16 view (`embed_fused_` path); `lm_head` is a trellis matrix
    // [V / tp, H] (`e_lm_head`). `qwen4_mtp` calls `linear_bf16` on `mtp_fc_embedding` / `mtp_fc_hidden`, so for EXL3
    // those two are dequantized ONCE at init into BF16 (`converted_`); `e_mtp_fc_*` keep the trellis source of truth.
    Qwen4Exl3Linear e_lm_head, e_mtp_fc_emb, e_mtp_fc_hid;
};

// One sequence of a forward request. Tokens are consecutive, starting at `pos0`, which MUST equal
// `state_pool().seq_len(slot)` (recurrent state is only valid at the committed length).
struct Qwen4SeqInput {
    uint32_t                 slot        = 0;
    std::span<const int32_t> tokens;
    uint32_t                 pos0        = 0;
    bool                     want_logits = true;   // logits row for the LAST token
    bool                     all_logits  = false;  // logits rows for EVERY token (verify / prompt logprobs)
    // Speculative verify window (tokens = [last sampled token, d1 .. dK], <= 4 rows): every row writes a
    // versioned recurrent record and nothing is committed; call `state_pool().commit_verify(slot, kept)`
    // afterwards (kept = accepted drafts + 1).
    bool                     verify      = false;
    // [P25] Tree verify (requires `verify`, the ONLY sequence of the request, tree->num_nodes == tokens.size() and
    // `tree_verify_supported(pos0, num_nodes)`): token i is tree node i. Commit with `commit_tree_verify` (not
    // `state_pool().commit_verify`). nullptr = the linear chain (Phase 24 path).
    const Qwen4TreeSpec*     tree        = nullptr;
};

// Logits row i of a result came from token `token` of request sequence `seq`.
struct Qwen4LogitRow {
    uint32_t seq   = 0;
    uint32_t token = 0;
};

// Passed to `on_chunk` after each sub-batch completed (all ranks synchronized).
struct Qwen4ChunkInfo {
    uint32_t                  num_tokens = 0;
    std::span<const uint32_t> seq_index;          // per token row: index into request seqs
    std::span<const uint32_t> token_offset;       // per token row: offset within that sequence's tokens
    std::array<DeviceView, kQ4MaxTpRanks> hc_states{}; // rank r: [num_tokens, hc * H] BF16 (want_hc_states)
};

using Qwen4HostLogitsFn = std::function<Status(const Qwen4LogitRow& row, std::span<const float> logits_full_vocab)>;
using Qwen4ChunkFn      = std::function<Status(const Qwen4ChunkInfo& chunk)>;
// Diagnostic per-layer hook (forces eager): rank-0 residual stream h [num_tokens, hc, H] BF16 after `layer`.
// It may synchronize / download on `stream0` (rank 1 is always enqueued through the same layer first).
using Qwen4LayerHookFn  = std::function<Status(uint32_t layer, const DeviceView& h_rank0, uint32_t num_tokens,
                                               HipStream& stream0)>;

struct Qwen4ForwardRequest {
    std::span<const Qwen4SeqInput> seqs;
    bool              want_hc_states = false;  // copy h after the last layer into hc_states (MTP input)
    bool              force_eager    = false;
    // Caller only needs `greedy()` ids (every sequence temperature == 0, no logit_bias / prompt_logprobs / host
    // logits). Enables the exact NVFP4 HeadScreen for <= 16 logits rows: no logits are materialized, so
    // fetch_logits() / logits_row() / topk_row() / sample_row() are invalid after such a forward.
    bool              greedy_only    = false;
    Qwen4HostLogitsFn host_logits;            // offline only: full-vocab F32 per requested row (no row cap)
    Qwen4ChunkFn      on_chunk;
    Qwen4LayerHookFn  layer_hook;
};

struct Qwen4ForwardResult {
    uint32_t                         num_logit_rows = 0;     // rows in the device shards (0 with host_logits)
    std::span<const Qwen4LogitRow>   rows;                   // valid until the next forward
    std::array<DeviceView, kQ4MaxTpRanks> logits{};          // rank r: [num_logit_rows, vocab_shard] F32
    std::array<uint32_t, kQ4MaxTpRanks>   vocab_begin{};
    std::array<uint32_t, kQ4MaxTpRanks>   vocab_end{};
    uint32_t                         num_tokens   = 0;
    uint32_t                         sub_batches  = 0;
    bool                             used_graph   = false;
};

struct Qwen4GraphMetrics {
    uint64_t ple_h2d_bytes          = 0;  // PLE F8 rows shipped H2D (all ranks)
    uint64_t step_h2d_bytes         = 0;  // batch descriptor blobs shipped H2D (all ranks)
    uint64_t embed_row_copies       = 0;  // per-token embedding d2d copies (all ranks)
    uint64_t steps_eager            = 0;  // sub-batches executed eagerly
    uint64_t steps_graph            = 0;  // sub-batches replayed from (paired) HipGraphs
    // steps_eager == ineligible + warmup + disabled (attribution of every eager sub-batch):
    uint64_t steps_eager_ineligible = 0;  // not graph-eligible (prefill T > kQ4GraphMaxRows, multi sub-batch, host logits)
    uint64_t steps_eager_warmup     = 0;  // first-seen graph key (graph_warmup_steps eager runs before capture)
    uint64_t steps_eager_disabled   = 0;  // key whose capture failed (stays eager)
    uint64_t graph_captures         = 0;
    uint64_t graph_capture_failures = 0;
    uint64_t mtp_steps_graph        = 0;  // batched MTP draft steps replayed from (paired) HipGraphs (served only)
    uint64_t mtp_steps_eager        = 0;  // batched MTP draft steps executed eagerly (served only)
    uint64_t workspace_bytes_per_rank = 0;
    uint64_t exl3_scratch_bytes_per_rank = 0;  // EXL3 persistent dense scratch + MoE union scratch (0 on other formats)
    // [P25] tree verify: forwards run in tree mode / commits / commits whose winning path needed a KV + tap compaction.
    uint64_t tree_steps             = 0;
    uint64_t tree_commits           = 0;
    uint64_t tree_compactions       = 0;
    std::array<uint64_t, kQ4MaxTpRanks> weight_bytes{};
    Qwen4StateMetrics state;
};

// Generic ragged-batch descriptor for the building-block API (used by forward_tokens and qwen4_mtp).
struct Qwen4BatchDesc {
    uint32_t                 num_tokens = 0;
    uint32_t                 num_seqs   = 0;
    std::span<const int32_t> cu_seqlens;     // [num_seqs + 1]
    std::span<const int32_t> seq_state_in;   // [num_seqs]   recurrent record read (-1 = zero state)
    std::span<const int32_t> tok_state_out;  // [num_tokens] recurrent record written (-1 = none)
    std::span<const int32_t> tok_pos;        // [num_tokens] absolute positions
    std::span<const int32_t> tok_slot;       // [num_tokens] slot (page-table row / QSA record)
    std::span<const int32_t> token_ids;      // [num_tokens] embedding rows -> embed_rows(r) (may be empty)
    // true : stage_batch gathers embed_tokens[token_ids] into embed_rows(r) (one kernel per rank; MTP drafter).
    // false: ids ride the descriptor blob only; enter_residual fuses gather + hc_enter into one kernel.
    bool gather_embed = true;
    // [P25] I32 [kQ4TreeDescInts] tree descriptor (q4_tree_fill_desc) shipped in the SAME H2D; empty => not a tree step
    // (the descriptor's active word is cleared).
    std::span<const int32_t> tree_desc;
};

// Dense-projection dispatch policy (BF16 `linear_bf16` / FITQ `linear_fitq` / lm_head ONLY). `true` keeps the
// per-row-independent SIMT (rows_exact) kernels; `false` lets the projection use hipBLASLt / INT8 WMMA.
//  - prefill (`!recurrent`): never exact.
//  - decode / verify with `num_seqs <= 4` (c = 1..4 and spec windows up to 4 x 4 = 16 rows: kMtpMaxBatch = 4,
//    kDFlashMaxBatch = 2): always exact (G1-Q / KL21 / T=0 spec parity).
//  - `num_tokens < 16`: always exact (B = 5..15 plain decode; hipBLASLt / WMMA need a full 16-row tile).
//  - `num_seqs > 4 && num_tokens >= 16` (c = 16 decode): speculation is off at that width, so there is no
//    spec=off vs spec=on parity to protect and the projections take the WMMA / hipBLASLt path.
// GDN / GQA+QSA / hc_collapse / MoE / shared expert / wire_bf16 keep keying off `Qwen4LayerExec::recurrent`.
constexpr bool qwen4_dense_rows_exact(bool recurrent, uint32_t num_tokens, uint32_t num_seqs) noexcept {
    return recurrent && (num_seqs <= 4u || num_tokens < 16u);
}

// Shape of one staged step for the layer / head building blocks.
struct Qwen4LayerExec {
    uint32_t num_tokens     = 0;
    uint32_t num_seqs       = 0;
    bool     recurrent      = true;   // exact recurrent GDN step (every segment <= 8 rows) vs chunk-64 prefill
    uint32_t max_ctx_tokens = 0;      // upper bound on (pos + 1) over the batch (QSA grid sizing)
    bool     dense_attn     = false;  // all contexts <= 2051 (or no indexer): exact dense attention entry point
    uint32_t hook_layer_base = 0;     // unused by kernels; reserved
    bool     tree           = false;  // [P25] tree verify step (one sequence; the staged blob holds the tree descriptor)
};

class Qwen4Graph {
public:
    ~Qwen4Graph();
    Qwen4Graph(const Qwen4Graph&) = delete;
    Qwen4Graph& operator=(const Qwen4Graph&) = delete;

    // `devices` empty => the graph creates and owns HipDevice(opts.device_ids[r]) for r < tp (pinned cap
    // split evenly). Otherwise `devices.size()` must equal opts.tp (caller keeps ownership).
    static Status create(const Qwen4GraphOptions& opts, std::span<HipDevice* const> devices,
                         std::unique_ptr<Qwen4Graph>* out);

    // ---------------- forward ----------------
    // Prefill (any length; chunked at max_tokens), single / batched decode, and verify windows. Synchronous:
    // returns after every rank finished. Logits stay on device until `fetch_logits()` / the sampling helpers.
    Status forward_tokens(const Qwen4ForwardRequest& req, Qwen4ForwardResult* out);

    // Captures the steady-state HipGraph shapes at readiness (no-op when `use_hip_graphs` is off), so the first
    // real step of every shape is a replay (100% hit rate, no capture latency in a benchmark warmup step):
    //   Decode / BatchedDecode  B = 1..min(16, max_seqs_per_step, max_slots)   (logit mask = all rows)
    //   VerifyChain             B = 1..8 sequences x R = 2..1 + spec_rows rows, B * R <= 16 (when spec_rows > 0)
    //   each with want_hc_states = false, plus true when spec_rows > 0 (MTP taps).
    // Dummy rows only (slot = pos = state records = -1, token 0): no KV / GDN / PLE state is touched, the StatePool
    // is never consulted. TP = 2: capture is the paired interleaved capture of execute_sub_batch; every rank is
    // drained (sync_all) before returning. Shapes that exceed max_tokens are skipped. Not counted in steps_*.
    Status prewarm_graphs();

    // ---------------- [P26] offline Hessian calibration ----------------
    Status enable_hessian_calib();
    Status dump_hessians(const std::string& out_dir);

    // ---------------- logits / sampling (host merge across TP ranks) ----------------
    Status fetch_logits();                                                   // downloads the last result's rows
    Status greedy(std::span<int32_t> out_ids);                               // argmax per row, lowest id on ties
    Status logits_row(uint32_t row, std::span<float> out_full_vocab);        // [vocab_size] F32
    Status topk_row(uint32_t row, uint32_t k, std::span<int32_t> ids, std::span<float> vals); // desc, ties -> low id
    // temperature / top_k / top_p / min_p / logit_bias; temperature == 0 => greedy. `rng_state` is advanced.
    Status sample_row(uint32_t row, const SamplingParams& p, uint64_t* rng_state, int32_t* out_id);

    // ---------------- accessors (qwen4_engine / qwen4_mtp) ----------------
    const Qwen4Config&       config() const noexcept { return cfg_; }
    const Qwen4GraphOptions& options() const noexcept { return opts_; }
    uint32_t                 tp() const noexcept { return opts_.tp; }
    HipDevice&               device(uint32_t r) const noexcept { return *devices_[r]; }
    HipStream&               stream(uint32_t r) const noexcept { return devices_[r]->compute_stream(); }
    Qwen4StatePool&          state_pool() noexcept { return *pool_; }
    const Qwen4StatePool&    state_pool() const noexcept { return *pool_; }
    const Qwen4RankViews&    weights(uint32_t r) const noexcept { return views_[r]; }
    const Qwen4DeviceWeights& raw_weights(uint32_t r) const noexcept { return weights_[r]; }
    uint32_t                 num_ple_tables() const noexcept { return uint32_t(ple_tables_.size()); }
    const PleHostTables*     ple_tables(uint32_t ordinal) const noexcept {
        return ordinal < ple_tables_.size() ? ple_tables_[ordinal].get() : nullptr;
    }
    const k_p2p::P2PAllReduceState* allreduce_state(uint32_t r) const noexcept {
        if (r < ar_large_.size()) return &ar_large_[r];
        return r < ar_.size() ? &ar_[r] : nullptr;
    }
    // True when an MTP head is usable: safetensors with `mtp_num_hidden_layers > 0`; FITQ only when the `.fitq`
    // actually contains the `mtp.*` tensors (the Morrowmake 5.00bpw quantization does not).
    bool     has_mtp() const noexcept { return has_mtp_; }
    uint32_t vocab_shard_size() const noexcept { return vocab_local_; }
    uint32_t vocab_shard_begin(uint32_t r) const noexcept { return r * vocab_local_; }
    uint32_t max_tokens() const noexcept { return opts_.max_tokens; }
    uint32_t logits_rows_capacity() const noexcept { return opts_.logits_rows; }
    bool     poisoned() const noexcept { return poisoned_; }
    Qwen4GraphMetrics metrics() const noexcept;

    // Per-rank fixed workspace views the MTP head writes into / reads from.
    DeviceView residual(uint32_t r) const noexcept { return ws_[r].h; }          // [max_T, hc * H] BF16
    DeviceView embed_rows(uint32_t r) const noexcept { return ws_[r].x_embed; }  // [max_T, H] BF16
    DeviceView hc_states(uint32_t r) const noexcept { return ws_[r].hc_states; } // [max_T, hc * H] BF16
    DeviceView logits_shard(uint32_t r) const noexcept { return ws_[r].logits; } // [logits_rows, V / tp] F32

    // ---------------- DFlash2 drafter helpers (rank 0 compute stream; async, caller syncs / orders streams) ----------------
    // Rank-0 target taps [max_tokens, dflash_num_taps * H] BF16 (invalid view when capture is off). Written by the main
    // trunk on rank 0 only (eager and HipGraph replays alike); valid after sync_all() of the producing step.
    // NOTE: every sub-batch's run_body overwrites rows from 0, so after a forward_tokens() that splits into several
    // sub-batches (max_tokens / max_seqs_per_step) the buffer holds only the LAST sub-batch, rows in its token order.
    // Feed long contexts chunk by chunk (one forward_tokens per <= max_tokens window).
    DeviceView dflash_taps_rank0() const noexcept { return dflash_taps_; }
    // Max concurrently open verify windows (GDN verify-lane pool).
    uint32_t   max_verify_slots() const noexcept { return pool_ ? pool_->max_verify_slots() : 0u; }

    // ---------------- [P25] tree verify ----------------
    // True when a tree of `num_nodes` (2 .. 16) nodes verified at committed length `pos0` runs on the exact tree kernels:
    // every GQA layer has the QSA indexer (the per-node attention lists ride its selection buffers), GDN nv / nk <= 2, the
    // window fits min(16, 1 + spec_rows) rows and the physical slots pos0 .. pos0 + num_nodes - 1 fit max_model_len.
    bool   tree_verify_supported(uint32_t pos0, uint32_t num_nodes) const noexcept;
    // Commits an open TREE verify window of `slot` keeping the accepted root path win[0 .. num_kept) (win[0] = 0, strictly
    // increasing node indices, the greedy walk's output, possibly cut to the deliverable length): adopts node
    // win[num_kept - 1]'s recurrent record (GDN S + conv + PLE conv, zero copy) and PLE context, sets seq_len = pos0 +
    // num_kept, then (eager, one launch per rank) moves the winners' K / V rows to pos0 .. pos0 + num_kept - 1 when the path
    // is not the linear prefix and replays the QSA pending ring / compressed groups of those positions; finally gathers the
    // rank-0 DFlash2 tap rows win[j] -> j (so `dflash_taps_rank0()` rows 0 .. num_kept - 1 are the committed path).
    // Async on the rank streams (stream-ordered before the next forward / ingest).
    Status commit_tree_verify(uint32_t slot, std::span<const uint32_t> win, uint32_t num_kept);
    // out_bf16[0:n] = embed_tokens[token_ids[0:n]] on rank 0 (FITQ `int8row` lookup / BF16 gather). token_ids I32 [n]
    // device view (ids must be < vocab), out BF16 [n, H].
    Status embed_tokens_rank0(const DeviceView& token_ids_i32, const DeviceView& out_bf16, uint32_t n);
    // Opt-in host-RAM `embed_tokens` (`MAGNETO_Q4_EMBED_HOST=1`): when true, `embed_tokens` lives in host RAM (0 VRAM)
    // and `gather_embed_host_rows` fills `dst_bf16[0..token_ids.size() * H)` on the host for async H2D before graph replay.
    bool   embed_host_enabled() const noexcept { return embed_host_; }
    void   gather_embed_host_rows(std::span<const int32_t> token_ids, uint16_t* dst_bf16) const noexcept {
        host_embed_.gather_rows(token_ids, dst_bf16);
    }
    // logits_shard(r)[0:n] = hidden @ lm_head_r^T (F32, vocab-parallel) for every rank. `hidden_bf16_rank0` is BF16 [n, H]
    // on rank 0 (already final-normed by the caller); with tp == 2 it is copied to rank 1 (P2P) first. n <= logits_rows.
    // Overwrites the target logits shards: do not interleave with forward_tokens() / greedy(). `out_logits_shards`
    // (optional) receives logits_shard(r) per rank. With tp == 2 rank 0's compute stream is synchronized once before the
    // P2P copy (rank 1's stream then orders everything after it); the lm_head GEMVs themselves stay async (call
    // sync_all() before reading the shards). Not graph-capturable (eager only).
    Status project_lm_head_f32(const DeviceView& hidden_bf16_rank0, uint32_t n,
                               std::array<DeviceView, kQ4MaxTpRanks>* out_logits_shards, bool exact = true);
    bool fitq_head_screen_top16_ready() const noexcept { return (cfg_.is_fitq || cfg_.is_fitq2) && fitq_hs_on_; }
    bool exl3_head_screen_top16_ready() const noexcept { return cfg_.is_exl3 && exl3_hs_on_; }
    // Fast 4-bit WMMA Top-16 + exact Plain8 top-64 rescore directly into per-rank caller buffers (`[k, 16]`).
    // HipGraph-capturable when `tp == 1`; copies `hidden_bf16_rank0` over P2P when `tp == 2`.
    Status project_lm_head_top16_fitq(const DeviceView& hidden_bf16_rank0, uint32_t k,
                                      std::array<DeviceView, kQ4MaxTpRanks> out_ids,
                                      std::array<DeviceView, kQ4MaxTpRanks> out_vals);
    // Fast 4-bit WMMA Top-16 + exact EXL3 top-64 rescore directly into per-rank caller buffers (`[k, 16]`).
    Status project_lm_head_top16_exl3(const DeviceView& hidden_bf16_rank0, uint32_t k,
                                      std::array<DeviceView, kQ4MaxTpRanks> out_ids,
                                      std::array<DeviceView, kQ4MaxTpRanks> out_vals);
    // [P14-W3] Rank-local twin of `project_lm_head_top16_exl3`: rank `r`'s vocab shard only, `hidden_bf16_r` ([k, H] BF16)
    // already resident on rank `r`, rank-local ids + raw logits into `out_ids` / `out_vals` ([k, 16], >= k * 64 B each),
    // launched on rank r's compute stream only. No host sync, no P2P copy: HipGraph-capturable.
    Status project_lm_head_top16_exl3_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                           const DeviceView& out_ids, const DeviceView& out_vals);
    // [P29-W2] Rank-local exact EXL3 argmax (`1 <= k <= 16`): writes `[k]` local I32 ids and `[k]` raw F32 logits.
    Status project_lm_head_argmax_exl3_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                            const DeviceView& out_ids, const DeviceView& out_vals);

    // [P17-W1] Rank-local twin of `project_lm_head_top16_fitq`: rank `r`'s vocab shard only, `hidden_bf16_r` ([k, H] BF16)
    // already resident on rank `r`, rank-local ids + raw logits into `out_ids` / `out_vals` ([k, 16], >= k * 64 B each),
    // launched on rank r's compute stream only. No host sync, no P2P copy: HipGraph-capturable.
    Status project_lm_head_top16_fitq_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                           const DeviceView& out_ids, const DeviceView& out_vals);
    // [P30] Rank-local exact FITQ Plain8 argmax (`1 <= k <= 16`): writes `[k]` local I32 ids and `[k]` raw F32 logits.
    Status project_lm_head_argmax_fitq_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                            const DeviceView& out_ids, const DeviceView& out_vals);

    // Short-vocab (`[0, v_limit)`, e.g. `v_limit = 98304 <= vocab_local_`) rank-0-only DFlash2 head projections.
    // On TP=2, rank 0 owns `[0, V/2)` (`124160 >= 98304`), so rank 1 does zero lm_head work and zero P2P exchange.
    bool   short_vocab_head_supported(uint32_t v_limit) const noexcept;
    Status project_lm_head_f32_rank0_short(const DeviceView& hidden_bf16_rank0, uint32_t n, uint32_t v_limit,
                                           DeviceView* out_logits_r0, bool exact = false);
    Status project_lm_head_top16_fitq_rank0_short(const DeviceView& hidden_bf16_rank0, uint32_t k, uint32_t v_limit,
                                                  const DeviceView& out_ids, const DeviceView& out_vals);
    Status project_lm_head_argmax_fitq_rank0_short(const DeviceView& hidden_bf16_rank0, uint32_t k, uint32_t v_limit,
                                                   const DeviceView& out_ids, const DeviceView& out_vals);

    // ---------------- building blocks (qwen4_mtp, Slice D2b) ----------------
    // All run on EVERY rank, interleaved, async on the rank compute streams; call sync_all() to wait.
    // Uploads the batch descriptor + token ids in ONE H2D per rank; with `d.gather_embed` also gathers the embedding
    // rows of `d.token_ids` into embed_rows(r) (one kernel per rank, no per-token copies).
    Status stage_batch(const Qwen4BatchDesc& d);
    // residual(r)[0:T] = hc_enter(embed_rows(r)[0:T]); when the last stage_batch had `gather_embed == false`, the
    // fused gather+enter kernel also fills embed_rows(r) from the staged token ids.
    Status enter_residual(uint32_t num_tokens);
    // Full decoder layer (PLE if any, mixer + AllReduce + hc_write, MoE + AllReduce + hc_write) on residual(r).
    Status run_decoder_layer(bool mtp, uint32_t index, const Qwen4LayerExec& ex);
    // logits_shard(r)[row_offset + i] = lm_head(hc_mixer(residual(r)[rows[i]])) for i < rows.size()
    // (rows.size() <= logits_rows - row_offset). `mtp` selects the MTP hyper_connection_mixer.
    // `rows_exact` forces the exact SIMT dense GEMV for the lm_head (also forced for mtp / a single row): pass
    // `qwen4_dense_rows_exact(...)`. `hc_rows_exact` selects the exact (non Class-F) final hc_collapse: pass
    // `ex.recurrent` (default true = exact; the MTP callers rely on it).
    // `greedy_hs` (only valid when `greedy_hs_eligible(rows.size(), exact)`): instead of logits, the exact HeadScreen
    // writes per-rank argmax (rank-local id, value) into am_ids/am_vals rows [row_offset + i]; greedy() merges them.
    Status run_logits_head(bool mtp, std::span<const uint32_t> rows, uint32_t row_offset, bool rows_exact,
                           bool greedy_hs = false, bool hc_rows_exact = true);
    // Runtime A/B switch: when false, greedy forwards use the logits head even if the HeadScreen is built.
    void set_head_screen_enabled(bool on) noexcept { runtime_hs_.store(on, std::memory_order_relaxed); }
    bool head_screen_enabled() const noexcept { return runtime_hs_.load(std::memory_order_relaxed); }
    // True when the HeadScreen is built and `n` rows on the exact (SIMT-identical) head path can use it.
    bool greedy_hs_eligible(uint32_t n, bool head_exact) const noexcept {
        static const bool fitq2_hs_max64 = []() {
            const char* v = std::getenv("MAGNETO_FITQ2_HS_MAX64");
            return !(v != nullptr && v[0] == '0' && v[1] == '\0');
        }();
        const uint32_t cap = (fitq_hs_on_ && cfg_.is_fitq2 && fitq2_hs_max64) ? 64u : 16u;
        return (hs_on_ || fitq_hs_on_ || exl3_hs_on_) && head_exact && n >= 1u && n <= cap;
    }
    // y[m, n] = x[m, k] @ w[n, k]^T on rank r's compute stream. `rows_exact` (and k % 8 == 0) dispatches an
    // exact, per-row-independent-of-m kernel (decode / verify / MTP parity): the BF16 WMMA twin when k % 64 == 0
    // and `allow_wmma`, else the IEEE-strict SIMT `launch_dense_gemv_bf16`; otherwise hipBLASLt.
    // `allow_wmma = false` pins the SIMT reduction order (lm_head: must match the HeadScreen exact rescore).
    Status linear_bf16(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& y, uint32_t m,
                       uint32_t n, uint32_t k, bool f32_out, bool rows_exact, bool allow_wmma = true);
    // [P13-W3] MoE router logits helper: uses IEEE-strict split-K BF16-WMMA (`launch_q4_router_bf16_wmma`) for
    // production 35B router geometry (m in [1, 16], k == 2048, n % 16 == 0) when enabled; else [P14-W2] the split-K SIMT
    // `launch_q4_router_bf16_fast` (`MAGNETO_Q4_ROUTER_FAST`, opt-in "1"; m in [1, 16], n % 4 == 0, k == 2048, 16 B aligned
    // x / w / y); else [P15-W2] `launch_q4_router_bf16_exact_fast` (`MAGNETO_Q4_ROUTER_EXACT_FAST`, default on; rows_exact
    // only, <= 16 rows per launch: 0-bit-diff vs the dense-GEMV fallback it replaces); else `linear_bf16`.
    Status router_bf16(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32, uint32_t m,
                       uint32_t n, uint32_t k, bool rows_exact);
    // [P16-W2] Single-launch exact router + top-k/softmax for E==256, k==2048, topk<=8, rows_exact, m<=16; falls back to
    // router_bf16 + router_topk_softmax otherwise. When `moe_dedup_tile` is nonzero (P22 W4A8 dedup route) and `out_dedup_done`
    // is non-null, launches `launch_q4_router_topk_dedup_p22` and reports whether the MoE dedup table was written.
    Status router_and_topk(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                           const DeviceView& ids, const DeviceView& wt, uint32_t T, uint32_t E, uint32_t K,
                           bool rows_exact, bool norm_topk_prob, uint32_t moe_dedup_tile = 0u,
                           bool* out_dedup_done = nullptr);
    // mHC collapse on rank r (`inj != nullptr`: read incl. inj; else the exit mixer) over `ws_[r].hc_ws`. Class X (strict
    // SIMT, per-row independent of T) when `rows_exact`, T < 16 or the geometry is unsupported; else Class F
    // (hipBLASLt hi/lo split GEMMs, prefill only).
    Status hc_collapse(uint32_t r, const HcWeights& hw, const DeviceView& h, const DeviceView& x_out,
                       const DeviceView* inj, uint32_t T, float eps, bool rows_exact);
    // One TP AllReduce on rank r (caller interleaves ranks): out_bf16 = bf16(in0_f32 + in1_f32).
    Status allreduce_f32_to_bf16(uint32_t r, const DeviceView& in_f32, const DeviceView& out_bf16, uint32_t num_tokens);
    Status sync_all();

    // Device argmax over rows [0, n) of logits_shard(r) (rank-local F32 shards) — independent of the last
    // forward_tokens result. Runs `launch_q4_argmax_f32` per rank, downloads n * 8 B per rank (id + value) and merges
    // the ranks exactly like greedy() (non-finite -> very negative, ascending rank, strict '>' => lowest id on ties).
    // Synchronizes every rank stream (the downloads). It overwrites the argmax workspace (am_ids / am_vals), so it must
    // not run between forward_tokens() and greedy() / sample_row() of that forward.
    Status argmax_logits_rows(uint32_t n, std::span<int32_t> out_ids);

    // Batched single-layer MTP draft step as ONE paired HipGraph (TP=2: g0 / g1) keyed GraphMode::MtpDraft x B
    // (num_rows = num_seqs = B, one row per sequence). `body` enqueues the whole step on every rank (norms / fc /
    // hc_write / run_decoder_layer(mtp) / chain copy / head) and MUST be identical across calls with the same `B`:
    // it may not stage, synchronize or read per-step host scalars (those ride the staged blob / fixed device buffers).
    // Same capture protocol as execute_sub_batch: graph_warmup_steps eager runs first (hipBLASLt shapes), paired
    // interleaved capture, replay of g0 / g1 back-to-back before any sync, failed capture => shape stays eager.
    // `used_graph` reports a replay. Steps are counted in mtp_steps_* (not steps_eager / steps_graph).
    Status run_mtp_draft_graphed(uint32_t B, const std::function<Status()>& body, bool* used_graph);

    // RAII: allows stage_batch() dummy rows (slot = pos = -1, state records -1) for prewarm-style shapes: every state
    // kernel skips them, so no KV / recurrent / QSA state is touched. Also keeps prewarm steps out of the served counters.
    class DummyRowsScope {
    public:
        explicit DummyRowsScope(Qwen4Graph& g) noexcept : g_(g) { g_.prewarm_rows_ = true; }
        ~DummyRowsScope() { g_.prewarm_rows_ = false; }
        DummyRowsScope(const DummyRowsScope&) = delete;
        DummyRowsScope& operator=(const DummyRowsScope&) = delete;
    private:
        Qwen4Graph& g_;
    };

    template <class F>
    Status for_each_rank(F&& f) {
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            if (Status s = devices_[r]->set_current(); !s.ok()) return s;
            if (Status s = f(r); !s.ok()) return s;
        }
        return Status::Ok();
    }

private:
    struct RankWs {
        std::unique_ptr<DeviceArena> arena;
        DeviceView base;
        // descriptor blob + batch views
        DeviceView blob;
        Q4Batch    batch;
        DeviceView tree_desc;                              // [P25] I32 [kQ4TreeDescInts] view into `blob` (tree descriptor)
        DeviceView tree_ik;                                // [P25] BF16 [num_kv_layers][16][128] per-node indexer keys (QSA)
        // persistent
        DeviceView x_embed, h, x, inj, hc_ws, dense_sk_ws, router_w15_ws, hc_router_p28_ws, hc_quant_p30w2_ws, gdn_p28_ticket, y_part, y,
                   hc_states, h_gather, x_final, logits;
        // [SubFrame] Optional SP2 planar prefill buffers (carved ONLY when MAGNETO_Q4_PF_SP2=1 && tp == 2).
        DeviceView sp2_h_planar, sp2_rinv, sp2_inj, sp2_y_local, sp2_q_local;
    DeviceView tok_ids;                                    // I32 [max_T] view into `blob` (token ids section)
    // exact NVFP4 lm_head HeadScreen (built at startup when eligible) + on-device argmax outputs
    DeviceView hs_nv, hs_scales, hs_gs, hs_beta, hs_abits, hs_ws;
    // exact FITQ Plain8 lm_head HeadScreen (group-32 4-bit + optional 2-bit screening tables + workspace)
    DeviceView fhs_q4, fhs_gscale, fhs_beta, fhs_q2, fhs_beta2, fhs_ws;
    // exact EXL3 lm_head HeadScreen (group-32 4-bit + optional 2-bit screening tables + workspace)
    DeviceView ehs_q4, ehs_gscale, ehs_beta, ehs_srow, ehs_wl2, ehs_q2, ehs_beta2, ehs_ws;
    DeviceView am_ids, am_vals;                            // I32 / F32 [logits_rows]
        // FITQ dense scratch (carved when cfg.is_fitq or cfg.is_fitq2; rows = max(max_tokens, logits_rows)):
        //   fitq_a_i8 I8 [rows, fitq_max_k_] | fitq_amax F32 [rows] | fitq_suma I32 [rows] | fitq_splitk I32 (fixed)
        //   FITQ 2.0 block-128 A8: fitq2_scale_blk F32 [rows, fitq2_max_blks_] | fitq2_wsuma F32 [rows]
        DeviceView fitq_a_i8, fitq_amax, fitq_suma, fitq_splitk;
        DeviceView fitq2_scale_blk, fitq2_wsuma;
        // [P31W3] Optional hipBLASLt I8xI8->I32 prefill workspace + signed weight cache (startup-only, zero runtime alloc).
        DeviceBuffer                                  fitq_p31_ws;
        std::unordered_map<const void*, DeviceBuffer> fitq_p31_w_s8;
        // Optional FITQ 2.0 startup-only un-rotated BF16 / FP8 weight cache for hipBLASLt prefill (`MAGNETO_FITQ2_PF_BLASLT_*`).
        struct Fitq2PfFp8Weight {
            DeviceBuffer w_fp8;   // [N, K] FP8 E4M3FN
            DeviceBuffer w_scale; // [N] F32 per-row scale (`amax / 448.0f`)
        };
        std::unordered_map<const void*, DeviceBuffer>     fitq2_pf_w_bf16;
        std::unordered_map<const void*, Fitq2PfFp8Weight> fitq2_pf_w_fp8;
        DeviceBuffer                                      fitq2_pf_one_f32; // [1] F32 == 1.0f for FP8->F32 scalar scale
        // FITQ routed-MoE scratch (MoE union; carved when cfg.is_fitq or cfg.is_fitq2; P = max_tokens * topk pairs):
        //   mid_bf16 BF16 [P, I] | mid_i8 I8 [P, I] | mid_amax F32 [P] | mid_suma I32 [P]
        //   a_sorted I8 [P, H] | amax_sorted F32 [P] | suma_sorted I32 [P] | wts_sorted F32 [P]
        //   pair_pos I32 [P] | src_pair I32 [P] | exp_cnt I32 [E] | exp_off I32 [E+1]
        //   ypair BF16 [P, H] | moe_splitk I32 (fixed, SIMT split-K w2 + combine / tile_ws)
        //   FITQ 2.0 block-128 A8: mid_scale_blk / mid_wsuma / scale_blk_sorted / wsuma_sorted (all F32)
        DeviceView fitq_moe_mid_bf16, fitq_moe_mid_i8, fitq_moe_mid_amax, fitq_moe_mid_suma;
        DeviceView fitq2_moe_mid_scale_blk, fitq2_moe_mid_wsuma;
        DeviceView fitq_moe_a_sorted, fitq_moe_amax_sorted, fitq_moe_suma_sorted, fitq_moe_wts_sorted;
        DeviceView fitq2_moe_scale_blk_sorted, fitq2_moe_wsuma_sorted;
        DeviceView fitq_moe_pair_pos, fitq_moe_src_pair, fitq_moe_exp_cnt, fitq_moe_exp_off;
        DeviceView fitq_moe_ypair, fitq_moe_splitk;
        // EXL3 dense scratch (carved only when cfg.is_exl3; PERSISTENT, never inside a phase union because
        // `linear_exl3` runs while the GDN / GQA / MoE union buffers are live):
        //   exl3_x_f16  F16 [rows, max(max_k, max_n)]  activations (had128 / BF16 -> F16 for the GEMM path, rotated x
        //                                              for gemv_mr / gemm_bm16; never overlap, so `exl3_x_rot` aliases it)
        //   exl3_w_f16  F16 [<= 16384 N-slice, K]      reconstructed weights (sized >= gemv_mr split-K F32 scratch,
        //                                              which aliases it on the SIMT path)
        //   exl3_c_f16  F16 [rows, max_n]              full-width F16 GEMM output before the F16 -> BF16 epilogue
        DeviceView exl3_x_f16, exl3_x_rot, exl3_w_f16, exl3_c_f16, exl3_one_f32,
            exl3_w_scale;  // FP8 prefill: [2 * kExl3MaxChunkN] f32 = per-column w_scale + amax staging
        // EXL3 routed-MoE scratch: mid_rot F16 [MT * topk, I] and full-MT `exl3_moe_ws` live in the MoE union;
        // `exl3_w4a8_moe_ws` (sized for M <= 64, ~4 MiB) is PERSISTENT (above the union) so the [P14b] W4A8 MoE
        // header (`done[256]` | `counts` | `acc_i64[64][H]`) survives PLE / GDN / attention phases cleanly without
        // stealing union KV VRAM on large MT=2048 checkpoints (1x v3 + DFlash2).
        DeviceView exl3_moe_mid_rot, exl3_moe_ws, exl3_w4a8_moe_ws;
        // [P14b] PERSISTENT W4A8 dense workspace (`exl3_w4a8_dense_ws_bytes(64, max K, max N)`; carved only when
        // cfg.is_exl3 && W4A8 is on): used by every W4A8 dense / multi / shared_gate_up launch with M <= 64 so the
        // `done[256]` Split-K counters never alias `exl3_w_f16` (which the SIMT / reconstruct paths overwrite).
        // [P15-W1] Sized max(dense bound, `exl3_w4a8_shared_mlp_ws_bytes(16, H, Is, H)`): also the ONLY workspace the fused
        // shared-expert MLP (`launch_exl3_w4a8_shared_mlp`, ticket counters in `done[253..255]`) may run on.
        DeviceView exl3_w4a8_ws;
        DeviceView ple_all;                       // [num_ple_layers] tables packed at q4_align256(T * ple_bpt_) stride
        // union scratch: PLE
        DeviceView p_e, p_k, p_v, p_gv, p_ws;
        // union scratch: GDN
        DeviceView g_qkv, g_z, g_a, g_b, g_q, g_k, g_v, g_beta, g_g, g_ws, g_chunk_ws, g_o, g_on;
        // union scratch: GQA + QSA
        DeviceView a_qg, a_k, a_v, a_iqk, a_q, a_gate, a_out, a_iq, a_ik, a_scores, a_sel_idx, a_sel_cnt,
            a_attn_ws;  // split-K partials
        // union scratch: MoE
        DeviceView m_logits, m_ids, m_w, m_routed, m_routed_ws, m_shared_ws;
        // pinned staging
        PinnedBuffer                pin_blob;
        PinnedBuffer                pin_embed;  // [max_tokens, H] BF16 H2D staging (allocated only when embed_host_)
        std::array<PinnedBuffer, 2> pin_ple_all;
        PinnedBuffer                pin_am;  // [ids | vals] D2H staging of the greedy argmax rows (2 * align256(logits_rows * 4) B)
    };
    struct PairedGraph {
        std::array<std::unique_ptr<HipGraphExec>, kQ4MaxTpRanks> g{};
    };
    struct Segment {
        uint32_t seq    = 0;
        uint32_t offset = 0;
        uint32_t count  = 0;
    };
    struct BodyParams {
        Qwen4LayerExec ex;               // ex.tree: [P25] tree verify step (graph key flags bit 3)
        bool           want_hc_states = false;
        bool           greedy_hs      = false;  // logits head runs the exact HeadScreen (argmax ids/vals, no logits)
        // Rows a host-logits head reads from `h` after run_body returns (its body gets no `logit_rows`).
        std::span<const uint32_t> host_head_rows{};
        bool           allow_hook     = false;
        const Qwen4LayerHookFn* hook  = nullptr;
    };

    Qwen4Graph() = default;

    Status init_devices(std::span<HipDevice* const> devices);
    Status init_weights();
    Status init_weights_fitq();
    Status init_weights_fitq2();
    void   init_fitq_p31_blaslt();
    void   init_fitq2_pf_blaslt();
    Status init_weights_exl3();
    Status resolve_views(uint32_t r);
    // BF16 view of an EXL3 `exacts` tensor (always BF16 on device; used in place).
    Status exl3_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out);
    // EXL3 matrix `[rows, cols]` (LOCAL shape): trellis -> quantized view; an unquantized BF16 tensor -> `exact` view.
    Status exl3_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4Exl3Linear* out);
    // BF16 dequantization of a trellis matrix into `converted_[r]` (init only; used for MTP fc weights).
    Status exl3_dequant_bf16(uint32_t r, const Qwen4Exl3Linear& w, DeviceView* out);
    // Scans every resolved EXL3 matrix: max K, max N (lm_head excluded), largest K * min(N, 16384) slice.
    void   scan_exl3_dims();
    Status resolve_layer(uint32_t r, const std::string& prefix, uint32_t layer, bool full, bool mtp,
                         Qwen4LayerViews* out);
    Status bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out);
    Status init_p2p();
    Status init_pf_aux_queues();
    bool   pf_aux_queue_active(uint32_t r, uint32_t M) const noexcept;
    Status sp2_activate_chunk(uint32_t T, uint32_t last_ple_layer);
    Status sp2_rs_and_collapse(uint32_t T, const HcWeights& hw_r0, const HcWeights& hw_r1, bool has_pending_rs,
                               bool rs_from_moe, bool round_bf16, bool want_inj_out, bool do_ag);
    Status sp2_materialize_for_head(uint32_t T, std::span<const uint32_t> head_rows, bool want_hc_states);
    Status carve_workspace(uint32_t r, DeviceView base, uint64_t* out_bytes);
    Status init_workspaces();
    Status init_state_pool();

    Status validate_request(const Qwen4ForwardRequest& req);
    // `ple_defer_ok` (eager, non-graphed sub-batch): may defer the PLE gather + H2D to ple_pipe_flush() (P16-W11 pipe).
    Status stage_sub_batch(const Qwen4ForwardRequest& req, std::span<const Segment> segs, uint32_t T,
                           bool ple_defer_ok = false);
    // [P16-W11] MAGNETO_Q4_PLE_PIPE: gathers the deferred PLE rows (pool row blocks) and uploads them on each rank's
    // transfer stream; stream(r) waits on a per-rank event. Called right before the first phase_ple (never captured).
    Status ple_pipe_flush();
    Status run_body(const BodyParams& bp, std::span<const uint32_t> logit_rows, uint32_t logit_offset);
    Status run_host_logits(const Qwen4ForwardRequest& req, uint32_t T, bool hc_rows_exact, bool dense_exact);
    Status execute_sub_batch(const Qwen4ForwardRequest& req, const BodyParams& bp, bool graph_ok, GraphMode mode,
                             std::span<const uint32_t> logit_rows, uint32_t logit_offset, bool* used_graph);

    Status phase_ple(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    Status phase_mixer_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    Status phase_mixer_reduce(uint32_t r, const Qwen4LayerExec& ex);
    Status phase_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    Status phase_moe_reduce(uint32_t r, const Qwen4LayerExec& ex);
    // DFlash2 tap capture (rank 0, main trunk only): `x` = BF16 [T, H] collapsed activations -> tap `k`.
    Status dflash_capture_x(const DeviceView& x, uint32_t T, uint32_t k);
    // After layer `l` of the main trunk (run_body): Mean / Stream0 / FinalHc taps, and the AttnNext tail
    // (tap layer == last layer -> final_hc).
    Status dflash_tap_after_layer(uint32_t l, const BodyParams& bp);
    // FITQ MoE compute phase (hc_collapse -> router -> routed + shared experts into `rt`/`y`); paired with phase_moe_reduce.
    Status fitq_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    // y[m, rows] = x[m, cols] @ w^T for a FITQ plain8 / packed / exact matrix on rank r's stream.
    Status linear_fitq(uint32_t r, const DeviceView& x, const Qwen4FitqLinear& w, const DeviceView& y, uint32_t m,
                       bool out_is_f32, bool rows_exact, bool reuse_quant = false,
                       const DeviceView* y2 = nullptr, uint32_t split_n = 0u);
    // FITQ 2.0 MoE compute phase (block-128 A8, FP32 `s_row`, 15-code heterogeneous `input_major` experts).
    Status fitq2_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    // y[m, rows] = x[m, cols] @ w^T for a FITQ 2.0 packed / plain8 / exact matrix on rank r's stream.
    Status linear_fitq2(uint32_t r, const DeviceView& x, const Qwen4Fitq2Linear& w, const DeviceView& y, uint32_t m,
                        bool out_is_f32, bool rows_exact, bool reuse_quant = false,
                        const DeviceView* y2 = nullptr, uint32_t split_n = 0u);
    // EXL3 MoE compute phase (hc_collapse -> router -> routed trellis experts + quantized shared expert into `rt`/`y`).
    Status exl3_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    // y[m, N] = x[m, K] @ w^T for an EXL3 trellis / exact matrix. `rows_exact` (or m < exl3_wmma_min_m()):
    // per-row-independent SIMT gemv_mr; m <= 64: fused FP16-WMMA gemm_bm16; m > 64: N-chunked (<= 16384)
    // reconstruct + FP16 hipBLASLt GEMM (RECON_MODE = 1 fast plain decode + act/out H128, or 0 folded reconstruct).
    Status linear_exl3(uint32_t r, const DeviceView& x, const Qwen4Exl3Linear& w, const DeviceView& y, uint32_t m,
                       bool out_is_f32, bool rows_exact, bool allow_w4a8 = true);
    const k_p2p::P2PAllReduceState& p2p_state(uint32_t r, uint64_t num_elems) const noexcept;
    // FITQ int8row lookup of `T` staged token ids (ws_[r].tok_ids) into ws_[r].x_embed [T, H] BF16.
    Status fitq_embed_lookup(uint32_t r, uint32_t T);
    Status fitq_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out);
    Status fitq_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4FitqLinear* out);
    Status fitq2_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out);
    Status fitq2_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4Fitq2Linear* out);
    Status head_rank(uint32_t r, bool mtp, std::span<const uint32_t> rows, uint32_t row_offset, bool rows_exact,
                     bool greedy_hs, bool hc_rows_exact);
    Status build_head_screen(uint32_t r);
    Status build_hc_i8(uint32_t r);
    Status build_fitq_gdn_qkvz(uint32_t r);
    void   start_ple_pool();
    void   stop_ple_pool() noexcept;
    Status record_hessian_calib(uint32_t layer, const Qwen4LayerExec& ex);
    // Runs `fn(ctx, i)` for i in [0, num_tasks) across the PLE pool + the calling thread (inline when the pool is
    // empty or num_tasks <= 1). Raw fn-pointer + context (never std::function): zero heap allocations per dispatch.
    using PleTaskFn = void (*)(void* ctx, uint32_t task);
    void   ple_parallel_tasks(uint32_t num_tasks, PleTaskFn fn, void* ctx);
    template <class F>
    void   ple_parallel_tasks(uint32_t num_tasks, F& f) {
        ple_parallel_tasks(num_tasks, [](void* c, uint32_t i) { (*static_cast<F*>(c))(i); }, static_cast<void*>(&f));
    }
    Status mark_poisoned(Status s);

    // ---- members (declaration order == reverse destruction order: devices outlive everything) ----
    std::vector<std::unique_ptr<HipDevice>> owned_devices_;
    std::vector<HipDevice*>                 devices_;
    Qwen4GraphOptions                       opts_;
    Qwen4Config                             cfg_;
    std::vector<Qwen4DeviceWeights>         weights_;     // safetensors checkpoints
    std::vector<Qwen4FitqDeviceWeights>     fitq_;        // FITQ checkpoints (owns the slabs every FITQ view points into)
    std::vector<Qwen4Fitq2DeviceWeights>    fitq2_;       // FITQ 2.0 checkpoints (owns the slabs every FITQ2 view points into)
    std::vector<Qwen4Exl3DeviceWeights>     exl3_;        // EXL3 checkpoints (owns the slabs every EXL3 view points into)
    std::vector<std::vector<DeviceBuffer>>  converted_;  // per rank: F32 -> BF16 converted small tensors
    std::vector<DeviceBuffer>               hc_i8_slabs_; // per rank: INT8 shadow weights + scales for mHC Class X
    std::vector<DeviceBuffer>               fitq_fused_slabs_; // per rank: concatenated GDN qkv+z Plain8 weights
    std::vector<Qwen4RankViews>             views_;
    // One per PLE layer; FITQ tables come from the process-wide cache so DP=2 replicas share ONE host allocation.
    std::vector<std::shared_ptr<const PleHostTables>> ple_tables_;
    std::vector<k_p2p::P2PAllReduceState>   ar_;
    std::vector<k_p2p::P2PAllReduceState>   ar_tiny_;
    std::vector<k_p2p::P2PAllReduceState>   ar_large_;
    struct HsP2PSeedBufs {
        DeviceBuffer seed_buf;  // [2 * kExl3HsMaxRows] u32 (fine-grained VRAM)
        DeviceBuffer flag;      // [2] u64 (fine-grained VRAM)
        DeviceBuffer seq;       // [1] u64 (device VRAM, monotonic per-call epoch)
        bool         ready = false;
    };
    std::array<HsP2PSeedBufs, kQ4MaxTpRanks> hs_seed_tgt_bufs_{};
    std::array<HsP2PSeedBufs, kQ4MaxTpRanks> hs_seed_df_bufs_{};
    Status init_hs_p2p_seed_pair(std::array<HsP2PSeedBufs, kQ4MaxTpRanks>& bufs);
    const kernels::Exl3HsP2PSeed* hs_p2p_seed(const std::array<HsP2PSeedBufs, kQ4MaxTpRanks>& bufs, uint32_t r,
                                               kernels::Exl3HsP2PSeed* out) const noexcept;
    const kernels::FitqHsP2PSeed* hs_p2p_seed_fitq(const std::array<HsP2PSeedBufs, kQ4MaxTpRanks>& bufs, uint32_t r,
                                                    kernels::FitqHsP2PSeed* out) const noexcept;
    std::vector<RankWs>                     ws_;
    // DFlash2 taps (rank 0): [max_tokens, num_taps * H] BF16 + [max_tokens, H] BF16 scratch (FinalHc / last-layer tail)
    std::unique_ptr<DeviceArena>            dflash_arena_;
    DeviceView                              dflash_taps_, dflash_tmp_;
    // [P25] per-rank persistent tree scratch (`RankWs::tree_ik`), allocated once at startup when the QSA indexer exists.
    std::array<std::unique_ptr<DeviceArena>, kQ4MaxTpRanks> tree_arena_{};
    struct Qwen4HessianCalib;
    std::unique_ptr<Qwen4HessianCalib>      hessian_calib_;
    std::unique_ptr<Qwen4StatePool>         pool_;
    std::unordered_map<HipGraphKey, PairedGraph, HipGraphKeyHash> graphs_;
    std::unordered_map<HipGraphKey, uint32_t, HipGraphKeyHash>    graph_seen_;

    // geometry
    uint32_t H_ = 0, C_ = 0, hc_ = 0, lowrank_ = 0;
    uint32_t vocab_ = 0, vocab_local_ = 0;
    uint32_t ple_bpt_ = 0;                 // PLE bytes per token (F8 row)
    GdnDims  gdn_dims_;
    GqaDims  gqa_dims_;
    QsaDims  qsa_dims_;
    bool     has_qsa_ = false;
    bool     has_mtp_ = false;
    std::string fitq_file_;                // resolved `.fitq` path (FITQ only)
    std::string fitq2_dir_;                // resolved FITQ 2.0 checkpoint dir (FITQ 2.0 only)
    uint32_t fitq_max_k_ = 0;              // FITQ / FITQ 2.0: max K (cols) over every quantized matrix (>= H)
    uint32_t fitq2_max_blks_ = 1;          // FITQ 2.0: max `K / b_a8` blocks per token row over all quantized matrices
    // EXL3 scratch geometry (filled by scan_exl3_dims() after resolve_views, identical across ranks):
    uint32_t exl3_max_k_ = 0;              // max K over every EXL3 matrix (incl. lm_head)
    uint32_t exl3_max_n_ = 0;              // max N over every non-lm_head matrix
    uint64_t exl3_max_wf16_ = 0;           // max over matrices of K * min(N, 16384) elements
    uint64_t exl3_scratch_bytes_ = 0;      // persistent dense + MoE-union scratch (reported in metrics)
    bool     ple_int8_ = false;            // PLE tables ship BF16 rows (host-dequantized int8row) instead of raw FP8
    uint32_t moe_topk_ = 0, moe_inter_local_ = 0, shared_inter_local_ = 0;
    uint32_t blob_cu_ = 0, blob_in_ = 0, blob_out_ = 0, blob_pos_ = 0, blob_slot_ = 0, blob_tok_ = 0, blob_ints_ = 0;
    uint32_t blob_tree_ = 0;               // [P25] tree descriptor section (between tok_slot and the token ids)
    bool     all_gqa_qsa_ = false;         // [P25] every main-trunk GQA layer carries the QSA indexer
    // [P25] the forward in flight is a tree verify (set by forward_tokens, read by stage_sub_batch / the commit loop)
    bool     tree_active_ = false;
    Qwen4TreeSpec tree_spec_{};
    std::array<PleContext, kQ4TreeMaxNodes>     tree_ctx_after_{};   // PLE context AFTER node i (its root path)
    std::array<int32_t, kQ4TreeDescInts>       tree_desc_h_{};      // host copy of the staged descriptor
    bool     hs_on_        = false;  // per-rank NVFP4 lm_head HeadScreen buffers built (greedy fast path)
    bool     fitq_hs_on_   = false;  // per-rank FITQ Plain8 lm_head HeadScreen buffers built (greedy fast path)
    bool     exl3_hs_on_   = false;  // per-rank EXL3 lm_head HeadScreen buffers built (greedy fast path)
    std::atomic<bool> runtime_hs_{true};  // runtime A/B switch (magneto-bench --abba): false => no greedy HeadScreen
    bool     last_hs_      = false;  // the last forward wrote am_ids/am_vals (HeadScreen) instead of logits
    bool     am_staged_    = false;  // the last forward already D2H'd am_ids/am_vals into every rank's pin_am (pre-sync_all)
    bool     embed_fused_  = false;  // last stage_batch shipped ids only: enter_residual gathers + enters
    bool     embed_host_   = false;  // MAGNETO_Q4_EMBED_HOST=1: embed_tokens lives in host_embed_ (0 VRAM)
    Qwen4HostEmbedTable host_embed_;
    uint64_t workspace_bytes_ = 0;
    std::array<uint64_t, kQ4MaxTpRanks> weight_bytes_{};
    bool     poisoned_ = false;
    bool     prewarm_rows_ = false;  // stage_batch accepts slot = pos = -1 dummy rows (prewarm_graphs only)

    // host scratch (capacity reserved in create(); never grows on the hot path)
    std::vector<Segment>       segs_;
    std::vector<uint32_t>      tok_seq_, tok_off_;
    std::vector<uint32_t>      sub_logit_rows_;   // token rows (within the sub-batch) that produce logits
    std::vector<Qwen4LogitRow> result_rows_;
    std::vector<Qwen4LogitRow> sub_row_ids_;
    using PleTokCtx = PleRowRef;
    std::vector<PleTokCtx>     ple_tok_ctx_;
    uint32_t                   ple_pin_idx_ = 0u;
    std::vector<uint32_t>      ple_dup_of_;  // per token row: first earlier row with identical (tok, ctx), else self
    bool                       staging_inflight_ = true;  // pinned staging H2D possibly pending; cleared by sync_all()
    std::vector<std::thread>   ple_workers_;
    std::mutex                 ple_mu_;
    std::condition_variable    ple_cv_work_;
    std::condition_variable    ple_cv_done_;
    uint64_t                   ple_gen_         = 0u;
    bool                       ple_stop_        = false;
    std::atomic<uint32_t>      ple_next_idx_{0u};
    uint32_t                   ple_total_tasks_ = 0u;
    uint32_t                   ple_active_      = 0u;
    // [P16-W11] layer-overlapped PLE H2D (eager prefill only; never inside a HipGraph)
    std::array<HipStream*, kQ4MaxTpRanks>                ple_streams_{};  // == devices_[r]->transfer_stream()
    std::array<std::unique_ptr<HipEvent>, kQ4MaxTpRanks> ple_events_{};
    // [SubFrame] Optional eager prefill aux queue (MAGNETO_Q4_PF_AUX_QUEUE=1, gated M >= 8192, never captured).
    struct PrefillAuxQueue {
        std::unique_ptr<HipStream> stream;
        std::unique_ptr<HipEvent>  ev_ready;
        std::unique_ptr<HipEvent>  ev_done;
        bool valid() const noexcept { return stream != nullptr && ev_ready != nullptr && ev_done != nullptr; }
    };
    std::array<PrefillAuxQueue, kQ4MaxTpRanks>           pf_aux_q_{};
    bool                       ple_pipe_pending_  = false;  // stage_sub_batch deferred the PLE gather + H2D
    bool                       ple_pipe_inflight_ = false;  // a pipe H2D may still read pin_ple_all (until sync_all)
    uint32_t                   ple_pipe_T_        = 0u;
    PleTaskFn                  ple_fn_          = nullptr;
    void*                      ple_fn_ctx_      = nullptr;
    std::vector<PleContext>    seq_ctx_;
    std::vector<std::array<int32_t, kQ4MaxVerifyRows>> seq_vrec_;
    std::vector<int32_t>       embed_ids_;
    std::array<std::vector<float>, kQ4MaxTpRanks> host_logits_{};
    std::array<std::vector<int32_t>, kQ4MaxTpRanks> am_ids_h_{};   // device argmax rows downloaded by greedy()
    std::array<std::vector<float>, kQ4MaxTpRanks>   am_vals_h_{};
    std::vector<float>         row_scratch_;
    std::vector<int32_t>       idx_scratch_;
    uint32_t                   host_rows_valid_ = 0;
    uint32_t                   last_rows_       = 0;
    Qwen4GraphMetrics          m_;
};

} // namespace magneto::qwen4
