#pragma once

// models/nemochonk/src/nemochonk_w12_helpers.hpp — Pure C++20 Wave 12 helpers for NemoChonk (zero HIP headers):
//   1. Latched Wave 12 feature/rollback env helpers:
//      - `nc_w12_async_ssd_enabled()`      (default ON;  opt-out `MAGNETO_NO_NC_W12_ASYNC_SSD=1`)
//      - `nc_w12_ragged_graph_enabled()`   (default ON;  opt-out `MAGNETO_NO_NC_W12_RAGGED_GRAPH=1`)
//      - `nc_w12_packed_prefill_enabled()` (default ON;  opt-out `MAGNETO_NO_NC_W12_PACKED_PREFILL=1`)
//   2. Ragged HipGraph canonical keys (trunk verify, MTP forward, MTP chain) + strict bounded LRU graph cache
//      (`kNcW12MaxGraphCacheEntries = 64`).
//   3. Mixed Morph/ContextCopy + MTP chain eligibility and masked draft-output scatter (zero cross-slot corruption).
//   4. Deterministic multi-sequence packed prefill planner (`<= 4096` tokens, deterministic TP rank-0/rank-1 order).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcW12MaxGraphCacheEntries   = 64u;
inline constexpr uint32_t kNcW12PackedPrefillMaxTokens = 4096u;
inline constexpr uint32_t kNcW12MtpMaxDepth            = 3u;

namespace detail {

inline bool w12_env_true(const char* name, bool def) noexcept {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return def;
    const std::string_view v(e);
    return !(v == "0" || v == "false" || v == "off" || v == "no" || v == "FALSE" || v == "OFF" || v == "NO");
}

inline uint64_t w12_mix64(uint64_t h, uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return h ^ (x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
}

} // namespace detail

// Default ON; opt-out via MAGNETO_NO_NC_W12_ASYNC_SSD=1.
inline bool nc_w12_async_ssd_enabled() noexcept {
    return !detail::w12_env_true("MAGNETO_NO_NC_W12_ASYNC_SSD", false);
}

// Default ON; opt-out via MAGNETO_NO_NC_W12_RAGGED_GRAPH=1.
inline bool nc_w12_ragged_graph_enabled() noexcept {
    return !detail::w12_env_true("MAGNETO_NO_NC_W12_RAGGED_GRAPH", false);
}

// [C2R1] Default ON; rollback via MAGNETO_NO_NC_W12_PACKED_PREFILL=1 (or MAGNETO_NC_W12_PACKED_PREFILL=0).
inline bool nc_w12_packed_prefill_enabled() noexcept {
    if (detail::w12_env_true("MAGNETO_NO_NC_W12_PACKED_PREFILL", false)) return false;
    return detail::w12_env_true("MAGNETO_NC_W12_PACKED_PREFILL", true);
}

// [C2R1] Pack only when there is something to pack. With a single prefilling sequence the step takes the unpacked
// path, which keeps the tail absorb (a prompt slightly over one chunk stays one forward) and the uncapped budget.
inline constexpr bool nc_w12_pack_this_step(bool enabled, size_t waiting_prefill_seqs) noexcept {
    return enabled && waiting_prefill_seqs > 1u;
}

// =========================================================================================================
// 1. Canonical HipGraph Keys (Uniform + Ragged) & Bounded LRU Graph Cache
// =========================================================================================================
struct NcTrunkGraphKey {
    uint32_t T      = 0;
    uint32_t S      = 0;
    uint32_t stride = 0;
    bool     sparse = false;
    bool     use_hs = false;
    bool     use_er = false;
    bool     ragged = false;

    bool operator==(const NcTrunkGraphKey&) const noexcept = default;
};

struct NcTrunkGraphKeyHash {
    size_t operator()(const NcTrunkGraphKey& k) const noexcept {
        uint64_t h = 0x5452554E4B4B4559ULL;
        h = detail::w12_mix64(h, (uint64_t(k.T) << 32) | uint64_t(k.S));
        h = detail::w12_mix64(h, (uint64_t(k.stride) << 8) | (uint64_t(k.sparse) << 0) |
                                     (uint64_t(k.use_hs) << 1) | (uint64_t(k.use_er) << 2) |
                                     (uint64_t(k.ragged) << 3));
        return size_t(h);
    }
};

// Canonicalizes a trunk decode/verify step's per-sequence lengths into a HipGraph key.
// Every ragged split with the same (T, S, stride, sparse, use_hs, use_er) maps to the exact same key because
// cu_seqlens / tok_slot / tok_pos / seq_state_in / tok_state_out live in the fixed-address device blob.
inline NcTrunkGraphKey nc_make_trunk_graph_key(std::span<const uint32_t> seq_lens, uint32_t stride, bool sparse,
                                               bool use_hs, bool use_er) noexcept {
    NcTrunkGraphKey k;
    k.S      = uint32_t(seq_lens.size());
    k.stride = stride;
    k.sparse = sparse;
    k.use_hs = use_hs;
    k.use_er = use_er;
    uint32_t mn = UINT32_MAX, mx = 0u, tot = 0u;
    for (uint32_t n : seq_lens) {
        tot += n;
        mn = std::min(mn, n);
        mx = std::max(mx, n);
    }
    k.T      = tot;
    k.ragged = (k.S > 1u) && (mn != mx);
    return k;
}

struct NcMtpGraphKey {
    uint32_t T           = 0;
    uint32_t S           = 0;
    uint32_t nd          = 0;
    uint32_t stride      = 0;
    bool     sparse      = false;
    bool     want_logits = false;
    bool     head_direct = false;   // T == S && nd == S: head reads xr[0..nd-1] directly without gather
    bool     ragged      = false;
    bool     kv_only     = false;   // [R2] KV-only catch-up body

    bool operator==(const NcMtpGraphKey&) const noexcept = default;
};

struct NcMtpGraphKeyHash {
    size_t operator()(const NcMtpGraphKey& k) const noexcept {
        uint64_t h = 0x4D54504657444B59ULL;
        h = detail::w12_mix64(h, (uint64_t(k.T) << 32) | uint64_t(k.S));
        h = detail::w12_mix64(h, (uint64_t(k.stride) << 32) | uint64_t(k.nd));
        h = detail::w12_mix64(h, (uint64_t(k.sparse) << 0) | (uint64_t(k.want_logits) << 1) |
                                     (uint64_t(k.head_direct) << 2) | (uint64_t(k.ragged) << 3) |
                                     (uint64_t(k.kv_only) << 4));
        return size_t(h);
    }
};

inline NcMtpGraphKey nc_make_mtp_graph_key(std::span<const uint32_t> seq_lens, uint32_t nd, uint32_t stride,
                                           bool sparse, bool want_logits, bool kv_only = false) noexcept {
    NcMtpGraphKey k;
    k.kv_only     = kv_only;
    k.S           = uint32_t(seq_lens.size());
    k.nd          = nd;
    k.stride      = stride;
    k.sparse      = sparse;
    k.want_logits = want_logits;
    uint32_t mn = UINT32_MAX, mx = 0u, tot = 0u;
    for (uint32_t n : seq_lens) {
        tot += n;
        mn = std::min(mn, n);
        mx = std::max(mx, n);
    }
    k.T           = tot;
    k.ragged      = (k.S > 1u) && (mn != mx);
    k.head_direct = (!k.ragged) && (k.T == k.S) && (k.nd == k.S);
    return k;
}

struct NcMtpChainGraphKey {
    uint32_t                               T      = 0;
    uint32_t                               S      = 0;
    uint32_t                               K      = 0;
    bool                                   ragged = false;
    bool                                   kv_only = false;   // [R2] KV-only catch-up at depth 0
    std::array<uint8_t, kNcW12MtpMaxDepth> sparse{};
    std::array<uint32_t, kNcW12MtpMaxDepth> stride{};

    bool operator==(const NcMtpChainGraphKey&) const noexcept = default;
};

struct NcMtpChainGraphKeyHash {
    size_t operator()(const NcMtpChainGraphKey& k) const noexcept {
        uint64_t h = 0x4D5450434841494EULL;
        h = detail::w12_mix64(h, (uint64_t(k.T) << 32) | uint64_t(k.S));
        h = detail::w12_mix64(h, (uint64_t(k.K) << 8) | (uint64_t(k.kv_only) << 1) | uint64_t(k.ragged));
        for (uint32_t d = 0; d < k.K && d < kNcW12MtpMaxDepth; ++d) {
            h = detail::w12_mix64(h, (uint64_t(k.stride[d]) << 1) | uint64_t(k.sparse[d] ? 1u : 0u));
        }
        return size_t(h);
    }
};

inline NcMtpChainGraphKey nc_make_mtp_chain_graph_key(std::span<const uint32_t> seq_lens, uint32_t K,
                                                      std::span<const bool> sparse_per_depth,
                                                      std::span<const uint32_t> stride_per_depth,
                                                      bool kv_only = false) noexcept {
    NcMtpChainGraphKey k;
    k.kv_only = kv_only;
    k.S = uint32_t(seq_lens.size());
    k.K = std::min<uint32_t>(K, kNcW12MtpMaxDepth);
    uint32_t mn = UINT32_MAX, mx = 0u, tot = 0u;
    for (uint32_t n : seq_lens) {
        tot += n;
        mn = std::min(mn, n);
        mx = std::max(mx, n);
    }
    k.T      = tot;
    k.ragged = (k.S > 1u) && (mn != mx);
    for (uint32_t d = 0; d < k.K; ++d) {
        k.sparse[d] = (d < sparse_per_depth.size() && sparse_per_depth[d]) ? 1u : 0u;
        k.stride[d] = (d < stride_per_depth.size()) ? stride_per_depth[d] : 0u;
    }
    return k;
}

// Strict bounded LRU cache for captured HipGraph entries (`size() <= max_entries_` at all times).
// Caller MUST only invoke `get_or_create()` when GPU streams are idle (as at the top of forward / mtp_forward /
// mtp_forward_chain, since every call drains streams before returning) so destroying an evicted Value is GPU-safe.
template <class Key, class Value, class Hash = std::hash<Key>>
class NcBoundedGraphCache {
public:
    explicit NcBoundedGraphCache(size_t max_entries = kNcW12MaxGraphCacheEntries)
        : max_entries_(std::max<size_t>(1u, max_entries)) {}

    Value* get_or_create(const Key& key, bool* was_hit = nullptr, bool* evicted = nullptr) {
        if (was_hit != nullptr) *was_hit = false;
        if (evicted != nullptr) *evicted = false;
        if (auto it = map_.find(key); it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            it->second.lru_it = lru_.begin();
            if (was_hit != nullptr) *was_hit = true;
            return &it->second.val;
        }
        while (map_.size() >= max_entries_ && !lru_.empty()) {
            const Key victim = lru_.back();
            lru_.pop_back();
            map_.erase(victim);
            ++evictions_;
            if (evicted != nullptr) *evicted = true;
        }
        lru_.push_front(key);
        auto [it, inserted] = map_.try_emplace(key);
        it->second.lru_it   = lru_.begin();
        return &it->second.val;
    }

    bool contains(const Key& key) const { return map_.find(key) != map_.end(); }
    size_t size() const noexcept { return map_.size(); }
    size_t capacity() const noexcept { return max_entries_; }
    uint64_t evictions() const noexcept { return evictions_; }
    void clear() {
        map_.clear();
        lru_.clear();
    }

private:
    struct Node {
        Value                       val{};
        typename std::list<Key>::iterator lru_it{};
    };

    size_t                               max_entries_;
    std::list<Key>                       lru_;   // front = MRU, back = LRU
    std::unordered_map<Key, Node, Hash>  map_;
    uint64_t                             evictions_ = 0;
};

// =========================================================================================================
// 2. Mixed Morph/ContextCopy + MTP Chain Eligibility & Draft Masking
// =========================================================================================================
struct NcMtpJobDesc {
    uint32_t pos0     = 0;
    uint32_t n_tokens = 0;
    int32_t  h_row    = 0;
    bool     want     = true;
    bool     sampled  = false;
};

// Returns true iff the batch of MTP jobs can execute as a single device-chained `mtp_forward_chain` call.
// When `allow_mixed_want` is true (Wave 12 default ON, opt-out MAGNETO_NO_NC_W12_RAGGED_GRAPH=1), slots that already
// have Morph/ContextCopy/Recycler drafts (`want == false`) ride along for their MTP KV catch-up while their unused
// chain draft outputs are discarded by `nc_w12_apply_mtp_chain_outputs` — eliminating the K-step host-sync fallback.
inline bool nc_w12_mtp_chain_eligible(std::span<const NcMtpJobDesc> jobs, uint32_t depth_k, uint32_t max_model_len,
                                      bool mtp_chain_w4, bool allow_mixed_want) noexcept {
    if (!mtp_chain_w4 || depth_k <= 1u || jobs.empty()) return false;
    bool any_want = false;
    for (const NcMtpJobDesc& j : jobs) {
        if (j.sampled || j.n_tokens == 0u || j.h_row < 0) return false;
        if (!j.want && !allow_mixed_want) return false;
        any_want = any_want || j.want;
        const uint64_t last_pos = uint64_t(j.pos0) + j.n_tokens - 1u;
        if (last_pos + depth_k + 1u >= max_model_len) return false;
    }
    return any_want;
}

// Writes column-major chain outputs (`chain_out[d * S + i]`, d in 0..depth_k-1) ONLY into slots with `want[i] != 0`.
// Slots with `want[i] == 0` (e.g. MorphSpec or ContextCopy) keep their existing drafts and `ndraft` untouched.
template <class SetDraftFn>
inline void nc_w12_apply_mtp_chain_outputs(std::span<const uint8_t> want_mask,
                                           std::span<const int32_t> chain_out_col_major, uint32_t depth_k,
                                           SetDraftFn&& set_draft) {
    const size_t S = want_mask.size();
    if (S == 0u || depth_k == 0u || chain_out_col_major.size() < size_t(depth_k) * S) return;
    for (size_t i = 0; i < S; ++i) {
        if (want_mask[i] == 0u) continue;
        std::array<int32_t, kNcW12MtpMaxDepth> drafts{};
        const uint32_t                         k = std::min<uint32_t>(depth_k, kNcW12MtpMaxDepth);
        for (uint32_t d = 0; d < k; ++d) drafts[d] = chain_out_col_major[size_t(d) * S + i];
        set_draft(i, std::span<const int32_t>(drafts.data(), k));
    }
}

// =========================================================================================================
// 3. Deterministic Multi-Sequence Packed Prefill Planner (default ON; `MAGNETO_NO_NC_W12_PACKED_PREFILL=1`)
// =========================================================================================================
struct NcPrefillCandidate {
    uint32_t slot        = 0;
    uint64_t order       = 0;
    uint32_t prompt_len  = 0;
    uint32_t prefill_pos = 0;
    uint32_t system_end  = 0;   // Tekken leading system-message checkpoint boundary (0 = none)
};

struct NcPrefillSlice {
    uint32_t slot      = 0;
    uint64_t order     = 0;
    uint32_t pos       = 0;
    uint32_t n         = 0;
    uint32_t h_row     = 0;            // starting hidden row in the packed forward pass
    uint32_t logit_row = UINT32_MAX;   // logits row index if `last == true`, else UINT32_MAX
    bool     last      = false;        // pos + n == prompt_len
};

// Plans one prefill forward pass from waiting prefill candidates.
// Invariants:
//   - Deterministic total order by `(order asc, slot asc)` so TP=2 rank 0 and rank 1 agree identically.
//   - When `packed_enabled == false`, selects at most 1 candidate (the oldest) with chunk <= `token_budget`.
//   - When `packed_enabled == true`, packs multiple candidates up to `min(token_budget, 4096)` total tokens,
//     `<= logits_row_cap` finishing sequences (`last == true`), and `<= max_seqs` sequences.
//   - Honors Tekken `system_end` boundary clamping so pinned system checkpoints still land cleanly.
inline std::vector<NcPrefillSlice> nc_plan_packed_prefill(std::span<const NcPrefillCandidate> candidates,
                                                          uint32_t token_budget, uint32_t logits_row_cap,
                                                          uint32_t max_seqs, bool packed_enabled) {
    std::vector<NcPrefillSlice> out;
    if (candidates.empty() || token_budget == 0u || max_seqs == 0u) return out;

    std::vector<NcPrefillCandidate> sorted;
    sorted.reserve(candidates.size());
    for (const NcPrefillCandidate& c : candidates) {
        if (c.prompt_len > c.prefill_pos) sorted.push_back(c);
    }
    if (sorted.empty()) return out;

    std::sort(sorted.begin(), sorted.end(), [](const NcPrefillCandidate& a, const NcPrefillCandidate& b) {
        return a.order < b.order || (a.order == b.order && a.slot < b.slot);
    });

    const uint32_t eff_budget =
        packed_enabled ? std::min<uint32_t>(token_budget, kNcW12PackedPrefillMaxTokens) : token_budget;
    const uint32_t seq_cap = packed_enabled ? max_seqs : 1u;

    uint32_t rem_budget  = eff_budget;
    uint32_t total_toks  = 0u;
    uint32_t logits_used = 0u;
    out.reserve(std::min<size_t>(sorted.size(), seq_cap));

    for (const NcPrefillCandidate& c : sorted) {
        if (rem_budget == 0u || out.size() >= seq_cap) break;
        const uint32_t rem = c.prompt_len - c.prefill_pos;
        uint32_t       n   = std::min<uint32_t>(rem, rem_budget);
        if (c.system_end > 0u && c.prefill_pos < c.system_end && c.prefill_pos + n > c.system_end) {
            n = c.system_end - c.prefill_pos;
        }
        if (n == 0u) continue;
        const bool last = (c.prefill_pos + n == c.prompt_len);
        if (last && logits_used >= logits_row_cap) {
            // Cannot allocate a logits row for this finishing sequence in this step; defer to next step.
            if (!out.empty()) break;
            if (n > 1u) {
                n = n - 1u;
            } else {
                break;
            }
        }
        const bool eff_last = (c.prefill_pos + n == c.prompt_len);
        NcPrefillSlice s;
        s.slot      = c.slot;
        s.order     = c.order;
        s.pos       = c.prefill_pos;
        s.n         = n;
        s.h_row     = total_toks;
        s.last      = eff_last;
        s.logit_row = eff_last ? logits_used++ : UINT32_MAX;
        out.push_back(s);
        total_toks += n;
        rem_budget -= n;
    }
    return out;
}

// Tokens the next prefill step of `c` may consume at most: up to the pinned system checkpoint while it is still ahead,
// else the whole remaining prompt.
inline constexpr uint32_t nc_w12_prefill_segment(const NcPrefillCandidate& c) noexcept {
    const uint32_t end = (c.system_end > c.prefill_pos && c.system_end < c.prompt_len) ? c.system_end : c.prompt_len;
    return end > c.prefill_pos ? end - c.prefill_pos : 0u;
}

// [C2R2] Default ON; rollback via MAGNETO_NO_NC_C2R2_PACK_FIT=1 (pack whenever two sequences wait, the C2R1 rule).
inline bool nc_c2r2_pack_fit_enabled() noexcept {
    return !detail::w12_env_true("MAGNETO_NO_NC_C2R2_PACK_FIT", false);
}

// [C2R2] True iff the packed planner would complete the segments of the two oldest candidates in this step. Packing when
// they do not fit only splits prompts: a 4097..4224-token prompt then loses its single-forward tail absorb and pays a
// second forward for a handful of rows. `oldest` / `next` are the first two candidates in (order, slot) order, so the
// decision is a pure function of lockstep state and identical on both TP ranks. Sums are 64-bit.
inline constexpr bool nc_w12_pack_fits(const NcPrefillCandidate& oldest, const NcPrefillCandidate& next,
                                       uint32_t token_budget, uint32_t logits_row_cap) noexcept {
    const uint64_t budget = std::min<uint32_t>(token_budget, kNcW12PackedPrefillMaxTokens);
    const uint64_t a      = nc_w12_prefill_segment(oldest);
    const uint64_t b      = nc_w12_prefill_segment(next);
    if (a == 0u || b == 0u || a + b > budget) return false;
    const uint32_t rows = (oldest.prefill_pos + a == oldest.prompt_len ? 1u : 0u) +
                          (next.prefill_pos + b == next.prompt_len ? 1u : 0u);
    return rows <= logits_row_cap;
}

} // namespace magneto::nemochonk
