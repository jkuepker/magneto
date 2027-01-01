#pragma once

// models/nemochonk/src/nemochonk_r1_helpers.hpp — Pure C++20 Round 1 helpers for NemoChonk (zero HIP headers):
//   1. Env switches, read once at init. Default ON, rolled back individually:
//      - `MAGNETO_NO_NC_R1_KV_ONLY_MTP_PF=1`  KV-only MTP prefill (DSA / MoE / head only for the draft rows)
//      - `MAGNETO_NO_NC_R1_LAZY_MTP=1`        lazy MTP catch-up, Morph gate, ContextCopy fallback
//      - `MAGNETO_NO_NC_R1_DEFER_CAPTURE=1`   prompt-boundary prefix capture after the request instead of after token 0
//      - `MAGNETO_NO_NC_R1_RAGGED_C4=1`       per-slot MTP depth at 2..4 decoding sequences
//      - `MAGNETO_NO_NC_R1_TAIL_ABSORB=1`     <= 128-row prompt tails ride along with a 4096-row chunk
//      Default OFF:
//      - `MAGNETO_NC_R1_BUSY_CHUNK=<rows>`    prefill chunk cap while any sequence decodes (1 = 1024 rows);
//        `MAGNETO_NO_NC_R1_BUSY_CHUNK=1` forces it off. Prefill is not rows-exact, so a chunk size that depends on what
//        else is running makes prompt state (and T = 0 output) depend on scheduling. See nc_r1_prefill_budget.
//   2. Lazy MTP row planner, 3. Morph-vs-neural gate, 4. per-slot depth planner, 5. prefill chunk planner,
//   6. deferred prompt-capture state, 7. payload buffers without zero-fill.

#include "nemochonk_vram_pools.hpp"
#include "nemochonk_w12_helpers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace magneto::nemochonk {

// =========================================================================================================
// 1. Env switches
// =========================================================================================================
inline constexpr uint32_t kNcR1BusyChunkRows = 1024u;

inline bool nc_r1_kv_only_mtp_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R1_KV_ONLY_MTP_PF", false); }
inline bool nc_r1_lazy_mtp_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R1_LAZY_MTP", false); }
inline bool nc_r1_defer_capture_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R1_DEFER_CAPTURE", false); }
inline bool nc_r1_ragged_c4_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R1_RAGGED_C4", false); }
inline bool nc_r1_tail_absorb_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R1_TAIL_ABSORB", false); }

// Rows (>= 64) or 0 = no cap.
inline uint32_t nc_r1_busy_chunk_rows() noexcept {
    if (detail::w12_env_true("MAGNETO_NO_NC_R1_BUSY_CHUNK", false) ||
        !detail::w12_env_true("MAGNETO_NC_R1_BUSY_CHUNK", false)) {
        return 0u;
    }
    const unsigned long v = std::strtoul(std::getenv("MAGNETO_NC_R1_BUSY_CHUNK"), nullptr, 10);
    if (v <= 1u) return kNcR1BusyChunkRows;
    return uint32_t(std::clamp<unsigned long>(v, 64u, 65536u));
}

// =========================================================================================================
// 2. Lazy MTP catch-up
// =========================================================================================================
// A step whose drafts come from a train-free drafter needs no MTP forward: the trunk hidden rows of its accepted tokens
// are parked in the slot's device stash (the next trunk forward overwrites them) until a neural draft needs the MTP KV or
// the stash is full.
inline constexpr uint32_t kNcR1MtpStashRows  = 32u;
inline constexpr uint32_t kNcR1MtpDirectRows = 4u;   // == kNcExactMaxRows: catch-up + draft stays one captured graph

// Stashed rows cover trunk positions [pos0, pos0 + n); stash row i holds position pos0 + i.
struct NcLazyMtpState {
    uint32_t pos0 = 0;
    uint32_t n    = 0;
};

// Rows [pos0, pos0 + rows) of one MTP request: the first `stash_rows` come from the stash, the others from the step's
// trunk rows starting at `h_off` (relative to the slot's first trunk row).
struct NcLazyMtpRun {
    uint32_t pos0       = 0;
    uint32_t rows       = 0;
    uint32_t stash_rows = 0;
    uint32_t h_off      = 0;
};

struct NcLazyMtpPlan {
    uint32_t     stash_dst = 0;      // park this step's `stash_n` rows at stash row stash_dst
    uint32_t     stash_n   = 0;
    NcLazyMtpRun kv;                 // KV-only rows (rows == 0: none); runs before `draft`
    NcLazyMtpRun draft;              // catch-up rows whose last one drafts (rows == 0: none)
};

// One step of one slot: `a` (1 .. kNcR1MtpDirectRows) accepted rows at trunk positions base .. base + a - 1.
// want = a neural draft is needed now. Every position is handed to exactly one run, in order, before or together with the
// draft row that reads it. A gap (base is not where the stash ends: speculation was off in between) drops the stash; those
// MTP rows are never filled, which costs draft quality only.
inline NcLazyMtpPlan nc_lazy_mtp_plan(NcLazyMtpState* st, uint32_t base, uint32_t a, bool want) noexcept {
    NcLazyMtpPlan p;
    if (a == 0u) return p;
    if (st->n != 0u && st->pos0 + st->n != base) st->n = 0u;
    if (st->n == 0u) st->pos0 = base;
    const uint32_t total = st->n + a;
    if (!want && total <= kNcR1MtpStashRows) {
        p.stash_dst = st->n;
        p.stash_n   = a;
        st->n       = total;
        return p;
    }
    const NcLazyMtpRun all{st->pos0, total, st->n, 0u};
    if (!want) {
        p.kv = all;
    } else if (total <= kNcR1MtpDirectRows) {
        p.draft = all;
    } else {
        p.kv      = all;
        p.kv.rows = total - 1u;   // >= stash_rows, because a >= 1
        p.draft = NcLazyMtpRun{base + a - 1u, 1u, 0u, a - 1u};
    }
    st->n    = 0u;
    st->pos0 = base + a;
    return p;
}

// =========================================================================================================
// 3. Morph-vs-neural gate
// =========================================================================================================
// Cost of one neural draft chain relative to one verify step (estimate: ~0.9 ms of MTP per ~12 ms verify at c = 1).
inline constexpr double kNcR1NeuralDraftCost = 0.08;
// Batched steps pay for every verify row: a train-free chain must at least be expected to keep this fraction of them.
inline constexpr double kNcR1BatchMinRatio = 0.45;

// Draft rows of a KV-only MTP step: every row of every sequence fills the cache, and only the last row of each `want`
// sequence runs attention / MoE / head, compacted to rows 0 .. n - 1 in sequence order.
struct NcKvOnlySeq {
    uint32_t pos0 = 0;
    uint32_t rows = 0;
    bool     want = false;
};
struct NcKvOnlyRows {
    std::vector<uint32_t> src_row, pos, seq;   // per draft row: step row, absolute position, sequence
    std::vector<uint32_t> draft_of_seq;        // per sequence: its draft row (UINT32_MAX = none)
};
inline NcKvOnlyRows nc_kv_only_rows(std::span<const NcKvOnlySeq> seqs) {
    NcKvOnlyRows p;
    p.draft_of_seq.reserve(seqs.size());
    uint32_t t = 0;
    for (uint32_t i = 0; i < uint32_t(seqs.size()); ++i) {
        const NcKvOnlySeq& q = seqs[i];
        t += q.rows;
        p.draft_of_seq.push_back(q.want ? uint32_t(p.src_row.size()) : UINT32_MAX);
        if (!q.want) continue;
        p.src_row.push_back(t - 1u);
        p.pos.push_back(q.pos0 + q.rows - 1u);
        p.seq.push_back(i);
    }
    return p;
}

// True when `k` train-free drafts with `morph_acc` expected accepted tokens emit at least as many tokens per unit of time
// as `neural_k` MTP drafts at the slot's own MTP acceptance ratio `neural_ema` (accepted / proposed).
inline bool nc_morph_beats_neural(double morph_acc, uint32_t k, uint32_t neural_k, float neural_ema,
                                  uint32_t decoding) noexcept {
    if (k == 0u || !(morph_acc > 0.0)) return false;
    if (decoding > 1u && morph_acc < kNcR1BatchMinRatio * double(k)) return false;
    if (neural_k == 0u) return true;
    const double neural_acc = double(neural_k) * std::clamp(double(neural_ema), 0.0, 1.0);
    return (1.0 + morph_acc) * (1.0 + kNcR1NeuralDraftCost) >= 1.0 + neural_acc;
}

// =========================================================================================================
// 4. Per-slot MTP depth at 2 .. kNcMaxSpecBatch decoding sequences
// =========================================================================================================
// Each slot's depth follows its OWN neural acceptance EMA (armature's single-sequence thresholds), so one badly predicted
// sequence no longer cuts the drafts of the others. A slot at depth 0 still drafts one token every kProbePeriod-th step
// (`*gated` counts), otherwise its EMA could never recover.
inline uint32_t nc_r1_slot_depth(float ema, uint32_t decoding, uint32_t base_k, uint32_t* gated) noexcept {
    if (base_k == 0u || decoding > kNcMaxSpecBatch) return 0u;
    if (decoding <= 1u) {
        *gated = 0u;
        return base_k;
    }
    const uint8_t  on = 1u;
    const uint32_t k  = armature::cache::choose_batched_mtp_k(std::span<const float>(&ema, 1u),
                                                              std::span<const uint8_t>(&on, 1u), base_k, base_k);
    if (k > 0u) {
        *gated = 0u;
        return k;
    }
    if (++*gated < NcMtpDepthPlanner::kProbePeriod) return 0u;
    *gated = 0u;
    return 1u;
}

// =========================================================================================================
// 5. Prefill chunks
// =========================================================================================================
inline constexpr uint32_t kNcR1TailBaseRows   = 4096u;
inline constexpr uint32_t kNcR1TailAbsorbRows = 128u;

// Largest multiple of 64 <= kNcR1TailAbsorbRows such that `moe_bytes(base + rows) <= moe_budget` (moe_bytes: monotone).
template <class MoeBytes>
constexpr uint32_t nc_r1_tail_absorb_rows(uint32_t base, uint64_t moe_budget, MoeBytes&& moe_bytes) noexcept {
    for (uint32_t a = kNcR1TailAbsorbRows; a > 0u; a -= 64u) {
        if (moe_bytes(base + a) <= moe_budget) return a;
    }
    return 0u;
}

// Token budget of the next prefill forward. `rem` = tokens up to the end of the current prompt segment. A segment that
// ends within `absorb` rows after one base chunk is finished in that chunk. `busy_cap` > 0: cap while others decode.
constexpr uint32_t nc_r1_prefill_budget(uint32_t base, uint32_t absorb, uint32_t rem, bool decoding,
                                        uint32_t busy_cap) noexcept {
    if (decoding && busy_cap > 0u && busy_cap < base) return busy_cap;
    return rem > base && rem <= base + absorb ? rem : base;
}

// =========================================================================================================
// 6. Deferred prompt-boundary capture
// =========================================================================================================
// The prompt-boundary state is only valid until the first decode step (the recurrent GDP record moves on), so the slot's
// recurrent record is snapshotted on device at the boundary (no host sync) and exported after the terminal event.
struct NcDeferredCapture {
    uint32_t len = 0;   // prompt tokens of the armed snapshot (0 = nothing pending)
};

struct NcFinishCapture {
    bool end_state = false;   // export prompt + generated tokens (first: it needs the current record)
    bool prompt    = false;   // restore the snapshot, then export the prompt boundary
};

// `slot_ok`: the slot state is intact (anything but an engine error, so a client disconnect keeps its prompt capture).
// `end_eligible`: the request ended normally with enough generated tokens. With a pending prompt capture, the end state is
// only exported as well when it saves at least `min_gain` more tokens than the prompt boundary already does.
constexpr NcFinishCapture nc_r1_finish_capture(const NcDeferredCapture& d, bool slot_ok, bool end_eligible,
                                               uint32_t end_len, uint32_t min_gain) noexcept {
    NcFinishCapture c;
    c.prompt    = slot_ok && d.len > 0u && d.len <= end_len;
    c.end_state = slot_ok && end_eligible && (!c.prompt || end_len - d.len >= std::max(min_gain, 1u));
    return c;
}

// =========================================================================================================
// 7. Payload buffers
// =========================================================================================================
// std::allocator whose value-initialization is default-initialization: `resize` does not zero bytes that a D2H export
// overwrites anyway.
template <class T>
struct NcDefaultInitAlloc : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = NcDefaultInitAlloc<U>;
    };
    NcDefaultInitAlloc() noexcept = default;
    template <class U>
    NcDefaultInitAlloc(const NcDefaultInitAlloc<U>&) noexcept {}

    template <class U>
    void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
using NcPayloadBytes = std::vector<uint8_t, NcDefaultInitAlloc<uint8_t>>;

// Keeps the buffers of a few dropped payloads for reuse (already faulted in). Thread-safe; buffers may outlive the pool
// object's owner (the deleter shares ownership of the free list).
class NcPayloadPool {
public:
    explicit NcPayloadPool(size_t max_free = 2u, uint64_t max_free_bytes = 256ULL << 20)
        : s_(std::make_shared<State>()) {
        s_->max_free       = max_free;
        s_->max_free_bytes = max_free_bytes;
        s_->free.reserve(max_free);
    }

    // A buffer of exactly `bytes` bytes with unspecified contents. Throws std::bad_alloc.
    std::shared_ptr<NcPayloadBytes> acquire(size_t bytes) {
        std::unique_ptr<NcPayloadBytes> b;
        {
            std::lock_guard<std::mutex> lk(s_->mu);
            size_t best = s_->free.size();
            for (size_t i = 0; i < s_->free.size(); ++i) {
                const size_t cap = s_->free[i]->capacity();
                // Never park a small payload in a much larger buffer: the RAM cache only accounts size().
                if (cap < bytes || cap - bytes > bytes / 4u) continue;
                if (best == s_->free.size() || cap < s_->free[best]->capacity()) best = i;
            }
            if (best < s_->free.size()) {
                b = std::move(s_->free[best]);
                s_->free_bytes -= b->capacity();
                s_->free.erase(s_->free.begin() + std::ptrdiff_t(best));
                ++s_->reuses;
            }
        }
        if (!b) b = std::make_unique<NcPayloadBytes>();
        b->resize(bytes);
        return std::shared_ptr<NcPayloadBytes>(b.release(), [s = s_](NcPayloadBytes* p) { s->put(p); });
    }

    uint64_t reuses() const {
        std::lock_guard<std::mutex> lk(s_->mu);
        return s_->reuses;
    }
    uint64_t free_bytes() const {
        std::lock_guard<std::mutex> lk(s_->mu);
        return s_->free_bytes;
    }

private:
    struct State {
        std::mutex                                   mu;
        std::vector<std::unique_ptr<NcPayloadBytes>> free;
        uint64_t                                     free_bytes = 0, max_free_bytes = 0, reuses = 0;
        size_t                                       max_free   = 0;

        void put(NcPayloadBytes* p) noexcept {
            std::unique_ptr<NcPayloadBytes> b(p);
            std::lock_guard<std::mutex>     lk(mu);
            if (free.size() >= max_free || free_bytes + b->capacity() > max_free_bytes) return;
            free_bytes += b->capacity();
            free.push_back(std::move(b));   // capacity reserved: never throws
        }
    };
    std::shared_ptr<State> s_;
};

} // namespace magneto::nemochonk
