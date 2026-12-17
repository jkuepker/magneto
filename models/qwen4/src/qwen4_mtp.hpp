#pragma once

// models/qwen4/src/qwen4_mtp.hpp — Qwen4 native MTP drafter (`mtp.*`, spec §3.8), Slice D2b.
//
// PURE C++20 (ZERO <hip/...>). `Qwen4MtpDrafter` drives the `Qwen4Graph` building blocks
// (stage_batch / run_decoder_layer(mtp=true, 0) / run_logits_head(mtp=true)) on every TP rank and implements
// `ISpecDrafter` (kind Mtp). The same object also exposes standalone methods taking raw slot ids / per-rank
// device views for `Qwen4Engine`.
//
// Per MTP row (hidden state h_p of the main model at position p, next token t = token at position p + 1):
//   e  = fc_embedding(pre_fc_norm_embedding(embed_tokens[t]))                 [H]
//   hh = fc_hidden(pre_fc_norm_hidden(h_p).view(hc, H))                        [hc, H]  (norm group = hc*H)
//   x  = (e[None] + hh).view(hc * H)   (BF16 + BF16, one rounding: hh is rounded to BF16 first, like torch)
//   x -> mtp.layers.0 (GQA/QSA + 256-expert FP8 MoE, own MTP KV layer) -> mtp.hyper_connection_mixer -> lm_head.
// The broadcast add has no dedicated kernel: `launch_hc_write` with inj == 1.0f computes
// bf16(float(hh) + 1.0f * float(e)), which is bit-identical to torch's BF16 add. No edit to qwen4_kernels.hpp.
//
// POSITION CONVENTION (verify against tools/qwen4_golden.py): an MTP row is stored in the MTP KV layer at the
// position of the HIDDEN STATE it consumes, i.e. row (h_p, t_{p+1}) lives at position p. A draft proposal for
// anchor token a at `anchor_pos` therefore runs row (h_{anchor_pos - 1}, a) at position anchor_pos - 1; chained
// step s >= 1 runs (h_mtp, d_s) at anchor_pos - 1 + s, where h_mtp is the previous MTP step's pre-mixer residual
// (NOT `Qwen4Graph::hc_states`: `run_decoder_layer` never writes it).
//
// MTP KV completeness: every committed position needs an MTP KV entry or later draft attention reads holes.
// `ingest_rows` (== `ISpecDrafter::ingest`) therefore runs the MTP layer over every committed row whose next
// token is known (KV only, no head); the last row of the ingest is kept "pending" (its hidden state is stored
// per slot on every rank) and is consumed by the next `propose_*` (anchor row) or by the next ingest. Call it
// for EVERY prefill chunk (`Qwen4ChunkInfo::hc_states` + `want_hc_states`) and after EVERY verify/decode step.
//
// Rollback: MTP KV is positional (pages shared with the main slot). Drafted KV beyond the finalized prefix is
// simply overwritten by the next draft/ingest. The QSA pending ring is not truncation-safe, so multi-step
// chains (K > 1) bracket the speculative steps with `Qwen4StatePool::backup_qsa_pending` / `repair_qsa_pending`
// inside a single `propose` (the backup buffer is shared with `begin_verify`; the bracket never spans a verify).
//
// Sampling: the graph's `greedy` / `sample_row` only see rows produced by `forward_tokens` (they consult
// `last_rows_`), so the drafter downloads its own `logits_shard(r)` row and merges the shards on the host.
// Everything (host logits, scratch, device buffers) is allocated in `create()`.

#include "magneto/hip_ctx.hpp"
#include "magneto/spec.hpp"
#include "magneto/types.hpp"

#include "qwen4_graph.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace magneto::qwen4 {

// Class F (prefill-class kernels: hipBLASLt / grouped FP8 WMMA MoE / chunk-wire BF16 allreduce, `ex.recurrent = false`) vs
// Class X (rows-exact SIMT, `ex.recurrent = true`) for one MTP sub-batch of `n` rows. Class F only for long catch-up
// segments (> kQ4RecurrentMaxSegment rows) that neither feed a chained step (keep_chain) nor produce draft logits
// (want_head): the MTP KV rows it writes are draft-quality only (never affect verified output), so bit-parity with the
// SIMT path is not required there.
constexpr bool mtp_use_class_f(uint32_t n, bool keep_chain, bool want_head) noexcept {
    return n > kQ4RecurrentMaxSegment && !keep_chain && !want_head;
}

// ---------------------------------------------------------------------------------------------------------
// MTP (B, m) profit gate policy (pure host logic, no HIP). One bucket per group size B; cell[m] = measured step with m drafts.
// A speculative step commits E[accepted + 1] tokens per sequence in t_ver(B, m); a plain step commits 1 in t_dec(B).
// Drafting stays on while acc(best m) * t_dec > margin * t_ver(best m).
//
// Cold-start robustness (the `spec_acc = 0/1`, c = 1, 4K case): (1) the FIRST sample of every cell is discarded (it carries
// HipGraph capture / cold-cache latency and a cold MTP KV, so it is neither a valid t_ver nor a valid acceptance rate);
// (2) acceptance starts from an optimistic prior of kQ4GatePriorN pseudo-samples at 1 + kQ4GatePriorRate * m tokens per
// step and moves with weight max(alpha, 1 / (n + 1 + priorN)), so a single early miss cannot flip the decision while a
// sustained miss streak still converges below break-even within a handful of samples; (3) one step's time is clipped at
// kQ4GateMsClip x the running estimate so a one-off stall cannot poison t_ver.
inline constexpr double   kQ4GateAlpha = 0.2, kQ4GateMargin = 1.05, kQ4GatePriorRate = 0.5, kQ4GateMsClip = 3.0;
inline constexpr uint32_t kQ4GatePriorN = 2, kQ4GateMinSamples = 3, kQ4GateProbeEvery = 64, kQ4GateProbeLen = 4,
                          kQ4GateRefreshEvery = 256, kQ4GateRefreshLen = 2;

struct Qwen4GateCell {
    double   ms  = 0.0;  // EMA of the whole group step (draft + forward + commit + ingest)
    double   acc = 1.0;  // EMA of tokens committed per sequence (accepted + 1)
    uint32_t n   = 0;    // accepted samples (warm-up sample excluded)
    uint32_t raw = 0;    // all recorded samples
};
struct Qwen4GateBucket {
    Qwen4GateCell cell[kQ4MaxSpecRows + 1];
    uint32_t      off_steps = 0, on_steps = 0, probe_left = 0, refresh_left = 0;
};

// Legacy EMA record (DFlash2 gate): first sample seeds the cell, alpha afterwards.
inline void qwen4_gate_record_ema(Qwen4GateCell& c, double ms, double acc) noexcept {
    if (c.n == 0u) {
        c.ms  = ms;
        c.acc = acc;
    } else {
        c.ms += kQ4GateAlpha * (ms - c.ms);
        c.acc += kQ4GateAlpha * (acc - c.acc);
    }
    ++c.n;
    ++c.raw;
}

// MTP record for draft depth `m` (m == 0: plain step, acc is 1 by construction).
inline void qwen4_gate_record(Qwen4GateCell& c, uint32_t m, double ms, double acc) noexcept {
    if (c.raw++ == 0u) return;  // warm-up sample: discarded
    if (c.n == 0u) {
        const double prior = m == 0u ? 1.0 : 1.0 + kQ4GatePriorRate * double(m);
        c.ms               = ms;
        c.acc              = prior + (acc - prior) / double(1u + kQ4GatePriorN);
    } else {
        const double w = std::max(kQ4GateAlpha, 1.0 / double(c.n + 1u + kQ4GatePriorN));
        c.ms += kQ4GateAlpha * (std::min(ms, kQ4GateMsClip * c.ms) - c.ms);
        c.acc += w * (acc - c.acc);
    }
    ++c.n;
}

inline bool qwen4_gate_profitable(const Qwen4GateCell& best, double t_dec_ms, double margin = kQ4GateMargin) noexcept {
    return best.acc * t_dec_ms > margin * best.ms;
}

// Best measured m in [1, m_max] by committed tokens per ms (1 when nothing is measured).
inline uint32_t qwen4_gate_best_m(const Qwen4GateBucket& g, uint32_t m_max) noexcept {
    uint32_t best = 1;
    double   rate = -1.0;
    for (uint32_t m = 1; m <= m_max && m <= kQ4MaxSpecRows; ++m) {
        const Qwen4GateCell& c = g.cell[m];
        if (c.n == 0u || c.ms <= 0.0) continue;
        if (const double r = c.acc / c.ms; r > rate) {
            rate = r;
            best = m;
        }
    }
    return best;
}

// MTP-only draft depth choice for the next group step of this bucket (0 = plain decode). Plain cell and every m are
// measured first; gated off => every kQ4GateProbeEvery steps the best cell is re-probed for kQ4GateProbeLen steps; gated on
// => every kQ4GateRefreshEvery steps t_dec is refreshed (kQ4GateRefreshLen plain steps), so neither state is sticky.
inline uint32_t qwen4_gate_choose(Qwen4GateBucket& g, uint32_t m_max) noexcept {
    m_max = std::min<uint32_t>(m_max, kQ4MaxSpecRows);
    if (m_max == 0u) return 0u;
    if (g.refresh_left > 0u) {
        --g.refresh_left;
        return 0u;
    }
    if (g.probe_left > 0u) {
        --g.probe_left;
        return qwen4_gate_best_m(g, m_max);
    }
    if (g.cell[0].n < kQ4GateMinSamples) return 0u;
    for (uint32_t m = 1; m <= m_max; ++m) {
        if (g.cell[m].n < kQ4GateMinSamples) return m;  // explore
    }
    const uint32_t       best = qwen4_gate_best_m(g, m_max);
    const Qwen4GateCell& c    = g.cell[best];
    if (qwen4_gate_profitable(c, g.cell[0].ms)) {
        g.off_steps = 0;
        if (++g.on_steps >= kQ4GateRefreshEvery) {
            g.on_steps      = 0;
            g.refresh_left = kQ4GateRefreshLen;
        }
        return best;
    }
    g.on_steps = 0;
    if (++g.off_steps >= kQ4GateProbeEvery) {
        g.off_steps  = 0;
        g.probe_left = kQ4GateProbeLen;
    }
    return 0u;
}

// DFlash2 adaptive cumulative-probability cutoff for draft depth `k` from the EMA of its per-proposal acceptance rate
// (accepted / proposed, in [0, 1]). Shallow drafts (k <= 3) never cut; deep drafts cut harder as acceptance drops.
inline float qwen4_dflash_adaptive_cut(uint32_t k, double ema_acc_rate) noexcept {
    const double exp_acc = ema_acc_rate * static_cast<double>(k);
    if (k <= 3u || exp_acc >= 2.0) return 0.0f;
    return (exp_acc >= 1.2) ? 0.15f : 0.30f;
}

// [P15-W3] `MAGNETO_Q4_DFLASH_ADAPTIVE_CUT=2` A/B variant: no cut for k <= 3 or expected accepts >= 3.5, else 0.25 / 0.40.
inline float qwen4_dflash_adaptive_cut_v2(uint32_t k, double ema_acc_rate) noexcept {
    const double exp_acc = ema_acc_rate * static_cast<double>(k);
    if (k <= 3u || exp_acc >= 3.5) return 0.0f;
    return (exp_acc >= 2.2) ? 0.25f : 0.40f;
}

struct Qwen4MtpOptions {
    uint32_t max_k        = 1;    // drafts per proposal, 1..min(kQ4MaxSpecRows, graph spec_rows, kMaxDraftTokens)
    uint32_t scratch_rows = 64;    // rows per MTP sub-batch (ingest catch-up chunk); <= graph max_tokens
    bool     catchup      = true;  // false: ingest only stores the pending hidden (MTP KV holes; tests only)
};

// Result of a standalone proposal.
struct Qwen4MtpDraft {
    uint32_t                             num_draft = 0;
    std::array<int32_t, kMaxDraftTokens> ids{};
    std::array<float, kMaxDraftTokens>   probs{};   // q(token): 1.0 when greedy, softmax prob when sampled
    bool                                 invalid = false;  // propose_batch only: this item was rejected (caller drops MTP for it)
};

// One slot of a batched greedy proposal (propose_batch). Same contract as propose_tokens(temperature = 0).
struct Qwen4MtpBatchItem {
    uint32_t slot           = 0;
    int32_t  anchor         = 0;
    uint32_t anchor_pos     = 0;
    uint32_t k              = 0;      // drafts wanted (clamped to max_draft())
    float    confidence_cut = 0.0f;   // > 0 needs softmax probabilities: that item runs the per-slot host path
};

// One slot of a batched ingest (ingest_batch). Same contract as ingest_rows(); taps are shared by all items.
struct Qwen4MtpIngestItem {
    uint32_t                 slot           = 0;
    std::span<const int32_t> tokens;                 // >= num_rows committed tokens, tokens[0] at pos0
    uint32_t                 pos0           = 0;
    uint32_t                 num_rows       = 0;
    uint32_t                 tap_row_offset = 0;
};

struct Qwen4MtpStats {
    uint64_t proposals       = 0;
    uint64_t drafted_tokens  = 0;
    uint64_t accepted_tokens = 0;   // via on_verify / note_verify
    uint64_t mtp_rows        = 0;   // rows pushed through mtp.layers.0 (ingest catch-up + draft steps)
    uint64_t ingests         = 0;
};

class Qwen4MtpDrafter final : public ISpecDrafter {
public:
    ~Qwen4MtpDrafter() override;
    Qwen4MtpDrafter(const Qwen4MtpDrafter&) = delete;
    Qwen4MtpDrafter& operator=(const Qwen4MtpDrafter&) = delete;

    // `graph` must outlive the drafter and have an MTP head (config().mtp_num_hidden_layers > 0) and
    // `options().spec_rows >= opts.max_k`. Allocates the per-rank scratch + per-slot hidden buffers.
    static Status create(Qwen4Graph& graph, const Qwen4MtpOptions& opts, std::unique_ptr<Qwen4MtpDrafter>* out);

    // ---------------- ISpecDrafter ----------------
    DrafterKind kind() const noexcept override { return DrafterKind::Mtp; }
    uint32_t    max_draft() const noexcept override { return max_k_; }
    // The MTP KV layer lives inside Qwen4StatePool already: no extra regions.
    // `stream` is ignored: all work runs on the graph's per-rank compute streams.
    // `in.taps` = rank-0 [rows, hc*H] BF16 hidden states (taps == graph.hc_states(0) => hc_states(1) is used
    // for rank 1, otherwise rank 1 gets a peer copy). Accepted rows are [tap_row_offset, +num_commit);
    // `in.tokens` are the num_commit committed (processed) tokens, tokens[0] at `in.pos0`.
    Status ingest(HipStream& stream, const DrafterIngest& in) override;
    // Greedy for temperature == 0, else temperature sampling seeded by `req.rng_seed`. Host proposal
    // (on_device == false); candidates (want_candidates / tree_mode) are not produced.
    Status propose(HipStream& stream, const DraftRequest& req, DraftProposal* out) override;
    void   on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) override;
    void   reset_slot(SlotHandle slot) override;
    // Captures the batched MTP draft-step graphs (see prewarm_draft_graphs).
    Status prewarm_graphs(IStatePool& pool) override;

    // ---------------- standalone API for Qwen4Engine ----------------
    // Catch-up + store pending. `taps` = per-rank [*, hc*H] BF16 views (e.g. Qwen4ChunkInfo::hc_states); rank 1
    // may be an empty view (then it is peer-copied from rank 0, or taken from graph.hc_states(1) when
    // taps[0] aliases graph.hc_states(0)). Rows [tap_row_offset, tap_row_offset + num_rows) belong to
    // tokens[0..num_rows) at pos0.. . Requires state_pool().slot_active(slot).
    Status ingest_rows(uint32_t slot, std::span<const int32_t> tokens, uint32_t pos0, uint32_t num_rows,
                       const std::array<DeviceView, kQ4MaxTpRanks>& taps, uint32_t tap_row_offset = 0);

    // Stores the hidden of the latest committed token (position `pos`) as the pending row without catch-up
    // (first draft after a prefill that did not go through ingest_rows).
    Status set_pending_hidden(uint32_t slot, uint32_t pos, const std::array<DeviceView, kQ4MaxTpRanks>& hidden_row);

    // Drafts up to `k` tokens (<= max_draft()) for anchor token `anchor` at `anchor_pos` (>= 1; the pending row
    // must be at anchor_pos - 1). temperature == 0 => greedy; otherwise `*rng_state` is advanced.
    // `confidence_cut` > 0 stops the chain (dropping the token) once the cumulative draft probability < cut.
    Status propose_tokens(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k, float temperature,
                          uint64_t* rng_state, float confidence_cut, Qwen4MtpDraft* out);

    // Batched GREEDY drafting: all `items` advance in lockstep, ONE single-layer MTP forward (+ head + device argmax of B
    // rows, 8 B per row per rank over PCIe) per draft step, replayed from a paired HipGraph keyed (MtpDraft, B).
    // Items are processed in chunks of <= min(scratch_rows, kMtpBatchMax); within a chunk an item drops out once its k is
    // reached (rows sorted by k descending, so the live rows are always a prefix). out[i] corresponds to items[i];
    // an item that fails validation gets `invalid = true` (no state touched). A returned error means the chunk in
    // flight failed: the caller should drop MTP for every item. Cascade-cut items (confidence_cut > 0) fall back to
    // propose_tokens. Draft ids are NOT bit-identical to propose_tokens (batched kernels / graph); only draft
    // quality may differ, the verified output never does.
    Status propose_batch(std::span<const Qwen4MtpBatchItem> items, std::span<Qwen4MtpDraft> out);

    // Batched catch-up + pending store for decode steps (`ingest_rows` for several slots in as few MTP forwards as
    // fit scratch_rows). `failed[i] != 0` marks an item that was rejected / errored (caller drops MTP for it).
    // `taps`: see ingest_rows. Rows of one item must be <= kQ4MaxVerifyRows (decode / verify windows).
    Status ingest_batch(std::span<const Qwen4MtpIngestItem> items, const std::array<DeviceView, kQ4MaxTpRanks>& taps,
                        std::span<uint8_t> failed);

    // Captures the batched draft-step graphs (B = 1..min(kMtpBatchMax, ...)) with dummy rows (slot = pos = -1: no KV /
    // QSA / pending state touched). No-op without HipGraphs. ISpecDrafter::prewarm_graphs forwards here.
    Status prewarm_draft_graphs();

    static constexpr uint32_t kMtpBatchMax = 8;

    // Drops the pending row if it is at or beyond `committed_len` (e.g. after restore_recurrent / truncation).
    void     rollback_slot(uint32_t slot, uint32_t committed_len) noexcept;
    bool     has_pending(uint32_t slot) const noexcept;
    uint32_t pending_pos(uint32_t slot) const noexcept {
        return slot < slots_.size() ? slots_[slot].pending_pos : 0u;
    }
    void   note_verify(uint32_t slot, uint32_t proposed, uint32_t accepted) noexcept;
    const Qwen4MtpStats& stats() const noexcept { return stats_; }
    const Qwen4MtpOptions& options() const noexcept { return opts_; }

    // Prefix cache pending-hidden row export/import (per TP rank).
    uint64_t pending_row_bytes() const noexcept { return uint64_t(C_) * 2u; }
    Status   export_slot_pending(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                 std::vector<uint8_t>* out, bool* out_valid, bool* out_consumed,
                                 uint32_t* out_pos) const;
    Status   import_slot_pending(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                 std::span<const uint8_t> bytes, bool valid, bool consumed, uint32_t pos);

private:
    struct RankBuf {
        DeviceBuffer hidden;   // [max_slots, hc*H] BF16: pending hidden per slot
        DeviceBuffer hbuf;     // [scratch_rows, hc*H] BF16: raw / normed hidden rows of the current sub-batch
        DeviceBuffer ebuf;     // [scratch_rows, H] BF16: fc_embedding output
        DeviceBuffer chain;    // [hc*H] BF16: previous MTP step's pre-mixer residual (chain input)
        DeviceBuffer ones;     // F32 [scratch_rows, hc] = 1.0f
    };
    struct SlotInfo {
        bool     pending_valid = false;
        bool     consumed      = false;  // pending row already written to the MTP KV by a propose
        uint32_t pending_pos   = 0;
    };

    explicit Qwen4MtpDrafter(Qwen4Graph& g) : g_(g) {}

    // Runs `n` consecutive MTP rows (hbuf[r] already holds the raw hidden rows) of one sequence at positions
    // first_pos.. with next-token ids `ids`; optionally keeps the last row's pre-mixer residual in `chain` and
    // produces one logits row (row 0 of logits_shard).
    Status run_rows(uint32_t slot, uint32_t first_pos, uint32_t n, std::span<const int32_t> ids, bool keep_chain,
                    bool want_head);
    Status copy_rows_rank(uint32_t r, const DeviceView& src, uint32_t src_rank, const DeviceView& dst,
                          uint64_t bytes);
    // Greedy / temperature sample of logits row 0; *out_p = softmax prob of the chosen token (1.0 when greedy
    // and !need_p).
    Status sample_row0(float temperature, uint64_t* rng_state, int32_t* out_id, float* out_p, bool need_p);

    // Shared head of run_rows / the batched step: pre-fc norms + fc_embedding / fc_hidden + broadcast add over `n` rows
    // (embed_rows(r)[0:n] and hbuf[r][0:n] are consumed IN PLACE, residual(r)[0:n] is written). Capture-safe.
    // rows_exact == false (Class F) routes the two fc GEMMs to hipBLASLt.
    Status pre_fc(uint32_t n, bool rows_exact = true);
    // The whole batched step body (pre_fc + layer + chain copy [n, C] + head rows 0..n-1): identical for every call
    // with the same (n, ex), which is what the paired HipGraph replays.
    Status draft_body(uint32_t n, const Qwen4LayerExec& ex);
    // One lockstep chunk of propose_batch (sorted by k descending).
    struct Work {
        uint32_t idx = 0, slot = 0, anchor_pos = 0, k = 0;
        int32_t  anchor = 0;
    };
    Status draft_chunk(std::span<const Work> chunk, std::span<Qwen4MtpDraft> out);
    // Multi-sequence MTP rows (catch-up only, no head, eager): `n_rows` rows over `n_seqs` sequences already laid out in
    // hbuf[r] (raw hidden rows) / cu_ / pos_ / slot_ids_ / ids_.
    Status run_multi(uint32_t n_seqs, uint32_t n_rows, uint32_t max_pos_plus1);

    Qwen4Graph&                      g_;
    Qwen4MtpOptions                  opts_;
    uint32_t                         max_k_ = 1;
    uint32_t                         H_ = 0, C_ = 0, hc_ = 0, tp_ = 1, num_slots_ = 0, vocab_local_ = 0;
    std::vector<RankBuf>             rb_;
    std::vector<SlotInfo>            slots_;
    std::array<std::vector<float>, kQ4MaxTpRanks> host_logits_{};
    std::vector<int32_t>             cu_, in_, out_, pos_, slot_ids_, ids_;   // descriptor scratch (reserved in create)
    std::vector<uint32_t>            rows_idx_;       // iota [scratch_rows]: logits head row selection (stable storage)
    std::vector<Work>                work_;
    std::vector<int32_t>             cur_tok_, nxt_tok_;
    std::vector<uint8_t>             backed_up_;
    Qwen4MtpStats                    stats_;
};

} // namespace magneto::qwen4
