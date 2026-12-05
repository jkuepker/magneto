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

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace magneto::qwen4 {

struct Qwen4MtpOptions {
    uint32_t max_k        = 1;     // drafts per proposal, 1..min(kQ4MaxSpecRows, graph spec_rows, kMaxDraftTokens)
    uint32_t scratch_rows = 64;    // rows per MTP sub-batch (ingest catch-up chunk); <= graph max_tokens
    bool     catchup      = true;  // false: ingest only stores the pending hidden (MTP KV holes; tests only)
};

// Result of a standalone proposal.
struct Qwen4MtpDraft {
    uint32_t                             num_draft = 0;
    std::array<int32_t, kMaxDraftTokens> ids{};
    std::array<float, kMaxDraftTokens>   probs{};   // q(token): 1.0 when greedy, softmax prob when sampled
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
    // Eager-only path (no HipGraph capture): nothing to prewarm.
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

    // Drops the pending row if it is at or beyond `committed_len` (e.g. after restore_recurrent / truncation).
    void   rollback_slot(uint32_t slot, uint32_t committed_len) noexcept;
    bool   has_pending(uint32_t slot) const noexcept;
    void   note_verify(uint32_t slot, uint32_t proposed, uint32_t accepted) noexcept;
    const Qwen4MtpStats& stats() const noexcept { return stats_; }
    const Qwen4MtpOptions& options() const noexcept { return opts_; }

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

    Qwen4Graph&                      g_;
    Qwen4MtpOptions                  opts_;
    uint32_t                         max_k_ = 1;
    uint32_t                         H_ = 0, C_ = 0, hc_ = 0, tp_ = 1, num_slots_ = 0, vocab_local_ = 0;
    std::vector<RankBuf>             rb_;
    std::vector<SlotInfo>            slots_;
    std::array<std::vector<float>, kQ4MaxTpRanks> host_logits_{};
    std::vector<int32_t>             cu_, in_, out_, pos_, slot_ids_, ids_;   // descriptor scratch (reserved in create)
    Qwen4MtpStats                    stats_;
};

} // namespace magneto::qwen4
