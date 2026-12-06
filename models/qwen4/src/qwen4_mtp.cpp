// models/qwen4/src/qwen4_mtp.cpp — Qwen4 native MTP drafter (see qwen4_mtp.hpp for the contract).
// PURE C++20: no HIP headers.

#include "qwen4_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#define MTP_TRY(expr)                                      \
    do {                                                   \
        if (::magneto::Status mtp_s_ = (expr); !mtp_s_.ok()) \
            return mtp_s_;                                 \
    } while (0)

namespace magneto::qwen4 {

namespace {

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "qwen4_mtp: " + m); }
Status unsupported(const std::string& m) { return Status::Err(ErrorCode::Unsupported, "qwen4_mtp: " + m); }

DeviceView rows_of(const DeviceView& v, uint64_t rows, uint64_t row_bytes) { return v.slice(0, rows * row_bytes); }

uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per-rank source of the tap rows: rank 1 uses its own view, else graph.hc_states(1) when taps[0] aliases
// graph.hc_states(0), else a peer copy from rank 0.
struct TapSrc {
    DeviceView view;
    uint32_t   src_rank = 0;
};

// True when any rank reads its tap rows from another rank's buffer (peer copy).
bool taps_cross_rank(const std::array<TapSrc, kQ4MaxTpRanks>& src, uint32_t tp) {
    for (uint32_t r = 0; r < tp; ++r) {
        if (src[r].src_rank != r) return true;
    }
    return false;
}

// Stages a descriptor of `pos.size()` rows over `in.size()` sequences (cu_seqlens `cu`) with the embedding gather
// (one H2D + one gather kernel per rank). The spans only need to stay valid for the call.
Status stage_desc(Qwen4Graph& g, std::span<const int32_t> cu, std::span<const int32_t> in, std::span<const int32_t> out,
                  std::span<const int32_t> pos, std::span<const int32_t> slot, std::span<const int32_t> ids) {
    Qwen4BatchDesc d;
    d.num_tokens    = uint32_t(pos.size());
    d.num_seqs      = uint32_t(in.size());
    d.cu_seqlens    = cu;
    d.seq_state_in  = in;
    d.tok_state_out = out;
    d.tok_pos       = pos;
    d.tok_slot      = slot;
    d.token_ids     = ids;
    d.gather_embed  = true;
    return g.stage_batch(d);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------
Qwen4MtpDrafter::~Qwen4MtpDrafter() = default;

Status Qwen4MtpDrafter::create(Qwen4Graph& graph, const Qwen4MtpOptions& opts, std::unique_ptr<Qwen4MtpDrafter>* out) {
    if (out == nullptr) return bad("create: null out");
    const Qwen4Config& cfg = graph.config();
    if (cfg.mtp_num_hidden_layers == 0u || graph.weights(0).mtp_layers.empty()) {
        return unsupported("create: checkpoint has no MTP head");
    }
    const uint32_t tp = graph.tp();
    for (uint32_t r = 0; r < tp; ++r) {
        const Qwen4RankViews& v = graph.weights(r);
        if (!v.mtp_pre_fc_norm_embedding.valid() || !v.mtp_fc_embedding.valid() || !v.mtp_pre_fc_norm_hidden.valid() ||
            !v.mtp_fc_hidden.valid() || v.mtp_layers.empty()) {
            return bad("create: MTP weight views missing on rank " + std::to_string(r));
        }
        if (v.mtp_layers[0].ple_ordinal >= 0) {
            return unsupported("create: MTP layer with PLE is not supported (stage_batch ships no PLE rows)");
        }
    }
    const uint32_t spec_rows = graph.options().spec_rows;
    const uint32_t k_cap     = std::min<uint32_t>({kQ4MaxSpecRows, spec_rows, kMaxDraftTokens});
    if (opts.max_k == 0u || opts.max_k > k_cap) {
        return bad("create: max_k must be in [1, " + std::to_string(k_cap) + "] (graph spec_rows = " +
                   std::to_string(spec_rows) + ")");
    }
    if (opts.scratch_rows == 0u || opts.scratch_rows > graph.max_tokens() ||
        opts.scratch_rows > graph.options().max_tokens) {
        return bad("create: scratch_rows must be in [1, graph max_tokens]");
    }

    std::unique_ptr<Qwen4MtpDrafter> d(new Qwen4MtpDrafter(graph));
    d->opts_        = opts;
    d->max_k_       = opts.max_k;
    d->H_           = cfg.hidden_size;
    d->hc_          = cfg.hc_count;
    d->C_           = d->H_ * d->hc_;
    d->tp_          = tp;
    d->num_slots_   = graph.state_pool().num_slots();
    d->vocab_local_ = graph.vocab_shard_size();
    d->rb_.resize(tp);
    d->slots_.assign(d->num_slots_, SlotInfo{});
    const uint32_t rows       = opts.scratch_rows;
    const uint32_t chain_rows = std::min<uint32_t>(rows, kMtpBatchMax);
    for (uint32_t r = 0; r < tp; ++r) {
        RankBuf& b = d->rb_[r];
        MTP_TRY(graph.device(r).set_current());
        HipDevice& dev = graph.device(r);
        MTP_TRY(dev.alloc_device(uint64_t(d->num_slots_) * d->C_ * 2u, &b.hidden));
        MTP_TRY(dev.alloc_device(uint64_t(rows) * d->C_ * 2u, &b.hbuf));
        MTP_TRY(dev.alloc_device(uint64_t(rows) * d->H_ * 2u, &b.ebuf));
        MTP_TRY(dev.alloc_device(uint64_t(chain_rows) * d->C_ * 2u, &b.chain));  // one chained residual per batched row
        MTP_TRY(dev.alloc_device(uint64_t(rows) * d->hc_ * 4u, &b.ones));
        HipStream& s = graph.stream(r);
        MTP_TRY(s.memset_async(b.hidden.view(), 0u, b.hidden.size()));
        MTP_TRY(s.memset_async(b.hbuf.view(), 0u, b.hbuf.size()));
        MTP_TRY(s.memset_async(b.ebuf.view(), 0u, b.ebuf.size()));
        MTP_TRY(s.memset_async(b.chain.view(), 0u, b.chain.size()));
        const std::vector<float> ones(uint64_t(rows) * d->hc_, 1.0f);
        MTP_TRY(s.upload_sync(ones.data(), b.ones.view(), b.ones.size()));
        MTP_TRY(s.synchronize());
        d->host_logits_[r].assign(d->vocab_local_, 0.0f);
    }
    d->cu_.reserve(rows + 1u);
    d->in_.reserve(rows);
    d->out_.reserve(rows);
    d->pos_.reserve(rows);
    d->slot_ids_.reserve(rows);
    d->ids_.reserve(rows);
    d->rows_idx_.resize(rows);
    for (uint32_t i = 0; i < rows; ++i) d->rows_idx_[i] = i;
    d->work_.reserve(std::max<uint32_t>(rows, 64u));
    d->cur_tok_.reserve(chain_rows);
    d->nxt_tok_.reserve(chain_rows);
    d->backed_up_.reserve(chain_rows);
    *out = std::move(d);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
Status Qwen4MtpDrafter::copy_rows_rank(uint32_t r, const DeviceView& src, uint32_t src_rank, const DeviceView& dst,
                                       uint64_t bytes) {
    if (src.size < bytes || dst.size < bytes) return bad("copy_rows_rank: view too small");
    if (src_rank == r) return g_.stream(r).copy_d2d_async(src.slice(0, bytes), dst.slice(0, bytes), bytes);
    return g_.stream(r).copy_peer_async(src.slice(0, bytes), g_.device(src_rank).caps().device_id,
                                        dst.slice(0, bytes), g_.device(r).caps().device_id, bytes);
}

// ---------------------------------------------------------------------------------------------------------
// pre-fc norms + fc_embedding / fc_hidden + broadcast add over `n` rows (in place on embed_rows / hbuf; writes residual).
Status Qwen4MtpDrafter::pre_fc(uint32_t n, bool rows_exact) {
    const uint64_t eb = uint64_t(H_) * 2u, cb = uint64_t(C_) * 2u;
    return g_.for_each_rank([&](uint32_t r) -> Status {
        HipStream&            s = g_.stream(r);
        const Qwen4RankViews& v = g_.weights(r);
        RankBuf&              b = rb_[r];
        const DeviceView      x = rows_of(g_.embed_rows(r), n, eb);
        const DeviceView      e = rows_of(b.ebuf.view(), n, eb);
        const DeviceView      h = rows_of(b.hbuf.view(), n, cb);
        const DeviceView      res = rows_of(g_.residual(r), n, cb);
        // e = fc_embedding(pre_fc_norm_embedding(embed))
        MTP_TRY(launch_zero_centered_rmsnorm_bf16(s, x, v.mtp_pre_fc_norm_embedding, x, n, H_, float(g_.config().rms_norm_eps)));
        MTP_TRY(g_.linear_bf16(r, x, v.mtp_fc_embedding, e, n, H_, H_, false, rows_exact));
        // hh = fc_hidden(pre_fc_norm_hidden(hidden).view(hc, H)) -> residual (BF16)
        MTP_TRY(launch_zero_centered_rmsnorm_bf16(s, h, v.mtp_pre_fc_norm_hidden, h, n, C_, float(g_.config().rms_norm_eps)));
        MTP_TRY(g_.linear_bf16(r, h, v.mtp_fc_hidden, res, n * hc_, H_, H_, false, rows_exact));
        // residual[t, s, :] = bf16(hh + 1.0 * e[t, :])  (broadcast add, torch-exact BF16 rounding)
        return launch_hc_write(s, res, e, Q4DType::BF16, b.ones.view(), n, H_, hc_);
    });
}

// ---------------------------------------------------------------------------------------------------------
// One MTP sub-batch of `n` consecutive rows of ONE sequence. hbuf[r] holds the raw hidden rows [n, hc*H].
Status Qwen4MtpDrafter::run_rows(uint32_t slot, uint32_t first_pos, uint32_t n, std::span<const int32_t> ids,
                                 bool keep_chain, bool want_head) {
    if (n == 0u || n > opts_.scratch_rows || ids.size() < n) return bad("run_rows: bad row count");
    cu_.assign({0, int32_t(n)});
    in_.assign({-1});
    out_.assign(n, -1);
    pos_.resize(n);
    slot_ids_.assign(n, int32_t(slot));
    for (uint32_t i = 0; i < n; ++i) pos_[i] = int32_t(first_pos + i);

    // Uploads the descriptor and gathers embed_tokens[ids[i]] into embed_rows(r)[i] on every rank.
    MTP_TRY(stage_desc(g_, cu_, in_, out_, pos_, slot_ids_, ids.first(n)));

    const uint64_t cb = uint64_t(C_) * 2u;
    // Long pure catch-up segments (no chained step, no head) take the prefill-class kernels; the rest stays rows-exact.
    const bool class_f = mtp_use_class_f(n, keep_chain, want_head);
    MTP_TRY(pre_fc(n, !class_f));

    Qwen4LayerExec ex;
    ex.num_tokens     = n;
    ex.num_seqs       = 1;
    ex.recurrent      = !class_f;
    ex.max_ctx_tokens = first_pos + n;
    ex.dense_attn     = !g_.state_pool().config().qsa_enabled || ex.max_ctx_tokens <= kQ4QsaMaxSelected;
    MTP_TRY(g_.run_decoder_layer(/*mtp=*/true, 0u, ex));

    if (keep_chain) {  // pre-mixer residual of the last row = next chained step's hidden input
        MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
            return g_.stream(r).copy_d2d_async(g_.residual(r).slice(uint64_t(n - 1u) * cb, cb), rb_[r].chain.view(0, cb), cb);
        }));
    }
    if (want_head) {
        const uint32_t last = n - 1u;
        MTP_TRY(g_.run_logits_head(/*mtp=*/true, std::span<const uint32_t>(&last, 1u), 0u, /*rows_exact=*/true));
    }
    // No sync_all: every consumer is same-stream ordered (the next stage_batch drains the pinned blob itself, sample_row0's
    // download_sync drains the head, ingest_rows / ingest_batch sync once at their end when cross-rank copies exist).
    stats_.mtp_rows += n;
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// Host merge of logits row 0 of the two vocab shards (the graph's own sampling helpers only know forward rows).
Status Qwen4MtpDrafter::sample_row0(float temperature, uint64_t* rng_state, int32_t* out_id, float* out_p,
                                    bool need_p) {
    if (temperature <= 0.0f && !need_p) {
        // Device argmax of row 0 (8 B / rank over PCIe instead of the 1 MB shard + a 248K host scan). Safe here: the MTP
        // head just wrote logits row 0 and no forward_tokens result is waiting for greedy() / sample_row().
        int32_t id = 0;
        MTP_TRY(g_.argmax_logits_rows(1u, std::span<int32_t>(&id, 1u)));
        *out_id = id;
        *out_p  = 1.0f;
        return Status::Ok();
    }
    const uint64_t vb = uint64_t(vocab_local_) * 4u;
    for (uint32_t r = 0; r < tp_; ++r) {
        MTP_TRY(g_.device(r).set_current());
        MTP_TRY(g_.stream(r).download_sync(g_.logits_shard(r).slice(0, vb), host_logits_[r].data(), vb));
    }
    // argmax, lowest id on ties (shards ascend in id)
    int32_t best_id = 0;
    float   best    = -std::numeric_limits<float>::infinity();
    bool    first   = true;
    for (uint32_t r = 0; r < tp_; ++r) {
        const float* p = host_logits_[r].data();
        for (uint32_t i = 0; i < vocab_local_; ++i) {
            if (first || p[i] > best) {
                best    = p[i];
                best_id = int32_t(r * vocab_local_ + i);
                first   = false;
            }
        }
    }
    const double inv_t = temperature > 0.0f ? 1.0 / double(temperature) : 1.0;
    double       sum   = 0.0;
    if (need_p || temperature > 0.0f) {
        for (uint32_t r = 0; r < tp_; ++r) {
            const float* p = host_logits_[r].data();
            for (uint32_t i = 0; i < vocab_local_; ++i) sum += std::exp((double(p[i]) - double(best)) * inv_t);
        }
    }
    int32_t id = best_id;
    if (temperature > 0.0f) {
        const double u      = double(splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
        const double target = u * sum;
        double       acc    = 0.0;
        bool         found  = false;
        for (uint32_t r = 0; r < tp_ && !found; ++r) {
            const float* p = host_logits_[r].data();
            for (uint32_t i = 0; i < vocab_local_; ++i) {
                acc += std::exp((double(p[i]) - double(best)) * inv_t);
                if (acc > target) {
                    id    = int32_t(r * vocab_local_ + i);
                    found = true;
                    break;
                }
            }
        }
    }
    *out_id = id;
    if (need_p || temperature > 0.0f) {
        const float lv = host_logits_[uint32_t(id) / vocab_local_][uint32_t(id) % vocab_local_];
        *out_p         = sum > 0.0 ? float(std::exp((double(lv) - double(best)) * inv_t) / sum) : 0.0f;
    } else {
        *out_p = 1.0f;
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
Status Qwen4MtpDrafter::ingest_rows(uint32_t slot, std::span<const int32_t> tokens, uint32_t pos0, uint32_t num_rows,
                                    const std::array<DeviceView, kQ4MaxTpRanks>& taps, uint32_t tap_row_offset) {
    if (slot >= num_slots_) return bad("ingest_rows: slot out of range");
    if (!g_.state_pool().slot_active(slot)) return bad("ingest_rows: slot is not active");
    if (num_rows == 0u) return Status::Ok();
    if (tokens.size() < num_rows) return bad("ingest_rows: fewer tokens than rows");
    if (!taps[0].valid()) return bad("ingest_rows: missing hidden-state taps");
    if (uint64_t(pos0) + num_rows > g_.options().max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "qwen4_mtp: ingest_rows past max_model_len");
    }
    const uint64_t cb = uint64_t(C_) * 2u;
    std::array<TapSrc, kQ4MaxTpRanks> src{};
    for (uint32_t r = 0; r < tp_; ++r) {
        if (r == 0u) src[0] = {taps[0], 0u};
        else if (taps[r].valid()) src[r] = {taps[r], r};
        else if (taps[0].dev_ptr == g_.hc_states(0).dev_ptr) src[r] = {g_.hc_states(r), r};
        else src[r] = {taps[0], 0u};
        if (src[r].view.size < (uint64_t(tap_row_offset) + num_rows) * cb) return bad("ingest_rows: taps too small");
    }
    SlotInfo& si = slots_[slot];
    ++stats_.ingests;

    if (opts_.catchup) {
        const bool     use_pending = si.pending_valid && !si.consumed && si.pending_pos + 1u == pos0;
        const uint32_t total       = (use_pending ? 1u : 0u) + (num_rows - 1u);
        const uint32_t first_pos   = use_pending ? pos0 - 1u : pos0;
        for (uint32_t done = 0; done < total;) {
            const uint32_t cnt = std::min(opts_.scratch_rows, total - done);
            // (no sync_all: ensure_capacity's page-table upload is same-stream ordered and synchronous)
            MTP_TRY(g_.state_pool().ensure_capacity(slot, first_pos + done + cnt));
            ids_.resize(cnt);
            for (uint32_t j = 0; j < cnt; ++j) ids_[j] = tokens[use_pending ? done + j : done + j + 1u];
            // hidden rows: [pending?] then tap rows
            const uint32_t pend_rows = (use_pending && done == 0u) ? 1u : 0u;
            const uint32_t tap_first = use_pending ? done + pend_rows - 1u : done;  // tap row of item (done + pend_rows)
            const uint32_t tap_cnt   = cnt - pend_rows;
            MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
                if (pend_rows != 0u) {
                    MTP_TRY(copy_rows_rank(r, rb_[r].hidden.view(uint64_t(slot) * cb, cb), r, rb_[r].hbuf.view(), cb));
                }
                if (tap_cnt != 0u) {
                    return copy_rows_rank(r, src[r].view.slice(uint64_t(tap_row_offset + tap_first) * cb, tap_cnt * cb),
                                          src[r].src_rank, rb_[r].hbuf.view(uint64_t(pend_rows) * cb, tap_cnt * cb),
                                          tap_cnt * cb);
                }
                return Status::Ok();
            }));
            MTP_TRY(run_rows(slot, first_pos + done, cnt, ids_, false, false));
            done += cnt;
        }
    }
    // The last committed row becomes the pending row (hidden stored on every rank).
    MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
        return copy_rows_rank(r, src[r].view.slice(uint64_t(tap_row_offset + num_rows - 1u) * cb, cb), src[r].src_rank,
                              rb_[r].hidden.view(uint64_t(slot) * cb, cb), cb);
    }));
    // Needed only when a peer copy read rank-0 taps (the next forward could overwrite them before the copy ran); same-rank
    // copies are ordered ahead of the next forward on their own stream.
    if (taps_cross_rank(src, tp_)) MTP_TRY(g_.sync_all());
    si.pending_valid = true;
    si.consumed      = false;
    si.pending_pos   = pos0 + num_rows - 1u;
    return Status::Ok();
}

Status Qwen4MtpDrafter::set_pending_hidden(uint32_t slot, uint32_t pos,
                                           const std::array<DeviceView, kQ4MaxTpRanks>& hidden_row) {
    if (slot >= num_slots_) return bad("set_pending_hidden: slot out of range");
    if (!hidden_row[0].valid()) return bad("set_pending_hidden: missing hidden row");
    const uint64_t cb = uint64_t(C_) * 2u;
    MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
        if (hidden_row[r].valid()) return copy_rows_rank(r, hidden_row[r], r, rb_[r].hidden.view(uint64_t(slot) * cb, cb), cb);
        return copy_rows_rank(r, hidden_row[0], 0u, rb_[r].hidden.view(uint64_t(slot) * cb, cb), cb);
    }));
    MTP_TRY(g_.sync_all());
    slots_[slot] = SlotInfo{true, false, pos};
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
Status Qwen4MtpDrafter::propose_tokens(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                       float temperature, uint64_t* rng_state, float confidence_cut,
                                       Qwen4MtpDraft* out) {
    if (out == nullptr || rng_state == nullptr) return bad("propose_tokens: null out / rng_state");
    *out = Qwen4MtpDraft{};
    if (slot >= num_slots_) return bad("propose_tokens: slot out of range");
    if (!g_.state_pool().slot_active(slot)) return bad("propose_tokens: slot is not active");
    if (k == 0u) return Status::Ok();
    k = std::min(k, max_k_);
    const SlotInfo si = slots_[slot];
    if (anchor_pos == 0u || !si.pending_valid || si.pending_pos + 1u != anchor_pos) {
        return bad("propose_tokens: no pending hidden state at anchor_pos - 1 (call ingest_rows first)");
    }
    const uint32_t max_len = g_.options().max_model_len;
    if (anchor_pos - 1u >= max_len) return Status::Err(ErrorCode::ContextOverflow, "qwen4_mtp: anchor past max_model_len");
    k = std::min(k, max_len - anchor_pos + 1u);  // last MTP position anchor_pos - 2 + k must stay < max_model_len
    if (k == 0u) return Status::Ok();

    const uint64_t cb = uint64_t(C_) * 2u;
    MTP_TRY(g_.state_pool().ensure_capacity(slot, anchor_pos - 1u + k));

    const bool need_p = confidence_cut > 0.0f;
    ++stats_.proposals;

    // Step 0: (pending hidden, anchor) at position anchor_pos - 1. FINAL write (real hidden + real token).
    MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
        return copy_rows_rank(r, rb_[r].hidden.view(uint64_t(slot) * cb, cb), r, rb_[r].hbuf.view(), cb);
    }));
    ids_.assign(1, anchor);
    MTP_TRY(run_rows(slot, anchor_pos - 1u, 1u, ids_, /*keep_chain=*/k > 1u, /*want_head=*/true));
    slots_[slot].consumed = true;

    int32_t tok = 0;
    float   p   = 1.0f;
    MTP_TRY(sample_row0(temperature, rng_state, &tok, &p, need_p));
    out->ids[0]   = tok;
    out->probs[0] = temperature > 0.0f ? p : 1.0f;
    out->num_draft = 1;
    float cum = p;

    Status chain_status = Status::Ok();
    bool   backed_up    = false;
    if (k > 1u) {
        // Steps >= 1 write speculative MTP KV: protect the QSA pending ring (shared backup buffer with
        // begin_verify, so the bracket stays inside this call).
        chain_status = g_.state_pool().backup_qsa_pending(slot);
        backed_up    = chain_status.ok();
    }
    for (uint32_t s = 1; s < k && chain_status.ok(); ++s) {
        chain_status = g_.for_each_rank([&](uint32_t r) -> Status {
            return g_.stream(r).copy_d2d_async(rb_[r].chain.view(0, cb), rb_[r].hbuf.view(0, cb), cb);
        });
        if (!chain_status.ok()) break;
        ids_.assign(1, tok);
        chain_status = run_rows(slot, anchor_pos - 1u + s, 1u, ids_, /*keep_chain=*/s + 1u < k, /*want_head=*/true);
        if (!chain_status.ok()) break;
        int32_t nt = 0;
        float   np = 1.0f;
        chain_status = sample_row0(temperature, rng_state, &nt, &np, need_p);
        if (!chain_status.ok()) break;
        cum *= np;
        if (need_p && cum < confidence_cut) break;  // cascade cut: drop this token
        out->ids[s]   = nt;
        out->probs[s] = temperature > 0.0f ? np : 1.0f;
        out->num_draft = s + 1u;
        tok = nt;
    }
    if (backed_up) {
        // Finalized MTP length is anchor_pos (positions <= anchor_pos - 1); everything after is speculative.
        const Status rs = g_.state_pool().repair_qsa_pending(slot, anchor_pos, anchor_pos);
        if (chain_status.ok()) chain_status = rs;
    }
    MTP_TRY(chain_status);
    stats_.drafted_tokens += out->num_draft;
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
Status Qwen4MtpDrafter::ingest(HipStream& /*stream*/, const DrafterIngest& in) {
    if (!in.slot.valid()) return bad("ingest: invalid slot");
    if (in.num_commit == 0u) return Status::Ok();
    if (in.tokens.size() < in.num_commit) return bad("ingest: tokens.size() < num_commit");
    if (in.tap_rows != 0u && uint64_t(in.tap_row_offset) + in.num_commit > in.tap_rows) {
        return bad("ingest: accepted rows exceed tap_rows");
    }
    const std::array<DeviceView, kQ4MaxTpRanks> taps{in.taps, DeviceView{}};
    return ingest_rows(in.slot.slot_index, in.tokens.first(in.num_commit), in.pos0, in.num_commit, taps,
                       in.tap_row_offset);
}

Status Qwen4MtpDrafter::propose(HipStream& /*stream*/, const DraftRequest& req, DraftProposal* out) {
    if (out == nullptr) return bad("propose: null out");
    *out = DraftProposal{};
    if (!req.slot.valid()) return bad("propose: invalid slot");
    const uint32_t k = std::min<uint32_t>({req.max_k == 0u ? max_k_ : req.max_k, max_k_, kMaxDraftTokens});
    uint64_t       rng = req.rng_seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t(req.anchor_pos) + 1u));
    Qwen4MtpDraft  d;
    MTP_TRY(propose_tokens(req.slot.slot_index, req.anchor_token, req.anchor_pos, k, req.temperature, &rng,
                           req.confidence_cut, &d));
    out->num_draft = d.num_draft;
    for (uint32_t i = 0; i < d.num_draft; ++i) {
        out->draft_ids[i]   = d.ids[i];
        out->draft_probs[i] = d.probs[i];
    }
    out->on_device = false;
    return Status::Ok();
}

void Qwen4MtpDrafter::on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) {
    note_verify(slot.slot_index, proposed, accepted);
}

void Qwen4MtpDrafter::note_verify(uint32_t /*slot*/, uint32_t /*proposed*/, uint32_t accepted) noexcept {
    // MTP KV is positional: nothing to undo here. The next ingest_rows() fixes the KV rows of accepted drafts
    // (chained steps wrote approximate entries) and replaces the pending row.
    stats_.accepted_tokens += accepted;
}

void Qwen4MtpDrafter::reset_slot(SlotHandle slot) {
    if (slot.valid() && slot.slot_index < num_slots_) slots_[slot.slot_index] = SlotInfo{};
}

void Qwen4MtpDrafter::rollback_slot(uint32_t slot, uint32_t committed_len) noexcept {
    if (slot < num_slots_ && slots_[slot].pending_valid && slots_[slot].pending_pos >= committed_len) {
        slots_[slot] = SlotInfo{};
    }
}

bool Qwen4MtpDrafter::has_pending(uint32_t slot) const noexcept {
    return slot < num_slots_ && slots_[slot].pending_valid;
}

// ===========================================================================================================
// Batched greedy drafting
// ===========================================================================================================

// The whole batched step: identical for every call with the same (n, ex). No staging, no sync, no host scalars: only
// fixed-address GPU work on rows [0, n) (this is what the paired HipGraph captures and replays).
Status Qwen4MtpDrafter::draft_body(uint32_t n, const Qwen4LayerExec& ex) {
    const uint64_t cb = uint64_t(C_) * 2u;
    MTP_TRY(pre_fc(n));
    MTP_TRY(g_.run_decoder_layer(/*mtp=*/true, 0u, ex));
    // pre-mixer residual of every row = the next chained step's hidden input (head below reads residual, never writes it)
    MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
        return g_.stream(r).copy_d2d_async(g_.residual(r).slice(0, uint64_t(n) * cb), rb_[r].chain.view(0, uint64_t(n) * cb),
                                           uint64_t(n) * cb);
    }));
    return g_.run_logits_head(/*mtp=*/true, std::span<const uint32_t>(rows_idx_.data(), n), 0u, /*rows_exact=*/true);
}

Status Qwen4MtpDrafter::draft_chunk(std::span<const Work> chunk, std::span<Qwen4MtpDraft> out) {
    const uint32_t n = uint32_t(chunk.size());
    if (n == 0u || n > std::min<uint32_t>(opts_.scratch_rows, kMtpBatchMax)) return bad("draft_chunk: bad chunk size");
    const uint64_t cb    = uint64_t(C_) * 2u;
    const uint32_t max_k = chunk[0].k;  // sorted by k descending
    cur_tok_.resize(n);
    nxt_tok_.resize(n);
    backed_up_.assign(n, 0u);
    for (uint32_t j = 0; j < n; ++j) cur_tok_[j] = chunk[j].anchor;

    Qwen4LayerExec ex;
    ex.recurrent      = true;
    ex.max_ctx_tokens = g_.options().max_model_len;  // slot-capacity QSA grid, sparse path: same body eager / captured
    ex.dense_attn     = false;

    Status   st = Status::Ok();
    uint32_t B  = n;
    for (uint32_t step = 0; step < max_k && st.ok(); ++step) {
        while (B > 1u && chunk[B - 1u].k <= step) --B;  // live rows stay the prefix [0, B)
        cu_.resize(B + 1u);
        for (uint32_t i = 0; i <= B; ++i) cu_[i] = int32_t(i);
        in_.assign(B, -1);
        out_.assign(B, -1);
        pos_.resize(B);
        slot_ids_.resize(B);
        ids_.resize(B);
        for (uint32_t j = 0; j < B; ++j) {
            pos_[j]      = int32_t(chunk[j].anchor_pos - 1u + step);
            slot_ids_[j] = int32_t(chunk[j].slot);
            ids_[j]      = cur_tok_[j];
        }
        // ---- staging (outside the graph body) ----
        st = stage_desc(g_, cu_, in_, out_, pos_, slot_ids_, ids_);
        if (!st.ok()) break;
        st = g_.for_each_rank([&](uint32_t r) -> Status {
            if (step == 0u) {  // (pending hidden, anchor): FINAL write at anchor_pos - 1
                for (uint32_t j = 0; j < B; ++j) {
                    MTP_TRY(copy_rows_rank(r, rb_[r].hidden.view(uint64_t(chunk[j].slot) * cb, cb), r,
                                           rb_[r].hbuf.view(uint64_t(j) * cb, cb), cb));
                }
                return Status::Ok();
            }
            return copy_rows_rank(r, rb_[r].chain.view(0, uint64_t(B) * cb), r, rb_[r].hbuf.view(0, uint64_t(B) * cb),
                                  uint64_t(B) * cb);
        });
        if (!st.ok()) break;
        // ---- one batched step: graph replay + device argmax ----
        ex.num_tokens = B;
        ex.num_seqs   = B;
        bool used     = false;
        st            = g_.run_mtp_draft_graphed(B, [&]() -> Status { return draft_body(B, ex); }, &used);
        if (!st.ok()) break;
        st = g_.argmax_logits_rows(B, std::span<int32_t>(nxt_tok_.data(), B));
        if (!st.ok()) break;
        stats_.mtp_rows += B;
        for (uint32_t j = 0; j < B; ++j) {
            Qwen4MtpDraft& o = out[chunk[j].idx];
            o.ids[step]      = nxt_tok_[j];
            o.probs[step]    = 1.0f;
            o.num_draft      = step + 1u;
            cur_tok_[j]      = nxt_tok_[j];
        }
        if (step == 0u) {
            for (uint32_t j = 0; j < n; ++j) slots_[chunk[j].slot].consumed = true;
            // Steps >= 1 write speculative MTP KV: protect the QSA pending ring (same bracket as propose_tokens: taken
            // after the final step-0 write, repaired below).
            for (uint32_t j = 0; j < n && st.ok(); ++j) {
                if (chunk[j].k > 1u) {
                    st            = g_.state_pool().backup_qsa_pending(chunk[j].slot);
                    backed_up_[j] = st.ok() ? 1u : 0u;
                }
            }
        }
    }
    for (uint32_t j = 0; j < n; ++j) {
        if (backed_up_[j] == 0u) continue;
        const Status rs = g_.state_pool().repair_qsa_pending(chunk[j].slot, chunk[j].anchor_pos, chunk[j].anchor_pos);
        if (st.ok()) st = rs;
    }
    return st;
}

Status Qwen4MtpDrafter::propose_batch(std::span<const Qwen4MtpBatchItem> items, std::span<Qwen4MtpDraft> out) {
    if (out.size() < items.size()) return bad("propose_batch: out smaller than items");
    for (size_t i = 0; i < items.size(); ++i) out[i] = Qwen4MtpDraft{};
    work_.clear();
    const uint32_t max_len = g_.options().max_model_len;
    const uint32_t vocab   = g_.config().vocab_size;
    for (size_t i = 0; i < items.size(); ++i) {
        const Qwen4MtpBatchItem& it = items[i];
        if (it.slot >= num_slots_ || !g_.state_pool().slot_active(it.slot)) {
            out[i].invalid = true;
            continue;
        }
        if (it.k == 0u) continue;
        const SlotInfo si = slots_[it.slot];
        if (it.anchor < 0 || uint32_t(it.anchor) >= vocab || it.anchor_pos == 0u || !si.pending_valid ||
            si.pending_pos + 1u != it.anchor_pos || it.anchor_pos - 1u >= max_len) {
            out[i].invalid = true;
            continue;
        }
        bool dup = false;
        for (const Work& w : work_) dup = dup || w.slot == it.slot;
        if (dup) {
            out[i].invalid = true;
            continue;
        }
        const uint32_t k = std::min({it.k, max_k_, max_len - it.anchor_pos + 1u});
        if (it.confidence_cut > 0.0f) {  // needs softmax probabilities: per-slot host path
            uint64_t      rng = 0;
            Qwen4MtpDraft d;
            if (propose_tokens(it.slot, it.anchor, it.anchor_pos, k, 0.0f, &rng, it.confidence_cut, &d).ok()) out[i] = d;
            else out[i].invalid = true;
            continue;
        }
        if (!g_.state_pool().ensure_capacity(it.slot, it.anchor_pos - 1u + k).ok()) {
            out[i].invalid = true;
            continue;
        }
        work_.push_back(Work{uint32_t(i), it.slot, it.anchor_pos, k, it.anchor});
        ++stats_.proposals;
    }
    // k descending (stable: ties keep the item order) => within a chunk the rows still live at any step are a prefix.
    std::stable_sort(work_.begin(), work_.end(), [](const Work& a, const Work& b) { return a.k > b.k; });
    const size_t cap = std::min<uint32_t>(opts_.scratch_rows, kMtpBatchMax);
    for (size_t off = 0; off < work_.size(); off += cap) {
        const size_t n = std::min(cap, work_.size() - off);
        MTP_TRY(draft_chunk(std::span<const Work>(work_.data() + off, n), out));
        for (size_t j = 0; j < n; ++j) stats_.drafted_tokens += out[work_[off + j].idx].num_draft;
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// Multi-sequence catch-up rows (no head): descriptor vectors + hbuf rows are laid out by the caller.
Status Qwen4MtpDrafter::run_multi(uint32_t n_seqs, uint32_t n_rows, uint32_t max_pos_plus1) {
    if (n_seqs == 0u || n_rows == 0u || n_rows > opts_.scratch_rows || cu_.size() != size_t(n_seqs) + 1u ||
        in_.size() != n_seqs || out_.size() != n_rows || pos_.size() != n_rows || slot_ids_.size() != n_rows ||
        ids_.size() != n_rows) {
        return bad("run_multi: inconsistent descriptor");
    }
    MTP_TRY(stage_desc(g_, cu_, in_, out_, pos_, slot_ids_, ids_));
    MTP_TRY(pre_fc(n_rows));
    Qwen4LayerExec ex;
    ex.num_tokens     = n_rows;
    ex.num_seqs       = n_seqs;
    ex.recurrent      = true;  // every segment <= kQ4MaxVerifyRows rows
    ex.max_ctx_tokens = max_pos_plus1;
    ex.dense_attn     = !g_.state_pool().config().qsa_enabled || ex.max_ctx_tokens <= kQ4QsaMaxSelected;
    MTP_TRY(g_.run_decoder_layer(/*mtp=*/true, 0u, ex));
    stats_.mtp_rows += n_rows;
    return Status::Ok();
}

Status Qwen4MtpDrafter::ingest_batch(std::span<const Qwen4MtpIngestItem> items,
                                     const std::array<DeviceView, kQ4MaxTpRanks>& taps, std::span<uint8_t> failed) {
    if (failed.size() < items.size()) return bad("ingest_batch: failed smaller than items");
    std::fill(failed.begin(), failed.begin() + std::ptrdiff_t(items.size()), uint8_t{0});
    if (items.empty()) return Status::Ok();
    if (!taps[0].valid()) {  // same rejection as ingest_rows
        std::fill(failed.begin(), failed.begin() + std::ptrdiff_t(items.size()), uint8_t{1});
        return Status::Ok();
    }
    const uint64_t cb = uint64_t(C_) * 2u;
    std::array<TapSrc, kQ4MaxTpRanks> src{};
    for (uint32_t r = 0; r < tp_; ++r) {
        if (r == 0u) src[0] = {taps[0], 0u};
        else if (taps[r].valid()) src[r] = {taps[r], r};
        else if (taps[0].dev_ptr == g_.hc_states(0).dev_ptr) src[r] = {g_.hc_states(r), r};
        else src[r] = {taps[0], 0u};
    }
    const uint32_t max_len = g_.options().max_model_len;
    // Peer-copied taps (rank 1 reading rank-0 buffers) may still be produced on rank 0's stream: drain first. Same-rank taps
    // (TP=1, or the TP=2 hc_states(r) alias on the hot decode path) are ordered on their own stream.
    const bool cross = taps_cross_rank(src, tp_);
    if (cross) MTP_TRY(g_.sync_all());

    // Validation (== ingest_rows) + per-item plan. Work reuse: idx = item, slot, anchor_pos = first MTP position of the
    // catch-up rows, k = catch-up row count (0: store pending only), anchor = 1 when the pending row leads the rows.
    work_.clear();
    for (size_t i = 0; i < items.size(); ++i) {
        const Qwen4MtpIngestItem& it = items[i];
        if (it.slot >= num_slots_ || !g_.state_pool().slot_active(it.slot)) {
            failed[i] = 1u;
            continue;
        }
        if (it.num_rows == 0u) continue;
        bool dup = false;
        for (const Work& w : work_) dup = dup || w.slot == it.slot;
        bool bad_taps = false;
        for (uint32_t r = 0; r < tp_; ++r) {
            bad_taps = bad_taps || src[r].view.size < (uint64_t(it.tap_row_offset) + it.num_rows) * cb;
        }
        if (dup || bad_taps || it.tokens.size() < it.num_rows || it.num_rows > kQ4MaxVerifyRows ||
            uint64_t(it.pos0) + it.num_rows > max_len) {
            failed[i] = 1u;
            continue;
        }
        const SlotInfo& si          = slots_[it.slot];
        const bool      use_pending = opts_.catchup && si.pending_valid && !si.consumed && si.pending_pos + 1u == it.pos0;
        const uint32_t  total       = opts_.catchup ? (use_pending ? 1u : 0u) + (it.num_rows - 1u) : 0u;
        const uint32_t  first_pos   = use_pending ? it.pos0 - 1u : it.pos0;
        if (total > opts_.scratch_rows ||
            (total != 0u && !g_.state_pool().ensure_capacity(it.slot, first_pos + total).ok())) {
            failed[i] = 1u;
            continue;
        }
        ++stats_.ingests;
        work_.push_back(Work{uint32_t(i), it.slot, first_pos, total, use_pending ? 1 : 0});
    }

    Status st = Status::Ok();
    // ---- catch-up: as few multi-sequence MTP forwards as fit scratch_rows / max_seqs_per_step ----
    const uint32_t max_seqs = g_.options().max_seqs_per_step;
    size_t         w        = 0;
    while (w < work_.size() && st.ok()) {
        cu_.assign(1u, 0);
        in_.clear();
        out_.clear();
        pos_.clear();
        slot_ids_.clear();
        ids_.clear();
        uint32_t rows = 0, seqs = 0, max_pp = 0;
        for (; w < work_.size(); ++w) {
            const Work& wk = work_[w];
            if (wk.k == 0u) continue;
            if (seqs >= max_seqs || rows + wk.k > opts_.scratch_rows) break;
            const Qwen4MtpIngestItem& it   = items[wk.idx];
            const uint32_t            pend = uint32_t(wk.anchor);
            const uint32_t            tapc = wk.k - pend;
            st = g_.for_each_rank([&](uint32_t r) -> Status {
                if (pend != 0u) {
                    MTP_TRY(copy_rows_rank(r, rb_[r].hidden.view(uint64_t(wk.slot) * cb, cb), r,
                                           rb_[r].hbuf.view(uint64_t(rows) * cb, cb), cb));
                }
                if (tapc == 0u) return Status::Ok();
                return copy_rows_rank(r, src[r].view.slice(uint64_t(it.tap_row_offset) * cb, uint64_t(tapc) * cb),
                                      src[r].src_rank, rb_[r].hbuf.view(uint64_t(rows + pend) * cb, uint64_t(tapc) * cb),
                                      uint64_t(tapc) * cb);
            });
            if (!st.ok()) break;
            for (uint32_t j = 0; j < wk.k; ++j) {
                ids_.push_back(it.tokens[pend != 0u ? j : j + 1u]);
                pos_.push_back(int32_t(wk.anchor_pos + j));
                slot_ids_.push_back(int32_t(wk.slot));
                out_.push_back(-1);
            }
            in_.push_back(-1);
            rows += wk.k;
            ++seqs;
            cu_.push_back(int32_t(rows));
            max_pp = std::max(max_pp, wk.anchor_pos + wk.k);
        }
        if (!st.ok() || seqs == 0u) break;
        st = run_multi(seqs, rows, max_pp);
    }
    // ---- pending store (the last committed row of every item) ----
    if (st.ok()) {
        st = g_.for_each_rank([&](uint32_t r) -> Status {
            for (const Work& wk : work_) {
                const Qwen4MtpIngestItem& it = items[wk.idx];
                MTP_TRY(copy_rows_rank(r, src[r].view.slice(uint64_t(it.tap_row_offset + it.num_rows - 1u) * cb, cb),
                                       src[r].src_rank, rb_[r].hidden.view(uint64_t(wk.slot) * cb, cb), cb));
            }
            return Status::Ok();
        });
    }
    if (st.ok() && cross) st = g_.sync_all();
    if (!st.ok()) {
        for (const Work& wk : work_) failed[wk.idx] = 1u;
        return st;
    }
    for (const Work& wk : work_) {
        const Qwen4MtpIngestItem& it = items[wk.idx];
        slots_[wk.slot]              = SlotInfo{true, false, it.pos0 + it.num_rows - 1u};
    }
    return Status::Ok();
}

// Captures the paired draft-step graph of every B in [1, Bmax] with dummy rows (slot = pos = -1: no KV / QSA / pending
// state touched; the prewarm steps are not served traffic).
Status Qwen4MtpDrafter::prewarm_draft_graphs() {
    if (!g_.options().use_hip_graphs) return Status::Ok();
    const uint32_t bmax = std::min<uint32_t>({opts_.scratch_rows, kMtpBatchMax, g_.options().max_seqs_per_step, kQ4GraphMaxRows});
    const uint32_t warm = std::max<uint32_t>(1u, g_.options().graph_warmup_steps);
    const uint64_t cb   = uint64_t(C_) * 2u;
    Qwen4Graph::DummyRowsScope scope(g_);
    for (uint32_t B = 1; B <= bmax; ++B) {
        std::vector<int32_t> cu(B + 1u), in(B, -1), out(B, -1), pos(B, -1), slot(B, -1), ids(B, 0);
        for (uint32_t i = 0; i <= B; ++i) cu[i] = int32_t(i);
        Qwen4LayerExec ex;
        ex.num_tokens     = B;
        ex.num_seqs       = B;
        ex.recurrent      = true;
        ex.max_ctx_tokens = g_.options().max_model_len;
        ex.dense_attn     = false;
        for (uint32_t iter = 0; iter < warm + 2u; ++iter) {  // `warm` eager runs, then capture + replay
            MTP_TRY(stage_desc(g_, cu, in, out, pos, slot, ids));
            MTP_TRY(g_.for_each_rank([&](uint32_t r) -> Status {
                return g_.stream(r).memset_async(rb_[r].hbuf.view(0, uint64_t(B) * cb), 0u, uint64_t(B) * cb);
            }));
            bool used = false;
            MTP_TRY(g_.run_mtp_draft_graphed(B, [&]() -> Status { return draft_body(B, ex); }, &used));
            if (used) break;
        }
    }
    return g_.sync_all();
}

Status Qwen4MtpDrafter::prewarm_graphs(IStatePool& /*pool*/) { return prewarm_draft_graphs(); }

Status Qwen4MtpDrafter::export_slot_pending(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                            std::vector<uint8_t>* out, bool* out_valid, bool* out_consumed,
                                            uint32_t* out_pos) const {
    if (out == nullptr || out_valid == nullptr || out_consumed == nullptr || out_pos == nullptr) {
        return bad("export_slot_pending: null output");
    }
    if (slot >= slots_.size()) return bad("export_slot_pending: slot out of range");
    if (rank >= rb_.size()) return bad("export_slot_pending: rank out of range");
    const SlotInfo& si = slots_[slot];
    *out_valid    = si.pending_valid;
    *out_consumed = si.consumed;
    *out_pos      = si.pending_pos;
    out->clear();
    if (!si.pending_valid) return Status::Ok();
    const uint64_t cb = pending_row_bytes();
    if (!stage.valid() || stage.size() < cb) return bad("export_slot_pending: pinned stage too small");
    MTP_TRY(g_.device(rank).set_current());
    HipStream& st = g_.stream(rank);
    MTP_TRY(st.download_async(rb_[rank].hidden.view(uint64_t(slot) * cb, cb), stage.view(0, cb), cb));
    MTP_TRY(st.synchronize());
    const auto* p = static_cast<const uint8_t*>(stage.host_ptr());
    out->insert(out->end(), p, p + cb);
    return Status::Ok();
}

Status Qwen4MtpDrafter::import_slot_pending(uint32_t slot, uint32_t rank, const PinnedBuffer& stage,
                                            std::span<const uint8_t> bytes, bool valid, bool consumed, uint32_t pos) {
    if (slot >= slots_.size()) return bad("import_slot_pending: slot out of range");
    if (rank >= rb_.size()) return bad("import_slot_pending: rank out of range");
    if (!valid) {
        slots_[slot] = SlotInfo{};
        return Status::Ok();
    }
    const uint64_t cb = pending_row_bytes();
    if (bytes.size() != cb) return bad("import_slot_pending: payload size mismatch");
    if (!stage.valid() || stage.size() < cb) return bad("import_slot_pending: pinned stage too small");
    MTP_TRY(g_.device(rank).set_current());
    HipStream& st = g_.stream(rank);
    std::memcpy(stage.host_ptr(), bytes.data(), cb);
    MTP_TRY(st.upload_async(stage.view(0, cb), rb_[rank].hidden.view(uint64_t(slot) * cb, cb), cb));
    MTP_TRY(st.synchronize());
    if (rank + 1u == rb_.size()) {
        slots_[slot] = SlotInfo{true, consumed, pos};
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
