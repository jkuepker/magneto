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
#include "qwen4/weights_qwen4.hpp"

#include "p2p_allreduce.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_state.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace magneto::qwen4 {

inline constexpr uint32_t kQ4RecurrentMaxSegment = 8;  // per-sequence rows that take the exact recurrent path
inline constexpr uint32_t kQ4GraphMaxRows        = 16; // largest captured step (decode R / batched B / verify)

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
    uint32_t    spec_rows             = 0;       // K extra recurrent versions (MTP K <= 3); 0 = spec off
    bool        enable_snapshots      = true;
    bool        use_hip_graphs        = true;
    uint32_t    graph_warmup_steps    = 1;       // eager executions of a graph shape before it is captured
    uint32_t    p2p_blocks            = 0;       // 0 = k_p2p::kP2PDefaultBlocks
    uint64_t    p2p_spin_limit        = 0;       // 0 = spin forever (production); tests should bound it
    uint64_t    pinned_cap_bytes      = kDefaultPinnedCapBytes; // TOTAL across ranks (split evenly per device)
    uint64_t    loader_staging_bytes  = 128ULL << 20;          // per rank, released after load

    static Qwen4GraphOptions from_engine(const EngineConfig& e);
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
    MoeFp8Experts   experts;
    MoeSharedExpert shared;
};

struct Qwen4RankViews {
    DeviceView embed_tokens;                     // BF16 [V, H] (replicated)
    DeviceView lm_head;                          // BF16 [V / tp, H] (vocab-parallel)
    HcWeights  final_hc;                         // model.language_model.hyper_connection_mixer
    std::vector<Qwen4LayerViews> layers;         // num_hidden_layers
    // MTP (qwen4_mtp, Slice D2b)
    std::vector<Qwen4LayerViews> mtp_layers;
    HcWeights  mtp_final_hc;
    DeviceView mtp_pre_fc_norm_embedding, mtp_fc_embedding, mtp_pre_fc_norm_hidden, mtp_fc_hidden;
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
    Qwen4HostLogitsFn host_logits;             // offline only: full-vocab F32 per requested row (no row cap)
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
    uint64_t graph_captures         = 0;
    uint64_t graph_capture_failures = 0;
    uint64_t workspace_bytes_per_rank = 0;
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
};

// Shape of one staged step for the layer / head building blocks.
struct Qwen4LayerExec {
    uint32_t num_tokens     = 0;
    uint32_t num_seqs       = 0;
    bool     recurrent      = true;   // exact recurrent GDN step (every segment <= 8 rows) vs chunk-64 prefill
    uint32_t max_ctx_tokens = 0;      // upper bound on (pos + 1) over the batch (QSA grid sizing)
    bool     dense_attn     = false;  // all contexts <= 2051 (or no indexer): exact dense attention entry point
    uint32_t hook_layer_base = 0;     // unused by kernels; reserved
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
        return r < ar_.size() ? &ar_[r] : nullptr;
    }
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

    // ---------------- building blocks (qwen4_mtp, Slice D2b) ----------------
    // All run on EVERY rank, interleaved, async on the rank compute streams; call sync_all() to wait.
    // Uploads the batch descriptor (and embedding rows of `d.token_ids` into embed_rows(r)) on every rank.
    Status stage_batch(const Qwen4BatchDesc& d);
    // residual(r)[0:T] = hc_enter(embed_rows(r)[0:T]).
    Status enter_residual(uint32_t num_tokens);
    // Full decoder layer (PLE if any, mixer + AllReduce + hc_write, MoE + AllReduce + hc_write) on residual(r).
    Status run_decoder_layer(bool mtp, uint32_t index, const Qwen4LayerExec& ex);
    // logits_shard(r)[row_offset + i] = lm_head(hc_mixer(residual(r)[rows[i]])) for i < rows.size()
    // (rows.size() <= logits_rows - row_offset). `mtp` selects the MTP hyper_connection_mixer.
    // `rows_exact` forces the exact SIMT dense GEMV for the lm_head (also forced for mtp / a single row).
    Status run_logits_head(bool mtp, std::span<const uint32_t> rows, uint32_t row_offset, bool rows_exact);
    // y[m, n] = x[m, k] @ w[n, k]^T on rank r's compute stream. `rows_exact` (and k % 8 == 0) dispatches the
    // IEEE-strict SIMT `launch_dense_gemv_bf16` (per-row result independent of m: decode / verify / MTP parity);
    // otherwise hipBLASLt. `f32_out` selects F32 vs BF16 output.
    Status linear_bf16(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& y, uint32_t m,
                       uint32_t n, uint32_t k, bool f32_out, bool rows_exact);
    // One TP AllReduce on rank r (caller interleaves ranks): out_bf16 = bf16(in0_f32 + in1_f32).
    Status allreduce_f32_to_bf16(uint32_t r, const DeviceView& in_f32, const DeviceView& out_bf16, uint32_t num_tokens);
    Status sync_all();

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
        // persistent
        DeviceView x_embed, h, x, inj, hc_ws, y_part, y, hc_states, h_gather, x_final, logits;
        std::vector<DeviceView> ple_fp8;          // per PLE table [max_T, bytes_per_token] U8
        // union scratch: PLE
        DeviceView p_e, p_k, p_v, p_gv, p_ws;
        // union scratch: GDN
        DeviceView g_qkv, g_z, g_a, g_b, g_q, g_k, g_v, g_beta, g_g, g_ws, g_o, g_on;
        // union scratch: GQA + QSA
        DeviceView a_qg, a_k, a_v, a_iqk, a_q, a_gate, a_out, a_iq, a_ik, a_scores, a_sel_idx, a_sel_cnt;
        // union scratch: MoE
        DeviceView m_logits, m_ids, m_w, m_routed, m_routed_ws, m_shared_ws;
        // pinned staging
        PinnedBuffer pin_blob;
        std::vector<PinnedBuffer> pin_ple;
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
        Qwen4LayerExec ex;
        bool           want_hc_states = false;
        bool           allow_hook     = false;
        const Qwen4LayerHookFn* hook  = nullptr;
    };

    Qwen4Graph() = default;

    Status init_devices(std::span<HipDevice* const> devices);
    Status init_weights();
    Status resolve_views(uint32_t r);
    Status resolve_layer(uint32_t r, const std::string& prefix, uint32_t layer, bool full, bool mtp,
                         Qwen4LayerViews* out);
    Status bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out);
    Status init_p2p();
    Status carve_workspace(uint32_t r, DeviceView base, uint64_t* out_bytes);
    Status init_workspaces();
    Status init_state_pool();

    Status validate_request(const Qwen4ForwardRequest& req);
    Status stage_sub_batch(const Qwen4ForwardRequest& req, std::span<const Segment> segs, uint32_t T);
    Status run_body(const BodyParams& bp, std::span<const uint32_t> logit_rows, uint32_t logit_offset);
    Status run_host_logits(const Qwen4ForwardRequest& req, uint32_t T, bool rows_exact);
    Status execute_sub_batch(const Qwen4ForwardRequest& req, const BodyParams& bp, bool graph_ok, GraphMode mode,
                             std::span<const uint32_t> logit_rows, uint32_t logit_offset, bool* used_graph);

    Status phase_ple(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    Status phase_mixer(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    Status phase_moe(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex);
    Status head_rank(uint32_t r, bool mtp, std::span<const uint32_t> rows, uint32_t row_offset, bool rows_exact);
    Status mark_poisoned(Status s);

    // ---- members (declaration order == reverse destruction order: devices outlive everything) ----
    std::vector<std::unique_ptr<HipDevice>> owned_devices_;
    std::vector<HipDevice*>                 devices_;
    Qwen4GraphOptions                       opts_;
    Qwen4Config                             cfg_;
    std::vector<Qwen4DeviceWeights>         weights_;
    std::vector<std::vector<DeviceBuffer>>  converted_;   // per rank: F32 -> BF16 converted small tensors
    std::vector<Qwen4RankViews>             views_;
    std::vector<std::unique_ptr<PleHostTables>> ple_tables_;
    std::vector<k_p2p::P2PAllReduceState>   ar_;
    std::vector<RankWs>                     ws_;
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
    uint32_t moe_topk_ = 0, moe_inter_local_ = 0, shared_inter_local_ = 0;
    uint32_t blob_cu_ = 0, blob_in_ = 0, blob_out_ = 0, blob_pos_ = 0, blob_slot_ = 0, blob_ints_ = 0;
    uint64_t workspace_bytes_ = 0;
    std::array<uint64_t, kQ4MaxTpRanks> weight_bytes_{};
    bool     poisoned_ = false;

    // host scratch (capacity reserved in create(); never grows on the hot path)
    std::vector<Segment>       segs_;
    std::vector<uint32_t>      tok_seq_, tok_off_;
    std::vector<uint32_t>      sub_logit_rows_;   // token rows (within the sub-batch) that produce logits
    std::vector<Qwen4LogitRow> result_rows_;
    std::vector<Qwen4LogitRow> sub_row_ids_;
    std::vector<PleContext>    seq_ctx_;
    std::vector<std::array<int32_t, kQ4MaxVerifyRows>> seq_vrec_;
    std::vector<int32_t>       embed_ids_;
    std::array<std::vector<float>, kQ4MaxTpRanks> host_logits_{};
    std::vector<float>         row_scratch_;
    std::vector<int32_t>       idx_scratch_;
    uint32_t                   host_rows_valid_ = 0;
    uint32_t                   last_rows_       = 0;
    Qwen4GraphMetrics          m_;
};

} // namespace magneto::qwen4
