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
#include "qwen4/weights_fitq.hpp"
#include "qwen4/weights_qwen4.hpp"

#include "fitq_head_screen.hpp"
#include "fitq_launchers.hpp"
#include "fitq_wmma_tiles.hpp"
#include "p2p_allreduce.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_state.hpp"

#include <array>
#include <atomic>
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
    bool        no_head_screen        = true;    // true (default): never build the per-rank NVFP4 lm_head HeadScreen
    bool        no_fitq_head_screen   = false;   // false (default): build the exact FITQ Plain8 lm_head HeadScreen
    uint32_t    graph_warmup_steps    = 1;       // eager executions of a graph shape before it is captured
    uint32_t    p2p_blocks            = 8;       // AllReduce blocks; 0 = k_p2p::kP2PDefaultBlocks (32)
    uint64_t    p2p_spin_limit        = 0;       // 0 = spin forever (production); tests should bound it
    uint64_t    pinned_cap_bytes      = kDefaultPinnedCapBytes; // TOTAL across ranks (split evenly per device)
    uint64_t    loader_staging_bytes  = 128ULL << 20;          // per rank, released after load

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
    Qwen4FitqLinear f_gdn_qkv, f_gdn_z, f_gdn_a, f_gdn_b, f_gdn_out;
    Qwen4FitqLinear f_q, f_k, f_v, f_o, f_idx_qk;
    const Qwen4FitqMoeLayer* fitq_moe = nullptr;
};

struct Qwen4RankViews {
    DeviceView embed_tokens;                     // BF16 [V, H] (replicated); empty on FITQ
    DeviceView lm_head;                          // BF16 [V / tp, H] (vocab-parallel); empty on FITQ
    FitqInt8RowTable f_embed;                    // FITQ `int8row` [V, H] (replicated)
    Qwen4FitqLinear  f_lm_head;                  // FITQ `plain8` [V / tp, H]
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
    uint64_t graph_captures         = 0;
    uint64_t graph_capture_failures = 0;
    uint64_t mtp_steps_graph        = 0;  // batched MTP draft steps replayed from (paired) HipGraphs (served only)
    uint64_t mtp_steps_eager        = 0;  // batched MTP draft steps executed eagerly (served only)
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
    // true : stage_batch gathers embed_tokens[token_ids] into embed_rows(r) (one kernel per rank; MTP drafter).
    // false: ids ride the descriptor blob only; enter_residual fuses gather + hc_enter into one kernel.
    bool gather_embed = true;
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
    // out_bf16[0:n] = embed_tokens[token_ids[0:n]] on rank 0 (FITQ `int8row` lookup / BF16 gather). token_ids I32 [n]
    // device view (ids must be < vocab), out BF16 [n, H].
    Status embed_tokens_rank0(const DeviceView& token_ids_i32, const DeviceView& out_bf16, uint32_t n);
    // logits_shard(r)[0:n] = hidden @ lm_head_r^T (F32, vocab-parallel) for every rank. `hidden_bf16_rank0` is BF16 [n, H]
    // on rank 0 (already final-normed by the caller); with tp == 2 it is copied to rank 1 (P2P) first. n <= logits_rows.
    // Overwrites the target logits shards: do not interleave with forward_tokens() / greedy(). `out_logits_shards`
    // (optional) receives logits_shard(r) per rank. With tp == 2 rank 0's compute stream is synchronized once before the
    // P2P copy (rank 1's stream then orders everything after it); the lm_head GEMVs themselves stay async (call
    // sync_all() before reading the shards). Not graph-capturable (eager only).
    Status project_lm_head_f32(const DeviceView& hidden_bf16_rank0, uint32_t n,
                               std::array<DeviceView, kQ4MaxTpRanks>* out_logits_shards, bool exact = true);
    bool fitq_head_screen_top16_ready() const noexcept { return cfg_.is_fitq && fitq_hs_on_; }
    // Fast 4-bit WMMA Top-16 + exact Plain8 top-64 rescore directly into per-rank caller buffers (`[k, 16]`).
    // HipGraph-capturable when `tp == 1`; copies `hidden_bf16_rank0` over P2P when `tp == 2`.
    Status project_lm_head_top16_fitq(const DeviceView& hidden_bf16_rank0, uint32_t k,
                                      std::array<DeviceView, kQ4MaxTpRanks> out_ids,
                                      std::array<DeviceView, kQ4MaxTpRanks> out_vals);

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
        return (hs_on_ || fitq_hs_on_) && head_exact && n >= 1u && n <= 16u;
    }
    // y[m, n] = x[m, k] @ w[n, k]^T on rank r's compute stream. `rows_exact` (and k % 8 == 0) dispatches an
    // exact, per-row-independent-of-m kernel (decode / verify / MTP parity): the BF16 WMMA twin when k % 64 == 0
    // and `allow_wmma`, else the IEEE-strict SIMT `launch_dense_gemv_bf16`; otherwise hipBLASLt.
    // `allow_wmma = false` pins the SIMT reduction order (lm_head: must match the HeadScreen exact rescore).
    Status linear_bf16(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& y, uint32_t m,
                       uint32_t n, uint32_t k, bool f32_out, bool rows_exact, bool allow_wmma = true);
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
        // persistent
        DeviceView x_embed, h, x, inj, hc_ws, dense_sk_ws, y_part, y, hc_states, h_gather, x_final, logits;
    DeviceView tok_ids;                                    // I32 [max_T] view into `blob` (token ids section)
    // exact NVFP4 lm_head HeadScreen (built at startup when eligible) + on-device argmax outputs
    DeviceView hs_nv, hs_scales, hs_gs, hs_beta, hs_abits, hs_ws;
    // exact FITQ Plain8 lm_head HeadScreen (group-32 4-bit + optional 2-bit screening tables + workspace)
    DeviceView fhs_q4, fhs_gscale, fhs_beta, fhs_q2, fhs_beta2, fhs_ws;
    DeviceView am_ids, am_vals;                            // I32 / F32 [logits_rows]
        // FITQ dense scratch (carved only when cfg.is_fitq; rows = max(max_tokens, logits_rows)):
        //   fitq_a_i8 I8 [rows, fitq_max_k_] | fitq_amax F32 [rows] | fitq_suma I32 [rows] | fitq_splitk I32 (fixed)
        DeviceView fitq_a_i8, fitq_amax, fitq_suma, fitq_splitk;
        // FITQ routed-MoE scratch (MoE union; carved only when cfg.is_fitq; P = max_tokens * topk pairs):
        //   mid_bf16 BF16 [P, I] | mid_i8 I8 [P, I] | mid_amax F32 [P] | mid_suma I32 [P]
        //   a_sorted I8 [P, H] | amax_sorted F32 [P] | suma_sorted I32 [P] | wts_sorted F32 [P]
        //   pair_pos I32 [P] | src_pair I32 [P] | exp_cnt I32 [E] | exp_off I32 [E+1]
        //   ypair BF16 [P, H] | moe_splitk I32 (fixed, SIMT split-K w2 + combine, T <= 5)
        DeviceView fitq_moe_mid_bf16, fitq_moe_mid_i8, fitq_moe_mid_amax, fitq_moe_mid_suma;
        DeviceView fitq_moe_a_sorted, fitq_moe_amax_sorted, fitq_moe_suma_sorted, fitq_moe_wts_sorted;
        DeviceView fitq_moe_pair_pos, fitq_moe_src_pair, fitq_moe_exp_cnt, fitq_moe_exp_off;
        DeviceView fitq_moe_ypair, fitq_moe_splitk;
        DeviceView ple_all;                        // [num_ple_layers] tables packed at q4_align256(T * ple_bpt_) stride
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
        std::array<PinnedBuffer, 2> pin_ple_all;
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
        bool           greedy_hs      = false;  // logits head runs the exact HeadScreen (argmax ids/vals, no logits)
        bool           allow_hook     = false;
        const Qwen4LayerHookFn* hook  = nullptr;
    };

    Qwen4Graph() = default;

    Status init_devices(std::span<HipDevice* const> devices);
    Status init_weights();
    Status init_weights_fitq();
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
                       bool out_is_f32, bool rows_exact, bool reuse_quant = false);
    const k_p2p::P2PAllReduceState& p2p_state(uint32_t r, uint64_t num_elems) const noexcept;
    // FITQ int8row lookup of `T` staged token ids (ws_[r].tok_ids) into ws_[r].x_embed [T, H] BF16.
    Status fitq_embed_lookup(uint32_t r, uint32_t T);
    Status fitq_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out);
    Status fitq_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4FitqLinear* out);
    Status head_rank(uint32_t r, bool mtp, std::span<const uint32_t> rows, uint32_t row_offset, bool rows_exact,
                     bool greedy_hs, bool hc_rows_exact);
    Status build_head_screen(uint32_t r);
    Status build_hc_i8(uint32_t r);
    void   start_ple_pool();
    void   stop_ple_pool() noexcept;
    void   ple_parallel_tables(uint32_t num_tables, const std::function<void(uint32_t)>& fn);
    Status mark_poisoned(Status s);

    // ---- members (declaration order == reverse destruction order: devices outlive everything) ----
    std::vector<std::unique_ptr<HipDevice>> owned_devices_;
    std::vector<HipDevice*>                 devices_;
    Qwen4GraphOptions                       opts_;
    Qwen4Config                             cfg_;
    std::vector<Qwen4DeviceWeights>         weights_;     // safetensors checkpoints
    std::vector<Qwen4FitqDeviceWeights>     fitq_;        // FITQ checkpoints (owns the slabs every FITQ view points into)
    std::vector<std::vector<DeviceBuffer>>  converted_;   // per rank: F32 -> BF16 converted small tensors
    std::vector<DeviceBuffer>               hc_i8_slabs_; // per rank: INT8 shadow weights + scales for mHC Class X
    std::vector<Qwen4RankViews>             views_;
    // One per PLE layer; FITQ tables come from the process-wide cache so DP=2 replicas share ONE host allocation.
    std::vector<std::shared_ptr<const PleHostTables>> ple_tables_;
    std::vector<k_p2p::P2PAllReduceState>   ar_;
    std::vector<k_p2p::P2PAllReduceState>   ar_tiny_;
    std::vector<k_p2p::P2PAllReduceState>   ar_large_;
    std::vector<RankWs>                     ws_;
    // DFlash2 taps (rank 0): [max_tokens, num_taps * H] BF16 + [max_tokens, H] BF16 scratch (FinalHc / last-layer tail)
    std::unique_ptr<DeviceArena>            dflash_arena_;
    DeviceView                              dflash_taps_, dflash_tmp_;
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
    uint32_t fitq_max_k_ = 0;              // FITQ: max K (cols) over every quantized matrix (>= H)
    uint32_t moe_topk_ = 0, moe_inter_local_ = 0, shared_inter_local_ = 0;
    uint32_t blob_cu_ = 0, blob_in_ = 0, blob_out_ = 0, blob_pos_ = 0, blob_slot_ = 0, blob_tok_ = 0, blob_ints_ = 0;
    bool     hs_on_        = false;  // per-rank NVFP4 lm_head HeadScreen buffers built (greedy fast path)
    bool     fitq_hs_on_   = false;  // per-rank FITQ Plain8 lm_head HeadScreen buffers built (greedy fast path)
    std::atomic<bool> runtime_hs_{true};  // runtime A/B switch (magneto-bench --abba): false => no greedy HeadScreen
    bool     last_hs_      = false;  // the last forward wrote am_ids/am_vals (HeadScreen) instead of logits
    bool     embed_fused_  = false;  // last stage_batch shipped ids only: enter_residual gathers + enters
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
    struct PleTokCtx {
        int32_t    tok = 0;
        PleContext ctx{};
    };
    std::vector<PleTokCtx>     ple_tok_ctx_;
    uint32_t                   ple_pin_idx_ = 0u;
    std::vector<std::thread>   ple_workers_;
    std::mutex                 ple_mu_;
    std::condition_variable    ple_cv_work_;
    std::condition_variable    ple_cv_done_;
    uint64_t                   ple_gen_         = 0u;
    bool                       ple_stop_        = false;
    std::atomic<uint32_t>      ple_next_idx_{0u};
    uint32_t                   ple_total_tasks_ = 0u;
    uint32_t                   ple_active_      = 0u;
    const std::function<void(uint32_t)>* ple_fn_ = nullptr;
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
