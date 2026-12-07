#pragma once

// models/qwen4/src/qwen4_dflash.hpp — Qwen4 DFlash2 block-diffusion drafter (FITQ 6.00bpw, Slice F3c).
//
// PURE C++20 (ZERO <hip/...>, ZERO inkling2 includes). Loads `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq`
// (`meta.drafter.target.model_type == "qwen4_moe"`) onto RANK 0 only and drives it through the `Qwen4Graph`
// rank-0 helpers (`dflash_taps_rank0`, `embed_tokens_rank0`, `project_lm_head_f32`). Everything (weights, KV rings,
// workspaces, host scratch, pinned staging) is allocated in `create()`; propose / ingest allocate nothing.
//
// Drafter geometry (from the `.fitq` header, `meta.drafter.source.config`): 5 layers, H = 2048, 16 q heads,
// 2 kv heads (GQA-8), head_dim 128, I = 6144, NeoX RoPE theta 1e7, grouped dynamic conv (kernel 2, group 16),
// block_size 8, candidate selector (rank 256, top-16, codebooks [V, 256]).
//
// Flow:
//   ingest_rows : taps [n, num_taps * H] -> fc (t6) -> hidden_norm -> per layer {k_proj, v_proj (t6) -> k_norm ->
//                 NeoX RoPE -> ring write at positions pos0.. }.  (async on rank 0's compute stream)
//   propose     : block [anchor, mask x (B - 1)] at positions anchor_pos.. -> 5 layers (the block's own KV is written
//                 into the ring at [anchor_pos, anchor_pos + B) and attended non-causally together with the
//                 window [anchor_pos - 2047, anchor_pos)) -> final norm -> target lm_head (all TP ranks) -> per-rank
//                 top-16 -> host merge -> candidate_selector. Synchronous (ONE `download_sync` of the packed
//                 `[nk | ids | probs]` output block). `run_block` replays as a single-device HipGraph on rank 0's
//                 stream; the per-step scalars (anchor_pos, block ids) live in a fixed-address device
//                 `DFlashStepParamsDev` + ids block refreshed by ONE async H2D before the launch (eager uses the very
//                 same device params, so graph == eager bit for bit).
//                   * TP == 1, output_multiplier == 1, T == 0 (greedy): the ENTIRE proposal (block body + selector
//                     projection + lm_head + top-16 + candidate_selector) is ONE HipGraph keyed by (slot, attn splits,
//                     pack_k, ignore_eos, quantized confidence cut, full = 1): every baked kernel argument is invariant
//                     across replays (anchor_pos / rng key are unused by the greedy selector).
//                   * TP == 2 / T > 0: only the block body (embed .. final norm) is graphed (full = 0); lm_head /
//                     top-16 / selector stay eager.
//
// KV ring: `kKvRingCap = 2112 = 2048 + 64` slots per (slot, layer, k|v), position p lives at ring slot p % 2112.
// A plain 2048 ring would be corrupted by the block's own speculative writes (position anchor_pos + j would overwrite
// in-window context anchor_pos + j - 2048 + ...), so the ring carries 64 rows of slack. Because speculative block rows
// are always at >= anchor_pos and the next ingest rewrites them, rollback is a pure `kv_len` clamp.

#include "magneto/fitq.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/spec.hpp"
#include "magneto/types.hpp"

#include "qwen4_graph.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace magneto::qwen4 {

// Parsed `meta.drafter.source.config` (+ `dflash_config`) of the drafter `.fitq`.
struct Qwen4DFlashConfig {
    uint32_t hidden_size       = 2048;
    uint32_t num_layers        = 5;
    uint32_t num_q_heads       = 16;
    uint32_t num_kv_heads      = 2;
    uint32_t head_dim          = 128;
    uint32_t intermediate_size = 6144;
    uint32_t vocab_size        = 248320;
    uint32_t sliding_window    = 2048;
    float    rms_norm_eps      = 1e-6f;
    float    rope_theta        = 1.0e7f;
    uint32_t block_size        = 8;
    uint32_t mask_token_id     = 248077;
    uint32_t conv_kernel_size  = 2;
    uint32_t conv_group_size   = 16;
    uint32_t selector_rank     = 256;
    uint32_t selector_top_k    = 16;
    float    output_multiplier = 1.0f;
    float    softcap           = 0.0f;   // final_logit_softcapping; <= 0 => none (null in the checkpoint)
    bool     is_causal         = false;  // block attention causal mask (`"is_causal": true` in Qwen4 DFlash2)
    uint32_t num_taps          = 0;      // == target_layer_ids.size()
    std::array<uint32_t, kQ4DFlashMaxTaps> target_layer_ids{};  // e.g. {19, 23, 27, 31, 35}
};

// Reads ONLY the `.fitq` canonical JSON header (no VRAM, no payload): lets `Qwen4Engine` learn
// `target_layer_ids` BEFORE it creates the `Qwen4Graph` (`Qwen4GraphOptions::dflash_tap_layers`).
// `path` is the `.fitq` file or a directory containing exactly one `*.fitq`. Validates
// `meta.drafter.target.model_type == "qwen4_moe"` and the geometry the kernels support.
Status parse_fitq_dflash_config(const std::string& path, Qwen4DFlashConfig* out);

struct Qwen4DFlashOptions {
    std::string fitq_path;                 // `.fitq` file (or directory containing it)
    uint32_t    num_slots        = 16;     // draft KV slots (<= graph max_slots)
    uint32_t    max_k            = 7;      // drafts per proposal, 1..min(block_size - 1, kMaxDraftTokens)
    uint32_t    ingest_chunk_rows = 256;   // rows per fc / K / V sub-batch (<= graph max_tokens)
    float       step_tau         = 0.0f;   // selector early-stop thresholds (0 / 0 => never stop early)
};

struct Qwen4DFlashDraft {
    uint32_t                             num_draft = 0;
    std::array<int32_t, kMaxDraftTokens> ids{};
    std::array<float, kMaxDraftTokens>   probs{};   // q(token): 1.0 when greedy
};

struct Qwen4DFlashStats {
    uint64_t proposals      = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;   // via on_verify / note_verify
    uint64_t ingests        = 0;
    uint64_t ingested_rows  = 0;
    uint64_t block_graph_launches         = 0;  // run_block replays: block-only or full-proposal (incl. the launch right after a capture)
    uint64_t block_graph_captures         = 0;
    uint64_t block_graph_capture_failures = 0;  // that key then stays eager
    uint64_t block_eager_runs             = 0;
};

class Qwen4DFlashDrafter final : public ISpecDrafter {
public:
    static constexpr uint32_t kKvRingCap = 2112;   // 2048 SWA window + 64 rows of speculative-block slack
    static constexpr uint32_t kMaxBlock  = 16;

    ~Qwen4DFlashDrafter() override;
    Qwen4DFlashDrafter(const Qwen4DFlashDrafter&) = delete;
    Qwen4DFlashDrafter& operator=(const Qwen4DFlashDrafter&) = delete;

    // `graph` must outlive the drafter and was created with `dflash_num_taps == cfg.num_taps` and
    // `dflash_tap_layers == cfg.target_layer_ids`. Loads weights onto rank 0 and allocates every buffer.
    static Status create(Qwen4Graph& graph, const Qwen4DFlashOptions& opts, std::unique_ptr<Qwen4DFlashDrafter>* out);

    // ---------------- ISpecDrafter ----------------
    DrafterKind kind() const noexcept override { return DrafterKind::DFlash2; }
    uint32_t    max_draft() const noexcept override { return max_k_; }
    // `stream` is ignored: all work runs on the graph's rank-0 compute stream.
    // `in.taps` invalid => graph.dflash_taps_rank0(); rows [in.tap_row_offset, +in.num_commit) at `in.pos0`.
    Status ingest(HipStream& stream, const DrafterIngest& in) override;
    // Host proposal (on_device == false). Greedy for temperature == 0.
    Status propose(HipStream& stream, const DraftRequest& req, DraftProposal* out) override;
    void   on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) override;
    void   reset_slot(SlotHandle slot) override { reset_slot_index(slot.slot_index); }

    // ---------------- standalone API for Qwen4Engine ----------------
    // Ingests taps rows [tap_row_offset, tap_row_offset + num_rows) of `graph.dflash_taps_rank0()` as the target
    // hidden states of positions [pos0, pos0 + num_rows). Requires pos0 <= kv_len(slot) (no holes). Async on rank 0's
    // stream (the caller must have sync'd the producing forward). Sets kv_len = pos0 + num_rows.
    Status ingest_rows(uint32_t slot, uint32_t pos0, uint32_t num_rows, uint32_t tap_row_offset);

    // Drafts up to `k` (<= max_draft()) tokens for anchor token `anchor` at `anchor_pos` (requires
    // kv_len(slot) >= anchor_pos: every position < anchor_pos ingested). temperature == 0 => greedy; otherwise
    // `*rng_state` seeds the selector's Philox sampler and is advanced. `confidence_cut` > 0 stops the chain once the
    // cumulative draft probability drops below it. Synchronous. Afterwards kv_len(slot) == anchor_pos (the block's
    // speculative KV at >= anchor_pos is garbage until the next ingest rewrites it).
    Status propose_tokens(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k, float temperature,
                          uint64_t* rng_state, float confidence_cut, Qwen4DFlashDraft* out,
                          bool ignore_eos = false);

    // Clamps kv_len to `committed_len` (ring entries >= it are simply rewritten by the next ingest).
    void     rollback_slot(uint32_t slot, uint32_t committed_len) noexcept;
    void     reset_slot_index(uint32_t slot) noexcept { rollback_slot(slot, 0u); }
    uint32_t kv_len(uint32_t slot) const noexcept { return slot < slots_.size() ? slots_[slot].kv_len : 0u; }
    void     note_verify(uint32_t slot, uint32_t proposed, uint32_t accepted) noexcept;

    const Qwen4DFlashConfig& config() const noexcept { return cfg_; }
    const Qwen4DFlashOptions& options() const noexcept { return opts_; }
    const Qwen4DFlashStats&  stats() const noexcept { return stats_; }
    uint64_t weight_vram_bytes() const noexcept { return weight_bytes_; }
    uint64_t scratch_vram_bytes() const noexcept { return scratch_bytes_; }

    // Prefix cache ring export/import (rank 0 only).
    uint64_t prefix_kv_bytes(uint32_t token_count) const noexcept {
        const uint32_t rows = std::min<uint32_t>(token_count, kKvRingCap);
        return uint64_t(cfg_.num_layers) * 2u * uint64_t(rows) * cfg_.num_kv_heads * cfg_.head_dim * 2u;
    }
    Status   export_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                            std::vector<uint8_t>* out) const;
    Status   import_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                            std::span<const uint8_t> bytes);

private:
    // One FITQ matrix on rank 0 (t6 packed; `rot_in` from the record, `rot_out` normally 1).
    struct FLin {
        DeviceBuffer    payload, s_row, sign_in, out_signs;
        // Effective `sign_in` pointer: linears referencing the SAME `sign_in` record share the first-loaded copy, so
        // equal pointers <=> identical input rotation (enables the rotate_quant_a8 dedup in `lin`).
        const void*     sign_ptr = nullptr;
        uint32_t        rows = 0, cols = 0, rot_in = 1, rot_out = 1;
        float           unit = 1.0f;
        FitqStorageKind kind = FitqStorageKind::Packed;
        FitqCodeType    code = FitqCodeType::T6;
    };
    struct Layer {
        DeviceBuffer ln1, ln2, q_norm, k_norm;          // BF16 [H] / [H] / [hd] / [hd]
        FLin         q, k, v, o, gate, up, down;
        FLin         a_kp, m_kp;                        // conv kernel projections [2*Kc*G, H]
        DeviceBuffer a_base, m_base;                    // BF16 [2, Kc, H]
    };
    struct SlotState {
        uint32_t kv_len = 0;
    };
    struct RankScratch {                                // per TP rank: top-16 of that rank's logits shard
        DeviceBuffer s1_ids, s1_vals, cand_ids, cand_vals;
    };
    // run_block HipGraph cache (rank 0 only). Everything else the body bakes in is fixed per drafter.
    // `full` == 0: block body only (ignore_eos / cut_q are 0); `full` == 1: whole greedy proposal incl. the selector
    // (ignore_eos and the quantized confidence cut `cut_q` in 0.05 steps are baked into the selector launch).
    struct BlockGraphKey {
        uint32_t slot = 0, splits = 0, pack_k = 0, ignore_eos = 0, cut_q = 0, full = 0;
        bool operator==(const BlockGraphKey&) const noexcept = default;
    };
    struct BlockGraphEntry {
        BlockGraphKey                 key{};
        uint32_t                      seen     = 0;      // eager executions so far (warmup before capture)
        bool                          disabled = false;  // capture failed: this key stays eager
        std::unique_ptr<HipGraphExec> exec;
    };
    static constexpr size_t kMaxBlockGraphs = 64;

    explicit Qwen4DFlashDrafter(Qwen4Graph& g) : g_(g) {}

    Status load_weights(const std::string& fitq_path);
    Status alloc_buffers();
    // y[M, rows] = x[M, cols] @ w^T (+ `col_off` columns into a row of `out_stride` elements). Rank-0 stream.
    // `prev_same_x`: the linear issued IMMEDIATELY before this one on the SAME `x` rows (nothing in between rewrote `x`
    // or the a8 / amax / suma scratch). When it has the same (cols, rot_in, effective sign_in) the rotate_quant_a8
    // launch is skipped and its quantized activations are reused (bit-identical); otherwise the full path runs.
    Status lin(const FLin& w, const void* x, void* out, uint32_t M, bool out_f32, uint32_t out_stride,
               uint32_t col_off, const FLin* prev_same_x = nullptr);
    // Uploads the block ids + step params (one H2D), then runs either the 5 drafter layers (`full == false`; the
    // final-norm rows 1..pack_k_ land packed in `h_final_[0..pack_k_)`) or the ENTIRE greedy proposal
    // (`full == true`, TP == 1: block body + selector projection + lm_head + top-16 + candidate_selector, results in
    // `d_out_pack_`) on rank 0 (HipGraph replay when enabled). `cut_q` = confidence cut in 0.05 steps (full only).
    Status run_block(uint32_t slot, int32_t anchor, uint32_t anchor_pos, bool full, bool ignore_eos, uint32_t cut_q);
    // The graph-capturable rank-0 body of run_block (reads anchor_pos / ids from `d_step_`; launches only).
    Status block_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits);
    // Graph-capturable greedy full proposal on rank 0 (TP == 1, output_multiplier == 1): block_body + selector
    // projection + head_and_top16 + candidate_selector launch.
    Status proposal_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, bool ignore_eos, uint32_t cut_q);
    Status head_and_top16(uint32_t k);
    // Launches the candidate selector on rank 0's stream, writing the packed `d_out_pack_` block.
    void launch_select(uint32_t k, uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut,
                       bool ignore_eos);

    Qwen4Graph&         g_;
    Qwen4DFlashOptions  opts_;
    Qwen4DFlashConfig   cfg_;
    uint32_t            max_k_ = 1, tp_ = 1, num_slots_ = 0, ingest_rows_cap_ = 0, pack_k_ = 0;
    int32_t             eos_token_ = -1;
    uint64_t            weight_bytes_ = 0, scratch_bytes_ = 0;

    // weights (rank 0)
    FLin                fc_, sel_proj_;
    DeviceBuffer        hidden_norm_, final_norm_, pred_cb_, succ_cb_;
    std::vector<Layer>  layers_;

    // KV rings: [num_slots, num_layers, 2 (k|v), kKvRingCap, kv_dim] BF16
    DeviceBuffer        kv_slab_;
    uint64_t            slot_bytes_ = 0, plane_bytes_ = 0;

    // rank-0 workspaces
    DeviceBuffer        a8_, amax_, suma_;               // FITQ activation quantization scratch
    DeviceBuffer        splitk_;                         // FITQ dense SIMT Split-K int32 partials (>= 2 MiB)
    DeviceBuffer        h_ctx_, kv_ingest_;              // ingest: [chunk, H] / [chunk, 2 * kv_dim]
    DeviceBuffer        x_[2], n_, dyn_, c_, qkv_, q_rot_, attn_ml_, attn_acc_, attn_out_, o_out_, mid_, up_, h_final_;
    DeviceBuffer        sel_proj_f32_;                   // [block, selector_rank] F32
    // Fixed-address step block: [0, 64) DFlashStepParamsDev | [64, 128) I32 block ids [anchor, mask x (B - 1)].
    DeviceBuffer        d_step_;
    // Selector output, ONE contiguous block (single download_sync):
    // [uint32 nk | int32 ids[kMaxDraftTokens] | float probs[kMaxDraftTokens]].
    DeviceBuffer        d_out_pack_;
    DeviceBuffer        cand_ids_dev_, cand_base_dev_;    // [block, 16] I32 / F32 on rank 0 (selector inputs)
    std::vector<RankScratch> rs_;                        // per rank
    PinnedBuffer        pin_;                            // 4 KiB staging (step-block ring, merged candidates)
    uint32_t            step_ring_ = 0;                  // rotating pinned step-block slot
    bool                use_block_graphs_ = false;       // graph opts && !MAGNETO_Q4_DFLASH_GRAPH=0

    // host scratch (reserved in create)
    std::vector<int32_t> h_ids_[kQ4MaxTpRanks];
    std::vector<float>   h_vals_[kQ4MaxTpRanks];
    std::vector<int32_t> m_ids_;
    std::vector<float>   m_vals_;
    std::vector<std::pair<float, int32_t>> m_pairs_;

    std::vector<SlotState> slots_;
    Qwen4DFlashStats       stats_;

    // Declared last: graph execs are destroyed before any buffer they reference.
    std::vector<BlockGraphEntry> block_graphs_;
};

} // namespace magneto::qwen4
