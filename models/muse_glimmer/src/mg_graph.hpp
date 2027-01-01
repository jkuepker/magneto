#pragma once

// models/muse_glimmer/src/mg_graph.hpp — Muse-Glimmer-1.5 GPU forward graph & optional DFlash-2 drafter
// for AMD RDNA 4 (gfx1201, ROCm/HIP), supporting both TP=1 (single R9700) and TP=2 (dual R9700 PCIe P2P),
// Split-KV decode/verify attention, BF16 WMMA FlashAttention + fused NVFP4 prefill, and paired HipGraph capture.
// Pure C++20 header (zero HIP runtime headers).

#include "mg_w7_plan.hpp"
#include "mg_device_weights.hpp"
#include "mg_draft_tree.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#if defined(MAGNETO_ENABLE_HIP)
#include "p2p_allreduce.hpp"
#endif

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace magneto::muse_glimmer {

struct MgGraphOptions {
    uint32_t max_slots       = 1;
    uint32_t max_model_len   = 8192;
    uint32_t prefill_chunk   = 512; // rows per GPU chunk (fused NVFP4 WMMA + FlashAttention); <= 4096, VRAM-guarded
    uint32_t max_verify_rows = 16;  // 1 anchor + up to 15 DFlash-2 draft tokens
    uint64_t p2p_spin_limit  = 0;   // TP=2 P2P polls before a wave gives up; 0 = spin forever (production)
};

struct MgStepOutput {
    std::vector<int32_t> argmax_ids;  // [rows] greedy argmax token IDs
    std::vector<float>   argmax_vals; // [rows] pre-softcap argmax values
    std::vector<float>   logits_f32;  // [rows * vocab_size] softcapped logits (populated only when want_logits=true)
};

struct MgDFlashDraft {
    uint32_t             k = 0;
    std::vector<int32_t> ids;
    std::vector<float>   probs;
};

class MuseGlimmerGraph {
public:
    static Status create(HipDevice& device, MgDeviceTargetWeights weights,
                         std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                         const MgGraphOptions& opts, std::unique_ptr<MuseGlimmerGraph>* out);

    // TP=2 constructor across a PCIe P2P GPU pair (`dev0` rank 0, `dev1` rank 1).
    // Bidirectional peer access (`enable_peer_access`) must already be enabled on both devices.
    // `dflash_weights` (if non-null) is resident on `dev0` (rank 0).
    static Status create_tp2(HipDevice& dev0, HipDevice& dev1,
                             MgDeviceTargetWeights weights0, MgDeviceTargetWeights weights1,
                             std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                             const MgGraphOptions& opts, std::unique_ptr<MuseGlimmerGraph>* out);

    ~MuseGlimmerGraph();

    // Resets a slot's logical sequence length (does not free VRAM).
    void reset_slot(uint32_t slot_id) noexcept;

    // Runs `tokens` (`1..prefill_chunk` rows) starting at `pos0` on `slot_id`.
    // When `tree_depths` and `tree_ancestors` are non-empty (same size as `tokens`, `commit_kv == false`),
    // executes tree-masked verification where row `r` uses RoPE position `tree_depths[r]` and attends only
    // to historical positions `< pos0` (subject to SWA) plus step rows in `tree_ancestors[r]`.
    Status forward_rows(uint32_t slot_id, std::span<const int32_t> tokens, uint32_t pos0,
                        bool commit_kv, bool want_logits_all, bool want_logits_last,
                        bool want_argmax_all, bool want_taps, MgStepOutput* out,
                        std::span<const uint32_t> tree_depths = {},
                        std::span<const uint32_t> tree_ancestors = {},
                        uint32_t tap_row_begin = 0u);

    // [C2R2] One plain decode row for each of 2..4 slots (strictly ascending): row r = `tokens[r]` at `positions[r]` on
    // `slots[r]`. K/V is committed and `out` gets one argmax (and, on request, one logits row) per slot. Every row gives
    // the same bits as `forward_rows` with that row alone.
    Status forward_batch(std::span<const uint32_t> slots, std::span<const int32_t> tokens,
                         std::span<const uint32_t> positions, bool want_logits, bool want_taps, MgStepOutput* out);

    // True when `forward_batch` can run (more than one slot and the head_dim == 128 decode kernels).
    bool batch_decode_supported() const noexcept {
        return opts_.max_slots > 1u && opts_.max_verify_rows >= opts_.max_slots && config().head_dim == 128u;
    }

    // Commits the first `n_commit` rows (`1..last_verify_rows_`) of the staged verify K/V buffers into
    // `slot_id`'s SWA rings and Full caches starting at `pos0`.
    Status commit_verify_kv(uint32_t slot_id, uint32_t pos0, uint32_t n_commit);

    // Commits an accepted (potentially non-contiguous) verify tree path `path` (`1..last_verify_rows_` entries)
    // from the staged verify K/V buffers into `slot_id`'s SWA rings and Full caches starting at `pos0`.
    Status commit_verify_path_kv(uint32_t slot_id, uint32_t pos0, std::span<const uint32_t> path);

    // DFlash-2 drafter: ingests the first `n_rows` rows from the last target pass's captured `d_taps_`
    // into `slot_id`'s drafter KV rings starting at `pos0`.
    Status dflash_ingest(uint32_t slot_id, uint32_t pos0, uint32_t n_rows);

    // [C2R2] Ingests the taps of the last `forward_batch`: row r goes to `slots[r]`'s rings at `positions[r]`.
    Status dflash_ingest_batch(std::span<const uint32_t> slots, std::span<const uint32_t> positions);

    // DFlash-2 drafter: ingests accepted (potentially non-contiguous) verify rows `path` from `d_taps_`
    // into `slot_id`'s drafter KV rings starting at `pos0`.
    Status dflash_ingest_path(uint32_t slot_id, uint32_t pos0, std::span<const uint32_t> path);

    // DFlash-2 drafter: proposes up to `draft_k` (`1..15`) speculative linear tokens given `anchor_token`
    // at `anchor_pos` on `slot_id`. When `use_full_vocab == false`, scores only `COMMON_IDS = 98304` rows.
    Status dflash_propose(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                          uint32_t draft_k, MgDFlashDraft* out,
                          bool use_full_vocab = true, uint32_t vocab_limit_override = 0u);

    // DFlash-2 drafter: computes the full `[draft_k, 16]` candidate IDs and `[draft_k, 16, 16]` transition
    // score lattice for 16-node draft tree construction. When `use_full_vocab == false`, scores only
    // `COMMON_IDS = 98304` rows (on TP=2 30B, rank 0 alone — skipping rank 1 head & P2P top-16 merge!).
    Status dflash_propose_lattice(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                                  uint32_t draft_k, bool use_full_vocab, MgDFlashLattice* out,
                                  uint32_t vocab_limit_override = 0u);

    const MuseGlimmerConfig& config() const noexcept { return ranks_[0].w.cfg; }
    uint32_t                 tp_size() const noexcept { return tp_; }
    uint32_t                 max_slots() const noexcept { return opts_.max_slots; }
    uint32_t                 max_model_len() const noexcept { return opts_.max_model_len; }
    uint32_t                 prefill_chunk() const noexcept { return opts_.prefill_chunk; }
    uint32_t                 max_verify_rows() const noexcept { return opts_.max_verify_rows; }
    uint32_t                 dflash_max_draft_k() const noexcept {
        if (!df_w_ || df_w_->cfg.block_size <= 1u) return 0u;
        return std::min<uint32_t>({kDflashMaxDraftK, df_w_->cfg.block_size - 1u, opts_.max_verify_rows - 1u});
    }
    bool                     has_dflash() const noexcept { return df_w_ != nullptr; }
    uint32_t                 dflash_window() const noexcept { return df_w_ ? df_w_->cfg.sliding_window : 0u; }
    bool                     hip_graphs_enabled() const noexcept { return graphs_enabled_; }
    uint64_t                 graph_hits() const noexcept { return graph_hits_; }
    uint64_t                 graph_misses() const noexcept { return graph_misses_; }
    uint64_t                 vram_bytes() const noexcept { return total_vram_bytes_; }

private:
    MuseGlimmerGraph(uint32_t tp, std::array<HipDevice*, 2> devs,
                     std::array<MgDeviceTargetWeights, 2> weights,
                     std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                     const MgGraphOptions& opts);

    Status init_buffers();
    // Shared body of `forward_rows` (`batch_slots` empty) and `forward_batch` (`tree_depths` = per-row positions).
    Status forward_impl(uint32_t slot_id, std::span<const uint32_t> batch_slots, std::span<const int32_t> tokens,
                        uint32_t pos0, bool commit_kv, bool want_logits_all, bool want_logits_last, bool want_argmax_all,
                        bool want_taps, MgStepOutput* out, std::span<const uint32_t> tree_depths,
                        std::span<const uint32_t> tree_ancestors, uint32_t tap_row_begin);
    Status check_batch(std::span<const uint32_t> slots, std::span<const uint32_t> positions) const;
    Status nvfp4_linear(uint32_t r, const MgDeviceNvfp4Linear& lin, DeviceView x_bf16, DeviceView out_buf,
                        uint32_t rows, bool out_is_f32, bool force_exact = false,
                        uint32_t out_n_override = 0u);
    // Wave 7: fused (P2P AllReduce +) residual RMSNorm (+ next RMSNorm) on every rank. `proj0/1` are the per-rank
    // o_proj / down_proj outputs; `w_next(r)` may be empty.
    Status fused_ar_norm(uint32_t layer, bool mlp_side, uint32_t rows);
    // Wave 7: MLP (gate, up, SwiGLU, down) over FP8-quantized activations for prefill chunks.
    Status mlp_prefill_fp8(uint32_t r, uint32_t layer, uint32_t rows);
    Status p2p_allreduce_bf16(DeviceView in0, DeviceView out0, DeviceView in1, DeviceView out1, uint64_t num_elems);
    Status p2p_allreduce_f32(DeviceView in0, DeviceView out0, DeviceView in1, DeviceView out1, uint64_t num_elems);
    Status p2p_allreduce_f32_to_bf16(DeviceView in0, DeviceView out0, DeviceView in1, DeviceView out1,
                                     uint64_t num_elems);
    Status upload_step_inputs(uint32_t n_ranks, uint32_t pos0, std::span<const int32_t> tokens,
                              std::span<const uint32_t> tree_depths = {},
                              std::span<const uint32_t> tree_ancestors = {},
                              std::span<const uint32_t> commit_path = {});
    Status dflash_propose_impl(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                               uint32_t draft_k, bool use_full_vocab, uint32_t vocab_limit_override,
                               bool return_lattice, MgDFlashDraft* out_draft,
                               MgDFlashLattice* out_lattice);
    Status run_paired_graphed(const HipGraphKey& key, bool single_rank0,
                              const std::function<Status()>& body, const char* what);
    Status sync_all_ranks();
    // With a bounded `p2p_spin_limit`, reads every P2P error word (call after the streams synchronized). On a timeout the
    // ranks' epochs are out of step and the output is stale, so the graph is poisoned. No-op when the limit is 0.
    Status check_p2p_errors();

    struct LayerKv {
        DeviceBuffer k;
        DeviceBuffer v;
        uint32_t     cap     = 0;
        bool         is_ring = true;
    };
    struct SlotState {
        std::vector<LayerKv> layers;   // [num_layers]
        std::vector<LayerKv> df_rings; // [df_num_layers] (rank 0 only when DFlash-2 enabled)
    };
    struct MgPairedGraph {
        std::array<std::unique_ptr<HipGraphExec>, 2> g;
        uint32_t seen     = 0;
        bool     disabled = false;
    };
    struct RankState {
        MgDeviceTargetWeights     w;
        std::vector<SlotState>    slots;

        DeviceBuffer              d_pos0;          // [1] u32 (fixed-address HipGraph step pos0)
        DeviceBuffer              d_tokens;        // [prefill_chunk] i32
        DeviceBuffer              d_tree_depth;    // [max_verify_rows] u32 (fixed-address tree RoPE depths)
        DeviceBuffer              d_tree_ancestors;// [max_verify_rows] u32 (fixed-address tree ancestor bitmasks)
        DeviceBuffer              d_commit_path;   // [2 + max_verify_rows] u32 ([count, base_pos, path[0..15]])
        DeviceBuffer              d_h;             // [prefill_chunk, H] bf16
        DeviceBuffer              d_x;             // [prefill_chunk, H] bf16
        DeviceBuffer              d_q;             // [prefill_chunk, q_local] bf16
        DeviceBuffer              d_gate_attn;     // [prefill_chunk, q_local] bf16
        DeviceBuffer              d_k_tmp;         // [prefill_chunk, kv_local] bf16
        DeviceBuffer              d_v_tmp;         // [prefill_chunk, kv_local] bf16
        DeviceBuffer              d_attn_out;      // [prefill_chunk, q_local] bf16
        DeviceBuffer              d_attn_split;    // [max_verify_rows, Hq_loc, kMgAttnMaxSplits, 130] f32
        DeviceBuffer              d_o_out;         // [prefill_chunk, H] bf16
        DeviceBuffer              d_mlp_gate;      // [prefill_chunk, I_local] bf16
        DeviceBuffer              d_mlp_up;        // [prefill_chunk, I_local] bf16
        DeviceBuffer              d_mlp_down;      // [prefill_chunk, H] bf16
        DeviceBuffer              d_fp8_x;         // [prefill_chunk, max(H, I_local, q_local)] e4m3 (FP8 prefill only)
        DeviceBuffer              d_fp8_scale;     // [prefill_chunk] f32 (FP8 prefill only)
        DeviceBuffer              d_logits_f32;    // [max_verify_rows, vocab_local] f32
        DeviceBuffer              d_argmax_ids;    // [max_verify_rows] i32
        DeviceBuffer              d_argmax_vals;   // [max_verify_rows] f32

        PinnedBuffer              h_upload_ring;   // 16 x 256 B pinned staging ring for async pos0 + tokens
        PinnedBuffer              h_download_buf;  // 512 B pinned staging for argmax + df_pack readback

        std::vector<DeviceBuffer> d_verify_k;      // [num_layers][max_verify_rows, kv_local] bf16
        std::vector<DeviceBuffer> d_verify_v;      // [num_layers][max_verify_rows, kv_local] bf16

        // DFlash-2 buffers (full set on rank 0; subset on rank 1 for TP=2 embed + lm_head + top-16 P2P).
        DeviceBuffer              d_taps;          // [prefill_chunk, num_taps * H] bf16 (rank 0)
        DeviceBuffer              d_taps_gather;   // [max_verify_rows, num_taps * H] bf16 (rank 0, non-contiguous ingest)
        DeviceBuffer              d_df_h;          // [prefill_chunk, H] bf16 (both ranks for TP=2 embed)
        DeviceBuffer              d_df_nin;        // [prefill_chunk, H] bf16 (both ranks for TP=2 lm_head)
        DeviceBuffer              d_df_conv_in;    // [prefill_chunk, H] bf16 (rank 0)
        DeviceBuffer              d_df_kp;         // [16, 2*Kc*G] bf16 (rank 0)
        DeviceBuffer              d_df_q;          // [16, df_q_dim] bf16 (rank 0)
        DeviceBuffer              d_df_q_rot;      // [16, df_q_dim] bf16 (rank 0)
        DeviceBuffer              d_df_k;          // [prefill_chunk, df_kv_dim] bf16 (rank 0)
        DeviceBuffer              d_df_v;          // [prefill_chunk, df_kv_dim] bf16 (rank 0)
        DeviceBuffer              d_df_attn;       // [16, df_q_dim] bf16 (rank 0)
        DeviceBuffer              d_df_attn_split; // [16, df_q_heads, kMgDfAttnMaxSplits, 130] f32 (rank 0)
        DeviceBuffer              d_df_o;          // [16, H] bf16 (rank 0)
        DeviceBuffer              d_df_hp;         // [15, rank] f32 (rank 0)
        DeviceBuffer              d_df_top_sids;   // [64 * 15 * 16] i32 (both ranks)
        DeviceBuffer              d_df_top_svals;  // [64 * 15 * 16] f32 (both ranks)
        DeviceBuffer              d_df_top_ids;    // [15 * 16] i32 (both ranks)
        DeviceBuffer              d_df_top_vals;   // [15 * 16] f32 (both ranks)
        DeviceBuffer              d_df_top_p2p;    // [4 * 15 * 16] f32 (both ranks, TP=2 P2P merge)
        DeviceBuffer              d_df_pack_out;   // [33] i32 (rank 0)
        DeviceBuffer              d_df_lattice;    // [15 * 16 * 16] f32 (rank 0, draft tree scores)
    };

    uint32_t                               tp_ = 1;
    std::array<HipDevice*, 2>              devs_{nullptr, nullptr};
    std::array<RankState, 2>               ranks_{};
    std::unique_ptr<MgDFlashDeviceWeights> df_w_;
    MgGraphOptions                         opts_;
    uint64_t                               total_vram_bytes_ = 0;
    uint32_t                               last_verify_rows_ = 0;
    uint32_t                               upload_ring_seq_  = 0;
    bool                                   p2p_poisoned_     = false;
    bool                                   graphs_enabled_   = true;
    MgW7Flags                              w7_{};            // latched at construction
    MgC2r2Flags                            c2r2_{};          // latched at construction
    uint64_t                               graph_hits_       = 0;
    uint64_t                               graph_misses_     = 0;
    std::vector<int32_t>                   tap_slot_for_layer_; // [num_layers] -> -1 or [0..num_taps-1]
    std::unordered_map<HipGraphKey, MgPairedGraph, HipGraphKeyHash> graph_cache_;

#if defined(MAGNETO_ENABLE_HIP)
    std::array<k_p2p::P2PAllReduceState, 2> ar_{};
    std::array<k_p2p::P2PAllReduceState, 2> ar_w7_{}; // used only by `mg_ar_norm_kernel`
    std::array<k_p2p::P2PAllReduceState, 2> ar_pf_{}; // [C2R1] 64-block BF16 state for prefill chunks (> MVR rows)
#endif
};

} // namespace magneto::muse_glimmer
