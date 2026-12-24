#pragma once

// models/muse_glimmer/src/mg_graph.hpp — Muse-Glimmer-1.5 GPU forward graph & optional DFlash-2 drafter
// for AMD RDNA 4 (gfx1201, ROCm/HIP). Pure C++20 header (zero HIP runtime headers).

#include "mg_device_weights.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace magneto::muse_glimmer {

struct MgGraphOptions {
    uint32_t max_slots      = 4;
    uint32_t max_model_len  = 8192;
    uint32_t prefill_chunk  = 256; // <= 256 rows per GPU chunk to bound scratch VRAM
    uint32_t max_verify_rows = 16; // 1 anchor + up to 15 DFlash-2 draft tokens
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

    // Resets a slot's logical sequence length (does not free VRAM).
    void reset_slot(uint32_t slot_id) noexcept;

    // Runs `tokens` (`1..prefill_chunk` rows) starting at `pos0` on `slot_id`.
    // - When `commit_kv == true` (normal prefill / decode): writes K/V to all 52 layers immediately.
    // - When `commit_kv == false` (speculative verify, `tokens.size() <= max_verify_rows`): keeps step K/V
    //   in per-layer staging buffers so the caller can commit only the accepted prefix via `commit_verify_kv`.
    // - When `want_all_logits == true`: computes softcapped logits for ALL rows; else only the last row
    //   (or greedy argmax for all rows when `want_verify_argmax == true`).
    // - When `want_taps == true` and DFlash-2 is loaded: captures the 5 target tap layers into `d_taps_`.
    Status forward_rows(uint32_t slot_id, std::span<const int32_t> tokens, uint32_t pos0,
                        bool commit_kv, bool want_logits_all, bool want_logits_last,
                        bool want_argmax_all, bool want_taps, MgStepOutput* out);

    // Commits the first `n_commit` rows (`1..last_verify_rows_`) of the staged verify K/V buffers into
    // `slot_id`'s SWA rings and Full caches starting at `pos0`.
    Status commit_verify_kv(uint32_t slot_id, uint32_t pos0, uint32_t n_commit);

    // DFlash-2 drafter: ingests the first `n_rows` rows from the last target pass's captured `d_taps_`
    // into `slot_id`'s drafter KV rings starting at `pos0`.
    Status dflash_ingest(uint32_t slot_id, uint32_t pos0, uint32_t n_rows);

    // DFlash-2 drafter: proposes up to `draft_k` (`1..15`) speculative tokens given `anchor_token`
    // at `anchor_pos` on `slot_id`.
    Status dflash_propose(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                          uint32_t draft_k, MgDFlashDraft* out);

    const MuseGlimmerConfig& config() const noexcept { return w_.cfg; }
    uint32_t                 max_slots() const noexcept { return opts_.max_slots; }
    uint32_t                 max_model_len() const noexcept { return opts_.max_model_len; }
    uint32_t                 prefill_chunk() const noexcept { return opts_.prefill_chunk; }
    uint32_t                 max_verify_rows() const noexcept { return opts_.max_verify_rows; }
    uint32_t                 dflash_max_draft_k() const noexcept {
        if (!df_w_ || df_w_->cfg.block_size <= 1u) return 0u;
        return std::min<uint32_t>({kDflashMaxDraftK, df_w_->cfg.block_size - 1u, opts_.max_verify_rows - 1u});
    }
    bool                     has_dflash() const noexcept { return df_w_ != nullptr; }
    uint64_t                 vram_bytes() const noexcept { return total_vram_bytes_; }

private:
    MuseGlimmerGraph(HipDevice& device, MgDeviceTargetWeights weights,
                     std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                     const MgGraphOptions& opts);

    Status init_buffers();
    Status nvfp4_linear(const MgDeviceNvfp4Linear& lin, DeviceView x_bf16, DeviceView out_buf,
                        uint32_t rows, bool out_is_f32, bool force_exact = false);

    HipDevice&                             dev_;
    MgDeviceTargetWeights                  w_;
    std::unique_ptr<MgDFlashDeviceWeights> df_w_;
    MgGraphOptions                         opts_;
    uint64_t                               total_vram_bytes_ = 0;

    // Per-slot, per-layer KV caches:
    //   SWA layers:  [sliding_window, Hkv, Dh] BF16 ring
    //   Full layers: [max_model_len,  Hkv, Dh] BF16 linear
    struct LayerKv {
        DeviceBuffer k;
        DeviceBuffer v;
        uint32_t     cap     = 0;
        bool         is_ring = true;
    };
    struct SlotState {
        std::vector<LayerKv> layers;   // [num_layers]
        std::vector<LayerKv> df_rings; // [df_num_layers] when DFlash-2 enabled
    };
    std::vector<SlotState> slots_;

    // Shared scratch buffers (sized once at create(), zero runtime allocations).
    DeviceBuffer d_tokens_;       // [prefill_chunk] i32
    DeviceBuffer d_h_;            // [prefill_chunk, H] bf16
    DeviceBuffer d_x_;            // [prefill_chunk, H] bf16
    DeviceBuffer d_q_;            // [prefill_chunk, q_dim] bf16
    DeviceBuffer d_gate_attn_;    // [prefill_chunk, q_dim] bf16
    DeviceBuffer d_k_tmp_;        // [prefill_chunk, kv_dim] bf16
    DeviceBuffer d_v_tmp_;        // [prefill_chunk, kv_dim] bf16
    DeviceBuffer d_attn_out_;     // [prefill_chunk, q_dim] bf16
    DeviceBuffer d_o_out_;        // [prefill_chunk, H] bf16
    DeviceBuffer d_mlp_gate_;     // [prefill_chunk, I] bf16
    DeviceBuffer d_mlp_up_;       // [prefill_chunk, I] bf16
    DeviceBuffer d_mlp_down_;     // [prefill_chunk, H] bf16
    DeviceBuffer d_dequant_tile_; // [tile_n, max_k] bf16 for hipBLASLt GEMM prefill
    DeviceBuffer d_logits_f32_;   // [max_verify_rows, V] f32
    DeviceBuffer d_argmax_ids_;   // [max_verify_rows] i32
    DeviceBuffer d_argmax_vals_;  // [max_verify_rows] f32

    // Deferred-commit per-layer step KV buffers for speculative verify (`max_verify_rows` rows).
    std::vector<DeviceBuffer> d_verify_k_; // [num_layers][max_verify_rows, kv_dim] bf16
    std::vector<DeviceBuffer> d_verify_v_; // [num_layers][max_verify_rows, kv_dim] bf16
    uint32_t                  last_verify_rows_ = 0;

    // DFlash-2 scratch buffers (allocated only when `df_w_ != nullptr`).
    DeviceBuffer d_taps_;         // [prefill_chunk, num_taps * H] bf16
    DeviceBuffer d_df_h_;         // [prefill_chunk, H] bf16
    DeviceBuffer d_df_nin_;       // [prefill_chunk, H] bf16
    DeviceBuffer d_df_conv_in_;   // [prefill_chunk, H] bf16
    DeviceBuffer d_df_kp_;        // [16, 2*Kc*G] bf16
    DeviceBuffer d_df_q_;         // [16, df_q_dim] bf16
    DeviceBuffer d_df_q_rot_;     // [16, df_q_dim] bf16
    DeviceBuffer d_df_k_;         // [prefill_chunk, df_kv_dim] bf16
    DeviceBuffer d_df_v_;         // [prefill_chunk, df_kv_dim] bf16
    DeviceBuffer d_df_attn_;      // [16, df_q_dim] bf16
    DeviceBuffer d_df_o_;         // [16, H] bf16
    DeviceBuffer d_df_hp_;        // [15, rank] f32
    DeviceBuffer d_df_top_sids_;  // [64 * 15 * 16] i32
    DeviceBuffer d_df_top_svals_; // [64 * 15 * 16] f32
    DeviceBuffer d_df_top_ids_;   // [15 * 16] i32
    DeviceBuffer d_df_top_vals_;  // [15 * 16] f32
    DeviceBuffer d_df_pack_out_;  // [33] i32

    std::vector<int32_t> tap_slot_for_layer_; // [num_layers] -> -1 or [0..num_taps-1]
};

} // namespace magneto::muse_glimmer
