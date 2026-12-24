// models/muse_glimmer/src/mg_graph.cpp — Muse-Glimmer-1.5 GPU forward graph & DFlash-2 drafter.

#include "mg_graph.hpp"

#include "mg_dflash_ops.hpp"
#include "mg_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#define MGG_TRY(expr)                        \
    do {                                     \
        ::magneto::Status _mgg_st = (expr);  \
        if (!_mgg_st.ok()) return _mgg_st;   \
    } while (0)

namespace magneto::muse_glimmer {

namespace {

constexpr uint32_t kGemmRowThreshold = 16u;   // M <= 16 (incl. all verify rows) -> exact NVFP4 GEMV; M > 16 -> GEMM
constexpr uint32_t kDequantTileRows  = 2048u; // 2048 * 19968 * 2 B ~= 78 MiB max tile scratch

} // namespace

MuseGlimmerGraph::MuseGlimmerGraph(HipDevice& device, MgDeviceTargetWeights weights,
                                   std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                                   const MgGraphOptions& opts)
    : dev_(device), w_(std::move(weights)), df_w_(std::move(dflash_weights)), opts_(opts) {}

Status MuseGlimmerGraph::create(HipDevice& device, MgDeviceTargetWeights weights,
                                std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                                const MgGraphOptions& opts, std::unique_ptr<MuseGlimmerGraph>* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::create: null out");
    if (weights.tp != 1u) {
        return Status::Err(ErrorCode::Unsupported, "MuseGlimmerGraph: only tp=1 is enabled in this build");
    }
    MgGraphOptions eff = opts;
    eff.max_slots       = std::max(1u, eff.max_slots);
    eff.prefill_chunk   = std::clamp(eff.prefill_chunk, 16u, 256u);
    eff.max_verify_rows = std::clamp(eff.max_verify_rows, 1u, 16u);
    eff.max_model_len   = std::max(eff.max_model_len, weights.cfg.sliding_window);

    std::unique_ptr<MuseGlimmerGraph> g(
        new MuseGlimmerGraph(device, std::move(weights), std::move(dflash_weights), eff));
    MGG_TRY(g->init_buffers());
    *out = std::move(g);
    return Status::Ok();
}

Status MuseGlimmerGraph::init_buffers() {
    MGG_TRY(dev_.set_current());
    const auto& cfg = w_.cfg;
    const uint64_t H   = cfg.hidden_size;
    const uint64_t I   = cfg.intermediate_size;
    const uint64_t Q   = cfg.q_dim();
    const uint64_t KV  = cfg.kv_dim();
    const uint64_t V   = cfg.vocab_size;
    const uint64_t P   = opts_.prefill_chunk;
    const uint64_t MVR = opts_.max_verify_rows;

    total_vram_bytes_ = w_.total_bytes + (df_w_ ? df_w_->total_bytes : 0ULL);

    auto alloc = [&](uint64_t bytes, DeviceBuffer* buf) -> Status {
        MGG_TRY(dev_.alloc_device(std::max<uint64_t>(bytes, 256u), buf));
        total_vram_bytes_ += std::max<uint64_t>(bytes, 256u);
        return Status::Ok();
    };

    // Core activation & staging buffers.
    MGG_TRY(alloc(P * sizeof(int32_t), &d_tokens_));
    MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_h_));
    MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_x_));
    MGG_TRY(alloc(P * Q * sizeof(uint16_t), &d_q_));
    MGG_TRY(alloc(P * Q * sizeof(uint16_t), &d_gate_attn_));
    MGG_TRY(alloc(P * KV * sizeof(uint16_t), &d_k_tmp_));
    MGG_TRY(alloc(P * KV * sizeof(uint16_t), &d_v_tmp_));
    MGG_TRY(alloc(P * Q * sizeof(uint16_t), &d_attn_out_));
    MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_o_out_));
    MGG_TRY(alloc(P * I * sizeof(uint16_t), &d_mlp_gate_));
    MGG_TRY(alloc(P * I * sizeof(uint16_t), &d_mlp_up_));
    MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_mlp_down_));

    uint64_t max_k = std::max({H, I, Q});
    if (df_w_) {
        max_k = std::max<uint64_t>(max_k, df_w_->cfg.target_layer_ids.size() * H);
    }
    const uint64_t tile_n = std::min<uint64_t>(kDequantTileRows, std::max({H, I, Q, V}));
    MGG_TRY(alloc(tile_n * max_k * sizeof(uint16_t), &d_dequant_tile_));

    MGG_TRY(alloc(MVR * V * sizeof(float), &d_logits_f32_));
    MGG_TRY(alloc(MVR * sizeof(int32_t), &d_argmax_ids_));
    MGG_TRY(alloc(MVR * sizeof(float), &d_argmax_vals_));

    d_verify_k_.resize(cfg.num_layers);
    d_verify_v_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        MGG_TRY(alloc(MVR * KV * sizeof(uint16_t), &d_verify_k_[l]));
        MGG_TRY(alloc(MVR * KV * sizeof(uint16_t), &d_verify_v_[l]));
    }

    // DFlash-2 tap map and scratch.
    tap_slot_for_layer_.assign(cfg.num_layers, -1);
    if (df_w_) {
        const auto& dc = df_w_->cfg;
        for (size_t i = 0; i < dc.target_layer_ids.size(); ++i) {
            const uint32_t tl = dc.target_layer_ids[i];
            if (tl < cfg.num_layers) tap_slot_for_layer_[tl] = static_cast<int32_t>(i);
        }
        const uint64_t n_taps = dc.target_layer_ids.size();
        const uint64_t df_q   = static_cast<uint64_t>(dc.num_q_heads) * dc.head_dim;
        const uint64_t df_kv  = static_cast<uint64_t>(dc.num_kv_heads) * dc.head_dim;
        const uint64_t kpn    = 2u * dc.conv_kernel_size * (H / dc.conv_group_size);

        MGG_TRY(alloc(P * n_taps * H * sizeof(uint16_t), &d_taps_));
        MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_df_h_));
        MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_df_nin_));
        MGG_TRY(alloc(P * H * sizeof(uint16_t), &d_df_conv_in_));
        MGG_TRY(alloc(16u * kpn * sizeof(uint16_t), &d_df_kp_));
        MGG_TRY(alloc(16u * df_q * sizeof(uint16_t), &d_df_q_));
        MGG_TRY(alloc(16u * df_q * sizeof(uint16_t), &d_df_q_rot_));
        MGG_TRY(alloc(P * df_kv * sizeof(uint16_t), &d_df_k_));
        MGG_TRY(alloc(P * df_kv * sizeof(uint16_t), &d_df_v_));
        MGG_TRY(alloc(16u * df_q * sizeof(uint16_t), &d_df_attn_));
        MGG_TRY(alloc(16u * H * sizeof(uint16_t), &d_df_o_));
        MGG_TRY(alloc(15u * dc.selector_rank * sizeof(float), &d_df_hp_));
        MGG_TRY(alloc(kMgDfTopChunks * 15u * kMgDfTopK * sizeof(int32_t), &d_df_top_sids_));
        MGG_TRY(alloc(kMgDfTopChunks * 15u * kMgDfTopK * sizeof(float), &d_df_top_svals_));
        MGG_TRY(alloc(15u * kMgDfTopK * sizeof(int32_t), &d_df_top_ids_));
        MGG_TRY(alloc(15u * kMgDfTopK * sizeof(float), &d_df_top_vals_));
        MGG_TRY(alloc(33u * sizeof(int32_t), &d_df_pack_out_));
    }

    // Per-slot KV cache sizing (OOM-safe guard against available free VRAM).
    uint64_t bytes_per_slot = 0;
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const uint32_t cap = cfg.is_full(l) ? opts_.max_model_len : cfg.sliding_window;
        bytes_per_slot += 2ULL * cap * KV * sizeof(uint16_t);
    }
    uint32_t df_ring_cap = 0;
    if (df_w_) {
        df_ring_cap = df_w_->cfg.sliding_window + df_w_->cfg.block_size;
        const uint64_t df_kv = static_cast<uint64_t>(df_w_->cfg.num_kv_heads) * df_w_->cfg.head_dim;
        bytes_per_slot += 2ULL * df_w_->cfg.num_layers * df_ring_cap * df_kv * sizeof(uint16_t);
    }

    HipMemInfo mem{};
    if (dev_.mem_info(&mem).ok() && mem.free_bytes > (1536ULL << 20)) {
        const uint64_t usable = mem.free_bytes - (1536ULL << 20);
        if (bytes_per_slot > 0 && bytes_per_slot * opts_.max_slots > usable) {
            const uint32_t fit_slots = static_cast<uint32_t>(usable / bytes_per_slot);
            if (fit_slots >= 1u) {
                opts_.max_slots = fit_slots;
            }
        }
    }

    slots_.resize(opts_.max_slots);
    for (uint32_t s = 0; s < opts_.max_slots; ++s) {
        slots_[s].layers.resize(cfg.num_layers);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const bool is_full = cfg.is_full(l);
            const uint32_t cap = is_full ? opts_.max_model_len : cfg.sliding_window;
            const uint64_t kv_bytes = static_cast<uint64_t>(cap) * KV * sizeof(uint16_t);
            slots_[s].layers[l].cap     = cap;
            slots_[s].layers[l].is_ring = !is_full;
            MGG_TRY(alloc(kv_bytes, &slots_[s].layers[l].k));
            MGG_TRY(alloc(kv_bytes, &slots_[s].layers[l].v));
        }
        if (df_w_) {
            const uint64_t df_kv = static_cast<uint64_t>(df_w_->cfg.num_kv_heads) * df_w_->cfg.head_dim;
            const uint64_t ring_bytes = static_cast<uint64_t>(df_ring_cap) * df_kv * sizeof(uint16_t);
            slots_[s].df_rings.resize(df_w_->cfg.num_layers);
            for (uint32_t l = 0; l < df_w_->cfg.num_layers; ++l) {
                slots_[s].df_rings[l].cap     = df_ring_cap;
                slots_[s].df_rings[l].is_ring = true;
                MGG_TRY(alloc(ring_bytes, &slots_[s].df_rings[l].k));
                MGG_TRY(alloc(ring_bytes, &slots_[s].df_rings[l].v));
            }
        }
    }

    return Status::Ok();
}

void MuseGlimmerGraph::reset_slot(uint32_t /*slot_id*/) noexcept {}

Status MuseGlimmerGraph::nvfp4_linear(const MgDeviceNvfp4Linear& lin, DeviceView x_bf16, DeviceView out_buf,
                                      uint32_t rows, bool out_is_f32, bool force_exact) {
    HipStream& s = dev_.compute_stream();
    if (force_exact || rows <= kGemmRowThreshold) {
        return launch_mg_nvfp4_gemv(s, x_bf16, lin.weight.view(), lin.block_scale.view(), lin.scale_2,
                                    out_buf, rows, lin.rows, lin.cols, out_is_f32);
    }

    // Prefill path (rows > 16): tile-dequantize NVFP4 weights -> BF16 with scale 1.0f (exact E2M1*E4M3)
    // and pass `lin.scale_2` as the hipBLASLt GEMM `alpha` to avoid BF16 weight_scale_2 rounding!
    const uint32_t max_tile_n = static_cast<uint32_t>(
        std::min<uint64_t>(lin.rows, d_dequant_tile_.size() / (static_cast<uint64_t>(lin.cols) * sizeof(uint16_t))));
    if (max_tile_n >= lin.rows) {
        MGG_TRY(launch_mg_dequant_nvfp4_to_bf16(s, lin.weight.view(), lin.block_scale.view(), 1.0f,
                                                d_dequant_tile_.view(), 0u, lin.rows, lin.cols));
        if (out_is_f32) {
            return dev_.blaslt().gemm_bf16_to_f32(s, x_bf16, d_dequant_tile_.view(), out_buf,
                                                  rows, lin.rows, lin.cols, false, true, lin.scale_2, 0.0f);
        }
        return dev_.blaslt().gemm_bf16_to_bf16(s, x_bf16, d_dequant_tile_.view(), out_buf,
                                               rows, lin.rows, lin.cols, false, true, lin.scale_2, 0.0f);
    }

    return launch_mg_nvfp4_gemv(s, x_bf16, lin.weight.view(), lin.block_scale.view(), lin.scale_2,
                                out_buf, rows, lin.rows, lin.cols, out_is_f32);
}

Status MuseGlimmerGraph::forward_rows(uint32_t slot_id, std::span<const int32_t> tokens, uint32_t pos0,
                                      bool commit_kv, bool want_logits_all, bool want_logits_last,
                                      bool want_argmax_all, bool want_taps, MgStepOutput* out) {
    if (slot_id >= slots_.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: slot_id out of range");
    }
    const uint32_t rows = static_cast<uint32_t>(tokens.size());
    if (rows == 0u || rows > opts_.prefill_chunk) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: invalid row count");
    }
    if (!commit_kv && rows > opts_.max_verify_rows) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: verify rows exceed cap");
    }
    if (static_cast<uint64_t>(pos0) + rows > opts_.max_model_len) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: exceeds max_model_len");
    }
    if ((want_logits_all || want_argmax_all) && rows > opts_.max_verify_rows) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: multi-row logits exceed cap");
    }

    MGG_TRY(dev_.set_current());
    HipStream& s   = dev_.compute_stream();
    const auto& cfg = w_.cfg;
    const uint32_t H  = cfg.hidden_size;
    const uint32_t I  = cfg.intermediate_size;
    const uint32_t Q  = static_cast<uint32_t>(cfg.q_dim());
    const uint32_t KV = static_cast<uint32_t>(cfg.kv_dim());
    const uint32_t V  = cfg.vocab_size;

    // 1. Upload token IDs and compute target embed_tokens + weightless embed_norm(1e-5).
    MGG_TRY(s.upload_sync(tokens.data(), d_tokens_.view(), static_cast<uint64_t>(rows) * sizeof(int32_t)));
    MGG_TRY(launch_mg_embed_nvfp4(s, d_tokens_.view(), w_.embed_tokens.weight.view(),
                                  w_.embed_tokens.block_scale.view(), w_.embed_tokens.scale_2,
                                  d_h_.view(), rows, H, w_.vocab_begin, w_.vocab_local,
                                  /*apply_embed_norm=*/true, cfg.rms_norm_eps));

    // 2. 52 Transformer layers (force exact GEMV on speculative verify for 100% T=0 parity with R=1 decode).
    const bool force_exact = !commit_kv;
    SlotState& slot = slots_[slot_id];
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw      = w_.layers[l];
        const auto& kv_slot = slot.layers[l];
        const bool  is_full = cfg.is_full(l);

        // Input CenteredRMSNorm (eps=1e-5).
        MGG_TRY(launch_mg_centered_rmsnorm(s, d_h_.view(), lw.input_ln.view(), d_x_.view(), rows, H, cfg.rms_norm_eps));

        // Q, Gate, K, V projections.
        DeviceView k_step = commit_kv ? d_k_tmp_.view() : d_verify_k_[l].view();
        DeviceView v_step = commit_kv ? d_v_tmp_.view() : d_verify_v_[l].view();
        MGG_TRY(nvfp4_linear(lw.q_proj, d_x_.view(), d_q_.view(), rows, false, force_exact));
        MGG_TRY(nvfp4_linear(lw.gate_proj_attn, d_x_.view(), d_gate_attn_.view(), rows, false, force_exact));
        MGG_TRY(nvfp4_linear(lw.k_proj, d_x_.view(), k_step, rows, false, force_exact));
        MGG_TRY(nvfp4_linear(lw.v_proj, d_x_.view(), v_step, rows, false, force_exact));

        // Weightless QK RMSNorm (Q scaled by 3.87, K scaled by 1.0) + NeoX RoPE on SWA layers ONLY.
        MGG_TRY(launch_mg_qk_norm_rope(s, d_q_.view(), rows, cfg.num_heads, cfg.head_dim, pos0,
                                       cfg.rms_norm_eps, cfg.qk_scale_factor, cfg.rope_theta, !is_full));
        MGG_TRY(launch_mg_qk_norm_rope(s, k_step, rows, cfg.num_kv_heads, cfg.head_dim, pos0,
                                       cfg.rms_norm_eps, 1.0f, cfg.rope_theta, !is_full));

        // Causal GQA attention + fused sigmoid(gate) reading history < pos0 from cache & >= pos0 from step buffer.
        MGG_TRY(launch_mg_gqa_attn(s, d_q_.view(), d_gate_attn_.view(), k_step, v_step,
                                   kv_slot.k.view(), kv_slot.v.view(), d_attn_out_.view(),
                                   rows, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, pos0,
                                   kv_slot.cap, cfg.sliding_window, is_full));

        // Commit K/V immediately on normal decode/prefill; defer on speculative verify!
        if (commit_kv) {
            MGG_TRY(launch_mg_kv_write(s, k_step, v_step, kv_slot.k.view(), kv_slot.v.view(),
                                       rows, cfg.num_kv_heads, cfg.head_dim, pos0, kv_slot.cap, kv_slot.is_ring));
        }

        // O projection + post_attention_layernorm (eps=1e-8!) + residual add.
        MGG_TRY(nvfp4_linear(lw.o_proj, d_attn_out_.view(), d_o_out_.view(), rows, false, force_exact));
        MGG_TRY(launch_mg_residual_centered_rmsnorm(s, d_o_out_.view(), lw.post_attn_ln.view(), d_h_.view(),
                                                    rows, H, cfg.post_norm_eps));

        // Pre-FFN CenteredRMSNorm (eps=1e-5) + SwiGLU MLP + post_ffn_layernorm (eps=1e-8!) + residual add.
        MGG_TRY(launch_mg_centered_rmsnorm(s, d_h_.view(), lw.pre_ffn_ln.view(), d_x_.view(), rows, H, cfg.rms_norm_eps));
        MGG_TRY(nvfp4_linear(lw.mlp_gate_proj, d_x_.view(), d_mlp_gate_.view(), rows, false, force_exact));
        MGG_TRY(nvfp4_linear(lw.mlp_up_proj, d_x_.view(), d_mlp_up_.view(), rows, false, force_exact));
        MGG_TRY(launch_mg_swiglu(s, d_mlp_gate_.view(), d_mlp_up_.view(), d_mlp_gate_.view(), rows * I));
        MGG_TRY(nvfp4_linear(lw.mlp_down_proj, d_mlp_gate_.view(), d_mlp_down_.view(), rows, false, force_exact));
        MGG_TRY(launch_mg_residual_centered_rmsnorm(s, d_mlp_down_.view(), lw.post_ffn_ln.view(), d_h_.view(),
                                                    rows, H, cfg.post_norm_eps));

        // Optional DFlash-2 tap export at target_layer_ids.
        if (want_taps && df_w_ && tap_slot_for_layer_[l] >= 0) {
            MGG_TRY(launch_mg_df_capture_tap(s, d_h_.view(), d_taps_.view(), rows, H,
                                             static_cast<uint32_t>(tap_slot_for_layer_[l]),
                                             static_cast<uint32_t>(df_w_->cfg.target_layer_ids.size())));
        }
        (void)Q;
        (void)KV;
    }

    if (!commit_kv) {
        last_verify_rows_ = rows;
    }

    // Non-null `out` always computes at least last-row greedy argmax; non-final prefill chunks pass `nullptr`.
    if (!out) {
        return s.synchronize();
    }

    // 3. Final StandardRMSNorm (`x * w`, NOT `1 + w`!) + LM head + argmax / softcap.
    const bool all_rows = want_logits_all || want_argmax_all;
    const uint32_t head_rows = all_rows ? rows : 1u;
    const uint64_t h_off_bytes = all_rows ? 0ULL : static_cast<uint64_t>(rows - 1u) * H * sizeof(uint16_t);
    DeviceView h_head = d_h_.view(h_off_bytes, static_cast<uint64_t>(head_rows) * H * sizeof(uint16_t));

    MGG_TRY(launch_mg_standard_rmsnorm(s, h_head, w_.final_norm.view(), d_x_.view(), head_rows, H, cfg.rms_norm_eps));
    MGG_TRY(nvfp4_linear(w_.lm_head, d_x_.view(), d_logits_f32_.view(), head_rows, /*out_is_f32=*/true, force_exact));

    // Greedy argmax on pre-softcap logits (softcap is strictly monotonic!).
    MGG_TRY(launch_mg_argmax_f32(s, d_logits_f32_.view(), d_argmax_ids_.view(), d_argmax_vals_.view(),
                                 head_rows, w_.vocab_local, w_.vocab_begin));

    out->argmax_ids.resize(head_rows);
    out->argmax_vals.resize(head_rows);
    MGG_TRY(s.download_sync(d_argmax_ids_.view(), out->argmax_ids.data(),
                            static_cast<uint64_t>(head_rows) * sizeof(int32_t)));
    MGG_TRY(s.download_sync(d_argmax_vals_.view(), out->argmax_vals.data(),
                            static_cast<uint64_t>(head_rows) * sizeof(float)));

    if (want_logits_all || want_logits_last) {
        const uint32_t total_l = head_rows * V;
        MGG_TRY(launch_mg_logit_softcap(s, d_logits_f32_.view(), d_logits_f32_.view(), total_l,
                                        cfg.output_multiplier, cfg.final_softcap));
        out->logits_f32.resize(total_l);
        MGG_TRY(s.download_sync(d_logits_f32_.view(), out->logits_f32.data(),
                                static_cast<uint64_t>(total_l) * sizeof(float)));
    } else {
        out->logits_f32.clear();
    }

    return Status::Ok();
}

Status MuseGlimmerGraph::commit_verify_kv(uint32_t slot_id, uint32_t pos0, uint32_t n_commit) {
    if (slot_id >= slots_.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_kv: slot_id out of range");
    }
    if (n_commit == 0u) return Status::Ok();
    if (n_commit > last_verify_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_kv: n_commit > staged rows");
    }
    MGG_TRY(dev_.set_current());
    HipStream& s = dev_.compute_stream();
    const auto& cfg = w_.cfg;
    SlotState& slot = slots_[slot_id];
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& kv_slot = slot.layers[l];
        MGG_TRY(launch_mg_kv_write(s, d_verify_k_[l].view(), d_verify_v_[l].view(),
                                   kv_slot.k.view(), kv_slot.v.view(),
                                   n_commit, cfg.num_kv_heads, cfg.head_dim, pos0,
                                   kv_slot.cap, kv_slot.is_ring));
    }
    return s.synchronize();
}

Status MuseGlimmerGraph::dflash_ingest(uint32_t slot_id, uint32_t pos0, uint32_t n_rows) {
    if (!df_w_) return Status::Err(ErrorCode::Unsupported, "dflash_ingest: DFlash-2 not loaded");
    if (slot_id >= slots_.size()) return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest: bad slot_id");
    if (n_rows == 0u) return Status::Ok();
    if (n_rows > opts_.prefill_chunk) return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest: n_rows too large");

    MGG_TRY(dev_.set_current());
    HipStream& s = dev_.compute_stream();
    const auto& dc = df_w_->cfg;
    const uint32_t H = dc.hidden_size;

    // fc(taps [n_rows, T*H]) -> hidden_norm -> per-layer K/V proj -> k_norm + RoPE -> drafter KV ring.
    MGG_TRY(nvfp4_linear(df_w_->fc, d_taps_.view(), d_df_h_.view(), n_rows, false));
    MGG_TRY(launch_mg_standard_rmsnorm(s, d_df_h_.view(), df_w_->hidden_norm.view(), d_df_nin_.view(),
                                       n_rows, H, dc.rms_norm_eps));

    SlotState& slot = slots_[slot_id];
    for (uint32_t l = 0; l < dc.num_layers; ++l) {
        const auto& L    = df_w_->layers[l];
        const auto& ring = slot.df_rings[l];
        MGG_TRY(nvfp4_linear(L.k_proj, d_df_nin_.view(), d_df_k_.view(), n_rows, false));
        MGG_TRY(nvfp4_linear(L.v_proj, d_df_nin_.view(), d_df_v_.view(), n_rows, false));
        MGG_TRY(launch_mg_df_qk_norm_rope_ring(s, DeviceView{}, d_df_k_.view(), d_df_v_.view(),
                                               DeviceView{}, L.k_norm.view(), DeviceView{},
                                               ring.k.view(), ring.v.view(),
                                               n_rows, /*q_heads=*/0u, dc.num_kv_heads, dc.head_dim,
                                               pos0, ring.cap, dc.rms_norm_eps, dc.rope_theta));
    }
    return s.synchronize();
}

Status MuseGlimmerGraph::dflash_propose(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                                        uint32_t draft_k, MgDFlashDraft* out) {
    if (!df_w_) return Status::Err(ErrorCode::Unsupported, "dflash_propose: DFlash-2 not loaded");
    if (!out || slot_id >= slots_.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash_propose: invalid args");
    }
    const uint32_t max_k = dflash_max_draft_k();
    if (draft_k == 0u || draft_k > max_k) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash_propose: draft_k out of drafter block range");
    }

    MGG_TRY(dev_.set_current());
    HipStream& s = dev_.compute_stream();
    const auto& dc = df_w_->cfg;
    const uint32_t H = dc.hidden_size;
    const uint32_t I = dc.intermediate_size;
    const uint32_t B = draft_k + 1u; // [anchor, mask, ..., mask]
    const uint32_t kpn = 2u * dc.conv_kernel_size * (H / dc.conv_group_size);

    std::vector<int32_t> block_tokens(B, dc.mask_token_id);
    block_tokens[0] = anchor_token;
    MGG_TRY(validate_dflash_draft_block(draft_k, block_tokens, /*target=*/true, /*drafter=*/false));
    MGG_TRY(s.upload_sync(block_tokens.data(), d_tokens_.view(), static_cast<uint64_t>(B) * sizeof(int32_t)));

    // 1. Raw un-normed target embed_tokens (NO embed_norm!).
    MGG_TRY(launch_mg_embed_nvfp4(s, d_tokens_.view(), w_.embed_tokens.weight.view(),
                                  w_.embed_tokens.block_scale.view(), w_.embed_tokens.scale_2,
                                  d_df_h_.view(), B, H, w_.vocab_begin, w_.vocab_local,
                                  /*apply_embed_norm=*/false, dc.rms_norm_eps));

    // 2. 5 DFlash-2 drafter layers (non-causal sliding-window block attention + dynamic convs).
    SlotState& slot = slots_[slot_id];
    for (uint32_t l = 0; l < dc.num_layers; ++l) {
        const auto& L    = df_w_->layers[l];
        const auto& ring = slot.df_rings[l];

        MGG_TRY(launch_mg_standard_rmsnorm(s, d_df_h_.view(), L.input_ln.view(), d_df_nin_.view(),
                                           B, H, dc.rms_norm_eps));
        MGG_TRY(launch_mg_df_bf16_linear(s, d_df_nin_.view(), L.attn_conv_kp.view(), d_df_kp_.view(),
                                         B, kpn, H, false));
        MGG_TRY(launch_mg_df_dyn_conv(s, d_df_nin_.view(), d_df_kp_.view(), L.attn_conv_base.view(),
                                      d_df_conv_in_.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                      /*side=*/0u, /*add_to_res=*/false));

        MGG_TRY(nvfp4_linear(L.q_proj, d_df_conv_in_.view(), d_df_q_.view(), B, false));
        MGG_TRY(nvfp4_linear(L.k_proj, d_df_conv_in_.view(), d_df_k_.view(), B, false));
        MGG_TRY(nvfp4_linear(L.v_proj, d_df_conv_in_.view(), d_df_v_.view(), B, false));

        MGG_TRY(launch_mg_df_qk_norm_rope_ring(s, d_df_q_.view(), d_df_k_.view(), d_df_v_.view(),
                                               L.q_norm.view(), L.k_norm.view(), d_df_q_rot_.view(),
                                               ring.k.view(), ring.v.view(), B, dc.num_q_heads,
                                               dc.num_kv_heads, dc.head_dim, anchor_pos, ring.cap,
                                               dc.rms_norm_eps, dc.rope_theta));
        MGG_TRY(launch_mg_df_block_attn(s, d_df_q_rot_.view(), ring.k.view(), ring.v.view(),
                                        d_df_attn_.view(), B, dc.num_q_heads, dc.num_kv_heads,
                                        dc.head_dim, anchor_pos, ring.cap, dc.sliding_window, dc.is_causal));

        MGG_TRY(nvfp4_linear(L.o_proj, d_df_attn_.view(), d_df_o_.view(), B, false));
        MGG_TRY(launch_mg_df_dyn_conv(s, d_df_o_.view(), d_df_kp_.view(), L.attn_conv_base.view(),
                                      d_df_h_.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                      /*side=*/1u, /*add_to_res=*/true));

        MGG_TRY(launch_mg_standard_rmsnorm(s, d_df_h_.view(), L.post_attn_ln.view(), d_df_nin_.view(),
                                           B, H, dc.rms_norm_eps));
        MGG_TRY(launch_mg_df_bf16_linear(s, d_df_nin_.view(), L.mlp_conv_kp.view(), d_df_kp_.view(),
                                         B, kpn, H, false));
        MGG_TRY(launch_mg_df_dyn_conv(s, d_df_nin_.view(), d_df_kp_.view(), L.mlp_conv_base.view(),
                                      d_df_conv_in_.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                      /*side=*/0u, /*add_to_res=*/false));

        MGG_TRY(nvfp4_linear(L.mlp_gate_proj, d_df_conv_in_.view(), d_mlp_gate_.view(), B, false));
        MGG_TRY(nvfp4_linear(L.mlp_up_proj, d_df_conv_in_.view(), d_mlp_up_.view(), B, false));
        MGG_TRY(launch_mg_swiglu(s, d_mlp_gate_.view(), d_mlp_up_.view(), d_mlp_gate_.view(), B * I));
        MGG_TRY(nvfp4_linear(L.mlp_down_proj, d_mlp_gate_.view(), d_df_o_.view(), B, false));
        MGG_TRY(launch_mg_df_dyn_conv(s, d_df_o_.view(), d_df_kp_.view(), L.mlp_conv_base.view(),
                                      d_df_h_.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                      /*side=*/1u, /*add_to_res=*/true));
    }

    // 3. Final drafter StandardRMSNorm on draft rows [1..B-1], target lm_head -> top-16 -> candidate_selector.
    DeviceView h_draft = d_df_h_.view(static_cast<uint64_t>(H) * sizeof(uint16_t),
                                      static_cast<uint64_t>(draft_k) * H * sizeof(uint16_t));
    MGG_TRY(launch_mg_standard_rmsnorm(s, h_draft, df_w_->final_norm.view(), d_df_nin_.view(),
                                       draft_k, H, dc.rms_norm_eps));
    MGG_TRY(launch_mg_df_bf16_linear(s, d_df_nin_.view(), df_w_->sel_hidden_proj.view(), d_df_hp_.view(),
                                     draft_k, dc.selector_rank, H, /*out_is_f32=*/true));
    MGG_TRY(nvfp4_linear(w_.lm_head, d_df_nin_.view(), d_logits_f32_.view(), draft_k, /*out_is_f32=*/true));
    MGG_TRY(launch_mg_df_top16(s, d_logits_f32_.view(), d_df_top_sids_.view(), d_df_top_svals_.view(),
                               d_df_top_ids_.view(), d_df_top_vals_.view(), draft_k,
                               w_.vocab_local, w_.vocab_begin));
    MGG_TRY(launch_mg_df_selector(s, d_df_hp_.view(), df_w_->sel_pred_codebook.view(),
                                  df_w_->sel_succ_codebook.view(), d_df_top_ids_.view(),
                                  d_df_top_vals_.view(), anchor_token, draft_k, w_.cfg.vocab_size,
                                  dc.selector_rank, w_.cfg.output_multiplier, w_.cfg.final_softcap,
                                  d_df_pack_out_.view()));

    int32_t pack[33] = {};
    MGG_TRY(s.download_sync(d_df_pack_out_.view(), pack, sizeof(pack)));
    const uint32_t nk = static_cast<uint32_t>(std::clamp(pack[0], 0, static_cast<int32_t>(draft_k)));
    out->k = nk;
    out->ids.resize(nk);
    out->probs.resize(nk);
    for (uint32_t i = 0; i < nk; ++i) {
        out->ids[i] = pack[1u + i];
        float p = 0.0f;
        std::memcpy(&p, &pack[1u + kMgDfTopK + i], sizeof(float));
        out->probs[i] = p;
    }
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
