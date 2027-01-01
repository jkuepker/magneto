// models/muse_glimmer/src/mg_graph.cpp — Muse-Glimmer-1.5 GPU forward graph & DFlash-2 drafter
// supporting both TP=1 (1x R9700) and TP=2 (2x R9700 PCIe P2P via k_p2p::launch_p2p_allreduce),
// Split-KV wave32 decode/verify attention, BF16 WMMA FlashAttention + fused NVFP4 prefill, and
// paired single-device HipGraph capture/replay.

#include "mg_graph.hpp"

#include "mg_dflash_ops.hpp"
#include "mg_ops.hpp"
#include "mg_p2p_status.hpp"
#include "mg_prefill_wmma.hpp"

#include "magneto/model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#define MGG_TRY(expr)                        \
    do {                                     \
        ::magneto::Status _mgg_st = (expr);  \
        if (!_mgg_st.ok()) return _mgg_st;   \
    } while (0)

namespace magneto::muse_glimmer {

namespace {

constexpr uint32_t kGemmRowThreshold  = 16u;    // M <= 16 (incl. all verify rows) -> exact NVFP4 GEMV; M > 16 -> WMMA prefill
[[maybe_unused]] constexpr uint32_t kMgP2pBlocks = 8u; // 8 blocks/CUs per AllReduce -> low latency & zero deadlock
[[maybe_unused]] constexpr uint32_t kMgP2pPrefillBlocks = 64u; // [C2R1] one block per CU for the bulk prefill payloads
constexpr uint32_t kUploadRingDepth   = 16u;    // 16 x 512 B pinned slots -> race-free back-to-back async H2D
constexpr uint64_t kUploadSlotBytes   = 512u;   // [0..3]=pos0, [16..79]=tokens, [80..143]=depth, [144..207]=anc, [208..279]=path
constexpr uint64_t kUploadTokensOff   = 16u;
constexpr uint64_t kUploadDepthOff    = 80u;
constexpr uint64_t kUploadAncOff      = 144u;
constexpr uint64_t kUploadPathOff     = 208u;
constexpr uint64_t kDownloadBufBytes  = 20480u; // argmax + df_pack + df_lattice ids/scores
constexpr uint64_t kDownloadValsOff   = 64u;
constexpr uint64_t kDownloadPackOff   = 128u;
constexpr uint64_t kDownloadLatIdsOff = 512u;
constexpr uint64_t kDownloadLatScOff  = 1536u;
constexpr uint32_t kGraphWarmupSteps  = 1u;

inline bool host_arg_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    if (ia < 0) return false;
    if (ib < 0) return true;
    const float fa = std::isnan(va) ? -std::numeric_limits<float>::infinity() : va;
    const float fb = std::isnan(vb) ? -std::numeric_limits<float>::infinity() : vb;
    return (fa > fb) || (fa == fb && ia < ib);
}

bool env_flag_disabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

} // namespace

MuseGlimmerGraph::MuseGlimmerGraph(uint32_t tp, std::array<HipDevice*, 2> devs,
                                   std::array<MgDeviceTargetWeights, 2> weights,
                                   std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                                   const MgGraphOptions& opts)
    : tp_(tp),
      devs_(devs),
      df_w_(std::move(dflash_weights)),
      opts_(opts),
      graphs_enabled_(!env_flag_disabled("MAGNETO_MG_NO_GRAPHS")),
      w7_(mg_w7_flags_from_env()),
      c2r2_(mg_c2r2_flags_from_env()) {
    for (uint32_t r = 0; r < tp_; ++r) {
        ranks_[r].w = std::move(weights[r]);
    }
    if (ranks_[0].w.cfg.head_dim != 128u) {
        graphs_enabled_ = false; // tiny synthetic unit-test models stay eager
    }
}

MuseGlimmerGraph::~MuseGlimmerGraph() = default;

Status MuseGlimmerGraph::create(HipDevice& device, MgDeviceTargetWeights weights,
                                std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                                const MgGraphOptions& opts, std::unique_ptr<MuseGlimmerGraph>* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::create: null out");
    if (weights.tp != 1u || weights.rank != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::create: expected tp=1, rank=0");
    }
    MgGraphOptions eff = opts;
    eff.max_slots       = std::max(1u, eff.max_slots);
    eff.prefill_chunk   = std::clamp(eff.prefill_chunk, kMgPrefillChunkMin,
                                     mg_c2r1_prefill_chunk_cap(mg_c2r1_enabled("MAGNETO_NO_MG_C2R1_CHUNK4K")));
    eff.max_verify_rows = std::clamp(eff.max_verify_rows, 1u, 16u);
    eff.max_model_len   = std::max(eff.max_model_len, weights.cfg.sliding_window);

    std::array<MgDeviceTargetWeights, 2> ws{};
    ws[0] = std::move(weights);
    std::unique_ptr<MuseGlimmerGraph> g(
        new MuseGlimmerGraph(1u, {&device, nullptr}, std::move(ws), std::move(dflash_weights), eff));
    MGG_TRY(g->init_buffers());
    *out = std::move(g);
    return Status::Ok();
}

Status MuseGlimmerGraph::create_tp2(HipDevice& dev0, HipDevice& dev1,
                                    MgDeviceTargetWeights weights0, MgDeviceTargetWeights weights1,
                                    std::unique_ptr<MgDFlashDeviceWeights> dflash_weights,
                                    const MgGraphOptions& opts, std::unique_ptr<MuseGlimmerGraph>* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::create_tp2: null out");
#if !defined(MAGNETO_ENABLE_HIP)
    (void)dev0;
    (void)dev1;
    (void)weights0;
    (void)weights1;
    (void)dflash_weights;
    (void)opts;
    return Status::Err(ErrorCode::Unsupported, "MuseGlimmerGraph::create_tp2: built without MAGNETO_ENABLE_HIP");
#else
    if (weights0.tp != 2u || weights1.tp != 2u || weights0.rank != 0u || weights1.rank != 1u) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::create_tp2: expected tp=2 ranks 0 and 1");
    }
    if ((weights0.cfg.num_heads % 2u) != 0u || (weights0.cfg.num_kv_heads % 2u) != 0u ||
        (weights0.cfg.intermediate_size % 2u) != 0u || (weights0.cfg.vocab_size % 2u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::create_tp2: dims not divisible by 2");
    }
    MgGraphOptions eff = opts;
    eff.max_slots       = std::max(1u, eff.max_slots);
    eff.prefill_chunk   = std::clamp(eff.prefill_chunk, kMgPrefillChunkMin,
                                     mg_c2r1_prefill_chunk_cap(mg_c2r1_enabled("MAGNETO_NO_MG_C2R1_CHUNK4K")));
    eff.max_verify_rows = std::clamp(eff.max_verify_rows, 1u, 16u);
    eff.max_model_len   = std::max(eff.max_model_len, weights0.cfg.sliding_window);

    std::array<MgDeviceTargetWeights, 2> ws{};
    ws[0] = std::move(weights0);
    ws[1] = std::move(weights1);
    std::unique_ptr<MuseGlimmerGraph> g(
        new MuseGlimmerGraph(2u, {&dev0, &dev1}, std::move(ws), std::move(dflash_weights), eff));
    MGG_TRY(g->init_buffers());
    *out = std::move(g);
    return Status::Ok();
#endif
}

Status MuseGlimmerGraph::init_buffers() {
    const auto& cfg = ranks_[0].w.cfg;
    const uint64_t H        = cfg.hidden_size;
    const uint64_t I_local  = cfg.intermediate_size / tp_;
    const uint64_t Hq_local = cfg.num_heads / tp_;
    const uint64_t Q_local  = cfg.q_dim() / tp_;
    const uint64_t KV_local = cfg.kv_dim() / tp_;
    const uint64_t MVR      = opts_.max_verify_rows;
    const uint64_t fp8_cols = mg_c2r2_fp8_row_width(cfg.hidden_size, static_cast<uint32_t>(I_local),
                                                    static_cast<uint32_t>(Q_local));

    // [C2R1] VRAM guard for the larger prefill chunk: shrink it (never below 1024) unless the row-sized buffers of a
    // chunk leave room for one full KV slot and the allocator margin on every rank.
    if (opts_.prefill_chunk > kMgPrefillChunkLegacy) {
        const uint64_t taps = df_w_ ? df_w_->cfg.target_layer_ids.size() : 0u;
        // Worst rank (rank 0): activations, MLP halves, FP8 scratch, DFlash taps/conv/KV and the P2P receive ring.
        const uint64_t row_bytes =
            2u * (4u * H + 3u * Q_local + 2u * KV_local + 2u * I_local) + fp8_cols + 4u +
            (df_w_ ? 2u * H * (taps + 3u) + 4u * uint64_t(df_w_->cfg.num_kv_heads) * df_w_->cfg.head_dim : 0u) +
            (tp_ == 2u ? 8u * H : 0u);
        uint64_t kv_slot_bytes = 0u;
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            kv_slot_bytes += 2ULL * (cfg.is_full(l) ? opts_.max_model_len : cfg.sliding_window) * KV_local * 2u;
        }
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            HipMemInfo mem{};
            if (devs_[r]->mem_info(&mem).ok()) {
                opts_.prefill_chunk = mg_c2r1_fit_prefill_chunk(opts_.prefill_chunk, mem.free_bytes, row_bytes,
                                                                kv_slot_bytes + (1536ULL << 20));
            }
        }
    }
    const uint64_t P = opts_.prefill_chunk;

    total_vram_bytes_ = (df_w_ ? df_w_->total_bytes : 0ULL);
    for (uint32_t r = 0; r < tp_; ++r) {
        total_vram_bytes_ += ranks_[r].w.total_bytes;
    }

    auto alloc_on = [&](uint32_t r, uint64_t bytes, DeviceBuffer* buf) -> Status {
        const uint64_t sz = std::max<uint64_t>(bytes, 256u);
        MGG_TRY(devs_[r]->alloc_device(sz, buf));
        total_vram_bytes_ += sz;
        return Status::Ok();
    };

    // Allocate core activation, split-KV scratch & pinned step-staging buffers on every rank.
    for (uint32_t r = 0; r < tp_; ++r) {
        MGG_TRY(devs_[r]->set_current());
        RankState& rs = ranks_[r];
        const uint64_t V_local = rs.w.vocab_local;

        MGG_TRY(alloc_on(r, sizeof(uint32_t), &rs.d_pos0));
        MGG_TRY(alloc_on(r, P * sizeof(int32_t), &rs.d_tokens));
        MGG_TRY(alloc_on(r, MVR * sizeof(uint32_t), &rs.d_tree_depth));
        MGG_TRY(alloc_on(r, MVR * sizeof(uint32_t), &rs.d_tree_ancestors));
        MGG_TRY(alloc_on(r, (2u + MVR) * sizeof(uint32_t), &rs.d_commit_path));
        MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_h));
        MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_x));
        MGG_TRY(alloc_on(r, P * Q_local * sizeof(uint16_t), &rs.d_q));
        MGG_TRY(alloc_on(r, P * Q_local * sizeof(uint16_t), &rs.d_gate_attn));
        MGG_TRY(alloc_on(r, P * KV_local * sizeof(uint16_t), &rs.d_k_tmp));
        MGG_TRY(alloc_on(r, P * KV_local * sizeof(uint16_t), &rs.d_v_tmp));
        MGG_TRY(alloc_on(r, P * Q_local * sizeof(uint16_t), &rs.d_attn_out));
        MGG_TRY(alloc_on(r, MVR * Hq_local * kMgAttnMaxSplits * kMgAttnSplitStrideF * sizeof(float),
                         &rs.d_attn_split));
        MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_o_out));
        // On rank 0 with DFlash-2, DFlash MLP runs unsharded at full `cfg.intermediate_size`.
        const uint64_t mlp_scratch_i = (r == 0u && df_w_) ? std::max<uint64_t>(I_local, df_w_->cfg.intermediate_size)
                                                          : I_local;
        MGG_TRY(alloc_on(r, P * mlp_scratch_i * sizeof(uint16_t), &rs.d_mlp_gate));
        MGG_TRY(alloc_on(r, P * mlp_scratch_i * sizeof(uint16_t), &rs.d_mlp_up));
        MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_mlp_down));
        if (w7_.fp8_prefill) {
            MGG_TRY(alloc_on(r, P * fp8_cols, &rs.d_fp8_x));
            MGG_TRY(alloc_on(r, P * sizeof(float), &rs.d_fp8_scale));
        }

        MGG_TRY(alloc_on(r, MVR * V_local * sizeof(float), &rs.d_logits_f32));
        MGG_TRY(alloc_on(r, MVR * sizeof(int32_t), &rs.d_argmax_ids));
        MGG_TRY(alloc_on(r, MVR * sizeof(float), &rs.d_argmax_vals));

        MGG_TRY(devs_[r]->alloc_pinned(kUploadRingDepth * kUploadSlotBytes, &rs.h_upload_ring));
        MGG_TRY(devs_[r]->alloc_pinned(kDownloadBufBytes, &rs.h_download_buf));
        std::memset(rs.h_upload_ring.host_ptr(), 0, static_cast<size_t>(rs.h_upload_ring.size()));
        std::memset(rs.h_download_buf.host_ptr(), 0, static_cast<size_t>(rs.h_download_buf.size()));

        rs.d_verify_k.resize(cfg.num_layers);
        rs.d_verify_v.resize(cfg.num_layers);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            MGG_TRY(alloc_on(r, MVR * KV_local * sizeof(uint16_t), &rs.d_verify_k[l]));
            MGG_TRY(alloc_on(r, MVR * KV_local * sizeof(uint16_t), &rs.d_verify_v[l]));
        }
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

        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            RankState& rs = ranks_[r];
            MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_df_h));
            MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_df_nin));
            MGG_TRY(alloc_on(r, kMgDfTopChunks * 15u * kMgDfTopK * sizeof(int32_t), &rs.d_df_top_sids));
            MGG_TRY(alloc_on(r, kMgDfTopChunks * 15u * kMgDfTopK * sizeof(float), &rs.d_df_top_svals));
            MGG_TRY(alloc_on(r, 15u * kMgDfTopK * sizeof(int32_t), &rs.d_df_top_ids));
            MGG_TRY(alloc_on(r, 15u * kMgDfTopK * sizeof(float), &rs.d_df_top_vals));
            MGG_TRY(alloc_on(r, 4u * 15u * kMgDfTopK * sizeof(float), &rs.d_df_top_p2p));
            if (r == 0u) {
                MGG_TRY(alloc_on(r, P * n_taps * H * sizeof(uint16_t), &rs.d_taps));
                MGG_TRY(alloc_on(r, MVR * n_taps * H * sizeof(uint16_t), &rs.d_taps_gather));
                MGG_TRY(alloc_on(r, P * H * sizeof(uint16_t), &rs.d_df_conv_in));
                MGG_TRY(alloc_on(r, 16u * kpn * sizeof(uint16_t), &rs.d_df_kp));
                MGG_TRY(alloc_on(r, 16u * df_q * sizeof(uint16_t), &rs.d_df_q));
                MGG_TRY(alloc_on(r, 16u * df_q * sizeof(uint16_t), &rs.d_df_q_rot));
                MGG_TRY(alloc_on(r, P * df_kv * sizeof(uint16_t), &rs.d_df_k));
                MGG_TRY(alloc_on(r, P * df_kv * sizeof(uint16_t), &rs.d_df_v));
                MGG_TRY(alloc_on(r, 16u * df_q * sizeof(uint16_t), &rs.d_df_attn));
                MGG_TRY(alloc_on(r, 16u * dc.num_q_heads * kMgDfAttnMaxSplits * kMgDfSplitStrideF * sizeof(float),
                                 &rs.d_df_attn_split));
                MGG_TRY(alloc_on(r, 16u * H * sizeof(uint16_t), &rs.d_df_o));
                MGG_TRY(alloc_on(r, 15u * dc.selector_rank * sizeof(float), &rs.d_df_hp));
                MGG_TRY(alloc_on(r, 33u * sizeof(int32_t), &rs.d_df_pack_out));
                MGG_TRY(alloc_on(r, 15u * kMgDfTopK * kMgDfTopK * sizeof(float), &rs.d_df_lattice));
            }
        }
    }

    // Initialize PCIe P2P AllReduce states when TP=2.
#if defined(MAGNETO_ENABLE_HIP)
    if (tp_ == 2u) {
        // [C2R1] With the prefill state, chunks above MVR rows go through `ar_pf_` and `ar_` only carries small steps.
        const bool     pf_state = P > MVR && mg_c2r1_enabled("MAGNETO_NO_MG_C2R1_PF_P2P");
        const uint64_t max_payload = std::max<uint64_t>(
            (pf_state ? MVR : std::max<uint64_t>(P, MVR)) * H * sizeof(float),
            4u * 15u * kMgDfTopK * sizeof(float));
        for (uint32_t r = 0; r < 2u; ++r) {
            MGG_TRY(devs_[r]->set_current());
            MGG_TRY(k_p2p::p2p_allreduce_create(*devs_[r], static_cast<int32_t>(r), max_payload,
                                                kMgP2pBlocks, &ar_[r]));
            ar_[r].spin_limit = opts_.p2p_spin_limit;
            total_vram_bytes_ += ar_[r].recv.size() + ar_[r].flags.size() + ar_[r].ctrl.size();
        }
        MGG_TRY(k_p2p::p2p_allreduce_connect(ar_[0], ar_[1]));
        MGG_TRY(k_p2p::p2p_allreduce_reset(devs_[0]->compute_stream(), ar_[0],
                                           devs_[1]->compute_stream(), ar_[1]));
        if (pf_state) {
            for (uint32_t r = 0; r < 2u; ++r) {
                MGG_TRY(devs_[r]->set_current());
                MGG_TRY(k_p2p::p2p_allreduce_create(*devs_[r], static_cast<int32_t>(r), P * H * sizeof(uint16_t),
                                                    kMgP2pPrefillBlocks, &ar_pf_[r]));
                ar_pf_[r].spin_limit = opts_.p2p_spin_limit;
                total_vram_bytes_ += ar_pf_[r].recv.size() + ar_pf_[r].flags.size() + ar_pf_[r].ctrl.size();
            }
            MGG_TRY(k_p2p::p2p_allreduce_connect(ar_pf_[0], ar_pf_[1]));
            MGG_TRY(k_p2p::p2p_allreduce_reset(devs_[0]->compute_stream(), ar_pf_[0],
                                               devs_[1]->compute_stream(), ar_pf_[1]));
        }
        if (w7_.decode_fuse) {
            const uint64_t w7_payload = kMgW7ExactMaxRows * mg_w7_ar_row_stride(static_cast<uint32_t>(H));
            for (uint32_t r = 0; r < 2u; ++r) {
                MGG_TRY(devs_[r]->set_current());
                MGG_TRY(k_p2p::p2p_allreduce_create(*devs_[r], static_cast<int32_t>(r), w7_payload,
                                                    kMgP2pBlocks, &ar_w7_[r]));
                ar_w7_[r].spin_limit = opts_.p2p_spin_limit;
                total_vram_bytes_ += ar_w7_[r].recv.size() + ar_w7_[r].flags.size() + ar_w7_[r].ctrl.size();
            }
            MGG_TRY(k_p2p::p2p_allreduce_connect(ar_w7_[0], ar_w7_[1]));
            MGG_TRY(k_p2p::p2p_allreduce_reset(devs_[0]->compute_stream(), ar_w7_[0],
                                               devs_[1]->compute_stream(), ar_w7_[1]));
        }
    }
#endif

    // Per-slot KV cache sizing (OOM-safe guard against minimum available free VRAM across ranks).
    uint64_t bytes_per_slot_r0 = 0;
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const uint32_t cap = cfg.is_full(l) ? opts_.max_model_len : cfg.sliding_window;
        bytes_per_slot_r0 += 2ULL * cap * KV_local * sizeof(uint16_t);
    }
    uint32_t df_ring_cap = 0;
    if (df_w_) {
        df_ring_cap = df_w_->cfg.sliding_window + df_w_->cfg.block_size;
        const uint64_t df_kv = static_cast<uint64_t>(df_w_->cfg.num_kv_heads) * df_w_->cfg.head_dim;
        bytes_per_slot_r0 += 2ULL * df_w_->cfg.num_layers * df_ring_cap * df_kv * sizeof(uint16_t);
    }

    uint64_t min_free = std::numeric_limits<uint64_t>::max();
    for (uint32_t r = 0; r < tp_; ++r) {
        MGG_TRY(devs_[r]->set_current());
        HipMemInfo mem{};
        if (devs_[r]->mem_info(&mem).ok()) {
            min_free = std::min(min_free, mem.free_bytes);
        }
    }
    // [C2R2] `min_free` covers both ranks, so they always agree. Unknown or too little free memory means one slot.
    opts_.max_slots = mg_c2r2_fit_slots(opts_.max_slots,
                                        min_free == std::numeric_limits<uint64_t>::max() ? 0u : min_free,
                                        /*reserve=*/1536ULL << 20, bytes_per_slot_r0);

    for (uint32_t r = 0; r < tp_; ++r) {
        MGG_TRY(devs_[r]->set_current());
        RankState& rs = ranks_[r];
        rs.slots.resize(opts_.max_slots);
        for (uint32_t s = 0; s < opts_.max_slots; ++s) {
            rs.slots[s].layers.resize(cfg.num_layers);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const bool is_full = cfg.is_full(l);
                const uint32_t cap = is_full ? opts_.max_model_len : cfg.sliding_window;
                const uint64_t kv_bytes = static_cast<uint64_t>(cap) * KV_local * sizeof(uint16_t);
                rs.slots[s].layers[l].cap     = cap;
                rs.slots[s].layers[l].is_ring = !is_full;
                MGG_TRY(alloc_on(r, kv_bytes, &rs.slots[s].layers[l].k));
                MGG_TRY(alloc_on(r, kv_bytes, &rs.slots[s].layers[l].v));
            }
            if (r == 0u && df_w_) {
                const uint64_t df_kv = static_cast<uint64_t>(df_w_->cfg.num_kv_heads) * df_w_->cfg.head_dim;
                const uint64_t ring_bytes = static_cast<uint64_t>(df_ring_cap) * df_kv * sizeof(uint16_t);
                rs.slots[s].df_rings.resize(df_w_->cfg.num_layers);
                for (uint32_t l = 0; l < df_w_->cfg.num_layers; ++l) {
                    rs.slots[s].df_rings[l].cap     = df_ring_cap;
                    rs.slots[s].df_rings[l].is_ring = true;
                    MGG_TRY(alloc_on(r, ring_bytes, &rs.slots[s].df_rings[l].k));
                    MGG_TRY(alloc_on(r, ring_bytes, &rs.slots[s].df_rings[l].v));
                }
            }
        }
    }

    return Status::Ok();
}

void MuseGlimmerGraph::reset_slot(uint32_t /*slot_id*/) noexcept {}

Status MuseGlimmerGraph::sync_all_ranks() {
    for (uint32_t r = 0; r < tp_; ++r) {
        MGG_TRY(devs_[r]->set_current());
        MGG_TRY(devs_[r]->compute_stream().synchronize());
    }
    return Status::Ok();
}

Status MuseGlimmerGraph::check_p2p_errors() {
#if defined(MAGNETO_ENABLE_HIP)
    if (tp_ != 2u || opts_.p2p_spin_limit == 0u) return Status::Ok();
    const std::array<std::pair<const char*, const std::array<k_p2p::P2PAllReduceState, 2>*>, 3> channels{
        {{"main", &ar_}, {"prefill", &ar_pf_}, {"ar_norm", &ar_w7_}}};
    for (const auto& [name, ar] : channels) {
        for (uint32_t r = 0; r < 2u; ++r) {
            if (!(*ar)[r].created()) continue;
            MGG_TRY(devs_[r]->set_current());
            uint32_t err = 0u;
            MGG_TRY(k_p2p::p2p_allreduce_read_error(devs_[r]->compute_stream(), (*ar)[r], &err));
            if (Status st = mg_p2p_error_status(name, r, err); !st.ok()) {
                p2p_poisoned_ = true;
                return st;
            }
        }
    }
#endif
    return Status::Ok();
}

Status MuseGlimmerGraph::upload_step_inputs(uint32_t n_ranks, uint32_t pos0,
                                            std::span<const int32_t> tokens,
                                            std::span<const uint32_t> tree_depths,
                                            std::span<const uint32_t> tree_ancestors,
                                            std::span<const uint32_t> commit_path) {
    const uint32_t slot       = (upload_ring_seq_++) & (kUploadRingDepth - 1u);
    const uint64_t off        = static_cast<uint64_t>(slot) * kUploadSlotBytes;
    const uint64_t tok_bytes  = static_cast<uint64_t>(tokens.size()) * sizeof(int32_t);
    const uint64_t dep_bytes  = static_cast<uint64_t>(tree_depths.size()) * sizeof(uint32_t);
    const uint64_t anc_bytes  = static_cast<uint64_t>(tree_ancestors.size()) * sizeof(uint32_t);
    const uint64_t path_bytes = static_cast<uint64_t>(commit_path.size()) * sizeof(uint32_t);
    for (uint32_t r = 0; r < n_ranks; ++r) {
        MGG_TRY(devs_[r]->set_current());
        RankState& rs = ranks_[r];
        auto* base = static_cast<uint8_t*>(rs.h_upload_ring.host_ptr()) + off;
        std::memcpy(base, &pos0, sizeof(uint32_t));
        MGG_TRY(devs_[r]->compute_stream().upload_async(
            rs.h_upload_ring.view(off, sizeof(uint32_t)), rs.d_pos0.view(), sizeof(uint32_t)));
        if (tok_bytes > 0u) {
            std::memcpy(base + kUploadTokensOff, tokens.data(), static_cast<size_t>(tok_bytes));
            MGG_TRY(devs_[r]->compute_stream().upload_async(
                rs.h_upload_ring.view(off + kUploadTokensOff, tok_bytes), rs.d_tokens.view(), tok_bytes));
        }
        if (dep_bytes > 0u) {
            std::memcpy(base + kUploadDepthOff, tree_depths.data(), static_cast<size_t>(dep_bytes));
            MGG_TRY(devs_[r]->compute_stream().upload_async(
                rs.h_upload_ring.view(off + kUploadDepthOff, dep_bytes), rs.d_tree_depth.view(), dep_bytes));
        }
        if (anc_bytes > 0u) {
            std::memcpy(base + kUploadAncOff, tree_ancestors.data(), static_cast<size_t>(anc_bytes));
            MGG_TRY(devs_[r]->compute_stream().upload_async(
                rs.h_upload_ring.view(off + kUploadAncOff, anc_bytes), rs.d_tree_ancestors.view(), anc_bytes));
        }
        if (path_bytes > 0u) {
            std::memcpy(base + kUploadPathOff, commit_path.data(), static_cast<size_t>(path_bytes));
            MGG_TRY(devs_[r]->compute_stream().upload_async(
                rs.h_upload_ring.view(off + kUploadPathOff, path_bytes), rs.d_commit_path.view(), path_bytes));
        }
    }
    return Status::Ok();
}

Status MuseGlimmerGraph::run_paired_graphed(const HipGraphKey& key, bool single_rank0,
                                            const std::function<Status()>& body, const char* what) {
    const uint32_t n_ranks = single_rank0 ? 1u : tp_;
    if (!single_rank0 && p2p_poisoned_) {
        return Status::Err(ErrorCode::BackendError, std::string(what) + ": graph poisoned by prior P2P error");
    }
    auto replay = [&](const MgPairedGraph& pg) -> Status {
        for (uint32_t r = 0; r < n_ranks; ++r) {
            MGG_TRY(devs_[r]->set_current());
            Status ls = devs_[r]->compute_stream().launch_graph(*pg.g[r]);
            if (!ls.ok()) {
                if (!single_rank0 && tp_ > 1u) p2p_poisoned_ = true;
                return ls;
            }
        }
        return Status::Ok();
    };

    if (!graphs_enabled_) {
        ++graph_misses_;
        return body();
    }

    MgPairedGraph& pg = graph_cache_[key];
    if (pg.g[0]) {
        MGG_TRY(replay(pg));
        ++graph_hits_;
        return Status::Ok();
    }
    if (pg.disabled || pg.seen < kGraphWarmupSteps) {
        MGG_TRY(body());
        if (!pg.disabled) ++pg.seen;
        ++graph_misses_;
        return Status::Ok();
    }

    // Paired single-device stream capture (nothing executes during capture, so P2P spin-waits cannot hang).
    const bool was_poisoned = p2p_poisoned_;
    uint32_t   begun        = 0;
    Status     cs           = Status::Ok();
    for (uint32_t r = 0; r < n_ranks && cs.ok(); ++r) {
        cs = devs_[r]->set_current();
        if (cs.ok()) cs = devs_[r]->compute_stream().begin_capture();
        if (cs.ok()) ++begun;
    }
    if (cs.ok()) cs = body();
    for (uint32_t r = 0; r < begun; ++r) {
        (void)devs_[r]->set_current();
        const Status es = devs_[r]->compute_stream().end_capture(&pg.g[r]);
        if (cs.ok() && !es.ok()) cs = es;
        if (cs.ok() && (!pg.g[r] || !pg.g[r]->valid())) {
            cs = Status::Err(ErrorCode::BackendError, "mg_graph: invalid captured HipGraphExec");
        }
    }
    p2p_poisoned_ = was_poisoned;

    if (cs.ok()) {
        MGG_TRY(replay(pg));
        ++graph_hits_;
        return Status::Ok();
    }
    std::fprintf(stderr, "[mg_graph] HipGraph capture failed (%s: %s); staying eager for this shape\n",
                 what, cs.message.c_str());
    for (auto& e : pg.g) e.reset();
    pg.disabled = true;
    ++graph_misses_;
    return body();
}

Status MuseGlimmerGraph::p2p_allreduce_bf16(DeviceView in0, DeviceView out0,
                                            DeviceView in1, DeviceView out1, uint64_t num_elems) {
#if !defined(MAGNETO_ENABLE_HIP)
    (void)in0; (void)out0; (void)in1; (void)out1; (void)num_elems;
    return Status::Err(ErrorCode::Unsupported, "p2p_allreduce_bf16: built without HIP");
#else
    if (p2p_poisoned_) {
        return Status::Err(ErrorCode::BackendError, "p2p_allreduce_bf16: graph poisoned by prior P2P launch error");
    }
    const uint64_t bytes = num_elems * sizeof(uint16_t);
    if (!in0.dev_ptr || !out0.dev_ptr || !in1.dev_ptr || !out1.dev_ptr ||
        in0.size < bytes || out0.size < bytes || in1.size < bytes || out1.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "p2p_allreduce_bf16: invalid buffer/size");
    }
    k_p2p::P2PAllReduceArgs a0{};
    a0.input     = in0;
    a0.output    = out0;
    a0.num_elems = num_elems;
    a0.in_dtype  = k_p2p::P2PDType::BF16;
    a0.out_dtype = k_p2p::P2PDType::BF16;

    k_p2p::P2PAllReduceArgs a1{};
    a1.input     = in1;
    a1.output    = out1;
    a1.num_elems = num_elems;
    a1.in_dtype  = k_p2p::P2PDType::BF16;
    a1.out_dtype = k_p2p::P2PDType::BF16;

    // Both ranks pick by element count, so they always agree. `ar_pf_` is connected only when enabled at init.
    const bool bulk = ar_pf_[0].connected() &&
                      num_elems > static_cast<uint64_t>(opts_.max_verify_rows) * ranks_[0].w.cfg.hidden_size;
    auto&      ar   = bulk ? ar_pf_ : ar_;
    MGG_TRY(devs_[0]->set_current());
    MGG_TRY(k_p2p::launch_p2p_allreduce(devs_[0]->compute_stream(), ar[0], a0));
    Status st1 = devs_[1]->set_current();
    if (st1.ok()) st1 = k_p2p::launch_p2p_allreduce(devs_[1]->compute_stream(), ar[1], a1);
    if (!st1.ok()) {
        p2p_poisoned_ = true;
        return st1;
    }
    return Status::Ok();
#endif
}

Status MuseGlimmerGraph::p2p_allreduce_f32(DeviceView in0, DeviceView out0,
                                           DeviceView in1, DeviceView out1, uint64_t num_elems) {
#if !defined(MAGNETO_ENABLE_HIP)
    (void)in0; (void)out0; (void)in1; (void)out1; (void)num_elems;
    return Status::Err(ErrorCode::Unsupported, "p2p_allreduce_f32: built without HIP");
#else
    if (p2p_poisoned_) {
        return Status::Err(ErrorCode::BackendError, "p2p_allreduce_f32: graph poisoned by prior P2P launch error");
    }
    const uint64_t bytes = num_elems * sizeof(float);
    if (!in0.dev_ptr || !out0.dev_ptr || !in1.dev_ptr || !out1.dev_ptr ||
        in0.size < bytes || out0.size < bytes || in1.size < bytes || out1.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "p2p_allreduce_f32: invalid buffer/size");
    }
    k_p2p::P2PAllReduceArgs a0{};
    a0.input     = in0;
    a0.output    = out0;
    a0.num_elems = num_elems;
    a0.in_dtype  = k_p2p::P2PDType::F32;
    a0.out_dtype = k_p2p::P2PDType::F32;

    k_p2p::P2PAllReduceArgs a1{};
    a1.input     = in1;
    a1.output    = out1;
    a1.num_elems = num_elems;
    a1.in_dtype  = k_p2p::P2PDType::F32;
    a1.out_dtype = k_p2p::P2PDType::F32;

    MGG_TRY(devs_[0]->set_current());
    MGG_TRY(k_p2p::launch_p2p_allreduce(devs_[0]->compute_stream(), ar_[0], a0));
    Status st1 = devs_[1]->set_current();
    if (st1.ok()) st1 = k_p2p::launch_p2p_allreduce(devs_[1]->compute_stream(), ar_[1], a1);
    if (!st1.ok()) {
        p2p_poisoned_ = true;
        return st1;
    }
    return Status::Ok();
#endif
}

Status MuseGlimmerGraph::p2p_allreduce_f32_to_bf16(DeviceView in0, DeviceView out0,
                                                   DeviceView in1, DeviceView out1, uint64_t num_elems) {
#if !defined(MAGNETO_ENABLE_HIP)
    (void)in0; (void)out0; (void)in1; (void)out1; (void)num_elems;
    return Status::Err(ErrorCode::Unsupported, "p2p_allreduce_f32_to_bf16: built without HIP");
#else
    if (p2p_poisoned_) {
        return Status::Err(ErrorCode::BackendError, "p2p_allreduce_f32_to_bf16: graph poisoned by prior P2P launch error");
    }
    const uint64_t in_bytes  = num_elems * sizeof(float);
    const uint64_t out_bytes = num_elems * sizeof(uint16_t);
    if (!in0.dev_ptr || !out0.dev_ptr || !in1.dev_ptr || !out1.dev_ptr ||
        in0.size < in_bytes || out0.size < out_bytes || in1.size < in_bytes || out1.size < out_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "p2p_allreduce_f32_to_bf16: invalid buffer/size");
    }
    k_p2p::P2PAllReduceArgs a0{};
    a0.input     = in0;
    a0.output    = out0;
    a0.num_elems = num_elems;
    a0.in_dtype  = k_p2p::P2PDType::F32;
    a0.out_dtype = k_p2p::P2PDType::BF16;

    k_p2p::P2PAllReduceArgs a1{};
    a1.input     = in1;
    a1.output    = out1;
    a1.num_elems = num_elems;
    a1.in_dtype  = k_p2p::P2PDType::F32;
    a1.out_dtype = k_p2p::P2PDType::BF16;

    MGG_TRY(devs_[0]->set_current());
    MGG_TRY(k_p2p::launch_p2p_allreduce(devs_[0]->compute_stream(), ar_[0], a0));
    Status st1 = devs_[1]->set_current();
    if (st1.ok()) st1 = k_p2p::launch_p2p_allreduce(devs_[1]->compute_stream(), ar_[1], a1);
    if (!st1.ok()) {
        p2p_poisoned_ = true;
        return st1;
    }
    return Status::Ok();
#endif
}

Status MuseGlimmerGraph::nvfp4_linear(uint32_t r, const MgDeviceNvfp4Linear& lin, DeviceView x_bf16,
                                      DeviceView out_buf, uint32_t rows, bool out_is_f32, bool force_exact,
                                      uint32_t out_n_override) {
    HipStream& s = devs_[r]->compute_stream();
    const uint32_t eff_n = (out_n_override > 0u && out_n_override <= lin.rows) ? out_n_override : lin.rows;
    if (force_exact || rows <= kGemmRowThreshold) {
        return launch_mg_nvfp4_gemv(s, x_bf16, lin.weight.view(), lin.block_scale.view(), lin.scale_2,
                                    out_buf, rows, eff_n, lin.cols, out_is_f32);
    }
    // Fused NVFP4 -> BF16 WMMA prefill GEMM (BM=64, BN=64, BK=64, zero VRAM dequantization round-trip).
    return launch_mg_nvfp4_prefill_wmma(s, x_bf16, lin.weight.view(), lin.block_scale.view(), lin.scale_2,
                                        out_buf, rows, eff_n, lin.cols, out_is_f32);
}

Status MuseGlimmerGraph::fused_ar_norm(uint32_t layer, bool mlp_side, uint32_t rows) {
    const auto&    cfg = ranks_[0].w.cfg;
    const uint32_t H   = cfg.hidden_size;
    if (p2p_poisoned_) {
        return Status::Err(ErrorCode::BackendError, "fused_ar_norm: graph poisoned by prior P2P launch error");
    }
    for (uint32_t r = 0; r < tp_; ++r) {
        Status st = devs_[r]->set_current();
        if (st.ok()) {
            RankState&  rs = ranks_[r];
            const auto& lw = rs.w.layers[layer];
            MgArNormArgs a{};
            a.proj     = mlp_side ? rs.d_mlp_down.view() : rs.d_o_out.view();
            a.w_post   = mlp_side ? lw.post_ffn_ln.view() : lw.post_attn_ln.view();
            a.h        = rs.d_h.view();
            a.rows     = rows;
            a.cols     = H;
            a.post_eps = cfg.post_norm_eps;
            if (tp_ == 2u) a.sum_out = rs.d_x.view();
            if (!mlp_side) {
                a.w_next   = lw.pre_ffn_ln.view();
                a.next_out = rs.d_x.view();
                a.next_eps = cfg.rms_norm_eps;
            }
            const k_p2p::P2PAllReduceState* ar = nullptr;
#if defined(MAGNETO_ENABLE_HIP)
            if (tp_ == 2u) ar = &ar_w7_[r];
#endif
            st = launch_mg_ar_norm(devs_[r]->compute_stream(), ar, a);
        }
        if (!st.ok()) {
            if (r > 0u) p2p_poisoned_ = true; // the peer's kernel is already waiting on this rank
            return st;
        }
    }
    return Status::Ok();
}

Status MuseGlimmerGraph::mlp_prefill_fp8(uint32_t r, uint32_t layer, uint32_t rows) {
    HipStream&     s       = devs_[r]->compute_stream();
    RankState&     rs      = ranks_[r];
    const auto&    lw      = rs.w.layers[layer];
    const uint32_t H       = ranks_[0].w.cfg.hidden_size;
    const uint32_t I_local = ranks_[0].w.cfg.intermediate_size / tp_;
    auto gemm = [&](const MgDeviceNvfp4Linear& lin, DeviceView out) {
        return launch_mg_nvfp4_prefill_fp8_wmma(s, rs.d_fp8_x.view(), rs.d_fp8_scale.view(), lin.weight.view(),
                                                lin.block_scale.view(), lin.scale_2, out, rows, lin.rows, lin.cols,
                                                /*out_is_f32=*/false);
    };
    MGG_TRY(launch_mg_fp8_quant_rows(s, rs.d_x.view(), rs.d_fp8_x.view(), rs.d_fp8_scale.view(), rows, H));
    MGG_TRY(gemm(lw.mlp_gate_proj, rs.d_mlp_gate.view()));
    MGG_TRY(gemm(lw.mlp_up_proj, rs.d_mlp_up.view()));
    MGG_TRY(launch_mg_swiglu(s, rs.d_mlp_gate.view(), rs.d_mlp_up.view(), rs.d_mlp_gate.view(), rows * I_local));
    MGG_TRY(launch_mg_fp8_quant_rows(s, rs.d_mlp_gate.view(), rs.d_fp8_x.view(), rs.d_fp8_scale.view(), rows,
                                     I_local));
    return gemm(lw.mlp_down_proj, rs.d_mlp_down.view());
}

Status MuseGlimmerGraph::forward_rows(uint32_t slot_id, std::span<const int32_t> tokens, uint32_t pos0,
                                      bool commit_kv, bool want_logits_all, bool want_logits_last,
                                      bool want_argmax_all, bool want_taps, MgStepOutput* out,
                                      std::span<const uint32_t> tree_depths,
                                      std::span<const uint32_t> tree_ancestors, uint32_t tap_row_begin) {
    return forward_impl(slot_id, {}, tokens, pos0, commit_kv, want_logits_all, want_logits_last, want_argmax_all,
                        want_taps, out, tree_depths, tree_ancestors, tap_row_begin);
}

Status MuseGlimmerGraph::check_batch(std::span<const uint32_t> slots, std::span<const uint32_t> positions) const {
    if (!batch_decode_supported()) {
        return Status::Err(ErrorCode::Unsupported, "mg_graph: batched decode needs max_slots > 1 and head_dim == 128");
    }
    if (mg_c2r2_batch_slot_key(slots) == 0u || slots.back() >= opts_.max_slots || positions.size() != slots.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_graph: invalid batch slots");
    }
    for (uint32_t p : positions) {
        if (p >= opts_.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "mg_graph: batch position out of range");
        }
    }
    return Status::Ok();
}

Status MuseGlimmerGraph::forward_batch(std::span<const uint32_t> slots, std::span<const int32_t> tokens,
                                       std::span<const uint32_t> positions, bool want_logits, bool want_taps,
                                       MgStepOutput* out) {
    MGG_TRY(check_batch(slots, positions));
    if (!out || tokens.size() != slots.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_batch: bad tokens or null out");
    }
    return forward_impl(slots[0], slots, tokens, positions[0], /*commit_kv=*/true, want_logits,
                        /*want_logits_last=*/false, /*want_argmax_all=*/true, want_taps, out, positions, {}, 0u);
}

Status MuseGlimmerGraph::forward_impl(uint32_t slot_id, std::span<const uint32_t> batch_slots,
                                      std::span<const int32_t> tokens, uint32_t pos0,
                                      bool commit_kv, bool want_logits_all, bool want_logits_last,
                                      bool want_argmax_all, bool want_taps, MgStepOutput* out,
                                      std::span<const uint32_t> tree_depths,
                                      std::span<const uint32_t> tree_ancestors, uint32_t tap_row_begin) {
    if (slot_id >= opts_.max_slots) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: slot_id out of range");
    }
    const uint32_t rows = static_cast<uint32_t>(tokens.size());
    if (rows == 0u || rows > opts_.prefill_chunk) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: invalid row count");
    }
    if (!commit_kv && rows > opts_.max_verify_rows) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: verify rows exceed cap");
    }
    if (tap_row_begin >= rows) {
        if (want_taps) {
            return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: tap_row_begin >= rows");
        }
        tap_row_begin = 0u;
    }
    const bool is_batch = !batch_slots.empty(); // validated by `forward_batch`
    const bool is_tree  = !is_batch && (!tree_depths.empty() || !tree_ancestors.empty());
    if (is_batch) {
        // Per-row slots and positions were checked; `pos0` is only row 0's position here.
    } else if (is_tree) {
        if (commit_kv || rows > opts_.max_verify_rows ||
            tree_depths.size() != rows || tree_ancestors.size() != rows) {
            return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: invalid tree metadata");
        }
        for (uint32_t d : tree_depths) {
            if (d < pos0 || d >= opts_.max_model_len) {
                return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: tree depth out of range");
            }
        }
    } else if (static_cast<uint64_t>(pos0) + rows > opts_.max_model_len) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: exceeds max_model_len");
    }
    if ((want_logits_all || want_argmax_all) && rows > opts_.max_verify_rows) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: multi-row logits exceed cap");
    }

    const auto& cfg        = ranks_[0].w.cfg;
    for (int32_t t : tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= cfg.vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::forward_rows: token id out of range");
        }
    }
    const uint32_t H       = cfg.hidden_size;
    const uint32_t I_local = cfg.intermediate_size / tp_;
    const uint32_t Hq_loc  = cfg.num_heads / tp_;
    const uint32_t Hkv_loc = cfg.num_kv_heads / tp_;
    const uint32_t V       = cfg.vocab_size;

    const bool use_dh128_fast = (cfg.head_dim == 128u);
    const bool is_prefill_wmma = commit_kv && (rows > kGemmRowThreshold) && use_dh128_fast;
    const bool can_graph = graphs_enabled_ && use_dh128_fast && (rows <= opts_.max_verify_rows) &&
                           (!want_taps || tap_row_begin == 0u);
    const bool need_head = (out != nullptr);
    const bool all_rows  = want_logits_all || want_argmax_all;
    const uint32_t head_rows   = all_rows ? rows : 1u;
    const uint64_t h_off_bytes = all_rows ? 0ULL : static_cast<uint64_t>(rows - 1u) * H * sizeof(uint16_t);

    // 1. Upload pos0 + token IDs (+ optional tree depths/ancestors) BEFORE graph launch / P2P kernels.
    if (can_graph) {
        MGG_TRY(upload_step_inputs(tp_, pos0, tokens, tree_depths, tree_ancestors));
    } else {
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            MGG_TRY(devs_[r]->compute_stream().upload_sync(
                tokens.data(), ranks_[r].d_tokens.view(), static_cast<uint64_t>(rows) * sizeof(int32_t)));
            if (!tree_depths.empty()) {
                MGG_TRY(devs_[r]->compute_stream().upload_sync(
                    tree_depths.data(), ranks_[r].d_tree_depth.view(),
                    static_cast<uint64_t>(rows) * sizeof(uint32_t)));
            }
            if (!tree_ancestors.empty()) {
                MGG_TRY(devs_[r]->compute_stream().upload_sync(
                    tree_ancestors.data(), ranks_[r].d_tree_ancestors.view(),
                    static_cast<uint64_t>(rows) * sizeof(uint32_t)));
            }
        }
    }

    const bool force_exact = !commit_kv;
    const bool fuse_gemv = mg_w7_fuse_rows(w7_, rows);
    const bool fuse_norm = mg_w7_fuse_norm(w7_, rows, H);
    const bool fp8_mlp   = mg_w7_fp8_mlp(w7_, commit_kv, rows);
    // [C2R2] FP8 activations for the attention projections; Q*K and P*V stay BF16 WMMA.
    const bool     fp8_attn   = is_prefill_wmma && mg_w7_fp8_attn(w7_, c2r2_, commit_kv, rows);
    const uint32_t head_group = mg_c2r2_prefill_head_group(c2r2_.gqa_pf, Hq_loc, Hkv_loc);
    auto body = [&]() -> Status {
        // Embed lookup + weightless embed_norm(1e-5).
        if (tp_ == 1u) {
            MGG_TRY(devs_[0]->set_current());
            RankState& rs = ranks_[0];
            MGG_TRY(launch_mg_embed_nvfp4(devs_[0]->compute_stream(), rs.d_tokens.view(),
                                          rs.w.embed_tokens.weight.view(), rs.w.embed_tokens.block_scale.view(),
                                          rs.w.embed_tokens.scale_2, rs.d_h.view(), rows, H,
                                          rs.w.vocab_begin, rs.w.vocab_local,
                                          /*apply_embed_norm=*/true, cfg.rms_norm_eps));
        } else {
            for (uint32_t r = 0; r < 2u; ++r) {
                MGG_TRY(devs_[r]->set_current());
                RankState& rs = ranks_[r];
                MGG_TRY(launch_mg_embed_nvfp4(devs_[r]->compute_stream(), rs.d_tokens.view(),
                                              rs.w.embed_tokens.weight.view(), rs.w.embed_tokens.block_scale.view(),
                                              rs.w.embed_tokens.scale_2, rs.d_h.view(), rows, H,
                                              rs.w.vocab_begin, rs.w.vocab_local,
                                              /*apply_embed_norm=*/false, cfg.rms_norm_eps));
            }
            MGG_TRY(p2p_allreduce_bf16(ranks_[0].d_h.view(), ranks_[0].d_h.view(),
                                       ranks_[1].d_h.view(), ranks_[1].d_h.view(),
                                       static_cast<uint64_t>(rows) * H));
            for (uint32_t r = 0; r < 2u; ++r) {
                MGG_TRY(devs_[r]->set_current());
                MGG_TRY(launch_mg_rmsnorm_noscale(devs_[r]->compute_stream(), ranks_[r].d_h.view(),
                                                  ranks_[r].d_h.view(), rows, H, cfg.rms_norm_eps, 1.0f));
            }
        }

        // 52 Transformer layers.
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const bool is_full = cfg.is_full(l);

            for (uint32_t r = 0; r < tp_; ++r) {
                MGG_TRY(devs_[r]->set_current());
                HipStream&  s       = devs_[r]->compute_stream();
                RankState&  rs      = ranks_[r];
                const auto& lw      = rs.w.layers[l];
                const auto& kv_slot = rs.slots[slot_id].layers[l];
                const DeviceView d_pos_v = can_graph ? rs.d_pos0.view() : DeviceView{};
                const DeviceView d_td_v  = (is_tree || is_batch) ? rs.d_tree_depth.view() : DeviceView{};
                const DeviceView d_ta_v  = is_tree ? rs.d_tree_ancestors.view() : DeviceView{};

                MGG_TRY(launch_mg_centered_rmsnorm(s, rs.d_h.view(), lw.input_ln.view(), rs.d_x.view(),
                                                   rows, H, cfg.rms_norm_eps));

                DeviceView k_step = commit_kv ? rs.d_k_tmp.view() : rs.d_verify_k[l].view();
                DeviceView v_step = commit_kv ? rs.d_v_tmp.view() : rs.d_verify_v[l].view();
                auto fp8_gemm = [&](const MgDeviceNvfp4Linear& lin, DeviceView dst) {
                    return launch_mg_nvfp4_prefill_fp8_wmma(s, rs.d_fp8_x.view(), rs.d_fp8_scale.view(),
                                                            lin.weight.view(), lin.block_scale.view(), lin.scale_2, dst,
                                                            rows, lin.rows, lin.cols, /*out_is_f32=*/false);
                };
                if (fp8_attn) {
                    MGG_TRY(launch_mg_fp8_quant_rows(s, rs.d_x.view(), rs.d_fp8_x.view(), rs.d_fp8_scale.view(), rows, H));
                    MGG_TRY(fp8_gemm(lw.q_proj, rs.d_q.view()));
                    MGG_TRY(fp8_gemm(lw.gate_proj_attn, rs.d_gate_attn.view()));
                    MGG_TRY(fp8_gemm(lw.k_proj, k_step));
                    MGG_TRY(fp8_gemm(lw.v_proj, v_step));
                } else if (fuse_gemv) {
                    auto target = [&](const MgDeviceNvfp4Linear& lin, DeviceView out) {
                        return MgGemvTarget{lin.weight.view(), lin.block_scale.view(), lin.scale_2, out, lin.rows};
                    };
                    const std::array<MgGemvTarget, 4> qkvg = {
                        target(lw.q_proj, rs.d_q.view()), target(lw.gate_proj_attn, rs.d_gate_attn.view()),
                        target(lw.k_proj, k_step), target(lw.v_proj, v_step)};
                    MGG_TRY(launch_mg_nvfp4_gemv_multi(s, rs.d_x.view(), qkvg, rows, lw.q_proj.cols));
                } else {
                    MGG_TRY(nvfp4_linear(r, lw.q_proj, rs.d_x.view(), rs.d_q.view(), rows, false, force_exact));
                    MGG_TRY(nvfp4_linear(r, lw.gate_proj_attn, rs.d_x.view(), rs.d_gate_attn.view(), rows, false, force_exact));
                    MGG_TRY(nvfp4_linear(r, lw.k_proj, rs.d_x.view(), k_step, rows, false, force_exact));
                    MGG_TRY(nvfp4_linear(r, lw.v_proj, rs.d_x.view(), v_step, rows, false, force_exact));
                }

                MGG_TRY(launch_mg_qk_norm_rope(s, rs.d_q.view(), rows, Hq_loc, cfg.head_dim, pos0,
                                               cfg.rms_norm_eps, cfg.qk_scale_factor, cfg.rope_theta, !is_full,
                                               d_pos_v, d_td_v));
                MGG_TRY(launch_mg_qk_norm_rope(s, k_step, rows, Hkv_loc, cfg.head_dim, pos0,
                                               cfg.rms_norm_eps, 1.0f, cfg.rope_theta, !is_full,
                                               d_pos_v, d_td_v));

                if (is_batch) {
                    // One launch per row, with that row's slot cache and position: the same kernels and bits as R=1.
                    const uint64_t q_b     = static_cast<uint64_t>(Hq_loc) * cfg.head_dim * sizeof(uint16_t);
                    const uint64_t kv_b    = static_cast<uint64_t>(Hkv_loc) * cfg.head_dim * sizeof(uint16_t);
                    const uint64_t split_b = static_cast<uint64_t>(Hq_loc) * kMgAttnMaxSplits * kMgAttnSplitStrideF *
                                             sizeof(float);
                    for (uint32_t row = 0; row < rows; ++row) {
                        const auto&      kv    = rs.slots[batch_slots[row]].layers[l];
                        const DeviceView d_pos = rs.d_tree_depth.view(row * sizeof(uint32_t), sizeof(uint32_t));
                        const DeviceView k_row = k_step.slice(row * kv_b, kv_b);
                        const DeviceView v_row = v_step.slice(row * kv_b, kv_b);
                        MGG_TRY(launch_mg_gqa_attn_splitk(
                            s, rs.d_q.view(row * q_b, q_b), rs.d_gate_attn.view(row * q_b, q_b), k_row, v_row,
                            kv.k.view(), kv.v.view(), rs.d_attn_split.view(row * split_b, split_b),
                            rs.d_attn_out.view(row * q_b, q_b), 1u, Hq_loc, Hkv_loc, cfg.head_dim, tree_depths[row],
                            kv.cap, cfg.sliding_window, is_full, d_pos));
                        MGG_TRY(launch_mg_kv_write(s, k_row, v_row, kv.k.view(), kv.v.view(), 1u, Hkv_loc, cfg.head_dim,
                                                   tree_depths[row], kv.cap, kv.is_ring, d_pos));
                    }
                } else if (is_prefill_wmma) {
                    MGG_TRY(launch_mg_gqa_prefill_wmma(s, rs.d_q.view(), rs.d_gate_attn.view(), k_step, v_step,
                                                       kv_slot.k.view(), kv_slot.v.view(), rs.d_attn_out.view(),
                                                       rows, Hq_loc, Hkv_loc, cfg.head_dim, pos0,
                                                       kv_slot.cap, cfg.sliding_window, is_full, head_group));
                } else if (use_dh128_fast && rows <= opts_.max_verify_rows) {
                    MGG_TRY(launch_mg_gqa_attn_splitk(s, rs.d_q.view(), rs.d_gate_attn.view(), k_step, v_step,
                                                      kv_slot.k.view(), kv_slot.v.view(), rs.d_attn_split.view(),
                                                      rs.d_attn_out.view(), rows, Hq_loc, Hkv_loc, cfg.head_dim,
                                                      pos0, kv_slot.cap, cfg.sliding_window, is_full,
                                                      d_pos_v, d_td_v, d_ta_v));
                } else {
                    MGG_TRY(launch_mg_gqa_attn(s, rs.d_q.view(), rs.d_gate_attn.view(), k_step, v_step,
                                               kv_slot.k.view(), kv_slot.v.view(), rs.d_attn_out.view(),
                                               rows, Hq_loc, Hkv_loc, cfg.head_dim, pos0,
                                               kv_slot.cap, cfg.sliding_window, is_full, d_td_v, d_ta_v));
                }

                if (commit_kv && !is_batch) {
                    MGG_TRY(launch_mg_kv_write(s, k_step, v_step, kv_slot.k.view(), kv_slot.v.view(),
                                               rows, Hkv_loc, cfg.head_dim, pos0, kv_slot.cap, kv_slot.is_ring, d_pos_v));
                }

                if (fp8_attn) {
                    MGG_TRY(launch_mg_fp8_quant_rows(s, rs.d_attn_out.view(), rs.d_fp8_x.view(), rs.d_fp8_scale.view(),
                                                     rows, lw.o_proj.cols));
                    MGG_TRY(fp8_gemm(lw.o_proj, rs.d_o_out.view()));
                } else {
                    MGG_TRY(nvfp4_linear(r, lw.o_proj, rs.d_attn_out.view(), rs.d_o_out.view(),
                                         rows, false, force_exact));
                }
            }

            if (fuse_norm) {
                MGG_TRY(fused_ar_norm(l, /*mlp_side=*/false, rows));
            } else {
                if (tp_ == 2u) {
                    MGG_TRY(p2p_allreduce_bf16(ranks_[0].d_o_out.view(), ranks_[0].d_x.view(),
                                               ranks_[1].d_o_out.view(), ranks_[1].d_x.view(),
                                               static_cast<uint64_t>(rows) * H));
                }
                for (uint32_t r = 0; r < tp_; ++r) {
                    MGG_TRY(devs_[r]->set_current());
                    HipStream&  s  = devs_[r]->compute_stream();
                    RankState&  rs = ranks_[r];
                    const auto& lw = rs.w.layers[l];

                    DeviceView attn_proj_bf16 = (tp_ == 2u) ? rs.d_x.view() : rs.d_o_out.view();
                    MGG_TRY(launch_mg_residual_centered_rmsnorm(s, attn_proj_bf16, lw.post_attn_ln.view(),
                                                                rs.d_h.view(), rows, H, cfg.post_norm_eps));
                    MGG_TRY(launch_mg_centered_rmsnorm(s, rs.d_h.view(), lw.pre_ffn_ln.view(), rs.d_x.view(),
                                                       rows, H, cfg.rms_norm_eps));
                }
            }

            for (uint32_t r = 0; r < tp_; ++r) {
                MGG_TRY(devs_[r]->set_current());
                HipStream&  s  = devs_[r]->compute_stream();
                RankState&  rs = ranks_[r];
                const auto& lw = rs.w.layers[l];

                if (fp8_mlp) {
                    MGG_TRY(mlp_prefill_fp8(r, l, rows));
                    continue;
                }
                if (mg_w7_fuse_gate_up(w7_, rows, lw.mlp_gate_proj.rows, lw.mlp_gate_proj.cols)) {
                    const MgGemvTarget gate{lw.mlp_gate_proj.weight.view(), lw.mlp_gate_proj.block_scale.view(),
                                            lw.mlp_gate_proj.scale_2, DeviceView{}, lw.mlp_gate_proj.rows};
                    const MgGemvTarget up{lw.mlp_up_proj.weight.view(), lw.mlp_up_proj.block_scale.view(),
                                          lw.mlp_up_proj.scale_2, DeviceView{}, lw.mlp_up_proj.rows};
                    MGG_TRY(launch_mg_nvfp4_gate_up_swiglu(s, rs.d_x.view(), gate, up, rs.d_mlp_gate.view(),
                                                           rows, lw.mlp_gate_proj.cols));
                } else {
                    MGG_TRY(nvfp4_linear(r, lw.mlp_gate_proj, rs.d_x.view(), rs.d_mlp_gate.view(), rows, false, force_exact));
                    MGG_TRY(nvfp4_linear(r, lw.mlp_up_proj, rs.d_x.view(), rs.d_mlp_up.view(), rows, false, force_exact));
                    MGG_TRY(launch_mg_swiglu(s, rs.d_mlp_gate.view(), rs.d_mlp_up.view(), rs.d_mlp_gate.view(),
                                             rows * I_local));
                }
                MGG_TRY(nvfp4_linear(r, lw.mlp_down_proj, rs.d_mlp_gate.view(), rs.d_mlp_down.view(),
                                     rows, false, force_exact));
            }

            if (fuse_norm) {
                MGG_TRY(fused_ar_norm(l, /*mlp_side=*/true, rows));
            } else if (tp_ == 2u) {
                MGG_TRY(p2p_allreduce_bf16(ranks_[0].d_mlp_down.view(), ranks_[0].d_x.view(),
                                           ranks_[1].d_mlp_down.view(), ranks_[1].d_x.view(),
                                           static_cast<uint64_t>(rows) * H));
            }

            for (uint32_t r = 0; r < tp_; ++r) {
                MGG_TRY(devs_[r]->set_current());
                HipStream&  s  = devs_[r]->compute_stream();
                RankState&  rs = ranks_[r];
                const auto& lw = rs.w.layers[l];

                if (!fuse_norm) {
                    DeviceView mlp_proj_bf16 = (tp_ == 2u) ? rs.d_x.view() : rs.d_mlp_down.view();
                    MGG_TRY(launch_mg_residual_centered_rmsnorm(s, mlp_proj_bf16, lw.post_ffn_ln.view(),
                                                                rs.d_h.view(), rows, H, cfg.post_norm_eps));
                }

                if (r == 0u && want_taps && df_w_ && tap_slot_for_layer_[l] >= 0) {
                    // [C2R1] Rows [tap_row_begin, rows) land in taps[0, rows - tap_row_begin).
                    const uint64_t skip_b = static_cast<uint64_t>(tap_row_begin) * H * sizeof(uint16_t);
                    const uint32_t n_tap  = rows - tap_row_begin;
                    MGG_TRY(launch_mg_df_capture_tap(
                        s, rs.d_h.view(skip_b, static_cast<uint64_t>(n_tap) * H * sizeof(uint16_t)), rs.d_taps.view(),
                        n_tap, H, static_cast<uint32_t>(tap_slot_for_layer_[l]),
                        static_cast<uint32_t>(df_w_->cfg.target_layer_ids.size())));
                }
            }
        }

        if (need_head) {
            for (uint32_t r = 0; r < tp_; ++r) {
                MGG_TRY(devs_[r]->set_current());
                HipStream& s  = devs_[r]->compute_stream();
                RankState& rs = ranks_[r];
                DeviceView h_head = rs.d_h.view(h_off_bytes, static_cast<uint64_t>(head_rows) * H * sizeof(uint16_t));
                MGG_TRY(launch_mg_standard_rmsnorm(s, h_head, rs.w.final_norm.view(), rs.d_x.view(),
                                                   head_rows, H, cfg.rms_norm_eps));
                MGG_TRY(nvfp4_linear(r, rs.w.lm_head, rs.d_x.view(), rs.d_logits_f32.view(),
                                     head_rows, /*out_is_f32=*/true, force_exact));
                MGG_TRY(launch_mg_argmax_f32(s, rs.d_logits_f32.view(), rs.d_argmax_ids.view(),
                                             rs.d_argmax_vals.view(), head_rows,
                                             rs.w.vocab_local, rs.w.vocab_begin));
                if (want_logits_all || want_logits_last) {
                    MGG_TRY(launch_mg_logit_softcap(s, rs.d_logits_f32.view(), rs.d_logits_f32.view(),
                                                    head_rows * rs.w.vocab_local,
                                                    cfg.output_multiplier, cfg.final_softcap));
                }
            }
        }
        return Status::Ok();
    };

    if (can_graph) {
        HipGraphKey key{};
        key.mode     = is_batch ? GraphMode::BatchedDecode : commit_kv ? GraphMode::Decode : (is_tree ? GraphMode::VerifyTree : GraphMode::VerifyChain);
        key.num_rows = static_cast<uint16_t>(rows);
        key.flags    = static_cast<uint8_t>((commit_kv ? 1u : 0u) |
                                            (want_taps ? 2u : 0u) |
                                            (want_logits_last ? 4u : 0u) |
                                            (want_argmax_all ? 8u : 0u) |
                                            (need_head ? 16u : 0u) |
                                            (want_logits_all ? 32u : 0u));
        key.extra    = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                            static_cast<uint16_t>(is_batch ? mg_c2r2_batch_slot_key(batch_slots) : slot_id));
        MGG_TRY(run_paired_graphed(key, /*single_rank0=*/false, body,
                                   is_batch ? "decode_batch" : commit_kv ? "decode" : (is_tree ? "verify_tree" : "verify")));
    } else {
        MGG_TRY(body());
    }

    if (!commit_kv) {
        last_verify_rows_ = rows;
    }

    if (!out) {
        // Intermediate prefill chunk: no host sync needed (streams stay pipelined!).
        return Status::Ok();
    }

    // Download local argmax via pinned staging + low-latency spin wait, and merge across TP ranks.
    out->argmax_ids.assign(head_rows, -1);
    out->argmax_vals.assign(head_rows, -std::numeric_limits<float>::infinity());
    const uint64_t ids_bytes  = static_cast<uint64_t>(head_rows) * sizeof(int32_t);
    const uint64_t vals_bytes = static_cast<uint64_t>(head_rows) * sizeof(float);

    for (uint32_t r = 0; r < tp_; ++r) {
        MGG_TRY(devs_[r]->set_current());
        HipStream& s  = devs_[r]->compute_stream();
        RankState& rs = ranks_[r];
        MGG_TRY(s.download_async(rs.d_argmax_ids.view(), rs.h_download_buf.view(0u, ids_bytes), ids_bytes));
        MGG_TRY(s.download_async(rs.d_argmax_vals.view(), rs.h_download_buf.view(kDownloadValsOff, vals_bytes),
                                 vals_bytes));
    }
    for (uint32_t r = 0; r < tp_; ++r) {
        MGG_TRY(devs_[r]->set_current());
        MGG_TRY(devs_[r]->compute_stream().synchronize_spin());
        RankState& rs = ranks_[r];
        const auto* local_ids  = reinterpret_cast<const int32_t*>(rs.h_download_buf.host_ptr());
        const auto* local_vals = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(rs.h_download_buf.host_ptr()) + kDownloadValsOff);
        for (uint32_t row = 0; row < head_rows; ++row) {
            if (host_arg_better(local_vals[row], local_ids[row], out->argmax_vals[row], out->argmax_ids[row])) {
                out->argmax_ids[row]  = local_ids[row];
                out->argmax_vals[row] = local_vals[row];
            }
        }
    }

    MGG_TRY(check_p2p_errors());

    if (want_logits_all || want_logits_last) {
        out->logits_f32.resize(static_cast<size_t>(head_rows) * V);
        if (tp_ == 1u) {
            MGG_TRY(devs_[0]->set_current());
            MGG_TRY(devs_[0]->compute_stream().download_sync(
                ranks_[0].d_logits_f32.view(), out->logits_f32.data(),
                static_cast<uint64_t>(head_rows) * V * sizeof(float)));
        } else {
            for (uint32_t r = 0; r < 2u; ++r) {
                MGG_TRY(devs_[r]->set_current());
                RankState& rs = ranks_[r];
                const uint32_t vl = rs.w.vocab_local;
                const uint32_t vb = rs.w.vocab_begin;
                std::vector<float> shard(static_cast<size_t>(head_rows) * vl);
                MGG_TRY(devs_[r]->compute_stream().download_sync(
                    rs.d_logits_f32.view(), shard.data(), shard.size() * sizeof(float)));
                for (uint32_t row = 0; row < head_rows; ++row) {
                    std::memcpy(out->logits_f32.data() + static_cast<size_t>(row) * V + vb,
                                shard.data() + static_cast<size_t>(row) * vl,
                                static_cast<size_t>(vl) * sizeof(float));
                }
            }
        }
    } else {
        out->logits_f32.clear();
    }

    return Status::Ok();
}

Status MuseGlimmerGraph::commit_verify_kv(uint32_t slot_id, uint32_t pos0, uint32_t n_commit) {
    if (slot_id >= opts_.max_slots) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_kv: slot_id out of range");
    }
    if (n_commit == 0u) return Status::Ok();
    if (n_commit > last_verify_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_kv: n_commit > staged rows");
    }
    const auto& cfg        = ranks_[0].w.cfg;
    const uint32_t Hkv_loc = cfg.num_kv_heads / tp_;
    const bool can_graph   = graphs_enabled_ && (n_commit <= opts_.max_verify_rows);

    if (can_graph) {
        MGG_TRY(upload_step_inputs(tp_, pos0, {}));
    }

    auto body = [&]() -> Status {
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            HipStream& s    = devs_[r]->compute_stream();
            RankState& rs   = ranks_[r];
            SlotState& slot = rs.slots[slot_id];
            const DeviceView d_pos_v = can_graph ? rs.d_pos0.view() : DeviceView{};
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const auto& kv_slot = slot.layers[l];
                MGG_TRY(launch_mg_kv_write(s, rs.d_verify_k[l].view(), rs.d_verify_v[l].view(),
                                           kv_slot.k.view(), kv_slot.v.view(),
                                           n_commit, Hkv_loc, cfg.head_dim, pos0,
                                           kv_slot.cap, kv_slot.is_ring, d_pos_v));
            }
        }
        return Status::Ok();
    };

    if (can_graph) {
        HipGraphKey key{};
        key.mode     = GraphMode::Custom;
        key.num_rows = static_cast<uint16_t>(n_commit);
        key.flags    = 1u;
        key.extra    = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                            static_cast<uint16_t>(slot_id));
        return run_paired_graphed(key, /*single_rank0=*/false, body, "commit_verify_kv");
    }
    return body();
}

Status MuseGlimmerGraph::commit_verify_path_kv(uint32_t slot_id, uint32_t pos0,
                                               std::span<const uint32_t> path) {
    if (slot_id >= opts_.max_slots) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_path_kv: slot_id out of range");
    }
    if (path.empty()) return Status::Ok();
    const uint32_t count = static_cast<uint32_t>(path.size());
    if (count > opts_.max_verify_rows || count > last_verify_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_path_kv: path too long");
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (path[i] >= last_verify_rows_ || (i > 0u && path[i] <= path[i - 1u])) {
            return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerGraph::commit_verify_path_kv: invalid path");
        }
    }
    if (MgDFlashTree::is_contiguous_prefix(path)) {
        return commit_verify_kv(slot_id, pos0, count);
    }

    const auto& cfg        = ranks_[0].w.cfg;
    const uint32_t Hkv_loc = cfg.num_kv_heads / tp_;
    const bool can_graph   = graphs_enabled_;
    const uint32_t max_r   = can_graph ? opts_.max_verify_rows : count;

    std::array<uint32_t, 2u + MgDFlashTree::kMaxNodes> h_path{};
    h_path[0] = count;
    h_path[1] = pos0;
    for (uint32_t i = 0; i < count; ++i) h_path[2u + i] = path[i];
    const std::span<const uint32_t> path_span(h_path.data(), 2u + count);

    if (can_graph) {
        MGG_TRY(upload_step_inputs(tp_, pos0, {}, {}, {}, path_span));
    } else {
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            MGG_TRY(devs_[r]->compute_stream().upload_sync(
                path_span.data(), ranks_[r].d_commit_path.view(), path_span.size() * sizeof(uint32_t)));
        }
    }

    auto body = [&]() -> Status {
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            HipStream& s    = devs_[r]->compute_stream();
            RankState& rs   = ranks_[r];
            SlotState& slot = rs.slots[slot_id];
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const auto& kv_slot = slot.layers[l];
                MGG_TRY(launch_mg_kv_commit_path(s, rs.d_verify_k[l].view(), rs.d_verify_v[l].view(),
                                                 kv_slot.k.view(), kv_slot.v.view(),
                                                 rs.d_commit_path.view(), max_r, Hkv_loc, cfg.head_dim,
                                                 kv_slot.cap, kv_slot.is_ring));
            }
        }
        return Status::Ok();
    };

    if (can_graph) {
        HipGraphKey key{};
        key.mode     = GraphMode::Custom;
        key.num_rows = static_cast<uint16_t>(max_r);
        key.flags    = 4u;
        key.extra    = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                            static_cast<uint16_t>(slot_id));
        return run_paired_graphed(key, /*single_rank0=*/false, body, "commit_verify_path_kv");
    }
    return body();
}

Status MuseGlimmerGraph::dflash_ingest(uint32_t slot_id, uint32_t pos0, uint32_t n_rows) {
    if (!df_w_) return Status::Err(ErrorCode::Unsupported, "dflash_ingest: DFlash-2 not loaded");
    if (slot_id >= opts_.max_slots) return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest: bad slot_id");
    if (n_rows == 0u) return Status::Ok();
    if (n_rows > opts_.prefill_chunk) return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest: n_rows too large");

    const auto& dc       = df_w_->cfg;
    const uint32_t H     = dc.hidden_size;
    const bool can_graph = graphs_enabled_ && (n_rows <= opts_.max_verify_rows);

    if (can_graph) {
        MGG_TRY(upload_step_inputs(1u, pos0, {}));
    }

    auto body = [&]() -> Status {
        MGG_TRY(devs_[0]->set_current());
        HipStream& s  = devs_[0]->compute_stream();
        RankState& rs = ranks_[0];
        const DeviceView d_pos_v = can_graph ? rs.d_pos0.view() : DeviceView{};

        MGG_TRY(nvfp4_linear(0u, df_w_->fc, rs.d_taps.view(), rs.d_df_h.view(), n_rows, false));
        MGG_TRY(launch_mg_standard_rmsnorm(s, rs.d_df_h.view(), df_w_->hidden_norm.view(), rs.d_df_nin.view(),
                                           n_rows, H, dc.rms_norm_eps));

        SlotState& slot = rs.slots[slot_id];
        for (uint32_t l = 0; l < dc.num_layers; ++l) {
            const auto& L    = df_w_->layers[l];
            const auto& ring = slot.df_rings[l];
            MGG_TRY(nvfp4_linear(0u, L.k_proj, rs.d_df_nin.view(), rs.d_df_k.view(), n_rows, false));
            MGG_TRY(nvfp4_linear(0u, L.v_proj, rs.d_df_nin.view(), rs.d_df_v.view(), n_rows, false));
            MGG_TRY(launch_mg_df_qk_norm_rope_ring(s, DeviceView{}, rs.d_df_k.view(), rs.d_df_v.view(),
                                                   DeviceView{}, L.k_norm.view(), DeviceView{},
                                                   ring.k.view(), ring.v.view(),
                                                   n_rows, /*q_heads=*/0u, dc.num_kv_heads, dc.head_dim,
                                                   pos0, ring.cap, dc.rms_norm_eps, dc.rope_theta, d_pos_v));
        }
        return Status::Ok();
    };

    if (can_graph) {
        HipGraphKey key{};
        key.mode     = GraphMode::Custom;
        key.num_rows = static_cast<uint16_t>(n_rows);
        key.flags    = 2u;
        key.extra    = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                            static_cast<uint16_t>(slot_id));
        return run_paired_graphed(key, /*single_rank0=*/true, body, "dflash_ingest");
    }
    return body();
}

Status MuseGlimmerGraph::dflash_ingest_batch(std::span<const uint32_t> slots, std::span<const uint32_t> positions) {
    if (!df_w_) return Status::Err(ErrorCode::Unsupported, "dflash_ingest_batch: DFlash-2 not loaded");
    MGG_TRY(check_batch(slots, positions));
    const auto&    dc   = df_w_->cfg;
    const uint32_t rows = static_cast<uint32_t>(slots.size());

    if (graphs_enabled_) {
        MGG_TRY(upload_step_inputs(1u, positions[0], {}, positions));
    } else {
        MGG_TRY(devs_[0]->set_current());
        MGG_TRY(devs_[0]->compute_stream().upload_sync(positions.data(), ranks_[0].d_tree_depth.view(),
                                                       positions.size_bytes()));
    }

    auto body = [&]() -> Status {
        MGG_TRY(devs_[0]->set_current());
        HipStream&     s    = devs_[0]->compute_stream();
        RankState&     rs   = ranks_[0];
        const uint64_t kv_b = static_cast<uint64_t>(dc.num_kv_heads) * dc.head_dim * sizeof(uint16_t);

        MGG_TRY(nvfp4_linear(0u, df_w_->fc, rs.d_taps.view(), rs.d_df_h.view(), rows, false));
        MGG_TRY(launch_mg_standard_rmsnorm(s, rs.d_df_h.view(), df_w_->hidden_norm.view(), rs.d_df_nin.view(),
                                           rows, dc.hidden_size, dc.rms_norm_eps));
        for (uint32_t l = 0; l < dc.num_layers; ++l) {
            const auto& L = df_w_->layers[l];
            MGG_TRY(nvfp4_linear(0u, L.k_proj, rs.d_df_nin.view(), rs.d_df_k.view(), rows, false));
            MGG_TRY(nvfp4_linear(0u, L.v_proj, rs.d_df_nin.view(), rs.d_df_v.view(), rows, false));
            for (uint32_t row = 0; row < rows; ++row) {
                const auto& ring = rs.slots[slots[row]].df_rings[l];
                MGG_TRY(launch_mg_df_qk_norm_rope_ring(
                    s, DeviceView{}, rs.d_df_k.view(row * kv_b, kv_b), rs.d_df_v.view(row * kv_b, kv_b), DeviceView{},
                    L.k_norm.view(), DeviceView{}, ring.k.view(), ring.v.view(), 1u, /*q_heads=*/0u, dc.num_kv_heads,
                    dc.head_dim, positions[row], ring.cap, dc.rms_norm_eps, dc.rope_theta,
                    rs.d_tree_depth.view(row * sizeof(uint32_t), sizeof(uint32_t))));
            }
        }
        return Status::Ok();
    };

    if (!graphs_enabled_) return body();
    HipGraphKey key{};
    key.mode     = GraphMode::Custom;
    key.num_rows = static_cast<uint16_t>(rows);
    key.flags    = 6u;
    key.extra    = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                        static_cast<uint16_t>(mg_c2r2_batch_slot_key(slots)));
    return run_paired_graphed(key, /*single_rank0=*/true, body, "dflash_ingest_batch");
}

Status MuseGlimmerGraph::dflash_ingest_path(uint32_t slot_id, uint32_t pos0,
                                            std::span<const uint32_t> path) {
    if (!df_w_) return Status::Err(ErrorCode::Unsupported, "dflash_ingest_path: DFlash-2 not loaded");
    if (slot_id >= opts_.max_slots) return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest_path: bad slot_id");
    if (path.empty()) return Status::Ok();
    const uint32_t n_rows = static_cast<uint32_t>(path.size());
    if (n_rows > opts_.max_verify_rows) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest_path: path too long");
    }
    for (uint32_t i = 0; i < n_rows; ++i) {
        if (path[i] >= opts_.max_verify_rows || (i > 0u && path[i] <= path[i - 1u])) {
            return Status::Err(ErrorCode::InvalidArgument, "dflash_ingest_path: invalid path");
        }
    }
    if (MgDFlashTree::is_contiguous_prefix(path)) {
        return dflash_ingest(slot_id, pos0, n_rows);
    }

    const auto& dc        = df_w_->cfg;
    const uint32_t H      = dc.hidden_size;
    const uint32_t n_taps = static_cast<uint32_t>(dc.target_layer_ids.size());
    const bool can_graph  = graphs_enabled_;

    std::array<uint32_t, 2u + MgDFlashTree::kMaxNodes> h_path{};
    h_path[0] = n_rows;
    h_path[1] = pos0;
    for (uint32_t i = 0; i < n_rows; ++i) h_path[2u + i] = path[i];
    const std::span<const uint32_t> path_span(h_path.data(), 2u + n_rows);

    if (can_graph) {
        MGG_TRY(upload_step_inputs(1u, pos0, {}, {}, {}, path_span));
    } else {
        MGG_TRY(devs_[0]->set_current());
        MGG_TRY(devs_[0]->compute_stream().upload_sync(
            path_span.data(), ranks_[0].d_commit_path.view(), path_span.size() * sizeof(uint32_t)));
    }

    auto body = [&]() -> Status {
        MGG_TRY(devs_[0]->set_current());
        HipStream& s  = devs_[0]->compute_stream();
        RankState& rs = ranks_[0];
        const DeviceView d_pos_v = can_graph ? rs.d_pos0.view() : DeviceView{};

        MGG_TRY(launch_mg_df_gather_taps(s, rs.d_taps.view(), rs.d_commit_path.view(),
                                         rs.d_taps_gather.view(), n_rows, n_taps * H));
        MGG_TRY(nvfp4_linear(0u, df_w_->fc, rs.d_taps_gather.view(), rs.d_df_h.view(), n_rows, false));
        MGG_TRY(launch_mg_standard_rmsnorm(s, rs.d_df_h.view(), df_w_->hidden_norm.view(), rs.d_df_nin.view(),
                                           n_rows, H, dc.rms_norm_eps));

        SlotState& slot = rs.slots[slot_id];
        for (uint32_t l = 0; l < dc.num_layers; ++l) {
            const auto& L    = df_w_->layers[l];
            const auto& ring = slot.df_rings[l];
            MGG_TRY(nvfp4_linear(0u, L.k_proj, rs.d_df_nin.view(), rs.d_df_k.view(), n_rows, false));
            MGG_TRY(nvfp4_linear(0u, L.v_proj, rs.d_df_nin.view(), rs.d_df_v.view(), n_rows, false));
            MGG_TRY(launch_mg_df_qk_norm_rope_ring(s, DeviceView{}, rs.d_df_k.view(), rs.d_df_v.view(),
                                                   DeviceView{}, L.k_norm.view(), DeviceView{},
                                                   ring.k.view(), ring.v.view(),
                                                   n_rows, /*q_heads=*/0u, dc.num_kv_heads, dc.head_dim,
                                                   pos0, ring.cap, dc.rms_norm_eps, dc.rope_theta, d_pos_v));
        }
        return Status::Ok();
    };

    if (can_graph) {
        HipGraphKey key{};
        key.mode     = GraphMode::Custom;
        key.num_rows = static_cast<uint16_t>(n_rows);
        key.flags    = 5u;
        key.extra    = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                            static_cast<uint16_t>(slot_id));
        return run_paired_graphed(key, /*single_rank0=*/true, body, "dflash_ingest_path");
    }
    return body();
}

Status MuseGlimmerGraph::dflash_propose(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                                        uint32_t draft_k, MgDFlashDraft* out,
                                        bool use_full_vocab, uint32_t vocab_limit_override) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "dflash_propose: null out");
    return dflash_propose_impl(slot_id, anchor_pos, anchor_token, draft_k, use_full_vocab,
                               vocab_limit_override, /*return_lattice=*/false, out, nullptr);
}

Status MuseGlimmerGraph::dflash_propose_lattice(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                                                uint32_t draft_k, bool use_full_vocab, MgDFlashLattice* out,
                                                uint32_t vocab_limit_override) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "dflash_propose_lattice: null out");
    return dflash_propose_impl(slot_id, anchor_pos, anchor_token, draft_k, use_full_vocab,
                               vocab_limit_override, /*return_lattice=*/true, nullptr, out);
}

Status MuseGlimmerGraph::dflash_propose_impl(uint32_t slot_id, uint32_t anchor_pos, int32_t anchor_token,
                                             uint32_t draft_k, bool use_full_vocab,
                                             uint32_t vocab_limit_override, bool return_lattice,
                                             MgDFlashDraft* out_draft, MgDFlashLattice* out_lattice) {
    if (!df_w_) return Status::Err(ErrorCode::Unsupported, "dflash_propose: DFlash-2 not loaded");
    if (slot_id >= opts_.max_slots) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash_propose: invalid slot_id");
    }
    const uint32_t max_k = dflash_max_draft_k();
    if (draft_k == 0u || draft_k > max_k) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash_propose: draft_k out of drafter block range");
    }

    const auto& dc = df_w_->cfg;
    const uint32_t H = dc.hidden_size;
    const uint32_t I = dc.intermediate_size;
    const uint32_t B = draft_k + 1u; // [anchor, mask, ..., mask]
    const uint32_t kpn = 2u * dc.conv_kernel_size * (H / dc.conv_group_size);

    std::vector<int32_t> block_tokens(B, dc.mask_token_id);
    block_tokens[0] = anchor_token;
    MGG_TRY(validate_dflash_draft_block(draft_k, block_tokens, /*target=*/true, /*drafter=*/false));

    // Short-vocab scoring: limit DFlash lm_head to COMMON_IDS (98,304) unless rare-token EMA fell back
    // to full vocab. On TP=2 30B (V=202,048 -> rank 0 owns [0, 101,024)), ALL 98,304 rows live on rank 0
    // alone, eliminating rank 1's lm_head + top-16 AND BOTH TP=2 P2P AllReduces for the drafter head!
    const uint32_t full_vocab = ranks_[0].w.cfg.vocab_size;
    const uint32_t eff_vocab  = (vocab_limit_override > 0u)
                                    ? std::min<uint32_t>(vocab_limit_override, full_vocab)
                                    : (use_full_vocab ? full_vocab
                                                      : std::min<uint32_t>(MgRareTokenEma::kCommonIds, full_vocab));
    std::array<uint32_t, 2> lm_local_n{0u, 0u};
    for (uint32_t r = 0; r < tp_; ++r) {
        const uint32_t vb = ranks_[r].w.vocab_begin;
        const uint32_t vl = ranks_[r].w.vocab_local;
        lm_local_n[r] = (eff_vocab > vb) ? std::min<uint32_t>(vl, eff_vocab - vb) : 0u;
    }
    const bool rank1_active_head = (tp_ == 2u) && (lm_local_n[1] > 0u);
    const bool use_splitk_df     = (dc.head_dim == 128u);
    const bool use_p2p_merge     = rank1_active_head && (full_vocab <= (1u << 24));
    const bool can_graph         = graphs_enabled_ && use_splitk_df && (vocab_limit_override == 0u) &&
                                   (!rank1_active_head || use_p2p_merge);

    // 1. Upload anchor_pos + block tokens BEFORE graph launch.
    if (can_graph) {
        MGG_TRY(upload_step_inputs(tp_, anchor_pos, block_tokens));
    } else {
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            RankState& rs = ranks_[r];
            MGG_TRY(devs_[r]->compute_stream().upload_sync(
                block_tokens.data(), rs.d_tokens.view(), static_cast<uint64_t>(B) * sizeof(int32_t)));
        }
    }

    auto body = [&]() -> Status {
        // Raw un-normed target embed_tokens (sharded across TP ranks).
        for (uint32_t r = 0; r < tp_; ++r) {
            MGG_TRY(devs_[r]->set_current());
            RankState& rs = ranks_[r];
            MGG_TRY(launch_mg_embed_nvfp4(devs_[r]->compute_stream(), rs.d_tokens.view(),
                                          rs.w.embed_tokens.weight.view(), rs.w.embed_tokens.block_scale.view(),
                                          rs.w.embed_tokens.scale_2, rs.d_df_h.view(), B, H,
                                          rs.w.vocab_begin, rs.w.vocab_local,
                                          /*apply_embed_norm=*/false, dc.rms_norm_eps));
        }
        if (tp_ == 2u) {
            MGG_TRY(p2p_allreduce_bf16(ranks_[0].d_df_h.view(), ranks_[0].d_df_h.view(),
                                       ranks_[1].d_df_h.view(), ranks_[1].d_df_h.view(),
                                       static_cast<uint64_t>(B) * H));
        }

        // 5 DFlash-2 drafter layers on rank 0 (Split-KV wave32 non-causal block attention + dynamic convs).
        MGG_TRY(devs_[0]->set_current());
        HipStream&       s0      = devs_[0]->compute_stream();
        RankState&       rs0     = ranks_[0];
        SlotState&       slot0   = rs0.slots[slot_id];
        const DeviceView d_pos0  = can_graph ? rs0.d_pos0.view() : DeviceView{};
        for (uint32_t l = 0; l < dc.num_layers; ++l) {
            const auto& L    = df_w_->layers[l];
            const auto& ring = slot0.df_rings[l];

            MGG_TRY(launch_mg_standard_rmsnorm(s0, rs0.d_df_h.view(), L.input_ln.view(), rs0.d_df_nin.view(),
                                               B, H, dc.rms_norm_eps));
            MGG_TRY(launch_mg_df_bf16_linear(s0, rs0.d_df_nin.view(), L.attn_conv_kp.view(), rs0.d_df_kp.view(),
                                             B, kpn, H, false));
            MGG_TRY(launch_mg_df_dyn_conv(s0, rs0.d_df_nin.view(), rs0.d_df_kp.view(), L.attn_conv_base.view(),
                                          rs0.d_df_conv_in.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                          /*side=*/0u, /*add_to_res=*/false));

            MGG_TRY(nvfp4_linear(0u, L.q_proj, rs0.d_df_conv_in.view(), rs0.d_df_q.view(), B, false));
            MGG_TRY(nvfp4_linear(0u, L.k_proj, rs0.d_df_conv_in.view(), rs0.d_df_k.view(), B, false));
            MGG_TRY(nvfp4_linear(0u, L.v_proj, rs0.d_df_conv_in.view(), rs0.d_df_v.view(), B, false));

            MGG_TRY(launch_mg_df_qk_norm_rope_ring(s0, rs0.d_df_q.view(), rs0.d_df_k.view(), rs0.d_df_v.view(),
                                                   L.q_norm.view(), L.k_norm.view(), rs0.d_df_q_rot.view(),
                                                   ring.k.view(), ring.v.view(), B, dc.num_q_heads,
                                                   dc.num_kv_heads, dc.head_dim, anchor_pos, ring.cap,
                                                   dc.rms_norm_eps, dc.rope_theta, d_pos0));
            if (use_splitk_df) {
                MGG_TRY(launch_mg_df_block_attn_splitk(s0, rs0.d_df_q_rot.view(), ring.k.view(), ring.v.view(),
                                                       rs0.d_df_attn_split.view(), rs0.d_df_attn.view(),
                                                       B, dc.num_q_heads, dc.num_kv_heads, dc.head_dim,
                                                       anchor_pos, ring.cap, dc.sliding_window, dc.is_causal, d_pos0));
            } else {
                MGG_TRY(launch_mg_df_block_attn(s0, rs0.d_df_q_rot.view(), ring.k.view(), ring.v.view(),
                                                rs0.d_df_attn.view(), B, dc.num_q_heads, dc.num_kv_heads,
                                                dc.head_dim, anchor_pos, ring.cap, dc.sliding_window, dc.is_causal));
            }

            MGG_TRY(nvfp4_linear(0u, L.o_proj, rs0.d_df_attn.view(), rs0.d_df_o.view(), B, false));
            MGG_TRY(launch_mg_df_dyn_conv(s0, rs0.d_df_o.view(), rs0.d_df_kp.view(), L.attn_conv_base.view(),
                                          rs0.d_df_h.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                          /*side=*/1u, /*add_to_res=*/true));

            MGG_TRY(launch_mg_standard_rmsnorm(s0, rs0.d_df_h.view(), L.post_attn_ln.view(), rs0.d_df_nin.view(),
                                               B, H, dc.rms_norm_eps));
            MGG_TRY(launch_mg_df_bf16_linear(s0, rs0.d_df_nin.view(), L.mlp_conv_kp.view(), rs0.d_df_kp.view(),
                                             B, kpn, H, false));
            MGG_TRY(launch_mg_df_dyn_conv(s0, rs0.d_df_nin.view(), rs0.d_df_kp.view(), L.mlp_conv_base.view(),
                                          rs0.d_df_conv_in.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                          /*side=*/0u, /*add_to_res=*/false));

            MGG_TRY(nvfp4_linear(0u, L.mlp_gate_proj, rs0.d_df_conv_in.view(), rs0.d_mlp_gate.view(), B, false));
            MGG_TRY(nvfp4_linear(0u, L.mlp_up_proj, rs0.d_df_conv_in.view(), rs0.d_mlp_up.view(), B, false));
            MGG_TRY(launch_mg_swiglu(s0, rs0.d_mlp_gate.view(), rs0.d_mlp_up.view(), rs0.d_mlp_gate.view(), B * I));
            MGG_TRY(nvfp4_linear(0u, L.mlp_down_proj, rs0.d_mlp_gate.view(), rs0.d_df_o.view(), B, false));
            MGG_TRY(launch_mg_df_dyn_conv(s0, rs0.d_df_o.view(), rs0.d_df_kp.view(), L.mlp_conv_base.view(),
                                          rs0.d_df_h.view(), B, H, dc.conv_kernel_size, dc.conv_group_size,
                                          /*side=*/1u, /*add_to_res=*/true));
        }

        // Final drafter StandardRMSNorm on draft rows [1..B-1], target lm_head -> top-16 -> lattice/selector.
        DeviceView h_draft = rs0.d_df_h.view(static_cast<uint64_t>(H) * sizeof(uint16_t),
                                             static_cast<uint64_t>(draft_k) * H * sizeof(uint16_t));
        MGG_TRY(launch_mg_standard_rmsnorm(s0, h_draft, df_w_->final_norm.view(), rs0.d_df_nin.view(),
                                           draft_k, H, dc.rms_norm_eps));
        MGG_TRY(launch_mg_df_bf16_linear(s0, rs0.d_df_nin.view(), df_w_->sel_hidden_proj.view(), rs0.d_df_hp.view(),
                                         draft_k, dc.selector_rank, H, /*out_is_f32=*/true));

        if (rank1_active_head) {
            const uint64_t nin_elems = static_cast<uint64_t>(draft_k) * H;
            MGG_TRY(devs_[1]->set_current());
            MGG_TRY(devs_[1]->compute_stream().memset_async(ranks_[1].d_df_nin.view(), 0u,
                                                            nin_elems * sizeof(uint16_t)));
            MGG_TRY(p2p_allreduce_bf16(ranks_[0].d_df_nin.view(), ranks_[0].d_df_nin.view(),
                                       ranks_[1].d_df_nin.view(), ranks_[1].d_df_nin.view(), nin_elems));
        }

        const uint32_t active_head_ranks = rank1_active_head ? 2u : 1u;
        for (uint32_t r = 0; r < active_head_ranks; ++r) {
            MGG_TRY(devs_[r]->set_current());
            HipStream& s  = devs_[r]->compute_stream();
            RankState& rs = ranks_[r];
            MGG_TRY(nvfp4_linear(r, rs.w.lm_head, rs.d_df_nin.view(), rs.d_logits_f32.view(),
                                 draft_k, /*out_is_f32=*/true, /*force_exact=*/false, lm_local_n[r]));
            MGG_TRY(launch_mg_df_top16(s, rs.d_logits_f32.view(), rs.d_df_top_sids.view(),
                                       rs.d_df_top_svals.view(), rs.d_df_top_ids.view(),
                                       rs.d_df_top_vals.view(), draft_k,
                                       lm_local_n[r], rs.w.vocab_begin));
        }

        if (rank1_active_head && use_p2p_merge) {
            for (uint32_t r = 0; r < 2u; ++r) {
                MGG_TRY(devs_[r]->set_current());
                RankState& rs = ranks_[r];
                MGG_TRY(launch_mg_df_top16_pack_p2p(devs_[r]->compute_stream(), rs.d_df_top_ids.view(),
                                                    rs.d_df_top_vals.view(), rs.d_df_top_p2p.view(), draft_k, r));
            }
            const uint64_t p2p_elems = static_cast<uint64_t>(4u) * draft_k * kMgDfTopK;
            MGG_TRY(p2p_allreduce_f32(ranks_[0].d_df_top_p2p.view(), ranks_[0].d_df_top_p2p.view(),
                                      ranks_[1].d_df_top_p2p.view(), ranks_[1].d_df_top_p2p.view(), p2p_elems));
            MGG_TRY(devs_[0]->set_current());
            MGG_TRY(launch_mg_df_top16_merge_tp2(s0, rs0.d_df_top_p2p.view(), rs0.d_df_top_ids.view(),
                                                 rs0.d_df_top_vals.view(), draft_k));
        }

        if (!rank1_active_head || use_p2p_merge) {
            MGG_TRY(devs_[0]->set_current());
            const DeviceView d_anc = can_graph ? rs0.d_tokens.view() : DeviceView{};
            if (return_lattice) {
                MGG_TRY(launch_mg_df_lattice(s0, rs0.d_df_hp.view(), df_w_->sel_pred_codebook.view(),
                                             df_w_->sel_succ_codebook.view(), rs0.d_df_top_ids.view(),
                                             rs0.d_df_top_vals.view(), anchor_token, draft_k, full_vocab,
                                             dc.selector_rank, rs0.w.cfg.output_multiplier, rs0.w.cfg.final_softcap,
                                             rs0.d_df_lattice.view(), d_anc));
            } else {
                MGG_TRY(launch_mg_df_selector(s0, rs0.d_df_hp.view(), df_w_->sel_pred_codebook.view(),
                                              df_w_->sel_succ_codebook.view(), rs0.d_df_top_ids.view(),
                                              rs0.d_df_top_vals.view(), anchor_token, draft_k, full_vocab,
                                              dc.selector_rank, rs0.w.cfg.output_multiplier, rs0.w.cfg.final_softcap,
                                              rs0.d_df_pack_out.view(), d_anc));
            }
        }
        return Status::Ok();
    };

    if (can_graph) {
        HipGraphKey key{};
        key.mode      = GraphMode::DFlashDraft;
        key.num_rows  = static_cast<uint16_t>(draft_k);
        key.head_mode = use_full_vocab ? 0u : 1u;
        key.flags     = return_lattice ? 1u : 0u;
        key.extra     = make_graph_key_extra(static_cast<uint8_t>(ModelArch::MuseGlimmer), 0u,
                                             static_cast<uint16_t>(slot_id));
        MGG_TRY(run_paired_graphed(key, /*single_rank0=*/false, body,
                                   return_lattice ? "dflash_propose_lattice" : "dflash_propose"));
    } else {
        MGG_TRY(body());
        if (rank1_active_head && !use_p2p_merge) {
            // Host fallback only if vocab > 2^24.
            const size_t cnt = static_cast<size_t>(draft_k) * kMgDfTopK;
            std::vector<int32_t> id0(cnt), id1(cnt), merged_id(cnt);
            std::vector<float>   val0(cnt), val1(cnt), merged_val(cnt);
            MGG_TRY(devs_[0]->set_current());
            MGG_TRY(devs_[0]->compute_stream().download_sync(ranks_[0].d_df_top_ids.view(), id0.data(), cnt * sizeof(int32_t)));
            MGG_TRY(devs_[0]->compute_stream().download_sync(ranks_[0].d_df_top_vals.view(), val0.data(), cnt * sizeof(float)));
            MGG_TRY(devs_[1]->set_current());
            MGG_TRY(devs_[1]->compute_stream().download_sync(ranks_[1].d_df_top_ids.view(), id1.data(), cnt * sizeof(int32_t)));
            MGG_TRY(devs_[1]->compute_stream().download_sync(ranks_[1].d_df_top_vals.view(), val1.data(), cnt * sizeof(float)));
            for (uint32_t row = 0; row < draft_k; ++row) {
                uint32_t p0 = 0, p1 = 0;
                const size_t base = static_cast<size_t>(row) * kMgDfTopK;
                for (uint32_t k = 0; k < kMgDfTopK; ++k) {
                    const bool take0 = (p1 >= kMgDfTopK) ||
                                       (p0 < kMgDfTopK && host_arg_better(val0[base + p0], id0[base + p0],
                                                                          val1[base + p1], id1[base + p1]));
                    if (take0) {
                        merged_id[base + k]  = id0[base + p0];
                        merged_val[base + k] = val0[base + p0];
                        ++p0;
                    } else {
                        merged_id[base + k]  = id1[base + p1];
                        merged_val[base + k] = val1[base + p1];
                        ++p1;
                    }
                }
            }
            MGG_TRY(devs_[0]->set_current());
            MGG_TRY(devs_[0]->compute_stream().upload_sync(merged_id.data(), ranks_[0].d_df_top_ids.view(), cnt * sizeof(int32_t)));
            MGG_TRY(devs_[0]->compute_stream().upload_sync(merged_val.data(), ranks_[0].d_df_top_vals.view(), cnt * sizeof(float)));
            if (return_lattice) {
                MGG_TRY(launch_mg_df_lattice(devs_[0]->compute_stream(), ranks_[0].d_df_hp.view(),
                                             df_w_->sel_pred_codebook.view(), df_w_->sel_succ_codebook.view(),
                                             ranks_[0].d_df_top_ids.view(), ranks_[0].d_df_top_vals.view(),
                                             anchor_token, draft_k, full_vocab,
                                             dc.selector_rank, ranks_[0].w.cfg.output_multiplier,
                                             ranks_[0].w.cfg.final_softcap, ranks_[0].d_df_lattice.view()));
            } else {
                MGG_TRY(launch_mg_df_selector(devs_[0]->compute_stream(), ranks_[0].d_df_hp.view(),
                                              df_w_->sel_pred_codebook.view(), df_w_->sel_succ_codebook.view(),
                                              ranks_[0].d_df_top_ids.view(), ranks_[0].d_df_top_vals.view(),
                                              anchor_token, draft_k, full_vocab,
                                              dc.selector_rank, ranks_[0].w.cfg.output_multiplier,
                                              ranks_[0].w.cfg.final_softcap, ranks_[0].d_df_pack_out.view()));
            }
        }
    }

    MGG_TRY(devs_[0]->set_current());
    RankState& rs0 = ranks_[0];
    HipStream& s0  = devs_[0]->compute_stream();

    if (return_lattice) {
        const size_t   id_cnt   = static_cast<size_t>(draft_k) * kMgDfTopK;
        const size_t   sc_cnt   = static_cast<size_t>(draft_k) * kMgDfTopK * kMgDfTopK;
        const uint64_t id_bytes = static_cast<uint64_t>(id_cnt) * sizeof(int32_t);
        const uint64_t sc_bytes = static_cast<uint64_t>(sc_cnt) * sizeof(float);
        MGG_TRY(s0.download_async(rs0.d_df_top_ids.view(),
                                  rs0.h_download_buf.view(kDownloadLatIdsOff, id_bytes), id_bytes));
        MGG_TRY(s0.download_async(rs0.d_df_lattice.view(),
                                  rs0.h_download_buf.view(kDownloadLatScOff, sc_bytes), sc_bytes));
        MGG_TRY(s0.synchronize_spin());
        MGG_TRY(check_p2p_errors());

        out_lattice->depth = draft_k;
        out_lattice->cand_ids.resize(id_cnt);
        out_lattice->scores.resize(sc_cnt);
        const auto* base = static_cast<const uint8_t*>(rs0.h_download_buf.host_ptr());
        std::memcpy(out_lattice->cand_ids.data(), base + kDownloadLatIdsOff, static_cast<size_t>(id_bytes));
        std::memcpy(out_lattice->scores.data(), base + kDownloadLatScOff, static_cast<size_t>(sc_bytes));
        return Status::Ok();
    }

    MGG_TRY(s0.download_async(rs0.d_df_pack_out.view(),
                              rs0.h_download_buf.view(kDownloadPackOff, 33u * sizeof(int32_t)),
                              33u * sizeof(int32_t)));
    MGG_TRY(s0.synchronize_spin());
    MGG_TRY(check_p2p_errors());

    const auto* pack = reinterpret_cast<const int32_t*>(
        static_cast<const uint8_t*>(rs0.h_download_buf.host_ptr()) + kDownloadPackOff);
    const uint32_t nk = static_cast<uint32_t>(std::clamp(pack[0], 0, static_cast<int32_t>(draft_k)));
    out_draft->k = nk;
    out_draft->ids.resize(nk);
    out_draft->probs.resize(nk);
    for (uint32_t i = 0; i < nk; ++i) {
        out_draft->ids[i] = pack[1u + i];
        float p = 0.0f;
        std::memcpy(&p, &pack[1u + kMgDfTopK + i], sizeof(float));
        out_draft->probs[i] = p;
    }
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
