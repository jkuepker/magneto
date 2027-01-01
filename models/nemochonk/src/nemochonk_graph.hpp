#pragma once

// models/nemochonk/src/nemochonk_graph.hpp — NemoChonk-Nano (Mistral 5 hybrid GDP + DSA + Shortcut Latent MoE)
// forward graph for TP = 1 / TP = 2 on gfx1201. PURE C++20 (zero HIP headers): every GPU op goes through
// `HipStream`, `HipBlasLtContext`, `k_p2p::launch_p2p_allreduce` and the nemochonk kernel headers (included by the
// .cpp only, behind one adapter block).
//
// ---------------------------------------------------------------------------------------------------------------
// Exact equations (docs/plans/2026-12-18-nemochonk-architecture.md §2). Numeric contract shared bit-for-bit in
// spirit by `tools/gen_nemochonk_tiny_golden.py` and the FP64 reference in `tests/test_nemochonk_kernels_gpu.cpp`:
//
//   streams S[t, s, d] (BF16, s = 0..num_residuals-1) = embed[tok_t, d]              (wide_residual_init)
//   read(S, rl)            x[t, d] = sum_s sigmoid(rl[s]) * S[t, s, d]                 (F32)
//   read_rmsnorm(S, rl, w) bf16( x * rsqrt(mean(x^2) + rms_eps) * w )                  (plain weight)
//   write(S, u, wl, kl)    S = bf16(S * (1 - max_forget * sigmoid(-kl[s])) + u * (2 * sigmoid(wl[s])))
//                          (+ extra_update: u = f32(u0) + f32(u1), the MoE shared-expert output)
//
//   GDP (per GDP layer, heads h are TP-sharded, n_qk_heads == n_v_heads):
//     xn = read_rmsnorm(S, attention_connection.reader.read_logit, attention_norm)
//     q = bf16(xn @ wq^T), k = bf16(xn @ wk^T), v = bf16(xn @ wv^T)   (head-major: q [h][128], k [h][r][128],
//                                          v [h][r][64]) -> packed [T, q_dim | k_dim | v_dim] (pack_qkv)
//     gate = bf16(xn @ wo_gate^T) [T, nv*64]; dec = bf16(xn @ w_decay^T) [T, nv]; bl = bf16(xn @ w_beta^T) [T, nv*Hr]
//     c = bf16(silu(causal depthwise conv_K(qkv; q|k|v_conv1d [*, K])))  (conv state = last K-1 rows of qkv)
//     split_qkv(c) -> q, k, v ; q = l2norm(q, 1e-6) * 128^-0.5 ; k_r = l2norm(k_r, 1e-6) ;
//     g = -exp(A_log) * softplus(dec + dt_bias) ; beta_r = sigmoid(bl_r) ; S_h [64, 128] F32:
//       r = 0: S *= exp(g) ; for r = 0..Hr-1: S += beta_r * (v_r - S k_r) k_r^T ;  o = bf16(S q) (after r = Hr-1)
//     y = bf16( rmsnorm_per_head(o * silu(gate), rms_eps) * o_norm.weight[nv_local * 64 | 64] )
//     mixer_out = AllReduce(bf16(y @ wo^T)) [T, dim]
//
//   DSA (sparse MQA, NoPE, q heads TP-sharded, the single KV head + the indexer are replicated):
//     q = bf16(xn @ wq^T) [T, nq, hd] ; k = bf16(xn @ wk^T) [T, hd] ; v = bf16(xn @ wv^T) [T, hd]
//     qi = bf16(layernorm(xn; q_input_norm, idx_eps) @ wq_b^T) [T, ih, ihd]
//     ki = bf16(layernorm(bf16(xn @ indexer.wk^T); k_norm, idx_eps)) [T, ihd]      (cached per position)
//     wi = bf16(xn @ weights_proj^T) [T, ih] (scaled by (ih * ihd)^-0.5 in FP32 inside the indexer kernel)
//     score(t, j) = sum_h wi[t, h] * relu(qi[t, h] . ki[j]),  0 <= j <= pos_t
//     sel(t) = all j <= pos_t if pos_t + 1 <= index_topk, else top-index_topk by (score desc, j asc)
//     o[t, h] = sum_{j in sel} softmax_j(q[t,h] . k[j] / sqrt(hd)) v[j]  (F32 accum, BF16 out)
//     mixer_out = AllReduce(bf16(o @ wo^T))
//
//   S = write(S, mixer_out, attention_connection.writer.{write_logit, discount.retention_logit})
//                                                                                  (AFTER the MoE shortcut read)
//
//   Dense FFN:  xf = read_rmsnorm(S, ffn_connection.reader.read_logit, ffn_norm)
//               out = AllReduce(bf16(clamped_relu2(bf16(xf @ w1^T)) @ w2^T)); S = write(S, out, ffn_connection)
//   Shortcut latent MoE (sc is read from the PRE-mixer streams):
//     sc = read_rmsnorm(S_pre, shortcut_moe_reader.read_logit, shortcut_moe_pre_norm)
//     logits = f32(sc @ gate^T) [T, E]; p = sigmoid(logits); key = p + router_biases;
//     top-k by (key desc, id asc); w_k = p[id_k] / sum p[top] * routed_scale
//     z = bf16(sc @ routed_expert_down_proj^T) [T, latent]
//     y = AllReduce(bf16(sum_k w_k * W2_e f32(clamped_relu2(W1_e z))))   (MXFP4 E2M1 + UE8M0 block-32, F32 stage 1)
//     routed = bf16(rmsnorm(y, routed_expert_norm, rms_eps) @ routed_expert_up_proj^T)  [T, dim]
//     xf = read_rmsnorm(S, ffn_connection.reader.read_logit, ffn_norm)              (POST-mixer streams)
//     shared = AllReduce(bf16(clamped_relu2(bf16(xf @ shared_experts.w1^T)) @ shared_experts.w2^T))
//     S = write(S, routed, ffn_connection, extra_update = shared)
//   clamped_relu2(x) = max(0, c * tanh(x / c))^2, c = squared_relu_tanh_clamp_scale (16)
//
//   Final: logits[t, v] = f32(read_rmsnorm(S, wide_residual_readout.read_logit, norm) @ output^T)  (vocab-sharded)
// ---------------------------------------------------------------------------------------------------------------
//
// Tensor names: the REAL Mistral consolidated names (`NcNames`, P = "layers.{mixer_sublayer}.", F = dense:
// "layers.{ffn_sublayer}.", MoE: P). TP sharding is the loader's job: the graph only consumes TP-LOCAL, EXACT-SIZE
// `DeviceView`s (`NemoChonkRankViews`). Two binders share one size table: `bind_rank_views_from_weights` (real
// checkpoint, straight from the `NemoChonkDeviceWeights` slots) and `bind_rank_views` (name lookup, tests).

#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include "nemochonk/weights_nemochonk.hpp"
#include "p2p_allreduce.hpp"
#include "nemochonk_state.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcNumResiduals   = 3;
inline constexpr float    kNcMaxForget      = 0.1f;
inline constexpr float    kNcRmsEps         = 1e-5f;
inline constexpr float    kNcL2Eps          = 1e-6f;
inline constexpr float    kNcIndexerLnEps   = 1e-6f;
inline constexpr uint32_t kNcGdpNormGroup   = 64;
inline constexpr uint32_t kNcMxfp4Block     = 32;
inline constexpr uint32_t kNcMaxBatchSeqs   = 64;

enum class NcMixerKind : uint8_t { Gdp = 0, Dsa = 1 };
enum class NcFfnKind : uint8_t { None = 0, Dense = 1, Moe = 2 };

// One of the 40 blocks (`blocks_of_sublayers`): a mixer sublayer plus an optional FFN sublayer.
struct NcBlock {
    uint32_t    block_idx      = 0;
    uint32_t    mixer_sublayer = 0;
    uint32_t    ffn_sublayer   = 0;     // valid when ffn != None (MoE weights still live under mixer_sublayer)
    NcMixerKind mixer          = NcMixerKind::Gdp;
    NcFfnKind   ffn            = NcFfnKind::None;
    uint32_t    mixer_ordinal  = 0;     // index among GDP (or DSA) layers
    uint32_t    ffn_ordinal    = 0;     // index among Dense (or MoE) FFNs

    bool has_ffn() const noexcept { return ffn != NcFfnKind::None; }
    bool is_moe() const noexcept { return ffn == NcFfnKind::Moe; }
    // Safetensors prefix of the FFN parameters (dense FFNs keep their own index, MoEs live under the mixer's).
    uint32_t ffn_key_sublayer() const noexcept { return ffn == NcFfnKind::Dense ? ffn_sublayer : mixer_sublayer; }
};

// Global (un-sharded) geometry. Built from the sibling `NemoChonkConfig` (adapter in the .cpp) or directly (tests).
struct NemoChonkDims {
    uint32_t dim               = 3072;
    uint32_t vocab_size        = 262144;
    uint32_t hidden_dim        = 12288;   // dense FFN hidden
    // GDP
    uint32_t gdp_qk_heads      = 24;
    uint32_t gdp_v_heads       = 24;
    uint32_t gdp_qk_head_dim   = 128;
    uint32_t gdp_v_head_dim    = 64;
    uint32_t gdp_householder   = 3;
    uint32_t gdp_conv_kernel   = 4;
    // DSA
    uint32_t dsa_heads         = 16;
    uint32_t dsa_kv_heads      = 1;
    uint32_t dsa_head_dim      = 256;
    uint32_t index_heads       = 4;
    uint32_t index_head_dim    = 128;
    uint32_t index_topk        = 2048;
    // MoE
    uint32_t num_experts       = 512;
    uint32_t moe_topk          = 10;
    uint32_t expert_hidden_dim = 4096;
    uint32_t expert_latent_dim = 768;
    uint32_t shared_hidden_dim = 4096;
    float    routed_scale      = 3.16f;
    float    tanh_clamp        = 16.0f;
    bool     router_bias_on_logits = false; // moe.router_bias_space == "logits"
    // Trunk / wide residual
    float    rms_eps           = kNcRmsEps;
    uint32_t num_residuals     = kNcNumResiduals;
    float    max_forget        = kNcMaxForget;
    float    indexer_eps       = kNcIndexerLnEps;
    // Built-in MTP (`mtp` in params.json): one single-stream DSA + shortcut-MoE layer with the trunk's DSA / MoE
    // geometry, `mtp_depth` chained drafts. has_mtp = the MTP weights are bound (NemoChonkRankViews::mtp).
    bool     has_mtp           = false;
    uint32_t mtp_depth         = 0;

    std::vector<NcBlock> blocks;

    // Parses `hybrid_layer_pattern` ('M' GDP, '*' DSA, '-' dense FFN, 'E' shortcut MoE) into `blocks`.
    static Status parse_pattern(std::string_view pattern, std::vector<NcBlock>* out);
    Status validate(uint32_t tp) const;

    uint32_t num_gdp_layers() const noexcept;
    uint32_t num_dsa_layers() const noexcept;
    uint32_t num_moe_layers() const noexcept;
    uint32_t num_dense_layers() const noexcept;

    // TP-local helpers.
    uint32_t gdp_heads_local(uint32_t tp) const noexcept { return gdp_v_heads / tp; }
    uint32_t gdp_q_dim_local(uint32_t tp) const noexcept { return gdp_heads_local(tp) * gdp_qk_head_dim; }
    uint32_t gdp_k_dim_local(uint32_t tp) const noexcept { return gdp_householder * gdp_q_dim_local(tp); }
    uint32_t gdp_v_dim_local(uint32_t tp) const noexcept { return gdp_householder * gdp_heads_local(tp) * gdp_v_head_dim; }
    uint32_t gdp_conv_channels_local(uint32_t tp) const noexcept {
        return gdp_q_dim_local(tp) + gdp_k_dim_local(tp) + gdp_v_dim_local(tp);
    }
    uint32_t gdp_o_dim_local(uint32_t tp) const noexcept { return gdp_heads_local(tp) * gdp_v_head_dim; }
    uint32_t dsa_heads_local(uint32_t tp) const noexcept { return dsa_heads / tp; }
    uint32_t vocab_local(uint32_t tp) const noexcept { return vocab_size / tp; }
    uint32_t hidden_local(uint32_t tp) const noexcept { return hidden_dim / tp; }
    uint32_t expert_hidden_local(uint32_t tp) const noexcept { return expert_hidden_dim / tp; }
    uint32_t shared_hidden_local(uint32_t tp) const noexcept { return shared_hidden_dim / tp; }
};

// Checkpoint tensor names: the REAL Mistral consolidated names accepted by `build_nemochonk_load_plan` (one place;
// mirrored by tools/gen_nemochonk_tiny_golden.py). `slot_name` maps a loader slot to its canonical name.
struct NcNames {
    static std::string layer(uint32_t sublayer, std::string_view suffix) {
        return "layers." + std::to_string(sublayer) + "." + std::string(suffix);
    }
    static constexpr std::string_view kEmbed   = "tok_embeddings.weight";
    static constexpr std::string_view kNorm    = "norm.weight";
    static constexpr std::string_view kOutput  = "output.weight";
    static constexpr std::string_view kReadout = "wide_residual_readout.read_logit";
    // Optional fused GDP projection (synthetic fast path only; the real checkpoint stores wq / wk / wv).
    static constexpr std::string_view kGdpWqkv = "attention.wqkv.weight";
    // Packed TP-local MXFP4 routed experts (name-lookup path only; the loader packs `experts.{e}.{w1,w2}.*` into the
    // `NemoChonkBlockWeights::experts_*` slots): [E, I_local, latent/2], [E, I_local, latent/32], [E, latent, I_local/2],
    // [E, latent, I_local/32] U8.
    static constexpr std::string_view kExpertsW1       = "experts.w1.blocks";
    static constexpr std::string_view kExpertsW1Scale  = "experts.w1.scales";
    static constexpr std::string_view kExpertsW2       = "experts.w2.blocks";
    static constexpr std::string_view kExpertsW2Scale  = "experts.w2.scales";

    // Name (relative to "layers.{i}.", or global for block < 0 slots) of a loader slot; empty for BlockExtra / Mtp.
    static std::string_view rel_name(NemoChonkSlot s) noexcept;
};

// Per-rank wide-residual parameter set (F32 [num_residuals] each).
struct NcWideResidualViews {
    DeviceView read_logits;
    DeviceView write_logits;
    DeviceView retention_logits;
};

// Per-row FP8 E4M3FN (OCP) trunk weight: q U8 [N, K] + F32 dequant scale [N] (value = f32(q) * scale[n]).
struct NcQuantView {
    DeviceView q;
    DeviceView scale;
    bool valid() const noexcept { return q.valid() && scale.valid(); }
};

// Trunk projections that may carry an FP8 overlay (`NcBlockViews::q[...]`). When the overlay is valid the BF16 view
// of the same projection may be invalid (its buffer is released after quantization). Deliberately NOT quantized
// (BF16 / F32 forever): router gate, indexer weights_proj, GDP w_decay / w_beta (decay / Householder gates, a few
// rows each), norms, conv1d, wide-residual logits, embeddings, attention math.
enum NcLin : uint32_t {
    kNcLinGdpWq = 0,
    kNcLinGdpWk,
    kNcLinGdpWv,
    kNcLinGdpWoGate,
    kNcLinGdpWo,
    kNcLinDsaWq,
    kNcLinDsaWk,
    kNcLinDsaWv,
    kNcLinDsaWo,
    kNcLinIdxWqB,
    kNcLinIdxWk,
    kNcLinFfnW1,
    kNcLinFfnW2,
    kNcLinMoeDown,
    kNcLinMoeUp,
    kNcLinSharedW1,
    kNcLinSharedW2,
    kNcLinCount
};

// TP-local per-block weights (BF16 [out_local, in] unless stated). Every view is EXACT-SIZE.
struct NcBlockViews {
    // mixer common
    NcWideResidualViews attn_wr;
    DeviceView          attention_norm;        // [dim]
    // GDP
    DeviceView gdp_wqkv;                        // OPTIONAL fused [conv_channels_local, dim] (invalid => 3 GEMMs + pack)
    DeviceView gdp_wq;                          // [q_dim_local, dim]       q [h][128]
    DeviceView gdp_wk;                          // [k_dim_local, dim]       k [h][Hr][128]
    DeviceView gdp_wv;                          // [v_dim_local, dim]       v [h][Hr][64]
    DeviceView gdp_wo_gate;                     // [nv_local * 64, dim]
    DeviceView gdp_w_decay;                     // [nv_local, dim]
    DeviceView gdp_w_beta;                      // [nv_local * Hr, dim]
    NcQuantView gdp_wqkvg_q;                    // [R3] OPTIONAL concatenated FP8 [q_dim + k_dim + v_dim + o_dim, dim]
    DeviceView gdp_w_db;                        // [R3] OPTIONAL concatenated BF16 [nv_local + nv_local * Hr, dim]
    DeviceView gdp_q_conv, gdp_k_conv, gdp_v_conv; // [q|k|v_dim_local, K]
    DeviceView gdp_A_log;                       // F32 [nv_local]
    DeviceView gdp_dt_bias;                     // F32 [nv_local]
    DeviceView gdp_o_norm;                      // [nv_local * 64] (per channel) or [64] (shared across heads)
    DeviceView gdp_wo;                          // [dim, nv_local * 64]
    // DSA
    DeviceView dsa_wq;                          // [nq_local * hd, dim]
    DeviceView dsa_wk;                          // [hd, dim] (replicated)
    NcQuantView dsa_wqkvik_q;                   // [C2R1] OPTIONAL concatenated FP8 [qd + 2 hd + ihd, dim]
    DeviceView dsa_wv;                          // [hd, dim] (replicated)
    DeviceView dsa_wo;                          // [dim, nq_local * hd]
    DeviceView idx_wq_b;                        // [ih * ihd, dim] (replicated)
    DeviceView idx_wk;                          // [ihd, dim]
    DeviceView idx_weights_proj;                // [ih, dim]
    DeviceView idx_q_norm_w, idx_q_norm_b;      // [dim]
    DeviceView idx_k_norm_w, idx_k_norm_b;      // [ihd]
    // FFN common
    NcWideResidualViews ffn_wr;
    DeviceView          ffn_norm;              // [dim]
    // Dense FFN
    DeviceView ffn_w1;                          // [hidden_local, dim]
    DeviceView ffn_w2;                          // [dim, hidden_local]
    // Shortcut latent MoE
    DeviceView moe_reader_logits;               // F32 [num_residuals] shortcut_moe_reader.read_logit
    DeviceView moe_pre_norm;                    // [dim]
    DeviceView moe_gate;                        // [E, dim] (replicated)
    DeviceView moe_router_bias;                 // F32 [E]
    DeviceView moe_down_proj;                   // [latent, dim] (replicated)
    DeviceView moe_expert_norm;                 // [latent]
    DeviceView moe_up_proj;                     // [dim, latent] (replicated)
    DeviceView moe_w1_blocks, moe_w1_scales;    // U8 [E, I_local, latent / 2], [E, I_local, latent / 32]
    DeviceView moe_w2_blocks, moe_w2_scales;    // U8 [E, latent, I_local / 2], [E, latent, I_local / 32]
    DeviceView shared_w1;                       // [Is_local, dim]
    DeviceView shared_w2;                       // [dim, Is_local]
    // Optional FP8 overlays (load-time quantization, `NemoChonkGraphOptions::trunk_fp8`), indexed by NcLin.
    std::array<NcQuantView, kNcLinCount> q{};
};

// MTP module (`mtp_norm_e`, `mtp_norm_h`, `mtp_linear`, `mtp_layers.0.*`, `mtp_norm`), TP-local:
//   en = rmsnorm(embed(next_token), norm_e); hn = rmsnorm(h, norm_h)   (h = trunk hidden AFTER the final norm --
//   the checkpoint wiring, calibrated on the 95B; MAGNETO_NC_MTP_POST_NORM_H=0: the pre-final-norm readout)
//   x0 = mtp_linear @ [en | hn]  (column-split at TP = 2: rank r multiplies its half -> P2P AllReduce)
//   h1 = x0 + DSA(rmsnorm(x0, attention_norm))                             (single stream, pre-norm residual)
//   h2 = h1 + routed(rmsnorm(x0, shortcut_moe_pre_norm)) + shared(rmsnorm(h1, ffn_norm))
//   draft logits = output @ rmsnorm(h2, norm)   (shared lm_head); next depth: h = rmsnorm(h2, norm) (post-norm wiring)
struct NcMtpViews {
    NcBlockViews               blk;      // DSA + shortcut MoE views (wide-residual / GDP views unset)
    DeviceView                 norm_e, norm_h, norm;   // BF16 [dim]
    // mtp_linear column halves, BF16 [dim, dim] each: TP = 1: lin[0] = columns [0, dim), lin[1] = [dim, 2 dim);
    // TP = 2: lin[0] = this rank's half (rank r = columns [r dim, (r + 1) dim)), lin[1] unset.
    std::array<DeviceView, 2>  lin{};
    std::array<NcQuantView, 2> lin_q{};  // FP8 overlays
    bool has_lin(uint32_t h) const noexcept { return lin[h].valid() || lin_q[h].valid(); }
    bool valid() const noexcept {
        return norm_e.valid() && norm_h.valid() && norm.valid() && has_lin(0) &&
               (blk.dsa_wq.valid() || blk.q[kNcLinDsaWq].valid());
    }
};

struct NemoChonkRankViews {
    DeviceView embed;                // BF16 [V_local, dim] (vocab-sharded rows [vocab_begin, vocab_end); invalid when host_embed is set)
    std::shared_ptr<const std::vector<uint16_t>> host_embed; // optional full [V, dim] BF16 in host RAM (`embed_host`)
    DeviceView output;               // BF16 [V_local, dim] (invalid when output_q carries the lm_head)
    NcQuantView output_q;            // optional FP8 lm_head shard [V_local, dim] (`lm_head_fp8`)
    DeviceView final_norm;           // BF16 [dim]
    DeviceView readout_logits;       // F32 [num_residuals]
    uint32_t   vocab_begin = 0;      // vocab shard of embed / output; vocab_end == 0 => rank r owns
    uint32_t   vocab_end   = 0;      // [r * V_local, (r + 1) * V_local) (filled by NemoChonkGraph::create)
    std::vector<NcBlockViews> blocks;
    NcMtpViews mtp;                  // optional (dims.has_mtp)
};

// Name-based lookup used to bind views (rank-local tensors; empty view = missing). Returned views should be
// EXACT-SIZE (a view up to 256 B larger is accepted and sliced; `o_norm` is classified per-channel vs shared by size).
using NcTensorLookup = std::function<DeviceView(const std::string& name)>;
// Binds every view of rank `rank` from `lookup` (real Mistral names, `NcNames`); fails with FormatError naming the
// first missing / mis-sized tensor. A fused `attention.wqkv.weight` is used when present; otherwise, if `pack_wqkv`
// is set, it is asked to provide one (receives exact-size wq, wk, wv; must return a persistent [C_local, dim] view);
// otherwise the graph runs three GEMMs + `pack_qkv` (no extra VRAM).
using NcPackWqkvFn = std::function<Status(uint32_t block, const DeviceView& wq, const DeviceView& wk,
                                          const DeviceView& wv, DeviceView* out)>;
Status bind_rank_views(const NemoChonkDims& dims, uint32_t tp, const NcTensorLookup& lookup,
                       const NcPackWqkvFn& pack_wqkv, NemoChonkRankViews* out);
// Binds every view straight from the loader's per-rank slots (no name round-trip; DSA indexer from
// `find_extra("attention.indexer.*")`). Views are sliced to the exact byte size implied by each tensor's shape.
Status bind_rank_views_from_weights(const NemoChonkDims& dims, const NemoChonkDeviceWeights& w,
                                    NemoChonkRankViews* out);

// Fills `d` from params.json (`NemoChonkConfig`). `shared_hidden_dim` (not in params.json) defaults to
// `moe.expert_hidden_dim`; `create_from_checkpoint` overrides it from the loaded `shared_experts.w1` shape.
Status dims_from_config(const NemoChonkConfig& c, NemoChonkDims* d);

struct NemoChonkGraphOptions {
    uint32_t tp                 = 1;
    std::array<int32_t, kNcMaxTpRanks> device_ids{0, 1};
    uint32_t max_slots          = 16;
    uint32_t max_model_len      = 65536;
    uint32_t max_tokens         = 2048;   // max T per forward (prefill chunk); lowered at create() to fit the budget
    uint32_t logits_rows        = 64;     // max logits rows per forward
    uint32_t page_tokens        = 256;
    uint32_t num_kv_pages       = 0;
    uint64_t kv_budget_bytes    = 0;
    uint32_t scratch_records    = 0;      // rollback scratch records (the engine never rolls back)
    bool     enable_snapshots   = true;
    // Wave 7 VRAM layout; each has an env override read at create():
    uint32_t dev_snapshots      = 4;      // snapshots kept on the device, the rest in pinned host RAM as exact F32
                                          // (MAGNETO_NC_DEV_SNAP_LRU; 0 = snapshots off, >= max_slots = all on device)
    uint32_t max_spec_seqs      = 4;      // sequences that can hold MTP verify records at once (MAGNETO_NC_MAX_SPEC_SEQS;
                                          // 0 = every slot, also the default under MAGNETO_NO_NC_ADAPTIVE_MTP=1)
    uint64_t vram_reserve_bytes = 384ULL << 20;   // left free by the KV auto-sizing (MAGNETO_NC_VRAM_RESERVE_MB)
    uint32_t p2p_blocks         = 8;
    uint64_t p2p_spin_limit     = 0;      // 0 = spin forever (production); tests set a bound
    bool     prepin_blaslt      = true;
    // Per-rank activation arena budget. `max_tokens` is reduced (64-row steps) until the arena fits; the two
    // context-/expert-sized scratches are capped separately and the kernels using them run in row chunks.
    uint64_t workspace_budget_bytes = 768ULL << 20;
    uint64_t indexer_scores_bytes   = 64ULL << 20;  // F32 [rows, max_model_len] indexer scratch (>= 1 row)
    // MoE scratch: SIMT F32 [rows * topk, I_local + latent] or the grouped-WMMA layout (the larger of the two per row;
    // >= 16 rows). 224 MiB holds a full 4096-token prefill chunk with [NC-W10] E4M3 `inter` (210.33 MiB at TP = 2) or
    // a 2048-token chunk with F32 `inter` (220.17 MiB) -- one expert-weight pass per MoE layer.
    uint64_t moe_workspace_bytes    = 224ULL << 20;

    // ---- Phase 2 Wave 1 fast paths (every knob also has an env override read at create(), see nemochonk_graph.cpp) --
    bool     use_gemv             = true;   // M <= 16 projections: grouped FP8 / BF16 GEMV (MAGNETO_NC_GEMV=0: hipBLASLt)
    uint32_t moe_grouped_min_tokens = 64;   // grouped WMMA MoE for T >= this (0 = never; MAGNETO_NC_MOE_NO_WMMA=1 /
                                            // MAGNETO_NC_MOE_WMMA_MIN_T=<n>)
    bool     use_hip_graphs       = true;   // paired per-rank HipGraphs for pure decode steps (MAGNETO_NC_HIP_GRAPHS=0)
    uint32_t graph_warmup_steps   = 1;      // eager executions of a graph key before its capture
    bool     device_argmax        = true;   // greedy_only forwards: device argmax + 8 B / row D2H (MAGNETO_NC_DEVICE_ARGMAX=0)
    // Phase 2 Wave 2:
    bool     fuse_mix_moe_ar      = true;   // TP = 2 MoE blocks: ONE P2P AllReduce over [moe_y | mix_out] (MAGNETO_NC_FUSE_AR=0)
    // DSA KV + indexer-K cache in OCP FP8 E4M3FN with per-row F32 scales (storage only: attention math stays BF16 /
    // FP32; ~2x KV pages). from_engine: `--kv-dtype fp8` (EngineConfig::kv_fp8); MAGNETO_NC_KV_FP8=0/1 overrides.
    bool     kv_fp8               = false;
    // Load-time FP8 E4M3FN per-row trunk quantization (create_from_checkpoint only; `create()` keeps caller views):
    bool     trunk_fp8            = false;  // from_engine: true unless MAGNETO_NC_TRUNK_BF16=1
    bool     lm_head_fp8          = true;   // with trunk_fp8: also the lm_head shard (MAGNETO_NC_LM_HEAD_FP8=0 keeps BF16)
    // Phase 2 Wave 3: built-in MTP speculative decoding with `mtp_depth` (1..3) chained drafts (0 = off). Loads the
    // MTP weights (sharded), adds one DSA KV layer for the MTP layer and `mtp_depth` GDP records per `max_spec_seqs`.
    uint32_t mtp_depth            = 0;
    // Opt-in host-RAM tok_embeddings (`MAGNETO_NC_EMBED_HOST=1`, default 0): keeps [V, dim] BF16 in host RAM and
    // gathers active step rows asynchronously via PinnedPool (frees ~805 MiB/card at TP = 2, 1.61 GiB at TP = 1).
    bool     embed_host           = false;
    // [R1 tail absorb] Regular prefill chunk when max_tokens also leaves room for a short prompt tail (0 = max_tokens).
    uint32_t prefill_base_tokens  = 0;
    // Strict rows-exact mode (from EngineConfig::strict_rows_exact): forces row-invariant GEMV on narrow BF16
    // projections so prefill rows never drift with hipBLASLt Split-K M-bucketing.
    bool     strict_rows_exact    = false;

    static NemoChonkGraphOptions from_engine(const EngineConfig& e);
};

// False when MAGNETO_NO_NC_ADAPTIVE_MTP=1: always draft the full depth, whatever the batch (pre-Wave-7 behaviour).
bool nc_adaptive_mtp_enabled() noexcept;
// False when MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN=1: rolls back `mtp_forward_chain` under `embed_host` to the
// per-depth host embedding gather fallback (`ErrorCode::Unsupported`) for clean 1-by-1 A/B on tatooine.
bool nc_w8_embed_host_chain_enabled() noexcept;
// Wave 9 latched flags:
//   P2P_MIXMOE & MTP_P2P3: default ON (`MAGNETO_NO_NC_W9_*=1` rolls back individually).
//   SPARSE_FFN & MORPH_SPEC: opt-in default OFF (`MAGNETO_NC_W9_*=1` enables; `MAGNETO_NO_NC_W9_*=1` forces OFF).
bool nc_w9_p2p_mixmoe_enabled() noexcept;   // default ON; MAGNETO_NO_NC_W9_P2P_MIXMOE=1 disables
bool nc_w9_mtp_p2p3_enabled() noexcept;     // default ON; MAGNETO_NO_NC_W9_MTP_P2P3=1 disables
bool nc_w9_sparse_ffn_enabled() noexcept;   // default OFF; MAGNETO_NC_W9_SPARSE_FFN=1 enables (NO_* overrides)
bool nc_w9_morph_spec_enabled() noexcept;   // default OFF; MAGNETO_NC_W9_MORPH_SPEC=1 enables (NO_* overrides)
// Wave 10 prefill roofline latched rollback flag (default ON; MAGNETO_NO_NC_W10_CHUNK4K=1 keeps 2048 default chunk).
bool nc_w10_chunk4k_enabled() noexcept;

// Rows-exact steps: every sequence has <= kNcExactMaxRows tokens (decode R = 1, MTP verify R = 1 + depth <= 4) or is a [R2]
// speculative verify of <= 8 tokens (train-free chains, kNcVerifyMaxRows in nemochonk_r2_helpers.hpp). Such
// steps run ONLY row-invariant kernels (16-row GEMV passes, SIMT MoE, GEMV lm_head), so a token's logits are
// bit-identical whatever the batch / R / co-scheduled sequences -- the `--spec mtp` == `--spec off` T = 0 contract.
inline constexpr uint32_t kNcExactMaxRows = 4u;
inline constexpr uint32_t kNcMtpMaxDepth  = 3u;

struct NcSeqInput {
    uint32_t                 slot        = 0;
    std::span<const int32_t> tokens;
    bool                     want_logits = true;   // logits row for the LAST token
    bool                     all_logits  = false;  // logits rows for EVERY token (prompt logprobs)
    // Speculative verify (tokens.size() - 1 <= state_pool().config().spec_records_limit()): row 0's recurrent state goes to the slot's current
    // record, row j >= 1's to its spec record j - 1; NOTHING is committed by forward() -- the caller commits the
    // accepted prefix with NemoChonkGraph::accept().
    bool                     verify      = false;
};

struct NcLogitRow {
    uint32_t seq   = 0;
    uint32_t token = 0;
};

struct NcForwardRequest {
    std::span<const NcSeqInput> seqs;
    // Every logits row of this step will only be consumed through greedy(): the graph reduces each row on device
    // (per-rank argmax, NaN -> -inf, lowest id on ties) and downloads 8 B / row / rank instead of the F32 shard.
    // logits_row / topk_row / sample_row stay valid afterwards (they download the device rows on demand).
    bool greedy_only = false;
};

// One sequence of an MTP step (positions are MTP KV positions == trunk positions of the paired hidden states).
// Row j pairs the NEXT token tokens[j] (the token at trunk position pos0 + j + 1) with the hidden state of trunk
// position pos0 + j: taken from the last trunk forward's rows [h_row + j] (h_row >= 0), or -- for a chained draft
// step (h_row < 0, one token) -- from the previous mtp_forward's output for its sequence `prev_seq`.
struct NcMtpSeq {
    uint32_t                 slot        = 0;
    uint32_t                 pos0        = 0;
    std::span<const int32_t> tokens;
    int32_t                  h_row       = 0;
    uint32_t                 prev_seq    = 0;
    bool                     want_draft  = true;   // greedy draft from the last row
    // [R1 lazy MTP] The first `stash_rows` tokens take their hidden rows from the slot's stash rows
    // `[stash_off, stash_off + stash_rows)` (see NemoChonkGraph::mtp_stash) and token `stash_rows + j`
    // from trunk row `h_row + j`. Requires h_row >= 0.
    uint32_t                 stash_rows  = 0;
    uint32_t                 stash_off   = 0;
};

// [R1 lazy MTP] Saves trunk hidden rows [h_row, h_row + n) of the last forward into rows [dst_row, dst_row + n) of the
// slot's device stash (capacity kNcR1MtpStashRows), so their MTP KV rows can be written by a later mtp_forward.
struct NcMtpStash {
    uint32_t slot    = 0;
    uint32_t h_row   = 0;
    uint32_t n       = 0;
    uint32_t dst_row = 0;
};

struct NcMtpRequest {
    std::span<const NcMtpSeq> seqs;
    // When true (T > 0 sampled MTP drafting), also downloads the full F32 draft logits rows for `want_draft` sequences
    // so the caller can read them via `logits_row(k, ...)` right after `mtp_forward`.
    bool                      want_logits = false;
    // [R1] KV-only catch-up: every row runs embed / norms / mtp_linear / attention norm / [wk, wv, idx_wk] / KV write with
    // exactly the kernels and the row count T of the full step (so the MTP KV is bit-identical), but the DSA top-k, MQA,
    // wo, MoE and head run ONLY for the want_draft rows. [R2] T <= 16 rows run as HipGraphs, more stay eager. The draft rows then take the T = #drafts kernel
    // path, so the draft logits may differ from the full step in rounding (drafts are verified: outputs never change).
    bool                      kv_only     = false;
};

struct NcForwardResult {
    uint32_t                       num_logit_rows = 0;
    std::span<const NcLogitRow>    rows;           // valid until the next forward
    uint32_t                       num_tokens     = 0;
};

struct NemoChonkGraphMetrics {
    uint64_t steps                  = 0;
    uint64_t tokens                 = 0;
    uint64_t allreduce_calls        = 0;
    uint64_t blaslt_prepinned_shapes = 0;
    uint64_t workspace_bytes_per_rank = 0;
    // HipGraphs: hits = replayed steps; misses = graph-ELIGIBLE steps (pure decode) that ran eagerly (warm-up, capture
    // failure, disabled key). Ineligible steps (prefill / mixed / prompt-logprobs) are counted separately.
    bool     hip_graphs_enabled     = false;
    uint64_t hip_graph_hits         = 0;
    uint64_t hip_graph_misses       = 0;
    uint64_t hip_graph_captures     = 0;
    uint64_t hip_graph_capture_failures = 0;
    uint64_t steps_eager_ineligible = 0;
    uint64_t hip_graph_evictions    = 0;   // LRU evictions across bounded HipGraph caches
    uint64_t greedy_device_steps    = 0;   // forwards whose logits were reduced on device (greedy_only)
    uint64_t moe_grouped_launches   = 0;   // grouped-WMMA MoE launches (prefill)
    bool     mtp_enabled            = false;
    uint64_t mtp_steps              = 0;   // mtp_forward calls
    uint64_t mtp_rows               = 0;   // MTP layer rows (catch-up + drafts)
    uint64_t mtp_graph_steps        = 0;   // mtp_forward calls on a HipGraph-eligible shape
    uint64_t mtp_eager_ineligible   = 0;   // mtp_forward / chain steps that ran eagerly as graph-ineligible
    uint64_t prefill_overlap_blocks = 0;   // [R2] MoE blocks whose AllReduces ran on the auxiliary stream
    uint64_t rows_exact_steps       = 0;   // forwards on the rows-exact path (decode / verify)
    bool     early_reject_lm_enabled = false;
    uint64_t early_reject_steps     = 0;   // greedy MTP verify forwards using Early-Reject lm_head
    bool     trunk_fp8              = false;
    bool     lm_head_fp8            = false;
    uint64_t fp8_weight_bytes_per_rank   = 0;  // FP8 q + scales allocated (rank 0)
    uint64_t bf16_weight_bytes_freed_per_rank = 0;  // BF16 trunk / head bytes released after quantization (rank 0)
    NemoChonkStateMetrics state;
};

class NemoChonkGraph {
public:
    ~NemoChonkGraph();
    NemoChonkGraph(const NemoChonkGraph&) = delete;
    NemoChonkGraph& operator=(const NemoChonkGraph&) = delete;

    // Builds the graph over caller-owned devices (`devices.size() == opts.tp`) and pre-bound TP-local weights
    // (`views.size() == opts.tp`). `keep_alive` holds whatever owns the weight buffers (type-erased).
    static Status create(const NemoChonkGraphOptions& opts, const NemoChonkDims& dims,
                         std::span<HipDevice* const> devices, std::vector<NemoChonkRankViews> views,
                         std::vector<std::shared_ptr<void>> keep_alive, std::unique_ptr<NemoChonkGraph>* out);

    // Loads a Mistral consolidated checkpoint (params.json + *.safetensors) through the sibling nemochonk config /
    // weight loaders, creating and owning HipDevice(opts.device_ids[r]) for r < tp.
    static Status create_from_checkpoint(const std::string& root, const NemoChonkGraphOptions& opts,
                                         std::unique_ptr<NemoChonkGraph>* out);

    // ---------------- forward ----------------
    // One sub-batch: sum of tokens <= max_tokens, logits rows <= logits_rows, one entry per slot, tokens start at
    // `state_pool().seq_len(slot)`. Synchronous (all ranks drained); commits the new lengths to the pool.
    Status forward(const NcForwardRequest& req, NcForwardResult* out);

    // ---------------- built-in MTP speculative decoding ----------------
    bool   mtp_enabled() const noexcept;
    // Commits a verify sequence: `rows` (1 .. tokens) accepted rows of the slot's last verify, new length `new_len`.
    Status accept(uint32_t slot, uint32_t new_len, uint32_t rows);
    // Runs the MTP layer (catch-up rows + one draft per want_draft sequence, greedy; written to `out_drafts` in seq
    // order). Must follow the trunk forward whose hidden rows it reads (h_row >= 0). Invalidates that forward's
    // logits rows (call greedy / sample_row first).
    Status mtp_forward(const NcMtpRequest& req, std::span<int32_t> out_drafts);
    // [R1 lazy MTP] Device-to-device copies only (enqueued, no host sync). Must follow the trunk forward of the rows.
    Status mtp_stash(std::span<const NcMtpStash> copies);
    // [nc-w4-mtp-chain] The catch-up step of `req` (every sequence h_row >= 0 and want_draft) followed by
    // chain_depth - 1 chained one-row draft steps per sequence, entirely on device (nemochonk_mtp_ops.hpp: one H2D, one
    // D2H, one sync). out_drafts_col_major[depth * S + i] = draft `depth` of seq i (S = req.seqs.size(), size >=
    // chain_depth * S); bit-identical to mtp_forward(req) + (chain_depth - 1) mtp_forward calls with h_row = -1,
    // prev_seq = i, pos0 = last_pos_i + depth. Needs last_pos_i + chain_depth <= max_model_len. Returns Unsupported
    // (BEFORE touching any state) for shapes it does not handle; afterwards behaves like the last chained mtp_forward.
    Status mtp_forward_chain(const NcMtpRequest& req, uint32_t chain_depth, std::span<int32_t> out_drafts_col_major);

    // ---------------- logits (host merge across TP shards) ----------------
    Status logits_row(uint32_t row, std::span<float> out_full_vocab) const;   // [vocab_size] F32
    Status greedy(std::span<int32_t> out_ids) const;                          // lowest id on ties
    Status topk_row(uint32_t row, uint32_t k, std::span<int32_t> ids, std::span<float> vals) const;
    Status sample_row(uint32_t row, const SamplingParams& p, uint64_t* rng_state, int32_t* out_id) const;

    // ---------------- accessors ----------------
    const NemoChonkDims&         dims() const noexcept { return dims_; }
    const NemoChonkGraphOptions& options() const noexcept { return opts_; }
    uint32_t                     tp() const noexcept { return opts_.tp; }
    HipDevice&                   device(uint32_t r) const noexcept { return *devices_[r]; }
    NemoChonkStatePool&          state_pool() noexcept { return *pool_; }
    const NemoChonkStatePool&    state_pool() const noexcept { return *pool_; }
    uint32_t                     vocab_size() const noexcept { return dims_.vocab_size; }
    uint32_t                     max_tokens() const noexcept { return opts_.max_tokens; }
    uint32_t                     logits_rows_capacity() const noexcept { return opts_.logits_rows; }
    NemoChonkGraphMetrics        metrics() const noexcept;

    // Diagnostic: rank-0 streams [T, num_residuals, dim] (BF16 on device, widened to F32) after the last forward.
    Status download_streams(std::vector<float>* out) const;

private:
    struct Workspace;
    struct Impl;

    NemoChonkGraph() = default;
    Status init();
    // FP8 overlay of the loaded checkpoint (before init(): prepin never touches a released BF16 view and the KV pool is
    // sized from the VRAM the quantization freed). Quantizes rank by rank, releases each BF16 buffer after its FP8 copy
    // is complete and invalidates the BF16 view.
    Status quantize_trunk(std::vector<NemoChonkDeviceWeights>* w);

    NemoChonkGraphOptions                    opts_;
    NemoChonkDims                            dims_;
    std::vector<std::unique_ptr<HipDevice>>  owned_devices_;
    std::vector<HipDevice*>                  devices_;
    std::vector<NemoChonkRankViews>          views_;
    std::vector<std::shared_ptr<void>>       keep_alive_;
    std::unique_ptr<NemoChonkStatePool>      pool_;
    std::unique_ptr<Impl>                    impl_;
    std::shared_ptr<std::vector<DeviceBuffer>> mtp_store_;      // TP = 1 mtp_linear column halves (owners)
    uint64_t                                 fp8_bytes_   = 0;   // rank 0 FP8 overlay bytes
    uint64_t                                 bf16_freed_  = 0;   // rank 0 BF16 bytes released
    bool                                     head_fp8_    = false;
    bool                                     trunk_fp8_   = false;
};

} // namespace magneto::nemochonk
