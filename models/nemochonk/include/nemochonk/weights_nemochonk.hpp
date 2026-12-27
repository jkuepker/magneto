#pragma once

// models/nemochonk/include/nemochonk/weights_nemochonk.hpp — TP=1/2 pread-streaming loader for the Mistral
// consolidated NemoChonk safetensors (`consolidated*.safetensors` + `consolidated.safetensors.index.json`).
//
// Two stages (same split as qwen4):
//   1. `build_nemochonk_load_plan` (pure CPU): classifies EVERY checkpoint tensor (name -> block / slot / shard
//      rule), validates shapes / dtypes / divisibility, and reports missing + unclaimed names. Skipped families:
//      vision (`vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*`,
//      `mm_embeddings.*`), MTP (`mtp_*` / `mtp.*`, unless `load_mtp`; `has_mtp` is recorded either way) and the
//      Phase-1-unused MXFP8 `*.qscale_*` tensors.
//   2. `load_nemochonk_weights`: one thread + one HipStream + one PinnedPool staging slice per rank,
//      `pread -> pinned -> upload_async` via `SafetensorsIndex` (zero mmap), per-device `DeviceBuffer` ownership.
//
// Checkpoint names (relative to `layers.{i}.`; verified real keys first, accepted aliases after `|`). Any tensor
// the classifier cannot place is reported by name (strict mode = load error).
//   mixer sublayer i:  attention_norm.weight | att_norm
//                      attention_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}
//                        (any att* name containing "logit" + read / write / retention)
//                      GDP: attention.{wq,wk,wv,wo,wo_gate,w_decay,w_beta,o_norm,q_conv1d,k_conv1d,v_conv1d}.weight,
//                           attention.decay.{A_log,dt_bias}  | {gdp,mixer,attn}.* , bare A_log / dt_bias
//                      DSA: attention.{wq,wk,wv,wo}.weight, attention.indexer.{q_input_norm.{weight,bias},
//                           wq_b.weight, wk.weight, k_norm.{weight,bias}, weights_proj.weight} (replicated extras)
//                      MoE ('E' after it): gate.weight, router_biases, routed_expert_{down_proj,norm,up_proj}.weight,
//                      shared_experts.{w1,w2}.weight, shortcut_moe_pre_norm.weight, shortcut_moe_reader.read_logit,
//                      experts.{0..E-1}.{w1,w2}.{weight,weight_scale}, ffn_norm.weight, ffn_connection.*
//   dense sublayer i:  ffn.ffn.{w1,w2}.weight | {ffn,feed_forward}.*, ffn_norm.weight, ffn_connection.*
//   global:            tok_embeddings.weight, output.weight, norm.weight, wide_residual_readout.read_logit
//
// TP=2 sharding (rank r):
//   tok_embeddings / output.weight: vocab rows [r*V/2, (r+1)*V/2)  (`v_begin..v_end`)
//   GDP: wq, wo_gate, q_conv1d, w_decay, A_log, dt_bias, o_norm ([n_v*dv] only) dim0 head split; wo dim1 split.
//        wk, wv, k_conv1d, v_conv1d, w_beta carry H_r Householder copies along dim0 in HEAD-MAJOR order
//        [heads][H_r][d] (checkpoint layout), so a contiguous dim0 split is an exact head split (default).
//        `gdp_householder_rank_major = true` switches to [H_r][heads][d] (SegRowSplit per Householder segment).
//   DSA: wq dim0 (n_heads/tp), wo dim1; wk, wv, indexer.* replicated.
//   dense FFN: w1 (w3) dim0, w2 dim1.
//   MoE: gate, router_biases, routed_expert_*, shortcut_moe_*, norms replicated; shared_experts w1 dim0, w2 dim1;
//        routed experts packed per block into 4 tensors (E_loc = expert_hidden_dim / tp):
//          experts_w1_u8       [E, E_loc, latent/2]   (rows [r*E_loc, +E_loc) of each [hidden, latent/2])
//          experts_w1_scale_u8 [E, E_loc, latent/32]
//          experts_w2_u8       [E, latent, E_loc/2]   (cols [r*E_loc/2, +E_loc/2) of each [latent, hidden/2])
//          experts_w2_scale_u8 [E, latent, E_loc/32]  (cols [r*E_loc/32, +E_loc/32))
//        streamed per expert directly into the packed buffer (no host-side 512-expert staging).
//   Wide-residual logits [num_residuals], A_log / dt_bias and router_biases are cast BF16 -> F32 on load.

#include "magneto/hip_ctx.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "nemochonk/config.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::nemochonk {

// =========================================================================================================
// 1. Pure host-side sharding geometry (constexpr; unit-tested on CPU)
// =========================================================================================================
constexpr float nc_bf16_to_f32(uint16_t bits) noexcept { return std::bit_cast<float>(uint32_t(bits) << 16); }

struct NcWindow {
    uint64_t begin = 0;
    uint64_t count = 0;
    constexpr bool operator==(const NcWindow&) const noexcept = default;
};

// Even split of `extent` over `tp` ranks; {0, 0} when not divisible or `rank >= tp`.
constexpr NcWindow nc_split(uint64_t extent, uint32_t tp, uint32_t rank) noexcept {
    if (tp == 0 || rank >= tp || extent % tp != 0) return {};
    const uint64_t c = extent / tp;
    return {uint64_t(rank) * c, c};
}

// Segmented dim0 split: dim0 = `segments` x seg_rows; rank r keeps, in segment `seg`, the source rows
// [seg*seg_rows + r*seg_rows/tp, +seg_rows/tp) (stored at local rows [seg*seg_rows/tp, +seg_rows/tp)).
constexpr NcWindow nc_segment_window(uint64_t dim0, uint32_t segments, uint32_t seg, uint32_t tp, uint32_t rank) noexcept {
    if (segments == 0 || seg >= segments || dim0 % segments != 0) return {};
    const uint64_t seg_rows = dim0 / segments;
    const NcWindow w        = nc_split(seg_rows, tp, rank);
    if (w.count == 0) return {};
    return {uint64_t(seg) * seg_rows + w.begin, w.count};
}

struct NcVocabShard {
    uint32_t v_begin = 0;
    uint32_t v_end   = 0;
    constexpr uint32_t size() const noexcept { return v_end - v_begin; }
    constexpr bool operator==(const NcVocabShard&) const noexcept = default;
};

constexpr NcVocabShard nc_vocab_shard(uint32_t vocab, uint32_t tp, uint32_t rank) noexcept {
    const NcWindow w = nc_split(vocab, tp, rank);
    return {uint32_t(w.begin), uint32_t(w.begin + w.count)};
}

// MXFP4 routed-expert geometry for one rank. `valid == false` when the hidden split is not MXFP4-block aligned.
struct NcExpertGeometry {
    bool     valid        = false;
    uint32_t num_experts  = 0;
    uint32_t hidden       = 0; // full expert_hidden_dim (w1 rows / w2 unpacked cols)
    uint32_t latent       = 0; // expert_latent_dim (w1 unpacked cols / w2 rows)
    uint32_t hidden_local = 0; // E_loc = hidden / tp

    // Checkpoint per-expert shapes (U8).
    std::array<uint64_t, 2> src_w1{}, src_w1_scale{}, src_w2{}, src_w2_scale{};
    // Packed per-rank shapes [E, ...] (U8).
    std::array<uint64_t, 3> w1{}, w1_scale{}, w2{}, w2_scale{};
    // Source windows inside each expert tensor: w1 / w1_scale row ranges, w2 / w2_scale column ranges.
    NcWindow w1_rows, w2_cols, w2_scale_cols;
    // Per-expert bytes on this rank (offset of expert e in the packed buffer = e * bytes).
    uint64_t w1_bytes = 0, w1_scale_bytes = 0, w2_bytes = 0, w2_scale_bytes = 0;
};

constexpr NcExpertGeometry nc_expert_geometry(uint32_t num_experts, uint32_t hidden, uint32_t latent, uint32_t tp,
                                              uint32_t rank, uint32_t block = 32) noexcept {
    NcExpertGeometry g;
    if (num_experts == 0 || tp == 0 || rank >= tp || block == 0 || block % 2 != 0) return g;
    if (latent % block != 0 || hidden % (uint64_t(tp) * block) != 0) return g;
    const uint64_t I = hidden, L = latent, Il = hidden / tp, E = num_experts;
    g.num_experts   = num_experts;
    g.hidden        = hidden;
    g.latent        = latent;
    g.hidden_local  = uint32_t(Il);
    g.src_w1        = {I, L / 2};
    g.src_w1_scale  = {I, L / block};
    g.src_w2        = {L, I / 2};
    g.src_w2_scale  = {L, I / block};
    g.w1            = {E, Il, L / 2};
    g.w1_scale      = {E, Il, L / block};
    g.w2            = {E, L, Il / 2};
    g.w2_scale      = {E, L, Il / block};
    g.w1_rows       = {uint64_t(rank) * Il, Il};
    g.w2_cols       = {uint64_t(rank) * (Il / 2), Il / 2};
    g.w2_scale_cols = {uint64_t(rank) * (Il / block), Il / block};
    g.w1_bytes       = Il * (L / 2);
    g.w1_scale_bytes = Il * (L / block);
    g.w2_bytes       = L * (Il / 2);
    g.w2_scale_bytes = L * (Il / block);
    g.valid          = true;
    return g;
}

// Whole-model per-rank geometry (derived from the config; `validate_tp` is applied).
struct NemoChonkTpGeometry {
    uint32_t         tp   = 1;
    uint32_t         rank = 0;
    NcVocabShard     vocab;
    uint32_t         gdp_qk_heads_local = 0;
    uint32_t         gdp_v_heads_local  = 0;
    uint32_t         dsa_heads_local    = 0;
    uint32_t         dense_hidden_local = 0;
    NcExpertGeometry experts;
};

Status compute_nemochonk_tp_geometry(const NemoChonkConfig& cfg, uint32_t tp, uint32_t rank, NemoChonkTpGeometry* out);

// =========================================================================================================
// 2. Load plan (pure CPU)
// =========================================================================================================
enum class NemoChonkShard : uint8_t {
    Replicate   = 0, // full tensor on every rank
    RowSplit    = 1, // dim0 / tp contiguous rows
    ColSplit    = 2, // 2D: dim1 / tp column window
    SegRowSplit = 3, // dim0 = segments x seg_rows; every segment row-split (see `nc_segment_window`)
};

enum class NemoChonkCast : uint8_t { None = 0, ToF32 = 1 }; // ToF32: BF16 (or F32) -> F32 on load

enum class NemoChonkSlot : uint8_t {
    // global
    TokEmbeddings, OutputWeight, NormWeight, WideResidualReadLogit,
    // block: mixer side
    AttNorm, AttReadLogit, AttWriteLogit, AttRetentionLogit,
    GdpWq, GdpWk, GdpWv, GdpWoGate, GdpQConv1d, GdpKConv1d, GdpVConv1d, GdpWDecay, GdpWBeta, GdpALog, GdpDtBias,
    GdpONorm, GdpWo,
    DsaWq, DsaWk, DsaWv, DsaWo,
    // block: FFN side
    FfnNorm, FfnReadLogit, FfnWriteLogit, FfnRetentionLogit,
    DenseW1, DenseW2, DenseW3,
    MoeGate, MoeRouterBiases, RoutedExpertDownProj, RoutedExpertNorm, RoutedExpertUpProj, ShortcutMoePreNorm,
    ShortcutReadLogit, SharedW1, SharedW2, SharedW3,
    ExpertsW1, ExpertsW1Scale, ExpertsW2, ExpertsW2Scale,
    // replicated families keyed by name (`extra_key`)
    BlockExtra, // indexer.*, shortcut_moe_*, other routed_expert_* (key = name relative to `layers.{i}.`)
    Mtp,        // mtp tensors when `load_mtp` (key = full name)
    Count
};

std::string_view nemochonk_slot_name(NemoChonkSlot s) noexcept;

struct NemoChonkPlanEntry {
    std::string           name;                      // checkpoint tensor name
    SafetensorsDType      dtype = SafetensorsDType::Unknown;
    std::vector<uint64_t> shape;                     // full checkpoint shape
    NemoChonkSlot         slot  = NemoChonkSlot::Count;
    int32_t               block = -1;                // -1 = global / MTP
    std::string           extra_key;                 // BlockExtra / Mtp
    NemoChonkShard        mode     = NemoChonkShard::Replicate;
    NemoChonkCast         cast     = NemoChonkCast::None;
    uint32_t              segments = 1;              // SegRowSplit
    uint32_t              dest_index = 0;            // packed experts: expert id
    uint32_t              dest_count = 1;            // packed experts: num_experts

    uint64_t              row_bytes() const noexcept; // source bytes per dim0 row
    SafetensorsDType      local_dtype() const noexcept { return cast == NemoChonkCast::ToF32 ? SafetensorsDType::F32 : dtype; }
    std::vector<uint64_t> local_shape(uint32_t tp) const; // per destination slot (no leading [dest_count])
    uint64_t              local_bytes(uint32_t tp) const; // bytes of one destination slot on a rank
};

// Block index of the `mtp_layers.0` layer in the sharded MTP layout (`NemoChonkDeviceWeights::mtp_block`).
inline constexpr int32_t kNcMtpBlock = -2;

struct NemoChonkLoadOptions {
    uint32_t tp       = 1;
    bool     load_mtp = false;
    // With load_mtp: shard `mtp_layers.0.*` exactly like a trunk DSA + shortcut-MoE block (into
    // `NemoChonkDeviceWeights::mtp_block`: wq / wo / experts / shared experts split, the rest replicated) and
    // column-split `mtp_linear.weight` (rank r holds columns [r * dim, (r + 1) * dim) at TP = 2). false = legacy
    // layout: every MTP tensor replicated in `mtp`, keyed by name.
    bool     mtp_sharded = false;
    bool     strict   = true;  // unclaimed tensors fail the plan (false: listed in `unclaimed` and skipped)
    bool     gdp_householder_rank_major = false; // checkpoint is head-major; true = [H_r][heads][d] SegRowSplit
    bool     embed_host                 = false; // keep `tok_embeddings.weight` in host RAM (zero VRAM for embed)
    uint64_t staging_bytes_per_rank     = 64ULL << 20; // `load_nemochonk_checkpoint` staging (sum <= 512 MiB)
};

struct NemoChonkLoadPlan {
    uint32_t                        tp      = 1;
    bool                            has_mtp = false; // checkpoint carries MTP tensors
    bool                            load_mtp = false;
    bool                            embed_host = false; // load tok_embeddings into host RAM instead of VRAM
    std::vector<NemoChonkPlanEntry> entries;
    std::vector<std::string>        unclaimed;       // non-strict only
    uint64_t checkpoint_tensors = 0;
    uint64_t vision_skipped     = 0;
    uint64_t mtp_skipped        = 0;
    uint64_t qscale_skipped     = 0;
    uint64_t mtp_layer_tensors  = 0;   // mtp_layers.0.* tensors classified into the sharded MTP block
};

// Pure CPU. Error message lists missing / mismatched / unclaimed names (first few of each).
Status build_nemochonk_load_plan(const NemoChonkConfig& cfg, const SafetensorsIndex& index,
                                 const NemoChonkLoadOptions& opts, NemoChonkLoadPlan* out);

// =========================================================================================================
// 3. Device-resident weights (per rank)
// =========================================================================================================
struct NemoChonkTensor {
    DeviceBuffer          buf;
    SafetensorsDType      dtype = SafetensorsDType::Unknown; // LOCAL dtype (F32 after a cast)
    std::vector<uint64_t> shape;                              // LOCAL shape ([E, ...] for packed experts)

    bool       valid() const noexcept { return buf.valid(); }
    DeviceView view() const noexcept { return buf.view(); }
};

struct NemoChonkBlockWeights {
    NemoChonkBlockSpec spec;

    // Mixer pre-norm + wide-residual connection (F32 [num_residuals]).
    NemoChonkTensor att_norm, att_read_logit_f32, att_write_logit_f32, att_retention_logit_f32;

    // GDP (spec.is_gdp()); local head counts = n_heads / tp.
    NemoChonkTensor gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate;
    NemoChonkTensor gdp_q_conv1d, gdp_k_conv1d, gdp_v_conv1d;
    NemoChonkTensor gdp_w_decay, gdp_w_beta, gdp_A_log_f32, gdp_dt_bias_f32, gdp_o_norm, gdp_wo;

    // DSA (spec.is_dsa): wq / wo head-split, wk / wv replicated; indexer tensors in `extras` ("attention.indexer.*").
    NemoChonkTensor dsa_wq, dsa_wk, dsa_wv, dsa_wo;

    // FFN pre-norm + wide-residual connection (dense or MoE).
    NemoChonkTensor ffn_norm, ffn_read_logit_f32, ffn_write_logit_f32, ffn_retention_logit_f32;

    // Dense FFN (spec.is_dense).
    NemoChonkTensor dense_w1, dense_w2, dense_w3; // w3 only if the checkpoint has it

    // Shortcut latent MoE (spec.is_moe).
    NemoChonkTensor moe_gate, moe_router_biases_f32;
    NemoChonkTensor routed_expert_down_proj, routed_expert_norm, routed_expert_up_proj;
    NemoChonkTensor shortcut_moe_pre_norm, shortcut_read_logit_f32; // reader logits if stored as [num_residuals]
    NemoChonkTensor shared_w1, shared_w2, shared_w3;
    NemoChonkTensor experts_w1_u8, experts_w1_scale_u8, experts_w2_u8, experts_w2_scale_u8;

    // Replicated families without a dedicated field, keyed by name relative to `layers.{i}.`.
    std::map<std::string, NemoChonkTensor, std::less<>> extras;

    NemoChonkTensor*       slot(NemoChonkSlot s) noexcept;
    const NemoChonkTensor* find_extra(std::string_view rel) const noexcept {
        auto it = extras.find(rel);
        return it == extras.end() ? nullptr : &it->second;
    }
};

struct NemoChonkDeviceWeights {
    uint32_t rank    = 0;
    uint32_t tp      = 1;
    uint32_t v_begin = 0; // vocab shard of tok_embeddings / output_weight: rows [v_begin, v_end)
    uint32_t v_end   = 0;
    bool     has_mtp = false; // checkpoint carries MTP
    bool     mtp_loaded = false;

    NemoChonkTensor tok_embeddings;               // [V_local, dim] BF16 (invalid when host_tok_embeddings is used)
    std::shared_ptr<const std::vector<uint16_t>> host_tok_embeddings; // [V, dim] BF16 host RAM (embed_host == true)
    NemoChonkTensor output_weight;                // [V_local, dim] BF16
    NemoChonkTensor norm_weight;                  // [dim] BF16
    NemoChonkTensor wide_residual_read_logit_f32; // [num_residuals] F32

    std::vector<NemoChonkBlockWeights>                   blocks;
    std::map<std::string, NemoChonkTensor, std::less<>> mtp; // full name -> tensor (load_mtp; mtp_linear col-split
                                                              // in the sharded layout)
    NemoChonkBlockWeights mtp_block;                          // sharded layout: mtp_layers.0 (DSA + shortcut MoE)

    NemoChonkTensor* global_slot(NemoChonkSlot s) noexcept;
};

struct NemoChonkRankTarget {
    HipDevice* device = nullptr; // `set_current()` + `alloc_device` target
    HipStream* stream = nullptr; // this rank's stream
    PinnedView staging;          // from the device's PinnedPool; `stream_*` double-buffers inside it
};

struct NemoChonkLoadStats {
    uint64_t              checkpoint_tensors = 0;
    uint64_t              vision_skipped     = 0;
    uint64_t              mtp_skipped        = 0;
    uint64_t              qscale_skipped     = 0;
    bool                  has_mtp            = false;
    std::vector<uint64_t> rank_tensors_loaded;
    std::vector<uint64_t> rank_vram_bytes;
};

// Streams all ranks in parallel (one thread each). `ranks.size()` must equal `plan.tp`; summed staging must not
// exceed `kDefaultPinnedCapBytes` (512 MiB).
Status load_nemochonk_weights(const NemoChonkConfig& cfg, const SafetensorsIndex& index, const NemoChonkLoadPlan& plan,
                              std::span<NemoChonkRankTarget> ranks, std::vector<NemoChonkDeviceWeights>* out,
                              NemoChonkLoadStats* stats = nullptr);

// Convenience: indexes `dir`, builds the plan, allocates `opts.staging_bytes_per_rank` of pinned staging from each
// device's PinnedPool, and streams on each device's `transfer_stream()`. `devices.size()` must equal `opts.tp`.
Status load_nemochonk_checkpoint(const std::string& dir, const NemoChonkConfig& cfg, const NemoChonkLoadOptions& opts,
                                 std::span<HipDevice* const> devices, std::vector<NemoChonkDeviceWeights>* out,
                                 NemoChonkLoadStats* stats = nullptr);

} // namespace magneto::nemochonk
