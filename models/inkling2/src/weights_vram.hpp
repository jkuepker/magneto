#pragma once

// models/inkling2/src/weights_vram.hpp — Streaming Discrete-VRAM `.dynamo` v1 Weight Bundle Loader.
//
// Streams tensor payloads via POSIX `pread` -> reusable 64 MiB `PinnedBuffer` (double-buffered
// 2 x 32 MiB halves) -> `transfer_stream().upload_async` into contiguous 256 B-aligned VRAM
// `DeviceBuffer` slabs. NEVER leaves `.dynamo` files `mmap`-resident in host RAM!
//
// Supports all 5 target weight tiers (Native, P12, FP8Attn, Turbo, EXL3), `skip_unused_mtp`
// (~476-620 MiB VRAM savings when DFlash2 active), on-load CPU unpack of the 144 tiny
// `P12_Lossless` loop controllers into BF16 `ctrl_bf16`, and CPU-only (`device == nullptr`)
// metadata/header inspection mode.

#include "magneto/fitq.hpp"
#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"
#include "model_config.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace magneto {
using namespace magneto::inkling2;

struct TensorEntry {
    DynamoTensorDesc desc           = {};
    DeviceView       data;                // Discrete VRAM view (empty in CPU-only mode or if skipped)
    DeviceView       aux;                 // Discrete VRAM aux view (P12_AUX or inline FP8 scales)
    bool             skipped_upload = false;
};

struct LoopControllerWeights {
    QuantWeightView down;   // [64, 4608]
    QuantWeightView gain;   // [2304, 64]
    QuantWeightView forget; // [2304, 64]
};

struct LayerWeights {
    uint32_t layer_idx       = 0;
    bool     is_full_layer   = false;
    bool     is_core_layer   = false;
    bool     split_sensitive = false;

    // Attention projections (Native/P12 use unified in_proj; FP8Attn/Turbo/EXL3 use split sensitive)
    QuantWeightView in_proj;      // [8600|8664, 2304]
    QuantWeightView in_proj_main; // [8192, 2304]
    QuantWeightView wr_du;        // [384, 2304]
    QuantWeightView sink_proj;    // [24, 2304]
    QuantWeightView kv_taps;      // [64, 2304] (full layers only)
    QuantWeightView wo_ud;        // [2304, 3072]

    // Attention clips, rel-pos basis, norms, and lag-major short convs
    DeviceView q_l2_clip;         // [24, 128] BF16
    DeviceView rel_l2_clip;       // [24, 16] BF16
    DeviceView rel_proj_t;        // [1024, 16] BF16
    DeviceView attn_norm;         // [2304] BF16 (SWA layers)
    DeviceView q_norm;            // [2304] BF16 (full layers)
    DeviceView k_norm;            // [2304] BF16 (full layers)
    DeviceView v_norm;            // [2304] BF16 (full layers)
    DeviceView k_sconv;           // [4, 1024] BF16 lag-major (static on SWA, static_w on full)
    DeviceView v_sconv;           // [4, 1024] BF16 lag-major
    DeviceView attn_sconv;        // [4, 2304] BF16 lag-major
    DeviceView mlp_sconv;         // [4, 2304] BF16 lag-major
    DeviceView mlp_norm;          // [2304] BF16

    // Loop core cross-pass queries & rank-64 controllers (layers core_start..core_end-1)
    DeviceView                           loop_msg_queries; // [4, 2304] F32 (order: attn/q, k, v, mlp)
    std::array<LoopControllerWeights, 4> ctrl;             // Original views (0=attn, 1=k, 2=v, 3=mlp)
    std::array<LoopControllerWeights, 4> ctrl_bf16;        // Unpacked BF16 QuantWeightViews (QuantKind::None)

    // MoE router & experts
    DeviceView      router_w;     // [128, 2304] BF16
    DeviceView      router_bias;  // [128] F32
    DeviceView      expert_perm;  // Optional [128] U32
    QuantWeightView w13;          // [128, 2304, ...] pre-deinterleaved gate|up (NVFP4 / MXFP8 / EXL3)
    QuantWeightView w2;           // [128, 2304, ...] (NVFP4 / MXFP8 / EXL3)
};

struct DSparkLayerWeights {
    DeviceView      input_norm;     // [2304] BF16
    DeviceView      post_attn_norm; // [2304] BF16
    DeviceView      dflare_norm;    // [2304] BF16
    DeviceView      q_norm;         // [128] BF16
    DeviceView      k_norm;         // [128] BF16
    DeviceView      k_norm_ctx;     // [128] BF16
    QuantWeightView qkv;            // [5120, 2304]
    QuantWeightView ctx_kv;         // [2048, 2304]
    QuantWeightView o_proj;         // [2304, 3072]
    QuantWeightView gate_up;        // [18432, 2304]
    QuantWeightView down;           // [2304, 9216]
};

struct DSparkWeights {
    bool            loaded = false;
    DraftWeightTier tier   = DraftWeightTier::BF16;

    DeviceView fuse_alpha;         // [4, 4] F32
    DeviceView mask_embed;         // [2304] BF16
    DeviceView norm;               // [2304] BF16
    std::array<DSparkLayerWeights, kDsparkNumLayers> layers;

    DeviceView markov_dflare_norm; // [2304] BF16
    DeviceView markov_w1;          // [200058, 256] BF16
    DeviceView markov_rnn_proj_w;  // [768, 5120] BF16
    DeviceView markov_rnn_proj_b;  // [768] BF16
    DeviceView markov_fold_w;      // [200058, 256] BF16
    DeviceView markov_fold_b;      // [200058] F32

    QuantWeightView draft_unembed;
};

struct GlobalWeights {
    DeviceView      embed;           // [200058, 2304] BF16
    DeviceView      embed_norm;      // [2304] BF16
    DeviceView      norm;            // [2304] BF16
    QuantWeightView unembed;         // [200058, 2304] BF16 | P12 | FP8_PerRow | NVFP4

    bool       has_head_screen = false;
    DeviceView screen_fp8;           // [200058, 2304] FP8_E4M3
    DeviceView screen_scale;         // [200058] F32
    DeviceView screen_err_l2;        // [200058] F32

    std::vector<DeviceView> attn_queries; // [num_layers - 1], idx i-1 for layer i >= 1
    std::vector<DeviceView> mlp_queries;  // [num_layers]
    DeviceView              output_query; // [2304] F32

    // Contiguous [num_core_layers, 4, hidden_size] F32 view in VRAM for LoopMsgPreDispatch
    DeviceView all_loop_msg_queries;
};

// Native FITQ v1.0 dense & heterogeneous-expert VRAM views (used when `is_fitq() == true`).
struct FitqDenseMatrixView {
    DeviceView      payload;    // u8 (Plain8) or u32 (Packed)
    DeviceView      s_row;      // [rows] fp16
    DeviceView      sign_in;    // [ceil(cols/32)] u32 (empty if rot_in == 1)
    DeviceView      out_signs;  // [ceil(rows/32)] u32 (empty if rot_out == 1)
    FitqStorageKind kind    = FitqStorageKind::Plain8;
    FitqCodeType    code    = FitqCodeType::T3;
    uint32_t        rows    = 0;
    uint32_t        cols    = 0;
    uint32_t        rot_in  = 1;
    uint32_t        rot_out = 1;
    float           unit    = 1.0f;

    bool valid() const noexcept { return payload.valid() && s_row.valid(); }
};

struct FitqMoeGroupView {
    DeviceView slab;       // Contiguous u32 streams for all 128 experts
    DeviceView descs;      // [128] kernels::FitqExpertDesc (16 B each)
    DeviceView s_row;      // [128, rows_per_expert] fp16
    DeviceView out_signs;  // [128, ceil(rows_per_expert/32)] u32
    DeviceView sign_in;    // w13: [1, ceil(H/32)] shared; w2: [128, ceil(I/32)] per-expert
    uint32_t   rows_per_expert = 0; // 2304 (deinterleaved gate|up for w13; H for w2)
    uint32_t   cols_per_expert = 0; // 2304 (H for w13; I=1152 for w2)
    uint32_t   rot_in          = 1;
    uint32_t   rot_out         = 1;
    uint32_t   code_mask       = 0; // bitmask of active FitqCodeType 0..6
    uint32_t   bucket_counts[kFitqNumCodeTypes] = {};
    DeviceView bucket_eids[kFitqNumCodeTypes]; // int32_t[bucket_counts[ct]]

    bool valid() const noexcept { return slab.valid() && descs.valid() && s_row.valid(); }
};

struct FitqLayerWeights {
    bool                has_stacked5 = false;
    FitqDenseMatrixView in_proj5; // [8576, 2304] = q(3072)|gate(3072)|k(1024)|v(1024)|r(384)
    FitqDenseMatrixView wq_du;    // [3072, 2304]
    FitqDenseMatrixView wk_dv;    // [1024, 2304]
    FitqDenseMatrixView wv_dv;    // [1024, 2304]
    FitqDenseMatrixView gate_r;   // [3456, 2304] = gate(3072)|r(384)
    FitqDenseMatrixView wo_ud;    // [2304, 3072]

    FitqMoeGroupView    w13;      // [128, 2304, 2304]
    FitqMoeGroupView    w2;       // [128, 2304, 1152]
};

struct FitqGlobalWeights {
    FitqDenseMatrixView unembed;           // [unembed.rows, 2304] plain8 (full V or EP=2 vocab slice)
    uint32_t            unembed_row_start = 0u;
    uint32_t            unembed_full_rows = 0u;
};

struct WeightLoadOptions {
    bool     require_exact_inkling2_dims = true;
    bool     verify_xxh64_checksums      = false; // Verifies non-zero per-tensor XXH64 during streaming
    bool     require_nonzero_blake3      = false; // Rejects all-zero model_fp_blake3
    bool     require_complete_graph      = true;  // Requires all mandatory target tensors to exist
    bool     skip_unused_mtp             = true;  // Skip uploading `mtp.*` DSpark tensors (~476-620 MiB VRAM saved)
    bool     unpack_ctrl_bf16            = true;  // Unpack 144 P12 loop controllers -> BF16 (~54 MiB VRAM)
    uint64_t staging_bytes               = 64ULL << 20; // Reusable pinned staging buffer cap (default 64 MiB)
    uint32_t ep_rank                     = 0u;    // Expert-Parallel rank (0 .. ep_world-1)
    uint32_t ep_world                    = 1u;    // 1 = full single-GPU; 2 = EP=2 MoE + Vocab-Parallel unembed
    bool     ep_peer_only                = false; // True on GPU 1: load ONLY local experts + unembed slice
};

// Bit-exact lossless CPU decoder for `QuantKind::P12_Lossless` (Plane A/B + aux escape table)
// back to row-major `[rows, cols]` BF16 uint16 bits (0-bit diff across all 65,536 BF16 patterns).
Status unpack_p12_to_bf16(const uint8_t* codes,
                          uint64_t codes_bytes,
                          const uint32_t* aux,
                          uint64_t aux_bytes,
                          uint32_t rows,
                          uint32_t cols,
                          uint16_t* out_bf16) noexcept;

// Streaming discrete-VRAM `.dynamo` v1 weight owner.
class DynamoWeightsVram {
public:
    DynamoWeightsVram() = default;
    ~DynamoWeightsVram();

    DynamoWeightsVram(const DynamoWeightsVram&) = delete;
    DynamoWeightsVram& operator=(const DynamoWeightsVram&) = delete;
    DynamoWeightsVram(DynamoWeightsVram&&) noexcept = default;
    DynamoWeightsVram& operator=(DynamoWeightsVram&&) noexcept = default;

    // Load `.dynamo` v1 bundle. `device` may be nullptr for CPU-only header/table inspection.
    static Status load(const std::string& path,
                       HipDevice* device,
                       const WeightLoadOptions& opts,
                       std::unique_ptr<DynamoWeightsVram>* out);

    const DynamoHeader&              header() const noexcept { return header_; }
    const ModelConfig&               config() const noexcept { return config_; }
    const GlobalWeights&             globals() const noexcept { return globals_; }
    const std::vector<LayerWeights>& layers() const noexcept { return layers_; }
    const DSparkWeights&             dspark() const noexcept { return dspark_; }
    std::string_view                 json_metadata() const noexcept { return json_meta_; }

    bool     is_fitq() const noexcept { return is_fitq_; }
    uint32_t ep_rank() const noexcept { return ep_rank_; }
    uint32_t ep_world() const noexcept { return ep_world_; }
    const FitqGlobalWeights&             fitq_globals() const noexcept { return fitq_globals_; }
    const std::vector<FitqLayerWeights>& fitq_layers() const noexcept { return fitq_layers_; }

    // Builds (and caches) a standard `QuantKind::FP8_PerRow` view of FITQ `plain8` `unembed`
    // in ~1.2 ms on GPU so QAT `DFlash2Drafter` binds unmodified with FITQ target models.
    Status build_fitq_dflash_fp8_head(HipDevice& device,
                                      HipStream& stream,
                                      QuantWeightView* out,
                                      const DynamoWeightsVram* ep_peer_weights = nullptr,
                                      HipDevice* ep_peer_device = nullptr) const;

    bool     has_ctrl_bf16() const noexcept { return has_ctrl_bf16_; }
    uint64_t vram_bytes_allocated() const noexcept { return vram_bytes_allocated_; }
    uint64_t skipped_mtp_bytes() const noexcept { return skipped_mtp_bytes_; }
    size_t   slab_count() const noexcept { return slab_buffers_.size(); }
    size_t   tensor_count() const noexcept { return tensors_.size(); }

    const TensorEntry* find_tensor(std::string_view name) const noexcept;

private:
    static Status load_fitq(const std::string& path,
                            HipDevice* device,
                            const WeightLoadOptions& opts,
                            std::unique_ptr<DynamoWeightsVram>* out);

    Status stream_upload_tensors(int fd, HipDevice& device, const WeightLoadOptions& opts,
                                 PinnedBuffer* staging_out);
    Status resolve_all_tensors(HipDevice* device, const WeightLoadOptions& opts);
    Status unpack_loop_controllers_bf16(int fd, HipDevice& device, PinnedBuffer& staging);
    bool   resolve_quant_weight(const std::string& stem, QuantWeightView* out) const;

    DynamoHeader header_ = {};
    ModelConfig  config_ = {};
    std::string  json_meta_;

    std::vector<DeviceBuffer> slab_buffers_;
    DeviceBuffer              loop_msg_packed_buf_;
    DeviceBuffer              ctrl_bf16_buf_;
    mutable DeviceBuffer      dflash_fp8_head_buf_;
    mutable DeviceBuffer      dflash_fp8_scale_buf_;

    bool     is_fitq_              = false;
    uint32_t ep_rank_              = 0u;
    uint32_t ep_world_             = 1u;
    bool     has_ctrl_bf16_        = false;
    uint64_t vram_bytes_allocated_ = 0;
    uint64_t skipped_mtp_bytes_    = 0;

    std::vector<TensorEntry>                tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;

    GlobalWeights                 globals_ = {};
    std::vector<LayerWeights>     layers_;
    DSparkWeights                 dspark_  = {};
    FitqGlobalWeights             fitq_globals_ = {};
    std::vector<FitqLayerWeights> fitq_layers_;
};

} // namespace magneto
