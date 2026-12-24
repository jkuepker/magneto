#pragma once

// models/muse_glimmer/src/mg_device_weights.hpp — VRAM-resident weights for Muse-Glimmer-1.5 target
// and optional DFlash-2 assistant (`Muse-Glimmer-1.5-30B-NVFP4-assistant`), streamed via
// `SafetensorsIndex::stream_tensor_*` (zero mmap, bounded 64 MiB pinned staging).
// Pure C++20 host header (zero HIP headers).

#include "magneto/hip_ctx.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "muse_glimmer/config.hpp"
#include "muse_glimmer/mg_forward.hpp"
#include "muse_glimmer/weights_muse_glimmer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace magneto::muse_glimmer {

struct MgDeviceNvfp4Linear {
    DeviceBuffer weight;      // U8 [rows, cols/2]
    DeviceBuffer block_scale; // F8_E4M3 [rows, cols/16]
    float        scale_2 = 0.0f;
    uint32_t     rows    = 0;
    uint32_t     cols    = 0;
};

struct MgDeviceLayerWeights {
    DeviceBuffer input_ln;      // BF16 [H]
    DeviceBuffer post_attn_ln;  // BF16 [H]
    DeviceBuffer pre_ffn_ln;    // BF16 [H]
    DeviceBuffer post_ffn_ln;   // BF16 [H]

    MgDeviceNvfp4Linear q_proj;
    MgDeviceNvfp4Linear gate_proj_attn;
    MgDeviceNvfp4Linear k_proj;
    MgDeviceNvfp4Linear v_proj;
    MgDeviceNvfp4Linear o_proj;
    MgDeviceNvfp4Linear mlp_gate_proj;
    MgDeviceNvfp4Linear mlp_up_proj;
    MgDeviceNvfp4Linear mlp_down_proj;
};

struct MgDeviceTargetWeights {
    MuseGlimmerConfig                 cfg;
    uint32_t                          tp           = 1;
    uint32_t                          rank         = 0;
    uint32_t                          vocab_begin  = 0;
    uint32_t                          vocab_local  = 0;
    uint64_t                          total_bytes  = 0;

    MgDeviceNvfp4Linear               embed_tokens; // [vocab_local, H]
    MgDeviceNvfp4Linear               lm_head;      // [vocab_local, H]
    DeviceBuffer                      final_norm;   // BF16 [H]
    std::vector<MgDeviceLayerWeights> layers;       // [num_layers]
};

// Streams one rank's slice of a validated `MuseGlimmerCheckpoint` into `device` VRAM.
Status upload_muse_glimmer_weights(const MuseGlimmerCheckpoint& ckpt, uint32_t rank,
                                   HipDevice& device, MgDeviceTargetWeights* out);

// ============================================================================
// DFlash-2 Assistant Checkpoint (`Muse-Glimmer-1.5-30B-NVFP4-assistant`)
// ============================================================================
struct MgDFlashConfig {
    uint32_t              num_layers        = kDflashNumLayers;
    uint32_t              hidden_size       = kHiddenSize;
    uint32_t              intermediate_size = kIntermediateSize;
    uint32_t              num_q_heads       = kDflashNumHeads;
    uint32_t              num_kv_heads      = kDflashNumKvHeads;
    uint32_t              head_dim          = kDflashHeadDim;
    uint32_t              vocab_size        = kVocabSize;
    uint32_t              block_size        = kDflashBlockSize;
    uint32_t              sliding_window    = kSlidingWindow;
    uint32_t              conv_kernel_size  = kDflashConvKernelSize;
    uint32_t              conv_group_size   = kDflashConvGroupSize;
    uint32_t              selector_rank     = kDflashSelectorRank;
    uint32_t              selector_top_k    = kDflashSelectorTopK;
    int32_t               mask_token_id     = kDflashMaskTokenId;
    float                 rms_norm_eps      = kRmsNormEps;
    float                 rope_theta        = kRopeTheta;
    bool                  is_causal         = false;
    std::vector<uint32_t> target_layer_ids  = {1u, 13u, 25u, 37u, 49u};

    static Status load_file(const std::string& dir, MgDFlashConfig* out);
};

struct MgDFlashLayerDeviceWeights {
    DeviceBuffer        input_ln;      // BF16 [H]
    DeviceBuffer        post_attn_ln;  // BF16 [H]
    DeviceBuffer        q_norm;        // BF16 [Dh]
    DeviceBuffer        k_norm;        // BF16 [Dh]
    DeviceBuffer        attn_conv_base; // BF16 [2, Kc, H]
    DeviceBuffer        attn_conv_kp;   // BF16 [2*Kc*G, H]
    DeviceBuffer        mlp_conv_base;  // BF16 [2, Kc, H]
    DeviceBuffer        mlp_conv_kp;    // BF16 [2*Kc*G, H]
    MgDeviceNvfp4Linear q_proj;
    MgDeviceNvfp4Linear k_proj;
    MgDeviceNvfp4Linear v_proj;
    MgDeviceNvfp4Linear o_proj;
    MgDeviceNvfp4Linear mlp_gate_proj;
    MgDeviceNvfp4Linear mlp_up_proj;
    MgDeviceNvfp4Linear mlp_down_proj;
};

struct MgDFlashDeviceWeights {
    MgDFlashConfig                          cfg;
    uint64_t                                total_bytes = 0;
    MgDeviceNvfp4Linear                     fc;                 // [H, num_taps * H]
    DeviceBuffer                            hidden_norm;        // BF16 [H]
    DeviceBuffer                            final_norm;         // BF16 [H]
    DeviceBuffer                            sel_hidden_proj;    // BF16 [rank, H]
    DeviceBuffer                            sel_pred_codebook;  // BF16 [>= V, rank]
    DeviceBuffer                            sel_succ_codebook;  // BF16 [>= V, rank]
    std::vector<MgDFlashLayerDeviceWeights> layers;             // [num_layers]
};

// Loads DFlash-2 assistant directory into `device` VRAM (TP=1).
Status load_muse_glimmer_dflash_weights(const std::string& dir, HipDevice& device,
                                        MgDFlashDeviceWeights* out);

} // namespace magneto::muse_glimmer
