#pragma once

// models/inkling2/src/dflash_drafter.hpp — Discrete-VRAM ROCm/HIP QAT DFlash2 Block-Diffusion Drafter
//
// Pure C++20 host header (ZERO <hip/hip_runtime.h> inclusion, ZERO host_ptr on GPU tensors).
// Streams `config.json` + `model.safetensors` + optional `df2-vocab-32k.u32` via POSIX `pread`
// through a bounded 16 MiB `PinnedBuffer` into discrete VRAM (never mmap-resident), runs the
// 5-layer NVFP4/BF16 grouped dynamic conv + non-causal SWA-2048 block attention pass over
// `dflash_kv_rings`, projects the 32K shortlist (or full 200K) LM head, and performs exact
// pairwise `CandidateSelector` (`after_correction` softcap-30) linear chain or tree drafting
// with a zero-rollback `commit_open` KV cursor.

#include "magneto/fitq.hpp"
#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace magneto {
using namespace magneto::inkling2;

struct DFlashConfig {
    uint32_t hidden_size       = kHiddenSize;           // 2304
    uint32_t num_layers        = kDFlashNumLayers;      // 5
    uint32_t num_q_heads       = kDFlashNumQHeads;      // 32
    uint32_t num_kv_heads      = kDFlashNumKVHeads;     // 8
    uint32_t head_dim          = kDFlashHeadDim;        // 128
    uint32_t intermediate_size = kDFlashIntermediate;   // 6912
    uint32_t vocab_size_padded = kVocabSizePadded;      // 201024
    uint32_t vocab_size_real   = kVocabSizeReal;        // 200058
    uint32_t block_size        = kDFlashBlockSize;      // 8 (1 anchor + 7 draft masks)
    uint32_t conv_group_size   = kDFlashConvGroupSize;  // 16
    uint32_t conv_kernel_size  = kDFlashConvKernelSize; // 2
    uint32_t sliding_window    = kDFlashSlidingWindow;  // 2048
    uint32_t mask_token_id     = static_cast<uint32_t>(kDFlashMaskTokenId); // 200056
    uint32_t selector_rank     = kDFlashSelectorRank;   // 256
    uint32_t selector_top_k    = kDFlashSelectorTopK;   // 16
    float    rms_norm_eps      = kRmsNormEps;           // 1e-6f
    float    rope_theta        = kDFlashRopeTheta;      // 10000.0f
    float    softcap           = kFinalLogitSoftcap;    // 30.0f
    bool     after_correction  = true;
    std::array<uint32_t, 4> target_layer_ids = kDFlashTapVisits; // {5, 23, 41, 48}
};

struct DFlashTreeConfig {
    uint32_t max_tree_rows    = 8u;
    bool     tree_enabled     = true;
    float    tau_branch_top1  = 0.75f;
    float    tau_alt          = 0.18f;
    float    tau_alt3         = 0.22f;
    float    tau_branch_path  = 0.14f;
    float    tau_branch_path3 = 0.14f;
    float    tau_ext_step     = 0.45f;
    float    tau_ext_path     = 0.08f;
    uint32_t max_branch_s     = 3u;
    uint32_t max_branch_depth = 2u;
};

// Trivially-copyable POD matching GPU `k_dflash::DFlashTreeOutputDev` for explicit D2H download.
struct DFlashTreeOutput {
    int32_t  token_ids[16]{};
    int32_t  parent[16]{};
    uint32_t depth[16]{};
    uint32_t ancestor_mask[16]{};
    float    node_probs[16]{};
    uint32_t R       = 1u;
    uint32_t is_tree = 0u;
    uint32_t child_count[16]{};
    int32_t  children[16 * 16]{};
};
static_assert(sizeof(DFlashTreeOutput) == 1416u, "DFlashTreeOutput ABI mismatch");
static_assert(std::is_trivially_copyable_v<DFlashTreeOutput>, "DFlashTreeOutput must be trivially copyable");

struct DFlashTreePlan {
    int32_t  token_ids[16]{};
    int8_t   parent[16]{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    uint32_t depth[16]{};
    uint32_t pos_lane[16]{};
    uint32_t ancestor_mask[16]{};
    float    node_probs[16]{};
    uint32_t child_count[16]{};
    int32_t  children[16 * 16]{};
    uint32_t R       = 1u;
    uint32_t trunk_k = 0u;
    bool     is_tree = false;
};

// Zero-rollback `commit_open` cursor tracked per active sequence slot.
// Because `kKvRingCap (2112) >= sliding_window (2048) + kMaxBlockRows (64)`, speculative block
// KV writes at `[anchor_pos .. anchor_pos + T - 1]` never touch committed context `< anchor_pos`.
// Rejected tails need zero rollback: `commit_open` simply advances `committed_len` by the
// accepted+bonus count while the next ingest/draft cleanly overwrites `>= committed_len`.
struct DFlashSlotCursor {
    uint32_t committed_len = 0u;
    uint32_t valid_pos_lo  = 0u;
    uint32_t open_pos0     = 0u;
    uint32_t open_rows     = 0u;
    bool     has_open      = false;
};

struct DFlashIngestBatchSlot {
    DeviceView dflash_kv_rings; // [5, 2, 2112, 8, 128] BF16 per-slot VRAM rings
    uint32_t   slot_idx   = 0u;
    uint32_t   pos0       = 0u;
    uint32_t   row_offset = 0u; // Start row in packed tap_bufs[4] (`[total_rows, 2304]`)
    uint32_t   num_commit = 0u; // 1..8 committed rows for this slot
};

struct DFlashIngestBatchDispatch {
    static constexpr uint32_t kMaxBatchSlots = 16u;
    DeviceView            tap_bufs[4]; // [total_rows, 2304] BF16 packed across B slots
    DFlashIngestBatchSlot slots[kMaxBatchSlots]{};
    uint32_t              batch_size = 0u;
    uint32_t              total_rows = 0u;
};

struct DFlashDraftBatchSlot {
    DeviceView dflash_kv_rings; // [5, 2, 2112, 8, 128] BF16 per-slot VRAM rings
    uint32_t   slot_idx    = 0u;
    uint32_t   anchor_pos  = 0u;
    int32_t    anchor_tok  = 0;
    float      temperature = 0.0f;
    uint64_t   rng_seed    = 0u;
    bool       ignore_eos  = false;
};

struct DFlashDraftBatchDispatch {
    static constexpr uint32_t kMaxBatchSlots = 16u;
    DeviceView           anchor_embeds;    // [B, 2304] BF16 (stacked anchor embeddings for all B slots)
    DeviceView           mask_embed;       // [2304] BF16
    QuantWeightView      draft_unembed;    // Target unembed or shortlist lm_head
    DeviceView           shortlist_ids;    // Optional [32768] U32
    DeviceView           out_draft_ids;    // [B, max_k] I32 proposed draft token IDs
    DeviceView           out_draft_probs;  // [B, max_k] F32 top-1 / sampled probs
    DeviceView           out_draft_k;      // [B] U32 actual draft count per slot
    DeviceView           out_cand_ids;     // Optional [B, max_k, top_k] I32 for Mode B verify
    DeviceView           out_cand_probs;   // Optional [B, max_k, top_k] F32 for Mode B verify
    DFlashDraftBatchSlot slots[kMaxBatchSlots]{};
    uint32_t             batch_size = 0u;  // 1..16
    uint32_t             max_k      = 5u;  // Uniform draft length K across batch (e.g. 5 for B<=4, 3 for B=5..16)
};

class DFlash2Drafter {
public:
    static constexpr uint32_t kMaxLayers        = 8u;
    static constexpr uint32_t kMaxBlockRows     = 128u;
    static constexpr uint32_t kKvRingCap        = 2112u; // matches cache::kDFlashKvRingCap (2048 + 64)
    static constexpr uint32_t kTop16Chunks      = 64u;
    static constexpr uint32_t kMaxSplits        = 16u;
    static constexpr uint32_t kMaxAttnSplitRows = 512u;  // supports B=16, T=4 @ 8 splits or B=16, T=8 @ 4 splits
    static constexpr uint32_t kIngestChunkRows  = 512u;

    DFlash2Drafter() = default;
    ~DFlash2Drafter() = default;

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Streams `config.json`, `model.safetensors`, and optional `df2-vocab-32k.u32` from `model_dir`
    // into discrete VRAM via POSIX `pread` + bounded 16 MiB `PinnedBuffer`, and pre-allocates
    // all scratch buffers (zero runtime allocations during serving).
    Status load_and_init(const std::string& model_dir,
                         HipDevice& device,
                         uint32_t max_seqs = 16u);

    void reset() noexcept;

    bool is_ready() const noexcept { return ready_; }
    const DFlashConfig& config() const noexcept { return cfg_; }
    bool loaded_nvfp4_qat() const noexcept { return loaded_nvfp4_qat_; }
    bool loaded_fitq() const noexcept { return loaded_fitq_; }
    uint32_t shortlist_vocab() const noexcept { return shortlist_vocab_; }
    DeviceView shortlist_ids_view() const noexcept { return shortlist_ids_.view(); }
    const std::vector<uint32_t>& shortlist_host() const noexcept { return shortlist_host_; }
    uint64_t weight_vram_bytes() const noexcept { return weight_vram_bytes_; }
    uint64_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }
    bool supports_head_kind(QuantKind qk) const noexcept;

    // Bind default target LM head (used when `DFlashDraftDispatch::draft_unembed` is empty).
    void bind_target_head(const QuantWeightView& head) noexcept { target_head_ = head; }
    const QuantWeightView& target_head() const noexcept { return target_head_; }

    // Bind default pre-embedded mask token `[H]` BF16 (used when `p.mask_embed` is empty).
    void set_mask_embed(const DeviceView& mask_embed) noexcept { mask_embed_ = mask_embed; }
    DeviceView mask_embed() const noexcept { return mask_embed_; }

    // Tune F_{s-1}-measurable stopping thresholds (`step_tau=0, cum_cut=0` forces full `max_k`).
    void set_stopping_thresholds(float step_tau, float cum_cut, uint32_t min_draft_k = 1u) noexcept {
        step_tau_    = step_tau;
        cum_cut_     = cum_cut;
        min_draft_k_ = min_draft_k;
    }

    // Enable/disable full HIP Graph capture & replay inside `draft_linear` (enabled by default).
    // Replays all ~85 drafter kernels in 1 `hipGraphLaunch` via fixed-address `DFlashStepParamsDev`,
    // falling back cleanly on dynamic/nested-capture/edge cases with 0-bit-diff vs eager!
    void     set_use_hip_graphs(bool enable) noexcept { use_hip_graphs_ = enable; }
    bool     use_hip_graphs() const noexcept { return use_hip_graphs_; }
    void     clear_hip_graphs() noexcept;
    uint64_t hip_graph_hits() const noexcept { return graph_hits_; }
    uint64_t hip_graph_misses() const noexcept { return graph_misses_; }
    size_t   hip_graph_cache_size() const noexcept { return graph_entries_.size(); }

    // Optional internal KV ring allocation (only needed when caller leaves `p.dflash_kv_rings` empty).
    Status ensure_slot_kv(uint32_t slot_idx);

    // Zero-rollback `commit_open` cursor operations.
    Status           open_verify(uint32_t slot_idx, uint32_t candidate_rows);
    void             commit_open(uint32_t slot_idx, uint32_t accepted_plus_bonus) noexcept;
    void             truncate(uint32_t slot_idx, uint32_t new_len) noexcept;
    void             reset_slot(uint32_t slot_idx, uint32_t valid_pos_lo = 0u) noexcept;
    DFlashSlotCursor cursor(uint32_t slot_idx) const noexcept;

    // Lookup raw BF16 token embeddings on GPU (`token_ids[num_tokens] -> out_embeds[num_tokens, H]`).
    void lookup_embed(HipStream& s,
                      const DeviceView& tok_ids,
                      uint32_t num_tokens,
                      const DeviceView& embed_table,
                      const DeviceView& out_embeds);

    // Ingest committed target tap vectors `{5, 23, 41, 48}` -> `fc` -> `hidden_norm` ->
    // 5-layer K/V projections + K-norm + RoPE -> `dflash_kv_rings`.
    Status ingest(HipStream& s, const DFlashIngestDispatch& p);
    Status ingest_batch(HipStream& s, const DFlashIngestBatchDispatch& p);

    // Run 5-layer block-diffusion draft + 32K shortlist (or full) LM head + Top-16 +
    // exact `CandidateSelector` (`after_correction` softcap-30, greedy & Philox T>0).
    Status draft_linear(HipStream& s, const DFlashDraftDispatch& p);
    Status draft_batch(HipStream& s, const DFlashDraftBatchDispatch& p);

    // Run 5-layer block-diffusion draft + LM head + Top-16 + adaptive multi-branch `TreeBuild`.
    // Writes `DFlashTreeOutput` into `out_tree_dev` (if valid) or internal `scratch_tree_out_`.
    Status draft_tree(HipStream& s,
                      const DFlashDraftDispatch& p,
                      const DFlashTreeConfig& tree_cfg,
                      DeviceView out_tree_dev = {});

    // Explicit D2H readback of `DFlashTreeOutput` -> host `DFlashTreePlan` (zero `host_ptr` assumption).
    Status download_tree_plan(HipStream& s,
                              uint32_t pos0,
                              uint32_t trunk_k,
                              DFlashTreePlan* out_plan,
                              DeviceView tree_dev = {}) const;

    // Hazard-free compaction of all 4 DFlash2 tap buffers along winning tree lanes.
    void compact_taps(HipStream& s,
                      const DeviceView tap_bufs[4],
                      const uint32_t win_lanes[16],
                      uint32_t win_len);

    // Read-only views into pre-allocated scratch buffers (for verification / Mode B consumers).
    DeviceView cand_ids_view() const noexcept { return scratch_cand_ids_.view(); }
    DeviceView cand_base_view() const noexcept { return scratch_cand_base_.view(); }
    DeviceView cand_probs_view() const noexcept { return scratch_cand_probs_.view(); }
    DeviceView base_logits_view() const noexcept { return scratch_base_logits_.view(); }
    DeviceView sel_proj_view() const noexcept { return scratch_sel_proj_.view(); }
    DeviceView tree_out_view() const noexcept { return scratch_tree_out_.view(); }
    DeviceView tree_cand_ids_view() const noexcept { return scratch_tree_cand_ids_.view(); }
    DeviceView tree_cand_probs_view() const noexcept { return scratch_tree_cand_probs_.view(); }
    uint32_t   last_head_vocab() const noexcept { return last_head_vocab_; }

private:
    struct FitqLinearPart {
        DeviceBuffer    payload;
        DeviceBuffer    s_row;
        DeviceBuffer    sign_in;
        DeviceBuffer    out_signs;
        std::string     sign_in_name;
        uint32_t        rows    = 0u;
        uint32_t        cols    = 0u;
        uint32_t        rot_in  = 1u;
        uint32_t        rot_out = 1u;
        float           unit    = 1.0f;
        FitqStorageKind kind    = FitqStorageKind::Packed;
        FitqCodeType    code    = FitqCodeType::T6;
    };

    struct LinearWeight {
        DeviceBuffer                w;          // NVFP4 packed U8 [N, K/2] OR native BF16 [N, K]
        DeviceBuffer                sc;         // NVFP4 FP8_E4M3 [N, K/16] (empty when BF16)
        float                       sc2[3]      = {1.0f, 1.0f, 1.0f};
        bool                        is_nvfp4    = false;
        bool                        is_fitq     = false;
        std::vector<FitqLinearPart> fitq_parts; // 1..3 parts when loaded from native `.fitq` drafter
    };

    struct ConvWeights {
        LinearWeight kp;         // [2 * K_conv * G, H] BF16 (or NVFP4 if quantized)
        DeviceBuffer base_bf16;  // [2, K_conv, H] BF16
    };

    struct LayerWeights {
        DeviceBuffer ln1;        // [H] BF16
        DeviceBuffer ln2;        // [H] BF16
        DeviceBuffer q_norm;     // [head_dim] BF16
        DeviceBuffer k_norm;     // [head_dim] BF16
        LinearWeight qkv;        // [q_dim + 2 * kv_dim, H], sc2 = {q, k, v}
        LinearWeight o;          // [H, q_dim]
        LinearWeight gu;         // [2 * I, H], sc2 = {gate, up}
        LinearWeight down;       // [H, I]
        ConvWeights  aconv;
        ConvWeights  mconv;
    };

    struct SlotKV {
        bool                    allocated = false;
        DeviceBuffer            kv_slab;  // [num_layers, 2, kKvRingCap, kv_dim] BF16
        std::vector<DeviceView> k;
        std::vector<DeviceView> v;
    };

    struct ResolvedKV {
        DeviceView k[kMaxLayers];
        DeviceView v[kMaxLayers];
        uint32_t   ring_cap = kKvRingCap;
    };

    struct DraftGraphSig {
        const void* anchor_embed_ptr   = nullptr;
        const void* mask_embed_ptr     = nullptr;
        const void* kv_k0_ptr          = nullptr;
        const void* kv_v0_ptr          = nullptr;
        const void* head_data_ptr      = nullptr;
        const void* head_scales_ptr    = nullptr;
        const void* head_amax_ptr      = nullptr;
        const void* shortlist_ids_ptr  = nullptr;
        const void* anchor_ids_ptr     = nullptr;
        void*       out_draft_ids_ptr  = nullptr;
        void*       out_draft_probs_ptr= nullptr;
        void*       out_draft_k_ptr    = nullptr;
        void*       cand_ids_dst_ptr   = nullptr;
        void*       cand_probs_dst_ptr = nullptr;
        void*       out_tree_ptr       = nullptr;
        uint32_t    kv_ring_cap        = 0u;
        uint32_t    head_qk            = 0u;
        uint32_t    head_rows          = 0u;
        uint32_t    head_amax_count    = 0u;
        uint32_t    head_denom_bits    = 0u;
        uint32_t    sl_vocab           = 0u;
        uint32_t    out_vocab          = 0u;
        uint32_t    K_draft            = 0u;
        uint32_t    attn_splits        = 0u;
        uint32_t    tree_max_rows      = 0u;
        uint32_t    tree_branch_cfg    = 0u;
        uint64_t    tree_thresh_hash   = 0u;
        uint8_t     use_shortlist      = 0u;
        uint8_t     gather_by_sl       = 0u;
        uint8_t     is_tree            = 0u;

        bool operator==(const DraftGraphSig&) const noexcept = default;
    };

    struct DraftGraphEntry {
        DraftGraphSig                 sig{};
        std::unique_ptr<HipGraphExec> exec;
    };

    static constexpr size_t kMaxCachedDraftGraphs = 32u;

    Status resolve_kv_views(uint32_t slot_idx, const DeviceView& external_rings, ResolvedKV* out);

    void launch_linear(HipStream& s,
                       const DeviceView& x,
                       const LinearWeight& lw,
                       const DeviceView& out,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       uint32_t row_offset_w,
                       uint32_t seg0_n,
                       uint32_t seg1_n,
                       float sc2_0,
                       float sc2_1,
                       float sc2_2,
                       bool out_f32);

    Status run_block_and_head(HipStream& s,
                              const DFlashDraftDispatch& p,
                              const ResolvedKV& kv,
                              uint32_t K_draft,
                              DeviceView cand_ids_dst,
                              uint32_t* out_head_vocab,
                              const void* d_step_params = nullptr,
                              uint32_t forced_attn_splits = 0u);

    HipDevice*   device_           = nullptr;
    DFlashConfig cfg_{};
    bool         ready_            = false;
    bool         loaded_nvfp4_qat_ = false;
    bool         loaded_fitq_      = false;
    uint32_t     max_seqs_         = 16u;
    uint64_t     weight_vram_bytes_  = 0u;
    uint64_t     scratch_vram_bytes_ = 0u;
    uint32_t     last_head_vocab_    = 0u;
    uint32_t     anchor_ring_idx_    = 0u;

    float        step_tau_         = 0.65f;
    float        cum_cut_          = 0.32f;
    uint32_t     min_draft_k_      = 1u;

    // Model weights in discrete VRAM
    LinearWeight fc_;              // [H, 4 * H]
    DeviceBuffer hidden_norm_w_;   // [H] BF16
    DeviceBuffer final_norm_w_;    // [H] BF16
    LinearWeight sel_proj_;        // [selector_rank, H]
    DeviceBuffer sel_pred_cb_;     // [vocab_size_padded, selector_rank] BF16
    DeviceBuffer sel_succ_cb_;     // [vocab_size_padded, selector_rank] BF16
    std::vector<LayerWeights> layers_;

    // Optional 32K shortlist LUT (`df2-vocab-32k.u32`)
    uint32_t              shortlist_vocab_ = 0u;
    std::vector<uint32_t> shortlist_host_;
    DeviceBuffer          shortlist_ids_; // [shortlist_vocab_] U32

    QuantWeightView target_head_{};
    DeviceView      mask_embed_{};

    // Per-sequence cursors & optional internal KV slabs
    std::vector<DFlashSlotCursor> cursors_;
    std::vector<SlotKV>           kv_slots_;

    // Pre-allocated discrete-VRAM scratch buffers (zero runtime allocations in serving)
    DeviceBuffer scratch_taps_cat_;        // [kIngestChunkRows, 4 * H] BF16
    DeviceBuffer scratch_h_ctx_;           // [kIngestChunkRows, H] BF16
    DeviceBuffer scratch_kv_ingest_;       // [kIngestChunkRows, 2 * kv_dim] BF16
    DeviceBuffer scratch_x_[2];            // [kMaxBlockRows, H] BF16
    DeviceBuffer scratch_n_;               // [kMaxBlockRows, H] BF16
    DeviceBuffer scratch_dyn_;             // [kMaxBlockRows, 2 * K_conv * G] BF16
    DeviceBuffer scratch_c_;               // [kMaxBlockRows, H] BF16
    DeviceBuffer scratch_qkv_;             // [kMaxBlockRows, q_dim + 2 * kv_dim] BF16
    DeviceBuffer scratch_q_rot_;           // [kMaxBlockRows, q_dim] BF16
    DeviceBuffer scratch_attn_ml_;         // [kMaxSplits * num_q_heads * 16] float2
    DeviceBuffer scratch_attn_acc_;        // [kMaxSplits * num_q_heads * 16 * head_dim] F32
    DeviceBuffer scratch_attn_out_;        // [kMaxBlockRows, q_dim] BF16
    DeviceBuffer scratch_o_out_;           // [kMaxBlockRows, H] BF16
    DeviceBuffer scratch_mlp_mid_;         // [kMaxBlockRows, I] BF16
    DeviceBuffer scratch_h_final_;         // [kMaxBlockRows, H] BF16
    DeviceBuffer scratch_sel_proj_;        // [kMaxBlockRows, selector_rank] F32
    DeviceBuffer scratch_base_logits_;     // [max(64 * sl, 16 * vocab_real)] F32
    DeviceBuffer scratch_s1_ids_;          // [kMaxBlockRows, kTop16Chunks * 16] I32
    DeviceBuffer scratch_s1_vals_;         // [kMaxBlockRows, kTop16Chunks * 16] F32
    DeviceBuffer scratch_cand_ids_;        // [kMaxBlockRows, 16] I32
    DeviceBuffer scratch_cand_base_;       // [kMaxBlockRows, 16] F32
    DeviceBuffer scratch_cand_probs_;      // [kMaxBlockRows, 16] F32
    DeviceBuffer scratch_tree_out_;        // [1] DFlashTreeOutput
    DeviceBuffer scratch_tree_cand_ids_;   // [16, 16] I32
    DeviceBuffer scratch_tree_cand_probs_; // [16, 16] F32
    DeviceBuffer scratch_anchor_ids_;      // [16] I32
    DeviceBuffer d_step_params_;           // [1] DFlashStepParamsDev (64 B, HipGraph invariant)
    // Native FITQ drafter scratch buffers (allocated only when `loaded_fitq_ == true`)
    DeviceBuffer scratch_fitq_a8_;         // [max(kIngestChunkRows*4*H, kMaxBlockRows*max(I,q_dim))] I8
    DeviceBuffer scratch_fitq_amax_;       // [max(kIngestChunkRows, kMaxBlockRows)] F32
    DeviceBuffer scratch_fitq_suma_;       // [max(kIngestChunkRows, kMaxBlockRows)] I32
    DeviceBuffer scratch_fitq_up_;         // [kMaxBlockRows, I] BF16 (up_proj output for SwiGLU)
    PinnedBuffer pinned_io_;               // 4 KiB page-locked ring (64 x 64 B async H2D params)

    // Built-in HipGraph capture/replay cache for `draft_linear` (default enabled)
    bool                         use_hip_graphs_ = true;
    uint64_t                     graph_hits_     = 0u;
    uint64_t                     graph_misses_   = 0u;
    std::vector<DraftGraphEntry> graph_entries_;
};

} // namespace magneto
