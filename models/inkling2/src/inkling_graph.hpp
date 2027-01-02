#pragma once

// models/inkling2/src/inkling_graph.hpp — Exact 48-Visit `inkling2_loop` Discrete-VRAM Forward Graph
//
// Zero UMA / Zero `host_ptr` on GPU tensors:
//   - All activation & scratch buffers live in a single pre-allocated 256 B-aligned `DeviceArena`
//     (~650 MiB default at T_max=1024; zero runtime hipMalloc/hipFree during serving).
//   - All small per-step H2D/D2H transfers (`StepParams`, `TokenFeedbackSlot`, token IDs,
//     grammar mask, logit bias, draft IDs/probs, prompt_logprobs top-K) flow through bounded
//     pre-allocated `PinnedBuffer`s accounted against `HipDevice::pinned_pool()`.
//   - Supports chunked prefill, 1-row decode (with fixed-address `StepParams` + `HipGraphCache`),
//     `R = 2..16` speculative verify (`rows_exact`, Option-A UnionTable + `d_u_count` ABI),
//     continuous batched decode, and teacher-forced `eval_prompt_logprobs` (mandatory softcap-30).

#include "dflash_drafter.hpp"
#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"
#include "model_config.hpp"
#include "weights_vram.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace magneto {
using namespace magneto::inkling2;

// Layout-identical mirror of `BatchSlotDesc` (96 B) in `src/kernels/attn_dispatch.hpp`
// for fixed-address HIP Graph-invariant batched decode (`GraphMode::BatchedDecode`).
struct alignas(16) BatchSlotDescAbi {
    uint64_t swa_k_ptr          = 0ULL;
    uint64_t swa_v_ptr          = 0ULL;
    uint64_t conv_k_ptr         = 0ULL;
    uint64_t conv_v_ptr         = 0ULL;
    uint64_t hot_ptr            = 0ULL;
    uint64_t scales_k_ptr       = 0ULL;
    uint64_t scales_v_ptr       = 0ULL;
    uint64_t page_table_ptr     = 0ULL;
    uint64_t attn_conv_ring_ptr = 0ULL;
    uint64_t mlp_conv_ring_ptr  = 0ULL;
    uint32_t pos                = 0u;
    uint32_t ring_cap           = 1040u;
    uint32_t page_tokens        = 256u;
    uint32_t pad                = 0u;
};
static_assert(sizeof(BatchSlotDescAbi) == 96u, "BatchSlotDescAbi must match 96 B BatchSlotDesc ABI");

// Batched multi-slot dispatch descriptors (`B = 2..16`) for eliminating per-slot serial launches
// in `run_decode_batch` while preserving clean seams for `@kernels-attn-loop`'s `grid.z = B` kernels.
struct SConvBatchSlot {
    DeviceView conv_ring; // [19, D] BF16 per-slot short-conv ring
    uint32_t   pos = 0;   // Current token position for this slot
};

struct SConvStaticBatchDispatch {
    DeviceView            x_bf16;          // [B, D] BF16 input rows
    DeviceView            sconv_w;         // [4, D] BF16 static K=4 kernel
    DeviceView            out_bf16;        // [B, D] BF16 output (used when !update_residual)
    DeviceView            attn_out_bf16;   // [B, D] BF16 (used when update_residual)
    DeviceView            blocks_bf16;     // [4, B, D] BF16 row-major across B (used when update_residual && is_block_first)
    DeviceView            partial_bf16;    // [B, D] BF16 (used when update_residual)
    DeviceView            slots_dev;       // Optional fixed-address BatchSlotDescAbi[B] in VRAM (HIP Graph)
    const SConvBatchSlot* slots          = nullptr;
    uint32_t              batch_size     = 0;
    uint32_t              rows_per_slot  = 1u;   // 1 for plain batched decode; K+1 (2..8) for batched DFlash2 verify
    uint32_t              hidden_size    = kHiddenSize;
    uint32_t              num_blocks     = 0;
    bool                  is_block_first = false;
    bool                  update_residual = false;
    bool                  use_mlp_ring    = false; // When slots_dev.valid(): false=attn ring, true=mlp ring
    bool                  open_verify     = false;
};

// Single-sequence causal K=4 short-conv (+ optional residual update) for packed multi-request prefill.
struct SConvStaticSeqDispatch {
    DeviceView x_bf16;          // [T_seq, D] BF16 input slice
    DeviceView sconv_w;         // [4, D] BF16 static K=4 kernel
    DeviceView conv_ring;       // [19, D] BF16 per-slot ring
    DeviceView out_bf16;        // Optional [T_seq, D] BF16 output (when !update_residual)
    DeviceView attn_out_bf16;   // Optional [T_seq, D] BF16 attention conv output (when update_residual)
    DeviceView blocks_bf16;     // Optional blocks target (leave invalid if caller copied blocks in bulk)
    DeviceView partial_bf16;    // Optional [T_seq, D] BF16 residual accumulator (updated in-place)
    uint32_t   num_rows       = 0;
    uint32_t   hidden_size    = kHiddenSize;
    uint32_t   pos0           = 0;
    uint32_t   num_blocks     = 0;
    bool       is_block_first = false;
    bool       update_residual = false;
};

struct MlpMixRouteBatchedDispatch {
    DeviceView      blocks;          // [4, T, D] BF16
    DeviceView      partial;         // [T, D] BF16
    DeviceView      attn_conv;       // [T, D] BF16 (post-sconv attention output)
    DeviceView      mlp_query;       // [D] F32
    DeviceView      msg_mlp;         // [T, D] F32 (when looped_pass)
    QuantWeightView ctrl_down;       // (when looped_pass)
    QuantWeightView ctrl_gain;       // (when looped_pass)
    QuantWeightView ctrl_forget;     // (when looped_pass)
    DeviceView      mlp_norm_w;      // [D] BF16
    DeviceView      router_w;        // [128, D] BF16
    DeviceView      router_bias;     // [128] F32
    DeviceView      out_mlp_in;      // [T, D] BF16
    DeviceView      out_expert_ids;  // [T, 8] I32
    DeviceView      out_expert_wts;  // [T, 8] F32
    DeviceView      out_union_table; // Option-A UnionTable (16B header + 128*24B; empty when skipping union)
    DeviceView      out_u_count;     // [1] U32
    DeviceView      scratch_ws;      // Primary transient device workspace (dead outside call)
    DeviceView      scratch_ws2;     // Optional secondary transient workspace (for large packed prefill T)
    uint32_t        num_blocks     = 0;
    uint32_t        num_rows       = 1;
    uint32_t        hidden_size    = kHiddenSize;
    bool            is_block_first = false;
    bool            looped_pass    = false;
    bool            exact_rows     = false;
};

struct NextVisitMixBatchedDispatch {
    DeviceView      blocks;         // [4, T, D] BF16
    DeviceView      partial;        // [T, D] BF16
    DeviceView      next_attn_q;    // [Q, D] F32 (or output_query when is_final_visit)
    DeviceView      next_msgs_qkv;  // [3, T, D] F32 (when next_is_looped && !is_final_visit)
    QuantWeightView ctrl_down[3];   // (when next_is_looped && !is_final_visit)
    QuantWeightView ctrl_gain[3];   // (when next_is_looped && !is_final_visit)
    QuantWeightView ctrl_forget[3]; // (when next_is_looped && !is_final_visit)
    DeviceView      next_norm_w[3]; // [D] BF16
    DeviceView      out_x_q;        // [T, D] BF16 (or h_final when is_final_visit)
    DeviceView      out_x_k;        // [T, D] BF16
    DeviceView      out_x_v;        // [T, D] BF16
    DeviceView      out_tap;        // Optional [T, D] BF16
    DeviceView      scratch_ws;     // Primary transient device workspace (dead outside call)
    DeviceView      scratch_ws2;    // Optional secondary transient workspace (dead `scratch_moe_mid_` for T<=2048)
    uint32_t        next_blocks    = 0;
    uint32_t        num_rows       = 1;
    uint32_t        hidden_size    = kHiddenSize;
    bool            next_is_full   = false;
    bool            next_is_looped = false;
    bool            is_final_visit = false;
    bool            export_tap     = false;
    bool            exact_rows     = false;
};

// Extended kernel registry interface adding standalone `embed_norm`, `rmsnorm`, batched multi-slot
// visit launchers/seams, packed multi-request prefill seams, and optional MoE speculative
// tree-topology setters alongside the frozen `KernelRegistry` contract. Implemented in `src/kernels/registry.cpp`.
class MagnetoKernelRegistry : public KernelRegistry {
public:
    virtual void launch_embed_norm(HipStream& s,
                                   const DeviceView& token_ids,
                                   const DeviceView& embed_w,
                                   const DeviceView& embed_norm_w,
                                   const DeviceView& out_x0,
                                   uint32_t num_tokens,
                                   uint32_t hidden_size,
                                   uint32_t vocab_size,
                                   float eps,
                                   const DeviceView& step_params = DeviceView{}) = 0;

    virtual void launch_rmsnorm(HipStream& s,
                                const DeviceView& x_in,
                                const DeviceView& norm_w,
                                const DeviceView& out_x,
                                uint32_t num_rows,
                                uint32_t dim,
                                float eps) = 0;

    virtual bool supports_batched_visit_ops() const noexcept { return false; }
    virtual bool supports_batched_decode_graph() const noexcept { return false; }

    virtual void launch_attn_decode_batch(HipStream& s,
                                          const AttnDecodeFusedDispatch* items,
                                          uint32_t batch_size) {
        for (uint32_t b = 0; b < batch_size; ++b) {
            launch_attn_decode_fused(s, items[b]);
        }
    }

    // Graph-invariant batched decode attention reading fixed-address `BatchSlotDescAbi[batch_size]` from VRAM.
    virtual void launch_attn_decode_batch_dev(HipStream& s,
                                              const AttnDecodeFusedDispatch& shared_tmpl,
                                              const DeviceView& slots_dev,
                                              uint32_t batch_size,
                                              uint32_t max_pos_bucket,
                                              uint32_t rows_per_slot = 1u,
                                              bool open_verify = false) {
        (void)s;
        (void)shared_tmpl;
        (void)slots_dev;
        (void)batch_size;
        (void)max_pos_bucket;
        (void)rows_per_slot;
        (void)open_verify;
    }

    // Crisp seam for packed multi-request prefill attention (`N <= 16` heterogeneous prompts in one batch).
    // Default implementation loops over per-request `launch_attn_prefill`; ready for `attn-p4`'s fused
    // `AttnDispatcher::launch_attn_prefill_packed(...)` drop-in right after merge!
    virtual void launch_attn_prefill_packed(HipStream& s,
                                            const AttnPrefillDispatch* items,
                                            uint32_t num_seqs) {
        for (uint32_t i = 0; i < num_seqs; ++i) {
            launch_attn_prefill(s, items[i]);
        }
    }

    virtual void launch_sconv_static_batch(HipStream& s,
                                           const SConvStaticBatchDispatch& p) {
        (void)s;
        (void)p;
    }

    virtual void launch_sconv_static_seq(HipStream& s,
                                         const SConvStaticSeqDispatch& p) {
        (void)s;
        (void)p;
    }

    virtual void launch_mlp_mix_route_batched(HipStream& s,
                                              const MlpMixRouteBatchedDispatch& p) {
        (void)s;
        (void)p;
    }

    virtual void launch_next_visit_mix_batched(HipStream& s,
                                               const NextVisitMixBatchedDispatch& p) {
        (void)s;
        (void)p;
    }

    virtual void set_moe_tree_topology(const int8_t parent[16], uint32_t num_rows) {
        (void)parent;
        (void)num_rows;
    }

    virtual void clear_moe_tree_topology() noexcept {}

    // Phase 7: Startup GPU-built exact NVFP4 multi-row HeadScreen (`R = 1..16`, 0-bit-diff greedy argmax),
    // 1-launch batched greedy sampler, and single-wave verify-from-argmax-ids.
    virtual Status build_nvfp4_head_screen(HipStream& s, const QuantWeightView& unembed) {
        (void)s;
        (void)unembed;
        return Status::Ok();
    }

    virtual bool has_nvfp4_head_screen() const noexcept { return false; }

    virtual void launch_head_screen_nvfp4_multi(HipStream& s,
                                                const DeviceView& hidden,
                                                const QuantWeightView& unembed_exact,
                                                const DeviceView& out_argmax_ids,
                                                const DeviceView& out_max_logits,
                                                uint32_t num_rows,
                                                bool ignore_eos = false,
                                                int32_t eos_token_id = -1) {
        (void)s;
        (void)hidden;
        (void)unembed_exact;
        (void)out_argmax_ids;
        (void)out_max_logits;
        (void)num_rows;
        (void)ignore_eos;
        (void)eos_token_id;
    }

    virtual void launch_sample_batch_greedy(HipStream& s,
                                            const DeviceView& logits,
                                            const DeviceView& out_feedback_slots,
                                            uint32_t batch_size,
                                            uint32_t vocab_size,
                                            uint32_t ignore_eos_bits = 0u) {
        const uint64_t row_bytes = static_cast<uint64_t>(vocab_size) * sizeof(float);
        for (uint32_t b = 0u; b < batch_size; ++b) {
            SamplerDispatch sp{};
            sp.logits           = logits.slice(static_cast<uint64_t>(b) * row_bytes, row_bytes);
            sp.out_feedback_dev = out_feedback_slots.slice(
                static_cast<uint64_t>(b) * sizeof(TokenFeedbackSlot), sizeof(TokenFeedbackSlot));
            sp.num_rows         = 1u;
            sp.vocab_size       = kVocabSizeReal;
            sp.temperature      = 0.0f;
            sp.ignore_eos       = ((ignore_eos_bits >> b) & 1u) != 0u;
            launch_sample_or_verify(s, sp);
        }
    }

    virtual void launch_verify_from_argmax_ids(HipStream& s,
                                               const DeviceView& argmax_ids,
                                               const DeviceView& draft_ids,
                                               const DeviceView& step_params,
                                               const DeviceView& out_feedback_dev,
                                               uint32_t num_rows,
                                               bool ignore_eos = false,
                                               int32_t eos_token_id = -1) {
        (void)s;
        (void)argmax_ids;
        (void)draft_ids;
        (void)step_params;
        (void)out_feedback_dev;
        (void)num_rows;
        (void)ignore_eos;
        (void)eos_token_id;
    }

    // Compute-queue BF16 element copy (avoids compute<->SDMA switch on tiny T<=16 copies).
    virtual void launch_copy_bf16(HipStream& s,
                                  const DeviceView& src_bf16,
                                  const DeviceView& dst_bf16,
                                  uint64_t num_elems) {
        if (num_elems > 0u) {
            const uint64_t bytes = num_elems * sizeof(uint16_t);
            (void)s.copy_d2d_async(src_bf16.slice(0, bytes), dst_bf16.slice(0, bytes), bytes);
        }
    }
};

// Factory implemented in `src/kernels/registry.cpp` composing `MoeDispatcher` + `AttnDispatcher`.
Status create_kernel_registry(HipDevice& device, std::unique_ptr<KernelRegistry>* out);
Status create_kernel_registry(HipDevice& device,
                              uint32_t max_chunk_rows,
                              std::unique_ptr<KernelRegistry>* out);

// Wire `KernelRegistry::launch_kv_ring_unroll` / `launch_kv_ring_reroll` into `KVCacheManager`.
void wire_kv_ring_transfer_hooks(KVCacheManager& kv_mgr, KernelRegistry& kernels);

// Gate G1 (`inkling2-tiny`) exact architectural & numerical parity report.
struct TinyCheckReport {
    uint32_t num_tokens           = 0;
    uint32_t vocab_size           = 0;
    uint32_t num_visits           = 0;
    // G1(a): Free-running FP32 activations vs `ref_logits.safetensors::logits_f64`
    uint32_t f32_top1_matches     = 0;
    float    f32_max_abs          = 0.0f;
    float    f32_rel_l2           = 0.0f;
    uint32_t f32_nonfinite        = 0;
    // G1(b): Teacher-forced BF16 per-visit & final head vs `ref_dump_{f64,bf16_tf}.safetensors`
    uint32_t bf16_tf_visits_passed = 0;
    uint32_t bf16_top1_matches     = 0;
    float    bf16_max_abs          = 0.0f;
    float    bf16_rel_l2           = 0.0f;
    uint32_t bf16_nonfinite        = 0;
    // Bitwise schedule consistency (full 40-tok prefill == chunked [0..17)+[17..40) == sequential R=1 decode)
    float    chunked_max_diff     = 0.0f;
    float    decode_max_diff      = 0.0f;
    bool     passed               = false;
    double   eval_ms              = 0.0;
};

// Runs exact 16-visit `inkling2-tiny` Gate G1 verification against `<tiny_dir>/{config.json,
// model-00001-of-00001.safetensors,ref_logits.safetensors}` (FP32, BF16, chunked, & sequential R=1).
Status run_inkling2_tiny_check(const std::string& tiny_dir, TinyCheckReport* out);

// Diagnostics recorded by `InklingGraph` during forward passes (for unit verification & telemetry).
struct ForwardTraceStats {
    uint32_t visits_executed           = 0;
    uint32_t full_visits_executed      = 0;
    uint32_t local_visits_executed     = 0;
    uint32_t loop_restarts             = 0;
    uint32_t prelude_saves             = 0;
    uint32_t macro_fused_visits        = 0;
    uint32_t prefill_visits            = 0;
    uint32_t ctrl_bf16_uses            = 0;
    uint32_t head_screen_calls         = 0;
    uint32_t nvfp4_head_screen_calls   = 0;
    uint32_t batch_greedy_sampler_calls = 0;
    uint32_t head_screen_eos_fallbacks = 0;
    uint32_t full_lm_head_calls        = 0;
    uint32_t taps_exported             = 0;
    uint32_t hip_graph_replays         = 0;
    uint32_t hip_graph_captures        = 0;
    uint32_t batched_decode_calls      = 0;
    uint32_t batched_decode_rows       = 0;
    uint32_t packed_prefill_calls      = 0;
    uint32_t packed_prefill_seqs       = 0;
    uint32_t packed_prefill_tokens     = 0;
    uint32_t dflash_draft_calls        = 0;
    uint32_t dflash_ingest_calls       = 0;
    uint32_t dflash_batch_calls        = 0;
    uint32_t dflash_batch_slots        = 0;
    uint32_t tree_compact_calls        = 0;
    std::array<uint32_t, 4> tap_visit_ids = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
};

// Descriptor for deferring final-chunk DFlash2 tap ingest until AFTER emitting token 0
// (eliminates ~15-25 ms DFlash2 prompt-ingest latency from TTFT while keeping DFlash2 KV rings exact).
struct PendingDFlashIngest {
    SequenceKVState* slot           = nullptr;
    uint32_t         pos0           = 0;
    uint32_t         num_commit     = 0;
    uint32_t         tap_row_offset = 0;
};

// Per-request descriptor for packed multi-request prefill (`N = 1..16`, sum(chunk_len) <= max_chunk_rows).
struct PackedPrefillItem {
    SequenceKVState* slot               = nullptr;
    const int32_t*   all_tokens         = nullptr;
    uint32_t         total_len          = 0;
    uint32_t         pos                = 0;
    uint32_t         chunk_len          = 0;
    SamplingParams   sampling{};
    const uint32_t*  grammar_mask_host  = nullptr;
    size_t           grammar_mask_words = 0;
    uint32_t         generated_so_far   = 0;
    bool             is_final_chunk     = false;
    bool             export_taps        = false;
};

struct PackedPrefillOutcome {
    std::vector<int32_t>             first_tokens;    // size N (-1 when !is_final_chunk)
    std::vector<bool>                eos_hits;        // size N (false when !is_final_chunk)
    std::vector<PendingDFlashIngest> deferred_dflash; // populated when defer_dflash_ingest=true
    double                           step_ms = 0.0;
};

// Result of a speculative K+1 (or tree R) verify step.
struct SpecStepOutcome {
    std::vector<int32_t> emitted_tokens;
    uint32_t             draft_proposed    = 0;
    uint32_t             draft_accepted    = 0;
    uint32_t             ring_rows_written = 0; // Exact GPU ring rows written (R_exec / plan.R)
    bool                 used_suffix       = false;
    bool                 used_dflash       = false;
    bool                 used_tree         = false;
    bool                 eos_hit           = false;
    double               step_ms           = 0.0;
};

// Per-sequence descriptor for continuous batched multi-slot decode (`B = 1..16`).
struct DecodeBatchItem {
    SequenceKVState* slot               = nullptr;
    int32_t          input_token        = 0;
    uint32_t         pos                = 0;
    SamplingParams   sampling{};
    const uint32_t*  grammar_mask_host  = nullptr;
    size_t           grammar_mask_words = 0;
    uint32_t         generated_so_far   = 0;
    bool             capture_taps       = false;
};

struct DecodeBatchOutcome {
    std::vector<int32_t> next_tokens;
    std::vector<bool>    eos_hits;
    double               step_ms = 0.0;
};

// Per-slot descriptor for continuous batched multi-slot QAT DFlash2 (`B = 2..16`) speculative decode.
struct DFlashBatchItem {
    SequenceKVState* slot               = nullptr;
    int32_t          anchor_token       = 0;
    uint32_t         pos0               = 0;
    SamplingParams   sampling{};
    const uint32_t*  grammar_mask_host  = nullptr;
    size_t           grammar_mask_words = 0;
    uint32_t         generated_so_far   = 0;
};

struct DFlashBatchOutcome {
    std::vector<std::vector<int32_t>> emitted_tokens;
    std::vector<uint32_t>             draft_proposed;
    std::vector<uint32_t>             draft_accepted;
    std::vector<bool>                 eos_hits;
    uint32_t                          uniform_draft_k   = 0;
    uint32_t                          ring_rows_written = 0; // Exact GPU ring rows written per slot (R_s)
    double                            step_ms           = 0.0;
};

struct Ep2PeerContext;

// Exact 48-visit `inkling2_loop` discrete-VRAM graph executor.
class InklingGraph {
public:
    static constexpr uint32_t kMaxBatchDecode         = 16u;
    static constexpr uint32_t kDefaultBatchDFlashMaxB = 1u;         // Default max B for batched DFlash2 (MAGNETO_BATCH_DFLASH_MAX_B; 1 = plain HipGraph for B>=2, 4/8/16 opt-in)
    static constexpr uint32_t kDefaultMaxChunkRows    = 4224u;
    static constexpr uint32_t kFallbackMaxChunkRows   = 2304u;
    static constexpr uint64_t kMinKvHeadroomBytes     = 4ULL << 30; // Keep >= 4 GiB VRAM for KV slabs
    static constexpr uint32_t kMaxBatchedDFlashRows   = 64u;        // B=16 x R_s=4 (K=3) or B=8 x R_s=6 (K=5)

    InklingGraph(const EngineConfig& cfg,
                 const DynamoWeightsVram& weights,
                 HipDevice& device,
                 HipStream& stream,
                 KernelRegistry& kernels,
                 KVCacheManager& kv_mgr,
                 DeviceArena& arena);
    ~InklingGraph() = default;

    InklingGraph(const InklingGraph&) = delete;
    InklingGraph& operator=(const InklingGraph&) = delete;

    // Exact pre-allocation byte budget for `DeviceArena` (auto-scales cleanly for prefill_chunk <= 4224).
    static uint64_t required_arena_bytes(const ModelConfig& mcfg,
                                         const EngineConfig& cfg,
                                         uint32_t chunk_rows_override = 0u) noexcept;

    // Effective per-forward max chunk rows chosen from `cfg` / `MAGNETO_MAX_CHUNK_ROWS`.
    static uint32_t resolve_max_chunk_rows(const EngineConfig& cfg) noexcept;

    // VRAM-aware chunk sizing: prefers `4224` when `>= 4 GiB` remains for KV slabs, falling back to `2304`.
    static uint32_t resolve_max_chunk_rows_for_vram(const ModelConfig& mcfg,
                                                    const EngineConfig& cfg,
                                                    uint64_t free_vram_bytes,
                                                    uint64_t reserved_extra_bytes = 0ULL) noexcept;

    // Adaptive uniform draft length K for batched multi-slot DFlash2:
    //   B = 2..4 (`R <= 16` zero-waste SIMT union): B=2->K=5, B=3->K=4, B=4->K=3
    //   B = 5..16 (opt-in via MAGNETO_BATCH_DFLASH_MAX_B): B=5..8->K=5, B=9..12->K=4, B=13..16->K=3
    //   Honors optional `MAGNETO_BATCH_DFLASH_K` env override (`1..kDFlashMaxDraft`) for A/B sweeps.
    static uint32_t choose_batch_dflash_k(uint32_t batch_size, uint32_t max_k_cap) noexcept;

    // Optional env override `MAGNETO_BATCH_DFLASH_K` (`0` = adaptive default, `1..7` = fixed K override).
    static uint32_t resolve_batch_dflash_k_override() noexcept;

    // Max active batch size `B` routed to batched DFlash2 (`MAGNETO_BATCH_DFLASH_MAX_B`, default 1:
    // 0 or 1 routes all B >= 2 to plain HipGraph `run_decode_batch`; set 4/8/16 to opt into batched DFlash2).
    static uint32_t resolve_batch_dflash_max_b() noexcept;

    // Pre-allocates all activation views in `arena_` and small pinned staging rings in `device_`.
    Status init();

    // Pre-warm `HipGraphCache` entries for `slot0` (`Decode` R=1 + optional `VerifyChain` R=2..8
    // across Split-K buckets) WITHOUT incrementing cache misses or executing GPU kernels.
    // Controlled by `MAGNETO_PREWARM_GRAPHS` (default on; set `0` to skip). Returns graphs captured.
    uint32_t prewarm_decode_graphs(SequenceKVState& slot0, bool prewarm_verify);

    // Attach an initialized QAT `DFlash2Drafter` (precomputes `mask_embed` with `embed_norm`).
    Status attach_dflash(DFlash2Drafter* dflash);
    DFlash2Drafter* dflash() const noexcept { return dflash_; }

    // Attach an initialized EP=2 PCIe P2P peer GPU context (`ep_size == 2`, FITQ).
    void attach_ep2_peer(Ep2PeerContext* peer) noexcept { ep2_ = peer; }
    Ep2PeerContext* ep2_peer() const noexcept { return ep2_; }

    // Ingest captured target taps `{5, 23, 41, 48}` into attached `DFlash2Drafter`.
    Status ingest_dflash_taps(SequenceKVState& slot,
                              uint32_t pos0,
                              uint32_t num_commit,
                              uint32_t tap_row_offset = 0u,
                              ForwardTraceStats* out_trace = nullptr);

    // Batched multi-slot target tap ingest (`DFlash2Drafter::ingest_batch`) reading directly from
    // `tap_bufs_[0..3]` at arbitrary per-slot `tap_row_offset` (ZERO D2D copies, shared WMMA chunks!).
    Status ingest_dflash_taps_batch(const std::vector<PendingDFlashIngest>& items,
                                    ForwardTraceStats* out_trace = nullptr);

    // Launch exact 48-visit forward pass for `tokens[0..num_tokens-1]` starting at `pos0`.
    // When `step_params_override` is valid (HIP Graph capture / fixed-address decode), skips
    // uploading `tokens` and passes `step_params_override` to graph-invariant kernels.
    // When `tree_plan != nullptr && tree_plan->is_tree`, wires tree `ancestor_mask`, `pos_lane`,
    // and MoE tree conv parent topology cleanly.
    Status launch_forward_48_visits(SequenceKVState& slot,
                                    const int32_t* tokens,
                                    uint32_t num_tokens,
                                    uint32_t pos0,
                                    bool open_verify,
                                    bool export_taps,
                                    ForwardTraceStats* out_trace = nullptr,
                                    bool force_exact_rows = false,
                                    const DeviceView& step_params_override = DeviceView{},
                                    const DFlashTreePlan* tree_plan = nullptr);

    // (a) Single chunked prefill step `[pos .. pos + chunk_len)`. Sub-chunks internally if
    //     `chunk_len > max_chunk_rows_` while preserving `kMinPrefillPassRows = 17` alignment.
    //     Automatically exports & ingests DFlash2 taps within `[max(0, total_len - 2048) .. total_len)`
    //     when DFlash2 is attached and active. Samples first token when `pos + chunk_len == total_len`.
    //     When `defer_dflash_ingest == true` on the final sub-chunk, leaves `tap_bufs_[0..3]` intact and
    //     populates `*out_deferred_dflash` so the caller can emit token 0 BEFORE running `ingest_dflash_taps`.
    Status run_prefill_step(SequenceKVState& slot,
                            const int32_t* all_tokens,
                            uint32_t total_len,
                            uint32_t pos,
                            uint32_t chunk_len,
                            const SamplingParams& sampling,
                            const uint32_t* grammar_mask_host,
                            size_t grammar_mask_words,
                            uint32_t generated_so_far,
                            bool export_taps,
                            int32_t* out_first_token,
                            bool* out_eos,
                            ForwardTraceStats* out_trace = nullptr,
                            bool defer_dflash_ingest = false,
                            PendingDFlashIngest* out_deferred_dflash = nullptr);

    // (a2) Packed multi-request prefill (`N = 1..16`, `sum(chunk_len) <= max_chunk_rows_`):
    //      Shares ALL 48 visits of `embed_norm`, `AttnRes`, `LoopBlend`, `in_proj`, `wo_proj`,
    //      `router`, `MoE`, and final-chunk `lm_head` across all `N` prompts in ONE weight read,
    //      while executing per-request causal `sconv` & `launch_attn_prefill_packed` cleanly.
    //      When `skip_dflash_taps == true`, skips all 4 tap D2D copies & deferred DFlash2 entries.
    Status run_prefill_packed(const std::vector<PackedPrefillItem>& items,
                              PackedPrefillOutcome* out_outcome,
                              ForwardTraceStats* out_trace = nullptr,
                              bool defer_dflash_ingest = false,
                              bool skip_dflash_taps = false);

    // Convenience full chunked prefill loop from `start_pos` to `total_len`.
    Status run_chunked_prefill(SequenceKVState& slot,
                               const int32_t* all_tokens,
                               uint32_t total_len,
                               uint32_t start_pos,
                               const SamplingParams& sampling,
                               const uint32_t* grammar_mask_host,
                               size_t grammar_mask_words,
                               uint32_t generated_so_far,
                               int32_t* out_first_token,
                               bool* out_eos,
                               ForwardTraceStats* out_trace = nullptr);

    // (b) 1-row decode step with fixed-address `StepParams` H2D update, optional `HipGraphCache`
    //     capture/replay, exact FP8 `HeadScreen` (when greedy + eligible, with automatic EOS-suppressed
    //     fallback), and mandatory softcap-30.
    Status run_decode_step(SequenceKVState& slot,
                           int32_t input_token,
                           uint32_t pos,
                           const SamplingParams& sampling,
                           const uint32_t* grammar_mask_host,
                           size_t grammar_mask_words,
                           uint32_t generated_so_far,
                           int32_t* out_next_token,
                           bool* out_eos,
                           ForwardTraceStats* out_trace = nullptr,
                           bool capture_taps = false);

    // (b2) Continuous batched multi-slot decode (`B = 1..16`) sharing dense `in_proj`, `wo_proj`,
    //      Option-A `UnionTable` MoE, and `lm_head` across all `B` active slots in ONE 48-visit pass,
    //      while running per-slot heterogeneous-length attention, short-conv, and sampling cleanly
    //      (`exact_rows = true`, bitwise identical to sequential `c = 1` decode!).
    Status run_decode_batch(const std::vector<DecodeBatchItem>& items,
                            DecodeBatchOutcome* out_outcome,
                            ForwardTraceStats* out_trace = nullptr);

    // (c) `R = draft_k + 1` (`<= 16`) speculative verify step with `open_verify`/`commit_open`
    //     zero-rollback cursor, `rows_exact`, and mandatory softcap-30 sampler / verifier.
    Status run_spec_verify_step(SequenceKVState& slot,
                                int32_t anchor_token,
                                uint32_t pos0,
                                const int32_t* draft_ids,
                                const float* draft_probs,
                                uint32_t draft_k,
                                const SamplingParams& sampling,
                                const uint32_t* grammar_mask_host,
                                size_t grammar_mask_words,
                                uint32_t generated_so_far,
                                SpecStepOutcome* out_outcome,
                                ForwardTraceStats* out_trace = nullptr,
                                bool capture_taps = false);

    // (c2) End-to-end QAT `DFlash2` draft + target verify + commit_open + tap ingest step
    //      supporting both `--spec dflash` (linear chain, greedy + zero-bias Mode B T>0)
    //      and `--spec dflash-tree` (adaptive multi-branch tree + `kv_tree_compact` + `compact_taps`).
    Status run_dflash_step(SequenceKVState& slot,
                           int32_t anchor_token,
                           uint32_t pos0,
                           uint32_t max_k,
                           bool tree_mode,
                           float step_tau,
                           float cum_cut,
                           const SamplingParams& sampling,
                           const uint32_t* grammar_mask_host,
                           size_t grammar_mask_words,
                           uint32_t generated_so_far,
                           SpecStepOutcome* out_outcome,
                           ForwardTraceStats* out_trace = nullptr);

    // (c3) Multi-slot batched QAT `DFlash2` (`B = 2..16`) speculative step:
    //      draft_batch -> ONE 48-visit batched target verify (`exact_rows = false`, `open_verify = true`) ->
    //      batched lm_head -> per-slot verify/sample -> ONE feedback D2H -> commit_open ->
    //      compact committed taps -> ingest_batch!
    Status run_dflash_batch(const std::vector<DFlashBatchItem>& items,
                            uint32_t max_k_cap,
                            float step_tau,
                            float cum_cut,
                            DFlashBatchOutcome* out_outcome,
                            ForwardTraceStats* out_trace = nullptr);

    // (d) Teacher-forced `prompt_logprobs` extraction (top-K + actual token after softcap-30).
    Status eval_prompt_logprobs(SequenceKVState& slot,
                                const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out);

    // Runtime A/B controls and telemetry accessors
    void set_head_screen_enabled(bool enabled) noexcept {
        head_screen_enabled_.store(enabled, std::memory_order_relaxed);
    }
    bool head_screen_enabled() const noexcept {
        return head_screen_enabled_.load(std::memory_order_relaxed);
    }
    bool has_nvfp4_head_screen() const noexcept {
        return ext_kernels_ != nullptr && ext_kernels_->has_nvfp4_head_screen();
    }
    void set_hip_graphs_enabled(bool enabled) noexcept {
        hip_graphs_enabled_.store(enabled, std::memory_order_relaxed);
    }
    bool hip_graphs_enabled() const noexcept {
        return hip_graphs_enabled_.load(std::memory_order_relaxed);
    }
    void set_dflash_ingest_enabled(bool enabled) noexcept {
        dflash_ingest_enabled_.store(enabled, std::memory_order_relaxed);
    }
    bool dflash_ingest_enabled() const noexcept {
        return dflash_ingest_enabled_.load(std::memory_order_relaxed);
    }
    void invalidate_graph_cache() {
        if (graph_cache_) graph_cache_->clear();
        tree_graph_records_.clear();
    }

    uint32_t max_chunk_rows() const noexcept { return max_chunk_rows_; }
    uint64_t arena_bytes_used() const noexcept { return arena_.used_bytes(); }
    uint64_t graph_cache_hits() const noexcept { return graph_cache_ ? graph_cache_->hits() : 0ULL; }
    uint64_t graph_cache_misses() const noexcept { return graph_cache_ ? graph_cache_->misses() : 0ULL; }
    size_t   graph_cache_size() const noexcept { return graph_cache_ ? graph_cache_->size() : 0ULL; }

    DeviceView final_hidden_view() const noexcept { return h_final_buf_; }
    DeviceView tap_view(uint32_t idx) const noexcept { return (idx < 4u) ? tap_bufs_[idx] : DeviceView{}; }

private:
    bool can_use_nvfp4_head_screen(const SamplingParams& sp,
                                   bool has_grammar,
                                   uint32_t num_rows) const noexcept;

    bool can_use_head_screen(const SamplingParams& sp,
                             bool has_grammar) const noexcept;

    Status copy_bf16_fast(const DeviceView& src,
                          const DeviceView& dst,
                          uint32_t num_rows,
                          uint32_t hidden_size);

    // Unified `.dynamo` / native FITQ v1.0 projection & MoE dispatchers
    void dispatch_in_proj(uint32_t layer_idx, const InProjDispatch& ip);
    void dispatch_visit_prep_inproj(uint32_t layer_idx, const VisitPrepInProjDispatch& vp);
    void dispatch_wo_proj(uint32_t layer_idx, const WoProjDispatch& wo);
    void dispatch_moe(uint32_t layer_idx, const MoeExpertDispatch& moe);
    void dispatch_lm_head(const LmHeadFullDispatch& lm);

    Status emit_batched_decode_graph_body(uint32_t batch_size,
                                          KVDtype kv_dtype,
                                          uint32_t bucket_max_pos,
                                          bool batch_exact_rows,
                                          bool first_ignore_eos,
                                          bool use_batch_nvfp4_hs,
                                          ForwardTraceStats* out_trace);

    Status compute_dflash_token_embed(int32_t tok_id, const DeviceView& out_embed_1xD);

    Status finish_head_screen_or_fallback(const DeviceView& h_row,
                                          uint32_t pos0,
                                          const SamplingParams& sp,
                                          uint32_t generated_so_far,
                                          int32_t* io_tok,
                                          ForwardTraceStats* trace);

    Status upload_grammar_and_bias(const SamplingParams& sp,
                                   const uint32_t* grammar_mask_host,
                                   size_t grammar_mask_words,
                                   DeviceView* out_grammar,
                                   DeviceView* out_bias_ids,
                                   DeviceView* out_bias_vals,
                                   uint32_t* out_bias_count);

    void launch_head_and_sample(const DeviceView& h_rows,
                                uint32_t num_rows,
                                uint32_t pos0,
                                const SamplingParams& sp,
                                const DeviceView& grammar_mask,
                                const DeviceView& bias_ids,
                                const DeviceView& bias_vals,
                                uint32_t bias_count,
                                uint32_t generated_so_far,
                                bool is_verify_step,
                                const DeviceView& draft_ids_view,
                                const DeviceView& draft_probs_view,
                                const DeviceView& step_params_view,
                                bool use_head_screen,
                                ForwardTraceStats* trace,
                                const DeviceView& cand_ids_view = DeviceView{},
                                const DeviceView& cand_probs_view = DeviceView{},
                                uint32_t cand_stride = 0u,
                                uint64_t seed_override = 0ULL,
                                bool has_seed_override = false);

    Status launch_linear_verify_step_gpu(SequenceKVState& slot,
                                         int32_t anchor_token,
                                         const int32_t* h_draft_ids,
                                         uint32_t draft_k,
                                         uint32_t pos0,
                                         bool use_open,
                                         bool export_taps,
                                         bool force_exact,
                                         const SamplingParams& sampling,
                                         const DeviceView& gmask,
                                         const DeviceView& bias_ids,
                                         const DeviceView& bias_vals,
                                         uint32_t bias_cnt,
                                         uint32_t generated_so_far,
                                         const DeviceView& draft_ids_view,
                                         const DeviceView& draft_probs_view,
                                         const DeviceView& cand_ids_view,
                                         const DeviceView& cand_probs_view,
                                         uint32_t cand_stride,
                                         uint64_t step_seed,
                                         uint64_t ring_i,
                                         ForwardTraceStats* out_trace);

    static constexpr uint32_t kTokenIdsRingDepth   = 8u;
    static constexpr uint32_t kBatchSlotsRingDepth = 4u;

    Status sync_stream();
    Status upload_token_ids_ring(const int32_t* tokens, uint32_t num_tokens);

    Status ep2_begin_capture();
    Status ep2_end_capture_insert(const HipGraphKey& key, bool ok_to_insert, const HipGraphExec** out_exec);
    Status ep2_launch_graph(const HipGraphKey& key, const HipGraphExec& exec0);

    uint64_t resolve_rng_seed(const SamplingParams& sp) noexcept;

    EngineConfig             cfg_;
    const DynamoWeightsVram& weights_;
    HipDevice&               device_;
    HipStream&               stream_;
    KernelRegistry&          kernels_;
    MagnetoKernelRegistry*   ext_kernels_ = nullptr;
    KVCacheManager&          kv_mgr_;
    DeviceArena&             arena_;
    DFlash2Drafter*          dflash_      = nullptr;
    Ep2PeerContext*          ep2_         = nullptr;

    std::unique_ptr<HipGraphCache> graph_cache_;
    std::atomic<bool>              head_screen_enabled_{true};
    std::atomic<bool>              hip_graphs_enabled_{true};
    std::atomic<bool>              dflash_ingest_enabled_{false};
    std::atomic<uint64_t>          rng_counter_{1};
    bool                           dflash_use_embed_norm_ = true;

    uint32_t max_chunk_rows_         = kDefaultMaxChunkRows;
    uint32_t max_plp_rows_           = 32;
    uint32_t max_logits_rows_        = kMaxBatchedDFlashRows;
    uint64_t split_kv_bytes_         = 0;
    uint64_t scratch_deq_cap_        = 0;
    uint64_t step_ring_idx_          = 0;
    uint64_t token_ids_ring_idx_     = 0;
    uint32_t unsynced_token_uploads_ = 0;
    uint64_t batch_slots_ring_idx_   = 0;
    uint32_t batch_slots_visits_     = 48;
    bool     initialized_            = false;

    struct TreeGraphRecord {
        uint32_t slot_index      = 0u;
        uint32_t num_rows        = 0u;
        uint32_t ignore_eos_mask = 0u;
        int8_t   parent[16]{};
        bool operator==(const TreeGraphRecord&) const noexcept = default;
    };
    std::unordered_map<HipGraphKey, TreeGraphRecord, HipGraphKeyHash> tree_graph_records_;

    // Static discrete-VRAM activation views carved from `arena_` (ZERO host_ptr!)
    DeviceView blocks_buf_;          // [4, T, D] BF16
    DeviceView partial_buf_;         // [T, D] BF16
    DeviceView prelude_partial_buf_; // [T, D] BF16
    DeviceView pass_msgs_buf_;       // [core_layers, 4, T, D] F32
    DeviceView h_final_buf_;         // [T, D] BF16
    DeviceView tap_bufs_[4];         // [T, D] BF16 for taps {5, 23, 41, 48}

    // Per-slot compact state buffers for continuous batched decode (`B <= 16`, ~7.6 MiB total)
    DeviceView batch_blocks_buf_;    // [16, 4, 1, D] BF16
    DeviceView batch_prelude_buf_;   // [16, 1, D] BF16
    DeviceView batch_msgs_buf_;      // [16, core_layers, 4, 1, D] F32
    DeviceView d_batch_feedback_;    // [16] TokenFeedbackSlot
    DeviceView d_batch_slots_;       // [num_visits, 16] BatchSlotDescAbi (~72 KiB, fixed-address for HipGraph)

    // QAT DFlash2 device staging buffers (in `arena_`, zero runtime hipMalloc)
    DeviceView d_dflash_mask_embed_;   // [1, D] BF16 (precomputed at attach_dflash)
    DeviceView d_dflash_anchor_embed_; // [kMaxBatchDecode, D] BF16 (supports B=1..16 draft_batch)
    DeviceView d_dflash_tok_tmp_;      // [16] I32
    DeviceView d_draft_k_;             // [16] U32
    DeviceView d_win_lanes_;           // [16] U32
    DeviceView d_batch_cand_ids_;      // [kMaxBatchDecode * kDFlashMaxDraft * 16] I32 (Mode B T>0)
    DeviceView d_batch_cand_probs_;    // [kMaxBatchDecode * kDFlashMaxDraft * 16] F32 (Mode B T>0)

    DeviceView scratch_x_q_;         // [T, D] BF16
    DeviceView scratch_x_k_;         // [T, D] BF16
    DeviceView scratch_x_v_;         // [T, D] BF16
    DeviceView scratch_q_;           // [T, 3072] BF16
    DeviceView scratch_r_;           // [T, 384] BF16
    DeviceView scratch_gate_;        // [T, 3072] BF16
    DeviceView scratch_sink_;        // [T, 24] BF16
    DeviceView scratch_k_;           // [T, 1024] BF16
    DeviceView scratch_v_;           // [T, 1024] BF16
    DeviceView scratch_k_taps_;      // [T, 32] BF16
    DeviceView scratch_v_taps_;      // [T, 32] BF16
    DeviceView scratch_attn_gated_;  // [T, 3072] BF16
    DeviceView scratch_attn_proj_;   // [T, D] BF16
    DeviceView scratch_attn_conv_;   // [T, D] BF16
    DeviceView scratch_split_kv_;    // Split-K partial attention reductions
    DeviceView scratch_prefill_ws_;  // Prefill Q/K/V/R + FlashAttn tile scratch
    DeviceView scratch_deq_;         // Prefill BF16 dequant scratch for hipBLASLt (48 MiB)

    DeviceView scratch_mlp_in_;      // [T, D] BF16
    DeviceView scratch_expert_ids_;  // [T, 8] I32
    DeviceView scratch_expert_wts_;  // [T, 8] F32
    DeviceView scratch_union_table_; // Option-A UnionTable: 16B header + UnionEntry[128] (<= 3088 B, alloc 8 KiB)
    DeviceView d_u_count_;           // [1] U32 unique active expert count (graph-safe early exit)
    DeviceView scratch_wg_counter_;  // [64 B] atomic last-WG barrier counter for WoPostNormRoute
    DeviceView scratch_moe_mid_;     // [2 * T, 8, I] BF16 SiTU intermediate + prefill gather buffer
    DeviceView scratch_moe_out_;     // [T, D] BF16

    DeviceView d_step_params_;       // Fixed-address 576 B StepParams for HIP Graph replay
    DeviceView d_token_ids_;         // [T] I32
    DeviceView d_logits_;            // [max_plp_rows, V] F32 pre-softcap
    DeviceView d_head_screen_cands_; // [65] I32 (cand[64] + cnt[1])
    DeviceView d_head_screen_id_;    // [16] I32
    DeviceView d_head_screen_max_;   // [16] F32
    DeviceView d_bias_ids_;          // [kInklingMaxLogitBias] I32
    DeviceView d_bias_vals_;         // [kInklingMaxLogitBias] F32
    DeviceView d_grammar_mask_;      // [ceil(V/32)] U32
    DeviceView d_draft_ids_;         // [16] I32
    DeviceView d_draft_probs_;       // [16] F32
    DeviceView d_feedback_slot_;     // 64 B TokenFeedbackSlot (D2H -> pinned_feedback_ring_)
    DeviceView d_plp_prompt_ids_;    // [max_plp_rows] I32
    DeviceView d_plp_out_ids_;       // [max_plp_rows, 65] I32
    DeviceView d_plp_out_logprobs_;  // [max_plp_rows, 65] F32
    DeviceView d_plp_out_ranks_;     // [max_plp_rows, 65] I32

    // Native FITQ v1.0 arena scratch views (allocated ONLY when `weights_.is_fitq()`)
    DeviceView fitq_a8_;             // [T, max(q_dim, D)] I8 rotated A8 activations
    DeviceView fitq_amax_;           // [T] F32 per-token amax
    DeviceView fitq_suma_;           // [T] I32 per-token sum_a
    DeviceView fitq_moe_meta_;       // 2 MiB: counts/off/tok_pair_pos/sorted_src/amax/suma/wts/mid_amax/mid_suma
    DeviceView fitq_moe_ypair_;      // [T * 8, D] BF16 per-pair MoE down output (prefill & decode)
    DeviceView fitq_ep2_recv_;       // EP=2 P2P receive buffer on GPU 0 (max(T*D*2, 16*D*4))
    DeviceView fitq_ep2_partial_f32_;// EP=2 exact FP32 decode/verify partial on GPU 0 (16*D*4)
    DeviceView fitq_ep2_flags_;      // [64] U32 in GPU 0 VRAM (GPU 1 writes 1, GPU 0 spins locally & clears!)
    uint32_t   ep2_sync_slot_ = 0u;  // Deterministic per-step slot cursor [0..63] for paired HipGraphs

    // Pre-allocated bounded pinned staging buffers (total < 650 KiB from 512 MiB PinnedPool!)
    PinnedBuffer pinned_step_params_;   // kStepParamsRingDepth * sizeof(StepParams)
    PinnedBuffer pinned_feedback_ring_; // kTokenFeedbackRingDepth * sizeof(TokenFeedbackSlot)
    PinnedBuffer pinned_batch_fb_;      // kMaxBatchDecode * sizeof(TokenFeedbackSlot)
    PinnedBuffer pinned_batch_slots_;   // kBatchSlotsRingDepth * num_visits * kMaxBatchDecode * sizeof(BatchSlotDescAbi)
    PinnedBuffer pinned_token_ids_;     // kTokenIdsRingDepth * max_chunk_rows * sizeof(int32_t)
    PinnedBuffer pinned_head_id_;       // 16 * sizeof(int32_t)
    PinnedBuffer pinned_bias_ids_;      // kInklingMaxLogitBias * sizeof(int32_t)
    PinnedBuffer pinned_bias_vals_;     // kInklingMaxLogitBias * sizeof(float)
    PinnedBuffer pinned_grammar_mask_;  // ceil(V/32) * sizeof(uint32_t)
    PinnedBuffer pinned_draft_ids_;     // 16 * sizeof(int32_t)
    PinnedBuffer pinned_draft_probs_;   // 16 * sizeof(float)
    PinnedBuffer pinned_draft_k_;       // 16 * sizeof(uint32_t)
    PinnedBuffer pinned_win_lanes_;     // 16 * sizeof(uint32_t)
    PinnedBuffer pinned_dflash_tok_;    // 16 * sizeof(int32_t)
    PinnedBuffer pinned_plp_prompt_;    // max_plp_rows * sizeof(int32_t)
    PinnedBuffer pinned_plp_ids_;       // max_plp_rows * 65 * sizeof(int32_t)
    PinnedBuffer pinned_plp_logprobs_;  // max_plp_rows * 65 * sizeof(float)
    PinnedBuffer pinned_plp_ranks_;     // max_plp_rows * 65 * sizeof(int32_t)
};

// Direct PCIe Gen5 P2P Dual-R9700 Expert-Parallel (EP=2) + Vocab-Parallel LM-Head Peer Context.
// Owned by `InklingEngine`, attached to `InklingGraph` (ZERO host-thread sync, ZERO RCCL!).
struct Ep2PeerContext {
    std::unique_ptr<HipDevice>         device;
    std::unique_ptr<DynamoWeightsVram> weights;
    std::unique_ptr<DeviceArena>       arena;
    std::unique_ptr<HipEvent>          ev0_ready;
    std::unique_ptr<HipEvent>          ev1_done;
    std::unique_ptr<HipGraphCache>     graph_cache;

    DeviceView a8;            // [T, D] I8
    DeviceView amax;          // [T] F32
    DeviceView suma;          // [T] I32
    DeviceView expert_ids;    // [T, 8] I32
    DeviceView expert_wts;    // [T, 8] F32
    DeviceView scratch_deq;   // 4 MiB split-K workspace
    DeviceView moe_meta;      // 2 MiB group-prep / sorted metadata
    DeviceView moe_mid;       // [2 * T * 8 * I * 2] BF16
    DeviceView moe_ypair;     // [T * 8 * D * 2] BF16
    DeviceView moe_out_bf16;  // [T * D * 2] BF16
    DeviceView flags_local;   // [64] U32 in GPU 1 VRAM (GPU 0 writes 1, GPU 1 spins locally & clears!)
};

// Phase 6 Adaptive Batched DFlash2 Break-Even Gate (B >= 2):
// Tracks an EMA of mean emitted tokens/step across batched DFlash2 steps (~4-step window).
// If `accept_len` drops below the empirical break-even threshold for `batch_size`, cleanly skips
// drafting for `kCooldownSteps` plain decode steps (keeping taps synced) and then probes again.
struct BatchDFlashGate {
    float    ema_accept_len  = 2.5f;
    uint32_t active_steps    = 0u;
    uint32_t cooldown_rem    = 0u;
    uint32_t probe_rem       = 0u;
    uint32_t last_batch_size = 0u;

    static constexpr uint32_t kMinWarmupSteps = 4u;
    static constexpr uint32_t kCooldownSteps  = 8u;
    static constexpr uint32_t kProbeSteps     = 2u;

    static float break_even_threshold(uint32_t batch_size) noexcept;
    static bool  resolve_auto_enabled(uint32_t batch_dflash_max_b) noexcept;

    bool should_draft(uint32_t batch_size) noexcept;
    void record_step(uint32_t batch_size, float mean_emitted_per_slot) noexcept;
    void reset() noexcept;
};

} // namespace magneto
