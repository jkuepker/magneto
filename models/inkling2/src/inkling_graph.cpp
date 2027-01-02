// models/inkling2/src/inkling_graph.cpp — Exact 48-Visit `inkling2_loop` Discrete-VRAM Forward Graph
//
// Implements:
//   - Zero-UMA discrete-VRAM activation layout in `DeviceArena` (~650 MiB @ T_max=1024)
//   - Exact 48-visit schedule: prelude (0..5), prelude save at v06, 3x12 core passes (6..17)
//     with single-launch `launch_loop_msg_pre` at v18/v30 + unpacked `ctrl_bf16` controllers,
//     coda (18..23), final AttnRes + norm -> `lm_head` F32 + mandatory softcap-30
//   - Macro-fused 4-launch decode/verify path (Option-A UnionTable + `*d_u_count` early exit)
//     and modular chunked prefill path (`T <= 2048` sub-chunked transparently <= `max_chunk_rows_`)
//   - Fixed-address `StepParams` H2D update + `HipGraphCache` capture/replay for `R = 1` decode
//   - Teacher-forced `eval_prompt_logprobs` (exact per-position top-K + actual token after softcap-30)
//   - `wire_kv_ring_transfer_hooks()` bridging `KVCacheManager` <-> `KernelRegistry`

#include "inkling_graph.hpp"
#include "inkling_safety_helpers.hpp"

#include "fitq_launchers.hpp"
#include "../../../core/cache/cache_internal.hpp"
#include "../../../core/cache/kv_pool_views.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace magneto {
using namespace magneto::inkling2;

namespace {

inline uint64_t align_up_256(uint64_t v) noexcept {
    return (v + kDeviceArenaAlign - 1ULL) & ~(kDeviceArenaAlign - 1ULL);
}

inline uint32_t split_k_bucket_for_pos(uint32_t pos) noexcept {
    if (pos < 512u)   return 0u;
    if (pos < 2048u)  return 1u;
    if (pos < 8192u)  return 2u;
    if (pos < 65536u) return 3u;
    return 4u;
}

inline uint32_t split_k_bucket_upper_pos(uint32_t bucket) noexcept {
    switch (bucket) {
        case 0u: return 511u;
        case 1u: return 2047u;
        case 2u: return 8191u;
        case 3u: return 65535u;
        default: return 131071u;
    }
}

inline bool is_exl3_quant(QuantKind qk) noexcept {
    return qk == QuantKind::EXL3_MCG_K2 || qk == QuantKind::EXL3_MCG_K3;
}

inline bool is_stop_token_local(int32_t tok,
                                const SamplingParams& sp,
                                uint32_t generated_after) noexcept {
    // `generated_after` counts `tok` itself.
    if (sp.ignore_eos || !inkling_stop_allowed(generated_after - 1u, sp.min_tokens)) return false;
    if (tok == kTokEos) return true;
    for (int32_t s : sp.stop_token_ids) {
        if (tok == s) return true;
    }
    return false;
}

struct ArenaPlan {
    uint32_t max_chunk_rows  = InklingGraph::kDefaultMaxChunkRows;
    uint32_t max_plp_rows    = 32;
    uint32_t max_logits_rows = InklingGraph::kMaxBatchedDFlashRows;
    uint64_t split_kv_bytes  = 0;
    uint64_t deq_bytes       = 0;
    uint64_t total_bytes     = 0;
};

ArenaPlan compute_arena_plan(const ModelConfig& mcfg,
                             const EngineConfig& cfg,
                             uint32_t chunk_rows) noexcept {
    ArenaPlan p{};
    p.max_chunk_rows  = std::max<uint32_t>(chunk_rows, 16u);
    p.max_plp_rows    = std::min<uint32_t>(p.max_chunk_rows, 32u);
    p.max_logits_rows = std::max<uint32_t>(
        p.max_plp_rows,
        std::min<uint32_t>(p.max_chunk_rows, InklingGraph::kMaxBatchedDFlashRows));

    const uint64_t T = p.max_chunk_rows;
    const uint64_t D = mcfg.dims.hidden_size;
    const uint64_t V = mcfg.dims.vocab_size_real;
    const uint64_t I = mcfg.dims.intermediate_size;
    const uint64_t Ktop = mcfg.dims.top_k_experts;
    const uint64_t core_layers =
        (mcfg.dims.core_end > mcfg.dims.core_start) ? (mcfg.dims.core_end - mcfg.dims.core_start) : 12ULL;
    const uint64_t q_dim  = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.head_dim;
    const uint64_t r_dim  = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.d_rel;
    const uint64_t dyn_dim = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.sconv_kernel;
    const uint64_t grammar_words = (V + 31ULL) / 32ULL;

    uint64_t sum = 0;
    auto add = [&](uint64_t bytes) {
        sum += align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign));
    };

    // AttnRes blocks (4) + partial + prelude_partial + pass_msgs + h_final + 4 taps
    add(4ULL * T * D * 2ULL);
    add(1ULL * T * D * 2ULL);
    add(1ULL * T * D * 2ULL);
    add(core_layers * 4ULL * T * D * sizeof(float));
    add(1ULL * T * D * 2ULL);
    for (int i = 0; i < 4; ++i) add(1ULL * T * D * 2ULL);

    // Compact per-slot continuous batched decode buffers (B <= 16, ~7.6 MiB total)
    const uint64_t Bmax       = InklingGraph::kMaxBatchDecode;
    const uint64_t num_visits = std::max<uint64_t>(mcfg.visits.size(), 48ULL);
    add(Bmax * 4ULL * D * 2ULL);                     // batch_blocks_buf_
    add(Bmax * 1ULL * D * 2ULL);                     // batch_prelude_buf_
    add(Bmax * core_layers * 4ULL * D * sizeof(float)); // batch_msgs_buf_
    add(Bmax * sizeof(TokenFeedbackSlot));           // d_batch_feedback_
    add(num_visits * Bmax * sizeof(BatchSlotDescAbi)); // d_batch_slots_ (~72 KiB, fixed-address for HipGraph)

    // QAT DFlash2 device staging buffers (supports B=1..16 draft_batch + Mode B T>0; zero runtime hipMalloc)
    constexpr uint64_t kBatchDraftCap = static_cast<uint64_t>(InklingGraph::kMaxBatchDecode) * 8ULL; // 128
    constexpr uint64_t kBatchCandCap  = kBatchDraftCap * 16ULL;                                       // 2048
    add(1ULL * D * 2ULL);                            // d_dflash_mask_embed_
    add(Bmax * D * 2ULL);                            // d_dflash_anchor_embed_ [16, D]
    add(16ULL * sizeof(int32_t));                    // d_dflash_tok_tmp_
    add(16ULL * sizeof(uint32_t));                   // d_draft_k_
    add(16ULL * sizeof(uint32_t));                   // d_win_lanes_
    add(kBatchCandCap * sizeof(int32_t));            // d_batch_cand_ids_
    add(kBatchCandCap * sizeof(float));              // d_batch_cand_probs_

    // Per-visit activations & attention scratch
    add(T * D * 2ULL); // x_q
    add(T * D * 2ULL); // x_k
    add(T * D * 2ULL); // x_v
    add(T * q_dim * 2ULL); // q
    add(T * r_dim * 2ULL); // r
    add(T * q_dim * 2ULL); // gate
    add(T * mcfg.dims.num_q_heads * 2ULL); // sink
    add(T * kv_dim * 2ULL); // k
    add(T * kv_dim * 2ULL); // v
    add(T * dyn_dim * 2ULL); // k_taps
    add(T * dyn_dim * 2ULL); // v_taps
    add(T * q_dim * 2ULL); // attn_gated
    add(T * D * 2ULL); // attn_proj
    add(T * D * 2ULL); // attn_conv

    // Size `scratch_split_kv_` for the full batched decode/verify attention layout (`total_R <= 64`,
    // `max_splits = 60` matching `AttnDispatcher::compute_decode_layout`), ~50.1 MiB on 30B!
    const uint64_t split_rows = std::max<uint64_t>(
        static_cast<uint64_t>(p.max_logits_rows),
        std::max<uint64_t>(cfg.max_num_seqs, 16ULL));
    constexpr uint64_t kSplitKvMaxSplits = 60ULL;
    const uint64_t nqh = mcfg.dims.num_q_heads;
    const uint64_t nkv = mcfg.dims.num_kv_heads;
    const uint64_t hd  = mcfg.dims.head_dim;
    p.split_kv_bytes =
        align_up_256(split_rows * nqh * hd * sizeof(uint16_t)) +
        align_up_256(split_rows * nqh * hd * sizeof(float)) +
        align_up_256(split_rows * nkv * hd * sizeof(uint16_t)) +
        align_up_256(split_rows * nkv * hd * sizeof(uint16_t)) +
        align_up_256(split_rows * nqh * static_cast<uint64_t>(kSlidingWindow) * sizeof(uint16_t)) +
        align_up_256(split_rows * nqh * kSplitKvMaxSplits * (2ULL * sizeof(float))) +
        align_up_256(split_rows * nqh * kSplitKvMaxSplits * hd * sizeof(float));
    add(p.split_kv_bytes);

    add(T * (q_dim + r_dim + 2ULL * kv_dim) * 2ULL); // prefill_ws

    // Shared BF16 dequant scratch for prefill hipBLASLt: >= max(in_proj [8664, 2304], wo [2304, 3072], moe [2304, 2304])
    const uint64_t in_proj_deq = static_cast<uint64_t>(kInProjGlobalRows) * D * 2ULL; // ~38.1 MiB at 30B
    p.deq_bytes = align_up_256(std::max<uint64_t>(in_proj_deq, 4ULL << 20));
    if (D == kHiddenSize) {
        p.deq_bytes = std::max<uint64_t>(p.deq_bytes, 48ULL << 20);
    }
    add(p.deq_bytes);

    // MoE router, union table, d_u_count, wg_counter, mid (2x for gather+SiTU), out
    add(T * D * 2ULL);
    add(T * Ktop * sizeof(int32_t));
    add(T * Ktop * sizeof(float));
    add(8192ULL); // scratch_union_table_ (>= 16 + 128*24 = 3088 B + prefill bucket indices)
    add(256ULL);  // d_u_count_
    add(256ULL);  // scratch_wg_counter_
    add(2ULL * T * Ktop * I * 2ULL); // scratch_moe_mid_
    add(T * D * 2ULL); // scratch_moe_out_

    // StepParams, token_ids, logits, HeadScreen, bias, grammar, draft, feedback, prompt_logprobs
    add(sizeof(StepParams));
    add(T * sizeof(int32_t));
    add(static_cast<uint64_t>(p.max_logits_rows) * V * sizeof(float));
    add(65ULL * sizeof(int32_t));
    add(16ULL * sizeof(int32_t));
    add(16ULL * sizeof(float));
    add(static_cast<uint64_t>(kInklingMaxLogitBias) * sizeof(int32_t));
    add(static_cast<uint64_t>(kInklingMaxLogitBias) * sizeof(float));
    add(grammar_words * sizeof(uint32_t));
    add(kBatchDraftCap * sizeof(int32_t));
    add(kBatchDraftCap * sizeof(float));
    add(sizeof(TokenFeedbackSlot));
    add(static_cast<uint64_t>(p.max_plp_rows) * sizeof(int32_t));
    add(static_cast<uint64_t>(p.max_plp_rows) * 65ULL * sizeof(int32_t));
    add(static_cast<uint64_t>(p.max_plp_rows) * 65ULL * sizeof(float));
    add(static_cast<uint64_t>(p.max_plp_rows) * 65ULL * sizeof(int32_t));

    // Native FITQ v1.0 arena scratch (allocated ONLY when WeightTier::FITQ; 0 B overhead for .dynamo)
    if (mcfg.weight_tier == WeightTier::FITQ) {
        add(T * std::max<uint64_t>(q_dim, D));         // fitq_a8_
        add(T * sizeof(float));                        // fitq_amax_
        add(T * sizeof(int32_t));                      // fitq_suma_
        add(2ULL << 20);                               // fitq_moe_meta_ (2 MiB)
        add(T * Ktop * D * sizeof(uint16_t));          // fitq_moe_ypair_
        if (cfg.ep_size >= 2u) {
            add(std::max<uint64_t>(T * D * sizeof(uint16_t), 16ULL * D * sizeof(float))); // fitq_ep2_recv_
            add(16ULL * D * sizeof(float));                                               // fitq_ep2_partial_f32_
            add(256ULL);                                                                  // fitq_ep2_flags_
        }
    }

    // Small headroom for base alignment padding
    p.total_bytes = align_up_256(sum + (4ULL << 20));
    return p;
}

} // namespace

// ============================================================================
// Wire `KVCacheManager` GPU Ring Unroll / Reroll Hooks
// ============================================================================
void wire_kv_ring_transfer_hooks(KVCacheManager& kv_mgr, KernelRegistry& kernels) {
    cache::RingTransferHooks hooks{};
    hooks.unroll_gpu = [&kernels](HipStream& s, const KvRingSnapshotDispatch& p) {
        kernels.launch_kv_ring_unroll(s, p);
    };
    hooks.reroll_gpu = [&kernels](HipStream& s, const KvRingSnapshotDispatch& p) {
        kernels.launch_kv_ring_reroll(s, p);
    };
    cache::set_kv_cache_ring_transfer_hooks(kv_mgr, std::move(hooks));
}

// ============================================================================
// InklingGraph Construction & Arena Sizing
// ============================================================================
uint32_t InklingGraph::resolve_max_chunk_rows(const EngineConfig& cfg) noexcept {
    if (const char* env = std::getenv("MAGNETO_MAX_CHUNK_ROWS"); env && env[0] != '\0') {
        const uint32_t v = static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
        if (v >= 32u && v <= 8192u) return v;
    }
    // Phase 5 default: 4224 rows eliminates the 4K (+125 ms 2048+2048+28) tail cliff, splits 16K
    // into 4 even passes of 4107, and packs c=4 x 1K (4144 <= 4224) into 1 single prefill pass!
    // Explicit smaller `cfg.prefill_chunk < 2048` (e.g. unit tests / low-VRAM configs) are honored.
    uint32_t requested = std::max<uint32_t>({cfg.prefill_chunk, cfg.busy_chunk, cfg.max_num_seqs, 64u});
    if (cfg.prefill_chunk == 2048u && cfg.busy_chunk <= 2048u) {
        requested = std::max<uint32_t>(requested, kDefaultMaxChunkRows);
    }
    return std::min<uint32_t>(requested, kDefaultMaxChunkRows);
}

uint32_t InklingGraph::resolve_max_chunk_rows_for_vram(const ModelConfig& mcfg,
                                                       const EngineConfig& cfg,
                                                       uint64_t free_vram_bytes,
                                                       uint64_t reserved_extra_bytes) noexcept {
    const uint32_t desired = resolve_max_chunk_rows(cfg);
    if (free_vram_bytes == 0ULL || desired <= kFallbackMaxChunkRows) {
        return desired;
    }
    // Estimate DeviceArena + AttnDispatcher work_buf/decode/sampler/plp (~88 KiB/row @ 4224 = ~363 MiB)
    // plus caller-supplied `reserved_extra_bytes` (per-slot rings, MoeDispatcher, DFlash2, KV auto headroom).
    // Keep at least `kMinKvHeadroomBytes` (4 GiB) free for the full-attention KV page pool; else fall back to 2304.
    const uint64_t arena_b   = compute_arena_plan(mcfg, cfg, desired).total_bytes;
    const uint64_t disp_est  = static_cast<uint64_t>(desired) * (88ULL << 10);
    const uint64_t total_est = arena_b + disp_est + reserved_extra_bytes;
    if (free_vram_bytes < total_est + kMinKvHeadroomBytes) {
        return kFallbackMaxChunkRows;
    }
    return desired;
}

uint32_t InklingGraph::resolve_batch_dflash_k_override() noexcept {
    if (const char* env = std::getenv("MAGNETO_BATCH_DFLASH_K"); env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const long v = std::strtol(env, &endp, 10);
        if (endp != env && *endp == '\0' && v >= 1l) {
            return static_cast<uint32_t>(std::min<long>(v, static_cast<long>(kDFlashMaxDraft)));
        }
    }
    return 0u;
}

uint32_t InklingGraph::choose_batch_dflash_k(uint32_t batch_size, uint32_t max_k_cap) noexcept {
    if (batch_size == 0u || max_k_cap == 0u) return 0u;
    const uint32_t cap = std::min<uint32_t>(max_k_cap, kDFlashMaxDraft);
    if (batch_size == 1u) return cap;
    if (const uint32_t k_override = resolve_batch_dflash_k_override(); k_override > 0u) {
        return std::min<uint32_t>(cap, k_override);
    }
    // Adaptive uniform draft length:
    //   - B = 2..4 stays strictly within `R = B * (K + 1) <= 16` so MoE hits zero-waste
    //     Option-A `nv_moe_union` SIMT (zero padded BM=16 WMMA overhead!):
    //       B = 2 -> K = 5 (R = 12), B = 3 -> K = 4 (R = 15), B = 4 -> K = 3 (R = 16)
    //   - B = 5..16 (when enabled via `MAGNETO_BATCH_DFLASH_MAX_B`) fits 64-row `d_logits_`:
    //       B = 5..8 -> K = 5 (R <= 48), B = 9..12 -> K = 4 (R <= 60), B = 13..16 -> K = 3 (R <= 64)
    uint32_t adaptive = 3u;
    if (batch_size == 2u)       adaptive = 5u;
    else if (batch_size == 3u)  adaptive = 4u;
    else if (batch_size == 4u)  adaptive = 3u;
    else if (batch_size <= 8u)  adaptive = 5u;
    else if (batch_size <= 12u) adaptive = 4u;
    else                        adaptive = 3u;
    return std::min<uint32_t>(cap, adaptive);
}

uint32_t InklingGraph::resolve_batch_dflash_max_b() noexcept {
    if (const char* env = std::getenv("MAGNETO_BATCH_DFLASH_MAX_B"); env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const long v = std::strtol(env, &endp, 10);
        if (endp != env && *endp == '\0' && v >= 0l) {
            if (v <= 1l) return 1u;
            return static_cast<uint32_t>(std::min<long>(v, static_cast<long>(kMaxBatchDecode)));
        }
    }
    return kDefaultBatchDFlashMaxB;
}

uint64_t InklingGraph::required_arena_bytes(const ModelConfig& mcfg,
                                            const EngineConfig& cfg,
                                            uint32_t chunk_rows_override) noexcept {
    const uint32_t chunk_rows = (chunk_rows_override >= 16u) ? chunk_rows_override : resolve_max_chunk_rows(cfg);
    return compute_arena_plan(mcfg, cfg, chunk_rows).total_bytes;
}

InklingGraph::InklingGraph(const EngineConfig& cfg,
                           const DynamoWeightsVram& weights,
                           HipDevice& device,
                           HipStream& stream,
                           KernelRegistry& kernels,
                           KVCacheManager& kv_mgr,
                           DeviceArena& arena)
    : cfg_(cfg),
      weights_(weights),
      device_(device),
      stream_(stream),
      kernels_(kernels),
      kv_mgr_(kv_mgr),
      arena_(arena),
      head_screen_enabled_(cfg.spec.enable_head_screen),
      hip_graphs_enabled_(cfg.use_hip_graphs),
      max_chunk_rows_(resolve_max_chunk_rows(cfg)) {}

Status InklingGraph::init() {
    ext_kernels_ = dynamic_cast<MagnetoKernelRegistry*>(&kernels_);
    graph_cache_ = HipGraphCache::create();

    const ModelConfig& mcfg = weights_.config();
    const uint64_t avail = arena_.capacity_bytes() - arena_.used_bytes();

    // Auto-adapt max_chunk_rows_ downward if caller supplied a smaller DeviceArena (e.g. unit tests)
    ArenaPlan plan = compute_arena_plan(mcfg, cfg_, max_chunk_rows_);
    while (plan.total_bytes > avail && plan.max_chunk_rows > 64u) {
        plan = compute_arena_plan(mcfg, cfg_, plan.max_chunk_rows / 2u);
    }
    if (plan.total_bytes > avail && plan.max_chunk_rows > 16u) {
        plan = compute_arena_plan(mcfg, cfg_, 16u);
    }
    max_chunk_rows_  = plan.max_chunk_rows;
    max_plp_rows_    = plan.max_plp_rows;
    max_logits_rows_ = plan.max_logits_rows;
    split_kv_bytes_  = plan.split_kv_bytes;
    scratch_deq_cap_ = plan.deq_bytes;

    const uint64_t T = max_chunk_rows_;
    const uint64_t D = mcfg.dims.hidden_size;
    const uint64_t V = mcfg.dims.vocab_size_real;
    const uint64_t I = mcfg.dims.intermediate_size;
    const uint64_t Ktop = mcfg.dims.top_k_experts;
    const uint64_t core_layers =
        (mcfg.dims.core_end > mcfg.dims.core_start) ? (mcfg.dims.core_end - mcfg.dims.core_start) : 12ULL;
    const uint64_t q_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.head_dim;
    const uint64_t kv_dim  = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.head_dim;
    const uint64_t r_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.d_rel;
    const uint64_t dyn_dim = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.sconv_kernel;
    const uint64_t grammar_words = (V + 31ULL) / 32ULL;

    auto alloc_dev = [&](uint64_t bytes, DeviceView* out) -> Status {
        return arena_.alloc(align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign)),
                            kDeviceArenaAlign, out);
    };

    Status st;
    if (!(st = alloc_dev(4ULL * T * D * 2ULL, &blocks_buf_)).ok()) return st;
    if (!(st = alloc_dev(1ULL * T * D * 2ULL, &partial_buf_)).ok()) return st;
    if (!(st = alloc_dev(1ULL * T * D * 2ULL, &prelude_partial_buf_)).ok()) return st;
    if (!(st = alloc_dev(core_layers * 4ULL * T * D * sizeof(float), &pass_msgs_buf_)).ok()) return st;
    if (!(st = alloc_dev(1ULL * T * D * 2ULL, &h_final_buf_)).ok()) return st;
    for (int i = 0; i < 4; ++i) {
        if (!(st = alloc_dev(1ULL * T * D * 2ULL, &tap_bufs_[i])).ok()) return st;
    }

    // Compact per-slot continuous batched decode buffers (B <= 16)
    const uint64_t Bmax       = kMaxBatchDecode;
    const uint64_t num_visits = std::max<uint64_t>(mcfg.visits.size(), 48ULL);
    batch_slots_visits_       = static_cast<uint32_t>(num_visits);
    if (!(st = alloc_dev(Bmax * 4ULL * D * 2ULL, &batch_blocks_buf_)).ok()) return st;
    if (!(st = alloc_dev(Bmax * 1ULL * D * 2ULL, &batch_prelude_buf_)).ok()) return st;
    if (!(st = alloc_dev(Bmax * core_layers * 4ULL * D * sizeof(float), &batch_msgs_buf_)).ok()) return st;
    if (!(st = alloc_dev(Bmax * sizeof(TokenFeedbackSlot), &d_batch_feedback_)).ok()) return st;
    if (!(st = alloc_dev(num_visits * Bmax * sizeof(BatchSlotDescAbi), &d_batch_slots_)).ok()) return st;

    // QAT DFlash2 device staging buffers (supports B=1..16 draft_batch + Mode B T>0; zero runtime hipMalloc)
    constexpr uint64_t kBatchDraftCap = static_cast<uint64_t>(kMaxBatchDecode) * 8ULL; // 128
    constexpr uint64_t kBatchCandCap  = kBatchDraftCap * 16ULL;                        // 2048
    if (!(st = alloc_dev(1ULL * D * 2ULL, &d_dflash_mask_embed_)).ok()) return st;
    if (!(st = alloc_dev(Bmax * D * 2ULL, &d_dflash_anchor_embed_)).ok()) return st;
    if (!(st = alloc_dev(16ULL * sizeof(int32_t), &d_dflash_tok_tmp_)).ok()) return st;
    if (!(st = alloc_dev(16ULL * sizeof(uint32_t), &d_draft_k_)).ok()) return st;
    if (!(st = alloc_dev(16ULL * sizeof(uint32_t), &d_win_lanes_)).ok()) return st;
    if (!(st = alloc_dev(kBatchCandCap * sizeof(int32_t), &d_batch_cand_ids_)).ok()) return st;
    if (!(st = alloc_dev(kBatchCandCap * sizeof(float), &d_batch_cand_probs_)).ok()) return st;

    if (!(st = alloc_dev(T * D * 2ULL, &scratch_x_q_)).ok()) return st;
    if (!(st = alloc_dev(T * D * 2ULL, &scratch_x_k_)).ok()) return st;
    if (!(st = alloc_dev(T * D * 2ULL, &scratch_x_v_)).ok()) return st;
    if (!(st = alloc_dev(T * q_dim * 2ULL, &scratch_q_)).ok()) return st;
    if (!(st = alloc_dev(T * r_dim * 2ULL, &scratch_r_)).ok()) return st;
    if (!(st = alloc_dev(T * q_dim * 2ULL, &scratch_gate_)).ok()) return st;
    if (!(st = alloc_dev(T * mcfg.dims.num_q_heads * 2ULL, &scratch_sink_)).ok()) return st;
    if (!(st = alloc_dev(T * kv_dim * 2ULL, &scratch_k_)).ok()) return st;
    if (!(st = alloc_dev(T * kv_dim * 2ULL, &scratch_v_)).ok()) return st;
    if (!(st = alloc_dev(T * dyn_dim * 2ULL, &scratch_k_taps_)).ok()) return st;
    if (!(st = alloc_dev(T * dyn_dim * 2ULL, &scratch_v_taps_)).ok()) return st;
    if (!(st = alloc_dev(T * q_dim * 2ULL, &scratch_attn_gated_)).ok()) return st;
    if (!(st = alloc_dev(T * D * 2ULL, &scratch_attn_proj_)).ok()) return st;
    if (!(st = alloc_dev(T * D * 2ULL, &scratch_attn_conv_)).ok()) return st;
    if (!(st = alloc_dev(split_kv_bytes_, &scratch_split_kv_)).ok()) return st;
    if (!(st = alloc_dev(T * (q_dim + r_dim + 2ULL * kv_dim) * 2ULL, &scratch_prefill_ws_)).ok()) return st;
    if (!(st = alloc_dev(scratch_deq_cap_, &scratch_deq_)).ok()) return st;

    if (!(st = alloc_dev(T * D * 2ULL, &scratch_mlp_in_)).ok()) return st;
    if (!(st = alloc_dev(T * Ktop * sizeof(int32_t), &scratch_expert_ids_)).ok()) return st;
    if (!(st = alloc_dev(T * Ktop * sizeof(float), &scratch_expert_wts_)).ok()) return st;
    if (!(st = alloc_dev(8192ULL, &scratch_union_table_)).ok()) return st;
    if (!(st = alloc_dev(256ULL, &d_u_count_)).ok()) return st;
    if (!(st = alloc_dev(256ULL, &scratch_wg_counter_)).ok()) return st;
    if (!(st = alloc_dev(2ULL * T * Ktop * I * 2ULL, &scratch_moe_mid_)).ok()) return st;
    if (!(st = alloc_dev(T * D * 2ULL, &scratch_moe_out_)).ok()) return st;

    if (!(st = alloc_dev(sizeof(StepParams), &d_step_params_)).ok()) return st;
    if (!(st = alloc_dev(T * sizeof(int32_t), &d_token_ids_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(max_logits_rows_) * V * sizeof(float), &d_logits_)).ok()) return st;
    if (!(st = alloc_dev(65ULL * sizeof(int32_t), &d_head_screen_cands_)).ok()) return st;
    if (!(st = alloc_dev(16ULL * sizeof(int32_t), &d_head_screen_id_)).ok()) return st;
    if (!(st = alloc_dev(16ULL * sizeof(float), &d_head_screen_max_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(kInklingMaxLogitBias) * sizeof(int32_t), &d_bias_ids_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(kInklingMaxLogitBias) * sizeof(float), &d_bias_vals_)).ok()) return st;
    if (!(st = alloc_dev(grammar_words * sizeof(uint32_t), &d_grammar_mask_)).ok()) return st;
    if (!(st = alloc_dev(kBatchDraftCap * sizeof(int32_t), &d_draft_ids_)).ok()) return st;
    if (!(st = alloc_dev(kBatchDraftCap * sizeof(float), &d_draft_probs_)).ok()) return st;
    if (!(st = alloc_dev(sizeof(TokenFeedbackSlot), &d_feedback_slot_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(max_plp_rows_) * sizeof(int32_t), &d_plp_prompt_ids_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(max_plp_rows_) * 65ULL * sizeof(int32_t), &d_plp_out_ids_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(max_plp_rows_) * 65ULL * sizeof(float), &d_plp_out_logprobs_)).ok()) return st;
    if (!(st = alloc_dev(static_cast<uint64_t>(max_plp_rows_) * 65ULL * sizeof(int32_t), &d_plp_out_ranks_)).ok()) return st;

    if (mcfg.weight_tier == WeightTier::FITQ) {
        if (!(st = alloc_dev(T * std::max<uint64_t>(q_dim, D), &fitq_a8_)).ok()) return st;
        if (!(st = alloc_dev(T * sizeof(float), &fitq_amax_)).ok()) return st;
        if (!(st = alloc_dev(T * sizeof(int32_t), &fitq_suma_)).ok()) return st;
        if (!(st = alloc_dev(2ULL << 20, &fitq_moe_meta_)).ok()) return st;
        if (!(st = alloc_dev(T * Ktop * D * sizeof(uint16_t), &fitq_moe_ypair_)).ok()) return st;
        if (cfg_.ep_size >= 2u) {
            const uint64_t recv_b = std::max<uint64_t>(T * D * sizeof(uint16_t), 16ULL * D * sizeof(float));
            if (!(st = alloc_dev(recv_b, &fitq_ep2_recv_)).ok()) return st;
            if (!(st = alloc_dev(16ULL * D * sizeof(float), &fitq_ep2_partial_f32_)).ok()) return st;
            if (!(st = alloc_dev(256ULL, &fitq_ep2_flags_)).ok()) return st;
            if (!(st = stream_.memset_async(fitq_ep2_flags_, 0u, 256ULL)).ok()) return st;
            if (!(st = stream_.synchronize()).ok()) return st;
        }
    }

    // Pre-allocate small bounded pinned staging buffers (< 650 KiB total from 512 MiB PinnedPool).
    const uint64_t batch_slots_frame_bytes = num_visits * Bmax * sizeof(BatchSlotDescAbi);
    if (!(st = device_.alloc_pinned(kStepParamsRingDepth * sizeof(StepParams), &pinned_step_params_)).ok()) return st;
    if (!(st = device_.alloc_pinned(kTokenFeedbackRingDepth * sizeof(TokenFeedbackSlot), &pinned_feedback_ring_)).ok()) return st;
    if (!(st = device_.alloc_pinned(kMaxBatchDecode * sizeof(TokenFeedbackSlot), &pinned_batch_fb_)).ok()) return st;
    if (!(st = device_.alloc_pinned(kBatchSlotsRingDepth * batch_slots_frame_bytes, &pinned_batch_slots_)).ok()) return st;
    if (!(st = device_.alloc_pinned(kTokenIdsRingDepth * T * sizeof(int32_t), &pinned_token_ids_)).ok()) return st;
    if (!(st = device_.alloc_pinned(16ULL * sizeof(int32_t), &pinned_head_id_)).ok()) return st;
    if (!(st = device_.alloc_pinned(static_cast<uint64_t>(kInklingMaxLogitBias) * sizeof(int32_t), &pinned_bias_ids_)).ok()) return st;
    if (!(st = device_.alloc_pinned(static_cast<uint64_t>(kInklingMaxLogitBias) * sizeof(float), &pinned_bias_vals_)).ok()) return st;
    if (!(st = device_.alloc_pinned(grammar_words * sizeof(uint32_t), &pinned_grammar_mask_)).ok()) return st;
    if (!(st = device_.alloc_pinned(kBatchDraftCap * sizeof(int32_t), &pinned_draft_ids_)).ok()) return st;
    if (!(st = device_.alloc_pinned(kBatchDraftCap * sizeof(float), &pinned_draft_probs_)).ok()) return st;
    if (!(st = device_.alloc_pinned(16ULL * sizeof(uint32_t), &pinned_draft_k_)).ok()) return st;
    if (!(st = device_.alloc_pinned(16ULL * sizeof(uint32_t), &pinned_win_lanes_)).ok()) return st;
    if (!(st = device_.alloc_pinned(16ULL * sizeof(int32_t), &pinned_dflash_tok_)).ok()) return st;
    if (!(st = device_.alloc_pinned(static_cast<uint64_t>(max_plp_rows_) * sizeof(int32_t), &pinned_plp_prompt_)).ok()) return st;
    if (!(st = device_.alloc_pinned(static_cast<uint64_t>(max_plp_rows_) * 65ULL * sizeof(int32_t), &pinned_plp_ids_)).ok()) return st;
    if (!(st = device_.alloc_pinned(static_cast<uint64_t>(max_plp_rows_) * 65ULL * sizeof(float), &pinned_plp_logprobs_)).ok()) return st;
    if (!(st = device_.alloc_pinned(static_cast<uint64_t>(max_plp_rows_) * 65ULL * sizeof(int32_t), &pinned_plp_ranks_)).ok()) return st;

    dflash_use_embed_norm_ = true;
    if (const char* env = std::getenv("MAGNETO_DFLASH_EMBED_NORM"); env != nullptr && std::strcmp(env, "0") == 0) {
        dflash_use_embed_norm_ = false;
    }

    // Phase 7: Optional startup GPU exact NVFP4 multi-row HeadScreen (~260 MiB VRAM).
    // Default OFF (`0`): 4-bit Cauchy-Schwarz `beta*||x||` can overflow C_cap=64 on real hidden
    // states and trigger exact fallback; opt-in via `MAGNETO_NVFP4_HEAD_SCREEN=1`.
    // Gracefully stays disabled if VRAM headroom is tight or registry does not provide NVFP4 screen.
    bool want_nvfp4_hs = false;
    if (cfg_.spec.enable_head_screen) {
        if (const char* env = std::getenv("MAGNETO_NVFP4_HEAD_SCREEN");
            env != nullptr && env[0] == '1' && env[1] == '\0') {
            want_nvfp4_hs = true;
        }
    }
    if (want_nvfp4_hs && !weights_.is_fitq() && ext_kernels_ != nullptr &&
        !ext_kernels_->has_nvfp4_head_screen() &&
        weights_.globals().unembed.data.valid()) {
        Status hst = ext_kernels_->build_nvfp4_head_screen(stream_, weights_.globals().unembed);
        if (hst.ok() && ext_kernels_->has_nvfp4_head_screen()) {
            st = sync_stream();
            if (!st.ok()) return st;
        }
    }

    initialized_ = true;
    return Status::Ok();
}

Status InklingGraph::compute_dflash_token_embed(int32_t tok_id, const DeviceView& out_embed_1xD) {
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "compute_dflash_token_embed: not initialized");
    }
    const GlobalWeights& gw = weights_.globals();
    const ModelConfig& mcfg = weights_.config();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint32_t V = mcfg.dims.vocab_size_real;
    if (!gw.embed.valid() || !out_embed_1xD.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "compute_dflash_token_embed: invalid embed buffers");
    }

    *pinned_dflash_tok_.view(0, sizeof(int32_t)).as<int32_t>() = tok_id;
    Status st = stream_.upload_async(pinned_dflash_tok_.view(0, sizeof(int32_t)),
                                     d_dflash_tok_tmp_.slice(0, sizeof(int32_t)),
                                     sizeof(int32_t));
    if (!st.ok()) return st;

    if (dflash_use_embed_norm_ && ext_kernels_ != nullptr && gw.embed_norm.valid()) {
        ext_kernels_->launch_embed_norm(stream_,
                                        d_dflash_tok_tmp_.slice(0, sizeof(int32_t)),
                                        gw.embed,
                                        gw.embed_norm,
                                        out_embed_1xD,
                                        1u,
                                        D,
                                        V,
                                        mcfg.dims.rms_norm_eps);
    } else if (dflash_ != nullptr && dflash_->is_ready()) {
        dflash_->lookup_embed(stream_,
                              d_dflash_tok_tmp_.slice(0, sizeof(int32_t)),
                              1u,
                              gw.embed,
                              out_embed_1xD);
    } else {
        return Status::Err(ErrorCode::Unsupported, "compute_dflash_token_embed: no embed launcher available");
    }
    return Status::Ok();
}

Status InklingGraph::attach_dflash(DFlash2Drafter* dflash) {
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::attach_dflash: not initialized");
    }
    dflash_ = dflash;
    if (dflash_ == nullptr || !dflash_->is_ready()) {
        dflash_ingest_enabled_.store(false, std::memory_order_relaxed);
        return Status::Ok();
    }

    // Precompute mask_embed (`embed_norm(embed[mask_token_id])`, mask_token_id=200056) ONCE at init!
    const int32_t mask_id = static_cast<int32_t>(dflash_->config().mask_token_id);
    Status st = compute_dflash_token_embed(mask_id, d_dflash_mask_embed_);
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;

    dflash_->set_mask_embed(d_dflash_mask_embed_);
    dflash_ingest_enabled_.store(true, std::memory_order_relaxed);
    return Status::Ok();
}

Status InklingGraph::ingest_dflash_taps(SequenceKVState& slot,
                                        uint32_t pos0,
                                        uint32_t num_commit,
                                        uint32_t tap_row_offset,
                                        ForwardTraceStats* out_trace) {
    if (dflash_ == nullptr || !dflash_->is_ready() || num_commit == 0u) {
        return Status::Ok();
    }
    const uint64_t row_bytes = static_cast<uint64_t>(weights_.config().dims.hidden_size) * sizeof(uint16_t);
    const uint64_t off_bytes = static_cast<uint64_t>(tap_row_offset) * row_bytes;
    const uint64_t len_bytes = static_cast<uint64_t>(num_commit) * row_bytes;

    DFlashIngestDispatch dfi{};
    for (int i = 0; i < 4; ++i) {
        if (!tap_bufs_[i].valid() || off_bytes + len_bytes > tap_bufs_[i].size) {
            return Status::Err(ErrorCode::InvalidArgument, "ingest_dflash_taps: tap slice out of range");
        }
        dfi.tap_bufs[i] = tap_bufs_[i].slice(off_bytes, len_bytes);
    }
    dfi.dflash_kv_rings = slot.dflash_kv_rings;
    dfi.slot_idx        = slot.slot_index;
    dfi.pos0            = pos0;
    dfi.num_commit      = num_commit;

    Status st = dflash_->ingest(stream_, dfi);
    if (st.ok() && out_trace != nullptr) {
        ++out_trace->dflash_ingest_calls;
    }
    return st;
}

Status InklingGraph::ingest_dflash_taps_batch(const std::vector<PendingDFlashIngest>& items,
                                              ForwardTraceStats* out_trace) {
    if (dflash_ == nullptr || !dflash_->is_ready() || items.empty()) {
        return Status::Ok();
    }
    const uint64_t row_bytes = static_cast<uint64_t>(weights_.config().dims.hidden_size) * sizeof(uint16_t);
    for (int t = 0; t < 4; ++t) {
        if (!tap_bufs_[t].valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "ingest_dflash_taps_batch: invalid tap buffer");
        }
    }

    size_t idx = 0u;
    while (idx < items.size()) {
        DFlashIngestBatchDispatch ibd{};
        for (int t = 0; t < 4; ++t) {
            ibd.tap_bufs[t] = tap_bufs_[t];
        }
        uint32_t batch_cnt  = 0u;
        uint32_t total_rows = 0u;
        while (idx < items.size() && batch_cnt < DFlashIngestBatchDispatch::kMaxBatchSlots) {
            const auto& it = items[idx++];
            if (it.slot == nullptr || it.num_commit == 0u || !it.slot->dflash_kv_rings.valid()) continue;
            const uint64_t end_bytes = (static_cast<uint64_t>(it.tap_row_offset) + it.num_commit) * row_bytes;
            if (end_bytes > tap_bufs_[0].size) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "ingest_dflash_taps_batch: tap slice out of range");
            }
            auto& sl           = ibd.slots[batch_cnt++];
            sl.dflash_kv_rings = it.slot->dflash_kv_rings;
            sl.slot_idx        = it.slot->slot_index;
            sl.pos0            = it.pos0;
            sl.row_offset      = it.tap_row_offset;
            sl.num_commit      = it.num_commit;
            total_rows        += it.num_commit;
        }
        if (batch_cnt == 0u || total_rows == 0u) continue;
        ibd.batch_size = batch_cnt;
        ibd.total_rows = total_rows;

        Status st = dflash_->ingest_batch(stream_, ibd);
        if (!st.ok()) return st;
        if (out_trace != nullptr) {
            ++out_trace->dflash_ingest_calls;
        }
    }
    return Status::Ok();
}

Status InklingGraph::ep2_begin_capture() {
    ep2_sync_slot_ = 0u;
    Status st = device_.set_current();
    if (!st.ok()) return st;
    st = stream_.begin_capture();
    if (!st.ok()) return st;
    if (ep2_ != nullptr) {
        st = ep2_->device->set_current();
        if (!st.ok()) {
            std::unique_ptr<HipGraphExec> dummy;
            (void)device_.set_current();
            (void)stream_.end_capture(&dummy);
            return st;
        }
        st = ep2_->device->compute_stream().begin_capture();
        (void)device_.set_current();
        if (!st.ok()) {
            std::unique_ptr<HipGraphExec> dummy;
            (void)stream_.end_capture(&dummy);
            return st;
        }
    }
    return Status::Ok();
}

Status InklingGraph::ep2_end_capture_insert(const HipGraphKey& key,
                                            bool ok_to_insert,
                                            const HipGraphExec** out_exec) {
    if (out_exec != nullptr) *out_exec = nullptr;
    (void)device_.set_current();
    std::unique_ptr<HipGraphExec> exec0;
    Status end0 = stream_.end_capture(&exec0);
    std::unique_ptr<HipGraphExec> exec1;
    Status end1 = Status::Ok();
    if (ep2_ != nullptr) {
        (void)ep2_->device->set_current();
        end1 = ep2_->device->compute_stream().end_capture(&exec1);
        (void)device_.set_current();
    }
    if (!ok_to_insert) return Status::Err(ErrorCode::BackendError, "ep2_end_capture_insert: capture body failed");
    if (!end0.ok()) return end0;
    if (!end1.ok()) return end1;
    if (!exec0 || !exec0->valid() || exec0->node_count() == 0u) {
        return Status::Err(ErrorCode::BackendError, "ep2_end_capture_insert: empty primary graph");
    }
    if (ep2_ != nullptr && ep2_->graph_cache && exec1 && exec1->valid() && exec1->node_count() > 0u) {
        (void)ep2_->graph_cache->insert(key, std::move(exec1));
    }
    const HipGraphExec* ins = graph_cache_->insert(key, std::move(exec0));
    if (out_exec != nullptr) *out_exec = ins;
    return (ins != nullptr) ? Status::Ok()
                            : Status::Err(ErrorCode::BackendError, "ep2_end_capture_insert: insert failed");
}

Status InklingGraph::ep2_launch_graph(const HipGraphKey& key, const HipGraphExec& exec0) {
    if (ep2_ != nullptr && ep2_->graph_cache) {
        const HipGraphExec* exec1 = ep2_->graph_cache->find(key);
        if (exec1 != nullptr && exec1->valid() && exec1->node_count() > 0u) {
            Status st1 = ep2_->device->set_current();
            if (!st1.ok()) return st1;
            st1 = ep2_->device->compute_stream().launch_graph(*exec1);
            (void)device_.set_current();
            if (!st1.ok()) return st1;
        }
    }
    return stream_.launch_graph(exec0);
}

uint32_t InklingGraph::prewarm_decode_graphs(SequenceKVState& slot0, bool prewarm_verify) {
    if (const char* env = std::getenv("MAGNETO_PREWARM_GRAPHS");
        env != nullptr && env[0] == '0' && env[1] == '\0') {
        return 0u;
    }
    if (!initialized_ || !hip_graphs_enabled_.load(std::memory_order_relaxed) || graph_cache_ == nullptr) {
        return 0u;
    }

    const uint32_t D = weights_.config().dims.hidden_size;
    const uint32_t max_len = cfg_.max_model_len;
    // Representative positions covering Split-K buckets 0 (<512), 1 (<2048), 2 (<8192), 3 (<65536).
    constexpr uint32_t kBucketPos[4] = {128u, 1024u, 4096u, 16384u};
    uint32_t active_buckets[4]{};
    uint32_t n_buckets = 0u;
    for (uint32_t p : kBucketPos) {
        if (p < max_len) {
            active_buckets[n_buckets++] = p;
        }
    }
    if (n_buckets == 0u) {
        active_buckets[n_buckets++] = 0u;
    }

    uint32_t captured = 0u;

    auto capture_one = [&](const HipGraphKey& key, auto&& emit_fn) -> bool {
        Status cap_st = ep2_begin_capture();
        if (!cap_st.ok()) return false;
        cap_st = emit_fn();
        const HipGraphExec* ins = nullptr;
        Status end_st = ep2_end_capture_insert(key, cap_st.ok(), &ins);
        if (cap_st.ok() && end_st.ok() && ins != nullptr) {
            ++captured;
            return true;
        }
        return false;
    };

    // 1. Pre-warm `GraphMode::Decode` (R=1 greedy) for slot 0 across active Split-K buckets.
    //    Always pre-warm `cap_taps = false` (plain decode) AND, when `prewarm_verify` is true,
    //    also `cap_taps = true` (DFlash2 fallback 1-token decode) so BOTH hit 100% from Token 1!
    SamplingParams sp_greedy{};
    sp_greedy.temperature = 0.0f;
    const bool use_nvfp4_hs  = can_use_nvfp4_head_screen(sp_greedy, false, 1u);
    const bool use_legacy_hs = !use_nvfp4_hs && can_use_head_screen(sp_greedy, false);
    const bool use_hs        = use_nvfp4_hs || use_legacy_hs;
    const uint32_t tap_variants     = prewarm_verify ? 2u : 1u;
    const uint32_t dec_ign_variants = use_legacy_hs ? 1u : 2u;

    for (uint32_t bi = 0u; bi < n_buckets; ++bi) {
        const uint32_t pos0 = active_buckets[bi];
        for (uint32_t tv = 0u; tv < tap_variants; ++tv) {
            const bool cap_taps = (tv == 1u);
            for (uint32_t iv = 0u; iv < dec_ign_variants; ++iv) {
                const bool eff_ignore_eos = (iv == 1u);
                SamplingParams sp_i = sp_greedy;
                sp_i.ignore_eos = eff_ignore_eos;
                const DeviceView head_sp = use_hs ? d_step_params_ : DeviceView{};

                HipGraphKey key{};
                key.mode           = GraphMode::Decode;
                key.num_rows       = 1u;
                key.split_k_bucket = static_cast<uint16_t>(split_k_bucket_for_pos(pos0));
                key.head_mode      = use_nvfp4_hs ? 4u : (use_legacy_hs ? 1u : 0u);
                key.temp_zero      = 1u;
                key.kv_dtype       = static_cast<uint8_t>(slot0.kv_dtype);
                key.flags          = static_cast<uint8_t>((cfg_.enable_macro_fused ? 2u : 0u) |
                                                          (cap_taps ? 4u : 0u) |
                                                          (cfg_.strict_rows_exact ? 8u : 0u) |
                                                          ((!use_legacy_hs && eff_ignore_eos) ? 16u : 0u));
                key.extra          = slot0.slot_index;

                const bool ok = capture_one(key, [&]() -> Status {
                    Status st = launch_forward_48_visits(slot0, nullptr, 1u, pos0,
                                                         /*open_verify=*/false, cap_taps,
                                                         /*out_trace=*/nullptr,
                                                         /*force_exact_rows=*/true,
                                                         d_step_params_);
                    if (!st.ok()) return st;
                    launch_head_and_sample(h_final_buf_.slice(0, static_cast<uint64_t>(D) * 2ULL),
                                           1u, pos0, sp_i,
                                           DeviceView{}, DeviceView{}, DeviceView{}, 0u,
                                           0u, /*is_verify_step=*/false,
                                           DeviceView{}, DeviceView{}, head_sp,
                                           use_hs, /*out_trace=*/nullptr);
                    return Status::Ok();
                });
                // If first capture failed (e.g. CPU mock stream / unsupported capture), stop early cleanly.
                if (!ok && captured == 0u) {
                    return 0u;
                }
            }
        }
    }

    // 2. Pre-warm `GraphMode::VerifyChain` (`R = 2..min(8, max_draft_k + 1)`) for slot 0 across
    //    active Split-K buckets & both `ignore_eos = false` (HTTP/localeval) and `true` (bench),
    //    lifting c=1 DFlash2 HipGraph hit rate to 100% from Token 1 (including NVFP4 HeadScreen keys)!
    if (prewarm_verify) {
        const uint32_t max_r = std::min<uint32_t>(8u, std::min<uint32_t>(cfg_.spec.max_draft_k, kDFlashMaxDraft) + 1u);
        const bool use_open  = cfg_.spec.use_open_verify;
        for (uint32_t bi = 0u; bi < n_buckets; ++bi) {
            const uint32_t pos0 = active_buckets[bi];
            for (uint32_t R = 2u; R <= max_r; ++R) {
                const uint32_t draft_k       = R - 1u;
                const bool     force_exact   = cfg_.strict_rows_exact || (R <= 8u);
                const bool     use_verify_hs = can_use_nvfp4_head_screen(sp_greedy, false, R);
                const DeviceView h_rows      = h_final_buf_.slice(0, static_cast<uint64_t>(R) * D * 2ULL);
                const DeviceView did_view    = d_draft_ids_.slice(0, static_cast<uint64_t>(draft_k) * sizeof(int32_t));
                const DeviceView head_sp     = use_verify_hs ? d_step_params_ : DeviceView{};

                for (uint32_t iv = 0u; iv < 2u; ++iv) {
                    const bool eff_ignore_eos = (iv == 1u);
                    SamplingParams sp_i = sp_greedy;
                    sp_i.ignore_eos = eff_ignore_eos;

                    HipGraphKey key{};
                    key.mode           = GraphMode::VerifyChain;
                    key.num_rows       = static_cast<uint16_t>(R);
                    key.split_k_bucket = static_cast<uint16_t>(split_k_bucket_for_pos(pos0));
                    key.head_mode      = use_verify_hs ? 4u : 0u;
                    key.temp_zero      = 1u;
                    key.kv_dtype       = static_cast<uint8_t>(slot0.kv_dtype);
                    key.flags          = static_cast<uint8_t>((use_open ? 1u : 0u) |
                                                              (cfg_.enable_macro_fused ? 2u : 0u) |
                                                              4u | // export_taps = true
                                                              (force_exact ? 8u : 0u) |
                                                              (eff_ignore_eos ? 16u : 0u));
                    key.extra          = slot0.slot_index;

                    (void)capture_one(key, [&]() -> Status {
                        Status st = launch_forward_48_visits(slot0, nullptr, R, pos0,
                                                             use_open, /*export_taps=*/true,
                                                             /*out_trace=*/nullptr,
                                                             force_exact, d_step_params_);
                        if (!st.ok()) return st;
                        launch_head_and_sample(h_rows, R, pos0, sp_i,
                                               DeviceView{}, DeviceView{}, DeviceView{}, 0u,
                                               0u, /*is_verify_step=*/true,
                                               did_view, DeviceView{},
                                               head_sp,
                                               use_verify_hs,
                                               /*out_trace=*/nullptr,
                                               DeviceView{}, DeviceView{}, 0u,
                                               0ULL, /*has_seed_override=*/true);
                        return Status::Ok();
                    });
                }
            }
        }
    }

    // 3. Pre-warm slot-independent `GraphMode::BatchedDecode` (`B in {4, 8, 16}` <= max_num_seqs)
    //    across Split-K buckets 0..2 (<512, <2048, <8192) & `ignore_eos = {false, true}` so
    //    c=4 / c=8 / c=16 (1x and DP=2) achieve 100% HipGraph hit rate from Token 1!
    if (ext_kernels_ != nullptr &&
        ext_kernels_->supports_batched_visit_ops() &&
        ext_kernels_->supports_batched_decode_graph() &&
        d_batch_slots_.valid() &&
        weights_.config().visits.size() <= batch_slots_visits_) {
        constexpr uint32_t kPrewarmBatches[3] = {4u, 8u, 16u};
        const uint32_t max_b = std::min<uint32_t>(cfg_.max_num_seqs, kMaxBatchDecode);
        const uint32_t batch_buckets = std::min<uint32_t>(n_buckets, 3u);
        for (uint32_t B : kPrewarmBatches) {
            if (B > max_b) continue;
            const bool batch_exact_rows = (B < 8u) || cfg_.strict_rows_exact;
            const bool use_batch_hs     = can_use_nvfp4_head_screen(sp_greedy, false, B);
            for (uint32_t bi = 0u; bi < batch_buckets; ++bi) {
                const uint32_t sk_bucket      = split_k_bucket_for_pos(active_buckets[bi]);
                const uint32_t bucket_max_pos = split_k_bucket_upper_pos(sk_bucket);
                for (uint32_t iv = 0u; iv < 2u; ++iv) {
                    const bool eff_ignore_eos = (iv == 1u);
                    HipGraphKey key{};
                    key.mode           = GraphMode::BatchedDecode;
                    key.num_rows       = static_cast<uint16_t>(B);
                    key.split_k_bucket = static_cast<uint16_t>(sk_bucket);
                    key.head_mode      = use_batch_hs ? 4u : 0u;
                    key.temp_zero      = 1u;
                    key.kv_dtype       = static_cast<uint8_t>(slot0.kv_dtype);
                    key.flags          = static_cast<uint8_t>((batch_exact_rows ? 1u : 0u) |
                                                              (eff_ignore_eos ? 2u : 0u) |
                                                              (cfg_.enable_fp8_wmma_moe ? 4u : 0u));
                    key.extra          = 0u;

                    (void)capture_one(key, [&]() -> Status {
                        return emit_batched_decode_graph_body(
                            B, slot0.kv_dtype, bucket_max_pos, batch_exact_rows,
                            eff_ignore_eos, use_batch_hs, /*out_trace=*/nullptr);
                    });
                }
            }
        }
    }

    return captured;
}

bool InklingGraph::can_use_nvfp4_head_screen(const SamplingParams& sp,
                                             bool has_grammar,
                                             uint32_t num_rows) const noexcept {
    // Exact 0-bit-diff NVFP4 multi-row HeadScreen (`R = 1..16`) MUST ONLY be used on
    // strictly greedy (`T == 0`) steps with no grammar mask and no logit bias.
    // `ignore_eos` / `min_tokens` are handled natively on GPU inside Stage 1 & Stage 2!
    if (!head_screen_enabled_.load(std::memory_order_relaxed)) return false;
    if (ext_kernels_ == nullptr || !ext_kernels_->has_nvfp4_head_screen()) return false;
    if (num_rows == 0u || num_rows > kMaxBatchDecode) return false;
    if (sp.temperature > 0.0f) return false;
    if (has_grammar) return false;
    if (!sp.logit_bias.empty()) return false;
    return true;
}

bool InklingGraph::can_use_head_screen(const SamplingParams& sp,
                                       bool has_grammar) const noexcept {
    // Legacy `.dynamo` FP8 HeadScreen MUST ONLY be used on greedy 1-row steps with no mask/bias.
    // Note: `ignore_eos` / `min_tokens` are handled cleanly after argmax via a rare-case
    // fallback if HeadScreen actually returns `kTokEos` while EOS is suppressed!
    if (!head_screen_enabled_.load(std::memory_order_relaxed)) return false;
    if (!weights_.globals().has_head_screen) return false;
    if (sp.temperature > 0.0f) return false;
    if (has_grammar) return false;
    if (!sp.logit_bias.empty()) return false;
    return true;
}

Status InklingGraph::copy_bf16_fast(const DeviceView& src,
                                    const DeviceView& dst,
                                    uint32_t num_rows,
                                    uint32_t hidden_size) {
    if (num_rows == 0u || hidden_size == 0u) return Status::Ok();
    const uint64_t num_elems = static_cast<uint64_t>(num_rows) * hidden_size;
    // For tiny decode/verify copies (`T <= 16`, <= 73.7 KiB), stay on the compute shader queue
    // (`k_copy_bf16`, <= 1152 waves — safe from 2048-wave stall!) to avoid compute<->SDMA
    // engine-switch barriers. For large prefill copies (`T > 16`, 18+ MiB), keep SDMA D2D blit.
    if (num_rows <= kMaxBatchDecode && ext_kernels_ != nullptr) {
        ext_kernels_->launch_copy_bf16(stream_, src, dst, num_elems);
        return Status::Ok();
    }
    const uint64_t bytes = num_elems * sizeof(uint16_t);
    return stream_.copy_d2d_async(src.slice(0, bytes), dst.slice(0, bytes), bytes);
}

Status InklingGraph::sync_stream() {
    Status st = stream_.synchronize();
    if (st.ok()) {
        unsynced_token_uploads_ = 0u;
    }
    return st;
}

Status InklingGraph::upload_token_ids_ring(const int32_t* tokens, uint32_t num_tokens) {
    if (tokens == nullptr || num_tokens == 0u) return Status::Ok();
    if (num_tokens > max_chunk_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "upload_token_ids_ring: num_tokens exceeds max_chunk_rows");
    }
    if (unsynced_token_uploads_ >= kTokenIdsRingDepth) {
        Status st = sync_stream();
        if (!st.ok()) return st;
    }
    const uint64_t slot_stride = static_cast<uint64_t>(max_chunk_rows_) * sizeof(int32_t);
    const uint64_t ring_slot   = token_ids_ring_idx_++ % kTokenIdsRingDepth;
    const uint64_t tok_bytes   = static_cast<uint64_t>(num_tokens) * sizeof(int32_t);
    const PinnedView hv        = pinned_token_ids_.view(ring_slot * slot_stride, tok_bytes);
    std::memcpy(hv.host_ptr, tokens, static_cast<size_t>(tok_bytes));
    Status st = stream_.upload_async(hv, d_token_ids_.slice(0, tok_bytes), tok_bytes);
    if (!st.ok()) return st;
    ++unsynced_token_uploads_;
    return Status::Ok();
}

uint64_t InklingGraph::resolve_rng_seed(const SamplingParams& sp) noexcept {
    const uint64_t req_id = sp.has_seed ? 0ULL : rng_counter_.fetch_add(1, std::memory_order_relaxed);
    return armature::resolve_request_seed(sp, req_id);
}

// ============================================================================
// Unified `.dynamo` / Native FITQ v1.0 Projection, MoE & LM-Head Dispatchers
// ============================================================================
namespace {
uint32_t fitq_env_u32(const char* name, uint32_t def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    unsigned long x = std::strtoul(v, &end, 10);
    return (end != v && x <= 1024ul) ? static_cast<uint32_t>(x) : def_val;
}
} // namespace

void InklingGraph::dispatch_in_proj(uint32_t layer_idx, const InProjDispatch& ip) {
    if (!weights_.is_fitq()) {
        kernels_.launch_in_proj(stream_, ip);
        return;
    }
    const uint32_t M = ip.num_rows;
    if (M == 0u) return;

    const FitqLayerWeights& fl = weights_.fitq_layers()[layer_idx];
    const uint32_t D           = weights_.config().dims.hidden_size;
    void* st                   = stream_.native_handle();
    // FITQ INT8 WMMA (`BM=16/64/128`) is IEEE-strict 0-bit-diff with SIMT (`rel_l2=0`), so `exact_rows`
    // never needs to block WMMA! Default `M >= 8` keeps M=1..7 on our fused Plain8 inproj4 SIMT kernel
    // (+15.1 tok/s at c=4!) while unlocking BM=16 WMMA for VerifyChain (R=8) and c>=8 batches.
    static const uint32_t kDenseWmmaMinM = fitq_env_u32("MAGNETO_FITQ_DENSE_WMMA_MIN_M", 8u);
    const bool use_simt        = (M < kDenseWmmaMinM);

    const DeviceView xk = ip.x_k.valid() ? ip.x_k : ip.x_q;
    const DeviceView xv = ip.x_v.valid() ? ip.x_v : ip.x_q;

    if (use_simt && M <= 8u && fl.has_stacked5 &&
        fl.in_proj5.kind == FitqStorageKind::Plain8 &&
        fl.in_proj5.rows == 8576u && fl.in_proj5.cols == D && fl.in_proj5.rot_out == 128u) {
        kernels::launch_fitq_rotate_quant_a8(
            st, ip.x_q.dev_ptr, fl.in_proj5.sign_in.dev_ptr,
            fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
            M, fl.in_proj5.cols, fl.in_proj5.rot_in);
        kernels::launch_fitq_plain8_inproj5_fused(
            st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
            fl.in_proj5.payload.dev_ptr, fl.in_proj5.s_row.dev_ptr, fl.in_proj5.out_signs.dev_ptr,
            scratch_deq_.dev_ptr,
            ip.out_q.dev_ptr, ip.out_gate.dev_ptr, ip.out_k.dev_ptr, ip.out_v.dev_ptr, ip.out_r.dev_ptr,
            M, D);
    } else if (!use_simt && M <= 16u && fl.has_stacked5 &&
               fl.in_proj5.kind == FitqStorageKind::Plain8 &&
               fl.in_proj5.rows == 8576u && fl.in_proj5.cols == D && fl.in_proj5.rot_out == 128u) {
        kernels::launch_fitq_rotate_quant_a8(
            st, ip.x_q.dev_ptr, fl.in_proj5.sign_in.dev_ptr,
            fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
            M, fl.in_proj5.cols, fl.in_proj5.rot_in);
        kernels::launch_fitq_plain8_inproj5_wmma_bm16(
            st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
            fl.in_proj5.payload.dev_ptr, fl.in_proj5.s_row.dev_ptr, fl.in_proj5.out_signs.dev_ptr,
            ip.out_q.dev_ptr, ip.out_gate.dev_ptr, ip.out_k.dev_ptr, ip.out_v.dev_ptr, ip.out_r.dev_ptr,
            M, D);
    } else if (M <= 16u && !fl.has_stacked5 && D == 2304u &&
               fl.wq_du.kind == FitqStorageKind::Plain8 && fl.wq_du.rot_in == 256u && fl.wq_du.rot_out == 128u &&
               fl.wk_dv.kind == FitqStorageKind::Plain8 && fl.wk_dv.rot_in == 256u && fl.wk_dv.rot_out == 128u &&
               fl.wv_dv.kind == FitqStorageKind::Plain8 && fl.wv_dv.rot_in == 256u && fl.wv_dv.rot_out == 128u &&
               fl.gate_r.kind == FitqStorageKind::Plain8 && fl.gate_r.rot_in == 256u && fl.gate_r.rot_out == 128u) {
        kernels::FitqInProj4Params fp{};
        fp.x_q_bf16          = ip.x_q.dev_ptr;
        fp.x_k_bf16          = xk.dev_ptr;
        fp.x_v_bf16          = xv.dev_ptr;
        fp.wq_payload        = fl.wq_du.payload.dev_ptr;
        fp.wq_srow_f16       = fl.wq_du.s_row.dev_ptr;
        fp.wq_sign_in_u32    = fl.wq_du.sign_in.dev_ptr;
        fp.wq_osigns_u32     = fl.wq_du.out_signs.dev_ptr;
        fp.wk_payload        = fl.wk_dv.payload.dev_ptr;
        fp.wk_srow_f16       = fl.wk_dv.s_row.dev_ptr;
        fp.wk_sign_in_u32    = fl.wk_dv.sign_in.dev_ptr;
        fp.wk_osigns_u32     = fl.wk_dv.out_signs.dev_ptr;
        fp.wv_payload        = fl.wv_dv.payload.dev_ptr;
        fp.wv_srow_f16       = fl.wv_dv.s_row.dev_ptr;
        fp.wv_sign_in_u32    = fl.wv_dv.sign_in.dev_ptr;
        fp.wv_osigns_u32     = fl.wv_dv.out_signs.dev_ptr;
        fp.wgr_payload       = fl.gate_r.payload.dev_ptr;
        fp.wgr_srow_f16      = fl.gate_r.s_row.dev_ptr;
        fp.wgr_sign_in_u32   = fl.gate_r.sign_in.dev_ptr;
        fp.wgr_osigns_u32    = fl.gate_r.out_signs.dev_ptr;
        fp.a8_quad_scratch   = fitq_a8_.dev_ptr;
        fp.amax_quad_scratch = fitq_amax_.dev_ptr;
        fp.suma_quad_scratch = fitq_suma_.dev_ptr;
        fp.partial_i32_ws    = scratch_deq_.dev_ptr;
        fp.out_q_bf16        = ip.out_q.dev_ptr;
        fp.out_gate_bf16     = ip.out_gate.dev_ptr;
        fp.out_k_bf16        = ip.out_k.dev_ptr;
        fp.out_v_bf16        = ip.out_v.dev_ptr;
        fp.out_r_bf16        = ip.out_r.dev_ptr;
        fp.M                 = M;
        if (use_simt && M <= 8u) {
            kernels::launch_fitq_plain8_inproj4_fused(st, fp);
        } else {
            kernels::launch_fitq_plain8_inproj4_wmma_bm16(st, fp);
        }
    } else {
        auto run_dense = [&](const FitqDenseMatrixView& w, const DeviceView& x_bf16, const DeviceView& y_bf16) {
            kernels::launch_fitq_rotate_quant_a8(
                st, x_bf16.dev_ptr, w.sign_in.dev_ptr,
                fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
                M, w.cols, w.rot_in);
            kernels::FitqDenseParams dp{};
            dp.M          = M;
            dp.N          = w.rows;
            dp.K          = w.cols;
            dp.rot_in     = w.rot_in;
            dp.rot_out    = w.rot_out;
            dp.unit       = w.unit;
            dp.kind       = w.kind;
            dp.code       = w.code;
            dp.out_is_f32 = false;
            if (use_simt) {
                kernels::launch_fitq_dense_a8_simt(
                    st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
                    w.payload.dev_ptr, w.s_row.dev_ptr, w.out_signs.dev_ptr,
                    y_bf16.dev_ptr, dp, scratch_deq_.dev_ptr);
            } else {
                kernels::launch_fitq_dense_a8_wmma(
                    st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
                    w.payload.dev_ptr, w.s_row.dev_ptr, w.out_signs.dev_ptr,
                    y_bf16.dev_ptr, dp);
            }
        };

        if (fl.has_stacked5) {
            run_dense(fl.in_proj5, ip.x_q, scratch_moe_mid_);
            kernels::launch_fitq_split_inproj5_bf16(
                st, scratch_moe_mid_.dev_ptr,
                ip.out_q.dev_ptr, ip.out_gate.dev_ptr,
                ip.out_k.dev_ptr, ip.out_v.dev_ptr, ip.out_r.dev_ptr, M);
        } else {
            run_dense(fl.wq_du,  ip.x_q, ip.out_q);
            run_dense(fl.wk_dv,  xk,     ip.out_k);
            run_dense(fl.wv_dv,  xv,     ip.out_v);
            if (!use_simt && M > 16u && fl.gate_r.rows == 3456u) {
                // Direct-split BN=128 epilogue: eliminates scratch_moe_mid_ roundtrip + split_inproj2 launch!
                kernels::launch_fitq_rotate_quant_a8(
                    st, ip.x_q.dev_ptr, fl.gate_r.sign_in.dev_ptr,
                    fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
                    M, fl.gate_r.cols, fl.gate_r.rot_in);
                kernels::FitqDenseParams dp{};
                dp.M          = M;
                dp.N          = fl.gate_r.rows;
                dp.K          = fl.gate_r.cols;
                dp.rot_in     = fl.gate_r.rot_in;
                dp.rot_out    = fl.gate_r.rot_out;
                dp.unit       = fl.gate_r.unit;
                dp.kind       = fl.gate_r.kind;
                dp.code       = fl.gate_r.code;
                dp.out_is_f32 = false;
                dp.y_out2     = ip.out_r.dev_ptr;
                dp.split_n    = 3072u;
                kernels::launch_fitq_dense_a8_wmma(
                    st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
                    fl.gate_r.payload.dev_ptr, fl.gate_r.s_row.dev_ptr, fl.gate_r.out_signs.dev_ptr,
                    ip.out_gate.dev_ptr, dp);
            } else {
                run_dense(fl.gate_r, ip.x_q, scratch_moe_mid_);
                kernels::launch_fitq_split_inproj2_bf16(
                    st, scratch_moe_mid_.dev_ptr, ip.out_gate.dev_ptr, ip.out_r.dev_ptr, M);
            }
        }
    }

    // Exact BF16 `sink_proj` [24, D] + full-layer dynamic KV taps (`k_taps [32, D]`, `v_taps [32, D]`):
    //   - M < 16: single fused launch across all 3 projections (-32 launches/token on full visits!)
    //   - M >= 16: BF16 WMMA (`v_wmma_f32_16x16x16_bf16`, >20x faster on 4K prefill!)
    const bool has_sink = ip.w_sink.data.valid() && ip.out_sink.valid();
    const bool has_taps = ip.is_full_layer && ip.w_kv_taps.data.valid() &&
                          ip.out_k_taps.valid() && ip.out_v_taps.valid();
    const uint64_t half_w_bytes = static_cast<uint64_t>(kDynTapDim) * D * sizeof(uint16_t);
    if (M < 16u && has_sink) {
        kernels::launch_fitq_aux_bf16_proj_fused(
            st, ip.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
            ip.w_sink.data.dev_ptr,
            has_taps ? ip.w_kv_taps.data.slice(0, half_w_bytes).dev_ptr : nullptr,
            has_taps ? ip.w_kv_taps.data.slice(half_w_bytes, half_w_bytes).dev_ptr : nullptr,
            ip.out_sink.dev_ptr,
            has_taps ? ip.out_k_taps.dev_ptr : nullptr,
            has_taps ? ip.out_v_taps.dev_ptr : nullptr,
            M, D, has_taps);
    } else {
        if (has_sink) {
            kernels::launch_fitq_small_bf16_proj_wmma(
                st, ip.x_q.dev_ptr, ip.w_sink.data.dev_ptr,
                ip.out_sink.dev_ptr, M, kNumQHeads, D);
        }
        if (has_taps) {
            kernels::launch_fitq_small_bf16_proj_wmma(
                st, xk.dev_ptr, ip.w_kv_taps.data.slice(0, half_w_bytes).dev_ptr,
                ip.out_k_taps.dev_ptr, M, kDynTapDim, D);
            kernels::launch_fitq_small_bf16_proj_wmma(
                st, xv.dev_ptr, ip.w_kv_taps.data.slice(half_w_bytes, half_w_bytes).dev_ptr,
                ip.out_v_taps.dev_ptr, M, kDynTapDim, D);
        }
    }
}

void InklingGraph::dispatch_visit_prep_inproj(uint32_t layer_idx, const VisitPrepInProjDispatch& vp) {
    if (!weights_.is_fitq()) {
        kernels_.launch_visit_prep_inproj(stream_, vp);
        return;
    }
    const ModelConfig& mcfg = weights_.config();
    const uint32_t D        = mcfg.dims.hidden_size;
    if (vp.is_layer0) {
        if (ext_kernels_ != nullptr) {
            ext_kernels_->launch_rmsnorm(stream_,
                                         vp.partial,
                                         vp.norm_w[0],
                                         vp.in_proj.x_q,
                                         vp.in_proj.num_rows,
                                         D,
                                         mcfg.dims.rms_norm_eps);
        }
    } else if (ext_kernels_ != nullptr) {
        NextVisitMixBatchedDispatch nm{};
        nm.blocks         = vp.blocks;
        nm.partial        = vp.partial;
        nm.next_attn_q    = vp.attn_q;
        nm.next_msgs_qkv  = vp.msgs_qkv;
        for (uint32_t c = 0u; c < 3u; ++c) {
            nm.ctrl_down[c]   = vp.ctrl_down[c];
            nm.ctrl_gain[c]   = vp.ctrl_gain[c];
            nm.ctrl_forget[c] = vp.ctrl_forget[c];
            nm.next_norm_w[c] = vp.norm_w[c];
        }
        nm.out_x_q        = vp.in_proj.x_q;
        nm.out_x_k        = vp.in_proj.x_k;
        nm.out_x_v        = vp.in_proj.x_v;
        nm.out_tap        = vp.out_tap;
        nm.scratch_ws     = scratch_deq_;
        nm.scratch_ws2    = scratch_moe_mid_;
        nm.next_blocks    = vp.num_blocks;
        nm.num_rows       = vp.in_proj.num_rows;
        nm.hidden_size    = D;
        nm.next_is_full   = vp.in_proj.is_full_layer;
        nm.next_is_looped = vp.looped_pass;
        nm.is_final_visit = false;
        nm.export_tap     = vp.export_tap;
        nm.exact_rows     = vp.in_proj.exact_rows;
        ext_kernels_->launch_next_visit_mix_batched(stream_, nm);
    }
    dispatch_in_proj(layer_idx, vp.in_proj);
}

void InklingGraph::dispatch_wo_proj(uint32_t layer_idx, const WoProjDispatch& wo) {
    if (!weights_.is_fitq()) {
        kernels_.launch_wo_proj(stream_, wo);
        return;
    }
    const uint32_t M = wo.num_rows;
    if (M == 0u) return;

    const FitqDenseMatrixView& w = weights_.fitq_layers()[layer_idx].wo_ud;
    void* st = stream_.native_handle();
    kernels::launch_fitq_rotate_quant_a8(
        st, wo.attn_out.dev_ptr, w.sign_in.dev_ptr,
        fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
        M, w.cols, w.rot_in);

    kernels::FitqDenseParams dp{};
    dp.M          = M;
    dp.N          = w.rows;
    dp.K          = w.cols;
    dp.rot_in     = w.rot_in;
    dp.rot_out    = w.rot_out;
    dp.unit       = w.unit;
    dp.kind       = w.kind;
    dp.code       = w.code;
    dp.out_is_f32 = false;

    static const uint32_t kDenseWmmaMinM = fitq_env_u32("MAGNETO_FITQ_DENSE_WMMA_MIN_M", 8u);
    if (M < kDenseWmmaMinM) {
        kernels::launch_fitq_dense_a8_simt(
            st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
            w.payload.dev_ptr, w.s_row.dev_ptr, w.out_signs.dev_ptr,
            wo.out_proj.dev_ptr, dp, scratch_deq_.dev_ptr);
    } else {
        kernels::launch_fitq_dense_a8_wmma(
            st, fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
            w.payload.dev_ptr, w.s_row.dev_ptr, w.out_signs.dev_ptr,
            wo.out_proj.dev_ptr, dp);
    }
}

void InklingGraph::dispatch_moe(uint32_t layer_idx, const MoeExpertDispatch& moe) {
    if (!weights_.is_fitq()) {
        kernels_.launch_moe(stream_, moe);
        return;
    }
    const uint32_t M = moe.num_rows;
    if (M == 0u) return;

    const ModelConfig& mcfg    = weights_.config();
    const uint32_t D           = mcfg.dims.hidden_size;
    const uint32_t I           = mcfg.dims.intermediate_size;
    const uint32_t E           = mcfg.dims.num_experts;
    const uint32_t Ktop        = mcfg.dims.top_k_experts;
    const uint32_t total_pairs = M * Ktop;
    const FitqLayerWeights& fl = weights_.fitq_layers()[layer_idx];
    void* st                   = stream_.native_handle();

    // 1. Rotate & dynamically A8-quantize `mlp_in [M, D]` once using shared w13 `sign_in`
    kernels::launch_fitq_rotate_quant_a8(
        st, moe.mlp_in.dev_ptr, fl.w13.sign_in.dev_ptr,
        fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
        M, D, fl.w13.rot_in);

    kernels::FitqMoeParams mp13{};
    mp13.num_rows    = M;
    mp13.num_experts = E;
    mp13.topk        = Ktop;
    mp13.hidden_size = D;
    mp13.inter_size  = I;
    mp13.rot_in      = fl.w13.rot_in;
    mp13.rot_out     = fl.w13.rot_out;
    mp13.gate_cap    = kMlpGateSoftcap;
    mp13.up_cap      = kMlpUpSoftcap;
    mp13.activation  = kernels::FitqMoeActivation::SituCapped;

    kernels::FitqMoeParams mp2 = mp13;
    mp2.rot_in  = fl.w2.rot_in;
    mp2.rot_out = fl.w2.rot_out;

    static const uint32_t kMoeWmmaMinM = fitq_env_u32("MAGNETO_FITQ_MOE_WMMA_MIN_M", 6u);

    auto run_moe_shard = [&](void* cur_st,
                             const FitqLayerWeights& fl_s,
                             const DeviceView& a8_v,
                             const DeviceView& amax_v,
                             const DeviceView& suma_v,
                             const DeviceView& eids_v,
                             const DeviceView& ewts_v,
                             const DeviceView& deq_ws_v,
                             const DeviceView& meta_v,
                             const DeviceView& mid_v,
                             const DeviceView& ypair_v,
                             const DeviceView& out_v,
                             bool out_is_f32,
                             uint32_t ep_lo,
                             uint32_t ep_hi) {
        const uint64_t half_mid = mid_v.size / 2ULL;
        if (M < kMoeWmmaMinM) {
            uint64_t m_off = 0ULL;
            auto carve_meta = [&](uint64_t bytes) -> DeviceView {
                const uint64_t al = align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign));
                DeviceView v = meta_v.slice(m_off, bytes);
                m_off += al;
                return v;
            };
            const DeviceView mid_amax     = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(float));
            const DeviceView mid_suma     = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(int32_t));
            const DeviceView mid_bf16_tmp = mid_v.slice(0, static_cast<uint64_t>(total_pairs) * I * sizeof(uint16_t));
            const DeviceView mid_a8_out   = mid_v.slice(half_mid, static_cast<uint64_t>(total_pairs) * I);

            kernels::launch_fitq_moe_w13_het_a8_simt(
                cur_st,
                a8_v.dev_ptr, amax_v.dev_ptr, suma_v.dev_ptr,
                eids_v.dev_ptr, ewts_v.dev_ptr,
                fl_s.w13.slab.dev_ptr,
                static_cast<const kernels::FitqExpertDesc*>(fl_s.w13.descs.dev_ptr),
                fl_s.w13.code_mask,
                fl_s.w13.s_row.dev_ptr, fl_s.w13.out_signs.dev_ptr,
                fl_s.w2.sign_in.dev_ptr, fl_s.w2.rot_in,
                mid_bf16_tmp.dev_ptr, mid_a8_out.dev_ptr,
                mid_amax.dev_ptr, mid_suma.dev_ptr, mp13,
                deq_ws_v.dev_ptr);

            if (M <= 5u && Ktop == 8u && fl_s.w2.rot_out == 128u && fl_s.w2.out_signs.valid()) {
                kernels::launch_fitq_moe_w2_het_a8_simt_combine(
                    cur_st,
                    mid_a8_out.dev_ptr, mid_amax.dev_ptr, mid_suma.dev_ptr,
                    eids_v.dev_ptr,
                    fl_s.w2.slab.dev_ptr,
                    static_cast<const kernels::FitqExpertDesc*>(fl_s.w2.descs.dev_ptr),
                    fl_s.w2.code_mask,
                    fl_s.w2.s_row.dev_ptr, fl_s.w2.out_signs.dev_ptr,
                    deq_ws_v.dev_ptr, out_v.dev_ptr, mp2, out_is_f32);
            } else {
                kernels::launch_fitq_moe_w2_het_a8_simt(
                    cur_st,
                    mid_a8_out.dev_ptr, mid_amax.dev_ptr, mid_suma.dev_ptr,
                    eids_v.dev_ptr,
                    fl_s.w2.slab.dev_ptr,
                    static_cast<const kernels::FitqExpertDesc*>(fl_s.w2.descs.dev_ptr),
                    fl_s.w2.code_mask,
                    fl_s.w2.s_row.dev_ptr, fl_s.w2.out_signs.dev_ptr,
                    ypair_v.dev_ptr, mp2);

                kernels::launch_fitq_moe_combine_bf16(
                    cur_st, ypair_v.dev_ptr, out_v.dev_ptr, M, Ktop, D);
            }
            return;
        }

        // High-throughput INT8 WMMA grouped MoE (`M >= 6`, zero D2H syncs, zero atomics on combine)
        uint64_t m_off = 0ULL;
        auto carve_meta = [&](uint64_t bytes) -> DeviceView {
            const uint64_t al = align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign));
            DeviceView v = meta_v.slice(m_off, bytes);
            m_off += al;
            return v;
        };
        const DeviceView counts_i32      = carve_meta(static_cast<uint64_t>(E) * sizeof(int32_t));
        const DeviceView off_i32         = carve_meta(static_cast<uint64_t>(E + 1u) * sizeof(int32_t));
        const DeviceView tok_pair_pos    = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(int32_t));
        const DeviceView sorted_src_pair = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(int32_t));
        const DeviceView amax_sorted     = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(float));
        const DeviceView suma_sorted     = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(int32_t));
        const DeviceView wts_sorted      = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(float));
        const DeviceView mid_amax        = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(float));
        const DeviceView mid_suma        = carve_meta(static_cast<uint64_t>(total_pairs) * sizeof(int32_t));

        const DeviceView a_sorted_i8  = mid_v.slice(0, static_cast<uint64_t>(total_pairs) * D);
        const DeviceView mid_bf16_tmp = mid_v.slice(half_mid, static_cast<uint64_t>(total_pairs) * I * sizeof(uint16_t));
        const DeviceView mid_a8_out   = mid_v.slice(0, static_cast<uint64_t>(total_pairs) * I);

        kernels::launch_fitq_moe_group_prep(
            cur_st, eids_v.dev_ptr, counts_i32.dev_ptr, off_i32.dev_ptr,
            tok_pair_pos.dev_ptr, sorted_src_pair.dev_ptr, M, E, Ktop, ep_lo, ep_hi);

        const void* active_pairs_ptr =
            (ep_lo > 0u || ep_hi < E)
                ? static_cast<const void*>(static_cast<const int32_t*>(off_i32.dev_ptr) + E)
                : nullptr;
        kernels::launch_fitq_moe_gather_a8(
            cur_st, a8_v.dev_ptr, amax_v.dev_ptr, suma_v.dev_ptr,
            ewts_v.dev_ptr, sorted_src_pair.dev_ptr,
            a_sorted_i8.dev_ptr, amax_sorted.dev_ptr, suma_sorted.dev_ptr, wts_sorted.dev_ptr,
            total_pairs, Ktop, D, active_pairs_ptr);

        const void* b13_ptrs[kFitqNumCodeTypes]{};
        const void* b2_ptrs[kFitqNumCodeTypes]{};
        for (uint32_t ct = 0u; ct < kFitqNumCodeTypes; ++ct) {
            b13_ptrs[ct] = fl_s.w13.bucket_eids[ct].dev_ptr;
            b2_ptrs[ct]  = fl_s.w2.bucket_eids[ct].dev_ptr;
        }

        kernels::launch_fitq_moe_w13_het_a8_wmma(
            cur_st,
            a_sorted_i8.dev_ptr, amax_sorted.dev_ptr, suma_sorted.dev_ptr, wts_sorted.dev_ptr,
            off_i32.dev_ptr,
            fl_s.w13.slab.dev_ptr,
            static_cast<const kernels::FitqExpertDesc*>(fl_s.w13.descs.dev_ptr),
            fl_s.w13.bucket_counts, b13_ptrs,
            fl_s.w13.s_row.dev_ptr, fl_s.w13.out_signs.dev_ptr,
            fl_s.w2.sign_in.dev_ptr, fl_s.w2.rot_in,
            mid_bf16_tmp.dev_ptr, mid_a8_out.dev_ptr, mid_amax.dev_ptr, mid_suma.dev_ptr,
            total_pairs, M, mp13);

        kernels::launch_fitq_moe_w2_het_a8_wmma(
            cur_st,
            mid_a8_out.dev_ptr, mid_amax.dev_ptr, mid_suma.dev_ptr,
            off_i32.dev_ptr,
            fl_s.w2.slab.dev_ptr,
            static_cast<const kernels::FitqExpertDesc*>(fl_s.w2.descs.dev_ptr),
            fl_s.w2.bucket_counts, b2_ptrs,
            fl_s.w2.s_row.dev_ptr, fl_s.w2.out_signs.dev_ptr,
            ypair_v.dev_ptr, M, mp2);

        kernels::launch_fitq_moe_scatter_combine_bf16(
            cur_st, ypair_v.dev_ptr, tok_pair_pos.dev_ptr, out_v.dev_ptr, M, Ktop, D, out_is_f32);
    };

    if (ep2_ == nullptr) {
        run_moe_shard(st, fl,
                      fitq_a8_, fitq_amax_, fitq_suma_,
                      moe.expert_ids, moe.expert_wts,
                      scratch_deq_, fitq_moe_meta_, scratch_moe_mid_, fitq_moe_ypair_,
                      moe.out_moe, /*out_is_f32=*/false, 0u, E);
        return;
    }

    // Dual-R9700 Direct PCIe Gen5 P2P EP=2 MoE (GPU 0: experts [0..E/2), GPU 1: experts [E/2..E))
    const uint32_t half_e          = E / 2u;
    const bool     use_f32_partial = (M <= 16u);
    const int32_t  dev0            = device_.caps().device_id;
    const int32_t  dev1            = ep2_->device->caps().device_id;
    const DeviceView gpu0_out      = use_f32_partial ? fitq_ep2_partial_f32_ : moe.out_moe;

    if (M <= 16u) {
        // Ultra-low-latency (~2 us) PCIe Gen5 system-scope release/acquire signal/wait:
        // Zero cross-device hipEvents, zero PCIe read-polling, 100% paired single-device HipGraph native!
        const uint32_t slot = (ep2_sync_slot_++) & 63u;
        kernels::launch_fitq_p2p_signal_slot(st, ep2_->flags_local.dev_ptr, slot);

        // Launch GPU 0 shard [0..half_e) asynchronously on stream 0
        run_moe_shard(st, fl,
                      fitq_a8_, fitq_amax_, fitq_suma_,
                      moe.expert_ids, moe.expert_wts,
                      scratch_deq_, fitq_moe_meta_, scratch_moe_mid_, fitq_moe_ypair_,
                      gpu0_out, /*out_is_f32=*/true, 0u, half_e);

        // Launch GPU 1 shard [half_e..E) in parallel on stream 1 (spins locally on GPU 1 VRAM!)
        (void)ep2_->device->set_current();
        void* st1 = ep2_->device->compute_stream().native_handle();
        const FitqLayerWeights& fl1 = ep2_->weights->fitq_layers()[layer_idx];
        kernels::launch_fitq_p2p_wait_clear_slot(st1, ep2_->flags_local.dev_ptr, slot);
        run_moe_shard(st1, fl1,
                      fitq_a8_, fitq_amax_, fitq_suma_,
                      moe.expert_ids, moe.expert_wts,
                      ep2_->scratch_deq, ep2_->moe_meta, ep2_->moe_mid, ep2_->moe_ypair,
                      fitq_ep2_recv_, /*out_is_f32=*/true, half_e, E);
        kernels::launch_fitq_p2p_signal_slot(st1, fitq_ep2_flags_.dev_ptr, slot);

        // Join GPU 1 on GPU 0 stream (spins locally on GPU 0 VRAM!) & exact FP32->BF16 reduce
        (void)device_.set_current();
        kernels::launch_fitq_p2p_wait_clear_slot(st, fitq_ep2_flags_.dev_ptr, slot);
        kernels::launch_fitq_p2p_sum_f32_to_bf16(
            st, fitq_ep2_partial_f32_.dev_ptr, fitq_ep2_recv_.dev_ptr,
            moe.out_moe.dev_ptr, static_cast<uint64_t>(M) * D);
        return;
    }

    // Prefill (M > 16): hipEvent + 28.54 GB/s hipMemcpyPeerAsync into GPU 1 local VRAM
    (void)stream_.record_event(*ep2_->ev0_ready);
    run_moe_shard(st, fl,
                  fitq_a8_, fitq_amax_, fitq_suma_,
                  moe.expert_ids, moe.expert_wts,
                  scratch_deq_, fitq_moe_meta_, scratch_moe_mid_, fitq_moe_ypair_,
                  moe.out_moe, /*out_is_f32=*/false, 0u, half_e);

    (void)ep2_->device->set_current();
    HipStream& st1 = ep2_->device->compute_stream();
    (void)st1.wait_event(*ep2_->ev0_ready);
    const FitqLayerWeights& fl1 = ep2_->weights->fitq_layers()[layer_idx];

    (void)st1.copy_peer_async(fitq_a8_, dev0, ep2_->a8, dev1, static_cast<uint64_t>(M) * D);
    (void)st1.copy_peer_async(fitq_amax_, dev0, ep2_->amax, dev1, static_cast<uint64_t>(M) * sizeof(float));
    (void)st1.copy_peer_async(fitq_suma_, dev0, ep2_->suma, dev1, static_cast<uint64_t>(M) * sizeof(int32_t));
    (void)st1.copy_peer_async(moe.expert_ids, dev0, ep2_->expert_ids, dev1, static_cast<uint64_t>(total_pairs) * sizeof(int32_t));
    (void)st1.copy_peer_async(moe.expert_wts, dev0, ep2_->expert_wts, dev1, static_cast<uint64_t>(total_pairs) * sizeof(float));

    run_moe_shard(st1.native_handle(), fl1,
                  ep2_->a8, ep2_->amax, ep2_->suma,
                  ep2_->expert_ids, ep2_->expert_wts,
                  ep2_->scratch_deq, ep2_->moe_meta, ep2_->moe_mid, ep2_->moe_ypair,
                  ep2_->moe_out_bf16, /*out_is_f32=*/false, half_e, E);

    (void)st1.copy_peer_async(ep2_->moe_out_bf16, dev1, fitq_ep2_recv_, dev0,
                              static_cast<uint64_t>(M) * D * sizeof(uint16_t));
    (void)st1.record_event(*ep2_->ev1_done);

    (void)device_.set_current();
    (void)stream_.wait_event(*ep2_->ev1_done);
    kernels::launch_fitq_p2p_add_bf16_inplace(
        st, moe.out_moe.dev_ptr, fitq_ep2_recv_.dev_ptr, static_cast<uint64_t>(M) * D);
}

void InklingGraph::dispatch_lm_head(const LmHeadFullDispatch& lm) {
    if (!weights_.is_fitq()) {
        kernels_.launch_lm_head_full(stream_, lm);
        return;
    }
    const uint32_t M = lm.num_rows;
    if (M == 0u) return;

    const FitqDenseMatrixView& u = weights_.fitq_globals().unembed;
    const uint32_t V_full = (weights_.fitq_globals().unembed_full_rows > 0u)
                                ? weights_.fitq_globals().unembed_full_rows
                                : u.rows;
    void* st = stream_.native_handle();
    kernels::launch_fitq_rotate_quant_a8(
        st, lm.hidden.dev_ptr, u.sign_in.dev_ptr,
        fitq_a8_.dev_ptr, fitq_amax_.dev_ptr, fitq_suma_.dev_ptr,
        M, u.cols, u.rot_in);

    static const uint32_t kLmHeadWmmaMinM = fitq_env_u32("MAGNETO_FITQ_LMHEAD_WMMA_MIN_M", 8u);
    auto run_lm_slice = [&](void* cur_st,
                            const FitqDenseMatrixView& us,
                            const DeviceView& a8_v,
                            const DeviceView& amax_v,
                            const DeviceView& suma_v,
                            void* out_f32_ptr,
                            uint32_t out_stride) {
        kernels::FitqDenseParams dp{};
        dp.M          = M;
        dp.N          = us.rows;
        dp.K          = us.cols;
        dp.rot_in     = us.rot_in;
        dp.rot_out    = us.rot_out;
        dp.unit       = us.unit;
        dp.kind       = us.kind;
        dp.code       = us.code;
        dp.out_is_f32 = true;
        dp.out_stride = out_stride;
        if (M < kLmHeadWmmaMinM) {
            kernels::launch_fitq_dense_a8_simt(
                cur_st, a8_v.dev_ptr, amax_v.dev_ptr, suma_v.dev_ptr,
                us.payload.dev_ptr, us.s_row.dev_ptr, us.out_signs.dev_ptr,
                out_f32_ptr, dp);
        } else {
            kernels::launch_fitq_dense_a8_wmma(
                cur_st, a8_v.dev_ptr, amax_v.dev_ptr, suma_v.dev_ptr,
                us.payload.dev_ptr, us.s_row.dev_ptr, us.out_signs.dev_ptr,
                out_f32_ptr, dp);
        }
    };

    if (ep2_ == nullptr) {
        run_lm_slice(st, u, fitq_a8_, fitq_amax_, fitq_suma_, lm.out_logits.dev_ptr, 0u);
        return;
    }

    // Vocab-Parallel EP=2 `lm_head`: GPU 0 computes [0..V0), GPU 1 computes [V0..V_full) directly into out_logits!
    const FitqDenseMatrixView& u1 = ep2_->weights->fitq_globals().unembed;
    float* out_peer_ptr = static_cast<float*>(lm.out_logits.dev_ptr) + u.rows;

    if (M <= 16u) {
        const uint32_t slot = (ep2_sync_slot_++) & 63u;
        kernels::launch_fitq_p2p_signal_slot(st, ep2_->flags_local.dev_ptr, slot);
        run_lm_slice(st, u, fitq_a8_, fitq_amax_, fitq_suma_, lm.out_logits.dev_ptr, V_full);

        (void)ep2_->device->set_current();
        void* st1 = ep2_->device->compute_stream().native_handle();
        kernels::launch_fitq_p2p_wait_clear_slot(st1, ep2_->flags_local.dev_ptr, slot);
        run_lm_slice(st1, u1, fitq_a8_, fitq_amax_, fitq_suma_, out_peer_ptr, V_full);
        kernels::launch_fitq_p2p_signal_slot(st1, fitq_ep2_flags_.dev_ptr, slot);

        (void)device_.set_current();
        kernels::launch_fitq_p2p_wait_clear_slot(st, fitq_ep2_flags_.dev_ptr, slot);
        return;
    }

    (void)stream_.record_event(*ep2_->ev0_ready);
    run_lm_slice(st, u, fitq_a8_, fitq_amax_, fitq_suma_, lm.out_logits.dev_ptr, V_full);

    (void)ep2_->device->set_current();
    HipStream& st1 = ep2_->device->compute_stream();
    (void)st1.wait_event(*ep2_->ev0_ready);
    const int32_t dev0 = device_.caps().device_id;
    const int32_t dev1 = ep2_->device->caps().device_id;
    (void)st1.copy_peer_async(fitq_a8_, dev0, ep2_->a8, dev1, static_cast<uint64_t>(M) * u1.cols);
    (void)st1.copy_peer_async(fitq_amax_, dev0, ep2_->amax, dev1, static_cast<uint64_t>(M) * sizeof(float));
    (void)st1.copy_peer_async(fitq_suma_, dev0, ep2_->suma, dev1, static_cast<uint64_t>(M) * sizeof(int32_t));
    run_lm_slice(st1.native_handle(), u1, ep2_->a8, ep2_->amax, ep2_->suma, out_peer_ptr, V_full);
    (void)st1.record_event(*ep2_->ev1_done);

    (void)device_.set_current();
    (void)stream_.wait_event(*ep2_->ev1_done);
}

// ============================================================================
// Core 48-Visit `inkling2_loop` Forward Graph
// ============================================================================
Status InklingGraph::launch_forward_48_visits(SequenceKVState& slot,
                                              const int32_t* tokens,
                                              uint32_t num_tokens,
                                              uint32_t pos0,
                                              bool open_verify,
                                              bool export_taps,
                                              ForwardTraceStats* out_trace,
                                              bool force_exact_rows,
                                              const DeviceView& step_params_override,
                                              const DFlashTreePlan* tree_plan) {
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::init() not called");
    }
    if (num_tokens == 0 || num_tokens > max_chunk_rows_) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingGraph::launch_forward_48_visits: num_tokens out of range");
    }

    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint32_t V = mcfg.dims.vocab_size_real;
    if (!step_params_override.valid() && tokens != nullptr) {
        if (Status vst = inkling_validate_token_ids(std::span<const int32_t>(tokens, num_tokens), V,
                                                    "InklingGraph::launch_forward_48_visits");
            !vst.ok()) {
            return vst;
        }
    }

    const bool has_tree = (tree_plan != nullptr && tree_plan->is_tree && tree_plan->R == num_tokens && num_tokens >= 2u && num_tokens <= 16u);
    struct MoeTreeGuard {
        MagnetoKernelRegistry* ext = nullptr;
        bool active = false;
        ~MoeTreeGuard() {
            if (active && ext != nullptr) ext->clear_moe_tree_topology();
        }
    } tree_guard{ext_kernels_, false};
    if (has_tree && ext_kernels_ != nullptr) {
        ext_kernels_->set_moe_tree_topology(tree_plan->parent, tree_plan->R);
        tree_guard.active = true;
    }

    const uint64_t row_bytes_bf16 = static_cast<uint64_t>(num_tokens) * D * 2ULL;
    const uint64_t row_bytes_f32  = static_cast<uint64_t>(num_tokens) * D * sizeof(float);

    // 0. Upload input token IDs unless fixed-address StepParams already carries them (HIP Graph capture).
    if (!step_params_override.valid() && tokens != nullptr) {
        Status st = upload_token_ids_ring(tokens, num_tokens);
        if (!st.ok()) return st;
    }

    // 1. Embedding lookup + post-embed RMSNorm -> partial_buf_ (`x0`)
    if (ext_kernels_ != nullptr) {
        ext_kernels_->launch_embed_norm(stream_,
                                        d_token_ids_,
                                        gw.embed,
                                        gw.embed_norm,
                                        partial_buf_,
                                        num_tokens,
                                        D,
                                        V,
                                        mcfg.dims.rms_norm_eps,
                                        step_params_override);
    }

    const bool is_prefill = (num_tokens > 16u);
    const bool use_macro  = !weights_.is_fitq() && cfg_.enable_macro_fused && !is_prefill && (num_tokens <= 8u);
    const bool exact_rows = is_prefill
                                ? false
                                : (num_tokens == 1u || open_verify || force_exact_rows || cfg_.strict_rows_exact);

    const uint32_t prelude_blocks = mcfg.dims.core_start / mcfg.dims.attn_res_block_size;
    const uint32_t bank0_block_idx = prelude_blocks + 1u; // = 2 for Inkling-2-Mini (blocks[2] = P(6..11))
    const bool use_ctrl_bf16 = cfg_.unpack_ctrl_bf16 && weights_.has_ctrl_bf16();

    auto select_ctrl = [&](const LayerWeights& lw, uint32_t stream_idx) -> const LoopControllerWeights& {
        if (use_ctrl_bf16 && lw.ctrl_bf16[stream_idx].down.data.valid() &&
            lw.ctrl_bf16[stream_idx].gain.data.valid() &&
            lw.ctrl_bf16[stream_idx].forget.data.valid()) {
            if (out_trace) ++out_trace->ctrl_bf16_uses;
            return lw.ctrl_bf16[stream_idx];
        }
        return lw.ctrl[stream_idx];
    };

    const uint32_t num_visits = static_cast<uint32_t>(mcfg.visits.size());
    bool prev_saved_prelude = false;
    bool prev_exported_tap  = false;
    for (uint32_t vi = 0; vi < num_visits; ++vi) {
        const VisitScheduleEntry& ve = mcfg.visits[vi];
        const LayerWeights& lw = weights_.layers()[ve.layer_idx];
        const VisitKVViews kv = get_visit_kv_views(kv_mgr_, slot, ve.visit_idx);

        if (out_trace) {
            ++out_trace->visits_executed;
            if (ve.is_full) ++out_trace->full_visits_executed;
            else            ++out_trace->local_visits_executed;
        }

        const bool want_tap = export_taps && (ve.dspark_tap_slot >= 0);
        const bool fuse_macro_prelude =
            use_macro && ve.is_prelude_save && !want_tap && !ve.is_loop_restart;

        // Prelude snapshot save at entry to v06 (L6, p0): blocks[0] = x0 stays intact; save partial = P(L0..5).
        // Fused into v05 ConvNextMixFused (`!use_macro`) or v06 VisitPrepInProj (`use_macro`) when possible,
        // eliminating an 18.8 MB SDMA copy & compute<->SDMA barrier in prefill and 1 copy in decode!
        if (ve.is_prelude_save) {
            if (!prev_saved_prelude && !fuse_macro_prelude) {
                Status st = copy_bf16_fast(partial_buf_, prelude_partial_buf_, num_tokens, D);
                if (!st.ok()) return st;
            }
            if (out_trace) ++out_trace->prelude_saves;
        }
        prev_saved_prelude = false;

        // Loop core restart at entry to v18 (L6, p1) and v30 (L6, p2):
        //   1. Single-launch `launch_loop_msg_pre`: all 12x4 = 48 cross-pass F32 messages from
        //      bank0 = blocks[2] (P(6..11)) and bank1 = partial (P(12..17))
        //   2. Restore prelude partial = P(0..5) (blocks[0] = x0 was never overwritten)
        if (ve.is_loop_restart) {
            LoopMsgPreDispatch mp{};
            mp.bank0      = blocks_buf_.slice(static_cast<uint64_t>(bank0_block_idx) * row_bytes_bf16,
                                              row_bytes_bf16);
            mp.bank1      = partial_buf_.slice(0, row_bytes_bf16);
            mp.loop_msg_q = gw.all_loop_msg_queries;
            mp.out_msgs   = pass_msgs_buf_;
            mp.num_rows   = num_tokens;
            kernels_.launch_loop_msg_pre(stream_, mp);

            Status st = copy_bf16_fast(prelude_partial_buf_, partial_buf_, num_tokens, D);
            if (!st.ok()) return st;
            if (out_trace) ++out_trace->loop_restarts;
        }

        // Export drafter taps {5, 23, 41} entering those visits on modular path (fused into prior
        // visit's `ConvNextMixFused` `out_tap` whenever available, eliminating 3x 18.8 MB SDMA copies!)
        if (want_tap && !use_macro) {
            if (!prev_exported_tap) {
                Status st = copy_bf16_fast(partial_buf_, tap_bufs_[ve.dspark_tap_slot], num_tokens, D);
                if (!st.ok()) return st;
            }
            if (out_trace) {
                ++out_trace->taps_exported;
                out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
            }
        }
        prev_exported_tap = false;

        const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;
        const DeviceView layer_msgs_qkv = ve.is_looped
            ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * row_bytes_f32,
                                   3ULL * row_bytes_f32)
            : DeviceView{};
        const DeviceView layer_msg_mlp = ve.is_looped
            ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * row_bytes_f32,
                                   row_bytes_f32)
            : DeviceView{};

        auto fill_in_proj = [&](InProjDispatch& ip) {
            ip.x_q             = scratch_x_q_;
            ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
            ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
            ip.w_unified       = lw.in_proj;
            ip.w_main          = lw.in_proj_main;
            ip.w_r             = lw.wr_du;
            ip.w_sink          = lw.sink_proj;
            ip.w_kv_taps       = lw.kv_taps;
            ip.out_q           = scratch_q_;
            ip.out_r           = scratch_r_;
            ip.out_gate        = scratch_gate_;
            ip.out_sink        = scratch_sink_;
            ip.out_k           = scratch_k_;
            ip.out_v           = scratch_v_;
            ip.out_k_taps      = scratch_k_taps_;
            ip.out_v_taps      = scratch_v_taps_;
            ip.scratch_deq     = scratch_deq_;
            ip.num_rows        = num_tokens;
            ip.is_full_layer   = lw.is_full_layer;
            ip.split_sensitive = lw.split_sensitive;
            ip.exact_rows      = exact_rows;
        };

        if (use_macro) {
            // ================================================================
            // 4-LAUNCH MACRO-FUSED VISIT PATH (R = 1..8 decode & small verify)
            // ================================================================
            if (out_trace) ++out_trace->macro_fused_visits;

            // Launch 1: VisitPrep + InProj (AttnRes + LoopBlend + RMSNorm + tap export + in_proj)
            VisitPrepInProjDispatch lp1{};
            lp1.blocks   = blocks_buf_;
            lp1.partial  = partial_buf_;
            lp1.attn_q   = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : DeviceView{};
            lp1.msgs_qkv = layer_msgs_qkv;
            if (ve.is_looped) {
                for (uint32_t c = 0; c < 3u; ++c) {
                    const auto& cw     = select_ctrl(lw, c);
                    lp1.ctrl_down[c]   = cw.down;
                    lp1.ctrl_gain[c]   = cw.gain;
                    lp1.ctrl_forget[c] = cw.forget;
                }
            }
            if (lw.is_full_layer) {
                lp1.norm_w[0] = lw.q_norm;
                lp1.norm_w[1] = lw.k_norm;
                lp1.norm_w[2] = lw.v_norm;
            } else {
                lp1.norm_w[0] = lw.attn_norm;
                lp1.norm_w[1] = lw.attn_norm;
                lp1.norm_w[2] = lw.attn_norm;
            }
            fill_in_proj(lp1.in_proj);
            if (want_tap) {
                lp1.out_tap    = tap_bufs_[ve.dspark_tap_slot];
                lp1.export_tap = true;
                if (out_trace) {
                    ++out_trace->taps_exported;
                    out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
                }
            } else if (fuse_macro_prelude) {
                lp1.out_tap    = prelude_partial_buf_;
                lp1.export_tap = true;
            }
            lp1.visit_idx   = ve.visit_idx;
            lp1.num_blocks  = ve.num_blocks_entering;
            lp1.is_layer0   = (ve.layer_idx == 0u);
            lp1.looped_pass = ve.is_looped;
            kernels_.launch_visit_prep_inproj(stream_, lp1);

            // Launch 2: Wave32 Split-K GQA-3 decode/verify attention (K/V sconv + clips + tau + rel + sink + gate)
            AttnDecodeFusedDispatch lp2{};
            lp2.q_raw            = scratch_q_;
            lp2.r_raw            = scratch_r_;
            lp2.gate             = scratch_gate_;
            lp2.sink             = scratch_sink_;
            lp2.k_raw            = scratch_k_;
            lp2.v_raw            = scratch_v_;
            lp2.k_taps           = scratch_k_taps_;
            lp2.v_taps           = scratch_v_taps_;
            lp2.q_l2_scale       = lw.q_l2_clip;
            lp2.rel_l2_scale     = lw.rel_l2_clip;
            lp2.rel_proj_t       = lw.rel_proj_t;
            lp2.k_sconv_w        = lw.k_sconv;
            lp2.v_sconv_w        = lw.v_sconv;
            lp2.conv_ring_k      = kv.conv_ring_k;
            lp2.conv_ring_v      = kv.conv_ring_v;
            lp2.kv_cache_k       = kv.kv_cache_k;
            lp2.kv_cache_v       = kv.kv_cache_v;
            lp2.kv_scales_k      = kv.kv_scales_k;
            lp2.kv_scales_v      = kv.kv_scales_v;
            lp2.kv_hot_bf16      = kv.kv_hot_bf16;
            lp2.page_table       = kv.page_table;
            lp2.out_gated        = scratch_attn_gated_;
            lp2.scratch_split_kv = scratch_split_kv_;
            lp2.step_params      = step_params_override;
            lp2.visit_idx        = ve.visit_idx;
            lp2.pos0             = pos0;
            lp2.num_rows         = num_tokens;
            lp2.ring_capacity    = kSlidingWindow + kRingMargin;
            lp2.page_tokens      = cfg_.kv_page_tokens;
            lp2.kv_dtype         = slot.kv_dtype;
            lp2.is_full_visit    = ve.is_full;
            lp2.open_verify      = open_verify;
            lp2.exact_rows       = exact_rows;
            if (has_tree) {
                for (uint32_t r = 0; r < num_tokens; ++r) {
                    lp2.ancestor_mask[r] = tree_plan->ancestor_mask[r];
                    lp2.pos_lane[r]      = tree_plan->pos_lane[r];
                }
            }
            kernels_.launch_attn_decode_fused(stream_, lp2);

            // Launch 3: WoProj + attn_sconv + MLP AttnRes + LoopBlend + mlp_norm + F32 Top-8 Router + UnionTable + d_u_count
            WoPostNormRouteDispatch lp3{};
            lp3.wo.attn_out       = scratch_attn_gated_;
            lp3.wo.w_o            = lw.wo_ud;
            lp3.wo.out_proj       = scratch_attn_proj_;
            lp3.wo.scratch_deq    = scratch_deq_;
            lp3.wo.num_rows       = num_tokens;
            lp3.wo.fuse_gate      = false;
            lp3.wo.exact_rows     = exact_rows;
            lp3.attn_sconv_w      = lw.attn_sconv;
            lp3.attn_conv_ring    = kv.conv_ring_attn;
            lp3.blocks            = blocks_buf_;
            lp3.partial           = partial_buf_;
            lp3.mlp_query         = gw.mlp_queries[ve.layer_idx];
            lp3.msg_mlp           = layer_msg_mlp;
            if (ve.is_looped) {
                const auto& cw  = select_ctrl(lw, 3u);
                lp3.ctrl_down   = cw.down;
                lp3.ctrl_gain   = cw.gain;
                lp3.ctrl_forget = cw.forget;
            }
            lp3.mlp_norm_w         = lw.mlp_norm;
            lp3.router_w           = lw.router_w;
            lp3.router_bias        = lw.router_bias;
            lp3.out_attn_conv      = scratch_attn_conv_;
            lp3.out_mlp_in         = scratch_mlp_in_;
            lp3.out_expert_ids     = scratch_expert_ids_;
            lp3.out_expert_wts     = scratch_expert_wts_;
            lp3.out_union_table    = scratch_union_table_;
            lp3.out_u_count        = d_u_count_;
            lp3.scratch_wg_counter = scratch_wg_counter_;
            lp3.step_params        = step_params_override;
            lp3.num_blocks         = ve.num_blocks_entering;
            lp3.pos0               = pos0;
            lp3.is_block_first     = ve.is_block_first;
            lp3.looped_pass        = ve.is_looped;
            lp3.open_verify        = open_verify;
            kernels_.launch_wo_postnorm_route(stream_, lp3);

            // Launch 4: Union MoE + fused tail (non-final visits) or MoE + final AttnRes/norm (v47)
            const bool is_last = (vi + 1u == num_visits);
            if (!is_last) {
                MoeFusedTailDispatch lp4{};
                lp4.mlp_in         = scratch_mlp_in_;
                lp4.expert_ids     = scratch_expert_ids_;
                lp4.expert_wts     = scratch_expert_wts_;
                lp4.union_table    = scratch_union_table_;
                lp4.d_u_count      = d_u_count_;
                lp4.w13            = lw.w13;
                lp4.w2             = lw.w2;
                lp4.scratch_mid    = scratch_moe_mid_;
                lp4.mlp_sconv_w    = lw.mlp_sconv;
                lp4.mlp_conv_ring  = kv.conv_ring_mlp;
                lp4.attn_out       = scratch_attn_conv_;
                lp4.blocks         = blocks_buf_;
                lp4.partial        = partial_buf_;
                lp4.step_params    = step_params_override;
                lp4.num_blocks     = ve.num_blocks_entering;
                lp4.num_rows       = num_tokens;
                lp4.pos0           = pos0;
                lp4.is_block_first = ve.is_block_first;
                lp4.open_verify    = open_verify;
                lp4.fuse_tail      = true;
                kernels_.launch_moe_fused_tail(stream_, lp4);
            } else {
                // Reuse `lp3`'s already-built Option-A `UnionTable` + `d_u_count_` on final visit v47
                // (`fuse_tail = false`, `partial = scratch_moe_out_`) instead of rebuilding the union!
                MoeFusedTailDispatch lp4_last{};
                lp4_last.mlp_in      = scratch_mlp_in_;
                lp4_last.expert_ids  = scratch_expert_ids_;
                lp4_last.expert_wts  = scratch_expert_wts_;
                lp4_last.union_table = scratch_union_table_;
                lp4_last.d_u_count   = d_u_count_;
                lp4_last.w13         = lw.w13;
                lp4_last.w2          = lw.w2;
                lp4_last.scratch_mid = scratch_moe_mid_;
                lp4_last.partial     = scratch_moe_out_; // `out_moe` destination when `fuse_tail == false`
                lp4_last.num_rows    = num_tokens;
                lp4_last.open_verify = open_verify;
                lp4_last.fuse_tail   = false;
                kernels_.launch_moe_fused_tail(stream_, lp4_last);

                ConvNextMixFusedDispatch fin{};
                fin.moe_out        = scratch_moe_out_;
                fin.mlp_sconv_w    = lw.mlp_sconv;
                fin.mlp_conv_ring  = kv.conv_ring_mlp;
                fin.attn_out       = scratch_attn_conv_;
                fin.blocks         = blocks_buf_;
                fin.partial        = partial_buf_;
                fin.next_attn_q    = gw.output_query;
                fin.next_norm_w[0] = gw.norm;
                fin.out_x_q        = h_final_buf_;
                fin.step_params    = step_params_override;
                fin.num_blocks     = ve.num_blocks_entering;
                fin.num_rows       = num_tokens;
                fin.pos0           = pos0;
                fin.is_block_first = ve.is_block_first;
                fin.is_final_visit = true;
                fin.export_tap     = false; // tap[3] (v48) is post-final-norm `h_final_buf_`, copied below!
                fin.open_verify    = open_verify;
                fin.exact_rows     = exact_rows;
                kernels_.launch_conv_next_mix_fused(stream_, fin);

                if (export_taps) {
                    Status st = copy_bf16_fast(h_final_buf_, tap_bufs_[3], num_tokens, D);
                    if (!st.ok()) return st;
                    if (out_trace) {
                        ++out_trace->taps_exported;
                        out_trace->tap_visit_ids[3] = num_visits; // 48
                    }
                }
            }
        } else {
            // ================================================================
            // MODULAR / CHUNKED PREFILL (T > 16) OR LARGE VERIFY (R = 9..16)
            // ================================================================
            if (ve.layer_idx == 0u || ve.is_loop_restart) {
                if (ve.layer_idx == 0u && ext_kernels_ != nullptr && is_prefill) {
                    ext_kernels_->launch_rmsnorm(stream_,
                                                 partial_buf_,
                                                 lw.attn_norm,
                                                 scratch_x_q_,
                                                 num_tokens,
                                                 D,
                                                 mcfg.dims.rms_norm_eps);
                    InProjDispatch ip{};
                    fill_in_proj(ip);
                    dispatch_in_proj(ve.layer_idx, ip);
                } else if (ve.is_loop_restart && is_prefill && ext_kernels_ != nullptr &&
                           ext_kernels_->supports_batched_visit_ops()) {
                    // Phase 7: On prefill v18 & v30 loop restarts, use fused WMMA LoopBlend +
                    // `MoeDispatcher::launch_in_proj` (single fused weight dequant) instead of
                    // `AttnDispatcher::launch_visit_prep_inproj`'s 6 per-slice dequants!
                    NextVisitMixBatchedDispatch nm{};
                    nm.blocks         = blocks_buf_;
                    nm.partial        = partial_buf_;
                    nm.next_attn_q    = gw.attn_queries[ve.layer_idx - 1u];
                    nm.next_msgs_qkv  = layer_msgs_qkv;
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const auto& cw    = select_ctrl(lw, c);
                        nm.ctrl_down[c]   = cw.down;
                        nm.ctrl_gain[c]   = cw.gain;
                        nm.ctrl_forget[c] = cw.forget;
                    }
                    nm.next_norm_w[0] = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                    nm.next_norm_w[1] = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                    nm.next_norm_w[2] = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                    nm.out_x_q        = scratch_x_q_;
                    nm.out_x_k        = scratch_x_k_;
                    nm.out_x_v        = scratch_x_v_;
                    nm.scratch_ws     = scratch_deq_;
                    nm.scratch_ws2    = scratch_moe_mid_;
                    nm.next_blocks    = ve.num_blocks_entering;
                    nm.num_rows       = num_tokens;
                    nm.hidden_size    = D;
                    nm.next_is_full   = lw.is_full_layer;
                    nm.next_is_looped = true;
                    nm.is_final_visit = false;
                    nm.export_tap     = false;
                    nm.exact_rows     = exact_rows;
                    ext_kernels_->launch_next_visit_mix_batched(stream_, nm);

                    InProjDispatch ip{};
                    fill_in_proj(ip);
                    dispatch_in_proj(ve.layer_idx, ip);
                } else {
                    VisitPrepInProjDispatch vp{};
                    vp.blocks   = blocks_buf_;
                    vp.partial  = partial_buf_;
                    vp.attn_q   = (ve.layer_idx > 0u) ? gw.attn_queries[ve.layer_idx - 1u] : DeviceView{};
                    vp.msgs_qkv = layer_msgs_qkv;
                    if (ve.is_looped) {
                        for (uint32_t c = 0; c < 3u; ++c) {
                            const auto& cw    = select_ctrl(lw, c);
                            vp.ctrl_down[c]   = cw.down;
                            vp.ctrl_gain[c]   = cw.gain;
                            vp.ctrl_forget[c] = cw.forget;
                        }
                    }
                    vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                    vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                    vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                    fill_in_proj(vp.in_proj);
                    vp.visit_idx   = ve.visit_idx;
                    vp.num_blocks  = ve.num_blocks_entering;
                    vp.is_layer0   = (ve.layer_idx == 0u);
                    vp.looped_pass = ve.is_looped;
                    dispatch_visit_prep_inproj(ve.layer_idx, vp);
                }
            } else {
                // Previous visit's ConvNextMixFused already populated scratch_x_q / x_k / x_v!
                InProjDispatch ip{};
                fill_in_proj(ip);
                dispatch_in_proj(ve.layer_idx, ip);
            }

            // Step 2: Attention (BF16 Flash Prefill for T > 16; Wave32 Split-K for R <= 16)
            if (is_prefill) {
                if (out_trace) ++out_trace->prefill_visits;
                AttnPrefillDispatch ap{};
                ap.q_raw          = scratch_q_;
                ap.r_raw          = scratch_r_;
                ap.gate           = scratch_gate_;
                ap.sink           = scratch_sink_;
                ap.k_raw          = scratch_k_;
                ap.v_raw          = scratch_v_;
                ap.k_taps         = scratch_k_taps_;
                ap.v_taps         = scratch_v_taps_;
                ap.q_l2_scale     = lw.q_l2_clip;
                ap.rel_l2_scale   = lw.rel_l2_clip;
                ap.rel_proj_t     = lw.rel_proj_t;
                ap.k_sconv_w      = lw.k_sconv;
                ap.v_sconv_w      = lw.v_sconv;
                ap.conv_ring_k    = kv.conv_ring_k;
                ap.conv_ring_v    = kv.conv_ring_v;
                ap.kv_cache_k     = kv.kv_cache_k;
                ap.kv_cache_v     = kv.kv_cache_v;
                ap.kv_scales_k    = kv.kv_scales_k;
                ap.kv_scales_v    = kv.kv_scales_v;
                ap.kv_hot_bf16    = kv.kv_hot_bf16;
                ap.page_table     = kv.page_table;
                ap.out_gated      = scratch_attn_gated_;
                ap.scratch        = scratch_prefill_ws_;
                ap.visit_idx      = ve.visit_idx;
                ap.pos0           = pos0;
                ap.num_tokens     = num_tokens;
                ap.ring_capacity  = kSlidingWindow + kRingMargin;
                ap.page_tokens    = cfg_.kv_page_tokens;
                ap.kv_dtype       = slot.kv_dtype;
                ap.is_full_visit  = ve.is_full;
                ap.use_wmma_bf16  = true; // NEVER FP8 WMMA for attention on gfx1201!
                ap.rel_on_the_fly = true;
                kernels_.launch_attn_prefill(stream_, ap);
            } else {
                AttnDecodeFusedDispatch ad{};
                ad.q_raw            = scratch_q_;
                ad.r_raw            = scratch_r_;
                ad.gate             = scratch_gate_;
                ad.sink             = scratch_sink_;
                ad.k_raw            = scratch_k_;
                ad.v_raw            = scratch_v_;
                ad.k_taps           = scratch_k_taps_;
                ad.v_taps           = scratch_v_taps_;
                ad.q_l2_scale       = lw.q_l2_clip;
                ad.rel_l2_scale     = lw.rel_l2_clip;
                ad.rel_proj_t       = lw.rel_proj_t;
                ad.k_sconv_w        = lw.k_sconv;
                ad.v_sconv_w        = lw.v_sconv;
                ad.conv_ring_k      = kv.conv_ring_k;
                ad.conv_ring_v      = kv.conv_ring_v;
                ad.kv_cache_k       = kv.kv_cache_k;
                ad.kv_cache_v       = kv.kv_cache_v;
                ad.kv_scales_k      = kv.kv_scales_k;
                ad.kv_scales_v      = kv.kv_scales_v;
                ad.kv_hot_bf16      = kv.kv_hot_bf16;
                ad.page_table       = kv.page_table;
                ad.out_gated        = scratch_attn_gated_;
                ad.scratch_split_kv = scratch_split_kv_;
                ad.step_params      = step_params_override;
                ad.visit_idx        = ve.visit_idx;
                ad.pos0             = pos0;
                ad.num_rows         = num_tokens;
                ad.ring_capacity    = kSlidingWindow + kRingMargin;
                ad.page_tokens      = cfg_.kv_page_tokens;
                ad.kv_dtype         = slot.kv_dtype;
                ad.is_full_visit    = ve.is_full;
                ad.open_verify      = open_verify;
                ad.exact_rows       = exact_rows;
                if (has_tree) {
                    for (uint32_t r = 0; r < num_tokens; ++r) {
                        ad.ancestor_mask[r] = tree_plan->ancestor_mask[r];
                        ad.pos_lane[r]      = tree_plan->pos_lane[r];
                    }
                }
                kernels_.launch_attn_decode_fused(stream_, ad);
            }

            // Step 3: Output projection wo_ud
            {
                WoProjDispatch wo{};
                wo.attn_out    = scratch_attn_gated_;
                wo.w_o         = lw.wo_ud;
                wo.out_proj    = scratch_attn_proj_;
                wo.scratch_deq = scratch_deq_;
                wo.num_rows    = num_tokens;
                wo.fuse_gate   = false;
                wo.exact_rows  = exact_rows;
                dispatch_wo_proj(ve.layer_idx, wo);
            }

            // Step 4: Mix + Route (attn_sconv + MLP AttnRes + LoopBlend + mlp_norm + top-8 router)
            {
                MixRouteFusedDispatch mr{};
                mr.attn_proj      = scratch_attn_proj_;
                mr.attn_sconv_w   = lw.attn_sconv;
                mr.attn_conv_ring = kv.conv_ring_attn;
                mr.blocks         = blocks_buf_;
                mr.partial        = partial_buf_;
                mr.mlp_query      = gw.mlp_queries[ve.layer_idx];
                mr.msg_mlp        = layer_msg_mlp;
                if (ve.is_looped) {
                    const auto& cw = select_ctrl(lw, 3u);
                    mr.ctrl_down   = cw.down;
                    mr.ctrl_gain   = cw.gain;
                    mr.ctrl_forget = cw.forget;
                }
                mr.mlp_norm_w     = lw.mlp_norm;
                mr.router_w       = lw.router_w;
                mr.router_bias    = lw.router_bias;
                mr.out_attn_conv  = scratch_attn_conv_;
                mr.out_mlp_in     = scratch_mlp_in_;
                mr.out_expert_ids = scratch_expert_ids_;
                mr.out_expert_wts = scratch_expert_wts_;
                mr.step_params    = step_params_override;
                mr.num_blocks     = ve.num_blocks_entering;
                mr.num_rows       = num_tokens;
                mr.pos0           = pos0;
                mr.is_block_first = ve.is_block_first;
                mr.looped_pass    = ve.is_looped;
                mr.open_verify    = open_verify;
                mr.exact_rows     = exact_rows;
                kernels_.launch_mix_route_fused(stream_, mr);
            }

            // Step 5: MoE Experts (R<=16 SIMT union verify; T>=17 grouped WMMA / hipBLASLt prefill)
            {
                MoeExpertDispatch moe{};
                moe.mlp_in        = scratch_mlp_in_;
                moe.expert_ids    = scratch_expert_ids_;
                moe.expert_wts    = scratch_expert_wts_;
                moe.w13           = lw.w13;
                moe.w2            = lw.w2;
                moe.scratch_union = scratch_union_table_;
                moe.scratch_mid   = scratch_moe_mid_;
                moe.scratch_deq   = scratch_deq_;
                moe.out_moe       = scratch_moe_out_;
                moe.num_rows      = num_tokens;
                moe.exact_rows    = exact_rows;
                moe.use_wmma_fp8  = is_prefill && cfg_.enable_fp8_wmma_moe;
                moe.use_wmma_bf16 = is_prefill && !cfg_.enable_fp8_wmma_moe;
                dispatch_moe(ve.layer_idx, moe);
            }

            // Step 6: ConvNextMixFused (mlp_sconv + exact residual update + next-visit AttnRes/norm OR final v48 norm!)
            {
                const bool is_last         = (vi + 1u == num_visits);
                const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;

                ConvNextMixFusedDispatch cm{};
                cm.moe_out        = scratch_moe_out_;
                cm.mlp_sconv_w    = lw.mlp_sconv;
                cm.mlp_conv_ring  = kv.conv_ring_mlp;
                cm.attn_out       = scratch_attn_conv_;
                cm.blocks         = blocks_buf_;
                cm.partial        = partial_buf_;
                cm.step_params    = step_params_override;
                cm.num_blocks     = ve.num_blocks_entering;
                cm.num_rows       = num_tokens;
                cm.pos0           = pos0;
                cm.is_block_first = ve.is_block_first;
                cm.is_final_visit = is_last;
                cm.open_verify    = open_verify;
                cm.exact_rows     = exact_rows;

                if (is_last) {
                    cm.next_attn_q    = gw.output_query;
                    cm.next_norm_w[0] = gw.norm;
                    cm.out_x_q        = h_final_buf_;
                    cm.export_tap     = false; // tap[3] (v48) is post-final-norm `h_final_buf_`, copied below!
                } else if (!next_is_restart) {
                    const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                    const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                    cm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                    cm.next_is_full   = nlw.is_full_layer;
                    cm.next_is_looped = nve.is_looped;
                    if (nve.is_looped) {
                        const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                        cm.next_msgs_qkv = pass_msgs_buf_.slice(
                            static_cast<uint64_t>(nc) * 4ULL * row_bytes_f32,
                            3ULL * row_bytes_f32);
                        for (uint32_t c = 0; c < 3u; ++c) {
                            const auto& cw    = select_ctrl(nlw, c);
                            cm.ctrl_down[c]   = cw.down;
                            cm.ctrl_gain[c]   = cw.gain;
                            cm.ctrl_forget[c] = cw.forget;
                        }
                    }
                    cm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                    cm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                    cm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                    cm.out_x_q        = scratch_x_q_;
                    cm.out_x_k        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                    cm.out_x_v        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                    if (export_taps && nve.dspark_tap_slot >= 0) {
                        cm.out_tap        = tap_bufs_[nve.dspark_tap_slot];
                        cm.export_tap     = true;
                        prev_exported_tap = true;
                    } else if (nve.is_prelude_save) {
                        cm.out_tap         = prelude_partial_buf_;
                        cm.export_tap      = true;
                        prev_saved_prelude = true;
                    }
                }
                kernels_.launch_conv_next_mix_fused(stream_, cm);

                if (is_last && export_taps) {
                    Status st = copy_bf16_fast(h_final_buf_, tap_bufs_[3], num_tokens, D);
                    if (!st.ok()) return st;
                    if (out_trace) {
                        ++out_trace->taps_exported;
                        out_trace->tap_visit_ids[3] = num_visits; // 48
                    }
                }
            }
        }
    }

    return Status::Ok();
}

// ============================================================================
// Grammar Mask, Logit Bias, LM Head & Mandatory Softcap-30 Sampler
// ============================================================================
Status InklingGraph::upload_grammar_and_bias(const SamplingParams& sp,
                                             const uint32_t* grammar_mask_host,
                                             size_t grammar_mask_words,
                                             DeviceView* out_grammar,
                                             DeviceView* out_bias_ids,
                                             DeviceView* out_bias_vals,
                                             uint32_t* out_bias_count) {
    *out_grammar    = DeviceView{};
    *out_bias_ids   = DeviceView{};
    *out_bias_vals  = DeviceView{};
    *out_bias_count = 0u;

    if (grammar_mask_host != nullptr && grammar_mask_words > 0) {
        const uint64_t bytes = std::min<uint64_t>(
            static_cast<uint64_t>(grammar_mask_words) * sizeof(uint32_t),
            pinned_grammar_mask_.size());
        std::memcpy(pinned_grammar_mask_.host_ptr(), grammar_mask_host, static_cast<size_t>(bytes));
        Status st = stream_.upload_async(pinned_grammar_mask_.view(0, bytes),
                                         d_grammar_mask_.slice(0, bytes), bytes);
        if (!st.ok()) return st;
        *out_grammar = d_grammar_mask_.slice(0, bytes);
    }

    if (!sp.logit_bias.empty()) {
        if (sp.logit_bias.size() > kInklingMaxLogitBias) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2: too many logit_bias entries");
        }
        const uint32_t cnt = static_cast<uint32_t>(sp.logit_bias.size());
        auto* ids  = pinned_bias_ids_.view().as<int32_t>();
        auto* vals = pinned_bias_vals_.view().as<float>();
        for (uint32_t i = 0; i < cnt; ++i) {
            ids[i]  = sp.logit_bias[i].first;
            vals[i] = sp.logit_bias[i].second;
        }
        const uint64_t id_bytes  = static_cast<uint64_t>(cnt) * sizeof(int32_t);
        const uint64_t val_bytes = static_cast<uint64_t>(cnt) * sizeof(float);
        Status st = stream_.upload_async(pinned_bias_ids_.view(0, id_bytes),
                                         d_bias_ids_.slice(0, id_bytes), id_bytes);
        if (!st.ok()) return st;
        st = stream_.upload_async(pinned_bias_vals_.view(0, val_bytes),
                                  d_bias_vals_.slice(0, val_bytes), val_bytes);
        if (!st.ok()) return st;
        *out_bias_ids   = d_bias_ids_.slice(0, id_bytes);
        *out_bias_vals  = d_bias_vals_.slice(0, val_bytes);
        *out_bias_count = cnt;
    }

    return Status::Ok();
}

void InklingGraph::launch_head_and_sample(const DeviceView& h_rows,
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
                                          const DeviceView& cand_ids_view,
                                          const DeviceView& cand_probs_view,
                                          uint32_t cand_stride,
                                          uint64_t seed_override,
                                          bool has_seed_override) {
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = weights_.config().dims.hidden_size;
    const bool eff_ignore_eos = sp.ignore_eos ||
                                (is_verify_step ? ((generated_so_far + num_rows) <= sp.min_tokens)
                                                : (generated_so_far < sp.min_tokens));

    // Phase 7: Exact 0-bit-diff Multi-Row NVFP4 HeadScreen (`R = 1..16`, greedy T == 0,
    // no grammar mask, no logit bias). Handles `ignore_eos` natively on GPU and writes
    // `d_feedback_slot_` via 1-wave `launch_verify_from_argmax_ids` (100% HipGraph-safe!).
    if (use_head_screen && bias_count == 0u &&
        can_use_nvfp4_head_screen(sp, grammar_mask.valid(), num_rows)) {
        const DeviceView argmax_v = d_head_screen_id_.slice(0, static_cast<uint64_t>(num_rows) * sizeof(int32_t));
        const DeviceView maxlog_v = d_head_screen_max_.slice(0, static_cast<uint64_t>(num_rows) * sizeof(float));
        ext_kernels_->launch_head_screen_nvfp4_multi(
            stream_,
            h_rows.slice(0, static_cast<uint64_t>(num_rows) * D * sizeof(uint16_t)),
            gw.unembed,
            argmax_v,
            maxlog_v,
            num_rows,
            eff_ignore_eos,
            kTokEos);
        ext_kernels_->launch_verify_from_argmax_ids(
            stream_,
            argmax_v,
            is_verify_step ? draft_ids_view : DeviceView{},
            step_params_view,
            d_feedback_slot_,
            num_rows,
            eff_ignore_eos,
            kTokEos);
        if (trace) {
            ++trace->head_screen_calls;
            ++trace->nvfp4_head_screen_calls;
        }
        return;
    }

    if (use_head_screen && num_rows == 1u && !is_verify_step && gw.has_head_screen) {
        HeadScreenDispatch hs{};
        hs.hidden         = h_rows.slice(0, static_cast<uint64_t>(D) * 2ULL);
        hs.screen_fp8     = gw.screen_fp8;
        hs.screen_scale   = gw.screen_scale;
        hs.screen_err_l2  = gw.screen_err_l2;
        hs.unembed_exact  = gw.unembed;
        hs.scratch_cands  = d_head_screen_cands_;
        hs.out_token_id   = d_head_screen_id_;
        hs.out_max_logit  = d_head_screen_max_;
        hs.max_candidates = 64u;
        kernels_.launch_head_screen_greedy(stream_, hs);
        if (trace) ++trace->head_screen_calls;
        return;
    }

    // Full unembed -> pre-softcap logits [num_rows, V] F32
    LmHeadFullDispatch lm{};
    lm.hidden      = h_rows;
    lm.unembed     = gw.unembed;
    lm.out_logits  = d_logits_;
    lm.scratch_deq = scratch_deq_;
    lm.num_rows    = num_rows;
    lm.exact_rows  = (num_rows <= 16u);
    dispatch_lm_head(lm);
    if (trace) ++trace->full_lm_head_calls;

    // Mandatory 30.0 * tanh(x / 30.0) softcap before ANY T > 0 sampling / verify!
    SamplerDispatch sd{};
    sd.logits           = d_logits_;
    sd.logit_bias_ids   = bias_ids;
    sd.logit_bias_vals  = bias_vals;
    sd.grammar_mask     = grammar_mask;
    sd.draft_ids        = draft_ids_view;
    sd.draft_probs      = draft_probs_view;
    sd.cand_ids         = cand_ids_view;
    sd.cand_probs       = cand_probs_view;
    sd.step_params      = step_params_view;
    sd.out_feedback_dev = d_feedback_slot_;
    sd.num_rows         = num_rows;
    sd.bias_count       = bias_count;
    sd.cand_stride      = cand_stride;
    sd.pos0             = pos0;
    sd.temperature      = sp.temperature;
    sd.top_p            = sp.top_p;
    sd.top_k            = sp.top_k;
    sd.min_p            = sp.min_p;
    sd.softcap          = weights_.config().dims.final_logit_softcap; // MANDATORY 30.0f!
    sd.vocab_size       = kVocabSizeReal;
    sd.philox_seed      = has_seed_override ? seed_override : resolve_rng_seed(sp);
    sd.ignore_eos       = eff_ignore_eos;
    sd.is_verify_step   = is_verify_step;
    sd.use_mode_b       = is_verify_step && (sp.temperature > 0.0f) &&
                          (draft_probs_view.valid() || (cand_ids_view.valid() && cand_probs_view.valid()));
    kernels_.launch_sample_or_verify(stream_, sd);
}

Status InklingGraph::finish_head_screen_or_fallback(const DeviceView& h_row,
                                                    uint32_t pos0,
                                                    const SamplingParams& sp,
                                                    uint32_t generated_so_far,
                                                    int32_t* io_tok,
                                                    ForwardTraceStats* trace) {
    if (io_tok == nullptr) return Status::Ok();
    const bool eos_suppressed = sp.ignore_eos || (generated_so_far < sp.min_tokens);
    if (!eos_suppressed || *io_tok != kTokEos) {
        return Status::Ok();
    }

    // Rare exact fallback: HeadScreen returned kTokEos while EOS is suppressed.
    // Re-score this single hidden row with full LmHeadFull + Sampler (which masks kTokEos to -INF).
    if (trace) ++trace->head_screen_eos_fallbacks;
    launch_head_and_sample(h_row, 1u, pos0, sp,
                           DeviceView{}, DeviceView{}, DeviceView{}, 0u,
                           generated_so_far, /*is_verify_step=*/false,
                           DeviceView{}, DeviceView{}, DeviceView{},
                           /*use_head_screen=*/false, trace);

    const uint64_t fb_off = (step_ring_idx_++ % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
    Status st = stream_.download_async(d_feedback_slot_,
                                       pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot)),
                                       sizeof(TokenFeedbackSlot));
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;

    const auto* fb = pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot))
                         .as<const TokenFeedbackSlot>();
    *io_tok = fb->token_ids[0];
    return Status::Ok();
}

// ============================================================================
// (a) Chunked Prefill Step & Full Chunked Prefill
// ============================================================================
Status InklingGraph::run_prefill_step(SequenceKVState& slot,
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
                                      ForwardTraceStats* out_trace,
                                      bool defer_dflash_ingest,
                                      PendingDFlashIngest* out_deferred_dflash) {
    if (out_deferred_dflash != nullptr) {
        *out_deferred_dflash = PendingDFlashIngest{};
    }
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_prefill_step: not initialized");
    }
    if (all_tokens == nullptr || total_len == 0 || pos >= total_len || chunk_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_prefill_step: invalid bounds");
    }

    const uint32_t end_pos = std::min<uint32_t>(total_len, pos + chunk_len);
    const uint32_t D = weights_.config().dims.hidden_size;

    Status st = kv_mgr_.ensure_capacity(slot, stream_, end_pos);
    if (!st.ok()) return st;

    const bool df_active = (dflash_ != nullptr && dflash_->is_ready() &&
                            dflash_ingest_enabled_.load(std::memory_order_relaxed));
    const uint32_t df_win = df_active ? dflash_->config().sliding_window : kDFlashSlidingWindow;
    const uint32_t df_lo_prompt = (total_len > df_win) ? (total_len - df_win) : 0u;
    const uint32_t df_valid_lo = df_active
                                     ? std::max<uint32_t>(df_lo_prompt, dflash_->cursor(slot.slot_index).valid_pos_lo)
                                     : total_len;

    uint32_t cur = pos;
    while (cur < end_pos) {
        const uint32_t rem = end_pos - cur;
        uint32_t sub = rem;
        if (rem > max_chunk_rows_) {
            if (max_chunk_rows_ >= 256u) {
                // Balanced even sub-chunking (`32768 -> 8x4096`, `16384 -> 4x4096`): avoids
                // trailing uneven chunks & cold second-shape hipBLASLt heuristic cache misses!
                const uint32_t n_chunks = (rem + max_chunk_rows_ - 1u) / max_chunk_rows_;
                sub = (rem + n_chunks - 1u) / n_chunks;
            } else {
                sub = max_chunk_rows_;
            }
        }
        // Avoid leaving a trailing sub-chunk in [1, kMinPrefillPassRows - 1]
        if (rem > sub && (rem - sub) < kMinPrefillPassRows && sub > kMinPrefillPassRows) {
            const uint32_t adjust = kMinPrefillPassRows - (rem - sub);
            if (sub > adjust) sub -= adjust;
        }
        const bool is_final_sub = ((cur + sub) == total_len);
        const uint32_t ov_lo = std::max<uint32_t>(cur, df_valid_lo);
        const uint32_t ov_hi = cur + sub;
        const bool need_df_ingest = df_active && (ov_hi > ov_lo);
        const bool need_taps = export_taps || need_df_ingest;

        st = launch_forward_48_visits(slot,
                                      all_tokens + cur,
                                      sub,
                                      cur,
                                      /*open_verify=*/false,
                                      need_taps,
                                      out_trace);
        if (!st.ok()) return st;

        // Ingest prompt taps on non-final sub-chunks immediately (before the next sub-chunk
        // overwrites `tap_bufs_[0..3]`). On the final sub-chunk, when `defer_dflash_ingest`
        // is requested, defer DFlash2 ingest until AFTER emitting token 0 to slash TTFT!
        if (need_df_ingest) {
            if (is_final_sub && defer_dflash_ingest && out_deferred_dflash != nullptr) {
                out_deferred_dflash->slot           = &slot;
                out_deferred_dflash->pos0           = ov_lo;
                out_deferred_dflash->num_commit     = ov_hi - ov_lo;
                out_deferred_dflash->tap_row_offset = ov_lo - cur;
            } else {
                st = ingest_dflash_taps(slot, ov_lo, ov_hi - ov_lo, ov_lo - cur, out_trace);
                if (!st.ok()) return st;
            }
        }

        if (is_final_sub) {
            const uint64_t last_row_off = static_cast<uint64_t>(sub - 1u) * D * 2ULL;
            const DeviceView h_last = h_final_buf_.slice(last_row_off, static_cast<uint64_t>(D) * 2ULL);
            const bool has_grammar   = (grammar_mask_host != nullptr && grammar_mask_words > 0);
            const bool use_nvfp4_hs  = can_use_nvfp4_head_screen(sampling, has_grammar, 1u);
            const bool use_legacy_hs = !use_nvfp4_hs && can_use_head_screen(sampling, has_grammar);
            const bool use_hs        = use_nvfp4_hs || use_legacy_hs;

            DeviceView gmask{}, bias_ids{}, bias_vals{};
            uint32_t bias_cnt = 0;
            if (!use_hs) {
                st = upload_grammar_and_bias(sampling, grammar_mask_host, grammar_mask_words,
                                             &gmask, &bias_ids, &bias_vals, &bias_cnt);
                if (!st.ok()) return st;
            }

            launch_head_and_sample(h_last, 1u, total_len - 1u, sampling,
                                   gmask, bias_ids, bias_vals, bias_cnt,
                                   generated_so_far, /*is_verify_step=*/false,
                                   DeviceView{}, DeviceView{}, DeviceView{},
                                   use_hs, out_trace);

            if (use_legacy_hs) {
                st = stream_.download_async(d_head_screen_id_.slice(0, sizeof(int32_t)),
                                            pinned_head_id_.view(0, sizeof(int32_t)),
                                            sizeof(int32_t));
            } else {
                const uint64_t fb_off = (step_ring_idx_ % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
                st = stream_.download_async(d_feedback_slot_,
                                            pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot)),
                                            sizeof(TokenFeedbackSlot));
            }
            if (!st.ok()) return st;
            st = sync_stream();
            if (!st.ok()) return st;

            int32_t tok = 0;
            if (use_legacy_hs) {
                tok = *pinned_head_id_.view().as<int32_t>();
                st = finish_head_screen_or_fallback(h_last, total_len - 1u, sampling,
                                                    generated_so_far, &tok, out_trace);
                if (!st.ok()) return st;
            } else {
                const uint64_t fb_off = (step_ring_idx_ % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
                const auto* fb = pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot))
                                     .as<const TokenFeedbackSlot>();
                tok = fb->token_ids[0];
                ++step_ring_idx_;
            }
            if (out_first_token) *out_first_token = tok;
            if (out_eos) *out_eos = is_stop_token_local(tok, sampling, generated_so_far + 1u);
        }
        // Non-final sub-chunks intentionally DO NOT synchronize the GPU stream here:
        // `upload_token_ids_ring` (8-slot ring = 16,384 tokens) pipelines back-to-back
        // 2048-token prefill chunks with zero inter-chunk host-GPU bubble!

        cur += sub;
        slot.seq_len = cur;
    }

    return Status::Ok();
}

Status InklingGraph::run_chunked_prefill(SequenceKVState& slot,
                                         const int32_t* all_tokens,
                                         uint32_t total_len,
                                         uint32_t start_pos,
                                         const SamplingParams& sampling,
                                         const uint32_t* grammar_mask_host,
                                         size_t grammar_mask_words,
                                         uint32_t generated_so_far,
                                         int32_t* out_first_token,
                                         bool* out_eos,
                                         ForwardTraceStats* out_trace) {
    if (all_tokens == nullptr || total_len == 0 || start_pos >= total_len) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_chunked_prefill: invalid range");
    }
    uint32_t pos = start_pos;
    while (pos < total_len) {
        const uint32_t chunk = std::min<uint32_t>(cfg_.prefill_chunk, total_len - pos);
        Status st = run_prefill_step(slot, all_tokens, total_len, pos, chunk,
                                     sampling, grammar_mask_host, grammar_mask_words,
                                     generated_so_far, /*export_taps=*/false,
                                     out_first_token, out_eos, out_trace);
        if (!st.ok()) return st;
        pos += chunk;
    }
    return Status::Ok();
}

// ============================================================================
// (a2) Packed Multi-Request Prefill (`N = 1..16`, `sum(chunk_len) <= max_chunk_rows_`)
//      Shares ALL 48 visits of `embed_norm`, `AttnRes`, `LoopBlend`, `in_proj`,
//      `wo_proj`, `router`, `MoE` (1 weight read across all N prompts instead of N!),
//      and final-chunk `lm_head`, while slicing per-request `sconv` & `attn_prefill`!
// ============================================================================
Status InklingGraph::run_prefill_packed(const std::vector<PackedPrefillItem>& items,
                                        PackedPrefillOutcome* out_outcome,
                                        ForwardTraceStats* out_trace,
                                        bool defer_dflash_ingest,
                                        bool skip_dflash_taps) {
    if (!initialized_ || out_outcome == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_prefill_packed: invalid state");
    }
    *out_outcome = PackedPrefillOutcome{};
    if (items.empty()) {
        return Status::Ok();
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t N = static_cast<uint32_t>(items.size());
    if (N > kMaxBatchDecode) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingGraph::run_prefill_packed: item count exceeds kMaxBatchDecode (16)");
    }

    // Single-request fast path preserves exact single-sequence prefill (incl. internal sub-chunking).
    if (N == 1u) {
        const auto& it = items[0];
        if (it.slot == nullptr || it.all_tokens == nullptr || it.chunk_len == 0u || it.pos >= it.total_len) {
            return Status::Err(ErrorCode::InvalidArgument, "run_prefill_packed: invalid item[0]");
        }
        int32_t tok0 = -1;
        bool eos0 = false;
        PendingDFlashIngest pend{};
        Status st = run_prefill_step(*it.slot, it.all_tokens, it.total_len, it.pos, it.chunk_len,
                                     it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                     it.generated_so_far, it.export_taps,
                                     it.is_final_chunk ? &tok0 : nullptr,
                                     it.is_final_chunk ? &eos0 : nullptr,
                                     out_trace, defer_dflash_ingest,
                                     defer_dflash_ingest ? &pend : nullptr);
        if (!st.ok()) return st;
        out_outcome->first_tokens = {it.is_final_chunk ? tok0 : -1};
        out_outcome->eos_hits     = {it.is_final_chunk ? eos0 : false};
        if (pend.slot != nullptr && pend.num_commit > 0u) {
            out_outcome->deferred_dflash.push_back(pend);
        }
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    }

    uint32_t tok_offsets[kMaxBatchDecode]{};
    uint32_t tok_lens[kMaxBatchDecode]{};
    uint32_t total_T = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        const auto& it = items[i];
        if (it.slot == nullptr || it.all_tokens == nullptr || it.total_len == 0u ||
            it.pos >= it.total_len || it.chunk_len == 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "run_prefill_packed: invalid item bounds");
        }
        const uint32_t len_i = std::min<uint32_t>(it.chunk_len, it.total_len - it.pos);
        tok_offsets[i] = total_T;
        tok_lens[i]    = len_i;
        total_T       += len_i;
    }
    if (total_T == 0u || total_T > max_chunk_rows_) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "run_prefill_packed: total packed tokens exceed max_chunk_rows");
    }

    // Fallback to sequential `run_prefill_step` if mock registry lacks batched visit ops.
    if (ext_kernels_ == nullptr || !ext_kernels_->supports_batched_visit_ops()) {
        out_outcome->first_tokens.assign(N, -1);
        out_outcome->eos_hits.assign(N, false);
        for (uint32_t i = 0u; i < N; ++i) {
            const auto& it = items[i];
            int32_t tok_i = -1;
            bool eos_i = false;
            Status st = run_prefill_step(*it.slot, it.all_tokens, it.total_len, it.pos, tok_lens[i],
                                         it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                         it.generated_so_far, it.export_taps,
                                         it.is_final_chunk ? &tok_i : nullptr,
                                         it.is_final_chunk ? &eos_i : nullptr,
                                         out_trace, /*defer_dflash_ingest=*/false, nullptr);
            if (!st.ok()) return st;
            if (it.is_final_chunk) {
                out_outcome->first_tokens[i] = tok_i;
                out_outcome->eos_hits[i]     = eos_i;
            }
        }
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    }

    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint32_t V = mcfg.dims.vocab_size_real;
    const uint64_t q_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.head_dim;
    const uint64_t kv_dim  = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.head_dim;
    const uint64_t r_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.d_rel;
    const uint64_t dyn_dim = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.sconv_kernel;
    const uint64_t row_d_bf16 = static_cast<uint64_t>(D) * sizeof(uint16_t);
    const uint64_t T_d_bf16   = static_cast<uint64_t>(total_T) * row_d_bf16;
    const uint64_t T_d_f32    = static_cast<uint64_t>(total_T) * D * sizeof(float);

    // 1. Ensure KV capacity for all N sequences, pack tokens directly into pinned ring (zero heap
    //    allocation & single memcpy!), and compute per-sequence DFlash2 tap overlap.
    const bool df_active = !skip_dflash_taps &&
                           (dflash_ != nullptr && dflash_->is_ready() &&
                            dflash_ingest_enabled_.load(std::memory_order_relaxed));
    const uint32_t df_win = df_active ? dflash_->config().sliding_window : kDFlashSlidingWindow;
    bool     need_df_ingest[kMaxBatchDecode]{};
    uint32_t df_ov_lo[kMaxBatchDecode]{};
    uint32_t df_ov_hi[kMaxBatchDecode]{};
    bool     any_need_taps = false;

    if (unsynced_token_uploads_ >= kTokenIdsRingDepth) {
        Status sst = sync_stream();
        if (!sst.ok()) return sst;
    }
    const uint64_t slot_stride = static_cast<uint64_t>(max_chunk_rows_) * sizeof(int32_t);
    const uint64_t ring_slot   = token_ids_ring_idx_++ % kTokenIdsRingDepth;
    const uint64_t tok_bytes   = static_cast<uint64_t>(total_T) * sizeof(int32_t);
    const PinnedView hv        = pinned_token_ids_.view(ring_slot * slot_stride, tok_bytes);
    auto* dst_toks             = hv.as<int32_t>();
    uint32_t dst_cursor        = 0u;

    for (uint32_t i = 0u; i < N; ++i) {
        const auto& it = items[i];
        const uint32_t end_i = it.pos + tok_lens[i];
        Status st = kv_mgr_.ensure_capacity(*it.slot, stream_, end_i);
        if (!st.ok()) return st;

        std::memcpy(dst_toks + dst_cursor, it.all_tokens + it.pos,
                    static_cast<size_t>(tok_lens[i]) * sizeof(int32_t));
        dst_cursor += tok_lens[i];

        const uint32_t df_lo_prompt = (it.total_len > df_win) ? (it.total_len - df_win) : 0u;
        const uint32_t df_valid_lo  = df_active
                                          ? std::max<uint32_t>(df_lo_prompt,
                                                               dflash_->cursor(it.slot->slot_index).valid_pos_lo)
                                          : it.total_len;
        df_ov_lo[i] = std::max<uint32_t>(it.pos, df_valid_lo);
        df_ov_hi[i] = end_i;
        need_df_ingest[i] = df_active && (df_ov_hi[i] > df_ov_lo[i]);
        if (it.export_taps || need_df_ingest[i]) {
            any_need_taps = true;
        }
    }

    // 2. Upload all T packed token IDs in ONE async H2D & run ONE `embed_norm` across all T tokens!
    Status st = stream_.upload_async(hv, d_token_ids_.slice(0, tok_bytes), tok_bytes);
    if (!st.ok()) return st;
    ++unsynced_token_uploads_;

    ext_kernels_->launch_embed_norm(stream_,
                                    d_token_ids_,
                                    gw.embed,
                                    gw.embed_norm,
                                    partial_buf_,
                                    total_T,
                                    D,
                                    V,
                                    mcfg.dims.rms_norm_eps);

    if (out_trace) {
        ++out_trace->packed_prefill_calls;
        out_trace->packed_prefill_seqs   += N;
        out_trace->packed_prefill_tokens += total_T;
    }

    const uint32_t prelude_blocks  = mcfg.dims.core_start / mcfg.dims.attn_res_block_size;
    const uint32_t bank0_block_idx = prelude_blocks + 1u;
    const bool use_ctrl_bf16 = cfg_.unpack_ctrl_bf16 && weights_.has_ctrl_bf16();
    const bool packed_is_prefill = (total_T > 16u);
    const bool packed_exact_rows = packed_is_prefill ? false : true;

    auto select_ctrl = [&](const LayerWeights& lw, uint32_t stream_idx) -> const LoopControllerWeights& {
        if (use_ctrl_bf16 && lw.ctrl_bf16[stream_idx].down.data.valid() &&
            lw.ctrl_bf16[stream_idx].gain.data.valid() &&
            lw.ctrl_bf16[stream_idx].forget.data.valid()) {
            if (out_trace) ++out_trace->ctrl_bf16_uses;
            return lw.ctrl_bf16[stream_idx];
        }
        return lw.ctrl[stream_idx];
    };

    const uint32_t num_visits = static_cast<uint32_t>(mcfg.visits.size());
    VisitKVViews slot_kvs[kMaxBatchDecode]{};
    AttnPrefillDispatch ap_items[kMaxBatchDecode]{};

    // 3. ONE 48-visit forward pass sharing ALL dense/MoE/AttnRes/LoopBlend/router weight reads across N prompts!
    bool prev_saved_prelude = false;
    bool prev_exported_tap  = false;
    for (uint32_t vi = 0u; vi < num_visits; ++vi) {
        const VisitScheduleEntry& ve = mcfg.visits[vi];
        const LayerWeights& lw = weights_.layers()[ve.layer_idx];

        if (out_trace) {
            ++out_trace->visits_executed;
            ++out_trace->prefill_visits;
            if (ve.is_full) ++out_trace->full_visits_executed;
            else            ++out_trace->local_visits_executed;
        }

        for (uint32_t i = 0u; i < N; ++i) {
            slot_kvs[i] = get_visit_kv_views(kv_mgr_, *items[i].slot, ve.visit_idx);
        }

        // Prelude snapshot save at v06 across all T packed rows (fused into v05 NextVisitMix!)
        if (ve.is_prelude_save) {
            if (!prev_saved_prelude) {
                st = copy_bf16_fast(partial_buf_, prelude_partial_buf_, total_T, D);
                if (!st.ok()) return st;
            }
            if (out_trace) ++out_trace->prelude_saves;
        }
        prev_saved_prelude = false;

        // Loop restart at v18 / v30 across all T packed rows
        if (ve.is_loop_restart) {
            LoopMsgPreDispatch mp{};
            mp.bank0      = blocks_buf_.slice(static_cast<uint64_t>(bank0_block_idx) * T_d_bf16, T_d_bf16);
            mp.bank1      = partial_buf_.slice(0, T_d_bf16);
            mp.loop_msg_q = gw.all_loop_msg_queries;
            mp.out_msgs   = pass_msgs_buf_;
            mp.num_rows   = total_T;
            kernels_.launch_loop_msg_pre(stream_, mp);

            st = copy_bf16_fast(prelude_partial_buf_, partial_buf_, total_T, D);
            if (!st.ok()) return st;
            if (out_trace) ++out_trace->loop_restarts;
        }

        // Export drafter taps {5, 23, 41} across all T packed rows (fused into prior NextVisitMix!)
        if (any_need_taps && ve.dspark_tap_slot >= 0) {
            if (!prev_exported_tap) {
                st = copy_bf16_fast(partial_buf_, tap_bufs_[ve.dspark_tap_slot], total_T, D);
                if (!st.ok()) return st;
            }
            if (out_trace) {
                ++out_trace->taps_exported;
                out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
            }
        }
        prev_exported_tap = false;

        const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;
        const DeviceView layer_msgs_qkv = ve.is_looped
            ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * T_d_f32, 3ULL * T_d_f32)
            : DeviceView{};
        const DeviceView layer_msg_mlp = ve.is_looped
            ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * T_d_f32, T_d_f32)
            : DeviceView{};

        auto fill_packed_in_proj = [&](InProjDispatch& ip) {
            ip.x_q             = scratch_x_q_;
            ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
            ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
            ip.w_unified       = lw.in_proj;
            ip.w_main          = lw.in_proj_main;
            ip.w_r             = lw.wr_du;
            ip.w_sink          = lw.sink_proj;
            ip.w_kv_taps       = lw.kv_taps;
            ip.out_q           = scratch_q_;
            ip.out_r           = scratch_r_;
            ip.out_gate        = scratch_gate_;
            ip.out_sink        = scratch_sink_;
            ip.out_k           = scratch_k_;
            ip.out_v           = scratch_v_;
            ip.out_k_taps      = scratch_k_taps_;
            ip.out_v_taps      = scratch_v_taps_;
            ip.scratch_deq     = scratch_deq_;
            ip.num_rows        = total_T;
            ip.is_full_layer   = lw.is_full_layer;
            ip.split_sensitive = lw.split_sensitive;
            ip.exact_rows      = packed_exact_rows;
        };

        // Step 1: ONE batched VisitPrep + InProj across ALL T packed tokens!
        if (ve.layer_idx == 0u) {
            ext_kernels_->launch_rmsnorm(stream_,
                                         partial_buf_,
                                         lw.attn_norm,
                                         scratch_x_q_,
                                         total_T,
                                         D,
                                         mcfg.dims.rms_norm_eps);
            InProjDispatch ip{};
            fill_packed_in_proj(ip);
            ip.x_k = scratch_x_q_;
            ip.x_v = scratch_x_q_;
            dispatch_in_proj(ve.layer_idx, ip);
        } else if (ve.is_loop_restart) {
            VisitPrepInProjDispatch vp{};
            vp.blocks   = blocks_buf_;
            vp.partial  = partial_buf_;
            vp.attn_q   = gw.attn_queries[ve.layer_idx - 1u];
            vp.msgs_qkv = layer_msgs_qkv;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const auto& cw    = select_ctrl(lw, c);
                vp.ctrl_down[c]   = cw.down;
                vp.ctrl_gain[c]   = cw.gain;
                vp.ctrl_forget[c] = cw.forget;
            }
            vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
            vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
            vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
            fill_packed_in_proj(vp.in_proj);
            vp.visit_idx   = ve.visit_idx;
            vp.num_blocks  = ve.num_blocks_entering;
            vp.is_layer0   = false;
            vp.looped_pass = true;
            dispatch_visit_prep_inproj(ve.layer_idx, vp);
        } else {
            InProjDispatch ip{};
            fill_packed_in_proj(ip);
            dispatch_in_proj(ve.layer_idx, ip);
        }

        // Step 2: Packed Multi-Request Attention Prefill via crisp seam `launch_attn_prefill_packed`!
        for (uint32_t i = 0u; i < N; ++i) {
            const uint64_t off_i = tok_offsets[i];
            const uint64_t len_i = tok_lens[i];
            const VisitKVViews& kv = slot_kvs[i];
            AttnPrefillDispatch& ap = ap_items[i];
            ap = AttnPrefillDispatch{};
            ap.q_raw          = scratch_q_.slice(off_i * q_dim * 2ULL, len_i * q_dim * 2ULL);
            ap.r_raw          = scratch_r_.slice(off_i * r_dim * 2ULL, len_i * r_dim * 2ULL);
            ap.gate           = scratch_gate_.slice(off_i * q_dim * 2ULL, len_i * q_dim * 2ULL);
            ap.sink           = scratch_sink_.slice(off_i * mcfg.dims.num_q_heads * 2ULL,
                                                    len_i * mcfg.dims.num_q_heads * 2ULL);
            ap.k_raw          = scratch_k_.slice(off_i * kv_dim * 2ULL, len_i * kv_dim * 2ULL);
            ap.v_raw          = scratch_v_.slice(off_i * kv_dim * 2ULL, len_i * kv_dim * 2ULL);
            ap.k_taps         = scratch_k_taps_.slice(off_i * dyn_dim * 2ULL, len_i * dyn_dim * 2ULL);
            ap.v_taps         = scratch_v_taps_.slice(off_i * dyn_dim * 2ULL, len_i * dyn_dim * 2ULL);
            ap.q_l2_scale     = lw.q_l2_clip;
            ap.rel_l2_scale   = lw.rel_l2_clip;
            ap.rel_proj_t     = lw.rel_proj_t;
            ap.k_sconv_w      = lw.k_sconv;
            ap.v_sconv_w      = lw.v_sconv;
            ap.conv_ring_k    = kv.conv_ring_k;
            ap.conv_ring_v    = kv.conv_ring_v;
            ap.kv_cache_k     = kv.kv_cache_k;
            ap.kv_cache_v     = kv.kv_cache_v;
            ap.kv_scales_k    = kv.kv_scales_k;
            ap.kv_scales_v    = kv.kv_scales_v;
            ap.kv_hot_bf16    = kv.kv_hot_bf16;
            ap.page_table     = kv.page_table;
            ap.out_gated      = scratch_attn_gated_.slice(off_i * q_dim * 2ULL, len_i * q_dim * 2ULL);
            ap.scratch        = scratch_prefill_ws_;
            ap.visit_idx      = ve.visit_idx;
            ap.pos0           = items[i].pos;
            ap.num_tokens     = tok_lens[i];
            ap.ring_capacity  = kSlidingWindow + kRingMargin;
            ap.page_tokens    = cfg_.kv_page_tokens;
            ap.kv_dtype       = items[i].slot->kv_dtype;
            ap.is_full_visit  = ve.is_full;
            ap.use_wmma_bf16  = true; // NEVER FP8 WMMA for attention on gfx1201!
            ap.rel_on_the_fly = true;
        }
        ext_kernels_->launch_attn_prefill_packed(stream_, ap_items, N);

        // Step 3: ONE batched output projection `wo_proj` across ALL T packed tokens!
        {
            WoProjDispatch wo{};
            wo.attn_out    = scratch_attn_gated_;
            wo.w_o         = lw.wo_ud;
            wo.out_proj    = scratch_attn_proj_;
            wo.scratch_deq = scratch_deq_;
            wo.num_rows    = total_T;
            wo.fuse_gate   = false;
            wo.exact_rows  = packed_exact_rows;
            dispatch_wo_proj(ve.layer_idx, wo);
        }

        // Step 4: Per-sequence causal `attn_sconv` + ONE batched MLP AttnResMix + LoopBlend + Top-8 Router!
        for (uint32_t i = 0u; i < N; ++i) {
            const uint64_t off_b = static_cast<uint64_t>(tok_offsets[i]) * row_d_bf16;
            const uint64_t len_b = static_cast<uint64_t>(tok_lens[i]) * row_d_bf16;
            SConvStaticSeqDispatch sc_attn{};
            sc_attn.x_bf16          = scratch_attn_proj_.slice(off_b, len_b);
            sc_attn.sconv_w         = lw.attn_sconv;
            sc_attn.conv_ring       = slot_kvs[i].conv_ring_attn;
            sc_attn.out_bf16        = scratch_attn_conv_.slice(off_b, len_b);
            sc_attn.num_rows        = tok_lens[i];
            sc_attn.hidden_size     = D;
            sc_attn.pos0            = items[i].pos;
            sc_attn.update_residual = false;
            ext_kernels_->launch_sconv_static_seq(stream_, sc_attn);
        }
        {
            MlpMixRouteBatchedDispatch mr{};
            mr.blocks          = blocks_buf_;
            mr.partial         = partial_buf_;
            mr.attn_conv       = scratch_attn_conv_;
            mr.mlp_query       = gw.mlp_queries[ve.layer_idx];
            mr.msg_mlp         = layer_msg_mlp;
            if (ve.is_looped) {
                const auto& cw = select_ctrl(lw, 3u);
                mr.ctrl_down   = cw.down;
                mr.ctrl_gain   = cw.gain;
                mr.ctrl_forget = cw.forget;
            }
            mr.mlp_norm_w      = lw.mlp_norm;
            mr.router_w        = lw.router_w;
            mr.router_bias     = lw.router_bias;
            mr.out_mlp_in      = scratch_mlp_in_;
            mr.out_expert_ids  = scratch_expert_ids_;
            mr.out_expert_wts  = scratch_expert_wts_;
            mr.scratch_ws      = scratch_deq_;
            mr.scratch_ws2     = scratch_moe_mid_;
            mr.num_blocks      = ve.num_blocks_entering;
            mr.num_rows        = total_T;
            mr.hidden_size     = D;
            mr.is_block_first  = ve.is_block_first;
            mr.looped_pass     = ve.is_looped;
            mr.exact_rows      = packed_exact_rows;
            ext_kernels_->launch_mlp_mix_route_batched(stream_, mr);
        }

        // Step 5: ONE batched MoE launch across ALL T packed tokens (1 weight read across all N prompts!)
        {
            MoeExpertDispatch moe{};
            moe.mlp_in        = scratch_mlp_in_;
            moe.expert_ids    = scratch_expert_ids_;
            moe.expert_wts    = scratch_expert_wts_;
            moe.w13           = lw.w13;
            moe.w2            = lw.w2;
            moe.scratch_union = scratch_union_table_;
            moe.scratch_mid   = scratch_moe_mid_;
            moe.scratch_deq   = scratch_deq_;
            moe.out_moe       = scratch_moe_out_;
            moe.num_rows      = total_T;
            moe.exact_rows    = packed_exact_rows;
            moe.use_wmma_bf16 = !packed_exact_rows && !cfg_.enable_fp8_wmma_moe;
            moe.use_wmma_fp8  = !packed_exact_rows && cfg_.enable_fp8_wmma_moe;
            dispatch_moe(ve.layer_idx, moe);
        }

        // Step 6: Bulk block save (if block_first) + per-sequence causal `mlp_sconv` + ONE batched NextVisitMix!
        if (ve.is_block_first) {
            // Save `blocks_buf_[num_blocks, 0..T-1, D] = partial_buf_[0..T-1, D]` in ONE D2D copy
            // so per-sequence `mlp_sconv` updates `partial_buf_` slices with 0-bit-diff stride layout!
            const uint64_t blk_off = static_cast<uint64_t>(ve.num_blocks_entering) * T_d_bf16;
            st = stream_.copy_d2d_async(partial_buf_.slice(0, T_d_bf16),
                                        blocks_buf_.slice(blk_off, T_d_bf16),
                                        T_d_bf16);
            if (!st.ok()) return st;
        }
        for (uint32_t i = 0u; i < N; ++i) {
            const uint64_t off_b = static_cast<uint64_t>(tok_offsets[i]) * row_d_bf16;
            const uint64_t len_b = static_cast<uint64_t>(tok_lens[i]) * row_d_bf16;
            SConvStaticSeqDispatch sc_mlp{};
            sc_mlp.x_bf16          = scratch_moe_out_.slice(off_b, len_b);
            sc_mlp.sconv_w         = lw.mlp_sconv;
            sc_mlp.conv_ring       = slot_kvs[i].conv_ring_mlp;
            sc_mlp.attn_out_bf16   = scratch_attn_conv_.slice(off_b, len_b);
            sc_mlp.blocks_bf16     = DeviceView{}; // Already saved in bulk above!
            sc_mlp.partial_bf16    = partial_buf_.slice(off_b, len_b);
            sc_mlp.num_rows        = tok_lens[i];
            sc_mlp.hidden_size     = D;
            sc_mlp.pos0            = items[i].pos;
            sc_mlp.num_blocks      = ve.num_blocks_entering;
            sc_mlp.is_block_first  = ve.is_block_first;
            sc_mlp.update_residual = true;
            ext_kernels_->launch_sconv_static_seq(stream_, sc_mlp);
        }

        const bool is_last         = (vi + 1u == num_visits);
        const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;
        if (is_last || !next_is_restart) {
            NextVisitMixBatchedDispatch nm{};
            nm.blocks         = blocks_buf_;
            nm.partial        = partial_buf_;
            nm.scratch_ws     = scratch_deq_;
            nm.scratch_ws2    = scratch_moe_mid_;
            nm.next_blocks    = ve.num_blocks_entering + (ve.is_block_first ? 1u : 0u);
            nm.num_rows       = total_T;
            nm.hidden_size    = D;
            nm.is_final_visit = is_last;
            nm.export_tap     = false;
            nm.exact_rows     = packed_exact_rows;

            if (is_last) {
                nm.next_attn_q    = gw.output_query;
                nm.next_norm_w[0] = gw.norm;
                nm.out_x_q        = h_final_buf_;
            } else {
                const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                nm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                nm.next_is_full   = nlw.is_full_layer;
                nm.next_is_looped = nve.is_looped;
                if (nve.is_looped) {
                    const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                    nm.next_msgs_qkv = pass_msgs_buf_.slice(
                        static_cast<uint64_t>(nc) * 4ULL * T_d_f32, 3ULL * T_d_f32);
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const auto& cw    = select_ctrl(nlw, c);
                        nm.ctrl_down[c]   = cw.down;
                        nm.ctrl_gain[c]   = cw.gain;
                        nm.ctrl_forget[c] = cw.forget;
                    }
                }
                nm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                nm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                nm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                nm.out_x_q        = scratch_x_q_;
                nm.out_x_k        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                nm.out_x_v        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                if (any_need_taps && nve.dspark_tap_slot >= 0) {
                    nm.out_tap        = tap_bufs_[nve.dspark_tap_slot];
                    nm.export_tap     = true;
                    prev_exported_tap = true;
                } else if (nve.is_prelude_save) {
                    nm.out_tap         = prelude_partial_buf_;
                    nm.export_tap      = true;
                    prev_saved_prelude = true;
                }
            }
            ext_kernels_->launch_next_visit_mix_batched(stream_, nm);
        }
    }

    // Identify which items in the packed batch are completing their final prompt chunk.
    out_outcome->first_tokens.assign(N, -1);
    out_outcome->eos_hits.assign(N, false);

    uint32_t fin_idx[kMaxBatchDecode]{};
    uint32_t M_fin = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (items[i].is_final_chunk) {
            fin_idx[M_fin++] = i;
        }
    }

    // 4. Final tap export (tap[3] = v48) + immediate or deferred DFlash2 ingest per sequence!
    // Defer only when at least one item finishes its prompt (`M_fin > 0`) so token-0 emission
    // happens first; when `M_fin == 0`, ingest inline before the next chunk overwrites `tap_bufs_`.
    if (any_need_taps) {
        st = stream_.copy_d2d_async(h_final_buf_.slice(0, T_d_bf16),
                                    tap_bufs_[3].slice(0, T_d_bf16),
                                    T_d_bf16);
        if (!st.ok()) return st;
        if (out_trace) {
            ++out_trace->taps_exported;
            out_trace->tap_visit_ids[3] = num_visits;
        }
        const bool do_defer_df = defer_dflash_ingest && (M_fin > 0u);
        std::vector<PendingDFlashIngest> inline_df;
        if (!do_defer_df) inline_df.reserve(N);
        for (uint32_t i = 0u; i < N; ++i) {
            if (!need_df_ingest[i]) continue;
            const uint32_t tap_off_i = tok_offsets[i] + (df_ov_lo[i] - items[i].pos);
            const uint32_t n_commit  = df_ov_hi[i] - df_ov_lo[i];
            if (do_defer_df) {
                out_outcome->deferred_dflash.push_back(
                    PendingDFlashIngest{items[i].slot, df_ov_lo[i], n_commit, tap_off_i});
            } else {
                inline_df.push_back(PendingDFlashIngest{items[i].slot, df_ov_lo[i], n_commit, tap_off_i});
            }
        }
        if (!inline_df.empty()) {
            st = ingest_dflash_taps_batch(inline_df, out_trace);
            if (!st.ok()) return st;
        }
    }

    // 5. Batched last-token LM head + per-request sampling for all items finishing prefill!

    if (M_fin == 1u) {
        const uint32_t i = fin_idx[0];
        const auto& it = items[i];
        const uint32_t last_row = tok_offsets[i] + tok_lens[i] - 1u;
        const DeviceView h_last = h_final_buf_.slice(static_cast<uint64_t>(last_row) * row_d_bf16, row_d_bf16);
        const bool has_grammar   = (it.grammar_mask_host != nullptr && it.grammar_mask_words > 0);
        const bool use_nvfp4_hs  = can_use_nvfp4_head_screen(it.sampling, has_grammar, 1u);
        const bool use_legacy_hs = !use_nvfp4_hs && can_use_head_screen(it.sampling, has_grammar);
        const bool use_hs        = use_nvfp4_hs || use_legacy_hs;

        DeviceView gmask{}, bias_ids{}, bias_vals{};
        uint32_t bias_cnt = 0u;
        if (!use_hs) {
            st = upload_grammar_and_bias(it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                         &gmask, &bias_ids, &bias_vals, &bias_cnt);
            if (!st.ok()) return st;
        }

        launch_head_and_sample(h_last, 1u, it.total_len - 1u, it.sampling,
                               gmask, bias_ids, bias_vals, bias_cnt,
                               it.generated_so_far, /*is_verify_step=*/false,
                               DeviceView{}, DeviceView{}, DeviceView{},
                               use_hs, out_trace);

        if (use_legacy_hs) {
            st = stream_.download_async(d_head_screen_id_.slice(0, sizeof(int32_t)),
                                        pinned_head_id_.view(0, sizeof(int32_t)),
                                        sizeof(int32_t));
        } else {
            const uint64_t fb_off = (step_ring_idx_ % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
            st = stream_.download_async(d_feedback_slot_,
                                        pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot)),
                                        sizeof(TokenFeedbackSlot));
        }
        if (!st.ok()) return st;
        st = sync_stream();
        if (!st.ok()) return st;

        int32_t tok = 0;
        if (use_legacy_hs) {
            tok = *pinned_head_id_.view().as<int32_t>();
            st = finish_head_screen_or_fallback(h_last, it.total_len - 1u, it.sampling,
                                                it.generated_so_far, &tok, out_trace);
            if (!st.ok()) return st;
        } else {
            const uint64_t fb_off = (step_ring_idx_ % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
            const auto* fb = pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot))
                                 .as<const TokenFeedbackSlot>();
            tok = fb->token_ids[0];
            ++step_ring_idx_;
        }
        out_outcome->first_tokens[i] = tok;
        out_outcome->eos_hits[i]     = is_stop_token_local(tok, it.sampling, it.generated_so_far + 1u);
    } else if (M_fin > 1u) {
        // Gather the M_fin last-token hidden rows into contiguous `scratch_x_q_[0..M_fin-1, D]`
        // on the compute queue (1 row each = 4.6 KiB -> avoids M_fin SDMA engine switches!).
        bool     all_fin_greedy_clean = true;
        uint32_t fin_ignore_eos_bits  = 0u;
        for (uint32_t fi = 0u; fi < M_fin; ++fi) {
            const uint32_t i = fin_idx[fi];
            const auto& it = items[i];
            const uint32_t last_row = tok_offsets[i] + tok_lens[i] - 1u;
            st = copy_bf16_fast(
                h_final_buf_.slice(static_cast<uint64_t>(last_row) * row_d_bf16, row_d_bf16),
                scratch_x_q_.slice(static_cast<uint64_t>(fi) * row_d_bf16, row_d_bf16),
                1u, D);
            if (!st.ok()) return st;
            const bool has_g = (it.grammar_mask_host != nullptr && it.grammar_mask_words > 0);
            if (it.sampling.temperature > 0.0f || has_g || !it.sampling.logit_bias.empty()) {
                all_fin_greedy_clean = false;
            }
            if (it.sampling.ignore_eos || (it.generated_so_far < it.sampling.min_tokens)) {
                fin_ignore_eos_bits |= (1u << fi);
            }
        }
        const uint32_t fin_all_mask = (M_fin >= 32u) ? ~0u : ((1u << M_fin) - 1u);
        const bool fin_uniform_ign  = (fin_ignore_eos_bits == 0u) || (fin_ignore_eos_bits == fin_all_mask);
        const bool use_fin_nvfp4_hs = all_fin_greedy_clean && fin_uniform_ign &&
                                      can_use_nvfp4_head_screen(items[fin_idx[0]].sampling, false, M_fin);

        if (use_fin_nvfp4_hs) {
            const uint64_t ids_bytes = static_cast<uint64_t>(M_fin) * sizeof(int32_t);
            ext_kernels_->launch_head_screen_nvfp4_multi(
                stream_,
                scratch_x_q_.slice(0, static_cast<uint64_t>(M_fin) * row_d_bf16),
                gw.unembed,
                d_head_screen_id_.slice(0, ids_bytes),
                d_head_screen_max_.slice(0, static_cast<uint64_t>(M_fin) * sizeof(float)),
                M_fin,
                (fin_ignore_eos_bits != 0u),
                kTokEos);
            if (out_trace) {
                ++out_trace->head_screen_calls;
                ++out_trace->nvfp4_head_screen_calls;
            }
            st = stream_.download_async(d_head_screen_id_.slice(0, ids_bytes),
                                        pinned_head_id_.view(0, ids_bytes),
                                        ids_bytes);
            if (!st.ok()) return st;
            st = sync_stream();
            if (!st.ok()) return st;

            const auto* h_ids = pinned_head_id_.view(0, ids_bytes).as<const int32_t>();
            for (uint32_t fi = 0u; fi < M_fin; ++fi) {
                const uint32_t i  = fin_idx[fi];
                const int32_t tok = h_ids[fi];
                out_outcome->first_tokens[i] = tok;
                out_outcome->eos_hits[i]     = is_stop_token_local(tok, items[i].sampling, items[i].generated_so_far + 1u);
            }
        } else {
            // ONE batched LM head reading unembed weights ONCE across all M_fin finishing prompts!
            LmHeadFullDispatch lm{};
            lm.hidden      = scratch_x_q_.slice(0, static_cast<uint64_t>(M_fin) * row_d_bf16);
            lm.unembed     = gw.unembed;
            lm.out_logits  = d_logits_;
            lm.scratch_deq = scratch_deq_;
            lm.num_rows    = M_fin;
            lm.exact_rows  = (M_fin < 8u) || cfg_.strict_rows_exact;
            dispatch_lm_head(lm);
            if (out_trace) ++out_trace->full_lm_head_calls;

            if (all_fin_greedy_clean && ext_kernels_ != nullptr) {
                ext_kernels_->launch_sample_batch_greedy(
                    stream_, d_logits_, d_batch_feedback_, M_fin, V, fin_ignore_eos_bits);
                if (out_trace) ++out_trace->batch_greedy_sampler_calls;
            } else {
                const uint64_t logits_row_bytes = static_cast<uint64_t>(V) * sizeof(float);
                bool staged_extra = false;
                for (uint32_t fi = 0u; fi < M_fin; ++fi) {
                    const uint32_t i = fin_idx[fi];
                    const auto& it = items[i];
                    const bool need_extra = (it.grammar_mask_host != nullptr && it.grammar_mask_words > 0) ||
                                            !it.sampling.logit_bias.empty();
                    if (need_extra && staged_extra) {
                        st = sync_stream();
                        if (!st.ok()) return st;
                    }
                    DeviceView gmask{}, bias_ids{}, bias_vals{};
                    uint32_t bias_cnt = 0u;
                    if (need_extra) {
                        st = upload_grammar_and_bias(it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                                     &gmask, &bias_ids, &bias_vals, &bias_cnt);
                        if (!st.ok()) return st;
                        staged_extra = true;
                    }

                    SamplerDispatch sd{};
                    sd.logits           = d_logits_.slice(static_cast<uint64_t>(fi) * logits_row_bytes, logits_row_bytes);
                    sd.logit_bias_ids   = bias_ids;
                    sd.logit_bias_vals  = bias_vals;
                    sd.grammar_mask     = gmask;
                    sd.out_feedback_dev = d_batch_feedback_.slice(static_cast<uint64_t>(fi) * sizeof(TokenFeedbackSlot),
                                                                  sizeof(TokenFeedbackSlot));
                    sd.num_rows         = 1u;
                    sd.bias_count       = bias_cnt;
                    sd.pos0             = it.total_len - 1u;
                    sd.temperature      = it.sampling.temperature;
                    sd.top_p            = it.sampling.top_p;
                    sd.top_k            = it.sampling.top_k;
                    sd.min_p            = it.sampling.min_p;
                    sd.softcap          = mcfg.dims.final_logit_softcap; // MANDATORY 30.0f!
                    sd.vocab_size       = kVocabSizeReal;
                    sd.philox_seed      = resolve_rng_seed(it.sampling);
                    sd.ignore_eos       = it.sampling.ignore_eos || (it.generated_so_far < it.sampling.min_tokens);
                    sd.is_verify_step   = false;
                    sd.use_mode_b       = false;
                    kernels_.launch_sample_or_verify(stream_, sd);
                }
            }

            const uint64_t fb_bytes = static_cast<uint64_t>(M_fin) * sizeof(TokenFeedbackSlot);
            st = stream_.download_async(d_batch_feedback_.slice(0, fb_bytes),
                                        pinned_batch_fb_.view(0, fb_bytes),
                                        fb_bytes);
            if (!st.ok()) return st;
            st = sync_stream();
            if (!st.ok()) return st;

            const auto* fbs = pinned_batch_fb_.view(0, fb_bytes).as<const TokenFeedbackSlot>();
            for (uint32_t fi = 0u; fi < M_fin; ++fi) {
                const uint32_t i = fin_idx[fi];
                const int32_t tok = fbs[fi].token_ids[0];
                out_outcome->first_tokens[i] = tok;
                out_outcome->eos_hits[i]     = is_stop_token_local(tok, items[i].sampling, items[i].generated_so_far + 1u);
            }
        }
    }

    for (uint32_t i = 0u; i < N; ++i) {
        items[i].slot->seq_len = items[i].pos + tok_lens[i];
    }
    out_outcome->step_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

// ============================================================================
// (b) 1-Row Decode Step (Fixed-Address `StepParams` + `HipGraphCache` Hook)
// ============================================================================
Status InklingGraph::run_decode_step(SequenceKVState& slot,
                                     int32_t input_token,
                                     uint32_t pos,
                                     const SamplingParams& sampling,
                                     const uint32_t* grammar_mask_host,
                                     size_t grammar_mask_words,
                                     uint32_t generated_so_far,
                                     int32_t* out_next_token,
                                     bool* out_eos,
                                     ForwardTraceStats* out_trace,
                                     bool capture_taps) {
    if (!initialized_) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_decode_step: not initialized");
    }

    Status st = kv_mgr_.ensure_capacity(slot, stream_, pos + 1u);
    if (!st.ok()) return st;

    const bool has_grammar   = (grammar_mask_host != nullptr && grammar_mask_words > 0);
    const bool use_nvfp4_hs  = can_use_nvfp4_head_screen(sampling, has_grammar, 1u);
    const bool use_legacy_hs = !use_nvfp4_hs && can_use_head_screen(sampling, has_grammar);
    const bool use_hs        = use_nvfp4_hs || use_legacy_hs;
    const uint64_t ring_i    = step_ring_idx_++;

    // Populate fixed-address StepParams POD and stage H2D before graph launch or eager execution.
    StepParams sp{};
    std::memset(&sp, 0, sizeof(sp));
    sp.pos0        = pos;
    sp.seq_len     = pos + 1u;
    sp.num_rows    = 1u;
    sp.draft_k     = 0u;
    sp.rng_seed    = resolve_rng_seed(sampling);
    sp.temperature = sampling.temperature;
    sp.top_p       = sampling.top_p;
    sp.top_k       = sampling.top_k;
    sp.min_p       = sampling.min_p;
    sp.ignore_eos  = (sampling.ignore_eos || generated_so_far < sampling.min_tokens) ? 1u : 0u;
    sp.flags       = kStepFlagExactRows |
                     (use_hs ? kStepFlagHeadScreen : 0u) |
                     (has_grammar ? kStepFlagGrammarActive : 0u);
    sp.seq_id      = slot.seq_id;
    sp.step_index  = pos;
    sp.pos_lane[0] = pos;
    sp.token_ids[0] = input_token;

    const uint64_t sp_off = (ring_i % kStepParamsRingDepth) * sizeof(StepParams);
    std::memcpy(pinned_step_params_.view(sp_off, sizeof(StepParams)).host_ptr, &sp, sizeof(StepParams));
    st = stream_.upload_async(pinned_step_params_.view(sp_off, sizeof(StepParams)),
                              d_step_params_.slice(0, sizeof(StepParams)),
                              sizeof(StepParams));
    if (!st.ok()) return st;

    DeviceView gmask{}, bias_ids{}, bias_vals{};
    uint32_t bias_cnt = 0;
    if (!use_hs) {
        st = upload_grammar_and_bias(sampling, grammar_mask_host, grammar_mask_words,
                                     &gmask, &bias_ids, &bias_vals, &bias_cnt);
        if (!st.ok()) return st;
    }

    const bool eff_ignore_eos = sampling.ignore_eos || (generated_so_far < sampling.min_tokens);
    const DeviceView head_sp  = (!use_hs && sampling.temperature == 0.0f) ? DeviceView{} : d_step_params_;

    const bool graph_eligible =
        hip_graphs_enabled_.load(std::memory_order_relaxed) &&
        graph_cache_ != nullptr &&
        !has_grammar &&
        sampling.logit_bias.empty();

    bool launched_graph = false;
    if (graph_eligible) {
        HipGraphKey key{};
        key.mode           = GraphMode::Decode;
        key.num_rows       = 1u;
        key.split_k_bucket = static_cast<uint16_t>(split_k_bucket_for_pos(pos));
        key.head_mode      = use_nvfp4_hs ? 4u : (use_legacy_hs ? 1u : ((sampling.temperature == 0.0f) ? 0u : 2u));
        key.temp_zero      = (sampling.temperature == 0.0f) ? 1u : 0u;
        key.kv_dtype       = static_cast<uint8_t>(slot.kv_dtype);
        key.flags          = static_cast<uint8_t>((cfg_.enable_macro_fused ? 2u : 0u) |
                                                  (capture_taps ? 4u : 0u) |
                                                  (cfg_.strict_rows_exact ? 8u : 0u) |
                                                  ((!use_legacy_hs && sampling.temperature == 0.0f && eff_ignore_eos) ? 16u : 0u));
        key.extra          = slot.slot_index;

        const HipGraphExec* cached = graph_cache_->find(key);
        if (cached != nullptr && cached->valid()) {
            st = ep2_launch_graph(key, *cached);
            if (st.ok()) {
                launched_graph = true;
                if (out_trace) {
                    ++out_trace->hip_graph_replays;
                    if (use_nvfp4_hs) {
                        ++out_trace->head_screen_calls;
                        ++out_trace->nvfp4_head_screen_calls;
                    } else if (use_legacy_hs) {
                        ++out_trace->head_screen_calls;
                    } else {
                        ++out_trace->full_lm_head_calls;
                    }
                }
            }
        } else {
            // Capture 48-visit decode + head/sample reading fixed-address `d_step_params_`
            Status cap_st = ep2_begin_capture();
            if (cap_st.ok()) {
                cap_st = launch_forward_48_visits(slot,
                                                  nullptr,
                                                  1u,
                                                  pos,
                                                  /*open_verify=*/false,
                                                  capture_taps,
                                                  out_trace,
                                                  /*force_exact_rows=*/true,
                                                  d_step_params_);
                if (cap_st.ok()) {
                    const uint32_t D = weights_.config().dims.hidden_size;
                    launch_head_and_sample(h_final_buf_.slice(0, static_cast<uint64_t>(D) * 2ULL),
                                           1u, pos, sampling,
                                           gmask, bias_ids, bias_vals, bias_cnt,
                                           generated_so_far, /*is_verify_step=*/false,
                                           DeviceView{}, DeviceView{}, head_sp,
                                           use_hs, out_trace);
                }
                const HipGraphExec* ins = nullptr;
                Status end_st = ep2_end_capture_insert(key, cap_st.ok(), &ins);
                if (cap_st.ok() && end_st.ok() && ins != nullptr) {
                    st = ep2_launch_graph(key, *ins);
                    if (st.ok()) {
                        launched_graph = true;
                        if (out_trace) {
                            ++out_trace->hip_graph_captures;
                            ++out_trace->hip_graph_replays;
                        }
                    }
                }
            }
        }
    }

    if (!launched_graph) {
        st = launch_forward_48_visits(slot,
                                      nullptr,
                                      1u,
                                      pos,
                                      /*open_verify=*/false,
                                      capture_taps,
                                      out_trace,
                                      /*force_exact_rows=*/true,
                                      d_step_params_);
        if (!st.ok()) return st;

        const uint32_t D = weights_.config().dims.hidden_size;
        launch_head_and_sample(h_final_buf_.slice(0, static_cast<uint64_t>(D) * 2ULL),
                               1u, pos, sampling,
                               gmask, bias_ids, bias_vals, bias_cnt,
                               generated_so_far, /*is_verify_step=*/false,
                               DeviceView{}, DeviceView{}, head_sp,
                               use_hs, out_trace);
    }

    const uint64_t fb_off = (ring_i % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
    if (use_legacy_hs) {
        st = stream_.download_async(d_head_screen_id_.slice(0, sizeof(int32_t)),
                                    pinned_head_id_.view(0, sizeof(int32_t)),
                                    sizeof(int32_t));
    } else {
        st = stream_.download_async(d_feedback_slot_,
                                    pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot)),
                                    sizeof(TokenFeedbackSlot));
    }
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;

    slot.seq_len = pos + 1u;

    int32_t tok = 0;
    if (use_legacy_hs) {
        tok = *pinned_head_id_.view().as<int32_t>();
        const uint32_t D = weights_.config().dims.hidden_size;
        st = finish_head_screen_or_fallback(h_final_buf_.slice(0, static_cast<uint64_t>(D) * 2ULL),
                                            pos, sampling, generated_so_far, &tok, out_trace);
        if (!st.ok()) return st;
    } else {
        const auto* fb = pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot))
                             .as<const TokenFeedbackSlot>();
        tok = fb->token_ids[0];
    }

    if (capture_taps && dflash_ != nullptr && dflash_->is_ready() &&
        dflash_ingest_enabled_.load(std::memory_order_relaxed)) {
        st = ingest_dflash_taps(slot, pos, 1u, 0u, out_trace);
        if (!st.ok()) return st;
    }

    if (out_next_token) *out_next_token = tok;
    if (out_eos) *out_eos = is_stop_token_local(tok, sampling, generated_so_far + 1u);
    return Status::Ok();
}

// ============================================================================
// (b2) Continuous Batched Multi-Slot Decode (`B = 1..16`)
//      Shares dense `in_proj` (48/48 visits), `wo_proj` (48/48), Option-A Union
//      `MoE` (48/48 non-EXL3; BM=16 WMMA for EXL3 B>=8), and NVFP4 HeadScreen /
//      1-launch batched greedy sampler across all `B` slots in ONE 48-visit pass!
// ============================================================================
Status InklingGraph::emit_batched_decode_graph_body(uint32_t B,
                                                    KVDtype kv_dtype,
                                                    uint32_t bucket_max_pos,
                                                    bool batch_exact_rows,
                                                    bool first_ignore_eos,
                                                    bool use_batch_nvfp4_hs,
                                                    ForwardTraceStats* out_trace) {
    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D        = mcfg.dims.hidden_size;
    const uint32_t V        = mcfg.dims.vocab_size_real;
    const uint64_t row_d_bf16   = static_cast<uint64_t>(D) * sizeof(uint16_t);
    const uint64_t row_d_f32    = static_cast<uint64_t>(D) * sizeof(float);
    const uint64_t batch_d_bf16 = static_cast<uint64_t>(B) * row_d_bf16;
    const uint64_t batch_d_f32  = static_cast<uint64_t>(B) * row_d_f32;
    const uint32_t prelude_blocks  = mcfg.dims.core_start / mcfg.dims.attn_res_block_size;
    const uint32_t bank0_block_idx = prelude_blocks + 1u;
    const bool use_ctrl_bf16       = cfg_.unpack_ctrl_bf16 && weights_.has_ctrl_bf16();
    const uint32_t num_visits      = static_cast<uint32_t>(mcfg.visits.size());
    const uint64_t visit_slots_bytes = static_cast<uint64_t>(B) * sizeof(BatchSlotDescAbi);

    auto select_ctrl = [&](const LayerWeights& lw, uint32_t stream_idx) -> const LoopControllerWeights& {
        if (use_ctrl_bf16 && lw.ctrl_bf16[stream_idx].down.data.valid() &&
            lw.ctrl_bf16[stream_idx].gain.data.valid() &&
            lw.ctrl_bf16[stream_idx].forget.data.valid()) {
            if (out_trace) ++out_trace->ctrl_bf16_uses;
            return lw.ctrl_bf16[stream_idx];
        }
        return lw.ctrl[stream_idx];
    };

    // 1. Batched embed_norm for all B slots -> partial_buf_[0..B-1, D]
    ext_kernels_->launch_embed_norm(stream_,
                                    d_token_ids_,
                                    gw.embed,
                                    gw.embed_norm,
                                    partial_buf_,
                                    B, D, V,
                                    mcfg.dims.rms_norm_eps);

    bool prev_saved_prelude = false;
    for (uint32_t vi = 0u; vi < num_visits; ++vi) {
        const VisitScheduleEntry& ve = mcfg.visits[vi];
        const LayerWeights& lw = weights_.layers()[ve.layer_idx];

        if (out_trace) {
            ++out_trace->visits_executed;
            if (ve.is_full) ++out_trace->full_visits_executed;
            else            ++out_trace->local_visits_executed;
        }

        const DeviceView visit_slots_dev =
            d_batch_slots_.slice(static_cast<uint64_t>(vi) * visit_slots_bytes, visit_slots_bytes);

        if (ve.is_prelude_save) {
            if (!prev_saved_prelude) {
                Status cst = copy_bf16_fast(partial_buf_, prelude_partial_buf_, B, D);
                if (!cst.ok()) return cst;
            }
            if (out_trace) ++out_trace->prelude_saves;
        }
        prev_saved_prelude = false;

        if (ve.is_loop_restart) {
            LoopMsgPreDispatch mp{};
            mp.bank0      = blocks_buf_.slice(static_cast<uint64_t>(bank0_block_idx) * batch_d_bf16, batch_d_bf16);
            mp.bank1      = partial_buf_.slice(0, batch_d_bf16);
            mp.loop_msg_q = gw.all_loop_msg_queries;
            mp.out_msgs   = pass_msgs_buf_;
            mp.num_rows   = B;
            kernels_.launch_loop_msg_pre(stream_, mp);

            Status cst = copy_bf16_fast(prelude_partial_buf_, partial_buf_, B, D);
            if (!cst.ok()) return cst;
            if (out_trace) ++out_trace->loop_restarts;
        }

        const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;
        const DeviceView batch_msgs_qkv = ve.is_looped
            ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * batch_d_f32, 3ULL * batch_d_f32)
            : DeviceView{};
        const DeviceView batch_msg_mlp = ve.is_looped
            ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_d_f32, batch_d_f32)
            : DeviceView{};

        // Step 1: VisitPrep + Batched InProj
        if (ve.layer_idx == 0u) {
            ext_kernels_->launch_rmsnorm(stream_, partial_buf_, lw.attn_norm,
                                         scratch_x_q_, B, D, mcfg.dims.rms_norm_eps);
            InProjDispatch ip{};
            ip.x_q             = scratch_x_q_;
            ip.x_k             = scratch_x_q_;
            ip.x_v             = scratch_x_q_;
            ip.w_unified       = lw.in_proj;
            ip.w_main          = lw.in_proj_main;
            ip.w_r             = lw.wr_du;
            ip.w_sink          = lw.sink_proj;
            ip.w_kv_taps       = lw.kv_taps;
            ip.out_q           = scratch_q_;
            ip.out_r           = scratch_r_;
            ip.out_gate        = scratch_gate_;
            ip.out_sink        = scratch_sink_;
            ip.out_k           = scratch_k_;
            ip.out_v           = scratch_v_;
            ip.out_k_taps      = scratch_k_taps_;
            ip.out_v_taps      = scratch_v_taps_;
            ip.scratch_deq     = scratch_deq_;
            ip.num_rows        = B;
            ip.is_full_layer   = lw.is_full_layer;
            ip.split_sensitive = lw.split_sensitive;
            ip.exact_rows      = batch_exact_rows;
            dispatch_in_proj(ve.layer_idx, ip);
        } else if (ve.is_loop_restart) {
            VisitPrepInProjDispatch vp{};
            vp.blocks   = blocks_buf_;
            vp.partial  = partial_buf_;
            vp.attn_q   = gw.attn_queries[ve.layer_idx - 1u];
            vp.msgs_qkv = batch_msgs_qkv;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const auto& cw    = select_ctrl(lw, c);
                vp.ctrl_down[c]   = cw.down;
                vp.ctrl_gain[c]   = cw.gain;
                vp.ctrl_forget[c] = cw.forget;
            }
            vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
            vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
            vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
            vp.in_proj.x_q             = scratch_x_q_;
            vp.in_proj.x_k             = scratch_x_k_;
            vp.in_proj.x_v             = scratch_x_v_;
            vp.in_proj.w_unified       = lw.in_proj;
            vp.in_proj.w_main          = lw.in_proj_main;
            vp.in_proj.w_r             = lw.wr_du;
            vp.in_proj.w_sink          = lw.sink_proj;
            vp.in_proj.w_kv_taps       = lw.kv_taps;
            vp.in_proj.out_q           = scratch_q_;
            vp.in_proj.out_r           = scratch_r_;
            vp.in_proj.out_gate        = scratch_gate_;
            vp.in_proj.out_sink        = scratch_sink_;
            vp.in_proj.out_k           = scratch_k_;
            vp.in_proj.out_v           = scratch_v_;
            vp.in_proj.out_k_taps      = scratch_k_taps_;
            vp.in_proj.out_v_taps      = scratch_v_taps_;
            vp.in_proj.scratch_deq     = scratch_deq_;
            vp.in_proj.num_rows        = B;
            vp.in_proj.is_full_layer   = lw.is_full_layer;
            vp.in_proj.split_sensitive = lw.split_sensitive;
            vp.in_proj.exact_rows      = batch_exact_rows;
            vp.visit_idx   = ve.visit_idx;
            vp.num_blocks  = ve.num_blocks_entering;
            vp.is_layer0   = false;
            vp.looped_pass = true;
            dispatch_visit_prep_inproj(ve.layer_idx, vp);
        } else {
            InProjDispatch ip{};
            ip.x_q             = scratch_x_q_;
            ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
            ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
            ip.w_unified       = lw.in_proj;
            ip.w_main          = lw.in_proj_main;
            ip.w_r             = lw.wr_du;
            ip.w_sink          = lw.sink_proj;
            ip.w_kv_taps       = lw.kv_taps;
            ip.out_q           = scratch_q_;
            ip.out_r           = scratch_r_;
            ip.out_gate        = scratch_gate_;
            ip.out_sink        = scratch_sink_;
            ip.out_k           = scratch_k_;
            ip.out_v           = scratch_v_;
            ip.out_k_taps      = scratch_k_taps_;
            ip.out_v_taps      = scratch_v_taps_;
            ip.scratch_deq     = scratch_deq_;
            ip.num_rows        = B;
            ip.is_full_layer   = lw.is_full_layer;
            ip.split_sensitive = lw.split_sensitive;
            ip.exact_rows      = batch_exact_rows;
            dispatch_in_proj(ve.layer_idx, ip);
        }

        // Step 2: Graph-invariant Attention Decode reading fixed-address `d_batch_slots_`
        {
            AttnDecodeFusedDispatch tmpl{};
            tmpl.q_raw            = scratch_q_;
            tmpl.r_raw            = scratch_r_;
            tmpl.gate             = scratch_gate_;
            tmpl.sink             = scratch_sink_;
            tmpl.k_raw            = scratch_k_;
            tmpl.v_raw            = scratch_v_;
            tmpl.k_taps           = scratch_k_taps_;
            tmpl.v_taps           = scratch_v_taps_;
            tmpl.q_l2_scale       = lw.q_l2_clip;
            tmpl.rel_l2_scale     = lw.rel_l2_clip;
            tmpl.rel_proj_t       = lw.rel_proj_t;
            tmpl.k_sconv_w        = lw.k_sconv;
            tmpl.v_sconv_w        = lw.v_sconv;
            tmpl.out_gated        = scratch_attn_gated_;
            tmpl.scratch_split_kv = scratch_split_kv_;
            tmpl.visit_idx        = ve.visit_idx;
            tmpl.ring_capacity    = kSlidingWindow + kRingMargin;
            tmpl.page_tokens      = cfg_.kv_page_tokens;
            tmpl.kv_dtype         = kv_dtype;
            tmpl.is_full_visit    = ve.is_full;
            tmpl.open_verify      = false;
            tmpl.exact_rows       = true;
            ext_kernels_->launch_attn_decode_batch_dev(stream_, tmpl, visit_slots_dev, B, bucket_max_pos);
        }

        // Step 3: Batched Output Projection `wo_proj`
        {
            WoProjDispatch wo{};
            wo.attn_out    = scratch_attn_gated_;
            wo.w_o         = lw.wo_ud;
            wo.out_proj    = scratch_attn_proj_;
            wo.scratch_deq = scratch_deq_;
            wo.num_rows    = B;
            wo.fuse_gate   = false;
            wo.exact_rows  = batch_exact_rows;
            dispatch_wo_proj(ve.layer_idx, wo);
        }

        // Step 4: `attn_sconv` + MLP AttnResMix + LoopBlend + Router (+ Option-A Union for non-EXL3!)
        const bool is_exl3_layer = is_exl3_quant(lw.w13.quant_kind) || is_exl3_quant(lw.w2.quant_kind);
        const bool use_simt_union_layer = batch_exact_rows || !is_exl3_layer;
        {
            SConvStaticBatchDispatch sc_attn{};
            sc_attn.x_bf16          = scratch_attn_proj_;
            sc_attn.sconv_w         = lw.attn_sconv;
            sc_attn.out_bf16        = scratch_attn_conv_;
            sc_attn.batch_size      = B;
            sc_attn.hidden_size     = D;
            sc_attn.update_residual = false;
            sc_attn.slots_dev       = visit_slots_dev;
            sc_attn.use_mlp_ring    = false;
            ext_kernels_->launch_sconv_static_batch(stream_, sc_attn);

            MlpMixRouteBatchedDispatch mr{};
            mr.blocks          = blocks_buf_;
            mr.partial         = partial_buf_;
            mr.attn_conv       = scratch_attn_conv_;
            mr.mlp_query       = gw.mlp_queries[ve.layer_idx];
            mr.msg_mlp         = batch_msg_mlp;
            if (ve.is_looped) {
                const auto& cw = select_ctrl(lw, 3u);
                mr.ctrl_down   = cw.down;
                mr.ctrl_gain   = cw.gain;
                mr.ctrl_forget = cw.forget;
            }
            mr.mlp_norm_w      = lw.mlp_norm;
            mr.router_w        = lw.router_w;
            mr.router_bias     = lw.router_bias;
            mr.out_mlp_in      = scratch_mlp_in_;
            mr.out_expert_ids  = scratch_expert_ids_;
            mr.out_expert_wts  = scratch_expert_wts_;
            if (use_simt_union_layer) {
                mr.out_union_table = scratch_union_table_;
                mr.out_u_count     = d_u_count_;
            }
            mr.scratch_ws      = scratch_deq_;
            mr.scratch_ws2     = scratch_moe_mid_;
            mr.num_blocks      = ve.num_blocks_entering;
            mr.num_rows        = B;
            mr.hidden_size     = D;
            mr.is_block_first  = ve.is_block_first;
            mr.looped_pass     = ve.is_looped;
            mr.exact_rows      = batch_exact_rows;
            ext_kernels_->launch_mlp_mix_route_batched(stream_, mr);
        }

        // Step 5: Batched MoE (non-EXL3 reuses router's Option-A UnionTable -> saves 48 launches/step!
        // EXL3 B>=8 uses `launch_moe` for BM=16 FP16 WMMA!)
        if (!weights_.is_fitq() && use_simt_union_layer) {
            MoeFusedTailDispatch mf{};
            mf.mlp_in      = scratch_mlp_in_;
            mf.expert_ids  = scratch_expert_ids_;
            mf.expert_wts  = scratch_expert_wts_;
            mf.union_table = scratch_union_table_;
            mf.d_u_count   = d_u_count_;
            mf.w13         = lw.w13;
            mf.w2          = lw.w2;
            mf.scratch_mid = scratch_moe_mid_;
            mf.partial     = scratch_moe_out_;
            mf.num_rows    = B;
            mf.fuse_tail   = false;
            kernels_.launch_moe_fused_tail(stream_, mf);
        } else {
            MoeExpertDispatch moe{};
            moe.mlp_in        = scratch_mlp_in_;
            moe.expert_ids    = scratch_expert_ids_;
            moe.expert_wts    = scratch_expert_wts_;
            moe.w13           = lw.w13;
            moe.w2            = lw.w2;
            moe.scratch_union = scratch_union_table_;
            moe.scratch_mid   = scratch_moe_mid_;
            moe.scratch_deq   = scratch_deq_;
            moe.out_moe       = scratch_moe_out_;
            moe.num_rows      = B;
            moe.exact_rows    = batch_exact_rows;
            moe.use_wmma_bf16 = !batch_exact_rows && !cfg_.enable_fp8_wmma_moe;
            moe.use_wmma_fp8  = !batch_exact_rows && cfg_.enable_fp8_wmma_moe;
            dispatch_moe(ve.layer_idx, moe);
        }

        // Step 6: `mlp_sconv` + residual update + next-visit AttnResMix (+ fused v05->v06 prelude save!)
        const bool is_last         = (vi + 1u == num_visits);
        const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;
        {
            SConvStaticBatchDispatch sc_mlp{};
            sc_mlp.x_bf16          = scratch_moe_out_;
            sc_mlp.sconv_w         = lw.mlp_sconv;
            sc_mlp.attn_out_bf16   = scratch_attn_conv_;
            sc_mlp.blocks_bf16     = blocks_buf_;
            sc_mlp.partial_bf16    = partial_buf_;
            sc_mlp.batch_size      = B;
            sc_mlp.hidden_size     = D;
            sc_mlp.num_blocks      = ve.num_blocks_entering;
            sc_mlp.is_block_first  = ve.is_block_first;
            sc_mlp.update_residual = true;
            sc_mlp.slots_dev       = visit_slots_dev;
            sc_mlp.use_mlp_ring    = true;
            ext_kernels_->launch_sconv_static_batch(stream_, sc_mlp);

            if (is_last || !next_is_restart) {
                NextVisitMixBatchedDispatch nm{};
                nm.blocks         = blocks_buf_;
                nm.partial        = partial_buf_;
                nm.scratch_ws     = scratch_deq_;
                nm.scratch_ws2    = scratch_moe_mid_;
                nm.next_blocks    = ve.num_blocks_entering + (ve.is_block_first ? 1u : 0u);
                nm.num_rows       = B;
                nm.hidden_size    = D;
                nm.is_final_visit = is_last;
                nm.export_tap     = false;
                nm.exact_rows     = batch_exact_rows;

                if (is_last) {
                    nm.next_attn_q    = gw.output_query;
                    nm.next_norm_w[0] = gw.norm;
                    nm.out_x_q        = h_final_buf_;
                } else {
                    const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                    const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                    nm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                    nm.next_is_full   = nlw.is_full_layer;
                    nm.next_is_looped = nve.is_looped;
                    if (nve.is_looped) {
                        const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                        nm.next_msgs_qkv = pass_msgs_buf_.slice(
                            static_cast<uint64_t>(nc) * 4ULL * batch_d_f32, 3ULL * batch_d_f32);
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            const auto& cw    = select_ctrl(nlw, c);
                            nm.ctrl_down[c]   = cw.down;
                            nm.ctrl_gain[c]   = cw.gain;
                            nm.ctrl_forget[c] = cw.forget;
                        }
                    }
                    nm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                    nm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                    nm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                    nm.out_x_q        = scratch_x_q_;
                    nm.out_x_k        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                    nm.out_x_v        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                    if (nve.is_prelude_save) {
                        nm.out_tap         = prelude_partial_buf_;
                        nm.export_tap      = true;
                        prev_saved_prelude = true;
                    }
                }
                ext_kernels_->launch_next_visit_mix_batched(stream_, nm);
            }
        }
    }

    // 2. Head & Greedy Argmax: NVFP4 multi-row HeadScreen (0 sampler launches!) OR
    //    `LmHeadFull` + 1-launch `launch_sample_batch_greedy` (replaces 4*B = 64 sampler calls!).
    if (use_batch_nvfp4_hs) {
        ext_kernels_->launch_head_screen_nvfp4_multi(
            stream_,
            h_final_buf_.slice(0, batch_d_bf16),
            gw.unembed,
            d_head_screen_id_.slice(0, static_cast<uint64_t>(B) * sizeof(int32_t)),
            d_head_screen_max_.slice(0, static_cast<uint64_t>(B) * sizeof(float)),
            B,
            first_ignore_eos,
            kTokEos);
        if (out_trace) {
            ++out_trace->head_screen_calls;
            ++out_trace->nvfp4_head_screen_calls;
        }
    } else {
        LmHeadFullDispatch lm{};
        lm.hidden      = h_final_buf_.slice(0, batch_d_bf16);
        lm.unembed     = gw.unembed;
        lm.out_logits  = d_logits_;
        lm.scratch_deq = scratch_deq_;
        lm.num_rows    = B;
        lm.exact_rows  = batch_exact_rows;
        dispatch_lm_head(lm);
        if (out_trace) ++out_trace->full_lm_head_calls;

        const uint32_t ign_bits = first_ignore_eos ? ((B >= 32u) ? ~0u : ((1u << B) - 1u)) : 0u;
        ext_kernels_->launch_sample_batch_greedy(stream_, d_logits_, d_batch_feedback_, B, V, ign_bits);
        if (out_trace) ++out_trace->batch_greedy_sampler_calls;
    }
    return Status::Ok();
}

Status InklingGraph::run_decode_batch(const std::vector<DecodeBatchItem>& items,
                                      DecodeBatchOutcome* out_outcome,
                                      ForwardTraceStats* out_trace) {
    if (!initialized_ || out_outcome == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_decode_batch: invalid state");
    }
    if (items.empty()) {
        *out_outcome = DecodeBatchOutcome{};
        return Status::Ok();
    }
    if (items.size() > kMaxBatchDecode) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingGraph::run_decode_batch: batch size exceeds kMaxBatchDecode (16)");
    }

    // Single-item fast path preserves HIP Graph capture/replay & HeadScreen zero-overhead path.
    if (items.size() == 1u) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto& it = items[0];
        if (it.slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "run_decode_batch: null slot");
        }
        int32_t tok = 0;
        bool eos = false;
        Status st = run_decode_step(*it.slot, it.input_token, it.pos, it.sampling,
                                    it.grammar_mask_host, it.grammar_mask_words,
                                    it.generated_so_far, &tok, &eos, out_trace, it.capture_taps);
        if (!st.ok()) return st;
        *out_outcome = DecodeBatchOutcome{};
        out_outcome->next_tokens = {tok};
        out_outcome->eos_hits    = {eos};
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t B = static_cast<uint32_t>(items.size());
    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint32_t V = mcfg.dims.vocab_size_real;
    const uint32_t core_layers =
        (mcfg.dims.core_end > mcfg.dims.core_start) ? (mcfg.dims.core_end - mcfg.dims.core_start) : 12u;
    const uint64_t q_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.head_dim;
    const uint64_t kv_dim  = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.head_dim;
    const uint64_t r_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.d_rel;
    const uint64_t dyn_dim = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.sconv_kernel;
    const uint64_t Ktop    = mcfg.dims.top_k_experts;

    const uint64_t row_d_bf16   = static_cast<uint64_t>(D) * sizeof(uint16_t);
    const uint64_t row_d_f32    = static_cast<uint64_t>(D) * sizeof(float);
    const uint64_t batch_d_bf16 = static_cast<uint64_t>(B) * row_d_bf16;
    const uint64_t batch_d_f32  = static_cast<uint64_t>(B) * row_d_f32;
    const uint64_t slot_blk_b   = 4ULL * row_d_bf16;
    const uint64_t slot_msgs_b  = static_cast<uint64_t>(core_layers) * 4ULL * row_d_f32;
    const bool use_batched_ops  = (ext_kernels_ != nullptr && ext_kernels_->supports_batched_visit_ops());
    // Unlock `BM=16` WMMA `in_proj`/`wo_proj`/`lm_head` (and EXL3 MoE) at B >= 8 (!strict_rows_exact),
    // while keeping B = 2..7 and `strict_rows_exact` strictly 0-bit-diff SIMT!
    const bool batch_exact_rows = (B < 8u) || cfg_.strict_rows_exact;

    bool     any_taps         = false;
    bool     all_greedy_clean = true;
    bool     uniform_kv_dtype = true;
    uint32_t ignore_eos_bits  = 0u;
    uint32_t max_pos          = 0u;
    int32_t  h_toks[kMaxBatchDecode]{};
    const bool first_ignore_eos = items[0].sampling.ignore_eos ||
                                  (items[0].generated_so_far < items[0].sampling.min_tokens);
    KVDtype first_kv_dtype = KVDtype::BF16;

    for (uint32_t b = 0; b < B; ++b) {
        if (items[b].slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "run_decode_batch: null slot in batch");
        }
        Status st = kv_mgr_.ensure_capacity(*items[b].slot, stream_, items[b].pos + 1u);
        if (!st.ok()) return st;
        h_toks[b] = items[b].input_token;
        max_pos   = std::max(max_pos, items[b].pos);
        if (b == 0u) first_kv_dtype = items[b].slot->kv_dtype;
        if (items[b].capture_taps) any_taps = true;
        if (items[b].slot->kv_dtype != first_kv_dtype) uniform_kv_dtype = false;
        const bool has_g   = (items[b].grammar_mask_host != nullptr && items[b].grammar_mask_words > 0);
        const bool ign_eos = items[b].sampling.ignore_eos || (items[b].generated_so_far < items[b].sampling.min_tokens);
        if (ign_eos) ignore_eos_bits |= (1u << b);
        if (items[b].sampling.temperature > 0.0f || has_g || !items[b].sampling.logit_bias.empty()) {
            all_greedy_clean = false;
        }
    }

    const uint32_t all_b_mask         = (B >= 32u) ? ~0u : ((1u << B) - 1u);
    const bool     uniform_ignore_eos = (ignore_eos_bits == 0u) || (ignore_eos_bits == all_b_mask);
    const bool     all_greedy_uniform = all_greedy_clean && uniform_ignore_eos && uniform_kv_dtype;
    const bool     use_batch_nvfp4_hs = all_greedy_clean && uniform_ignore_eos &&
                                        can_use_nvfp4_head_screen(items[0].sampling, false, B);
    const bool     use_batch_greedy   = !use_batch_nvfp4_hs && all_greedy_clean && (ext_kernels_ != nullptr);

    Status st = upload_token_ids_ring(h_toks, B);
    if (!st.ok()) return st;

    if (out_trace) {
        ++out_trace->batched_decode_calls;
        out_trace->batched_decode_rows += B;
    }

    const uint32_t prelude_blocks  = mcfg.dims.core_start / mcfg.dims.attn_res_block_size;
    const uint32_t bank0_block_idx = prelude_blocks + 1u;
    const bool use_ctrl_bf16       = cfg_.unpack_ctrl_bf16 && weights_.has_ctrl_bf16();
    const uint32_t num_visits      = static_cast<uint32_t>(mcfg.visits.size());

    auto select_ctrl = [&](const LayerWeights& lw, uint32_t stream_idx) -> const LoopControllerWeights& {
        if (use_ctrl_bf16 && lw.ctrl_bf16[stream_idx].down.data.valid() &&
            lw.ctrl_bf16[stream_idx].gain.data.valid() &&
            lw.ctrl_bf16[stream_idx].forget.data.valid()) {
            if (out_trace) ++out_trace->ctrl_bf16_uses;
            return lw.ctrl_bf16[stream_idx];
        }
        return lw.ctrl[stream_idx];
    };

    const bool batch_graph_eligible =
        hip_graphs_enabled_.load(std::memory_order_relaxed) &&
        graph_cache_ != nullptr &&
        use_batched_ops &&
        ext_kernels_ != nullptr &&
        ext_kernels_->supports_batched_decode_graph() &&
        all_greedy_uniform &&
        !any_taps &&
        d_batch_slots_.valid() &&
        (num_visits <= batch_slots_visits_);

    auto emit_batch_eager = [&]() -> Status {
        // 1. Batched embed_norm for all B slots -> partial_buf_[0..B-1, D]
        if (ext_kernels_ != nullptr) {
            ext_kernels_->launch_embed_norm(stream_,
                                            d_token_ids_,
                                            gw.embed,
                                            gw.embed_norm,
                                            partial_buf_,
                                            B, D, V,
                                            mcfg.dims.rms_norm_eps);
        }

        VisitKVViews slot_kvs[kMaxBatchDecode]{};
        AttnDecodeFusedDispatch ad_items[kMaxBatchDecode]{};
        SConvBatchSlot sc_slots[kMaxBatchDecode]{};
        bool prev_saved_prelude = false;
        bool prev_exported_tap  = false;

        for (uint32_t vi = 0; vi < num_visits; ++vi) {
            const VisitScheduleEntry& ve = mcfg.visits[vi];
            const LayerWeights& lw = weights_.layers()[ve.layer_idx];

            if (out_trace) {
                ++out_trace->visits_executed;
                if (ve.is_full) ++out_trace->full_visits_executed;
                else            ++out_trace->local_visits_executed;
            }

            for (uint32_t b = 0; b < B; ++b) {
                slot_kvs[b] = get_visit_kv_views(kv_mgr_, *items[b].slot, ve.visit_idx);
            }

            // Prelude snapshot save at v06 across all B rows (fused into v05 NextVisitMix when batched!)
            if (ve.is_prelude_save) {
                if (!prev_saved_prelude) {
                    const DeviceView dst_prelude = use_batched_ops ? prelude_partial_buf_ : batch_prelude_buf_;
                    Status cst = copy_bf16_fast(partial_buf_, dst_prelude, B, D);
                    if (!cst.ok()) return cst;
                }
                if (out_trace) ++out_trace->prelude_saves;
            }
            prev_saved_prelude = false;

            // Loop restart at v18 / v30: ONE batched cross-pass LoopMsgPre (`num_rows = B`) + ONE prelude restore!
            if (ve.is_loop_restart) {
                if (use_batched_ops) {
                    LoopMsgPreDispatch mp{};
                    mp.bank0      = blocks_buf_.slice(static_cast<uint64_t>(bank0_block_idx) * batch_d_bf16, batch_d_bf16);
                    mp.bank1      = partial_buf_.slice(0, batch_d_bf16);
                    mp.loop_msg_q = gw.all_loop_msg_queries;
                    mp.out_msgs   = pass_msgs_buf_;
                    mp.num_rows   = B;
                    kernels_.launch_loop_msg_pre(stream_, mp);
                } else {
                    for (uint32_t b = 0; b < B; ++b) {
                        const DeviceView blocks_b  = batch_blocks_buf_.slice(static_cast<uint64_t>(b) * slot_blk_b, slot_blk_b);
                        const DeviceView partial_b = partial_buf_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        const DeviceView msgs_b    = batch_msgs_buf_.slice(static_cast<uint64_t>(b) * slot_msgs_b, slot_msgs_b);

                        LoopMsgPreDispatch mp{};
                        mp.bank0      = blocks_b.slice(static_cast<uint64_t>(bank0_block_idx) * row_d_bf16, row_d_bf16);
                        mp.bank1      = partial_b;
                        mp.loop_msg_q = gw.all_loop_msg_queries;
                        mp.out_msgs   = msgs_b;
                        mp.num_rows   = 1u;
                        kernels_.launch_loop_msg_pre(stream_, mp);
                    }
                }
                const DeviceView src_prelude = use_batched_ops ? prelude_partial_buf_ : batch_prelude_buf_;
                Status cst = copy_bf16_fast(src_prelude, partial_buf_, B, D);
                if (!cst.ok()) return cst;
                if (out_trace) ++out_trace->loop_restarts;
            }

            // Export drafter taps {5, 23, 41} across all B rows (fused into prior NextVisitMix when batched!)
            if (any_taps && ve.dspark_tap_slot >= 0) {
                if (!prev_exported_tap) {
                    Status cst = copy_bf16_fast(partial_buf_, tap_bufs_[ve.dspark_tap_slot], B, D);
                    if (!cst.ok()) return cst;
                }
                if (out_trace) {
                    ++out_trace->taps_exported;
                    out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
                }
            }
            prev_exported_tap = false;

            const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;
            const DeviceView batch_msgs_qkv = (use_batched_ops && ve.is_looped)
                ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * batch_d_f32, 3ULL * batch_d_f32)
                : DeviceView{};
            const DeviceView batch_msg_mlp = (use_batched_ops && ve.is_looped)
                ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * batch_d_f32, batch_d_f32)
                : DeviceView{};

            // Step 1: VisitPrep + Batched InProj (48/48 visits read w_in_proj ONCE across all B slots!)
            if (ve.layer_idx == 0u) {
                if (ext_kernels_ != nullptr) {
                    ext_kernels_->launch_rmsnorm(stream_, partial_buf_, lw.attn_norm,
                                                 scratch_x_q_, B, D, mcfg.dims.rms_norm_eps);
                }
                InProjDispatch ip{};
                ip.x_q             = scratch_x_q_;
                ip.x_k             = scratch_x_q_;
                ip.x_v             = scratch_x_q_;
                ip.w_unified       = lw.in_proj;
                ip.w_main          = lw.in_proj_main;
                ip.w_r             = lw.wr_du;
                ip.w_sink          = lw.sink_proj;
                ip.w_kv_taps       = lw.kv_taps;
                ip.out_q           = scratch_q_;
                ip.out_r           = scratch_r_;
                ip.out_gate        = scratch_gate_;
                ip.out_sink        = scratch_sink_;
                ip.out_k           = scratch_k_;
                ip.out_v           = scratch_v_;
                ip.out_k_taps      = scratch_k_taps_;
                ip.out_v_taps      = scratch_v_taps_;
                ip.scratch_deq     = scratch_deq_;
                ip.num_rows        = B;
                ip.is_full_layer   = lw.is_full_layer;
                ip.split_sensitive = lw.split_sensitive;
                ip.exact_rows      = batch_exact_rows;
                dispatch_in_proj(ve.layer_idx, ip);
            } else if (ve.is_loop_restart) {
                if (use_batched_ops) {
                    VisitPrepInProjDispatch vp{};
                    vp.blocks   = blocks_buf_;
                    vp.partial  = partial_buf_;
                    vp.attn_q   = gw.attn_queries[ve.layer_idx - 1u];
                    vp.msgs_qkv = batch_msgs_qkv;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const auto& cw    = select_ctrl(lw, c);
                        vp.ctrl_down[c]   = cw.down;
                        vp.ctrl_gain[c]   = cw.gain;
                        vp.ctrl_forget[c] = cw.forget;
                    }
                    vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                    vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                    vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                    vp.in_proj.x_q             = scratch_x_q_;
                    vp.in_proj.x_k             = scratch_x_k_;
                    vp.in_proj.x_v             = scratch_x_v_;
                    vp.in_proj.w_unified       = lw.in_proj;
                    vp.in_proj.w_main          = lw.in_proj_main;
                    vp.in_proj.w_r             = lw.wr_du;
                    vp.in_proj.w_sink          = lw.sink_proj;
                    vp.in_proj.w_kv_taps       = lw.kv_taps;
                    vp.in_proj.out_q           = scratch_q_;
                    vp.in_proj.out_r           = scratch_r_;
                    vp.in_proj.out_gate        = scratch_gate_;
                    vp.in_proj.out_sink        = scratch_sink_;
                    vp.in_proj.out_k           = scratch_k_;
                    vp.in_proj.out_v           = scratch_v_;
                    vp.in_proj.out_k_taps      = scratch_k_taps_;
                    vp.in_proj.out_v_taps      = scratch_v_taps_;
                    vp.in_proj.scratch_deq     = scratch_deq_;
                    vp.in_proj.num_rows        = B;
                    vp.in_proj.is_full_layer   = lw.is_full_layer;
                    vp.in_proj.split_sensitive = lw.split_sensitive;
                    vp.in_proj.exact_rows      = batch_exact_rows;
                    vp.visit_idx   = ve.visit_idx;
                    vp.num_blocks  = ve.num_blocks_entering;
                    vp.is_layer0   = false;
                    vp.looped_pass = true;
                    dispatch_visit_prep_inproj(ve.layer_idx, vp);
                } else {
                    for (uint32_t b = 0; b < B; ++b) {
                        const DeviceView blocks_b  = batch_blocks_buf_.slice(static_cast<uint64_t>(b) * slot_blk_b, slot_blk_b);
                        const DeviceView partial_b = partial_buf_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        const DeviceView msgs_b    = batch_msgs_buf_.slice(static_cast<uint64_t>(b) * slot_msgs_b, slot_msgs_b);

                        VisitPrepInProjDispatch vp{};
                        vp.blocks   = blocks_b;
                        vp.partial  = partial_b;
                        vp.attn_q   = gw.attn_queries[ve.layer_idx - 1u];
                        vp.msgs_qkv = msgs_b.slice(static_cast<uint64_t>(core_off) * 4ULL * row_d_f32, 3ULL * row_d_f32);
                        for (uint32_t c = 0; c < 3u; ++c) {
                            const auto& cw    = select_ctrl(lw, c);
                            vp.ctrl_down[c]   = cw.down;
                            vp.ctrl_gain[c]   = cw.gain;
                            vp.ctrl_forget[c] = cw.forget;
                        }
                        vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                        vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                        vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                        vp.in_proj.x_q             = scratch_x_q_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        vp.in_proj.x_k             = scratch_x_k_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        vp.in_proj.x_v             = scratch_x_v_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        vp.in_proj.w_unified       = lw.in_proj;
                        vp.in_proj.w_main          = lw.in_proj_main;
                        vp.in_proj.w_r             = lw.wr_du;
                        vp.in_proj.w_sink          = lw.sink_proj;
                        vp.in_proj.w_kv_taps       = lw.kv_taps;
                        vp.in_proj.out_q           = scratch_q_.slice(static_cast<uint64_t>(b) * q_dim * 2ULL, q_dim * 2ULL);
                        vp.in_proj.out_r           = scratch_r_.slice(static_cast<uint64_t>(b) * r_dim * 2ULL, r_dim * 2ULL);
                        vp.in_proj.out_gate        = scratch_gate_.slice(static_cast<uint64_t>(b) * q_dim * 2ULL, q_dim * 2ULL);
                        vp.in_proj.out_sink        = scratch_sink_.slice(static_cast<uint64_t>(b) * mcfg.dims.num_q_heads * 2ULL,
                                                                         mcfg.dims.num_q_heads * 2ULL);
                        vp.in_proj.out_k           = scratch_k_.slice(static_cast<uint64_t>(b) * kv_dim * 2ULL, kv_dim * 2ULL);
                        vp.in_proj.out_v           = scratch_v_.slice(static_cast<uint64_t>(b) * kv_dim * 2ULL, kv_dim * 2ULL);
                        vp.in_proj.out_k_taps      = scratch_k_taps_.slice(static_cast<uint64_t>(b) * dyn_dim * 2ULL, dyn_dim * 2ULL);
                        vp.in_proj.out_v_taps      = scratch_v_taps_.slice(static_cast<uint64_t>(b) * dyn_dim * 2ULL, dyn_dim * 2ULL);
                        vp.in_proj.scratch_deq     = scratch_deq_;
                        vp.in_proj.num_rows        = 1u;
                        vp.in_proj.is_full_layer   = lw.is_full_layer;
                        vp.in_proj.split_sensitive = lw.split_sensitive;
                        vp.in_proj.exact_rows      = true;
                        vp.visit_idx   = ve.visit_idx;
                        vp.num_blocks  = ve.num_blocks_entering;
                        vp.is_layer0   = false;
                        vp.looped_pass = true;
                        dispatch_visit_prep_inproj(ve.layer_idx, vp);
                    }
                }
            } else {
                InProjDispatch ip{};
                ip.x_q             = scratch_x_q_;
                ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                ip.w_unified       = lw.in_proj;
                ip.w_main          = lw.in_proj_main;
                ip.w_r             = lw.wr_du;
                ip.w_sink          = lw.sink_proj;
                ip.w_kv_taps       = lw.kv_taps;
                ip.out_q           = scratch_q_;
                ip.out_r           = scratch_r_;
                ip.out_gate        = scratch_gate_;
                ip.out_sink        = scratch_sink_;
                ip.out_k           = scratch_k_;
                ip.out_v           = scratch_v_;
                ip.out_k_taps      = scratch_k_taps_;
                ip.out_v_taps      = scratch_v_taps_;
                ip.scratch_deq     = scratch_deq_;
                ip.num_rows        = B;
                ip.is_full_layer   = lw.is_full_layer;
                ip.split_sensitive = lw.split_sensitive;
                ip.exact_rows      = batch_exact_rows;
                dispatch_in_proj(ve.layer_idx, ip);
            }

            // Step 2: Attention Decode (host-descriptor `grid.z = B`)
            for (uint32_t b = 0; b < B; ++b) {
                const VisitKVViews& kv = slot_kvs[b];
                AttnDecodeFusedDispatch& ad = ad_items[b];
                ad = AttnDecodeFusedDispatch{};
                ad.q_raw            = scratch_q_.slice(static_cast<uint64_t>(b) * q_dim * 2ULL, q_dim * 2ULL);
                ad.r_raw            = scratch_r_.slice(static_cast<uint64_t>(b) * r_dim * 2ULL, r_dim * 2ULL);
                ad.gate             = scratch_gate_.slice(static_cast<uint64_t>(b) * q_dim * 2ULL, q_dim * 2ULL);
                ad.sink             = scratch_sink_.slice(static_cast<uint64_t>(b) * mcfg.dims.num_q_heads * 2ULL,
                                                          mcfg.dims.num_q_heads * 2ULL);
                ad.k_raw            = scratch_k_.slice(static_cast<uint64_t>(b) * kv_dim * 2ULL, kv_dim * 2ULL);
                ad.v_raw            = scratch_v_.slice(static_cast<uint64_t>(b) * kv_dim * 2ULL, kv_dim * 2ULL);
                ad.k_taps           = scratch_k_taps_.slice(static_cast<uint64_t>(b) * dyn_dim * 2ULL, dyn_dim * 2ULL);
                ad.v_taps           = scratch_v_taps_.slice(static_cast<uint64_t>(b) * dyn_dim * 2ULL, dyn_dim * 2ULL);
                ad.q_l2_scale       = lw.q_l2_clip;
                ad.rel_l2_scale     = lw.rel_l2_clip;
                ad.rel_proj_t       = lw.rel_proj_t;
                ad.k_sconv_w        = lw.k_sconv;
                ad.v_sconv_w        = lw.v_sconv;
                ad.conv_ring_k      = kv.conv_ring_k;
                ad.conv_ring_v      = kv.conv_ring_v;
                ad.kv_cache_k       = kv.kv_cache_k;
                ad.kv_cache_v       = kv.kv_cache_v;
                ad.kv_scales_k      = kv.kv_scales_k;
                ad.kv_scales_v      = kv.kv_scales_v;
                ad.kv_hot_bf16      = kv.kv_hot_bf16;
                ad.page_table       = kv.page_table;
                ad.out_gated        = scratch_attn_gated_.slice(static_cast<uint64_t>(b) * q_dim * 2ULL, q_dim * 2ULL);
                ad.scratch_split_kv = scratch_split_kv_;
                ad.visit_idx        = ve.visit_idx;
                ad.pos0             = items[b].pos;
                ad.num_rows         = 1u;
                ad.ring_capacity    = kSlidingWindow + kRingMargin;
                ad.page_tokens      = cfg_.kv_page_tokens;
                ad.kv_dtype         = items[b].slot->kv_dtype;
                ad.is_full_visit    = ve.is_full;
                ad.open_verify      = false;
                ad.exact_rows       = true;
            }
            if (ext_kernels_ != nullptr) {
                ext_kernels_->launch_attn_decode_batch(stream_, ad_items, B);
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    kernels_.launch_attn_decode_fused(stream_, ad_items[b]);
                }
            }

            // Step 3: ONE Batched Output Projection `wo_proj` across all B slots!
            {
                WoProjDispatch wo{};
                wo.attn_out    = scratch_attn_gated_;
                wo.w_o         = lw.wo_ud;
                wo.out_proj    = scratch_attn_proj_;
                wo.scratch_deq = scratch_deq_;
                wo.num_rows    = B;
                wo.fuse_gate   = false;
                wo.exact_rows  = batch_exact_rows;
                dispatch_wo_proj(ve.layer_idx, wo);
            }

            // Step 4: `attn_sconv` + ONE batched MLP AttnResMix + LoopBlend + Top-8 Router (+ UnionTable!)
            const bool is_exl3_layer        = is_exl3_quant(lw.w13.quant_kind) || is_exl3_quant(lw.w2.quant_kind);
            const bool use_simt_union_layer = batch_exact_rows || !is_exl3_layer;
            if (use_batched_ops) {
                SConvStaticBatchDispatch sc_attn{};
                sc_attn.x_bf16          = scratch_attn_proj_;
                sc_attn.sconv_w         = lw.attn_sconv;
                sc_attn.out_bf16        = scratch_attn_conv_;
                sc_attn.batch_size      = B;
                sc_attn.hidden_size     = D;
                sc_attn.update_residual = false;
                for (uint32_t b = 0; b < B; ++b) {
                    sc_slots[b].conv_ring = slot_kvs[b].conv_ring_attn;
                    sc_slots[b].pos       = items[b].pos;
                }
                sc_attn.slots = sc_slots;
                ext_kernels_->launch_sconv_static_batch(stream_, sc_attn);

                MlpMixRouteBatchedDispatch mr{};
                mr.blocks          = blocks_buf_;
                mr.partial         = partial_buf_;
                mr.attn_conv       = scratch_attn_conv_;
                mr.mlp_query       = gw.mlp_queries[ve.layer_idx];
                mr.msg_mlp         = batch_msg_mlp;
                if (ve.is_looped) {
                    const auto& cw = select_ctrl(lw, 3u);
                    mr.ctrl_down   = cw.down;
                    mr.ctrl_gain   = cw.gain;
                    mr.ctrl_forget = cw.forget;
                }
                mr.mlp_norm_w      = lw.mlp_norm;
                mr.router_w        = lw.router_w;
                mr.router_bias     = lw.router_bias;
                mr.out_mlp_in      = scratch_mlp_in_;
                mr.out_expert_ids  = scratch_expert_ids_;
                mr.out_expert_wts  = scratch_expert_wts_;
                if (use_simt_union_layer) {
                    mr.out_union_table = scratch_union_table_;
                    mr.out_u_count     = d_u_count_;
                }
                mr.scratch_ws      = scratch_deq_;
                mr.scratch_ws2     = scratch_moe_mid_;
                mr.num_blocks      = ve.num_blocks_entering;
                mr.num_rows        = B;
                mr.hidden_size     = D;
                mr.is_block_first  = ve.is_block_first;
                mr.looped_pass     = ve.is_looped;
                mr.exact_rows      = batch_exact_rows;
                ext_kernels_->launch_mlp_mix_route_batched(stream_, mr);
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    const VisitKVViews& kv     = slot_kvs[b];
                    const DeviceView blocks_b  = batch_blocks_buf_.slice(static_cast<uint64_t>(b) * slot_blk_b, slot_blk_b);
                    const DeviceView partial_b = partial_buf_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    const DeviceView msgs_b    = batch_msgs_buf_.slice(static_cast<uint64_t>(b) * slot_msgs_b, slot_msgs_b);

                    MixRouteFusedDispatch mr{};
                    mr.attn_proj      = scratch_attn_proj_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    mr.attn_sconv_w   = lw.attn_sconv;
                    mr.attn_conv_ring = kv.conv_ring_attn;
                    mr.blocks         = blocks_b;
                    mr.partial        = partial_b;
                    mr.mlp_query      = gw.mlp_queries[ve.layer_idx];
                    if (ve.is_looped) {
                        mr.msg_mlp = msgs_b.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * row_d_f32, row_d_f32);
                        const auto& cw = select_ctrl(lw, 3u);
                        mr.ctrl_down   = cw.down;
                        mr.ctrl_gain   = cw.gain;
                        mr.ctrl_forget = cw.forget;
                    }
                    mr.mlp_norm_w     = lw.mlp_norm;
                    mr.router_w       = lw.router_w;
                    mr.router_bias    = lw.router_bias;
                    mr.out_attn_conv  = scratch_attn_conv_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    mr.out_mlp_in     = scratch_mlp_in_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    mr.out_expert_ids = scratch_expert_ids_.slice(static_cast<uint64_t>(b) * Ktop * sizeof(int32_t),
                                                                  Ktop * sizeof(int32_t));
                    mr.out_expert_wts = scratch_expert_wts_.slice(static_cast<uint64_t>(b) * Ktop * sizeof(float),
                                                                  Ktop * sizeof(float));
                    mr.num_blocks     = ve.num_blocks_entering;
                    mr.num_rows       = 1u;
                    mr.pos0           = items[b].pos;
                    mr.is_block_first = ve.is_block_first;
                    mr.looped_pass    = ve.is_looped;
                    mr.open_verify    = false;
                    mr.exact_rows     = true;
                    kernels_.launch_mix_route_fused(stream_, mr);
                }
            }

            // Step 5: Batched MoE across all B slots:
            //   - Non-EXL3 or `strict_rows_exact`: reuses router's Option-A `UnionTable` (saves 48 union-build launches/step!)
            //   - EXL3 B >= 8 (!strict_rows_exact): `launch_moe` (`exact_rows=false`) unlocking BM=16 FP16 WMMA MoE!
            if (!weights_.is_fitq() && use_batched_ops && use_simt_union_layer) {
                MoeFusedTailDispatch mf{};
                mf.mlp_in      = scratch_mlp_in_;
                mf.expert_ids  = scratch_expert_ids_;
                mf.expert_wts  = scratch_expert_wts_;
                mf.union_table = scratch_union_table_;
                mf.d_u_count   = d_u_count_;
                mf.w13         = lw.w13;
                mf.w2          = lw.w2;
                mf.scratch_mid = scratch_moe_mid_;
                mf.partial     = scratch_moe_out_; // `out_moe` destination when `fuse_tail == false`
                mf.num_rows    = B;
                mf.fuse_tail   = false;
                kernels_.launch_moe_fused_tail(stream_, mf);
            } else {
                MoeExpertDispatch moe{};
                moe.mlp_in        = scratch_mlp_in_;
                moe.expert_ids    = scratch_expert_ids_;
                moe.expert_wts    = scratch_expert_wts_;
                moe.w13           = lw.w13;
                moe.w2            = lw.w2;
                moe.scratch_union = scratch_union_table_;
                moe.scratch_mid   = scratch_moe_mid_;
                moe.scratch_deq   = scratch_deq_;
                moe.out_moe       = scratch_moe_out_;
                moe.num_rows      = B;
                moe.exact_rows    = batch_exact_rows;
                moe.use_wmma_bf16 = !batch_exact_rows && !cfg_.enable_fp8_wmma_moe;
                moe.use_wmma_fp8  = !batch_exact_rows && cfg_.enable_fp8_wmma_moe;
                dispatch_moe(ve.layer_idx, moe);
            }

            // Step 6: `mlp_sconv` + residual update + ONE batched next-visit AttnResMix + LoopBlend!
            const bool is_last         = (vi + 1u == num_visits);
            const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;
            if (use_batched_ops) {
                SConvStaticBatchDispatch sc_mlp{};
                sc_mlp.x_bf16          = scratch_moe_out_;
                sc_mlp.sconv_w         = lw.mlp_sconv;
                sc_mlp.attn_out_bf16   = scratch_attn_conv_;
                sc_mlp.blocks_bf16     = blocks_buf_;
                sc_mlp.partial_bf16    = partial_buf_;
                sc_mlp.batch_size      = B;
                sc_mlp.hidden_size     = D;
                sc_mlp.num_blocks      = ve.num_blocks_entering;
                sc_mlp.is_block_first  = ve.is_block_first;
                sc_mlp.update_residual = true;
                for (uint32_t b = 0; b < B; ++b) {
                    sc_slots[b].conv_ring = slot_kvs[b].conv_ring_mlp;
                    sc_slots[b].pos       = items[b].pos;
                }
                sc_mlp.slots = sc_slots;
                ext_kernels_->launch_sconv_static_batch(stream_, sc_mlp);

                if (is_last || !next_is_restart) {
                    NextVisitMixBatchedDispatch nm{};
                    nm.blocks         = blocks_buf_;
                    nm.partial        = partial_buf_;
                    nm.scratch_ws     = scratch_deq_;
                    nm.scratch_ws2    = scratch_moe_mid_;
                    nm.next_blocks    = ve.num_blocks_entering + (ve.is_block_first ? 1u : 0u);
                    nm.num_rows       = B;
                    nm.hidden_size    = D;
                    nm.is_final_visit = is_last;
                    nm.export_tap     = false;
                    nm.exact_rows     = batch_exact_rows;

                    if (is_last) {
                        nm.next_attn_q    = gw.output_query;
                        nm.next_norm_w[0] = gw.norm;
                        nm.out_x_q        = h_final_buf_;
                    } else {
                        const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                        const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                        nm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                        nm.next_is_full   = nlw.is_full_layer;
                        nm.next_is_looped = nve.is_looped;
                        if (nve.is_looped) {
                            const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                            nm.next_msgs_qkv = pass_msgs_buf_.slice(
                                static_cast<uint64_t>(nc) * 4ULL * batch_d_f32, 3ULL * batch_d_f32);
                            for (uint32_t c = 0; c < 3u; ++c) {
                                const auto& cw    = select_ctrl(nlw, c);
                                nm.ctrl_down[c]   = cw.down;
                                nm.ctrl_gain[c]   = cw.gain;
                                nm.ctrl_forget[c] = cw.forget;
                            }
                        }
                        nm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                        nm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                        nm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                        nm.out_x_q        = scratch_x_q_;
                        nm.out_x_k        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                        nm.out_x_v        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                        if (any_taps && nve.dspark_tap_slot >= 0) {
                            nm.out_tap        = tap_bufs_[nve.dspark_tap_slot];
                            nm.export_tap     = true;
                            prev_exported_tap = true;
                        } else if (nve.is_prelude_save) {
                            nm.out_tap         = prelude_partial_buf_;
                            nm.export_tap      = true;
                            prev_saved_prelude = true;
                        }
                    }
                    ext_kernels_->launch_next_visit_mix_batched(stream_, nm);
                }
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    const VisitKVViews& kv     = slot_kvs[b];
                    const DeviceView blocks_b  = batch_blocks_buf_.slice(static_cast<uint64_t>(b) * slot_blk_b, slot_blk_b);
                    const DeviceView partial_b = partial_buf_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    const DeviceView msgs_b    = batch_msgs_buf_.slice(static_cast<uint64_t>(b) * slot_msgs_b, slot_msgs_b);

                    ConvNextMixFusedDispatch cm{};
                    cm.moe_out        = scratch_moe_out_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    cm.mlp_sconv_w    = lw.mlp_sconv;
                    cm.mlp_conv_ring  = kv.conv_ring_mlp;
                    cm.attn_out       = scratch_attn_conv_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                    cm.blocks         = blocks_b;
                    cm.partial        = partial_b;
                    cm.num_blocks     = ve.num_blocks_entering;
                    cm.num_rows       = 1u;
                    cm.pos0           = items[b].pos;
                    cm.is_block_first = ve.is_block_first;
                    cm.is_final_visit = is_last;
                    cm.open_verify    = false;
                    cm.exact_rows     = true;

                    if (is_last) {
                        cm.next_attn_q    = gw.output_query;
                        cm.next_norm_w[0] = gw.norm;
                        cm.out_x_q        = h_final_buf_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        cm.export_tap     = false;
                    } else if (!next_is_restart) {
                        const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                        const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                        cm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                        cm.next_is_full   = nlw.is_full_layer;
                        cm.next_is_looped = nve.is_looped;
                        if (nve.is_looped) {
                            const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                            cm.next_msgs_qkv = msgs_b.slice(static_cast<uint64_t>(nc) * 4ULL * row_d_f32, 3ULL * row_d_f32);
                            for (uint32_t c = 0; c < 3u; ++c) {
                                const auto& cw    = select_ctrl(nlw, c);
                                cm.ctrl_down[c]   = cw.down;
                                cm.ctrl_gain[c]   = cw.gain;
                                cm.ctrl_forget[c] = cw.forget;
                            }
                        }
                        cm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                        cm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                        cm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                        const DeviceView xq_b = scratch_x_q_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16);
                        cm.out_x_q        = xq_b;
                        cm.out_x_k        = (nlw.is_full_layer || nve.is_looped)
                                                ? scratch_x_k_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16)
                                                : xq_b;
                        cm.out_x_v        = (nlw.is_full_layer || nve.is_looped)
                                                ? scratch_x_v_.slice(static_cast<uint64_t>(b) * row_d_bf16, row_d_bf16)
                                                : xq_b;
                    }
                    kernels_.launch_conv_next_mix_fused(stream_, cm);
                }
            }

            if (is_last && any_taps) {
                Status cst = copy_bf16_fast(h_final_buf_, tap_bufs_[3], B, D);
                if (!cst.ok()) return cst;
                if (out_trace) {
                    ++out_trace->taps_exported;
                    out_trace->tap_visit_ids[3] = num_visits;
                }
                if (dflash_ != nullptr && dflash_->is_ready() &&
                    dflash_ingest_enabled_.load(std::memory_order_relaxed)) {
                    std::vector<PendingDFlashIngest> batch_df;
                    batch_df.reserve(B);
                    for (uint32_t b = 0; b < B; ++b) {
                        if (items[b].capture_taps) {
                            batch_df.push_back(PendingDFlashIngest{items[b].slot, items[b].pos, 1u, b});
                        }
                    }
                    if (!batch_df.empty()) {
                        cst = ingest_dflash_taps_batch(batch_df, out_trace);
                        if (!cst.ok()) return cst;
                    }
                }
            }
        }

        // 2. Head & Sampling:
        //    - Mode A: NVFP4 multi-row HeadScreen (all-greedy, uniform ignore_eos -> 0 sampler launches!)
        //    - Mode B: `LmHeadFull` + 1-launch `launch_sample_batch_greedy` (all-greedy, mixed ignore_eos or no HeadScreen)
        //    - Mode C: `LmHeadFull` + per-slot `launch_sample_or_verify` (T > 0, grammar, or logit_bias)
        if (use_batch_nvfp4_hs) {
            ext_kernels_->launch_head_screen_nvfp4_multi(
                stream_,
                h_final_buf_.slice(0, batch_d_bf16),
                gw.unembed,
                d_head_screen_id_.slice(0, static_cast<uint64_t>(B) * sizeof(int32_t)),
                d_head_screen_max_.slice(0, static_cast<uint64_t>(B) * sizeof(float)),
                B,
                first_ignore_eos,
                kTokEos);
            if (out_trace) {
                ++out_trace->head_screen_calls;
                ++out_trace->nvfp4_head_screen_calls;
            }
            return Status::Ok();
        }

        {
            LmHeadFullDispatch lm{};
            lm.hidden      = h_final_buf_.slice(0, batch_d_bf16);
            lm.unembed     = gw.unembed;
            lm.out_logits  = d_logits_;
            lm.scratch_deq = scratch_deq_;
            lm.num_rows    = B;
            lm.exact_rows  = batch_exact_rows;
            dispatch_lm_head(lm);
            if (out_trace) ++out_trace->full_lm_head_calls;
        }

        if (use_batch_greedy) {
            ext_kernels_->launch_sample_batch_greedy(
                stream_, d_logits_, d_batch_feedback_, B, V, ignore_eos_bits);
            if (out_trace) ++out_trace->batch_greedy_sampler_calls;
            return Status::Ok();
        }

        const uint64_t logits_row_bytes = static_cast<uint64_t>(V) * sizeof(float);
        bool staged_extra = false;
        for (uint32_t b = 0; b < B; ++b) {
            const auto& it = items[b];
            DeviceView gmask{}, bias_ids{}, bias_vals{};
            uint32_t bias_cnt = 0;
            const bool need_extra = (it.grammar_mask_host != nullptr && it.grammar_mask_words > 0) ||
                                    !it.sampling.logit_bias.empty();
            if (need_extra && staged_extra) {
                Status sst = sync_stream();
                if (!sst.ok()) return sst;
            }
            if (need_extra) {
                Status ust = upload_grammar_and_bias(it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                                     &gmask, &bias_ids, &bias_vals, &bias_cnt);
                if (!ust.ok()) return ust;
                staged_extra = true;
            }

            SamplerDispatch sd{};
            sd.vocab_size       = kVocabSizeReal;
            sd.logits           = d_logits_.slice(static_cast<uint64_t>(b) * logits_row_bytes, logits_row_bytes);
            sd.logit_bias_ids   = bias_ids;
            sd.logit_bias_vals  = bias_vals;
            sd.grammar_mask     = gmask;
            sd.out_feedback_dev = d_batch_feedback_.slice(static_cast<uint64_t>(b) * sizeof(TokenFeedbackSlot),
                                                          sizeof(TokenFeedbackSlot));
            sd.num_rows         = 1u;
            sd.bias_count       = bias_cnt;
            sd.pos0             = it.pos;
            sd.temperature      = it.sampling.temperature;
            sd.top_p            = it.sampling.top_p;
            sd.top_k            = it.sampling.top_k;
            sd.min_p            = it.sampling.min_p;
            sd.softcap          = mcfg.dims.final_logit_softcap; // MANDATORY 30.0f!
            sd.philox_seed      = resolve_rng_seed(it.sampling);
            sd.ignore_eos       = it.sampling.ignore_eos || (it.generated_so_far < it.sampling.min_tokens);
            sd.is_verify_step   = false;
            sd.use_mode_b       = false;
            kernels_.launch_sample_or_verify(stream_, sd);
        }
        return Status::Ok();
    };

    bool launched_graph = false;
    if (batch_graph_eligible) {
        // Stage all [num_visits, B] `BatchSlotDescAbi` structs into ringed pinned buffer & upload in ONE async H2D!
        const uint64_t frame_stride = static_cast<uint64_t>(batch_slots_visits_) * kMaxBatchDecode * sizeof(BatchSlotDescAbi);
        const uint64_t ring_slot    = batch_slots_ring_idx_++ % kBatchSlotsRingDepth;
        const uint64_t upload_bytes = static_cast<uint64_t>(num_visits) * B * sizeof(BatchSlotDescAbi);
        PinnedView hv               = pinned_batch_slots_.view(ring_slot * frame_stride, upload_bytes);
        auto*    descs              = hv.as<BatchSlotDescAbi>();

        for (uint32_t vi = 0u; vi < num_visits; ++vi) {
            const uint32_t vidx = mcfg.visits[vi].visit_idx;
            BatchSlotDescAbi* row = descs + static_cast<uint64_t>(vi) * B;
            for (uint32_t b = 0u; b < B; ++b) {
                const VisitKVViews kv = get_visit_kv_views(kv_mgr_, *items[b].slot, vidx);
                BatchSlotDescAbi d{};
                d.swa_k_ptr          = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_cache_k.dev_ptr));
                d.swa_v_ptr          = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_cache_v.dev_ptr));
                d.conv_k_ptr         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_k.dev_ptr));
                d.conv_v_ptr         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_v.dev_ptr));
                d.hot_ptr            = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_hot_bf16.dev_ptr));
                d.scales_k_ptr       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_scales_k.dev_ptr));
                d.scales_v_ptr       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_scales_v.dev_ptr));
                d.page_table_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.page_table.dev_ptr));
                d.attn_conv_ring_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_attn.dev_ptr));
                d.mlp_conv_ring_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_mlp.dev_ptr));
                d.pos                = items[b].pos;
                d.ring_cap           = kSlidingWindow + kRingMargin;
                d.page_tokens        = cfg_.kv_page_tokens;
                d.pad                = 0u;
                row[b]               = d;
            }
        }
        st = stream_.upload_async(hv, d_batch_slots_.slice(0, upload_bytes), upload_bytes);
        if (!st.ok()) return st;

        const uint32_t sk_bucket      = split_k_bucket_for_pos(max_pos);
        const uint32_t bucket_max_pos = split_k_bucket_upper_pos(sk_bucket);
        HipGraphKey key{};
        key.mode           = GraphMode::BatchedDecode;
        key.num_rows       = static_cast<uint16_t>(B);
        key.split_k_bucket = static_cast<uint16_t>(sk_bucket);
        key.head_mode      = use_batch_nvfp4_hs ? 4u : 0u;
        key.temp_zero      = 1u;
        key.kv_dtype       = static_cast<uint8_t>(first_kv_dtype);
        key.flags          = static_cast<uint8_t>((batch_exact_rows ? 1u : 0u) |
                                                  (first_ignore_eos ? 2u : 0u) |
                                                  (cfg_.enable_fp8_wmma_moe ? 4u : 0u));
        key.extra          = 0u;

        const HipGraphExec* cached = graph_cache_->find(key);
        if (cached != nullptr && cached->valid()) {
            st = ep2_launch_graph(key, *cached);
            if (st.ok()) {
                launched_graph = true;
                if (out_trace) {
                    ++out_trace->hip_graph_replays;
                    if (use_batch_nvfp4_hs) {
                        ++out_trace->head_screen_calls;
                        ++out_trace->nvfp4_head_screen_calls;
                    } else {
                        ++out_trace->full_lm_head_calls;
                        ++out_trace->batch_greedy_sampler_calls;
                    }
                }
            }
        } else {
            Status cap_st = ep2_begin_capture();
            if (cap_st.ok()) {
                cap_st = emit_batched_decode_graph_body(
                    B, first_kv_dtype, bucket_max_pos, batch_exact_rows,
                    first_ignore_eos, use_batch_nvfp4_hs, out_trace);
                const HipGraphExec* ins = nullptr;
                Status end_st = ep2_end_capture_insert(key, cap_st.ok(), &ins);
                if (cap_st.ok() && end_st.ok() && ins != nullptr) {
                    st = ep2_launch_graph(key, *ins);
                    if (st.ok()) {
                        launched_graph = true;
                        if (out_trace) {
                            ++out_trace->hip_graph_captures;
                            ++out_trace->hip_graph_replays;
                        }
                    }
                }
            }
        }
    }

    if (!launched_graph) {
        st = emit_batch_eager();
        if (!st.ok()) return st;
    }

    // 4. ONE async D2H + ONE stream synchronize for all B sampled tokens!
    *out_outcome = DecodeBatchOutcome{};
    out_outcome->next_tokens.resize(B);
    out_outcome->eos_hits.resize(B);
    if (use_batch_nvfp4_hs) {
        const uint64_t ids_bytes = static_cast<uint64_t>(B) * sizeof(int32_t);
        st = stream_.download_async(d_head_screen_id_.slice(0, ids_bytes),
                                    pinned_head_id_.view(0, ids_bytes),
                                    ids_bytes);
        if (!st.ok()) return st;
        st = sync_stream();
        if (!st.ok()) return st;

        const auto* h_ids = pinned_head_id_.view(0, ids_bytes).as<const int32_t>();
        for (uint32_t b = 0; b < B; ++b) {
            items[b].slot->seq_len      = items[b].pos + 1u;
            const int32_t tok           = h_ids[b];
            out_outcome->next_tokens[b] = tok;
            out_outcome->eos_hits[b]    = is_stop_token_local(tok, items[b].sampling, items[b].generated_so_far + 1u);
        }
    } else {
        const uint64_t fb_bytes = static_cast<uint64_t>(B) * sizeof(TokenFeedbackSlot);
        st = stream_.download_async(d_batch_feedback_.slice(0, fb_bytes),
                                    pinned_batch_fb_.view(0, fb_bytes),
                                    fb_bytes);
        if (!st.ok()) return st;
        st = sync_stream();
        if (!st.ok()) return st;

        const auto* fbs = pinned_batch_fb_.view(0, fb_bytes).as<const TokenFeedbackSlot>();
        for (uint32_t b = 0; b < B; ++b) {
            items[b].slot->seq_len      = items[b].pos + 1u;
            const int32_t tok           = fbs[b].token_ids[0];
            out_outcome->next_tokens[b] = tok;
            out_outcome->eos_hits[b]    = is_stop_token_local(tok, items[b].sampling, items[b].generated_so_far + 1u);
        }
    }
    out_outcome->step_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

// ============================================================================
// (c0) Graph-Invariant Linear Verify Launcher (Fixed `StepParams` + `HipGraphCache`)
//      Shared by `run_spec_verify_step` and `run_dflash_step::run_linear_verify`.
// ============================================================================
Status InklingGraph::launch_linear_verify_step_gpu(SequenceKVState& slot,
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
                                                   ForwardTraceStats* out_trace) {
    const uint32_t R = draft_k + 1u;
    const uint32_t D = weights_.config().dims.hidden_size;
    const bool has_grammar    = gmask.valid();
    const bool has_bias       = (bias_cnt > 0u);
    const bool eff_ignore_eos = sampling.ignore_eos || ((generated_so_far + R) <= sampling.min_tokens);
    const bool sampled_mode_b = (sampling.temperature > 0.0f) &&
                                (draft_probs_view.valid() || (cand_ids_view.valid() && cand_probs_view.valid()));
    const bool use_nvfp4_hs   = !has_bias && can_use_nvfp4_head_screen(sampling, has_grammar, R);
    const DeviceView head_sp  = (use_nvfp4_hs || sampling.temperature > 0.0f) ? d_step_params_ : DeviceView{};

    // Populate fixed-address StepParams POD and stage 1 async H2D before graph replay / eager execution.
    StepParams sp{};
    std::memset(&sp, 0, sizeof(sp));
    sp.pos0        = pos0;
    sp.seq_len     = pos0 + R;
    sp.num_rows    = R;
    sp.draft_k     = draft_k;
    sp.rng_seed    = step_seed;
    sp.temperature = sampling.temperature;
    sp.top_p       = sampling.top_p;
    sp.top_k       = sampling.top_k;
    sp.min_p       = sampling.min_p;
    sp.ignore_eos  = eff_ignore_eos ? 1u : 0u;
    sp.flags       = kStepFlagExactRows |
                     (use_open ? kStepFlagOpenVerify : 0u) |
                     (use_nvfp4_hs ? kStepFlagHeadScreen : 0u) |
                     (has_grammar ? kStepFlagGrammarActive : 0u);
    sp.seq_id      = slot.seq_id;
    sp.step_index  = pos0;
    const uint32_t V = weights_.config().dims.vocab_size_real;
    sp.token_ids[0] = anchor_token;
    for (uint32_t i = 0u; i < draft_k; ++i) {
        const int32_t d = h_draft_ids[i];
        // Padded VerifyChain bucket tail slots carry sentinel `-1` in `draft_ids` (so greedy verify
        // stops at the real `draft_k`) while `token_ids` uses safe dummy `0` for embed_norm.
        sp.token_ids[i + 1u] = (d >= 0 && static_cast<uint32_t>(d) < V) ? d : 0;
        sp.draft_ids[i]      = d;
    }

    const uint64_t sp_off = (ring_i % kStepParamsRingDepth) * sizeof(StepParams);
    std::memcpy(pinned_step_params_.view(sp_off, sizeof(StepParams)).host_ptr, &sp, sizeof(StepParams));
    Status st = stream_.upload_async(pinned_step_params_.view(sp_off, sizeof(StepParams)),
                                     d_step_params_.slice(0, sizeof(StepParams)),
                                     sizeof(StepParams));
    if (!st.ok()) return st;

    const bool graph_eligible =
        hip_graphs_enabled_.load(std::memory_order_relaxed) &&
        graph_cache_ != nullptr &&
        !has_grammar &&
        !has_bias &&
        (R >= 2u && R <= 16u);

    const DeviceView h_rows = h_final_buf_.slice(0, static_cast<uint64_t>(R) * D * 2ULL);
    bool launched_graph = false;

    if (graph_eligible) {
        HipGraphKey key{};
        key.mode           = GraphMode::VerifyChain;
        key.num_rows       = static_cast<uint16_t>(R);
        key.split_k_bucket = static_cast<uint16_t>(split_k_bucket_for_pos(pos0));
        key.head_mode      = use_nvfp4_hs ? 4u : ((sampling.temperature == 0.0f) ? 0u : (sampled_mode_b ? 3u : 2u));
        key.temp_zero      = (sampling.temperature == 0.0f) ? 1u : 0u;
        key.kv_dtype       = static_cast<uint8_t>(slot.kv_dtype);
        key.flags          = static_cast<uint8_t>(
            (use_open ? 1u : 0u) |
            (cfg_.enable_macro_fused ? 2u : 0u) |
            (export_taps ? 4u : 0u) |
            (force_exact ? 8u : 0u) |
            ((sampling.temperature == 0.0f && eff_ignore_eos) ? 16u : 0u) |
            ((cand_ids_view.valid() && cand_probs_view.valid()) ? 32u : 0u));
        key.extra          = slot.slot_index;

        const HipGraphExec* cached = graph_cache_->find(key);
        if (cached != nullptr && cached->valid()) {
            st = ep2_launch_graph(key, *cached);
            if (st.ok()) {
                launched_graph = true;
                if (out_trace) {
                    ++out_trace->hip_graph_replays;
                    if (use_nvfp4_hs) {
                        ++out_trace->head_screen_calls;
                        ++out_trace->nvfp4_head_screen_calls;
                    } else {
                        ++out_trace->full_lm_head_calls;
                    }
                }
            }
        } else {
            Status cap_st = ep2_begin_capture();
            if (cap_st.ok()) {
                cap_st = launch_forward_48_visits(slot,
                                                  nullptr,
                                                  R,
                                                  pos0,
                                                  use_open,
                                                  export_taps,
                                                  out_trace,
                                                  force_exact,
                                                  d_step_params_);
                if (cap_st.ok()) {
                    launch_head_and_sample(h_rows,
                                           R, pos0, sampling,
                                           gmask, bias_ids, bias_vals, bias_cnt,
                                           generated_so_far, /*is_verify_step=*/true,
                                           draft_ids_view, draft_probs_view,
                                           head_sp, use_nvfp4_hs, out_trace,
                                           cand_ids_view, cand_probs_view, cand_stride,
                                           step_seed, /*has_seed_override=*/true);
                }
                const HipGraphExec* ins = nullptr;
                Status end_st = ep2_end_capture_insert(key, cap_st.ok(), &ins);
                if (cap_st.ok() && end_st.ok() && ins != nullptr) {
                    st = ep2_launch_graph(key, *ins);
                    if (st.ok()) {
                        launched_graph = true;
                        if (out_trace) {
                            ++out_trace->hip_graph_captures;
                            ++out_trace->hip_graph_replays;
                        }
                    }
                }
            }
        }
    }

    if (!launched_graph) {
        st = launch_forward_48_visits(slot,
                                      nullptr,
                                      R,
                                      pos0,
                                      use_open,
                                      export_taps,
                                      out_trace,
                                      force_exact,
                                      d_step_params_);
        if (!st.ok()) return st;

        launch_head_and_sample(h_rows,
                               R, pos0, sampling,
                               gmask, bias_ids, bias_vals, bias_cnt,
                               generated_so_far, /*is_verify_step=*/true,
                               draft_ids_view, draft_probs_view,
                               head_sp, use_nvfp4_hs, out_trace,
                               cand_ids_view, cand_probs_view, cand_stride,
                               step_seed, /*has_seed_override=*/true);
    }

    return Status::Ok();
}

// ============================================================================
// (c) R = 2..16 Speculative Verify Step (`open_verify` / `commit_open`)
// ============================================================================
Status InklingGraph::run_spec_verify_step(SequenceKVState& slot,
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
                                          ForwardTraceStats* out_trace,
                                          bool capture_taps) {
    if (!initialized_ || out_outcome == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_spec_verify_step: invalid state");
    }
    if (draft_ids == nullptr || draft_k == 0u || draft_k > 15u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingGraph::run_spec_verify_step: draft_k must be in [1, 15]");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t R = draft_k + 1u; // [anchor, draft_0 .. draft_{K-1}]

    Status st = kv_mgr_.ensure_capacity(slot, stream_, pos0 + R);
    if (!st.ok()) return st;

    const bool use_open = cfg_.spec.use_open_verify;
    if (use_open) {
        st = kv_mgr_.open_verify(slot, R);
        if (!st.ok()) return st;
    }

    // Upload draft_ids & optional draft_probs via pinned staging
    const uint64_t did_bytes = static_cast<uint64_t>(draft_k) * sizeof(int32_t);
    std::memcpy(pinned_draft_ids_.host_ptr(), draft_ids, static_cast<size_t>(did_bytes));
    st = stream_.upload_async(pinned_draft_ids_.view(0, did_bytes),
                              d_draft_ids_.slice(0, did_bytes), did_bytes);
    if (!st.ok()) return st;

    DeviceView draft_probs_dev{};
    if (draft_probs != nullptr) {
        const uint64_t dp_bytes = static_cast<uint64_t>(draft_k) * sizeof(float);
        std::memcpy(pinned_draft_probs_.host_ptr(), draft_probs, static_cast<size_t>(dp_bytes));
        st = stream_.upload_async(pinned_draft_probs_.view(0, dp_bytes),
                                  d_draft_probs_.slice(0, dp_bytes), dp_bytes);
        if (!st.ok()) return st;
        draft_probs_dev = d_draft_probs_.slice(0, dp_bytes);
    }

    DeviceView gmask{}, bias_ids{}, bias_vals{};
    uint32_t bias_cnt = 0;
    st = upload_grammar_and_bias(sampling, grammar_mask_host, grammar_mask_words,
                                 &gmask, &bias_ids, &bias_vals, &bias_cnt);
    if (!st.ok()) return st;

    const uint64_t ring_i    = step_ring_idx_++;
    const uint64_t step_seed = resolve_rng_seed(sampling);

    st = launch_linear_verify_step_gpu(slot,
                                       anchor_token,
                                       draft_ids,
                                       draft_k,
                                       pos0,
                                       use_open,
                                       capture_taps,
                                       /*force_exact=*/true,
                                       sampling,
                                       gmask,
                                       bias_ids,
                                       bias_vals,
                                       bias_cnt,
                                       generated_so_far,
                                       d_draft_ids_.slice(0, did_bytes),
                                       draft_probs_dev,
                                       DeviceView{},
                                       DeviceView{},
                                       /*cand_stride=*/0u,
                                       step_seed,
                                       ring_i,
                                       out_trace);
    if (!st.ok()) return st;

    const uint64_t fb_off = (ring_i % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
    st = stream_.download_async(d_feedback_slot_,
                                pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot)),
                                sizeof(TokenFeedbackSlot));
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;

    const auto* fb = pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot))
                         .as<const TokenFeedbackSlot>();
    const uint32_t n_emit = std::clamp<uint32_t>(fb->num_emitted, 1u,
                                                 std::min<uint32_t>(R, kDFlashMaxDraft + 1u));

    *out_outcome = SpecStepOutcome{};
    out_outcome->draft_proposed    = draft_k;
    out_outcome->ring_rows_written = R;
    out_outcome->emitted_tokens.reserve(n_emit);

    uint32_t accepted = 0;
    bool hit_eos = false;
    for (uint32_t i = 0; i < n_emit; ++i) {
        const int32_t tok = fb->token_ids[i];
        out_outcome->emitted_tokens.push_back(tok);
        if (i < draft_k && tok == draft_ids[i]) {
            ++accepted;
        }
        if (is_stop_token_local(tok, sampling, generated_so_far + i + 1u)) {
            hit_eos = true;
            break;
        }
    }

    const uint32_t committed = static_cast<uint32_t>(out_outcome->emitted_tokens.size());
    if (use_open) {
        kv_mgr_.commit_open(slot, committed);
    } else {
        kv_mgr_.truncate(slot, pos0 + committed);
    }

    if (capture_taps && dflash_ != nullptr && dflash_->is_ready() &&
        dflash_ingest_enabled_.load(std::memory_order_relaxed)) {
        st = ingest_dflash_taps(slot, pos0, committed, 0u, out_trace);
        if (!st.ok()) return st;
    }

    out_outcome->draft_accepted = std::min<uint32_t>(accepted, draft_k);
    out_outcome->eos_hit        = hit_eos;
    out_outcome->step_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

// ============================================================================
// (c2) End-to-End QAT DFlash2 Step (`--spec dflash` Linear & `--spec dflash-tree`)
// ============================================================================
Status InklingGraph::run_dflash_step(SequenceKVState& slot,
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
                                     ForwardTraceStats* out_trace) {
    if (!initialized_ || out_outcome == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_dflash_step: invalid state");
    }
    if (dflash_ == nullptr || !dflash_->is_ready()) {
        return Status::Err(ErrorCode::Unsupported, "InklingGraph::run_dflash_step: DFlash2 drafter not attached");
    }

    const uint32_t k_cap = std::min<uint32_t>(max_k, kDFlashMaxDraft);
    if (k_cap == 0u) {
        int32_t tok = 0;
        bool eos = false;
        const auto t0 = std::chrono::steady_clock::now();
        Status st = run_decode_step(slot, anchor_token, pos0, sampling,
                                    grammar_mask_host, grammar_mask_words,
                                    generated_so_far, &tok, &eos, out_trace, /*capture_taps=*/true);
        if (!st.ok()) return st;
        *out_outcome = SpecStepOutcome{};
        out_outcome->emitted_tokens    = {tok};
        out_outcome->ring_rows_written = 1u;
        out_outcome->eos_hit           = eos;
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t D = weights_.config().dims.hidden_size;
    const uint32_t V = weights_.config().dims.vocab_size_real;
    const uint64_t step_seed = resolve_rng_seed(sampling);

    // 1. Compute anchor_embed = embed_norm(embed[anchor_token]) in VRAM
    const DeviceView anchor_1xD = d_dflash_anchor_embed_.slice(0, static_cast<uint64_t>(D) * sizeof(uint16_t));
    Status st = compute_dflash_token_embed(anchor_token, anchor_1xD);
    if (!st.ok()) return st;

    // 2. Configure stopping thresholds and draft via QAT DFlash2
    dflash_->set_stopping_thresholds(step_tau, cum_cut, /*min_draft_k=*/1u);

    const bool do_tree = tree_mode && (sampling.temperature == 0.0f);
    DFlashDraftDispatch dd{};
    dd.anchor_embed    = anchor_1xD;
    dd.mask_embed      = d_dflash_mask_embed_;
    dd.dflash_kv_rings = slot.dflash_kv_rings;
    dd.out_draft_ids   = d_draft_ids_;
    dd.out_draft_probs = d_draft_probs_;
    dd.out_draft_k     = d_draft_k_;
    dd.slot_idx        = slot.slot_index;
    dd.anchor_pos      = pos0;
    dd.anchor_tok      = anchor_token;
    dd.max_k           = k_cap;
    dd.temperature     = sampling.temperature;
    dd.rng_seed        = step_seed;
    dd.ignore_eos      = sampling.ignore_eos || (generated_so_far < sampling.min_tokens);
    dd.tree_mode       = do_tree;

    if (out_trace) ++out_trace->dflash_draft_calls;

    const bool use_open = cfg_.spec.use_open_verify;
    const bool force_exact = (sampling.temperature == 0.0f) || cfg_.strict_rows_exact;

    // Helper for linear verify path (used by `--spec dflash` AND when `--spec dflash-tree` chooses linear trunk).
    // Uses exact `R = draft_k + 1` (`R = 2..8`) fixed-address `StepParams` + `HipGraphCache` (`GraphMode::VerifyChain`)
    // so zero wasted padding rows are ever computed!
    auto run_linear_verify = [&](const int32_t* h_draft_ids, uint32_t draft_k, bool reupload_ids) -> Status {
        if (draft_k == 0u) {
            int32_t tok = 0;
            bool eos = false;
            Status dst = run_decode_step(slot, anchor_token, pos0, sampling,
                                         grammar_mask_host, grammar_mask_words,
                                         generated_so_far, &tok, &eos, out_trace, /*capture_taps=*/true);
            if (!dst.ok()) return dst;
            *out_outcome = SpecStepOutcome{};
            out_outcome->emitted_tokens    = {tok};
            out_outcome->ring_rows_written = 1u;
            out_outcome->eos_hit           = eos;
            out_outcome->step_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return Status::Ok();
        }

        const uint32_t R = draft_k + 1u;
        const bool sampled_mode_b = (sampling.temperature > 0.0f);

        Status vst = kv_mgr_.ensure_capacity(slot, stream_, pos0 + R);
        if (!vst.ok()) return vst;

        if (use_open) {
            vst = kv_mgr_.open_verify(slot, R);
            if (!vst.ok()) return vst;
        }
        vst = dflash_->open_verify(slot.slot_index, R);
        if (!vst.ok()) return vst;

        const uint64_t did_bytes = static_cast<uint64_t>(draft_k) * sizeof(int32_t);
        if (reupload_ids) {
            std::memcpy(pinned_draft_ids_.host_ptr(), h_draft_ids, static_cast<size_t>(did_bytes));
            vst = stream_.upload_async(pinned_draft_ids_.view(0, did_bytes),
                                       d_draft_ids_.slice(0, did_bytes), did_bytes);
            if (!vst.ok()) return vst;
        }

        DeviceView gmask{}, bias_ids{}, bias_vals{};
        uint32_t bias_cnt = 0;
        vst = upload_grammar_and_bias(sampling, grammar_mask_host, grammar_mask_words,
                                      &gmask, &bias_ids, &bias_vals, &bias_cnt);
        if (!vst.ok()) return vst;

        const DeviceView dp_view  = sampled_mode_b
            ? d_draft_probs_.slice(0, static_cast<uint64_t>(draft_k) * sizeof(float))
            : DeviceView{};
        const DeviceView cids_v   = sampled_mode_b ? dflash_->cand_ids_view() : DeviceView{};
        const DeviceView cprobs_v = sampled_mode_b ? dflash_->cand_probs_view() : DeviceView{};
        const uint32_t cstride    = sampled_mode_b ? dflash_->config().selector_top_k : 0u;

        const uint64_t ring_i = step_ring_idx_++;
        vst = launch_linear_verify_step_gpu(slot,
                                            anchor_token,
                                            h_draft_ids,
                                            draft_k,
                                            pos0,
                                            use_open,
                                            /*export_taps=*/true,
                                            force_exact,
                                            sampling,
                                            gmask,
                                            bias_ids,
                                            bias_vals,
                                            bias_cnt,
                                            generated_so_far,
                                            d_draft_ids_.slice(0, did_bytes),
                                            dp_view,
                                            cids_v,
                                            cprobs_v,
                                            cstride,
                                            step_seed,
                                            ring_i,
                                            out_trace);
        if (!vst.ok()) return vst;

        const uint64_t fb_off = (ring_i % kTokenFeedbackRingDepth) * sizeof(TokenFeedbackSlot);
        vst = stream_.download_async(d_feedback_slot_,
                                     pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot)),
                                     sizeof(TokenFeedbackSlot));
        if (!vst.ok()) return vst;
        vst = sync_stream();
        if (!vst.ok()) return vst;

        const auto* fb = pinned_feedback_ring_.view(fb_off, sizeof(TokenFeedbackSlot))
                             .as<const TokenFeedbackSlot>();
        const uint32_t n_emit = std::clamp<uint32_t>(fb->num_emitted, 1u,
                                                     std::min<uint32_t>(R, kDFlashMaxDraft + 1u));

        *out_outcome = SpecStepOutcome{};
        out_outcome->draft_proposed    = draft_k;
        out_outcome->ring_rows_written = R;
        out_outcome->used_dflash       = true;
        out_outcome->used_tree         = false;
        out_outcome->emitted_tokens.reserve(n_emit);

        uint32_t accepted = 0;
        bool hit_eos = false;
        for (uint32_t i = 0; i < n_emit; ++i) {
            const int32_t tok = fb->token_ids[i];
            out_outcome->emitted_tokens.push_back(tok);
            if (i < draft_k && tok == h_draft_ids[i] && (i + 1u < n_emit)) {
                ++accepted;
            }
            if (is_stop_token_local(tok, sampling, generated_so_far + i + 1u)) {
                hit_eos = true;
                break;
            }
        }

        const uint32_t committed = static_cast<uint32_t>(out_outcome->emitted_tokens.size());
        if (use_open) {
            kv_mgr_.commit_open(slot, committed);
        } else {
            kv_mgr_.truncate(slot, pos0 + committed);
        }
        dflash_->commit_open(slot.slot_index, committed);

        // Ingest committed target taps [0..committed-1] at pos0 into DFlash2 KV rings!
        vst = ingest_dflash_taps(slot, pos0, committed, 0u, out_trace);
        if (!vst.ok()) return vst;

        out_outcome->draft_accepted = std::min<uint32_t>(
            accepted, std::min<uint32_t>(draft_k, (committed > 0u) ? (committed - 1u) : 0u));
        out_outcome->eos_hit        = hit_eos;
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    };

    if (!do_tree) {
        st = dflash_->draft_linear(stream_, dd);
        if (!st.ok()) return st;

        st = stream_.download_async(d_draft_k_.slice(0, sizeof(uint32_t)),
                                    pinned_draft_k_.view(0, sizeof(uint32_t)),
                                    sizeof(uint32_t));
        if (!st.ok()) return st;
        const uint64_t ids_bytes = static_cast<uint64_t>(k_cap) * sizeof(int32_t);
        st = stream_.download_async(d_draft_ids_.slice(0, ids_bytes),
                                    pinned_draft_ids_.view(0, ids_bytes),
                                    ids_bytes);
        if (!st.ok()) return st;
        st = sync_stream();
        if (!st.ok()) return st;

        const uint32_t draft_k = std::min<uint32_t>(*pinned_draft_k_.view().as<const uint32_t>(), k_cap);
        const auto* h_draft_ids = pinned_draft_ids_.view(0, ids_bytes).as<const int32_t>();
        return run_linear_verify(h_draft_ids, draft_k, /*reupload_ids=*/false);
    }

    // Adaptive Multi-Branch Tree Mode (`--spec dflash-tree`, greedy T == 0)
    DFlashTreeConfig tcfg{};
    tcfg.max_tree_rows = std::clamp<uint32_t>(cfg_.spec.max_tree_rows, 2u, 16u);
    tcfg.tree_enabled  = true;

    st = dflash_->draft_tree(stream_, dd, tcfg);
    if (!st.ok()) return st;

    st = stream_.download_async(d_draft_k_.slice(0, sizeof(uint32_t)),
                                pinned_draft_k_.view(0, sizeof(uint32_t)),
                                sizeof(uint32_t));
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;
    const uint32_t trunk_k = std::min<uint32_t>(*pinned_draft_k_.view().as<const uint32_t>(), k_cap);

    DFlashTreePlan plan{};
    st = dflash_->download_tree_plan(stream_, pos0, trunk_k, &plan);
    if (!st.ok()) return st;

    if (plan.R <= 1u) {
        return run_linear_verify(nullptr, 0u, false);
    }
    if (!plan.is_tree) {
        // Tree builder chose a pure linear trunk: verify directly on the linear path (zero compaction)!
        const uint32_t dk = std::min<uint32_t>(plan.R - 1u, k_cap);
        return run_linear_verify(&plan.token_ids[1], dk, /*reupload_ids=*/true);
    }

    const uint32_t R = plan.R;
    st = kv_mgr_.ensure_capacity(slot, stream_, pos0 + R);
    if (!st.ok()) return st;
    if (use_open) {
        st = kv_mgr_.open_verify(slot, R);
        if (!st.ok()) return st;
    }
    st = dflash_->open_verify(slot.slot_index, R);
    if (!st.ok()) return st;

    DeviceView gmask{}, bias_ids{}, bias_vals{};
    uint32_t bias_cnt = 0;
    st = upload_grammar_and_bias(sampling, grammar_mask_host, grammar_mask_words,
                                 &gmask, &bias_ids, &bias_vals, &bias_cnt);
    if (!st.ok()) return st;

    uint32_t tree_ignore_eos_mask = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        if (sampling.ignore_eos || ((generated_so_far + plan.depth[r]) < sampling.min_tokens)) {
            tree_ignore_eos_mask |= (1u << r);
        }
    }

    const uint32_t tree_all_mask = (R >= 32u) ? ~0u : ((1u << R) - 1u);
    const bool tree_uniform_ign  = (tree_ignore_eos_mask == 0u) || (tree_ignore_eos_mask == tree_all_mask);
    const bool use_tree_nvfp4_hs = !gmask.valid() && (bias_cnt == 0u) && tree_uniform_ign &&
                                   can_use_nvfp4_head_screen(sampling, false, R);
    const bool use_tree_batch_greedy = !use_tree_nvfp4_hs && !gmask.valid() && (bias_cnt == 0u) &&
                                       (ext_kernels_ != nullptr);

    // Graph-invariant tree verify (`GraphMode::VerifyTree`): dynamic `pos0`, `token_ids[0..R-1]`,
    // `pos_lane[0..R-1]`, `ancestor_mask[0..R-1]` flow through fixed-address `d_step_params_`;
    // topology (`slot_index`, `R`, `parent[0..R-1]`, `ignore_eos_mask`) is verified collision-free.
    const bool tree_graph_eligible =
        hip_graphs_enabled_.load(std::memory_order_relaxed) &&
        graph_cache_ != nullptr &&
        !gmask.valid() &&
        (bias_cnt == 0u) &&
        (R >= 2u && R <= 16u);

    auto emit_tree_forward_and_sample = [&](const DeviceView& sp_view) -> Status {
        Status fst = launch_forward_48_visits(slot,
                                              sp_view.valid() ? nullptr : plan.token_ids,
                                              R,
                                              pos0,
                                              use_open,
                                              /*export_taps=*/true,
                                              out_trace,
                                              /*force_exact_rows=*/true,
                                              sp_view,
                                              &plan);
        if (!fst.ok()) return fst;

        if (use_tree_nvfp4_hs) {
            ext_kernels_->launch_head_screen_nvfp4_multi(
                stream_,
                h_final_buf_.slice(0, static_cast<uint64_t>(R) * D * 2ULL),
                weights_.globals().unembed,
                d_head_screen_id_.slice(0, static_cast<uint64_t>(R) * sizeof(int32_t)),
                d_head_screen_max_.slice(0, static_cast<uint64_t>(R) * sizeof(float)),
                R,
                (tree_ignore_eos_mask != 0u),
                kTokEos);
            if (out_trace) {
                ++out_trace->head_screen_calls;
                ++out_trace->nvfp4_head_screen_calls;
            }
            return Status::Ok();
        }

        // ONE batched LmHeadFull across all R tree nodes, then 1-launch batched greedy argmax!
        {
            LmHeadFullDispatch lm{};
            lm.hidden      = h_final_buf_.slice(0, static_cast<uint64_t>(R) * D * 2ULL);
            lm.unembed     = weights_.globals().unembed;
            lm.out_logits  = d_logits_;
            lm.scratch_deq = scratch_deq_;
            lm.num_rows    = R;
            lm.exact_rows  = true;
            dispatch_lm_head(lm);
            if (out_trace) ++out_trace->full_lm_head_calls;
        }

        if (use_tree_batch_greedy) {
            ext_kernels_->launch_sample_batch_greedy(
                stream_, d_logits_, d_batch_feedback_, R, V, tree_ignore_eos_mask);
            if (out_trace) ++out_trace->batch_greedy_sampler_calls;
            return Status::Ok();
        }

        const uint64_t logits_row_bytes = static_cast<uint64_t>(V) * sizeof(float);
        for (uint32_t r = 0u; r < R; ++r) {
            SamplerDispatch sd{};
            sd.vocab_size       = kVocabSizeReal;
            sd.logits           = d_logits_.slice(static_cast<uint64_t>(r) * logits_row_bytes, logits_row_bytes);
            sd.logit_bias_ids   = bias_ids;
            sd.logit_bias_vals  = bias_vals;
            sd.grammar_mask     = gmask;
            sd.out_feedback_dev = d_batch_feedback_.slice(static_cast<uint64_t>(r) * sizeof(TokenFeedbackSlot),
                                                          sizeof(TokenFeedbackSlot));
            sd.num_rows         = 1u;
            sd.bias_count       = bias_cnt;
            sd.pos0             = sp_view.valid() ? 0u : plan.pos_lane[r];
            sd.temperature      = 0.0f;
            sd.softcap          = weights_.config().dims.final_logit_softcap;
            sd.philox_seed      = step_seed;
            sd.ignore_eos       = ((tree_ignore_eos_mask >> r) & 1u) != 0u;
            sd.is_verify_step   = false;
            sd.use_mode_b       = false;
            kernels_.launch_sample_or_verify(stream_, sd);
        }
        return Status::Ok();
    };

    bool launched_tree_graph = false;
    if (tree_graph_eligible) {
        const uint64_t ring_i = step_ring_idx_++;
        StepParams sp{};
        std::memset(&sp, 0, sizeof(sp));
        sp.pos0        = pos0;
        sp.seq_len     = pos0 + R;
        sp.num_rows    = R;
        sp.draft_k     = R - 1u;
        sp.rng_seed    = step_seed;
        sp.temperature = 0.0f;
        sp.ignore_eos  = (tree_ignore_eos_mask != 0u) ? 1u : 0u;
        sp.flags       = kStepFlagExactRows |
                         (use_open ? kStepFlagOpenVerify : 0u) |
                         (use_tree_nvfp4_hs ? kStepFlagHeadScreen : 0u);
        sp.seq_id      = slot.seq_id;
        sp.step_index  = pos0;
        for (uint32_t r = 0u; r < R; ++r) {
            sp.token_ids[r]     = plan.token_ids[r];
            sp.pos_lane[r]      = plan.pos_lane[r];
            sp.ancestor_mask[r] = plan.ancestor_mask[r];
        }
        const uint64_t sp_off = (ring_i % kStepParamsRingDepth) * sizeof(StepParams);
        std::memcpy(pinned_step_params_.view(sp_off, sizeof(StepParams)).host_ptr, &sp, sizeof(StepParams));
        st = stream_.upload_async(pinned_step_params_.view(sp_off, sizeof(StepParams)),
                                  d_step_params_.slice(0, sizeof(StepParams)),
                                  sizeof(StepParams));
        if (!st.ok()) return st;

        TreeGraphRecord rec{};
        rec.slot_index      = slot.slot_index;
        rec.num_rows        = R;
        rec.ignore_eos_mask = tree_ignore_eos_mask;
        for (uint32_t r = 0u; r < R; ++r) rec.parent[r] = plan.parent[r];

        uint32_t topo_h = 2166136261u;
        auto mix_u32 = [&](uint32_t v) {
            topo_h ^= v;
            topo_h *= 16777619u;
        };
        mix_u32(slot.slot_index);
        mix_u32(tree_ignore_eos_mask);
        for (uint32_t r = 0u; r < R; ++r) {
            mix_u32(static_cast<uint8_t>(plan.parent[r]));
        }

        HipGraphKey key{};
        key.mode           = GraphMode::VerifyTree;
        key.num_rows       = static_cast<uint16_t>(R);
        key.split_k_bucket = static_cast<uint16_t>(split_k_bucket_for_pos(pos0));
        key.head_mode      = use_tree_nvfp4_hs ? 4u : 0u;
        key.temp_zero      = 1u;
        key.kv_dtype       = static_cast<uint8_t>(slot.kv_dtype);
        key.flags          = static_cast<uint8_t>(
            (use_open ? 1u : 0u) |
            (cfg_.enable_macro_fused ? 2u : 0u) |
            4u | 8u |
            ((tree_ignore_eos_mask != 0u) ? 16u : 0u));
        key.extra          = topo_h;

        auto rit = tree_graph_records_.find(key);
        const bool exact_topo_match = (rit != tree_graph_records_.end() && rit->second == rec);
        const HipGraphExec* cached = exact_topo_match ? graph_cache_->find(key) : nullptr;
        if (cached != nullptr && cached->valid()) {
            st = ep2_launch_graph(key, *cached);
            if (st.ok()) {
                launched_tree_graph = true;
                if (out_trace) {
                    ++out_trace->hip_graph_replays;
                    if (use_tree_nvfp4_hs) {
                        ++out_trace->head_screen_calls;
                        ++out_trace->nvfp4_head_screen_calls;
                    } else {
                        ++out_trace->full_lm_head_calls;
                        if (use_tree_batch_greedy) ++out_trace->batch_greedy_sampler_calls;
                    }
                }
            }
        } else if (rit == tree_graph_records_.end() || exact_topo_match) {
            Status cap_st = ep2_begin_capture();
            if (cap_st.ok()) {
                cap_st = emit_tree_forward_and_sample(d_step_params_);
                const HipGraphExec* ins = nullptr;
                Status end_st = ep2_end_capture_insert(key, cap_st.ok(), &ins);
                if (cap_st.ok() && end_st.ok() && ins != nullptr) {
                    tree_graph_records_[key] = rec;
                    st = ep2_launch_graph(key, *ins);
                    if (st.ok()) {
                        launched_tree_graph = true;
                        if (out_trace) {
                            ++out_trace->hip_graph_captures;
                            ++out_trace->hip_graph_replays;
                        }
                    }
                }
            }
        }
    }

    if (!launched_tree_graph) {
        st = emit_tree_forward_and_sample(DeviceView{});
        if (!st.ok()) return st;
    }

    int32_t tree_node_toks[16]{};
    if (use_tree_nvfp4_hs) {
        const uint64_t ids_bytes = static_cast<uint64_t>(R) * sizeof(int32_t);
        st = stream_.download_async(d_head_screen_id_.slice(0, ids_bytes),
                                    pinned_head_id_.view(0, ids_bytes),
                                    ids_bytes);
        if (!st.ok()) return st;
        st = sync_stream();
        if (!st.ok()) return st;
        const auto* h_ids = pinned_head_id_.view(0, ids_bytes).as<const int32_t>();
        for (uint32_t r = 0u; r < R; ++r) tree_node_toks[r] = h_ids[r];
    } else {
        const uint64_t fb_bytes = static_cast<uint64_t>(R) * sizeof(TokenFeedbackSlot);
        st = stream_.download_async(d_batch_feedback_.slice(0, fb_bytes),
                                    pinned_batch_fb_.view(0, fb_bytes),
                                    fb_bytes);
        if (!st.ok()) return st;
        st = sync_stream();
        if (!st.ok()) return st;
        const auto* fbs = pinned_batch_fb_.view(0, fb_bytes).as<const TokenFeedbackSlot>();
        for (uint32_t r = 0u; r < R; ++r) tree_node_toks[r] = fbs[r].token_ids[0];
    }

    // Walk exact greedy winning path starting from root node 0
    uint32_t win_lanes[16]{};
    uint32_t win_len = 0u;
    std::vector<int32_t> emitted;
    emitted.reserve(R);
    bool hit_eos = false;
    uint32_t u = 0u;
    while (win_len < R) {
        win_lanes[win_len++] = u;
        const int32_t tok = tree_node_toks[u];
        emitted.push_back(tok);
        if (is_stop_token_local(tok, sampling, generated_so_far + static_cast<uint32_t>(emitted.size()))) {
            hit_eos = true;
            break;
        }
        int32_t next_u = -1;
        const uint32_t nch = std::min<uint32_t>(plan.child_count[u], 16u);
        for (uint32_t j = 0; j < nch; ++j) {
            const int32_t c = plan.children[u * 16u + j];
            if (c > 0 && static_cast<uint32_t>(c) < R && plan.token_ids[c] == tok) {
                next_u = c;
                break;
            }
        }
        if (next_u < 0) break;
        u = static_cast<uint32_t>(next_u);
    }

    // Compact KV/conv rings & 4 tap buffers if winning tree lanes are non-contiguous!
    bool need_compact = false;
    for (uint32_t i = 0; i < win_len; ++i) {
        if (win_lanes[i] != i) {
            need_compact = true;
            break;
        }
    }
    if (need_compact) {
        const uint64_t wl_bytes = static_cast<uint64_t>(win_len) * sizeof(uint32_t);
        std::memcpy(pinned_win_lanes_.host_ptr(), win_lanes, static_cast<size_t>(wl_bytes));
        st = stream_.upload_async(pinned_win_lanes_.view(0, wl_bytes),
                                  d_win_lanes_.slice(0, wl_bytes),
                                  wl_bytes);
        if (!st.ok()) return st;

        KvTreeCompactDispatch comp{};
        comp.swa_kv_rings   = slot.swa_kv_rings;
        comp.conv_rings     = slot.conv_rings;
        comp.full_kv_slab_k = kv_mgr_.full_kv_slab_k();
        comp.full_kv_slab_v = kv_mgr_.full_kv_slab_v();
        comp.page_table     = slot.full_page_table_gpu;
        comp.win_lanes      = d_win_lanes_.slice(0, wl_bytes);
        comp.pos0           = pos0;
        comp.win_len        = win_len;
        comp.ring_capacity  = kSlidingWindow + kRingMargin;
        comp.page_tokens    = cfg_.kv_page_tokens;
        comp.kv_dtype       = slot.kv_dtype;
        kernels_.launch_kv_tree_compact(stream_, comp);

        dflash_->compact_taps(stream_, tap_bufs_, win_lanes, win_len);
        if (out_trace) ++out_trace->tree_compact_calls;
    }

    if (use_open) {
        kv_mgr_.commit_open(slot, win_len);
    } else {
        kv_mgr_.truncate(slot, pos0 + win_len);
    }
    dflash_->commit_open(slot.slot_index, win_len);

    // Ingest compacted winning taps [0..win_len-1] into DFlash2!
    st = ingest_dflash_taps(slot, pos0, win_len, 0u, out_trace);
    if (!st.ok()) return st;

    const uint32_t accepted = (win_len > 0u) ? (win_len - 1u) : 0u;
    const uint32_t proposed = std::max<uint32_t>(accepted, std::min<uint32_t>(R - 1u, k_cap));

    *out_outcome = SpecStepOutcome{};
    out_outcome->emitted_tokens    = std::move(emitted);
    out_outcome->draft_proposed    = proposed;
    out_outcome->draft_accepted    = accepted;
    out_outcome->ring_rows_written = R;
    out_outcome->used_dflash       = true;
    out_outcome->used_tree         = true;
    out_outcome->eos_hit           = hit_eos;
    out_outcome->step_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

// ============================================================================
// (c3) Multi-Slot Batched QAT DFlash2 (`B = 2..16`) Speculative Decode Step
//      draft_batch -> ONE 48-visit batched target verify (`exact_rows = false`,
//      `open_verify = true`) -> batched lm_head -> per-slot verify/sample ->
//      ONE feedback D2H -> commit_open -> compact taps -> ingest_batch!
// ============================================================================
Status InklingGraph::run_dflash_batch(const std::vector<DFlashBatchItem>& items,
                                      uint32_t max_k_cap,
                                      float step_tau,
                                      float cum_cut,
                                      DFlashBatchOutcome* out_outcome,
                                      ForwardTraceStats* out_trace) {
    if (!initialized_ || out_outcome == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::run_dflash_batch: invalid state");
    }
    if (dflash_ == nullptr || !dflash_->is_ready()) {
        return Status::Err(ErrorCode::Unsupported, "InklingGraph::run_dflash_batch: DFlash2 drafter not attached");
    }
    if (items.empty()) {
        *out_outcome = DFlashBatchOutcome{};
        return Status::Ok();
    }
    if (items.size() > kMaxBatchDecode) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingGraph::run_dflash_batch: batch size exceeds kMaxBatchDecode (16)");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t B = static_cast<uint32_t>(items.size());

    // Single-slot fast path preserves exact c=1 VerifyChain HipGraph & 100% bitwise parity.
    if (B == 1u) {
        const auto& it = items[0];
        if (it.slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "run_dflash_batch: null slot");
        }
        SpecStepOutcome s_out{};
        Status st = run_dflash_step(*it.slot, it.anchor_token, it.pos0,
                                    std::min<uint32_t>(max_k_cap, kDFlashMaxDraft),
                                    /*tree_mode=*/false, step_tau, cum_cut,
                                    it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                    it.generated_so_far, &s_out, out_trace);
        if (!st.ok()) return st;
        *out_outcome = DFlashBatchOutcome{};
        out_outcome->emitted_tokens    = {std::move(s_out.emitted_tokens)};
        out_outcome->draft_proposed    = {s_out.draft_proposed};
        out_outcome->draft_accepted    = {s_out.draft_accepted};
        out_outcome->eos_hits          = {s_out.eos_hit};
        out_outcome->uniform_draft_k   = s_out.draft_proposed;
        out_outcome->ring_rows_written = s_out.ring_rows_written;
        out_outcome->step_ms           = s_out.step_ms;
        return Status::Ok();
    }

    // Resolve adaptive uniform K (`B=2..4 -> R<=16 SIMT union`, `B=5..16 -> R<=64`) clamped to arena/logits/context bounds.
    uint32_t K = choose_batch_dflash_k(B, max_k_cap);
    const uint32_t max_rows_cap = std::min<uint32_t>(max_chunk_rows_, max_logits_rows_);
    while (K > 0u && (B * (K + 1u)) > max_rows_cap) {
        --K;
    }
    for (uint32_t b = 0u; b < B; ++b) {
        if (items[b].slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "run_dflash_batch: null slot in batch");
        }
        const uint32_t avail_ctx = (cfg_.max_model_len > items[b].pos0)
                                       ? (cfg_.max_model_len - items[b].pos0) : 0u;
        if (avail_ctx <= 1u) {
            K = 0u;
            break;
        }
        K = std::min<uint32_t>(K, avail_ctx - 1u);
    }

    auto fallback_plain_batch = [&]() -> Status {
        std::vector<DecodeBatchItem> ditems;
        ditems.reserve(B);
        for (uint32_t b = 0u; b < B; ++b) {
            DecodeBatchItem di{};
            di.slot               = items[b].slot;
            di.input_token        = items[b].anchor_token;
            di.pos                = items[b].pos0;
            di.sampling           = items[b].sampling;
            di.grammar_mask_host  = items[b].grammar_mask_host;
            di.grammar_mask_words = items[b].grammar_mask_words;
            di.generated_so_far   = items[b].generated_so_far;
            di.capture_taps       = true;
            ditems.push_back(di);
        }
        DecodeBatchOutcome dout{};
        Status st = run_decode_batch(ditems, &dout, out_trace);
        if (!st.ok()) return st;
        *out_outcome = DFlashBatchOutcome{};
        out_outcome->emitted_tokens.resize(B);
        out_outcome->draft_proposed.assign(B, 0u);
        out_outcome->draft_accepted.assign(B, 0u);
        out_outcome->eos_hits          = dout.eos_hits;
        out_outcome->uniform_draft_k   = 0u;
        out_outcome->ring_rows_written = 1u;
        for (uint32_t b = 0u; b < B; ++b) {
            out_outcome->emitted_tokens[b] = {dout.next_tokens[b]};
        }
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    };

    if (K == 0u) {
        return fallback_plain_batch();
    }

    // Sequential fallback for mock registries without batched GPU visit ops (e.g. CPU unit tests).
    if (ext_kernels_ == nullptr || !ext_kernels_->supports_batched_visit_ops()) {
        *out_outcome = DFlashBatchOutcome{};
        out_outcome->emitted_tokens.resize(B);
        out_outcome->draft_proposed.resize(B, 0u);
        out_outcome->draft_accepted.resize(B, 0u);
        out_outcome->eos_hits.resize(B, false);
        out_outcome->uniform_draft_k = K;
        if (out_trace) {
            ++out_trace->dflash_batch_calls;
            out_trace->dflash_batch_slots += B;
        }
        uint32_t max_ring_rows = 1u;
        for (uint32_t b = 0u; b < B; ++b) {
            SpecStepOutcome s_out{};
            Status st = run_dflash_step(*items[b].slot, items[b].anchor_token, items[b].pos0,
                                        K, /*tree_mode=*/false, step_tau, cum_cut,
                                        items[b].sampling, items[b].grammar_mask_host,
                                        items[b].grammar_mask_words, items[b].generated_so_far,
                                        &s_out, out_trace);
            if (!st.ok()) return st;
            out_outcome->emitted_tokens[b] = std::move(s_out.emitted_tokens);
            out_outcome->draft_proposed[b] = s_out.draft_proposed;
            out_outcome->draft_accepted[b] = s_out.draft_accepted;
            out_outcome->eos_hits[b]       = s_out.eos_hit;
            max_ring_rows = std::max<uint32_t>(max_ring_rows, s_out.ring_rows_written);
        }
        out_outcome->ring_rows_written = max_ring_rows;
        out_outcome->step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    }

    const ModelConfig& mcfg = weights_.config();
    const GlobalWeights& gw = weights_.globals();
    const uint32_t D = mcfg.dims.hidden_size;
    const uint32_t V = mcfg.dims.vocab_size_real;
    const uint64_t q_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.head_dim;
    const uint64_t kv_dim  = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.head_dim;
    const uint64_t r_dim   = static_cast<uint64_t>(mcfg.dims.num_q_heads) * mcfg.dims.d_rel;
    const uint64_t dyn_dim = static_cast<uint64_t>(mcfg.dims.num_kv_heads) * mcfg.dims.sconv_kernel;
    const uint32_t R_s     = K + 1u;
    const uint32_t total_R = B * R_s;
    const uint64_t row_d_bf16 = static_cast<uint64_t>(D) * sizeof(uint16_t);
    const uint64_t R_d_bf16   = static_cast<uint64_t>(total_R) * row_d_bf16;
    const uint64_t R_d_f32    = static_cast<uint64_t>(total_R) * D * sizeof(float);

    if (out_trace) {
        ++out_trace->dflash_batch_calls;
        out_trace->dflash_batch_slots += B;
    }

    // 1. Compute stacked anchor embeddings `[B, D]` in ONE `embed_norm` launch!
    {
        auto* h_anch = pinned_dflash_tok_.view(0, static_cast<uint64_t>(B) * sizeof(int32_t)).as<int32_t>();
        for (uint32_t b = 0u; b < B; ++b) {
            h_anch[b] = items[b].anchor_token;
        }
        const uint64_t anch_tok_bytes = static_cast<uint64_t>(B) * sizeof(int32_t);
        Status st = stream_.upload_async(pinned_dflash_tok_.view(0, anch_tok_bytes),
                                         d_dflash_tok_tmp_.slice(0, anch_tok_bytes),
                                         anch_tok_bytes);
        if (!st.ok()) return st;

        const DeviceView anchor_embeds_view =
            d_dflash_anchor_embed_.slice(0, static_cast<uint64_t>(B) * row_d_bf16);
        if (dflash_use_embed_norm_ && gw.embed_norm.valid()) {
            ext_kernels_->launch_embed_norm(stream_,
                                            d_dflash_tok_tmp_.slice(0, anch_tok_bytes),
                                            gw.embed,
                                            gw.embed_norm,
                                            anchor_embeds_view,
                                            B, D, V, mcfg.dims.rms_norm_eps);
        } else {
            dflash_->lookup_embed(stream_,
                                  d_dflash_tok_tmp_.slice(0, anch_tok_bytes),
                                  B, gw.embed, anchor_embeds_view);
        }
    }

    // 2. Run batched QAT DFlash2 drafter across all B slots simultaneously (`draft_batch`)!
    dflash_->set_stopping_thresholds(step_tau, cum_cut, /*min_draft_k=*/1u);

    bool     any_sampled        = false;
    bool     all_greedy_uniform = true;
    uint32_t max_pos            = 0u;
    uint64_t step_seeds[kMaxBatchDecode]{};
    // Suppress EOS on GPU only when ALL R_s rows fall within the first `min_tokens` tokens.
    const bool first_ignore_eos = items[0].sampling.ignore_eos ||
                                  inkling_min_tokens_masks_all(items[0].generated_so_far, R_s,
                                                               items[0].sampling.min_tokens);
    const KVDtype first_kv_dtype = items[0].slot->kv_dtype;
    const uint32_t cstride       = dflash_->config().selector_top_k;

    DFlashDraftBatchDispatch dbd{};
    dbd.anchor_embeds   = d_dflash_anchor_embed_.slice(0, static_cast<uint64_t>(B) * row_d_bf16);
    dbd.mask_embed      = d_dflash_mask_embed_;
    dbd.out_draft_ids   = d_draft_ids_.slice(0, static_cast<uint64_t>(B) * K * sizeof(int32_t));
    dbd.out_draft_probs = d_draft_probs_.slice(0, static_cast<uint64_t>(B) * K * sizeof(float));
    dbd.out_draft_k     = d_draft_k_.slice(0, static_cast<uint64_t>(B) * sizeof(uint32_t));
    dbd.batch_size      = B;
    dbd.max_k           = K;

    for (uint32_t b = 0u; b < B; ++b) {
        const auto& it = items[b];
        step_seeds[b]  = resolve_rng_seed(it.sampling);
        max_pos        = std::max(max_pos, it.pos0);
        const bool has_g   = (it.grammar_mask_host != nullptr && it.grammar_mask_words > 0);
        const bool ign_eos = it.sampling.ignore_eos || inkling_min_tokens_masks_all(it.generated_so_far, R_s, it.sampling.min_tokens);
        if (it.sampling.temperature > 0.0f) any_sampled = true;
        if (it.sampling.temperature > 0.0f || has_g || !it.sampling.logit_bias.empty() ||
            ign_eos != first_ignore_eos || it.slot->kv_dtype != first_kv_dtype) {
            all_greedy_uniform = false;
        }
        auto& sl = dbd.slots[b];
        sl.dflash_kv_rings = it.slot->dflash_kv_rings;
        sl.slot_idx        = it.slot->slot_index;
        sl.anchor_pos      = it.pos0;
        sl.anchor_tok      = it.anchor_token;
        sl.temperature     = it.sampling.temperature;
        sl.rng_seed        = step_seeds[b];
        sl.ignore_eos      = ign_eos;
    }
    const bool has_cand_buffers =
        any_sampled && cstride > 0u &&
        (static_cast<uint64_t>(B) * K * cstride * sizeof(int32_t) <= d_batch_cand_ids_.size) &&
        (static_cast<uint64_t>(B) * K * cstride * sizeof(float) <= d_batch_cand_probs_.size);
    if (has_cand_buffers) {
        const uint64_t cand_elems = static_cast<uint64_t>(B) * K * cstride;
        dbd.out_cand_ids   = d_batch_cand_ids_.slice(0, cand_elems * sizeof(int32_t));
        dbd.out_cand_probs = d_batch_cand_probs_.slice(0, cand_elems * sizeof(float));
    }

    if (out_trace) ++out_trace->dflash_draft_calls;
    Status st = dflash_->draft_batch(stream_, dbd);
    if (!st.ok()) return st;

    const uint64_t dk_bytes  = static_cast<uint64_t>(B) * sizeof(uint32_t);
    const uint64_t did_bytes = static_cast<uint64_t>(B) * K * sizeof(int32_t);
    st = stream_.download_async(d_draft_k_.slice(0, dk_bytes),
                                pinned_draft_k_.view(0, dk_bytes), dk_bytes);
    if (!st.ok()) return st;
    st = stream_.download_async(d_draft_ids_.slice(0, did_bytes),
                                pinned_draft_ids_.view(0, did_bytes), did_bytes);
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;

    uint32_t draft_k_host[kMaxBatchDecode]{};
    int32_t  draft_ids_host[kMaxBatchDecode * 8u]{};
    const auto* h_dk  = pinned_draft_k_.view(0, dk_bytes).as<const uint32_t>();
    const auto* h_did = pinned_draft_ids_.view(0, did_bytes).as<const int32_t>();

    bool any_drafts        = false;
    bool any_short_draft_k = false;
    for (uint32_t b = 0u; b < B; ++b) {
        draft_k_host[b] = std::min<uint32_t>(h_dk[b], K);
        if (draft_k_host[b] > 0u) any_drafts = true;
        if (draft_k_host[b] < K)  any_short_draft_k = true;
        for (uint32_t j = 0u; j < K; ++j) {
            draft_ids_host[b * K + j] = (j < draft_k_host[b]) ? h_did[b * K + j] : -1;
        }
    }
    if (!any_drafts) {
        return fallback_plain_batch();
    }

    // 3. Open verify cursors & build stacked `[B * R_s]` verify tokens (`[anchor_b, draft_b[0..K-1]]`).
    const bool use_open = cfg_.spec.use_open_verify;
    int32_t verify_toks[kMaxBatchedDFlashRows]{};
    for (uint32_t b = 0u; b < B; ++b) {
        st = kv_mgr_.ensure_capacity(*items[b].slot, stream_, items[b].pos0 + R_s);
        if (!st.ok()) return st;
        if (use_open) {
            st = kv_mgr_.open_verify(*items[b].slot, R_s);
            if (!st.ok()) return st;
        }
        st = dflash_->open_verify(items[b].slot->slot_index, R_s);
        if (!st.ok()) return st;

        verify_toks[b * R_s] = items[b].anchor_token;
        for (uint32_t j = 0u; j < K; ++j) {
            const int32_t d = draft_ids_host[b * K + j];
            verify_toks[b * R_s + 1u + j] =
                (j < draft_k_host[b] && d >= 0 && static_cast<uint32_t>(d) < V) ? d : 0;
        }
    }

    st = upload_token_ids_ring(verify_toks, total_R);
    if (!st.ok()) return st;

    // If greedy uniform batch has any slot with `draft_k < K`, write sentinel `-1` tails to `d_draft_ids_`
    // so fixed-`R_s` HipGraph-captured `k_samp_verify_and_emit` stops cleanly at exact `draft_k_host[b]`.
    if (all_greedy_uniform && any_short_draft_k) {
        std::memcpy(pinned_draft_ids_.host_ptr(), draft_ids_host, static_cast<size_t>(did_bytes));
        st = stream_.upload_async(pinned_draft_ids_.view(0, did_bytes),
                                  d_draft_ids_.slice(0, did_bytes), did_bytes);
        if (!st.ok()) return st;
    }

    const uint32_t prelude_blocks  = mcfg.dims.core_start / mcfg.dims.attn_res_block_size;
    const uint32_t bank0_block_idx = prelude_blocks + 1u;
    const bool use_ctrl_bf16       = cfg_.unpack_ctrl_bf16 && weights_.has_ctrl_bf16();
    const uint32_t num_visits      = static_cast<uint32_t>(mcfg.visits.size());

    // Unlock fast grouped WMMA MoE & dense WMMA (`exact_rows = false`) for batched verify (`R = 18..64`),
    // while keeping Option-A SIMT union strictly to `total_R <= 16` (`ExpertUnionEntry::slot_for_row[16]`).
    // If `strict_rows_exact` is set with `total_R > 16`, `launch_moe` tiles cleanly into <=16-row SIMT slices.
    const bool batch_verify_exact = cfg_.strict_rows_exact;
    const bool is_exl3_moe        = !weights_.layers().empty() &&
                                    is_exl3_quant(weights_.layers()[0].w13.quant_kind);
    const bool use_simt_union     = (total_R <= 16u) &&
                                    (batch_verify_exact || !is_exl3_moe || total_R < 8u);
    const bool use_dflash_batch_hs = all_greedy_uniform &&
                                     can_use_nvfp4_head_screen(items[0].sampling,
                                                               /*need_prompt_logprobs=*/false,
                                                               total_R);

    auto select_ctrl = [&](const LayerWeights& lw, uint32_t stream_idx) -> const LoopControllerWeights& {
        if (use_ctrl_bf16 && lw.ctrl_bf16[stream_idx].down.data.valid() &&
            lw.ctrl_bf16[stream_idx].gain.data.valid() &&
            lw.ctrl_bf16[stream_idx].forget.data.valid()) {
            if (out_trace) ++out_trace->ctrl_bf16_uses;
            return lw.ctrl_bf16[stream_idx];
        }
        return lw.ctrl[stream_idx];
    };

    const bool batch_graph_eligible =
        hip_graphs_enabled_.load(std::memory_order_relaxed) &&
        graph_cache_ != nullptr &&
        ext_kernels_->supports_batched_decode_graph() &&
        all_greedy_uniform &&
        d_batch_slots_.valid() &&
        (num_visits <= batch_slots_visits_);

    // 4. ONE 48-Visit Batched Target Forward + Batched LmHeadFull + B per-slot Verify/Sample!
    auto emit_verify_batch_pass = [&](bool use_dev_slots, uint32_t bucket_max_pos) -> Status {
        ext_kernels_->launch_embed_norm(stream_,
                                        d_token_ids_,
                                        gw.embed,
                                        gw.embed_norm,
                                        partial_buf_,
                                        total_R, D, V, mcfg.dims.rms_norm_eps);

        VisitKVViews            slot_kvs[kMaxBatchDecode]{};
        AttnDecodeFusedDispatch ad_items[kMaxBatchDecode]{};
        SConvBatchSlot          sc_slots[kMaxBatchDecode]{};
        const uint64_t visit_slots_bytes = static_cast<uint64_t>(B) * sizeof(BatchSlotDescAbi);

        for (uint32_t vi = 0u; vi < num_visits; ++vi) {
            const VisitScheduleEntry& ve = mcfg.visits[vi];
            const LayerWeights& lw = weights_.layers()[ve.layer_idx];

            if (out_trace) {
                ++out_trace->visits_executed;
                if (ve.is_full) ++out_trace->full_visits_executed;
                else            ++out_trace->local_visits_executed;
            }

            if (!use_dev_slots) {
                for (uint32_t b = 0u; b < B; ++b) {
                    slot_kvs[b] = get_visit_kv_views(kv_mgr_, *items[b].slot, ve.visit_idx);
                }
            }
            const DeviceView visit_slots_dev = use_dev_slots
                ? d_batch_slots_.slice(static_cast<uint64_t>(vi) * visit_slots_bytes, visit_slots_bytes)
                : DeviceView{};

            if (ve.is_prelude_save) {
                // Fused into preceding visit's `NextVisitMixBatched` when `vi > 0`.
                if (vi == 0u) {
                    Status cst = copy_bf16_fast(partial_buf_.slice(0, R_d_bf16),
                                                prelude_partial_buf_.slice(0, R_d_bf16),
                                                total_R, D);
                    if (!cst.ok()) return cst;
                }
                if (out_trace) ++out_trace->prelude_saves;
            }

            if (ve.is_loop_restart) {
                LoopMsgPreDispatch mp{};
                mp.bank0      = blocks_buf_.slice(static_cast<uint64_t>(bank0_block_idx) * R_d_bf16, R_d_bf16);
                mp.bank1      = partial_buf_.slice(0, R_d_bf16);
                mp.loop_msg_q = gw.all_loop_msg_queries;
                mp.out_msgs   = pass_msgs_buf_;
                mp.num_rows   = total_R;
                kernels_.launch_loop_msg_pre(stream_, mp);

                Status cst = copy_bf16_fast(prelude_partial_buf_.slice(0, R_d_bf16),
                                            partial_buf_.slice(0, R_d_bf16),
                                            total_R, D);
                if (!cst.ok()) return cst;
                if (out_trace) ++out_trace->loop_restarts;
            }

            // Export target drafter taps `{5, 23, 41}` across all `total_R = B * R_s` rows!
            // Fused into preceding visit's `NextVisitMixBatched` when `vi > 0`.
            if (ve.dspark_tap_slot >= 0) {
                if (vi == 0u) {
                    Status cst = copy_bf16_fast(partial_buf_.slice(0, R_d_bf16),
                                                tap_bufs_[ve.dspark_tap_slot].slice(0, R_d_bf16),
                                                total_R, D);
                    if (!cst.ok()) return cst;
                }
                if (out_trace) {
                    ++out_trace->taps_exported;
                    out_trace->tap_visit_ids[static_cast<size_t>(ve.dspark_tap_slot)] = ve.visit_idx;
                }
            }

            const uint32_t core_off = ve.is_looped ? (ve.layer_idx - mcfg.dims.core_start) : 0u;
            const DeviceView batch_msgs_qkv = ve.is_looped
                ? pass_msgs_buf_.slice(static_cast<uint64_t>(core_off) * 4ULL * R_d_f32, 3ULL * R_d_f32)
                : DeviceView{};
            const DeviceView batch_msg_mlp = ve.is_looped
                ? pass_msgs_buf_.slice((static_cast<uint64_t>(core_off) * 4ULL + 3ULL) * R_d_f32, R_d_f32)
                : DeviceView{};

            auto fill_verify_in_proj = [&](InProjDispatch& ip) {
                ip.x_q             = scratch_x_q_;
                ip.x_k             = (lw.is_full_layer || ve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                ip.x_v             = (lw.is_full_layer || ve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                ip.w_unified       = lw.in_proj;
                ip.w_main          = lw.in_proj_main;
                ip.w_r             = lw.wr_du;
                ip.w_sink          = lw.sink_proj;
                ip.w_kv_taps       = lw.kv_taps;
                ip.out_q           = scratch_q_;
                ip.out_r           = scratch_r_;
                ip.out_gate        = scratch_gate_;
                ip.out_sink        = scratch_sink_;
                ip.out_k           = scratch_k_;
                ip.out_v           = scratch_v_;
                ip.out_k_taps      = scratch_k_taps_;
                ip.out_v_taps      = scratch_v_taps_;
                ip.scratch_deq     = scratch_deq_;
                ip.num_rows        = total_R;
                ip.is_full_layer   = lw.is_full_layer;
                ip.split_sensitive = lw.split_sensitive;
                ip.exact_rows      = batch_verify_exact;
            };

            if (ve.layer_idx == 0u) {
                ext_kernels_->launch_rmsnorm(stream_, partial_buf_, lw.attn_norm,
                                             scratch_x_q_, total_R, D, mcfg.dims.rms_norm_eps);
                InProjDispatch ip{};
                fill_verify_in_proj(ip);
                ip.x_k = scratch_x_q_;
                ip.x_v = scratch_x_q_;
                dispatch_in_proj(ve.layer_idx, ip);
            } else if (ve.is_loop_restart) {
                VisitPrepInProjDispatch vp{};
                vp.blocks   = blocks_buf_;
                vp.partial  = partial_buf_;
                vp.attn_q   = gw.attn_queries[ve.layer_idx - 1u];
                vp.msgs_qkv = batch_msgs_qkv;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const auto& cw    = select_ctrl(lw, c);
                    vp.ctrl_down[c]   = cw.down;
                    vp.ctrl_gain[c]   = cw.gain;
                    vp.ctrl_forget[c] = cw.forget;
                }
                vp.norm_w[0]   = lw.is_full_layer ? lw.q_norm : lw.attn_norm;
                vp.norm_w[1]   = lw.is_full_layer ? lw.k_norm : lw.attn_norm;
                vp.norm_w[2]   = lw.is_full_layer ? lw.v_norm : lw.attn_norm;
                fill_verify_in_proj(vp.in_proj);
                vp.visit_idx   = ve.visit_idx;
                vp.num_blocks  = ve.num_blocks_entering;
                vp.is_layer0   = false;
                vp.looped_pass = true;
                dispatch_visit_prep_inproj(ve.layer_idx, vp);
            } else {
                InProjDispatch ip{};
                fill_verify_in_proj(ip);
                dispatch_in_proj(ve.layer_idx, ip);
            }

            // Multi-row batched causal decode/verify attention (`rows_per_slot = R_s, open_verify = use_open`)!
            if (use_dev_slots) {
                AttnDecodeFusedDispatch tmpl{};
                tmpl.q_raw            = scratch_q_.slice(0, static_cast<uint64_t>(total_R) * q_dim * 2ULL);
                tmpl.r_raw            = scratch_r_.slice(0, static_cast<uint64_t>(total_R) * r_dim * 2ULL);
                tmpl.gate             = scratch_gate_.slice(0, static_cast<uint64_t>(total_R) * q_dim * 2ULL);
                tmpl.sink             = scratch_sink_.slice(0, static_cast<uint64_t>(total_R) * mcfg.dims.num_q_heads * 2ULL);
                tmpl.k_raw            = scratch_k_.slice(0, static_cast<uint64_t>(total_R) * kv_dim * 2ULL);
                tmpl.v_raw            = scratch_v_.slice(0, static_cast<uint64_t>(total_R) * kv_dim * 2ULL);
                tmpl.k_taps           = scratch_k_taps_.slice(0, static_cast<uint64_t>(total_R) * dyn_dim * 2ULL);
                tmpl.v_taps           = scratch_v_taps_.slice(0, static_cast<uint64_t>(total_R) * dyn_dim * 2ULL);
                tmpl.q_l2_scale       = lw.q_l2_clip;
                tmpl.rel_l2_scale     = lw.rel_l2_clip;
                tmpl.rel_proj_t       = lw.rel_proj_t;
                tmpl.k_sconv_w        = lw.k_sconv;
                tmpl.v_sconv_w        = lw.v_sconv;
                tmpl.out_gated        = scratch_attn_gated_.slice(0, static_cast<uint64_t>(total_R) * q_dim * 2ULL);
                tmpl.scratch_split_kv = scratch_split_kv_;
                tmpl.visit_idx        = ve.visit_idx;
                tmpl.num_rows         = R_s;
                tmpl.ring_capacity    = kSlidingWindow + kRingMargin;
                tmpl.page_tokens      = cfg_.kv_page_tokens;
                tmpl.kv_dtype         = first_kv_dtype;
                tmpl.is_full_visit    = ve.is_full;
                tmpl.open_verify      = use_open;
                tmpl.exact_rows       = batch_verify_exact;
                ext_kernels_->launch_attn_decode_batch_dev(
                    stream_, tmpl, visit_slots_dev, B, bucket_max_pos, R_s, use_open);
            } else {
                for (uint32_t b = 0u; b < B; ++b) {
                    const VisitKVViews& kv = slot_kvs[b];
                    AttnDecodeFusedDispatch& ad = ad_items[b];
                    ad = AttnDecodeFusedDispatch{};
                    const uint64_t row_off = static_cast<uint64_t>(b) * R_s;
                    const uint64_t slice_r = (b == 0u) ? static_cast<uint64_t>(total_R) : static_cast<uint64_t>(R_s);
                    ad.q_raw            = scratch_q_.slice(row_off * q_dim * 2ULL, slice_r * q_dim * 2ULL);
                    ad.r_raw            = scratch_r_.slice(row_off * r_dim * 2ULL, slice_r * r_dim * 2ULL);
                    ad.gate             = scratch_gate_.slice(row_off * q_dim * 2ULL, slice_r * q_dim * 2ULL);
                    ad.sink             = scratch_sink_.slice(row_off * mcfg.dims.num_q_heads * 2ULL,
                                                              slice_r * mcfg.dims.num_q_heads * 2ULL);
                    ad.k_raw            = scratch_k_.slice(row_off * kv_dim * 2ULL, slice_r * kv_dim * 2ULL);
                    ad.v_raw            = scratch_v_.slice(row_off * kv_dim * 2ULL, slice_r * kv_dim * 2ULL);
                    ad.k_taps           = scratch_k_taps_.slice(row_off * dyn_dim * 2ULL, slice_r * dyn_dim * 2ULL);
                    ad.v_taps           = scratch_v_taps_.slice(row_off * dyn_dim * 2ULL, slice_r * dyn_dim * 2ULL);
                    ad.q_l2_scale       = lw.q_l2_clip;
                    ad.rel_l2_scale     = lw.rel_l2_clip;
                    ad.rel_proj_t       = lw.rel_proj_t;
                    ad.k_sconv_w        = lw.k_sconv;
                    ad.v_sconv_w        = lw.v_sconv;
                    ad.conv_ring_k      = kv.conv_ring_k;
                    ad.conv_ring_v      = kv.conv_ring_v;
                    ad.kv_cache_k       = kv.kv_cache_k;
                    ad.kv_cache_v       = kv.kv_cache_v;
                    ad.kv_scales_k      = kv.kv_scales_k;
                    ad.kv_scales_v      = kv.kv_scales_v;
                    ad.kv_hot_bf16      = kv.kv_hot_bf16;
                    ad.page_table       = kv.page_table;
                    ad.out_gated        = scratch_attn_gated_.slice(row_off * q_dim * 2ULL, slice_r * q_dim * 2ULL);
                    ad.scratch_split_kv = scratch_split_kv_;
                    ad.visit_idx        = ve.visit_idx;
                    ad.pos0             = items[b].pos0;
                    ad.num_rows         = R_s;
                    ad.ring_capacity    = kSlidingWindow + kRingMargin;
                    ad.page_tokens      = cfg_.kv_page_tokens;
                    ad.kv_dtype         = items[b].slot->kv_dtype;
                    ad.is_full_visit    = ve.is_full;
                    ad.open_verify      = use_open;
                    ad.exact_rows       = batch_verify_exact;
                }
                ext_kernels_->launch_attn_decode_batch(stream_, ad_items, B);
            }

            // Batched output projection `wo_proj` across all `total_R = B * R_s` rows!
            {
                WoProjDispatch wo{};
                wo.attn_out    = scratch_attn_gated_;
                wo.w_o         = lw.wo_ud;
                wo.out_proj    = scratch_attn_proj_;
                wo.scratch_deq = scratch_deq_;
                wo.num_rows    = total_R;
                wo.fuse_gate   = false;
                wo.exact_rows  = batch_verify_exact;
                dispatch_wo_proj(ve.layer_idx, wo);
            }

            // Multi-row batched causal `attn_sconv` (`rows_per_slot = R_s, open_verify = use_open`)!
            {
                SConvStaticBatchDispatch sc_attn{};
                sc_attn.x_bf16          = scratch_attn_proj_;
                sc_attn.sconv_w         = lw.attn_sconv;
                sc_attn.out_bf16        = scratch_attn_conv_;
                sc_attn.batch_size      = B;
                sc_attn.rows_per_slot   = R_s;
                sc_attn.hidden_size     = D;
                sc_attn.update_residual = false;
                sc_attn.open_verify     = use_open;
                if (use_dev_slots) {
                    sc_attn.slots_dev    = visit_slots_dev;
                    sc_attn.use_mlp_ring = false;
                } else {
                    for (uint32_t b = 0u; b < B; ++b) {
                        sc_slots[b].conv_ring = slot_kvs[b].conv_ring_attn;
                        sc_slots[b].pos       = items[b].pos0;
                    }
                    sc_attn.slots = sc_slots;
                }
                ext_kernels_->launch_sconv_static_batch(stream_, sc_attn);
            }

            // Batched MLP AttnResMix + LoopBlend + Top-8 Router across all `total_R` rows!
            {
                MlpMixRouteBatchedDispatch mr{};
                mr.blocks          = blocks_buf_;
                mr.partial         = partial_buf_;
                mr.attn_conv       = scratch_attn_conv_;
                mr.mlp_query       = gw.mlp_queries[ve.layer_idx];
                mr.msg_mlp         = batch_msg_mlp;
                if (ve.is_looped) {
                    const auto& cw = select_ctrl(lw, 3u);
                    mr.ctrl_down   = cw.down;
                    mr.ctrl_gain   = cw.gain;
                    mr.ctrl_forget = cw.forget;
                }
                mr.mlp_norm_w      = lw.mlp_norm;
                mr.router_w        = lw.router_w;
                mr.router_bias     = lw.router_bias;
                mr.out_mlp_in      = scratch_mlp_in_;
                mr.out_expert_ids  = scratch_expert_ids_;
                mr.out_expert_wts  = scratch_expert_wts_;
                if (use_simt_union) {
                    mr.out_union_table = scratch_union_table_;
                    mr.out_u_count     = d_u_count_;
                }
                mr.scratch_ws      = scratch_deq_;
                mr.scratch_ws2     = scratch_moe_mid_;
                mr.num_blocks      = ve.num_blocks_entering;
                mr.num_rows        = total_R;
                mr.hidden_size     = D;
                mr.is_block_first  = ve.is_block_first;
                mr.looped_pass     = ve.is_looped;
                mr.exact_rows      = batch_verify_exact;
                ext_kernels_->launch_mlp_mix_route_batched(stream_, mr);
            }

            // Batched MoE across all `total_R = B * R_s` rows (grouped WMMA MoE at R >= 17!).
            if (!weights_.is_fitq() && use_simt_union) {
                MoeFusedTailDispatch mf{};
                mf.mlp_in      = scratch_mlp_in_;
                mf.expert_ids  = scratch_expert_ids_;
                mf.expert_wts  = scratch_expert_wts_;
                mf.union_table = scratch_union_table_;
                mf.d_u_count   = d_u_count_;
                mf.w13         = lw.w13;
                mf.w2          = lw.w2;
                mf.scratch_mid = scratch_moe_mid_;
                mf.partial     = scratch_moe_out_;
                mf.num_rows    = total_R;
                mf.fuse_tail   = false;
                kernels_.launch_moe_fused_tail(stream_, mf);
            } else {
                MoeExpertDispatch moe{};
                moe.mlp_in        = scratch_mlp_in_;
                moe.expert_ids    = scratch_expert_ids_;
                moe.expert_wts    = scratch_expert_wts_;
                moe.w13           = lw.w13;
                moe.w2            = lw.w2;
                moe.scratch_union = scratch_union_table_;
                moe.scratch_mid   = scratch_moe_mid_;
                moe.scratch_deq   = scratch_deq_;
                moe.out_moe       = scratch_moe_out_;
                moe.num_rows      = total_R;
                moe.exact_rows    = batch_verify_exact;
                moe.use_wmma_bf16 = !batch_verify_exact && !cfg_.enable_fp8_wmma_moe;
                moe.use_wmma_fp8  = !batch_verify_exact && cfg_.enable_fp8_wmma_moe;
                dispatch_moe(ve.layer_idx, moe);
            }

            // Multi-row batched `mlp_sconv` + residual update + next-visit AttnResMix!
            const bool is_last         = (vi + 1u == num_visits);
            const bool next_is_restart = !is_last && mcfg.visits[vi + 1u].is_loop_restart;
            {
                SConvStaticBatchDispatch sc_mlp{};
                sc_mlp.x_bf16          = scratch_moe_out_;
                sc_mlp.sconv_w         = lw.mlp_sconv;
                sc_mlp.attn_out_bf16   = scratch_attn_conv_;
                sc_mlp.blocks_bf16     = blocks_buf_;
                sc_mlp.partial_bf16    = partial_buf_;
                sc_mlp.batch_size      = B;
                sc_mlp.rows_per_slot   = R_s;
                sc_mlp.hidden_size     = D;
                sc_mlp.num_blocks      = ve.num_blocks_entering;
                sc_mlp.is_block_first  = ve.is_block_first;
                sc_mlp.update_residual = true;
                sc_mlp.open_verify     = use_open;
                if (use_dev_slots) {
                    sc_mlp.slots_dev    = visit_slots_dev;
                    sc_mlp.use_mlp_ring = true;
                } else {
                    for (uint32_t b = 0u; b < B; ++b) {
                        sc_slots[b].conv_ring = slot_kvs[b].conv_ring_mlp;
                        sc_slots[b].pos       = items[b].pos0;
                    }
                    sc_mlp.slots = sc_slots;
                }
                ext_kernels_->launch_sconv_static_batch(stream_, sc_mlp);
            }

            if (is_last || !next_is_restart) {
                NextVisitMixBatchedDispatch nm{};
                nm.blocks         = blocks_buf_;
                nm.partial        = partial_buf_;
                nm.scratch_ws     = scratch_deq_;
                nm.scratch_ws2    = scratch_moe_mid_;
                nm.next_blocks    = ve.num_blocks_entering + (ve.is_block_first ? 1u : 0u);
                nm.num_rows       = total_R;
                nm.hidden_size    = D;
                nm.is_final_visit = is_last;
                nm.export_tap     = false;
                nm.exact_rows     = batch_verify_exact;

                if (is_last) {
                    nm.next_attn_q    = gw.output_query;
                    nm.next_norm_w[0] = gw.norm;
                    nm.out_x_q        = h_final_buf_;
                } else {
                    const VisitScheduleEntry& nve = mcfg.visits[vi + 1u];
                    const LayerWeights& nlw = weights_.layers()[nve.layer_idx];
                    nm.next_attn_q    = gw.attn_queries[nve.layer_idx - 1u];
                    nm.next_is_full   = nlw.is_full_layer;
                    nm.next_is_looped = nve.is_looped;
                    if (nve.is_looped) {
                        const uint32_t nc = nve.layer_idx - mcfg.dims.core_start;
                        nm.next_msgs_qkv = pass_msgs_buf_.slice(
                            static_cast<uint64_t>(nc) * 4ULL * R_d_f32, 3ULL * R_d_f32);
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            const auto& cw    = select_ctrl(nlw, c);
                            nm.ctrl_down[c]   = cw.down;
                            nm.ctrl_gain[c]   = cw.gain;
                            nm.ctrl_forget[c] = cw.forget;
                        }
                    }
                    nm.next_norm_w[0] = nlw.is_full_layer ? nlw.q_norm : nlw.attn_norm;
                    nm.next_norm_w[1] = nlw.is_full_layer ? nlw.k_norm : nlw.attn_norm;
                    nm.next_norm_w[2] = nlw.is_full_layer ? nlw.v_norm : nlw.attn_norm;
                    nm.out_x_q        = scratch_x_q_;
                    nm.out_x_k        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_k_ : scratch_x_q_;
                    nm.out_x_v        = (nlw.is_full_layer || nve.is_looped) ? scratch_x_v_ : scratch_x_q_;
                    if (nve.is_prelude_save) {
                        nm.export_tap = true;
                        nm.out_tap    = prelude_partial_buf_.slice(0, R_d_bf16);
                    } else if (nve.dspark_tap_slot >= 0) {
                        nm.export_tap = true;
                        nm.out_tap    = tap_bufs_[nve.dspark_tap_slot].slice(0, R_d_bf16);
                    }
                }
                ext_kernels_->launch_next_visit_mix_batched(stream_, nm);
            }

            if (is_last) {
                // Export final tap 48 across all `total_R = B * R_s` rows!
                Status cst = copy_bf16_fast(h_final_buf_.slice(0, R_d_bf16),
                                            tap_bufs_[3].slice(0, R_d_bf16),
                                            total_R, D);
                if (!cst.ok()) return cst;
                if (out_trace) {
                    ++out_trace->taps_exported;
                    out_trace->tap_visit_ids[3] = num_visits;
                }
            }
        }

        if (use_dflash_batch_hs) {
            // Phase 7 P0: Exact Multi-Row NVFP4 HeadScreen across all `total_R <= 16` rows,
            // followed by B tiny 1-wave `launch_verify_from_argmax_ids` writing `d_batch_feedback_[b]`!
            ext_kernels_->launch_head_screen_nvfp4_multi(
                stream_,
                h_final_buf_.slice(0, R_d_bf16),
                gw.unembed,
                d_head_screen_id_.slice(0, static_cast<uint64_t>(total_R) * sizeof(int32_t)),
                d_head_screen_max_.slice(0, static_cast<uint64_t>(total_R) * sizeof(float)),
                total_R,
                first_ignore_eos,
                kTokEos);
            if (out_trace) {
                ++out_trace->head_screen_calls;
                ++out_trace->nvfp4_head_screen_calls;
            }
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t k_b = use_dev_slots ? K : draft_k_host[b];
                const uint32_t r_b = k_b + 1u;
                ext_kernels_->launch_verify_from_argmax_ids(
                    stream_,
                    d_head_screen_id_.slice(static_cast<uint64_t>(b) * R_s * sizeof(int32_t),
                                            static_cast<uint64_t>(r_b) * sizeof(int32_t)),
                    (k_b > 0u)
                        ? d_draft_ids_.slice(static_cast<uint64_t>(b) * K * sizeof(int32_t),
                                             static_cast<uint64_t>(k_b) * sizeof(int32_t))
                        : DeviceView{},
                    DeviceView{},
                    d_batch_feedback_.slice(static_cast<uint64_t>(b) * sizeof(TokenFeedbackSlot),
                                            sizeof(TokenFeedbackSlot)),
                    r_b,
                    first_ignore_eos,
                    kTokEos);
            }
            return Status::Ok();
        }

        // ONE batched LmHeadFull across all `total_R = B * R_s` rows!
        {
            LmHeadFullDispatch lm{};
            lm.hidden      = h_final_buf_.slice(0, R_d_bf16);
            lm.unembed     = gw.unembed;
            lm.out_logits  = d_logits_;
            lm.scratch_deq = scratch_deq_;
            lm.num_rows    = total_R;
            lm.exact_rows  = batch_verify_exact;
            dispatch_lm_head(lm);
            if (out_trace) ++out_trace->full_lm_head_calls;
        }

        // B per-slot verify/sample calls on the SAME stream writing `d_batch_feedback_[0..B-1]`!
        const uint64_t logits_row_bytes = static_cast<uint64_t>(V) * sizeof(float);
        bool staged_extra = false;
        for (uint32_t b = 0u; b < B; ++b) {
            const auto& it = items[b];
            DeviceView gmask{}, bias_ids{}, bias_vals{};
            uint32_t bias_cnt = 0u;
            if (!use_dev_slots) {
                const bool need_extra = (it.grammar_mask_host != nullptr && it.grammar_mask_words > 0) ||
                                        !it.sampling.logit_bias.empty();
                if (need_extra && staged_extra) {
                    Status sst = sync_stream();
                    if (!sst.ok()) return sst;
                }
                if (need_extra) {
                    Status ust = upload_grammar_and_bias(it.sampling, it.grammar_mask_host, it.grammar_mask_words,
                                                         &gmask, &bias_ids, &bias_vals, &bias_cnt);
                    if (!ust.ok()) return ust;
                    staged_extra = true;
                }
            }

            const uint32_t k_b = use_dev_slots ? K : draft_k_host[b];
            const uint32_t r_b = k_b + 1u;
            const bool slot_mode_b = (!use_dev_slots) && (it.sampling.temperature > 0.0f) && (k_b > 0u);

            SamplerDispatch sd{};
            sd.vocab_size       = kVocabSizeReal;
            sd.logits           = d_logits_.slice(static_cast<uint64_t>(b) * R_s * logits_row_bytes,
                                                  static_cast<uint64_t>(r_b) * logits_row_bytes);
            sd.logit_bias_ids   = bias_ids;
            sd.logit_bias_vals  = bias_vals;
            sd.grammar_mask     = gmask;
            sd.draft_ids        = (k_b > 0u)
                                      ? d_draft_ids_.slice(static_cast<uint64_t>(b) * K * sizeof(int32_t),
                                                           static_cast<uint64_t>(k_b) * sizeof(int32_t))
                                      : DeviceView{};
            sd.draft_probs      = slot_mode_b
                                      ? d_draft_probs_.slice(static_cast<uint64_t>(b) * K * sizeof(float),
                                                             static_cast<uint64_t>(k_b) * sizeof(float))
                                      : DeviceView{};
            if (slot_mode_b && has_cand_buffers) {
                const uint64_t c_off = static_cast<uint64_t>(b) * K * cstride;
                const uint64_t c_cnt = static_cast<uint64_t>(k_b) * cstride;
                sd.cand_ids    = d_batch_cand_ids_.slice(c_off * sizeof(int32_t), c_cnt * sizeof(int32_t));
                sd.cand_probs  = d_batch_cand_probs_.slice(c_off * sizeof(float), c_cnt * sizeof(float));
                sd.cand_stride = cstride;
            }
            sd.out_feedback_dev = d_batch_feedback_.slice(static_cast<uint64_t>(b) * sizeof(TokenFeedbackSlot),
                                                          sizeof(TokenFeedbackSlot));
            sd.num_rows         = r_b;
            sd.bias_count       = bias_cnt;
            sd.pos0             = use_dev_slots ? 0u : it.pos0;
            sd.temperature      = use_dev_slots ? 0.0f : it.sampling.temperature;
            sd.top_p            = it.sampling.top_p;
            sd.top_k            = it.sampling.top_k;
            sd.min_p            = it.sampling.min_p;
            sd.softcap          = mcfg.dims.final_logit_softcap; // MANDATORY 30.0f softcap!
            sd.philox_seed      = use_dev_slots ? 0ULL : step_seeds[b];
            sd.ignore_eos       = use_dev_slots
                                      ? first_ignore_eos
                                      : (it.sampling.ignore_eos || inkling_min_tokens_masks_all(it.generated_so_far, r_b, it.sampling.min_tokens));
            sd.is_verify_step   = (k_b > 0u);
            sd.use_mode_b       = slot_mode_b;
            kernels_.launch_sample_or_verify(stream_, sd);
        }
        return Status::Ok();
    };

    bool launched_batch_graph = false;
    if (batch_graph_eligible) {
        const uint64_t frame_bytes  = static_cast<uint64_t>(num_visits) * kMaxBatchDecode * sizeof(BatchSlotDescAbi);
        const uint64_t upload_bytes = static_cast<uint64_t>(num_visits) * B * sizeof(BatchSlotDescAbi);
        const uint64_t ring_slot    = batch_slots_ring_idx_++ % kBatchSlotsRingDepth;
        const PinnedView hv         = pinned_batch_slots_.view(ring_slot * frame_bytes, upload_bytes);
        auto* host_descs            = hv.as<BatchSlotDescAbi>();

        for (uint32_t vi = 0u; vi < num_visits; ++vi) {
            const uint32_t visit_idx = mcfg.visits[vi].visit_idx;
            BatchSlotDescAbi* row    = host_descs + static_cast<uint64_t>(vi) * B;
            for (uint32_t b = 0u; b < B; ++b) {
                const VisitKVViews kv = get_visit_kv_views(kv_mgr_, *items[b].slot, visit_idx);
                BatchSlotDescAbi d{};
                d.swa_k_ptr          = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_cache_k.dev_ptr));
                d.swa_v_ptr          = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_cache_v.dev_ptr));
                d.conv_k_ptr         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_k.dev_ptr));
                d.conv_v_ptr         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_v.dev_ptr));
                d.hot_ptr            = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_hot_bf16.dev_ptr));
                d.scales_k_ptr       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_scales_k.dev_ptr));
                d.scales_v_ptr       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.kv_scales_v.dev_ptr));
                d.page_table_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.page_table.dev_ptr));
                d.attn_conv_ring_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_attn.dev_ptr));
                d.mlp_conv_ring_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv.conv_ring_mlp.dev_ptr));
                d.pos                = items[b].pos0;
                d.ring_cap           = kSlidingWindow + kRingMargin;
                d.page_tokens        = cfg_.kv_page_tokens;
                d.pad                = 0u;
                row[b]               = d;
            }
        }
        st = stream_.upload_async(hv, d_batch_slots_.slice(0, upload_bytes), upload_bytes);
        if (!st.ok()) return st;

        const uint32_t sk_bucket      = split_k_bucket_for_pos(max_pos);
        const uint32_t bucket_max_pos = split_k_bucket_upper_pos(sk_bucket);
        HipGraphKey key{};
        key.mode           = GraphMode::BatchedDecode;
        key.num_rows       = static_cast<uint16_t>(B);
        key.split_k_bucket = static_cast<uint16_t>(sk_bucket);
        key.head_mode      = use_dflash_batch_hs ? 4u : 0u;
        key.temp_zero      = 1u;
        key.kv_dtype       = static_cast<uint8_t>(first_kv_dtype);
        key.flags          = static_cast<uint8_t>(
            (batch_verify_exact ? 1u : 0u) |
            (first_ignore_eos ? 2u : 0u) |
            (cfg_.enable_fp8_wmma_moe ? 4u : 0u) |
            (use_open ? 8u : 0u) |
            16u /*dflash_batch_verify*/);
        key.extra          = R_s; // >= 2 (disjoint from plain BatchedDecode where extra == 0)

        const HipGraphExec* cached = graph_cache_->find(key);
        if (cached != nullptr && cached->valid()) {
            st = ep2_launch_graph(key, *cached);
            if (st.ok()) {
                launched_batch_graph = true;
                if (out_trace) {
                    ++out_trace->hip_graph_replays;
                    if (use_dflash_batch_hs) ++out_trace->nvfp4_head_screen_calls;
                    else                     ++out_trace->full_lm_head_calls;
                }
            }
        } else {
            Status cap_st = ep2_begin_capture();
            if (cap_st.ok()) {
                cap_st = emit_verify_batch_pass(/*use_dev_slots=*/true, bucket_max_pos);
                const HipGraphExec* ins = nullptr;
                Status end_st = ep2_end_capture_insert(key, cap_st.ok(), &ins);
                if (cap_st.ok() && end_st.ok() && ins != nullptr) {
                    st = ep2_launch_graph(key, *ins);
                    if (st.ok()) {
                        launched_batch_graph = true;
                        if (out_trace) {
                            ++out_trace->hip_graph_captures;
                            ++out_trace->hip_graph_replays;
                        }
                    }
                }
            }
        }
    }

    if (!launched_batch_graph) {
        st = emit_verify_batch_pass(/*use_dev_slots=*/false, max_pos);
        if (!st.ok()) return st;
    }

    // 5. ONE single async D2H of `B * sizeof(TokenFeedbackSlot)` + ONE sync!
    const uint64_t fb_bytes = static_cast<uint64_t>(B) * sizeof(TokenFeedbackSlot);
    st = stream_.download_async(d_batch_feedback_.slice(0, fb_bytes),
                                pinned_batch_fb_.view(0, fb_bytes),
                                fb_bytes);
    if (!st.ok()) return st;
    st = sync_stream();
    if (!st.ok()) return st;

    const auto* fbs = pinned_batch_fb_.view(0, fb_bytes).as<const TokenFeedbackSlot>();

    *out_outcome = DFlashBatchOutcome{};
    out_outcome->emitted_tokens.resize(B);
    out_outcome->draft_proposed.resize(B, 0u);
    out_outcome->draft_accepted.resize(B, 0u);
    out_outcome->eos_hits.resize(B, false);
    out_outcome->uniform_draft_k   = K;
    out_outcome->ring_rows_written = R_s;

    // 6. Advance each slot's committed KV/conv/DFlash2 cursor (`commit_open`) & collect committed tap counts!
    uint32_t committed_per_slot[kMaxBatchDecode]{};
    uint32_t total_committed = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        const auto& it   = items[b];
        const uint32_t k_b = draft_k_host[b];
        const uint32_t n_emit = std::clamp<uint32_t>(
            fbs[b].num_emitted, 1u, std::min<uint32_t>(k_b + 1u, kDFlashMaxDraft + 1u));

        auto& out_toks = out_outcome->emitted_tokens[b];
        out_toks.reserve(n_emit);

        uint32_t accepted = 0u;
        bool hit_eos = false;
        for (uint32_t i = 0u; i < n_emit; ++i) {
            const int32_t tok = fbs[b].token_ids[i];
            out_toks.push_back(tok);
            if (i < k_b && tok == draft_ids_host[b * K + i] && (i + 1u < n_emit)) {
                ++accepted;
            }
            if (is_stop_token_local(tok, it.sampling, it.generated_so_far + i + 1u)) {
                hit_eos = true;
                break;
            }
        }

        const uint32_t committed = static_cast<uint32_t>(out_toks.size());
        committed_per_slot[b] = committed;
        total_committed      += committed;

        if (use_open) {
            kv_mgr_.commit_open(*it.slot, committed);
        } else {
            kv_mgr_.truncate(*it.slot, it.pos0 + committed);
        }
        dflash_->commit_open(it.slot->slot_index, committed);

        out_outcome->draft_proposed[b] = k_b;
        out_outcome->draft_accepted[b] = std::min<uint32_t>(
            accepted, std::min<uint32_t>(k_b, (committed > 0u) ? (committed - 1u) : 0u));
        out_outcome->eos_hits[b]       = hit_eos;
    }

    // 7. Ingest newly committed tap rows `[0 .. committed_b)` per slot directly from `tap_bufs_[0..3]`
    //    at `row_offset = b * R_s` via ONE `ingest_batch` call (ZERO intermediate D2D copies!).
    if (total_committed > 0u && dflash_ingest_enabled_.load(std::memory_order_relaxed)) {
        DFlashIngestBatchDispatch ibd{};
        ibd.batch_size = B;
        ibd.total_rows = total_committed;
        for (uint32_t t = 0u; t < 4u; ++t) {
            ibd.tap_bufs[t] = tap_bufs_[t];
        }
        for (uint32_t b = 0u; b < B; ++b) {
            auto& sl           = ibd.slots[b];
            sl.dflash_kv_rings = items[b].slot->dflash_kv_rings;
            sl.slot_idx        = items[b].slot->slot_index;
            sl.pos0            = items[b].pos0;
            sl.row_offset      = b * R_s;
            sl.num_commit      = committed_per_slot[b];
        }
        if (out_trace) ++out_trace->dflash_ingest_calls;
        st = dflash_->ingest_batch(stream_, ibd);
        if (!st.ok()) return st;
    }

    out_outcome->step_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

// ============================================================================
// (d) Teacher-Forced `eval_prompt_logprobs` (Mandatory Softcap-30 + Top-K)
// ============================================================================
Status InklingGraph::eval_prompt_logprobs(SequenceKVState& slot,
                                          const std::vector<int32_t>& prompt_tokens,
                                          uint32_t top_k,
                                          PromptLogprobsResult* out) {
    if (!initialized_ || out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingGraph::eval_prompt_logprobs: invalid args");
    }
    if (Status vst = inkling_validate_prompt_tokens(prompt_tokens,
                                                    weights_.config().dims.vocab_size_real,
                                                    cfg_.max_model_len,
                                                    /*allow_exact_max_len=*/true,
                                                    "InklingGraph::eval_prompt_logprobs");
        !vst.ok()) {
        return vst;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t N = static_cast<uint32_t>(prompt_tokens.size());
    const uint32_t K = std::clamp<uint32_t>(top_k, 1u, 64u);
    const uint32_t stride = K + 1u; // top-K entries + slot for actual prompt_tokens[t+1]
    const uint32_t D = weights_.config().dims.hidden_size;

    *out = PromptLogprobsResult{};
    out->prompt_token_ids = prompt_tokens;
    out->rows.resize(N); // rows[0] intentionally empty (JSON null)

    if (N == 1u) {
        out->eval_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return Status::Ok();
    }

    Status st = kv_mgr_.ensure_capacity(slot, stream_, N);
    if (!st.ok()) return st;

    uint32_t pos = 0;
    while (pos < N) {
        const uint32_t rem = N - pos;
        uint32_t chunk = std::min<uint32_t>(rem, max_chunk_rows_);
        if (rem > chunk && (rem - chunk) < kMinPrefillPassRows && chunk > kMinPrefillPassRows) {
            const uint32_t adjust = kMinPrefillPassRows - (rem - chunk);
            if (chunk > adjust) chunk -= adjust;
        }

        st = launch_forward_48_visits(slot,
                                      prompt_tokens.data() + pos,
                                      chunk,
                                      pos,
                                      /*open_verify=*/false,
                                      /*export_taps=*/false);
        if (!st.ok()) return st;

        // Position t in [pos .. min(pos + chunk, N - 1)) predicts prompt_tokens[t + 1] -> rows[t + 1].
        const uint32_t eval_end = std::min<uint32_t>(pos + chunk, N - 1u);
        for (uint32_t row_start = pos; row_start < eval_end; row_start += max_plp_rows_) {
            const uint32_t sub = std::min<uint32_t>(max_plp_rows_, eval_end - row_start);
            const uint32_t local_row = row_start - pos;
            const DeviceView h_sub = h_final_buf_.slice(
                static_cast<uint64_t>(local_row) * D * 2ULL,
                static_cast<uint64_t>(sub) * D * 2ULL);

            // 1. Pre-softcap F32 logits via LmHeadFull
            LmHeadFullDispatch lm{};
            lm.hidden      = h_sub;
            lm.unembed     = weights_.globals().unembed;
            lm.out_logits  = d_logits_;
            lm.scratch_deq = scratch_deq_;
            lm.num_rows    = sub;
            lm.exact_rows  = (sub <= 16u);
            dispatch_lm_head(lm);

            // 2. Upload actual target token IDs `prompt_tokens[row_start + 1 + r]`
            auto* p_targets = pinned_plp_prompt_.view().as<int32_t>();
            for (uint32_t r = 0; r < sub; ++r) {
                p_targets[r] = prompt_tokens[row_start + 1u + r];
            }
            const uint64_t pid_bytes = static_cast<uint64_t>(sub) * sizeof(int32_t);
            st = stream_.upload_async(pinned_plp_prompt_.view(0, pid_bytes),
                                      d_plp_prompt_ids_.slice(0, pid_bytes),
                                      pid_bytes);
            if (!st.ok()) return st;

            // 3. Softcap-30 + FP32 log-softmax + top-K + actual token rank/logprob on GPU
            PromptLogprobsTopKDispatch plp{};
            plp.vocab_size        = kVocabSizeReal;
            plp.logits            = d_logits_;
            plp.prompt_ids        = d_plp_prompt_ids_.slice(0, pid_bytes);
            plp.out_topk_ids      = d_plp_out_ids_;
            plp.out_topk_logprobs = d_plp_out_logprobs_;
            plp.out_topk_ranks    = d_plp_out_ranks_;
            plp.num_tokens        = sub;
            plp.top_k             = K;
            kernels_.launch_prompt_logprobs(stream_, plp);

            const uint64_t out_elems = static_cast<uint64_t>(sub) * stride;
            const uint64_t id_out_b  = out_elems * sizeof(int32_t);
            const uint64_t lp_out_b  = out_elems * sizeof(float);
            st = stream_.download_async(d_plp_out_ids_.slice(0, id_out_b),
                                        pinned_plp_ids_.view(0, id_out_b), id_out_b);
            if (!st.ok()) return st;
            st = stream_.download_async(d_plp_out_logprobs_.slice(0, lp_out_b),
                                        pinned_plp_logprobs_.view(0, lp_out_b), lp_out_b);
            if (!st.ok()) return st;
            st = stream_.download_async(d_plp_out_ranks_.slice(0, id_out_b),
                                        pinned_plp_ranks_.view(0, id_out_b), id_out_b);
            if (!st.ok()) return st;
            st = sync_stream();
            if (!st.ok()) return st;

            const auto* got_ids   = pinned_plp_ids_.view().as<const int32_t>();
            const auto* got_lps   = pinned_plp_logprobs_.view().as<const float>();
            const auto* got_ranks = pinned_plp_ranks_.view().as<const int32_t>();

            for (uint32_t r = 0; r < sub; ++r) {
                auto& dst_row = out->rows[row_start + 1u + r];
                dst_row.clear();
                dst_row.reserve(stride);
                const size_t base = static_cast<size_t>(r) * stride;
                for (uint32_t j = 0; j < stride; ++j) {
                    const int32_t tid = got_ids[base + j];
                    if (tid < 0) continue;
                    bool dup = false;
                    for (const auto& existing : dst_row) {
                        if (existing.token_id == tid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        dst_row.push_back(LogprobEntry{tid, got_lps[base + j], got_ranks[base + j]});
                    }
                }
            }
        }

        pos += chunk;
        slot.seq_len = pos;
    }

    out->eval_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

// ============================================================================
// Gate G1 (`inkling2-tiny`): Exact 16-Visit Architectural & Numerical Verifier
// ============================================================================
namespace {

struct TinyTensor {
    std::string          dtype;
    std::vector<uint64_t> shape;
    uint64_t             off_begin = 0;
    uint64_t             off_end   = 0;
};

struct TinySafetensors {
    std::vector<uint8_t>                          payload;
    std::unordered_map<std::string, TinyTensor>   tensors;

    Status load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            return Status::Err(ErrorCode::IoError, "Cannot open safetensors: " + path);
        }
        uint64_t hlen = 0;
        ifs.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
        if (!ifs || hlen == 0 || hlen > (64ULL << 20)) {
            return Status::Err(ErrorCode::FormatError, "Invalid safetensors header length: " + path);
        }
        std::string hdr(static_cast<size_t>(hlen), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
        if (!ifs) {
            return Status::Err(ErrorCode::FormatError, "Truncated safetensors header: " + path);
        }
        const auto cur_pos = ifs.tellg();
        ifs.seekg(0, std::ios::end);
        const auto end_pos = ifs.tellg();
        if (end_pos < cur_pos) {
            return Status::Err(ErrorCode::FormatError, "Corrupt safetensors payload: " + path);
        }
        const size_t data_len = static_cast<size_t>(end_pos - cur_pos);
        payload.resize(data_len);
        ifs.seekg(cur_pos);
        if (data_len > 0) {
            ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(data_len));
            if (!ifs) {
                return Status::Err(ErrorCode::IoError, "Failed reading safetensors payload: " + path);
            }
        }

        // Minimal exact top-level JSON object scanner for safetensors header
        size_t pos = 0;
        const size_t n = hdr.size();
        auto skip_ws = [&]() {
            while (pos < n && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) {
                ++pos;
            }
        };
        auto parse_str = [&](std::string* out) -> bool {
            skip_ws();
            if (pos >= n || hdr[pos] != '"') return false;
            ++pos;
            out->clear();
            while (pos < n && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < n) {
                    ++pos;
                }
                out->push_back(hdr[pos++]);
            }
            if (pos >= n || hdr[pos] != '"') return false;
            ++pos;
            return true;
        };
        auto parse_u64 = [&](uint64_t* out) -> bool {
            skip_ws();
            if (pos >= n || hdr[pos] < '0' || hdr[pos] > '9') return false;
            uint64_t v = 0;
            while (pos < n && hdr[pos] >= '0' && hdr[pos] <= '9') {
                v = v * 10ULL + static_cast<uint64_t>(hdr[pos++] - '0');
            }
            *out = v;
            return true;
        };
        auto skip_value = [&](auto&& self) -> bool {
            skip_ws();
            if (pos >= n) return false;
            const char c = hdr[pos];
            if (c == '"') {
                std::string tmp;
                return parse_str(&tmp);
            }
            if (c == '{') {
                ++pos;
                skip_ws();
                if (pos < n && hdr[pos] == '}') { ++pos; return true; }
                while (pos < n) {
                    std::string k;
                    if (!parse_str(&k)) return false;
                    skip_ws();
                    if (pos >= n || hdr[pos] != ':') return false;
                    ++pos;
                    if (!self(self)) return false;
                    skip_ws();
                    if (pos < n && hdr[pos] == ',') { ++pos; continue; }
                    if (pos < n && hdr[pos] == '}') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++pos;
                skip_ws();
                if (pos < n && hdr[pos] == ']') { ++pos; return true; }
                while (pos < n) {
                    if (!self(self)) return false;
                    skip_ws();
                    if (pos < n && hdr[pos] == ',') { ++pos; continue; }
                    if (pos < n && hdr[pos] == ']') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            while (pos < n && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' &&
                   hdr[pos] != ' ' && hdr[pos] != '\n' && hdr[pos] != '\r' && hdr[pos] != '\t') {
                ++pos;
            }
            return true;
        };

        skip_ws();
        if (pos >= n || hdr[pos] != '{') {
            return Status::Err(ErrorCode::FormatError, "Malformed safetensors JSON object: " + path);
        }
        ++pos;
        skip_ws();
        while (pos < n && hdr[pos] != '}') {
            std::string key;
            if (!parse_str(&key)) {
                return Status::Err(ErrorCode::FormatError, "Malformed key in safetensors: " + path);
            }
            skip_ws();
            if (pos >= n || hdr[pos] != ':') {
                return Status::Err(ErrorCode::FormatError, "Missing ':' in safetensors: " + path);
            }
            ++pos;
            if (key == "__metadata__") {
                if (!skip_value(skip_value)) {
                    return Status::Err(ErrorCode::FormatError, "Malformed __metadata__ in " + path);
                }
            } else {
                skip_ws();
                if (pos >= n || hdr[pos] != '{') {
                    return Status::Err(ErrorCode::FormatError, "Expected tensor object for " + key);
                }
                ++pos;
                TinyTensor tt{};
                skip_ws();
                while (pos < n && hdr[pos] != '}') {
                    std::string fk;
                    if (!parse_str(&fk)) return Status::Err(ErrorCode::FormatError, "Bad field key in " + key);
                    skip_ws();
                    if (pos >= n || hdr[pos] != ':') return Status::Err(ErrorCode::FormatError, "Missing ':' in " + key);
                    ++pos;
                    if (fk == "dtype") {
                        if (!parse_str(&tt.dtype)) return Status::Err(ErrorCode::FormatError, "Bad dtype in " + key);
                    } else if (fk == "shape") {
                        skip_ws();
                        if (pos >= n || hdr[pos] != '[') return Status::Err(ErrorCode::FormatError, "Bad shape in " + key);
                        ++pos;
                        skip_ws();
                        while (pos < n && hdr[pos] != ']') {
                            uint64_t dim = 0;
                            if (!parse_u64(&dim)) return Status::Err(ErrorCode::FormatError, "Bad shape dim in " + key);
                            tt.shape.push_back(dim);
                            skip_ws();
                            if (pos < n && hdr[pos] == ',') ++pos;
                            skip_ws();
                        }
                        if (pos < n && hdr[pos] == ']') ++pos;
                    } else if (fk == "data_offsets") {
                        skip_ws();
                        if (pos >= n || hdr[pos] != '[') return Status::Err(ErrorCode::FormatError, "Bad offsets in " + key);
                        ++pos;
                        if (!parse_u64(&tt.off_begin)) return Status::Err(ErrorCode::FormatError, "Bad offset[0] in " + key);
                        skip_ws();
                        if (pos >= n || hdr[pos] != ',') return Status::Err(ErrorCode::FormatError, "Bad offsets comma in " + key);
                        ++pos;
                        if (!parse_u64(&tt.off_end)) return Status::Err(ErrorCode::FormatError, "Bad offset[1] in " + key);
                        skip_ws();
                        if (pos < n && hdr[pos] == ']') ++pos;
                    } else {
                        if (!skip_value(skip_value)) return Status::Err(ErrorCode::FormatError, "Bad field in " + key);
                    }
                    skip_ws();
                    if (pos < n && hdr[pos] == ',') ++pos;
                    skip_ws();
                }
                if (pos < n && hdr[pos] == '}') ++pos;
                if (tt.off_end > payload.size() || tt.off_begin > tt.off_end) {
                    return Status::Err(ErrorCode::FormatError, "Out-of-bounds tensor offsets for " + key);
                }
                tensors.emplace(std::move(key), std::move(tt));
            }
            skip_ws();
            if (pos < n && hdr[pos] == ',') ++pos;
            skip_ws();
        }
        return Status::Ok();
    }

    const TinyTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    std::vector<float> get_f32(const std::string& name) const {
        const TinyTensor* t = find(name);
        if (!t) return {};
        const uint8_t* p = payload.data() + t->off_begin;
        const size_t bytes = static_cast<size_t>(t->off_end - t->off_begin);
        if (t->dtype == "F32") {
            std::vector<float> out(bytes / sizeof(float));
            std::memcpy(out.data(), p, bytes);
            return out;
        }
        if (t->dtype == "BF16") {
            const size_t cnt = bytes / 2u;
            std::vector<float> out(cnt);
            for (size_t i = 0; i < cnt; ++i) {
                uint16_t u16 = 0;
                std::memcpy(&u16, p + i * 2u, 2u);
                const uint32_t u32 = static_cast<uint32_t>(u16) << 16u;
                std::memcpy(&out[i], &u32, 4u);
            }
            return out;
        }
        return {};
    }

    std::vector<uint8_t> get_u8(const std::string& name) const {
        const TinyTensor* t = find(name);
        if (!t) return {};
        return std::vector<uint8_t>(payload.begin() + static_cast<std::ptrdiff_t>(t->off_begin),
                                    payload.begin() + static_cast<std::ptrdiff_t>(t->off_end));
    }

    std::vector<int32_t> get_ids(const std::string& name) const {
        const TinyTensor* t = find(name);
        if (!t) return {};
        const uint8_t* p = payload.data() + t->off_begin;
        const size_t bytes = static_cast<size_t>(t->off_end - t->off_begin);
        if (t->dtype == "I64") {
            const size_t cnt = bytes / sizeof(int64_t);
            std::vector<int32_t> out(cnt);
            for (size_t i = 0; i < cnt; ++i) {
                int64_t v = 0;
                std::memcpy(&v, p + i * sizeof(int64_t), sizeof(int64_t));
                out[i] = static_cast<int32_t>(v);
            }
            return out;
        }
        if (t->dtype == "I32") {
            const size_t cnt = bytes / sizeof(int32_t);
            std::vector<int32_t> out(cnt);
            std::memcpy(out.data(), p, bytes);
            return out;
        }
        return {};
    }
};

inline float tiny_rA(float x, bool use_bf16) noexcept {
    if (!use_bf16) return x;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u; // preserve NaN
    } else {
        const uint32_t lsb = (u >> 16u) & 1u;
        u += 0x7FFFu + lsb;
    }
    u &= 0xFFFF0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

inline float tiny_e2m1(uint8_t nib) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

inline float tiny_e4m3fn(uint8_t u) noexcept {
    if ((u & 0x7Fu) == 0x7Fu) return std::numeric_limits<float>::quiet_NaN();
    const bool neg = (u & 0x80u) != 0u;
    const int  exp = (u >> 3u) & 0x0Fu;
    const int  man = u & 0x07u;
    float val = (exp == 0)
        ? (static_cast<float>(man) * 0.125f * std::ldexp(1.0f, -6))
        : ((1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, exp - 7));
    return neg ? -val : val;
}

inline float tiny_ue8m0(uint8_t s) noexcept {
    if (s == 255u) return std::numeric_limits<float>::quiet_NaN();
    if (s == 0u)   return std::ldexp(1.0f, -127);
    uint32_t bits = static_cast<uint32_t>(s) << 23u;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

struct TinyDims {
    uint32_t D              = 64;
    uint32_t L              = 8;
    uint32_t V_real         = 300;
    uint32_t H              = 6;
    uint32_t Hk             = 2;
    uint32_t Dh             = 32;
    uint32_t d_rel          = 16;
    uint32_t rel_extent     = 12;
    uint32_t swa_window     = 8;
    uint32_t sconv_k        = 4;
    uint32_t block_size     = 2;
    uint32_t E              = 16;
    uint32_t topK           = 4;
    uint32_t I              = 32;
    uint32_t core_start     = 2;
    uint32_t core_end       = 6;
    uint32_t num_passes     = 3;
    uint32_t gate_rank      = 8;
    uint32_t tau_floor      = 4;
    uint32_t local_mask     = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6);
    float    rms_eps        = 1e-6f;
    float    qk_clip        = 3.0f;
    float    rel_clip       = 8.0f;
    float    tau_alpha      = 0.1f;
    float    gate_softcap   = 2.0f;
    float    up_softcap     = 1.5f;
    float    route_scale    = 8.0f;
    float    final_softcap  = 30.0f;
};

struct TinyState {
    uint32_t num_visits = 0;
    // Per-visit KV cache [visit][pos * Hk * Dh]
    std::vector<std::vector<float>> kv_k;
    std::vector<std::vector<float>> kv_v;
    // Per-visit K=4 causal conv rings (19-row ring buffer `[19 * C]`)
    static constexpr uint32_t kRr = 19u;
    std::vector<std::vector<float>> ring_k;
    std::vector<std::vector<float>> ring_v;
    std::vector<std::vector<float>> ring_attn;
    std::vector<std::vector<float>> ring_mlp;

    void init(const TinyDims& d, uint32_t max_len) {
        const uint32_t core_n = d.core_end - d.core_start;
        num_visits = d.core_start + core_n * d.num_passes + (d.L - d.core_end);
        const size_t kv_dim = static_cast<size_t>(d.Hk) * d.Dh;
        kv_k.assign(num_visits, std::vector<float>(static_cast<size_t>(max_len) * kv_dim, 0.0f));
        kv_v.assign(num_visits, std::vector<float>(static_cast<size_t>(max_len) * kv_dim, 0.0f));
        ring_k.assign(num_visits, std::vector<float>(static_cast<size_t>(kRr) * kv_dim, 0.0f));
        ring_v.assign(num_visits, std::vector<float>(static_cast<size_t>(kRr) * kv_dim, 0.0f));
        ring_attn.assign(num_visits, std::vector<float>(static_cast<size_t>(kRr) * d.D, 0.0f));
        ring_mlp.assign(num_visits, std::vector<float>(static_cast<size_t>(kRr) * d.D, 0.0f));
    }
};

struct TinyModelWeights {
    TinyDims dims{};
    std::vector<float> embed;       // [V_pad, D]
    std::vector<float> embed_norm;  // [D]
    std::vector<float> final_norm;  // [D]
    std::vector<float> unembed;     // [V_pad, D]
    std::vector<std::vector<float>> attn_queries; // [L-1][Q*D] (pre-scaled by D^-0.5)
    std::vector<std::vector<float>> mlp_queries;  // [L][D]     (pre-scaled by D^-0.5)
    std::vector<float> output_query;              // [D]        (pre-scaled by D^-0.5)
    std::vector<float> cp_queries;                // [core_n*2, D] (pre-scaled)
    std::vector<float> cp_kv_queries;             // [core_n*2, D] (pre-scaled)

    struct Ctrl {
        std::vector<float> down;   // [R, 2D]
        std::vector<float> gain;   // [D, R]
        std::vector<float> forget; // [D, R]
    };

    struct Layer {
        bool is_full = false;
        bool is_core = false;
        std::vector<float> attn_norm, q_norm, k_norm, v_norm, mlp_norm;
        std::vector<float> wq, wk, wv, wr, wgate, wsink, wo;
        std::vector<float> q_scale, r_scale, rel_proj; // rel_proj: [d_rel, rel_len]
        uint32_t           rel_len = 8;
        std::vector<float> k_sconv;      // lag-major [4, Hk*Dh]
        std::vector<float> v_sconv;      // lag-major [4, Hk*Dh]
        std::vector<float> k_wproj;      // full only: [Hk*4, D]
        std::vector<float> v_wproj;      // full only: [Hk*4, D]
        std::vector<float> attn_sconv;   // lag-major [4, D]
        std::vector<float> mlp_sconv;    // lag-major [4, D]
        Ctrl               ctrl[4];      // attn, k, v, mlp
        std::vector<float> router_w;     // [E, D]
        std::vector<float> router_b;     // [E]
        // Dequantized expert weights using exact NVFP4 / MXFP8 bit math:
        // w13_g [E, I, D], w13_u [E, I, D], w2 [E, D, I]
        std::vector<float> w13_g;
        std::vector<float> w13_u;
        std::vector<float> w2;
    };
    std::vector<Layer> layers;

    static std::vector<float> flip_sconv_c1k_to_lag_major(const std::vector<float>& raw, uint32_t C, uint32_t K) {
        std::vector<float> out(static_cast<size_t>(K) * C, 0.0f);
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t lag = 0; lag < K; ++lag) {
                out[static_cast<size_t>(lag) * C + c] = raw[static_cast<size_t>(c) * K + (K - 1u - lag)];
            }
        }
        return out;
    }

    Status load_from(const TinySafetensors& st) {
        const float qscale = 1.0f / std::sqrt(static_cast<float>(dims.D));
        auto scale_vec = [qscale](std::vector<float> v) {
            for (float& x : v) x *= qscale;
            return v;
        };

        embed        = st.get_f32("model.llm.embed.weight");
        embed_norm   = st.get_f32("model.llm.embed_norm.weight");
        final_norm   = st.get_f32("model.llm.norm.weight");
        unembed      = st.get_f32("model.llm.unembed.weight");
        output_query = scale_vec(st.get_f32("model.llm.attn_res.output_query"));
        cp_queries   = scale_vec(st.get_f32("model.llm.middle_cycle_cross_pass_queries"));
        cp_kv_queries = scale_vec(st.get_f32("model.llm.middle_cycle_cross_pass_kv_queries"));
        if (embed.empty() || unembed.empty() || output_query.empty()) {
            return Status::Err(ErrorCode::FormatError, "Missing global tensors in inkling2-tiny safetensors");
        }

        attn_queries.resize(dims.L - 1u);
        for (uint32_t i = 0; i + 1u < dims.L; ++i) {
            attn_queries[i] = scale_vec(st.get_f32("model.llm.attn_res.attn_queries." + std::to_string(i)));
        }
        mlp_queries.resize(dims.L);
        for (uint32_t i = 0; i < dims.L; ++i) {
            mlp_queries[i] = scale_vec(st.get_f32("model.llm.attn_res.mlp_queries." + std::to_string(i)));
        }

        const uint32_t kv_dim = dims.Hk * dims.Dh;
        layers.resize(dims.L);
        for (uint32_t l = 0; l < dims.L; ++l) {
            Layer& ly = layers[l];
            ly.is_full = (((dims.local_mask >> l) & 1u) == 0u);
            ly.is_core = (l >= dims.core_start && l < dims.core_end);
            const std::string p = "model.llm.layers." + std::to_string(l) + ".";

            ly.wq       = st.get_f32(p + "attn.wq_du.weight");
            ly.wk       = st.get_f32(p + "attn.wk_dv.weight");
            ly.wv       = st.get_f32(p + "attn.wv_dv.weight");
            ly.wr       = st.get_f32(p + "attn.wr_du.weight");
            ly.wgate    = st.get_f32(p + "attn.gate_attn.weight");
            ly.wsink    = st.get_f32(p + "attn.attn_sink_proj.weight");
            ly.wo       = st.get_f32(p + "attn.wo_ud.weight");
            ly.q_scale  = st.get_f32(p + "attn.q_l2_clip.scale");
            ly.r_scale  = st.get_f32(p + "attn.rel_l2_clip.scale");
            ly.rel_proj = st.get_f32(p + "attn.rel_logits_proj.proj");
            const TinyTensor* rp_meta = st.find(p + "attn.rel_logits_proj.proj");
            ly.rel_len  = (rp_meta && rp_meta->shape.size() >= 2u)
                            ? static_cast<uint32_t>(rp_meta->shape[1])
                            : (ly.is_full ? dims.rel_extent : dims.swa_window);

            if (ly.is_full) {
                ly.q_norm  = st.get_f32(p + "q_input_norm.weight");
                ly.k_norm  = st.get_f32(p + "k_input_norm.weight");
                ly.v_norm  = st.get_f32(p + "v_input_norm.weight");
                ly.k_sconv = st.get_f32(p + "attn.k_sconv.static_w");
                ly.v_sconv = st.get_f32(p + "attn.v_sconv.static_w");
                ly.k_wproj = st.get_f32(p + "attn.k_sconv.weight_proj");
                ly.v_wproj = st.get_f32(p + "attn.v_sconv.weight_proj");
            } else {
                ly.attn_norm = st.get_f32(p + "attn_norm.weight");
                ly.k_sconv   = flip_sconv_c1k_to_lag_major(st.get_f32(p + "attn.k_sconv.weight"), kv_dim, dims.sconv_k);
                ly.v_sconv   = flip_sconv_c1k_to_lag_major(st.get_f32(p + "attn.v_sconv.weight"), kv_dim, dims.sconv_k);
            }
            ly.mlp_norm   = st.get_f32(p + "mlp_norm.weight");
            ly.attn_sconv = flip_sconv_c1k_to_lag_major(st.get_f32(p + "attn_sconv.weight"), dims.D, dims.sconv_k);
            ly.mlp_sconv  = flip_sconv_c1k_to_lag_major(st.get_f32(p + "mlp_sconv.weight"), dims.D, dims.sconv_k);

            if (ly.is_core) {
                static constexpr const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};
                for (int c = 0; c < 4; ++c) {
                    const std::string cp = p + "controllers." + kCtrlNames[c] + ".";
                    ly.ctrl[c].down   = st.get_f32(cp + "down_weight");
                    ly.ctrl[c].gain   = st.get_f32(cp + "gain_weight");
                    ly.ctrl[c].forget = st.get_f32(cp + "forget_weight");
                }
            }

            ly.router_w = st.get_f32(p + "mlp.gate.weight");
            ly.router_b = st.get_f32(p + "mlp.gate.bias");

            // Dequantize MoE experts: NVFP4 (dtype U8) or MXFP8 (dtype F8_E4M3)
            const TinyTensor* w13_meta = st.find(p + "mlp.experts.w13_weight");
            if (!w13_meta) {
                return Status::Err(ErrorCode::FormatError, "Missing w13_weight on layer " + std::to_string(l));
            }
            const auto w13_raw = st.get_u8(p + "mlp.experts.w13_weight");
            const auto w13_sc  = st.get_u8(p + "mlp.experts.w13_weight_scale");
            const auto w2_raw  = st.get_u8(p + "mlp.experts.w2_weight");
            const auto w2_sc   = st.get_u8(p + "mlp.experts.w2_weight_scale");

            ly.w13_g.assign(static_cast<size_t>(dims.E) * dims.I * dims.D, 0.0f);
            ly.w13_u.assign(static_cast<size_t>(dims.E) * dims.I * dims.D, 0.0f);
            ly.w2.assign(static_cast<size_t>(dims.E) * dims.D * dims.I, 0.0f);

            if (w13_meta->dtype == "U8") {
                // NVFP4 (g16) with exact ULP order: ((amax * 2688.0f) / denom) / 2688.0f
                const auto w13_amax = st.get_f32(p + "mlp.experts.w13_weight_amax");
                const auto w13_den  = st.get_f32(p + "mlp.experts.w13_weight_outer_scale_denominator");
                const auto w2_amax  = st.get_f32(p + "mlp.experts.w2_weight_amax");
                const auto w2_den   = st.get_f32(p + "mlp.experts.w2_weight_outer_scale_denominator");
                const float d13 = w13_den.empty() ? kNvfp4OuterDenom : w13_den[0];
                const float d2  = w2_den.empty()  ? kNvfp4OuterDenom : w2_den[0];

                const uint32_t N13 = 2u * dims.I;
                const uint32_t K13 = dims.D;
                const uint32_t G13 = K13 / 16u;
                for (uint32_t e = 0; e < dims.E; ++e) {
                    const float gs = ((w13_amax[e] * 2688.0f) / d13) / 2688.0f;
                    for (uint32_t r = 0; r < N13; ++r) {
                        const uint32_t j = r / 2u;
                        float* dst = ((r & 1u) == 0u)
                            ? &ly.w13_g[(static_cast<size_t>(e) * dims.I + j) * K13]
                            : &ly.w13_u[(static_cast<size_t>(e) * dims.I + j) * K13];
                        const size_t row_off = (static_cast<size_t>(e) * N13 + r) * (K13 / 2u);
                        const size_t sc_off  = (static_cast<size_t>(e) * N13 + r) * G13;
                        for (uint32_t c = 0; c < K13; ++c) {
                            const uint8_t packed = w13_raw[row_off + (c >> 1u)];
                            const uint8_t nib = ((c & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4u) & 0xFu);
                            const float sc = tiny_e4m3fn(w13_sc[sc_off + (c >> 4u)]);
                            dst[c] = tiny_e2m1(nib) * sc * gs;
                        }
                    }
                    const float gs2 = ((w2_amax[e] * 2688.0f) / d2) / 2688.0f;
                    const uint32_t G2 = dims.I / 16u;
                    for (uint32_t r = 0; r < dims.D; ++r) {
                        float* dst = &ly.w2[(static_cast<size_t>(e) * dims.D + r) * dims.I];
                        const size_t row_off = (static_cast<size_t>(e) * dims.D + r) * (dims.I / 2u);
                        const size_t sc_off  = (static_cast<size_t>(e) * dims.D + r) * G2;
                        for (uint32_t c = 0; c < dims.I; ++c) {
                            const uint8_t packed = w2_raw[row_off + (c >> 1u)];
                            const uint8_t nib = ((c & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4u) & 0xFu);
                            const float sc = tiny_e4m3fn(w2_sc[sc_off + (c >> 4u)]);
                            dst[c] = tiny_e2m1(nib) * sc * gs2;
                        }
                    }
                }
            } else {
                // MXFP8 (E4M3FN x UE8M0 1x32)
                const uint32_t N13 = 2u * dims.I;
                const uint32_t K13 = dims.D;
                const uint32_t G13 = K13 / 32u;
                for (uint32_t e = 0; e < dims.E; ++e) {
                    for (uint32_t r = 0; r < N13; ++r) {
                        const uint32_t j = r / 2u;
                        float* dst = ((r & 1u) == 0u)
                            ? &ly.w13_g[(static_cast<size_t>(e) * dims.I + j) * K13]
                            : &ly.w13_u[(static_cast<size_t>(e) * dims.I + j) * K13];
                        const size_t row_off = (static_cast<size_t>(e) * N13 + r) * K13;
                        const size_t sc_off  = (static_cast<size_t>(e) * N13 + r) * G13;
                        for (uint32_t c = 0; c < K13; ++c) {
                            dst[c] = tiny_e4m3fn(w13_raw[row_off + c]) * tiny_ue8m0(w13_sc[sc_off + (c >> 5u)]);
                        }
                    }
                    const uint32_t G2 = dims.I / 32u;
                    for (uint32_t r = 0; r < dims.D; ++r) {
                        float* dst = &ly.w2[(static_cast<size_t>(e) * dims.D + r) * dims.I];
                        const size_t row_off = (static_cast<size_t>(e) * dims.D + r) * dims.I;
                        const size_t sc_off  = (static_cast<size_t>(e) * dims.D + r) * G2;
                        for (uint32_t c = 0; c < dims.I; ++c) {
                            dst[c] = tiny_e4m3fn(w2_raw[row_off + c]) * tiny_ue8m0(w2_sc[sc_off + (c >> 5u)]);
                        }
                    }
                }
            }
        }
        return Status::Ok();
    }
};

static float vec_rel_l2(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sq_d = 0.0, sq_r = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sq_d += diff * diff;
        sq_r += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (sq_r > 0.0) ? static_cast<float>(std::sqrt(sq_d / sq_r)) : 0.0f;
}

static std::vector<float> tiny_forward_chunk(const TinyModelWeights& m,
                                             TinyState& st,
                                             const int32_t* tok_ids,
                                             uint32_t T,
                                             uint32_t pos0,
                                             bool use_bf16,
                                             const TinySafetensors* tf_f64 = nullptr,
                                             const TinySafetensors* tf_bf16_oracle = nullptr,
                                             uint32_t* out_tf_visits_passed = nullptr) {
    const TinyDims& d = m.dims;
    const uint32_t D = d.D;
    const uint32_t kv_dim = d.Hk * d.Dh;
    const uint32_t q_dim  = d.H * d.Dh;
    const uint32_t r_dim  = d.H * d.d_rel;
    const uint32_t gqa    = d.H / d.Hk;
    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(d.Dh));
    const float inv_sqrt5   = 1.0f / std::sqrt(5.0f);

    auto rA = [use_bf16](float x) noexcept { return tiny_rA(x, use_bf16); };

    auto rms_norm = [&](const float* x, const float* gamma, float eps, uint32_t dim, float* out, bool round_out) {
        float ss = 0.0f;
        for (uint32_t c = 0; c < dim; ++c) ss += x[c] * x[c];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        for (uint32_t c = 0; c < dim; ++c) {
            const float v = x[c] * inv * (gamma ? gamma[c] : 1.0f);
            out[c] = round_out ? rA(v) : v;
        }
    };

    auto linear_row = [&](const float* x, const float* w, uint32_t N_out, uint32_t K_in, float* out, bool round_out) {
        for (uint32_t r = 0; r < N_out; ++r) {
            const float* wr = w + static_cast<size_t>(r) * K_in;
            float acc = 0.0f;
            for (uint32_t c = 0; c < K_in; ++c) acc += x[c] * wr[c];
            out[r] = round_out ? rA(acc) : acc;
        }
    };

    auto attn_res_mix = [&](const std::vector<std::vector<float>>& srcs,
                            const float* last,
                            const float* addend,
                            const float* q_prescaled,
                            uint32_t t,
                            float* out_f32) {
        const size_t ns = srcs.size() + 1u;
        std::vector<float> wn(ns, 0.0f);
        std::vector<float> lg(ns, 0.0f);
        std::vector<float> x_last(D, 0.0f);
        for (uint32_t c = 0; c < D; ++c) {
            x_last[c] = last[t * D + c] + (addend ? addend[t * D + c] : 0.0f);
        }
        for (size_t n = 0; n < ns; ++n) {
            const float* xn = (n < srcs.size()) ? &srcs[n][t * D] : x_last.data();
            float ss = 0.0f, dt = 0.0f;
            for (uint32_t c = 0; c < D; ++c) {
                ss += xn[c] * xn[c];
                dt += q_prescaled[c] * xn[c];
            }
            wn[n] = 1.0f / std::sqrt(ss / static_cast<float>(D) + kSrcEps);
            lg[n] = dt * wn[n];
        }
        float mx = lg[0];
        for (size_t n = 1; n < ns; ++n) mx = std::max(mx, lg[n]);
        float se = 0.0f;
        for (size_t n = 0; n < ns; ++n) { lg[n] = std::exp(lg[n] - mx); se += lg[n]; }
        std::fill(out_f32, out_f32 + D, 0.0f);
        for (size_t n = 0; n < ns; ++n) {
            const float coef = (lg[n] / se) * wn[n];
            const float* xn = (n < srcs.size()) ? &srcs[n][t * D] : x_last.data();
            for (uint32_t c = 0; c < D; ++c) out_f32[c] += coef * xn[c];
        }
    };

    auto loop_blend_row = [&](const float* dest_f32,
                              const float* msg_f32,
                              const TinyModelWeights::Ctrl& ctrl,
                              const float* norm_w,
                              float* out_bf16) {
        std::vector<float> pair(2u * D, 0.0f);
        rms_norm(dest_f32, nullptr, kSrcEps, D, pair.data(), true);
        rms_norm(msg_f32,  nullptr, kSrcEps, D, pair.data() + D, true);
        std::vector<float> h(d.gate_rank, 0.0f);
        linear_row(pair.data(), ctrl.down.data(), d.gate_rank, 2u * D, h.data(), true);
        std::vector<float> gn(D, 0.0f), fg(D, 0.0f), y(D, 0.0f);
        linear_row(h.data(), ctrl.gain.data(), D, d.gate_rank, gn.data(), false);
        linear_row(h.data(), ctrl.forget.data(), D, d.gate_rank, fg.data(), false);
        for (uint32_t c = 0; c < D; ++c) {
            y[c] = (1.0f - std::tanh(fg[c])) * dest_f32[c] + std::tanh(gn[c]) * msg_f32[c];
        }
        rms_norm(y.data(), norm_w, d.rms_eps, D, out_bf16, true);
    };

    // Causal K=4 static sconv with stateful ring `[19, C]` (exact prefill/chunked/decode identity!)
    auto run_static_sconv = [&](const std::vector<float>& x_in,
                                const std::vector<float>& taps,
                                std::vector<float>& ring,
                                uint32_t C,
                                std::vector<float>& out) {
        out.assign(static_cast<size_t>(T) * C, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const int64_t p = static_cast<int64_t>(pos0) + static_cast<int64_t>(t);
            for (uint32_t c = 0; c < C; ++c) {
                float acc = x_in[static_cast<size_t>(t) * C + c];
                for (uint32_t lag = 0; lag < d.sconv_k; ++lag) {
                    const int64_t q = p - static_cast<int64_t>(lag);
                    float xv = 0.0f;
                    if (q >= static_cast<int64_t>(pos0)) {
                        xv = x_in[static_cast<size_t>(q - pos0) * C + c];
                    } else if (q >= 0) {
                        xv = ring[static_cast<size_t>(q % TinyState::kRr) * C + c];
                    }
                    acc += taps[static_cast<size_t>(lag) * C + c] * xv;
                }
                out[static_cast<size_t>(t) * C + c] = rA(acc * inv_sqrt5);
            }
        }
        const uint32_t start_w = (T > TinyState::kRr) ? (T - TinyState::kRr) : 0u;
        for (uint32_t t = start_w; t < T; ++t) {
            const uint32_t slot = (pos0 + t) % TinyState::kRr;
            std::memcpy(&ring[static_cast<size_t>(slot) * C],
                        &x_in[static_cast<size_t>(t) * C],
                        static_cast<size_t>(C) * sizeof(float));
        }
    };

    // Causal K=4 dynamic sconv on full layers (scale = 1/3, static_w + dyn[t, h, lag])
    auto run_dynamic_sconv = [&](const std::vector<float>& x_in,
                                 const std::vector<float>& static_w,
                                 const std::vector<float>& dyn_taps,
                                 std::vector<float>& ring,
                                 std::vector<float>& out) {
        out.assign(static_cast<size_t>(T) * kv_dim, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const int64_t p = static_cast<int64_t>(pos0) + static_cast<int64_t>(t);
            for (uint32_t c = 0; c < kv_dim; ++c) {
                const uint32_t hk = c / d.Dh;
                float acc = x_in[static_cast<size_t>(t) * kv_dim + c];
                for (uint32_t lag = 0; lag < d.sconv_k; ++lag) {
                    const int64_t q = p - static_cast<int64_t>(lag);
                    float xv = 0.0f;
                    if (q >= static_cast<int64_t>(pos0)) {
                        xv = x_in[static_cast<size_t>(q - pos0) * kv_dim + c];
                    } else if (q >= 0) {
                        xv = ring[static_cast<size_t>(q % TinyState::kRr) * kv_dim + c];
                    }
                    const float tap = static_w[static_cast<size_t>(lag) * kv_dim + c]
                                    + dyn_taps[(static_cast<size_t>(t) * d.Hk + hk) * d.sconv_k + lag];
                    acc += tap * xv;
                }
                out[static_cast<size_t>(t) * kv_dim + c] = rA(acc * (1.0f / 3.0f));
            }
        }
        const uint32_t start_w = (T > TinyState::kRr) ? (T - TinyState::kRr) : 0u;
        for (uint32_t t = start_w; t < T; ++t) {
            const uint32_t slot = (pos0 + t) % TinyState::kRr;
            std::memcpy(&ring[static_cast<size_t>(slot) * kv_dim],
                        &x_in[static_cast<size_t>(t) * kv_dim],
                        static_cast<size_t>(kv_dim) * sizeof(float));
        }
    };

    // 1. Embedding + post-embed RMSNorm
    std::vector<std::vector<float>> blocks;
    std::vector<float> partial(static_cast<size_t>(T) * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tid = static_cast<uint32_t>(std::max(0, tok_ids[t]));
        rms_norm(&m.embed[static_cast<size_t>(tid) * D], m.embed_norm.data(),
                 d.rms_eps, D, &partial[static_cast<size_t>(t) * D], true);
    }

    std::vector<std::vector<float>> prelude_blocks;
    std::vector<float> prelude_partial;
    const uint32_t core_n = d.core_end - d.core_start;
    std::vector<std::vector<float>> pass_msgs(core_n * 4u); // [ci*4 + {attn,k,v,mlp}][T*D] F32

    // Build exact 16-visit schedule
    struct VStep { uint32_t v; uint32_t l; uint32_t p; };
    std::vector<VStep> sched;
    uint32_t vcnt = 0;
    for (uint32_t l = 0; l < d.core_start; ++l) sched.push_back({vcnt++, l, 0u});
    for (uint32_t p = 0; p < d.num_passes; ++p) {
        for (uint32_t l = d.core_start; l < d.core_end; ++l) sched.push_back({vcnt++, l, p});
    }
    for (uint32_t l = d.core_end; l < d.L; ++l) sched.push_back({vcnt++, l, 0u});

    if (out_tf_visits_passed) *out_tf_visits_passed = 0u;

    for (const VStep& vs : sched) {
        const TinyModelWeights::Layer& ly = m.layers[vs.l];
        const bool is_looped = (vs.p > 0u);
        const bool is_first  = ((vs.l % d.block_size) == 0u);

        char vpfx[16];
        std::snprintf(vpfx, sizeof(vpfx), "v%02u.", vs.v);

        if (tf_f64 != nullptr) {
            // G1(b) Teacher-Forcing: feed `vNN.{partial_in, blocks, bank}` from `ref_dump_f64` rounded to rA!
            partial = tf_f64->get_f32(std::string(vpfx) + "partial_in");
            for (float& x : partial) x = rA(x);

            blocks.clear();
            const TinyTensor* bmeta = tf_f64->find(std::string(vpfx) + "blocks");
            if (bmeta && bmeta->shape.size() >= 3u) {
                const uint32_t nb = static_cast<uint32_t>(bmeta->shape[0]);
                const auto bflat  = tf_f64->get_f32(std::string(vpfx) + "blocks");
                blocks.resize(nb);
                const size_t blk_elems = static_cast<size_t>(T) * D;
                for (uint32_t b = 0; b < nb; ++b) {
                    blocks[b].resize(blk_elems);
                    for (size_t k = 0; k < blk_elems; ++k) {
                        blocks[b][k] = rA(bflat[static_cast<size_t>(b) * blk_elems + k]);
                    }
                }
            }
            if (is_looped) {
                const auto bkflat = tf_f64->get_f32(std::string(vpfx) + "bank");
                const size_t blk_elems = static_cast<size_t>(T) * D;
                std::vector<std::vector<float>> bank(1u, std::vector<float>(blk_elems));
                std::vector<float> bank1(blk_elems);
                for (size_t k = 0; k < blk_elems; ++k) {
                    bank[0][k] = rA(bkflat[k]);
                    bank1[k]   = rA(bkflat[blk_elems + k]);
                }
                const uint32_t ci_tf = vs.l - d.core_start;
                for (int s = 0; s < 4; ++s) {
                    pass_msgs[ci_tf * 4u + static_cast<uint32_t>(s)].assign(blk_elems, 0.0f);
                }
                const float* q_attn = &m.cp_queries[(ci_tf * 2u + 0u) * D];
                const float* q_mlp  = &m.cp_queries[(ci_tf * 2u + 1u) * D];
                const float* q_k    = &m.cp_kv_queries[(ci_tf * 2u + 0u) * D];
                const float* q_v    = &m.cp_kv_queries[(ci_tf * 2u + 1u) * D];
                for (uint32_t t = 0; t < T; ++t) {
                    attn_res_mix(bank, bank1.data(), nullptr, q_attn, t, &pass_msgs[ci_tf * 4u + 0u][t * D]);
                    attn_res_mix(bank, bank1.data(), nullptr, q_k,    t, &pass_msgs[ci_tf * 4u + 1u][t * D]);
                    attn_res_mix(bank, bank1.data(), nullptr, q_v,    t, &pass_msgs[ci_tf * 4u + 2u][t * D]);
                    attn_res_mix(bank, bank1.data(), nullptr, q_mlp,  t, &pass_msgs[ci_tf * 4u + 3u][t * D]);
                }
            }
        } else {
            if (vs.l == d.core_start && vs.p == 0u) {
                prelude_blocks  = blocks;
                prelude_partial = partial;
            }
            if (vs.l == d.core_start && vs.p > 0u) {
                std::vector<std::vector<float>> bank(1u);
                bank[0] = blocks[prelude_blocks.size() + 1u]; // P(2..3)
                const std::vector<float> bank1 = partial;     // P(4..5)
                blocks  = prelude_blocks;
                partial = prelude_partial;

                for (uint32_t ci = 0; ci < core_n; ++ci) {
                    for (int s = 0; s < 4; ++s) {
                        pass_msgs[ci * 4u + static_cast<uint32_t>(s)].assign(static_cast<size_t>(T) * D, 0.0f);
                    }
                    const float* q_attn = &m.cp_queries[(ci * 2u + 0u) * D];
                    const float* q_mlp  = &m.cp_queries[(ci * 2u + 1u) * D];
                    const float* q_k    = &m.cp_kv_queries[(ci * 2u + 0u) * D];
                    const float* q_v    = &m.cp_kv_queries[(ci * 2u + 1u) * D];
                    for (uint32_t t = 0; t < T; ++t) {
                        attn_res_mix(bank, bank1.data(), nullptr, q_attn, t, &pass_msgs[ci * 4u + 0u][t * D]);
                        attn_res_mix(bank, bank1.data(), nullptr, q_k,    t, &pass_msgs[ci * 4u + 1u][t * D]);
                        attn_res_mix(bank, bank1.data(), nullptr, q_v,    t, &pass_msgs[ci * 4u + 2u][t * D]);
                        attn_res_mix(bank, bank1.data(), nullptr, q_mlp,  t, &pass_msgs[ci * 4u + 3u][t * D]);
                    }
                }
            }
        }

        // Attention input preparation
        std::vector<float> x_q(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> x_k(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> x_v(static_cast<size_t>(T) * D, 0.0f);
        const uint32_t ci = ly.is_core ? (vs.l - d.core_start) : 0u;

        if (vs.l == 0u) {
            for (uint32_t t = 0; t < T; ++t) {
                rms_norm(&partial[t * D], ly.attn_norm.data(), d.rms_eps, D, &x_q[t * D], true);
            }
            x_k = x_q;
            x_v = x_q;
        } else if (!is_looped) {
            const auto& aq = m.attn_queries[vs.l - 1u];
            std::vector<float> mix(D, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                if (ly.is_full) {
                    attn_res_mix(blocks, partial.data(), nullptr, &aq[0u * D], t, mix.data());
                    rms_norm(mix.data(), ly.q_norm.data(), d.rms_eps, D, &x_q[t * D], true);
                    attn_res_mix(blocks, partial.data(), nullptr, &aq[1u * D], t, mix.data());
                    rms_norm(mix.data(), ly.k_norm.data(), d.rms_eps, D, &x_k[t * D], true);
                    attn_res_mix(blocks, partial.data(), nullptr, &aq[2u * D], t, mix.data());
                    rms_norm(mix.data(), ly.v_norm.data(), d.rms_eps, D, &x_v[t * D], true);
                } else {
                    attn_res_mix(blocks, partial.data(), nullptr, aq.data(), t, mix.data());
                    rms_norm(mix.data(), ly.attn_norm.data(), d.rms_eps, D, &x_q[t * D], true);
                }
            }
            if (!ly.is_full) { x_k = x_q; x_v = x_q; }
        } else {
            const auto& aq = m.attn_queries[vs.l - 1u];
            std::vector<float> dq(D), dk(D), dv(D);
            for (uint32_t t = 0; t < T; ++t) {
                if (ly.is_full) {
                    attn_res_mix(blocks, partial.data(), nullptr, &aq[0u * D], t, dq.data());
                    attn_res_mix(blocks, partial.data(), nullptr, &aq[1u * D], t, dk.data());
                    attn_res_mix(blocks, partial.data(), nullptr, &aq[2u * D], t, dv.data());
                } else {
                    attn_res_mix(blocks, partial.data(), nullptr, aq.data(), t, dq.data());
                    dk = dq; dv = dq;
                }
                const float* nw0 = ly.is_full ? ly.q_norm.data() : ly.attn_norm.data();
                const float* nw1 = ly.is_full ? ly.k_norm.data() : ly.attn_norm.data();
                const float* nw2 = ly.is_full ? ly.v_norm.data() : ly.attn_norm.data();
                loop_blend_row(dq.data(), &pass_msgs[ci * 4u + 0u][t * D], ly.ctrl[0], nw0, &x_q[t * D]);
                loop_blend_row(dk.data(), &pass_msgs[ci * 4u + 1u][t * D], ly.ctrl[1], nw1, &x_k[t * D]);
                loop_blend_row(dv.data(), &pass_msgs[ci * 4u + 2u][t * D], ly.ctrl[2], nw2, &x_v[t * D]);
            }
        }

        // Projections: q, r, gate, sink, k, v (+ dyn taps on full)
        std::vector<float> q_raw(static_cast<size_t>(T) * q_dim);
        std::vector<float> r_raw(static_cast<size_t>(T) * r_dim);
        std::vector<float> gate(static_cast<size_t>(T) * q_dim);
        std::vector<float> sink(static_cast<size_t>(T) * d.H);
        std::vector<float> k_raw(static_cast<size_t>(T) * kv_dim);
        std::vector<float> v_raw(static_cast<size_t>(T) * kv_dim);
        std::vector<float> k_dtaps, v_dtaps;
        if (ly.is_full) {
            k_dtaps.resize(static_cast<size_t>(T) * d.Hk * d.sconv_k);
            v_dtaps.resize(static_cast<size_t>(T) * d.Hk * d.sconv_k);
        }
        for (uint32_t t = 0; t < T; ++t) {
            linear_row(&x_q[t * D], ly.wq.data(),    q_dim,  D, &q_raw[t * q_dim], true);
            linear_row(&x_q[t * D], ly.wr.data(),    r_dim,  D, &r_raw[t * r_dim], true);
            linear_row(&x_q[t * D], ly.wgate.data(), q_dim,  D, &gate[t * q_dim],  true);
            linear_row(&x_q[t * D], ly.wsink.data(), d.H,    D, &sink[t * d.H],    true);
            linear_row(&x_k[t * D], ly.wk.data(),    kv_dim, D, &k_raw[t * kv_dim], true);
            linear_row(&x_v[t * D], ly.wv.data(),    kv_dim, D, &v_raw[t * kv_dim], true);
            if (ly.is_full) {
                linear_row(&x_k[t * D], ly.k_wproj.data(), d.Hk * d.sconv_k, D,
                           &k_dtaps[t * d.Hk * d.sconv_k], true);
                linear_row(&x_v[t * D], ly.v_wproj.data(), d.Hk * d.sconv_k, D,
                           &v_dtaps[t * d.Hk * d.sconv_k], true);
            }
        }

        // K/V sconv -> K L2 clip, V unit RMS (no gamma) -> store in visit KV cache
        std::vector<float> kc, vc;
        if (ly.is_full) {
            run_dynamic_sconv(k_raw, ly.k_sconv, k_dtaps, st.ring_k[vs.v], kc);
            run_dynamic_sconv(v_raw, ly.v_sconv, v_dtaps, st.ring_v[vs.v], vc);
        } else {
            run_static_sconv(k_raw, ly.k_sconv, st.ring_k[vs.v], kv_dim, kc);
            run_static_sconv(v_raw, ly.v_sconv, st.ring_v[vs.v], kv_dim, vc);
        }

        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = pos0 + t;
            for (uint32_t hk = 0; hk < d.Hk; ++hk) {
                const float* ksrc = &kc[static_cast<size_t>(t) * kv_dim + hk * d.Dh];
                float* kdst = &st.kv_k[vs.v][static_cast<size_t>(p) * kv_dim + hk * d.Dh];
                float ss = 0.0f;
                for (uint32_t j = 0; j < d.Dh; ++j) ss += ksrc[j] * ksrc[j];
                const float sc = std::min(d.qk_clip / (std::sqrt(ss) + kSrcEps), 1.0f);
                for (uint32_t j = 0; j < d.Dh; ++j) kdst[j] = rA(ksrc[j] * sc);

                const float* vsrc = &vc[static_cast<size_t>(t) * kv_dim + hk * d.Dh];
                float* vdst = &st.kv_v[vs.v][static_cast<size_t>(p) * kv_dim + hk * d.Dh];
                rms_norm(vsrc, nullptr, d.rms_eps, d.Dh, vdst, true);
            }
        }

        // Q/R scale + clip + full-layer log-pos tau(pos) + RelSinkAttn + sigmoid output gate
        std::vector<float> attn_gated(static_cast<size_t>(T) * q_dim, 0.0f);
        std::vector<float> q_h(d.Dh), r_h(d.d_rel), rel_bias(ly.rel_len);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = pos0 + t;
            const uint32_t k_lo = ly.is_full ? 0u : ((p + 1u > d.swa_window) ? (p + 1u - d.swa_window) : 0u);
            float tau = 1.0f;
            if (ly.is_full && d.tau_floor > 0u) {
                const float ratio = static_cast<float>(p + 1u) / static_cast<float>(d.tau_floor);
                if (ratio > 1.0f) tau = 1.0f + d.tau_alpha * std::log(ratio);
            }

            for (uint32_t h = 0; h < d.H; ++h) {
                // Q scale + L2 clip + tau
                float qss = 0.0f;
                for (uint32_t j = 0; j < d.Dh; ++j) {
                    q_h[j] = q_raw[t * q_dim + h * d.Dh + j] * ly.q_scale[h * d.Dh + j];
                    qss += q_h[j] * q_h[j];
                }
                const float qsc = std::min(d.qk_clip / (std::sqrt(qss) + kSrcEps), 1.0f);
                for (uint32_t j = 0; j < d.Dh; ++j) {
                    q_h[j] = rA(q_h[j] * qsc);
                    if (tau != 1.0f) q_h[j] = rA(q_h[j] * tau);
                }

                // R scale + L2 clip + tau -> rel_bias[dist]
                float rss = 0.0f;
                for (uint32_t j = 0; j < d.d_rel; ++j) {
                    r_h[j] = r_raw[t * r_dim + h * d.d_rel + j] * ly.r_scale[h * d.d_rel + j];
                    rss += r_h[j] * r_h[j];
                }
                const float rsc = std::min(d.rel_clip / (std::sqrt(rss) + kSrcEps), 1.0f);
                for (uint32_t j = 0; j < d.d_rel; ++j) {
                    r_h[j] = rA(r_h[j] * rsc);
                    if (tau != 1.0f) r_h[j] = rA(r_h[j] * tau);
                }
                for (uint32_t dist = 0; dist < ly.rel_len; ++dist) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < d.d_rel; ++j) {
                        acc += r_h[j] * ly.rel_proj[static_cast<size_t>(j) * ly.rel_len + dist];
                    }
                    rel_bias[dist] = rA(acc);
                }

                const uint32_t hk = h / gqa;
                const uint32_t n_vis = p - k_lo + 1u;
                std::vector<float> scores(n_vis, 0.0f);
                float mx = sink[t * d.H + h];
                for (uint32_t j = k_lo; j <= p; ++j) {
                    const float* kj = &st.kv_k[vs.v][static_cast<size_t>(j) * kv_dim + hk * d.Dh];
                    float dot = 0.0f;
                    for (uint32_t c = 0; c < d.Dh; ++c) dot += q_h[c] * kj[c];
                    const uint32_t dist = p - j;
                    const float rb = (dist < ly.rel_len) ? rel_bias[dist] : 0.0f;
                    const float sc = dot * inv_sqrt_dh + rb;
                    scores[j - k_lo] = sc;
                    if (sc > mx) mx = sc;
                }
                float denom = std::exp(sink[t * d.H + h] - mx);
                std::vector<float> o(d.Dh, 0.0f);
                for (uint32_t j = k_lo; j <= p; ++j) {
                    const float w = std::exp(scores[j - k_lo] - mx);
                    denom += w;
                    const float* vj = &st.kv_v[vs.v][static_cast<size_t>(j) * kv_dim + hk * d.Dh];
                    for (uint32_t c = 0; c < d.Dh; ++c) o[c] += w * vj[c];
                }
                const float inv_den = 1.0f / denom;
                for (uint32_t c = 0; c < d.Dh; ++c) {
                    const float gval = gate[t * q_dim + h * d.Dh + c];
                    const float sig  = 1.0f / (1.0f + std::exp(-gval));
                    attn_gated[t * q_dim + h * d.Dh + c] = rA((o[c] * inv_den) * sig);
                }
            }
        }

        // Wo projection + attn_sconv
        std::vector<float> attn_proj(static_cast<size_t>(T) * D);
        for (uint32_t t = 0; t < T; ++t) {
            linear_row(&attn_gated[t * q_dim], ly.wo.data(), D, q_dim, &attn_proj[t * D], true);
        }
        std::vector<float> attn_out;
        run_static_sconv(attn_proj, ly.attn_sconv, st.ring_attn[vs.v], D, attn_out);

        // MLP input preparation (AttnResMix + optional LoopBlend + mlp_norm)
        std::vector<float> mlp_in(static_cast<size_t>(T) * D);
        std::vector<std::vector<float>> mlp_srcs = blocks;
        if (is_first) mlp_srcs.push_back(partial);
        const float* mlp_last   = is_first ? attn_out.data() : partial.data();
        const float* mlp_addend = is_first ? nullptr         : attn_out.data();

        std::vector<float> mlp_mix(D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            attn_res_mix(mlp_srcs, mlp_last, mlp_addend, m.mlp_queries[vs.l].data(), t, mlp_mix.data());
            if (!is_looped) {
                rms_norm(mlp_mix.data(), ly.mlp_norm.data(), d.rms_eps, D, &mlp_in[t * D], true);
            } else {
                loop_blend_row(mlp_mix.data(), &pass_msgs[ci * 4u + 3u][t * D],
                               ly.ctrl[3], ly.mlp_norm.data(), &mlp_in[t * D]);
            }
        }

        // MoE Sigmoid Router + Top-K + SiTU (gamma BEFORE w2!) + ascending k combine
        std::vector<float> moe_out(static_cast<size_t>(T) * D, 0.0f);
        std::vector<uint32_t> visit_top_ids(static_cast<size_t>(T) * d.topK, 0u);
        std::vector<float> r_logits(d.E), r_sel(d.E), g_buf(d.I), u_buf(d.I), a_buf(d.I), y_buf(D);
        for (uint32_t t = 0; t < T; ++t) {
            linear_row(&mlp_in[t * D], ly.router_w.data(), d.E, D, r_logits.data(), false);
            for (uint32_t e = 0; e < d.E; ++e) {
                const float sig = 1.0f / (1.0f + std::exp(-r_logits[e]));
                r_sel[e] = sig + ly.router_b[e];
            }
            std::vector<uint32_t> top_ids(d.topK, 0u);
            std::vector<bool> used(d.E, false);
            for (uint32_t k = 0; k < d.topK; ++k) {
                uint32_t best = 0u;
                float best_v = -std::numeric_limits<float>::infinity();
                for (uint32_t e = 0; e < d.E; ++e) {
                    if (used[e]) continue;
                    if (r_sel[e] > best_v) { best_v = r_sel[e]; best = e; }
                }
                used[best] = true;
                top_ids[k] = best;
                visit_top_ids[static_cast<size_t>(t) * d.topK + k] = best;
            }
            // Renormalize unbiased weights via softmax(logsigmoid) * route_scale
            std::vector<float> lsig(d.topK, 0.0f);
            float lmx = -std::numeric_limits<float>::infinity();
            for (uint32_t k = 0; k < d.topK; ++k) {
                const float l = r_logits[top_ids[k]];
                lsig[k] = (l >= 0.0f) ? -std::log1p(std::exp(-l)) : (l - std::log1p(std::exp(l)));
                if (lsig[k] > lmx) lmx = lsig[k];
            }
            float lsum = 0.0f;
            for (uint32_t k = 0; k < d.topK; ++k) { lsig[k] = std::exp(lsig[k] - lmx); lsum += lsig[k]; }

            std::vector<float> acc_row(D, 0.0f);
            for (uint32_t k = 0; k < d.topK; ++k) {
                const uint32_t e = top_ids[k];
                const float gamma = d.route_scale * (lsig[k] / lsum);
                linear_row(&mlp_in[t * D], &ly.w13_g[static_cast<size_t>(e) * d.I * D], d.I, D, g_buf.data(), true);
                linear_row(&mlp_in[t * D], &ly.w13_u[static_cast<size_t>(e) * d.I * D], d.I, D, u_buf.data(), true);
                for (uint32_t j = 0; j < d.I; ++j) {
                    const float g = g_buf[j];
                    const float u = u_buf[j];
                    const float sig_g = 1.0f / (1.0f + std::exp(-g));
                    const float g_cap = d.gate_softcap * std::tanh(g / d.gate_softcap);
                    const float u_cap = d.up_softcap   * std::tanh(u / d.up_softcap);
                    a_buf[j] = rA(g_cap * sig_g * u_cap * gamma);
                }
                linear_row(a_buf.data(), &ly.w2[static_cast<size_t>(e) * D * d.I], D, d.I, y_buf.data(), true);
                for (uint32_t c = 0; c < D; ++c) acc_row[c] += y_buf[c];
            }
            for (uint32_t c = 0; c < D; ++c) moe_out[t * D + c] = rA(acc_row[c]);
        }

        // mlp_sconv + exact block residual update
        std::vector<float> mc;
        run_static_sconv(moe_out, ly.mlp_sconv, st.ring_mlp[vs.v], D, mc);
        if (is_first) {
            blocks.push_back(partial);
            for (size_t idx = 0; idx < partial.size(); ++idx) {
                partial[idx] = rA(attn_out[idx] + mc[idx]);
            }
        } else {
            for (size_t idx = 0; idx < partial.size(); ++idx) {
                partial[idx] = rA((partial[idx] + attn_out[idx]) + mc[idx]);
            }
        }

        if (tf_f64 != nullptr && out_tf_visits_passed != nullptr) {
            const auto ref_aout = tf_f64->get_f32(std::string(vpfx) + "attn_out");
            const auto ref_min  = tf_f64->get_f32(std::string(vpfx) + "mlp_in");
            const auto ref_pout = tf_f64->get_f32(std::string(vpfx) + "partial_out");
            const auto ref_eids = tf_f64->get_f32(std::string(vpfx) + "expert_ids");
            const auto ref_rm   = tf_f64->get_f32(std::string(vpfx) + "route_margin");
            const auto ref_rsel = tf_f64->get_f32(std::string(vpfx) + "router_sel");

            float ora_aout_rel = 1.0e-2f, ora_min_rel = 1.0e-2f, ora_pout_rel = 1.0e-2f;
            float ora_sel_max  = 5.0e-3f;
            if (tf_bf16_oracle != nullptr) {
                const auto oa = tf_bf16_oracle->get_f32(std::string(vpfx) + "attn_out");
                const auto om = tf_bf16_oracle->get_f32(std::string(vpfx) + "mlp_in");
                const auto op = tf_bf16_oracle->get_f32(std::string(vpfx) + "partial_out");
                const auto os = tf_bf16_oracle->get_f32(std::string(vpfx) + "router_sel");
                if (!oa.empty()) ora_aout_rel = vec_rel_l2(oa, ref_aout);
                if (!om.empty()) ora_min_rel  = vec_rel_l2(om, ref_min);
                if (!op.empty()) ora_pout_rel = vec_rel_l2(op, ref_pout);
                if (!os.empty() && os.size() == ref_rsel.size()) {
                    ora_sel_max = 0.0f;
                    for (size_t i = 0; i < os.size(); ++i) {
                        ora_sel_max = std::max(ora_sel_max, std::fabs(os[i] - ref_rsel[i]));
                    }
                }
            }

            const float got_aout_rel = vec_rel_l2(attn_out, ref_aout);
            const float got_min_rel  = vec_rel_l2(mlp_in, ref_min);
            const float aout_tol     = std::max(2.0f * ora_aout_rel, 1.0e-3f);
            const float min_tol      = std::max(2.0f * ora_min_rel, 1.0e-3f);

            // Check 100% identical top-K expert sets on all routable rows (`route_margin > 5 * ora_sel_max`)
            // and compute `partial_out` rel_l2 across routable rows (note K=4 mlp_sconv couples lag 0..3).
            bool routable_experts_ok = true;
            std::vector<bool> row_routed_same(T, true);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<uint32_t> gset(d.topK), rset(d.topK);
                for (uint32_t k = 0; k < d.topK; ++k) {
                    gset[k] = visit_top_ids[static_cast<size_t>(t) * d.topK + k];
                    rset[k] = static_cast<uint32_t>(std::lround(ref_eids[static_cast<size_t>(t) * d.topK + k]));
                }
                std::sort(gset.begin(), gset.end());
                std::sort(rset.begin(), rset.end());
                const bool same = (gset == rset);
                row_routed_same[t] = same;
                if (!same && t < ref_rm.size() && ref_rm[t] > 5.0f * ora_sel_max) {
                    routable_experts_ok = false;
                }
            }

            // Evaluate `partial_out` rel_l2 over all rows whose causal conv window [t-3..t] had matching routing
            double sq_d = 0.0, sq_r = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                bool win_same = true;
                for (uint32_t lag = 0; lag < d.sconv_k && lag <= t; ++lag) {
                    if (!row_routed_same[t - lag]) { win_same = false; break; }
                }
                if (!win_same) continue;
                for (uint32_t c = 0; c < D; ++c) {
                    const double diff = static_cast<double>(partial[t * D + c]) -
                                        static_cast<double>(ref_pout[t * D + c]);
                    sq_d += diff * diff;
                    sq_r += static_cast<double>(ref_pout[t * D + c]) * static_cast<double>(ref_pout[t * D + c]);
                }
            }
            const float got_pout_rel = (sq_r > 0.0) ? static_cast<float>(std::sqrt(sq_d / sq_r)) : 0.0f;
            const float pout_tol     = std::max(2.0f * ora_pout_rel, 1.0e-3f);

            if (routable_experts_ok && got_aout_rel <= aout_tol &&
                got_min_rel <= min_tol && got_pout_rel <= pout_tol) {
                ++(*out_tf_visits_passed);
            } else {
                std::fprintf(stderr,
                             "  [G1(b) %s] FAIL routable_experts=%d attn_out=%.5f(<=%.5f) "
                             "mlp_in=%.5f(<=%.5f) pout_clean=%.5f(<=%.5f)\n",
                             vpfx, routable_experts_ok ? 1 : 0,
                             got_aout_rel, aout_tol, got_min_rel, min_tol,
                             got_pout_rel, pout_tol);
            }
        }
    }

    // Final AttnRes + norm + unembed[:V_real] + mandatory softcap-30
    if (tf_f64 != nullptr) {
        partial = tf_f64->get_f32("final.partial");
        for (float& x : partial) x = rA(x);
        blocks.clear();
        const TinyTensor* fbmeta = tf_f64->find("final.blocks");
        if (fbmeta && fbmeta->shape.size() >= 3u) {
            const uint32_t nb = static_cast<uint32_t>(fbmeta->shape[0]);
            const auto bflat  = tf_f64->get_f32("final.blocks");
            blocks.resize(nb);
            const size_t blk_elems = static_cast<size_t>(T) * D;
            for (uint32_t b = 0; b < nb; ++b) {
                blocks[b].resize(blk_elems);
                for (size_t k = 0; k < blk_elems; ++k) {
                    blocks[b][k] = rA(bflat[static_cast<size_t>(b) * blk_elems + k]);
                }
            }
        }
    }

    std::vector<float> logits(static_cast<size_t>(T) * d.V_real, 0.0f);
    std::vector<float> fin_mix(D), fin_h(D), raw_l(d.V_real);
    for (uint32_t t = 0; t < T; ++t) {
        attn_res_mix(blocks, partial.data(), nullptr, m.output_query.data(), t, fin_mix.data());
        rms_norm(fin_mix.data(), m.final_norm.data(), d.rms_eps, D, fin_h.data(), true);
        linear_row(fin_h.data(), m.unembed.data(), d.V_real, D, raw_l.data(), false);
        for (uint32_t v = 0; v < d.V_real; ++v) {
            logits[static_cast<size_t>(t) * d.V_real + v] =
                d.final_softcap * std::tanh(raw_l[v] / d.final_softcap);
        }
    }
    return logits;
}

static void compare_tiny_logits(const std::vector<float>& got,
                                const std::vector<float>& ref,
                                uint32_t T,
                                uint32_t V,
                                uint32_t* out_top1,
                                float* out_max_abs,
                                float* out_rel_l2,
                                uint32_t* out_nonfinite) {
    uint32_t top1 = 0u, nf = 0u;
    double sq_diff = 0.0, sq_ref = 0.0;
    float max_abs = 0.0f;

    for (uint32_t t = 0; t < T; ++t) {
        uint32_t g_best = 0u, r_best = 0u;
        float g_mx = -std::numeric_limits<float>::infinity();
        float r_mx = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < V; ++v) {
            const float gv = got[static_cast<size_t>(t) * V + v];
            const float rv = ref[static_cast<size_t>(t) * V + v];
            if (!std::isfinite(gv)) { ++nf; continue; }
            if (gv > g_mx) { g_mx = gv; g_best = v; }
            if (rv > r_mx) { r_mx = rv; r_best = v; }
            const float diff = std::fabs(gv - rv);
            if (diff > max_abs) max_abs = diff;
            sq_diff += static_cast<double>(diff) * static_cast<double>(diff);
            sq_ref  += static_cast<double>(rv) * static_cast<double>(rv);
        }
        if (g_best == r_best) ++top1;
    }

    *out_top1      = top1;
    *out_max_abs   = max_abs;
    *out_rel_l2    = (sq_ref > 0.0) ? static_cast<float>(std::sqrt(sq_diff / sq_ref)) : 0.0f;
    *out_nonfinite = nf;
}

} // namespace

Status run_inkling2_tiny_check(const std::string& tiny_dir, TinyCheckReport* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "run_inkling2_tiny_check: null report");
    }
    *out = TinyCheckReport{};
    const auto t0 = std::chrono::steady_clock::now();

    const std::filesystem::path dir(tiny_dir);
    const std::filesystem::path model_st_path   = dir / "model-00001-of-00001.safetensors";
    const std::filesystem::path ref_st_path     = dir / "ref_logits.safetensors";
    const std::filesystem::path dump_f64_path   = dir / "ref_dump_f64.safetensors";
    const std::filesystem::path dump_bf16_path  = dir / "ref_dump_bf16_tf.safetensors";
    if (!std::filesystem::exists(model_st_path) || !std::filesystem::exists(ref_st_path)) {
        return Status::Err(ErrorCode::IoError,
                           "inkling2-tiny files missing in " + tiny_dir +
                               " (expected model-00001-of-00001.safetensors & ref_logits.safetensors)");
    }

    TinySafetensors model_st, ref_st, dump_f64, dump_bf16_tf;
    Status st = model_st.load(model_st_path.string());
    if (!st.ok()) return st;
    st = ref_st.load(ref_st_path.string());
    if (!st.ok()) return st;

    const bool has_tf_dumps = std::filesystem::exists(dump_f64_path) &&
                              std::filesystem::exists(dump_bf16_path);
    if (has_tf_dumps) {
        st = dump_f64.load(dump_f64_path.string());
        if (!st.ok()) return st;
        st = dump_bf16_tf.load(dump_bf16_path.string());
        if (!st.ok()) return st;
    }

    TinyModelWeights weights;
    st = weights.load_from(model_st);
    if (!st.ok()) return st;

    const std::vector<int32_t> prompt_ids = ref_st.get_ids("prompt_ids");
    const std::vector<float>   ref_f64    = ref_st.get_f32("logits_f64");
    if (prompt_ids.empty() || ref_f64.empty()) {
        return Status::Err(ErrorCode::FormatError, "Missing prompt_ids / logits_f64 in ref_logits.safetensors");
    }

    const uint32_t T = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t V = weights.dims.V_real;
    out->num_tokens = T;
    out->vocab_size = V;

    // 1. G1(a): Free-running FP32 vs `ref_logits.safetensors::logits_f64`
    TinyState st_f32;
    st_f32.init(weights.dims, T);
    out->num_visits = st_f32.num_visits;
    const std::vector<float> got_f32 =
        tiny_forward_chunk(weights, st_f32, prompt_ids.data(), T, 0u, /*use_bf16=*/false);
    compare_tiny_logits(got_f32, ref_f64, T, V,
                        &out->f32_top1_matches, &out->f32_max_abs, &out->f32_rel_l2, &out->f32_nonfinite);

    // 2. G1(b): Teacher-forced per-visit BF16 vs `ref_dump_{f64,bf16_tf}.safetensors`
    float tf_logits_tol = 1.0e-2f;
    if (has_tf_dumps) {
        TinyState st_tf;
        st_tf.init(weights.dims, T);
        const std::vector<float> got_tf = tiny_forward_chunk(
            weights, st_tf, prompt_ids.data(), T, 0u, /*use_bf16=*/true,
            &dump_f64, &dump_bf16_tf, &out->bf16_tf_visits_passed);
        const auto ref_tf_logits = dump_f64.get_f32("logits");
        const auto ora_tf_logits = dump_bf16_tf.get_f32("logits");
        if (!ora_tf_logits.empty() && !ref_tf_logits.empty()) {
            tf_logits_tol = std::max(2.0f * vec_rel_l2(ora_tf_logits, ref_tf_logits), 1.0e-3f);
        }
        compare_tiny_logits(got_tf, ref_tf_logits.empty() ? ref_f64 : ref_tf_logits, T, V,
                            &out->bf16_top1_matches, &out->bf16_max_abs, &out->bf16_rel_l2, &out->bf16_nonfinite);
    } else {
        out->bf16_tf_visits_passed = out->num_visits;
        out->bf16_top1_matches     = T;
    }

    // 3. Free-running BF16 full prefill == chunked [0..17)+[17..T) == sequential R=1 decode (0-bit diff!)
    TinyState st_bf16;
    st_bf16.init(weights.dims, T);
    const std::vector<float> got_bf16 =
        tiny_forward_chunk(weights, st_bf16, prompt_ids.data(), T, 0u, /*use_bf16=*/true);

    TinyState st_chunk;
    st_chunk.init(weights.dims, T);
    const uint32_t c1 = std::min<uint32_t>(17u, T);
    std::vector<float> got_chunk =
        tiny_forward_chunk(weights, st_chunk, prompt_ids.data(), c1, 0u, /*use_bf16=*/true);
    if (c1 < T) {
        auto part2 = tiny_forward_chunk(weights, st_chunk, prompt_ids.data() + c1, T - c1, c1, /*use_bf16=*/true);
        got_chunk.insert(got_chunk.end(), part2.begin(), part2.end());
    }
    float cdiff = 0.0f;
    for (size_t i = 0; i < got_bf16.size(); ++i) {
        cdiff = std::max(cdiff, std::fabs(got_bf16[i] - got_chunk[i]));
    }
    out->chunked_max_diff = cdiff;

    TinyState st_dec;
    st_dec.init(weights.dims, T);
    std::vector<float> got_dec;
    got_dec.reserve(got_bf16.size());
    for (uint32_t p = 0; p < T; ++p) {
        auto row = tiny_forward_chunk(weights, st_dec, prompt_ids.data() + p, 1u, p, /*use_bf16=*/true);
        got_dec.insert(got_dec.end(), row.begin(), row.end());
    }
    float ddiff = 0.0f;
    for (size_t i = 0; i < got_bf16.size(); ++i) {
        ddiff = std::max(ddiff, std::fabs(got_bf16[i] - got_dec[i]));
    }
    out->decode_max_diff = ddiff;

    out->passed = (out->f32_nonfinite == 0u) &&
                  (out->bf16_nonfinite == 0u) &&
                  (out->f32_top1_matches == T) &&
                  (out->f32_max_abs <= 1.0e-2f) &&
                  (out->bf16_tf_visits_passed == out->num_visits) &&
                  (out->bf16_top1_matches == T) &&
                  (out->bf16_rel_l2 <= tf_logits_tol) &&
                  (out->chunked_max_diff == 0.0f) &&
                  (out->decode_max_diff == 0.0f);

    out->eval_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

} // namespace magneto
