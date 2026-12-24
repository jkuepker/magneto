// models/inkling2/src/registry.cpp — Unified `KernelRegistry` & `MagnetoKernelRegistry` Composition
//
// Composes Module 2a (`MoeDispatcher`: dense GEMVs, MoE NVFP4/MXFP8 SIMT union & prefill,
// exact FP8 HeadScreen, full LM head) and Module 2b (`AttnDispatcher`: embed_norm, rmsnorm,
// AttnRes/LoopBlend/sconv/router/union, wave32 GQA-3 decode/verify attention, BF16 WMMA
// prefill FlashAttention, discrete-VRAM KV ring unroll/reroll & tree compact, GPU sampler
// with mandatory softcap-30 & exact prompt_logprobs).
//
// Pure C++20 — ZERO `<hip/hip_runtime.h>` inclusion.

#include "attn_dispatch.hpp"
#include "attn_launchers.hpp"
#include "moe_dispatch.hpp"

#include "inkling_graph.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <memory>

namespace magneto {
using namespace magneto::inkling2;

// Compile-time ABI lock between `BatchSlotDescAbi` (`inkling_graph.hpp`) and `BatchSlotDesc` (`attn_dispatch.hpp`).
static_assert(sizeof(BatchSlotDescAbi) == sizeof(BatchSlotDesc), "BatchSlotDescAbi size mismatch");
static_assert(alignof(BatchSlotDescAbi) == alignof(BatchSlotDesc), "BatchSlotDescAbi alignment mismatch");
static_assert(offsetof(BatchSlotDescAbi, swa_k_ptr)          == offsetof(BatchSlotDesc, swa_k_ptr));
static_assert(offsetof(BatchSlotDescAbi, swa_v_ptr)          == offsetof(BatchSlotDesc, swa_v_ptr));
static_assert(offsetof(BatchSlotDescAbi, conv_k_ptr)         == offsetof(BatchSlotDesc, conv_k_ptr));
static_assert(offsetof(BatchSlotDescAbi, conv_v_ptr)         == offsetof(BatchSlotDesc, conv_v_ptr));
static_assert(offsetof(BatchSlotDescAbi, hot_ptr)            == offsetof(BatchSlotDesc, hot_ptr));
static_assert(offsetof(BatchSlotDescAbi, scales_k_ptr)       == offsetof(BatchSlotDesc, scales_k_ptr));
static_assert(offsetof(BatchSlotDescAbi, scales_v_ptr)       == offsetof(BatchSlotDesc, scales_v_ptr));
static_assert(offsetof(BatchSlotDescAbi, page_table_ptr)     == offsetof(BatchSlotDesc, page_table_ptr));
static_assert(offsetof(BatchSlotDescAbi, attn_conv_ring_ptr) == offsetof(BatchSlotDesc, attn_conv_ring_ptr));
static_assert(offsetof(BatchSlotDescAbi, mlp_conv_ring_ptr)  == offsetof(BatchSlotDesc, mlp_conv_ring_ptr));
static_assert(offsetof(BatchSlotDescAbi, pos)                == offsetof(BatchSlotDesc, pos));
static_assert(offsetof(BatchSlotDescAbi, ring_cap)           == offsetof(BatchSlotDesc, ring_cap));
static_assert(offsetof(BatchSlotDescAbi, page_tokens)        == offsetof(BatchSlotDesc, page_tokens));
static_assert(offsetof(BatchSlotDescAbi, pad)                == offsetof(BatchSlotDesc, pad));

namespace {

constexpr uint32_t kBatchSConvRingRows = kSConvHistory + kRingMargin; // 3 + 16 = 19
constexpr float    kBatchSConvInvSqrt5 = 0.44721359549995793f;        // 5^-0.5

#ifdef MAGNETO_ENABLE_HIP
inline uint64_t align_up_256(uint64_t v) noexcept {
    return (v + kDeviceArenaAlign - 1ULL) & ~(kDeviceArenaAlign - 1ULL);
}
#endif

uint32_t resolve_attn_max_rows(uint32_t requested_max_rows) noexcept {
    if (requested_max_rows >= 64u && requested_max_rows <= 8192u) {
        return requested_max_rows;
    }
    if (const char* env = std::getenv("MAGNETO_MAX_CHUNK_ROWS"); env && env[0] != '\0') {
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v >= 64ul && v <= 8192ul) {
            return static_cast<uint32_t>(v);
        }
    }
    return InklingGraph::kDefaultMaxChunkRows; // 4224
}

class UnifiedKernelRegistry final : public MagnetoKernelRegistry {
public:
    UnifiedKernelRegistry() = default;
    ~UnifiedKernelRegistry() override = default;

    Status init(HipDevice& device) override {
        return init_with_max_rows(device, 0u);
    }

    Status init_with_max_rows(HipDevice& device, uint32_t requested_max_rows) {
#ifdef MAGNETO_ENABLE_HIP
        device_ = &device;
#endif
        Status st = moe_.init(device);
        if (!st.ok()) return st;

        const uint32_t max_rows = resolve_attn_max_rows(requested_max_rows);
        st = attn_.init(device,
                        max_rows,
                        AttnDispatcher::kDefaultMaxVerifyRows,
                        AttnDispatcher::kDefaultMaxPlpChunk);
        if (!st.ok()) return st;

        return Status::Ok();
    }

    // ------------------------------------------------------------------------
    // Extended `MagnetoKernelRegistry` launchers (`embed_norm`, `rmsnorm`)
    // ------------------------------------------------------------------------
    void launch_embed_norm(HipStream& s,
                           const DeviceView& token_ids,
                           const DeviceView& embed_w,
                           const DeviceView& embed_norm_w,
                           const DeviceView& out_x0,
                           uint32_t num_tokens,
                           uint32_t hidden_size,
                           uint32_t vocab_size,
                           float eps,
                           const DeviceView& step_params) override {
        EmbedNormDispatch d{};
        d.token_ids    = token_ids;
        d.embed_w      = embed_w;
        d.embed_norm_w = embed_norm_w;
        d.out_x0       = out_x0;
        d.step_params  = step_params;
        d.num_tokens   = num_tokens;
        d.vocab_size   = vocab_size;
        d.hidden_size  = hidden_size;
        d.eps          = eps;
        attn_.launch_embed_norm(s, d);
    }

    void launch_rmsnorm(HipStream& s,
                        const DeviceView& x_in,
                        const DeviceView& norm_w,
                        const DeviceView& out_x,
                        uint32_t num_rows,
                        uint32_t dim,
                        float eps) override {
        RmsNormDispatch d{};
        d.x_bf16      = x_in;
        d.norm_w      = norm_w;
        d.out_bf16    = out_x;
        d.num_rows    = num_rows;
        d.hidden_size = dim;
        d.eps         = eps;
        attn_.launch_rmsnorm(s, d);
    }

    void set_moe_tree_topology(const int8_t parent[16], uint32_t num_rows) override {
        moe_.set_tree_topology(parent, num_rows);
        attn_.set_tree_topology(parent, num_rows);
    }

    void clear_moe_tree_topology() noexcept override {
        moe_.clear_tree_topology();
        attn_.clear_tree_topology();
    }

    bool supports_batched_visit_ops() const noexcept override { return true; }
    bool supports_batched_decode_graph() const noexcept override { return true; }

    // Single-launch `grid.z = B` batched multi-slot Attention Decode (`B = 1..16`).
    void launch_attn_decode_batch(HipStream& s,
                                  const AttnDecodeFusedDispatch* items,
                                  uint32_t batch_size) override {
        if (items == nullptr || batch_size == 0u) return;
        if (batch_size == 1u) {
            attn_.launch_attn_decode_fused(s, items[0]);
            return;
        }
        const bool can_batch = (batch_size <= AttnDispatcher::kMaxDecodeRows);
        if (!can_batch) {
            for (uint32_t b = 0u; b < batch_size; ++b) {
                attn_.launch_attn_decode_fused(s, items[b]);
            }
            return;
        }

        BatchSlotDesc slots[AttnDispatcher::kMaxDecodeRows]{};
        for (uint32_t b = 0u; b < batch_size; ++b) {
            const AttnDecodeFusedDispatch& it = items[b];
            slots[b].swa_k_ptr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_cache_k.dev_ptr));
            slots[b].swa_v_ptr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_cache_v.dev_ptr));
            slots[b].conv_k_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.conv_ring_k.dev_ptr));
            slots[b].conv_v_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.conv_ring_v.dev_ptr));
            slots[b].hot_ptr        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_hot_bf16.dev_ptr));
            slots[b].scales_k_ptr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_scales_k.dev_ptr));
            slots[b].scales_v_ptr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_scales_v.dev_ptr));
            slots[b].page_table_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.page_table.dev_ptr));
            slots[b].pos            = it.pos0;
            slots[b].ring_cap       = it.ring_capacity;
            slots[b].page_tokens    = it.page_tokens;
        }

        const AttnDecodeFusedDispatch& it0 = items[0];
        AttnDecodeBatchArgs ba{};
        ba.q_raw            = it0.q_raw;
        ba.r_raw            = it0.r_raw;
        ba.gate             = it0.gate;
        ba.sink             = it0.sink;
        ba.k_raw            = it0.k_raw;
        ba.v_raw            = it0.v_raw;
        ba.k_taps           = it0.k_taps;
        ba.v_taps           = it0.v_taps;
        ba.q_l2_scale       = it0.q_l2_scale;
        ba.rel_l2_scale     = it0.rel_l2_scale;
        ba.rel_proj_t       = it0.rel_proj_t;
        ba.k_sconv_w        = it0.k_sconv_w;
        ba.v_sconv_w        = it0.v_sconv_w;
        ba.out_gated        = it0.out_gated;
        ba.scratch_split_kv = it0.scratch_split_kv;
        ba.slots_host       = slots;
        ba.batch_size       = batch_size;
        ba.rows_per_slot    = std::max<uint32_t>(1u, it0.num_rows);
        ba.kv_dtype         = it0.kv_dtype;
        ba.is_full_visit    = it0.is_full_visit;
        ba.exact_rows       = it0.exact_rows;
        ba.open_verify      = it0.open_verify;
        attn_.launch_attn_decode_batch(s, ba);
    }

    // Graph-invariant single-launch `grid.z = B` batched decode attention reading `slots_dev` in VRAM.
    void launch_attn_decode_batch_dev(HipStream& s,
                                      const AttnDecodeFusedDispatch& it0,
                                      const DeviceView& slots_dev,
                                      uint32_t batch_size,
                                      uint32_t max_pos_bucket,
                                      uint32_t rows_per_slot,
                                      bool open_verify) override {
        if (!slots_dev.valid() || batch_size == 0u || batch_size > AttnDispatcher::kMaxDecodeRows) return;
        AttnDecodeBatchArgs ba{};
        ba.q_raw            = it0.q_raw;
        ba.r_raw            = it0.r_raw;
        ba.gate             = it0.gate;
        ba.sink             = it0.sink;
        ba.k_raw            = it0.k_raw;
        ba.v_raw            = it0.v_raw;
        ba.k_taps           = it0.k_taps;
        ba.v_taps           = it0.v_taps;
        ba.q_l2_scale       = it0.q_l2_scale;
        ba.rel_l2_scale     = it0.rel_l2_scale;
        ba.rel_proj_t       = it0.rel_proj_t;
        ba.k_sconv_w        = it0.k_sconv_w;
        ba.v_sconv_w        = it0.v_sconv_w;
        ba.out_gated        = it0.out_gated;
        ba.scratch_split_kv = it0.scratch_split_kv;
        ba.slots_dev        = slots_dev;
        ba.slots_host       = nullptr;
        ba.batch_size       = batch_size;
        ba.rows_per_slot    = std::max<uint32_t>(1u, rows_per_slot);
        ba.max_pos          = max_pos_bucket;
        ba.kv_dtype         = it0.kv_dtype;
        ba.is_full_visit    = it0.is_full_visit;
        ba.exact_rows       = it0.exact_rows;
        ba.open_verify      = open_verify;
        attn_.launch_attn_decode_batch(s, ba);
    }

    // Fused packed multi-request prefill attention (`N <= 16` contiguous packed sequences, 3 launches total).
    // Falls back cleanly to sequential `launch_attn_prefill` if `num_seqs == 1`, `> 16`, heterogeneous, or non-contiguous.
    void launch_attn_prefill_packed(HipStream& s,
                                    const AttnPrefillDispatch* items,
                                    uint32_t num_seqs) override {
        if (items == nullptr || num_seqs == 0u) return;
        if (num_seqs == 1u || num_seqs > AttnPrefillPackedArgs::kMaxPackedSeqs) {
            for (uint32_t i = 0u; i < num_seqs; ++i) {
                attn_.launch_attn_prefill(s, items[i]);
            }
            return;
        }

        constexpr uint64_t kQRowBytes    = static_cast<uint64_t>(kNumQHeads) * kHeadDim * sizeof(uint16_t);
        constexpr uint64_t kRRowBytes    = static_cast<uint64_t>(kNumQHeads) * kDRel * sizeof(uint16_t);
        constexpr uint64_t kSinkRowBytes = static_cast<uint64_t>(kNumQHeads) * sizeof(uint16_t);
        constexpr uint64_t kKVRowBytes   = static_cast<uint64_t>(kNumKVHeads) * kHeadDim * sizeof(uint16_t);
        constexpr uint64_t kTapRowBytes  = static_cast<uint64_t>(kNumKVHeads) * kSConvKernel * sizeof(uint16_t);

        const AttnPrefillDispatch& it0 = items[0];
        const bool has_k_taps = it0.k_taps.valid();
        const bool has_v_taps = it0.v_taps.valid();
        bool can_pack = it0.q_raw.valid() && it0.r_raw.valid() && it0.gate.valid() &&
                        it0.sink.valid() && it0.k_raw.valid() && it0.v_raw.valid() &&
                        it0.out_gated.valid();

        auto ptr_matches = [](const DeviceView& base,
                              const DeviceView& cur,
                              uint32_t tok_off,
                              uint64_t row_bytes) noexcept -> bool {
            const uintptr_t expected = reinterpret_cast<uintptr_t>(base.dev_ptr) +
                                       static_cast<uintptr_t>(static_cast<uint64_t>(tok_off) * row_bytes);
            return cur.valid() && (reinterpret_cast<uintptr_t>(cur.dev_ptr) == expected);
        };

        PackedPrefillSeqDesc descs[AttnPrefillPackedArgs::kMaxPackedSeqs]{};
        uint32_t total_tokens = 0u;

        for (uint32_t i = 0u; i < num_seqs && can_pack; ++i) {
            const AttnPrefillDispatch& it = items[i];
            if (it.kv_dtype != it0.kv_dtype ||
                it.is_full_visit != it0.is_full_visit ||
                it.use_wmma_bf16 != it0.use_wmma_bf16 ||
                it.rel_on_the_fly != it0.rel_on_the_fly ||
                it.k_taps.valid() != has_k_taps ||
                it.v_taps.valid() != has_v_taps) {
                can_pack = false;
                break;
            }
            if (!ptr_matches(it0.q_raw, it.q_raw, total_tokens, kQRowBytes) ||
                !ptr_matches(it0.r_raw, it.r_raw, total_tokens, kRRowBytes) ||
                !ptr_matches(it0.gate, it.gate, total_tokens, kQRowBytes) ||
                !ptr_matches(it0.sink, it.sink, total_tokens, kSinkRowBytes) ||
                !ptr_matches(it0.k_raw, it.k_raw, total_tokens, kKVRowBytes) ||
                !ptr_matches(it0.v_raw, it.v_raw, total_tokens, kKVRowBytes) ||
                !ptr_matches(it0.out_gated, it.out_gated, total_tokens, kQRowBytes) ||
                (has_k_taps && !ptr_matches(it0.k_taps, it.k_taps, total_tokens, kTapRowBytes)) ||
                (has_v_taps && !ptr_matches(it0.v_taps, it.v_taps, total_tokens, kTapRowBytes))) {
                can_pack = false;
                break;
            }

            PackedPrefillSeqDesc& d = descs[i];
            d.conv_ring_k_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.conv_ring_k.dev_ptr));
            d.conv_ring_v_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.conv_ring_v.dev_ptr));
            d.kv_cache_k_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_cache_k.dev_ptr));
            d.kv_cache_v_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_cache_v.dev_ptr));
            d.kv_scales_k_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_scales_k.dev_ptr));
            d.kv_scales_v_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_scales_v.dev_ptr));
            d.kv_hot_bf16_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.kv_hot_bf16.dev_ptr));
            d.page_table_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it.page_table.dev_ptr));
            d.tok_offset      = total_tokens;
            d.tok_len         = it.num_tokens;
            d.pos0            = it.pos0;
            d.ring_capacity   = it.ring_capacity;
            d.page_tokens     = it.page_tokens;
            total_tokens     += it.num_tokens;
        }

        if (!can_pack || total_tokens == 0u) {
            for (uint32_t i = 0u; i < num_seqs; ++i) {
                attn_.launch_attn_prefill(s, items[i]);
            }
            return;
        }

        const uint64_t T = static_cast<uint64_t>(total_tokens);
        AttnPrefillPackedArgs pa{};
        pa.q_raw          = DeviceView{it0.q_raw.dev_ptr, T * kQRowBytes};
        pa.r_raw          = DeviceView{it0.r_raw.dev_ptr, T * kRRowBytes};
        pa.gate           = DeviceView{it0.gate.dev_ptr, T * kQRowBytes};
        pa.sink           = DeviceView{it0.sink.dev_ptr, T * kSinkRowBytes};
        pa.k_raw          = DeviceView{it0.k_raw.dev_ptr, T * kKVRowBytes};
        pa.v_raw          = DeviceView{it0.v_raw.dev_ptr, T * kKVRowBytes};
        pa.k_taps         = has_k_taps ? DeviceView{it0.k_taps.dev_ptr, T * kTapRowBytes} : DeviceView{};
        pa.v_taps         = has_v_taps ? DeviceView{it0.v_taps.dev_ptr, T * kTapRowBytes} : DeviceView{};
        pa.q_l2_scale     = it0.q_l2_scale;
        pa.rel_l2_scale   = it0.rel_l2_scale;
        pa.rel_proj_t     = it0.rel_proj_t;
        pa.k_sconv_w      = it0.k_sconv_w;
        pa.v_sconv_w      = it0.v_sconv_w;
        pa.out_gated      = DeviceView{it0.out_gated.dev_ptr, T * kQRowBytes};
        pa.scratch        = it0.scratch;
        pa.seqs           = descs;
        pa.num_seqs       = num_seqs;
        pa.total_tokens   = total_tokens;
        pa.kv_dtype       = it0.kv_dtype;
        pa.is_full_visit  = it0.is_full_visit;
        pa.use_wmma_bf16  = it0.use_wmma_bf16;
        pa.rel_on_the_fly = it0.rel_on_the_fly;
        attn_.launch_attn_prefill_packed(s, pa);
    }

    // Single-launch `grid.z = B` batched static K=4 short-conv + optional `[4, B, D]` residual update.
    void launch_sconv_static_batch(HipStream& s,
                                   const SConvStaticBatchDispatch& p) override {
        if (p.batch_size == 0u || p.hidden_size == 0u) return;
        if (!p.slots_dev.valid() && p.slots == nullptr) return;
        const uint32_t B = std::min(p.batch_size, AttnDispatcher::kMaxDecodeRows);

        SconvStaticBatchArgs sa{};
        sa.x_bf16                   = p.x_bf16;
        sa.sconv_w                  = p.sconv_w;
        sa.out_bf16                 = p.out_bf16;
        sa.attn_out_bf16            = p.attn_out_bf16;
        sa.blocks_bf16              = p.blocks_bf16;
        sa.partial_bf16             = p.partial_bf16;
        sa.batch_size               = B;
        sa.rows_per_slot            = std::max<uint32_t>(1u, p.rows_per_slot);
        sa.channels                 = p.hidden_size;
        sa.ring_rows                = kBatchSConvRingRows;
        sa.num_blocks               = p.num_blocks;
        sa.blocks_slot_stride_elems = 0ULL;
        sa.write_ring               = true;
        sa.update_residual          = p.update_residual;
        sa.is_block_first           = p.is_block_first;
        sa.open_verify              = p.open_verify;
        sa.cscale                   = kBatchSConvInvSqrt5;

        BatchSlotDesc slots[AttnDispatcher::kMaxDecodeRows]{};
        if (p.slots_dev.valid()) {
            sa.slots_dev    = p.slots_dev;
            sa.slots_host   = nullptr;
            sa.use_mlp_ring = p.use_mlp_ring;
        } else {
            for (uint32_t b = 0u; b < B; ++b) {
                slots[b].attn_conv_ring_ptr =
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.slots[b].conv_ring.dev_ptr));
                slots[b].pos = p.slots[b].pos;
            }
            sa.slots_host   = slots;
            sa.use_mlp_ring = false;
        }
        attn_.launch_sconv_static_batch(s, sa);
    }

    // Per-sequence static K=4 causal short-conv (+ optional residual update) for packed prefill.
    void launch_sconv_static_seq(HipStream& s,
                                 const SConvStaticSeqDispatch& p) override {
#ifdef MAGNETO_ENABLE_HIP
        if (p.num_rows == 0u || p.hidden_size == 0u) return;
        void* st = s.native_handle();
        const uint32_t T = p.num_rows;
        const bool in_kernel_ring = (T <= kRingMargin);
        const uint32_t res_flag = p.update_residual ? (p.is_block_first ? 4u : 8u) : 0u;
        k_attn::hip_launch_sconv_static(
            st,
            p.x_bf16.dev_ptr, p.sconv_w.dev_ptr, p.conv_ring.dev_ptr,
            p.out_bf16.dev_ptr,
            p.attn_out_bf16.dev_ptr, p.blocks_bf16.dev_ptr, p.partial_bf16.dev_ptr,
            nullptr,
            T, p.hidden_size, kBatchSConvRingRows, p.pos0, p.num_blocks,
            (in_kernel_ring ? 1u : 0u) | res_flag, kBatchSConvInvSqrt5,
            nullptr);
        if (!in_kernel_ring && p.conv_ring.valid()) {
            k_attn::hip_launch_sconv_ring_write(
                st, p.x_bf16.dev_ptr, p.conv_ring.dev_ptr,
                nullptr, T, p.hidden_size, kBatchSConvRingRows, p.pos0);
        }
#else
        (void)s;
        (void)p;
#endif
    }

    // Single-batch MLP AttnResMix + LoopBlend + 64-CU Router Top-8 + optional Option-A UnionTable (`num_rows = T`).
    void launch_mlp_mix_route_batched(HipStream& s,
                                      const MlpMixRouteBatchedDispatch& p) override {
#ifdef MAGNETO_ENABLE_HIP
        const uint32_t T = p.num_rows;
        const uint32_t D = p.hidden_size;
        if (T == 0u || D == 0u) return;
        void* st = s.native_handle();

        uint64_t ws_off = 0ULL;
        auto carve = [&](uint64_t bytes) -> DeviceView {
            const uint64_t aligned = align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign));
            if (!p.scratch_ws.valid() || ws_off + aligned > p.scratch_ws.size) return DeviceView{};
            DeviceView v = p.scratch_ws.slice(ws_off, bytes);
            ws_off += aligned;
            return v;
        };

        const uint32_t base_flags = p.is_block_first ? 4u : 1u;
        if (!p.looped_pass) {
            k_attn::hip_launch_attnres_mix(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, p.attn_conv.dev_ptr,
                p.mlp_query.dev_ptr,
                p.mlp_norm_w.dev_ptr, nullptr, nullptr,
                p.out_mlp_in.dev_ptr, nullptr, nullptr,
                nullptr, nullptr,
                T, D, p.num_blocks, /*Q=*/1u,
                base_flags | 2u,
                kRmsNormEps, kSrcEps);
        } else {
            const uint64_t dest_b    = static_cast<uint64_t>(T) * D * sizeof(float);
            const uint64_t pair_b    = static_cast<uint64_t>(T) * (2ULL * D) * sizeof(uint16_t);
            const uint64_t h_b       = static_cast<uint64_t>(T) * kGateRank * sizeof(uint16_t);
            const uint64_t part_ss_b = static_cast<uint64_t>(T) * 64ULL * sizeof(float);
            const uint64_t total_b   = align_up_256(std::max<uint64_t>(dest_b, kDeviceArenaAlign)) +
                                       align_up_256(std::max<uint64_t>(pair_b, kDeviceArenaAlign)) +
                                       align_up_256(std::max<uint64_t>(h_b, kDeviceArenaAlign)) +
                                       align_up_256(std::max<uint64_t>(part_ss_b, kDeviceArenaAlign));

            DeviceView dest_ws{};
            if (p.scratch_ws.valid() && total_b <= p.scratch_ws.size) {
                dest_ws = carve(dest_b);
            } else if (p.scratch_ws2.valid() && dest_b <= p.scratch_ws2.size) {
                dest_ws = p.scratch_ws2.slice(0ULL, dest_b);
            } else {
                dest_ws = carve(dest_b);
            }
            const DeviceView pair_ws    = carve(pair_b);
            const DeviceView h_ws       = carve(h_b);
            const DeviceView part_ss_ws = carve(part_ss_b);

            k_attn::hip_launch_attnres_mix_pair(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, p.attn_conv.dev_ptr,
                p.mlp_query.dev_ptr, p.msg_mlp.dev_ptr,
                dest_ws.dev_ptr, pair_ws.dev_ptr, nullptr,
                T, D, p.num_blocks, /*Q=*/1u, /*S_pair=*/1u,
                base_flags, kSrcEps);

            // Phase 6: Use hipBLASLt WMMA for packed prefill (`T = 4140`) & batched DFlash2
            // (`T >= 17, !exact_rows`) instead of falling back to slow SIMT LoopBlend!
            bool blended_via_blaslt = false;
            if (!p.exact_rows && T >= 17u && device_ != nullptr &&
                dest_ws.valid() && pair_ws.valid() && h_ws.valid() && p.scratch_ws2.valid()) {
                const uint64_t dest_al = align_up_256(std::max<uint64_t>(dest_b, kDeviceArenaAlign));
                DeviceView gn_ws{};
                if (dest_ws.dev_ptr != p.scratch_ws2.dev_ptr && dest_b <= p.scratch_ws2.size) {
                    gn_ws = p.scratch_ws2.slice(0ULL, dest_b);
                } else if (dest_ws.dev_ptr == p.scratch_ws2.dev_ptr && dest_al + dest_b <= p.scratch_ws2.size) {
                    gn_ws = p.scratch_ws2.slice(dest_al, dest_b);
                }
                const uint64_t deq_need = static_cast<uint64_t>(kGateRank) * (2ULL * D) * sizeof(uint16_t);
                const DeviceView deq_ws = carve(deq_need);
                if (gn_ws.valid() &&
                    run_blaslt_gemm_bf16(s, pair_ws, p.ctrl_down, kGateRank, 2u * D, h_ws, T, deq_ws)) {
                    // `pair_ws` (`T * 2*D * 2` == `T * D * 4`) is now dead -> reuse as `fg_ws`!
                    const DeviceView fg_ws = pair_ws;
                    run_loop_blend_gf_norm_fast(
                        s, dest_ws, p.msg_mlp, h_ws,
                        p.ctrl_gain, p.ctrl_forget, p.mlp_norm_w, p.out_mlp_in,
                        T, D, gn_ws, fg_ws, deq_ws);
                    blended_via_blaslt = true;
                }
            }

            if (!blended_via_blaslt) {
                k_attn::LoopBlendBatchArgs ba{};
                ba.dest_f32       = dest_ws.dev_ptr;
                ba.msgs_f32       = p.msg_mlp.dev_ptr;
                ba.pair_bf16      = pair_ws.dev_ptr;
                ba.h_bf16         = h_ws.dev_ptr;
                ba.y_f32          = pair_ws.dev_ptr; // Strictly non-overlapping phase alias!
                ba.part_ss_f32    = part_ss_ws.dev_ptr;
                ba.ctrl_down[0]   = k_attn::to_qw_args(p.ctrl_down);
                ba.ctrl_gain[0]   = k_attn::to_qw_args(p.ctrl_gain);
                ba.ctrl_forget[0] = k_attn::to_qw_args(p.ctrl_forget);
                ba.norm_w[0]      = p.mlp_norm_w.dev_ptr;
                ba.out_x[0]       = p.out_mlp_in.dev_ptr;
                ba.num_rows       = T;
                ba.hidden_size    = D;
                ba.gate_rank      = kGateRank;
                ba.S              = 1u;
                ba.Sd             = 1u;
                ba.eps            = kRmsNormEps;
                k_attn::hip_launch_loop_blend_batched(st, ba);
            }
        }

        // LoopBlend intermediates are dead once `out_mlp_in` is written -> reuse `scratch_ws[0..]` safely!
        const uint64_t router_b = static_cast<uint64_t>(T) * 256ULL * sizeof(float);
        const DeviceView router_logits_ws =
            (p.scratch_ws.valid() && router_b <= p.scratch_ws.size)
                ? p.scratch_ws.slice(0ULL, router_b)
                : DeviceView{};
        const bool build_union = (T <= AttnDispatcher::kMaxDecodeRows) &&
                                 (p.out_union_table.valid() || p.out_u_count.valid());
        bool routed_via_blaslt = false;
        if (!p.exact_rows && !build_union && T >= 32u && device_ != nullptr &&
            router_logits_ws.valid() && p.out_mlp_in.valid() && p.router_w.valid()) {
            const uint64_t logits_b = static_cast<uint64_t>(T) * kNumExperts * sizeof(float);
            const DeviceView logits_v = router_logits_ws.slice(0ULL, logits_b);
            if (device_->blaslt().gemm_bf16_to_f32(
                    s, p.out_mlp_in, p.router_w, logits_v,
                    T, kNumExperts, D,
                    /*trans_a=*/false, /*trans_b=*/true,
                    1.0f, 0.0f).ok()) {
                k_attn::hip_launch_router_select_only(
                    st,
                    logits_v.dev_ptr, p.router_bias.dev_ptr,
                    p.out_expert_ids.dev_ptr, p.out_expert_wts.dev_ptr,
                    T, kNumExperts, kTopKExperts, kRouteScale);
                routed_via_blaslt = true;
            }
        }
        if (!routed_via_blaslt) {
            k_attn::hip_launch_router_top8_fast(
                st,
                p.out_mlp_in.dev_ptr, p.router_w.dev_ptr, p.router_bias.dev_ptr,
                router_logits_ws.dev_ptr,
                p.out_expert_ids.dev_ptr, p.out_expert_wts.dev_ptr,
                build_union ? p.out_union_table.dev_ptr : nullptr,
                build_union ? p.out_u_count.dev_ptr : nullptr,
                T, D, kNumExperts, kTopKExperts, kRouteScale);
        }
#else
        (void)s;
        (void)p;
#endif
    }

    // Single-batch next-visit AttnResMix + LoopBlend (`num_rows = T`) or final v48 norm -> `h_final`.
    void launch_next_visit_mix_batched(HipStream& s,
                                       const NextVisitMixBatchedDispatch& p) override {
#ifdef MAGNETO_ENABLE_HIP
        const uint32_t T = p.num_rows;
        const uint32_t D = p.hidden_size;
        if (T == 0u || D == 0u || !p.next_attn_q.valid()) return;
        void* st = s.native_handle();

        const uint32_t Q        = (!p.is_final_visit && p.next_is_full) ? 3u : 1u;
        const uint32_t tap_flag = (p.export_tap && p.out_tap.valid()) ? 16u : 0u;

        if (!p.next_is_looped || p.is_final_visit) {
            k_attn::hip_launch_attnres_mix(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
                p.next_attn_q.dev_ptr,
                p.next_norm_w[0].dev_ptr, p.next_norm_w[1].dev_ptr, p.next_norm_w[2].dev_ptr,
                p.out_x_q.dev_ptr, p.out_x_k.dev_ptr, p.out_x_v.dev_ptr,
                nullptr, p.out_tap.dev_ptr,
                T, D, p.next_blocks, Q,
                2u | tap_flag,
                kRmsNormEps, kSrcEps);

            if (Q == 1u && !p.is_final_visit) {
                const uint64_t n_elems = static_cast<uint64_t>(T) * D;
                if (p.out_x_k.valid() && p.out_x_k.dev_ptr != p.out_x_q.dev_ptr) {
                    k_attn::hip_launch_copy_bf16(st, p.out_x_q.dev_ptr, p.out_x_k.dev_ptr, n_elems);
                }
                if (p.out_x_v.valid() && p.out_x_v.dev_ptr != p.out_x_q.dev_ptr) {
                    k_attn::hip_launch_copy_bf16(st, p.out_x_q.dev_ptr, p.out_x_v.dev_ptr, n_elems);
                }
            }
            return;
        }

        const uint64_t dest_b    = static_cast<uint64_t>(Q) * T * D * sizeof(float);
        const uint64_t pair3_b   = 3ULL * T * (2ULL * D) * sizeof(uint16_t);
        const uint64_t h3_b      = 3ULL * T * kGateRank * sizeof(uint16_t);
        const uint64_t part3_b   = 3ULL * T * 64ULL * sizeof(float);
        const uint64_t need_all3 = align_up_256(std::max<uint64_t>(dest_b, kDeviceArenaAlign)) +
                                   align_up_256(std::max<uint64_t>(pair3_b, kDeviceArenaAlign)) +
                                   align_up_256(std::max<uint64_t>(h3_b, kDeviceArenaAlign)) +
                                   align_up_256(std::max<uint64_t>(part3_b, kDeviceArenaAlign));

        const DeviceView outs[3] = {p.out_x_q, p.out_x_k, p.out_x_v};

        if (p.scratch_ws.valid() && need_all3 <= p.scratch_ws.size) {
            // Fast 1-shot fused AttnRes+Pair + 3-stream batched LoopBlend (all B<=16 decode & T<=850 prefill).
            uint64_t ws_off = 0ULL;
            auto carve = [&](uint64_t bytes) -> DeviceView {
                const uint64_t aligned = align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign));
                DeviceView v = p.scratch_ws.slice(ws_off, bytes);
                ws_off += aligned;
                return v;
            };

            const DeviceView dest_ws    = carve(dest_b);
            const DeviceView pair_ws    = carve(pair3_b);
            const DeviceView h_ws       = carve(h3_b);
            const DeviceView part_ss_ws = carve(part3_b);

            k_attn::hip_launch_attnres_mix_pair(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
                p.next_attn_q.dev_ptr, p.next_msgs_qkv.dev_ptr,
                dest_ws.dev_ptr, pair_ws.dev_ptr, p.out_tap.dev_ptr,
                T, D, p.next_blocks, Q, /*S_pair=*/3u,
                tap_flag, kSrcEps);

            // Phase 6: hipBLASLt WMMA LoopBlend for batched DFlash2 / small packed prefill (`T >= 17, !exact_rows`).
            if (!p.exact_rows && T >= 17u && device_ != nullptr && p.scratch_ws2.valid()) {
                const uint64_t f32_sb  = static_cast<uint64_t>(T) * D * sizeof(float);
                const uint64_t pair_sb = static_cast<uint64_t>(T) * (2ULL * D) * sizeof(uint16_t);
                const uint64_t h_sb    = static_cast<uint64_t>(T) * kGateRank * sizeof(uint16_t);
                const uint64_t f32_al  = align_up_256(std::max<uint64_t>(f32_sb, kDeviceArenaAlign));
                if (f32_al + f32_sb <= p.scratch_ws2.size) {
                    const DeviceView gn_ws  = p.scratch_ws2.slice(0ULL, f32_sb);
                    const DeviceView fg_ws  = p.scratch_ws2.slice(f32_al, f32_sb);
                    const uint64_t deq_need = static_cast<uint64_t>(kGateRank) * (2ULL * D) * sizeof(uint16_t);
                    DeviceView deq_ws{};
                    if (2ULL * f32_al + deq_need <= p.scratch_ws2.size) {
                        deq_ws = p.scratch_ws2.slice(2ULL * f32_al, deq_need);
                    } else if (ws_off + deq_need <= p.scratch_ws.size) {
                        deq_ws = p.scratch_ws.slice(ws_off, deq_need);
                    }
                    bool ok_down_all = true;
                    for (uint32_t si = 0u; si < 3u; ++si) {
                        if (!outs[si].valid()) continue;
                        const DeviceView pair_s = pair_ws.slice(si * pair_sb, pair_sb);
                        const DeviceView h_s    = h_ws.slice(si * h_sb, h_sb);
                        if (!run_blaslt_gemm_bf16(s, pair_s, p.ctrl_down[si], kGateRank, 2u * D, h_s, T, deq_ws)) {
                            ok_down_all = false;
                            break;
                        }
                    }
                    if (ok_down_all) {
                        for (uint32_t si = 0u; si < 3u; ++si) {
                            if (!outs[si].valid()) continue;
                            const uint32_t   ds     = (Q == 1u) ? 0u : si;
                            const DeviceView dest_s = dest_ws.slice(static_cast<uint64_t>(ds) * f32_sb, f32_sb);
                            const DeviceView msg_s  = p.next_msgs_qkv.slice(static_cast<uint64_t>(si) * f32_sb, f32_sb);
                            const DeviceView h_s    = h_ws.slice(si * h_sb, h_sb);
                            const DeviceView nw_s   = p.next_norm_w[si].valid() ? p.next_norm_w[si] : p.next_norm_w[0];
                            run_loop_blend_gf_norm_fast(
                                s, dest_s, msg_s, h_s,
                                p.ctrl_gain[si], p.ctrl_forget[si], nw_s, outs[si],
                                T, D, gn_ws, fg_ws, deq_ws);
                        }
                        return;
                    }
                }
            }

            k_attn::LoopBlendBatchArgs ba{};
            ba.dest_f32    = dest_ws.dev_ptr;
            ba.msgs_f32    = p.next_msgs_qkv.dev_ptr;
            ba.pair_bf16   = pair_ws.dev_ptr;
            ba.h_bf16      = h_ws.dev_ptr;
            ba.y_f32       = pair_ws.dev_ptr;
            ba.part_ss_f32 = part_ss_ws.dev_ptr;
            ba.num_rows    = T;
            ba.hidden_size = D;
            ba.gate_rank   = kGateRank;
            ba.S           = 3u;
            ba.Sd          = Q;
            ba.eps         = kRmsNormEps;
            for (uint32_t si = 0u; si < 3u; ++si) {
                ba.ctrl_down[si]   = k_attn::to_qw_args(p.ctrl_down[si]);
                ba.ctrl_gain[si]   = k_attn::to_qw_args(p.ctrl_gain[si]);
                ba.ctrl_forget[si] = k_attn::to_qw_args(p.ctrl_forget[si]);
                ba.norm_w[si]      = (p.next_norm_w[si].valid() ? p.next_norm_w[si] : p.next_norm_w[0]).dev_ptr;
                ba.out_x[si]       = outs[si].dev_ptr;
            }
            k_attn::hip_launch_loop_blend_batched(st, ba);
            return;
        }

        // Large packed prefill fallback (`T <= 2048`): place `dest_ws` in `scratch_ws2` (dead `scratch_moe_mid_`,
        // 72 MiB >= 54 MiB) and stream the 3 Q/K/V LoopBlend channels sequentially in `scratch_ws` (19.7 MiB <= 48 MiB).
        const DeviceView dest_ws = (p.scratch_ws2.valid() && dest_b <= p.scratch_ws2.size)
                                       ? p.scratch_ws2.slice(0ULL, dest_b)
                                       : p.scratch_ws.slice(0ULL, std::min(dest_b, p.scratch_ws.size));
        k_attn::hip_launch_attnres_mix(
            st,
            p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
            p.next_attn_q.dev_ptr,
            nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            dest_ws.dev_ptr, p.out_tap.dev_ptr,
            T, D, p.next_blocks, Q,
            tap_flag, kRmsNormEps, kSrcEps);

        uint64_t ws_off = (dest_ws.dev_ptr == p.scratch_ws.dev_ptr)
                              ? align_up_256(std::max<uint64_t>(dest_b, kDeviceArenaAlign))
                              : 0ULL;
        auto carve1 = [&](uint64_t bytes) -> DeviceView {
            const uint64_t aligned = align_up_256(std::max<uint64_t>(bytes, kDeviceArenaAlign));
            if (!p.scratch_ws.valid() || ws_off + aligned > p.scratch_ws.size) return DeviceView{};
            DeviceView v = p.scratch_ws.slice(ws_off, bytes);
            ws_off += aligned;
            return v;
        };

        const uint64_t pair1_b  = static_cast<uint64_t>(T) * (2ULL * D) * sizeof(uint16_t);
        const uint64_t h1_b     = static_cast<uint64_t>(T) * kGateRank * sizeof(uint16_t);
        const uint64_t part1_b  = static_cast<uint64_t>(T) * 64ULL * sizeof(float);
        const DeviceView pair_ws    = carve1(pair1_b);
        const DeviceView h_ws       = carve1(h1_b);
        const DeviceView part_ss_ws = carve1(part1_b);
        const uint64_t deq1_b       = static_cast<uint64_t>(kGateRank) * (2ULL * D) * sizeof(uint16_t);
        const DeviceView deq_ws     = carve1(deq1_b);
        const uint64_t stream_f32_b = static_cast<uint64_t>(T) * D * sizeof(float);
        const uint64_t dest_al      = align_up_256(std::max<uint64_t>(dest_b, kDeviceArenaAlign));
        const DeviceView gn_ws      = (dest_ws.dev_ptr == p.scratch_ws2.dev_ptr &&
                                       dest_al + stream_f32_b <= p.scratch_ws2.size)
                                          ? p.scratch_ws2.slice(dest_al, stream_f32_b)
                                          : DeviceView{};

        for (uint32_t si = 0u; si < 3u; ++si) {
            if (!outs[si].valid()) continue;
            const uint32_t   ds      = (Q == 1u) ? 0u : si;
            const DeviceView dest_si = dest_ws.slice(static_cast<uint64_t>(ds) * stream_f32_b, stream_f32_b);
            const DeviceView msg_si  = p.next_msgs_qkv.slice(static_cast<uint64_t>(si) * stream_f32_b, stream_f32_b);

            k_attn::hip_launch_loop_blend_pair(
                st, dest_si.dev_ptr, msg_si.dev_ptr, pair_ws.dev_ptr,
                T, D, /*S=*/1u, /*Sd=*/1u, kSrcEps);

            // Phase 6: Run packed prefill (`T <= 4224`) LoopBlend through hipBLASLt WMMA (`gn_ws` in
            // spare `scratch_ws2`, `fg_ws` aliasing dead `pair_ws`) instead of slow SIMT!
            if (!p.exact_rows && T >= 17u && device_ != nullptr && gn_ws.valid() &&
                pair_ws.valid() && h_ws.valid() &&
                run_blaslt_gemm_bf16(s, pair_ws, p.ctrl_down[si], kGateRank, 2u * D, h_ws, T, deq_ws)) {
                const DeviceView fg_ws = pair_ws; // `pair_ws` (`T * 2*D * 2 == T * D * 4`) is dead!
                const DeviceView nw_si = p.next_norm_w[si].valid() ? p.next_norm_w[si] : p.next_norm_w[0];
                run_loop_blend_gf_norm_fast(
                    s, dest_si, msg_si, h_ws,
                    p.ctrl_gain[si], p.ctrl_forget[si], nw_si, outs[si],
                    T, D, gn_ws, fg_ws, deq_ws);
                continue;
            }

            k_attn::LoopBlendBatchArgs ba{};
            ba.dest_f32       = dest_si.dev_ptr;
            ba.msgs_f32       = msg_si.dev_ptr;
            ba.pair_bf16      = pair_ws.dev_ptr;
            ba.h_bf16         = h_ws.dev_ptr;
            ba.y_f32          = pair_ws.dev_ptr;
            ba.part_ss_f32    = part_ss_ws.dev_ptr;
            ba.ctrl_down[0]   = k_attn::to_qw_args(p.ctrl_down[si]);
            ba.ctrl_gain[0]   = k_attn::to_qw_args(p.ctrl_gain[si]);
            ba.ctrl_forget[0] = k_attn::to_qw_args(p.ctrl_forget[si]);
            ba.norm_w[0]      = (p.next_norm_w[si].valid() ? p.next_norm_w[si] : p.next_norm_w[0]).dev_ptr;
            ba.out_x[0]       = outs[si].dev_ptr;
            ba.num_rows       = T;
            ba.hidden_size    = D;
            ba.gate_rank      = kGateRank;
            ba.S              = 1u;
            ba.Sd             = 1u;
            ba.eps            = kRmsNormEps;
            k_attn::hip_launch_loop_blend_batched(st, ba);
        }
#else
        (void)s;
        (void)p;
#endif
    }

    // ------------------------------------------------------------------------
    // Module 2a (`MoeDispatcher`): Dense projections, MoE, HeadScreen, LM head
    // ------------------------------------------------------------------------
    void launch_in_proj(HipStream& s, const InProjDispatch& p) override {
        moe_.launch_in_proj(s, p);
    }

    void launch_wo_proj(HipStream& s, const WoProjDispatch& p) override {
        moe_.launch_wo_proj(s, p);
    }

    void launch_moe(HipStream& s, const MoeExpertDispatch& p) override {
        moe_.launch_moe(s, p);
    }

    void launch_moe_fused_tail(HipStream& s, const MoeFusedTailDispatch& p) override {
        moe_.launch_moe_fused_tail(s, p);
    }

    void launch_head_screen_greedy(HipStream& s, const HeadScreenDispatch& p) override {
        moe_.launch_head_screen_greedy(s, p);
    }

    void launch_lm_head_full(HipStream& s, const LmHeadFullDispatch& p) override {
        moe_.launch_lm_head_full(s, p);
    }

    // Phase 7: Startup GPU-built exact NVFP4 multi-row HeadScreen (`R = 1..16`)
    Status build_nvfp4_head_screen(HipStream& s, const QuantWeightView& unembed) override {
        return moe_.build_nvfp4_head_screen(s, unembed);
    }

    bool has_nvfp4_head_screen() const noexcept override {
        return moe_.has_nvfp4_head_screen();
    }

    void launch_head_screen_nvfp4_multi(HipStream& s,
                                        const DeviceView& hidden,
                                        const QuantWeightView& unembed_exact,
                                        const DeviceView& out_argmax_ids,
                                        const DeviceView& out_max_logits,
                                        uint32_t num_rows,
                                        bool ignore_eos,
                                        int32_t eos_token_id) override {
        moe_.launch_head_screen_nvfp4_multi(
            s, hidden, unembed_exact, out_argmax_ids, out_max_logits, num_rows, ignore_eos, eos_token_id);
    }

    void launch_sample_batch_greedy(HipStream& s,
                                    const DeviceView& logits,
                                    const DeviceView& out_feedback_slots,
                                    uint32_t batch_size,
                                    uint32_t vocab_size,
                                    uint32_t ignore_eos_bits) override {
        attn_.launch_sample_batch_greedy(s, logits, out_feedback_slots, batch_size, vocab_size, ignore_eos_bits);
    }

    void launch_verify_from_argmax_ids(HipStream& s,
                                       const DeviceView& argmax_ids,
                                       const DeviceView& draft_ids,
                                       const DeviceView& step_params,
                                       const DeviceView& out_feedback_dev,
                                       uint32_t num_rows,
                                       bool ignore_eos,
                                       int32_t eos_token_id) override {
        attn_.launch_verify_from_argmax_ids(
            s, argmax_ids, draft_ids, step_params, out_feedback_dev, num_rows, ignore_eos, eos_token_id);
    }

    void launch_copy_bf16(HipStream& s,
                          const DeviceView& src_bf16,
                          const DeviceView& dst_bf16,
                          uint64_t num_elems) override {
#ifdef MAGNETO_ENABLE_HIP
        if (num_elems == 0u) return;
        k_attn::hip_launch_copy_bf16(s.native_handle(), src_bf16.dev_ptr, dst_bf16.dev_ptr, num_elems);
#else
        if (num_elems > 0u) {
            const uint64_t bytes = num_elems * sizeof(uint16_t);
            (void)s.copy_d2d_async(src_bf16.slice(0, bytes), dst_bf16.slice(0, bytes), bytes);
        }
#endif
    }

    // ------------------------------------------------------------------------
    // Module 2b (`AttnDispatcher`): AttnRes, LoopBlend, Attention, KV, Sampler
    // ------------------------------------------------------------------------
    void launch_visit_prep_inproj(HipStream& s, const VisitPrepInProjDispatch& p) override {
#ifdef MAGNETO_ENABLE_HIP
        // Phase 7: For batched decode `B = 8..16` (`!exact_rows`), run AttnRes+LoopBlend
        // and dispatch `in_proj` via `MoeDispatcher` so `v18` & `v30` unlock `BM=16` WMMA
        // instead of falling back to slow SIMT `AttnDispatcher::launch_in_proj`!
        if (!p.is_layer0 && !p.in_proj.exact_rows &&
            p.in_proj.num_rows >= 8u && p.in_proj.num_rows <= AttnDispatcher::kMaxDecodeRows &&
            p.in_proj.x_q.valid() && p.in_proj.scratch_deq.valid()) {
            NextVisitMixBatchedDispatch nm{};
            nm.blocks         = p.blocks;
            nm.partial        = p.partial;
            nm.next_attn_q    = p.attn_q;
            nm.next_msgs_qkv  = p.msgs_qkv;
            for (uint32_t c = 0u; c < 3u; ++c) {
                nm.ctrl_down[c]   = p.ctrl_down[c];
                nm.ctrl_gain[c]   = p.ctrl_gain[c];
                nm.ctrl_forget[c] = p.ctrl_forget[c];
                nm.next_norm_w[c] = p.norm_w[c];
            }
            nm.out_x_q        = p.in_proj.x_q;
            nm.out_x_k        = p.in_proj.x_k.valid() ? p.in_proj.x_k : p.in_proj.x_q;
            nm.out_x_v        = p.in_proj.x_v.valid() ? p.in_proj.x_v : p.in_proj.x_q;
            nm.out_tap        = p.out_tap;
            nm.scratch_ws     = p.in_proj.scratch_deq;
            nm.next_blocks    = p.num_blocks;
            nm.num_rows       = p.in_proj.num_rows;
            nm.hidden_size    = kHiddenSize;
            nm.next_is_full   = p.in_proj.is_full_layer;
            nm.next_is_looped = p.looped_pass;
            nm.is_final_visit = false;
            nm.export_tap     = p.export_tap;
            nm.exact_rows     = false;
            launch_next_visit_mix_batched(s, nm);
            moe_.launch_in_proj(s, p.in_proj);
            return;
        }
#endif
        attn_.launch_visit_prep_inproj(s, p);
    }

    void launch_attn_decode_fused(HipStream& s, const AttnDecodeFusedDispatch& p) override {
        attn_.launch_attn_decode_fused(s, p);
    }

    void launch_attn_prefill(HipStream& s, const AttnPrefillDispatch& p) override {
        attn_.launch_attn_prefill(s, p);
    }

    void launch_wo_postnorm_route(HipStream& s, const WoPostNormRouteDispatch& p) override {
        attn_.launch_wo_postnorm_route(s, p);
    }

    void launch_loop_msg_pre(HipStream& s, const LoopMsgPreDispatch& p) override {
        attn_.launch_loop_msg_pre(s, p);
    }

    void launch_mix_route_fused(HipStream& s, const MixRouteFusedDispatch& p) override {
        attn_.launch_mix_route_fused(s, p);
    }

    void launch_conv_next_mix_fused(HipStream& s, const ConvNextMixFusedDispatch& p) override {
        attn_.launch_conv_next_mix_fused(s, p);
    }

    void launch_kv_ring_unroll(HipStream& s, const KvRingSnapshotDispatch& p) override {
        attn_.launch_kv_ring_unroll(s, p);
    }

    void launch_kv_ring_reroll(HipStream& s, const KvRingSnapshotDispatch& p) override {
        attn_.launch_kv_ring_reroll(s, p);
    }

    void launch_kv_tree_compact(HipStream& s, const KvTreeCompactDispatch& p) override {
        attn_.launch_kv_tree_compact(s, p);
    }

    // ------------------------------------------------------------------------
    // Phase 3 QAT DFlash2 hooks (safe no-op / k=0 in Phase 2 bring-up)
    // ------------------------------------------------------------------------
    void launch_dflash_ingest(HipStream& s, const DFlashIngestDispatch& p) override {
        (void)s;
        (void)p;
    }

    void launch_dflash_draft(HipStream& s, const DFlashDraftDispatch& p) override {
        if (p.out_draft_k.valid() && p.out_draft_k.size >= sizeof(uint32_t)) {
            (void)s.memset_async(p.out_draft_k.slice(0, sizeof(uint32_t)), 0u, sizeof(uint32_t));
        }
    }

    void launch_sample_or_verify(HipStream& s, const SamplerDispatch& p) override {
        attn_.launch_sample_or_verify(s, p);
    }

    void launch_prompt_logprobs(HipStream& s, const PromptLogprobsTopKDispatch& p) override {
        attn_.launch_prompt_logprobs(s, p);
    }

private:
#ifdef MAGNETO_ENABLE_HIP
    bool run_blaslt_gemm_bf16(HipStream& s,
                              const DeviceView& x_bf16,
                              const QuantWeightView& w,
                              uint32_t out_rows,
                              uint32_t in_cols,
                              const DeviceView& out_bf16,
                              uint32_t num_rows,
                              const DeviceView& deq_ws) {
        if (!device_ || !x_bf16.valid() || !w.data.valid() || !out_bf16.valid()) return false;
        DeviceView b_mat{};
        if (w.quant_kind == QuantKind::None) {
            b_mat = w.data;
        } else {
            const uint64_t need = static_cast<uint64_t>(out_rows) * in_cols * sizeof(uint16_t);
            if (!deq_ws.valid() || deq_ws.size < need) return false;
            k_attn::hip_launch_dequant_weight_bf16(
                s.native_handle(), k_attn::to_qw_args(w), deq_ws.dev_ptr, 0u, out_rows);
            b_mat = deq_ws.slice(0ULL, need);
        }
        return device_->blaslt().gemm_bf16_to_bf16(
            s, x_bf16, b_mat, out_bf16,
            num_rows, out_rows, in_cols,
            /*trans_a=*/false, /*trans_b=*/true,
            1.0f, 0.0f).ok();
    }

    bool run_blaslt_gemm_f32(HipStream& s,
                             const DeviceView& x_bf16,
                             const QuantWeightView& w,
                             uint32_t out_rows,
                             uint32_t in_cols,
                             const DeviceView& out_f32,
                             uint32_t num_rows,
                             const DeviceView& deq_ws) {
        if (!device_ || !x_bf16.valid() || !w.data.valid() || !out_f32.valid()) return false;
        DeviceView b_mat{};
        if (w.quant_kind == QuantKind::None) {
            b_mat = w.data;
        } else {
            const uint64_t need = static_cast<uint64_t>(out_rows) * in_cols * sizeof(uint16_t);
            if (!deq_ws.valid() || deq_ws.size < need) return false;
            k_attn::hip_launch_dequant_weight_bf16(
                s.native_handle(), k_attn::to_qw_args(w), deq_ws.dev_ptr, 0u, out_rows);
            b_mat = deq_ws.slice(0ULL, need);
        }
        return device_->blaslt().gemm_bf16_to_f32(
            s, x_bf16, b_mat, out_f32,
            num_rows, out_rows, in_cols,
            /*trans_a=*/false, /*trans_b=*/true,
            1.0f, 0.0f).ok();
    }

    void run_loop_blend_gf_norm_fast(HipStream& s,
                                     const DeviceView& dest_f32,
                                     const DeviceView& msg_f32,
                                     const DeviceView& h_bf16,
                                     const QuantWeightView& ctrl_gain,
                                     const QuantWeightView& ctrl_forget,
                                     const DeviceView& norm_w,
                                     const DeviceView& out_x,
                                     uint32_t T,
                                     uint32_t D,
                                     const DeviceView& gn_ws,
                                     const DeviceView& fg_ws,
                                     const DeviceView& deq_ws) {
        void* st = s.native_handle();
        // Phase 7: Use fused 1-launch `hip_launch_loop_blend_gf_wmma_norm` (matches
        // `AttnDispatcher::run_loop_blend`, eliminating 2 hipBLASLt F32 GEMMs + 75 MB DRAM traffic
        // per looped stream in packed prefill and v18/v30 loop-restart prefill!).
        constexpr uint64_t kWgBytes   = static_cast<uint64_t>(kHiddenSize) * kGateRank * sizeof(uint16_t);
        constexpr uint64_t kWgAligned = (kWgBytes + kDeviceArenaAlign - 1ULL) & ~(kDeviceArenaAlign - 1ULL);
        const bool need_deq_g = (ctrl_gain.quant_kind != QuantKind::None);
        const bool need_deq_f = (ctrl_forget.quant_kind != QuantKind::None);
        const uint64_t deq_need = (need_deq_g ? kWgAligned : 0ULL) + (need_deq_f ? kWgBytes : 0ULL);
        const bool wmma_ok = (D == kHiddenSize) && (T >= 16u) &&
                             ctrl_gain.data.valid() && ctrl_forget.data.valid() &&
                             (ctrl_gain.rows == kHiddenSize) && (ctrl_gain.cols == kGateRank) &&
                             (ctrl_forget.rows == kHiddenSize) && (ctrl_forget.cols == kGateRank) &&
                             gn_ws.valid() &&
                             (deq_need == 0ULL || (deq_ws.valid() && deq_ws.size >= deq_need));
        if (wmma_ok) {
            const void* wg_ptr = ctrl_gain.data.dev_ptr;
            const void* wf_ptr = ctrl_forget.data.dev_ptr;
            if (need_deq_g) {
                const DeviceView g_buf = deq_ws.slice(0ULL, kWgBytes);
                k_attn::hip_launch_dequant_weight_bf16(
                    st, k_attn::to_qw_args(ctrl_gain), g_buf.dev_ptr, 0u, kHiddenSize);
                wg_ptr = g_buf.dev_ptr;
            }
            if (need_deq_f) {
                const DeviceView f_buf = deq_ws.slice(need_deq_g ? kWgAligned : 0ULL, kWgBytes);
                k_attn::hip_launch_dequant_weight_bf16(
                    st, k_attn::to_qw_args(ctrl_forget), f_buf.dev_ptr, 0u, kHiddenSize);
                wf_ptr = f_buf.dev_ptr;
            }
            k_attn::hip_launch_loop_blend_gf_wmma_norm(
                st, dest_f32.dev_ptr, msg_f32.dev_ptr, h_bf16.dev_ptr,
                wg_ptr, wf_ptr, norm_w.dev_ptr, gn_ws.dev_ptr, out_x.dev_ptr,
                T, kHiddenSize, 0u, 1u, kRmsNormEps);
            return;
        }

        const bool ok_gn = run_blaslt_gemm_f32(s, h_bf16, ctrl_gain, D, kGateRank, gn_ws, T, deq_ws);
        const bool ok_fg = ok_gn &&
                           run_blaslt_gemm_f32(s, h_bf16, ctrl_forget, D, kGateRank, fg_ws, T, deq_ws);
        if (ok_fg) {
            k_attn::hip_launch_loop_blend_apply_f32_gf_norm(
                st, dest_f32.dev_ptr, msg_f32.dev_ptr, gn_ws.dev_ptr, fg_ws.dev_ptr,
                norm_w.dev_ptr, out_x.dev_ptr,
                T, D, 0u, 1u, kRmsNormEps);
        } else {
            k_attn::hip_launch_loop_blend_gf_norm(
                st, dest_f32.dev_ptr, msg_f32.dev_ptr, h_bf16.dev_ptr,
                k_attn::to_qw_args(ctrl_gain), k_attn::to_qw_args(ctrl_forget),
                norm_w.dev_ptr, out_x.dev_ptr,
                T, D, kGateRank, 0u, 1u, kRmsNormEps);
        }
    }

    HipDevice*     device_ = nullptr;
#endif

    MoeDispatcher  moe_;
    AttnDispatcher attn_;
};

} // namespace

Status create_kernel_registry(HipDevice& device,
                              uint32_t max_chunk_rows,
                              std::unique_ptr<KernelRegistry>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "create_kernel_registry: null out pointer");
    }
    auto reg = std::make_unique<UnifiedKernelRegistry>();
    Status st = reg->init_with_max_rows(device, max_chunk_rows);
    if (!st.ok()) return st;
    *out = std::move(reg);
    return Status::Ok();
}

Status create_kernel_registry(HipDevice& device, std::unique_ptr<KernelRegistry>* out) {
    return create_kernel_registry(device, 0u, out);
}

} // namespace magneto
