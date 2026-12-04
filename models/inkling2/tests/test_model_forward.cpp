// tests/test_model_forward.cpp — Gate G1 (`inkling2-tiny`), 48-Visit Discrete-VRAM Graph,
// Fixed-Address `StepParams` + `HipGraphCache`, `UnifiedKernelRegistry` & Live `Engine` Smoke Suite.
//
// CTest label: `gpu` (runs on a ROCm/HIP GPU host or container).
// Set `MAGNETO_ALLOW_NO_GPU=1` to run the CPU-only portions (`AdaptiveSpecState`, `SuffixAutomaton`,
// Gate G1 `inkling2-tiny`) inside a CPU-only container without `/dev/kfd`.

#include "magneto/engine.hpp"
#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/model.hpp"
#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"
#include "inkling2/register_model.hpp"

#include "../../../core/cache/blake3.hpp"
#include "inkling_graph.hpp"
#include "model_config.hpp"
#include "weights_vram.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::inkling2;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";       \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

std::string make_temp_dir(const char* tag) {
    std::string tmpl = "/tmp/magneto_model_fwd_" + std::string(tag) + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    if (!res) return "/tmp";
    return std::string(res);
}

// ============================================================================
// Synthetic `.dynamo` v1 Bundle Writer for Discrete-VRAM 48-Visit Graph Tests
// ============================================================================
struct SynthTensor {
    std::string          name;
    DType                dtype      = DType::BF16;
    QuantKind            quant_kind = QuantKind::None;
    uint8_t              ndim       = 1;
    uint16_t             group_size = 0;
    uint64_t             shape[4]   = {0, 0, 0, 0};
    std::vector<uint8_t> data;
    std::vector<uint8_t> aux;
    float                scalar_scale = 1.0f;
};

bool write_synthetic_bundle(const std::string& path,
                            WeightTier wtier,
                            uint32_t flags,
                            const DynamoModelDims& dims) {
    std::vector<SynthTensor> list;
    auto add_t = [&](const std::string& name, DType dt, QuantKind qk, uint64_t bytes,
                     uint64_t aux_bytes = 0, uint64_t r = 16, uint64_t c = 16, float sscale = 1.0f) {
        SynthTensor st{};
        st.name         = name;
        st.dtype        = dt;
        st.quant_kind   = qk;
        st.ndim         = (c > 0) ? 2 : 1;
        st.shape[0]     = r;
        st.shape[1]     = c;
        st.scalar_scale = sscale;
        st.data.resize(static_cast<size_t>(bytes), static_cast<uint8_t>((list.size() * 31u + 7u) & 0xFFu));
        if (aux_bytes > 0) st.aux.resize(static_cast<size_t>(aux_bytes), 0x3Cu);
        list.push_back(std::move(st));
    };

    const bool is_p12    = (wtier == WeightTier::P12);
    const QuantKind dqk  = is_p12 ? QuantKind::P12_Lossless : QuantKind::None;
    const DType dense_dt = is_p12 ? DType::P12_CODES : DType::BF16;
    const uint64_t kd    = is_p12 ? (3ULL * dims.hidden_size / 2ULL) : dims.hidden_size;
    const uint64_t kq    = is_p12 ? (3ULL * kQDim / 2ULL) : kQDim;

    add_t("embed.weight", DType::BF16, QuantKind::None, 256, 0, dims.vocab_size_real, dims.hidden_size);
    add_t("embed_norm.weight", DType::BF16, QuantKind::None, 128, 0, dims.hidden_size, 0);
    add_t("norm.weight", DType::BF16, QuantKind::None, 128, 0, dims.hidden_size, 0);
    add_t("unembed.weight", dense_dt, dqk, 256, is_p12 ? 128 : 0, dims.vocab_size_real, kd);

    if (flags & kFlagHasHeadScreen) {
        add_t("unembed.screen_fp8", DType::FP8_E4M3, QuantKind::FP8_HeadScreen, 256);
        add_t("unembed.screen_scale", DType::F32, QuantKind::None, 128);
        add_t("unembed.screen_err_l2", DType::F32, QuantKind::None, 128);
    }

    for (uint32_t i = 0; i + 1u < dims.num_layers; ++i) {
        add_t("attn_res.attn_queries." + std::to_string(i), DType::F32, QuantKind::None, 128);
    }
    for (uint32_t i = 0; i < dims.num_layers; ++i) {
        add_t("attn_res.mlp_queries." + std::to_string(i), DType::F32, QuantKind::None, 128);
    }
    add_t("attn_res.output_query", DType::F32, QuantKind::None, 128);

    for (uint32_t l = 0; l < dims.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const bool is_full = (((dims.local_layer_mask >> l) & 1u) == 0u);
        const bool is_core = (l >= dims.core_start && l < dims.core_end);

        add_t(p + "attn.in_proj.weight", dense_dt, dqk, 256, is_p12 ? 128 : 0,
              is_full ? kInProjGlobalRows : kInProjLocalRows, kd);
        add_t(p + "attn.wo_ud.weight", dense_dt, dqk, 256, is_p12 ? 128 : 0, dims.hidden_size, kq);
        add_t(p + "attn.q_l2_clip", DType::BF16, QuantKind::None, 128);
        add_t(p + "attn.rel_l2_clip", DType::BF16, QuantKind::None, 128);
        add_t(p + "attn.rel_proj_t", DType::BF16, QuantKind::None, 128);

        if (is_full) {
            add_t(p + "attn.q_norm", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.k_norm", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.v_norm", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.k_sconv_static", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.v_sconv_static", DType::BF16, QuantKind::None, 128);
        } else {
            add_t(p + "attn.norm", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.k_sconv", DType::BF16, QuantKind::None, 128);
            add_t(p + "attn.v_sconv", DType::BF16, QuantKind::None, 128);
        }
        add_t(p + "attn_sconv", DType::BF16, QuantKind::None, 128);
        add_t(p + "mlp_sconv", DType::BF16, QuantKind::None, 128);
        add_t(p + "mlp_norm", DType::BF16, QuantKind::None, 128);

        if (is_core) {
            const uint64_t msg_bytes = 4ULL * dims.hidden_size * sizeof(float);
            add_t(p + "loop_msg_queries", DType::F32, QuantKind::None, msg_bytes, 0, 4, dims.hidden_size);
            static constexpr const char* kCtrl[4] = {"attn", "k", "v", "mlp"};
            for (int c = 0; c < 4; ++c) {
                const std::string cp = p + "ctrl." + kCtrl[c] + ".";
                add_t(cp + "down",   DType::BF16, QuantKind::None, 256, 0, 16, 16);
                add_t(cp + "gain",   DType::BF16, QuantKind::None, 256, 0, 16, 16);
                add_t(cp + "forget", DType::BF16, QuantKind::None, 256, 0, 16, 16);
            }
        }

        add_t(p + "mlp.router.weight", DType::BF16, QuantKind::None, 128);
        add_t(p + "mlp.router.bias",   DType::F32,  QuantKind::None, 128);
        const bool is_nv    = ((dims.nvfp4_layer_mask >> l) & 1u) != 0u;
        const QuantKind mqk = is_nv ? QuantKind::NVFP4_G16 : QuantKind::MXFP8_G32;
        add_t(p + "mlp.w13.weight", is_nv ? DType::FP4_E2M1_PACKED : DType::FP8_E4M3, mqk, 256);
        add_t(p + "mlp.w13.scale",  is_nv ? DType::FP8_E4M3 : DType::UE8M0, QuantKind::None, 128);
        add_t(p + "mlp.w2.weight",  is_nv ? DType::FP4_E2M1_PACKED : DType::FP8_E4M3, mqk, 256);
        add_t(p + "mlp.w2.scale",   is_nv ? DType::FP8_E4M3 : DType::UE8M0, QuantKind::None, 128);
        if (is_nv) {
            add_t(p + "mlp.w13.amax", DType::F32, QuantKind::None, 128, 0, 128, 0, 2688.0f);
            add_t(p + "mlp.w2.amax",  DType::F32, QuantKind::None, 128, 0, 128, 0, 2688.0f);
        }
    }

    std::vector<DynamoTensorDesc> descs(list.size());
    std::vector<uint8_t> data_slab;
    uint64_t cur_off = 0;

    for (size_t i = 0; i < list.size(); ++i) {
        const auto& st = list[i];
        auto& td = descs[i];
        std::memset(&td, 0, sizeof(td));
        std::strncpy(td.name, st.name.c_str(), kDynamoNameMax - 1);
        td.dtype        = static_cast<uint16_t>(st.dtype);
        td.quant_kind   = static_cast<uint16_t>(st.quant_kind);
        td.ndim         = st.ndim;
        td.group_size   = st.group_size;
        for (int j = 0; j < 4; ++j) td.shape[j] = st.shape[j];
        td.scalar_scale = st.scalar_scale;

        cur_off = align_up(cur_off, kDynamoTensorAlign);
        td.data_offset    = cur_off;
        td.byte_length    = st.data.size();
        td.checksum_xxh64 = model_detail::xxh64_hash(st.data.data(), st.data.size(), 0);
        data_slab.resize(static_cast<size_t>(cur_off + st.data.size()), 0);
        if (!st.data.empty()) {
            std::memcpy(data_slab.data() + cur_off, st.data.data(), st.data.size());
        }
        cur_off += st.data.size();

        if (!st.aux.empty()) {
            cur_off = align_up(cur_off, kDynamoTensorAlign);
            td.aux_offset = cur_off;
            td.aux_bytes  = st.aux.size();
            data_slab.resize(static_cast<size_t>(cur_off + st.aux.size()), 0);
            std::memcpy(data_slab.data() + cur_off, st.aux.data(), st.aux.size());
            cur_off += st.aux.size();
        }
    }

    const uint64_t data_bytes_aligned =
        std::max<uint64_t>(kDynamoPageAlign, align_up(data_slab.size(), kDynamoPageAlign));
    data_slab.resize(static_cast<size_t>(data_bytes_aligned), 0);

    const uint64_t table_off = kDynamoHeaderBytes;
    const uint64_t table_len = static_cast<uint64_t>(descs.size()) * sizeof(DynamoTensorDesc);
    const uint64_t data_off  = align_up(table_off + table_len, kDynamoPageAlign);

    DynamoHeader hdr{};
    std::memcpy(hdr.magic, kDynamoMagic, sizeof(kDynamoMagic));
    hdr.format_version   = kDynamoFormatVersion;
    hdr.header_size      = kDynamoHeaderBytes;
    hdr.weight_tier      = static_cast<uint8_t>(wtier);
    hdr.draft_tier       = static_cast<uint8_t>(DraftWeightTier::BF16);
    hdr.flags            = flags;
    hdr.num_tensors      = static_cast<uint32_t>(descs.size());
    hdr.tensor_desc_size = sizeof(DynamoTensorDesc);
    hdr.table_offset     = table_off;
    hdr.table_bytes      = table_len;
    hdr.data_offset      = data_off;
    hdr.data_bytes       = data_bytes_aligned;
    hdr.total_file_bytes = data_off + data_bytes_aligned;
    hdr.dims             = dims;
    const Hash256 fp = cache::blake3_hash(descs.data(), static_cast<size_t>(table_len));
    std::memcpy(hdr.model_fp_blake3, fp.data(), 32);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(descs.data()), static_cast<std::streamsize>(table_len));
    const uint64_t cur_file_pos = table_off + table_len;
    if (data_off > cur_file_pos) {
        std::vector<char> pad(static_cast<size_t>(data_off - cur_file_pos), 0);
        ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }
    ofs.write(reinterpret_cast<const char*>(data_slab.data()), static_cast<std::streamsize>(data_slab.size()));
    return ofs.good();
}

// ============================================================================
// Discrete-VRAM Recording Mock `MagnetoKernelRegistry` (ZERO host_ptr access!)
// ============================================================================
class RecordingKernelRegistry final : public MagnetoKernelRegistry {
public:
    explicit RecordingKernelRegistry(HipDevice& dev) : dev_(dev) {}

    Status init(HipDevice&) override {
        Status st = dev_.alloc_pinned(64ULL * sizeof(TokenFeedbackSlot) + 64, &stage_fb_);
        if (!st.ok()) return st;
        st = dev_.alloc_pinned(64ULL * sizeof(int32_t), &stage_hs_);
        if (!st.ok()) return st;
        st = dev_.alloc_pinned(64ULL * 65ULL * sizeof(int32_t), &stage_ids_);
        if (!st.ok()) return st;
        st = dev_.alloc_pinned(64ULL * 65ULL * sizeof(float), &stage_lps_);
        if (!st.ok()) return st;
        return Status::Ok();
    }

    void set_head_screen_mock_token(int32_t tok) {
        next_greedy_token = tok;
        if (stage_hs_.valid()) {
            *stage_hs_.view().as<int32_t>() = tok;
        }
    }

    void launch_embed_norm(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&,
                           const DeviceView&, uint32_t, uint32_t, uint32_t, float,
                           const DeviceView& sp) override {
        ++embed_norm_calls;
        if (sp.valid()) ++graph_step_param_calls;
    }

    void launch_rmsnorm(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&,
                        uint32_t, uint32_t, float) override {
        ++rmsnorm_calls;
    }

    void set_moe_tree_topology(const int8_t[16], uint32_t num_rows) override {
        ++tree_topology_set_calls;
        last_tree_rows = num_rows;
    }

    void clear_moe_tree_topology() noexcept override {
        ++tree_topology_clear_calls;
    }

    bool supports_batched_visit_ops() const noexcept override { return true; }
    bool supports_batched_decode_graph() const noexcept override { return enable_batch_graph; }

    void launch_attn_decode_batch(HipStream& s,
                                  const AttnDecodeFusedDispatch* items,
                                  uint32_t batch_size) override {
        ++attn_decode_batch_calls;
        for (uint32_t b = 0; b < batch_size; ++b) {
            launch_attn_decode_fused(s, items[b]);
        }
    }

    void launch_attn_decode_batch_dev(HipStream&,
                                      const AttnDecodeFusedDispatch&,
                                      const DeviceView&,
                                      uint32_t batch_size,
                                      uint32_t,
                                      uint32_t rows_per_slot,
                                      bool) override {
        ++attn_decode_batch_dev_calls;
        max_attn_batch_dev     = std::max(max_attn_batch_dev, batch_size);
        max_attn_rows_per_slot = std::max(max_attn_rows_per_slot, rows_per_slot);
    }

    void launch_attn_prefill_packed(HipStream& s,
                                    const AttnPrefillDispatch* items,
                                    uint32_t num_seqs) override {
        ++attn_prefill_packed_calls;
        attn_prefill_packed_seqs += num_seqs;
        last_packed_end_pos_.resize(num_seqs);
        for (uint32_t i = 0; i < num_seqs; ++i) {
            last_packed_end_pos_[i] = items[i].pos0 + items[i].num_tokens - 1u;
            launch_attn_prefill(s, items[i]);
        }
    }

    void launch_sconv_static_batch(HipStream&, const SConvStaticBatchDispatch& p) override {
        ++sconv_batch_calls;
        if (p.slots_dev.valid()) ++sconv_batch_dev_calls;
        if (p.batch_size >= 2u) max_sconv_batch = std::max(max_sconv_batch, p.batch_size);
    }

    void launch_sconv_static_seq(HipStream&, const SConvStaticSeqDispatch& p) override {
        ++sconv_seq_calls;
        total_sconv_seq_tokens += p.num_rows;
    }

    void launch_mlp_mix_route_batched(HipStream&, const MlpMixRouteBatchedDispatch& p) override {
        ++mlp_mix_route_batch_calls;
        if (p.out_union_table.valid() && p.out_u_count.valid()) ++union_route_calls;
    }

    void launch_next_visit_mix_batched(HipStream&, const NextVisitMixBatchedDispatch& p) override {
        ++next_visit_mix_batch_calls;
        if (p.is_final_visit) ++final_visit_calls;
    }

    void launch_in_proj(HipStream&, const InProjDispatch& p) override {
        ++in_proj_calls;
        if (p.exact_rows) ++in_proj_exact_true_calls; else ++in_proj_exact_false_calls;
        if (p.num_rows >= 2u) ++in_proj_batch_calls;
        max_in_proj_rows = std::max(max_in_proj_rows, p.num_rows);
    }
    void launch_wo_proj(HipStream&, const WoProjDispatch& p) override {
        ++wo_proj_calls;
        if (p.exact_rows) ++wo_proj_exact_true_calls; else ++wo_proj_exact_false_calls;
        if (p.num_rows >= 2u) ++wo_proj_batch_calls;
        max_wo_proj_rows = std::max(max_wo_proj_rows, p.num_rows);
    }
    void launch_moe(HipStream&, const MoeExpertDispatch& p) override {
        ++moe_calls;
        if (p.exact_rows) ++moe_exact_true_calls; else ++moe_exact_false_calls;
        if (p.use_wmma_bf16) ++moe_wmma_bf16_calls;
        if (p.num_rows >= 2u) ++moe_batch_calls;
        max_moe_rows = std::max(max_moe_rows, p.num_rows);
    }

    void launch_moe_fused_tail(HipStream&, const MoeFusedTailDispatch& p) override {
        ++moe_fused_tail_calls;
        if (p.num_rows >= 2u) ++moe_fused_tail_batch_calls;
        if (p.union_table.valid() && p.d_u_count.valid()) ++union_abi_calls;
    }

    void launch_head_screen_greedy(HipStream& s, const HeadScreenDispatch& p) override {
        ++head_screen_calls;
        if (p.out_token_id.valid() && p.out_token_id.size >= sizeof(int32_t)) {
            auto* ptr = stage_hs_.view().as<int32_t>();
            ptr[0] = next_greedy_token;
            (void)s.upload_async(stage_hs_.view(0, sizeof(int32_t)),
                                 p.out_token_id.slice(0, sizeof(int32_t)),
                                 sizeof(int32_t));
        }
    }

    Status build_nvfp4_head_screen(HipStream&, const QuantWeightView&) override {
        ++build_nvfp4_hs_calls;
        nvfp4_hs_built = allow_nvfp4_hs;
        return Status::Ok();
    }

    bool has_nvfp4_head_screen() const noexcept override {
        return nvfp4_hs_built;
    }

    void launch_head_screen_nvfp4_multi(HipStream& s,
                                        const DeviceView&,
                                        const QuantWeightView&,
                                        const DeviceView& out_argmax_ids,
                                        const DeviceView&,
                                        uint32_t num_rows,
                                        bool ignore_eos,
                                        int32_t eos_token_id) override {
        ++nvfp4_hs_calls;
        last_nvfp4_hs_rows       = num_rows;
        last_nvfp4_hs_ignore_eos = ignore_eos;
        if (out_argmax_ids.valid() && num_rows > 0u && num_rows <= 64u) {
            auto* ptr = stage_hs_.view().as<int32_t>();
            const int32_t tok = (ignore_eos && next_greedy_token == eos_token_id)
                                    ? next_fallback_token
                                    : next_greedy_token;
            for (uint32_t r = 0u; r < num_rows; ++r) ptr[r] = tok;
            const uint64_t bytes = static_cast<uint64_t>(num_rows) * sizeof(int32_t);
            (void)s.upload_async(stage_hs_.view(0, bytes), out_argmax_ids.slice(0, bytes), bytes);
        }
    }

    void launch_sample_batch_greedy(HipStream& s,
                                    const DeviceView&,
                                    const DeviceView& out_feedback_slots,
                                    uint32_t batch_size,
                                    uint32_t,
                                    uint32_t ignore_eos_bits) override {
        ++batch_greedy_calls;
        last_batch_greedy_b        = batch_size;
        last_batch_greedy_ign_bits = ignore_eos_bits;
        if (!out_feedback_slots.valid() || batch_size == 0u || batch_size > 32u) return;
        auto* fbs = stage_fb_.view().as<TokenFeedbackSlot>();
        for (uint32_t b = 0u; b < batch_size; ++b) {
            TokenFeedbackSlot fb{};
            fb.flags = 2u;
            const int32_t base_tok = (pos_dependent_tokens && b < last_packed_end_pos_.size())
                                         ? static_cast<int32_t>(1000u + last_packed_end_pos_[b])
                                         : next_greedy_token;
            const bool ign = ((ignore_eos_bits >> b) & 1u) != 0u;
            fb.token_ids[0] = (ign && base_tok == kTokEos) ? next_fallback_token : base_tok;
            fb.num_emitted  = 1u;
            fbs[b]          = fb;
        }
        const uint64_t bytes = static_cast<uint64_t>(batch_size) * sizeof(TokenFeedbackSlot);
        (void)s.upload_async(stage_fb_.view(0, bytes), out_feedback_slots.slice(0, bytes), bytes);
    }

    void launch_verify_from_argmax_ids(HipStream& s,
                                       const DeviceView&,
                                       const DeviceView&,
                                       const DeviceView& step_params,
                                       const DeviceView& out_feedback_dev,
                                       uint32_t num_rows,
                                       bool ignore_eos,
                                       int32_t eos_token_id) override {
        ++verify_from_argmax_calls;
        last_verify_argmax_rows = num_rows;
        last_verify_argmax_sp   = step_params.valid();
        if (!out_feedback_dev.valid()) return;
        TokenFeedbackSlot fb{};
        fb.flags = 2u;
        if (num_rows > 1u) {
            const uint32_t acc = std::min<uint32_t>(mock_verify_accept, num_rows - 1u);
            for (uint32_t i = 0u; i < acc; ++i) fb.token_ids[i] = static_cast<int32_t>(500u + i);
            fb.token_ids[acc] = next_bonus_token;
            fb.num_emitted    = acc + 1u;
        } else {
            fb.token_ids[0] = (ignore_eos && next_greedy_token == eos_token_id)
                                  ? next_fallback_token
                                  : next_greedy_token;
            fb.num_emitted  = 1u;
        }
        // Use dedicated high slots (60..62) so HipGraph prewarm captures for Decode (R=1)
        // and VerifyChain (R>1) never clobber each other's baked pinned H2D source!
        const uint32_t slot_idx = (num_rows > 1u) ? 62u : (ignore_eos ? 61u : 60u);
        const uint64_t fb_off   = static_cast<uint64_t>(slot_idx) * sizeof(TokenFeedbackSlot);
        std::memcpy(static_cast<uint8_t*>(stage_fb_.host_ptr()) + fb_off, &fb, sizeof(fb));
        (void)s.upload_async(stage_fb_.view(fb_off, sizeof(fb)),
                             out_feedback_dev.slice(0, sizeof(fb)),
                             sizeof(fb));
    }

    void launch_copy_bf16(HipStream&, const DeviceView&, const DeviceView&, uint64_t) override {
        ++copy_bf16_calls;
    }

    void launch_lm_head_full(HipStream&, const LmHeadFullDispatch& p) override {
        ++lm_head_calls;
        if (p.exact_rows) ++lm_head_exact_true_calls; else ++lm_head_exact_false_calls;
        if (p.num_rows >= 2u) ++lm_head_batch_calls;
        max_lm_head_rows = std::max(max_lm_head_rows, p.num_rows);
    }

    void launch_visit_prep_inproj(HipStream&, const VisitPrepInProjDispatch& p) override {
        ++visit_prep_calls;
        if (p.in_proj.exact_rows) ++visit_prep_exact_true_calls; else ++visit_prep_exact_false_calls;
        if (p.in_proj.num_rows >= 2u) ++visit_prep_batch_calls;
        if (p.export_tap) recorded_taps.push_back(p.visit_idx);
    }

    void launch_attn_decode_fused(HipStream&, const AttnDecodeFusedDispatch& p) override {
        ++attn_decode_calls;
        if (p.open_verify) ++open_verify_calls;
        if (p.num_rows >= 2u && p.ancestor_mask[1] != 0u) ++attn_tree_mask_calls;
    }

    void launch_attn_prefill(HipStream&, const AttnPrefillDispatch& p) override {
        ++attn_prefill_calls;
        if (p.use_wmma_bf16) ++prefill_wmma_bf16_calls;
    }

    void launch_wo_postnorm_route(HipStream&, const WoPostNormRouteDispatch& p) override {
        ++wo_route_calls;
        if (p.out_union_table.valid() && p.out_u_count.valid()) ++union_route_calls;
    }

    void launch_loop_msg_pre(HipStream&, const LoopMsgPreDispatch& p) override {
        ++loop_msg_pre_calls;
        if (p.num_rows >= 2u) ++loop_msg_pre_batch_calls;
    }
    void launch_mix_route_fused(HipStream&, const MixRouteFusedDispatch&) override { ++mix_route_calls; }
    void launch_conv_next_mix_fused(HipStream&, const ConvNextMixFusedDispatch& p) override {
        ++conv_next_calls;
        if (p.is_final_visit) ++final_visit_calls;
    }

    void launch_kv_ring_unroll(HipStream&, const KvRingSnapshotDispatch&) override { ++kv_unroll_calls; }
    void launch_kv_ring_reroll(HipStream&, const KvRingSnapshotDispatch&) override { ++kv_reroll_calls; }
    void launch_kv_tree_compact(HipStream&, const KvTreeCompactDispatch&) override { ++kv_compact_calls; }
    void launch_dflash_ingest(HipStream&, const DFlashIngestDispatch&) override {}
    void launch_dflash_draft(HipStream&, const DFlashDraftDispatch&) override {}

    void launch_sample_or_verify(HipStream& s, const SamplerDispatch& p) override {
        ++sampler_calls;
        last_softcap    = p.softcap;
        last_bias_count = p.bias_count;
        last_has_grammar = p.grammar_mask.valid();
        if (!p.out_feedback_dev.valid()) return;

        TokenFeedbackSlot fb{};
        fb.flags = 2u;
        if (p.is_verify_step && p.num_rows > 1u) {
            const uint32_t acc = std::min<uint32_t>(mock_verify_accept, p.num_rows - 1u);
            for (uint32_t i = 0; i < acc; ++i) fb.token_ids[i] = static_cast<int32_t>(500u + i);
            fb.token_ids[acc] = next_bonus_token;
            fb.num_emitted    = acc + 1u;
        } else {
            const int32_t base_tok = pos_dependent_tokens
                                         ? static_cast<int32_t>(1000u + p.pos0)
                                         : next_greedy_token;
            fb.token_ids[0] = (p.ignore_eos && base_tok == kTokEos)
                                  ? next_fallback_token
                                  : base_tok;
            fb.num_emitted  = 1u;
        }
        const uint64_t fb_off = static_cast<uint64_t>(stage_fb_slot_++ % 32u) * sizeof(TokenFeedbackSlot);
        std::memcpy(static_cast<uint8_t*>(stage_fb_.host_ptr()) + fb_off, &fb, sizeof(fb));
        (void)s.upload_async(stage_fb_.view(fb_off, sizeof(fb)),
                             p.out_feedback_dev.slice(0, sizeof(fb)),
                             sizeof(fb));
    }

    void launch_prompt_logprobs(HipStream& s, const PromptLogprobsTopKDispatch& p) override {
        ++prompt_logprobs_calls;
        const uint32_t K = p.top_k;
        const uint32_t stride = K + 1u;
        const size_t total = static_cast<size_t>(p.num_tokens) * stride;
        auto* ids = stage_ids_.view().as<int32_t>();
        auto* lps = stage_lps_.view().as<float>();
        for (uint32_t t = 0; t < p.num_tokens; ++t) {
            for (uint32_t j = 0; j < K; ++j) {
                ids[t * stride + j] = static_cast<int32_t>(100u + j);
                lps[t * stride + j] = -0.25f - 0.05f * static_cast<float>(j);
            }
            ids[t * stride + K] = static_cast<int32_t>(999);
            lps[t * stride + K] = -3.5f;
        }
        const uint64_t ib = total * sizeof(int32_t);
        const uint64_t fb = total * sizeof(float);
        (void)s.upload_async(stage_ids_.view(0, ib), p.out_topk_ids.slice(0, ib), ib);
        (void)s.upload_async(stage_lps_.view(0, fb), p.out_topk_logprobs.slice(0, fb), fb);
        (void)s.memset_async(p.out_topk_ranks.slice(0, ib), 1u, ib);
    }

    uint32_t embed_norm_calls       = 0;
    uint32_t graph_step_param_calls = 0;
    uint32_t rmsnorm_calls          = 0;
    uint32_t in_proj_calls          = 0;
    uint32_t in_proj_exact_true_calls  = 0;
    uint32_t in_proj_exact_false_calls = 0;
    uint32_t in_proj_batch_calls    = 0;
    uint32_t max_in_proj_rows       = 0;
    uint32_t wo_proj_calls          = 0;
    uint32_t wo_proj_exact_true_calls  = 0;
    uint32_t wo_proj_exact_false_calls = 0;
    uint32_t wo_proj_batch_calls    = 0;
    uint32_t max_wo_proj_rows       = 0;
    uint32_t moe_calls              = 0;
    uint32_t moe_exact_true_calls   = 0;
    uint32_t moe_exact_false_calls  = 0;
    uint32_t moe_wmma_bf16_calls    = 0;
    uint32_t moe_batch_calls        = 0;
    uint32_t max_moe_rows           = 0;
    uint32_t moe_fused_tail_calls       = 0;
    uint32_t moe_fused_tail_batch_calls = 0;
    uint32_t union_abi_calls            = 0;
    uint32_t union_route_calls          = 0;
    uint32_t head_screen_calls          = 0;
    bool     allow_nvfp4_hs             = false;
    bool     nvfp4_hs_built             = false;
    uint32_t build_nvfp4_hs_calls       = 0;
    uint32_t nvfp4_hs_calls             = 0;
    uint32_t last_nvfp4_hs_rows         = 0;
    bool     last_nvfp4_hs_ignore_eos   = false;
    uint32_t batch_greedy_calls         = 0;
    uint32_t last_batch_greedy_b        = 0;
    uint32_t last_batch_greedy_ign_bits = 0;
    uint32_t verify_from_argmax_calls   = 0;
    uint32_t last_verify_argmax_rows    = 0;
    bool     last_verify_argmax_sp      = false;
    uint32_t copy_bf16_calls            = 0;
    std::vector<uint32_t> last_packed_end_pos_;
    uint32_t lm_head_calls              = 0;
    uint32_t lm_head_exact_true_calls   = 0;
    uint32_t lm_head_exact_false_calls  = 0;
    uint32_t lm_head_batch_calls        = 0;
    uint32_t max_lm_head_rows           = 0;
    uint32_t visit_prep_calls           = 0;
    uint32_t visit_prep_exact_true_calls  = 0;
    uint32_t visit_prep_exact_false_calls = 0;
    uint32_t visit_prep_batch_calls     = 0;
    uint32_t attn_decode_calls          = 0;
    uint32_t attn_decode_batch_calls    = 0;
    uint32_t attn_decode_batch_dev_calls = 0;
    uint32_t max_attn_batch_dev         = 0;
    uint32_t max_attn_rows_per_slot     = 0;
    uint32_t attn_prefill_packed_calls  = 0;
    uint32_t attn_prefill_packed_seqs   = 0;
    uint32_t sconv_batch_calls          = 0;
    uint32_t sconv_batch_dev_calls      = 0;
    uint32_t sconv_seq_calls            = 0;
    uint32_t total_sconv_seq_tokens     = 0;
    uint32_t max_sconv_batch            = 0;
    bool     enable_batch_graph         = false;
    bool     pos_dependent_tokens       = false;
    uint32_t mlp_mix_route_batch_calls  = 0;
    uint32_t next_visit_mix_batch_calls = 0;
    uint32_t loop_msg_pre_batch_calls   = 0;
    uint32_t attn_tree_mask_calls   = 0;
    uint32_t open_verify_calls      = 0;
    uint32_t tree_topology_set_calls   = 0;
    uint32_t tree_topology_clear_calls = 0;
    uint32_t last_tree_rows         = 0;
    uint32_t attn_prefill_calls     = 0;
    uint32_t prefill_wmma_bf16_calls= 0;
    uint32_t wo_route_calls         = 0;
    uint32_t loop_msg_pre_calls     = 0;
    uint32_t mix_route_calls        = 0;
    uint32_t conv_next_calls        = 0;
    uint32_t final_visit_calls      = 0;
    uint32_t kv_unroll_calls        = 0;
    uint32_t kv_reroll_calls        = 0;
    uint32_t kv_compact_calls       = 0;
    uint32_t sampler_calls          = 0;
    uint32_t prompt_logprobs_calls  = 0;
    float    last_softcap           = 0.0f;
    uint32_t last_bias_count        = 0;
    bool     last_has_grammar       = false;
    int32_t  next_greedy_token      = 101;
    int32_t  next_fallback_token    = 303;
    int32_t  next_bonus_token       = 202;
    uint32_t mock_verify_accept     = 2;
    std::vector<uint32_t> recorded_taps;

private:
    HipDevice&   dev_;
    PinnedBuffer stage_fb_;
    PinnedBuffer stage_hs_;
    PinnedBuffer stage_ids_;
    PinnedBuffer stage_lps_;
    uint32_t     stage_fb_slot_ = 0;
};

// ============================================================================
// Test 1: AdaptiveSpecState, SuffixAutomaton, Arena Budget & Tokenizer Link
// ============================================================================
int test_adaptive_spec_and_budget() {
    AdaptiveSpecState st{};
    SpecConfig scfg{};
    scfg.adaptive_cut = true;
    scfg.fixed_cut    = 0.55f;

    // Seed t1_ms_ema = 10.0 ms, then feed verify_rows = 5 at 16.4 ms => slope r = (1.64 - 1)/4 = 0.16
    st.update(1u, 10.0);
    for (int i = 0; i < 40; ++i) st.update(5u, 16.4);
    const float cut = st.recommended_cut(scfg);
    // 1.34 * sqrt(0.16) = 0.536
    CHECK(std::fabs(cut - 0.536f) < 0.02f);

    scfg.adaptive_cut = false;
    CHECK(std::fabs(st.recommended_cut(scfg) - 0.55f) < 1e-6f);

    // Arena budget sanity checks: Phase 5 default 4224 (~2.5 GiB), VRAM-aware 2304 fallback, & explicit 1024
    ModelConfig mcfg{};
    mcfg.dims = ModelConfig::default_inkling2_dims();
    EngineConfig ecfg{};
    CHECK(InklingGraph::resolve_max_chunk_rows(ecfg) == 4224u);
    const uint64_t arena_4224 = InklingGraph::required_arena_bytes(mcfg, ecfg);
    CHECK(arena_4224 >= (2000ULL << 20) && arena_4224 <= (2900ULL << 20));

    // VRAM-aware fallback with realistic reserved VRAM (16 slots + 1.5 GiB KV headroom + MoeDisp + DFlash2 ~ 6 GiB):
    //   - 13.88 GiB free (`p12 + DFlash2 + c=16` after weights) -> stays 4224 (>= 4 GiB full KV pool!)
    //   - 11.50 GiB free (tighter card / higher seqs, < 4 GiB full KV pool) -> falls back cleanly to 2304!
    constexpr uint64_t kRealisticReserved = 6129ULL << 20;
    CHECK(InklingGraph::resolve_max_chunk_rows_for_vram(mcfg, ecfg, 14213ULL << 20, kRealisticReserved) == 4224u);
    CHECK(InklingGraph::resolve_max_chunk_rows_for_vram(mcfg, ecfg, 11776ULL << 20, kRealisticReserved) == 2304u);
    const uint64_t arena_2304 = InklingGraph::required_arena_bytes(mcfg, ecfg, 2304u);
    CHECK(arena_2304 >= (1100ULL << 20) && arena_2304 < arena_4224);

    EngineConfig ecfg_1024{};
    ecfg_1024.prefill_chunk = 1024;
    ecfg_1024.busy_chunk    = 1024;
    CHECK(InklingGraph::resolve_max_chunk_rows(ecfg_1024) == 1024u);
    CHECK(InklingGraph::resolve_max_chunk_rows_for_vram(mcfg, ecfg_1024, 6ULL << 30, kRealisticReserved) == 1024u);
    const uint64_t arena_1024 = InklingGraph::required_arena_bytes(mcfg, ecfg_1024);
    CHECK(arena_1024 >= (400ULL << 20) && arena_1024 <= (800ULL << 20));

    // Phase 5c Multi-Slot Batched DFlash2 adaptive K (`B=2..4 -> R<=16 SIMT union`; `B=5..16` fits 64-row cap)
    CHECK(InklingGraph::choose_batch_dflash_k(1u, 7u)  == 7u);
    CHECK(InklingGraph::choose_batch_dflash_k(2u, 7u)  == 5u); // 2 * 6 = 12 <= 16
    CHECK(InklingGraph::choose_batch_dflash_k(3u, 7u)  == 4u); // 3 * 5 = 15 <= 16
    CHECK(InklingGraph::choose_batch_dflash_k(4u, 7u)  == 3u); // 4 * 4 = 16 <= 16
    CHECK(InklingGraph::choose_batch_dflash_k(5u, 7u)  == 5u); // 5 * 6 = 30 <= 64
    CHECK(InklingGraph::choose_batch_dflash_k(8u, 7u)  == 5u); // 8 * 6 = 48 <= 64
    CHECK(InklingGraph::choose_batch_dflash_k(9u, 7u)  == 4u); // 9 * 5 = 45 <= 64
    CHECK(InklingGraph::choose_batch_dflash_k(12u, 7u) == 4u); // 12 * 5 = 60 <= 64
    CHECK(InklingGraph::choose_batch_dflash_k(13u, 7u) == 3u); // 13 * 4 = 52 <= 64
    CHECK(InklingGraph::choose_batch_dflash_k(16u, 7u) == 3u); // 16 * 4 = 64 <= 64
    CHECK(InklingGraph::choose_batch_dflash_k(4u, 2u)  == 2u);
    CHECK(InklingGraph::choose_batch_dflash_k(16u, 0u) == 0u);
    {
        const char* orig_env = std::getenv("MAGNETO_BATCH_DFLASH_MAX_B");
        const std::string saved_env = (orig_env != nullptr) ? std::string(orig_env) : std::string{};
        const bool had_env = (orig_env != nullptr);

        ::unsetenv("MAGNETO_BATCH_DFLASH_MAX_B");
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == InklingGraph::kDefaultBatchDFlashMaxB);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == 1u);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "0", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == 1u);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "1", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == 1u);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "4", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == 4u);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "8", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == 8u);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "16", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == 16u);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "99", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == InklingGraph::kMaxBatchDecode);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "invalid", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == InklingGraph::kDefaultBatchDFlashMaxB);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "-1", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == InklingGraph::kDefaultBatchDFlashMaxB);
        ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", "4abc", 1);
        CHECK(InklingGraph::resolve_batch_dflash_max_b() == InklingGraph::kDefaultBatchDFlashMaxB);

        if (had_env) {
            ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", saved_env.c_str(), 1);
        } else {
            ::unsetenv("MAGNETO_BATCH_DFLASH_MAX_B");
        }
    }
    // Phase 6: Verify `MAGNETO_BATCH_DFLASH_K` override + `BatchDFlashGate` adaptive break-even gating!
    {
        const char* orig_k = std::getenv("MAGNETO_BATCH_DFLASH_K");
        const std::string saved_k = orig_k ? std::string(orig_k) : std::string{};
        const bool had_k = (orig_k != nullptr);

        ::unsetenv("MAGNETO_BATCH_DFLASH_K");
        CHECK(InklingGraph::resolve_batch_dflash_k_override() == 0u);
        ::setenv("MAGNETO_BATCH_DFLASH_K", "2", 1);
        CHECK(InklingGraph::resolve_batch_dflash_k_override() == 2u);
        CHECK(InklingGraph::choose_batch_dflash_k(16u, 7u) == 2u);
        CHECK(InklingGraph::choose_batch_dflash_k(4u, 7u) == 2u);
        CHECK(InklingGraph::choose_batch_dflash_k(1u, 7u) == 7u); // c=1 unaffected!
        ::setenv("MAGNETO_BATCH_DFLASH_K", "5", 1);
        CHECK(InklingGraph::choose_batch_dflash_k(16u, 7u) == 5u);
        CHECK(InklingGraph::choose_batch_dflash_k(16u, 3u) == 3u); // respects max_k_cap!
        ::setenv("MAGNETO_BATCH_DFLASH_K", "invalid", 1);
        CHECK(InklingGraph::resolve_batch_dflash_k_override() == 0u);
        CHECK(InklingGraph::choose_batch_dflash_k(16u, 7u) == 3u); // falls back to adaptive!

        if (had_k) {
            ::setenv("MAGNETO_BATCH_DFLASH_K", saved_k.c_str(), 1);
        } else {
            ::unsetenv("MAGNETO_BATCH_DFLASH_K");
        }

        const char* orig_auto = std::getenv("MAGNETO_BATCH_DFLASH_AUTO");
        const std::string saved_auto = orig_auto ? std::string(orig_auto) : std::string{};
        const bool had_auto = (orig_auto != nullptr);

        ::unsetenv("MAGNETO_BATCH_DFLASH_AUTO");
        CHECK(!BatchDFlashGate::resolve_auto_enabled(1u));
        CHECK(BatchDFlashGate::resolve_auto_enabled(4u));
        CHECK(BatchDFlashGate::resolve_auto_enabled(16u));
        ::setenv("MAGNETO_BATCH_DFLASH_AUTO", "0", 1);
        CHECK(!BatchDFlashGate::resolve_auto_enabled(16u));
        ::setenv("MAGNETO_BATCH_DFLASH_AUTO", "1", 1);
        CHECK(BatchDFlashGate::resolve_auto_enabled(16u));
        CHECK(!BatchDFlashGate::resolve_auto_enabled(1u));

        if (had_auto) {
            ::setenv("MAGNETO_BATCH_DFLASH_AUTO", saved_auto.c_str(), 1);
        } else {
            ::unsetenv("MAGNETO_BATCH_DFLASH_AUTO");
        }

        BatchDFlashGate gate{};
        // Healthy batch accept_len >= break-even stays active permanently
        for (uint32_t s = 0u; s < 10u; ++s) {
            CHECK(gate.should_draft(16u));
            gate.record_step(16u, 2.5f);
        }
        CHECK(gate.cooldown_rem == 0u);

        // Drop below break-even (1.95 for B=16) triggers kCooldownSteps plain skips, then probes
        uint32_t low_steps = 0u;
        while (gate.cooldown_rem == 0u && low_steps < 10u) {
            CHECK(gate.should_draft(16u));
            gate.record_step(16u, 1.15f);
            ++low_steps;
        }
        CHECK(low_steps > 0u && low_steps <= 4u);
        CHECK(gate.cooldown_rem == BatchDFlashGate::kCooldownSteps);
        for (uint32_t c = 0u; c < BatchDFlashGate::kCooldownSteps; ++c) {
            CHECK(!gate.should_draft(16u));
        }
        // Probe recovers cleanly when accept_len climbs back above threshold
        CHECK(gate.should_draft(16u));
        gate.record_step(16u, 3.0f);
        CHECK(gate.should_draft(16u));
        gate.record_step(16u, 3.0f);
        CHECK(gate.cooldown_rem == 0u && gate.should_draft(16u));

        // Regime change resets cooldown cleanly
        gate.cooldown_rem = 5u;
        CHECK(gate.should_draft(4u));
        CHECK(gate.cooldown_rem == 0u);
    }
    {
        DFlashBatchItem dbi{};
        CHECK(dbi.slot == nullptr && dbi.pos0 == 0u && dbi.generated_so_far == 0u);
        DFlashBatchOutcome dbo{};
        CHECK(dbo.emitted_tokens.empty() && dbo.uniform_draft_k == 0u && dbo.ring_rows_written == 0u);
        SpecStepOutcome sso{};
        CHECK(sso.ring_rows_written == 0u);
        SConvStaticBatchDispatch scb{};
        CHECK(scb.rows_per_slot == 1u && !scb.open_verify);
        DFlashIngestBatchDispatch ibd{};
        DFlashDraftBatchDispatch dbd{};
        CHECK(ibd.batch_size == 0u && dbd.max_k == 5u);

        // Verify heterogeneous 16-slot open_verify / commit_open / reset_slot cursor accounting!
        DFlash2Drafter drafter;
        CHECK(drafter.open_verify(15u, 1u).ok());
        drafter.commit_open(15u, 0u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            const uint32_t base_pos = 100u + b * 37u;
            drafter.reset_slot(b, base_pos);
            CHECK(drafter.cursor(b).valid_pos_lo == base_pos);
            CHECK(drafter.cursor(b).committed_len == base_pos);
            CHECK(drafter.open_verify(b, 4u).ok());
            CHECK(drafter.cursor(b).has_open && drafter.cursor(b).open_rows == 4u);
            const uint32_t commit_b = 1u + (b % 4u); // heterogeneous accepts 1..4
            drafter.commit_open(b, commit_b);
            CHECK(!drafter.cursor(b).has_open);
            CHECK(drafter.cursor(b).committed_len == base_pos + commit_b);
        }
    }

    // Verify Phase 4 ABI & POD invariants cleanly on CPU (BatchedDecode HipGraph + Packed Prefill)
    static_assert(sizeof(BatchSlotDescAbi) == 96u, "BatchSlotDescAbi must match 96 B GPU ABI");
    static_assert(alignof(BatchSlotDescAbi) == 16u, "BatchSlotDescAbi alignment");
    CHECK(InklingGraph::kMaxBatchDecode == 16u);
    {
        PackedPrefillItem pit{};
        CHECK(pit.slot == nullptr && pit.chunk_len == 0u && !pit.is_final_chunk);
        PackedPrefillOutcome pout{};
        CHECK(pout.first_tokens.empty() && pout.deferred_dflash.empty());
        PendingDFlashIngest pdf{};
        CHECK(pdf.slot == nullptr && pdf.num_commit == 0u);
    }

    // Verify DFlash2 cursor & tree plan POD invariants cleanly on CPU
    DFlashTreePlan plan{};
    plan.R = 4u;
    plan.is_tree = true;
    plan.token_ids[0] = 10; plan.token_ids[1] = 20; plan.token_ids[2] = 30; plan.token_ids[3] = 40;
    plan.parent[0] = -1; plan.parent[1] = 0; plan.parent[2] = 0; plan.parent[3] = 2;
    plan.depth[0] = 0; plan.depth[1] = 1; plan.depth[2] = 1; plan.depth[3] = 2;
    plan.ancestor_mask[0] = 0b0001u;
    plan.ancestor_mask[1] = 0b0011u;
    plan.ancestor_mask[2] = 0b0101u;
    plan.ancestor_mask[3] = 0b1101u;
    CHECK(plan.is_tree && plan.R == 4u && plan.parent[3] == 2);

    // Suffix automaton quick roundtrip
    auto sfx = SuffixAutomaton::create(4, 16, 8, 4);
    const int32_t seq[16] = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40, 50, 60, 0, 0};
    sfx->ingest(seq, 14);
    int32_t draft[8] = {};
    const uint32_t k = sfx->propose(draft, 8);
    CHECK(k >= 2u && draft[0] == 70 && draft[1] == 80);

    // Exercise tokenizer/grammar API linkage cleanly (non-existent path returns IoError)
    {
        std::unique_ptr<Tokenizer> tok;
        Status tst = Tokenizer::load("/tmp/magneto_nonexistent_tok_dir_12345", &tok);
        CHECK(!tst.ok());
        if (tok) {
            std::unique_ptr<JsonSchemaGrammar> g;
            (void)JsonSchemaGrammar::compile(*tok, "{}", &g);
        }
    }

    std::cout << "[PASS] test_adaptive_spec_and_budget (arena="
              << (static_cast<double>(arena_4224) / static_cast<double>(1ULL << 20)) << " MiB)\n";
    return 0;
}

// ============================================================================
// Test 2: Gate G1 (`inkling2-tiny`) Exact Architectural & Numerical Parity
// ============================================================================
int test_gate_g1_inkling2_tiny() {
    std::string tiny_dir;
    if (const char* env = std::getenv("MAGNETO_TINY_DIR"); env && env[0] != '\0') {
        tiny_dir = env;
    } else {
        static constexpr const char* kPaths[] = {
            "/models/magneto/golden/inkling2-tiny",
            "/data/models/magneto/golden/inkling2-tiny",
            "golden/inkling2-tiny",
        };
        for (const char* p : kPaths) {
            if (std::filesystem::exists(std::filesystem::path(p) / "ref_logits.safetensors")) {
                tiny_dir = p;
                break;
            }
        }
    }

    if (tiny_dir.empty() || !std::filesystem::exists(std::filesystem::path(tiny_dir) / "ref_logits.safetensors")) {
        std::cout << "[SKIP] test_gate_g1_inkling2_tiny (fixture directory not mounted)\n";
        return 0;
    }

    TinyCheckReport rep{};
    const Status st = run_inkling2_tiny_check(tiny_dir, &rep);
    CHECK(st.ok());
    std::cout << "[INFO] G1 inkling2-tiny (" << tiny_dir << "): "
              << "f32_top1=" << rep.f32_top1_matches << "/" << rep.num_tokens
              << " f32_max_abs=" << rep.f32_max_abs
              << " bf16_tf_visits=" << rep.bf16_tf_visits_passed << "/" << rep.num_visits
              << " bf16_tf_top1=" << rep.bf16_top1_matches << "/" << rep.num_tokens
              << " bf16_tf_rel_l2=" << rep.bf16_rel_l2
              << " chunked_diff=" << rep.chunked_max_diff
              << " decode_diff=" << rep.decode_max_diff
              << " (" << rep.eval_ms << " ms)\n";

    CHECK(rep.num_visits == 16u);
    CHECK(rep.num_tokens == 40u);
    CHECK(rep.vocab_size == 300u);
    CHECK(rep.f32_nonfinite == 0u);
    CHECK(rep.bf16_nonfinite == 0u);
    CHECK(rep.f32_top1_matches == rep.num_tokens);
    CHECK(rep.f32_max_abs <= 1.0e-2f);
    CHECK(rep.bf16_tf_visits_passed == rep.num_visits);
    CHECK(rep.bf16_top1_matches == rep.num_tokens);
    CHECK(rep.chunked_max_diff == 0.0f);
    CHECK(rep.decode_max_diff == 0.0f);
    CHECK(rep.passed);

    std::cout << "[PASS] test_gate_g1_inkling2_tiny (40/40 FP32 & BF16, 0-bit prefill==chunked==decode)\n";
    return 0;
}

// ============================================================================
// Test 3: GPU 48-Visit Graph, HIP Graph Replay, Open-Verify & Real Registry
// ============================================================================
int test_gpu_graph_and_registry(HipDevice& device) {
    const std::string dir = make_temp_dir("graph");
    const std::string bundle_path = dir + "/synth_p12.dynamo";
    const DynamoModelDims dims = ModelConfig::default_inkling2_dims();
    CHECK(write_synthetic_bundle(bundle_path,
                                 WeightTier::P12,
                                 kFlagDeinterleavedW13 | kFlagTransposedRelProj |
                                     kFlagHasHeadScreen | kFlagLagMajorSConv,
                                 dims));

    WeightLoadOptions wopts{};
    wopts.require_exact_inkling2_dims = true;
    wopts.verify_xxh64_checksums      = true;
    wopts.require_nonzero_blake3      = true;
    wopts.require_complete_graph      = true;
    wopts.skip_unused_mtp             = true;
    wopts.unpack_ctrl_bf16            = true;

    std::unique_ptr<DynamoWeightsVram> weights;
    CHECK(DynamoWeightsVram::load(bundle_path, &device, wopts, &weights).ok());

    EngineConfig cfg{};
    cfg.model_path         = bundle_path;
    cfg.max_num_seqs       = 8;
    cfg.max_model_len      = 4096;
    cfg.kv_budget_mb       = 128;
    cfg.kv_dtype           = KVDtype::BF16;
    cfg.use_hip_graphs     = true;
    cfg.enable_macro_fused = true;
    cfg.unpack_ctrl_bf16   = true;

    // Limit chunk rows to 64 in this unit test so synthetic arena stays compact (~60 MiB)
    ::setenv("MAGNETO_MAX_CHUNK_ROWS", "64", 1);
    const uint64_t arena_bytes = InklingGraph::required_arena_bytes(weights->config(), cfg);
    std::unique_ptr<DeviceArena> arena;
    CHECK(DeviceArena::create(device, arena_bytes, &arena).ok());

    std::unique_ptr<KVCacheManager> kv_mgr;
    const Hash256 fp = cache::blake3_hash("test-model-fwd", 14);
    CHECK(KVCacheManager::create(device, cfg, fp, &kv_mgr).ok());

    RecordingKernelRegistry rec(device);
    CHECK(rec.init(device).ok());
    wire_kv_ring_transfer_hooks(*kv_mgr, rec);

    InklingGraph graph(cfg, *weights, device, device.compute_stream(), rec, *kv_mgr, *arena);
    CHECK(graph.init().ok());

    SequenceKVState* slot = nullptr;
    CHECK(kv_mgr->acquire_slot(0u, &slot).ok() && slot != nullptr);

    // 3a. Chunked prefill (T = 32 > 16): 48 visits, 8 full / 40 local, prelude save + 2 restarts, BF16 WMMA
    std::vector<int32_t> prompt(32, 42);
    SamplingParams greedy{};
    greedy.temperature = 0.0f;
    int32_t tok0 = -1;
    bool eos0 = false;
    ForwardTraceStats pre_trace{};
    CHECK(graph.run_prefill_step(*slot, prompt.data(), 32u, 0u, 32u, greedy, nullptr, 0, 0,
                                 /*export_taps=*/true, &tok0, &eos0, &pre_trace).ok());
    CHECK(pre_trace.visits_executed == 48u);
    CHECK(pre_trace.full_visits_executed == 8u);
    CHECK(pre_trace.local_visits_executed == 40u);
    CHECK(pre_trace.prelude_saves == 1u);
    CHECK(pre_trace.loop_restarts == 2u);
    CHECK(pre_trace.prefill_visits == 48u);
    CHECK(pre_trace.taps_exported == 4u);
    CHECK(pre_trace.tap_visit_ids == (std::array<uint32_t, 4>{5u, 23u, 41u, 48u}));
    CHECK(rec.prefill_wmma_bf16_calls == 48u);
    CHECK(rec.loop_msg_pre_calls == 2u);
    CHECK(tok0 == rec.next_greedy_token);
    CHECK(slot->seq_len == 32u);

    // 3b. 1-row greedy decode with fixed-address StepParams + HipGraphCache (1 capture + 2 replays!)
    //     Verify exact FP8 HeadScreen fires on BOTH capture and HipGraph replays (zero full_lm_head fallback!)
    //     and B=1 preserves exact_rows=true!
    int32_t dt = -1;
    bool deos = false;
    const uint32_t hs_b0 = rec.head_screen_calls;
    const uint32_t lm_b_c1 = rec.lm_head_calls;
    const uint32_t ip_ef_c1 = rec.in_proj_exact_false_calls;
    const uint32_t wo_ef_c1 = rec.wo_proj_exact_false_calls;
    for (uint32_t step = 0; step < 3u; ++step) {
        ForwardTraceStats dec_trace{};
        CHECK(graph.run_decode_step(*slot, 101, 32u + step, greedy, nullptr, 0, step + 1u,
                                    &dt, &deos, &dec_trace).ok());
        CHECK(dt == rec.next_greedy_token);
        CHECK(dec_trace.head_screen_calls == 1u);
        CHECK(dec_trace.full_lm_head_calls == 0u);
        if (step == 0u) {
            CHECK(dec_trace.hip_graph_captures == 1u);
            CHECK(dec_trace.visits_executed == 48u);
            CHECK(dec_trace.macro_fused_visits == 48u);
        } else {
            CHECK(dec_trace.hip_graph_replays == 1u);
        }
    }
    CHECK(rec.head_screen_calls == hs_b0 + 1u); // captured once, replayed 2x via HipGraph!
    CHECK(rec.lm_head_calls == lm_b_c1);        // zero full lm_head calls!
    CHECK(rec.in_proj_exact_false_calls == ip_ef_c1);
    CHECK(rec.wo_proj_exact_false_calls == wo_ef_c1);
    CHECK(graph.graph_cache_misses() == 1u);
    CHECK(graph.graph_cache_hits() == 2u);
    CHECK(rec.union_route_calls >= 48u);
    CHECK(rec.union_abi_calls >= 48u); // All 48/48 visits (incl. v47!) reuse lp3's Option-A UnionTable!

    // 3c. Sampled T > 0 decode: MUST bypass HeadScreen and pass mandatory softcap = 30.0f!
    SamplingParams sampled{};
    sampled.temperature = 0.8f;
    sampled.top_p       = 0.95f;
    sampled.seed        = 12345;
    sampled.has_seed    = true;
    sampled.logit_bias  = {{77, 1.5f}};
    const uint32_t hs_before = rec.head_screen_calls;
    CHECK(graph.run_decode_step(*slot, 101, slot->seq_len, sampled, nullptr, 0, 4u, &dt, &deos).ok());
    CHECK(rec.head_screen_calls == hs_before);
    CHECK(rec.last_softcap == kFinalLogitSoftcap);
    CHECK(rec.last_bias_count == 1u);

    // 3d. Speculative verify (R = 5, open_verify / commit_open zero-rollback cursor!)
    const uint32_t seq_before = slot->seq_len;
    const int32_t draft_ids[4]    = {500, 501, 502, 503};
    const float   draft_probs[4]  = {0.9f, 0.9f, 0.9f, 0.9f};
    SpecStepOutcome outcome{};
    ForwardTraceStats ver_trace{};
    CHECK(graph.run_spec_verify_step(*slot, 101, seq_before, draft_ids, draft_probs, 4u,
                                     sampled, nullptr, 0, 5u, &outcome, &ver_trace).ok());
    CHECK(outcome.draft_proposed == 4u);
    CHECK(outcome.draft_accepted == rec.mock_verify_accept);
    CHECK(outcome.emitted_tokens.size() == rec.mock_verify_accept + 1u);
    CHECK(slot->seq_len == seq_before + rec.mock_verify_accept + 1u);
    CHECK(rec.last_softcap == kFinalLogitSoftcap);

    // 3d2. Linear speculative verify `HipGraphCache` capture/replay (`GraphMode::VerifyChain`, R=5, taps=true!)
    {
        const uint64_t gh_before = graph.graph_cache_hits();
        const uint64_t gm_before = graph.graph_cache_misses();
        for (uint32_t step = 0; step < 3u; ++step) {
            const uint32_t p0 = slot->seq_len;
            const int32_t dids[4] = {500, 501, 502, 503};
            SpecStepOutcome vout{};
            ForwardTraceStats vg_trace{};
            CHECK(graph.run_spec_verify_step(*slot, 101, p0, dids, nullptr, 4u,
                                             greedy, nullptr, 0, 10u + step,
                                             &vout, &vg_trace, /*capture_taps=*/true).ok());
            CHECK(vout.emitted_tokens.size() == rec.mock_verify_accept + 1u);
            CHECK(slot->seq_len == p0 + rec.mock_verify_accept + 1u);
            if (step == 0u) {
                CHECK(vg_trace.hip_graph_captures == 1u);
                CHECK(vg_trace.hip_graph_replays == 1u);
                CHECK(vg_trace.taps_exported == 4u);
            } else {
                CHECK(vg_trace.hip_graph_captures == 0u);
                CHECK(vg_trace.hip_graph_replays == 1u);
            }
        }
        CHECK(graph.graph_cache_misses() == gm_before + 1u);
        CHECK(graph.graph_cache_hits() == gh_before + 2u);

        // Phase 6: `prewarm_decode_graphs` pre-populates VerifyChain R=2..8 + Decode R=1 with 0 added misses!
        const uint64_t misses_before_pw = graph.graph_cache_misses();
        const uint32_t pw_cnt = graph.prewarm_decode_graphs(*slot, /*prewarm_verify=*/true);
        CHECK(pw_cnt >= 14u);
        CHECK(graph.graph_cache_misses() == misses_before_pw);
        // Subsequent R=6 verify on pre-warmed bucket 0 MUST be a HipGraph hit (0 misses)!
        const uint64_t hits_before_r6 = graph.graph_cache_hits();
        const int32_t dids5[5] = {500, 501, 502, 503, 504};
        SpecStepOutcome vout6{};
        ForwardTraceStats vg6{};
        CHECK(graph.run_spec_verify_step(*slot, 101, slot->seq_len, dids5, nullptr, 5u,
                                         greedy, nullptr, 0, 20u,
                                         &vout6, &vg6, /*capture_taps=*/true).ok());
        CHECK(graph.graph_cache_misses() == misses_before_pw);
        CHECK(graph.graph_cache_hits() == hits_before_r6 + 1u);
        CHECK(vg6.hip_graph_captures == 0u && vg6.hip_graph_replays == 1u);
    }

    // 3e. Teacher-forced `eval_prompt_logprobs` (row 0 empty/null, rows 1..N-1 populated)
    std::vector<int32_t> plp_prompt(24);
    for (int i = 0; i < 24; ++i) plp_prompt[static_cast<size_t>(i)] = 10 + i;
    PromptLogprobsResult plp_res{};
    CHECK(graph.eval_prompt_logprobs(*slot, plp_prompt, 20u, &plp_res).ok());
    CHECK(plp_res.rows.size() == 24u);
    CHECK(plp_res.rows[0].empty());
    CHECK(plp_res.rows[1].size() == 21u);
    CHECK(plp_res.rows[23].size() == 21u);
    CHECK(rec.prompt_logprobs_calls >= 1u);

    // 3f. Exact FP8 HeadScreen under `ignore_eos=true` + automatic fallback when HeadScreen returns kTokEos!
    {
        graph.set_hip_graphs_enabled(false);
        SamplingParams greedy_no_eos{};
        greedy_no_eos.temperature = 0.0f;
        greedy_no_eos.ignore_eos  = true;
        greedy_no_eos.min_tokens  = 128u;
        const uint32_t hs_before2 = rec.head_screen_calls;
        rec.next_greedy_token = 777;
        ForwardTraceStats hs_trace{};
        CHECK(graph.run_decode_step(*slot, 101, slot->seq_len, greedy_no_eos,
                                    nullptr, 0, 5u, &dt, &deos, &hs_trace).ok());
        CHECK(dt == 777);
        CHECK(!deos);
        CHECK(rec.head_screen_calls == hs_before2 + 1u);
        CHECK(hs_trace.head_screen_eos_fallbacks == 0u);

        // Now force HeadScreen to return kTokEos while ignore_eos=true -> MUST transparently fall back!
        rec.next_greedy_token = kTokEos;
        ForwardTraceStats fb_trace{};
        const uint32_t lm_before = rec.lm_head_calls;
        CHECK(graph.run_decode_step(*slot, 777, slot->seq_len, greedy_no_eos,
                                    nullptr, 0, 6u, &dt, &deos, &fb_trace).ok());
        CHECK(dt == rec.next_fallback_token);
        CHECK(!deos);
        CHECK(fb_trace.head_screen_eos_fallbacks == 1u);
        CHECK(rec.lm_head_calls == lm_before + 1u);
        rec.set_head_screen_mock_token(101);
        graph.set_hip_graphs_enabled(true);

        // 3f2. Exact FP8 HeadScreen under `HipGraph` with `ignore_eos=true` + EOS-suppressed fallback!
        rec.set_head_screen_mock_token(777);
        ForwardTraceStats hsg_trace{};
        CHECK(graph.run_decode_step(*slot, 101, slot->seq_len, greedy_no_eos,
                                    nullptr, 0, 7u, &dt, &deos, &hsg_trace).ok());
        CHECK(dt == 777);
        CHECK(!deos);
        CHECK(hsg_trace.hip_graph_replays == 1u);
        CHECK(hsg_trace.head_screen_calls == 1u);
        CHECK(hsg_trace.full_lm_head_calls == 0u);

        // Now flip pinned mock token to kTokEos and replay HipGraph: MUST detect suppressed EOS & fall back!
        rec.set_head_screen_mock_token(kTokEos);
        ForwardTraceStats hsg_fb_trace{};
        const uint32_t lm_before_hg = rec.lm_head_calls;
        CHECK(graph.run_decode_step(*slot, 777, slot->seq_len, greedy_no_eos,
                                    nullptr, 0, 8u, &dt, &deos, &hsg_fb_trace).ok());
        CHECK(dt == rec.next_fallback_token);
        CHECK(!deos);
        CHECK(hsg_fb_trace.hip_graph_replays == 1u);
        CHECK(hsg_fb_trace.head_screen_calls == 1u);
        CHECK(hsg_fb_trace.head_screen_eos_fallbacks == 1u);
        CHECK(hsg_fb_trace.full_lm_head_calls == 1u);
        CHECK(rec.lm_head_calls == lm_before_hg + 1u);
        rec.set_head_screen_mock_token(101);
    }

    // 3g. Continuous batched multi-slot decode (`B = 4` heterogeneous positions & sampling params!)
    {
        SequenceKVState* s1 = nullptr;
        SequenceKVState* s2 = nullptr;
        SequenceKVState* s3 = nullptr;
        CHECK(kv_mgr->acquire_slot(1u, &s1).ok() && s1 != nullptr);
        CHECK(kv_mgr->acquire_slot(2u, &s2).ok() && s2 != nullptr);
        CHECK(kv_mgr->acquire_slot(3u, &s3).ok() && s3 != nullptr);

        std::vector<DecodeBatchItem> batch(4);
        batch[0] = {slot, 11, 12u,  greedy,  nullptr, 0, 1u, false};
        batch[1] = {s1,   22, 48u,  sampled, nullptr, 0, 2u, false};
        batch[2] = {s2,   33, 128u, greedy,  nullptr, 0, 3u, false};
        batch[3] = {s3,   44, 300u, greedy,  nullptr, 0, 4u, false};

        const uint32_t in_b0   = rec.in_proj_batch_calls;
        const uint32_t vp_b0   = rec.visit_prep_batch_calls;
        const uint32_t lm_mp0  = rec.loop_msg_pre_batch_calls;
        const uint32_t wo_b0   = rec.wo_proj_batch_calls;
        const uint32_t moeft0  = rec.moe_fused_tail_batch_calls;
        const uint32_t lm_b0   = rec.lm_head_batch_calls;
        const uint32_t attnb0  = rec.attn_decode_batch_calls;
        const uint32_t scb0    = rec.sconv_batch_calls;
        const uint32_t mmrb0   = rec.mlp_mix_route_batch_calls;
        const uint32_t nvmb0   = rec.next_visit_mix_batch_calls;
        const uint32_t mrf0    = rec.mix_route_calls;
        const uint32_t cnf0    = rec.conv_next_calls;
        const uint32_t uabi0   = rec.union_abi_calls;
        const uint32_t urou0   = rec.union_route_calls;
        const uint32_t attn0   = rec.attn_decode_calls;
        const uint32_t samp0   = rec.sampler_calls;

        const uint32_t ip_ef0  = rec.in_proj_exact_false_calls;
        const uint32_t wo_ef0  = rec.wo_proj_exact_false_calls;
        const uint32_t moe_ef0 = rec.moe_exact_false_calls;
        const uint32_t lm_ef0  = rec.lm_head_exact_false_calls;

        DecodeBatchOutcome bout{};
        ForwardTraceStats btrace{};
        CHECK(graph.run_decode_batch(batch, &bout, &btrace).ok());
        CHECK(bout.next_tokens.size() == 4u);
        CHECK(bout.eos_hits.size() == 4u);
        CHECK(btrace.batched_decode_calls == 1u);
        CHECK(btrace.batched_decode_rows == 4u);
        CHECK(btrace.visits_executed == 48u);
        CHECK(rec.in_proj_exact_false_calls == ip_ef0);         // B=4 < 8 keeps exact_rows=true!
        CHECK(rec.wo_proj_exact_false_calls == wo_ef0);
        CHECK(rec.moe_exact_false_calls == moe_ef0);
        CHECK(rec.lm_head_exact_false_calls == lm_ef0);
        CHECK(rec.in_proj_batch_calls - in_b0 == 46u);          // 46 direct + 2 visit_prep = 48/48 batched!
        CHECK(rec.visit_prep_batch_calls - vp_b0 == 2u);        // v18 & v30 batched across all B slots!
        CHECK(rec.loop_msg_pre_batch_calls - lm_mp0 == 2u);     // v18 & v30 LoopMsgPre batched!
        CHECK(rec.wo_proj_batch_calls - wo_b0 == 48u);          // 48/48 visits batched!
        CHECK(rec.moe_fused_tail_batch_calls - moeft0 == 48u);  // 48/48 visits batched reusing Option-A UnionTable!
        CHECK(rec.union_route_calls - urou0 == 48u);            // 48/48 batched router built Option-A UnionTable!
        CHECK(rec.union_abi_calls - uabi0 == 48u);              // 48/48 batched MoE consumed Option-A UnionTable!
        CHECK(rec.attn_decode_batch_calls - attnb0 == 48u);     // 48/48 batched attention seam calls!
        CHECK(rec.sconv_batch_calls - scb0 == 96u);             // 48 attn + 48 mlp sconv batch seam calls!
        CHECK(rec.mlp_mix_route_batch_calls - mmrb0 == 48u);    // 48/48 batched AttnRes + LoopBlend + Router!
        CHECK(rec.next_visit_mix_batch_calls - nvmb0 == 46u);   // 46/48 batched NextVisitMix (skips v17/v29 restart)!
        CHECK(rec.mix_route_calls - mrf0 == 0u);                // ZERO per-slot serial MixRouteFused!
        CHECK(rec.conv_next_calls - cnf0 == 0u);                // ZERO per-slot serial ConvNextMixFused!
        CHECK(rec.lm_head_batch_calls - lm_b0 == 1u);           // 1 batched LM head across all 4 slots!
        CHECK(rec.attn_decode_calls - attn0 == 48u * 4u);
        CHECK(rec.sampler_calls - samp0 == 4u);
        CHECK(slot->seq_len == 13u && s1->seq_len == 49u && s2->seq_len == 129u && s3->seq_len == 301u);

        kv_mgr->release_slot(1u);
        kv_mgr->release_slot(2u);
        kv_mgr->release_slot(3u);
    }

    // 3h. DFlash2 tree verify forward plumbing (ancestor_mask, pos_lane, set/clear MoE tree topology, 4 taps)
    {
        DFlashTreePlan tree{};
        tree.R = 4u;
        tree.is_tree = true;
        tree.token_ids[0] = 10; tree.token_ids[1] = 20; tree.token_ids[2] = 30; tree.token_ids[3] = 40;
        tree.parent[0] = -1; tree.parent[1] = 0; tree.parent[2] = 0; tree.parent[3] = 2;
        tree.depth[0] = 0; tree.depth[1] = 1; tree.depth[2] = 1; tree.depth[3] = 2;
        tree.pos_lane[0] = 13u; tree.pos_lane[1] = 14u; tree.pos_lane[2] = 14u; tree.pos_lane[3] = 15u;
        tree.ancestor_mask[0] = 0b0001u;
        tree.ancestor_mask[1] = 0b0011u;
        tree.ancestor_mask[2] = 0b0101u;
        tree.ancestor_mask[3] = 0b1101u;

        const uint32_t tset0  = rec.tree_topology_set_calls;
        const uint32_t tclr0  = rec.tree_topology_clear_calls;
        const uint32_t amask0 = rec.attn_tree_mask_calls;
        ForwardTraceStats ttrace{};
        CHECK(graph.launch_forward_48_visits(*slot, tree.token_ids, tree.R, 13u,
                                             /*open_verify=*/true, /*export_taps=*/true,
                                             &ttrace, /*force_exact_rows=*/true,
                                             DeviceView{}, &tree).ok());
        CHECK(rec.tree_topology_set_calls == tset0 + 1u);
        CHECK(rec.tree_topology_clear_calls == tclr0 + 1u);
        CHECK(rec.last_tree_rows == 4u);
        CHECK(rec.attn_tree_mask_calls - amask0 == 48u);
        CHECK(ttrace.taps_exported == 4u);
        CHECK(ttrace.tap_visit_ids == (std::array<uint32_t, 4>{5u, 23u, 41u, 48u}));
    }

    // 3j. Packed multi-request prefill across 3 heterogeneous-length prompts (10, 18, 22 -> T=50):
    //     Verify exact per-request token parity vs sequential `run_prefill_step`, shared 48-visit
    //     dense/MoE/LM-head dispatches, per-request causal sconv, and `launch_attn_prefill_packed` seam!
    {
        const std::vector<int32_t> pA(10, 11);
        const std::vector<int32_t> pB(18, 22);
        const std::vector<int32_t> pC(22, 33);
        const std::vector<int32_t>* prompts[3] = {&pA, &pB, &pC};

        graph.set_head_screen_enabled(false);
        rec.pos_dependent_tokens = true;

        std::vector<int32_t> seq_tokens(3, -1);
        std::vector<bool>    seq_eos(3, false);
        for (uint32_t i = 0u; i < 3u; ++i) {
            SequenceKVState* sq = nullptr;
            CHECK(kv_mgr->acquire_slot(100u + i, &sq).ok() && sq != nullptr);
            int32_t t = -1;
            bool e = false;
            CHECK(graph.run_prefill_step(*sq, prompts[i]->data(),
                                         static_cast<uint32_t>(prompts[i]->size()), 0u,
                                         static_cast<uint32_t>(prompts[i]->size()),
                                         greedy, nullptr, 0, 0, false, &t, &e).ok());
            seq_tokens[i] = t;
            seq_eos[i]    = e;
            kv_mgr->release_slot(100u + i);
        }
        CHECK(seq_tokens[0] == 1009 && seq_tokens[1] == 1017 && seq_tokens[2] == 1021);

        SequenceKVState* ps[3] = {nullptr, nullptr, nullptr};
        std::vector<PackedPrefillItem> pitems(3);
        for (uint32_t i = 0u; i < 3u; ++i) {
            CHECK(kv_mgr->acquire_slot(200u + i, &ps[i]).ok() && ps[i] != nullptr);
            pitems[i].slot           = ps[i];
            pitems[i].all_tokens     = prompts[i]->data();
            pitems[i].total_len      = static_cast<uint32_t>(prompts[i]->size());
            pitems[i].pos            = 0u;
            pitems[i].chunk_len      = static_cast<uint32_t>(prompts[i]->size());
            pitems[i].is_final_chunk = true;
            pitems[i].sampling       = greedy;
        }

        const uint32_t app0  = rec.attn_prefill_packed_calls;
        const uint32_t apps0 = rec.attn_prefill_packed_seqs;
        const uint32_t scs0  = rec.sconv_seq_calls;
        const uint32_t ip0   = rec.in_proj_calls;
        const uint32_t vp0   = rec.visit_prep_calls;
        const uint32_t wp0   = rec.wo_proj_calls;
        const uint32_t moe0  = rec.moe_calls;
        const uint32_t lm0   = rec.lm_head_calls;

        PackedPrefillOutcome pout{};
        ForwardTraceStats ptrace{};
        CHECK(graph.run_prefill_packed(pitems, &pout, &ptrace).ok());

        CHECK(pout.first_tokens == seq_tokens);
        CHECK(pout.eos_hits == seq_eos);
        CHECK(ptrace.packed_prefill_calls == 1u);
        CHECK(ptrace.packed_prefill_seqs == 3u);
        CHECK(ptrace.packed_prefill_tokens == 50u);
        CHECK(ptrace.visits_executed == 48u);
        CHECK(rec.attn_prefill_packed_calls - app0 == 48u);
        CHECK(rec.attn_prefill_packed_seqs - apps0 == 48u * 3u);
        CHECK(rec.sconv_seq_calls - scs0 == 96u * 3u);
        CHECK(rec.in_proj_calls - ip0 == 46u);
        CHECK(rec.visit_prep_calls - vp0 == 2u);
        CHECK(rec.wo_proj_calls - wp0 == 48u);
        CHECK(rec.moe_calls - moe0 == 48u);
        CHECK(rec.lm_head_calls - lm0 == 1u);
        CHECK(rec.max_in_proj_rows >= 50u);
        CHECK(ps[0]->seq_len == 10u && ps[1]->seq_len == 18u && ps[2]->seq_len == 22u);

        for (uint32_t i = 0u; i < 3u; ++i) kv_mgr->release_slot(200u + i);
        rec.pos_dependent_tokens = false;
        graph.set_head_screen_enabled(true);
    }

    // 3k. `B >= 8` unlocks `exact_rows = false` WMMA/`hipBLASLt` + `GraphMode::BatchedDecode` `HipGraph`,
    //     while `strict_rows_exact = true` (parity mode) preserves `exact_rows = true`!
    {
        SequenceKVState* bslots[8]{};
        bslots[0] = slot;
        for (uint32_t i = 1u; i < 8u; ++i) {
            CHECK(kv_mgr->acquire_slot(300u + i, &bslots[i]).ok() && bslots[i] != nullptr);
        }

        std::vector<DecodeBatchItem> batch8(8);
        for (uint32_t i = 0u; i < 8u; ++i) {
            batch8[i] = {bslots[i], static_cast<int32_t>(10 + i), 32u + i * 16u,
                         greedy, nullptr, 0, 1u + i, false};
        }

        // (i) Eager B=8 (`strict_rows_exact=false`): exact_rows=false on in_proj/wo_proj/lm_head,
        //     Option-A UnionTable reuse on non-EXL3 NVFP4/MXFP8 MoE (saves 48 build_union launches!),
        //     and 1-launch batched greedy sampler replacing 8 per-slot sampler loops!
        rec.enable_batch_graph = false;
        const uint32_t ip_ef0   = rec.in_proj_exact_false_calls;
        const uint32_t vp_ef0   = rec.visit_prep_exact_false_calls;
        const uint32_t wo_ef0   = rec.wo_proj_exact_false_calls;
        const uint32_t moe_ef0  = rec.moe_exact_false_calls;
        const uint32_t moeft0   = rec.moe_fused_tail_batch_calls;
        const uint32_t urou0    = rec.union_route_calls;
        const uint32_t uabi0    = rec.union_abi_calls;
        const uint32_t lm_ef0   = rec.lm_head_exact_false_calls;
        const uint32_t bg0      = rec.batch_greedy_calls;
        const uint32_t samp0    = rec.sampler_calls;

        DecodeBatchOutcome bout8{};
        ForwardTraceStats btrace8{};
        CHECK(graph.run_decode_batch(batch8, &bout8, &btrace8).ok());
        CHECK(bout8.next_tokens.size() == 8u);
        CHECK(btrace8.batched_decode_rows == 8u);
        CHECK(rec.in_proj_exact_false_calls - ip_ef0 == 46u);
        CHECK(rec.visit_prep_exact_false_calls - vp_ef0 == 2u);
        CHECK(rec.wo_proj_exact_false_calls - wo_ef0 == 48u);
        CHECK(rec.moe_exact_false_calls == moe_ef0); // Non-EXL3 B=8 reuses Option-A UnionTable!
        CHECK(rec.moe_fused_tail_batch_calls - moeft0 == 48u);
        CHECK(rec.union_route_calls - urou0 == 48u);
        CHECK(rec.union_abi_calls - uabi0 == 48u);
        CHECK(rec.lm_head_exact_false_calls - lm_ef0 == 1u);
        CHECK(rec.batch_greedy_calls - bg0 == 1u);
        CHECK(rec.last_batch_greedy_b == 8u);
        CHECK(rec.sampler_calls == samp0);
        CHECK(btrace8.batch_greedy_sampler_calls == 1u);

        // (ii) `GraphMode::BatchedDecode` `HipGraph` capture + 2 replays at B=8 (all-greedy)!
        rec.enable_batch_graph = true;
        const uint64_t gh0   = graph.graph_cache_hits();
        const uint64_t gm0   = graph.graph_cache_misses();
        const uint32_t adev0 = rec.attn_decode_batch_dev_calls;
        const uint32_t sdev0 = rec.sconv_batch_dev_calls;
        for (uint32_t step = 0u; step < 3u; ++step) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                batch8[i].pos = bslots[i]->seq_len;
            }
            DecodeBatchOutcome gbout{};
            ForwardTraceStats gbtrace{};
            CHECK(graph.run_decode_batch(batch8, &gbout, &gbtrace).ok());
            CHECK(gbout.next_tokens.size() == 8u);
            if (step == 0u) {
                CHECK(gbtrace.hip_graph_captures == 1u);
                CHECK(gbtrace.hip_graph_replays == 1u);
            } else {
                CHECK(gbtrace.hip_graph_captures == 0u);
                CHECK(gbtrace.hip_graph_replays == 1u);
            }
        }
        CHECK(graph.graph_cache_misses() == gm0 + 1u);
        CHECK(graph.graph_cache_hits() == gh0 + 2u);
        CHECK(rec.attn_decode_batch_dev_calls - adev0 == 48u);
        CHECK(rec.sconv_batch_dev_calls - sdev0 == 96u);
        rec.enable_batch_graph = false;

        // (iii) Parity mode (`strict_rows_exact = true`) at B=8 MUST keep `exact_rows = true`!
        {
            EngineConfig cfg_strict = cfg;
            cfg_strict.strict_rows_exact = true;
            std::unique_ptr<DeviceArena> arena_strict;
            CHECK(DeviceArena::create(device, arena_bytes, &arena_strict).ok());
            InklingGraph strict_graph(cfg_strict, *weights, device, device.compute_stream(),
                                      rec, *kv_mgr, *arena_strict);
            CHECK(strict_graph.init().ok());

            const uint32_t sip_ef0  = rec.in_proj_exact_false_calls;
            const uint32_t swo_ef0  = rec.wo_proj_exact_false_calls;
            const uint32_t smoe_ef0 = rec.moe_exact_false_calls;
            const uint32_t slm_ef0  = rec.lm_head_exact_false_calls;
            const uint32_t smoeft0  = rec.moe_fused_tail_batch_calls;
            DecodeBatchOutcome sbout{};
            CHECK(strict_graph.run_decode_batch(batch8, &sbout).ok());
            CHECK(rec.in_proj_exact_false_calls == sip_ef0);
            CHECK(rec.wo_proj_exact_false_calls == swo_ef0);
            CHECK(rec.moe_exact_false_calls == smoe_ef0);
            CHECK(rec.lm_head_exact_false_calls == slm_ef0);
            CHECK(rec.moe_fused_tail_batch_calls - smoeft0 == 48u);
        }

        for (uint32_t i = 1u; i < 8u; ++i) kv_mgr->release_slot(300u + i);
    }

    // 3l. Phase 7: Exact Multi-Row NVFP4 HeadScreen (`R=1` decode, `R=2..8` VerifyChain, `B=8` batched decode),
    //     eligibility guards (`T>0`, `logit_bias`, `grammar_mask`, default-OFF `MAGNETO_NVFP4_HEAD_SCREEN`, mixed `ignore_eos`),
    //     1-launch `launch_sample_batch_greedy`, and `prewarm_decode_graphs()` 0-miss HipGraph hits!
    {
        std::unique_ptr<DeviceArena> arena_p7;
        CHECK(DeviceArena::create(device, arena_bytes, &arena_p7).ok());

        // (i) Default OFF (`MAGNETO_NVFP4_HEAD_SCREEN` unset / `0`): MUST NOT build NVFP4 HeadScreen!
        rec.allow_nvfp4_hs = true;
        rec.nvfp4_hs_built = false;
        ::unsetenv("MAGNETO_NVFP4_HEAD_SCREEN");
        {
            const uint32_t bld0 = rec.build_nvfp4_hs_calls;
            InklingGraph default_off_graph(cfg, *weights, device, device.compute_stream(),
                                           rec, *kv_mgr, *arena_p7);
            CHECK(default_off_graph.init().ok());
            CHECK(!default_off_graph.has_nvfp4_head_screen());
            CHECK(rec.build_nvfp4_hs_calls == bld0);
        }
        // Reset bump-pointer DeviceArena before initializing the next InklingGraph on the same arena!
        arena_p7->reset();

        // (ii) Opt-in ON (`MAGNETO_NVFP4_HEAD_SCREEN=1`): `init()` builds NVFP4 HeadScreen;
        //      `prewarm_decode_graphs()` pre-warms `Decode` (`head_mode=4`), `VerifyChain` (`R=2..8`, `head_mode=4`),
        //      AND `BatchedDecode` (`B=4,8`)!
        rec.enable_batch_graph = true;
        rec.nvfp4_hs_built     = false;
        ::setenv("MAGNETO_NVFP4_HEAD_SCREEN", "1", 1);
        InklingGraph p7_graph(cfg, *weights, device, device.compute_stream(),
                              rec, *kv_mgr, *arena_p7);
        const Status p7_init_st = p7_graph.init();
        ::unsetenv("MAGNETO_NVFP4_HEAD_SCREEN");
        CHECK(p7_init_st.ok());
        CHECK(p7_graph.has_nvfp4_head_screen());

        const uint64_t pw_misses0 = p7_graph.graph_cache_misses();
        const uint32_t pw_total = p7_graph.prewarm_decode_graphs(*slot, /*prewarm_verify=*/true);
        CHECK(pw_total >= 26u); // Decode + VerifyChain + BatchedDecode (B=4, 8)
        CHECK(p7_graph.graph_cache_misses() == pw_misses0);

        // (iii) `c=1` Plain Decode (`R=1`): 0-miss HipGraph hit from Token 1 via NVFP4 HeadScreen!
        {
            const uint64_t h0 = p7_graph.graph_cache_hits();
            const uint64_t m0 = p7_graph.graph_cache_misses();
            ForwardTraceStats tr{};
            int32_t tok = -1;
            bool eos = false;
            CHECK(p7_graph.run_decode_step(*slot, 101, slot->seq_len, greedy, nullptr, 0, 1u,
                                           &tok, &eos, &tr).ok());
            CHECK(tok == rec.next_greedy_token);
            CHECK(p7_graph.graph_cache_misses() == m0);
            CHECK(p7_graph.graph_cache_hits() == h0 + 1u);
            CHECK(tr.hip_graph_replays == 1u);
            CHECK(tr.nvfp4_head_screen_calls == 1u);
            CHECK(tr.full_lm_head_calls == 0u);
        }

        // (iv) `c=1` `VerifyChain` (`R=6`): 0-miss HipGraph hit via NVFP4 HeadScreen + verify_from_argmax_ids!
        {
            const uint64_t h0 = p7_graph.graph_cache_hits();
            const uint64_t m0 = p7_graph.graph_cache_misses();
            const int32_t dids5[5] = {500, 501, 502, 503, 504};
            SpecStepOutcome vout{};
            ForwardTraceStats vtr{};
            CHECK(p7_graph.run_spec_verify_step(*slot, 101, slot->seq_len, dids5, nullptr, 5u,
                                                greedy, nullptr, 0, 2u, &vout, &vtr,
                                                /*capture_taps=*/true).ok());
            CHECK(vout.emitted_tokens.size() == rec.mock_verify_accept + 1u);
            CHECK(p7_graph.graph_cache_misses() == m0);
            CHECK(p7_graph.graph_cache_hits() == h0 + 1u);
            CHECK(vtr.hip_graph_replays == 1u);
            CHECK(vtr.nvfp4_head_screen_calls == 1u);
            CHECK(vtr.full_lm_head_calls == 0u);
        }

        // (v) Eligibility guards (eager mode): `T=0` uses NVFP4 HeadScreen; `T>0`, `logit_bias`,
        //     `grammar_mask`, and `set_head_screen_enabled(false)` MUST NEVER use NVFP4 HeadScreen!
        p7_graph.set_hip_graphs_enabled(false);
        {
            const uint32_t nv0 = rec.nvfp4_hs_calls;
            const uint32_t va0 = rec.verify_from_argmax_calls;
            const uint32_t lm0 = rec.lm_head_calls;
            int32_t tok = -1;
            bool eos = false;
            SamplingParams g_ign = greedy;
            g_ign.ignore_eos = true;
            rec.next_greedy_token = kTokEos;
            CHECK(p7_graph.run_decode_step(*slot, 101, slot->seq_len, g_ign, nullptr, 0, 3u,
                                           &tok, &eos).ok());
            CHECK(tok == rec.next_fallback_token); // NVFP4 HeadScreen suppressed EOS directly!
            CHECK(!eos);
            CHECK(rec.nvfp4_hs_calls == nv0 + 1u);
            CHECK(rec.last_nvfp4_hs_rows == 1u);
            CHECK(rec.last_nvfp4_hs_ignore_eos == true);
            CHECK(rec.verify_from_argmax_calls == va0 + 1u);
            CHECK(rec.lm_head_calls == lm0);
            rec.next_greedy_token = 101;

            // T > 0
            CHECK(p7_graph.run_decode_step(*slot, 101, slot->seq_len, sampled, nullptr, 0, 4u,
                                           &tok, &eos).ok());
            CHECK(rec.nvfp4_hs_calls == nv0 + 1u);
            CHECK(rec.lm_head_calls == lm0 + 1u);

            // logit_bias with T=0
            SamplingParams g_bias = greedy;
            g_bias.logit_bias = {{42, 2.0f}};
            CHECK(p7_graph.run_decode_step(*slot, 101, slot->seq_len, g_bias, nullptr, 0, 5u,
                                           &tok, &eos).ok());
            CHECK(rec.nvfp4_hs_calls == nv0 + 1u);
            CHECK(rec.lm_head_calls == lm0 + 2u);

            // grammar_mask with T=0
            const uint32_t gmask_word = 0xFFFFFFFFu;
            CHECK(p7_graph.run_decode_step(*slot, 101, slot->seq_len, greedy, &gmask_word, 1u, 6u,
                                           &tok, &eos).ok());
            CHECK(rec.nvfp4_hs_calls == nv0 + 1u);
            CHECK(rec.lm_head_calls == lm0 + 3u);

            // Disabled head screen at runtime
            p7_graph.set_head_screen_enabled(false);
            CHECK(p7_graph.run_decode_step(*slot, 101, slot->seq_len, greedy, nullptr, 0, 7u,
                                           &tok, &eos).ok());
            CHECK(rec.nvfp4_hs_calls == nv0 + 1u);
            CHECK(rec.lm_head_calls == lm0 + 4u);
            p7_graph.set_head_screen_enabled(true);
        }
        p7_graph.set_hip_graphs_enabled(true);

        // (vi) `run_decode_batch` (`B=8`):
        //      (a) All-greedy uniform `ignore_eos`: 0-miss pre-warmed BatchedDecode HipGraph via NVFP4 HeadScreen!
        //      (b) Mixed `ignore_eos` across slots: falls back cleanly to `lm_head_full` + 1-launch `sample_batch_greedy(bits)`!
        //      (c) Mixed `T > 0` in batch: falls back to per-slot `launch_sample_or_verify` (0 HeadScreen, 0 batch_greedy)!
        {
            SequenceKVState* p7_slots[8]{};
            p7_slots[0] = slot;
            for (uint32_t i = 1u; i < 8u; ++i) {
                CHECK(kv_mgr->acquire_slot(400u + i, &p7_slots[i]).ok() && p7_slots[i] != nullptr);
            }
            std::vector<DecodeBatchItem> b8(8);
            for (uint32_t i = 0u; i < 8u; ++i) {
                b8[i] = {p7_slots[i], static_cast<int32_t>(10 + i), p7_slots[i]->seq_len,
                         greedy, nullptr, 0, 1u + i, false};
            }

            // (a) Uniform greedy B=8 -> 0-miss HipGraph hit via pre-warmed NVFP4 HeadScreen!
            const uint64_t h0 = p7_graph.graph_cache_hits();
            const uint64_t m0 = p7_graph.graph_cache_misses();
            DecodeBatchOutcome bo{};
            ForwardTraceStats btr{};
            CHECK(p7_graph.run_decode_batch(b8, &bo, &btr).ok());
            CHECK(bo.next_tokens.size() == 8u);
            CHECK(p7_graph.graph_cache_misses() == m0);
            CHECK(p7_graph.graph_cache_hits() == h0 + 1u);
            CHECK(btr.hip_graph_replays == 1u);
            CHECK(btr.nvfp4_head_screen_calls == 1u);
            CHECK(btr.full_lm_head_calls == 0u);
            CHECK(btr.batch_greedy_sampler_calls == 0u);

            // (b) Mixed `ignore_eos` across slots (slot 0 `ignore_eos=true`, slot 2 `min_tokens` active):
            //     MUST NOT use uniform HeadScreen; MUST use `lm_head_full` + 1-launch `sample_batch_greedy(0b00000101)`!
            for (uint32_t i = 0u; i < 8u; ++i) b8[i].pos = p7_slots[i]->seq_len;
            b8[0].sampling.ignore_eos = true;
            b8[2].sampling.min_tokens = 100u;
            b8[2].generated_so_far    = 5u;
            const uint32_t nv_m0   = rec.nvfp4_hs_calls;
            const uint32_t bg_m0   = rec.batch_greedy_calls;
            const uint32_t lm_m0   = rec.lm_head_calls;
            const uint32_t samp_m0 = rec.sampler_calls;
            rec.next_greedy_token  = kTokEos;
            DecodeBatchOutcome bo_mix{};
            ForwardTraceStats btr_mix{};
            CHECK(p7_graph.run_decode_batch(b8, &bo_mix, &btr_mix).ok());
            CHECK(rec.nvfp4_hs_calls == nv_m0);
            CHECK(rec.lm_head_calls == lm_m0 + 1u);
            CHECK(rec.batch_greedy_calls == bg_m0 + 1u);
            CHECK(rec.last_batch_greedy_b == 8u);
            CHECK(rec.last_batch_greedy_ign_bits == ((1u << 0u) | (1u << 2u)));
            CHECK(rec.sampler_calls == samp_m0);
            CHECK(bo_mix.next_tokens[0] == rec.next_fallback_token);
            CHECK(bo_mix.next_tokens[1] == kTokEos);
            CHECK(bo_mix.next_tokens[2] == rec.next_fallback_token);
            CHECK(btr_mix.batch_greedy_sampler_calls == 1u);
            rec.next_greedy_token = 101;

            // (c) Mixed `T > 0` in batch -> falls back to per-slot `launch_sample_or_verify`!
            for (uint32_t i = 0u; i < 8u; ++i) {
                b8[i].pos      = p7_slots[i]->seq_len;
                b8[i].sampling = greedy;
            }
            b8[3].sampling = sampled;
            const uint32_t nv_t0   = rec.nvfp4_hs_calls;
            const uint32_t bg_t0   = rec.batch_greedy_calls;
            const uint32_t samp_t0 = rec.sampler_calls;
            DecodeBatchOutcome bo_t{};
            CHECK(p7_graph.run_decode_batch(b8, &bo_t).ok());
            CHECK(rec.nvfp4_hs_calls == nv_t0);
            CHECK(rec.batch_greedy_calls == bg_t0);
            CHECK(rec.sampler_calls - samp_t0 == 8u);

            for (uint32_t i = 1u; i < 8u; ++i) kv_mgr->release_slot(400u + i);
        }

        rec.allow_nvfp4_hs     = false;
        rec.nvfp4_hs_built     = false;
        rec.enable_batch_graph = false;
    }

    kv_mgr->release_slot(0u);

    // 3i. Verify REAL UnifiedKernelRegistry (`MoeDispatcher` + `AttnDispatcher`) initializes cleanly on R9700!
    std::unique_ptr<KernelRegistry> real_reg;
    CHECK(create_kernel_registry(device, &real_reg).ok() && real_reg != nullptr);
    auto* ext_real = dynamic_cast<MagnetoKernelRegistry*>(real_reg.get());
    CHECK(ext_real != nullptr);
    CHECK(ext_real->supports_batched_decode_graph());

    ::unsetenv("MAGNETO_MAX_CHUNK_ROWS");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::cout << "[PASS] test_gpu_graph_and_registry (48 visits, HipGraph+HeadScreen 1 miss / 2 hits + EOS fallback, "
                 "packed prefill 3x heterogeneous, B=4 exact & B=8 WMMA+BatchedDecode HipGraph + strict parity, "
                 "DFlash2 tree plumbing, open_verify, softcap-30, prompt_logprobs, UnifiedKernelRegistry)\n";
    return 0;
}

// ============================================================================
// Test 4: Optional Live `Engine` Smoke Test (when `MAGNETO_TEST_MODEL` is set)
// ============================================================================
int test_live_engine_if_configured() {
    const char* model_path = std::getenv("MAGNETO_TEST_MODEL");
    if (!model_path || model_path[0] == '\0') {
        std::cout << "[SKIP] test_live_engine_if_configured (set MAGNETO_TEST_MODEL to enable)\n";
        return 0;
    }

    EngineConfig cfg{};
    cfg.model_path     = model_path;
    cfg.max_num_seqs   = 2;
    cfg.max_model_len  = 4096;
    cfg.use_hip_graphs = true;
    if (const char* tdir = std::getenv("MAGNETO_TEST_TOKENIZER"); tdir && tdir[0] != '\0') {
        cfg.tokenizer_dir = tdir;
    }

    std::unique_ptr<Engine> engine;
    magneto::inkling2::register_model(magneto::ModelRegistry::global());
    Status st = Engine::create(cfg, &engine);
    CHECK(st.ok() && engine != nullptr);
    CHECK(engine->start().ok());
    CHECK(engine->is_ready());

    const ServerInfo info = engine->server_info();
    CHECK(info.max_model_len == 4096u);
    const PrometheusSnapshot snap0 = engine->metrics_snapshot();
    CHECK(!snap0.spec_enabled);
    CHECK(snap0.vram_used_bytes > 0ULL);

    PromptLogprobsResult plp{};
    CHECK(engine->eval_prompt_logprobs({kTokMsgUser, kTokContentText, 100, 200, 300}, 20u, &plp).ok());
    CHECK(plp.rows.size() == 5u && plp.rows[0].empty() && !plp.rows[4].empty());

    // Generate 8 greedy tokens via Engine::submit
    GenerationRequest req{};
    req.request_id          = 1;
    req.prompt_tokens       = {kTokMsgUser, kTokContentText, 100, 200, 300};
    req.sampling.temperature = 0.0f;
    req.sampling.max_tokens = 8;
    req.sampling.min_tokens = 8;
    req.sampling.ignore_eos = true;

    std::promise<uint32_t> done;
    auto fut = done.get_future();
    std::atomic<uint32_t> cnt{0};
    CHECK(engine->submit(std::move(req), [&](const TokenStreamEvent& ev) {
        cnt.fetch_add(static_cast<uint32_t>(ev.token_ids.size()));
        if (ev.finish_reason != FinishReason::None) {
            done.set_value(cnt.load());
        }
    }).ok());
    const uint32_t emitted = fut.get();
    CHECK(emitted == 8u);

    engine->stop();
    std::cout << "[PASS] test_live_engine_if_configured (device=" << info.device_name
              << ", emitted=" << emitted << ")\n";
    return 0;
}

} // namespace

int main() {
    if (test_adaptive_spec_and_budget() != 0) return 1;
    if (test_gate_g1_inkling2_tiny() != 0) return 1;

    std::unique_ptr<HipDevice> device;
    const Status st = HipDevice::create(0, kDefaultPinnedCapBytes, &device);
    if (!st.ok()) {
        const char* allow = std::getenv("MAGNETO_ALLOW_NO_GPU");
        if (allow && allow[0] == '1') {
            std::cout << "[SKIP] GPU graph tests (MAGNETO_ALLOW_NO_GPU=1: " << st.message << ")\n";
            std::cout << "ALL CPU-ELIGIBLE MODEL FORWARD TESTS PASSED!\n";
            return 0;
        }
        std::cerr << "[FAIL] HipDevice::create(0) failed: " << st.message << "\n";
        return 1;
    }

    std::cout << "Running GPU model forward tests on " << device->caps().name
              << " (" << device->caps().gcn_arch_name << ")\n";
    if (test_gpu_graph_and_registry(*device) != 0) return 1;
    if (test_live_engine_if_configured() != 0) return 1;

    std::cout << "ALL MODEL FORWARD & GATE G1 TESTS PASSED!\n";
    return 0;
}
