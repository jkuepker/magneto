// models/muse_glimmer/src/mg_device_weights.cpp — Zero-mmap pread->pinned->VRAM weight streaming
// for Muse-Glimmer-1.5 target and DFlash-2 assistant checkpoints.

#include "mg_device_weights.hpp"

#include "muse_glimmer/nvfp4.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#define MGW_TRY(expr)                        \
    do {                                     \
        ::magneto::Status _mgw_st = (expr);  \
        if (!_mgw_st.ok()) return _mgw_st;   \
    } while (0)

namespace magneto::muse_glimmer {

namespace {

constexpr uint64_t kStagingBytes = 64ULL << 20; // 64 MiB double-buffered pinned staging

Status stream_bf16_tensor(const SafetensorsIndex& index, const SafetensorsTensorInfo& info,
                          HipDevice& device, const PinnedView& staging, DeviceBuffer* out,
                          uint64_t* total_bytes) {
    if (info.dtype != SafetensorsDType::BF16) {
        return Status::Err(ErrorCode::FormatError, "mg_weights: expected BF16 for " + info.name);
    }
    MGW_TRY(device.alloc_device(info.nbytes(), out));
    MGW_TRY(index.stream_tensor_to_device(info, device.transfer_stream(), staging, out->view()));
    *total_bytes += info.nbytes();
    return Status::Ok();
}

Status stream_nvfp4_window(const SafetensorsIndex& index, const MuseGlimmerPlanEntry& e,
                           const MuseGlimmerWindow& win, HipDevice& device, const PinnedView& staging,
                           MgDeviceNvfp4Linear* out, uint64_t* total_bytes) {
    const uint64_t w_col_begin = win.col_begin / 2u;
    const uint64_t w_col_count = win.col_count / 2u;
    const uint64_t s_col_begin = win.col_begin / kNvfp4Group;
    const uint64_t s_col_count = win.col_count / kNvfp4Group;

    const uint64_t w_bytes = win.row_count * w_col_count;
    const uint64_t s_bytes = win.row_count * s_col_count;
    MGW_TRY(device.alloc_device(w_bytes, &out->weight));
    MGW_TRY(device.alloc_device(s_bytes, &out->block_scale));

    MGW_TRY(index.stream_tensor_2d_cols_to_device(e.weight, device.transfer_stream(), staging, out->weight.view(),
                                                  win.row_begin, win.row_count, w_col_begin, w_col_count, 1u));
    MGW_TRY(index.stream_tensor_2d_cols_to_device(e.block_scale, device.transfer_stream(), staging,
                                                  out->block_scale.view(), win.row_begin, win.row_count,
                                                  s_col_begin, s_col_count, 1u));
    out->scale_2 = e.tensor_scale;
    out->rows    = static_cast<uint32_t>(win.row_count);
    out->cols    = static_cast<uint32_t>(win.col_count);
    *total_bytes += w_bytes + s_bytes;
    return Status::Ok();
}

const SafetensorsTensorInfo* find_prefixed(const SafetensorsIndex& idx, const std::string& name) {
    if (const auto* t = idx.find(name)) return t;
    return idx.find("model." + name);
}

Status read_f32_scalar(const SafetensorsIndex& idx, const SafetensorsTensorInfo& t, float* out) {
    const bool ok_shape = t.shape.empty() || (t.shape.size() == 1 && t.shape[0] == 1);
    if (t.dtype != SafetensorsDType::F32 || !ok_shape) {
        return Status::Err(ErrorCode::FormatError, "mg_dflash: scalar " + t.name + " must be F32 [] or [1]");
    }
    MGW_TRY(idx.pread_tensor(t, out, sizeof(float)));
    if (!std::isfinite(*out) || !(*out > 0.0f)) {
        return Status::Err(ErrorCode::FormatError, "mg_dflash: scalar " + t.name + " must be finite > 0");
    }
    return Status::Ok();
}

Status load_df_nvfp4(const SafetensorsIndex& idx, const std::string& base, uint64_t rows, uint64_t cols,
                     HipDevice& device, const PinnedView& staging, MgDeviceNvfp4Linear* out, uint64_t* total_bytes) {
    const auto* w  = find_prefixed(idx, base + ".weight");
    const auto* s  = find_prefixed(idx, base + ".weight_scale");
    const auto* s2 = find_prefixed(idx, base + ".weight_scale_2");
    if (!w || !s || !s2) {
        return Status::Err(ErrorCode::FormatError, "mg_dflash: missing NVFP4 tensors for " + base);
    }
    if (w->dtype != SafetensorsDType::U8 || w->shape != std::vector<uint64_t>{rows, cols / 2u}) {
        return Status::Err(ErrorCode::FormatError, "mg_dflash: weight shape/dtype mismatch for " + base);
    }
    if (s->dtype != SafetensorsDType::F8_E4M3 || s->shape != std::vector<uint64_t>{rows, cols / kNvfp4Group}) {
        return Status::Err(ErrorCode::FormatError, "mg_dflash: weight_scale shape/dtype mismatch for " + base);
    }
    float sc2 = 0.0f;
    MGW_TRY(read_f32_scalar(idx, *s2, &sc2));
    MGW_TRY(device.alloc_device(w->nbytes(), &out->weight));
    MGW_TRY(device.alloc_device(s->nbytes(), &out->block_scale));
    MGW_TRY(idx.stream_tensor_to_device(*w, device.transfer_stream(), staging, out->weight.view()));
    MGW_TRY(idx.stream_tensor_to_device(*s, device.transfer_stream(), staging, out->block_scale.view()));
    out->scale_2 = sc2;
    out->rows    = static_cast<uint32_t>(rows);
    out->cols    = static_cast<uint32_t>(cols);
    *total_bytes += w->nbytes() + s->nbytes();
    return Status::Ok();
}

Status load_df_bf16(const SafetensorsIndex& idx, const std::string& name, const std::vector<uint64_t>& shape,
                    bool allow_ge_first_dim, HipDevice& device, const PinnedView& staging,
                    DeviceBuffer* out, uint64_t* total_bytes) {
    const auto* t = find_prefixed(idx, name);
    if (!t) return Status::Err(ErrorCode::FormatError, "mg_dflash: missing tensor " + name);
    bool shape_ok = (t->shape.size() == shape.size());
    for (size_t i = 0; shape_ok && i < shape.size(); ++i) {
        if (i == 0 && allow_ge_first_dim) {
            shape_ok = t->shape[i] >= shape[i];
        } else {
            shape_ok = t->shape[i] == shape[i];
        }
    }
    if (t->dtype != SafetensorsDType::BF16 || !shape_ok) {
        return Status::Err(ErrorCode::FormatError, "mg_dflash: shape/dtype mismatch for " + name);
    }
    return stream_bf16_tensor(idx, *t, device, staging, out, total_bytes);
}

} // namespace

Status upload_muse_glimmer_weights(const MuseGlimmerCheckpoint& ckpt, uint32_t rank,
                                   HipDevice& device, MgDeviceTargetWeights* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "upload_muse_glimmer_weights: null out");
    if (rank >= ckpt.plan.tp) {
        return Status::Err(ErrorCode::InvalidArgument, "upload_muse_glimmer_weights: rank >= tp");
    }
    MGW_TRY(device.set_current());

    PinnedBuffer staging;
    const uint64_t stage_sz = std::min(kStagingBytes, device.pinned_pool().capacity_bytes() / 2u);
    MGW_TRY(device.alloc_pinned(std::max<uint64_t>(stage_sz, 4ULL << 20), &staging));

    MgDeviceTargetWeights dst;
    dst.cfg  = ckpt.config;
    dst.tp   = ckpt.plan.tp;
    dst.rank = rank;
    dst.layers.resize(ckpt.config.num_layers);

    for (const MuseGlimmerPlanEntry& e : ckpt.plan.entries) {
        const MuseGlimmerWindow win = shard_window(e, ckpt.plan.tp, rank);
        switch (e.slot) {
            case MuseGlimmerSlot::EmbedTokens:
                dst.vocab_begin = static_cast<uint32_t>(win.row_begin);
                dst.vocab_local = static_cast<uint32_t>(win.row_count);
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.embed_tokens, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::LmHead:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.lm_head, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::FinalNorm:
                MGW_TRY(stream_bf16_tensor(ckpt.index, e.weight, device, staging.view(), &dst.final_norm, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::InputNorm:
                MGW_TRY(stream_bf16_tensor(ckpt.index, e.weight, device, staging.view(), &dst.layers[e.layer].input_ln, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::PostAttentionNorm:
                MGW_TRY(stream_bf16_tensor(ckpt.index, e.weight, device, staging.view(), &dst.layers[e.layer].post_attn_ln, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::PreFeedforwardNorm:
                MGW_TRY(stream_bf16_tensor(ckpt.index, e.weight, device, staging.view(), &dst.layers[e.layer].pre_ffn_ln, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::PostFeedforwardNorm:
                MGW_TRY(stream_bf16_tensor(ckpt.index, e.weight, device, staging.view(), &dst.layers[e.layer].post_ffn_ln, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::AttnQ:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].q_proj, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::AttnGate:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].gate_proj_attn, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::AttnK:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].k_proj, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::AttnV:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].v_proj, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::AttnO:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].o_proj, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::MlpGate:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].mlp_gate_proj, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::MlpUp:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].mlp_up_proj, &dst.total_bytes));
                break;
            case MuseGlimmerSlot::MlpDown:
                MGW_TRY(stream_nvfp4_window(ckpt.index, e, win, device, staging.view(), &dst.layers[e.layer].mlp_down_proj, &dst.total_bytes));
                break;
        }
    }

    MGW_TRY(device.transfer_stream().synchronize());
    *out = std::move(dst);
    return Status::Ok();
}

Status MgDFlashConfig::load_file(const std::string& dir, MgDFlashConfig* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "MgDFlashConfig::load_file: null out");
    std::filesystem::path p(dir);
    std::error_code ec;
    if (std::filesystem::is_directory(p, ec)) p /= "config.json";
    std::ifstream f(p, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "MgDFlashConfig: cannot read " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();

    simdjson::dom::parser parser;
    simdjson::padded_string padded(ss.str());
    simdjson::dom::element root;
    if (auto err = parser.parse(padded).get(root)) {
        return Status::Err(ErrorCode::FormatError, std::string("MgDFlashConfig: ") + simdjson::error_message(err));
    }
    simdjson::dom::object obj;
    if (root.get(obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::FormatError, "MgDFlashConfig: root must be object");
    }

    MgDFlashConfig c;
    auto opt_u32 = [](simdjson::dom::object o, const char* k, uint32_t* dst) {
        uint64_t v = 0;
        if (o[k].get(v) == simdjson::SUCCESS && v > 0 && v <= UINT32_MAX) *dst = static_cast<uint32_t>(v);
    };
    opt_u32(obj, "num_hidden_layers", &c.num_layers);
    opt_u32(obj, "hidden_size", &c.hidden_size);
    opt_u32(obj, "intermediate_size", &c.intermediate_size);
    opt_u32(obj, "num_attention_heads", &c.num_q_heads);
    opt_u32(obj, "num_key_value_heads", &c.num_kv_heads);
    opt_u32(obj, "head_dim", &c.head_dim);
    opt_u32(obj, "vocab_size", &c.vocab_size);
    opt_u32(obj, "sliding_window", &c.sliding_window);

    double d = 0.0;
    if (obj["rms_norm_eps"].get(d) == simdjson::SUCCESS && d > 0.0) c.rms_norm_eps = static_cast<float>(d);
    if (obj["rope_theta"].get(d) == simdjson::SUCCESS && d > 0.0) c.rope_theta = static_cast<float>(d);
    simdjson::dom::object rp;
    if (obj["rope_parameters"].get(rp) == simdjson::SUCCESS) {
        if (rp["rope_theta"].get(d) == simdjson::SUCCESS && d > 0.0) c.rope_theta = static_cast<float>(d);
    }
    bool ic = false;
    if (obj["is_causal"].get(ic) == simdjson::SUCCESS) c.is_causal = ic;

    simdjson::dom::object dc;
    if (obj["dflash_config"].get(dc) == simdjson::SUCCESS) {
        opt_u32(dc, "block_size", &c.block_size);
        opt_u32(dc, "conv_kernel_size", &c.conv_kernel_size);
        opt_u32(dc, "conv_group_size", &c.conv_group_size);
        opt_u32(dc, "selector_rank", &c.selector_rank);
        opt_u32(dc, "selector_top_k", &c.selector_top_k);
        int64_t mid = 0;
        if (dc["mask_token_id"].get(mid) == simdjson::SUCCESS && mid >= 0) {
            c.mask_token_id = static_cast<int32_t>(mid);
        }
        simdjson::dom::array arr;
        if (dc["target_layer_ids"].get(arr) == simdjson::SUCCESS) {
            c.target_layer_ids.clear();
            for (simdjson::dom::element el : arr) {
                uint64_t lv = 0;
                if (el.get(lv) == simdjson::SUCCESS) c.target_layer_ids.push_back(static_cast<uint32_t>(lv));
            }
        }
    }
    if (c.target_layer_ids.empty() || c.num_layers == 0 || c.hidden_size == 0 || c.head_dim == 0 ||
        c.conv_group_size == 0 || (c.hidden_size % c.conv_group_size) != 0) {
        return Status::Err(ErrorCode::FormatError, "MgDFlashConfig: invalid geometry");
    }
    *out = std::move(c);
    return Status::Ok();
}

Status load_muse_glimmer_dflash_weights(const std::string& dir, HipDevice& device,
                                        MgDFlashDeviceWeights* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "load_muse_glimmer_dflash_weights: null out");
    MGW_TRY(device.set_current());

    MgDFlashDeviceWeights w;
    MGW_TRY(MgDFlashConfig::load_file(dir, &w.cfg));

    SafetensorsIndex idx;
    MGW_TRY(SafetensorsIndex::load_directory_index(dir, &idx));

    PinnedBuffer staging;
    const uint64_t stage_sz = std::min(kStagingBytes, device.pinned_pool().capacity_bytes() / 2u);
    MGW_TRY(device.alloc_pinned(std::max<uint64_t>(stage_sz, 4ULL << 20), &staging));

    const uint64_t H   = w.cfg.hidden_size;
    const uint64_t I   = w.cfg.intermediate_size;
    const uint64_t Q   = static_cast<uint64_t>(w.cfg.num_q_heads) * w.cfg.head_dim;
    const uint64_t KV  = static_cast<uint64_t>(w.cfg.num_kv_heads) * w.cfg.head_dim;
    const uint64_t T   = w.cfg.target_layer_ids.size();
    const uint64_t G   = H / w.cfg.conv_group_size;
    const uint64_t Kc  = w.cfg.conv_kernel_size;
    const uint64_t Kpn = 2u * Kc * G;
    const uint64_t R   = w.cfg.selector_rank;

    MGW_TRY(load_df_nvfp4(idx, "fc", H, T * H, device, staging.view(), &w.fc, &w.total_bytes));
    MGW_TRY(load_df_bf16(idx, "hidden_norm.weight", {H}, false, device, staging.view(), &w.hidden_norm, &w.total_bytes));
    MGW_TRY(load_df_bf16(idx, "norm.weight", {H}, false, device, staging.view(), &w.final_norm, &w.total_bytes));
    MGW_TRY(load_df_bf16(idx, "candidate_selector.hidden_projection.weight", {R, H}, false, device, staging.view(),
                         &w.sel_hidden_proj, &w.total_bytes));
    MGW_TRY(load_df_bf16(idx, "candidate_selector.predecessor_codebook", {w.cfg.vocab_size, R}, true, device,
                         staging.view(), &w.sel_pred_codebook, &w.total_bytes));
    MGW_TRY(load_df_bf16(idx, "candidate_selector.successor_codebook", {w.cfg.vocab_size, R}, true, device,
                         staging.view(), &w.sel_succ_codebook, &w.total_bytes));

    w.layers.resize(w.cfg.num_layers);
    for (uint32_t l = 0; l < w.cfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& L = w.layers[l];
        MGW_TRY(load_df_bf16(idx, p + "input_layernorm.weight", {H}, false, device, staging.view(), &L.input_ln, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "post_attention_layernorm.weight", {H}, false, device, staging.view(), &L.post_attn_ln, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "self_attn.q_norm.weight", {w.cfg.head_dim}, false, device, staging.view(), &L.q_norm, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "self_attn.k_norm.weight", {w.cfg.head_dim}, false, device, staging.view(), &L.k_norm, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "attention_conv.base_kernel", {2u, Kc, H}, false, device, staging.view(), &L.attn_conv_base, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "attention_conv.kernel_projection.weight", {Kpn, H}, false, device, staging.view(), &L.attn_conv_kp, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "mlp_conv.base_kernel", {2u, Kc, H}, false, device, staging.view(), &L.mlp_conv_base, &w.total_bytes));
        MGW_TRY(load_df_bf16(idx, p + "mlp_conv.kernel_projection.weight", {Kpn, H}, false, device, staging.view(), &L.mlp_conv_kp, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "self_attn.q_proj", Q, H, device, staging.view(), &L.q_proj, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "self_attn.k_proj", KV, H, device, staging.view(), &L.k_proj, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "self_attn.v_proj", KV, H, device, staging.view(), &L.v_proj, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "self_attn.o_proj", H, Q, device, staging.view(), &L.o_proj, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "mlp.gate_proj", I, H, device, staging.view(), &L.mlp_gate_proj, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "mlp.up_proj", I, H, device, staging.view(), &L.mlp_up_proj, &w.total_bytes));
        MGW_TRY(load_df_nvfp4(idx, p + "mlp.down_proj", H, I, device, staging.view(), &L.mlp_down_proj, &w.total_bytes));
    }

    MGW_TRY(device.transfer_stream().synchronize());
    *out = std::move(w);
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
