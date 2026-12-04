// models/inkling2/src/dflash_drafter.cpp — Discrete-VRAM ROCm/HIP QAT DFlash2 Block-Diffusion Drafter

#include "dflash_drafter.hpp"
#include "inkling2/constants.hpp"

#include "dflash_launchers.hpp"
#include "fitq_launchers.hpp"

#include <simdjson.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace magneto {
using namespace magneto::inkling2;

namespace {

inline constexpr uint64_t kDefaultStagingBytes = 16ULL << 20; // 16 MiB bounded streaming buffer
inline constexpr uint64_t kPinnedIoBytes       = 4096ULL;     // 4 KiB async H2D anchor ring
inline constexpr uint64_t kMaxSafeTensorsHdr   = 64ULL << 20; // 64 MiB safety cap

inline constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

bool pread_exact(int fd, void* dst, uint64_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
}

Status stream_range_to_vram(int fd,
                            uint64_t file_offset,
                            uint64_t nbytes,
                            const DeviceView& dst_vram,
                            uint64_t dst_offset,
                            PinnedBuffer& staging,
                            HipStream& xfer) {
    if (nbytes == 0u) return Status::Ok();
    if (!dst_vram.valid() || dst_offset + nbytes > dst_vram.size) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 stream_range_to_vram: destination out of bounds");
    }
    if (!staging.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 stream_range_to_vram: invalid staging buffer");
    }

    const uint64_t chunk_cap = staging.size();
    uint64_t done = 0u;
    while (done < nbytes) {
        const uint64_t chunk = std::min<uint64_t>(chunk_cap, nbytes - done);
        if (!pread_exact(fd, staging.host_ptr(), chunk, file_offset + done)) {
            return Status::Err(ErrorCode::IoError, "DFlash2 pread failed while streaming safetensors payload");
        }
        Status st = xfer.upload_async(staging.view(0u, chunk),
                                      dst_vram.slice(dst_offset + done, chunk),
                                      chunk);
        if (!st.ok()) return st;
        st = xfer.synchronize();
        if (!st.ok()) return st;
        done += chunk;
    }
    return Status::Ok();
}

struct SafeTensorInfo {
    std::string           dtype;
    std::vector<uint64_t> shape;
    uint64_t              begin_off = 0u;
    uint64_t              end_off   = 0u;

    uint64_t nbytes() const noexcept {
        return (end_off >= begin_off) ? (end_off - begin_off) : 0u;
    }
};

bool get_u32_field(simdjson::dom::object obj, const char* key, uint32_t* out) noexcept {
    uint64_t uval = 0u;
    if (obj[key].get_uint64().get(uval) == simdjson::SUCCESS) {
        *out = static_cast<uint32_t>(uval);
        return true;
    }
    int64_t ival = 0;
    if (obj[key].get_int64().get(ival) == simdjson::SUCCESS && ival >= 0) {
        *out = static_cast<uint32_t>(ival);
        return true;
    }
    return false;
}

bool get_f32_field(simdjson::dom::object obj, const char* key, float* out) noexcept {
    double dval = 0.0;
    if (obj[key].get_double().get(dval) == simdjson::SUCCESS && std::isfinite(dval)) {
        *out = static_cast<float>(dval);
        return true;
    }
    int64_t ival = 0;
    if (obj[key].get_int64().get(ival) == simdjson::SUCCESS) {
        *out = static_cast<float>(ival);
        return true;
    }
    return false;
}

Status validate_dflash_config(const DFlashConfig& cfg) {
    if (cfg.num_layers == 0u || cfg.num_layers > DFlash2Drafter::kMaxLayers) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: unsupported num_hidden_layers");
    }
    if (cfg.hidden_size == 0u || (cfg.hidden_size % 16u) != 0u || cfg.hidden_size > 4096u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: hidden_size must be a multiple of 16 in (0, 4096]");
    }
    if (cfg.conv_group_size != 16u || (cfg.hidden_size % cfg.conv_group_size) != 0u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: conv_group_size must be 16 dividing hidden_size");
    }
    if (cfg.conv_kernel_size == 0u || cfg.conv_kernel_size > 2u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: conv_kernel_size must be 1 or 2");
    }
    if (cfg.num_kv_heads == 0u || cfg.num_q_heads < cfg.num_kv_heads ||
        (cfg.num_q_heads % cfg.num_kv_heads) != 0u || (cfg.num_q_heads / cfg.num_kv_heads) > 4u ||
        cfg.num_q_heads > 32u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: invalid GQA head configuration");
    }
    if (cfg.head_dim != 128u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: head_dim must be 128");
    }
    if (cfg.intermediate_size == 0u || (cfg.intermediate_size % 16u) != 0u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: intermediate_size must be a multiple of 16");
    }
    if (cfg.selector_rank == 0u || cfg.selector_rank > 256u || (cfg.selector_rank % 4u) != 0u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: selector_rank must be a multiple of 4 in (0, 256]");
    }
    if (cfg.selector_top_k == 0u || cfg.selector_top_k > k_dflash::kDFlashTopK) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: selector_top_k must be in [1, 16]");
    }
    if (cfg.vocab_size_padded == 0u || cfg.vocab_size_real == 0u ||
        cfg.vocab_size_real > cfg.vocab_size_padded) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: invalid vocab_size configuration");
    }
    if (cfg.sliding_window == 0u) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: sliding_window must be > 0");
    }
    return Status::Ok();
}

Status parse_config_object(simdjson::dom::object obj, DFlashConfig* cfg) {
    (void)get_u32_field(obj, "hidden_size", &cfg->hidden_size);
    (void)get_u32_field(obj, "num_hidden_layers", &cfg->num_layers);
    (void)get_u32_field(obj, "num_attention_heads", &cfg->num_q_heads);
    (void)get_u32_field(obj, "num_key_value_heads", &cfg->num_kv_heads);
    (void)get_u32_field(obj, "head_dim", &cfg->head_dim);
    (void)get_u32_field(obj, "intermediate_size", &cfg->intermediate_size);
    (void)get_u32_field(obj, "sliding_window", &cfg->sliding_window);
    if (get_u32_field(obj, "vocab_size", &cfg->vocab_size_padded)) {
        if (cfg->vocab_size_real > cfg->vocab_size_padded) {
            cfg->vocab_size_real = cfg->vocab_size_padded;
        }
    }
    (void)get_u32_field(obj, "vocab_size_real", &cfg->vocab_size_real);
    (void)get_f32_field(obj, "rms_norm_eps", &cfg->rms_norm_eps);
    (void)get_f32_field(obj, "rope_theta", &cfg->rope_theta);

    simdjson::dom::object rope_obj;
    if (obj["rope_parameters"].get_object().get(rope_obj) == simdjson::SUCCESS) {
        (void)get_f32_field(rope_obj, "rope_theta", &cfg->rope_theta);
    }

    simdjson::dom::object df_obj;
    if (obj["dflash_config"].get_object().get(df_obj) == simdjson::SUCCESS) {
        (void)get_u32_field(df_obj, "block_size", &cfg->block_size);
        (void)get_u32_field(df_obj, "conv_group_size", &cfg->conv_group_size);
        (void)get_u32_field(df_obj, "conv_kernel_size", &cfg->conv_kernel_size);
        (void)get_u32_field(df_obj, "mask_token_id", &cfg->mask_token_id);
        (void)get_u32_field(df_obj, "selector_rank", &cfg->selector_rank);
        (void)get_u32_field(df_obj, "selector_top_k", &cfg->selector_top_k);
        (void)get_f32_field(df_obj, "final_logit_softcapping", &cfg->softcap);

        std::string_view mode_sv;
        if (df_obj["selector_softcap_mode"].get_string().get(mode_sv) == simdjson::SUCCESS) {
            cfg->after_correction = (mode_sv == "after_correction");
        }

        simdjson::dom::array taps_arr;
        if (df_obj["target_layer_ids"].get_array().get(taps_arr) == simdjson::SUCCESS) {
            uint32_t idx = 0u;
            for (simdjson::dom::element el : taps_arr) {
                uint64_t tid = 0u;
                if (idx < 4u && el.get_uint64().get(tid) == simdjson::SUCCESS) {
                    cfg->target_layer_ids[idx++] = static_cast<uint32_t>(tid);
                }
            }
        }
    }

    return validate_dflash_config(*cfg);
}

Status parse_config_json(const std::string& path, DFlashConfig* cfg) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return Status::Err(ErrorCode::IoError, "DFlash2: unable to open config.json: " + path);
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (raw.empty()) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: empty config.json: " + path);
    }

    simdjson::dom::parser parser;
    simdjson::padded_string padded(raw.data(), raw.size());
    simdjson::dom::element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: invalid JSON in config.json");
    }
    simdjson::dom::object obj;
    if (root.get_object().get(obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: config.json root must be an object");
    }
    return parse_config_object(obj, cfg);
}

std::string resolve_fitq_drafter_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_regular_file(p, ec)) {
        if (path.size() >= 5u && path.compare(path.size() - 5u, 5u, ".fitq") == 0) {
            return path;
        }
        ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
        if (fd.fd >= 0) {
            char magic[4]{};
            if (::pread(fd.fd, magic, 4, 0) == 4 &&
                magic[0] == 'F' && magic[1] == 'I' && magic[2] == 'T' && magic[3] == 'Q') {
                return path;
            }
        }
        return {};
    }
    if (fs::is_directory(p, ec)) {
        if (fs::exists(p / "model.safetensors", ec)) {
            return {};
        }
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() == ".fitq") {
                return entry.path().string();
            }
        }
    }
    return {};
}

Status parse_fitq_drafter_config(const FitqFile& ff, const std::filesystem::path& drafter_dir, DFlashConfig* cfg) {
    // 1. Prefer embedded `meta.drafter.source.config` from the `.fitq` canonical JSON header.
    if (ff.header_bytes() > 0u && ff.header_bytes() <= kMaxSafeTensorsHdr) {
        ScopedFd fd(::open(ff.file_path().c_str(), O_RDONLY | O_CLOEXEC));
        if (fd.fd >= 0) {
            std::string hdr(static_cast<size_t>(ff.header_bytes()), '\0');
            if (pread_exact(fd.fd, hdr.data(), ff.header_bytes(), 16ULL)) {
                simdjson::dom::parser parser;
                simdjson::padded_string padded(hdr.data(), hdr.size());
                simdjson::dom::element root;
                if (parser.parse(padded).get(root) == simdjson::SUCCESS) {
                    simdjson::dom::object cfg_obj;
                    if (root["meta"]["drafter"]["source"]["config"].get_object().get(cfg_obj) == simdjson::SUCCESS) {
                        return parse_config_object(cfg_obj, cfg);
                    }
                }
            }
        }
    }
    // 2. Fallback to sibling `config.json` if present.
    std::error_code ec;
    const auto cfg_path = drafter_dir / "config.json";
    if (std::filesystem::exists(cfg_path, ec)) {
        return parse_config_json(cfg_path.string(), cfg);
    }
    // 3. Otherwise validate default Inkling-2-Mini DFlash2 dimensions.
    return validate_dflash_config(*cfg);
}

Status parse_safetensors_header(const std::string& hdr_json,
                                uint64_t payload_bytes,
                                std::unordered_map<std::string, SafeTensorInfo>* out) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(hdr_json.data(), hdr_json.size());
    simdjson::dom::element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: failed to parse safetensors JSON header");
    }
    simdjson::dom::object root_obj;
    if (root.get_object().get(root_obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::FormatError, "DFlash2: safetensors header root is not an object");
    }

    for (auto [key, val] : root_obj) {
        if (key == "__metadata__") continue;
        simdjson::dom::object tobj;
        if (val.get_object().get(tobj) != simdjson::SUCCESS) continue;

        SafeTensorInfo info{};
        std::string_view dt_sv;
        if (tobj["dtype"].get_string().get(dt_sv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "DFlash2: tensor missing dtype: " + std::string(key));
        }
        info.dtype.assign(dt_sv.data(), dt_sv.size());

        simdjson::dom::array shape_arr;
        if (tobj["shape"].get_array().get(shape_arr) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "DFlash2: tensor missing shape: " + std::string(key));
        }
        for (simdjson::dom::element dim_el : shape_arr) {
            uint64_t d = 0u;
            if (dim_el.get_uint64().get(d) != simdjson::SUCCESS) {
                return Status::Err(ErrorCode::FormatError, "DFlash2: invalid shape dim: " + std::string(key));
            }
            info.shape.push_back(d);
        }

        simdjson::dom::array off_arr;
        if (tobj["data_offsets"].get_array().get(off_arr) != simdjson::SUCCESS || off_arr.size() != 2u) {
            return Status::Err(ErrorCode::FormatError, "DFlash2: invalid data_offsets: " + std::string(key));
        }
        uint64_t b_off = 0u;
        uint64_t e_off = 0u;
        if (off_arr.at(0).get_uint64().get(b_off) != simdjson::SUCCESS ||
            off_arr.at(1).get_uint64().get(e_off) != simdjson::SUCCESS ||
            b_off > e_off || e_off > payload_bytes) {
            return Status::Err(ErrorCode::FormatError, "DFlash2: out-of-range data_offsets: " + std::string(key));
        }
        info.begin_off = b_off;
        info.end_off   = e_off;
        (*out)[std::string(key)] = std::move(info);
    }
    return Status::Ok();
}

} // namespace

// ============================================================================
// Lifecycle & Weight Streaming Loader
// ============================================================================
void DFlash2Drafter::clear_hip_graphs() noexcept {
    graph_entries_.clear();
    graph_hits_   = 0u;
    graph_misses_ = 0u;
}

void DFlash2Drafter::reset() noexcept {
    clear_hip_graphs();
    ready_             = false;
    loaded_nvfp4_qat_  = false;
    loaded_fitq_       = false;
    weight_vram_bytes_ = 0u;
    scratch_vram_bytes_= 0u;
    last_head_vocab_   = 0u;
    anchor_ring_idx_   = 0u;
    shortlist_vocab_   = 0u;
    shortlist_host_.clear();
    shortlist_ids_.reset();
    fc_.w.reset();
    fc_.sc.reset();
    fc_.is_nvfp4 = false;
    fc_.is_fitq  = false;
    fc_.fitq_parts.clear();
    hidden_norm_w_.reset();
    final_norm_w_.reset();
    sel_proj_.w.reset();
    sel_proj_.sc.reset();
    sel_proj_.is_nvfp4 = false;
    sel_proj_.is_fitq  = false;
    sel_proj_.fitq_parts.clear();
    sel_pred_cb_.reset();
    sel_succ_cb_.reset();
    layers_.clear();
    cursors_.clear();
    kv_slots_.clear();
    scratch_taps_cat_.reset();
    scratch_h_ctx_.reset();
    scratch_kv_ingest_.reset();
    scratch_x_[0].reset();
    scratch_x_[1].reset();
    scratch_n_.reset();
    scratch_dyn_.reset();
    scratch_c_.reset();
    scratch_qkv_.reset();
    scratch_q_rot_.reset();
    scratch_attn_ml_.reset();
    scratch_attn_acc_.reset();
    scratch_attn_out_.reset();
    scratch_o_out_.reset();
    scratch_mlp_mid_.reset();
    scratch_h_final_.reset();
    scratch_sel_proj_.reset();
    scratch_base_logits_.reset();
    scratch_s1_ids_.reset();
    scratch_s1_vals_.reset();
    scratch_cand_ids_.reset();
    scratch_cand_base_.reset();
    scratch_cand_probs_.reset();
    scratch_tree_out_.reset();
    scratch_tree_cand_ids_.reset();
    scratch_tree_cand_probs_.reset();
    scratch_anchor_ids_.reset();
    d_step_params_.reset();
    scratch_fitq_a8_.reset();
    scratch_fitq_amax_.reset();
    scratch_fitq_suma_.reset();
    scratch_fitq_up_.reset();
    pinned_io_.reset();
    device_ = nullptr;
}

bool DFlash2Drafter::supports_head_kind(QuantKind qk) const noexcept {
    switch (qk) {
        case QuantKind::None:
        case QuantKind::P12_Lossless:
        case QuantKind::FP8_PerRow:
        case QuantKind::NVFP4_G16:
        case QuantKind::NVFP4_AWQ_GPTQ:
            return true;
        default:
            return false;
    }
}

Status DFlash2Drafter::load_and_init(const std::string& model_dir,
                                     HipDevice& device,
                                     uint32_t max_seqs) {
    reset();

    if (model_dir.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2: empty model_dir");
    }
    device_   = &device;
    max_seqs_ = std::max<uint32_t>(1u, max_seqs);
    cfg_      = DFlashConfig{};

    HipStream& xfer = device.transfer_stream();
    auto alloc_weight_buf = [&](uint64_t bytes, DeviceBuffer* out) -> Status {
        Status as = device.alloc_device(bytes, out);
        if (as.ok()) weight_vram_bytes_ += bytes;
        return as;
    };

    const std::string fitq_path = resolve_fitq_drafter_path(model_dir);
    const std::filesystem::path drafter_dir =
        fitq_path.empty() ? std::filesystem::path(model_dir) : std::filesystem::path(fitq_path).parent_path();

    Status st = Status::Ok();
    if (!fitq_path.empty()) {
        try {
            FitqOpenOptions fopts{};
            fopts.verify_payload_sha256 = false;
            fopts.verify_source_files   = false;
            fopts.allow_partial         = false;
            fopts.enforce_engine_blocks = true;
            FitqFile ff = FitqFile::open(fitq_path, fopts);

            st = parse_fitq_drafter_config(ff, drafter_dir, &cfg_);
            if (!st.ok()) return st;

            const uint32_t H      = cfg_.hidden_size;
            const uint32_t I      = cfg_.intermediate_size;
            const uint32_t G      = H / cfg_.conv_group_size;
            const uint32_t kp_dim = 2u * cfg_.conv_kernel_size * G;
            const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
            const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

            auto load_fitq_bf16 = [&](const std::string& name, uint64_t expected_elems, DeviceBuffer* out) -> Status {
                const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
                const uint64_t expected_bytes = expected_elems * sizeof(uint16_t);
                if (rec.kind != FitqStorageKind::Exact || rec.exact_dtype != FitqExactDType::BF16) {
                    return Status::Err(ErrorCode::FormatError, "DFlash2 FITQ: expected exact BF16 tensor: " + name);
                }
                FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, name, device, device.pinned_pool());
                if (tv.data.size() != expected_bytes) {
                    return Status::Err(ErrorCode::FormatError, "DFlash2 FITQ: BF16 byte mismatch: " + name);
                }
                weight_vram_bytes_ += tv.vram_bytes();
                *out = std::move(tv.data);
                return Status::Ok();
            };

            auto load_fitq_linear = [&](const std::vector<std::string>& prefixes,
                                        const std::vector<uint32_t>& row_counts,
                                        uint32_t K,
                                        LinearWeight* out) -> Status {
                out->w.reset();
                out->sc.reset();
                out->is_nvfp4 = false;
                out->is_fitq  = true;
                out->fitq_parts.clear();
                out->fitq_parts.reserve(prefixes.size());

                for (size_t i = 0u; i < prefixes.size(); ++i) {
                    const std::string tname = prefixes[i] + ".weight";
                    const FitqTensorRecord& rec = ff.require_tensor(tname, /*require_known=*/true);
                    if (rec.kind != FitqStorageKind::Packed && rec.kind != FitqStorageKind::Plain8) {
                        return Status::Err(ErrorCode::FormatError,
                                           "DFlash2 FITQ: expected packed/plain8 linear weight: " + tname);
                    }
                    if (rec.shape.size() != 2u ||
                        rec.shape[0] != static_cast<uint64_t>(row_counts[i]) ||
                        rec.shape[1] != static_cast<uint64_t>(K)) {
                        return Status::Err(ErrorCode::FormatError,
                                           "DFlash2 FITQ: shape mismatch for linear weight: " + tname);
                    }
                    FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, tname, device, device.pinned_pool());
                    weight_vram_bytes_ += tv.vram_bytes();

                    FitqLinearPart part{};
                    part.payload      = std::move(tv.data);
                    part.s_row        = std::move(tv.s_row);
                    part.sign_in      = std::move(tv.sign_in);
                    part.out_signs    = std::move(tv.out_signs);
                    part.sign_in_name = rec.sign_in;
                    part.rows         = row_counts[i];
                    part.cols         = K;
                    part.rot_in       = rec.rot_in;
                    part.rot_out      = rec.rot_out;
                    part.unit         = rec.unit;
                    part.kind         = rec.kind;
                    part.code         = rec.code;
                    out->fitq_parts.push_back(std::move(part));
                }
                return Status::Ok();
            };

            st = load_fitq_linear({"fc"}, {H}, 4u * H, &fc_);
            if (!st.ok()) return st;
            st = load_fitq_bf16("hidden_norm.weight", H, &hidden_norm_w_);
            if (!st.ok()) return st;
            st = load_fitq_bf16("norm.weight", H, &final_norm_w_);
            if (!st.ok()) return st;
            st = load_fitq_linear({"candidate_selector.hidden_projection"}, {cfg_.selector_rank}, H, &sel_proj_);
            if (!st.ok()) return st;
            st = load_fitq_bf16("candidate_selector.predecessor_codebook",
                                static_cast<uint64_t>(cfg_.vocab_size_padded) * cfg_.selector_rank,
                                &sel_pred_cb_);
            if (!st.ok()) return st;
            st = load_fitq_bf16("candidate_selector.successor_codebook",
                                static_cast<uint64_t>(cfg_.vocab_size_padded) * cfg_.selector_rank,
                                &sel_succ_cb_);
            if (!st.ok()) return st;

            layers_.resize(cfg_.num_layers);
            for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
                const std::string lp = "layers." + std::to_string(l) + ".";
                LayerWeights& lw = layers_[l];

                st = load_fitq_bf16(lp + "input_layernorm.weight", H, &lw.ln1);
                if (!st.ok()) return st;
                st = load_fitq_bf16(lp + "post_attention_layernorm.weight", H, &lw.ln2);
                if (!st.ok()) return st;
                st = load_fitq_bf16(lp + "self_attn.q_norm.weight", cfg_.head_dim, &lw.q_norm);
                if (!st.ok()) return st;
                st = load_fitq_bf16(lp + "self_attn.k_norm.weight", cfg_.head_dim, &lw.k_norm);
                if (!st.ok()) return st;

                st = load_fitq_linear({lp + "self_attn.q_proj", lp + "self_attn.k_proj", lp + "self_attn.v_proj"},
                                      {q_dim, kv_dim, kv_dim}, H, &lw.qkv);
                if (!st.ok()) return st;
                st = load_fitq_linear({lp + "self_attn.o_proj"}, {H}, q_dim, &lw.o);
                if (!st.ok()) return st;

                st = load_fitq_linear({lp + "mlp.gate_proj", lp + "mlp.up_proj"}, {I, I}, H, &lw.gu);
                if (!st.ok()) return st;
                st = load_fitq_linear({lp + "mlp.down_proj"}, {H}, I, &lw.down);
                if (!st.ok()) return st;

                st = load_fitq_linear({lp + "attention_conv.kernel_projection"}, {kp_dim}, H, &lw.aconv.kp);
                if (!st.ok()) return st;
                st = load_fitq_bf16(lp + "attention_conv.base_kernel",
                                    static_cast<uint64_t>(2u) * cfg_.conv_kernel_size * H,
                                    &lw.aconv.base_bf16);
                if (!st.ok()) return st;

                st = load_fitq_linear({lp + "mlp_conv.kernel_projection"}, {kp_dim}, H, &lw.mconv.kp);
                if (!st.ok()) return st;
                st = load_fitq_bf16(lp + "mlp_conv.base_kernel",
                                    static_cast<uint64_t>(2u) * cfg_.conv_kernel_size * H,
                                    &lw.mconv.base_bf16);
                if (!st.ok()) return st;
            }

            loaded_fitq_      = true;
            loaded_nvfp4_qat_ = false;
        } catch (const std::exception& e) {
            return Status::Err(ErrorCode::FormatError, std::string("DFlash2 FITQ load failed: ") + e.what());
        }
    } else {
        st = parse_config_json(model_dir + "/config.json", &cfg_);
        if (!st.ok()) return st;

        const std::string st_path = model_dir + "/model.safetensors";
        ScopedFd sfd(::open(st_path.c_str(), O_RDONLY | O_CLOEXEC));
        if (sfd.fd < 0) {
            return Status::Err(ErrorCode::IoError, "DFlash2: unable to open model.safetensors: " + st_path);
        }

        struct stat fst{};
        if (::fstat(sfd.fd, &fst) != 0 || fst.st_size < 16) {
            return Status::Err(ErrorCode::IoError, "DFlash2: fstat failed or truncated model.safetensors");
        }
        const uint64_t file_size = static_cast<uint64_t>(fst.st_size);

        uint64_t hdr_len = 0u;
        if (!pread_exact(sfd.fd, &hdr_len, sizeof(hdr_len), 0u)) {
            return Status::Err(ErrorCode::IoError, "DFlash2: failed to read safetensors header length");
        }
        if (hdr_len == 0u || hdr_len > kMaxSafeTensorsHdr || (8ULL + hdr_len) > file_size) {
            return Status::Err(ErrorCode::FormatError, "DFlash2: invalid safetensors header length");
        }

        std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
        if (!pread_exact(sfd.fd, hdr_json.data(), hdr_len, 8ULL)) {
            return Status::Err(ErrorCode::IoError, "DFlash2: failed to read safetensors JSON header");
        }
        const uint64_t data_base     = 8ULL + hdr_len;
        const uint64_t payload_bytes = file_size - data_base;

        std::unordered_map<std::string, SafeTensorInfo> tensors;
        st = parse_safetensors_header(hdr_json, payload_bytes, &tensors);
        if (!st.ok()) return st;

        // Bounded temporary pinned staging buffer (<= 16 MiB), released immediately upon return.
        const uint64_t avail_pinned = (device.pinned_pool().capacity_bytes() > device.pinned_pool().used_bytes())
            ? (device.pinned_pool().capacity_bytes() - device.pinned_pool().used_bytes())
            : 0u;
        if (avail_pinned < (256ULL << 10)) {
            return Status::Err(ErrorCode::OutOfMemory, "DFlash2: insufficient PinnedPool headroom for streaming load");
        }
        const uint64_t staging_bytes = std::min<uint64_t>(kDefaultStagingBytes, std::max<uint64_t>(256ULL << 10, avail_pinned / 2u));
        PinnedBuffer staging;
        st = device.alloc_pinned(staging_bytes, &staging);
        if (!st.ok()) return st;

        auto find_tensor = [&](const std::string& name) -> const SafeTensorInfo* {
            auto it = tensors.find(name);
            return (it != tensors.end()) ? &it->second : nullptr;
        };

        auto read_scalar_f32 = [&](const std::string& name, float* out_val) -> Status {
            const SafeTensorInfo* info = find_tensor(name);
            if (!info || info->dtype != "F32" || info->nbytes() != sizeof(float)) {
                return Status::Err(ErrorCode::FormatError, "DFlash2: missing or invalid F32 scalar: " + name);
            }
            float v = 0.0f;
            if (!pread_exact(sfd.fd, &v, sizeof(float), data_base + info->begin_off) || !std::isfinite(v)) {
                return Status::Err(ErrorCode::FormatError, "DFlash2: non-finite or unreadable F32 scalar: " + name);
            }
            *out_val = v;
            return Status::Ok();
        };

        auto load_bf16_tensor = [&](const std::string& name, uint64_t expected_elems, DeviceBuffer* out) -> Status {
            const SafeTensorInfo* info = find_tensor(name);
            const uint64_t expected_bytes = expected_elems * sizeof(uint16_t);
            if (!info || info->dtype != "BF16" || info->nbytes() != expected_bytes) {
                return Status::Err(ErrorCode::FormatError, "DFlash2: missing or mismatched BF16 tensor: " + name);
            }
            Status as = alloc_weight_buf(expected_bytes, out);
            if (!as.ok()) return as;
            return stream_range_to_vram(sfd.fd, data_base + info->begin_off, expected_bytes,
                                        out->view(), 0u, staging, xfer);
        };

        auto load_stacked_linear = [&](const std::vector<std::string>& prefixes,
                                       const std::vector<uint32_t>& row_counts,
                                       uint32_t K,
                                       LinearWeight* out) -> Status {
            const size_t nseg = prefixes.size();
            if (nseg == 0u || nseg != row_counts.size() || nseg > 3u) {
                return Status::Err(ErrorCode::InvalidArgument, "DFlash2: invalid stacked linear spec");
            }
            uint32_t total_rows = 0u;
            for (uint32_t r : row_counts) total_rows += r;

            bool all_nvfp4 = true;
            bool all_bf16  = true;
            for (size_t i = 0u; i < nseg; ++i) {
                const SafeTensorInfo* wi = find_tensor(prefixes[i] + ".weight");
                if (!wi) {
                    return Status::Err(ErrorCode::FormatError, "DFlash2: missing tensor: " + prefixes[i] + ".weight");
                }
                const bool is_u8 = (wi->dtype == "U8") &&
                                   (find_tensor(prefixes[i] + ".weight_scale") != nullptr) &&
                                   (find_tensor(prefixes[i] + ".weight_scale_2") != nullptr);
                const bool is_bf = (wi->dtype == "BF16");
                all_nvfp4 = all_nvfp4 && is_u8;
                all_bf16  = all_bf16 && is_bf;
            }

            if (all_nvfp4) {
                if ((K % 16u) != 0u) {
                    return Status::Err(ErrorCode::FormatError, "DFlash2: NVFP4 linear K must be multiple of 16");
                }
                const uint64_t row_w_bytes  = static_cast<uint64_t>(K / 2u);
                const uint64_t row_sc_bytes = static_cast<uint64_t>(K / 16u);
                Status as = alloc_weight_buf(static_cast<uint64_t>(total_rows) * row_w_bytes, &out->w);
                if (!as.ok()) return as;
                as = alloc_weight_buf(static_cast<uint64_t>(total_rows) * row_sc_bytes, &out->sc);
                if (!as.ok()) return as;

                uint64_t w_off  = 0u;
                uint64_t sc_off = 0u;
                for (size_t i = 0u; i < nseg; ++i) {
                    const SafeTensorInfo* wi = find_tensor(prefixes[i] + ".weight");
                    const SafeTensorInfo* si = find_tensor(prefixes[i] + ".weight_scale");
                    const uint64_t exp_w  = static_cast<uint64_t>(row_counts[i]) * row_w_bytes;
                    const uint64_t exp_sc = static_cast<uint64_t>(row_counts[i]) * row_sc_bytes;
                    if (!wi || wi->nbytes() != exp_w) {
                        return Status::Err(ErrorCode::FormatError, "DFlash2: NVFP4 weight byte mismatch: " + prefixes[i]);
                    }
                    if (!si || si->dtype != "F8_E4M3" || si->nbytes() != exp_sc) {
                        return Status::Err(ErrorCode::FormatError, "DFlash2: NVFP4 scale mismatch: " + prefixes[i]);
                    }
                    as = stream_range_to_vram(sfd.fd, data_base + wi->begin_off, exp_w, out->w.view(), w_off, staging, xfer);
                    if (!as.ok()) return as;
                    as = stream_range_to_vram(sfd.fd, data_base + si->begin_off, exp_sc, out->sc.view(), sc_off, staging, xfer);
                    if (!as.ok()) return as;
                    as = read_scalar_f32(prefixes[i] + ".weight_scale_2", &out->sc2[i]);
                    if (!as.ok()) return as;
                    w_off  += exp_w;
                    sc_off += exp_sc;
                }
                for (size_t i = nseg; i < 3u; ++i) out->sc2[i] = out->sc2[nseg - 1u];
                out->is_nvfp4 = true;
                return Status::Ok();
            }

            if (all_bf16) {
                const uint64_t row_bytes = static_cast<uint64_t>(K) * sizeof(uint16_t);
                Status as = alloc_weight_buf(static_cast<uint64_t>(total_rows) * row_bytes, &out->w);
                if (!as.ok()) return as;
                uint64_t w_off = 0u;
                for (size_t i = 0u; i < nseg; ++i) {
                    const SafeTensorInfo* wi = find_tensor(prefixes[i] + ".weight");
                    const uint64_t exp_w = static_cast<uint64_t>(row_counts[i]) * row_bytes;
                    if (!wi || wi->nbytes() != exp_w) {
                        return Status::Err(ErrorCode::FormatError, "DFlash2: BF16 weight byte mismatch: " + prefixes[i]);
                    }
                    as = stream_range_to_vram(sfd.fd, data_base + wi->begin_off, exp_w, out->w.view(), w_off, staging, xfer);
                    if (!as.ok()) return as;
                    w_off += exp_w;
                }
                out->sc.reset();
                out->sc2[0] = out->sc2[1] = out->sc2[2] = 1.0f;
                out->is_nvfp4 = false;
                return Status::Ok();
            }

            return Status::Err(ErrorCode::FormatError, "DFlash2: unsupported or mixed weight dtype for " + prefixes[0]);
        };

        const uint32_t H      = cfg_.hidden_size;
        const uint32_t I      = cfg_.intermediate_size;
        const uint32_t G      = H / cfg_.conv_group_size;
        const uint32_t kp_dim = 2u * cfg_.conv_kernel_size * G;
        const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
        const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

        // Top-level weights
        st = load_stacked_linear({"fc"}, {H}, 4u * H, &fc_);
        if (!st.ok()) return st;
        st = load_bf16_tensor("hidden_norm.weight", H, &hidden_norm_w_);
        if (!st.ok()) return st;
        st = load_bf16_tensor("norm.weight", H, &final_norm_w_);
        if (!st.ok()) return st;
        st = load_stacked_linear({"candidate_selector.hidden_projection"}, {cfg_.selector_rank}, H, &sel_proj_);
        if (!st.ok()) return st;
        st = load_bf16_tensor("candidate_selector.predecessor_codebook",
                              static_cast<uint64_t>(cfg_.vocab_size_padded) * cfg_.selector_rank,
                              &sel_pred_cb_);
        if (!st.ok()) return st;
        st = load_bf16_tensor("candidate_selector.successor_codebook",
                              static_cast<uint64_t>(cfg_.vocab_size_padded) * cfg_.selector_rank,
                              &sel_succ_cb_);
        if (!st.ok()) return st;

        // 5 transformer layers
        layers_.resize(cfg_.num_layers);
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            LayerWeights& lw = layers_[l];

            st = load_bf16_tensor(lp + "input_layernorm.weight", H, &lw.ln1);
            if (!st.ok()) return st;
            st = load_bf16_tensor(lp + "post_attention_layernorm.weight", H, &lw.ln2);
            if (!st.ok()) return st;
            st = load_bf16_tensor(lp + "self_attn.q_norm.weight", cfg_.head_dim, &lw.q_norm);
            if (!st.ok()) return st;
            st = load_bf16_tensor(lp + "self_attn.k_norm.weight", cfg_.head_dim, &lw.k_norm);
            if (!st.ok()) return st;

            st = load_stacked_linear({lp + "self_attn.q_proj", lp + "self_attn.k_proj", lp + "self_attn.v_proj"},
                                     {q_dim, kv_dim, kv_dim}, H, &lw.qkv);
            if (!st.ok()) return st;
            st = load_stacked_linear({lp + "self_attn.o_proj"}, {H}, q_dim, &lw.o);
            if (!st.ok()) return st;

            st = load_stacked_linear({lp + "mlp.gate_proj", lp + "mlp.up_proj"}, {I, I}, H, &lw.gu);
            if (!st.ok()) return st;
            st = load_stacked_linear({lp + "mlp.down_proj"}, {H}, I, &lw.down);
            if (!st.ok()) return st;

            st = load_stacked_linear({lp + "attention_conv.kernel_projection"}, {kp_dim}, H, &lw.aconv.kp);
            if (!st.ok()) return st;
            st = load_bf16_tensor(lp + "attention_conv.base_kernel",
                                  static_cast<uint64_t>(2u) * cfg_.conv_kernel_size * H,
                                  &lw.aconv.base_bf16);
            if (!st.ok()) return st;

            st = load_stacked_linear({lp + "mlp_conv.kernel_projection"}, {kp_dim}, H, &lw.mconv.kp);
            if (!st.ok()) return st;
            st = load_bf16_tensor(lp + "mlp_conv.base_kernel",
                                  static_cast<uint64_t>(2u) * cfg_.conv_kernel_size * H,
                                  &lw.mconv.base_bf16);
            if (!st.ok()) return st;
        }

        loaded_nvfp4_qat_ = layers_[0].qkv.is_nvfp4 && layers_[0].gu.is_nvfp4;
        loaded_fitq_      = false;
    }

    const uint32_t H      = cfg_.hidden_size;
    const uint32_t I      = cfg_.intermediate_size;
    const uint32_t G      = H / cfg_.conv_group_size;
    const uint32_t kp_dim = 2u * cfg_.conv_kernel_size * G;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    // Optional 32K vocab shortlist LUT (`df2-vocab-32k.u32` in drafter_dir, or `MAGNETO_DFLASH_SHORTLIST` env)
    std::string sl_path = (drafter_dir / "df2-vocab-32k.u32").string();
    struct stat sl_st{};
    if (::stat(sl_path.c_str(), &sl_st) != 0 || sl_st.st_size <= 0) {
        if (const char* env_sl = std::getenv("MAGNETO_DFLASH_SHORTLIST");
            env_sl != nullptr && env_sl[0] != '\0' &&
            std::strcmp(env_sl, "0") != 0 && std::strcmp(env_sl, "off") != 0) {
            sl_path = env_sl;
            (void)::stat(sl_path.c_str(), &sl_st);
        }
    }
    if (::stat(sl_path.c_str(), &sl_st) == 0 && sl_st.st_size > 0) {
        if ((sl_st.st_size % static_cast<off_t>(sizeof(uint32_t))) != 0) {
            return Status::Err(ErrorCode::FormatError, "DFlash2: df2-vocab-32k.u32 size not a multiple of 4");
        }
        const uint64_t sl_bytes = static_cast<uint64_t>(sl_st.st_size);
        const uint32_t sl_count = static_cast<uint32_t>(sl_bytes / sizeof(uint32_t));
        ScopedFd sl_fd(::open(sl_path.c_str(), O_RDONLY | O_CLOEXEC));
        if (sl_fd.fd < 0) {
            return Status::Err(ErrorCode::IoError, "DFlash2: unable to open df2-vocab-32k.u32");
        }
        shortlist_host_.resize(sl_count);
        if (!pread_exact(sl_fd.fd, shortlist_host_.data(), sl_bytes, 0u)) {
            return Status::Err(ErrorCode::IoError, "DFlash2: failed reading df2-vocab-32k.u32");
        }
        for (uint32_t id : shortlist_host_) {
            if (id >= cfg_.vocab_size_real) {
                return Status::Err(ErrorCode::FormatError, "DFlash2: shortlist token ID >= vocab_size_real");
            }
        }
        st = alloc_weight_buf(sl_bytes, &shortlist_ids_);
        if (!st.ok()) return st;
        st = xfer.upload_sync(shortlist_host_.data(), shortlist_ids_.view(), sl_bytes);
        if (!st.ok()) return st;
        shortlist_vocab_ = sl_count;
    }

    // Pre-allocate ALL runtime VRAM scratch buffers once (zero runtime allocations in serving).
    auto alloc_scratch = [&](uint64_t bytes, DeviceBuffer* out) -> Status {
        Status as = device.alloc_device(bytes, out);
        if (as.ok()) scratch_vram_bytes_ += bytes;
        return as;
    };

    const uint64_t bf16 = sizeof(uint16_t);
    const uint64_t f32  = sizeof(float);

    st = alloc_scratch(static_cast<uint64_t>(kIngestChunkRows) * 4u * H * bf16, &scratch_taps_cat_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kIngestChunkRows) * H * bf16, &scratch_h_ctx_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kIngestChunkRows) * (2u * kv_dim) * bf16, &scratch_kv_ingest_);
    if (!st.ok()) return st;

    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * H * bf16, &scratch_x_[0]);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * H * bf16, &scratch_x_[1]);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * H * bf16, &scratch_n_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * kp_dim * bf16, &scratch_dyn_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * H * bf16, &scratch_c_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * (q_dim + 2u * kv_dim) * bf16, &scratch_qkv_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * q_dim * bf16, &scratch_q_rot_);
    if (!st.ok()) return st;

    const uint64_t attn_ml_elems = static_cast<uint64_t>(kMaxAttnSplitRows) * cfg_.num_q_heads;
    st = alloc_scratch(attn_ml_elems * 2u * f32, &scratch_attn_ml_);
    if (!st.ok()) return st;
    st = alloc_scratch(attn_ml_elems * cfg_.head_dim * f32, &scratch_attn_acc_);
    if (!st.ok()) return st;

    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * q_dim * bf16, &scratch_attn_out_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * H * bf16, &scratch_o_out_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * I * bf16, &scratch_mlp_mid_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * H * bf16, &scratch_h_final_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * cfg_.selector_rank * f32, &scratch_sel_proj_);
    if (!st.ok()) return st;

    const uint64_t sl_cap_elems   = static_cast<uint64_t>(kMaxBlockRows) * std::max<uint32_t>(shortlist_vocab_, 32768u);
    const uint64_t full_cap_elems = 16ULL * cfg_.vocab_size_real;
    st = alloc_scratch(std::max<uint64_t>(sl_cap_elems, full_cap_elems) * f32, &scratch_base_logits_);
    if (!st.ok()) return st;

    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * kTop16Chunks * k_dflash::kDFlashTopK * sizeof(int32_t),
                       &scratch_s1_ids_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * kTop16Chunks * k_dflash::kDFlashTopK * f32,
                       &scratch_s1_vals_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * k_dflash::kDFlashTopK * sizeof(int32_t),
                       &scratch_cand_ids_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * k_dflash::kDFlashTopK * f32,
                       &scratch_cand_base_);
    if (!st.ok()) return st;
    st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * k_dflash::kDFlashTopK * f32,
                       &scratch_cand_probs_);
    if (!st.ok()) return st;

    st = alloc_scratch(sizeof(DFlashTreeOutput), &scratch_tree_out_);
    if (!st.ok()) return st;
    st = alloc_scratch(16ULL * k_dflash::kDFlashTopK * sizeof(int32_t), &scratch_tree_cand_ids_);
    if (!st.ok()) return st;
    st = alloc_scratch(16ULL * k_dflash::kDFlashTopK * f32, &scratch_tree_cand_probs_);
    if (!st.ok()) return st;
    st = alloc_scratch(16ULL * sizeof(int32_t), &scratch_anchor_ids_);
    if (!st.ok()) return st;
    st = alloc_scratch(sizeof(k_dflash::DFlashStepParamsDev), &d_step_params_);
    if (!st.ok()) return st;

    if (loaded_fitq_) {
        const uint64_t max_rows_fitq = std::max<uint64_t>(kIngestChunkRows, kMaxBlockRows);
        const uint64_t max_a8_bytes  = std::max<uint64_t>(
            static_cast<uint64_t>(kIngestChunkRows) * 4u * H,
            static_cast<uint64_t>(kMaxBlockRows) * std::max<uint64_t>(I, q_dim));
        st = alloc_scratch(max_a8_bytes, &scratch_fitq_a8_);
        if (!st.ok()) return st;
        st = alloc_scratch(max_rows_fitq * sizeof(float), &scratch_fitq_amax_);
        if (!st.ok()) return st;
        st = alloc_scratch(max_rows_fitq * sizeof(int32_t), &scratch_fitq_suma_);
        if (!st.ok()) return st;
        st = alloc_scratch(static_cast<uint64_t>(kMaxBlockRows) * I * bf16, &scratch_fitq_up_);
        if (!st.ok()) return st;
    }

    st = device.alloc_pinned(kPinnedIoBytes, &pinned_io_);
    if (!st.ok()) return st;
    std::memset(pinned_io_.host_ptr(), 0, static_cast<size_t>(pinned_io_.size()));

    cursors_.assign(max_seqs_, DFlashSlotCursor{});
    kv_slots_.resize(max_seqs_);
    ready_ = true;
    return Status::Ok();
}

// ============================================================================
// Slot KV & Zero-Rollback `commit_open` Cursor Management
// ============================================================================
Status DFlash2Drafter::ensure_slot_kv(uint32_t slot_idx) {
    if (!ready_ || device_ == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2: drafter not initialized");
    }
    if (slot_idx >= kv_slots_.size()) {
        kv_slots_.resize(static_cast<size_t>(slot_idx) + 1u);
        cursors_.resize(static_cast<size_t>(slot_idx) + 1u);
    }
    SlotKV& sk = kv_slots_[slot_idx];
    if (sk.allocated) return Status::Ok();

    const uint64_t row_bytes   = static_cast<uint64_t>(cfg_.num_kv_heads) * cfg_.head_dim * sizeof(uint16_t);
    const uint64_t plane_bytes = static_cast<uint64_t>(kKvRingCap) * row_bytes;
    const uint64_t layer_bytes = 2ULL * plane_bytes;
    const uint64_t total_bytes = static_cast<uint64_t>(cfg_.num_layers) * layer_bytes;

    Status st = device_->alloc_device(total_bytes, &sk.kv_slab);
    if (!st.ok()) return st;

    sk.k.resize(cfg_.num_layers);
    sk.v.resize(cfg_.num_layers);
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        const uint64_t base = static_cast<uint64_t>(l) * layer_bytes;
        sk.k[l] = sk.kv_slab.view(base, plane_bytes);
        sk.v[l] = sk.kv_slab.view(base + plane_bytes, plane_bytes);
    }
    sk.allocated = true;
    return Status::Ok();
}

Status DFlash2Drafter::resolve_kv_views(uint32_t slot_idx,
                                        const DeviceView& external_rings,
                                        ResolvedKV* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2: null ResolvedKV");
    }
    if (slot_idx >= cursors_.size()) {
        cursors_.resize(static_cast<size_t>(slot_idx) + 1u);
        kv_slots_.resize(static_cast<size_t>(slot_idx) + 1u);
    }

    if (external_rings.valid()) {
        const uint64_t row_bytes  = static_cast<uint64_t>(cfg_.num_kv_heads) * cfg_.head_dim * sizeof(uint16_t);
        const uint64_t denom      = static_cast<uint64_t>(cfg_.num_layers) * 2ULL * row_bytes;
        if (denom == 0u || external_rings.size < denom) {
            return Status::Err(ErrorCode::InvalidArgument, "DFlash2: external dflash_kv_rings too small");
        }
        const uint32_t ring_cap   = static_cast<uint32_t>(external_rings.size / denom);
        const uint64_t plane_bytes= static_cast<uint64_t>(ring_cap) * row_bytes;
        const uint64_t layer_bytes= 2ULL * plane_bytes;
        out->ring_cap = ring_cap;
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const uint64_t base = static_cast<uint64_t>(l) * layer_bytes;
            out->k[l] = external_rings.slice(base, plane_bytes);
            out->v[l] = external_rings.slice(base + plane_bytes, plane_bytes);
        }
        return Status::Ok();
    }

    Status st = ensure_slot_kv(slot_idx);
    if (!st.ok()) return st;
    const SlotKV& sk = kv_slots_[slot_idx];
    out->ring_cap = kKvRingCap;
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        out->k[l] = sk.k[l];
        out->v[l] = sk.v[l];
    }
    return Status::Ok();
}

Status DFlash2Drafter::open_verify(uint32_t slot_idx, uint32_t candidate_rows) {
    if (candidate_rows == 0u || candidate_rows > kMaxBlockRows) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 open_verify: invalid candidate_rows");
    }
    if (slot_idx >= cursors_.size()) {
        cursors_.resize(static_cast<size_t>(slot_idx) + 1u);
        kv_slots_.resize(static_cast<size_t>(slot_idx) + 1u);
    }
    DFlashSlotCursor& cur = cursors_[slot_idx];
    cur.open_pos0 = cur.committed_len;
    cur.open_rows = candidate_rows;
    cur.has_open  = true;
    return Status::Ok();
}

void DFlash2Drafter::commit_open(uint32_t slot_idx, uint32_t accepted_plus_bonus) noexcept {
    if (slot_idx >= cursors_.size()) return;
    DFlashSlotCursor& cur = cursors_[slot_idx];
    if (cur.has_open) {
        const uint32_t clamped = std::min<uint32_t>(accepted_plus_bonus, cur.open_rows);
        cur.committed_len = cur.open_pos0 + clamped;
        cur.open_pos0     = cur.committed_len;
        cur.open_rows     = 0u;
        cur.has_open      = false;
    } else {
        cur.committed_len += accepted_plus_bonus;
    }
}

void DFlash2Drafter::truncate(uint32_t slot_idx, uint32_t new_len) noexcept {
    if (slot_idx >= cursors_.size()) return;
    DFlashSlotCursor& cur = cursors_[slot_idx];
    cur.committed_len = std::min<uint32_t>(cur.committed_len, new_len);
    if (cur.committed_len < cur.valid_pos_lo) {
        cur.valid_pos_lo = cur.committed_len;
    }
    cur.open_pos0 = cur.committed_len;
    cur.open_rows = 0u;
    cur.has_open  = false;
}

void DFlash2Drafter::reset_slot(uint32_t slot_idx, uint32_t valid_pos_lo) noexcept {
    if (slot_idx >= cursors_.size()) return;
    DFlashSlotCursor& cur = cursors_[slot_idx];
    cur.valid_pos_lo  = valid_pos_lo;
    cur.committed_len = valid_pos_lo;
    cur.open_pos0     = valid_pos_lo;
    cur.open_rows     = 0u;
    cur.has_open      = false;
}

DFlashSlotCursor DFlash2Drafter::cursor(uint32_t slot_idx) const noexcept {
    if (slot_idx >= cursors_.size()) return DFlashSlotCursor{};
    return cursors_[slot_idx];
}

// ============================================================================
// Runtime GPU Dispatch Helpers
// ============================================================================
void DFlash2Drafter::launch_linear(HipStream& s,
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
                                   bool out_f32) {
    void* st = s.native_handle();
    if (lw.is_fitq) {
        if (M == 0u || N == 0u || K == 0u) return;
        const uint64_t elem_bytes = out_f32 ? sizeof(float) : sizeof(uint16_t);
        uint32_t part_row0        = 0u;
        bool     have_quant       = false;
        uint32_t last_rot_in      = 0u;
        std::string last_sign_name;
        for (const FitqLinearPart& part : lw.fitq_parts) {
            const uint32_t part_end = part_row0 + part.rows;
            if (part_row0 >= row_offset_w && part_end <= row_offset_w + N) {
                const uint32_t col_off = part_row0 - row_offset_w;
                if (!have_quant || part.rot_in != last_rot_in || part.sign_in_name != last_sign_name) {
                    kernels::launch_fitq_rotate_quant_a8(
                        st, x.dev_ptr, part.sign_in.dev_ptr(),
                        scratch_fitq_a8_.dev_ptr(), scratch_fitq_amax_.dev_ptr(), scratch_fitq_suma_.dev_ptr(),
                        M, K, part.rot_in);
                    have_quant     = true;
                    last_rot_in    = part.rot_in;
                    last_sign_name = part.sign_in_name;
                }
                kernels::FitqDenseParams dp{};
                dp.M          = M;
                dp.N          = part.rows;
                dp.K          = K;
                dp.rot_in     = part.rot_in;
                dp.rot_out    = part.rot_out;
                dp.unit       = part.unit;
                dp.kind       = part.kind;
                dp.code       = part.code;
                dp.out_is_f32 = out_f32;
                dp.out_stride = N;

                void* dst_ptr = static_cast<uint8_t*>(out.dev_ptr) + static_cast<uint64_t>(col_off) * elem_bytes;
                if (M <= 1u) {
                    kernels::launch_fitq_dense_a8_simt(
                        st, scratch_fitq_a8_.dev_ptr(), scratch_fitq_amax_.dev_ptr(), scratch_fitq_suma_.dev_ptr(),
                        part.payload.dev_ptr(), part.s_row.dev_ptr(), part.out_signs.dev_ptr(),
                        dst_ptr, dp, nullptr);
                } else {
                    void* splitk_ws = nullptr;
                    const uint64_t a8_used = (static_cast<uint64_t>(M) * K + 255ULL) & ~255ULL;
                    const uint64_t need_sk = 4ULL * static_cast<uint64_t>(M) * part.rows * sizeof(int32_t);
                    if (M <= 16u && a8_used + need_sk <= scratch_fitq_a8_.size()) {
                        splitk_ws = static_cast<uint8_t*>(scratch_fitq_a8_.dev_ptr()) + a8_used;
                    }
                    kernels::launch_fitq_dense_a8_wmma(
                        st, scratch_fitq_a8_.dev_ptr(), scratch_fitq_amax_.dev_ptr(), scratch_fitq_suma_.dev_ptr(),
                        part.payload.dev_ptr(), part.s_row.dev_ptr(), part.out_signs.dev_ptr(),
                        dst_ptr, dp, splitk_ws);
                }
            }
            part_row0 = part_end;
        }
        return;
    }
    if (lw.is_nvfp4) {
        k_dflash::hip_launch_dflash_linear_nvfp4(
            st, x.dev_ptr, lw.w.dev_ptr(), lw.sc.dev_ptr(), out.dev_ptr,
            M, N, K, row_offset_w, seg0_n, seg1_n, sc2_0, sc2_1, sc2_2, out_f32);
    } else {
        k_dflash::hip_launch_dflash_linear_bf16(
            st, x.dev_ptr, lw.w.dev_ptr(), out.dev_ptr,
            M, N, K, row_offset_w, out_f32);
    }
}

void DFlash2Drafter::lookup_embed(HipStream& s,
                                  const DeviceView& tok_ids,
                                  uint32_t num_tokens,
                                  const DeviceView& embed_table,
                                  const DeviceView& out_embeds) {
    if (!ready_ || num_tokens == 0u || !tok_ids.valid() || !embed_table.valid() || !out_embeds.valid()) {
        return;
    }
    k_dflash::hip_launch_dflash_lookup_embed(
        s.native_handle(), tok_ids.dev_ptr, embed_table.dev_ptr, out_embeds.dev_ptr,
        num_tokens, cfg_.hidden_size, cfg_.vocab_size_padded);
}

Status DFlash2Drafter::ingest(HipStream& s, const DFlashIngestDispatch& p) {
    if (!ready_) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 ingest: drafter not initialized");
    }
    if (p.num_commit == 0u) return Status::Ok();
    for (int i = 0; i < 4; ++i) {
        if (!p.tap_bufs[i].valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "DFlash2 ingest: missing tap buffer");
        }
    }

    ResolvedKV kv{};
    Status st = resolve_kv_views(p.slot_idx, p.dflash_kv_rings, &kv);
    if (!st.ok()) return st;

    void* hs              = s.native_handle();
    const uint32_t H      = cfg_.hidden_size;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    for (uint32_t off = 0u; off < p.num_commit; off += kIngestChunkRows) {
        const uint32_t chunk     = std::min<uint32_t>(kIngestChunkRows, p.num_commit - off);
        const uint64_t row_bytes = static_cast<uint64_t>(H) * sizeof(uint16_t);
        const uint64_t byte_off  = static_cast<uint64_t>(off) * row_bytes;
        const uint64_t byte_len  = static_cast<uint64_t>(chunk) * row_bytes;

        const DeviceView t0 = p.tap_bufs[0].slice(byte_off, byte_len);
        const DeviceView t1 = p.tap_bufs[1].slice(byte_off, byte_len);
        const DeviceView t2 = p.tap_bufs[2].slice(byte_off, byte_len);
        const DeviceView t3 = p.tap_bufs[3].slice(byte_off, byte_len);

        k_dflash::hip_launch_dflash_concat_taps(
            hs, t0.dev_ptr, t1.dev_ptr, t2.dev_ptr, t3.dev_ptr,
            scratch_taps_cat_.dev_ptr(), chunk, H);

        launch_linear(s, scratch_taps_cat_.view(), fc_, scratch_h_ctx_.view(),
                      chunk, H, 4u * H, 0u, H, H,
                      fc_.sc2[0], fc_.sc2[0], fc_.sc2[0], /*out_f32=*/false);

        k_dflash::hip_launch_dflash_rmsnorm(
            hs, scratch_h_ctx_.dev_ptr(), hidden_norm_w_.dev_ptr(), scratch_h_ctx_.dev_ptr(),
            chunk, H, 0u, 0u, 0u, cfg_.rms_norm_eps);

        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const LayerWeights& lw = layers_[l];
            launch_linear(s, scratch_h_ctx_.view(), lw.qkv, scratch_kv_ingest_.view(),
                          chunk, 2u * kv_dim, H, q_dim, kv_dim, 2u * kv_dim,
                          lw.qkv.sc2[1], lw.qkv.sc2[2], 1.0f, /*out_f32=*/false);

            k_dflash::hip_launch_dflash_qk_rope_write_ring(
                hs, scratch_kv_ingest_.dev_ptr(), lw.q_norm.dev_ptr(), lw.k_norm.dev_ptr(),
                nullptr, kv.k[l].dev_ptr, kv.v[l].dev_ptr,
                chunk, p.pos0 + off, cfg_.num_q_heads, cfg_.num_kv_heads,
                cfg_.head_dim, kv.ring_cap, /*has_q=*/false, cfg_.rms_norm_eps, cfg_.rope_theta);
        }
    }

    DFlashSlotCursor& cur = cursors_[p.slot_idx];
    if (!cur.has_open) {
        cur.committed_len = std::max<uint32_t>(cur.committed_len, p.pos0 + p.num_commit);
    }
    return Status::Ok();
}

Status DFlash2Drafter::run_block_and_head(HipStream& s,
                                          const DFlashDraftDispatch& p,
                                          const ResolvedKV& kv,
                                          uint32_t K_draft,
                                          DeviceView cand_ids_dst,
                                          uint32_t* out_head_vocab,
                                          const void* d_step_params,
                                          uint32_t forced_attn_splits) {
    const DeviceView mask_emb = p.mask_embed.valid() ? p.mask_embed : mask_embed_;
    if (!p.anchor_embed.valid() || !mask_emb.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft: missing anchor_embed or mask_embed");
    }

    const QuantWeightView w_head = p.draft_unembed.data.valid() ? p.draft_unembed : target_head_;
    if (!w_head.data.valid() || w_head.rows == 0u || w_head.cols != cfg_.hidden_size) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft: missing or mismatched target LM head");
    }
    if (!supports_head_kind(w_head.quant_kind)) {
        return Status::Err(ErrorCode::Unsupported, "DFlash2 draft: unsupported target LM head QuantKind");
    }

    const DeviceView sl_ids = p.shortlist_ids.valid() ? p.shortlist_ids : shortlist_ids_.view();
    const uint32_t sl_vocab = p.shortlist_ids.valid()
        ? static_cast<uint32_t>(p.shortlist_ids.size / sizeof(uint32_t))
        : shortlist_vocab_;

    const bool use_shortlist = sl_ids.valid() && sl_vocab > 0u;
    const bool gather_by_sl  = use_shortlist && (w_head.rows > sl_vocab);
    const uint32_t out_vocab = use_shortlist
        ? sl_vocab
        : std::min<uint32_t>(w_head.rows, cfg_.vocab_size_real);
    if (out_vocab == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft: empty output vocabulary");
    }
    const uint64_t logits_bytes = static_cast<uint64_t>(K_draft) * out_vocab * sizeof(float);
    if (logits_bytes > scratch_base_logits_.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft: logits exceed pre-allocated scratch");
    }

    void* hs              = s.native_handle();
    const uint32_t T      = K_draft + 1u;
    const uint32_t H      = cfg_.hidden_size;
    const uint32_t I      = cfg_.intermediate_size;
    const uint32_t G      = H / cfg_.conv_group_size;
    const uint32_t kp_dim = 2u * cfg_.conv_kernel_size * G;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    const uint32_t valid_pos_lo = (p.slot_idx < cursors_.size()) ? cursors_[p.slot_idx].valid_pos_lo : 0u;
    const uint32_t win_lo       = (p.anchor_pos > (cfg_.sliding_window - 1u))
                                    ? (p.anchor_pos - (cfg_.sliding_window - 1u)) : 0u;
    const uint32_t ctx_lo       = std::max<uint32_t>(win_lo, valid_pos_lo);
    const uint32_t tot_k        = ((p.anchor_pos + T) > ctx_lo) ? ((p.anchor_pos + T) - ctx_lo) : T;
    const uint32_t num_splits   = (forced_attn_splits > 0u)
                                    ? forced_attn_splits
                                    : k_dflash::dflash_choose_attn_splits(tot_k, T, cfg_.num_kv_heads);

    // 1. Build block input [anchor, mask_1..mask_K] + Layer-0 input_layernorm
    k_dflash::hip_launch_dflash_build_block_and_norm(
        hs, p.anchor_embed.dev_ptr, mask_emb.dev_ptr, layers_[0].ln1.dev_ptr(),
        scratch_x_[0].dev_ptr(), scratch_n_.dev_ptr(), T, T, H, cfg_.rms_norm_eps);

    // 2. 5-layer NVFP4/BF16 block-diffusion pass
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const bool is_last = (l + 1u == cfg_.num_layers);

        // 2a. Attention dynamic conv kernel projection + branch 0
        launch_linear(s, scratch_n_.view(), lw.aconv.kp, scratch_dyn_.view(),
                      T, kp_dim, H, 0u, kp_dim, kp_dim,
                      lw.aconv.kp.sc2[0], lw.aconv.kp.sc2[0], lw.aconv.kp.sc2[0], false);
        k_dflash::hip_launch_dflash_dyn_conv(
            hs, scratch_n_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.aconv.base_bf16.dev_ptr(),
            scratch_c_.dev_ptr(), T, H, G, cfg_.conv_kernel_size, /*branch_idx=*/0u, T);

        // 2b. Stacked QKV projection + QK-RMSNorm + NeoX RoPE + ring KV write
        launch_linear(s, scratch_c_.view(), lw.qkv, scratch_qkv_.view(),
                      T, q_dim + 2u * kv_dim, H, 0u, q_dim, q_dim + kv_dim,
                      lw.qkv.sc2[0], lw.qkv.sc2[1], lw.qkv.sc2[2], false);
        k_dflash::hip_launch_dflash_qk_rope_write_ring(
            hs, scratch_qkv_.dev_ptr(), lw.q_norm.dev_ptr(), lw.k_norm.dev_ptr(),
            scratch_q_rot_.dev_ptr(), kv.k[l].dev_ptr, kv.v[l].dev_ptr,
            T, p.anchor_pos, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim,
            kv.ring_cap, /*has_q=*/true, cfg_.rms_norm_eps, cfg_.rope_theta, d_step_params);

        // 2c. Non-causal sliding-window-2048 GQA-4 Split-K block attention
        k_dflash::hip_launch_dflash_block_attn(
            hs, scratch_q_rot_.dev_ptr(), kv.k[l].dev_ptr, kv.v[l].dev_ptr,
            scratch_attn_ml_.dev_ptr(), scratch_attn_acc_.dev_ptr(), scratch_attn_out_.dev_ptr(),
            T, p.anchor_pos, valid_pos_lo, cfg_.num_q_heads, cfg_.num_kv_heads,
            cfg_.head_dim, kv.ring_cap, cfg_.sliding_window, num_splits, d_step_params);

        // 2d. Output projection + attention conv branch 1 + residual + post_attention_layernorm (ln2)
        launch_linear(s, scratch_attn_out_.view(), lw.o, scratch_o_out_.view(),
                      T, H, q_dim, 0u, H, H, lw.o.sc2[0], lw.o.sc2[0], lw.o.sc2[0], false);
        k_dflash::hip_launch_dflash_dyn_conv_res_norm(
            hs, scratch_o_out_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.aconv.base_bf16.dev_ptr(),
            scratch_x_[0].dev_ptr(), lw.ln2.dev_ptr(),
            scratch_x_[1].dev_ptr(), scratch_n_.dev_ptr(),
            T, H, G, cfg_.conv_kernel_size, /*branch_idx=*/1u, T, /*pack_k=*/0u, cfg_.rms_norm_eps);

        // 2e. MLP dynamic conv kernel projection + branch 0
        launch_linear(s, scratch_n_.view(), lw.mconv.kp, scratch_dyn_.view(),
                      T, kp_dim, H, 0u, kp_dim, kp_dim,
                      lw.mconv.kp.sc2[0], lw.mconv.kp.sc2[0], lw.mconv.kp.sc2[0], false);
        k_dflash::hip_launch_dflash_dyn_conv(
            hs, scratch_n_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.mconv.base_bf16.dev_ptr(),
            scratch_c_.dev_ptr(), T, H, G, cfg_.conv_kernel_size, /*branch_idx=*/0u, T);

        // 2f. Fused SwiGLU gate_up -> down_proj + MLP conv branch 1 + residual + next ln1 / final_norm (packed K_draft)
        if (lw.gu.is_fitq) {
            launch_linear(s, scratch_c_.view(), lw.gu, scratch_mlp_mid_.view(),
                          T, I, H, 0u, I, I, 1.0f, 1.0f, 1.0f, false);
            launch_linear(s, scratch_c_.view(), lw.gu, scratch_fitq_up_.view(),
                          T, I, H, I, I, I, 1.0f, 1.0f, 1.0f, false);
            kernels::launch_fitq_swiglu_bf16_inplace(
                hs, scratch_mlp_mid_.dev_ptr(), scratch_fitq_up_.dev_ptr(),
                static_cast<uint64_t>(T) * I);
        } else if (lw.gu.is_nvfp4) {
            k_dflash::hip_launch_dflash_swiglu_nvfp4(
                hs, scratch_c_.dev_ptr(), lw.gu.w.dev_ptr(), lw.gu.sc.dev_ptr(),
                scratch_mlp_mid_.dev_ptr(), T, I, H, lw.gu.sc2[0], lw.gu.sc2[1]);
        } else {
            k_dflash::hip_launch_dflash_swiglu_bf16(
                hs, scratch_c_.dev_ptr(), lw.gu.w.dev_ptr(),
                scratch_mlp_mid_.dev_ptr(), T, I, H);
        }

        launch_linear(s, scratch_mlp_mid_.view(), lw.down, scratch_o_out_.view(),
                      T, H, I, 0u, H, H, lw.down.sc2[0], lw.down.sc2[0], lw.down.sc2[0], false);

        const void* next_norm_w = is_last ? final_norm_w_.dev_ptr() : layers_[l + 1u].ln1.dev_ptr();
        void*       next_norm_o = is_last ? scratch_h_final_.dev_ptr() : scratch_n_.dev_ptr();
        k_dflash::hip_launch_dflash_dyn_conv_res_norm(
            hs, scratch_o_out_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.mconv.base_bf16.dev_ptr(),
            scratch_x_[1].dev_ptr(), next_norm_w,
            scratch_x_[0].dev_ptr(), next_norm_o,
            T, H, G, cfg_.conv_kernel_size, /*branch_idx=*/1u, T,
            is_last ? K_draft : 0u, cfg_.rms_norm_eps);
    }

    // 3. CandidateSelector hidden projection (`[K_draft, selector_rank]` F32)
    launch_linear(s, scratch_h_final_.view(), sel_proj_, scratch_sel_proj_.view(),
                  K_draft, cfg_.selector_rank, H, 0u, cfg_.selector_rank, cfg_.selector_rank,
                  sel_proj_.sc2[0], sel_proj_.sc2[0], sel_proj_.sc2[0], /*out_f32=*/true);

    // 4. Target LM head projection (`[K_draft, out_vocab]` F32 pre-softcap; zero-copy 32K shortlist gather!)
    const k_dflash::DFlashHeadWeightArgs head_args = k_dflash::to_head_args(w_head);
    k_dflash::hip_launch_dflash_lm_head(
        hs, scratch_h_final_.dev_ptr(), head_args,
        gather_by_sl ? sl_ids.dev_ptr : nullptr,
        scratch_base_logits_.dev_ptr(),
        K_draft, out_vocab, H, gather_by_sl);

    // 5. Parallel 64-WG 4-wave in-register bitonic 2-stage Top-16 + inline shortlist ID remap
    const uint32_t num_chunks = (out_vocab >= 4096u)
        ? kTop16Chunks
        : std::clamp<uint32_t>(ceil_div_u32(out_vocab, 128u), 1u, kTop16Chunks);
    k_dflash::hip_launch_dflash_top16(
        hs, scratch_base_logits_.dev_ptr(),
        use_shortlist ? sl_ids.dev_ptr : nullptr,
        scratch_s1_ids_.dev_ptr(), scratch_s1_vals_.dev_ptr(),
        cand_ids_dst.dev_ptr, scratch_cand_base_.dev_ptr(),
        K_draft, out_vocab, num_chunks, use_shortlist ? sl_vocab : 0u);

    last_head_vocab_ = out_vocab;
    if (out_head_vocab != nullptr) *out_head_vocab = out_vocab;
    return Status::Ok();
}

Status DFlash2Drafter::draft_linear(HipStream& s, const DFlashDraftDispatch& p) {
    if (!ready_) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_linear: drafter not initialized");
    }
    if (p.max_k == 0u || !p.out_draft_ids.valid() || !p.out_draft_probs.valid() || !p.out_draft_k.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_linear: missing output buffers or max_k==0");
    }

    const uint32_t K_draft = std::min<uint32_t>(p.max_k, 15u);
    ResolvedKV kv{};
    Status st = resolve_kv_views(p.slot_idx, p.dflash_kv_rings, &kv);
    if (!st.ok()) return st;

    const DeviceView mask_emb = p.mask_embed.valid() ? p.mask_embed : mask_embed_;
    if (!p.anchor_embed.valid() || !mask_emb.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_linear: missing anchor_embed or mask_embed");
    }
    const QuantWeightView w_head = p.draft_unembed.data.valid() ? p.draft_unembed : target_head_;
    if (!w_head.data.valid() || w_head.rows == 0u || w_head.cols != cfg_.hidden_size) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_linear: missing or mismatched target LM head");
    }
    if (!supports_head_kind(w_head.quant_kind)) {
        return Status::Err(ErrorCode::Unsupported, "DFlash2 draft_linear: unsupported target LM head QuantKind");
    }

    const DeviceView sl_ids = p.shortlist_ids.valid() ? p.shortlist_ids : shortlist_ids_.view();
    const uint32_t sl_vocab = p.shortlist_ids.valid()
        ? static_cast<uint32_t>(p.shortlist_ids.size / sizeof(uint32_t))
        : shortlist_vocab_;
    const bool     use_shortlist = sl_ids.valid() && sl_vocab > 0u;
    const bool     gather_by_sl  = use_shortlist && (w_head.rows > sl_vocab);
    const uint32_t out_vocab     = use_shortlist
        ? sl_vocab
        : std::min<uint32_t>(w_head.rows, cfg_.vocab_size_real);
    if (out_vocab == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_linear: empty output vocabulary");
    }
    const uint64_t logits_bytes = static_cast<uint64_t>(K_draft) * out_vocab * sizeof(float);
    if (logits_bytes > scratch_base_logits_.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_linear: logits exceed pre-allocated scratch");
    }

    const uint32_t T            = K_draft + 1u;
    const uint32_t valid_pos_lo = (p.slot_idx < cursors_.size()) ? cursors_[p.slot_idx].valid_pos_lo : 0u;
    const uint32_t win_lo       = (p.anchor_pos > (cfg_.sliding_window - 1u))
                                    ? (p.anchor_pos - (cfg_.sliding_window - 1u)) : 0u;
    const uint32_t ctx_lo       = std::max<uint32_t>(win_lo, valid_pos_lo);
    const uint32_t tot_k        = ((p.anchor_pos + T) > ctx_lo) ? ((p.anchor_pos + T) - ctx_lo) : T;
    const uint32_t attn_splits  = k_dflash::dflash_choose_attn_splits(tot_k, T, cfg_.num_kv_heads);

    // Upload fixed-address 64 B `DFlashStepParamsDev` via rotating pinned ring slot BEFORE graph launch!
    k_dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos   = p.anchor_pos;
    sp.valid_pos_lo = valid_pos_lo;
    sp.anchor_tok   = p.anchor_tok;
    sp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
    sp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
    sp.temperature  = p.temperature;
    sp.step_tau     = step_tau_;
    sp.cum_cut      = cum_cut_;
    sp.min_draft_k  = min_draft_k_;
    sp.ignore_eos   = p.ignore_eos ? 1u : 0u;

    const uint32_t ring_slot = anchor_ring_idx_++ & 63u;
    const uint64_t ring_off  = static_cast<uint64_t>(ring_slot) * sizeof(k_dflash::DFlashStepParamsDev);
    std::memcpy(pinned_io_.view(ring_off, sizeof(sp)).host_ptr, &sp, sizeof(sp));
    st = s.upload_async(pinned_io_.view(ring_off, sizeof(sp)), d_step_params_.view(), sizeof(sp));
    if (!st.ok()) return st;

    const bool        anchor_from_step = (p.step_params.valid() && p.anchor_tok < 0);
    const void* const anchor_ids_ptr   = anchor_from_step
        ? p.step_params.slice(offsetof(StepParams, token_ids), sizeof(int32_t)).dev_ptr
        : nullptr; // Read directly from fixed-address `d_step_params_->anchor_tok`!

    const DeviceView cand_ids_dst   = p.out_cand_ids.valid() ? p.out_cand_ids : scratch_cand_ids_.view();
    void* const      cand_probs_ptr = p.out_cand_probs.valid()
        ? p.out_cand_probs.dev_ptr
        : ((p.temperature > 0.0f) ? scratch_cand_probs_.dev_ptr() : nullptr);

    auto emit_draft_kernels = [&]() -> Status {
        Status bst = run_block_and_head(s, p, kv, K_draft, cand_ids_dst, nullptr,
                                        d_step_params_.dev_ptr(), attn_splits);
        if (!bst.ok()) return bst;

        k_dflash::DFlashSelectorLaunchArgs sa{};
        sa.cand_ids        = cand_ids_dst.dev_ptr;
        sa.cand_base       = scratch_cand_base_.dev_ptr();
        sa.hidden_proj     = scratch_sel_proj_.dev_ptr();
        sa.pred_cb         = sel_pred_cb_.dev_ptr();
        sa.succ_cb         = sel_succ_cb_.dev_ptr();
        sa.anchor_ids      = anchor_ids_ptr;
        sa.out_ids         = p.out_draft_ids.dev_ptr;
        sa.out_probs       = p.out_draft_probs.dev_ptr;
        sa.out_k           = p.out_draft_k.dev_ptr;
        sa.out_cand_probs  = cand_probs_ptr;
        sa.K_draft         = K_draft;
        sa.top_k           = cfg_.selector_top_k;
        sa.rank            = cfg_.selector_rank;
        sa.batch_count     = 1u;
        sa.out_stride      = K_draft;
        sa.eos_token_id    = kTokEos;
        sa.ignore_eos_mask = p.ignore_eos ? 1u : 0u;
        sa.min_draft_k     = min_draft_k_;
        sa.vocab_cb        = cfg_.vocab_size_padded;
        sa.softcap         = cfg_.after_correction ? cfg_.softcap : 0.0f;
        sa.step_tau        = step_tau_;
        sa.cum_cut         = cum_cut_;
        sa.anchor_pos[0]   = p.anchor_pos;
        sa.stream_temp[0]  = p.temperature;
        sa.seed_lo[0]      = sp.seed_lo;
        sa.seed_hi[0]      = sp.seed_hi;
        sa.d_step_params   = d_step_params_.dev_ptr();

        k_dflash::hip_launch_dflash_cand_select(s.native_handle(), sa);
        return Status::Ok();
    };

    // Full HipGraph capture & replay path: collapses all ~85 drafter launches into 1 `hipGraphLaunch`!
    if (use_hip_graphs_ && !s.is_capturing()) {
        uint32_t denom_bits = 0u;
        std::memcpy(&denom_bits, &w_head.outer_denom, sizeof(denom_bits));

        DraftGraphSig sig{};
        sig.anchor_embed_ptr    = p.anchor_embed.dev_ptr;
        sig.mask_embed_ptr      = mask_emb.dev_ptr;
        sig.kv_k0_ptr           = kv.k[0].dev_ptr;
        sig.kv_v0_ptr           = kv.v[0].dev_ptr;
        sig.head_data_ptr       = w_head.data.dev_ptr;
        sig.head_scales_ptr     = w_head.scales.dev_ptr;
        sig.head_amax_ptr       = w_head.amax.dev_ptr;
        sig.shortlist_ids_ptr   = use_shortlist ? sl_ids.dev_ptr : nullptr;
        sig.anchor_ids_ptr      = anchor_ids_ptr;
        sig.out_draft_ids_ptr   = p.out_draft_ids.dev_ptr;
        sig.out_draft_probs_ptr = p.out_draft_probs.dev_ptr;
        sig.out_draft_k_ptr     = p.out_draft_k.dev_ptr;
        sig.cand_ids_dst_ptr    = cand_ids_dst.dev_ptr;
        sig.cand_probs_dst_ptr  = cand_probs_ptr;
        sig.kv_ring_cap         = kv.ring_cap;
        sig.head_qk             = static_cast<uint32_t>(w_head.quant_kind);
        sig.head_rows           = w_head.rows;
        sig.head_amax_count     = w_head.amax.valid() ? static_cast<uint32_t>(w_head.amax.size / sizeof(float)) : 0u;
        sig.head_denom_bits     = denom_bits;
        sig.sl_vocab            = use_shortlist ? sl_vocab : 0u;
        sig.out_vocab           = out_vocab;
        sig.K_draft             = K_draft;
        sig.attn_splits         = attn_splits;
        sig.use_shortlist       = use_shortlist ? 1u : 0u;
        sig.gather_by_sl        = gather_by_sl ? 1u : 0u;

        for (auto& entry : graph_entries_) {
            if (entry.sig == sig && entry.exec && entry.exec->valid()) {
                ++graph_hits_;
                last_head_vocab_ = out_vocab;
                return s.launch_graph(*entry.exec);
            }
        }

        Status cap_st = s.begin_capture();
        if (cap_st.ok()) {
            Status emit_st = emit_draft_kernels();
            std::unique_ptr<HipGraphExec> exec;
            Status end_st = s.end_capture(&exec);
            if (!emit_st.ok()) return emit_st;
            if (end_st.ok() && exec && exec->valid()) {
                if (graph_entries_.size() >= kMaxCachedDraftGraphs) {
                    graph_entries_.erase(graph_entries_.begin());
                }
                const HipGraphExec* launched = exec.get();
                graph_entries_.push_back(DraftGraphEntry{sig, std::move(exec)});
                ++graph_misses_;
                last_head_vocab_ = out_vocab;
                return s.launch_graph(*launched);
            }
        }
        // If graph capture is unsupported or fails on this stream/driver, fall through to eager cleanly!
    }

    return emit_draft_kernels();
}

Status DFlash2Drafter::draft_tree(HipStream& s,
                                  const DFlashDraftDispatch& p,
                                  const DFlashTreeConfig& tree_cfg,
                                  DeviceView out_tree_dev) {
    if (!ready_) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: drafter not initialized");
    }
    if (p.max_k == 0u || !p.out_draft_ids.valid() || !p.out_draft_probs.valid() || !p.out_draft_k.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: missing output buffers or max_k==0");
    }

    const uint32_t K_draft = std::min<uint32_t>(p.max_k, 15u);
    ResolvedKV kv{};
    Status st = resolve_kv_views(p.slot_idx, p.dflash_kv_rings, &kv);
    if (!st.ok()) return st;

    const DeviceView mask_emb = p.mask_embed.valid() ? p.mask_embed : mask_embed_;
    if (!p.anchor_embed.valid() || !mask_emb.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: missing anchor_embed or mask_embed");
    }
    const QuantWeightView w_head = p.draft_unembed.data.valid() ? p.draft_unembed : target_head_;
    if (!w_head.data.valid() || w_head.rows == 0u || w_head.cols != cfg_.hidden_size) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: missing or mismatched target LM head");
    }
    if (!supports_head_kind(w_head.quant_kind)) {
        return Status::Err(ErrorCode::Unsupported, "DFlash2 draft_tree: unsupported target LM head QuantKind");
    }

    const DeviceView tree_dst = out_tree_dev.valid() ? out_tree_dev : scratch_tree_out_.view();
    if (tree_dst.size < sizeof(DFlashTreeOutput)) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: out_tree_dev smaller than DFlashTreeOutput");
    }

    const DeviceView sl_ids = p.shortlist_ids.valid() ? p.shortlist_ids : shortlist_ids_.view();
    const uint32_t sl_vocab = p.shortlist_ids.valid()
        ? static_cast<uint32_t>(p.shortlist_ids.size / sizeof(uint32_t))
        : shortlist_vocab_;
    const bool     use_shortlist = sl_ids.valid() && sl_vocab > 0u;
    const bool     gather_by_sl  = use_shortlist && (w_head.rows > sl_vocab);
    const uint32_t out_vocab     = use_shortlist
        ? sl_vocab
        : std::min<uint32_t>(w_head.rows, cfg_.vocab_size_real);
    if (out_vocab == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: empty output vocabulary");
    }
    const uint64_t logits_bytes = static_cast<uint64_t>(K_draft) * out_vocab * sizeof(float);
    if (logits_bytes > scratch_base_logits_.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_tree: logits exceed pre-allocated scratch");
    }

    const uint32_t T            = K_draft + 1u;
    const uint32_t valid_pos_lo = (p.slot_idx < cursors_.size()) ? cursors_[p.slot_idx].valid_pos_lo : 0u;
    const uint32_t win_lo       = (p.anchor_pos > (cfg_.sliding_window - 1u))
                                    ? (p.anchor_pos - (cfg_.sliding_window - 1u)) : 0u;
    const uint32_t ctx_lo       = std::max<uint32_t>(win_lo, valid_pos_lo);
    const uint32_t tot_k        = ((p.anchor_pos + T) > ctx_lo) ? ((p.anchor_pos + T) - ctx_lo) : T;
    const uint32_t attn_splits  = k_dflash::dflash_choose_attn_splits(tot_k, T, cfg_.num_kv_heads);

    // Upload fixed-address 64 B `DFlashStepParamsDev` before graph launch so `draft_tree` replays in 1 launch!
    k_dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos   = p.anchor_pos;
    sp.valid_pos_lo = valid_pos_lo;
    sp.anchor_tok   = p.anchor_tok;
    sp.seed_lo      = static_cast<uint32_t>(p.rng_seed & 0xFFFFFFFFULL);
    sp.seed_hi      = static_cast<uint32_t>(p.rng_seed >> 32);
    sp.temperature  = p.temperature;
    sp.step_tau     = step_tau_;
    sp.cum_cut      = cum_cut_;
    sp.min_draft_k  = min_draft_k_;
    sp.ignore_eos   = p.ignore_eos ? 1u : 0u;

    const uint32_t ring_slot = anchor_ring_idx_++ & 63u;
    const uint64_t ring_off  = static_cast<uint64_t>(ring_slot) * sizeof(k_dflash::DFlashStepParamsDev);
    std::memcpy(pinned_io_.view(ring_off, sizeof(sp)).host_ptr, &sp, sizeof(sp));
    st = s.upload_async(pinned_io_.view(ring_off, sizeof(sp)), d_step_params_.view(), sizeof(sp));
    if (!st.ok()) return st;

    const bool        anchor_from_step = (p.step_params.valid() && p.anchor_tok < 0);
    const void* const anchor_id_ptr    = anchor_from_step
        ? p.step_params.slice(offsetof(StepParams, token_ids), sizeof(int32_t)).dev_ptr
        : nullptr; // Read directly from fixed-address `d_step_params_->anchor_tok`!

    void* const tree_cids_ptr   = p.out_cand_ids.valid() ? p.out_cand_ids.dev_ptr : scratch_tree_cand_ids_.dev_ptr();
    void* const tree_cprobs_ptr = p.out_cand_probs.valid() ? p.out_cand_probs.dev_ptr : scratch_tree_cand_probs_.dev_ptr();
    const uint32_t max_tree_rows = std::clamp<uint32_t>(tree_cfg.max_tree_rows, 2u, 16u);

    auto emit_tree_kernels = [&]() -> Status {
        // Write raw Top-16 candidates into internal `scratch_cand_ids_` so TreeBuild can safely write
        // per-node candidates into `p.out_cand_ids` (or `scratch_tree_cand_ids_`) without aliasing!
        Status bst = run_block_and_head(s, p, kv, K_draft, scratch_cand_ids_.view(), nullptr,
                                        d_step_params_.dev_ptr(), attn_splits);
        if (!bst.ok()) return bst;

        k_dflash::DFlashTreeBuildLaunchArgs ta{};
        ta.cand_ids         = scratch_cand_ids_.dev_ptr();
        ta.cand_base        = scratch_cand_base_.dev_ptr();
        ta.hidden_proj      = scratch_sel_proj_.dev_ptr();
        ta.pred_cb          = sel_pred_cb_.dev_ptr();
        ta.succ_cb          = sel_succ_cb_.dev_ptr();
        ta.anchor_id        = anchor_id_ptr;
        ta.out_ids          = p.out_draft_ids.dev_ptr;
        ta.out_probs        = p.out_draft_probs.dev_ptr;
        ta.out_k            = p.out_draft_k.dev_ptr;
        ta.out_tree         = tree_dst.dev_ptr;
        ta.out_cand_ids     = tree_cids_ptr;
        ta.out_cand_probs   = tree_cprobs_ptr;
        ta.K_draft          = K_draft;
        ta.max_tree_rows    = max_tree_rows;
        ta.top_k            = cfg_.selector_top_k;
        ta.rank             = cfg_.selector_rank;
        ta.anchor_pos       = p.anchor_pos;
        ta.seed_lo          = sp.seed_lo;
        ta.seed_hi          = sp.seed_hi;
        ta.eos_token_id     = kTokEos;
        ta.ignore_eos       = p.ignore_eos ? 1u : 0u;
        ta.tree_enabled     = tree_cfg.tree_enabled ? 1u : 0u;
        ta.vocab_cb         = cfg_.vocab_size_padded;
        ta.min_draft_k      = min_draft_k_;
        ta.softcap          = cfg_.after_correction ? cfg_.softcap : 0.0f;
        ta.temperature      = p.temperature;
        ta.step_tau         = step_tau_;
        ta.cum_cut          = cum_cut_;
        ta.tau_branch_top1  = tree_cfg.tau_branch_top1;
        ta.tau_alt          = tree_cfg.tau_alt;
        ta.tau_alt3         = tree_cfg.tau_alt3;
        ta.tau_branch_path  = tree_cfg.tau_branch_path;
        ta.tau_branch_path3 = tree_cfg.tau_branch_path3;
        ta.tau_ext_step     = tree_cfg.tau_ext_step;
        ta.tau_ext_path     = tree_cfg.tau_ext_path;
        ta.max_branch_s     = tree_cfg.max_branch_s;
        ta.max_branch_depth = tree_cfg.max_branch_depth;
        ta.d_step_params    = d_step_params_.dev_ptr();

        k_dflash::hip_launch_dflash_tree_build(s.native_handle(), ta);
        return Status::Ok();
    };

    if (use_hip_graphs_ && !s.is_capturing()) {
        uint32_t denom_bits = 0u;
        std::memcpy(&denom_bits, &w_head.outer_denom, sizeof(denom_bits));

        // FNV-1a hash of static tree thresholds so different tree configs cache cleanly.
        const float th_vals[7] = {
            tree_cfg.tau_branch_top1, tree_cfg.tau_alt, tree_cfg.tau_alt3,
            tree_cfg.tau_branch_path, tree_cfg.tau_branch_path3,
            tree_cfg.tau_ext_step, tree_cfg.tau_ext_path
        };
        uint64_t th_hash = 14695981039346656037ULL;
        for (float f : th_vals) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &f, sizeof(bits));
            th_hash ^= static_cast<uint64_t>(bits);
            th_hash *= 1099511628211ULL;
        }

        DraftGraphSig sig{};
        sig.anchor_embed_ptr    = p.anchor_embed.dev_ptr;
        sig.mask_embed_ptr      = mask_emb.dev_ptr;
        sig.kv_k0_ptr           = kv.k[0].dev_ptr;
        sig.kv_v0_ptr           = kv.v[0].dev_ptr;
        sig.head_data_ptr       = w_head.data.dev_ptr;
        sig.head_scales_ptr     = w_head.scales.dev_ptr;
        sig.head_amax_ptr       = w_head.amax.dev_ptr;
        sig.shortlist_ids_ptr   = use_shortlist ? sl_ids.dev_ptr : nullptr;
        sig.anchor_ids_ptr      = anchor_id_ptr;
        sig.out_draft_ids_ptr   = p.out_draft_ids.dev_ptr;
        sig.out_draft_probs_ptr = p.out_draft_probs.dev_ptr;
        sig.out_draft_k_ptr     = p.out_draft_k.dev_ptr;
        sig.cand_ids_dst_ptr    = tree_cids_ptr;
        sig.cand_probs_dst_ptr  = tree_cprobs_ptr;
        sig.out_tree_ptr        = tree_dst.dev_ptr;
        sig.kv_ring_cap         = kv.ring_cap;
        sig.head_qk             = static_cast<uint32_t>(w_head.quant_kind);
        sig.head_rows           = w_head.rows;
        sig.head_amax_count     = w_head.amax.valid() ? static_cast<uint32_t>(w_head.amax.size / sizeof(float)) : 0u;
        sig.head_denom_bits     = denom_bits;
        sig.sl_vocab            = use_shortlist ? sl_vocab : 0u;
        sig.out_vocab           = out_vocab;
        sig.K_draft             = K_draft;
        sig.attn_splits         = attn_splits;
        sig.tree_max_rows       = max_tree_rows;
        sig.tree_branch_cfg     = (tree_cfg.tree_enabled ? 1u : 0u) |
                                  ((tree_cfg.max_branch_s & 0xFFu) << 8u) |
                                  ((tree_cfg.max_branch_depth & 0xFFu) << 16u);
        sig.tree_thresh_hash    = th_hash;
        sig.use_shortlist       = use_shortlist ? 1u : 0u;
        sig.gather_by_sl        = gather_by_sl ? 1u : 0u;
        sig.is_tree             = 1u;

        for (auto& entry : graph_entries_) {
            if (entry.sig == sig && entry.exec && entry.exec->valid()) {
                ++graph_hits_;
                last_head_vocab_ = out_vocab;
                return s.launch_graph(*entry.exec);
            }
        }

        Status cap_st = s.begin_capture();
        if (cap_st.ok()) {
            Status emit_st = emit_tree_kernels();
            std::unique_ptr<HipGraphExec> exec;
            Status end_st = s.end_capture(&exec);
            if (!emit_st.ok()) return emit_st;
            if (end_st.ok() && exec && exec->valid()) {
                if (graph_entries_.size() >= kMaxCachedDraftGraphs) {
                    graph_entries_.erase(graph_entries_.begin());
                }
                const HipGraphExec* launched = exec.get();
                graph_entries_.push_back(DraftGraphEntry{sig, std::move(exec)});
                ++graph_misses_;
                last_head_vocab_ = out_vocab;
                return s.launch_graph(*launched);
            }
        }
    }

    return emit_tree_kernels();
}

Status DFlash2Drafter::download_tree_plan(HipStream& s,
                                          uint32_t pos0,
                                          uint32_t trunk_k,
                                          DFlashTreePlan* out_plan,
                                          DeviceView tree_dev) const {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 download_tree_plan: null out_plan");
    }
    const DeviceView src = tree_dev.valid() ? tree_dev : scratch_tree_out_.view();
    if (!src.valid() || src.size < sizeof(DFlashTreeOutput)) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 download_tree_plan: invalid tree buffer");
    }

    DFlashTreeOutput raw{};
    Status st = s.download_sync(src, &raw, sizeof(DFlashTreeOutput));
    if (!st.ok()) return st;

    DFlashTreePlan plan{};
    plan.trunk_k = trunk_k;
    plan.R       = std::clamp<uint32_t>(raw.R, 1u, 16u);
    plan.is_tree = (raw.is_tree != 0u);
    for (uint32_t r = 0u; r < plan.R; ++r) {
        plan.token_ids[r]     = raw.token_ids[r];
        plan.parent[r]        = static_cast<int8_t>(raw.parent[r]);
        plan.depth[r]         = raw.depth[r];
        plan.pos_lane[r]      = pos0 + raw.depth[r];
        plan.ancestor_mask[r] = raw.ancestor_mask[r];
        plan.node_probs[r]    = raw.node_probs[r];
        plan.child_count[r]   = raw.child_count[r];
    }
    std::memcpy(plan.children, raw.children, sizeof(plan.children));
    *out_plan = plan;
    return Status::Ok();
}

void DFlash2Drafter::compact_taps(HipStream& s,
                                  const DeviceView tap_bufs[4],
                                  const uint32_t win_lanes[16],
                                  uint32_t win_len) {
    if (!ready_ || win_len <= 1u) return;
    k_dflash::hip_launch_dflash_compact_taps(
        s.native_handle(),
        tap_bufs[0].dev_ptr, tap_bufs[1].dev_ptr, tap_bufs[2].dev_ptr, tap_bufs[3].dev_ptr,
        win_lanes, std::min<uint32_t>(win_len, 16u), cfg_.hidden_size);
}

Status DFlash2Drafter::ingest_batch(HipStream& s, const DFlashIngestBatchDispatch& p) {
    if (!ready_) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 ingest_batch: drafter not initialized");
    }
    const uint32_t B = std::min<uint32_t>(p.batch_size, DFlashIngestBatchDispatch::kMaxBatchSlots);
    if (B == 0u) return Status::Ok();
    for (int i = 0; i < 4; ++i) {
        if (!p.tap_bufs[i].valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "DFlash2 ingest_batch: missing tap buffer");
        }
    }

    // Collect active slots & check if single active slot can go directly through `ingest()`.
    uint32_t active_idx[DFlashIngestBatchDispatch::kMaxBatchSlots];
    uint32_t active_cnt = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        if (p.slots[b].num_commit > 0u) active_idx[active_cnt++] = b;
    }
    if (active_cnt == 0u) return Status::Ok();
    if (active_cnt == 1u) {
        const auto& sl = p.slots[active_idx[0]];
        const uint64_t row_bytes = static_cast<uint64_t>(cfg_.hidden_size) * sizeof(uint16_t);
        DFlashIngestDispatch one{};
        for (uint32_t t = 0u; t < 4u; ++t) {
            one.tap_bufs[t] = p.tap_bufs[t].slice(
                static_cast<uint64_t>(sl.row_offset) * row_bytes,
                static_cast<uint64_t>(sl.num_commit) * row_bytes);
        }
        one.dflash_kv_rings = sl.dflash_kv_rings;
        one.slot_idx        = sl.slot_idx;
        one.pos0            = sl.pos0;
        one.num_commit      = sl.num_commit;
        return ingest(s, one);
    }

    // Resolve all active slots' KV rings upfront.
    ResolvedKV kv_arr[DFlashIngestBatchDispatch::kMaxBatchSlots];
    uint32_t   rem_rows[DFlashIngestBatchDispatch::kMaxBatchSlots];
    uint32_t   prog_rows[DFlashIngestBatchDispatch::kMaxBatchSlots];
    for (uint32_t i = 0u; i < active_cnt; ++i) {
        const auto& sl = p.slots[active_idx[i]];
        Status st = resolve_kv_views(sl.slot_idx, sl.dflash_kv_rings, &kv_arr[i]);
        if (!st.ok()) return st;
        rem_rows[i]  = sl.num_commit;
        prog_rows[i] = 0u;
    }

    void* hs              = s.native_handle();
    const uint32_t H      = cfg_.hidden_size;
    const uint32_t q_dim  = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    // Pack all active slots' committed taps into chunks of <= kIngestChunkRows (512) and run ONE
    // batched WMMA `fc` + `rmsnorm` + 5x (`kv` WMMA + `qk_rope_write_ring_batch`) per chunk!
    for (;;) {
        k_dflash::DFlashBatchLayerSlots base_slots{};
        uint32_t chunk_total = 0u;
        uint32_t max_r_slot  = 0u;
        uint32_t map_i[DFlashIngestBatchDispatch::kMaxBatchSlots];

        for (uint32_t i = 0u; i < active_cnt && chunk_total < kIngestChunkRows; ++i) {
            if (rem_rows[i] == 0u) continue;
            const uint32_t take = std::min<uint32_t>(rem_rows[i], kIngestChunkRows - chunk_total);
            const auto&    sl   = p.slots[active_idx[i]];
            const uint32_t bi   = base_slots.batch_size++;
            map_i[bi]                 = i;
            base_slots.pos0[bi]       = sl.pos0 + prog_rows[i];
            base_slots.ring_cap[bi]   = kv_arr[i].ring_cap;
            base_slots.src_row_off[bi]= sl.row_offset + prog_rows[i];
            base_slots.dst_row_off[bi]= chunk_total;
            base_slots.num_rows[bi]   = take;
            chunk_total += take;
            max_r_slot   = std::max<uint32_t>(max_r_slot, take);
            prog_rows[i] += take;
            rem_rows[i]  -= take;
        }
        if (chunk_total == 0u) break;

        k_dflash::hip_launch_dflash_concat_taps_batch(
            hs, p.tap_bufs[0].dev_ptr, p.tap_bufs[1].dev_ptr,
            p.tap_bufs[2].dev_ptr, p.tap_bufs[3].dev_ptr,
            scratch_taps_cat_.dev_ptr(), base_slots, max_r_slot, H);

        launch_linear(s, scratch_taps_cat_.view(), fc_, scratch_h_ctx_.view(),
                      chunk_total, H, 4u * H, 0u, H, H,
                      fc_.sc2[0], fc_.sc2[0], fc_.sc2[0], /*out_f32=*/false);

        k_dflash::hip_launch_dflash_rmsnorm(
            hs, scratch_h_ctx_.dev_ptr(), hidden_norm_w_.dev_ptr(), scratch_h_ctx_.dev_ptr(),
            chunk_total, H, 0u, 0u, 0u, cfg_.rms_norm_eps);

        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const LayerWeights& lw = layers_[l];
            launch_linear(s, scratch_h_ctx_.view(), lw.qkv, scratch_kv_ingest_.view(),
                          chunk_total, 2u * kv_dim, H, q_dim, kv_dim, 2u * kv_dim,
                          lw.qkv.sc2[1], lw.qkv.sc2[2], 1.0f, /*out_f32=*/false);

            k_dflash::DFlashBatchLayerSlots l_slots = base_slots;
            for (uint32_t bi = 0u; bi < base_slots.batch_size; ++bi) {
                l_slots.kv_k[bi] = kv_arr[map_i[bi]].k[l].dev_ptr;
                l_slots.kv_v[bi] = kv_arr[map_i[bi]].v[l].dev_ptr;
            }
            k_dflash::hip_launch_dflash_qk_rope_write_ring_batch(
                hs, scratch_kv_ingest_.dev_ptr(), lw.q_norm.dev_ptr(), lw.k_norm.dev_ptr(),
                nullptr, l_slots, max_r_slot, cfg_.num_q_heads, cfg_.num_kv_heads,
                cfg_.head_dim, /*has_q=*/false, cfg_.rms_norm_eps, cfg_.rope_theta);
        }
    }

    for (uint32_t i = 0u; i < active_cnt; ++i) {
        const auto& sl = p.slots[active_idx[i]];
        DFlashSlotCursor& cur = cursors_[sl.slot_idx];
        if (!cur.has_open) {
            cur.committed_len = std::max<uint32_t>(cur.committed_len, sl.pos0 + sl.num_commit);
        }
    }
    return Status::Ok();
}

Status DFlash2Drafter::draft_batch(HipStream& s, const DFlashDraftBatchDispatch& p) {
    if (!ready_) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_batch: drafter not initialized");
    }
    const uint32_t B = std::min<uint32_t>(p.batch_size, DFlashDraftBatchDispatch::kMaxBatchSlots);
    if (B == 0u) return Status::Ok();
    if (p.max_k == 0u || !p.anchor_embeds.valid() || !p.out_draft_ids.valid() ||
        !p.out_draft_probs.valid() || !p.out_draft_k.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_batch: missing required buffers or max_k==0");
    }

    // Route B == 1 directly to `draft_linear()` so c=1 keeps 1-launch HipGraph replay!
    if (B == 1u) {
        const auto& sl = p.slots[0];
        const uint64_t row_bytes      = static_cast<uint64_t>(cfg_.hidden_size) * sizeof(uint16_t);
        const uint64_t k_i32_bytes    = static_cast<uint64_t>(p.max_k) * sizeof(int32_t);
        const uint64_t k_f32_bytes    = static_cast<uint64_t>(p.max_k) * sizeof(float);
        const uint64_t cand_i32_bytes = static_cast<uint64_t>(p.max_k) * cfg_.selector_top_k * sizeof(int32_t);
        const uint64_t cand_f32_bytes = static_cast<uint64_t>(p.max_k) * cfg_.selector_top_k * sizeof(float);
        DFlashDraftDispatch one{};
        one.anchor_embed    = p.anchor_embeds.slice(0ULL, row_bytes);
        one.mask_embed      = p.mask_embed;
        one.dflash_kv_rings = sl.dflash_kv_rings;
        one.draft_unembed   = p.draft_unembed;
        one.shortlist_ids   = p.shortlist_ids;
        one.out_draft_ids   = p.out_draft_ids.slice(0ULL, k_i32_bytes);
        one.out_draft_probs = p.out_draft_probs.slice(0ULL, k_f32_bytes);
        one.out_draft_k     = p.out_draft_k.slice(0ULL, sizeof(uint32_t));
        if (p.out_cand_ids.valid())   one.out_cand_ids   = p.out_cand_ids.slice(0ULL, cand_i32_bytes);
        if (p.out_cand_probs.valid()) one.out_cand_probs = p.out_cand_probs.slice(0ULL, cand_f32_bytes);
        one.slot_idx    = sl.slot_idx;
        one.anchor_pos  = sl.anchor_pos;
        one.anchor_tok  = sl.anchor_tok;
        one.max_k       = p.max_k;
        one.temperature = sl.temperature;
        one.rng_seed    = sl.rng_seed;
        one.ignore_eos  = sl.ignore_eos;
        return draft_linear(s, one);
    }

    const DeviceView mask_emb = p.mask_embed.valid() ? p.mask_embed : mask_embed_;
    if (!mask_emb.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_batch: missing mask_embed");
    }
    const QuantWeightView w_head = p.draft_unembed.data.valid() ? p.draft_unembed : target_head_;
    if (!w_head.data.valid() || w_head.rows == 0u || w_head.cols != cfg_.hidden_size) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_batch: missing or mismatched target LM head");
    }
    if (!supports_head_kind(w_head.quant_kind)) {
        return Status::Err(ErrorCode::Unsupported, "DFlash2 draft_batch: unsupported target LM head QuantKind");
    }

    const DeviceView sl_ids = p.shortlist_ids.valid() ? p.shortlist_ids : shortlist_ids_.view();
    const uint32_t sl_vocab = p.shortlist_ids.valid()
        ? static_cast<uint32_t>(p.shortlist_ids.size / sizeof(uint32_t))
        : shortlist_vocab_;
    const bool     use_shortlist = sl_ids.valid() && sl_vocab > 0u;
    const bool     gather_by_sl  = use_shortlist && (w_head.rows > sl_vocab);
    const uint32_t out_vocab     = use_shortlist
        ? sl_vocab
        : std::min<uint32_t>(w_head.rows, cfg_.vocab_size_real);
    if (out_vocab == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "DFlash2 draft_batch: empty output vocabulary");
    }

    void* hs               = s.native_handle();
    const uint32_t K_draft = std::min<uint32_t>(p.max_k, 15u);
    const uint32_t T_slot  = K_draft + 1u;
    const uint32_t H       = cfg_.hidden_size;
    const uint32_t I       = cfg_.intermediate_size;
    const uint32_t G       = H / cfg_.conv_group_size;
    const uint32_t kp_dim  = 2u * cfg_.conv_kernel_size * G;
    const uint32_t q_dim   = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim  = cfg_.num_kv_heads * cfg_.head_dim;
    const uint32_t max_sub = std::max<uint32_t>(1u, std::min<uint32_t>(B, kMaxBlockRows / T_slot));

    const uint64_t row_bytes      = static_cast<uint64_t>(H) * sizeof(uint16_t);
    const uint64_t k_i32_bytes    = static_cast<uint64_t>(p.max_k) * sizeof(int32_t);
    const uint64_t k_f32_bytes    = static_cast<uint64_t>(p.max_k) * sizeof(float);
    const uint64_t cand_i32_bytes = static_cast<uint64_t>(p.max_k) * cfg_.selector_top_k * sizeof(int32_t);
    const uint64_t cand_f32_bytes = static_cast<uint64_t>(p.max_k) * cfg_.selector_top_k * sizeof(float);

    // Single pass for ALL standard configs (`B <= 16, max_k <= 7 => B*(K+1) <= 128 == kMaxBlockRows`)!
    for (uint32_t b0 = 0u; b0 < B; b0 += max_sub) {
        const uint32_t sub_B   = std::min<uint32_t>(max_sub, B - b0);
        const uint32_t M_total = sub_B * T_slot;
        const uint32_t M_pack  = sub_B * K_draft;

        ResolvedKV kv_arr[DFlashDraftBatchDispatch::kMaxBatchSlots];
        k_dflash::DFlashBatchLayerSlots base_slots{};
        base_slots.batch_size = sub_B;

        uint32_t max_tot_k  = T_slot;
        bool     any_sample = false;
        int32_t  anc_toks[DFlashDraftBatchDispatch::kMaxBatchSlots] = {};

        for (uint32_t bi = 0u; bi < sub_B; ++bi) {
            const auto& sl = p.slots[b0 + bi];
            Status st = resolve_kv_views(sl.slot_idx, sl.dflash_kv_rings, &kv_arr[bi]);
            if (!st.ok()) return st;
            const uint32_t v_lo   = (sl.slot_idx < cursors_.size()) ? cursors_[sl.slot_idx].valid_pos_lo : 0u;
            const uint32_t win_lo = (sl.anchor_pos > (cfg_.sliding_window - 1u))
                                      ? (sl.anchor_pos - (cfg_.sliding_window - 1u)) : 0u;
            const uint32_t ctx_lo = std::max<uint32_t>(win_lo, v_lo);
            const uint32_t tot_k  = ((sl.anchor_pos + T_slot) > ctx_lo) ? ((sl.anchor_pos + T_slot) - ctx_lo) : T_slot;
            max_tot_k             = std::max<uint32_t>(max_tot_k, tot_k);
            any_sample            = any_sample || (sl.temperature > 0.0f);
            anc_toks[bi]          = sl.anchor_tok;

            base_slots.pos0[bi]         = sl.anchor_pos;
            base_slots.valid_pos_lo[bi] = v_lo;
            base_slots.ring_cap[bi]     = kv_arr[bi].ring_cap;
            base_slots.dst_row_off[bi]  = bi * T_slot;
            base_slots.num_rows[bi]     = T_slot;
        }

        // Bound Split-K splits cleanly within pre-allocated `scratch_attn_ml_`/`scratch_attn_acc_`
        // (`kMaxAttnSplitRows = 512`) and avoid `ROCm/TheRock#8634` `2048 * k +/- 64` wave stalls
        // (e.g. `B=16, T=4, splits=4 -> 4096 waves` nudged to `3` = 3072 waves + 2x in-WG wave-split!).
        const uint32_t max_splits_mem = std::max<uint32_t>(1u, std::min<uint32_t>(kMaxSplits, kMaxAttnSplitRows / M_total));
        const uint32_t base_wgs       = cfg_.num_kv_heads * sub_B * ceil_div_u32(T_slot, 8u);
        uint32_t eff_splits = 1u;
        if (max_tot_k > 32u) {
            const uint32_t target_wgs = 128u; // >= 2 WGs/CU across 64 CUs
            const uint32_t want       = (base_wgs > 0u) ? ceil_div_u32(target_wgs, base_wgs) : 1u;
            eff_splits                = std::clamp<uint32_t>(std::max<uint32_t>(want, 2u), 1u, max_splits_mem);
            if (max_tot_k > 256u) eff_splits = std::min<uint32_t>(max_splits_mem, std::max<uint32_t>(eff_splits, 4u));
            auto hits_stall = [](uint32_t waves) noexcept -> bool {
                if (waves < 1984u) return false;
                const uint32_t rem = waves & 2047u;
                return (rem <= 64u) || (rem >= 1984u);
            };
            while (eff_splits > 1u && hits_stall(base_wgs * eff_splits * 8u)) {
                --eff_splits;
            }
        }

        // Upload sub_B anchor token IDs asynchronously through rotating 64 B pinned ring slot.
        const uint32_t ring_slot = anchor_ring_idx_++ & 63u;
        const uint64_t ring_off  = static_cast<uint64_t>(ring_slot) * sizeof(k_dflash::DFlashStepParamsDev);
        const uint64_t anc_bytes = static_cast<uint64_t>(sub_B) * sizeof(int32_t);
        std::memcpy(pinned_io_.view(ring_off, anc_bytes).host_ptr, anc_toks, anc_bytes);
        Status st = s.upload_async(pinned_io_.view(ring_off, anc_bytes),
                                   scratch_anchor_ids_.view(0ULL, anc_bytes), anc_bytes);
        if (!st.ok()) return st;

        // 1. Batched block input [sub_B, T_slot, H] + Layer-0 RMSNorm
        const DeviceView anc_slice = p.anchor_embeds.slice(
            static_cast<uint64_t>(b0) * row_bytes, static_cast<uint64_t>(sub_B) * row_bytes);
        k_dflash::hip_launch_dflash_build_block_and_norm(
            hs, anc_slice.dev_ptr, mask_emb.dev_ptr, layers_[0].ln1.dev_ptr(),
            scratch_x_[0].dev_ptr(), scratch_n_.dev_ptr(), M_total, T_slot, H, cfg_.rms_norm_eps);

        // 2. Single-pass batched 5-layer NVFP4/BF16 block-diffusion transformer (M_total <= 128!)
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const LayerWeights& lw = layers_[l];
            const bool is_last     = (l + 1u == cfg_.num_layers);

            k_dflash::DFlashBatchLayerSlots l_slots = base_slots;
            for (uint32_t bi = 0u; bi < sub_B; ++bi) {
                l_slots.kv_k[bi] = kv_arr[bi].k[l].dev_ptr;
                l_slots.kv_v[bi] = kv_arr[bi].v[l].dev_ptr;
            }

            // 2a. Attention dynamic conv kernel projection + branch 0
            launch_linear(s, scratch_n_.view(), lw.aconv.kp, scratch_dyn_.view(),
                          M_total, kp_dim, H, 0u, kp_dim, kp_dim,
                          lw.aconv.kp.sc2[0], lw.aconv.kp.sc2[0], lw.aconv.kp.sc2[0], false);
            k_dflash::hip_launch_dflash_dyn_conv(
                hs, scratch_n_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.aconv.base_bf16.dev_ptr(),
                scratch_c_.dev_ptr(), M_total, H, G, cfg_.conv_kernel_size, /*branch_idx=*/0u, T_slot);

            // 2b. Stacked batched QKV WMMA + batched per-slot QK-RMSNorm/RoPE/KV-ring write
            launch_linear(s, scratch_c_.view(), lw.qkv, scratch_qkv_.view(),
                          M_total, q_dim + 2u * kv_dim, H, 0u, q_dim, q_dim + kv_dim,
                          lw.qkv.sc2[0], lw.qkv.sc2[1], lw.qkv.sc2[2], false);
            k_dflash::hip_launch_dflash_qk_rope_write_ring_batch(
                hs, scratch_qkv_.dev_ptr(), lw.q_norm.dev_ptr(), lw.k_norm.dev_ptr(),
                scratch_q_rot_.dev_ptr(), l_slots, T_slot,
                cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim,
                /*has_q=*/true, cfg_.rms_norm_eps, cfg_.rope_theta);

            // 2c. Batched per-slot non-causal SWA-2048 GQA-4 block attention
            k_dflash::hip_launch_dflash_block_attn_batch(
                hs, scratch_q_rot_.dev_ptr(), l_slots,
                scratch_attn_ml_.dev_ptr(), scratch_attn_acc_.dev_ptr(), scratch_attn_out_.dev_ptr(),
                T_slot, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim,
                cfg_.sliding_window, eff_splits);

            // 2d. Batched O WMMA + attention conv branch 1 + residual + ln2
            launch_linear(s, scratch_attn_out_.view(), lw.o, scratch_o_out_.view(),
                          M_total, H, q_dim, 0u, H, H, lw.o.sc2[0], lw.o.sc2[0], lw.o.sc2[0], false);
            k_dflash::hip_launch_dflash_dyn_conv_res_norm(
                hs, scratch_o_out_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.aconv.base_bf16.dev_ptr(),
                scratch_x_[0].dev_ptr(), lw.ln2.dev_ptr(),
                scratch_x_[1].dev_ptr(), scratch_n_.dev_ptr(),
                M_total, H, G, cfg_.conv_kernel_size, /*branch_idx=*/1u, T_slot, /*pack_k=*/0u, cfg_.rms_norm_eps);

            // 2e. MLP dynamic conv kernel projection + branch 0
            launch_linear(s, scratch_n_.view(), lw.mconv.kp, scratch_dyn_.view(),
                          M_total, kp_dim, H, 0u, kp_dim, kp_dim,
                          lw.mconv.kp.sc2[0], lw.mconv.kp.sc2[0], lw.mconv.kp.sc2[0], false);
            k_dflash::hip_launch_dflash_dyn_conv(
                hs, scratch_n_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.mconv.base_bf16.dev_ptr(),
                scratch_c_.dev_ptr(), M_total, H, G, cfg_.conv_kernel_size, /*branch_idx=*/0u, T_slot);

            // 2f. Batched fused SwiGLU WMMA -> down WMMA + MLP conv branch 1 + residual + next ln1 / final_norm (packed M_pack!)
            if (lw.gu.is_fitq) {
                launch_linear(s, scratch_c_.view(), lw.gu, scratch_mlp_mid_.view(),
                              M_total, I, H, 0u, I, I, 1.0f, 1.0f, 1.0f, false);
                launch_linear(s, scratch_c_.view(), lw.gu, scratch_fitq_up_.view(),
                              M_total, I, H, I, I, I, 1.0f, 1.0f, 1.0f, false);
                kernels::launch_fitq_swiglu_bf16_inplace(
                    hs, scratch_mlp_mid_.dev_ptr(), scratch_fitq_up_.dev_ptr(),
                    static_cast<uint64_t>(M_total) * I);
            } else if (lw.gu.is_nvfp4) {
                k_dflash::hip_launch_dflash_swiglu_nvfp4(
                    hs, scratch_c_.dev_ptr(), lw.gu.w.dev_ptr(), lw.gu.sc.dev_ptr(),
                    scratch_mlp_mid_.dev_ptr(), M_total, I, H, lw.gu.sc2[0], lw.gu.sc2[1]);
            } else {
                k_dflash::hip_launch_dflash_swiglu_bf16(
                    hs, scratch_c_.dev_ptr(), lw.gu.w.dev_ptr(),
                    scratch_mlp_mid_.dev_ptr(), M_total, I, H);
            }

            launch_linear(s, scratch_mlp_mid_.view(), lw.down, scratch_o_out_.view(),
                          M_total, H, I, 0u, H, H, lw.down.sc2[0], lw.down.sc2[0], lw.down.sc2[0], false);

            const void* next_norm_w = is_last ? final_norm_w_.dev_ptr() : layers_[l + 1u].ln1.dev_ptr();
            void*       next_norm_o = is_last ? scratch_h_final_.dev_ptr() : scratch_n_.dev_ptr();
            k_dflash::hip_launch_dflash_dyn_conv_res_norm(
                hs, scratch_o_out_.dev_ptr(), scratch_dyn_.dev_ptr(), lw.mconv.base_bf16.dev_ptr(),
                scratch_x_[1].dev_ptr(), next_norm_w,
                scratch_x_[0].dev_ptr(), next_norm_o,
                M_total, H, G, cfg_.conv_kernel_size, /*branch_idx=*/1u, T_slot,
                is_last ? K_draft : 0u, cfg_.rms_norm_eps);
        }

        // 3. Batched CandidateSelector hidden projection `[M_pack, selector_rank]` F32
        launch_linear(s, scratch_h_final_.view(), sel_proj_, scratch_sel_proj_.view(),
                      M_pack, cfg_.selector_rank, H, 0u, cfg_.selector_rank, cfg_.selector_rank,
                      sel_proj_.sc2[0], sel_proj_.sc2[0], sel_proj_.sc2[0], /*out_f32=*/true);

        // 4 & 5. Batched 32K shortlist (or chunked 200K full-vocab) LM Head + Top-16
        const DeviceView cand_ids_dst = p.out_cand_ids.valid()
            ? p.out_cand_ids.slice(static_cast<uint64_t>(b0) * cand_i32_bytes,
                                   static_cast<uint64_t>(sub_B) * cand_i32_bytes)
            : scratch_cand_ids_.view();
        const k_dflash::DFlashHeadWeightArgs head_args = k_dflash::to_head_args(w_head);
        const uint32_t num_chunks = (out_vocab >= 4096u)
            ? kTop16Chunks
            : std::clamp<uint32_t>(ceil_div_u32(out_vocab, 128u), 1u, kTop16Chunks);
        const uint32_t max_head_rows = std::max<uint32_t>(
            1u, static_cast<uint32_t>(scratch_base_logits_.size() / (static_cast<uint64_t>(out_vocab) * sizeof(float))));

        for (uint32_t m_off = 0u; m_off < M_pack; m_off += max_head_rows) {
            const uint32_t m_chk = std::min<uint32_t>(max_head_rows, M_pack - m_off);
            const DeviceView h_sl = scratch_h_final_.view(
                static_cast<uint64_t>(m_off) * row_bytes, static_cast<uint64_t>(m_chk) * row_bytes);
            const DeviceView cid_sl = cand_ids_dst.slice(
                static_cast<uint64_t>(m_off) * k_dflash::kDFlashTopK * sizeof(int32_t),
                static_cast<uint64_t>(m_chk) * k_dflash::kDFlashTopK * sizeof(int32_t));
            const DeviceView cb_sl = scratch_cand_base_.view(
                static_cast<uint64_t>(m_off) * k_dflash::kDFlashTopK * sizeof(float),
                static_cast<uint64_t>(m_chk) * k_dflash::kDFlashTopK * sizeof(float));

            k_dflash::hip_launch_dflash_lm_head(
                hs, h_sl.dev_ptr, head_args,
                gather_by_sl ? sl_ids.dev_ptr : nullptr,
                scratch_base_logits_.dev_ptr(),
                m_chk, out_vocab, H, gather_by_sl);

            k_dflash::hip_launch_dflash_top16(
                hs, scratch_base_logits_.dev_ptr(),
                use_shortlist ? sl_ids.dev_ptr : nullptr,
                scratch_s1_ids_.dev_ptr(), scratch_s1_vals_.dev_ptr(),
                cid_sl.dev_ptr, cb_sl.dev_ptr,
                m_chk, out_vocab, num_chunks, use_shortlist ? sl_vocab : 0u);
        }

        // 6. Batched per-slot CandidateSelector (`grid = sub_B`, `after_correction` softcap-30, greedy & Philox T>0!)
        void* const cand_probs_ptr = p.out_cand_probs.valid()
            ? p.out_cand_probs.slice(static_cast<uint64_t>(b0) * cand_f32_bytes,
                                     static_cast<uint64_t>(sub_B) * cand_f32_bytes).dev_ptr
            : (any_sample ? scratch_cand_probs_.dev_ptr() : nullptr);

        k_dflash::DFlashSelectorLaunchArgs sa{};
        sa.cand_ids       = cand_ids_dst.dev_ptr;
        sa.cand_base      = scratch_cand_base_.dev_ptr();
        sa.hidden_proj    = scratch_sel_proj_.dev_ptr();
        sa.pred_cb        = sel_pred_cb_.dev_ptr();
        sa.succ_cb        = sel_succ_cb_.dev_ptr();
        sa.anchor_ids     = scratch_anchor_ids_.dev_ptr();
        sa.out_ids        = p.out_draft_ids.slice(static_cast<uint64_t>(b0) * k_i32_bytes,
                                                  static_cast<uint64_t>(sub_B) * k_i32_bytes).dev_ptr;
        sa.out_probs      = p.out_draft_probs.slice(static_cast<uint64_t>(b0) * k_f32_bytes,
                                                    static_cast<uint64_t>(sub_B) * k_f32_bytes).dev_ptr;
        sa.out_k          = p.out_draft_k.slice(static_cast<uint64_t>(b0) * sizeof(uint32_t),
                                                static_cast<uint64_t>(sub_B) * sizeof(uint32_t)).dev_ptr;
        sa.out_cand_probs = cand_probs_ptr;
        sa.K_draft        = K_draft;
        sa.top_k          = cfg_.selector_top_k;
        sa.rank           = cfg_.selector_rank;
        sa.batch_count    = sub_B;
        sa.out_stride     = p.max_k;
        sa.eos_token_id   = kTokEos;
        sa.min_draft_k    = min_draft_k_;
        sa.vocab_cb       = cfg_.vocab_size_padded;
        sa.softcap        = cfg_.after_correction ? cfg_.softcap : 0.0f;
        sa.step_tau       = step_tau_;
        sa.cum_cut        = cum_cut_;
        sa.d_step_params  = nullptr;

        uint32_t ig_mask = 0u;
        for (uint32_t bi = 0u; bi < sub_B; ++bi) {
            const auto& sl     = p.slots[b0 + bi];
            sa.anchor_pos[bi]  = sl.anchor_pos;
            sa.stream_temp[bi] = sl.temperature;
            sa.seed_lo[bi]     = static_cast<uint32_t>(sl.rng_seed & 0xFFFFFFFFULL);
            sa.seed_hi[bi]     = static_cast<uint32_t>(sl.rng_seed >> 32);
            if (sl.ignore_eos) ig_mask |= (1u << bi);
        }
        sa.ignore_eos_mask = ig_mask;

        k_dflash::hip_launch_dflash_cand_select(hs, sa);
        last_head_vocab_ = out_vocab;
    }

    return Status::Ok();
}

} // namespace magneto
