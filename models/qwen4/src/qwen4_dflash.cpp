// models/qwen4/src/qwen4_dflash.cpp — Qwen4 DFlash2 block-diffusion drafter (FITQ 6.00bpw, Slice F3c Call 1).
// PURE C++20: no <hip/...>, no inkling2. Kernels come from `dflash_launchers.hpp` / `fitq_launchers.hpp`.

#include "qwen4_dflash.hpp"

#include "dflash_launchers.hpp"
#include "fitq_launchers.hpp"

#include <simdjson.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace magneto::qwen4 {

namespace {

namespace dj = simdjson::dom;

// Same knobs as Qwen4Graph::linear_fitq: INT8 WMMA is integer-exact (0-bit-diff vs SIMT A8), so M >= min_m (default 8;
// M=4 stays on SIMT for c=4 throughput) takes WMMA; MAGNETO_FITQ_WMMA_ROWS_EXACT=0 restores SIMT for M <= 16.
uint32_t fitq_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 8u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 16ul));
    }();
    return v;
}

bool fitq_wmma_rows_exact_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_WMMA_ROWS_EXACT");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

constexpr uint64_t kMaxFitqHeader  = 256ULL << 20;
constexpr uint32_t kTop16Chunks    = k_dflash::kDFlashTopChunks;
constexpr uint32_t kTopK           = k_dflash::kDFlashTopK;
constexpr uint32_t kMaxAttnSplits  = 16;  // scratch sizing for dflash_choose_attn_splits (<= 16)
constexpr uint32_t kAttnRowTiles   = 16;  // scratch sizing: query rows per (split, head) slot (T <= 16)
// The shared DFlash2 block-attention kernels (`dflash_ops.hip`: k_dflash_block_attn_s1 / _batch_s1) tile query heads
// per kv head in chunks of 4 over grid.x (gqa 8 -> 2 chunks); the 4-head WMMA path is gated to gqa <= 4.
// Qwen4's drafter is GQA-8 (16 q / 2 kv heads).
constexpr uint32_t kBlockAttnMaxGqa = 8;

// pinned staging layout (bytes)
constexpr uint64_t kPinCandI     = 128;   // I32 [block, 16]  (<= 1024 B)
constexpr uint64_t kPinCandV     = 1152;  // F32 [block, 16]  (<= 1024 B)
constexpr uint64_t kPinStep      = 2304;  // ring of step blocks (mirrors `d_step_`)
constexpr uint64_t kPinStepSlots = 8;
constexpr uint64_t kPinBytes     = 4096;

// fixed-address device step block `d_step_` (one 128 B H2D per proposal)
constexpr uint64_t kStepIdsOff = sizeof(k_dflash::DFlashStepParamsDev);  // 64: I32 block ids follow the params
constexpr uint64_t kStepBytes  = 128;
// packed selector output `d_out_pack_`: [uint32 nk | int32 ids[kMaxDraftTokens] | float probs[kMaxDraftTokens]]
constexpr uint64_t kOutIdsOff   = 4;
constexpr uint64_t kOutProbsOff = kOutIdsOff + uint64_t(kMaxDraftTokens) * 4u;
constexpr uint64_t kOutPackBytes = kOutProbsOff + uint64_t(kMaxDraftTokens) * 4u;
// confidence cut quantum on the full-proposal path (bounded, exact graph keys): cut_q * 0.05
constexpr float    kCutStep = 0.05f;
constexpr float    kCutQuantsPerUnit = 20.0f;
static_assert(kStepIdsOff == 64u, "DFlashStepParamsDev is one 64 B cacheline");
static_assert(kStepIdsOff + uint64_t(Qwen4DFlashDrafter::kMaxBlock) * 4u <= kStepBytes, "block ids fit the step block");
static_assert(kPinStep >= kPinCandV + 1024u, "step ring after the candidate staging");
static_assert(kPinStep + kPinStepSlots * kStepBytes <= kPinBytes, "step ring fits the pinned staging");

Status err(ErrorCode c, const std::string& m) { return Status::Err(c, "qwen4 dflash: " + m); }
Status bad(const std::string& m) { return err(ErrorCode::InvalidArgument, m); }
Status fmt_err(const std::string& m) { return err(ErrorCode::FormatError, m); }

uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::string resolve_fitq_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_regular_file(p, ec)) return path;
    if (fs::is_directory(p, ec)) {
        std::string found;
        for (const auto& e : fs::directory_iterator(p, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".fitq") {
                if (!found.empty()) return {};  // ambiguous
                found = e.path().string();
            }
        }
        return found;
    }
    return {};
}

bool pread_exact(int fd, void* dst, uint64_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, static_cast<size_t>(n), static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<uint64_t>(r);
    }
    return true;
}

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f) : fd(f) {}
    ~FdGuard() { if (fd >= 0) ::close(fd); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

// int / uint / double JSON number -> double
bool get_num(const dj::object& o, const char* key, double* out) {
    dj::element e;
    if (o[key].get(e) != simdjson::SUCCESS) return false;
    switch (e.type()) {
        case dj::element_type::INT64: { int64_t v = 0; if (e.get(v) != simdjson::SUCCESS) return false; *out = double(v); return true; }
        case dj::element_type::UINT64: { uint64_t v = 0; if (e.get(v) != simdjson::SUCCESS) return false; *out = double(v); return true; }
        case dj::element_type::DOUBLE: { double v = 0; if (e.get(v) != simdjson::SUCCESS) return false; *out = v; return true; }
        default: return false;
    }
}

// Looks up `key` in `primary`, then (if absent) in `fallback` (may be null).
bool get_num2(const dj::object& primary, const dj::object* fallback, const char* key, double* out) {
    return get_num(primary, key, out) || (fallback != nullptr && get_num(*fallback, key, out));
}

Status need_u32(const dj::object& a, const dj::object* b, const char* key, uint32_t* out) {
    double v = 0;
    if (!get_num2(a, b, key, &v) || v < 0 || v != std::floor(v) || v > 4294967295.0) {
        return fmt_err(std::string("missing / invalid integer `") + key + "` in drafter config");
    }
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

Status parse_config_object(const dj::object& cfg, Qwen4DFlashConfig* c) {
    dj::object dfc{};
    const bool have_dfc = (cfg["dflash_config"].get_object().get(dfc) == simdjson::SUCCESS);
    const dj::object* df = have_dfc ? &dfc : nullptr;

    Status st = Status::Ok();
    auto U = [&](const dj::object& a, const dj::object* b, const char* k, uint32_t* o) {
        if (st.ok()) st = need_u32(a, b, k, o);
    };
    U(cfg, nullptr, "hidden_size", &c->hidden_size);
    U(cfg, nullptr, "num_hidden_layers", &c->num_layers);
    U(cfg, nullptr, "num_attention_heads", &c->num_q_heads);
    U(cfg, nullptr, "num_key_value_heads", &c->num_kv_heads);
    U(cfg, nullptr, "head_dim", &c->head_dim);
    U(cfg, nullptr, "intermediate_size", &c->intermediate_size);
    U(cfg, nullptr, "vocab_size", &c->vocab_size);
    U(cfg, nullptr, "sliding_window", &c->sliding_window);
    U(cfg, df, "block_size", &c->block_size);
    U(cfg, df, "mask_token_id", &c->mask_token_id);
    U(cfg, df, "conv_kernel_size", &c->conv_kernel_size);
    U(cfg, df, "conv_group_size", &c->conv_group_size);
    U(cfg, df, "selector_rank", &c->selector_rank);
    U(cfg, df, "selector_top_k", &c->selector_top_k);
    if (!st.ok()) return st;

    double v = 0;
    if (get_num(cfg, "rms_norm_eps", &v)) c->rms_norm_eps = static_cast<float>(v);
    if (get_num(cfg, "rope_theta", &v)) c->rope_theta = static_cast<float>(v);
    if (get_num(cfg, "partial_rotary_factor", &v) && std::fabs(v - 1.0) > 1e-9) {
        return err(ErrorCode::Unsupported, "partial_rotary_factor != 1.0");
    }
    c->output_multiplier = get_num2(cfg, df, "output_multiplier", &v) ? static_cast<float>(v) : 1.0f;
    c->softcap = 0.0f;  // null / absent => none
    if (get_num2(cfg, df, "final_logit_softcapping", &v)) c->softcap = static_cast<float>(v);
    bool causal_flag = false;
    if (cfg["is_causal"].get_bool().get(causal_flag) == simdjson::SUCCESS ||
        (df != nullptr && (*df)["is_causal"].get_bool().get(causal_flag) == simdjson::SUCCESS)) {
        c->is_causal = causal_flag;
    }

    dj::array ids;
    bool have_ids = false;
    if (df != nullptr) have_ids = ((*df)["target_layer_ids"].get_array().get(ids) == simdjson::SUCCESS);
    if (!have_ids) have_ids = (cfg["target_layer_ids"].get_array().get(ids) == simdjson::SUCCESS);
    if (!have_ids) return fmt_err("missing dflash_config.target_layer_ids");
    uint32_t n = 0;
    for (dj::element e : ids) {
        int64_t li = 0;
        if (e.get(li) != simdjson::SUCCESS || li < 0) return fmt_err("invalid target_layer_ids entry");
        if (n >= kQ4DFlashMaxTaps) return fmt_err("too many target_layer_ids");
        c->target_layer_ids[n++] = static_cast<uint32_t>(li);
    }
    c->num_taps = n;

    // geometry the kernels support
    if (n == 0) return fmt_err("empty target_layer_ids");
    if (c->head_dim != 128u) return err(ErrorCode::Unsupported, "head_dim != 128");
    if (c->conv_group_size != 16u) return err(ErrorCode::Unsupported, "conv_group_size != 16");
    if (c->num_kv_heads == 0 || c->num_q_heads % c->num_kv_heads != 0) return fmt_err("q heads % kv heads != 0");
    if (c->hidden_size % c->conv_group_size != 0 || c->hidden_size % 32u != 0) return fmt_err("bad hidden_size");
    if (c->block_size < 2 || c->block_size > Qwen4DFlashDrafter::kMaxBlock) return fmt_err("block_size out of range");
    if (c->conv_kernel_size < 1u || c->conv_kernel_size > 2u) {
        return err(ErrorCode::Unsupported, "conv_kernel_size must be 1 or 2");
    }
    if (c->selector_rank == 0u || c->selector_rank > 256u || (c->selector_rank % 4u) != 0u) {
        return err(ErrorCode::Unsupported, "selector_rank must be a multiple of 4 in 1..256");
    }
    if (c->selector_top_k != kTopK) return err(ErrorCode::Unsupported, "selector_top_k != 16");
    if (c->sliding_window == 0u || c->sliding_window + 64u > Qwen4DFlashDrafter::kKvRingCap) {
        return err(ErrorCode::Unsupported, "sliding_window must be in 1..2048");
    }
    return Status::Ok();
}

} // namespace

// ============================================================================
// Static header parser
// ============================================================================

Status parse_fitq_dflash_config(const std::string& path, Qwen4DFlashConfig* out) {
    if (out == nullptr) return bad("null config out");
    const std::string fp = resolve_fitq_path(path);
    if (fp.empty()) return err(ErrorCode::IoError, "no unique .fitq file at: " + path);
    try {
        FitqOpenOptions fo{};
        fo.verify_payload_sha256 = false;
        fo.verify_source_files   = false;
        fo.allow_partial         = false;
        fo.enforce_engine_blocks = true;
        FitqFile ff = FitqFile::open(fp, fo);
        if (ff.header_bytes() == 0 || ff.header_bytes() > kMaxFitqHeader) return fmt_err("bad .fitq header size");

        FdGuard fd(::open(fp.c_str(), O_RDONLY | O_CLOEXEC));
        if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + fp);
        std::string hdr(static_cast<size_t>(ff.header_bytes()), '\0');
        if (!pread_exact(fd.fd, hdr.data(), ff.header_bytes(), 16ULL)) return err(ErrorCode::IoError, "short read of .fitq header");

        dj::parser parser;
        simdjson::padded_string padded(hdr.data(), hdr.size());
        dj::element root;
        if (parser.parse(padded).get(root) != simdjson::SUCCESS) return fmt_err("unparsable .fitq header JSON");

        std::string_view mt;
        if (root["meta"]["drafter"]["target"]["model_type"].get(mt) != simdjson::SUCCESS) {
            return fmt_err("missing meta.drafter.target.model_type (not a DFlash2 drafter .fitq?)");
        }
        if (mt != "qwen4_moe") return fmt_err("drafter target model_type is '" + std::string(mt) + "', expected 'qwen4_moe'");

        dj::object cfg_obj;
        if (root["meta"]["drafter"]["source"]["config"].get_object().get(cfg_obj) != simdjson::SUCCESS) {
            return fmt_err("missing meta.drafter.source.config");
        }
        Qwen4DFlashConfig c{};
        Status st = parse_config_object(cfg_obj, &c);
        if (!st.ok()) return st;
        *out = c;
        return Status::Ok();
    } catch (const std::exception& e) {
        return fmt_err(std::string("parse failed: ") + e.what());
    }
}

// ============================================================================
// create / destroy / weights / buffers
// ============================================================================

Qwen4DFlashDrafter::~Qwen4DFlashDrafter() = default;

Status Qwen4DFlashDrafter::create(Qwen4Graph& graph, const Qwen4DFlashOptions& opts,
                                  std::unique_ptr<Qwen4DFlashDrafter>* out) {
    if (out == nullptr) return bad("null out");
    const std::string fp = resolve_fitq_path(opts.fitq_path);
    if (fp.empty()) return err(ErrorCode::IoError, "no unique .fitq file at: " + opts.fitq_path);

    std::unique_ptr<Qwen4DFlashDrafter> d(new Qwen4DFlashDrafter(graph));
    d->opts_ = opts;
    Status st = parse_fitq_dflash_config(fp, &d->cfg_);
    if (!st.ok()) return st;
    if (const char* env_c = std::getenv("MAGNETO_Q4_DFLASH_CAUSAL"); env_c != nullptr && env_c[0] != '\0') {
        if (env_c[0] == '0' && env_c[1] == '\0') d->cfg_.is_causal = false;
        else if (env_c[0] == '1' && env_c[1] == '\0') d->cfg_.is_causal = true;
    }
    const Qwen4DFlashConfig& c = d->cfg_;

    const Qwen4Config& tc = graph.config();
    if (c.hidden_size != tc.hidden_size) return bad("drafter hidden_size != target hidden_size");
    if (c.vocab_size != tc.vocab_size) return bad("drafter vocab_size != target vocab_size");
    if (c.mask_token_id >= c.vocab_size) return bad("mask_token_id out of vocab");
    const Qwen4GraphOptions& go = graph.options();
    if (go.dflash_num_taps != c.num_taps) return bad("graph dflash_num_taps != drafter num_taps");
    for (uint32_t i = 0; i < c.num_taps; ++i) {
        if (go.dflash_tap_layers[i] != c.target_layer_ids[i]) return bad("graph dflash_tap_layers != drafter target_layer_ids");
    }
    if (!graph.dflash_taps_rank0().valid()) return bad("graph has no rank-0 DFlash tap buffer");
    if (c.num_q_heads / c.num_kv_heads > kBlockAttnMaxGqa) {
        return err(ErrorCode::Unsupported,
                   "block-attention kernels support gqa <= 8; drafter is gqa " +
                       std::to_string(c.num_q_heads / c.num_kv_heads));
    }
    if (graph.vocab_shard_size() == 0) return bad("graph vocab shard size is 0");

    d->tp_              = graph.tp();
    d->num_slots_       = std::max<uint32_t>(1u, std::min<uint32_t>(opts.num_slots, go.max_slots));
    d->max_k_           = std::max<uint32_t>(1u, std::min<uint32_t>({opts.max_k, c.block_size - 1u, kMaxDraftTokens}));
    d->ingest_rows_cap_ = std::max<uint32_t>(1u, std::min<uint32_t>(opts.ingest_chunk_rows, graph.max_tokens()));
    d->eos_token_       = tc.eos_token_ids.empty() ? k_dflash::kDFlashNoEosToken : tc.eos_token_ids.front();
    d->slots_.assign(d->num_slots_, SlotState{});
    d->use_block_graphs_ = go.use_hip_graphs;
    if (const char* env_g = std::getenv("MAGNETO_Q4_DFLASH_GRAPH"); env_g != nullptr && env_g[0] == '0' && env_g[1] == '\0') {
        d->use_block_graphs_ = false;
    }

    st = graph.device(0).set_current();
    if (!st.ok()) return st;
    st = d->load_weights(fp);
    if (!st.ok()) return st;
    st = d->alloc_buffers();
    if (!st.ok()) return st;
    *out = std::move(d);
    return Status::Ok();
}

Status Qwen4DFlashDrafter::load_weights(const std::string& fitq_path) {
    HipDevice& dev = g_.device(0);
    const uint32_t H = cfg_.hidden_size, I = cfg_.intermediate_size, hd = cfg_.head_dim;
    const uint32_t qd = cfg_.num_q_heads * hd, kvd = cfg_.num_kv_heads * hd;
    const uint32_t kp = 2u * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);
    try {
        FitqOpenOptions fo{};
        fo.verify_payload_sha256 = false;
        fo.verify_source_files   = false;
        fo.allow_partial         = false;
        fo.enforce_engine_blocks = true;
        FitqFile ff = FitqFile::open(fitq_path, fo);

        // `sign_in` record name -> first uploaded copy (identical bytes for every linear referencing that record).
        std::unordered_map<std::string, const void*> sign_alias;

        auto load_bf16 = [&](const std::string& name, uint64_t elems, DeviceBuffer* o) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            if (rec.kind != FitqStorageKind::Exact || rec.exact_dtype != FitqExactDType::BF16) {
                return fmt_err("expected exact BF16 tensor: " + name);
            }
            FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, name, dev, dev.pinned_pool());
            if (tv.data.size() != elems * 2u) return fmt_err("BF16 byte-size mismatch: " + name);
            weight_bytes_ += tv.vram_bytes();
            *o = std::move(tv.data);
            return Status::Ok();
        };
        auto load_lin = [&](const std::string& name, uint32_t rows, uint32_t cols, FLin* o) -> Status {
            const FitqTensorRecord& rec = ff.require_tensor(name, /*require_known=*/true);
            if (rec.kind != FitqStorageKind::Packed && rec.kind != FitqStorageKind::Plain8) {
                return fmt_err("expected packed / plain8 linear: " + name);
            }
            if (rec.shape.size() != 2u || rec.shape[0] != rows || rec.shape[1] != cols) {
                return fmt_err("shape mismatch for linear: " + name);
            }
            if (cols % 16u != 0 || (rec.kind == FitqStorageKind::Packed && rows % 16u != 0)) {
                return fmt_err("linear dims not multiples of 16: " + name);
            }
            FitqTensorVram tv = upload_fitq_tensor_to_vram(ff, name, dev, dev.pinned_pool());
            weight_bytes_ += tv.vram_bytes();
            o->payload   = std::move(tv.data);
            o->s_row     = std::move(tv.s_row);
            o->sign_in   = std::move(tv.sign_in);
            o->out_signs = std::move(tv.out_signs);
            o->sign_ptr  = o->sign_in.dev_ptr();
            if (rec.has_sign_in && !rec.sign_in.empty() && o->sign_ptr != nullptr) {
                const auto ins = sign_alias.emplace(rec.sign_in, o->sign_ptr);
                if (!ins.second) o->sign_ptr = ins.first->second;
            }
            o->rows = rows;
            o->cols = cols;
            o->rot_in = rec.rot_in;
            o->rot_out = rec.rot_out;
            o->unit = rec.unit;
            o->kind = rec.kind;
            o->code = rec.code;
            return Status::Ok();
        };

        Status st = load_lin("fc.weight", H, cfg_.num_taps * H, &fc_);
        if (!st.ok()) return st;
        if (!(st = load_bf16("hidden_norm.weight", H, &hidden_norm_)).ok()) return st;
        if (!(st = load_bf16("norm.weight", H, &final_norm_)).ok()) return st;
        if (!(st = load_lin("candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, &sel_proj_)).ok()) return st;
        const uint64_t cb = uint64_t(cfg_.vocab_size) * cfg_.selector_rank;
        if (!(st = load_bf16("candidate_selector.predecessor_codebook", cb, &pred_cb_)).ok()) return st;
        if (!(st = load_bf16("candidate_selector.successor_codebook", cb, &succ_cb_)).ok()) return st;

        layers_.resize(cfg_.num_layers);
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& L = layers_[l];
            if (!(st = load_bf16(p + "input_layernorm.weight", H, &L.ln1)).ok()) return st;
            if (!(st = load_bf16(p + "post_attention_layernorm.weight", H, &L.ln2)).ok()) return st;
            if (!(st = load_bf16(p + "self_attn.q_norm.weight", hd, &L.q_norm)).ok()) return st;
            if (!(st = load_bf16(p + "self_attn.k_norm.weight", hd, &L.k_norm)).ok()) return st;
            if (!(st = load_lin(p + "self_attn.q_proj.weight", qd, H, &L.q)).ok()) return st;
            if (!(st = load_lin(p + "self_attn.k_proj.weight", kvd, H, &L.k)).ok()) return st;
            if (!(st = load_lin(p + "self_attn.v_proj.weight", kvd, H, &L.v)).ok()) return st;
            if (!(st = load_lin(p + "self_attn.o_proj.weight", H, qd, &L.o)).ok()) return st;
            if (!(st = load_lin(p + "mlp.gate_proj.weight", I, H, &L.gate)).ok()) return st;
            if (!(st = load_lin(p + "mlp.up_proj.weight", I, H, &L.up)).ok()) return st;
            if (!(st = load_lin(p + "mlp.down_proj.weight", H, I, &L.down)).ok()) return st;
            if (!(st = load_lin(p + "attention_conv.kernel_projection.weight", kp, H, &L.a_kp)).ok()) return st;
            if (!(st = load_bf16(p + "attention_conv.base_kernel", uint64_t(2) * cfg_.conv_kernel_size * H, &L.a_base)).ok()) return st;
            if (!(st = load_lin(p + "mlp_conv.kernel_projection.weight", kp, H, &L.m_kp)).ok()) return st;
            if (!(st = load_bf16(p + "mlp_conv.base_kernel", uint64_t(2) * cfg_.conv_kernel_size * H, &L.m_base)).ok()) return st;
        }
        return dev.transfer_stream().synchronize();
    } catch (const std::exception& e) {
        return fmt_err(std::string("FITQ load failed: ") + e.what());
    }
}

Status Qwen4DFlashDrafter::alloc_buffers() {
    HipDevice& d0 = g_.device(0);
    const uint32_t H = cfg_.hidden_size, I = cfg_.intermediate_size, hd = cfg_.head_dim, B = cfg_.block_size;
    const uint32_t qd = cfg_.num_q_heads * hd, kvd = cfg_.num_kv_heads * hd;
    const uint32_t kp = 2u * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);
    const uint64_t ch = ingest_rows_cap_;

    auto A = [&](HipDevice& dev, uint64_t bytes, DeviceBuffer* o) -> Status {
        bytes = std::max<uint64_t>(bytes, 256u);
        Status s = dev.alloc_device(bytes, o);
        if (s.ok()) scratch_bytes_ += bytes;
        return s;
    };

    plane_bytes_ = uint64_t(kKvRingCap) * kvd * 2u;
    slot_bytes_  = uint64_t(cfg_.num_layers) * 2u * plane_bytes_;
    Status st = A(d0, slot_bytes_ * num_slots_, &kv_slab_);
    if (!st.ok()) return st;
    scratch_bytes_ -= std::min<uint64_t>(scratch_bytes_, slot_bytes_ * num_slots_);  // KV is reported separately

    const uint64_t a8 = std::max<uint64_t>(ch * cfg_.num_taps * H, uint64_t(B) * std::max({I, qd, H}));
    const uint64_t rows_max = std::max<uint64_t>(ch, B);
    struct Item { DeviceBuffer* b; uint64_t bytes; };
    const Item items[] = {
        {&a8_, a8},
        {&amax_, rows_max * 4u},
        {&suma_, rows_max * 4u},
        {&splitk_, kernels::kFitqDenseSplitkScratchBytes},
        {&h_ctx_, ch * H * 2u},
        {&kv_ingest_, ch * 2u * kvd * 2u},
        {&x_[0], uint64_t(B) * H * 2u},
        {&x_[1], uint64_t(B) * H * 2u},
        {&n_, uint64_t(B) * H * 2u},
        {&c_, uint64_t(B) * H * 2u},
        {&o_out_, uint64_t(B) * H * 2u},
        {&dyn_, uint64_t(B) * kp * 2u},
        {&qkv_, uint64_t(B) * (qd + 2u * kvd) * 2u},
        {&q_rot_, uint64_t(B) * qd * 2u},
        {&attn_ml_, uint64_t(kMaxAttnSplits) * cfg_.num_q_heads * kAttnRowTiles * 8u},
        {&attn_acc_, uint64_t(kMaxAttnSplits) * cfg_.num_q_heads * kAttnRowTiles * hd * 4u},
        {&attn_out_, uint64_t(B) * qd * 2u},
        {&mid_, uint64_t(B) * I * 2u},
        {&up_, uint64_t(B) * I * 2u},
        {&h_final_, uint64_t(B) * H * 2u},
        {&sel_proj_f32_, uint64_t(B) * cfg_.selector_rank * 4u},
        {&d_step_, kStepBytes},
        {&d_out_pack_, kOutPackBytes},
        {&cand_ids_dev_, uint64_t(B) * kTopK * 4u},
        {&cand_base_dev_, uint64_t(B) * kTopK * 4u},
    };
    for (const Item& it : items) {
        if (!(st = A(d0, it.bytes, it.b)).ok()) return st;
    }

    rs_.resize(tp_);
    for (uint32_t r = 0; r < tp_; ++r) {
        HipDevice& dev = g_.device(r);
        if (!(st = dev.set_current()).ok()) return st;
        RankScratch& s = rs_[r];
        if (!(st = A(dev, uint64_t(B) * kTop16Chunks * kTopK * 4u, &s.s1_ids)).ok()) return st;
        if (!(st = A(dev, uint64_t(B) * kTop16Chunks * kTopK * 4u, &s.s1_vals)).ok()) return st;
        if (!(st = A(dev, uint64_t(B) * kTopK * 4u, &s.cand_ids)).ok()) return st;
        if (!(st = A(dev, uint64_t(B) * kTopK * 4u, &s.cand_vals)).ok()) return st;
        h_ids_[r].assign(size_t(B) * kTopK, 0);
        h_vals_[r].assign(size_t(B) * kTopK, 0.0f);
    }
    if (!(st = d0.set_current()).ok()) return st;
    if (!(st = d0.alloc_pinned(kPinBytes, &pin_)).ok()) return st;
    std::memset(pin_.host_ptr(), 0, kPinBytes);

    m_ids_.assign(size_t(B) * kTopK, 0);
    m_vals_.assign(size_t(B) * kTopK, 0.0f);
    m_pairs_.reserve(size_t(tp_) * kTopK);
    return Status::Ok();
}

// ============================================================================
// FITQ linear on rank 0's compute stream
// ============================================================================

Status Qwen4DFlashDrafter::lin(const FLin& w, const void* x, void* out, uint32_t M, bool out_f32,
                               uint32_t out_stride, uint32_t col_off, const FLin* prev_same_x) {
    if (M == 0) return Status::Ok();
    if (uint64_t(M) * w.cols > a8_.size() || uint64_t(M) * 4u > amax_.size() || uint64_t(M) * 4u > suma_.size()) {
        return bad("lin: rows exceed FITQ activation scratch");
    }
    void* st = g_.stream(0).native_handle();
    const void* sgn = w.rot_in > 1u ? w.sign_ptr : nullptr;
    const bool  reuse_a8 = prev_same_x != nullptr && prev_same_x->cols == w.cols && prev_same_x->rot_in == w.rot_in &&
                           (prev_same_x->rot_in > 1u ? prev_same_x->sign_ptr : nullptr) == sgn;
    if (!reuse_a8) {
        kernels::launch_fitq_rotate_quant_a8(st, x, sgn, a8_.dev_ptr(), amax_.dev_ptr(), suma_.dev_ptr(), M, w.cols,
                                             w.rot_in);
    }
    kernels::FitqDenseParams dp{};
    dp.M          = M;
    dp.N          = w.rows;
    dp.K          = w.cols;
    dp.rot_in     = w.rot_in;
    dp.rot_out    = w.rot_out;
    dp.unit       = w.unit;
    dp.kind       = w.kind;
    dp.code       = w.code;
    dp.out_is_f32 = out_f32;
    dp.out_stride = out_stride;
    void* dst = static_cast<uint8_t*>(out) + uint64_t(col_off) * (out_f32 ? 4u : 2u);
    const void* osg = w.rot_out > 1u ? w.out_signs.dev_ptr() : nullptr;
    if (M < fitq_wmma_min_m() || (M <= 16u && !fitq_wmma_rows_exact_enabled())) {
        kernels::launch_fitq_dense_a8_simt(st, a8_.dev_ptr(), amax_.dev_ptr(), suma_.dev_ptr(), w.payload.dev_ptr(),
                                           w.s_row.dev_ptr(), osg, dst, dp, splitk_.dev_ptr());
    } else {
        kernels::launch_fitq_dense_a8_wmma(st, a8_.dev_ptr(), amax_.dev_ptr(), suma_.dev_ptr(), w.payload.dev_ptr(),
                                           w.s_row.dev_ptr(), osg, dst, dp, M <= 16u ? splitk_.dev_ptr() : nullptr);
    }
    return Status::Ok();
}

// ============================================================================
// ingest
// ============================================================================

Status Qwen4DFlashDrafter::ingest_rows(uint32_t slot, uint32_t pos0, uint32_t num_rows, uint32_t tap_row_offset) {
    if (slot >= num_slots_) return bad("ingest_rows: slot out of range");
    if (num_rows == 0) return Status::Ok();
    if (pos0 > slots_[slot].kv_len) return bad("ingest_rows: pos0 > kv_len (hole in the draft KV)");
    const DeviceView taps = g_.dflash_taps_rank0();
    if (!taps.valid()) return bad("ingest_rows: no tap buffer");
    const uint32_t H = cfg_.hidden_size, nt = cfg_.num_taps;
    const uint64_t row_bytes = uint64_t(nt) * H * 2u;
    if (uint64_t(tap_row_offset) + num_rows > g_.max_tokens() ||
        (uint64_t(tap_row_offset) + num_rows) * row_bytes > taps.size) {
        return bad("ingest_rows: tap rows out of range");
    }
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;

    void* hs = g_.stream(0).native_handle();
    const uint32_t kvd = cfg_.num_kv_heads * cfg_.head_dim;
    uint8_t* const slab = static_cast<uint8_t*>(kv_slab_.dev_ptr()) + uint64_t(slot) * slot_bytes_;

    for (uint32_t off = 0; off < num_rows; off += ingest_rows_cap_) {
        const uint32_t chunk = std::min<uint32_t>(ingest_rows_cap_, num_rows - off);
        const void* x = static_cast<const uint8_t*>(taps.dev_ptr) + uint64_t(tap_row_offset + off) * row_bytes;
        if (!(st = lin(fc_, x, h_ctx_.dev_ptr(), chunk, false, H, 0)).ok()) return st;
        k_dflash::hip_launch_dflash_rmsnorm(hs, h_ctx_.dev_ptr(), hidden_norm_.dev_ptr(), h_ctx_.dev_ptr(), chunk, H,
                                            0u, 0u, 0u, cfg_.rms_norm_eps);
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            const Layer& L = layers_[l];
            // h_ctx_ is read-only from here on (only kv_ingest_ / the ring are written), so the previous layer's v_proj
            // quantization of the same rows is still in the a8 scratch: reuse it when the input rotation matches.
            const FLin* prev_k = (l == 0u) ? nullptr : &layers_[l - 1u].v;
            if (!(st = lin(L.k, h_ctx_.dev_ptr(), kv_ingest_.dev_ptr(), chunk, false, 2u * kvd, 0, prev_k)).ok()) return st;
            if (!(st = lin(L.v, h_ctx_.dev_ptr(), kv_ingest_.dev_ptr(), chunk, false, 2u * kvd, kvd, &L.k)).ok()) return st;
            uint8_t* kring = slab + uint64_t(l) * 2u * plane_bytes_;
            k_dflash::hip_launch_dflash_qk_rope_write_ring(
                hs, kv_ingest_.dev_ptr(), L.q_norm.dev_ptr(), L.k_norm.dev_ptr(), nullptr, kring, kring + plane_bytes_,
                chunk, pos0 + off, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, kKvRingCap,
                /*has_q=*/false, cfg_.rms_norm_eps, cfg_.rope_theta, nullptr);
        }
    }
    slots_[slot].kv_len = pos0 + num_rows;
    ++stats_.ingests;
    stats_.ingested_rows += num_rows;
    return Status::Ok();
}

Status Qwen4DFlashDrafter::ingest(HipStream& /*stream*/, const DrafterIngest& in) {
    if (!in.slot.valid()) return bad("ingest: invalid slot");
    if (in.taps.valid() && in.taps.dev_ptr != g_.dflash_taps_rank0().dev_ptr) {
        return err(ErrorCode::Unsupported, "ingest: taps must be Qwen4Graph::dflash_taps_rank0()");
    }
    return ingest_rows(in.slot.slot_index, in.pos0, in.num_commit, in.tap_row_offset);
}

// ============================================================================
// propose
// ============================================================================

Status Qwen4DFlashDrafter::run_block(uint32_t slot, int32_t anchor, uint32_t anchor_pos, bool full, bool ignore_eos,
                                     uint32_t cut_q) {
    const uint32_t B = cfg_.block_size;
    HipStream& s0 = g_.stream(0);

    // ONE async H2D of the fixed-address step block: DFlashStepParamsDev (anchor_pos, valid_pos_lo = 0) followed by
    // the block ids [anchor, mask x (B - 1)]. Rotating pinned slot so a host write never races a pending copy.
    const uint64_t pin_off = kPinStep + uint64_t(step_ring_++ % kPinStepSlots) * kStepBytes;
    uint8_t* const pin_blk = static_cast<uint8_t*>(pin_.host_ptr()) + pin_off;
    std::memset(pin_blk, 0, kStepBytes);
    k_dflash::DFlashStepParamsDev sp{};
    sp.anchor_pos   = anchor_pos;
    sp.valid_pos_lo = 0u;
    sp.anchor_tok   = anchor;
    std::memcpy(pin_blk, &sp, sizeof(sp));
    int32_t ids[kMaxBlock]{};
    ids[0] = anchor;
    for (uint32_t i = 1; i < B; ++i) ids[i] = static_cast<int32_t>(cfg_.mask_token_id);
    std::memcpy(pin_blk + kStepIdsOff, ids, uint64_t(B) * 4u);
    Status st = s0.upload_async(pin_.view(pin_off, kStepBytes), d_step_.view(0, kStepBytes), kStepBytes);
    if (!st.ok()) return st;

    // Same bucketed selector as the eager kernel-side choice (valid_pos_lo = 0 => ctx_lo = win_lo); with device step
    // params the attention launcher takes `splits` verbatim, so it is part of the graph key.
    const uint32_t win_lo = anchor_pos > (cfg_.sliding_window - 1u) ? anchor_pos - (cfg_.sliding_window - 1u) : 0u;
    const uint32_t tot_k = (anchor_pos + B) - win_lo;
    const uint32_t splits = k_dflash::dflash_choose_attn_splits(
        tot_k, B, cfg_.num_kv_heads * ((cfg_.num_q_heads / cfg_.num_kv_heads + 3u) >> 2u));

    // `full`: the whole greedy proposal (TP == 1); otherwise only the 5 drafter layers.
    auto body = [&]() -> Status {
        return full ? proposal_body(slot, anchor_pos, splits, ignore_eos, cut_q) : block_body(slot, anchor_pos, splits);
    };
    auto eager = [&]() -> Status {
        Status es = body();
        if (es.ok()) ++stats_.block_eager_runs;
        return es;
    };
    if (!use_block_graphs_ || s0.is_capturing()) return eager();

    // Single-device graph on rank 0 (run_block never touches rank 1). Key: everything the body bakes in by value that
    // can change between proposals — slot (KV ring addresses), attention splits (grid), pack_k (final-norm rows /
    // selector depth) and, for the full proposal, the selector's ignore_eos flag and quantized confidence cut.
    const BlockGraphKey key{slot, splits, pack_k_, full && ignore_eos ? 1u : 0u, full ? cut_q : 0u, full ? 1u : 0u};
    BlockGraphEntry* ent = nullptr;
    for (BlockGraphEntry& e : block_graphs_) {
        if (e.key == key) { ent = &e; break; }
    }
    if (ent != nullptr && ent->exec && ent->exec->valid()) {
        if (!(st = s0.launch_graph(*ent->exec)).ok()) return st;
        ++stats_.block_graph_launches;
        return Status::Ok();
    }
    if (ent == nullptr) {
        if (block_graphs_.size() >= kMaxBlockGraphs) block_graphs_.erase(block_graphs_.begin());  // oldest key out
        block_graphs_.push_back(BlockGraphEntry{});
        ent = &block_graphs_.back();
        ent->key = key;
    }
    // Warm the shape eagerly first (same protocol as Qwen4Graph: graph_warmup_steps eager runs, then capture).
    const uint32_t warm = std::max<uint32_t>(1u, g_.options().graph_warmup_steps);
    if (ent->disabled) return eager();
    if (ent->seen < warm) {
        ++ent->seen;
        return eager();
    }

    std::unique_ptr<HipGraphExec> exec;
    Status cs = s0.begin_capture();
    if (cs.ok()) {
        const Status bs = body();
        const Status es = s0.end_capture(&exec);  // always end a begun capture, even if the body failed
        cs = !bs.ok() ? bs : es;
        if (cs.ok() && (!exec || !exec->valid())) cs = Status::Err(ErrorCode::HipError, "invalid graph exec");
    }
    if (!cs.ok()) {
        // Nothing executed during capture: discard and run this proposal (and every later one of this key) eagerly.
        ++stats_.block_graph_capture_failures;
        ent->disabled = true;
        ent->exec.reset();
        return eager();
    }
    ++stats_.block_graph_captures;
    ent->exec = std::move(exec);
    if (!(st = s0.launch_graph(*ent->exec)).ok()) return st;
    ++stats_.block_graph_launches;
    return Status::Ok();
}

Status Qwen4DFlashDrafter::block_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits) {
    const uint32_t H = cfg_.hidden_size, I = cfg_.intermediate_size, hd = cfg_.head_dim, B = cfg_.block_size;
    const uint32_t G = H / cfg_.conv_group_size;
    const uint32_t qd = cfg_.num_q_heads * hd, kvd = cfg_.num_kv_heads * hd, qkv_n = qd + 2u * kvd;
    void* hs = g_.stream(0).native_handle();
    // Fixed-address device step params: the RoPE ring write and the block attention read anchor_pos / valid_pos_lo
    // from here (the `anchor_pos` / `valid_pos_lo` scalars below are ignored by the kernels), so a captured graph
    // replays correctly for every anchor_pos of its key.
    const void* dsp = d_step_.dev_ptr();
    const uint32_t valid_pos_lo = 0u;

    Status st = g_.embed_tokens_rank0(d_step_.view(kStepIdsOff, uint64_t(B) * 4u), x_[0].view(0, uint64_t(B) * H * 2u), B);
    if (!st.ok()) return st;
    k_dflash::hip_launch_dflash_rmsnorm(hs, x_[0].dev_ptr(), layers_[0].ln1.dev_ptr(), n_.dev_ptr(), B, H, 0u, 0u, 0u,
                                        cfg_.rms_norm_eps);

    uint8_t* const slab = static_cast<uint8_t*>(kv_slab_.dev_ptr()) + uint64_t(slot) * slot_bytes_;

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const Layer& L = layers_[l];
        const bool last = (l + 1u == cfg_.num_layers);
        const uint32_t Kc = cfg_.conv_kernel_size;
        uint8_t* kring = slab + uint64_t(l) * 2u * plane_bytes_;
        uint8_t* vring = kring + plane_bytes_;
        const uint32_t kp = 2u * Kc * G;

        // attention conv (branch 0) on the normed input
        if (!(st = lin(L.a_kp, n_.dev_ptr(), dyn_.dev_ptr(), B, false, kp, 0)).ok()) return st;
        k_dflash::hip_launch_dflash_dyn_conv(hs, n_.dev_ptr(), dyn_.dev_ptr(), L.a_base.dev_ptr(), c_.dev_ptr(), B, H, G, Kc,
                                             0u, B);
        // q / k / v -> stacked [B, qd | kvd | kvd]
        // (q, k, v all read c_: one rotate_quant_a8 when their input rotations match)
        if (!(st = lin(L.q, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, 0)).ok()) return st;
        if (!(st = lin(L.k, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, qd, &L.q)).ok()) return st;
        if (!(st = lin(L.v, c_.dev_ptr(), qkv_.dev_ptr(), B, false, qkv_n, qd + kvd, &L.k)).ok()) return st;
        k_dflash::hip_launch_dflash_qk_rope_write_ring(
            hs, qkv_.dev_ptr(), L.q_norm.dev_ptr(), L.k_norm.dev_ptr(), q_rot_.dev_ptr(), kring, vring, B, anchor_pos,
            cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap, /*has_q=*/true, cfg_.rms_norm_eps, cfg_.rope_theta,
            dsp);
        // SWA block attention over [window | block] (`cfg_.is_causal` == true for Qwen4 DFlash2)
        k_dflash::hip_launch_dflash_block_attn(hs, q_rot_.dev_ptr(), kring, vring, attn_ml_.dev_ptr(), attn_acc_.dev_ptr(),
                                               attn_out_.dev_ptr(), B, anchor_pos, valid_pos_lo, cfg_.num_q_heads,
                                               cfg_.num_kv_heads, hd, kKvRingCap, cfg_.sliding_window, splits, dsp,
                                               cfg_.is_causal);
        // o_proj + attention conv branch 1 + residual + post_attention_layernorm
        if (!(st = lin(L.o, attn_out_.dev_ptr(), o_out_.dev_ptr(), B, false, H, 0)).ok()) return st;
        k_dflash::hip_launch_dflash_dyn_conv_res_norm(hs, o_out_.dev_ptr(), dyn_.dev_ptr(), L.a_base.dev_ptr(),
                                                      x_[0].dev_ptr(), L.ln2.dev_ptr(), x_[1].dev_ptr(), n_.dev_ptr(), B, H,
                                                      G, Kc, 1u, B, 0u, cfg_.rms_norm_eps);
        // MLP conv (branch 0) + SwiGLU MLP
        if (!(st = lin(L.m_kp, n_.dev_ptr(), dyn_.dev_ptr(), B, false, kp, 0)).ok()) return st;
        k_dflash::hip_launch_dflash_dyn_conv(hs, n_.dev_ptr(), dyn_.dev_ptr(), L.m_base.dev_ptr(), c_.dev_ptr(), B, H, G, Kc,
                                             0u, B);
        if (!(st = lin(L.gate, c_.dev_ptr(), mid_.dev_ptr(), B, false, I, 0)).ok()) return st;
        if (!(st = lin(L.up, c_.dev_ptr(), up_.dev_ptr(), B, false, I, 0, &L.gate)).ok()) return st;
        kernels::launch_fitq_swiglu_bf16_inplace(hs, mid_.dev_ptr(), up_.dev_ptr(), uint64_t(B) * I);
        if (!(st = lin(L.down, mid_.dev_ptr(), o_out_.dev_ptr(), B, false, H, 0)).ok()) return st;
        // MLP conv branch 1 + residual + next ln1 / final norm (last layer packs rows 1..k -> h_final_[0..k))
        const void* nw = last ? final_norm_.dev_ptr() : layers_[l + 1u].ln1.dev_ptr();
        void* no = last ? h_final_.dev_ptr() : n_.dev_ptr();
        k_dflash::hip_launch_dflash_dyn_conv_res_norm(hs, o_out_.dev_ptr(), dyn_.dev_ptr(), L.m_base.dev_ptr(),
                                                      x_[1].dev_ptr(), nw, x_[0].dev_ptr(), no, B, H, G, Kc, 1u, B,
                                                      last ? pack_k_ : 0u, cfg_.rms_norm_eps);
    }
    return Status::Ok();
}

// Greedy full proposal on rank 0 (TP == 1, output_multiplier == 1): zero host syncs, launches only (graph-capturable).
// The selector reads anchor_pos / rng key only when sampling, so with T == 0 every baked argument is a function of the
// graph key (pack_k_, ignore_eos, cut_q) and the replay is exact for any anchor_pos.
Status Qwen4DFlashDrafter::proposal_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, bool ignore_eos,
                                         uint32_t cut_q) {
    const uint32_t k = pack_k_;
    Status st = block_body(slot, anchor_pos, splits);
    if (!st.ok()) return st;
    if (!(st = lin(sel_proj_, h_final_.dev_ptr(), sel_proj_f32_.dev_ptr(), k, true, cfg_.selector_rank, 0)).ok()) return st;
    if (!(st = head_and_top16(k)).ok()) return st;
    launch_select(k, anchor_pos, 0.0f, 0u, static_cast<float>(cut_q) * kCutStep, ignore_eos);
    return Status::Ok();
}

void Qwen4DFlashDrafter::launch_select(uint32_t k, uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut,
                                       bool ignore_eos) {
    uint8_t* const out = static_cast<uint8_t*>(d_out_pack_.dev_ptr());
    k_dflash::DFlashSelectorLaunchArgs sa{};
    sa.cand_ids        = cand_ids_dev_.dev_ptr();
    sa.cand_base       = cand_base_dev_.dev_ptr();
    sa.hidden_proj     = sel_proj_f32_.dev_ptr();
    sa.pred_cb         = pred_cb_.dev_ptr();
    sa.succ_cb         = succ_cb_.dev_ptr();
    sa.anchor_ids      = static_cast<const uint8_t*>(d_step_.dev_ptr()) + kStepIdsOff;  // block id 0 == anchor
    sa.out_ids         = out + kOutIdsOff;
    sa.out_probs       = out + kOutProbsOff;
    sa.out_k           = out;
    sa.out_cand_probs  = nullptr;
    sa.K_draft         = k;
    sa.top_k           = cfg_.selector_top_k;
    sa.rank            = cfg_.selector_rank;
    sa.batch_count     = 1u;
    sa.out_stride      = k;
    sa.eos_token_id    = eos_token_;
    sa.ignore_eos_mask = ignore_eos ? 1u : 0u;
    sa.min_draft_k     = 1u;
    sa.vocab_cb        = cfg_.vocab_size;
    sa.softcap         = cfg_.softcap > 0.0f ? cfg_.softcap : 0.0f;
    sa.step_tau        = opts_.step_tau;
    sa.cum_cut         = cum_cut;
    sa.anchor_pos[0]   = anchor_pos;
    sa.stream_temp[0]  = temperature;
    sa.seed_lo[0]      = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    sa.seed_hi[0]      = static_cast<uint32_t>(seed >> 32);
    sa.d_step_params   = nullptr;
    k_dflash::hip_launch_dflash_cand_select(g_.stream(0).native_handle(), sa);
}

// Target lm_head on every rank -> per-rank top-16 -> (host merge when tp > 1 / output_multiplier != 1) ->
// `cand_ids_dev_` / `cand_base_dev_` [k, 16] on rank 0 (global ids, raw pre-softcap logits).
Status Qwen4DFlashDrafter::head_and_top16(uint32_t k) {
    const uint32_t H = cfg_.hidden_size;
    if (k > g_.logits_rows_capacity()) return bad("k exceeds the graph logits rows");
    const bool direct = (tp_ == 1u && cfg_.output_multiplier == 1.0f);

    static const bool kDflashHs = []() {
        const char* v = std::getenv("MAGNETO_Q4_DFLASH_HS");
        return v != nullptr && v[0] == '1';
    }();
    std::array<DeviceView, kQ4MaxTpRanks> out_ids{};
    std::array<DeviceView, kQ4MaxTpRanks> out_vals{};
    for (uint32_t r = 0; r < tp_; ++r) {
        out_ids[r]  = direct ? cand_ids_dev_.view(0, uint64_t(k) * kTopK * 4u)
                             : rs_[r].cand_ids.view(0, uint64_t(k) * kTopK * 4u);
        out_vals[r] = direct ? cand_base_dev_.view(0, uint64_t(k) * kTopK * 4u)
                             : rs_[r].cand_vals.view(0, uint64_t(k) * kTopK * 4u);
    }

    if (kDflashHs && g_.fitq_head_screen_top16_ready() && kernels::fitq_plain8_hs_top16_supported(k, g_.vocab_shard_size(), H)) {
        Status st = g_.project_lm_head_top16_fitq(h_final_.view(0, uint64_t(k) * H * 2u), k, out_ids, out_vals);
        if (!st.ok()) return st;
        if (direct) return g_.device(0).set_current();
    } else {
        std::array<DeviceView, kQ4MaxTpRanks> shards{};
        Status st = g_.project_lm_head_f32(h_final_.view(0, uint64_t(k) * H * 2u), k, &shards, /*exact=*/false);
        if (!st.ok()) return st;

        const uint32_t vloc = g_.vocab_shard_size();
        for (uint32_t r = 0; r < tp_; ++r) {
            if (!(st = g_.device(r).set_current()).ok()) return st;
            RankScratch& s = rs_[r];
            k_dflash::hip_launch_dflash_top16(g_.stream(r).native_handle(), shards[r].dev_ptr, nullptr, s.s1_ids.dev_ptr(),
                                              s.s1_vals.dev_ptr(), out_ids[r].dev_ptr, out_vals[r].dev_ptr, k, vloc,
                                              kTop16Chunks, 0u);
        }
        if (direct) return g_.device(0).set_current();
    }

    Status st = Status::Ok();
    for (uint32_t r = 0; r < tp_; ++r) {
        if (!(st = g_.device(r).set_current()).ok()) return st;
        const uint64_t nb = uint64_t(k) * kTopK * 4u;
        if (!(st = g_.stream(r).download_sync(rs_[r].cand_ids.view(0, nb), h_ids_[r].data(), nb)).ok()) return st;
        if (!(st = g_.stream(r).download_sync(rs_[r].cand_vals.view(0, nb), h_vals_[r].data(), nb)).ok()) return st;
    }
    for (uint32_t i = 0; i < k; ++i) {
        m_pairs_.clear();
        for (uint32_t r = 0; r < tp_; ++r) {
            for (uint32_t j = 0; j < kTopK; ++j) {
                const size_t o = size_t(i) * kTopK + j;
                float v = h_vals_[r][o] * cfg_.output_multiplier;
                if (!std::isfinite(v)) v = -3.0e38f;
                m_pairs_.emplace_back(v, h_ids_[r][o] + static_cast<int32_t>(g_.vocab_shard_begin(r)));
            }
        }
        std::sort(m_pairs_.begin(), m_pairs_.end(), [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;  // desc by logit, ties -> low id
        });
        for (uint32_t j = 0; j < kTopK; ++j) {
            m_ids_[size_t(i) * kTopK + j]  = m_pairs_[j].second;
            m_vals_[size_t(i) * kTopK + j] = m_pairs_[j].first;
        }
    }
    if (!(st = g_.device(0).set_current()).ok()) return st;
    const uint64_t nb = uint64_t(k) * kTopK * 4u;
    std::memcpy(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandI, m_ids_.data(), nb);
    std::memcpy(static_cast<uint8_t*>(pin_.host_ptr()) + kPinCandV, m_vals_.data(), nb);
    if (!(st = g_.stream(0).upload_async(pin_.view(kPinCandI, nb), cand_ids_dev_.view(0, nb), nb)).ok()) return st;
    return g_.stream(0).upload_async(pin_.view(kPinCandV, nb), cand_base_dev_.view(0, nb), nb);
}

Status Qwen4DFlashDrafter::propose_tokens(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                          float temperature, uint64_t* rng_state, float confidence_cut,
                                          Qwen4DFlashDraft* out, bool ignore_eos) {
    if (out == nullptr) return bad("propose: null out");
    *out = Qwen4DFlashDraft{};
    if (slot >= num_slots_) return bad("propose: slot out of range");
    if (k == 0) return Status::Ok();
    k = std::min<uint32_t>(k, max_k_);
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= cfg_.vocab_size) return bad("propose: anchor token out of vocab");
    if (slots_[slot].kv_len < anchor_pos) return bad("propose: draft KV does not cover [0, anchor_pos) (missing ingest)");

    if (k > g_.logits_rows_capacity()) return bad("k exceeds the graph logits rows");

    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    pack_k_ = k;

    const bool     sampled = temperature > 0.0f;
    const float    cut_pos = confidence_cut > 0.0f ? confidence_cut : 0.0f;
    // TP == 1, no output multiplier, greedy: the whole proposal (block .. selector) is ONE rank-0 launch chain / graph.
    const bool     full    = (tp_ == 1u && cfg_.output_multiplier == 1.0f && !sampled);
    // Quantized cut (0.05 steps) keeps the graph keys bounded and makes eager == graph bit for bit on this path.
    const uint32_t cut_q   = full ? static_cast<uint32_t>(std::lround(std::clamp(cut_pos, 0.0f, 1.0f) * kCutQuantsPerUnit)) : 0u;
    if (!(st = run_block(slot, anchor, anchor_pos, full, ignore_eos, cut_q)).ok()) return st;

    if (!full) {
        // selector hidden projection of the packed final-normed rows (F32 [k, rank]), TP merge, selector
        if (!(st = lin(sel_proj_, h_final_.dev_ptr(), sel_proj_f32_.dev_ptr(), k, true, cfg_.selector_rank, 0)).ok()) return st;
        if (!(st = head_and_top16(k)).ok()) return st;
        if (!(st = g_.device(0).set_current()).ok()) return st;
        uint64_t seed = 0;
        if (sampled && rng_state != nullptr) seed = splitmix64(rng_state);
        launch_select(k, anchor_pos, temperature, seed, cut_pos, ignore_eos);
    }

    // ONE download of the packed `[nk | ids | probs]` block: greedy skips probs (q == 1), sampled spans ids + probs[0..k).
    alignas(4) uint8_t raw[kOutPackBytes]{};
    const uint64_t dl_bytes = sampled ? kOutProbsOff + uint64_t(k) * 4u : kOutIdsOff + uint64_t(k) * 4u;
    HipStream& s0 = g_.stream(0);
    if (!(st = s0.download_sync(d_out_pack_.view(0, dl_bytes), raw, dl_bytes)).ok()) return st;
    uint32_t nk = 0;
    std::memcpy(&nk, raw, sizeof(nk));
    nk = std::min<uint32_t>(nk, k);
    out->num_draft = nk;
    for (uint32_t i = 0; i < nk; ++i) {
        std::memcpy(&out->ids[i], raw + kOutIdsOff + uint64_t(i) * 4u, sizeof(int32_t));
        if (sampled) std::memcpy(&out->probs[i], raw + kOutProbsOff + uint64_t(i) * 4u, sizeof(float));
        else out->probs[i] = 1.0f;
    }
    // The block's speculative KV sits at >= anchor_pos; those entries are rewritten by the next ingest.
    slots_[slot].kv_len = std::min<uint32_t>(slots_[slot].kv_len, anchor_pos);
    ++stats_.proposals;
    stats_.drafted_tokens += nk;
    return Status::Ok();
}

Status Qwen4DFlashDrafter::propose(HipStream& /*stream*/, const DraftRequest& req, DraftProposal* out) {
    if (out == nullptr) return bad("propose: null out");
    *out = DraftProposal{};
    if (!req.slot.valid()) return bad("propose: invalid slot");
    uint64_t rng = req.rng_seed;
    Qwen4DFlashDraft d{};
    const uint32_t k = std::min<uint32_t>(req.max_k == 0 ? max_k_ : req.max_k, max_k_);
    Status st = propose_tokens(req.slot.slot_index, req.anchor_token, req.anchor_pos, k, req.temperature, &rng,
                               req.confidence_cut, &d);
    if (!st.ok()) return st;
    out->num_draft = d.num_draft;
    out->draft_ids = d.ids;
    out->draft_probs = d.probs;
    out->on_device = false;
    return Status::Ok();
}

void Qwen4DFlashDrafter::on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) {
    note_verify(slot.slot_index, proposed, accepted);
}

void Qwen4DFlashDrafter::note_verify(uint32_t /*slot*/, uint32_t /*proposed*/, uint32_t accepted) noexcept {
    stats_.accepted_tokens += accepted;
}

void Qwen4DFlashDrafter::rollback_slot(uint32_t slot, uint32_t committed_len) noexcept {
    if (slot >= slots_.size()) return;
    slots_[slot].kv_len = std::min<uint32_t>(slots_[slot].kv_len, committed_len);
}

Status Qwen4DFlashDrafter::export_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                                          std::vector<uint8_t>* out) const {
    if (out == nullptr) return bad("export_slot_kv: null out");
    if (slot >= slots_.size()) return bad("export_slot_kv: slot out of range");
    if (token_count == 0u || token_count > slots_[slot].kv_len) return bad("export_slot_kv: token_count exceeds kv_len");
    const uint32_t rows = std::min<uint32_t>(token_count, kKvRingCap);
    const uint64_t row_bytes = uint64_t(cfg_.num_kv_heads) * cfg_.head_dim * 2u;
    const uint64_t span_bytes = uint64_t(rows) * row_bytes;
    const uint64_t expect = prefix_kv_bytes(token_count);
    if (!stage.valid()) return bad("export_slot_kv: invalid pinned stage");

    out->clear();
    out->reserve(expect);
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    HipStream& s0 = g_.stream(0);
    const uint64_t base = uint64_t(slot) * slot_bytes_;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        for (uint32_t kv_i = 0; kv_i < 2u; ++kv_i) {
            const uint64_t plane_off = base + (uint64_t(l) * 2u + kv_i) * plane_bytes_;
            uint64_t off = 0;
            while (off < span_bytes) {
                const uint64_t n = std::min<uint64_t>(stage.size(), span_bytes - off);
                if (!(st = s0.download_async(kv_slab_.view(plane_off + off, n), stage.view(0, n), n)).ok()) return st;
                if (!(st = s0.synchronize()).ok()) return st;
                const auto* p = static_cast<const uint8_t*>(stage.host_ptr());
                out->insert(out->end(), p, p + n);
                off += n;
            }
        }
    }
    if (out->size() != expect) return bad("export_slot_kv: internal byte count mismatch");
    return Status::Ok();
}

Status Qwen4DFlashDrafter::import_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                                          std::span<const uint8_t> bytes) {
    if (slot >= slots_.size()) return bad("import_slot_kv: slot out of range");
    if (token_count == 0u) {
        slots_[slot].kv_len = 0u;
        return Status::Ok();
    }
    const uint64_t expect = prefix_kv_bytes(token_count);
    if (bytes.size() != expect) return bad("import_slot_kv: payload size mismatch");
    if (!stage.valid()) return bad("import_slot_kv: invalid pinned stage");

    const uint32_t rows = std::min<uint32_t>(token_count, kKvRingCap);
    const uint64_t row_bytes = uint64_t(cfg_.num_kv_heads) * cfg_.head_dim * 2u;
    const uint64_t span_bytes = uint64_t(rows) * row_bytes;
    Status st = g_.device(0).set_current();
    if (!st.ok()) return st;
    HipStream& s0 = g_.stream(0);
    const uint64_t base = uint64_t(slot) * slot_bytes_;
    uint64_t src_off = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        for (uint32_t kv_i = 0; kv_i < 2u; ++kv_i) {
            const uint64_t plane_off = base + (uint64_t(l) * 2u + kv_i) * plane_bytes_;
            uint64_t off = 0;
            while (off < span_bytes) {
                const uint64_t n = std::min<uint64_t>(stage.size(), span_bytes - off);
                std::memcpy(stage.host_ptr(), bytes.data() + src_off, n);
                if (!(st = s0.upload_async(stage.view(0, n), kv_slab_.view(plane_off + off, n), n)).ok()) return st;
                if (!(st = s0.synchronize()).ok()) return st;
                off += n;
                src_off += n;
            }
        }
    }
    if (src_off != bytes.size()) return bad("import_slot_kv: internal byte count mismatch");
    slots_[slot].kv_len = token_count;
    return Status::Ok();
}

} // namespace magneto::qwen4
