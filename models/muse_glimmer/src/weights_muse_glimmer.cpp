// models/muse_glimmer/src/weights_muse_glimmer.cpp — schema-driven load plan (see weights_muse_glimmer.hpp).

#include "muse_glimmer/weights_muse_glimmer.hpp"

#include "muse_glimmer/nvfp4.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>
#include <set>
#include <string_view>
#include <utility>

static_assert(std::endian::native == std::endian::little, "safetensors scalars are read as little-endian F32");

namespace magneto::muse_glimmer {

namespace {

using Slot  = MuseGlimmerSlot;
using Shard = MuseGlimmerShard;

std::string shape_str(const std::vector<uint64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

void append_issues(std::string* msg, const char* label, const std::vector<std::string>& v) {
    constexpr size_t kMaxListed = 8;
    if (v.empty()) return;
    *msg += std::string(msg->empty() ? "" : "; ") + label + " (" + std::to_string(v.size()) + "): ";
    for (size_t i = 0; i < std::min(v.size(), kMaxListed); ++i) *msg += (i ? ", " : "") + v[i];
    if (v.size() > kMaxListed) *msg += ", ...";
}

struct Builder {
    const SafetensorsIndex&  index;
    MuseGlimmerLoadPlan&     plan;
    std::set<std::string>    claimed;
    std::vector<std::string> missing, invalid;
    Status                   io; // first read failure

    Builder(const SafetensorsIndex& i, MuseGlimmerLoadPlan& p) : index(i), plan(p) {}

    const SafetensorsTensorInfo* claim(const std::string& name, bool required) {
        const SafetensorsTensorInfo* t = index.find(name);
        if (t != nullptr) {
            claimed.insert(name);
        } else if (required) {
            missing.push_back(name);
        }
        return t;
    }

    bool reject(const SafetensorsTensorInfo& t, const std::string& expected) {
        invalid.push_back(t.name + " is " + std::string(safetensors_dtype_name(t.dtype)) + " " + shape_str(t.shape) +
                          ", expected " + expected);
        return false;
    }

    bool check(const SafetensorsTensorInfo& t, SafetensorsDType dtype, const std::vector<uint64_t>& shape) {
        if (t.dtype == dtype && t.shape == shape) return true;
        return reject(t, std::string(safetensors_dtype_name(dtype)) + " " + shape_str(shape));
    }

    bool scalar(const SafetensorsTensorInfo& t, float* out) {
        const bool scalar_shape = t.shape.empty() || (t.shape.size() == 1 && t.shape[0] == 1);
        if (t.dtype != SafetensorsDType::F32 || !scalar_shape) return reject(t, "F32 [] or [1]");
        if (Status s = index.pread_tensor(t, out, sizeof(float)); !s.ok()) {
            if (io.ok()) io = std::move(s);
            return false;
        }
        if (!std::isfinite(*out) || !(*out > 0.0f)) {
            invalid.push_back(t.name + " must be finite and > 0");
            return false;
        }
        return true;
    }

    void norm(std::string name, Slot slot, int32_t layer, uint64_t dim) {
        const SafetensorsTensorInfo* w = claim(name + ".weight", true);
        if (w == nullptr || !check(*w, SafetensorsDType::BF16, {dim})) return;
        MuseGlimmerPlanEntry e;
        e.name   = std::move(name);
        e.slot   = slot;
        e.layer  = layer;
        e.rows   = 1;
        e.cols   = dim;
        e.weight = *w;
        plan.text_bytes += w->nbytes();
        plan.entries.push_back(std::move(e));
    }

    void linear(std::string name, Slot slot, int32_t layer, Shard shard, uint64_t rows, uint64_t cols,
                bool allow_input_scale = false) {
        const SafetensorsTensorInfo* w  = claim(name + ".weight", true);
        const SafetensorsTensorInfo* s  = claim(name + ".weight_scale", true);
        const SafetensorsTensorInfo* s2 = claim(name + ".weight_scale_2", true);
        const SafetensorsTensorInfo* in = allow_input_scale ? claim(name + ".input_scale", false) : nullptr;

        // Run every check so that one pass reports all problems.
        MuseGlimmerPlanEntry e;
        bool                 ok = w != nullptr && s != nullptr && s2 != nullptr;
        if (w != nullptr && !check(*w, SafetensorsDType::U8, {rows, nvfp4_weight_cols(cols)})) ok = false;
        if (s != nullptr && !check(*s, SafetensorsDType::F8_E4M3, {rows, nvfp4_scale_cols(cols)})) ok = false;
        if (s2 != nullptr && !scalar(*s2, &e.tensor_scale)) ok = false;
        if (in != nullptr) {
            float v = 0.0f;
            if (!scalar(*in, &v)) ok = false;
            e.input_scale = v;
        }
        if (!ok) return;
        e.name        = std::move(name);
        e.slot        = slot;
        e.layer       = layer;
        e.shard       = shard;
        e.nvfp4       = true;
        e.rows        = rows;
        e.cols        = cols;
        e.weight      = *w;
        e.block_scale = *s;
        plan.text_bytes += w->nbytes() + s->nbytes();
        plan.entries.push_back(std::move(e));
    }
};

} // namespace

const MuseGlimmerPlanEntry* MuseGlimmerLoadPlan::find(MuseGlimmerSlot slot, int32_t layer) const noexcept {
    for (const auto& e : entries) {
        if (e.slot == slot && e.layer == layer) return &e;
    }
    return nullptr;
}

MuseGlimmerWindow shard_window(const MuseGlimmerPlanEntry& e, uint32_t tp, uint32_t rank) noexcept {
    if (tp == 0 || rank >= tp) return {};
    MuseGlimmerWindow w{0, e.rows, 0, e.cols};
    if (e.shard == Shard::RowSplit) {
        w.row_count = e.rows / tp;
        w.row_begin = rank * w.row_count;
    } else if (e.shard == Shard::ColSplit) {
        w.col_count = e.cols / tp;
        w.col_begin = rank * w.col_count;
    }
    return w;
}

Status build_muse_glimmer_load_plan(const MuseGlimmerConfig& cfg, const SafetensorsIndex& index, uint32_t tp,
                                    MuseGlimmerLoadPlan* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer load plan: null out");
    if (Status s = cfg.validate(); !s.ok()) return s;
    if (Status s = cfg.validate_tp(tp); !s.ok()) return s;

    MuseGlimmerLoadPlan plan;
    plan.tp = tp;
    Builder           b(index, plan);
    const uint64_t    H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
    const uint64_t    Q = cfg.q_dim(), KV = cfg.kv_dim();
    const std::string lm(kLanguagePrefix);

    b.linear(lm + "embed_tokens", Slot::EmbedTokens, -1, Shard::RowSplit, V, H);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = lm + "layers." + std::to_string(l) + ".";
        const int32_t     i = int32_t(l);
        b.norm(p + "input_layernorm", Slot::InputNorm, i, H);
        b.norm(p + "post_attention_layernorm", Slot::PostAttentionNorm, i, H);
        b.norm(p + "pre_feedforward_layernorm", Slot::PreFeedforwardNorm, i, H);
        b.norm(p + "post_feedforward_layernorm", Slot::PostFeedforwardNorm, i, H);
        b.linear(p + "self_attn.q_proj", Slot::AttnQ, i, Shard::RowSplit, Q, H);
        b.linear(p + "self_attn.gate_proj", Slot::AttnGate, i, Shard::RowSplit, Q, H);
        b.linear(p + "self_attn.k_proj", Slot::AttnK, i, Shard::RowSplit, KV, H);
        b.linear(p + "self_attn.v_proj", Slot::AttnV, i, Shard::RowSplit, KV, H);
        b.linear(p + "self_attn.o_proj", Slot::AttnO, i, Shard::ColSplit, H, Q);
        b.linear(p + "mlp.gate_proj", Slot::MlpGate, i, Shard::RowSplit, I, H, /*allow_input_scale=*/true);
        b.linear(p + "mlp.up_proj", Slot::MlpUp, i, Shard::RowSplit, I, H, /*allow_input_scale=*/true);
        b.linear(p + "mlp.down_proj", Slot::MlpDown, i, Shard::ColSplit, H, I, /*allow_input_scale=*/true);
    }
    b.norm(lm + "norm", Slot::FinalNorm, -1, H);
    b.linear("lm_head", Slot::LmHead, -1, Shard::RowSplit, V, H);
    if (!b.io.ok()) return b.io;

    std::vector<std::string> unexpected;
    for (const auto& t : index.tensors()) {
        if (b.claimed.contains(t.name)) continue;
        const bool vision = std::any_of(std::begin(kVisionPrefixes), std::end(kVisionPrefixes),
                                        [&](std::string_view p) { return t.name.starts_with(p); });
        if (vision) {
            ++plan.vision_skipped;
        } else {
            unexpected.push_back(t.name);
        }
    }

    std::string msg;
    append_issues(&msg, "missing", b.missing);
    append_issues(&msg, "invalid", b.invalid);
    append_issues(&msg, "unexpected", unexpected);
    if (!msg.empty()) return Status::Err(ErrorCode::FormatError, "muse_glimmer checkpoint: " + msg);
    *out = std::move(plan);
    return Status::Ok();
}

Status sample_nvfp4_stats(const SafetensorsIndex& index, const MuseGlimmerPlanEntry& e, uint32_t max_rows,
                          Nvfp4Stats* out) {
    if (out == nullptr || !e.nvfp4 || max_rows == 0 || e.rows == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "sample_nvfp4_stats: needs an NVFP4 entry, max_rows > 0 and out");
    }
    const uint64_t       n = std::min<uint64_t>(max_rows, e.rows);
    std::vector<uint8_t> w(nvfp4_weight_cols(e.cols)), s(nvfp4_scale_cols(e.cols));
    std::vector<float>   row(e.cols);
    double               sum = 0.0, sum_sq = 0.0;
    Nvfp4Stats           st;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t r = i * e.rows / n;
        if (Status x = index.pread_tensor(e.weight, w.data(), w.size(), r * w.size()); !x.ok()) return x;
        if (Status x = index.pread_tensor(e.block_scale, s.data(), s.size(), r * s.size()); !x.ok()) return x;
        if (Status x = decode_nvfp4(w, s, e.tensor_scale, 1, e.cols, row); !x.ok()) {
            return Status::Err(x.code, e.name + " (tensor row " + std::to_string(r) + "): " + x.message);
        }
        for (const float v : row) {
            sum += v;
            sum_sq += double(v) * v;
            st.abs_max = std::max(st.abs_max, std::fabs(v));
        }
    }
    st.count  = n * e.cols;
    st.mean   = sum / double(st.count);
    st.stddev = std::sqrt(std::max(0.0, sum_sq / double(st.count) - st.mean * st.mean));
    *out      = st;
    return Status::Ok();
}

Status verify_nvfp4_dequant(const SafetensorsIndex& index, const MuseGlimmerLoadPlan& plan, uint32_t max_rows) {
    for (const auto& e : plan.entries) {
        if (!e.nvfp4) continue;
        Nvfp4Stats st;
        if (Status s = sample_nvfp4_stats(index, e, max_rows, &st); !s.ok()) return s;
        if (!(st.stddev >= kMinDecodedStddev && st.stddev <= kMaxDecodedStddev)) {
            return Status::Err(ErrorCode::FormatError, e.name + ": decoded NVFP4 stddev " + std::to_string(st.stddev) +
                                                           " is implausible (wrong scale convention?)");
        }
    }
    return Status::Ok();
}

Status open_muse_glimmer_checkpoint(const std::string& dir, const MuseGlimmerOpenOptions& opts,
                                    MuseGlimmerCheckpoint* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "open_muse_glimmer_checkpoint: null out");
    MuseGlimmerCheckpoint c;
    if (Status s = MuseGlimmerConfig::load_file(dir, &c.config); !s.ok()) return s;
    if (opts.require_contract) {
        if (Status s = c.config.validate_contract(); !s.ok()) return s;
    }
    if (Status s = SafetensorsIndex::load_directory_index(dir, &c.index); !s.ok()) return s;
    if (Status s = build_muse_glimmer_load_plan(c.config, c.index, opts.tp, &c.plan); !s.ok()) return s;
    *out = std::move(c);
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
