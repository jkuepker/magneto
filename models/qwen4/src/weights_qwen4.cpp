#include "qwen4/weights_qwen4.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_set>

namespace magneto::qwen4 {

namespace {
constexpr std::string_view kVisualPrefix = "model.visual.";
const std::string          kLm = "model.language_model.";

uint64_t prod_tail(const std::vector<uint64_t>& s) {
    uint64_t n = 1;
    for (size_t i = 1; i < s.size(); ++i) n *= s[i];
    return n;
}
bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
uint64_t cdiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
} // namespace

uint64_t Qwen4PlanEntry::row_bytes() const noexcept { return prod_tail(shape) * safetensors_dtype_size(dtype); }

std::vector<uint64_t> Qwen4PlanEntry::local_shape(uint32_t tp) const {
    std::vector<uint64_t> s = shape;
    switch (mode) {
        case Qwen4Shard::Replicate: break;
        case Qwen4Shard::RowSplit:
            if (!s.empty()) s[0] /= tp;
            break;
        case Qwen4Shard::ColSplit:
            if (s.size() >= 2) s[1] /= tp;
            break;
        case Qwen4Shard::QkvPack: {
            uint64_t rows = 0;
            for (const auto& g : segments) rows += g.second / tp;
            if (!s.empty()) s[0] = rows;
            break;
        }
    }
    return s;
}

uint64_t Qwen4PlanEntry::local_bytes(uint32_t tp) const {
    uint64_t n = 1;
    for (uint64_t d : local_shape(tp)) n *= d;
    return n * safetensors_dtype_size(dtype);
}

// ---------------------------------------------------------------------------------------------------------
namespace {

struct Builder {
    const Qwen4Config&      cfg;
    const SafetensorsIndex& idx;
    uint32_t                tp;
    Qwen4LoadPlan&          plan;
    std::unordered_set<std::string> claimed;
    std::vector<std::string>        missing;
    std::vector<std::string>        bad;
    uint64_t                        host_count = 0;

    using Shape = std::vector<uint64_t>;
    using Segs  = std::vector<std::pair<uint64_t, uint64_t>>;

    // Explicit tensor: dtype Unknown = any; empty `shape` = unchecked.
    void want(const std::string& name, Qwen4Shard mode, SafetensorsDType dt, const Shape& shape, Segs segs = {},
              const std::string& dest = {}, uint32_t dest_index = 0, uint32_t dest_count = 1) {
        const SafetensorsTensorInfo* t = idx.find(name);
        if (t == nullptr) { missing.push_back(name); return; }
        if (!claimed.insert(name).second) { bad.push_back("claimed twice: " + name); return; }
        if (dt != SafetensorsDType::Unknown && t->dtype != dt)
            bad.push_back(name + ": dtype " + std::string(safetensors_dtype_name(t->dtype)) + ", expected " + std::string(safetensors_dtype_name(dt)));
        if (!shape.empty() && t->shape != shape) {
            std::string g = "[", w = "[";
            for (uint64_t d : t->shape) g += std::to_string(d) + ",";
            for (uint64_t d : shape) w += std::to_string(d) + ",";
            bad.push_back(name + ": shape " + g + "] expected " + w + "]");
        }
        // Divisibility of the sharded dimension.
        auto div_ok = [&](uint64_t d) { return d % tp == 0; };
        if (mode == Qwen4Shard::RowSplit && (t->shape.empty() || !div_ok(t->shape[0]))) bad.push_back(name + ": dim0 not divisible by tp");
        if (mode == Qwen4Shard::ColSplit && (t->shape.size() != 2 || !div_ok(t->shape[1]))) bad.push_back(name + ": dim1 not divisible by tp (or not 2D)");
        if (mode == Qwen4Shard::QkvPack) {
            uint64_t rows = 0;
            for (const auto& g : segs) { rows += g.second; if (!div_ok(g.second)) bad.push_back(name + ": qkv segment not divisible by tp"); }
            if (t->shape.empty() || t->shape[0] != rows) bad.push_back(name + ": qkv segments do not cover dim0");
        }
        Qwen4PlanEntry e;
        e.name = name;
        e.dest = dest.empty() ? name : dest;
        e.dest_index = dest_index;
        e.dest_count = dest_count;
        e.mode = mode;
        e.dtype = t->dtype;
        e.shape = t->shape;
        e.segments = std::move(segs);
        plan.entries.push_back(std::move(e));
    }

    // Replicated family: claims every not-yet-claimed tensor under `prefix` (exact suffixes are not pinned by
    // the spec; shapes are taken from the checkpoint). Must match at least one tensor.
    void want_prefix(const std::string& prefix) {
        bool any = false;
        for (const auto& t : idx.tensors()) {
            if (!starts_with(t.name, prefix) || claimed.count(t.name)) continue;
            any = true;
            claimed.insert(t.name);
            Qwen4PlanEntry e;
            e.name = e.dest = t.name;
            e.mode = Qwen4Shard::Replicate;
            e.dtype = t.dtype;
            e.shape = t.shape;
            plan.entries.push_back(std::move(e));
        }
        if (!any) missing.push_back(prefix + "*");
    }

    void host_prefix(const std::string& prefix) {
        bool any = false;
        for (const auto& t : idx.tensors()) {
            if (!starts_with(t.name, prefix) || claimed.count(t.name)) continue;
            any = true;
            claimed.insert(t.name);
            plan.host_ple_tensors.push_back(t.name);
            ++host_count;
        }
        if (!any) missing.push_back(prefix + "*");
    }

    // Hyper-connection family (all BF16, replicated): hc_norm [hc*H], input_mix_weight_down [lowrank, hc*H],
    // input_mix_weight_up [hc*H, lowrank]; per-layer ones also carry block_inject_weight [hc, hc*H].
    void hyper(const std::string& p, bool inject) {
        const uint64_t C = uint64_t(cfg.hc_count) * cfg.hidden_size, R = cfg.hc_lowrank;
        const auto BF = SafetensorsDType::BF16;
        want(p + "hc_norm.weight", Qwen4Shard::Replicate, BF, {C});
        want(p + "input_mix_weight_down.weight", Qwen4Shard::Replicate, BF, {R, C});
        want(p + "input_mix_weight_up.weight", Qwen4Shard::Replicate, BF, {C, R});
        if (inject) want(p + "block_inject_weight.weight", Qwen4Shard::Replicate, BF, {cfg.hc_count, C});
    }

    void layer(const std::string& base, bool full, int ple_layer) {
        const uint64_t H = cfg.hidden_size;
        const auto BF = SafetensorsDType::BF16;
        const auto F8 = SafetensorsDType::F8_E4M3;
        const auto F32 = SafetensorsDType::F32;
        hyper(base + "attn_hyper_connection.", /*inject=*/true);
        hyper(base + "mlp_hyper_connection.", /*inject=*/true);
        if (ple_layer >= 0) {
            const uint64_t C = uint64_t(cfg.hc_count) * H;
            host_prefix(base + "ple.ple_embedding."); // layer_multipliers, ngram_heads_*, ngram_embedding.*
            want(base + "ple.key_proj.weight", Qwen4Shard::Replicate, BF, {C, H});
            want(base + "ple.value_proj.weight", Qwen4Shard::Replicate, BF, {H, H});
            want(base + "ple.conv1d.weight", Qwen4Shard::Replicate, BF, {C, 1, cfg.ple_conv_kernel_size});
            // ALL THREE PLE norms are [hc*H] (norm_conv included), not [H].
            want(base + "ple.norm_key.weight", Qwen4Shard::Replicate, BF, {C});
            want(base + "ple.norm_query.weight", Qwen4Shard::Replicate, BF, {C});
            want(base + "ple.norm_conv.weight", Qwen4Shard::Replicate, BF, {C});
        }
        if (!full) {
            const uint64_t kd = cfg.linear_key_dim(), vd = cfg.linear_value_dim(), nv = cfg.linear_num_value_heads;
            const Segs qkv = {{0, kd}, {kd, kd}, {2 * kd, vd}};
            want(base + "linear_attn.in_proj_qkv.weight", Qwen4Shard::QkvPack, BF, {2 * kd + vd, H}, qkv);
            want(base + "linear_attn.conv1d.weight", Qwen4Shard::QkvPack, SafetensorsDType::Unknown,
                 {2 * kd + vd, 1, cfg.linear_conv_kernel_dim}, qkv);
            want(base + "linear_attn.in_proj_z.weight", Qwen4Shard::RowSplit, BF, {vd, H});
            want(base + "linear_attn.in_proj_a.weight", Qwen4Shard::RowSplit, BF, {nv, H});
            want(base + "linear_attn.in_proj_b.weight", Qwen4Shard::RowSplit, BF, {nv, H});
            want(base + "linear_attn.A_log", Qwen4Shard::RowSplit, SafetensorsDType::Unknown, {nv});
            want(base + "linear_attn.dt_bias", Qwen4Shard::RowSplit, SafetensorsDType::Unknown, {nv});
            want(base + "linear_attn.norm.weight", Qwen4Shard::Replicate, SafetensorsDType::Unknown, {cfg.linear_value_head_dim});
            want(base + "linear_attn.out_proj.weight", Qwen4Shard::ColSplit, BF, {H, vd});
        } else {
            const uint64_t qd = uint64_t(cfg.num_attention_heads) * cfg.head_dim, kvd = uint64_t(cfg.num_key_value_heads) * cfg.head_dim;
            want(base + "self_attn.q_proj.weight", Qwen4Shard::RowSplit, BF, {2 * qd, H}); // per-head [q|gate]
            want(base + "self_attn.k_proj.weight", Qwen4Shard::RowSplit, BF, {kvd, H});
            want(base + "self_attn.v_proj.weight", Qwen4Shard::RowSplit, BF, {kvd, H});
            want(base + "self_attn.o_proj.weight", Qwen4Shard::ColSplit, BF, {H, qd});
            want(base + "self_attn.q_norm.weight", Qwen4Shard::Replicate, SafetensorsDType::Unknown, {cfg.head_dim});
            want(base + "self_attn.k_norm.weight", Qwen4Shard::Replicate, SafetensorsDType::Unknown, {cfg.head_dim});
            if (cfg.indexer_n_heads > 0) {
                const uint64_t ihd = cfg.indexer_head_dim;
                want(base + "self_attn.indexer.index_qk_proj.weight", Qwen4Shard::Replicate, BF,
                     {(uint64_t(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * ihd, H});
                want(base + "self_attn.indexer.q_layernorm.weight", Qwen4Shard::Replicate, BF, {ihd});
                want(base + "self_attn.indexer.k_layernorm.weight", Qwen4Shard::Replicate, BF, {ihd});
            }
        }
        // MoE
        const uint64_t E = cfg.num_experts, I = cfg.moe_intermediate_size, Is = cfg.shared_expert_intermediate_size;
        want(base + "mlp.gate.weight", Qwen4Shard::Replicate, BF, {E, H});
        want(base + "mlp.shared_expert_gate.weight", Qwen4Shard::Replicate, BF, {1, H});
        want(base + "mlp.shared_expert.gate_proj.weight", Qwen4Shard::RowSplit, BF, {Is, H});
        want(base + "mlp.shared_expert.up_proj.weight", Qwen4Shard::RowSplit, BF, {Is, H});
        want(base + "mlp.shared_expert.down_proj.weight", Qwen4Shard::ColSplit, BF, {H, Is});
        const uint64_t blk = cfg.fp8_block;
        const auto     wdt = blk ? F8 : BF;
        for (uint32_t e = 0; e < cfg.num_experts; ++e) {
            const std::string en = base + "mlp.experts." + std::to_string(e) + ".";
            const std::string dn = base + "mlp.experts.";
            auto one = [&](const char* proj, Qwen4Shard mode, const Shape& wshape, const Shape& sshape) {
                want(en + proj + ".weight", mode, wdt, wshape, {}, dn + proj + ".weight", e, cfg.num_experts);
                if (blk) want(en + proj + ".weight_scale_inv", mode, F32, sshape, {}, dn + proj + ".weight_scale_inv", e, cfg.num_experts);
            };
            one("gate_proj", Qwen4Shard::RowSplit, {I, H}, {cdiv(I, blk ? blk : 1), cdiv(H, blk ? blk : 1)});
            one("up_proj", Qwen4Shard::RowSplit, {I, H}, {cdiv(I, blk ? blk : 1), cdiv(H, blk ? blk : 1)});
            one("down_proj", Qwen4Shard::ColSplit, {H, I}, {cdiv(H, blk ? blk : 1), cdiv(I, blk ? blk : 1)});
        }
    }
};

std::string join_some(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 8; ++i) s += (i ? ", " : "") + v[i];
    if (v.size() > 8) s += ", ... (" + std::to_string(v.size()) + " total)";
    return s;
}

} // namespace

Status build_qwen4_load_plan(const Qwen4Config& cfg, const SafetensorsIndex& index, uint32_t tp, Qwen4LoadPlan* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 loader: null plan");
    if (auto s = cfg.validate_tp(tp); !s.ok()) return s;
    if (cfg.layer_types.size() != cfg.num_hidden_layers) return Status::Err(ErrorCode::InvalidArgument, "qwen4 loader: layer_types/num_hidden_layers mismatch");

    Qwen4LoadPlan plan;
    plan.tp = tp;
    plan.checkpoint_tensors = index.size();
    Builder b{cfg, index, tp, plan, {}, {}, {}, 0};

    const uint64_t H = cfg.hidden_size, V = cfg.vocab_size;
    b.want(kLm + "embed_tokens.weight", Qwen4Shard::Replicate, SafetensorsDType::BF16, {V, H});
    b.want("lm_head.weight", Qwen4Shard::RowSplit, SafetensorsDType::BF16, {V, H}); // vocab-parallel
    b.hyper(kLm + "hyper_connection_mixer.", /*inject=*/false);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l)
        b.layer(kLm + "layers." + std::to_string(l) + ".", cfg.layer_types[l] == Qwen4LayerType::FullAttention,
                cfg.is_ple_layer(l) ? int(l) : -1);
    if (cfg.mtp_num_hidden_layers > 0) {
        const auto BF = SafetensorsDType::BF16;
        const uint64_t C = uint64_t(cfg.hc_count) * H;
        b.want("mtp.pre_fc_norm_embedding.weight", Qwen4Shard::Replicate, BF, {H});
        b.want("mtp.fc_embedding.weight", Qwen4Shard::Replicate, BF, {H, H});
        b.want("mtp.pre_fc_norm_hidden.weight", Qwen4Shard::Replicate, BF, {C});
        b.want("mtp.fc_hidden.weight", Qwen4Shard::Replicate, BF, {H, H});
        b.hyper("mtp.hyper_connection_mixer.", /*inject=*/false);
        for (uint32_t j = 0; j < cfg.mtp_num_hidden_layers; ++j)
            b.layer("mtp.layers." + std::to_string(j) + ".", /*full=*/true, -1); // QSA/GQA + MoE like a full layer
    }

    // Everything not claimed must be vision (counted, skipped); anything else is an error (exact coverage).
    std::vector<std::string> unclaimed;
    for (const auto& t : index.tensors()) {
        if (b.claimed.count(t.name)) continue;
        if (starts_with(t.name, std::string(kVisualPrefix))) ++plan.visual_skipped;
        else unclaimed.push_back(t.name);
    }
    if (!b.missing.empty() || !b.bad.empty() || !unclaimed.empty()) {
        std::string m = "qwen4 loader: checkpoint does not match config";
        if (!b.missing.empty()) m += "; missing [" + join_some(b.missing) + "]";
        if (!b.bad.empty()) m += "; mismatched [" + join_some(b.bad) + "]";
        if (!unclaimed.empty()) m += "; unexpected [" + join_some(unclaimed) + "]";
        return Status::Err(ErrorCode::FormatError, m);
    }
    *out = std::move(plan);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
namespace {

Status load_rank(const Qwen4LoadPlan& plan, const SafetensorsIndex& index, uint32_t rank, const Qwen4RankTarget& tgt,
                 Qwen4DeviceWeights* out, uint64_t* n_loaded, uint64_t* vram_bytes) {
    if (auto s = tgt.device->set_current(); !s.ok()) return s;
    const uint32_t tp = plan.tp;
    out->rank = rank;
    out->tp   = tp;
    for (const Qwen4PlanEntry& e : plan.entries) {
        const SafetensorsTensorInfo* info = index.find(e.name);
        if (info == nullptr) return Status::Err(ErrorCode::FormatError, "qwen4 loader: tensor vanished: " + e.name);
        const uint64_t lb = e.local_bytes(tp);

        Qwen4Tensor& t = out->tensors[e.dest];
        if (!t.buf.valid()) {
            const uint64_t total = lb * e.dest_count;
            if (auto s = tgt.device->alloc_device(total, &t.buf); !s.ok()) return s;
            *vram_bytes += total;
            t.dtype = e.dtype;
            t.shape = e.local_shape(tp);
            if (e.dest_count > 1) t.shape.insert(t.shape.begin(), e.dest_count);
        }
        const DeviceView dst = t.buf.view(uint64_t(e.dest_index) * lb, lb);
        const uint64_t   rb  = e.row_bytes();
        Status           s;
        switch (e.mode) {
            case Qwen4Shard::Replicate:
                s = index.stream_tensor_to_device(*info, *tgt.stream, tgt.staging, dst);
                break;
            case Qwen4Shard::RowSplit: {
                const uint64_t rows = e.shape[0] / tp;
                s = index.stream_tensor_to_device(*info, *tgt.stream, tgt.staging, dst, uint64_t(rank) * rows * rb, rows * rb);
                break;
            }
            case Qwen4Shard::ColSplit: {
                const uint64_t cols = e.shape[1] / tp;
                s = index.stream_tensor_2d_cols_to_device(*info, *tgt.stream, tgt.staging, dst, 0, e.shape[0],
                                                          uint64_t(rank) * cols, cols, safetensors_dtype_size(e.dtype));
                break;
            }
            case Qwen4Shard::QkvPack: {
                uint64_t dst_off = 0;
                for (const auto& g : e.segments) {
                    const uint64_t rows = g.second / tp;
                    s = index.stream_tensor_to_device(*info, *tgt.stream, tgt.staging, dst.slice(dst_off, rows * rb),
                                                      (g.first + uint64_t(rank) * rows) * rb, rows * rb);
                    if (!s.ok()) break;
                    dst_off += rows * rb;
                }
                break;
            }
        }
        if (!s.ok()) return s;
        ++*n_loaded;
    }
    return Status::Ok();
}

} // namespace

Status load_qwen4_weights(const Qwen4Config& cfg, const SafetensorsIndex& index, const Qwen4LoadPlan& plan,
                          std::span<Qwen4RankTarget> ranks, std::vector<Qwen4DeviceWeights>* out, Qwen4LoadStats* stats) {
    (void)cfg;
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 loader: null out");
    if (ranks.size() != plan.tp) return Status::Err(ErrorCode::InvalidArgument, "qwen4 loader: ranks.size() != plan.tp");
    uint64_t staging_total = 0;
    for (const auto& r : ranks) {
        if (r.device == nullptr || r.stream == nullptr || !r.staging.valid())
            return Status::Err(ErrorCode::InvalidArgument, "qwen4 loader: rank target needs device, stream and staging");
        staging_total += r.staging.size;
    }
    if (staging_total > kDefaultPinnedCapBytes)
        return Status::Err(ErrorCode::OutOfMemory, "qwen4 loader: total pinned staging exceeds the 512 MiB PinnedPool cap");

    out->clear();
    out->resize(plan.tp);
    std::vector<Status>   results(plan.tp);
    std::vector<uint64_t> loaded(plan.tp, 0), vram(plan.tp, 0);
    std::vector<std::thread> threads;
    for (uint32_t r = 0; r < plan.tp; ++r) {
        threads.emplace_back([&, r] {
            results[r] = load_rank(plan, index, r, ranks[r], &(*out)[r], &loaded[r], &vram[r]);
        });
    }
    for (auto& t : threads) t.join();
    if (stats != nullptr) {
        stats->checkpoint_tensors = plan.checkpoint_tensors;
        stats->visual_skipped     = plan.visual_skipped;
        stats->host_ple_tensors   = plan.host_ple_tensors.size();
        stats->rank_tensors_loaded = loaded;
        stats->rank_vram_bytes     = vram;
    }
    for (uint32_t r = 0; r < plan.tp; ++r) {
        if (!results[r].ok()) {
            out->clear();
            return Status::Err(results[r].code, "rank " + std::to_string(r) + ": " + results[r].message);
        }
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
