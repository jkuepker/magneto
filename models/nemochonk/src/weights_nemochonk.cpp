// models/nemochonk/src/weights_nemochonk.cpp — NemoChonk load plan (pure CPU classifier) + TP=1/2 pread-streaming
// loader. See weights_nemochonk.hpp for the name table and sharding rules.

#include "nemochonk/weights_nemochonk.hpp"

#include "nemochonk/constants.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <memory>
#include <set>
#include <thread>
#include <utility>

namespace magneto::nemochonk {

namespace {

using SV = std::string_view;

bool starts_with(SV s, SV p) noexcept { return s.size() >= p.size() && s.substr(0, p.size()) == p; }
bool ends_with(SV s, SV p) noexcept { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }
bool contains(SV s, SV p) noexcept { return s.find(p) != SV::npos; }

uint64_t numel(const std::vector<uint64_t>& s) {
    uint64_t n = 1;
    for (uint64_t d : s) n *= d;
    return n;
}
uint64_t prod_tail(const std::vector<uint64_t>& s) {
    uint64_t n = 1;
    for (size_t i = 1; i < s.size(); ++i) n *= s[i];
    return n;
}
std::string shape_str(const std::vector<uint64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}
template <size_t N>
bool shape_is(const std::vector<uint64_t>& s, const std::array<uint64_t, N>& w) {
    return s.size() == N && std::equal(s.begin(), s.end(), w.begin());
}

// Last dotted component starts with "qscale" (`*.qscale_weight`, `*.qscale_act`): MXFP8 scales, unused in Phase 1.
bool is_qscale(SV name) {
    const size_t dot = name.rfind('.');
    return starts_with(dot == SV::npos ? name : name.substr(dot + 1), "qscale");
}

constexpr SV kMtpLayerPrefix = "mtp_layers.0.";
constexpr SV kVisionPrefixes[] = {"vision_encoder.", "patch_merger.", "pre_mm_projector_norm.",
                                  "vision_language_adapter.", "mm_embeddings."};

std::string join_some(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 8; ++i) s += (i ? ", " : "") + v[i];
    if (v.size() > 8) s += ", ... (" + std::to_string(v.size()) + " total)";
    return s;
}

enum class ConnKind : uint8_t { None, Read, Write, Retention };

// Wide-residual connection logits: name contains "logit" and one of retention / write / read.
ConnKind conn_kind(SV key) {
    if (!contains(key, "logit")) return ConnKind::None;
    if (contains(key, "retention")) return ConnKind::Retention;
    if (contains(key, "write")) return ConnKind::Write;
    if (contains(key, "read")) return ConnKind::Read;
    return ConnKind::None;
}

struct Builder {
    const NemoChonkConfig&          cfg;
    const std::vector<NemoChonkBlockSpec>& blocks;
    const std::vector<uint32_t>&    s2b;
    const SafetensorsIndex&         idx;
    const NemoChonkLoadOptions&     opts;
    NemoChonkLoadPlan&              plan;
    NcExpertGeometry                eg;     // rank-0 geometry (source shapes are rank independent)
    std::set<std::string>           seen;   // destination keys (duplicate detection)
    std::vector<std::string>        missing, bad, unclaimed;

    void mismatch(const SafetensorsTensorInfo& t, const std::string& why) {
        bad.push_back(t.name + " " + shape_str(t.shape) + " " + std::string(safetensors_dtype_name(t.dtype)) + ": " + why);
    }

    // Registers an entry; validates divisibility / cast dtype. Returns false (and records why) on error.
    bool add(const SafetensorsTensorInfo& t, NemoChonkSlot slot, int32_t block, NemoChonkShard mode,
             NemoChonkCast cast = NemoChonkCast::None, uint32_t segments = 1, std::string extra_key = {},
             uint32_t dest_index = 0, uint32_t dest_count = 1) {
        const uint32_t tp = opts.tp;
        std::string key = std::to_string(block) + "/" + std::string(nemochonk_slot_name(slot)) + "/" + extra_key + "/" +
                          std::to_string(dest_index);
        if (!seen.insert(key).second) { mismatch(t, "second tensor for the same destination " + key); return false; }
        if (t.shape.empty()) { mismatch(t, "scalar tensors are not expected"); return false; }
        switch (mode) {
            case NemoChonkShard::Replicate: break;
            case NemoChonkShard::RowSplit:
                if (t.shape[0] % tp != 0) { mismatch(t, "dim0 not divisible by tp"); return false; }
                break;
            case NemoChonkShard::SegRowSplit:
                if (segments == 0 || t.shape[0] % (uint64_t(segments) * tp) != 0) {
                    mismatch(t, "dim0 not divisible into segments x tp");
                    return false;
                }
                break;
            case NemoChonkShard::ColSplit:
                if (t.shape.size() != 2 || t.shape[1] % tp != 0) { mismatch(t, "not 2D or dim1 not divisible by tp"); return false; }
                break;
        }
        if (cast == NemoChonkCast::ToF32) {
            if (t.dtype != SafetensorsDType::BF16 && t.dtype != SafetensorsDType::F32) { mismatch(t, "F32 cast needs BF16/F32"); return false; }
            if (mode != NemoChonkShard::Replicate && mode != NemoChonkShard::RowSplit) { mismatch(t, "F32 cast needs replicate/row split"); return false; }
        }
        NemoChonkPlanEntry e;
        e.name       = t.name;
        e.dtype      = t.dtype;
        e.shape      = t.shape;
        e.slot       = slot;
        e.block      = block;
        e.extra_key  = std::move(extra_key);
        e.mode       = mode;
        e.cast       = cast;
        e.segments   = mode == NemoChonkShard::SegRowSplit ? segments : 1;
        e.dest_index = dest_index;
        e.dest_count = dest_count;
        plan.entries.push_back(std::move(e));
        return true;
    }

    bool want_2d(const SafetensorsTensorInfo& t, uint64_t d0, uint64_t d1) {
        if (t.shape.size() == 2 && t.shape[0] == d0 && t.shape[1] == d1) return true;
        mismatch(t, "expected " + shape_str({d0, d1}));
        return false;
    }
    bool want_1d(const SafetensorsTensorInfo& t, uint64_t n) {
        if (t.shape.size() == 1 && t.shape[0] == n) return true;
        mismatch(t, "expected [" + std::to_string(n) + "]");
        return false;
    }
    // dim0 equals `base` (plain row split) or `R * base` (H_r-packed; SegRowSplit when rank-major).
    void householder_rows(const SafetensorsTensorInfo& t, NemoChonkSlot slot, int32_t b, uint64_t base) {
        const uint32_t R = cfg.gdp.num_householder;
        if (t.shape.empty() || (t.shape[0] != base && t.shape[0] != uint64_t(R) * base)) {
            mismatch(t, "dim0 must be " + std::to_string(base) + " or " + std::to_string(uint64_t(R) * base));
            return;
        }
        if (t.shape[0] == uint64_t(R) * base && R > 1 && opts.gdp_householder_rank_major)
            add(t, slot, b, NemoChonkShard::SegRowSplit, NemoChonkCast::None, R);
        else
            add(t, slot, b, NemoChonkShard::RowSplit);
    }

    // ---- mixer weights ([attention|gdp|dsa|mixer|attn].<leaf>) ----
    void gdp_leaf(const SafetensorsTensorInfo& t, SV leaf, int32_t b) {
        const uint64_t D = cfg.dim, qk = cfg.gdp.qk_dim(), vd = cfg.gdp.v_dim(), nv = cfg.gdp.n_v_heads;
        using S = NemoChonkSlot;
        if (leaf == "wq") { if (want_2d(t, qk, D)) add(t, S::GdpWq, b, NemoChonkShard::RowSplit); }
        else if (leaf == "wk") householder_rows(t, S::GdpWk, b, qk);
        else if (leaf == "wv") householder_rows(t, S::GdpWv, b, vd);
        else if (leaf == "wo_gate") { if (want_2d(t, vd, D)) add(t, S::GdpWoGate, b, NemoChonkShard::RowSplit); }
        else if (leaf == "q_conv1d") {
            if (!t.shape.empty() && t.shape[0] == qk) add(t, S::GdpQConv1d, b, NemoChonkShard::RowSplit);
            else mismatch(t, "dim0 must be " + std::to_string(qk));
        }
        else if (leaf == "k_conv1d") householder_rows(t, S::GdpKConv1d, b, qk);
        else if (leaf == "v_conv1d") householder_rows(t, S::GdpVConv1d, b, vd);
        else if (leaf == "w_decay") { if (want_2d(t, nv, D)) add(t, S::GdpWDecay, b, NemoChonkShard::RowSplit); }
        else if (leaf == "w_beta") householder_rows(t, S::GdpWBeta, b, nv);
        else if (leaf == "decay.A_log" || leaf == "A_log") {
            if (want_1d(t, nv)) add(t, S::GdpALog, b, NemoChonkShard::RowSplit, NemoChonkCast::ToF32);
        }
        else if (leaf == "decay.dt_bias" || leaf == "dt_bias") {
            if (want_1d(t, nv)) add(t, S::GdpDtBias, b, NemoChonkShard::RowSplit, NemoChonkCast::ToF32);
        }
        else if (leaf == "o_norm") {
            if (t.shape.size() == 1 && t.shape[0] == vd) add(t, S::GdpONorm, b, NemoChonkShard::RowSplit);
            else if (t.shape.size() == 1 && t.shape[0] == cfg.gdp.v_head_dim) add(t, S::GdpONorm, b, NemoChonkShard::Replicate);
            else mismatch(t, "o_norm must be [n_v_heads*v_head_dim] or [v_head_dim]");
        }
        else if (leaf == "wo") { if (want_2d(t, D, vd)) add(t, S::GdpWo, b, NemoChonkShard::ColSplit); }
        else unclaimed.push_back(t.name);
    }

    void dsa_leaf(const SafetensorsTensorInfo& t, SV leaf, SV rel, int32_t b) {
        const uint64_t D = cfg.dim, H = uint64_t(cfg.dsa.n_heads) * cfg.dsa.head_dim,
                       KV = uint64_t(cfg.dsa.n_kv_heads) * cfg.dsa.head_dim;
        using S = NemoChonkSlot;
        if (leaf == "wq") { if (want_2d(t, H, D)) add(t, S::DsaWq, b, NemoChonkShard::RowSplit); }
        else if (leaf == "wo") { if (want_2d(t, D, H)) add(t, S::DsaWo, b, NemoChonkShard::ColSplit); }
        else if (leaf == "wk") { if (want_2d(t, KV, D)) add(t, S::DsaWk, b, NemoChonkShard::Replicate); }
        else if (leaf == "wv") { if (want_2d(t, KV, D)) add(t, S::DsaWv, b, NemoChonkShard::Replicate); }
        else if (starts_with(leaf, "indexer.") || t.shape.size() == 1)
            add(t, S::BlockExtra, b, NemoChonkShard::Replicate, NemoChonkCast::None, 1, std::string(rel));
        else unclaimed.push_back(t.name);
    }

    void experts(const SafetensorsTensorInfo& t, SV rel, int32_t b) {
        // rel = "experts.{e}.{w1|w2}<sep>..."
        SV r = rel.substr(8);
        const size_t dot = r.find('.');
        uint32_t e = 0;
        if (dot == SV::npos || std::from_chars(r.data(), r.data() + dot, e).ec != std::errc() || e >= cfg.moe.num_experts) {
            mismatch(t, "bad routed expert index");
            return;
        }
        const SV tail = r.substr(dot + 1);
        const bool sep_ok = tail.size() == 2 || (tail.size() > 2 && (tail[2] == '.' || tail[2] == '_'));
        if (!sep_ok || (!starts_with(tail, "w1") && !starts_with(tail, "w2"))) {
            mismatch(t, "routed experts support only w1 / w2 (MXFP4 + UE8M0 scales)");
            return;
        }
        if (t.dtype != SafetensorsDType::U8) { mismatch(t, "routed experts must be U8 (MXFP4 E2M1 / UE8M0)"); return; }
        const uint32_t E = cfg.moe.num_experts;
        using S = NemoChonkSlot;
        if (starts_with(tail, "w1")) {
            if (shape_is(t.shape, eg.src_w1)) add(t, S::ExpertsW1, b, NemoChonkShard::RowSplit, NemoChonkCast::None, 1, {}, e, E);
            else if (shape_is(t.shape, eg.src_w1_scale)) add(t, S::ExpertsW1Scale, b, NemoChonkShard::RowSplit, NemoChonkCast::None, 1, {}, e, E);
            else mismatch(t, "w1 must be " + shape_str({eg.src_w1[0], eg.src_w1[1]}) + " or scale " +
                                 shape_str({eg.src_w1_scale[0], eg.src_w1_scale[1]}));
        } else {
            if (shape_is(t.shape, eg.src_w2)) add(t, S::ExpertsW2, b, NemoChonkShard::ColSplit, NemoChonkCast::None, 1, {}, e, E);
            else if (shape_is(t.shape, eg.src_w2_scale)) add(t, S::ExpertsW2Scale, b, NemoChonkShard::ColSplit, NemoChonkCast::None, 1, {}, e, E);
            else mismatch(t, "w2 must be " + shape_str({eg.src_w2[0], eg.src_w2[1]}) + " or scale " +
                                 shape_str({eg.src_w2_scale[0], eg.src_w2_scale[1]}));
        }
    }

    void layer(const SafetensorsTensorInfo& t, uint32_t i, SV rel) {
        const NemoChonkBlockSpec& spec = blocks[s2b[i]];
        const int32_t b        = int32_t(spec.block_idx);
        const bool    at_mixer = i == spec.mixer_sublayer;
        const bool    at_ffn_w = spec.has_ffn() && spec.ffn_weight_sublayer() == int32_t(i);
        const bool    moe_here = spec.is_moe && at_mixer;
        using S = NemoChonkSlot;

        // 1. Routed experts first, so their scale tensors are never swallowed by the qscale skip.
        if (starts_with(rel, "experts.")) {
            if (moe_here) experts(t, rel, b);
            else mismatch(t, "routed experts outside a MoE block's mixer index");
            return;
        }
        // 2. Phase-1-unused MXFP8 scales.
        if (is_qscale(rel)) { ++plan.qscale_skipped; return; }

        SV key = rel;
        if (ends_with(key, ".weight")) key.remove_suffix(7);

        // 3. Wide-residual connection logits [num_residuals] (cast to F32).
        if (const ConnKind k = conn_kind(key); k != ConnKind::None) {
            if (t.shape.size() != 1 || t.shape[0] != cfg.num_residuals) { mismatch(t, "connection logits must be [num_residuals]"); return; }
            const int which = k == ConnKind::Read ? 0 : k == ConnKind::Write ? 1 : 2;
            if (starts_with(key, "att") && at_mixer) {
                const S slots[] = {S::AttReadLogit, S::AttWriteLogit, S::AttRetentionLogit};
                add(t, slots[which], b, NemoChonkShard::Replicate, NemoChonkCast::ToF32);
                return;
            }
            if (starts_with(key, "ffn") && at_ffn_w) {
                const S slots[] = {S::FfnReadLogit, S::FfnWriteLogit, S::FfnRetentionLogit};
                add(t, slots[which], b, NemoChonkShard::Replicate, NemoChonkCast::ToF32);
                return;
            }
            if (starts_with(key, "shortcut_moe") && moe_here && k == ConnKind::Read) {
                add(t, S::ShortcutReadLogit, b, NemoChonkShard::Replicate, NemoChonkCast::ToF32);
                return;
            }
            unclaimed.push_back(t.name);
            return;
        }
        // 4. Norms.
        if ((key == "att_norm" || key == "attention_norm") && at_mixer) {
            if (want_1d(t, cfg.dim)) add(t, S::AttNorm, b, NemoChonkShard::Replicate);
            return;
        }
        if (key == "ffn_norm" && at_ffn_w) {
            if (want_1d(t, cfg.dim)) add(t, S::FfnNorm, b, NemoChonkShard::Replicate);
            return;
        }
        // 5. Mixer.
        if (at_mixer) {
            for (SV pfx : {SV("attention."), SV("gdp."), SV("dsa."), SV("mixer."), SV("attn.")}) {
                if (!starts_with(key, pfx)) continue;
                const SV leaf = key.substr(pfx.size());
                if (spec.is_dsa) dsa_leaf(t, leaf, rel, b);
                else gdp_leaf(t, leaf, b);
                return;
            }
        }
        // 6. Dense FFN (own sublayer index).
        if (spec.is_dense && int32_t(i) == spec.ffn_sublayer) {
            for (SV pfx : {SV("ffn.ffn."), SV("feed_forward."), SV("ffn.")}) {
                if (!starts_with(key, pfx)) continue;
                const SV leaf = key.substr(pfx.size());
                const uint64_t D = cfg.dim, Hd = cfg.hidden_dim;
                if (leaf == "w1") { if (want_2d(t, Hd, D)) add(t, S::DenseW1, b, NemoChonkShard::RowSplit); }
                else if (leaf == "w3") { if (want_2d(t, Hd, D)) add(t, S::DenseW3, b, NemoChonkShard::RowSplit); }
                else if (leaf == "w2") { if (want_2d(t, D, Hd)) add(t, S::DenseW2, b, NemoChonkShard::ColSplit); }
                else unclaimed.push_back(t.name);
                return;
            }
        }
        // 7. Shortcut latent MoE (mixer index).
        if (moe_here) {
            moe_leaf(t, key, rel, b);
            return;
        }
        unclaimed.push_back(t.name);
    }

    // Shortcut latent MoE tensors (key = name relative to the layer, ".weight" stripped).
    void moe_leaf(const SafetensorsTensorInfo& t, SV key, SV rel, int32_t b) {
        using S = NemoChonkSlot;
        {
            const uint64_t D = cfg.dim, E = cfg.moe.num_experts, L = cfg.moe.expert_latent_dim;
            if (key == "gate") {
                if (t.shape.size() == 2 && t.shape[0] == E) add(t, S::MoeGate, b, NemoChonkShard::Replicate);
                else mismatch(t, "router gate must be [num_experts, *]");
            } else if (key == "router_biases" || key == "router_bias") {
                if (want_1d(t, E)) add(t, S::MoeRouterBiases, b, NemoChonkShard::Replicate, NemoChonkCast::ToF32);
            } else if (key == "routed_expert_down_proj") {
                if (want_2d(t, L, D)) add(t, S::RoutedExpertDownProj, b, NemoChonkShard::Replicate);
            } else if (key == "routed_expert_up_proj") {
                if (want_2d(t, D, L)) add(t, S::RoutedExpertUpProj, b, NemoChonkShard::Replicate);
            } else if (key == "routed_expert_norm") {
                if (want_1d(t, L)) add(t, S::RoutedExpertNorm, b, NemoChonkShard::Replicate);
            } else if (key == "shortcut_moe_pre_norm") {
                if (want_1d(t, D)) add(t, S::ShortcutMoePreNorm, b, NemoChonkShard::Replicate);
            } else if (starts_with(key, "shortcut_moe") || starts_with(key, "routed_expert_")) {
                add(t, S::BlockExtra, b, NemoChonkShard::Replicate, NemoChonkCast::None, 1, std::string(rel));
            } else if (key == "shared_experts.w1" || key == "shared_experts.w3") {
                if (t.shape.size() == 2 && t.shape[1] == D)
                    add(t, key.back() == '1' ? S::SharedW1 : S::SharedW3, b, NemoChonkShard::RowSplit);
                else mismatch(t, "shared expert w1/w3 must be [hidden, dim]");
            } else if (key == "shared_experts.w2") {
                if (t.shape.size() == 2 && t.shape[0] == D) add(t, S::SharedW2, b, NemoChonkShard::ColSplit);
                else mismatch(t, "shared expert w2 must be [dim, hidden]");
            } else {
                unclaimed.push_back(t.name);
            }
        }
    }

    // `mtp_layers.0.*` (sharded MTP layout): ONE single-stream DSA + shortcut-MoE layer, block kNcMtpBlock, sharded
    // exactly like a trunk DSA + MoE block (no wide-residual connection logits).
    void mtp_layer(const SafetensorsTensorInfo& t, SV rel) {
        using S         = NemoChonkSlot;
        const int32_t b = kNcMtpBlock;
        plan.mtp_layer_tensors++;
        if (starts_with(rel, "experts.")) {
            experts(t, rel, b);
            return;
        }
        if (is_qscale(rel)) { ++plan.qscale_skipped; return; }
        SV key = rel;
        if (ends_with(key, ".weight")) key.remove_suffix(7);
        if (key == "attention_norm" || key == "att_norm") {
            if (want_1d(t, cfg.dim)) add(t, S::AttNorm, b, NemoChonkShard::Replicate);
            return;
        }
        if (key == "ffn_norm") {
            if (want_1d(t, cfg.dim)) add(t, S::FfnNorm, b, NemoChonkShard::Replicate);
            return;
        }
        if (starts_with(key, "attention.")) {
            dsa_leaf(t, key.substr(10), rel, b);
            return;
        }
        moe_leaf(t, key, rel, b);
    }

    void tensor(const SafetensorsTensorInfo& t) {
        const SV n = t.name;
        for (SV p : kVisionPrefixes) {
            if (starts_with(n, p)) { ++plan.vision_skipped; return; }
        }
        if (starts_with(n, "mtp_") || starts_with(n, "mtp.")) {
            plan.has_mtp = true;
            // Sharded MTP layout: routed experts first (their scales must not be swallowed by the qscale skip).
            if (opts.load_mtp && opts.mtp_sharded && starts_with(n, kMtpLayerPrefix)) {
                mtp_layer(t, n.substr(kMtpLayerPrefix.size()));
                return;
            }
            if (is_qscale(n)) { ++plan.qscale_skipped; return; }
            if (!opts.load_mtp) { ++plan.mtp_skipped; return; }
            // mtp_linear [dim, 2 * dim] is column-split at TP > 1 (rank r holds the r-th half of the [e | h]
            // concatenation); the norms (and every tensor of the legacy layout) are replicated, keyed by name.
            const bool col = opts.mtp_sharded && n == "mtp_linear.weight" && t.shape.size() == 2 &&
                             t.shape[1] == 2u * cfg.dim && t.shape[0] == cfg.dim;
            add(t, NemoChonkSlot::Mtp, -1, col ? NemoChonkShard::ColSplit : NemoChonkShard::Replicate,
                NemoChonkCast::None, 1, t.name);
            return;
        }
        if (starts_with(n, "layers.")) {
            const SV     r   = n.substr(7);
            const size_t dot = r.find('.');
            uint32_t     i   = 0;
            if (dot == SV::npos || dot == 0 || std::from_chars(r.data(), r.data() + dot, i).ec != std::errc() ||
                std::from_chars(r.data(), r.data() + dot, i).ptr != r.data() + dot) {
                unclaimed.push_back(t.name);
                return;
            }
            if (i >= s2b.size()) { mismatch(t, "layer index >= n_layers"); return; }
            layer(t, i, r.substr(dot + 1));
            return;
        }
        if (is_qscale(n)) { ++plan.qscale_skipped; return; }
        using S = NemoChonkSlot;
        const uint64_t V = cfg.vocab_size, D = cfg.dim;
        if (n == "tok_embeddings.weight") { if (want_2d(t, V, D)) add(t, S::TokEmbeddings, -1, NemoChonkShard::RowSplit); }
        else if (n == "output.weight") { if (want_2d(t, V, D)) add(t, S::OutputWeight, -1, NemoChonkShard::RowSplit); }
        else if (n == "norm.weight") { if (want_1d(t, D)) add(t, S::NormWeight, -1, NemoChonkShard::Replicate); }
        else if (conn_kind(n) == ConnKind::Read) {
            if (want_1d(t, cfg.num_residuals)) add(t, S::WideResidualReadLogit, -1, NemoChonkShard::Replicate, NemoChonkCast::ToF32);
        } else unclaimed.push_back(t.name);
    }

    // Required destinations (after classification).
    void require(NemoChonkSlot s, int32_t b, const char* what) {
        const std::string key = std::to_string(b) + "/" + std::string(nemochonk_slot_name(s)) + "//0";
        if (!seen.count(key)) missing.push_back((b < 0 ? std::string("global") : "block " + std::to_string(b)) + ": " + what);
    }

    void check_required_mtp() {
        using S = NemoChonkSlot;
        if (!(opts.load_mtp && opts.mtp_sharded && plan.has_mtp)) return;
        for (const char* g : {"mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", "mtp_linear.weight"}) {
            if (!seen.count("-1/" + std::string(nemochonk_slot_name(S::Mtp)) + "/" + g + "/0")) {
                missing.push_back(std::string("mtp: ") + g);
            }
        }
        const int32_t b = kNcMtpBlock;
        const S need[] = {S::AttNorm, S::FfnNorm, S::DsaWq, S::DsaWk, S::DsaWv, S::DsaWo, S::MoeGate,
                          S::MoeRouterBiases, S::RoutedExpertDownProj, S::RoutedExpertNorm, S::RoutedExpertUpProj,
                          S::ShortcutMoePreNorm, S::SharedW1, S::SharedW2};
        for (S s : need) require(s, b, (std::string("mtp ") + std::string(nemochonk_slot_name(s))).c_str());
        for (S s : {S::ExpertsW1, S::ExpertsW1Scale, S::ExpertsW2, S::ExpertsW2Scale}) {
            uint32_t          have = 0;
            const std::string pfx  = std::to_string(b) + "/" + std::string(nemochonk_slot_name(s)) + "//";
            for (auto it = seen.lower_bound(pfx); it != seen.end() && starts_with(*it, pfx); ++it) ++have;
            if (have != cfg.moe.num_experts) missing.push_back("mtp: " + std::string(nemochonk_slot_name(s)));
        }
    }

    void check_required() {
        check_required_mtp();
        using S = NemoChonkSlot;
        require(S::TokEmbeddings, -1, "tok_embeddings.weight");
        require(S::OutputWeight, -1, "output.weight");
        require(S::NormWeight, -1, "norm.weight");
        const bool wide = cfg.num_residuals > 1;
        if (wide) require(S::WideResidualReadLogit, -1, "final wide-residual read logit");
        for (const NemoChonkBlockSpec& sp : blocks) {
            const int32_t b = int32_t(sp.block_idx);
            require(S::AttNorm, b, "att_norm");
            if (wide) {
                require(S::AttReadLogit, b, "att read logit");
                require(S::AttWriteLogit, b, "att write logit");
                require(S::AttRetentionLogit, b, "att retention logit");
            }
            if (sp.is_dsa) {
                require(S::DsaWq, b, "dsa wq");
                require(S::DsaWk, b, "dsa wk");
                require(S::DsaWv, b, "dsa wv");
                require(S::DsaWo, b, "dsa wo");
                if (cfg.dsa.index_n_heads > 0) {
                    bool any = false;
                    const std::string pfx = std::to_string(b) + "/" + std::string(nemochonk_slot_name(S::BlockExtra)) + "/";
                    for (auto it = seen.lower_bound(pfx); it != seen.end() && starts_with(*it, pfx); ++it) {
                        if (contains(*it, "indexer.")) { any = true; break; }
                    }
                    if (!any) missing.push_back("block " + std::to_string(b) + ": dsa indexer.*");
                }
            } else {
                const S gdp[] = {S::GdpWq, S::GdpWk, S::GdpWv, S::GdpWoGate, S::GdpQConv1d, S::GdpKConv1d, S::GdpVConv1d,
                                 S::GdpWDecay, S::GdpWBeta, S::GdpALog, S::GdpDtBias, S::GdpONorm, S::GdpWo};
                for (S s : gdp) require(s, b, std::string(nemochonk_slot_name(s)).c_str());
            }
            if (!sp.has_ffn()) continue;
            require(S::FfnNorm, b, "ffn_norm");
            if (wide) {
                require(S::FfnReadLogit, b, "ffn read logit");
                require(S::FfnWriteLogit, b, "ffn write logit");
                require(S::FfnRetentionLogit, b, "ffn retention logit");
            }
            if (sp.is_dense) {
                require(S::DenseW1, b, "dense w1");
                require(S::DenseW2, b, "dense w2");
            } else {
                const S moe[] = {S::MoeGate, S::MoeRouterBiases, S::RoutedExpertDownProj, S::RoutedExpertNorm,
                                 S::RoutedExpertUpProj, S::SharedW1, S::SharedW2};
                for (S s : moe) require(s, b, std::string(nemochonk_slot_name(s)).c_str());
                for (S s : {S::ExpertsW1, S::ExpertsW1Scale, S::ExpertsW2, S::ExpertsW2Scale}) {
                    uint32_t have = 0;
                    const std::string pfx = std::to_string(b) + "/" + std::string(nemochonk_slot_name(s)) + "//";
                    for (auto it = seen.lower_bound(pfx); it != seen.end() && starts_with(*it, pfx); ++it) ++have;
                    if (have != cfg.moe.num_experts) {
                        missing.push_back("block " + std::to_string(b) + ": " + std::string(nemochonk_slot_name(s)) + " has " +
                                          std::to_string(have) + "/" + std::to_string(cfg.moe.num_experts) + " experts");
                    }
                }
            }
        }
    }
};

} // namespace

// ---------------------------------------------------------------------------------------------------------
std::string_view nemochonk_slot_name(NemoChonkSlot s) noexcept {
    using S = NemoChonkSlot;
    switch (s) {
        case S::TokEmbeddings:         return "tok_embeddings";
        case S::OutputWeight:          return "output_weight";
        case S::NormWeight:            return "norm_weight";
        case S::WideResidualReadLogit: return "wide_residual_read_logit";
        case S::AttNorm:               return "att_norm";
        case S::AttReadLogit:          return "att_read_logit";
        case S::AttWriteLogit:         return "att_write_logit";
        case S::AttRetentionLogit:     return "att_retention_logit";
        case S::GdpWq:                 return "gdp_wq";
        case S::GdpWk:                 return "gdp_wk";
        case S::GdpWv:                 return "gdp_wv";
        case S::GdpWoGate:             return "gdp_wo_gate";
        case S::GdpQConv1d:            return "gdp_q_conv1d";
        case S::GdpKConv1d:            return "gdp_k_conv1d";
        case S::GdpVConv1d:            return "gdp_v_conv1d";
        case S::GdpWDecay:             return "gdp_w_decay";
        case S::GdpWBeta:              return "gdp_w_beta";
        case S::GdpALog:               return "gdp_A_log";
        case S::GdpDtBias:             return "gdp_dt_bias";
        case S::GdpONorm:              return "gdp_o_norm";
        case S::GdpWo:                 return "gdp_wo";
        case S::DsaWq:                 return "dsa_wq";
        case S::DsaWk:                 return "dsa_wk";
        case S::DsaWv:                 return "dsa_wv";
        case S::DsaWo:                 return "dsa_wo";
        case S::FfnNorm:               return "ffn_norm";
        case S::FfnReadLogit:          return "ffn_read_logit";
        case S::FfnWriteLogit:         return "ffn_write_logit";
        case S::FfnRetentionLogit:     return "ffn_retention_logit";
        case S::DenseW1:               return "dense_w1";
        case S::DenseW2:               return "dense_w2";
        case S::DenseW3:               return "dense_w3";
        case S::MoeGate:               return "moe_gate";
        case S::MoeRouterBiases:       return "moe_router_biases";
        case S::RoutedExpertDownProj:  return "routed_expert_down_proj";
        case S::RoutedExpertNorm:      return "routed_expert_norm";
        case S::RoutedExpertUpProj:    return "routed_expert_up_proj";
        case S::ShortcutMoePreNorm:    return "shortcut_moe_pre_norm";
        case S::ShortcutReadLogit:     return "shortcut_read_logit";
        case S::SharedW1:              return "shared_w1";
        case S::SharedW2:              return "shared_w2";
        case S::SharedW3:              return "shared_w3";
        case S::ExpertsW1:             return "experts_w1";
        case S::ExpertsW1Scale:        return "experts_w1_scale";
        case S::ExpertsW2:             return "experts_w2";
        case S::ExpertsW2Scale:        return "experts_w2_scale";
        case S::BlockExtra:            return "extra";
        case S::Mtp:                   return "mtp";
        case S::Count:                 return "count";
    }
    return "unknown";
}

uint64_t NemoChonkPlanEntry::row_bytes() const noexcept { return prod_tail(shape) * safetensors_dtype_size(dtype); }

std::vector<uint64_t> NemoChonkPlanEntry::local_shape(uint32_t tp) const {
    std::vector<uint64_t> s = shape;
    switch (mode) {
        case NemoChonkShard::Replicate: break;
        case NemoChonkShard::RowSplit:
        case NemoChonkShard::SegRowSplit:
            if (!s.empty()) s[0] /= tp;
            break;
        case NemoChonkShard::ColSplit:
            if (s.size() >= 2) s[1] /= tp;
            break;
    }
    return s;
}

uint64_t NemoChonkPlanEntry::local_bytes(uint32_t tp) const {
    return numel(local_shape(tp)) * safetensors_dtype_size(local_dtype());
}

Status compute_nemochonk_tp_geometry(const NemoChonkConfig& cfg, uint32_t tp, uint32_t rank, NemoChonkTpGeometry* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk geometry: null out");
    if (auto s = cfg.validate_tp(tp); !s.ok()) return s;
    if (rank >= tp) return Status::Err(ErrorCode::InvalidArgument, "nemochonk geometry: rank >= tp");
    NemoChonkTpGeometry g;
    g.tp                 = tp;
    g.rank               = rank;
    g.vocab              = nc_vocab_shard(cfg.vocab_size, tp, rank);
    g.gdp_qk_heads_local = cfg.gdp.n_qk_heads / tp;
    g.gdp_v_heads_local  = cfg.gdp.n_v_heads / tp;
    g.dsa_heads_local    = cfg.dsa.n_heads / tp;
    g.dense_hidden_local = cfg.hidden_dim / tp;
    if (cfg.num_moe_blocks() > 0) {
        g.experts = nc_expert_geometry(cfg.moe.num_experts, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, tp, rank,
                                       kMxfp4BlockSize);
        if (!g.experts.valid) return Status::Err(ErrorCode::InvalidArgument, "nemochonk geometry: invalid MXFP4 expert split");
    }
    *out = g;
    return Status::Ok();
}

Status build_nemochonk_load_plan(const NemoChonkConfig& cfg, const SafetensorsIndex& index,
                                 const NemoChonkLoadOptions& opts, NemoChonkLoadPlan* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: null plan");
    if (auto s = cfg.validate_tp(opts.tp); !s.ok()) return s;
    if (cfg.hybrid_layer_pattern.size() != cfg.n_layers)
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: hybrid_layer_pattern length != n_layers");

    // Hand-built configs may not carry the derived block tables.
    std::vector<NemoChonkBlockSpec> blocks = cfg.blocks;
    std::vector<uint32_t>           s2b    = cfg.sublayer_to_block;
    if (blocks.size() != nc_count_blocks(cfg.hybrid_layer_pattern) || s2b.size() != cfg.n_layers) {
        if (auto s = parse_blocks_of_sublayers(cfg.hybrid_layer_pattern, &blocks, &s2b); !s.ok()) return s;
    }

    NemoChonkLoadPlan plan;
    plan.tp                 = opts.tp;
    plan.load_mtp           = opts.load_mtp;
    plan.embed_host         = opts.embed_host;
    plan.checkpoint_tensors = index.size();
    Builder b{cfg, blocks, s2b, index, opts, plan, {}, {}, {}, {}, {}};
    if (cfg.num_moe_blocks() > 0) {
        b.eg = nc_expert_geometry(cfg.moe.num_experts, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, opts.tp, 0,
                                  kMxfp4BlockSize);
        if (!b.eg.valid) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: invalid MXFP4 expert geometry");
    }
    for (const SafetensorsTensorInfo& t : index.tensors()) b.tensor(t);
    b.check_required();

    plan.load_mtp = opts.load_mtp && plan.has_mtp;
    const bool fail_unclaimed = opts.strict && !b.unclaimed.empty();
    if (!b.missing.empty() || !b.bad.empty() || fail_unclaimed) {
        std::string m = "nemochonk loader: checkpoint does not match params.json";
        if (!b.missing.empty()) m += "; missing [" + join_some(b.missing) + "]";
        if (!b.bad.empty()) m += "; mismatched [" + join_some(b.bad) + "]";
        if (fail_unclaimed) m += "; unclaimed [" + join_some(b.unclaimed) + "]";
        return Status::Err(ErrorCode::FormatError, m);
    }
    plan.unclaimed = std::move(b.unclaimed);
    *out = std::move(plan);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
NemoChonkTensor* NemoChonkBlockWeights::slot(NemoChonkSlot s) noexcept {
    using S = NemoChonkSlot;
    switch (s) {
        case S::AttNorm:              return &att_norm;
        case S::AttReadLogit:         return &att_read_logit_f32;
        case S::AttWriteLogit:        return &att_write_logit_f32;
        case S::AttRetentionLogit:    return &att_retention_logit_f32;
        case S::GdpWq:                return &gdp_wq;
        case S::GdpWk:                return &gdp_wk;
        case S::GdpWv:                return &gdp_wv;
        case S::GdpWoGate:            return &gdp_wo_gate;
        case S::GdpQConv1d:           return &gdp_q_conv1d;
        case S::GdpKConv1d:           return &gdp_k_conv1d;
        case S::GdpVConv1d:           return &gdp_v_conv1d;
        case S::GdpWDecay:            return &gdp_w_decay;
        case S::GdpWBeta:             return &gdp_w_beta;
        case S::GdpALog:              return &gdp_A_log_f32;
        case S::GdpDtBias:            return &gdp_dt_bias_f32;
        case S::GdpONorm:             return &gdp_o_norm;
        case S::GdpWo:                return &gdp_wo;
        case S::DsaWq:                return &dsa_wq;
        case S::DsaWk:                return &dsa_wk;
        case S::DsaWv:                return &dsa_wv;
        case S::DsaWo:                return &dsa_wo;
        case S::FfnNorm:              return &ffn_norm;
        case S::FfnReadLogit:         return &ffn_read_logit_f32;
        case S::FfnWriteLogit:        return &ffn_write_logit_f32;
        case S::FfnRetentionLogit:    return &ffn_retention_logit_f32;
        case S::DenseW1:              return &dense_w1;
        case S::DenseW2:              return &dense_w2;
        case S::DenseW3:              return &dense_w3;
        case S::MoeGate:              return &moe_gate;
        case S::MoeRouterBiases:      return &moe_router_biases_f32;
        case S::RoutedExpertDownProj: return &routed_expert_down_proj;
        case S::RoutedExpertNorm:     return &routed_expert_norm;
        case S::RoutedExpertUpProj:   return &routed_expert_up_proj;
        case S::ShortcutMoePreNorm:   return &shortcut_moe_pre_norm;
        case S::ShortcutReadLogit:    return &shortcut_read_logit_f32;
        case S::SharedW1:             return &shared_w1;
        case S::SharedW2:             return &shared_w2;
        case S::SharedW3:             return &shared_w3;
        case S::ExpertsW1:            return &experts_w1_u8;
        case S::ExpertsW1Scale:       return &experts_w1_scale_u8;
        case S::ExpertsW2:            return &experts_w2_u8;
        case S::ExpertsW2Scale:       return &experts_w2_scale_u8;
        default:                      return nullptr; // global / keyed slots
    }
}

NemoChonkTensor* NemoChonkDeviceWeights::global_slot(NemoChonkSlot s) noexcept {
    using S = NemoChonkSlot;
    switch (s) {
        case S::TokEmbeddings:         return &tok_embeddings;
        case S::OutputWeight:          return &output_weight;
        case S::NormWeight:            return &norm_weight;
        case S::WideResidualReadLogit: return &wide_residual_read_logit_f32;
        default:                       return nullptr;
    }
}

namespace {

NemoChonkTensor* resolve(NemoChonkDeviceWeights& w, const NemoChonkPlanEntry& e) {
    if (e.slot == NemoChonkSlot::Mtp) return &w.mtp[e.extra_key];
    if (e.block == kNcMtpBlock) {
        if (e.slot == NemoChonkSlot::BlockExtra) return &w.mtp_block.extras[e.extra_key];
        return w.mtp_block.slot(e.slot);
    }
    if (e.block < 0) return w.global_slot(e.slot);
    if (size_t(e.block) >= w.blocks.size()) return nullptr;
    NemoChonkBlockWeights& bw = w.blocks[size_t(e.block)];
    if (e.slot == NemoChonkSlot::BlockExtra) return &bw.extras[e.extra_key];
    return bw.slot(e.slot);
}

// Small tensors cast to F32: pread the rank's slice into host memory, convert, upload synchronously.
Status upload_cast_f32(const SafetensorsIndex& index, const SafetensorsTensorInfo& info, const NemoChonkPlanEntry& e,
                       uint32_t tp, uint32_t rank, HipStream& stream, const DeviceView& dst) {
    const uint64_t elem = safetensors_dtype_size(e.dtype);
    uint64_t off = 0, bytes = info.nbytes();
    if (e.mode == NemoChonkShard::RowSplit) {
        const uint64_t rows = e.shape[0] / tp;
        off   = uint64_t(rank) * rows * e.row_bytes();
        bytes = rows * e.row_bytes();
    }
    std::vector<uint8_t> raw(bytes);
    if (auto s = index.pread_tensor(info, raw.data(), bytes, off); !s.ok()) return s;
    std::vector<float> f(bytes / elem);
    if (e.dtype == SafetensorsDType::BF16) {
        for (size_t k = 0; k < f.size(); ++k) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + 2 * k, 2);
            f[k] = nc_bf16_to_f32(b);
        }
    } else {
        std::memcpy(f.data(), raw.data(), bytes);
    }
    if (f.size() * sizeof(float) != dst.size)
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: F32 cast size mismatch for " + e.name);
    return stream.upload_sync(f.data(), dst, dst.size);
}

Status load_rank(const NemoChonkConfig& cfg, const NemoChonkLoadPlan& plan, const SafetensorsIndex& index, uint32_t rank,
                 const NemoChonkRankTarget& tgt, NemoChonkDeviceWeights* out, uint64_t* n_loaded, uint64_t* vram_bytes) {
    if (auto s = tgt.device->set_current(); !s.ok()) return s;
    const uint32_t tp = plan.tp;
    out->rank       = rank;
    out->tp         = tp;
    const NcVocabShard vs = nc_vocab_shard(cfg.vocab_size, tp, rank);
    out->v_begin    = vs.v_begin;
    out->v_end      = vs.v_end;
    out->has_mtp    = plan.has_mtp;
    out->mtp_loaded = plan.load_mtp;
    std::vector<NemoChonkBlockSpec> specs = cfg.blocks;
    if (specs.size() != nc_count_blocks(cfg.hybrid_layer_pattern)) {
        if (auto s = parse_blocks_of_sublayers(cfg.hybrid_layer_pattern, &specs, nullptr); !s.ok()) return s;
    }
    out->blocks.clear();
    out->blocks.resize(specs.size());
    for (size_t b = 0; b < specs.size(); ++b) out->blocks[b].spec = specs[b];
    out->mtp_block.spec        = NemoChonkBlockSpec{};
    out->mtp_block.spec.is_dsa = true;
    out->mtp_block.spec.is_moe = true;

    HipStream& stream = *tgt.stream;
    for (const NemoChonkPlanEntry& e : plan.entries) {
        if (plan.embed_host && e.slot == NemoChonkSlot::TokEmbeddings) {
            ++*n_loaded;
            continue;
        }
        const SafetensorsTensorInfo* info = index.find(e.name);
        if (info == nullptr) return Status::Err(ErrorCode::FormatError, "nemochonk loader: tensor vanished: " + e.name);
        NemoChonkTensor* t = resolve(*out, e);
        if (t == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: no destination for " + e.name);

        const uint64_t lb = e.local_bytes(tp);
        if (!t->buf.valid()) {
            const uint64_t total = lb * e.dest_count;
            if (auto s = tgt.device->alloc_device(total, &t->buf); !s.ok()) return s;
            *vram_bytes += total;
            t->dtype = e.local_dtype();
            t->shape = e.local_shape(tp);
            if (e.dest_count > 1) t->shape.insert(t->shape.begin(), e.dest_count);
        }
        const DeviceView dst = t->buf.view(uint64_t(e.dest_index) * lb, lb);
        if (dst.size != lb) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: destination overflow for " + e.name);

        Status s;
        if (e.cast == NemoChonkCast::ToF32) {
            s = upload_cast_f32(index, *info, e, tp, rank, stream, dst);
        } else {
            const uint64_t rb = e.row_bytes();
            switch (e.mode) {
                case NemoChonkShard::Replicate:
                    s = index.stream_tensor_to_device(*info, stream, tgt.staging, dst);
                    break;
                case NemoChonkShard::RowSplit: {
                    const NcWindow w = nc_split(e.shape[0], tp, rank);
                    s = index.stream_tensor_to_device(*info, stream, tgt.staging, dst, w.begin * rb, w.count * rb);
                    break;
                }
                case NemoChonkShard::SegRowSplit: {
                    uint64_t dst_off = 0;
                    for (uint32_t g = 0; g < e.segments && s.ok(); ++g) {
                        const NcWindow w = nc_segment_window(e.shape[0], e.segments, g, tp, rank);
                        s = index.stream_tensor_to_device(*info, stream, tgt.staging, dst.slice(dst_off, w.count * rb),
                                                          w.begin * rb, w.count * rb);
                        dst_off += w.count * rb;
                    }
                    break;
                }
                case NemoChonkShard::ColSplit: {
                    const NcWindow w = nc_split(e.shape[1], tp, rank);
                    s = index.stream_tensor_2d_cols_to_device(*info, stream, tgt.staging, dst, 0, e.shape[0], w.begin, w.count,
                                                              safetensors_dtype_size(e.dtype));
                    break;
                }
            }
        }
        if (!s.ok()) return Status::Err(s.code, e.name + ": " + s.message);
        ++*n_loaded;
    }
    return Status::Ok();
}

} // namespace

Status load_nemochonk_weights(const NemoChonkConfig& cfg, const SafetensorsIndex& index, const NemoChonkLoadPlan& plan,
                              std::span<NemoChonkRankTarget> ranks, std::vector<NemoChonkDeviceWeights>* out,
                              NemoChonkLoadStats* stats) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: null out");
    if (ranks.size() != plan.tp) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: ranks.size() != plan.tp");
    uint64_t staging_total = 0;
    for (const auto& r : ranks) {
        if (r.device == nullptr || r.stream == nullptr || !r.staging.valid())
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: rank target needs device, stream and staging");
        staging_total += r.staging.size;
    }
    if (staging_total > kDefaultPinnedCapBytes)
        return Status::Err(ErrorCode::OutOfMemory, "nemochonk loader: total pinned staging exceeds the 512 MiB PinnedPool cap");

    std::shared_ptr<std::vector<uint16_t>> host_embed;
    if (plan.embed_host) {
        const NemoChonkPlanEntry* emb_entry = nullptr;
        for (const NemoChonkPlanEntry& e : plan.entries) {
            if (e.slot == NemoChonkSlot::TokEmbeddings) {
                emb_entry = &e;
                break;
            }
        }
        if (emb_entry == nullptr) {
            return Status::Err(ErrorCode::FormatError, "nemochonk loader: embed_host requested but tok_embeddings missing");
        }
        if (emb_entry->dtype != SafetensorsDType::BF16 || emb_entry->shape.size() != 2u ||
            emb_entry->shape[0] != cfg.vocab_size || emb_entry->shape[1] != cfg.dim) {
            return Status::Err(ErrorCode::FormatError,
                               "nemochonk loader: embed_host requires BF16 [vocab_size, dim] tok_embeddings.weight");
        }
        const SafetensorsTensorInfo* info = index.find(emb_entry->name);
        if (info == nullptr) {
            return Status::Err(ErrorCode::FormatError, "nemochonk loader: tensor vanished: " + emb_entry->name);
        }
        const uint64_t elems = uint64_t(cfg.vocab_size) * cfg.dim;
        const uint64_t bytes = elems * sizeof(uint16_t);
        if (info->nbytes() != bytes) {
            return Status::Err(ErrorCode::FormatError, "nemochonk loader: tok_embeddings byte size mismatch");
        }
        host_embed = std::make_shared<std::vector<uint16_t>>(size_t(elems));
        if (auto s = index.pread_tensor(*info, host_embed->data(), bytes, 0u); !s.ok()) {
            return Status::Err(s.code, emb_entry->name + " (host): " + s.message);
        }
    }

    out->clear();
    out->resize(plan.tp);
    std::vector<Status>      results(plan.tp);
    std::vector<uint64_t>    loaded(plan.tp, 0), vram(plan.tp, 0);
    std::vector<std::thread> threads;
    threads.reserve(plan.tp);
    for (uint32_t r = 0; r < plan.tp; ++r) {
        if (host_embed) (*out)[r].host_tok_embeddings = host_embed;
        threads.emplace_back([&, r] {
            results[r] = load_rank(cfg, plan, index, r, ranks[r], &(*out)[r], &loaded[r], &vram[r]);
        });
    }
    for (auto& t : threads) t.join();
    if (stats != nullptr) {
        stats->checkpoint_tensors  = plan.checkpoint_tensors;
        stats->vision_skipped      = plan.vision_skipped;
        stats->mtp_skipped         = plan.mtp_skipped;
        stats->qscale_skipped      = plan.qscale_skipped;
        stats->has_mtp             = plan.has_mtp;
        stats->rank_tensors_loaded = loaded;
        stats->rank_vram_bytes     = vram;
    }
    for (uint32_t r = 0; r < plan.tp; ++r) {
        if (!results[r].ok()) {
            out->clear();
            return Status::Err(results[r].code, "nemochonk rank " + std::to_string(r) + ": " + results[r].message);
        }
    }
    return Status::Ok();
}

Status load_nemochonk_checkpoint(const std::string& dir, const NemoChonkConfig& cfg, const NemoChonkLoadOptions& opts,
                                 std::span<HipDevice* const> devices, std::vector<NemoChonkDeviceWeights>* out,
                                 NemoChonkLoadStats* stats) {
    if (devices.size() != opts.tp) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: devices.size() != tp");
    if (opts.staging_bytes_per_rank == 0 || opts.staging_bytes_per_rank * opts.tp > kDefaultPinnedCapBytes)
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: staging_bytes_per_rank x tp must be in (0, 512 MiB]");
    SafetensorsIndex index;
    if (auto s = SafetensorsIndex::load_directory_index(dir, &index); !s.ok()) return s;
    NemoChonkLoadPlan plan;
    if (auto s = build_nemochonk_load_plan(cfg, index, opts, &plan); !s.ok()) return s;

    std::vector<PinnedBuffer>        staging(opts.tp);
    std::vector<NemoChonkRankTarget> targets(opts.tp);
    for (uint32_t r = 0; r < opts.tp; ++r) {
        if (devices[r] == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk loader: null device");
        if (auto s = devices[r]->set_current(); !s.ok()) return s;
        if (auto s = devices[r]->pinned_pool().alloc(opts.staging_bytes_per_rank, &staging[r]); !s.ok()) return s;
        targets[r].device  = devices[r];
        targets[r].stream  = &devices[r]->transfer_stream();
        targets[r].staging = staging[r].view();
    }
    return load_nemochonk_weights(cfg, index, plan, targets, out, stats);
}

} // namespace magneto::nemochonk
