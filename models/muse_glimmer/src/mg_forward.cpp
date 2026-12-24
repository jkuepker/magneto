// models/muse_glimmer/src/mg_forward.cpp — Muse-Glimmer-1.5-30B-NVFP4 exact IEEE-FP32 CPU reference math.

#include "muse_glimmer/mg_forward.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace magneto::muse_glimmer {

namespace {

inline float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

} // namespace

Status validate_dflash_draft_block(uint32_t draft_k, std::span<const int32_t> block_tokens,
                                   bool target_uses_embed_norm, bool drafter_uses_embed_norm) {
    if (draft_k == 0u || draft_k > kDflashMaxDraftK) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash: draft_k must be in [1, 15]");
    }
    if (block_tokens.size() != size_t(draft_k) + 1u) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash: block_tokens size must be draft_k + 1");
    }
    if (!target_uses_embed_norm || drafter_uses_embed_norm) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "dflash: target must use embed_norm and drafter must use raw embed_tokens");
    }
    if (block_tokens[0] < 0 || block_tokens[0] >= int32_t(kVocabSize) || block_tokens[0] == kDflashMaskTokenId) {
        return Status::Err(ErrorCode::InvalidArgument, "dflash: anchor token must be a valid non-mask token");
    }
    for (size_t i = 1; i < block_tokens.size(); ++i) {
        if (block_tokens[i] != kDflashMaskTokenId) {
            return Status::Err(ErrorCode::InvalidArgument, "dflash: draft slots must hold mask_token_id 201818");
        }
    }
    return Status::Ok();
}

void mg_rmsnorm_noscale(std::span<const float> x, float eps, float scale, std::span<float> out) noexcept {
    if (x.empty() || out.size() < x.size()) return;
    double sum_sq = 0.0;
    for (float v : x) sum_sq += double(v) * double(v);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(x.size()) + double(eps))) * scale;
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv_rms;
}

void mg_centered_rmsnorm(std::span<const float> x, std::span<const float> w, float eps,
                         std::span<float> out) noexcept {
    if (x.empty() || w.size() < x.size() || out.size() < x.size()) return;
    double sum_sq = 0.0;
    for (float v : x) sum_sq += double(v) * double(v);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(x.size()) + double(eps)));
    for (size_t i = 0; i < x.size(); ++i) out[i] = (x[i] * inv_rms) * (1.0f + w[i]);
}

void mg_standard_rmsnorm(std::span<const float> x, std::span<const float> w, float eps,
                         std::span<float> out) noexcept {
    if (x.empty() || w.size() < x.size() || out.size() < x.size()) return;
    double sum_sq = 0.0;
    for (float v : x) sum_sq += double(v) * double(v);
    const float inv_rms = float(1.0 / std::sqrt(sum_sq / double(x.size()) + double(eps)));
    for (size_t i = 0; i < x.size(); ++i) out[i] = (x[i] * inv_rms) * w[i];
}

void mg_apply_rope_neox(std::span<float> x, uint32_t num_heads, uint32_t head_dim, uint32_t pos,
                        float rope_theta) noexcept {
    if (head_dim == 0u || (head_dim & 1u) != 0u) return;
    if (x.size() < size_t(num_heads) * size_t(head_dim)) return;
    const uint32_t half = head_dim / 2u;
    for (uint32_t h = 0; h < num_heads; ++h) {
        float* head = x.data() + size_t(h) * size_t(head_dim);
        for (uint32_t i = 0; i < half; ++i) {
            const double exponent = (2.0 * double(i)) / double(head_dim);
            const double inv_freq = 1.0 / std::pow(double(rope_theta), exponent);
            const double angle    = double(pos) * inv_freq;
            const float  c        = float(std::cos(angle));
            const float  s        = float(std::sin(angle));
            const float  x0       = head[i];
            const float  x1       = head[i + half];
            head[i]        = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}

Status mg_gqa_gated_attention_step(std::span<const float> q, std::span<const float> gate,
                                   std::span<const float> k_cache, std::span<const float> v_cache,
                                   uint32_t seq_len, uint32_t num_heads, uint32_t num_kv_heads,
                                   uint32_t head_dim, uint32_t sliding_window, bool is_full,
                                   std::span<float> out) {
    if (seq_len == 0u || num_heads == 0u || num_kv_heads == 0u || head_dim == 0u ||
        (num_heads % num_kv_heads) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_gqa_gated_attention_step: invalid geometry");
    }
    const size_t q_dim  = size_t(num_heads) * size_t(head_dim);
    const size_t kv_dim = size_t(num_kv_heads) * size_t(head_dim);
    if (q.size() < q_dim || gate.size() < q_dim || out.size() < q_dim ||
        k_cache.size() < size_t(seq_len) * kv_dim || v_cache.size() < size_t(seq_len) * kv_dim) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_gqa_gated_attention_step: span too small");
    }
    if (!is_full && sliding_window == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_gqa_gated_attention_step: zero sliding window");
    }

    const uint32_t pos       = seq_len - 1u;
    const uint32_t start_pos = is_full ? 0u : (pos + 1u > sliding_window ? pos + 1u - sliding_window : 0u);
    const uint32_t gqa_ratio = num_heads / num_kv_heads;
    const float    attn_scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<float> scores(size_t(seq_len - start_pos), 0.0f);

    for (uint32_t h = 0; h < num_heads; ++h) {
        const uint32_t kvh    = h / gqa_ratio;
        const float*   q_head = q.data() + size_t(h) * size_t(head_dim);
        const float*   g_head = gate.data() + size_t(h) * size_t(head_dim);
        float*         o_head = out.data() + size_t(h) * size_t(head_dim);

        float max_score = -std::numeric_limits<float>::infinity();
        for (uint32_t t = start_pos; t < seq_len; ++t) {
            const float* k_head = k_cache.data() + size_t(t) * kv_dim + size_t(kvh) * size_t(head_dim);
            double dot = 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) dot += double(q_head[d]) * double(k_head[d]);
            const float sc = float(dot) * attn_scale;
            scores[size_t(t - start_pos)] = sc;
            if (sc > max_score) max_score = sc;
        }

        double denom = 0.0;
        for (float& sc : scores) {
            sc = std::exp(sc - max_score);
            denom += double(sc);
        }
        const double inv_denom = denom > 0.0 ? (1.0 / denom) : 0.0;

        for (uint32_t d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t t = start_pos; t < seq_len; ++t) {
                const float* v_head = v_cache.data() + size_t(t) * kv_dim + size_t(kvh) * size_t(head_dim);
                acc += (double(scores[size_t(t - start_pos)]) * inv_denom) * double(v_head[d]);
            }
            o_head[d] = float(acc) * sigmoid_f32(g_head[d]);
        }
    }
    return Status::Ok();
}

void mg_swiglu(std::span<const float> gate, std::span<const float> up, std::span<float> out) noexcept {
    const size_t n = std::min({gate.size(), up.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        out[i] = (gate[i] * sigmoid_f32(gate[i])) * up[i];
    }
}

void mg_final_logits_softcap(std::span<const float> logits, float output_multiplier, float softcap,
                             std::span<float> out) noexcept {
    const size_t n = std::min(logits.size(), out.size());
    if (softcap <= 0.0f) {
        for (size_t i = 0; i < n; ++i) out[i] = logits[i] * output_multiplier;
        return;
    }
    const float inv_cap = output_multiplier / softcap;
    for (size_t i = 0; i < n; ++i) {
        out[i] = softcap * std::tanh(logits[i] * inv_cap);
    }
}

void mg_matvec_f32(std::span<const float> w, std::span<const float> x, uint32_t n, uint32_t k,
                   std::span<float> y) noexcept {
    if (w.size() < size_t(n) * size_t(k) || x.size() < size_t(k) || y.size() < size_t(n)) return;
    for (uint32_t r = 0; r < n; ++r) {
        const float* row = w.data() + size_t(r) * size_t(k);
        double acc = 0.0;
        for (uint32_t c = 0; c < k; ++c) acc += double(row[c]) * double(x[c]);
        y[r] = float(acc);
    }
}

Status mg_ref_forward_step(const MgRefModelWeights& model, uint32_t token_id, MgRefKvCache* cache,
                           std::vector<float>* out_logits,
                           std::vector<std::vector<float>>* out_taps) {
    if (!cache || !out_logits) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_ref_forward_step: null output pointer");
    }
    const MuseGlimmerConfig& cfg = model.cfg;
    if (Status st = cfg.validate(); !st.ok()) return st;
    if (token_id >= cfg.vocab_size) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_ref_forward_step: token_id out of range");
    }
    if (model.layers.size() != cfg.num_layers || cache->k.size() != cfg.num_layers ||
        cache->v.size() != cfg.num_layers) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_ref_forward_step: layer count mismatch");
    }

    const uint32_t H      = cfg.hidden_size;
    const uint32_t I      = cfg.intermediate_size;
    const uint32_t q_dim  = uint32_t(cfg.q_dim());
    const uint32_t kv_dim = uint32_t(cfg.kv_dim());
    const uint32_t pos    = cache->seq_len;
    const uint32_t new_seq = pos + 1u;

    // Validate all weight and KV-cache dimensions up front before any cache mutation.
    const size_t sH = H, sI = I, sQ = q_dim, sKV = kv_dim, sV = cfg.vocab_size;
    bool dims_ok = model.embed_tokens.size() == sV * sH && model.lm_head.size() == sV * sH &&
                   model.final_norm.size() == sH;
    for (uint32_t l = 0; dims_ok && l < cfg.num_layers; ++l) {
        const auto& w = model.layers[l];
        dims_ok = w.input_ln.size() == sH && w.post_attn_ln.size() == sH &&
                  w.pre_ffn_ln.size() == sH && w.post_ffn_ln.size() == sH &&
                  w.q_proj.size() == sQ * sH && w.gate_proj_attn.size() == sQ * sH &&
                  w.k_proj.size() == sKV * sH && w.v_proj.size() == sKV * sH &&
                  w.o_proj.size() == sH * sQ && w.mlp_gate_proj.size() == sI * sH &&
                  w.mlp_up_proj.size() == sI * sH && w.mlp_down_proj.size() == sH * sI &&
                  cache->k[l].size() == size_t(pos) * sKV &&
                  cache->v[l].size() == size_t(pos) * sKV;
    }
    if (!dims_ok) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_ref_forward_step: weight/cache size mismatch");
    }

    // 1. Embedding + Target embed_norm (weightless RMSNorm, eps=1e-5).
    std::vector<float> h(H, 0.0f);
    std::span<const float> emb_row(model.embed_tokens.data() + size_t(token_id) * size_t(H), H);
    mg_rmsnorm_noscale(emb_row, cfg.rms_norm_eps, 1.0f, h);

    if (out_taps) out_taps->clear();

    std::vector<float> x(H), q(q_dim), g(q_dim), k(kv_dim), v(kv_dim);
    std::vector<float> attn_out(q_dim), o_out(H), post_buf(H);
    std::vector<float> mlp_gate(I), mlp_up(I), mlp_mid(I), mlp_out(H);

    // 2. Transformer layers.
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const MgRefLayerWeights& lw = model.layers[l];
        mg_centered_rmsnorm(h, lw.input_ln, cfg.rms_norm_eps, x);

        mg_matvec_f32(lw.q_proj, x, q_dim, H, q);
        mg_matvec_f32(lw.gate_proj_attn, x, q_dim, H, g);
        mg_matvec_f32(lw.k_proj, x, kv_dim, H, k);
        mg_matvec_f32(lw.v_proj, x, kv_dim, H, v);

        // Weightless per-head QK RMSNorm (Q scaled by qk_scale_factor=3.87f, K scaled by 1.0f).
        for (uint32_t head = 0; head < cfg.num_heads; ++head) {
            std::span<float> qh(q.data() + size_t(head) * size_t(cfg.head_dim), cfg.head_dim);
            mg_rmsnorm_noscale(qh, cfg.rms_norm_eps, cfg.qk_scale_factor, qh);
        }
        for (uint32_t head = 0; head < cfg.num_kv_heads; ++head) {
            std::span<float> kh(k.data() + size_t(head) * size_t(cfg.head_dim), cfg.head_dim);
            mg_rmsnorm_noscale(kh, cfg.rms_norm_eps, 1.0f, kh);
        }

        // NeoX RoPE on SWA layers ONLY; Full layers are NoPE!
        const bool is_full = cfg.is_full(l);
        if (!is_full) {
            mg_apply_rope_neox(q, cfg.num_heads, cfg.head_dim, pos, cfg.rope_theta);
            mg_apply_rope_neox(k, cfg.num_kv_heads, cfg.head_dim, pos, cfg.rope_theta);
        }

        // Append K/V to cache.
        cache->k[l].insert(cache->k[l].end(), k.begin(), k.end());
        cache->v[l].insert(cache->v[l].end(), v.begin(), v.end());

        if (Status st = mg_gqa_gated_attention_step(q, g, cache->k[l], cache->v[l], new_seq,
                                                    cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                                                    cfg.sliding_window, is_full, attn_out);
            !st.ok()) {
            return st;
        }

        mg_matvec_f32(lw.o_proj, attn_out, H, q_dim, o_out);
        mg_centered_rmsnorm(o_out, lw.post_attn_ln, cfg.post_norm_eps, post_buf);
        for (uint32_t i = 0; i < H; ++i) h[i] += post_buf[i];

        mg_centered_rmsnorm(h, lw.pre_ffn_ln, cfg.rms_norm_eps, x);
        mg_matvec_f32(lw.mlp_gate_proj, x, I, H, mlp_gate);
        mg_matvec_f32(lw.mlp_up_proj, x, I, H, mlp_up);
        mg_swiglu(mlp_gate, mlp_up, mlp_mid);
        mg_matvec_f32(lw.mlp_down_proj, mlp_mid, H, I, mlp_out);
        mg_centered_rmsnorm(mlp_out, lw.post_ffn_ln, cfg.post_norm_eps, post_buf);
        for (uint32_t i = 0; i < H; ++i) h[i] += post_buf[i];

        if (out_taps && is_dflash_tap_layer(l)) {
            out_taps->push_back(h);
        }
    }
    cache->seq_len = new_seq;

    // 3. Final Standard RMSNorm (`x * w`, NOT `1 + w`!), LM head, output_multiplier + softcap.
    mg_standard_rmsnorm(h, model.final_norm, cfg.rms_norm_eps, x);
    std::vector<float> raw_logits(cfg.vocab_size, 0.0f);
    mg_matvec_f32(model.lm_head, x, cfg.vocab_size, H, raw_logits);
    out_logits->assign(cfg.vocab_size, 0.0f);
    mg_final_logits_softcap(raw_logits, cfg.output_multiplier, cfg.final_softcap, *out_logits);
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
