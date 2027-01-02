#pragma once

// models/muse_glimmer/src/mg_safety_helpers.hpp — Pure C++20 Round 4 safety helpers for Muse-Glimmer
// (zero HIP headers): prompt/vocab validation, slot clamping, NaN/Inf-safe prompt logprobs, and
// NaN/+Inf-safe host sampling.

#include "magneto/engine.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace magneto::muse_glimmer {

inline float mg_sane_logit(float v) noexcept {
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

inline float mg_finite_or_ninf(float v) noexcept {
    return std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
}

// MuseGlimmerEngine slots: 1 (no unused KV VRAM) unless multi-slot serving is active ([C2R2]: TP=2, head_dim 128),
// then the requested count clamped to 1..4. The graph lowers it further when the KV caches do not fit.
inline constexpr uint32_t mg_effective_max_slots(uint32_t requested_max_num_seqs,
                                                 bool multi_slot_active = false) noexcept {
    if (!multi_slot_active) return 1u;
    return std::clamp<uint32_t>(requested_max_num_seqs, 1u, 4u);
}

// `min_tokens`: a stop token may end the request only once `generated_before` (tokens delivered BEFORE it) reaches it.
inline constexpr bool mg_stop_allowed(uint32_t generated_before, uint32_t min_tokens) noexcept {
    return generated_before >= min_tokens;
}

// Muse-Glimmer has no constrained decoding: a schema must be rejected, never silently ignored.
inline Status mg_validate_json_schema(const std::string& json_schema) {
    if (json_schema.empty()) return Status::Ok();
    return Status::Err(ErrorCode::Unsupported,
                       "MuseGlimmerEngine: json_schema constrained decoding is not implemented for muse_glimmer");
}

// Validates prompt tokens for MuseGlimmerEngine::submit (allow_exact_max_len == false: requires
// size < max_model_len so at least 1 generated token fits) and eval_prompt_logprobs
// (allow_exact_max_len == true: size <= max_model_len).
inline Status mg_validate_prompt_tokens(std::span<const int32_t> prompt_tokens, uint32_t vocab_size,
                                        uint32_t max_model_len, bool allow_exact_max_len,
                                        const char* context = "MuseGlimmerEngine") {
    if (prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(context) + ": empty prompt");
    }
    const bool overflow = allow_exact_max_len ? (prompt_tokens.size() > max_model_len)
                                              : (prompt_tokens.size() >= max_model_len);
    if (overflow) {
        return Status::Err(ErrorCode::ContextOverflow, std::string(context) + ": prompt exceeds max_model_len");
    }
    for (int32_t t : prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument,
                               std::string(context) + ": prompt token id out of range");
        }
    }
    return Status::Ok();
}

// Greedy valid argmax: prefers the highest finite logit (lowest token ID on ties); if no finite
// logit exists, prefers the highest non-NaN logit (+Inf / -Inf, lowest ID on ties); if all NaN, 0.
inline int32_t mg_greedy_valid_argmax(std::span<const float> vals) noexcept {
    const uint32_t V = static_cast<uint32_t>(vals.size());
    if (V == 0u) return 0;

    bool    have_finite = false;
    float   best_fin    = -std::numeric_limits<float>::infinity();
    int32_t best_fin_id = 0;

    bool    have_non_nan = false;
    float   best_any     = -std::numeric_limits<float>::infinity();
    int32_t best_any_id  = 0;

    for (uint32_t i = 0u; i < V; ++i) {
        const float v = vals[i];
        if (std::isfinite(v)) {
            if (!have_finite || v > best_fin) {
                have_finite = true;
                best_fin    = v;
                best_fin_id = static_cast<int32_t>(i);
            }
        } else if (!std::isnan(v)) {
            if (!have_non_nan || v > best_any) {
                have_non_nan = true;
                best_any     = v;
                best_any_id  = static_cast<int32_t>(i);
            }
        }
    }
    if (have_finite) return best_fin_id;
    if (have_non_nan) return best_any_id;
    return 0;
}

// NaN/+Inf-safe prompt logprobs row builder:
//   - Sanitizes NaN -> -inf BEFORE std::partial_sort (strict weak ordering guaranteed, zero UB).
//   - Filters NaN before mx / lse and handles +Inf and all-(-Inf/NaN) rows without producing NaN.
inline void mg_compute_prompt_logprobs_row(std::span<const float> row_logits, uint32_t top_k,
                                           int32_t actual, std::vector<LogprobEntry>* dst) {
    if (!dst) return;
    dst->clear();
    const uint32_t V = static_cast<uint32_t>(row_logits.size());
    if (V == 0u) return;
    const uint32_t K = std::min<uint32_t>(top_k == 0u ? 1u : top_k, V);

    std::vector<std::pair<float, int32_t>> top(V);
    float    max_v     = -std::numeric_limits<float>::infinity();
    uint32_t n_pos_inf = 0u;
    for (uint32_t v = 0u; v < V; ++v) {
        const float sv = mg_sane_logit(row_logits[v]);
        top[v]         = {sv, static_cast<int32_t>(v)};
        if (std::isinf(sv) && sv > 0.0f) {
            ++n_pos_inf;
            max_v = sv;
        } else if (std::isfinite(sv) && sv > max_v) {
            max_v = sv;
        }
    }

    double lse           = std::numeric_limits<double>::quiet_NaN();
    double pos_inf_lprob = 0.0;
    if (n_pos_inf > 0u) {
        pos_inf_lprob = -std::log(static_cast<double>(n_pos_inf));
    } else if (std::isfinite(max_v)) {
        double sum_exp = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            const float sv = top[v].first;
            if (std::isfinite(sv)) {
                sum_exp += std::exp(static_cast<double>(sv) - static_cast<double>(max_v));
            }
        }
        if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
            lse = static_cast<double>(max_v) + std::log(sum_exp);
        }
    }

    auto logprob_of = [&](float sv) noexcept -> float {
        if (n_pos_inf > 0u) {
            return (std::isinf(sv) && sv > 0.0f) ? static_cast<float>(pos_inf_lprob)
                                                 : -std::numeric_limits<float>::infinity();
        }
        if (!std::isfinite(sv) || !std::isfinite(lse)) {
            return -std::numeric_limits<float>::infinity();
        }
        return static_cast<float>(static_cast<double>(sv) - lse);
    };

    std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(K), top.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                      });

    dst->reserve(K + 1u);
    bool seen_actual = false;
    for (uint32_t i = 0u; i < K; ++i) {
        dst->push_back(LogprobEntry{top[i].second, logprob_of(top[i].first), static_cast<int32_t>(i + 1u)});
        if (top[i].second == actual) seen_actual = true;
    }
    if (!seen_actual && actual >= 0 && static_cast<uint32_t>(actual) < V) {
        const float av   = mg_sane_logit(row_logits[static_cast<uint32_t>(actual)]);
        int32_t     rank = 1;
        for (uint32_t v = 0u; v < V; ++v) {
            const float sv = mg_sane_logit(row_logits[v]);
            if (sv > av || (sv == av && static_cast<int32_t>(v) < actual)) ++rank;
        }
        dst->push_back(LogprobEntry{actual, logprob_of(av), rank});
    }
}

// NaN/+Inf-safe host sampler for Muse-Glimmer:
//   - Guards !std::isfinite(sp.temperature) and !std::isfinite(inv_t) -> greedy valid argmax.
//   - Filters NaN/+Inf logits before mx/exp.
//   - If !(z > 0.0) || !std::isfinite(z), falls back to greedy valid argmax (never cand.back()).
inline int32_t mg_sample_logits(std::span<const float> logits, const SamplingParams& sp, std::mt19937_64& rng) {
    const uint32_t V = static_cast<uint32_t>(logits.size());
    if (V == 0u) return 0;

    std::vector<float> adj;
    std::span<const float> vals = logits;
    if (!sp.logit_bias.empty()) {
        adj.assign(logits.begin(), logits.end());
        for (const auto& [tid, bias] : sp.logit_bias) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
                adj[static_cast<uint32_t>(tid)] += bias;
            }
        }
        vals = adj;
    }

    const auto greedy_fallback = [&]() noexcept -> int32_t { return mg_greedy_valid_argmax(vals); };

    if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) {
        return greedy_fallback();
    }
    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    if (!std::isfinite(inv_t) || !(inv_t > 0.0)) {
        return greedy_fallback();
    }

    // Collect only strictly finite logits (NaN, +Inf, -Inf filtered out before sort / mx / exp).
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(V);
    for (uint32_t i = 0u; i < V; ++i) {
        const float v = vals[i];
        if (std::isfinite(v)) {
            cand.emplace_back(v, static_cast<int32_t>(i));
        }
    }
    if (cand.empty()) {
        return greedy_fallback();
    }

    const size_t k_lim = (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < cand.size())
                             ? static_cast<size_t>(sp.top_k)
                             : cand.size();
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k_lim), cand.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                      });
    cand.resize(k_lim);

    const double        max_v = static_cast<double>(cand[0].first);
    std::vector<double> probs(cand.size());
    double              sum = 0.0;
    for (size_t i = 0u; i < cand.size(); ++i) {
        const double d = (static_cast<double>(cand[i].first) - max_v) * inv_t;
        const double w = std::exp(d);
        probs[i]       = std::isfinite(w) ? w : 0.0;
        sum += probs[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return greedy_fallback();
    }
    for (double& p : probs) p /= sum;

    const double p0   = probs[0];
    size_t       keep = cand.size();
    double       cum  = 0.0;
    for (size_t i = 0u; i < cand.size(); ++i) {
        if (i > 0u && sp.min_p > 0.0f && std::isfinite(sp.min_p) && probs[i] < static_cast<double>(sp.min_p) * p0) {
            keep = i;
            break;
        }
        cum += probs[i];
        if (sp.top_p > 0.0f && sp.top_p < 1.0f && std::isfinite(sp.top_p) && cum >= static_cast<double>(sp.top_p)) {
            keep = i + 1u;
            break;
        }
    }
    keep = std::max<size_t>(1u, keep);
    double keep_sum = 0.0;
    for (size_t i = 0u; i < keep; ++i) keep_sum += probs[i];
    if (!(keep_sum > 0.0) || !std::isfinite(keep_sum)) {
        return greedy_fallback();
    }

    std::uniform_real_distribution<double> uni(0.0, keep_sum);
    double r = uni(rng);
    for (size_t i = 0u; i < keep; ++i) {
        if (!(probs[i] > 0.0)) continue;
        r -= probs[i];
        if (r <= 0.0) return cand[i].second;
    }
    for (size_t i = keep; i > 0u; --i) {
        if (probs[i - 1u] > 0.0) return cand[i - 1u].second;
    }
    return greedy_fallback();
}

} // namespace magneto::muse_glimmer
