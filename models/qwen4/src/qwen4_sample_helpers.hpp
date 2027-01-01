#pragma once

// models/qwen4/src/qwen4_sample_helpers.hpp — Pure C++20 Round 4 sampling safety helper for Qwen4
// (zero HIP headers): guards !std::isfinite(temperature), filters NaN/+Inf logits before mx/exp,
// and falls back to greedy valid argmax whenever z <= 0 or !std::isfinite(z) (never ix[n - 1u]).

#include "magneto/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>

namespace magneto::qwen4 {

// Validates prompt tokens for `Qwen4Engine::submit` (allow_exact_max_len == false: strictly < max_model_len
// so at least 1 generated token fits and KV page reservations never ask for max_pages + 1) and
// `Qwen4Engine::eval_prompt_logprobs` / `run_plp` (allow_exact_max_len == true: <= max_model_len).
inline Status qwen4_validate_prompt_tokens(std::span<const int32_t> prompt_tokens,
                                           uint32_t                 vocab_size,
                                           uint32_t                 max_model_len,
                                           bool                     allow_exact_max_len,
                                           const char*              context = "qwen4_engine") {
    if (prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string(context) + ": prompt_tokens cannot be empty");
    }
    const bool overflow = allow_exact_max_len ? (prompt_tokens.size() > max_model_len)
                                              : (prompt_tokens.size() >= max_model_len);
    if (overflow) {
        return Status::Err(ErrorCode::ContextOverflow,
                           std::string(context) + ": prompt exceeds max_model_len");
    }
    if (vocab_size == 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string(context) + ": invalid vocab_size 0");
    }
    for (int32_t t : prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument,
                               std::string(context) + ": prompt token id out of range");
        }
    }
    return Status::Ok();
}

namespace detail {

inline uint64_t q4_sample_splitmix64(uint64_t* s) noexcept {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double q4_sample_uniform01(uint64_t* s) noexcept {
    return static_cast<double>(q4_sample_splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace detail

inline constexpr uint32_t kQ4SampleTopPProbe = 1024u;

// Greedy valid argmax: highest finite logit (lowest id on ties); if no finite logit exists, highest
// non-NaN logit (+Inf / -Inf, lowest id on ties); if all NaN, returns 0.
inline int32_t q4_greedy_valid_argmax(std::span<const float> x) noexcept {
    const uint32_t V = static_cast<uint32_t>(x.size());
    if (V == 0u) return 0;

    bool    have_fin = false;
    float   best_fin = -std::numeric_limits<float>::infinity();
    int32_t fin_id   = 0;

    bool    have_any = false;
    float   best_any = -std::numeric_limits<float>::infinity();
    int32_t any_id   = 0;

    for (uint32_t i = 0u; i < V; ++i) {
        const float v = x[i];
        if (std::isfinite(v)) {
            if (!have_fin || v > best_fin) {
                have_fin = true;
                best_fin = v;
                fin_id   = static_cast<int32_t>(i);
            }
        } else if (!std::isnan(v)) {
            if (!have_any || v > best_any) {
                have_any = true;
                best_any = v;
                any_id   = static_cast<int32_t>(i);
            }
        }
    }
    if (have_fin) return fin_id;
    if (have_any) return any_id;
    return 0;
}

// In-place host sampling over logit row `x` (length V) using scratch index buffer `ix_buf` (length >= V).
// Shared directly between `Qwen4Graph::sample_row` and CPU unit/property tests.
inline Status qwen4_sample_logits_host(std::span<float> x, std::span<int32_t> ix_buf,
                                       const SamplingParams& p, uint64_t* rng_state,
                                       int32_t* out_id) {
    if (rng_state == nullptr || out_id == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_sample_logits_host: null rng_state / out_id");
    }
    const uint32_t V = static_cast<uint32_t>(x.size());
    if (V == 0u || ix_buf.size() < V) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_sample_logits_host: invalid buffer size");
    }

    // Apply logit_bias first (sanitizing NaN inputs to -inf before adding so valid -inf stays -inf).
    for (uint32_t i = 0u; i < V; ++i) {
        if (std::isnan(x[i])) x[i] = -std::numeric_limits<float>::infinity();
    }
    for (const auto& [tid, bias] : p.logit_bias) {
        if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
            x[static_cast<uint32_t>(tid)] += bias;
        }
    }

    // Compute greedy valid argmax BEFORE filtering +Inf -> -inf for softmax (still prefers finite logits).
    const int32_t greedy_id = q4_greedy_valid_argmax(x);

    if (!(p.temperature > 0.0f) || !std::isfinite(p.temperature)) {
        *out_id = greedy_id;
        return Status::Ok();
    }
    const double inv_t = 1.0 / static_cast<double>(p.temperature);
    if (!std::isfinite(inv_t) || !(inv_t > 0.0)) {
        *out_id = greedy_id;
        return Status::Ok();
    }

    // Filter NaN and +Inf logits to -inf before sort / mx / exp so strict weak ordering holds and
    // exp((x[id] - mx) * inv_t) can never produce NaN (+Inf - +Inf or -Inf * 0).
    for (uint32_t i = 0u; i < V; ++i) {
        if (!std::isfinite(x[i])) x[i] = -std::numeric_limits<float>::infinity();
    }

    int32_t* ix     = ix_buf.data();
    uint32_t n      = V;
    bool     sorted = false;
    auto     cmp    = [&x](int32_t a, int32_t b) noexcept {
        return x[static_cast<uint32_t>(a)] > x[static_cast<uint32_t>(b)] ||
               (x[static_cast<uint32_t>(a)] == x[static_cast<uint32_t>(b)] && a < b);
    };
    std::iota(ix, ix + n, 0);
    if (p.top_k > 0 && static_cast<uint32_t>(p.top_k) < n) {
        std::partial_sort(ix, ix + p.top_k, ix + n, cmp);
        n      = static_cast<uint32_t>(p.top_k);
        sorted = true;
    }

    float mx = x[static_cast<uint32_t>(ix[0])];
    if (!sorted) {
        for (uint32_t i = 1u; i < n; ++i) mx = std::max(mx, x[static_cast<uint32_t>(ix[i])]);
    }
    if (!std::isfinite(mx)) {
        *out_id = greedy_id;
        return Status::Ok();
    }

    auto wgt = [&](int32_t id) noexcept -> double {
        const float xi = x[static_cast<uint32_t>(id)];
        if (!std::isfinite(xi)) return 0.0;
        const double w = std::exp((static_cast<double>(xi) - static_cast<double>(mx)) * inv_t);
        return std::isfinite(w) ? w : 0.0;
    };

    double z = 0.0;
    for (uint32_t i = 0u; i < n; ++i) z += wgt(ix[i]);
    if (!(z > 0.0) || !std::isfinite(z)) {
        *out_id = greedy_id;
        return Status::Ok();
    }

    if (p.top_p > 0.0f && p.top_p < 1.0f && std::isfinite(p.top_p)) {
        const double target = static_cast<double>(p.top_p) * z;
        uint32_t     probe  = sorted ? n : std::min(kQ4SampleTopPProbe, n);
        if (!sorted) std::partial_sort(ix, ix + probe, ix + n, cmp);
        double   acc = 0.0;
        uint32_t cut = 0u;
        bool     hit = false;
        for (uint32_t i = 0u; i < probe; ++i) {
            acc += wgt(ix[i]);
            if (acc >= target) {
                cut = i + 1u;
                hit = true;
                break;
            }
        }
        if (!hit && probe < n) {
            std::sort(ix + probe, ix + n, cmp);
            for (uint32_t i = probe; i < n; ++i) {
                acc += wgt(ix[i]);
                if (acc >= target) {
                    cut = i + 1u;
                    hit = true;
                    break;
                }
            }
        }
        n      = hit ? cut : n;
        sorted = true;
        z      = 0.0;
        for (uint32_t i = 0u; i < n; ++i) z += wgt(ix[i]);
        if (!(z > 0.0) || !std::isfinite(z)) {
            *out_id = greedy_id;
            return Status::Ok();
        }
    }

    if (p.min_p > 0.0f && std::isfinite(p.min_p)) {
        uint32_t m = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            if (wgt(ix[i]) >= static_cast<double>(p.min_p)) ix[m++] = ix[i];
        }
        if (m == 0u) {
            *out_id = greedy_id;
            return Status::Ok();
        }
        n = m;
        z = 0.0;
        for (uint32_t i = 0u; i < n; ++i) z += wgt(ix[i]);
        if (!(z > 0.0) || !std::isfinite(z)) {
            *out_id = greedy_id;
            return Status::Ok();
        }
    }

    const double u   = detail::q4_sample_uniform01(rng_state) * z;
    double       acc = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double wi = wgt(ix[i]);
        if (!(wi > 0.0)) continue;
        acc += wi;
        if (u < acc) {
            *out_id = ix[i];
            return Status::Ok();
        }
    }
    // Never blindly fall through to ix[n - 1u]: pick the last positive-weight candidate or greedy_id.
    for (uint32_t i = n; i > 0u; --i) {
        if (wgt(ix[i - 1u]) > 0.0) {
            *out_id = ix[i - 1u];
            return Status::Ok();
        }
    }
    *out_id = greedy_id;
    return Status::Ok();
}

} // namespace magneto::qwen4
