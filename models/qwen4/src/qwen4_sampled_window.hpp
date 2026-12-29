#pragma once

// models/qwen4/src/qwen4_sampled_window.hpp — SampledWindow (T > 0 speculative decoding) + exact rejection sampling.
//
// Pure C++20 (ZERO <hip/...> headers). Ported from enigma-labz `sampled-window.patch`:
//   - Online calibrated acceptance predictor:
//       keep(p) = (hits[bin] + 6 * p^1.4) / (seen[bin] + 6)
//   - Causal per-position drafting gate `draw(p_max_untempered)` using `kAhead = 0.8f` for unseen future positions
//     (decision at position i depends ONLY on positions <= i, preserving exact rejection-sampling distribution).
//   - Sharpened nucleus draft distribution `q = nucleus(ids, logits, temp * 0.85, top_p, top_k, min_p)`.
//   - Exact rejection verification (`min(1, p(d)/q(d))`, exact residual `norm(max(0, p - q))` on first rejection).
//
// Knob: `MAGNETO_Q4_SAMPLED_WINDOW` (default 1, "0" disables).

#include "armature/spec_sampling.hpp"
#include <magneto/types.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

namespace magneto::qwen4 {

namespace detail {

inline std::atomic<int> g_q4_sampled_window_override{-1};

inline uint64_t sw_splitmix64(uint64_t* s) noexcept {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double sw_uniform01(uint64_t* s) noexcept {
    return static_cast<double>(sw_splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

inline float sw_sane_logit(float v) noexcept {
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

inline double sw_apply_softcap(double v, float softcap) noexcept {
    if (!std::isfinite(v)) return -1.0e30;
    if (softcap > 0.0f) return static_cast<double>(softcap) * std::tanh(v / static_cast<double>(softcap));
    return v;
}

} // namespace detail

// MAGNETO_Q4_SAMPLED_WINDOW (default 1, "0" disables). Read once per process; test override wins when >= 0.
inline bool qwen4_sampled_window_enabled() noexcept {
    const int ov = detail::g_q4_sampled_window_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_SAMPLED_WINDOW");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

inline void qwen4_set_sampled_window_override_for_test(int mode) noexcept {
    detail::g_q4_sampled_window_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// Sparse top-16 draft distribution q(x) (zero heap allocations).
struct Qwen4SparseDist16 {
    static constexpr uint32_t kCap = 16u;

    uint32_t                   count = 0;
    std::array<int32_t, kCap>  ids{};
    std::array<float, kCap>    probs{};

    float prob_of(int32_t tok) const noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0f;
    }

    int32_t sample(uint64_t* rng_state) const noexcept {
        if (count == 0u) return -1;
        const double u   = detail::sw_uniform01(rng_state);
        double       acc = 0.0;
        for (uint32_t i = 0u; i < count; ++i) {
            acc += static_cast<double>(probs[i]);
            if (u < acc) return ids[i];
        }
        return ids[count - 1u];
    }
};

// Dynamic causal draft-length controller for T > 0 speculative decoding (`sampled-window.patch`).
class Qwen4SampledWindow {
public:
    static constexpr float    kAhead         = 0.8f;   // confidence assumed for proposals not reached yet
    static constexpr float    kSharpen       = 0.85f;  // draft temperature relative to the target's
    static constexpr uint32_t kNumBins       = 10u;
    static constexpr uint32_t kMaxDrafts     = 15u;
    static constexpr float    kPriorStrength = 6.0f;
    static constexpr float    kPriorExp      = 1.4f;

    // Default verify-window relative cost (index = number of drafts n, verifying 1 + n rows; index 0 = 1.0).
    static constexpr std::array<float, kMaxDrafts + 1u> kRelativeCost = {
        1.00f, 1.08f, 1.13f, 1.19f, 1.25f, 1.32f, 1.39f, 1.47f,
        1.56f, 1.65f, 1.75f, 1.85f, 1.96f, 2.08f, 2.20f, 2.33f,
    };

    void reset() noexcept {
        hits_.fill(0.0f);
        seen_.fill(0.0f);
        cost_.fill(0.0f);
        unit_           = 0.0f;
        survival_       = 1.0f;
        expected_       = 1.0f;
        selected_count_ = 0u;
        max_drafts_     = 7u;
    }

    void start(uint32_t max_drafts = 7u) noexcept {
        survival_       = 1.0f;
        expected_       = 1.0f;
        selected_count_ = 0u;
        max_drafts_     = std::min<uint32_t>(max_drafts, kMaxDrafts);
    }

    // Calibrated acceptance probability for untempered draft confidence `p`.
    float keep(float p) const noexcept {
        const float    pc  = std::clamp(std::isfinite(p) ? p : 0.0f, 0.0f, 1.0f);
        const uint32_t bin = bucket(pc);
        const float    pri = kPriorStrength * std::pow(pc, kPriorExp);
        return (hits_[bin] + pri) / (seen_[bin] + kPriorStrength);
    }

    // Causal per-position gate: decides whether to draw one more proposal at index `selected_count_`.
    bool draw(float p_untempered) noexcept {
        const uint32_t i = selected_count_;
        if (i >= max_drafts_) return false;
        const float hit  = keep(p_untempered);
        float       surv = survival_;
        float       expv = expected_;
        float       best = 0.0f;
        for (uint32_t m = i; m < max_drafts_; ++m) {
            surv *= (m == i) ? hit : kAhead;
            expv += surv;
            const float rate = expv / relative(m + 1u);
            if (rate > best) best = rate;
        }
        if (best <= expected_ / relative(i)) return false;
        survival_ *= hit;
        expected_ += survival_;
        selected_[selected_count_++] = std::clamp(std::isfinite(p_untempered) ? p_untempered : 0.0f, 0.0f, 1.0f);
        return true;
    }

    // Updates calibration bins with the observed outcome (`accepted` drafts survived before first rejection / end)
    // and optionally updates the online step cost EMA for `n = selected_count_` drafts.
    void record_outcome(uint32_t accepted, double step_ms = 0.0) noexcept {
        const uint32_t n = selected_count_;
        if (step_ms > 0.0 && n <= kMaxDrafts) {
            constexpr float kAlpha = 0.15f;
            const float     ms     = static_cast<float>(step_ms);
            cost_[n]               = (cost_[n] > 0.0f) ? (cost_[n] + kAlpha * (ms - cost_[n])) : ms;
            if (n == 0u) {
                unit_ = cost_[0];
            } else if (unit_ <= 0.0f) {
                unit_ = cost_[n] / kRelativeCost[n];
            }
        }
        const uint32_t observed = std::min<uint32_t>(n, accepted + 1u);
        for (uint32_t j = 0u; j < observed; ++j) {
            const uint32_t bin = bucket(selected_[j]);
            seen_[bin] += 1.0f;
            if (j < accepted) hits_[bin] += 1.0f;
        }
    }

    uint32_t selected_count() const noexcept { return selected_count_; }
    float    bin_seen(uint32_t bin) const noexcept { return bin < kNumBins ? seen_[bin] : 0.0f; }
    float    bin_hits(uint32_t bin) const noexcept { return bin < kNumBins ? hits_[bin] : 0.0f; }

private:
    static uint32_t bucket(float p) noexcept {
        const float    pc  = std::clamp(p, 0.0f, 1.0f);
        const uint32_t bin = static_cast<uint32_t>(pc * static_cast<float>(kNumBins));
        return bin < kNumBins ? bin : (kNumBins - 1u);
    }

    float relative(uint32_t n) const noexcept {
        const uint32_t idx = std::min<uint32_t>(n, kMaxDrafts);
        if (unit_ > 0.0f) {
            return cost_[idx] > 0.0f ? cost_[idx] : (unit_ * kRelativeCost[idx]);
        }
        return kRelativeCost[idx];
    }

    std::array<float, kNumBins>        hits_{};
    std::array<float, kNumBins>        seen_{};
    std::array<float, kMaxDrafts + 1u> cost_{};
    float                              unit_           = 0.0f;
    float                              survival_       = 1.0f;
    float                              expected_       = 1.0f;
    uint32_t                           selected_count_ = 0u;
    uint32_t                           max_drafts_     = 7u;
    std::array<float, kMaxDrafts>      selected_{};
};

// Computes max_j softmax(logits / 1.0)[j] over valid candidates [0..n).
inline float qwen4_untempered_max_prob(const int32_t* ids, const float* logits, uint32_t n, float softcap,
                                       uint32_t vocab) noexcept {
    if (ids == nullptr || logits == nullptr || n == 0u) return 0.0f;
    const uint32_t m = std::min<uint32_t>(n, Qwen4SparseDist16::kCap);
    std::array<double, Qwen4SparseDist16::kCap> vals{};
    uint32_t valid = 0u;
    double   mx    = -1.0e300;
    for (uint32_t i = 0u; i < m; ++i) {
        if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= vocab) continue;
        const double v = detail::sw_apply_softcap(static_cast<double>(logits[i]), softcap);
        vals[valid++]  = v;
        if (v > mx) mx = v;
    }
    if (valid == 0u) return 0.0f;
    double sum = 0.0;
    for (uint32_t i = 0u; i < valid; ++i) sum += std::exp(vals[i] - mx);
    if (!(sum > 0.0) || !std::isfinite(sum)) return 0.0f;
    return static_cast<float>(1.0 / sum);  // exp(mx - mx) / sum == max prob
}

// Builds a sharpened nucleus draft distribution q over top-16 candidates (sorted desc by logit).
// Applies `temp_draft = max(temp * kSharpen, 1e-4)`, `top_k`, `top_p`, and `min_p`.
inline Qwen4SparseDist16 qwen4_build_sharpened_nucleus(const int32_t* ids, const float* logits, uint32_t n,
                                                       float temperature, float top_p, int32_t top_k, float min_p,
                                                       float softcap, uint32_t vocab) noexcept {
    Qwen4SparseDist16 out{};
    if (ids == nullptr || logits == nullptr || n == 0u) return out;
    const uint32_t m = std::min<uint32_t>(n, Qwen4SparseDist16::kCap);
    struct Cand {
        int32_t id;
        double  logit;
    };
    std::array<Cand, Qwen4SparseDist16::kCap> cands{};
    uint32_t                                  valid = 0u;
    for (uint32_t i = 0u; i < m; ++i) {
        if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= vocab) continue;
        // Deduplicate defensively (cand tables are distinct, but stay safe).
        bool dup = false;
        for (uint32_t j = 0u; j < valid; ++j) {
            if (cands[j].id == ids[i]) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        cands[valid++] = Cand{ids[i], detail::sw_apply_softcap(static_cast<double>(logits[i]), softcap)};
    }
    if (valid == 0u) return out;

    std::sort(cands.begin(), cands.begin() + valid, [](const Cand& a, const Cand& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    });
    if (top_k > 0 && static_cast<uint32_t>(top_k) < valid) valid = static_cast<uint32_t>(top_k);

    const double temp_eff = std::max<double>(static_cast<double>(temperature) * static_cast<double>(Qwen4SampledWindow::kSharpen),
                                             1.0e-4);
    const double inv_t = 1.0 / temp_eff;
    const double mx    = cands[0].logit;

    std::array<double, Qwen4SparseDist16::kCap> w{};
    double                                      z = 0.0;
    for (uint32_t i = 0u; i < valid; ++i) {
        w[i] = std::exp((cands[i].logit - mx) * inv_t);
        z += w[i];
    }
    if (!(z > 0.0) || !std::isfinite(z)) {
        out.count    = 1u;
        out.ids[0]   = cands[0].id;
        out.probs[0] = 1.0f;
        return out;
    }

    uint32_t keep_n = valid;
    if (top_p > 0.0f && top_p < 1.0f) {
        const double target = static_cast<double>(top_p) * z;
        double       acc    = 0.0;
        for (uint32_t i = 0u; i < valid; ++i) {
            acc += w[i];
            if (acc >= target) {
                keep_n = i + 1u;
                break;
            }
        }
    }
    if (min_p > 0.0f) {
        uint32_t kept = 0u;
        for (uint32_t i = 0u; i < keep_n; ++i) {
            if (w[i] >= static_cast<double>(min_p)) {
                cands[kept] = cands[i];
                w[kept]     = w[i];
                ++kept;
            }
        }
        keep_n = std::max<uint32_t>(kept, 1u);
    }

    double z2 = 0.0;
    for (uint32_t i = 0u; i < keep_n; ++i) z2 += w[i];
    if (!(z2 > 0.0) || !std::isfinite(z2)) {
        out.count    = 1u;
        out.ids[0]   = cands[0].id;
        out.probs[0] = 1.0f;
        return out;
    }
    out.count = keep_n;
    for (uint32_t i = 0u; i < keep_n; ++i) {
        out.ids[i]   = cands[i].id;
        out.probs[i] = static_cast<float>(w[i] / z2);
    }
    return out;
}

// Computes the exact target sampling distribution p(x) from full-vocab logits matching `Qwen4Graph::sample_row`.
// Populates `out_ids` and `out_probs` (same length, probabilities summing to 1.0).
inline void qwen4_target_dist_from_logits(std::span<const float> logits, const SamplingParams& p,
                                          std::vector<float>& work_logits, std::vector<int32_t>& out_ids,
                                          std::vector<double>& out_probs) {
    const uint32_t V = static_cast<uint32_t>(logits.size());
    out_ids.clear();
    out_probs.clear();
    if (V == 0u) return;

    work_logits.resize(V);
    for (uint32_t i = 0u; i < V; ++i) work_logits[i] = detail::sw_sane_logit(logits[i]);
    for (const auto& [tid, bias] : p.logit_bias) {
        if (tid >= 0 && static_cast<uint32_t>(tid) < V) work_logits[static_cast<uint32_t>(tid)] += bias;
    }

    auto argmax = [&]() -> int32_t {
        int32_t id = 0;
        for (uint32_t i = 1u; i < V; ++i) {
            if (work_logits[i] > work_logits[static_cast<uint32_t>(id)]) id = static_cast<int32_t>(i);
        }
        return id;
    };
    if (!(p.temperature > 0.0f)) {
        out_ids.push_back(argmax());
        out_probs.push_back(1.0);
        return;
    }

    const float* x = work_logits.data();
    auto         cmp = [x](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); };
    out_ids.resize(V);
    std::iota(out_ids.begin(), out_ids.end(), 0);
    uint32_t n      = V;
    bool     sorted = false;
    if (p.top_k > 0 && static_cast<uint32_t>(p.top_k) < n) {
        std::partial_sort(out_ids.begin(), out_ids.begin() + p.top_k, out_ids.end(), cmp);
        n      = static_cast<uint32_t>(p.top_k);
        sorted = true;
    }

    float mx = x[out_ids[0]];
    if (!sorted) {
        for (uint32_t i = 1u; i < n; ++i) mx = std::max(mx, x[out_ids[i]]);
    }
    if (std::isinf(mx) && mx < 0.0f) {
        out_ids.assign(1u, argmax());
        out_probs.assign(1u, 1.0);
        return;
    }

    const double inv_t = 1.0 / static_cast<double>(p.temperature);
    auto         wgt   = [&](int32_t id) { return std::exp(static_cast<double>(x[id] - mx) * inv_t); };
    double       z     = 0.0;
    for (uint32_t i = 0u; i < n; ++i) z += wgt(out_ids[i]);

    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        constexpr uint32_t kProbe = 512u;
        const double       target = static_cast<double>(p.top_p) * z;
        const uint32_t     probe  = sorted ? n : std::min(kProbe, n);
        if (!sorted) std::partial_sort(out_ids.begin(), out_ids.begin() + probe, out_ids.begin() + n, cmp);
        double   acc = 0.0;
        uint32_t cut = 0u;
        bool     hit = false;
        for (uint32_t i = 0u; i < probe; ++i) {
            acc += wgt(out_ids[i]);
            if (acc >= target) {
                cut = i + 1u;
                hit = true;
                break;
            }
        }
        if (!hit && probe < n) {
            std::sort(out_ids.begin() + probe, out_ids.begin() + n, cmp);
            for (uint32_t i = probe; i < n; ++i) {
                acc += wgt(out_ids[i]);
                if (acc >= target) {
                    cut = i + 1u;
                    hit = true;
                    break;
                }
            }
        }
        n = hit ? cut : n;
    }

    if (p.min_p > 0.0f) {
        uint32_t m = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            if (wgt(out_ids[i]) >= static_cast<double>(p.min_p)) out_ids[m++] = out_ids[i];
        }
        n = std::max<uint32_t>(m, 1u);
    }

    out_ids.resize(n);
    out_probs.resize(n);
    double z_final = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double wi = wgt(out_ids[i]);
        out_probs[i]    = wi;
        z_final += wi;
    }
    if (!(z_final > 0.0) || !std::isfinite(z_final)) {
        out_ids.assign(1u, argmax());
        out_probs.assign(1u, 1.0);
        return;
    }
    const double inv_z = 1.0 / z_final;
    for (uint32_t i = 0u; i < n; ++i) out_probs[i] *= inv_z;
}

// Samples directly from a normalized `(ids, probs)` target distribution.
inline int32_t qwen4_sample_from_dist(std::span<const int32_t> ids, std::span<const double> probs,
                                      uint64_t* rng_state) noexcept {
    if (ids.empty()) return 0;
    const double u   = detail::sw_uniform01(rng_state);
    double       acc = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        acc += probs[i];
        if (u < acc) return ids[i];
    }
    return ids.back();
}

// Exact speculative rejection step (Leviathan et al. 2023):
//   - Accepts `draft_tok` with probability `min(1, p(draft_tok) / q(draft_tok))`.
//   - On rejection, samples from the exact residual `norm(max(0, p(x) - q(x)))`.
// Guarantees the marginal emitted token distribution equals `p(x)` identically for ANY valid draft `q`.
inline void qwen4_rejection_verify_step(int32_t draft_tok, const Qwen4SparseDist16& q,
                                        std::span<const int32_t> target_ids, std::span<const double> target_probs,
                                        uint64_t* rng_state, bool* accepted_out, int32_t* out_tok) noexcept {
    double p_d = 0.0;
    for (size_t i = 0; i < target_ids.size(); ++i) {
        if (target_ids[i] == draft_tok) {
            p_d = target_probs[i];
            break;
        }
    }
    const double q_d = static_cast<double>(q.prob_of(draft_tok));
    const double u   = detail::sw_uniform01(rng_state);
    if (armature::cache::spec_accepts(p_d, q_d, u)) {
        *accepted_out = true;
        *out_tok      = draft_tok;
        return;
    }
    *accepted_out = false;
    double z_res  = 0.0;
    for (size_t i = 0; i < target_ids.size(); ++i) {
        const double diff = target_probs[i] - static_cast<double>(q.prob_of(target_ids[i]));
        if (diff > 0.0) z_res += diff;
    }
    if (!(z_res > 0.0) || !std::isfinite(z_res)) {
        *out_tok = qwen4_sample_from_dist(target_ids, target_probs, rng_state);
        return;
    }
    const double u2  = detail::sw_uniform01(rng_state) * z_res;
    double       acc = 0.0;
    int32_t      last_pos = target_ids.empty() ? 0 : target_ids.back();
    for (size_t i = 0; i < target_ids.size(); ++i) {
        const double diff = target_probs[i] - static_cast<double>(q.prob_of(target_ids[i]));
        if (diff > 0.0) {
            last_pos = target_ids[i];
            acc += diff;
            if (u2 < acc) {
                *out_tok = target_ids[i];
                return;
            }
        }
    }
    *out_tok = last_pos;
}

} // namespace magneto::qwen4
