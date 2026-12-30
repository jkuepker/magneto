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
inline std::atomic<int> g_q4_spec_gumbel_keyed_override{-1};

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

// MAGNETO_SPEC_GUMBEL_KEYED (opt-in default OFF = 0, "1" enables). Latched once per process; test override wins when >= 0.
inline bool qwen4_spec_gumbel_keyed_enabled() noexcept {
    const int ov = detail::g_q4_spec_gumbel_keyed_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() noexcept {
        const char* e = std::getenv("MAGNETO_SPEC_GUMBEL_KEYED");
        return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

inline void qwen4_set_spec_gumbel_keyed_override_for_test(int mode) noexcept {
    detail::g_q4_spec_gumbel_keyed_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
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

// ============================================================================
// Zero-Allocation TargetDistScratch & Keyed Gumbel-Max Coupling Helpers
// ============================================================================

inline constexpr float kQ4DFlashGumbelScale = 0.7f;

// Zero-allocation (after warmup of `scratch` and `out`) target categorical distribution builder.
// Uses `zero_top_p_keeps_one = false` so `top_p <= 0` means "disabled", matching `Qwen4Graph::sample_row`.
inline void qwen4_target_dist_into(std::span<const float> logits, const SamplingParams& p,
                                   armature::cache::TargetDistScratch& scratch,
                                   armature::cache::SparseDist& out) {
    armature::cache::build_target_dist_into(logits.data(), logits.size(), p, scratch, out,
                                            /*zero_top_p_keeps_one=*/false);
}

// Copies a top-16 draft distribution into an `armature::cache::SparseDist` (ascending unique ids, 0-alloc after warmup).
inline void qwen4_sparse16_to_armature(const Qwen4SparseDist16& src, armature::cache::SparseDist& dst) {
    dst.entries.clear();
    for (uint32_t i = 0u; i < src.count; ++i) {
        if (src.probs[i] > 0.0f && std::isfinite(src.probs[i])) {
            dst.entries.push_back(armature::cache::ProbEntry{src.ids[i], static_cast<double>(src.probs[i])});
        }
    }
    std::sort(dst.entries.begin(), dst.entries.end(),
              [](const armature::cache::ProbEntry& a, const armature::cache::ProbEntry& b) noexcept {
                  return a.id < b.id;
              });
}

// Exact target sample under keyed Gumbel-Max (`armature::cache::sample_dist_keyed`) using reusable scratch.
inline int32_t qwen4_sample_row_keyed(std::span<const float> logits, const SamplingParams& p,
                                      uint64_t seq_seed, uint64_t pos,
                                      armature::cache::TargetDistScratch& scratch,
                                      armature::cache::SparseDist& out_dist) {
    qwen4_target_dist_into(logits, p, scratch, out_dist);
    return armature::cache::sample_dist_keyed(out_dist, seq_seed, pos);
}

// Pure float-math SplitMix64 keyed Gumbel(0, 1) noise matching `core/kernels/sampler.hip` and
// `models/qwen4/kernels/qwen4_dflash.hip`: `u` is strictly in (0, 1) for all 64-bit hashes.
inline float qwen4_gumbel_keyed_f32(uint64_t pos_key, int32_t token_id) noexcept {
    const uint64_t h = armature::splitmix64_mix(pos_key ^ static_cast<uint64_t>(static_cast<uint32_t>(token_id)));
    const float    u = (static_cast<float>(h >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return -std::log(-std::log(u));
}

struct Qwen4GumbelPick {
    int32_t token_id = -1;
    float   conf     = 0.0f;
};

// Host twin of DFlash-2 keyed Gumbel-Max candidate scoring (`logit / T + 0.7f * g(key(seq_seed, pos), tok)`).
inline Qwen4GumbelPick qwen4_score_dflash_row_gumbel_keyed(const int32_t* ids, const float* logits, uint32_t n,
                                                           float temperature, uint64_t seq_seed, uint64_t pos,
                                                           float softcap, uint32_t vocab,
                                                           float gumbel_scale = kQ4DFlashGumbelScale) noexcept {
    Qwen4GumbelPick pick{};
    if (ids == nullptr || logits == nullptr || n == 0u) return pick;
    const uint32_t m        = std::min<uint32_t>(n, Qwen4SparseDist16::kCap);
    const bool     sampled  = (temperature > 0.0f);
    const float    inv_temp = sampled ? (1.0f / std::max(temperature, 1.0e-6f)) : 1.0f;
    const uint64_t pos_key  = sampled ? armature::cache::gumbel_pos_key(seq_seed, pos) : 0ULL;

    std::array<float, Qwen4SparseDist16::kCap>   scores{};
    std::array<int32_t, Qwen4SparseDist16::kCap> valid_ids{};
    uint32_t                                     valid   = 0u;
    float                                        best_sc = -std::numeric_limits<float>::infinity();
    int32_t                                      best_id = -1;

    for (uint32_t i = 0u; i < m; ++i) {
        const int32_t tok = ids[i];
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) continue;
        const float raw = static_cast<float>(detail::sw_apply_softcap(static_cast<double>(logits[i]), softcap));
        const float sc  = sampled ? (raw * inv_temp + gumbel_scale * qwen4_gumbel_keyed_f32(pos_key, tok)) : raw;
        scores[valid]    = sc;
        valid_ids[valid] = tok;
        ++valid;
        if (best_id < 0 || sc > best_sc || (sc == best_sc && tok < best_id)) {
            best_sc = sc;
            best_id = tok;
        }
    }
    if (valid == 0u) return pick;
    float sum_exp = 0.0f;
    for (uint32_t i = 0u; i < valid; ++i) sum_exp += std::exp(scores[i] - best_sc);
    pick.token_id = best_id;
    pick.conf     = (sum_exp > 0.0f && std::isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.0f;
    return pick;
}

// Explicit verification mode separating independent rejection sampling from compare-only coupled keyed Gumbel-Max.
enum class Qwen4SampledVerifyMode : uint8_t {
    Rejection   = 0,  // Default: independent q -> spec_reject_step
    GumbelKeyed = 1,  // Coupled keyed Gumbel-Max -> compare-only spec_verify_chain_keyed (NEVER spec_reject_step!)
};

inline constexpr Qwen4SampledVerifyMode qwen4_sampled_verify_mode_for_step(bool keyed_coupled) noexcept {
    return keyed_coupled ? Qwen4SampledVerifyMode::GumbelKeyed : Qwen4SampledVerifyMode::Rejection;
}

struct Qwen4SampledVerifyCounters {
    uint64_t keyed_verify_calls = 0;
    uint64_t reject_step_calls  = 0;
    uint64_t rows_fetched       = 0;
};

struct Qwen4SampledVerifyOut {
    uint32_t accepted = 0;
    uint32_t emitted  = 0;
};

// Shared lazy, zero-allocation (after buffer warmup) row-by-row verifier used by BOTH `Qwen4Engine`
// AND CPU unit/guardrail tests:
//   - Fetches logits lazily via `fetch_logits_row(row_idx, logits_buf)` and stops immediately on the
//     first mismatch/rejection (never builds unused tail target distributions).
//   - `GumbelKeyed` uses compare-only keyed Gumbel-Max (`sample_dist_keyed`, mathematically identical
//     to `spec_verify_chain_keyed`), NEVER calls `spec_reject_step` / `qwen4_rejection_verify_step`,
//     and NEVER touches `rng_state`.
//   - `Rejection` uses exact zero-bias rejection sampling (`qwen4_rejection_verify_step`) for independent `q`.
template <typename FetchLogitsFn>
inline Status qwen4_verify_sampled_rows(
    Qwen4SampledVerifyMode mode,
    uint32_t num_drafts,
    const int32_t* draft_tokens,
    const Qwen4SparseDist16* draft_qs,
    const SamplingParams& sp,
    uint64_t seq_seed,
    uint64_t pos0,
    uint64_t* rng_state,
    std::vector<float>& logits_buf,
    armature::cache::TargetDistScratch& target_scratch,
    armature::cache::SparseDist& target_dist,
    std::vector<float>& rej_work,
    std::vector<int32_t>& rej_ids,
    std::vector<double>& rej_probs,
    int32_t* out_tokens,
    uint32_t out_cap,
    FetchLogitsFn&& fetch_logits_row,
    Qwen4SampledVerifyOut* out,
    Qwen4SampledVerifyCounters* counters = nullptr) {
    if (out != nullptr) *out = Qwen4SampledVerifyOut{};
    uint32_t accepted = 0u;
    uint32_t n_emit   = 0u;

    if (mode == Qwen4SampledVerifyMode::GumbelKeyed) {
        bool mismatched = false;
        for (uint32_t j = 0u; j < num_drafts; ++j) {
            Status ls = fetch_logits_row(j, logits_buf);
            if (!ls.ok()) return ls;
            if (counters != nullptr) ++counters->rows_fetched;
            if (counters != nullptr) ++counters->keyed_verify_calls;
            const int32_t y = qwen4_sample_row_keyed(logits_buf, sp, seq_seed, pos0 + j, target_scratch, target_dist);
            if (n_emit < out_cap) out_tokens[n_emit++] = y;
            if (y >= 0 && draft_tokens != nullptr && y == draft_tokens[j]) {
                ++accepted;
            } else {
                mismatched = true;
                break;
            }
        }
        if (!mismatched) {
            Status ls = fetch_logits_row(num_drafts, logits_buf);
            if (!ls.ok()) return ls;
            if (counters != nullptr) ++counters->rows_fetched;
            if (counters != nullptr) ++counters->keyed_verify_calls;
            const int32_t bonus =
                qwen4_sample_row_keyed(logits_buf, sp, seq_seed, pos0 + num_drafts, target_scratch, target_dist);
            if (n_emit < out_cap) out_tokens[n_emit++] = bonus;
        }
        if (out != nullptr) {
            out->accepted = accepted;
            out->emitted  = n_emit;
        }
        return Status::Ok();
    }

    // Default `Rejection` mode: exact zero-bias rejection sampling for independent draft distributions `q`.
    bool rejected = false;
    for (uint32_t j = 0u; j < num_drafts; ++j) {
        Status ls = fetch_logits_row(j, logits_buf);
        if (!ls.ok()) return ls;
        if (counters != nullptr) ++counters->rows_fetched;
        if (counters != nullptr) ++counters->reject_step_calls;
        qwen4_target_dist_from_logits(logits_buf, sp, rej_work, rej_ids, rej_probs);
        bool    acc_j = false;
        int32_t tok_j = 0;
        qwen4_rejection_verify_step(draft_tokens[j], draft_qs[j], rej_ids, rej_probs, rng_state, &acc_j, &tok_j);
        if (n_emit < out_cap) out_tokens[n_emit++] = tok_j;
        if (acc_j) {
            ++accepted;
        } else {
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        Status ls = fetch_logits_row(num_drafts, logits_buf);
        if (!ls.ok()) return ls;
        if (counters != nullptr) ++counters->rows_fetched;
        qwen4_target_dist_from_logits(logits_buf, sp, rej_work, rej_ids, rej_probs);
        const int32_t bonus = qwen4_sample_from_dist(rej_ids, rej_probs, rng_state);
        if (n_emit < out_cap) out_tokens[n_emit++] = bonus;
    }
    if (out != nullptr) {
        out->accepted = accepted;
        out->emitted  = n_emit;
    }
    return Status::Ok();
}

// Guardrail-enforced chain verifier over pre-built `SparseDist`s (thin wrapper for offline chain tests).
inline armature::cache::KeyedVerifyResult qwen4_verify_sampled_chain(
    Qwen4SampledVerifyMode mode,
    const std::vector<int32_t>& draft_tokens,
    const std::vector<armature::cache::SparseDist>& draft_qs,
    const std::vector<armature::cache::SparseDist>& target_dists,
    uint64_t seq_seed,
    uint64_t pos0,
    uint64_t* rng_state,
    Qwen4SampledVerifyCounters* counters = nullptr) {
    if (mode == Qwen4SampledVerifyMode::GumbelKeyed) {
        if (counters != nullptr) ++counters->keyed_verify_calls;
        return armature::cache::spec_verify_chain_keyed(draft_tokens, target_dists, seq_seed, pos0);
    }

    armature::cache::KeyedVerifyResult res;
    if (target_dists.empty()) return res;
    const size_t n_check = std::min({draft_tokens.size(), draft_qs.size(), target_dists.size()});
    res.emitted.reserve(std::min(draft_tokens.size() + 1u, target_dists.size()));
    bool rejected = false;
    for (size_t i = 0; i < n_check; ++i) {
        int32_t tok_i = -1;
        if (counters != nullptr) ++counters->reject_step_calls;
        const bool acc = armature::cache::spec_reject_step(target_dists[i], draft_qs[i], draft_tokens[i], rng_state, &tok_i);
        res.emitted.push_back(tok_i);
        if (acc) {
            ++res.accepted;
        } else {
            rejected = true;
            break;
        }
    }
    if (!rejected && n_check == draft_tokens.size() && target_dists.size() > draft_tokens.size()) {
        res.emitted.push_back(armature::cache::sample_dist(target_dists[draft_tokens.size()], rng_state));
    }
    res.committed = static_cast<uint32_t>(res.emitted.size());
    return res;
}

} // namespace magneto::qwen4
