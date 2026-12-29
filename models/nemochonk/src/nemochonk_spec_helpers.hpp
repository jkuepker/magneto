#pragma once

// models/nemochonk/src/nemochonk_spec_helpers.hpp — Pure C++20 speculative decoding, prefix-boundary,
// and host-embedding helpers for NemoChonk (zero HIP headers):
//   1. `NcContextCopy`: exact 8-gram sliding-index context copy drafter (GRAM=8, MATCH=16, MATCH_AFTER_MISS=24,
//      SHORTEST=4, REACH=65536).
//   2. `NcSampledWindow`: dynamic per-position window selector for T > 0 speculative decoding (AHEAD=0.8,
//      SHARPEN=0.85, bucketed online acceptance calibration + round-cost model).
//   3. Exact sparse distribution builder + exact speculative rejection sampling (`min(1, p/q)` with exact residual
//      `norm(max(0, p - q))`), bit-compatible with `NemoChonkGraph::sample_row`.
//   4. `detect_tekken_system_end`: Tekken v15 leading `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]` + optional
//      `[AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS]` prefix boundary detection (`kSystemCheckpointMinTokens = 1024`).
//   5. `nc_gather_host_embed_rows`: host-RAM BF16 embedding row gather (`MAGNETO_NC_EMBED_HOST=1`).

#include "nemochonk/constants.hpp"

#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include "armature/tokenizer.hpp" // compute_think_guard_bias

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto::nemochonk {

// =========================================================================================================
// 1. ContextCopy — proposals copied from prompt / generated context (skips MTP drafter on match)
// =========================================================================================================
class NcContextCopy {
public:
    static constexpr uint32_t kGram           = 8u;
    static constexpr uint32_t kMatch          = 16u;
    static constexpr uint32_t kMatchAfterMiss = 24u;
    static constexpr uint32_t kShortest       = 4u;
    static constexpr uint32_t kReach          = 65536u;

    explicit NcContextCopy(std::span<const int32_t> ids = {}, uint32_t shortest = kShortest)
        : shortest_(std::max<uint32_t>(1u, shortest)) {
        const size_t start = ids.size() > kReach ? ids.size() - kReach : 0u;
        const size_t n     = ids.size() - start;
        tokens_.reserve(n + 256u);
        tokens_.assign(ids.begin() + std::ptrdiff_t(start), ids.end());
        index_.reserve(n / kGram + 64u);
        for (uint32_t stop = kGram; stop <= uint32_t(tokens_.size()); stop += kGram) {
            index_at(stop);
        }
    }

    void push(int32_t id) {
        tokens_.push_back(id);
        const uint32_t sz = uint32_t(tokens_.size());
        if (sz % kGram == 0u) index_at(sz);
    }

    // Proposes up to `limit` continuation tokens if a repeat of `match_` tokens exists with >= `shortest_` tokens.
    std::vector<int32_t> propose(uint32_t limit) const {
        const uint32_t sz = uint32_t(tokens_.size());
        if (limit < shortest_ || sz < match_) return {};
        for (uint32_t shift = 0; shift < kGram; ++shift) {
            if (sz < shift + kGram) break;
            const uint32_t stop = sz - shift;
            const auto     it   = index_.find(gram_at(stop));
            if (it == index_.end()) continue;
            uint32_t source = it->second;
            // At shift == 0 the index holds the end of the text itself; fall back to the previous occurrence.
            if (source == stop) source = previous_;
            if (source == 0u) continue;
            const uint32_t from = source + shift;
            if (from >= sz || !matches(from)) continue;
            const uint32_t count = std::min<uint32_t>(limit, sz - from);
            if (count >= shortest_) {
                return std::vector<int32_t>(tokens_.begin() + std::ptrdiff_t(from),
                                            tokens_.begin() + std::ptrdiff_t(from + count));
            }
        }
        return {};
    }

    void observe(uint32_t accepted) noexcept {
        match_ = accepted < shortest_ ? kMatchAfterMiss : kMatch;
    }

    uint32_t current_match_len() const noexcept { return match_; }
    uint32_t size() const noexcept { return uint32_t(tokens_.size()); }

private:
    struct GramKey {
        std::array<int32_t, kGram> v{};
        bool operator==(const GramKey& o) const noexcept { return v == o.v; }
    };
    struct GramHash {
        size_t operator()(const GramKey& k) const noexcept {
            uint64_t h = 0x9E3779B97F4A7C15ULL;
            for (size_t i = 0; i < kGram; i += 2) {
                uint64_t w = 0;
                std::memcpy(&w, k.v.data() + i, sizeof(uint64_t));
                w ^= w >> 30;
                w *= 0xBF58476D1CE4E5B9ULL;
                h ^= w + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            }
            return size_t(h);
        }
    };

    GramKey gram_at(uint32_t stop) const noexcept {
        GramKey k;
        std::memcpy(k.v.data(), tokens_.data() + (stop - kGram), sizeof(k.v));
        return k;
    }

    void index_at(uint32_t stop) {
        const GramKey key = gram_at(stop);
        const auto    it  = index_.find(key);
        previous_         = (it == index_.end()) ? 0u : it->second;
        index_[key]       = stop;
    }

    bool matches(uint32_t from) const noexcept {
        const uint32_t sz = uint32_t(tokens_.size());
        if (from < match_ || sz < match_) return false;
        return std::memcmp(tokens_.data() + (from - match_), tokens_.data() + (sz - match_),
                           size_t(match_) * sizeof(int32_t)) == 0;
    }

    std::vector<int32_t>                        tokens_;
    std::unordered_map<GramKey, uint32_t, GramHash> index_;
    uint32_t                                    previous_ = 0u;
    uint32_t                                    match_    = kMatch;
    uint32_t                                    shortest_ = kShortest;
};

// =========================================================================================================
// 2. SampledWindow — dynamic per-position speculation depth selector for T > 0 decoding
// =========================================================================================================
class NcSampledWindow {
public:
    static constexpr double   kAhead        = 0.8;  // confidence assumed for proposals not reached yet
    static constexpr double   kSharpen      = 0.85; // draft temperature relative to target's
    static constexpr uint32_t kNumBuckets   = 10u;
    static constexpr uint32_t kMaxSupported = 7u;

    explicit NcSampledWindow(uint32_t max_drafts = kMaxSupported)
        : max_drafts_(std::clamp<uint32_t>(max_drafts, 1u, kMaxSupported)) {
        selected_.reserve(max_drafts_);
    }

    void start() noexcept {
        survival_ = 1.0;
        expected_ = 1.0;
        selected_.clear();
    }

    // Decides whether to draw one more proposal given ONLY the untempered max probability `p` of the draft
    // logits (independent of the sampled draft token, preserving unbiased rejection sampling).
    bool draw(double p) {
        const uint32_t i = uint32_t(selected_.size());
        if (i >= max_drafts_) return false;
        const double p_clamped = std::clamp(p, 0.0, 1.0);
        const double hit       = keep(p_clamped);
        double       survival  = survival_;
        double       expected  = expected_;
        double       best      = 0.0;
        for (uint32_t m = i; m < max_drafts_; ++m) {
            survival *= (m == i) ? hit : kAhead;
            expected += survival;
            best = std::max(best, expected / relative(m + 1u));
        }
        if (best <= expected_ / relative(i)) return false;
        survival_ *= hit;
        expected_ += survival_;
        selected_.push_back(p_clamped);
        return true;
    }

    void observe(uint32_t accepted, double elapsed_s) noexcept {
        const uint32_t n = uint32_t(selected_.size());
        const uint32_t a = std::min(accepted, n);
        for (uint32_t j = 0; j < a; ++j) {
            const uint32_t b = bucket(selected_[j]);
            hits_[b] += 1.0;
            seen_[b] += 1.0;
        }
        if (a < n) {
            const uint32_t b = bucket(selected_[a]);
            seen_[b] += 1.0;
        }
        if (elapsed_s > 0.0 && n <= kMaxSupported) {
            if (cost_[n] <= 0.0) {
                cost_[n] = elapsed_s;
            } else {
                cost_[n] = 0.8 * cost_[n] + 0.2 * elapsed_s;
            }
            if (cost_[0] > 0.0) {
                unit_ = cost_[0];
            } else {
                const double est = elapsed_s / default_relative(n);
                unit_            = (unit_ <= 0.0) ? est : (0.8 * unit_ + 0.2 * est);
            }
        }
    }

    double keep(double p) const noexcept {
        const double   pc = std::clamp(p, 0.0, 1.0);
        const uint32_t b  = bucket(pc);
        return (hits_[b] + 6.0 * std::pow(pc, 1.4)) / (seen_[b] + 6.0);
    }

    uint32_t selected_count() const noexcept { return uint32_t(selected_.size()); }
    uint32_t max_drafts() const noexcept { return max_drafts_; }

private:
    static uint32_t bucket(double p) noexcept {
        const int idx = int(p * double(kNumBuckets));
        return uint32_t(std::clamp(idx, 0, int(kNumBuckets) - 1));
    }

    static double default_relative(uint32_t n) noexcept {
        // Prior relative round cost for 0..7 drafts (1-token decode = 1.0); online EMA replaces per-n cost.
        static constexpr std::array<double, kMaxSupported + 1u> kRel = {
            1.00, 1.08, 1.16, 1.24, 1.32, 1.40, 1.48, 1.56};
        return kRel[std::min(n, kMaxSupported)];
    }

    double cost(uint32_t n) const noexcept {
        const uint32_t idx = std::min(n, kMaxSupported);
        return cost_[idx] > 0.0 ? cost_[idx] : unit_ * default_relative(idx);
    }

    double relative(uint32_t n) const noexcept {
        return unit_ > 0.0 ? cost(n) : default_relative(n);
    }

    uint32_t                                    max_drafts_ = kMaxSupported;
    double                                      survival_   = 1.0;
    double                                      expected_   = 1.0;
    std::vector<double>                         selected_;
    std::array<double, kNumBuckets>             hits_{};
    std::array<double, kNumBuckets>             seen_{};
    std::array<double, kMaxSupported + 1u>      cost_{};
    double                                      unit_ = 0.0;
};

// =========================================================================================================
// 3. Exact sparse distributions + unbiased speculative rejection sampling
// =========================================================================================================
struct NcProbEntry {
    int32_t id   = 0;
    double  prob = 0.0;
};

struct NcSparseDist {
    std::vector<NcProbEntry> entries; // sorted by `id` ascending; positive probs summing to 1.0

    static NcSparseDist deterministic(int32_t token_id) {
        NcSparseDist d;
        d.entries.push_back(NcProbEntry{token_id, 1.0});
        return d;
    }

    double prob_of(int32_t id) const noexcept {
        const auto it = std::lower_bound(entries.begin(), entries.end(), id,
                                         [](const NcProbEntry& e, int32_t v) { return e.id < v; });
        return (it != entries.end() && it->id == id) ? it->prob : 0.0;
    }
};

inline double nc_splitmix_uniform(uint64_t* rng_state) noexcept {
    uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z          = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

inline float nc_sane_logit(float v) noexcept {
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

// Untempered max softmax probability: max_v softmax(logits)[v].
inline double nc_untempered_max_prob(std::span<const float> logits) noexcept {
    if (logits.empty()) return 0.0;
    float mx = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        const float s = nc_sane_logit(v);
        if (s > mx) mx = s;
    }
    if (!std::isfinite(mx)) return 0.0;
    double sum = 0.0;
    for (float v : logits) {
        const double diff = double(nc_sane_logit(v)) - double(mx);
        if (diff >= -45.0) sum += std::exp(diff);
    }
    return sum > 0.0 ? std::clamp(1.0 / sum, 0.0, 1.0) : 0.0;
}

// Exact target/draft categorical distribution matching `NemoChonkGraph::sample_row` (temperature, top_k, min_p, top_p).
// Uses a mathematically exact logit-window pre-filter so typical V=262K vocabularies sort only the active nucleus.
inline NcSparseDist nc_build_dist(std::span<const float> logits, float temperature, int32_t top_k, float top_p,
                                  float min_p) {
    NcSparseDist out;
    const size_t V = logits.size();
    if (V == 0u) return out;

    float   mx      = -std::numeric_limits<float>::infinity();
    int32_t argmax  = 0;
    bool    any_set = false;
    for (size_t i = 0; i < V; ++i) {
        const float v = nc_sane_logit(logits[i]);
        if (!any_set || v > mx) {
            mx      = v;
            argmax  = int32_t(i);
            any_set = true;
        }
    }
    if (!(temperature > 0.0f) || !std::isfinite(mx)) {
        return NcSparseDist::deterministic(argmax);
    }

    const double inv_t = 1.0 / double(temperature);
    const double mx_s  = double(mx) * inv_t;

    auto cmp_desc = [&](int32_t a, int32_t b) {
        const float va = nc_sane_logit(logits[size_t(a)]), vb = nc_sane_logit(logits[size_t(b)]);
        return va > vb || (va == vb && a < b);
    };

    // Fast exact pre-filter: collect all tokens with scaled logit >= mx_s - kWindow.
    // Every excluded token has strictly smaller logit than every included token.
    constexpr double kWindow = 18.0;
    const double     cutoff  = mx_s - kWindow;

    std::vector<int32_t> idx;
    uint32_t             n = uint32_t(V);
    if (top_k > 0) n = std::min<uint32_t>(n, uint32_t(top_k));

    double full_sum = 0.0;
    if (top_k <= 0) {
        idx.reserve(512u);
        for (size_t i = 0; i < V; ++i) {
            const double d = double(nc_sane_logit(logits[i])) * inv_t - mx_s;
            if (d >= -45.0) full_sum += std::exp(d);
            if (d >= -kWindow) idx.push_back(int32_t(i));
        }
        if (!(full_sum > 0.0)) return NcSparseDist::deterministic(argmax);
        // Verify whether the pre-filtered set contains the entire required nucleus.
        double cands_mass = 0.0;
        for (int32_t id : idx) {
            cands_mass += std::exp(double(nc_sane_logit(logits[size_t(id)])) * inv_t - mx_s);
        }
        const bool min_p_covered = (min_p > 0.0f) && (std::log(double(min_p)) >= -kWindow);
        const bool top_p_covered = (top_p < 1.0f) && (cands_mass / full_sum >= double(top_p));
        if (top_p_covered || min_p_covered) {
            std::sort(idx.begin(), idx.end(), cmp_desc);
            const uint32_t       cn = uint32_t(idx.size());
            std::vector<double>  pr(cn);
            for (uint32_t i = 0; i < cn; ++i) {
                pr[i] = std::exp(double(nc_sane_logit(logits[size_t(idx[i])])) * inv_t - mx_s) / full_sum;
            }
            uint32_t keep = cn;
            if (min_p > 0.0f) {
                const double thr = double(min_p) * pr[0];
                keep             = 1u;
                while (keep < cn && pr[keep] >= thr) ++keep;
            }
            if (top_p < 1.0f) {
                double   c = 0.0;
                uint32_t m = 0u;
                while (m < keep) {
                    c += pr[m++];
                    if (c >= double(top_p)) break;
                }
                keep = std::max<uint32_t>(1u, m);
            }
            double tot = 0.0;
            for (uint32_t i = 0; i < keep; ++i) tot += pr[i];
            if (!(tot > 0.0)) return NcSparseDist::deterministic(idx[0]);
            out.entries.reserve(keep);
            for (uint32_t i = 0; i < keep; ++i) {
                const double p = pr[i] / tot;
                if (p > 0.0) out.entries.push_back(NcProbEntry{idx[i], p});
            }
            std::sort(out.entries.begin(), out.entries.end(),
                      [](const NcProbEntry& a, const NcProbEntry& b) { return a.id < b.id; });
            return out;
        }
        // Full vocabulary (e.g. top_p == 1.0 && min_p == 0.0): no sort needed when no truncation applies!
        if (top_p >= 1.0f && min_p <= 0.0f) {
            out.entries.reserve(V);
            for (size_t i = 0; i < V; ++i) {
                const double d = double(nc_sane_logit(logits[i])) * inv_t - mx_s;
                if (d >= -45.0) {
                    const double p = std::exp(d) / full_sum;
                    if (p > 0.0) out.entries.push_back(NcProbEntry{int32_t(i), p});
                }
            }
            if (out.entries.empty()) return NcSparseDist::deterministic(argmax);
            return out;
        }
    } else {
        idx.reserve(std::min<size_t>(V, size_t(n) * 4u + 64u));
        for (size_t i = 0; i < V; ++i) {
            if (double(nc_sane_logit(logits[i])) * inv_t >= cutoff) idx.push_back(int32_t(i));
        }
    }

    // General exact path (top_k satisfied by idx, or fallback to full V).
    if (idx.size() < n) {
        idx.resize(V);
        std::iota(idx.begin(), idx.end(), 0);
    }
    std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(n), idx.end(), cmp_desc);

    std::vector<double> pr(n);
    double              sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        pr[i] = std::exp(double(nc_sane_logit(logits[size_t(idx[i])])) * inv_t - mx_s);
        sum += pr[i];
    }
    if (!(sum > 0.0)) return NcSparseDist::deterministic(idx[0]);
    for (double& v : pr) v /= sum;

    uint32_t keep = n;
    if (min_p > 0.0f) {
        const double thr = double(min_p) * pr[0];
        keep             = 1u;
        while (keep < n && pr[keep] >= thr) ++keep;
    }
    if (top_p < 1.0f) {
        double   c = 0.0;
        uint32_t m = 0u;
        while (m < keep) {
            c += pr[m++];
            if (c >= double(top_p)) break;
        }
        keep = std::max<uint32_t>(1u, m);
    }
    double tot = 0.0;
    for (uint32_t i = 0; i < keep; ++i) tot += pr[i];
    if (!(tot > 0.0)) return NcSparseDist::deterministic(idx[0]);

    out.entries.reserve(keep);
    for (uint32_t i = 0; i < keep; ++i) {
        const double p = pr[i] / tot;
        if (p > 0.0) out.entries.push_back(NcProbEntry{idx[i], p});
    }
    std::sort(out.entries.begin(), out.entries.end(),
              [](const NcProbEntry& a, const NcProbEntry& b) { return a.id < b.id; });
    return out;
}

inline NcSparseDist nc_build_target_dist(std::span<const float> logits, const SamplingParams& sp) {
    return nc_build_dist(logits, sp.temperature, sp.top_k, sp.top_p, sp.min_p);
}

inline NcSparseDist nc_build_draft_nucleus(std::span<const float> logits, const SamplingParams& sp) {
    const float draft_temp = sp.temperature * float(NcSampledWindow::kSharpen);
    return nc_build_dist(logits, draft_temp, sp.top_k, sp.top_p, 0.0f);
}

inline int32_t nc_sample_dist(const NcSparseDist& d, uint64_t* rng_state) noexcept {
    if (d.entries.empty()) return 0;
    double tot = 0.0;
    for (const NcProbEntry& e : d.entries) tot += e.prob;
    const double u = nc_splitmix_uniform(rng_state) * tot;
    double       c = 0.0;
    for (const NcProbEntry& e : d.entries) {
        c += e.prob;
        if (u < c) return e.id;
    }
    return d.entries.back().id;
}

// Single-position exact speculative rejection sampling step:
//   - Accepts `draft_tok` with probability min(1, p(draft_tok) / q(draft_tok)) -> returns true, *out_tok = draft_tok.
//   - On rejection -> samples *out_tok from exact residual norm(max(0, p - q)), returns false.
inline bool nc_spec_reject_step(const NcSparseDist& p, const NcSparseDist& q, int32_t draft_tok,
                                uint64_t* rng_state, int32_t* out_tok) noexcept {
    const double pv = p.prob_of(draft_tok);
    const double qv = q.prob_of(draft_tok);
    const double u  = nc_splitmix_uniform(rng_state);
    if (qv > 0.0 && (pv >= qv || u * qv < pv)) {
        *out_tok = draft_tok;
        return true;
    }
    // Sample from exact residual r(v) = max(0, p(v) - q(v)) / Z via two-pointer merge over sorted ids.
    double z  = 0.0;
    size_t qi = 0;
    for (const NcProbEntry& pe : p.entries) {
        while (qi < q.entries.size() && q.entries[qi].id < pe.id) ++qi;
        const double q_at = (qi < q.entries.size() && q.entries[qi].id == pe.id) ? q.entries[qi].prob : 0.0;
        if (pe.prob > q_at) z += (pe.prob - q_at);
    }
    if (!(z > 0.0)) {
        *out_tok = nc_sample_dist(p, rng_state);
        return false;
    }
    const double u_res = nc_splitmix_uniform(rng_state) * z;
    double       acc   = 0.0;
    int32_t      last  = p.entries.back().id;
    qi                 = 0;
    for (const NcProbEntry& pe : p.entries) {
        while (qi < q.entries.size() && q.entries[qi].id < pe.id) ++qi;
        const double q_at = (qi < q.entries.size() && q.entries[qi].id == pe.id) ? q.entries[qi].prob : 0.0;
        if (pe.prob > q_at) {
            last = pe.id;
            acc += (pe.prob - q_at);
            if (u_res < acc) {
                *out_tok = pe.id;
                return false;
            }
        }
    }
    *out_tok = last;
    return false;
}

// =========================================================================================================
// 4. Tekken v15 system-message prefix checkpoint boundary detection
// =========================================================================================================
inline constexpr uint32_t kSystemCheckpointMinTokens = 1024u;

// Returns the exclusive end token index of the leading Tekken v15 system prompt(s) plus any immediately following
// `[AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS]` block:
//   [<s>]? ([SYSTEM_PROMPT] ... [/SYSTEM_PROMPT])+ ([AVAILABLE_TOOLS] ... [/AVAILABLE_TOOLS])?
// Also detects a leading `[AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS]` immediately after `<s>` without a system prompt.
// Returns 0 if no closed leading system / tools block is present.
inline uint32_t detect_tekken_system_end(std::span<const int32_t> tokens) noexcept {
    size_t pos = 0;
    if (pos < tokens.size() && tokens[pos] == kTokBos) ++pos;
    size_t end = 0;
    while (pos < tokens.size() && tokens[pos] == kTokSystemPrompt) {
        size_t j = pos + 1;
        while (j < tokens.size() && tokens[j] != kTokSystemPromptEnd) ++j;
        if (j >= tokens.size()) return uint32_t(end);
        pos = j + 1;
        end = pos;
    }
    if (pos < tokens.size() && tokens[pos] == kTokAvailableTools) {
        size_t j = pos + 1;
        while (j < tokens.size() && tokens[j] != kTokAvailableToolsEnd) ++j;
        if (j < tokens.size()) {
            pos = j + 1;
            end = pos;
        }
    }
    return uint32_t(end);
}

// =========================================================================================================
// 5. Host-RAM BF16 embedding row gather (MAGNETO_NC_EMBED_HOST=1)
// =========================================================================================================
inline Status nc_gather_host_embed_rows(std::span<const int32_t> ids, const uint16_t* table,
                                        uint32_t vocab_size, uint32_t dim, uint16_t* dst) noexcept {
    if (ids.empty()) return Status::Ok();
    if (table == nullptr || dst == nullptr || dim == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_gather_host_embed_rows: null table/dst or zero dim");
    }
    const size_t row_bytes = size_t(dim) * sizeof(uint16_t);
    for (size_t t = 0; t < ids.size(); ++t) {
        const int32_t id      = ids[t];
        uint16_t*     row_dst = dst + t * size_t(dim);
        if (id >= 0 && uint32_t(id) < vocab_size) {
            std::memcpy(row_dst, table + size_t(id) * size_t(dim), row_bytes);
        } else {
            std::memset(row_dst, 0, row_bytes);
        }
    }
    return Status::Ok();
}

// =========================================================================================================
// 6. Speculative Prefix Early-Rejection lm_head seed population & CPU sharded reference model
// =========================================================================================================
inline constexpr uint32_t kNcSpecEarlyRejectSeeds = 64u;

// Populates `out_seeds` (typically 64 entries) with unique global vocab IDs in `[0, vocab_size)` prioritized by:
//   1. Draft tokens `verify_tokens[1 .. R - 1]` and anchor `verify_tokens[0]`
//   2. Recent prompt/output tokens (newest first)
//   3. High-frequency Tekken v15 control, ASCII single-byte (`1000 + byte`), and top BPE merge tokens (`1256..`)
//   4. Lowest valid token IDs `0, 1, 2, ...`
// Unused trailing slots (when `vocab_size < out_seeds.size()`) are padded with `-1`. Returns unique seed count.
inline uint32_t nc_populate_early_reject_seeds(std::span<const int32_t> verify_tokens,
                                               std::span<const int32_t> recent_tokens, uint32_t vocab_size,
                                               std::span<int32_t> out_seeds) noexcept {
    if (out_seeds.empty()) return 0u;
    if (vocab_size == 0u) {
        std::fill(out_seeds.begin(), out_seeds.end(), -1);
        return 0u;
    }
    const size_t cap   = out_seeds.size();
    size_t       count = 0u;
    auto push_unique   = [&](int32_t id) noexcept {
        if (count >= cap || id < 0 || static_cast<uint32_t>(id) >= vocab_size) return;
        for (size_t i = 0; i < count; ++i) {
            if (out_seeds[i] == id) return;
        }
        out_seeds[count++] = id;
    };

    // 1. Draft tokens first, then anchor.
    for (size_t i = 1; i < verify_tokens.size() && count < cap; ++i) push_unique(verify_tokens[i]);
    if (!verify_tokens.empty() && count < cap) push_unique(verify_tokens[0]);

    // 2. Recent prompt / output context tokens (most recent first).
    for (size_t i = recent_tokens.size(); i > 0u && count < cap; --i) push_unique(recent_tokens[i - 1u]);

    // 3. High-frequency Tekken v15 control + ASCII single-byte + common BPE merge tokens.
    static constexpr std::array<int32_t, 52> kCommonTekkenIds = {
        kTokEos,       kTokToolCalls, 32 /* [ARGS] */, 35 /* [THINK] */, 36 /* [/THINK] */, kTokInstEnd,
        1010 /* \n */, 1032 /* ' ' */, 1009 /* \t */, 1046 /* . */, 1044 /* , */, 1058 /* : */,
        1059 /* ; */,  1034 /* " */,   1039 /* ' */,  1040 /* ( */, 1041 /* ) */, 1091 /* [ */,
        1093 /* ] */,  1123 /* { */,   1125 /* } */,  1045 /* - */, 1095 /* _ */, 1047 /* / */,
        1061 /* = */,  1048 /* 0 */,   1049 /* 1 */,  1050 /* 2 */, 1051 /* 3 */, 1052 /* 4 */,
        1053 /* 5 */,  1054 /* 6 */,   1055 /* 7 */,  1056 /* 8 */, 1057 /* 9 */, 1101 /* e */,
        1116 /* t */,  1097 /* a */,   1111 /* o */,  1105 /* i */, 1110 /* n */, 1115 /* s */,
        1114 /* r */,  1256,           1257,          1258,         1259,         1260,
        1261,          1262,           1263,          1264,
    };
    for (int32_t id : kCommonTekkenIds) {
        if (count >= cap) break;
        push_unique(id);
    }

    // 4. Lowest valid vocabulary IDs.
    for (uint32_t id = 0u; id < vocab_size && count < cap; ++id) push_unique(static_cast<int32_t>(id));

    for (size_t i = count; i < cap; ++i) out_seeds[i] = -1;
    return static_cast<uint32_t>(count);
}

// Per-rank 4-row Early-Reject summary matching the 64 B (`uint4[4]`) device wire layout of
// `k_nc_lmhead_early_reject_seed` and `k_nc_p2p_early_reject`.
struct NcEarlyRejectRowSummary {
    uint32_t best_seed_gid = 0xFFFFFFFFu;
    float    best_seed_val = -std::numeric_limits<float>::infinity();
    uint32_t draft_gid     = 0xFFFFFFFFu;
    float    draft_val     = -std::numeric_limits<float>::infinity();
};

inline bool nc_early_reject_better(float v, uint32_t gid, float bv, uint32_t bgid) noexcept {
    if (gid == 0xFFFFFFFFu) return false;
    if (bgid == 0xFFFFFFFFu) return true;
    return v > bv || (v == bv && gid < bgid);
}

// Evaluates one TP shard `[vocab_begin, vocab_begin + V_local)` over `R = 1 + K_drafts` rows (`1 <= R <= 4`),
// matching `k_nc_lmhead_early_reject_seed` bit-for-bit given exact row-logit accessor `logit_at(m, global_id)`.
template <class LogitFn>
inline std::array<NcEarlyRejectRowSummary, 4> nc_eval_early_reject_shard(
    uint32_t R, uint32_t vocab_begin, uint32_t V_local, std::span<const int32_t> draft_ids,
    std::span<const int32_t> seed_ids, LogitFn&& logit_at) {
    std::array<NcEarlyRejectRowSummary, 4> out{};
    if (R <= 1u) return out;
    const uint32_t K_drafts = std::min<uint32_t>(R - 1u, 3u);
    auto consider_seed      = [&](uint32_t m, uint32_t gid) {
        const float v = nc_sane_logit(logit_at(m, gid));
        if (nc_early_reject_better(v, gid, out[m].best_seed_val, out[m].best_seed_gid)) {
            out[m].best_seed_val = v;
            out[m].best_seed_gid = gid;
        }
    };
    for (int32_t raw : seed_ids) {
        if (raw < 0) continue;
        const uint32_t gid = static_cast<uint32_t>(raw);
        if (gid < vocab_begin || gid >= vocab_begin + V_local) continue;
        for (uint32_t m = 0; m < K_drafts; ++m) consider_seed(m, gid);
    }
    for (uint32_t dm = 0; dm < K_drafts && dm < draft_ids.size(); ++dm) {
        const int32_t raw = draft_ids[dm];
        if (raw < 0) continue;
        const uint32_t gid = static_cast<uint32_t>(raw);
        if (gid < vocab_begin || gid >= vocab_begin + V_local) continue;
        for (uint32_t m = 0; m < K_drafts; ++m) consider_seed(m, gid);
        out[dm].draft_gid = gid;
        out[dm].draft_val = nc_sane_logit(logit_at(dm, gid));
    }
    return out;
}

// Combines 1 or 2 shard summaries into `active_rows = m_first_reject + 1` (`1 <= active_rows <= R`),
// matching `k_nc_lmhead_early_reject_seed` (TP=1) and `k_nc_p2p_early_reject` (TP=2) bit-for-bit.
inline uint32_t nc_combine_early_reject_active_rows(
    uint32_t R, std::span<const std::array<NcEarlyRejectRowSummary, 4>> shards) noexcept {
    if (R <= 1u) return 1u;
    const uint32_t K_drafts = std::min<uint32_t>(R - 1u, 3u);
    for (uint32_t m = 0; m < K_drafts; ++m) {
        uint32_t gbi = 0xFFFFFFFFu;
        float    gbv = -std::numeric_limits<float>::infinity();
        uint32_t gdi = 0xFFFFFFFFu;
        float    gdv = -std::numeric_limits<float>::infinity();
        for (const auto& sh : shards) {
            const NcEarlyRejectRowSummary& r = sh[m];
            const float                    sv = nc_sane_logit(r.best_seed_val);
            if (r.best_seed_gid != 0xFFFFFFFFu && nc_early_reject_better(sv, r.best_seed_gid, gbv, gbi)) {
                gbi = r.best_seed_gid;
                gbv = sv;
            }
            if (gdi == 0xFFFFFFFFu && r.draft_gid != 0xFFFFFFFFu) {
                gdi = r.draft_gid;
                gdv = nc_sane_logit(r.draft_val);
            }
        }
        const bool better = (gbi != 0xFFFFFFFFu && gbi != gdi) && nc_early_reject_better(gbv, gbi, gdv, gdi);
        if (gdi == 0xFFFFFFFFu || better) return m + 1u;
    }
    return K_drafts + 1u;
}

// =========================================================================================================
// 6. Think guard — soft-landing `[/THINK]` bias for requests with an explicit `thinking_budget`
// =========================================================================================================
// Tracks the reasoning tokens of one request. The bias depends only on the tokens accepted so far, so applying it on
// one-token decoding and cutting a speculative prefix before the first row that needs it (`cut`) yields the same
// greedy token stream with and without speculation.
struct NcThinkGuard {
    int32_t  open_id    = -1; // [THINK]
    int32_t  close_id   = -1; // [/THINK]
    uint32_t budget     = 0;
    uint32_t max_tokens = 0;
    uint32_t used       = 0;  // reasoning tokens so far (all blocks of this request)
    bool     enabled    = false;
    bool     in_think   = false;

    // Enables the guard; a prompt whose last think control token is `[THINK]` starts inside reasoning.
    void start(int32_t open, int32_t close, uint32_t thinking_budget, uint32_t max_new,
               std::span<const int32_t> prompt) noexcept {
        *this      = NcThinkGuard{};
        open_id    = open;
        close_id   = close;
        budget     = thinking_budget;
        max_tokens = max_new;
        enabled    = open >= 0 && close >= 0;
        for (size_t i = prompt.size(); enabled && i-- > 0u;) {
            if (prompt[i] == close_id) break;
            if (prompt[i] == open_id) {
                in_think = true;
                used     = uint32_t(prompt.size() - 1u - i);
                break;
            }
        }
    }

    void observe(int32_t tok) noexcept {
        if (!enabled) return;
        if (in_think) {
            if (tok == close_id) in_think = false;
            else ++used;
        } else if (tok == open_id) {
            in_think = true;
        }
    }

    // `[/THINK]` logit bias for the next sampled token (0 = leave sampling untouched).
    float bias() const noexcept {
        return enabled && in_think ? armature::compute_think_guard_bias(used, budget, max_tokens) : 0.0f;
    }

    // Longest prefix of `g[0 .. n)` whose rows 1.. were all picked correctly without bias (row 0 is sampled with it).
    uint32_t cut(const int32_t* g, uint32_t n) const noexcept {
        if (!enabled) return n;
        NcThinkGuard next = *this;
        for (uint32_t j = 1u; j < n; ++j) {
            next.observe(g[j - 1u]);
            if (next.bias() > 0.0f) return j;
        }
        return n;
    }
};

} // namespace magneto::nemochonk
