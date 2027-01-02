// R2 adversarial regressions for `core/kernels/hd_math.hpp`, the scalar math shared with the
// `.hip` KV quant store and sampler filter. The filter reference below runs the same stages in the
// same order as `k_samp_filter_logits` with serial reductions.

#include "hd_math.hpp"

#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace hd = magneto::hd;

#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

const float kInf = std::numeric_limits<float>::infinity();

float half_round_trip_scale(float amax, float denom) { return hd::kv_block_scale(amax, denom); }

void test_kv_scale() {
    std::mt19937 rng(0x52320001u);
    std::vector<float> samples = {0.0f, 1.0f, 127.0f * 65504.0f, 7.0f * 65504.0f, 4.6e5f,
                                  std::numeric_limits<float>::denorm_min(),
                                  std::numeric_limits<float>::max(), kInf, -kInf,
                                  std::numeric_limits<float>::quiet_NaN()};
    for (int i = 0; i < 200000; ++i) {
        samples.push_back(__builtin_bit_cast(float, static_cast<uint32_t>(rng())));
    }
    for (const float x : samples) {
        const float v = hd::kv_sanitize_lane(x);
        CHECK(std::isfinite(v));
        if (std::isfinite(x)) CHECK(v == x);
        for (const float denom : {127.0f, 7.0f}) {
            const float s = half_round_trip_scale(std::fabs(x), denom);
            CHECK(std::isfinite(s) && s >= 0.0f && s <= hd::kFp16Max);
            if (std::isfinite(x) && std::fabs(x) / denom <= hd::kFp16Max) CHECK(s == std::fabs(x) / denom);
            // Dequantized zero and full-scale codes stay finite.
            CHECK(std::isfinite(0.0f * s) && std::isfinite(denom * s));
        }
    }
}

std::vector<float> filter_reference(std::vector<float> row, float temperature, float top_p, int32_t top_k,
                                    float min_p) {
    const uint32_t V = static_cast<uint32_t>(row.size());
    std::vector<float> probs(V, 0.0f);
    float vmax = -kInf;
    uint32_t finite = 0u;
    for (const float v : row) {
        if (std::isfinite(v)) {
            vmax = std::max(vmax, v);
            ++finite;
        }
    }
    if (finite == 0u) return probs;
    if (!hd::samp_is_sampled(temperature)) {
        for (uint32_t i = 0; i < V; ++i) {
            if (row[i] == vmax) {
                probs[i] = 1.0f;
                return probs;
            }
        }
    }
    const float inv = 1.0f / hd::samp_temperature(temperature);

    const auto cut = [&](uint32_t tau, uint32_t allow_eq) {
        for (uint32_t i = 0; i < V; ++i) {
            if (!std::isfinite(row[i])) continue;
            const uint32_t k = hd::samp_order_key(row[i]);
            if (k < tau) row[i] = -kInf;
            if (k == tau) {
                if (allow_eq == 0u) row[i] = -kInf;
                else --allow_eq;
            }
        }
    };
    const auto descend = [](auto&& pred) {
        uint32_t tau = 0u;
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t cand = tau | (1u << bit);
            if (pred(cand)) tau = cand;
        }
        return tau;
    };
    const auto count_ge = [&](uint32_t cand) {
        uint32_t c = 0u;
        for (const float v : row) c += (std::isfinite(v) && hd::samp_order_key(v) >= cand) ? 1u : 0u;
        return c;
    };
    const auto mass_ge = [&](uint32_t cand) {
        uint64_t m = 0u;
        for (const float v : row) {
            if (std::isfinite(v) && hd::samp_order_key(v) >= cand) m += hd::samp_fixed_weight(v, vmax, inv);
        }
        return m;
    };

    if (top_k > 0 && static_cast<uint32_t>(top_k) < V && finite > static_cast<uint32_t>(top_k)) {
        const uint32_t k = static_cast<uint32_t>(top_k);
        const uint32_t tau = descend([&](uint32_t c) { return count_ge(c) >= k; });
        cut(tau, k - count_ge(tau + 1u));
    }
    if (top_p >= 0.0f && top_p < 1.0f) {
        const uint64_t target = hd::samp_top_p_target(top_p, mass_ge(0u));
        const uint32_t tau = descend([&](uint32_t c) { return mass_ge(c) >= target; });
        const uint64_t above = mass_ge(tau + 1u);
        cut(tau, hd::samp_tie_take(target - above,
                                   hd::samp_fixed_weight(hd::samp_value_of_key(tau), vmax, inv)));
    }
    if (min_p > 0.0f) {
        for (float& v : row) {
            if (std::isfinite(v) && !hd::samp_min_p_keeps(v, vmax, inv, min_p)) v = -kInf;
        }
    }
    double z = 0.0;
    for (const float v : row) {
        if (std::isfinite(v)) z += hd::samp_rel_weight(v, vmax, inv);
    }
    for (uint32_t i = 0; i < V; ++i) {
        if (std::isfinite(row[i])) probs[i] = static_cast<float>(hd::samp_rel_weight(row[i], vmax, inv) / z);
    }
    return probs;
}

void compare(const std::vector<float>& logits, float t, float top_p, int32_t top_k, float min_p) {
    armature::SamplingParams sp{};
    sp.temperature = hd::samp_temperature(t);
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.min_p = min_p;
    const auto ref = armature::cache::build_target_dist(logits, sp);
    const auto got = filter_reference(logits, t, top_p, top_k, min_p);
    for (size_t i = 0; i < logits.size(); ++i) {
        const double p = ref.prob_of(static_cast<int32_t>(i));
        if (!(std::fabs(p - static_cast<double>(got[i])) < 1e-6)) {
            std::fprintf(stderr, "mismatch id=%zu ref=%.9g got=%.9g T=%g top_p=%g top_k=%d min_p=%g\n", i, p,
                         static_cast<double>(got[i]), static_cast<double>(t), static_cast<double>(top_p), top_k,
                         static_cast<double>(min_p));
            std::exit(1);
        }
    }
}

void test_filter_parity() {
    std::mt19937 rng(0x52320002u);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const float temps[] = {1e-4f, 1e-3f, 0.05f, 0.7f, 1.0f, 2.5f, 10.0f};
    for (int trial = 0; trial < 1500; ++trial) {
        const uint32_t V = 2u + rng() % 700u;
        std::vector<float> logits(V);
        const bool ties = (trial % 3) == 0;
        for (float& v : logits) {
            v = ties ? static_cast<float>(static_cast<int>(rng() % 9u) - 4) * 0.5f : unit(rng) * 40.0f - 20.0f;
            if (rng() % 53u == 0u) v = -kInf;
        }
        logits[rng() % V] = 0.0f;
        const float t = (trial % 2) ? temps[rng() % 7u] : std::pow(10.0f, unit(rng) * 5.0f - 4.0f);
        float top_p = (rng() % 3u == 0u) ? 1.0f : 0.05f + 0.94f * unit(rng);
        float min_p = (rng() % 3u == 0u) ? unit(rng) * 0.5f : 0.0f;
        const int32_t top_k = (rng() % 2u) ? static_cast<int32_t>(1u + rng() % V) : 0;
        if (trial % 10 == 1) { top_p = 0.8f; min_p = 0.2f; }
        if (trial % 10 == 2) min_p = 1.5f;
        if (trial % 50 == 3) top_p = 0.0f;
        compare(logits, t, top_p, top_k, min_p);
    }
}

void test_temperature_guards() {
    std::mt19937 rng(0x52320003u);
    for (int i = 0; i < 200000; ++i) {
        const float t = __builtin_bit_cast(float, static_cast<uint32_t>(rng()));
        const float e = hd::samp_temperature(t);
        CHECK(std::isfinite(e));
        CHECK(e == 0.0f || (e >= hd::kMinSamplingTemperature && e <= hd::kMaxSamplingTemperature));
        if (hd::samp_is_sampled(t)) CHECK(1.0f / e > 0.0f && std::isfinite(1.0f / e));
    }
    CHECK(!hd::samp_is_sampled(std::numeric_limits<float>::denorm_min()));
    CHECK(!hd::samp_is_sampled(1e-40f));
    CHECK(!hd::samp_is_sampled(std::numeric_limits<float>::quiet_NaN()));
    CHECK(hd::samp_temperature(kInf) == hd::kMaxSamplingTemperature);
    // Subnormal temperature is exact greedy (lowest id wins the tie).
    const auto p = filter_reference({-1.0f, 2.0f, 0.5f, 2.0f}, 1e-40f, 0.8f, 0, 0.2f);
    CHECK(p[1] == 1.0f && p[3] == 0.0f);
    // Key order is monotone and invertible.
    for (int i = 0; i < 200000; ++i) {
        const float a = __builtin_bit_cast(float, static_cast<uint32_t>(rng()));
        const float b = __builtin_bit_cast(float, static_cast<uint32_t>(rng()));
        if (!std::isfinite(a) || !std::isfinite(b)) continue;
        CHECK((a < b) == (hd::samp_order_key(a) < hd::samp_order_key(b)));
        CHECK(hd::samp_value_of_key(hd::samp_order_key(a)) == a);
    }
}

} // namespace

int main() {
    test_kv_scale();
    test_temperature_guards();
    test_filter_parity();
    std::puts("test_r2_quant_filter: OK");
    return 0;
}
