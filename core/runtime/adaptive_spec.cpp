// core/runtime/adaptive_spec.cpp — Online adaptive confidence cutoff controller
// (`cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)`), extracted verbatim from the inkling-2-mini-magneto
// v0.5.0 engine. Drafter-agnostic: used by every arch's Stage-1 cascade.

#include "magneto/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace magneto {

void AdaptiveSpecState::update(uint32_t verify_rows, double verify_ms) noexcept {
    if (verify_rows == 0 || verify_ms <= 0.0 || !std::isfinite(verify_ms)) return;
    constexpr double kAlpha = 0.15;
    if (verify_rows == 1u) {
        if (samples == 0) {
            t1_ms_ema = verify_ms;
        } else {
            t1_ms_ema = (1.0 - kAlpha) * t1_ms_ema + kAlpha * verify_ms;
        }
        ++samples;
        return;
    }

    if (t1_ms_ema > 0.0) {
        const double ratio = verify_ms / t1_ms_ema;
        const double inst_slope = std::clamp(
            (ratio - 1.0) / static_cast<double>(verify_rows - 1u), 0.01, 1.0);
        if (samples == 0) {
            row_slope_r = inst_slope;
        } else {
            row_slope_r = (1.0 - kAlpha) * row_slope_r + kAlpha * inst_slope;
        }
        current_cut = std::clamp(
            1.34f * std::sqrt(static_cast<float>(row_slope_r)), 0.30f, 0.80f);
        ++samples;
    }
}

float AdaptiveSpecState::recommended_cut(const SpecConfig& cfg) const noexcept {
    if (!cfg.adaptive_cut) {
        return cfg.fixed_cut;
    }
    return std::clamp(current_cut, 0.30f, 0.80f);
}

} // namespace magneto
