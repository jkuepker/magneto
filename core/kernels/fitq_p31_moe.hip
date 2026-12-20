// kernels/fitq_p31_moe.hip — Phase 31 Wave 1 FITQ MoE gates, test overrides and launch counters (host-only TU).
//
// The P31 kernels / launchers / eligibility predicates are appended to `kernels/fitq_wmma.hip` (section 8) because they
// instantiate that TU's anonymous-namespace K-loop and epilogue templates (`fitq_simt_w2_kloop`, `fitq_p30w2_dec_simt_tile`,
// `fitq_dispatch_bm16_w13`, `k_fitq_moe_w2_het_a8_wmma_bm64_tiled`, `wave32_hadamard_lds_128_strict`, ...) — re-using the
// identical template bodies is what makes them 0-bit-diff by construction. This TU holds only plain host state, so it
// carries no device code at all (it is compiled IEEE-strict like every non-`_wmma` `.hip`; keep the file name free of
// `_wmma` / `wmma_`, see `cmake/HipR9700.cmake`).
//
// Gate semantics (all three): env read ONCE on first use, default ON, EXACTLY `"0"` disables; the test override
// (`-1` = cached env, `0` = force OFF, `1` = force ON) wins when `>= 0`. Host-read only => HipGraph-capture safe.

#include "fitq_p31_moe.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace magneto::kernels {

namespace {

std::atomic<int> g_fitq_p31_moe_dec_unified_override{-1};
std::atomic<int> g_fitq_p31_moe_w2_comb_override{-1};
std::atomic<int> g_fitq_p31_moe_pf_all_override{-1};

constexpr uint32_t kFitqP31MoeNumEvents = static_cast<uint32_t>(detail::FitqP31MoeEvent::kCount);

std::atomic<uint64_t> g_fitq_p31_moe_events[kFitqP31MoeNumEvents] = {};

bool fitq_p31_moe_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    // [P31W1 pruned] Slot 1 A/B regressed b16/PF -> opt-in default 0 (non-empty != "0" enables).
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

bool fitq_p31_moe_gate(const std::atomic<int>& ov_atomic, bool env_on) noexcept {
    const int ov = ov_atomic.load(std::memory_order_relaxed);
    return (ov >= 0) ? (ov != 0) : env_on;
}

uint64_t fitq_p31_moe_count(detail::FitqP31MoeEvent ev) noexcept {
    return g_fitq_p31_moe_events[static_cast<uint32_t>(ev)].load(std::memory_order_relaxed);
}

} // namespace

bool fitq_p31_moe_dec_unified_enabled() noexcept {
    static const bool env_on = fitq_p31_moe_env_default_on("MAGNETO_FITQ_MOE_DEC_UNIFIED_P31");
    return fitq_p31_moe_gate(g_fitq_p31_moe_dec_unified_override, env_on);
}

bool fitq_p31_moe_w2_comb_enabled() noexcept {
    static const bool env_on = fitq_p31_moe_env_default_on("MAGNETO_FITQ_MOE_W2_COMB_P31");
    return fitq_p31_moe_gate(g_fitq_p31_moe_w2_comb_override, env_on);
}

bool fitq_p31_moe_pf_all_enabled() noexcept {
    static const bool env_on = fitq_p31_moe_env_default_on("MAGNETO_FITQ_MOE_PF_ALL_P31");
    return fitq_p31_moe_gate(g_fitq_p31_moe_pf_all_override, env_on);
}

void fitq_p31_moe_set_dec_unified_override_for_test(int mode) {
    g_fitq_p31_moe_dec_unified_override.store(mode, std::memory_order_relaxed);
}

void fitq_p31_moe_set_w2_comb_override_for_test(int mode) {
    g_fitq_p31_moe_w2_comb_override.store(mode, std::memory_order_relaxed);
}

void fitq_p31_moe_set_pf_all_override_for_test(int mode) {
    g_fitq_p31_moe_pf_all_override.store(mode, std::memory_order_relaxed);
}

FitqP31MoeCounters fitq_p31_moe_counters() noexcept {
    using detail::FitqP31MoeEvent;
    FitqP31MoeCounters c{};
    c.dec_w13        = fitq_p31_moe_count(FitqP31MoeEvent::DecW13);
    c.dec_w13_shared = fitq_p31_moe_count(FitqP31MoeEvent::DecW13Shared);
    c.dec_w13_all    = fitq_p31_moe_count(FitqP31MoeEvent::DecW13All);
    c.w2_comb        = fitq_p31_moe_count(FitqP31MoeEvent::W2Comb);
    c.w2_comb_shared = fitq_p31_moe_count(FitqP31MoeEvent::W2CombShared);
    c.pf_w2_bm128    = fitq_p31_moe_count(FitqP31MoeEvent::PfW2Bm128);
    c.pf_w2_bm64     = fitq_p31_moe_count(FitqP31MoeEvent::PfW2Bm64);
    c.pf_w2          = c.pf_w2_bm128 + c.pf_w2_bm64;
    c.pf_w2_atomic   = fitq_p31_moe_count(FitqP31MoeEvent::PfW2Atomic);
    c.pf_tiles_bm128 = fitq_p31_moe_count(FitqP31MoeEvent::PfTilesBm128);
    c.pf_dst_init    = fitq_p31_moe_count(FitqP31MoeEvent::PfDstInit);
    return c;
}

void fitq_p31_moe_reset_counters_for_test() noexcept {
    for (uint32_t i = 0u; i < kFitqP31MoeNumEvents; ++i) {
        g_fitq_p31_moe_events[i].store(0u, std::memory_order_relaxed);
    }
}

namespace detail {
void fitq_p31_moe_record(FitqP31MoeEvent ev) noexcept {
    const uint32_t i = static_cast<uint32_t>(ev);
    if (i < kFitqP31MoeNumEvents) g_fitq_p31_moe_events[i].fetch_add(1u, std::memory_order_relaxed);
}
} // namespace detail

// ---- Phase 33: gates / overrides / counters (default ON, exactly "0" disables) ----
namespace {
std::atomic<int>      g_fitq_p33_comb_override{-1};
std::atomic<int>      g_fitq_p33_w13_dec_override{-1};
std::atomic<uint64_t> g_fitq_p33_comb_n{0u};
std::atomic<uint64_t> g_fitq_p33_w13_dec_n{0u};
std::atomic<uint64_t> g_fitq_p33_w13_dec_shared_n{0u};

int fitq_p33_clamp_override(int mode) noexcept {
    return mode > 1 ? 1 : (mode < -1 ? -1 : mode);
}
} // namespace

bool fitq_p33_moe_env_parse(const char* v) noexcept {
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

bool fitq_p33_moe_opt_in_parse(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool fitq_p33_moe_comb_enabled() noexcept {
    static const bool env_on = fitq_p33_moe_env_parse(std::getenv("MAGNETO_FITQ_MOE_COMB_P33"));
    return fitq_p31_moe_gate(g_fitq_p33_comb_override, env_on);
}

bool fitq_p33_moe_w13_dec_enabled() noexcept {
    static const bool env_on = fitq_p33_moe_opt_in_parse(std::getenv("MAGNETO_FITQ_MOE_W13_DEC_P33"));
    return fitq_p31_moe_gate(g_fitq_p33_w13_dec_override, env_on);
}

void fitq_p33_moe_set_comb_override_for_test(int mode) {
    g_fitq_p33_comb_override.store(fitq_p33_clamp_override(mode), std::memory_order_relaxed);
}

void fitq_p33_moe_set_w13_dec_override_for_test(int mode) {
    g_fitq_p33_w13_dec_override.store(fitq_p33_clamp_override(mode), std::memory_order_relaxed);
}

int fitq_p33_moe_get_comb_override_for_test() noexcept {
    return g_fitq_p33_comb_override.load(std::memory_order_relaxed);
}

int fitq_p33_moe_get_w13_dec_override_for_test() noexcept {
    return g_fitq_p33_w13_dec_override.load(std::memory_order_relaxed);
}

FitqP33MoeCounters fitq_p33_moe_counters() noexcept {
    FitqP33MoeCounters c{};
    c.comb           = g_fitq_p33_comb_n.load(std::memory_order_relaxed);
    c.w13_dec        = g_fitq_p33_w13_dec_n.load(std::memory_order_relaxed);
    c.w13_dec_shared = g_fitq_p33_w13_dec_shared_n.load(std::memory_order_relaxed);
    return c;
}

void fitq_p33_moe_reset_counters_for_test() noexcept {
    g_fitq_p33_comb_n.store(0u, std::memory_order_relaxed);
    g_fitq_p33_w13_dec_n.store(0u, std::memory_order_relaxed);
    g_fitq_p33_w13_dec_shared_n.store(0u, std::memory_order_relaxed);
}

namespace detail {
void fitq_p33_moe_record_comb() noexcept {
    g_fitq_p33_comb_n.fetch_add(1u, std::memory_order_relaxed);
}
void fitq_p33_moe_record_w13_dec(bool shared) noexcept {
    g_fitq_p33_w13_dec_n.fetch_add(1u, std::memory_order_relaxed);
    if (shared) g_fitq_p33_w13_dec_shared_n.fetch_add(1u, std::memory_order_relaxed);
}
} // namespace detail

} // namespace magneto::kernels
