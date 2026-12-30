// models/qwen4/host_stubs/qwen4_subframe_sp_stubs.cpp
// HIP-off link-only stand-ins for SubFrame-inspired SP2 planar mHC and FP16 WMMA prefill router symbols.

#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"
#include "../kernels/qwen4_subframe_sp_plan.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void sf_q4_hip_off(const char* symbol) noexcept {
    std::fprintf(stderr, "%s: built without MAGNETO_ENABLE_HIP\n", symbol);
    std::abort();
}

std::atomic<int>      g_stub_sp2_override{-1};
std::atomic<uint64_t> g_stub_sp2_launches{0u};
std::atomic<int>      g_stub_pf_rt_override{-1};
std::atomic<uint64_t> g_stub_pf_rt_launches{0u};
}  // namespace

namespace magneto::qwen4 {

// ---- SP2 Planar mHC ----
bool q4_pf_sp2_enabled() noexcept {
    const int ov = g_stub_sp2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled =
        q4_sf_parse_default_on(std::getenv("MAGNETO_Q4_PF_SP2"), std::getenv("MAGNETO_NO_Q4_PF_SP2"));
    return enabled;
}

void qwen4_set_pf_sp2_override_for_test(int mode) noexcept {
    g_stub_sp2_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_get_pf_sp2_override_for_test() noexcept { return g_stub_sp2_override.load(std::memory_order_relaxed); }

uint64_t qwen4_pf_sp2_launches_for_test() noexcept { return g_stub_sp2_launches.load(std::memory_order_relaxed); }

void qwen4_reset_pf_sp2_launches_for_test() noexcept { g_stub_sp2_launches.store(0u, std::memory_order_relaxed); }

bool hc_planar_sp2_supported(const HcWeights& w, uint32_t local_rows) noexcept {
    return local_rows >= 1u && w.hidden == kSp2Hidden && w.hc == kSp2HcCount && w.lowrank == 256u &&
           w.norm_w.valid() && w.w_down_i8.valid() && w.w_down_s.valid() && w.w_up_i8.valid() && w.w_up_s.valid();
}

Status launch_hc_interleaved_to_planar_sp2(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&,
                                           uint32_t, uint32_t, float) {
    sf_q4_hip_off("qwen4::launch_hc_interleaved_to_planar_sp2");
}

Status launch_hc_planar_to_interleaved_sp2(HipStream&, const DeviceView&, const DeviceView&, uint32_t, uint32_t) {
    sf_q4_hip_off("qwen4::launch_hc_planar_to_interleaved_sp2");
}

Status launch_hc_planar_inject_rinv_sp2(HipStream&, const DeviceView&, const DeviceView&, Q4DType, const DeviceView&,
                                        const DeviceView&, uint32_t, uint32_t, uint32_t, float) {
    sf_q4_hip_off("qwen4::launch_hc_planar_inject_rinv_sp2");
}

Status launch_hc_planar_collapse_sp2(HipStream&, const HcWeights&, const DeviceView&, const DeviceView&,
                                     const DeviceView*, Q4DType, const DeviceView*, const DeviceView*,
                                     const DeviceView&, const DeviceView&, uint32_t, uint32_t, uint32_t, float) {
    sf_q4_hip_off("qwen4::launch_hc_planar_collapse_sp2");
}

Status launch_hc_planar_1row_final_sp2(HipStream&, const DeviceView&, const DeviceView*, Q4DType, const DeviceView*,
                                       const DeviceView&, uint32_t, uint32_t) {
    sf_q4_hip_off("qwen4::launch_hc_planar_1row_final_sp2");
}

// ---- 1-Term FP16 WMMA Prefill Router ----
bool q4_pf_router_wmma_enabled() noexcept {
    const int ov = g_stub_pf_rt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = q4_sf_parse_optin(std::getenv("MAGNETO_Q4_PF_ROUTER_WMMA"));
    return enabled;
}

void qwen4_router_set_pf_wmma_override_for_test(int mode) noexcept {
    g_stub_pf_rt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_router_get_pf_wmma_override_for_test() noexcept {
    return g_stub_pf_rt_override.load(std::memory_order_relaxed);
}

uint64_t q4_pf_router_wmma_launches_for_test() noexcept {
    return g_stub_pf_rt_launches.load(std::memory_order_relaxed);
}

void q4_pf_router_wmma_reset_launches_for_test() noexcept {
    g_stub_pf_rt_launches.store(0u, std::memory_order_relaxed);
}

bool q4_pf_router_wmma_supported(uint32_t m, uint32_t n, uint32_t k, uint32_t topk, bool rows_exact) noexcept {
    return q4_pf_router_wmma_enabled() && !rows_exact && m >= kQ4PfRouterWmmaMinM && n == 256u && k == 2048u &&
           topk >= 1u && topk <= 8u;
}

Status launch_q4_pf_router_f16_wmma(HipStream&, const DeviceView&, const DeviceView&, const DeviceView&,
                                    const DeviceView&, uint32_t, uint32_t, uint32_t, uint32_t, bool) {
    sf_q4_hip_off("qwen4::launch_q4_pf_router_f16_wmma");
}

}  // namespace magneto::qwen4
