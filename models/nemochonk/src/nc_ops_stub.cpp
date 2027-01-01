// models/nemochonk/src/nc_ops_stub.cpp — CPU-only build stubs for NemoChonk HIP kernel launchers and env/test
// knobs when `MAGNETO_ENABLE_HIP` is OFF (e.g. macOS host C++20 builds).

#if !defined(MAGNETO_ENABLE_HIP)

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_gdp_wmma.hpp"
#include "nemochonk_head_screen_4b.hpp"
#include "nemochonk_linear.hpp"
#include "nemochonk_mqa_wmma.hpp"
#include "nemochonk_mtp_ops.hpp"
#include "nemochonk_p2p.hpp"
#include "nemochonk_trunk_w6_wmma.hpp"
#include "nemochonk_trunk_wmma.hpp"
#include "nemochonk_wide_gdp.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::nemochonk {
namespace {

Status no_hip(const char* name) {
    return Status::Err(ErrorCode::Unsupported, std::string(name) + ": built without MAGNETO_ENABLE_HIP");
}

bool env_default_on(const char* name) noexcept {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return true;
    const std::string_view v(e);
    return !(v == "0" || v == "false" || v == "off" || v == "FALSE" || v == "OFF");
}

bool env_opt_in(const char* name) noexcept {
    const char* e = std::getenv(name);
    return e != nullptr && std::string_view(e) == "1";
}

struct Knob {
    std::atomic<int> ov{-1};
    bool get(const char* env, bool dflt_on) const noexcept {
        const int v = ov.load(std::memory_order_relaxed);
        if (v >= 0) return v != 0;
        return dflt_on ? env_default_on(env) : env_opt_in(env);
    }
    void set(int mode) noexcept {
        ov.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
    }
};

Knob g_mqa_splitk_w5;
Knob g_moe_dedup_w5;
Knob g_dsa_cutoff_1pass;
std::atomic<int> g_sparse_w2{-1};
Knob g_gdp_wmma_w5;
Knob g_hs4_w6;
Knob g_hs_w5;
Knob g_early_reject_lm;
Knob g_gemv_w4;
Knob g_trunk_fp8_w6;
Knob g_moe_fp8_w6;
Knob g_trunk_fp8_w5;
Knob g_w10_moe_e4m3_inter;
Knob g_w10_gdp_vsplit;
Knob g_w10_mqa_grouped;
Knob g_w10_idx_wmma;
Knob g_w10_wide_fp8;
Knob g_w10_trunk_opt;
Knob g_r3_mqa_hg16;
Knob g_r3_moe_opt;
std::atomic<int> g_gemv_w4_rw{-1};

bool env_no_flag(const char* name) noexcept {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return true;
    const std::string_view v(e);
    return !(v == "1" || v == "true" || v == "on" || v == "TRUE" || v == "ON");
}

} // namespace

// ---- nemochonk_dsa_moe.hpp ------------------------------------------------------------------------------------------
bool nc_mqa_splitk_w5_enabled() noexcept { return g_mqa_splitk_w5.get("MAGNETO_NC_MQA_SPLITK_W5", true); }
void nc_set_mqa_splitk_w5_override_for_test(int m) noexcept { g_mqa_splitk_w5.set(m); }
bool nc_moe_dedup_w5_enabled() noexcept { return g_moe_dedup_w5.get("MAGNETO_NC_MOE_DEDUP_W5", true); }
void nc_set_moe_dedup_w5_override_for_test(int m) noexcept { g_moe_dedup_w5.set(m); }
bool nc_dsa_cutoff_1pass_enabled() noexcept { return g_dsa_cutoff_1pass.get("MAGNETO_NC_DSA_CUTOFF_1PASS", true); }
void nc_set_dsa_cutoff_1pass_override_for_test(int m) noexcept { g_dsa_cutoff_1pass.set(m); }
uint32_t nc_sparse_w2_mode() noexcept {
    if (const int v = g_sparse_w2.load(std::memory_order_relaxed); v >= 0) return uint32_t(v);
    const char* e = std::getenv("MAGNETO_NC_SPARSE_W2");
    if (e == nullptr) return 0u;
    if (std::string_view(e) == "2") return 2u;
    if (std::string_view(e) == "1" || std::string_view(e) == "true" || std::string_view(e) == "on") return 1u;
    return 0u;
}
bool nc_sparse_w2_enabled() noexcept { return nc_sparse_w2_mode() != 0u; }
void nc_set_sparse_w2_override_for_test(int m) noexcept {
    g_sparse_w2.store(m < 0 ? -1 : (m > 2 ? 2 : m), std::memory_order_relaxed);
}

Status launch_clamped_relu2_bf16(HipStream&, DeviceView, DeviceView, uint64_t, float) {
    return no_hip("launch_clamped_relu2_bf16");
}
Status launch_moe_router_topk(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t,
                              float, bool) {
    return no_hip("launch_moe_router_topk");
}
Status launch_mxfp4_dequant_to_f32(HipStream&, DeviceView, DeviceView, DeviceView, uint64_t, uint64_t) {
    return no_hip("launch_mxfp4_dequant_to_f32");
}
Status launch_mxfp4_moe_forward(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                float) {
    return no_hip("launch_mxfp4_moe_forward");
}
Status launch_mxfp4_moe_small_dedup(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                    DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, float) {
    return no_hip("launch_mxfp4_moe_small_dedup");
}
Status launch_mxfp4_moe_forward_grouped(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                        DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t,
                                        uint32_t, uint32_t, float) {
    return no_hip("launch_mxfp4_moe_forward_grouped");
}
Status launch_mxfp4_moe_forward_grouped_fp8(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                            DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t,
                                            uint32_t, uint32_t, uint32_t, float) {
    return no_hip("launch_mxfp4_moe_forward_grouped_fp8");
}
bool nc_w10_moe_e4m3_inter_enabled() noexcept {
    const int v = g_w10_moe_e4m3_inter.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : env_no_flag("MAGNETO_NO_NC_W10_MOE_E4M3_INTER");
}
void nc_set_w10_moe_e4m3_inter_override_for_test(int m) noexcept { g_w10_moe_e4m3_inter.set(m); }
bool nc_r3_moe_opt_enabled() noexcept {
    const int v = g_r3_moe_opt.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : env_no_flag("MAGNETO_NO_NC_R3_MOE_OPT");
}
void nc_set_r3_moe_opt_override_for_test(int m) noexcept { g_r3_moe_opt.set(m); }
Status launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView,
                                                       DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float) {
    return no_hip("launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter");
}
Status launch_dsa_kv_cache_write(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                 DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                 DeviceView, DeviceView, DeviceView) {
    return no_hip("launch_dsa_kv_cache_write");
}
Status launch_dsa_indexer_topk(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                               DeviceView, uint32_t, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t, float, DeviceView) {
    return no_hip("launch_dsa_indexer_topk");
}
Status launch_dsa_indexer_select(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t,
                                 uint32_t, uint32_t, bool) {
    return no_hip("launch_dsa_indexer_select");
}
Status launch_dsa_sparse_mqa(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                             DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                             DeviceView, DeviceView, DeviceView) {
    return no_hip("launch_dsa_sparse_mqa");
}
Status launch_dsa_sparse_mqa_splitk(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                    DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, float, DeviceView, DeviceView) {
    return no_hip("launch_dsa_sparse_mqa_splitk");
}

// ---- nemochonk_gdp_wmma.hpp -----------------------------------------------------------------------------------------
bool nc_gdp_wmma_w5_enabled() noexcept { return g_gdp_wmma_w5.get("MAGNETO_NC_GDP_WMMA_W5", true); }
void nc_set_gdp_wmma_w5_override_for_test(int m) noexcept { g_gdp_wmma_w5.set(m); }
bool nc_w10_gdp_vsplit_enabled() noexcept {
    const int v = g_w10_gdp_vsplit.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : (env_no_flag("MAGNETO_NO_NC_W10_GDP_VSPLIT") && !env_no_flag("MAGNETO_NC_W10_GDP_VSPLIT"));
}
void nc_set_w10_gdp_vsplit_override_for_test(int m) noexcept { g_w10_gdp_vsplit.set(m); }
uint32_t nc_w10_gdp_vsplits(uint32_t num_heads, uint32_t num_seqs) noexcept {
    if (!nc_w10_gdp_vsplit_enabled()) return kNcGdpW5VSplits;
    if (const char* e = std::getenv("MAGNETO_NC_W10_GDP_VSPLITS"); e != nullptr) {
        if (std::string_view(e) == "4") return 4u;
        if (std::string_view(e) == "8") return 8u;
    }
    return uint64_t(num_heads) * kNcGdpW5VSplits * num_seqs < 64u ? kNcGdpW10VSplits : kNcGdpW5VSplits;
}

Status launch_gdp_householder_prefill_wmma(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                           DeviceView, DeviceView, SlotStateView, DeviceView, DeviceView, DeviceView,
                                           DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                           float, uint32_t, uint32_t) {
    return no_hip("launch_gdp_householder_prefill_wmma");
}
Status launch_nc_gdp_prefill_wmma_w5(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                     DeviceView, SlotStateView, DeviceView, DeviceView, DeviceView, DeviceView,
                                     DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,
                                     uint32_t, uint32_t) {
    return no_hip("launch_nc_gdp_prefill_wmma_w5");
}

// ---- nemochonk_head_screen_4b.hpp -----------------------------------------------------------------------------------
bool nc_head_screen_4b_w6_enabled() noexcept { return g_hs4_w6.get("MAGNETO_NC_HEAD_SCREEN_4B_W6", false); }
void nc_set_head_screen_4b_w6_override_for_test(int m) noexcept { g_hs4_w6.set(m); }

Status launch_nc_fp8_hs4_build(HipStream&, DeviceView, DeviceView, uint32_t, uint32_t, DeviceView) {
    return no_hip("launch_nc_fp8_hs4_build");
}
Status launch_nc_fp8_head_screen_4b_argmax(HipStream&, DeviceView, uint32_t, uint32_t, DeviceView, DeviceView, uint32_t,
                                           DeviceView, DeviceView, DeviceView, DeviceView) {
    return no_hip("launch_nc_fp8_head_screen_4b_argmax");
}

// ---- nemochonk_linear.hpp -------------------------------------------------------------------------------------------
bool nc_head_screen_w5_enabled() noexcept { return g_hs_w5.get("MAGNETO_NC_HEAD_SCREEN_W5", false); }
void nc_set_head_screen_w5_override_for_test(int m) noexcept { g_hs_w5.set(m); }
bool nc_early_reject_lm_enabled() noexcept { return g_early_reject_lm.get("MAGNETO_NC_EARLY_REJECT_LM", false); }
void nc_set_early_reject_lm_override_for_test(int m) noexcept { g_early_reject_lm.set(m); }

Status launch_nc_fp8_quantize_rows(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t) {
    return no_hip("launch_nc_fp8_quantize_rows");
}
Status launch_nc_fp8_dequant_bf16(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t) {
    return no_hip("launch_nc_fp8_dequant_bf16");
}
Status launch_nc_gemv(HipStream&, DeviceView, uint32_t, uint32_t, const NcGemvSeg*, uint32_t, DeviceView) {
    return no_hip("launch_nc_gemv");
}
Status launch_nc_gemv_relu2_sparse(HipStream&, DeviceView, uint32_t, uint32_t, DeviceView, DeviceView, DeviceView,
                                   uint32_t, bool, float) {
    return no_hip("launch_nc_gemv_relu2_sparse");
}
Status launch_nc_add_bf16(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint64_t) {
    return no_hip("launch_nc_add_bf16");
}
Status launch_nc_argmax_f32(HipStream&, DeviceView, uint32_t, uint32_t, uint32_t, DeviceView, DeviceView, DeviceView) {
    return no_hip("launch_nc_argmax_f32");
}
Status launch_nc_lmhead_early_reject_seed(HipStream&, DeviceView, uint32_t, uint32_t, DeviceView, DeviceView, uint32_t,
                                          uint32_t, DeviceView, DeviceView, uint32_t, DeviceView, DeviceView) {
    return no_hip("launch_nc_lmhead_early_reject_seed");
}
Status launch_nc_fp8_hs_build(HipStream&, DeviceView, DeviceView, uint32_t, uint32_t, DeviceView) {
    return no_hip("launch_nc_fp8_hs_build");
}
Status launch_nc_fp8_head_screen_argmax(HipStream&, DeviceView, uint32_t, uint32_t, DeviceView, DeviceView, uint32_t,
                                        DeviceView, DeviceView, DeviceView, DeviceView) {
    return no_hip("launch_nc_fp8_head_screen_argmax");
}

// ---- nemochonk_mqa_wmma.hpp -----------------------------------------------------------------------------------------
bool nc_w10_mqa_grouped_enabled() noexcept {
    const int v = g_w10_mqa_grouped.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : (env_no_flag("MAGNETO_NO_NC_W10_MQA_GROUPED") && !env_no_flag("MAGNETO_NC_W10_MQA_GROUPED"));
}
void nc_set_w10_mqa_grouped_override_for_test(int m) noexcept { g_w10_mqa_grouped.set(m); }
bool nc_w10_idx_wmma_enabled() noexcept {
    const int v = g_w10_idx_wmma.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : env_no_flag("MAGNETO_NO_NC_W10_IDX_WMMA");
}
void nc_set_w10_idx_wmma_override_for_test(int m) noexcept { g_w10_idx_wmma.set(m); }
bool nc_r3_mqa_hg16_enabled() noexcept {
    const int v = g_r3_mqa_hg16.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : env_no_flag("MAGNETO_NO_NC_R3_MQA_HG16");
}
void nc_set_r3_mqa_hg16_override_for_test(int m) noexcept { g_r3_mqa_hg16.set(m); }
Status launch_dsa_mqa_prefill_wmma(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                   DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                   float, DeviceView, DeviceView, bool) {
    return no_hip("launch_dsa_mqa_prefill_wmma");
}
Status launch_dsa_indexer_scores_wmma(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                      DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t, float, DeviceView) {
    return no_hip("launch_dsa_indexer_scores_wmma");
}

// ---- nemochonk_mtp_ops.hpp ------------------------------------------------------------------------------------------
Status launch_nc_mtp_gather_h(HipStream&, DeviceView, uint32_t, DeviceView, uint32_t, DeviceView, DeviceView, uint32_t,
                              uint32_t) {
    return no_hip("launch_nc_mtp_gather_h");
}
Status launch_nc_mtp_argmax_pack(HipStream&, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t,
                                 DeviceView) {
    return no_hip("launch_nc_mtp_argmax_pack");
}
Status launch_nc_mtp_chain_advance(HipStream&, const NcMtpChainArgs&) {
    return no_hip("launch_nc_mtp_chain_advance");
}

// ---- nemochonk_p2p.hpp ----------------------------------------------------------------------------------------------
bool nc_gemv_w4_enabled() noexcept { return g_gemv_w4.get("MAGNETO_NC_GEMV_W4", true); }
void nc_set_gemv_w4_override_for_test(int m) noexcept { g_gemv_w4.set(m); }
void nc_set_gemv_w4_rw_override_for_test(int rw) noexcept {
    g_gemv_w4_rw.store(rw < 0 ? -1 : rw, std::memory_order_relaxed);
}
uint32_t nc_gemv_w4_rows_per_lane(uint32_t M, uint64_t total_rows, bool all_fp8) noexcept {
    const uint32_t kM  = M <= 1u ? 1u : M <= 2u ? 2u : M <= 4u ? 4u : M <= 8u ? 8u : 16u;
    const uint32_t cap = (kM == 1u) ? (all_fp8 ? 8u : 4u) : (kM <= 4u ? 4u : 2u);
    const int      ov  = g_gemv_w4_rw.load(std::memory_order_relaxed);
    uint32_t       rw  = (ov > 0) ? static_cast<uint32_t>(ov)
                                  : (total_rows >= 16384u ? 4u : (total_rows >= 2048u ? 2u : 1u));
    if (ov <= 0 && kM == 1u && all_fp8 && total_rows >= 65536u) rw = 8u;
    rw = std::min(rw, cap);
    return rw >= 8u ? 8u : rw >= 4u ? 4u : rw >= 2u ? 2u : 1u;
}
bool nc_p2p_wide_fused_supported(const k_p2p::P2PAllReduceState&, uint32_t, uint32_t, uint32_t, uint32_t) noexcept {
    return false;
}
Status launch_nc_p2p_allreduce_wide_fused(HipStream&, k_p2p::P2PAllReduceState&, DeviceView, const NcWideWrite&,
                                          const NcWideRead*, uint32_t, uint32_t, uint32_t, uint32_t, float) {
    return no_hip("launch_nc_p2p_allreduce_wide_fused");
}
bool nc_p2p_mixmoe_wide_norm_supported(const k_p2p::P2PAllReduceState&, uint32_t, uint32_t, uint32_t, uint32_t,
                                       uint32_t) noexcept {
    return false;
}
Status launch_nc_p2p_mixmoe_wide_norm_fused(HipStream&, k_p2p::P2PAllReduceState&, DeviceView, const NcWideWrite&,
                                            const NcWideRead*, uint32_t, DeviceView, DeviceView, DeviceView, uint32_t,
                                            uint32_t, uint32_t, uint32_t, float) {
    return no_hip("launch_nc_p2p_mixmoe_wide_norm_fused");
}
bool nc_p2p_mixmoe_mtp_norm_supported(const k_p2p::P2PAllReduceState&, uint32_t, uint32_t, uint32_t) noexcept {
    return false;
}
Status launch_nc_p2p_mixmoe_mtp_norm_fused(HipStream&, k_p2p::P2PAllReduceState&, DeviceView, DeviceView, DeviceView,
                                           DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t,
                                           uint32_t, uint32_t, float) {
    return no_hip("launch_nc_p2p_mixmoe_mtp_norm_fused");
}
bool nc_p2p_bulk_bf16_supported(HipStream&, const k_p2p::P2PAllReduceState&, uint32_t, uint32_t) noexcept {
    return false;
}
Status launch_nc_p2p_allreduce_bulk_bf16(HipStream&, k_p2p::P2PAllReduceState&, DeviceView, DeviceView, uint32_t,
                                         uint32_t) {
    return no_hip("launch_nc_p2p_allreduce_bulk_bf16");
}
Status launch_nc_p2p_argmax_2rank(HipStream&, k_p2p::P2PAllReduceState&, DeviceView, DeviceView, DeviceView, uint32_t,
                                  uint32_t) {
    return no_hip("launch_nc_p2p_argmax_2rank");
}
Status launch_nc_p2p_early_reject_2rank(HipStream&, k_p2p::P2PAllReduceState&, DeviceView, DeviceView, uint32_t) {
    return no_hip("launch_nc_p2p_early_reject_2rank");
}

// ---- nemochonk_trunk_w6_wmma.hpp & nemochonk_trunk_wmma.hpp ---------------------------------------------------------
bool nc_trunk_fp8_w6_enabled() noexcept { return g_trunk_fp8_w6.get("MAGNETO_NC_TRUNK_FP8_W6", true); }
void nc_set_trunk_fp8_w6_override_for_test(int m) noexcept { g_trunk_fp8_w6.set(m); }
bool nc_w10_trunk_opt_enabled() noexcept {
    const int v = g_w10_trunk_opt.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : env_no_flag("MAGNETO_NO_NC_W10_TRUNK_OPT");
}
void nc_set_w10_trunk_opt_override_for_test(int m) noexcept { g_w10_trunk_opt.set(m); }
bool nc_moe_fp8_w6_enabled() noexcept { return g_moe_fp8_w6.get("MAGNETO_NC_MOE_FP8_W6", true); }
void nc_set_moe_fp8_w6_override_for_test(int m) noexcept { g_moe_fp8_w6.set(m); }
Status launch_nc_trunk_fp8_wmma_w6(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t,
                                   uint32_t, uint32_t) {
    return no_hip("launch_nc_trunk_fp8_wmma_w6");
}

bool nc_trunk_fp8_w5_enabled() noexcept { return g_trunk_fp8_w5.get("MAGNETO_NC_TRUNK_FP8_W5", true); }
void nc_set_trunk_fp8_w5_override_for_test(int m) noexcept { g_trunk_fp8_w5.set(m); }
Status launch_nc_trunk_fp8_wmma(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t,
                                uint32_t, uint32_t) {
    return no_hip("launch_nc_trunk_fp8_wmma");
}

// ---- nemochonk_wide_gdp.hpp -----------------------------------------------------------------------------------------
bool nc_w10_wide_fp8_enabled() noexcept {
    const int v = g_w10_wide_fp8.ov.load(std::memory_order_relaxed);
    return v >= 0 ? (v != 0) : env_no_flag("MAGNETO_NO_NC_W10_WIDE_FP8");
}
void nc_set_w10_wide_fp8_override_for_test(int m) noexcept { g_w10_wide_fp8.set(m); }
Status launch_wide_residual_fused(HipStream&, DeviceView, const NcWideWrite*, const NcWideRead*, uint32_t, uint32_t,
                                  uint32_t, uint32_t, float) {
    return no_hip("launch_wide_residual_fused");
}
Status launch_wide_residual_init(HipStream&, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_wide_residual_init");
}
Status launch_wide_residual_read_rmsnorm(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t,
                                         uint32_t, float) {
    return no_hip("launch_wide_residual_read_rmsnorm");
}
Status launch_wide_residual_write(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, float,
                                  uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_wide_residual_write");
}
Status launch_rmsnorm_bf16(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, float) {
    return no_hip("launch_rmsnorm_bf16");
}
Status launch_layernorm_bf16(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, float) {
    return no_hip("launch_layernorm_bf16");
}
Status launch_embed_gather_tp(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_embed_gather_tp");
}
Status launch_gdp_conv1d_silu(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, SlotStateView,
                              DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                              uint32_t) {
    return no_hip("launch_gdp_conv1d_silu");
}
Status launch_gdp_conv1d_silu_split(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                    DeviceView, SlotStateView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_gdp_conv1d_silu_split");
}
Status launch_pack_qkv_bf16(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t,
                            uint32_t) {
    return no_hip("launch_pack_qkv_bf16");
}
Status launch_split_qkv_bf16(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t,
                             uint32_t) {
    return no_hip("launch_split_qkv_bf16");
}
Status launch_split_cols4_bf16(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_split_cols4_bf16");
}
Status launch_gdp_householder_step(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView,
                                   DeviceView, SlotStateView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t,
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t) {
    return no_hip("launch_gdp_householder_step");
}
Status launch_gdp_gated_rmsnorm(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t,
                                uint32_t, float, uint32_t) {
    return no_hip("launch_gdp_gated_rmsnorm");
}

} // namespace magneto::nemochonk

#endif // !MAGNETO_ENABLE_HIP
