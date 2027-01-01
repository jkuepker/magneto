// models/muse_glimmer/src/mg_ops_stub.cpp — CPU-only build stubs for `mg_ops.hpp`, `mg_dflash_ops.hpp`,
// and `mg_prefill_wmma.hpp` when `MAGNETO_ENABLE_HIP` is OFF (e.g. macOS host builds).

#if !defined(MAGNETO_ENABLE_HIP)

#include "mg_dflash_ops.hpp"
#include "mg_ops.hpp"
#include "mg_prefill_wmma.hpp"

namespace magneto::muse_glimmer {
namespace {
Status no_hip(const char* name) {
    return Status::Err(ErrorCode::Unsupported, std::string(name) + ": built without MAGNETO_ENABLE_HIP");
}
} // namespace

Status launch_mg_rmsnorm_noscale(HipStream&, DeviceView, DeviceView, uint32_t, uint32_t, float, float) {
    return no_hip("launch_mg_rmsnorm_noscale");
}
Status launch_mg_centered_rmsnorm(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, float) {
    return no_hip("launch_mg_centered_rmsnorm");
}
Status launch_mg_residual_centered_rmsnorm(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, float) {
    return no_hip("launch_mg_residual_centered_rmsnorm");
}
Status launch_mg_standard_rmsnorm(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, float) {
    return no_hip("launch_mg_standard_rmsnorm");
}
Status launch_mg_qk_norm_rope(HipStream&, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float, bool, DeviceView, DeviceView) {
    return no_hip("launch_mg_qk_norm_rope");
}
Status launch_mg_gated_sigmoid_mul(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t) {
    return no_hip("launch_mg_gated_sigmoid_mul");
}
Status launch_mg_swiglu(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t) {
    return no_hip("launch_mg_swiglu");
}
Status launch_mg_logit_softcap(HipStream&, DeviceView, DeviceView, uint32_t, float, float) {
    return no_hip("launch_mg_logit_softcap");
}
Status launch_mg_nvfp4_gemv(HipStream&, DeviceView, DeviceView, DeviceView, float, DeviceView, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_nvfp4_gemv");
}
Status launch_mg_embed_nvfp4(HipStream&, DeviceView, DeviceView, DeviceView, float, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, bool, float) {
    return no_hip("launch_mg_embed_nvfp4");
}
Status launch_mg_dequant_nvfp4_to_bf16(HipStream&, DeviceView, DeviceView, float, DeviceView, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_mg_dequant_nvfp4_to_bf16");
}
Status launch_mg_kv_write(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, DeviceView) {
    return no_hip("launch_mg_kv_write");
}
Status launch_mg_kv_commit_path(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_kv_commit_path");
}
Status launch_mg_gqa_attn(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, DeviceView, DeviceView) {
    return no_hip("launch_mg_gqa_attn");
}
Status launch_mg_gqa_attn_splitk(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, DeviceView, DeviceView, DeviceView) {
    return no_hip("launch_mg_gqa_attn_splitk");
}
Status launch_mg_argmax_f32(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_mg_argmax_f32");
}
Status launch_mg_bf16_add_inplace(HipStream&, DeviceView, DeviceView, uint32_t) {
    return no_hip("launch_mg_bf16_add_inplace");
}
Status launch_mg_df_capture_tap(HipStream&, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_mg_df_capture_tap");
}
Status launch_mg_df_gather_taps(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t) {
    return no_hip("launch_mg_df_gather_taps");
}
Status launch_mg_df_dyn_conv(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_df_dyn_conv");
}
Status launch_mg_df_qk_norm_rope_ring(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, DeviceView) {
    return no_hip("launch_mg_df_qk_norm_rope_ring");
}
Status launch_mg_df_block_attn(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_df_block_attn");
}
Status launch_mg_df_block_attn_splitk(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, DeviceView) {
    return no_hip("launch_mg_df_block_attn_splitk");
}
Status launch_mg_df_bf16_linear(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_df_bf16_linear");
}
Status launch_mg_df_top16(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t) {
    return no_hip("launch_mg_df_top16");
}
Status launch_mg_df_top16_pack_p2p(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t) {
    return no_hip("launch_mg_df_top16_pack_p2p");
}
Status launch_mg_df_top16_merge_tp2(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t) {
    return no_hip("launch_mg_df_top16_merge_tp2");
}
Status launch_mg_df_selector(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, int32_t, uint32_t, uint32_t, uint32_t, float, float, DeviceView, DeviceView) {
    return no_hip("launch_mg_df_selector");
}
Status launch_mg_df_lattice(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, int32_t, uint32_t, uint32_t, uint32_t, float, float, DeviceView, DeviceView) {
    return no_hip("launch_mg_df_lattice");
}
Status launch_mg_nvfp4_prefill_wmma(HipStream&, DeviceView, DeviceView, DeviceView, float, DeviceView, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_nvfp4_prefill_wmma");
}
Status launch_mg_gqa_prefill_wmma(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, uint32_t) {
    return no_hip("launch_mg_gqa_prefill_wmma");
}

Status launch_mg_nvfp4_gemv_multi(HipStream&, DeviceView, std::span<const MgGemvTarget>, uint32_t, uint32_t) {
    return no_hip("launch_mg_nvfp4_gemv_multi");
}
Status launch_mg_nvfp4_gate_up_swiglu(HipStream&, DeviceView, const MgGemvTarget&, const MgGemvTarget&, DeviceView, uint32_t, uint32_t) {
    return no_hip("launch_mg_nvfp4_gate_up_swiglu");
}
Status launch_mg_ar_norm(HipStream&, const k_p2p::P2PAllReduceState*, const MgArNormArgs&) {
    return no_hip("launch_mg_ar_norm");
}
Status launch_mg_fp8_quant_rows(HipStream&, DeviceView, DeviceView, DeviceView, uint32_t, uint32_t) {
    return no_hip("launch_mg_fp8_quant_rows");
}
Status launch_mg_nvfp4_prefill_fp8_wmma(HipStream&, DeviceView, DeviceView, DeviceView, DeviceView, float, DeviceView, uint32_t, uint32_t, uint32_t, bool) {
    return no_hip("launch_mg_nvfp4_prefill_fp8_wmma");
}

} // namespace magneto::muse_glimmer

#endif // !MAGNETO_ENABLE_HIP
