// models/qwen4/host_stubs/qwen4_dflash_subframe_stubs.cpp
// Link-only stand-ins for SubFrame DFlash-2 HIP launchers when MAGNETO_ENABLE_HIP is OFF.

#include "../kernels/qwen4_dflash.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void hip_off(const char* symbol) noexcept {
    std::fprintf(stderr, "%s: built without MAGNETO_ENABLE_HIP\n", symbol);
    std::abort();
}
} // namespace

namespace magneto::qwen4::k_dflash_subframe {

int32_t launch_dflash_slotless_gather_taps(void* hip_stream, const void* d_args, void* out_taps_bf16,
                                           uint32_t rows, uint32_t tap_row_u16) {
    (void)hip_stream;
    (void)d_args;
    (void)out_taps_bf16;
    (void)rows;
    (void)tap_row_u16;
    hip_off("qwen4::k_dflash_subframe::launch_dflash_slotless_gather_taps");
}

int32_t launch_dflash_slotless_kv_rope_ring_layers(void* hip_stream, const void* kv_in_bf16, uint64_t layer_stride_elems,
                                                   const DFlashSlotlessKNormPtrs& k_norms, uint32_t num_layers,
                                                   uint32_t rows, uint32_t num_kv_heads, uint32_t head_dim,
                                                   uint32_t ring_cap, float eps, float rope_theta, const void* d_args) {
    (void)hip_stream;
    (void)kv_in_bf16;
    (void)layer_stride_elems;
    (void)k_norms;
    (void)num_layers;
    (void)rows;
    (void)num_kv_heads;
    (void)head_dim;
    (void)ring_cap;
    (void)eps;
    (void)rope_theta;
    (void)d_args;
    hip_off("qwen4::k_dflash_subframe::launch_dflash_slotless_kv_rope_ring_layers");
}

int32_t launch_dflash_cand_select_gumbel_keyed(void* hip_stream, const DFlashKeyedGumbelSelectArgs& a) {
    (void)hip_stream;
    (void)a;
    hip_off("qwen4::k_dflash_subframe::launch_dflash_cand_select_gumbel_keyed");
}

int32_t launch_dflash_wave2_block_topk(void* hip_stream, const void* bmax_f32, void* out_list_i32,
                                       void* out_vals_f32_or_null, uint32_t rows, uint32_t nb, uint32_t hot) {
    (void)hip_stream;
    (void)bmax_f32;
    (void)out_list_i32;
    (void)out_vals_f32_or_null;
    (void)rows;
    (void)nb;
    (void)hot;
    hip_off("qwen4::k_dflash_subframe::launch_dflash_wave2_block_topk");
}

int32_t launch_dflash_head_topk_chunked(void* hip_stream, const void* logits_f32, void* out_ids_i32,
                                        void* out_vals_f32, uint32_t rows, uint32_t vocab_local,
                                        uint32_t top_k, int32_t vocab_offset) {
    (void)hip_stream;
    (void)logits_f32;
    (void)out_ids_i32;
    (void)out_vals_f32;
    (void)rows;
    (void)vocab_local;
    (void)top_k;
    (void)vocab_offset;
    hip_off("qwen4::k_dflash_subframe::launch_dflash_head_topk_chunked");
}

} // namespace magneto::qwen4::k_dflash_subframe
