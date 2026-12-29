// models/qwen4/kernels/qwen4_mhc_fitq2_p33.hpp -- [P33] FITQ 2.0 decode mHC: up + mix [+ router] + block-128 A8 quantizer
// layouts with fewer workgroups / tickets, and a two-token-group Class X down. Pure C++20 (no HIP headers).
//
// Every launcher takes the exact operand list of the kernel it replaces, so the wiring is
//     if (!launch_..._p33(st, ...)) hipLaunchKernelGGL(<legacy kernel>, ...);
// `false` = knob off or operands / shape not applicable, NOTHING enqueued. All decisions are host-side at enqueue time from
// (knob, T, pointers, shapes), so a captured HipGraph replays the chosen kernels unchanged.
//
// UP + MIX (+ ROUTER), T = 1..16, 0-bit-diff vs k_hc_up_mix_{,router_}quant_fitq2 on x_out / a_i8 / scale_blk / wsuma /
// ids / wts / logits / sg:
//   W16: 16 WGs x 512 threads, 128 hidden columns per WG (= one quantizer block). x stays in LDS -> quantizer and router
//        partial read it there; no per-chunk ticket, ONE ticket over 16 WGs. Uses only 16 WGPs: VALU-bound as T grows.
//   W64: 64 WGs x 512 threads, 32 columns per WG; a 4-arrival ticket per 128-column chunk (legacy: 128 WGs, 8 arrivals).
//   MAGNETO_Q4_MHC_FITQ2_UP_P33          default "1" = auto (W16 for T <= W16_MAXT, else W64); "0" off; "16" / "64" force.
//   MAGNETO_Q4_MHC_FITQ2_UP_P33_W16_MAXT default 2 (1..16). An estimate, NOT a measured crossover.
//
// DOWN, T = 2..16, 0-bit-diff on dws / inj vs k_hc_down_x_i8_{opt_vec16,wide_p18,wide_vec16<4>}:
//   lowrank / 4 (+ hc) WGs x 512 threads; waves 0..7 own tokens [0, ceil(T / 2)), waves 8..15 the rest.
//   MAGNETO_Q4_MHC_DOWN_P33              default "1"; "0" off.
#pragma once

#include <cstdint>

namespace magneto::qwen4 {

inline constexpr uint32_t kQ4McFitq2P33MaxTokens = 16u;

// k_hc_up_mix_quant_fitq2's operands. ws tickets live in `qws` (Q4FitqRotQuantP30::ws_p30w2, zeroed once).
bool launch_q4_hc_up_mix_quant_fitq2_p33(void* stream, const float* hn, const float* dws, const int8_t* w_up_i8,
                                         const float* w_up_s, uint16_t* x_out, const uint32_t* sign_in, int8_t* a_i8,
                                         float* scale_blk_out, float* wsuma_out, uint8_t* qws, uint32_t num_tokens) noexcept;

// k_hc_up_mix_router_quant_fitq2's operands, same order. ws = the P28 router workspace.
bool launch_q4_hc_up_mix_router_quant_fitq2_p33(void* stream, const float* hn, const float* dws, const int8_t* w_up_i8,
                                                const float* w_up_s, uint16_t* x_out, const uint16_t* w_router,
                                                const uint16_t* gate_inp, float* lg, int32_t* ids, float* wts, float* sg,
                                                uint8_t* ws, uint32_t num_tokens, uint32_t topk, uint32_t renorm,
                                                uint32_t* d_counts, uint32_t* d_off, uint32_t* d_toff, uint32_t* d_sorted,
                                                uint32_t experts, uint32_t tile, const uint32_t* sign_in, int8_t* a_i8,
                                                float* scale_blk_out, float* wsuma_out, uint8_t* qws) noexcept;

// k_hc_down_x_i8_wide_p18's operands (+ inj may be null). K = 8192, hc = 4.
bool launch_q4_hc_down_x_i8_p33(void* stream, const float* hn, const int8_t* w_down_i8, const float* w_down_s,
                                const uint16_t* w_inj, float* dws, float* inj, uint32_t num_tokens, uint32_t hc,
                                uint32_t lowrank) noexcept;

// Knob state and test hooks. Override: -1 = env / default, 0 = off, 1 = auto, 16 = force W16, 64 = force W64.
void     qwen4_set_mhc_fitq2_up_p33_override_for_test(int mode) noexcept;
void     qwen4_set_mhc_down_p33_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, other = on
uint64_t qwen4_mhc_fitq2_up_p33_w16_launches_for_test() noexcept;       // host enqueues (a captured graph counts once)
uint64_t qwen4_mhc_fitq2_up_p33_w64_launches_for_test() noexcept;
uint64_t qwen4_mhc_down_p33_launches_for_test() noexcept;
void     qwen4_reset_mhc_fitq2_p33_launches_for_test() noexcept;

}  // namespace magneto::qwen4
