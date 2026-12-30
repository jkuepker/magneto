#pragma once

// models/qwen4/kernels/qwen4_dflash.hpp — [P22] DFlash2 draft-layer launch fusion (MAGNETO_Q4_DFLASH_FUSE_P22).
//
// PURE C++20 (ZERO <hip/...>): included by the device TU `qwen4_dflash_q8.hip` (which defines everything below), by the host TU
// `qwen4_dflash.cpp` once the coordinator wires the fused launcher in, and by `models/qwen4/tests/test_p22_w3_mhc_dflash.inc`.
// Streams are opaque `void*` (hipStream_t), exactly like `k_dflash_q8` / `k_dflash_p21`.
//
// !! NAME CLASH: `models/qwen4/src/qwen4_dflash.hpp` (the drafter + `k_dflash_q8` declarations) has the same file name. Host TUs in
// `models/qwen4/src/` resolve a bare `#include "qwen4_dflash.hpp"` to the src header (same directory first), the tests put `src`
// before `kernels` on the include path, and `apps/magneto-bench.cpp` puts `kernels` BEFORE `src` but includes the src header by
// its explicit relative path. ALWAYS include THIS header by an explicit relative path: `#include "../kernels/qwen4_dflash.hpp"`.
// Everything here lives in NEW names (`k_dflash_p22`, `*_p22_*`), so both headers can be included by one TU.
//
// ---------------------------------------------------------------------------------------------------------------------------------
// Audit (P22) of one DFlash2 draft step (`Qwen4DFlashDrafter::block_body`, Q8_0 / Q4_0 weights, every shipped fusion on), per layer:
//   1 k_p21_kp_dyn_conv_q8 (attn conv kp + dyn_conv -> Q8_0)   2 q|k|v linear (k_q4_linear<8u>, N = 2560 -> 160 WGs)
//   3 k_dflash_qk_rope_write_ring (q / k RMSNorm + NeoX RoPE + ring write, grid (20 heads, B))   4-5 block attention s1 + comb
//   6 o_proj linear   7 dyn_conv_res_norm_q8   8 k_p21 (mlp conv kp + dyn_conv)   9 gate|up|swiglu(->q8)   10 down linear
//   11 dyn_conv_res_norm_q8   => ~11 launches / layer, 5 layers, + embed + first rmsnorm_q8.
// A consumer can join its producer's launch (without a grid barrier, i.e. without a cross-workgroup acquire = global_inv, which
// the GINV = 0 gate forbids) only if every input of one of its outputs is produced inside the same workgroup:
//   * o_proj -> res_norm, down -> res_norm, res_norm -> next kp linear, swiglu -> down, attention s1 -> combine: NOT fusable (a
//     full-row / cross-split reduction over the producer's whole grid) by a grid barrier; [P29W4] (1A) later fuses s1 -> combine
//     GINV-free via a last-arrival ticket + agent-scope relaxed atomic loads (no acquire fence), see (1A) below;
//   * q|k|v linear -> q/k-norm + RoPE + ring write: FUSABLE -- the per-head RMSNorm needs exactly the 8 16-column tiles of ONE head;
//     V heads need no norm at all. => launch_dflash_qkv_rope_ring_q8_p22 (2): -1 launch / layer = -5 / draft step (-10 chain2).
//     !! PERF RISK (UNMEASURED -- A/B on tatooine BEFORE wiring): 26 WGs at the Qwen4 shape (18 q / k head WGs running 4 serial
//     passes of 2 tiles, kW = 8, + 8 one-pass V WGs) where the unfused linear spreads the 2.6 MB of Q4_0 weights over 160 WGs. The
//     q / k head WGs are the critical path (4 tile-passes vs 1); the saved launch gap + rope kernel (~3-5 us) may not cover it.
//   * EVERY step's ingest (`Qwen4DFlashDrafter::ingest_body`, MAGNETO_Q4_DF_FUSE_P19 off = production): per layer k|v linear_q8
//     (rows [q_dim, q_dim + 2 kvd), 32 WGs) + qk_rope_write_ring(has_q = false) = 10 launches, all reading the SAME a8_ of h_ctx_.
//     Every layer's K head needs only its own 8 tiles => launch_dflash_ingest_kv_rope_ring_layers_q8_p22 (3): 10 -> 1 launch
//     = -9 / step (50 WGs across 5 layers vs 32 per unfused linear: no parallelism loss), and kv_ingest_ is no longer written.
//   => (2) + (3) = -14 launches / step (-19 with chain2's second block_body).
//   * the only multi-kernel launcher behind these entry points (launch_dflash_block_attn_q8: s1 + comb) lives in
//     `qwen4_dflash.hip`, outside the P22 file ownership; its combine needs every split of a head (cross-WG) anyway.
// ---------------------------------------------------------------------------------------------------------------------------------
//
// (1) MAGNETO_Q4_DFLASH_FUSE_P22 (default 1; a value starting with '0' disables; read ONCE per process => HipGraph-invariant; test
//     override wins). The CALLER gates on q4_dflash_fuse_p22_enabled() (like MAGNETO_Q4_DFLASH_FUSE_P21); the launcher itself
//     always runs when its contract holds, and bumps the launch counter once per successful (host) enqueue (a captured graph counts
//     once, replays never). No device-side counters / atomics / dirty state.
//
// (2) launch_dflash_qkv_rope_ring_q8_p22 == launch_linear_q{4,8}_0(a8, a_scales, w_qkv, .., qkv, M, N = (nq + 2 nkv) hd, K)
//     followed by k_dflash::hip_launch_dflash_qk_rope_write_ring(qkv, q_norm, k_norm, q_out, kv_k, kv_v, M, pos0, nq, nkv, hd,
//     ring_cap, has_q = true, eps, rope_theta, d_step_params), in ONE launch, bit for bit:
//   * grid (nq + nkv q / k head WGs + nkv * 8 / kSlots one-pass V WGs [stall-padded], ceil(M / 16)), block 512 = 16 waves =
//     kSlots (= 16 / kW) slots x kW split-K waves, kW = the unfused launcher's (Q8_0: 4; Q4_0: q4_waves(N, K), 8 at the Qwen4
//     shape); every 16-column tile is computed with EXACTLY the unfused linear's per-tile arithmetic (textual copy of
//     k_q4_linear<kW> / k_q8_linear, shared with the P21 kernel: same lane fragments, ascending per-wave K slices, explicit fmaf
//     chain, wave-ordered LDS sum, RNE BF16) -> `qkv_out` when non-null (== the unfused linear's output);
//   * V WGs write the BF16 bits straight to the ring slot (pos0 + m) % ring_cap (the unfused v copy); a q / k head WG keeps its
//     16 x 128 tile in LDS and runs the textual copy of k_dflash_qk_rope_write_ring: x * x -> core wave_sum_f32 over the same 32-dim
//     lane groups -> 0-seeded ascending
//     4-wave total -> rsqrtf(tot / hd + eps), xn = x * inv * w, the NeoX half-split rotation with the same expf / logf / cosf /
//     sinf expressions (IEEE-strict TU, contraction off, as core dflash_ops.hip), core f32_to_bf16.
//   rows_exact: row m depends only on its own activation row and pos0 + m (a T-row launch == T one-row launches at pos0 + m).
//   Contract (`p22_qkv_rope_supported`): M >= 1, head_dim == 128, nq >= 1, nkv >= 1, K % 512 == 0, ring_cap >= 1, w_bits 4 / 8;
//   a8 / a_scales / w / w_scales 16 B aligned, q_out / kv rings / qkv_out 2 B aligned, q / k norm weights non-null. Violations
//   return hipErrorInvalidValue WITHOUT launching (the caller keeps the unfused pair). Graph-capturable (pure kernel launch; the
//   anchor position is read on device from `d_step_params` when non-null, exactly like the unfused rope kernel).
//
// Coordinator wiring (models/qwen4/src/qwen4_dflash.cpp, block_body; add `#include "../kernels/qwen4_dflash.hpp"`) -- replace
//     if (q8_ && p21_ac) {
//         if (!(st = lin8_at(L.qkv8, qkv_.dev_ptr(), p21_a8, p21_as)).ok()) return st;
//     } else if (q8_) {
//         if (!(st = lin8p(L.qkv8, c_.dev_ptr(), qkv_.dev_ptr(), fuse_ac)).ok()) return st;
//     } else ...
//     k_dflash::hip_launch_dflash_qk_rope_write_ring(hs, qkv_.dev_ptr(), L.q_norm.dev_ptr(), L.k_norm.dev_ptr(), q_rot_.dev_ptr(),
//         kring, vring, B, anchor_pos, cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap, true, cfg_.rms_norm_eps,
//         cfg_.rope_theta, dsp);
// by
//     const bool p22_qkv = q8_ && q4_dflash_fuse_p22_enabled() && L.qkv8.valid() && L.qkv8.cols == H && L.qkv8.rows == qkv_n &&
//                          k_dflash_p22::p22_qkv_rope_supported(B, H, cfg_.num_q_heads, cfg_.num_kv_heads, hd, kKvRingCap,
//                                                               L.qkv8.bits);
//     if (p22_qkv) {
//         if (!p21_ac && !fuse_ac && !(st = quant_act_q8(c_.dev_ptr(), B, H)).ok()) return st;   // == lin8p's quantize
//         const void* qa  = p21_ac ? p21_a8 : a8_.dev_ptr();
//         const void* qas = p21_ac ? p21_as : a8s_.dev_ptr();
//         if (!(st = launch_err(k_dflash_p22::launch_dflash_qkv_rope_ring_q8_p22(
//                   hs, qa, qas, L.qkv8.w.dev_ptr(), L.qkv8.s.dev_ptr(), L.qkv8.bits, L.q_norm.dev_ptr(), L.k_norm.dev_ptr(),
//                   /*qkv_out=*/nullptr, q_rot_.dev_ptr(), kring, vring, B, H, cfg_.num_q_heads, cfg_.num_kv_heads, hd,
//                   kKvRingCap, anchor_pos, cfg_.rms_norm_eps, cfg_.rope_theta, dsp),
//               "dflash qkv + qk_rope + ring (p22)")).ok()) return st;
//     } else {
//         <the unchanged q|k|v linear branches + hip_launch_dflash_qk_rope_write_ring above>
//     }
// (qkv_ is read by nothing else in block_body; pass qkv_.dev_ptr() instead of nullptr if a later consumer ever needs it.)
//
// Coordinator wiring (models/qwen4/src/qwen4_dflash.cpp, ingest_body), right after the a8_ / a8s_ of h_ctx_ exist (the `fing`
// rmsnorm_q8_w16 branch or `quant_act_q8(h_ctx_.dev_ptr(), chunk, H)`), BEFORE `const uint64_t slice_elems = ...`:
//     if (q8_ && q4_dflash_fuse_p22_enabled() && cfg_.num_layers >= 1u && cfg_.num_layers <= k_dflash_p22::kP22MaxLayers &&
//         k_dflash_p22::p22_qkv_rope_supported(chunk, H, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, kKvRingCap,
//                                              layers_[0].qkv8.bits)) {
//         const uint32_t qkv_n = (cfg_.num_q_heads + 2u * cfg_.num_kv_heads) * cfg_.head_dim;
//         k_dflash_p22::IngestKvLayersP22 il{};
//         bool ok = true;
//         for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
//             const Layer& L = layers_[l];
//             ok = ok && L.qkv8.valid() && L.qkv8.bits == layers_[0].qkv8.bits && L.qkv8.cols == H && L.qkv8.rows == qkv_n;
//             uint8_t* kring = slab + uint64_t(l) * 2u * plane_bytes_;
//             il.w_qkv[l] = L.qkv8.w.dev_ptr();  il.w_qkv_scales_f16[l] = L.qkv8.s.dev_ptr();
//             il.k_norm_w_bf16[l] = L.k_norm.dev_ptr();  il.kv_k_ring[l] = kring;  il.kv_v_ring[l] = kring + plane_bytes_;
//         }
//         if (ok) {
//             return launch_err(k_dflash_p22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(
//                                   hs, a8_.dev_ptr(), a8s_.dev_ptr(), layers_[0].qkv8.bits, il, cfg_.num_layers, chunk, H,
//                                   cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, kKvRingCap, pos0, cfg_.rms_norm_eps,
//                                   cfg_.rope_theta, dsp),
//                               "dflash ingest kv + k_rope + ring, all layers (p22)");
//         }
//     }
//     <unchanged per-layer loop / P19 path>
// (`dsp` is ingest's `d_step_ + 128` block, anchor_pos at its offset 0 == pos0, exactly what the unfused rope reads.)
// ---------------------------------------------------------------------------------------------------------------------------------
// [P23-W3] `MAGNETO_Q4_DFLASH_MEGA_P23` audit (launches of one draft round, Q4_0 drafter, every shipped fusion on, 5 layers):
//   embed 1 + layer-0 rmsnorm_q8 1 + per layer {P21 attn kp+conv, P22 q|k|v+rope+ring, attention s1 (+ comb when splits > 1), o_proj,
//   attn dyn_conv_res_norm_q8, P21 mlp kp+conv, gate|up|swiglu->q8, down, mlp dyn_conv_res_norm_q8} = 9..10 x 5 + selector
//   projection + lm_head top-16 + selector (+ the P23 probe) ~= 55. Ingest: fc + hidden norm->q8 + P22 all-layer k|v ring = ~3.
//   * o_proj -> res_norm, down -> res_norm, swiglu -> down, attention s1 -> comb: NOT fusable under GINV = 0 (each consumer row needs
//     ALL output columns of a producer spread over 100+ workgroups => grid barrier / device-scope acquire => global_inv).
//   * res_norm -> the P21 kp + conv of the next conv: IMPLEMENTED (k_dflash_p23, qwen4_dflash_q8.{hpp,hip} (3)) by REDUNDANT
//     per-workgroup recompute: B <= 16 rows x H <= 2048 fit one workgroup, so every consumer workgroup re-derives residual +
//     RMSNorm + Q8_0 into LDS with a textual copy of k_w15_dyn_conv_res_norm_q8's arithmetic and reduction order; 0-bit-diff;
//     -9 launches per round (attention res_norm of every layer + MLP res_norm of layers 0..3). Layer 0's rmsnorm_q8 (different
//     reduction shape) and the last layer's final norm (h_final_ feeds a non-Q8 selector projection) stay separate.
//   * The unchanged GEMV tiling (k_q4_linear / k_q8_linear per-tile arithmetic) is what makes the drafter 0-bit-diff vs P22: a
//     different split-K / wave tiling would change the FP32 accumulation order, so it was deliberately NOT retiled.
// ---------------------------------------------------------------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace magneto::qwen4 {

// ---- (1) MAGNETO_Q4_DFLASH_FUSE_P22 (defined in qwen4_dflash_q8.hip) ----
void     qwen4_dflash_set_fuse_p22_override_for_test(int mode);  // -1 = env / default, 0 = off, else on
int      qwen4_dflash_get_fuse_p22_override_for_test() noexcept;  // -1 / 0 / 1
bool     q4_dflash_fuse_p22_enabled() noexcept;
uint64_t q4_dflash_fuse_p22_launches_for_test() noexcept;  // successful fused launches (process total, host enqueues)
void     q4_dflash_reset_fuse_p22_launches_for_test() noexcept;

namespace k_dflash_p22 {

inline constexpr uint32_t kP22Group    = 32u;   // Q8_0 / Q4_0 group (k)
inline constexpr uint32_t kP22MTile    = 16u;   // activation rows per M tile
inline constexpr uint32_t kP22HeadDim  = 128u;  // the only head_dim of the fused kernel (Qwen4 DFlash2)
inline constexpr uint32_t kP22Threads  = 512u;  // 16 waves per head workgroup

constexpr uint32_t p22_pad_rows(uint32_t M) noexcept { return (M + kP22MTile - 1u) / kP22MTile * kP22MTile; }
// Split-K wave count of the unfused Q4_0 linear (== `q4_waves` in qwen4_dflash.hip / k_dflash_p21::p21_q4_waves).
constexpr uint32_t p22_q4_waves(uint32_t N, uint32_t K) noexcept {
    return ((K / kP22Group) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u;
}
// Stacked q | k | v rows of the fused projection.
constexpr uint32_t p22_qkv_rows(uint32_t nq, uint32_t nkv, uint32_t head_dim) noexcept { return (nq + 2u * nkv) * head_dim; }
// Shape contract of launch_dflash_qkv_rope_ring_q8_p22 (pointer checks are the launcher's).
constexpr bool p22_qkv_rope_supported(uint32_t M, uint32_t K, uint32_t nq, uint32_t nkv, uint32_t head_dim, uint32_t ring_cap,
                                      uint32_t w_bits) noexcept {
    return M >= 1u && K != 0u && (K % 512u) == 0u && nq >= 1u && nkv >= 1u && nq <= 256u && nkv <= 256u &&
           head_dim == kP22HeadDim && ring_cap >= 1u && (w_bits == 4u || w_bits == 8u);
}

// See (2) above. a8 / a_scales_f32: the Q8_0 activation of the projection input ([Mpad, K] int8 / [Mpad / 16][K / 32][16] f32);
// w_qkv / w_qkv_scales_f16: the stacked [(nq + 2 nkv) hd, K] matrix (Q4_0: packed [N, K / 2] + tiled fp16 scales; Q8_0: int8
// [N, K] + fp16 [N, K / 32]); q_out [M, nq hd] BF16; kv_k_ring / kv_v_ring [ring_cap, nkv hd] BF16; qkv_out (nullable) [M, N]
// BF16. Returns hipGetLastError() (0 == hipSuccess, also for M == 0); bumps the P22 launch counter once per successful launch.
int32_t launch_dflash_qkv_rope_ring_q8_p22(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_qkv,
                                           const void* w_qkv_scales_f16, uint32_t w_bits, const void* q_norm_w_bf16,
                                           const void* k_norm_w_bf16, void* qkv_out_bf16, void* q_out_bf16, void* kv_k_ring,
                                           void* kv_v_ring, uint32_t M, uint32_t K, uint32_t num_q_heads,
                                           uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t pos0, float eps,
                                           float rope_theta, const void* d_step_params);

// ---- (3) multi-layer ingest: every layer's k | v projection + K-norm + RoPE + ring write in ONE launch ----
inline constexpr uint32_t kP22MaxLayers = 8u;
// Per layer l < num_layers (all non-null except kv_out_bf16): the layer's FULL stacked [(nq + 2 nkv) hd, K] q|k|v matrix (the
// launcher offsets to row q_dim = nq * hd exactly like Qwen4DFlashDrafter::linear_q8: w + q_dim * row_bytes, s + q_dim * (K / 32)
// * 2), its k_norm, its K / V rings, and an optional [M, 2 kvd] BF16 k | v output (== the unfused kv_ingest_ slice; nullptr = not
// written, the production setting).
struct IngestKvLayersP22 {
    const void* w_qkv[kP22MaxLayers]            = {};
    const void* w_qkv_scales_f16[kP22MaxLayers] = {};
    const void* k_norm_w_bf16[kP22MaxLayers]    = {};
    void*       kv_k_ring[kP22MaxLayers]        = {};
    void*       kv_v_ring[kP22MaxLayers]        = {};
    void*       kv_out_bf16[kP22MaxLayers]      = {};
};
// == for l in [0, num_layers): linear_q{4,8}_0(a8, a_scales, w_qkv[l] rows [q_dim, q_dim + 2 kvd), kv, M, N = 2 kvd, K) then
//    k_dflash::hip_launch_dflash_qk_rope_write_ring(kv, q_norm (unused), k_norm[l], nullptr, kv_k_ring[l], kv_v_ring[l], M, pos0, nq,
//    nkv, hd, ring_cap, has_q = false, eps, rope_theta, d_step_params), bit for bit. Same contract as (2) plus 1 <= num_layers <= 8;
//    every layer uses the same w_bits. Grid: num_layers x (nkv K-head WGs + nkv * 8 / kSlots one-pass V WGs) = 5 x 10 = 50 WGs at the
//    Qwen4 shape (the unfused per-layer linear is 32 WGs), x ceil(M / 16), stall-padded.
int32_t launch_dflash_ingest_kv_rope_ring_layers_q8_p22(void* hip_stream, const void* a8, const void* a_scales_f32,
                                                        uint32_t w_bits, const IngestKvLayersP22& layers, uint32_t num_layers,
                                                        uint32_t M, uint32_t K, uint32_t num_q_heads, uint32_t num_kv_heads,
                                                        uint32_t head_dim, uint32_t ring_cap, uint32_t pos0, float eps,
                                                        float rope_theta, const void* d_step_params);

} // namespace k_dflash_p22

// =================================================================================================================================
// [P27] MAGNETO_Q4_DF_FUSE_P27 (default 1 = every P27 kernel; "0" = the exact pre-P27 Profile A kernels; read ONCE per process =>
// HipGraph-invariant; host test override wins). 0-bit-diff drop-in kernels INSIDE the existing launchers (no signature change, no
// caller change: `qwen4_dflash.cpp` picks them up automatically). The value is a mask so every kernel can be A/B'd in isolation
// (the P25 lesson: one knob swapping ~8 kernels made the net regression unattributable):
//     1 (any odd value) = all,  else OR of  2 = linear,  4 = swiglu->q8,  8 = P21 kp+conv,  16 = P22 q|k|v+rope+ring.
// P27 replaces ONLY the Profile A baseline branch of each launcher: MAGNETO_Q4_DF_KERN_P25 / MAGNETO_Q4_DFLASH_W13 (env or test
// override) keep their own kernels, Q8_0 weights keep k_q8_linear / the kQ8 tiles.
//
// Why no launch is removed: every remaining DFlash2 launch boundary (o_proj -> res_norm, down -> res_norm, swiglu -> down, attention
// s1 -> comb) is a cross-workgroup full-row / cross-split dependency (grid barrier => device-scope acquire => global_inv, forbidden
// by the GINV = 0 gate), and the host call sequence is frozen. P27 therefore attacks the per-kernel latency chain while keeping the
// FP32 accumulation order (split-K wave count kW, ascending per-wave group order, wave-ordered LDS sum) bit for bit:
//   (2) k_p27_q4_linear<kW>   (launch_linear_q4_0; o_proj / down = the trace's k_q4_linear<8u>): the legacy superblock (4-group)
//       register double buffer, now with the activation fragments + scales in the stage too. Legacy loaded them INSIDE the
//       iteration, AFTER issuing the next stage; s_wait_loadcnt is a counter wait (loadcnt <= N), so waiting on the last-issued
//       loads also drains the earlier-issued prefetch (unless the scheduler hoists them) => one exposed round trip per
//       superblock. P27 waits only on loads issued one iteration earlier.
//       (P25 moved to 2-GROUP PAIRS with prefetched scales: half the bytes in flight per wait and twice the waits per K slice.)
//   (4) k_p27_swiglu_gu_q8<4> (launch_swiglu_gu_q4_0_to_q8, kW = 4 = the trace's k_q4_swiglu_gu_q8_w14<4u>): W14 runs the 32-column
//       Q8_0 group as TWO SERIAL 16-column tiles (4 barriers), each wave carrying gate + up chains (16 pair iterations). P27 runs 4
//       units x kW waves = 16 waves / 512 threads: unit = (tile, gate | up), one P27 superblock chain per wave (4 iterations at
//       K = 2048), 2 barriers. Per (tile, gate | up) the chain is exactly W14's (same kW slice, same group order); the epilogue
//       is W14's textual copy (bf16 round, g / (1 + expf(-g)) * u, RNE, fabsf-seeded amax butterfly). LDS 17 KiB.
//       kW = 8 (I < 4096) keeps W14 (a 1024-thread P27 block would cap VGPRs at 96 in CU mode).
//   (8) k_p21_kp_dyn_conv_q8<kW, Q4, P27>: the P21 kernel with the P27 tile partial (same block / slot / conv structure).
//  (16) k_p27_qkv_rope_ring<kW> (Q4_0 only, both P22 entry points): q / k head workgroups ran kVpw = 4 SERIAL passes of one tile
//       per slot (the P22 header's flagged critical path); P27 gives every wave TWO tiles of the SAME K slice per pass (shared
//       activation fragments, per-tile FMA chain unchanged) => kVpw / 2 passes, half the barriers. V workgroups / grid / units /
//       rope phase are P22's verbatim. LDS 36 KiB (vs 20): applied ONLY for one M tile (M <= 16: the draft block and decode-step
//       ingest, grid (nq + nkv + 8 nkv / kSlots) x layers <= 64 WGs => no occupancy loss); a long prompt ingest (M > 16) keeps P22.
// Counters: each P27 launch bumps the counter of the path it replaces (W14 / P21 / P22) AND the P27 counter.
// =================================================================================================================================
void     qwen4_dflash_set_fuse_p27_override_for_test(int mode);  // -1 = env / default, 0 = off, 1 = all, else mask (above)
int      qwen4_dflash_get_fuse_p27_override_for_test() noexcept;  // -1 or the stored mode
uint32_t q4_dflash_fuse_p27_mask() noexcept;                      // active k_dflash_p27::kP27* bits (0 = off)
bool     q4_dflash_fuse_p27_enabled() noexcept;                   // mask != 0
uint64_t q4_dflash_fuse_p27_launches_for_test() noexcept;        // successful P27 kernel launches (process total, host enqueues)
void     q4_dflash_reset_fuse_p27_launches_for_test() noexcept;
void     q4_dflash_fuse_p27_bump_launch_for_internal() noexcept;  // device-library internal (qwen4_dflash_q8.hip)

namespace k_dflash_p27 {

inline constexpr uint32_t kP27Linear = 2u;
inline constexpr uint32_t kP27Swiglu = 4u;
inline constexpr uint32_t kP27Conv   = 8u;
inline constexpr uint32_t kP27Qkv    = 16u;
inline constexpr uint32_t kP27All    = kP27Linear | kP27Swiglu | kP27Conv | kP27Qkv;

// Env / override value -> active mask: <= 0 off, odd = all, else the kP27* bits it names (unknown bits ignored).
constexpr uint32_t p27_mask_from_value(long v) noexcept {
    if (v <= 0) return 0u;
    if ((v & 1L) != 0L) return kP27All;
    return static_cast<uint32_t>(v) & kP27All;
}
// MAGNETO_Q4_DF_FUSE_P27 string -> mask: unset / empty = all; a leading '0' = off (like the sibling DFlash knobs); else the base-10
// value through p27_mask_from_value; a non-numeric value ("on", "true") = all (never silently off).
inline uint32_t p27_mask_from_env(const char* e) noexcept {
    if (e == nullptr || e[0] == '\0') return kP27All;
    if (e[0] == '0') return 0u;
    char*      end = nullptr;
    const long v   = std::strtol(e, &end, 10);
    if (end == e) return kP27All;
    return p27_mask_from_value(v);
}
// Split-K wave count of launch_swiglu_gu_q4_0_to_q8 (== q4_waves(I, K)); P27 swiglu runs only when it is 4.
constexpr uint32_t p27_q4_waves(uint32_t N, uint32_t K) noexcept {
    return ((K / 32u) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u;
}
// Shape predicate of the P27 swiglu->q8 kernel inside launch_swiglu_gu_q4_0_to_q8 (the launcher's own I % 32 / K % 512 contract).
constexpr bool p27_swiglu_q8_applies(uint32_t I, uint32_t K) noexcept {
    return I != 0u && (I % 32u) == 0u && K != 0u && (K % 512u) == 0u && p27_q4_waves(I, K) == 4u;
}

} // namespace k_dflash_p27

// =================================================================================================================================
// [P29W4] DFlash2 draft-step fast paths. Three knobs, each default 1 (unset / empty / anything not starting with '0' = on; a value
// starting with '0' = off), read ONCE per process (HipGraph-invariant), host test override (-1 = env / default, 0 = off, else on)
// wins, host-side launch counters (a captured graph counts once, replays never). All outputs 0-bit-diff vs the knob-off path.
//
// (1A) MAGNETO_Q4_DF_ATTN_1PASS_P29W4 (defined in qwen4_dflash.hip; entry point `k_dflash_q8::launch_dflash_block_attn_q8_p29w4`):
//      the split block attention (k_w16_block_attn_s1_q8 + k_w16_block_attn_comb_q8, MAGNETO_Q4_DF_KERN_P25 off, eff_splits > 1)
//      becomes ONE launch: every split workgroup writes its partial (m, l, acc) to scratch_ml / scratch_acc exactly as before,
//      issues an agent-scope release fence, LDS barrier, and thread 0 does an agent-scope RELAXED fetch_add on the self-resetting
//      u32 counter of its (Q-head chunk, 8-row block) workgroup group. The last arriving split resets the counter to 0 (relaxed
//      agent store) and -- with NO acquire fence -- runs the comb_q8 reduction (ascending split order, o * a + acc * b, o / l,
//      BF16, Q8_0 a8 / as_t, optional out_attn) reading every split's partial (m, l) (8 B) / acc (16 B = 2 x 8 B) with
//      __hip_atomic_load(RELAXED, AGENT) (device-coherent, bypasses the non-coherent L0; raw bits => identical floats), the
//      k_fitq_dense_packed_fused_sk scheme, for its up to 4 heads x 8 rows; padded rows [T, Mpad) are zeroed by the (split 0,
//      row block 0) workgroups. T <= 4 (k_split_2) and T > 4 (two 8-row blocks) and out_attn null / non-null are all covered.
//      No spin => no deadlock under any workgroup schedule. Counters: the caller (Qwen4DFlashDrafter) allocates
//      p29w4_attn_counters_needed(num_q_heads) zeroed u32 once at startup (stream-ordered launches never overlap; a finished
//      launch leaves them all zero, so graph replays need no reset). GINV-free: no acquire fence anywhere (it would lower to
//      global_inv on gfx1201), so the one-pass kernel emits zero global_inv.
// (1B) MAGNETO_Q4_DF_SEL_FAST_P29W4 and (1C) MAGNETO_Q4_DF_SWIGLU_W8_P29W4: see qwen4_dflash_q8.hpp (6).
// =================================================================================================================================
// Knob string -> 0 / 1 (exposed for the CPU tests).
constexpr int qwen4_p29w4_knob_parse(const char* s) noexcept { return (s != nullptr && s[0] == '0') ? 0 : 1; }

void     qwen4_set_df_attn_1pass_p29w4_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, else on
bool     qwen4_df_attn_1pass_p29w4_enabled() noexcept;
uint64_t qwen4_df_attn_1pass_p29w4_launches_for_test() noexcept;  // successful one-pass launches (process total)
void     qwen4_reset_df_attn_1pass_p29w4_launches_for_test() noexcept;

namespace k_dflash_p29w4 {
// u32 counters the one-pass attention needs for a drafter with num_q_heads Q heads: one per (Q-head chunk of <= 4, 8-row block)
// workgroup group; num_kv_heads * ceil(gqa / 4) <= num_q_heads and ceil(T / 8) <= 2 (T <= 16). Rounded up to 64 (256 B).
constexpr uint32_t p29w4_attn_counters_needed(uint32_t num_q_heads) noexcept { return (2u * num_q_heads + 63u) / 64u * 64u; }
// Groups (== counters touched) of one launch.
constexpr uint32_t p29w4_attn_groups(uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t T) noexcept {
    return num_kv_heads == 0u ? 0u : num_kv_heads * ((num_q_heads / num_kv_heads + 3u) / 4u) * ((T + 7u) / 8u);
}
} // namespace k_dflash_p29w4

namespace k_dflash_q8 {
// == launch_dflash_block_attn_q8 (models/qwen4/src/qwen4_dflash.hpp) bit for bit, plus the (1A) counters (u32 [counters_cap],
// zero-initialized once, 4 B aligned). Falls back to (CALLS) the legacy launcher whenever (1A) does not apply.
int32_t launch_dflash_block_attn_q8_p29w4(void* hip_stream, const void* q_rot_bf16, const void* kv_k_ring,
                                          const void* kv_v_ring, void* scratch_ml, void* scratch_acc,
                                          void* out_attn_bf16_or_null, void* a8, void* a_scales_f32, uint32_t T,
                                          uint32_t pos0, uint32_t valid_pos_lo, uint32_t num_q_heads, uint32_t num_kv_heads,
                                          uint32_t head_dim, uint32_t ring_cap, uint32_t window, uint32_t num_splits,
                                          const void* d_step_params, bool is_causal, void* counters_u32,
                                          uint32_t counters_cap);
} // namespace k_dflash_q8

namespace k_dflash_short {
// Short-vocab EXL3 HeadScreen 4-bit row-major logits projection over `[0, V_short)` on rank 0 (`K % 256 == 0`, `1 <= M <= 16`).
// Reads `x_rot_f16` [M, K] (from `launch_exl3_had128_bf16_to_f16`) and the row-major prefix `[0, V_short)` of
// `ehs_q4` / `ehs_gscale` / `ehs_srow`, writing F32 logits [M, V_short] into `out_logits_f32`.
int32_t launch_exl3_q4_short_logits_f32(void* hip_stream, const void* x_rot_f16, const void* q4_data,
                                        const void* gscale_u16, const void* srow_f32, void* out_logits_f32,
                                        uint32_t M, uint32_t V_short, uint32_t K);
} // namespace k_dflash_short

// =================================================================================================================================
// SubFrame-Inspired DFlash-2 Upgrades (latched once per process, pure C++20 header):
//   1. `MAGNETO_Q4_DFLASH_INGEST_SLOTLESS` (default ON; rollback `MAGNETO_NO_Q4_DFLASH_INGEST_SLOTLESS=1` or `=0`):
//      64-entry direct-indexed width-keyed slotless ingest/absorb graph cache.
//   2. `MAGNETO_Q4_DFLASH_TOPK_W2`         (default ON; rollback `MAGNETO_NO_Q4_DFLASH_TOPK_W2=1` or `=0`):
//      wires `launch_dflash_head_topk_chunked` (1-barrier chunked 64-row draft head top-K) in `Qwen4DFlashDrafter::head_and_top16`.
//      Also provides the standalone 1-barrier 2-stage wave32 block selector `launch_dflash_wave2_block_topk`.
//   3. Keyed Gumbel-Max bigram candidate selector (`MAGNETO_SPEC_GUMBEL_KEYED=1`, opt-in default OFF).
// =================================================================================================================================
namespace detail_subframe {
inline std::atomic<int>& ingest_slotless_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& topk_w2_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline bool env_default_on(const char* pos_name, const char* no_name) noexcept {
    const char* no = std::getenv(no_name);
    if (no != nullptr && no[0] != '\0' && !(no[0] == '0' && no[1] == '\0')) return false;
    const char* pos = std::getenv(pos_name);
    if (pos != nullptr && pos[0] == '0' && pos[1] == '\0') return false;
    return true;
}
} // namespace detail_subframe

inline void qwen4_set_dflash_ingest_slotless_override_for_test(int mode) noexcept {
    detail_subframe::ingest_slotless_override().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
inline bool qwen4_dflash_ingest_slotless_enabled() noexcept {
    const int ov = detail_subframe::ingest_slotless_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled =
        detail_subframe::env_default_on("MAGNETO_Q4_DFLASH_INGEST_SLOTLESS", "MAGNETO_NO_Q4_DFLASH_INGEST_SLOTLESS");
    return enabled;
}

inline void qwen4_set_dflash_topk_w2_override_for_test(int mode) noexcept {
    detail_subframe::topk_w2_override().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
inline bool qwen4_dflash_topk_w2_enabled() noexcept {
    const int ov = detail_subframe::topk_w2_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled =
        detail_subframe::env_default_on("MAGNETO_Q4_DFLASH_TOPK_W2", "MAGNETO_NO_Q4_DFLASH_TOPK_W2");
    return enabled;
}

namespace k_dflash_subframe {

inline constexpr uint32_t kSlotlessIngestMaxRows   = 64u;
inline constexpr uint32_t kSlotlessIngestMaxLayers = 8u;
inline constexpr uint32_t kWave2MaxHot             = 32u;
inline constexpr uint32_t kWave2MaxBlocks          = 2048u;
inline constexpr uint32_t kDraftHeadChunkRows      = 64u;
inline constexpr uint32_t kDraftHeadMaxTopK        = 16u;

// Fixed-address device metadata updated via one 64 B async H2D copy before `hipGraphLaunch`,
// removing `slot`, `pos0`, and `tap_row` completely from the ingest graph key!
struct alignas(64) DFlashSlotlessIngestArgsDev {
    uint64_t tap_base_ptr = 0u;
    uint64_t kv_slab_base = 0u;
    uint64_t slot_bytes   = 0u;
    uint64_t plane_bytes  = 0u;
    uint32_t slot         = 0u;
    uint32_t pos0         = 0u;
    uint32_t tap_row      = 0u;
    uint32_t rows         = 0u;
    uint32_t num_layers   = 0u;
    uint32_t pad[3]       = {};
};
static_assert(sizeof(DFlashSlotlessIngestArgsDev) == 64u, "DFlashSlotlessIngestArgsDev fits in 64 B");
static_assert(std::is_trivially_copyable_v<DFlashSlotlessIngestArgsDev>, "POD required for async H2D");

struct DFlashSlotlessKNormPtrs {
    const void* k_norm[kSlotlessIngestMaxLayers] = {};
};

// Direct-indexed width-only slotless ingest graph key: maps `rows in [1..64]` strictly into `[0..63]`.
constexpr uint32_t slotless_ingest_cache_index(uint32_t rows) noexcept {
    return (rows >= 1u && rows <= kSlotlessIngestMaxRows) ? (rows - 1u) : kSlotlessIngestMaxRows;
}

// Pure C++20 direct-indexed 64-entry slotless ingest graph directory (mirrors `Qwen4DFlashDrafter::slotless_ingest_graphs_`).
struct DFlashSlotlessIngestDirectory {
    struct Entry {
        uint32_t seen     = 0u;
        bool     captured = false;
    };

    std::array<Entry, kSlotlessIngestMaxRows> entries{};
    uint64_t                                  hits            = 0u;
    uint64_t                                  captures        = 0u;
    uint64_t                                  warmup_eagers   = 0u;
    uint64_t                                  overflow_eagers = 0u;
    uint64_t                                  evictions       = 0u;

    void reset() noexcept {
        entries.fill(Entry{});
        hits            = 0u;
        captures        = 0u;
        warmup_eagers   = 0u;
        overflow_eagers = 0u;
        evictions       = 0u;
    }

    uint32_t active_entries() const noexcept {
        uint32_t n = 0u;
        for (const Entry& e : entries) {
            if (e.captured) ++n;
        }
        return n;
    }

    // Returns direct table index in [0..63] if handled by the 64-entry slotless cache, or kSlotlessIngestMaxRows if out of range.
    // Note: `slot` and `tap_row` are passed strictly via device metadata and NEVER enter the cache key!
    uint32_t lookup_or_capture(uint32_t /*slot*/, uint32_t rows, uint32_t /*tap_row*/, uint32_t warmup_steps = 1u) noexcept {
        const uint32_t idx = slotless_ingest_cache_index(rows);
        if (idx >= kSlotlessIngestMaxRows) {
            ++overflow_eagers;
            return kSlotlessIngestMaxRows;
        }
        Entry& e = entries[idx];
        if (e.captured) {
            ++hits;
            return idx;
        }
        if (e.seen < warmup_steps) {
            ++e.seen;
            ++warmup_eagers;
            return idx;
        }
        e.captured = true;
        ++captures;
        ++hits;
        return idx;
    }
};

struct DFlashKeyedGumbelSelectArgs {
    const void* cand_ids      = nullptr;  // [K_draft, top_k] I32
    const void* cand_base     = nullptr;  // [K_draft, top_k] F32
    const void* hidden_proj   = nullptr;  // [K_draft, rank] F32 (optional if pred_cb/succ_cb null)
    const void* pred_cb       = nullptr;  // [vocab_cb, rank] BF16 (optional)
    const void* succ_cb       = nullptr;  // [vocab_cb, rank] BF16 (optional)
    const void* anchor_id_dev = nullptr;  // [1] I32 (device)
    void*       out_k         = nullptr;  // [1] U32
    void*       out_ids       = nullptr;  // [K_draft] I32
    void*       out_probs     = nullptr;  // [K_draft] F32 (post-Gumbel margin confidence)
    uint32_t    K_draft       = 7u;
    uint32_t    top_k         = 16u;
    uint32_t    rank          = 256u;
    uint32_t    vocab_cb      = 0u;
    int32_t     eos_token_id  = -1;
    uint32_t    ignore_eos    = 0u;
    uint64_t    pos0          = 0u;       // key position of draft 0 (= anchor_pos + 1)
    uint64_t    seq_seed      = 0u;
    float       temperature   = 1.0f;
    float       gumbel_scale  = 0.7f;
    float       softcap       = 0.0f;
};

// Strict total order for top-K selection:
//   - invalid id (< 0) always loses to valid id (>= 0),
//   - NaN always loses to any non-NaN (including -Inf),
//   - higher value wins; exact ties (incl. +0/-0 or both NaN) break on lowest id.
inline bool wave2_topk_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    if (ia < 0) return false;
    if (ib < 0) return true;
    const bool na = std::isnan(va);
    const bool nb = std::isnan(vb);
    if (na != nb) return !na;
    if (!na && va != vb) return va > vb;
    return ia < ib;
}

// Pure C++20 CPU twin of the 1-barrier 2-stage wave32 top-K block selector (`k_df_wave2_block_topk`).
// Executes the exact 8-wave x 32-lane Stage 1 -> single-barrier -> Wave-0 Stage 2 merge algorithm.
inline void dflash_wave2_block_topk_cpu(const float* bmax, uint32_t rows, uint32_t nb, uint32_t hot,
                                        int32_t* out_list, float* out_vals = nullptr) noexcept {
    if (bmax == nullptr || out_list == nullptr || rows == 0u || hot == 0u) return;
    const uint32_t eff_hot = std::min<uint32_t>(hot, kWave2MaxHot);
    const uint32_t eff_nb  = std::min<uint32_t>(nb, kWave2MaxBlocks);

    for (uint32_t r = 0u; r < rows; ++r) {
        const float* row = bmax + static_cast<size_t>(r) * nb;
        int32_t*     oi  = out_list + static_cast<size_t>(r) * hot;
        float*       ov  = (out_vals != nullptr) ? (out_vals + static_cast<size_t>(r) * hot) : nullptr;

        std::array<std::array<float, kWave2MaxHot>, 8>   s_wv{};
        std::array<std::array<int32_t, kWave2MaxHot>, 8> s_wi{};

        // Stage 1: 8 waves x 32 lanes, each thread holds <= 8 local blocks.
        for (uint32_t w = 0u; w < 8u; ++w) {
            std::array<std::array<float, 8>, 32>   t_vals{};
            std::array<std::array<int32_t, 8>, 32> t_ids{};
            std::array<float, 32>                  l_bv{};
            std::array<int32_t, 32>                l_bi{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t tid = w * 32u + lane;
                float          bv  = -std::numeric_limits<float>::infinity();
                int32_t        bi  = -1;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t idx = tid + c * 256u;
                    if (idx < eff_nb) {
                        const float   v  = row[idx];
                        const int32_t id = static_cast<int32_t>(idx);
                        t_vals[lane][c]  = v;
                        t_ids[lane][c]   = id;
                        if (wave2_topk_better(v, id, bv, bi)) {
                            bv = v;
                            bi = id;
                        }
                    } else {
                        t_vals[lane][c] = -std::numeric_limits<float>::infinity();
                        t_ids[lane][c]  = -1;
                    }
                }
                l_bv[lane] = bv;
                l_bi[lane] = bi;
            }

            for (uint32_t k = 0u; k < eff_hot; ++k) {
                float   wv = -std::numeric_limits<float>::infinity();
                int32_t wi = -1;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    if (wave2_topk_better(l_bv[lane], l_bi[lane], wv, wi)) {
                        wv = l_bv[lane];
                        wi = l_bi[lane];
                    }
                }
                s_wv[w][k] = wv;
                s_wi[w][k] = wi;
                if (wi >= 0) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        if (l_bi[lane] == wi) {
                            float   nbv = -std::numeric_limits<float>::infinity();
                            int32_t nbi = -1;
                            for (uint32_t c = 0u; c < 8u; ++c) {
                                if (t_ids[lane][c] == wi) {
                                    t_ids[lane][c]  = -1;
                                    t_vals[lane][c] = -std::numeric_limits<float>::infinity();
                                } else if (wave2_topk_better(t_vals[lane][c], t_ids[lane][c], nbv, nbi)) {
                                    nbv = t_vals[lane][c];
                                    nbi = t_ids[lane][c];
                                }
                            }
                            l_bv[lane] = nbv;
                            l_bi[lane] = nbi;
                        }
                    }
                }
            }
        }

        // [SINGLE LDS BARRIER on device]
        // Stage 2: Wave 0 reduces 8 * eff_hot <= 256 candidates across 32 lanes (<= 8 per lane).
        const uint32_t                         n_cand = 8u * eff_hot;
        std::array<std::array<float, 8>, 32>   m_vals{};
        std::array<std::array<int32_t, 8>, 32> m_ids{};
        std::array<float, 32>                  m_bv{};
        std::array<int32_t, 32>                m_bi{};
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            float   bv = -std::numeric_limits<float>::infinity();
            int32_t bi = -1;
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint32_t idx = lane + c * 32u;
                if (idx < n_cand) {
                    const uint32_t w  = idx / eff_hot;
                    const uint32_t p  = idx - w * eff_hot;
                    const float    v  = s_wv[w][p];
                    const int32_t  id = s_wi[w][p];
                    m_vals[lane][c]   = v;
                    m_ids[lane][c]    = id;
                    if (wave2_topk_better(v, id, bv, bi)) {
                        bv = v;
                        bi = id;
                    }
                } else {
                    m_vals[lane][c] = -std::numeric_limits<float>::infinity();
                    m_ids[lane][c]  = -1;
                }
            }
            m_bv[lane] = bv;
            m_bi[lane] = bi;
        }

        for (uint32_t k = 0u; k < eff_hot; ++k) {
            float   wv = -std::numeric_limits<float>::infinity();
            int32_t wi = -1;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                if (wave2_topk_better(m_bv[lane], m_bi[lane], wv, wi)) {
                    wv = m_bv[lane];
                    wi = m_bi[lane];
                }
            }
            oi[k] = wi;
            if (ov != nullptr) ov[k] = (wi >= 0) ? wv : -std::numeric_limits<float>::infinity();
            if (wi >= 0) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    if (m_bi[lane] == wi) {
                        float   nbv = -std::numeric_limits<float>::infinity();
                        int32_t nbi = -1;
                        for (uint32_t c = 0u; c < 8u; ++c) {
                            if (m_ids[lane][c] == wi) {
                                m_ids[lane][c]  = -1;
                                m_vals[lane][c] = -std::numeric_limits<float>::infinity();
                            } else if (wave2_topk_better(m_vals[lane][c], m_ids[lane][c], nbv, nbi)) {
                                nbv = m_vals[lane][c];
                                nbi = m_ids[lane][c];
                            }
                        }
                        m_bv[lane] = nbv;
                        m_bi[lane] = nbi;
                    }
                }
            }
        }
        for (uint32_t k = eff_hot; k < hot; ++k) {
            oi[k] = -1;
            if (ov != nullptr) ov[k] = -std::numeric_limits<float>::infinity();
        }
    }
}

// Pure C++20 CPU twin of the WIRED chunked 64-row draft head top-K kernel (`k_df_head_topk_w2`).
// Executes the exact 64-row chunking, 8-wave float4-striped LDS top-K insertion (with wave-0 tail),
// single barrier, and Stage-2 wave-0 reduction over `8 * K <= 128` candidates.
inline void dflash_head_topk_w2_cpu(const float* logits, uint32_t rows, uint32_t vocab_local, uint32_t top_k,
                                    int32_t vocab_offset, int32_t* out_ids, float* out_vals) noexcept {
    if (logits == nullptr || out_ids == nullptr || out_vals == nullptr || rows == 0u || vocab_local == 0u || top_k == 0u) {
        return;
    }
    const uint32_t K = std::min<uint32_t>(top_k, kDraftHeadMaxTopK);
    for (uint32_t r0 = 0u; r0 < rows; r0 += kDraftHeadChunkRows) {
        const uint32_t cnt = std::min<uint32_t>(kDraftHeadChunkRows, rows - r0);
        for (uint32_t cr = 0u; cr < cnt; ++cr) {
            const uint32_t row  = r0 + cr;
            const float*   lrow = logits + static_cast<size_t>(row) * vocab_local;
            int32_t*       oi   = out_ids + static_cast<size_t>(row) * top_k;
            float*         ov   = out_vals + static_cast<size_t>(row) * top_k;

            std::array<std::array<float, kDraftHeadMaxTopK>, 8>   s_wv{};
            std::array<std::array<int32_t, kDraftHeadMaxTopK>, 8> s_wi{};
            for (uint32_t w = 0u; w < 8u; ++w) {
                s_wv[w].fill(-std::numeric_limits<float>::infinity());
                s_wi[w].fill(-1);
            }

            auto wave_insert_one = [&](uint32_t w, float v, int32_t id) {
                if (id < 0 || !wave2_topk_better(v, id, s_wv[w][K - 1u], s_wi[w][K - 1u])) return;
                uint32_t pos = K - 1u;
                while (pos > 0u && wave2_topk_better(v, id, s_wv[w][pos - 1u], s_wi[w][pos - 1u])) {
                    s_wv[w][pos] = s_wv[w][pos - 1u];
                    s_wi[w][pos] = s_wi[w][pos - 1u];
                    --pos;
                }
                s_wv[w][pos] = v;
                s_wi[w][pos] = id;
            };

            const uint32_t n4 = vocab_local >> 2u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                for (uint32_t base4 = w * 32u; base4 < n4; base4 += 256u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        for (uint32_t lane = 0u; lane < 32u; ++lane) {
                            const uint32_t i4 = base4 + lane;
                            if (i4 >= n4) continue;
                            const uint32_t idx = (i4 << 2u) + j;
                            wave_insert_one(w, lrow[idx], static_cast<int32_t>(idx));
                        }
                    }
                }
            }
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t tail_idx = (n4 << 2u) + lane;
                if (tail_idx < vocab_local) {
                    wave_insert_one(0u, lrow[tail_idx], static_cast<int32_t>(tail_idx));
                }
            }

            // [SINGLE LDS BARRIER on device]
            // Stage 2: Wave 0 reduces `8 * K <= 128` candidates (<= 4 per lane across 32 lanes).
            const uint32_t                         n_cand = 8u * K;
            std::array<std::array<float, 4>, 32>   m_vals{};
            std::array<std::array<int32_t, 4>, 32> m_ids{};
            std::array<float, 32>                  m_bv{};
            std::array<int32_t, 32>                m_bi{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                float   bv = -std::numeric_limits<float>::infinity();
                int32_t bi = -1;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint32_t idx = lane + c * 32u;
                    if (idx < n_cand) {
                        const uint32_t w  = idx / K;
                        const uint32_t p  = idx - w * K;
                        const float    v  = s_wv[w][p];
                        const int32_t  id = s_wi[w][p];
                        m_vals[lane][c]   = v;
                        m_ids[lane][c]    = id;
                        if (wave2_topk_better(v, id, bv, bi)) {
                            bv = v;
                            bi = id;
                        }
                    } else {
                        m_vals[lane][c] = -std::numeric_limits<float>::infinity();
                        m_ids[lane][c]  = -1;
                    }
                }
                m_bv[lane] = bv;
                m_bi[lane] = bi;
            }

            for (uint32_t k = 0u; k < K; ++k) {
                float   wv = -std::numeric_limits<float>::infinity();
                int32_t wi = -1;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    if (wave2_topk_better(m_bv[lane], m_bi[lane], wv, wi)) {
                        wv = m_bv[lane];
                        wi = m_bi[lane];
                    }
                }
                oi[k] = (wi >= 0) ? (wi + vocab_offset) : -1;
                ov[k] = (wi >= 0) ? wv : -std::numeric_limits<float>::infinity();
                if (wi >= 0) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        if (m_bi[lane] == wi) {
                            float   nbv = -std::numeric_limits<float>::infinity();
                            int32_t nbi = -1;
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                if (m_ids[lane][c] == wi) {
                                    m_ids[lane][c]  = -1;
                                    m_vals[lane][c] = -std::numeric_limits<float>::infinity();
                                } else if (wave2_topk_better(m_vals[lane][c], m_ids[lane][c], nbv, nbi)) {
                                    nbv = m_vals[lane][c];
                                    nbi = m_ids[lane][c];
                                }
                            }
                            m_bv[lane] = nbv;
                            m_bi[lane] = nbi;
                        }
                    }
                }
            }
        }
    }
}

// Launchers implemented in `models/qwen4/kernels/qwen4_dflash.hip` (HIP-off stubs in `qwen4_dflash_subframe_stubs.cpp`).
int32_t launch_dflash_slotless_gather_taps(void* hip_stream, const void* d_args, void* out_taps_bf16,
                                           uint32_t rows, uint32_t tap_row_u16);

int32_t launch_dflash_slotless_kv_rope_ring_layers(void* hip_stream, const void* kv_in_bf16, uint64_t layer_stride_elems,
                                                   const DFlashSlotlessKNormPtrs& k_norms, uint32_t num_layers,
                                                   uint32_t rows, uint32_t num_kv_heads, uint32_t head_dim,
                                                   uint32_t ring_cap, float eps, float rope_theta, const void* d_args);

int32_t launch_dflash_cand_select_gumbel_keyed(void* hip_stream, const DFlashKeyedGumbelSelectArgs& a);

int32_t launch_dflash_wave2_block_topk(void* hip_stream, const void* bmax_f32, void* out_list_i32,
                                       void* out_vals_f32_or_null, uint32_t rows, uint32_t nb, uint32_t hot);

int32_t launch_dflash_head_topk_chunked(void* hip_stream, const void* logits_f32, void* out_ids_i32,
                                        void* out_vals_f32, uint32_t rows, uint32_t vocab_local,
                                        uint32_t top_k, int32_t vocab_offset);

} // namespace k_dflash_subframe
} // namespace magneto::qwen4
