#pragma once

// models/qwen4/kernels/qwen4_dflash_q8.hpp — [P21-W4] DFlash2 draft-loop launch fusion + TP=2 runtime hooks.
// [P29] + MAGNETO_Q4_DF_Q4_OPT_P29: M <= 8 Q4_0 draft-block kernels and the `k_dflash_p29` linear / swiglu entry points, section (4).
// [P29W2] + MAGNETO_Q4_DF_HEAD_GREEDY_P29W2: greedy argmax head + fused TP == 2 wait / merge_top16 (`k_dflash_p29w2`), section (5).
//
// PURE C++ (ZERO <hip/...>): included by the GCC host TUs `qwen4_dflash.cpp` / `qwen4_graph.cpp`, by the device TU
// `qwen4_dflash_q8.hip` (which defines the kernel launchers + MAGNETO_Q4_DFLASH_FUSE_P21), and forward-declared verbatim by
// `models/qwen4/tests/test_p21_w4_runtime.inc`. Streams are opaque `void*` (hipStream_t), exactly like `qwen4_dflash.hpp`'s
// `k_dflash_q8` launchers; the TP=2 hooks only name forward-declared magneto types.
//
// ---------------------------------------------------------------------------------------------------------------------
// (1) MAGNETO_Q4_DFLASH_FUSE_P21 (default 1; "0" disables; read ONCE per process => HipGraph-invariant; host test override).
//
// Every DFlash2 draft layer (`Qwen4DFlashDrafter::block_body`, Q8_0 / Q4_0 mode) ran this pair TWICE (attention conv + MLP conv):
//     launch_linear_q4_0 / launch_linear_q8_0   dyn[T, 2 Kc G] = bf16(x @ Wkp^T)      (`k_q4_linear<8u>`, ~2.7 us, 32 blocks)
//     launch_dflash_dyn_conv_q8 (branch 0)       c[T, H] = dyn_conv(x, dyn, base) + its Q8_0 activation   (`k_w15_dyn_conv_q8`)
// i.e. 10 back-to-back tiny launches per draft step at 5 layers, each separated by a ~3.25 us launch gap. The fused launcher
// below does BOTH in ONE launch, bit for bit:
//   * Block j < G / 16 ("conv block") owns conv groups [16 j, 16 j + 16) = channels [256 j, 256 j + 256): it computes the side-0
//     kernel-projection tiles of tap 0 (dyn columns 16 j ..) and tap 1 (columns G + 16 j ..) in its two wave slots (kW waves each,
//     EXACTLY the split-K / FMA / LDS-reduction order of the unfused linear's block for that tile), writes them to `dyn` (BF16,
//     == the linear's output) AND keeps them in LDS, then runs the W15 dyn_conv + Q8_0 quantization for its 256 channels of the
//     block's 16 rows (textual copy of `k_w15_dyn_conv_q8`, IEEE-strict) reading the dyn values from LDS (the same BF16 bits the
//     unfused conv reads back from global memory).
//   * The remaining blocks compute the side-1 tiles (columns [Kc G, 2 Kc G), two per block) and only write `dyn` (the branch-1
//     `dyn_conv_res_norm` reads them later, unchanged).
//   * Every output column of the linear depends only on its own weight rows and the (read-only) input activation, so computing
//     a tile in a different block / slot is exactly the same arithmetic; the conv of a row only needs dyn of that row.
// HAZARD: the unfused conv overwrites the linear's input activation scratch (a8 / a8s) in place. In one launch other blocks may
// still be reading it, so the fused launcher writes the conv's activation to a SEPARATE region (`a8_out` / `a_scales_out`, which
// must not overlap `a8` / `a_scales`); the caller points the consuming linear at that region (identical bytes => identical
// output). Weight flavours: Q4_0 (bits 4, kW = q4 split waves of (N, K) in {4, 8}) and Q8_0 (bits 8, 4 waves, `k_q8_linear`).
// Contract (`p21_kp_dyn_conv_supported`): T >= 1, H % 512 == 0, H == 16 G (conv group size 16), G % 16 == 0, K_conv in {1, 2},
// x / base_k / c_out / a8 / a8_out 16 B aligned, scales 4 B aligned, branch 0 (pre-conv) only. Violations return
// hipErrorInvalidValue WITHOUT launching (the caller keeps the unfused pair). Graph-capturable (pure kernel launch, fixed args).
// ---------------------------------------------------------------------------------------------------------------------

#include "magneto/types.hpp" // `magneto::Status` is an alias of `armature::Status` (cannot be forward-declared)

#include <cstdint>

namespace magneto {
class HipDevice;
class HipStream;
class HipGraphExec;
} // namespace magneto

namespace magneto::qwen4 {

// ---- [P29W5] Part 1: MAGNETO_Q4_DF_ATTN_1PASS_P29W4 is OPT-IN (unset / empty => 0) ----
// The knob reader `qwen4_df_attn_1pass_p29w4_enabled()` lives in ../kernels/qwen4_dflash.hip (outside this slice's file ownership)
// and parses `qwen4_p29w4_knob_parse` (unset / empty => 1). qwen4_dflash_q8.hip (same device library) therefore runs a static
// initializer BEFORE main that writes MAGNETO_Q4_DF_ATTN_1PASS_P29W4="0" into the process environment when the variable is unset or
// empty, so the reader's once-per-process parse sees "0" => default OFF (step-1 rocprofv3: +46.5 us / proposal when on). An explicit
// value (e.g. "1") is never touched; the test override hook is unchanged. Pure predicate of the resulting rule (CPU-tested):
constexpr bool qwen4_df_attn_1pass_p29w5_default(const char* s) noexcept { return s != nullptr && s[0] != '\0' && s[0] != '0'; }
// true once the static initializer ran (it always runs when this device library is loaded).
bool qwen4_df_attn_1pass_p29w5_default_applied() noexcept;

// ---- (1) MAGNETO_Q4_DFLASH_FUSE_P21 (defined in qwen4_dflash_q8.hip) ----
void     qwen4_dflash_set_fuse_p21_override_for_test(int mode);  // -1 = env / default, 0 = off, else on
bool     q4_dflash_fuse_p21_enabled() noexcept;
uint64_t q4_dflash_fuse_p21_launches_for_test() noexcept;       // successful fused launches (process total)
void     q4_dflash_reset_fuse_p21_launches_for_test() noexcept;

namespace k_dflash_p21 {

inline constexpr uint32_t kP21Group = 32u;  // Q8_0 / Q4_0 group (k)
inline constexpr uint32_t kP21MTile = 16u;  // activation rows per M tile

constexpr uint32_t p21_pad_rows(uint32_t T) noexcept { return (T + kP21MTile - 1u) / kP21MTile * kP21MTile; }
// Split-K wave count of the unfused Q4_0 linear (== `q4_waves` in qwen4_dflash.hip / `k_dflash_q8::q4_split_waves`).
constexpr uint32_t p21_q4_waves(uint32_t N, uint32_t K) noexcept {
    return ((K / kP21Group) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u;
}
// Kernel-projection rows of one conv branch pair: [side(2), tap(K_conv), group(G)].
constexpr uint32_t p21_kp_rows(uint32_t G, uint32_t K_conv) noexcept { return 2u * K_conv * G; }
// Shape contract of `launch_dflash_kp_dyn_conv_q8_p21` (pointer alignment / aliasing are checked by the launcher).
constexpr bool p21_kp_dyn_conv_supported(uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv, uint32_t w_bits) noexcept {
    return T >= 1u && H != 0u && (H % 512u) == 0u && G != 0u && H == 16u * G && (G % 16u) == 0u && (K_conv == 1u || K_conv == 2u) &&
           (w_bits == 4u || w_bits == 8u);
}
// Bytes of the activation block / scale block the fused launch writes to `a8_out` / `a_scales_out` (== k_dflash_q8::q8_act_*).
constexpr uint64_t p21_act_bytes(uint32_t T, uint32_t H) noexcept { return uint64_t(p21_pad_rows(T)) * H; }
constexpr uint64_t p21_act_scale_bytes(uint32_t T, uint32_t H) noexcept {
    return uint64_t(p21_pad_rows(T)) * (H / kP21Group) * 4u;
}

// dyn_out[T, 2 Kc G] (BF16) = linear(a8 / a_scales, w_kp) exactly like launch_linear_q{4,8}_0(.., M = T, N = 2 Kc G, K = H), and
// c_out[T, H] (BF16) + a8_out / a_scales_out (Q8_0 activation of c_out, padded rows zero) exactly like
// launch_dflash_dyn_conv_q8(x, dyn_out, base_k, c_out, a8_out, a_scales_out, T, H, G, K_conv, branch_idx = 0, seq_len).
//   a8 / a_scales   : Q8_0 activation of x (the linear's input), [Mpad, H] int8 / [Mpad / 16][H / 32][16] f32
//   w_kp / w_scales : the [2 Kc G, H] kernel projection, Q4_0 (w_bits 4: packed [N, H / 2] + tiled fp16 scales) or Q8_0
//                     (w_bits 8: int8 [N, H] + fp16 [N, H / 32])
//   x / base_k      : BF16 [T, H] conv input (== the linear's input rows) / BF16 [2, K_conv, H]
// Returns hipGetLastError() (0 == hipSuccess, also for T == 0); bumps the P21 launch counter once per successful launch.
int32_t launch_dflash_kp_dyn_conv_q8_p21(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_kp,
                                         const void* w_kp_scales_f16, uint32_t w_bits, const void* x_bf16,
                                         const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                         void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                         uint32_t seq_len);

} // namespace k_dflash_p21

// ---------------------------------------------------------------------------------------------------------------------
// (3) [P23-W3] MAGNETO_Q4_DFLASH_MEGA_P23 (default 1; a value starting with '0' disables = the exact P22 launch sequence; read
//     ONCE per process => HipGraph-invariant; host test override wins; the CALLER gates on q4_dflash_mega_p23_enabled()).
//
// Every non-first DFlash2 layer input used to cost TWO launches: the producer `launch_dflash_dyn_conv_res_norm_q8` (conv branch 1 +
// residual + RMSNorm -> BF16 x / n + the Q8_0 activation of n, one 256-thread workgroup per row) and its consumer, the P21 kernel
// (kernel-projection linear on that Q8_0 activation + dyn_conv branch 0 of n). The consumer needs the WHOLE normed row in EVERY
// workgroup (the linear's K == H), so the pair cannot be joined without a cross-workgroup dependency -- EXCEPT by redundant
// recompute: B <= 16 rows of H <= 2048 fit one workgroup, so EVERY consumer workgroup re-derives the producer for all of its rows
// into LDS (Q8_0 activation 32 KiB + scales 4 KiB + its own 256 conv channels of n 8 KiB) and runs the unchanged P21 tile / conv
// arithmetic on those LDS bytes. No grid barrier, no atomics, no global read-after-write inside the launch (g_inv = 0).
//   Producer recompute = TEXTUAL copy of k_w15_dyn_conv_res_norm_q8 (branch_idx 1): reference thread v = tid & 255 handles channels
//   v + 256 ri (ri < 8), `b * v + dk * v` (two products + add, contraction off), `+= residual`, `ss = fmaf(acc, acc, ss)` in ri
//   order, the 5-step xor-16..1 wave sum, a 0-seeded sequential 8-wave total by reference thread 0, rsqrtf(tot / H + eps),
//   ((y * inv) * w) -> core f32_to_bf16, amax of one 32-channel group = one reference wave of one ri (5-step fmaxf butterfly),
//   d = amax / 127, inv = d > 0 ? 1 / d : 0, rint + clamp. A 512-thread consumer (Q4_0 kW = 8) runs two reference rows per pass
//   (each 256-thread half has the reference's exact wave / lane mapping); a 256-thread one (Q8_0 / Q4_0 kW = 4) one row per pass.
//   Padded rows [T, 16) get int8 0 / scale 0.0f in LDS (what the producer writes to global).
//   The BF16 x / n outputs (residual stream + normed rows) are written ONLY by workgroup 0 (identical bytes to the producer); the
//   producer's own global Q8_0 activation is NOT written (its only consumer is this launch).
// => 0-bit-diff on out_res, out_norm, dyn_out, c_out, a8_out, a_scales_out vs the unfused pair.
// HAZARD (caller): dyn_out MUST NOT alias rn_dyn (other workgroups may still be reading the producer's conv kernels): the drafter
// ping-pongs the attention / MLP conv kernels between two buffers in MEGA mode. Every output must be disjoint from every input.
// Contract (`p23_res_norm_kp_supported`): the P21 contract + 1 <= T <= 16 (one M tile) + H <= 2048; rn_* non-null, P21 pointer
// alignment. Violations return hipErrorInvalidValue WITHOUT launching. Graph-capturable (pure kernel launch, fixed arguments).
// Per DFlash2 draft round (5 layers): 9 of the ~55 launches go away (the attention res_norm of every layer and the MLP res_norm
// of layers 0..3; layer 0's input rmsnorm and the last layer's final norm stay separate).
// ---------------------------------------------------------------------------------------------------------------------
void     qwen4_dflash_set_mega_p23_override_for_test(int mode);  // -1 = env / default, 0 = off, else on
int      qwen4_dflash_get_mega_p23_override_for_test() noexcept;
bool     q4_dflash_mega_p23_enabled() noexcept;
uint64_t q4_dflash_mega_p23_launches_for_test() noexcept;  // successful fused launches (process total, host enqueues)
void     q4_dflash_reset_mega_p23_launches_for_test() noexcept;

namespace k_dflash_p23 {

inline constexpr uint32_t kP23MaxH    = 2048u;  // LDS sizing of the recomputed rows (16 x 2048 int8 + scales + 16 x 256 BF16)
inline constexpr uint32_t kP23MaxRows = 16u;    // one M tile

constexpr bool p23_res_norm_kp_supported(uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv, uint32_t w_bits) noexcept {
    return k_dflash_p21::p21_kp_dyn_conv_supported(T, H, G, K_conv, w_bits) && T <= kP23MaxRows && H <= kP23MaxH;
}

// == launch_dflash_dyn_conv_res_norm_q8(rn_x, rn_dyn, rn_base_k, rn_residual, rn_norm_w, rn_out_res, rn_out_norm, a8_tmp,
//        as_tmp, T, H, G, K_conv, branch_idx = 1, seq_len, eps)
//    followed by launch_dflash_kp_dyn_conv_q8_p21(a8_tmp, as_tmp, w_kp, w_kp_scales_f16, w_bits, x = rn_out_norm, base_k,
//        dyn_out, c_out, a8_out, a_scales_out, T, H, G, K_conv, seq_len), bit for bit on every output except a8_tmp / as_tmp
//    (never materialized). rn_dyn: the PRODUCER conv's [T, 2 K_conv G] kernels (branch 1 columns read); rn_base_k: its
//    [2, K_conv, H] base. Returns hipGetLastError() (0 also for T == 0); bumps the P23 counter once per successful launch.
int32_t launch_dflash_res_norm_kp_dyn_conv_q8_p23(void* hip_stream, const void* rn_x_bf16, const void* rn_dyn_bf16,
                                                  const void* rn_base_k_bf16, const void* rn_residual_bf16,
                                                  const void* rn_norm_w_bf16, void* rn_out_res_bf16, void* rn_out_norm_bf16,
                                                  float eps, const void* w_kp, const void* w_kp_scales_f16, uint32_t w_bits,
                                                  const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                                  void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                                  uint32_t seq_len);

} // namespace k_dflash_p23

// ---------------------------------------------------------------------------------------------------------------------
// (4) [P29] MAGNETO_Q4_DF_Q4_OPT_P29 (default 1; exactly "0" = the exact pre-P29 kernels; read ONCE per process =>
//     HipGraph-invariant; host test override wins). 0-bit-diff M <= kP29MaxM (8) Q4_0 kernels for the DFlash2 draft block (B = 8).
//
//   (a) AUTOMATIC (no caller change): inside the launchers this file / qwen4_dflash.hpp own, P29 replaces the P27 Q4_0 kernel ONLY
//       where P27 itself would run (MAGNETO_Q4_DF_FUSE_P27 bit set, MAGNETO_Q4_DF_KERN_P25 not selected, Q4_0 weights) AND the
//       launch has M (= T) <= 8 rows (one M tile, gy == 1). It bumps every counter the replaced P27 launch bumps (P21 / P22 / P27)
//       plus the P29 counter, so the P27 / P25 precedence rules and counters of the older tests are unchanged:
//         launch_dflash_kp_dyn_conv_q8_p21          -> k_p29_kp_dyn_conv_q8<kW>
//         launch_dflash_qkv_rope_ring_q8_p22 and
//         launch_dflash_ingest_kv_rope_ring_layers_q8_p22 -> k_p29_qkv_rope_ring<kW>
//       (launch_dflash_res_norm_kp_dyn_conv_q8_p23 -- MEGA_P23, opt-in -- and the Q8_0 / P25 / M > 8 paths are unchanged.)
//   (b) NEW ENTRY POINTS for the Q4_0 launchers that live in the read-only `qwen4_dflash.hip` (o_proj / down / fc-class linears
//       and gate|up|SwiGLU -> Q8_0): `k_dflash_p29::launch_linear_q4_0_p29` / `launch_swiglu_gu_q4_0_to_q8_p29` take EXACTLY the
//       arguments of `k_dflash_q8::launch_linear_q4_0` / `launch_swiglu_gu_q4_0_to_q8` (models/qwen4/src/qwen4_dflash.hpp) and
//       return the same error codes. They run the P29 kernel when the knob is on, p29_linear_applies / p29_swiglu_applies hold
//       and the legacy launcher would have run its P27 kernel (linear: P27 linear bit, MAGNETO_Q4_DFLASH_W13 off, DF_KERN_P25
//       off; swiglu: P27 swiglu bit, DF_KERN_P25 off); otherwise they CALL the legacy launcher (same bytes, same counters).
//       A P29 launch bumps the P29 + P27 counters (the swiglu W14 counter lives in qwen4_dflash.hip and is not bumped).
//
//   Arithmetic (all kernels): the split-K wave count kW (q4_waves), every wave's superblock slice, the q4_group_fma sequence in
//   ascending group order, the wave-ordered LDS sum (v = red[0]; v += red[w]) and every epilogue expression are the P27 / P22 /
//   W14 / W15 ones => outputs are 0-bit-diff vs MAGNETO_Q4_DF_Q4_OPT_P29=0 and rows_exact (row m of an M-row launch == the M = 1
//   launch of that row). What changes (UNMEASURED -- A/B on tatooine before relying on it):
//     * p29 tile chain (linear, swiglu, P21): a two-buffer PING-PONG pipeline (superblock i + 2 is issued right after the FMAs of
//       superblock i, into the buffer they freed) instead of P27's copy-rotated double buffer (whose `cur = nxt` copy waits for the
//       just-issued loads): two superblocks stay in flight across every wait; same register footprint. (P22 keeps the P27 tile
//       functions verbatim, see below.)
//     * M <= 8: the split-K partials of padded rows 8..15 are neither stored to nor reduced from LDS (half the LDS traffic,
//       half the epilogue items, half the LDS footprint);
//     * swiglu -> Q8_0: the SwiGLU epilogue and the Q8_0 quantization are fused (one wave per padded row, lane = column of the
//       32-column group: the exact s_mid value in the exact lane) => 1 LDS-only barrier instead of 2, no s_mid round trip;
//     * P21: the conv-phase inputs (x rows, base kernel) of the block's real rows are loaded together with the first tile
//       superblocks (one memory round trip instead of two serial ones);
//     * P22 (q|k|v + RoPE + ring): the P27 tile functions verbatim (per-call double buffer, no state across passes => the P27
//       kernel's register footprint; an earlier cross-pass dual-stage prefetch spilled at 512 threads and was removed) with the
//       trimmed rows 0..7 partials / LDS (16 + 2 KiB vs 32 + 4 KiB); the RoPE phase covers rows 0..7 only, hoists the per-dim RoPE
//       constants and computes the per-row inv_rms in every thread (one LDS-only barrier fewer, as [P25]).
//   Grids: the legacy grids, padded by pad_gx_avoid_2048_stall (padding workgroups exit before any barrier). LDS-only barriers
//   (`s_wait_dscnt 0; s_barrier`, g_inv = 0), no runtime allocation, pure kernel launches (graph-capturable).
//
// Coordinator wiring (models/qwen4/src/qwen4_dflash.cpp; `#include "../kernels/qwen4_dflash_q8.hpp"` is already there): replace the
// q4 calls `k_dflash_q8::launch_linear_q4_0(` (linear_q8, lin8_at, the fused-q8 down) by `k_dflash_p29::launch_linear_q4_0_p29(` and
// `k_dflash_q8::launch_swiglu_gu_q4_0_to_q8(` by `k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29(` -- same arguments, no other change.
// ---------------------------------------------------------------------------------------------------------------------
void     qwen4_dflash_set_q4_opt_p29_override_for_test(int mode);  // -1 = env / default (on), 0 = off, else on
int      qwen4_dflash_get_q4_opt_p29_override_for_test() noexcept;  // -1 / 0 / 1
bool     q4_dflash_q4_opt_p29_enabled() noexcept;
uint64_t q4_dflash_q4_opt_p29_launches_for_test() noexcept;  // successful P29 kernel launches (process total, host enqueues)
void     q4_dflash_reset_q4_opt_p29_launches_for_test() noexcept;

namespace k_dflash_p29 {

inline constexpr uint32_t kP29MaxM  = 8u;   // rows of the P29 kernels (DFlash2 draft block B = 8, decode ingest)
inline constexpr uint32_t kP29Group = 32u;  // Q8_0 / Q4_0 group (k)

// Split-K wave count of the Q4_0 kernels (== `q4_waves` in qwen4_dflash.hip / `k_dflash_q8::q4_split_waves`).
constexpr uint32_t p29_q4_waves(uint32_t N, uint32_t K) noexcept {
    return ((K / kP29Group) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u;
}
// Shape predicate of the P29 linear (launch_linear_q4_0_p29): 1 <= M <= 8, whole 16-column tiles, K % 512 == 0.
constexpr bool p29_linear_applies(uint32_t M, uint32_t N, uint32_t K) noexcept {
    return M >= 1u && M <= kP29MaxM && N != 0u && (N % 16u) == 0u && K != 0u && (K % 512u) == 0u;
}
// Shape predicate of the P29 gate|up|SwiGLU -> Q8_0 (launch_swiglu_gu_q4_0_to_q8_p29): 1 <= M <= 8, I % 32 == 0, K % 512 == 0 and the
// launcher's kW == 4 (the P27 swiglu shapes, e.g. I = 6144 / 4096 at K = 2048; kW == 8 shapes keep the legacy W14 kernel).
constexpr bool p29_swiglu_applies(uint32_t M, uint32_t I, uint32_t K) noexcept {
    return M >= 1u && M <= kP29MaxM && I != 0u && (I % 32u) == 0u && K != 0u && (K % 512u) == 0u && p29_q4_waves(I, K) == 4u;
}

// == k_dflash_q8::launch_linear_q4_0 (y[M, N] BF16 = Q8_0 activation [Mpad, K] x Q4_0 W[N, K]^T), bit for bit; see (4) above.
int32_t launch_linear_q4_0_p29(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                               const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K);
// == k_dflash_q8::launch_swiglu_gu_q4_0_to_q8 (Q8_0 [Mpad, I] + scales [Mpad / 16][I / 32][16] of silu(gate) * up, padded rows
// zeroed), bit for bit; see (4) above.
int32_t launch_swiglu_gu_q4_0_to_q8_p29(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                        const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales, uint32_t M,
                                        uint32_t I, uint32_t K);

} // namespace k_dflash_p29

// ---------------------------------------------------------------------------------------------------------------------
// (5) [P29W2] MAGNETO_Q4_DF_HEAD_GREEDY_P29W2 (modes 0 / 1 / 2, default 1; exactly "0" / "1" / "2" select a mode, unset / empty /
//     anything else => 1; read ONCE per process => HipGraph-invariant; the host test override wins). DFlash2 head fast paths:
//   0: the exact pre-Wave-2 head (every path below off).
//   1: (a) GREEDY ARGMAX HEAD for greedy single-round proposals (`proposal_body`: T == 0, cut == 0, step_tau <= 0, no P25 table, no
//          chain / gated round / probe) of a drafter whose selector is the identity (`selector_rank == 0`, `softcap <= 0`): the
//          target's per-rank exact argmax ((id, raw logit) per row, `Qwen4DFlashDrafter::ArgmaxProjectFn` or
//          `Qwen4Graph::project_lm_head_argmax_exl3_rank`) replaces sel_proj_ + per-rank top-16 + (P2P top-16 merge) + cand_select;
//          the kernels below emit the packed selector output `cand_select(temp = 0, cum_cut = 0, rank = 0)` would emit.
//      (b) TP == 2 TOP-16 P2P HEAD (every path that still runs it): rank 0 pushes the final-normed rows to rank 1 BEFORE its
//          selector projection (sel_proj_ overlaps rank 1's lm_head shard; same math, same buffers) and its wait-flag + merge pair
//          is ONE launch (`launch_dflash_p2p_wait_merge_top16_p29w2`, 0-bit-diff).
//   2: mode 1 + the greedy argmax head also for `selector_rank > 0` / `softcap > 0` drafters (A/B: pure greedy argmax speed vs the
//      pairwise selector's acceptance; the drafts then differ from the selector's by design).
//
// Exactness contract of the greedy kernels vs `k_dflash_cand_select` (temp 0, cum_cut 0, step_tau 0, min_draft_k 1, rank 0) on the
// candidates the legacy head produces (TP == 1 direct top-16; TP == 2 `k_dflash_p2p_merge_top16`):
//   * per row s and rank r: v = raw_r * output_multiplier; TP == 2 additionally floors a non-finite v to -3.0e38f (merge_sanitize);
//     l = softcap > 0 ? softcap * tanhf(v / softcap) : v (cand_select's softcap_f32, IEEE-strict TU like dflash_ops.hip);
//     gid = id_r + id_offset_r. The candidate is INVALID when gid < 0, gid >= vocab (vocab != 0) or l is non-finite.
//   * winner = df_cand_better order over the valid candidates: larger l, ties -> lower gid (rank 0's shard is lower, so an exact
//     cross-rank tie goes to rank 0). No valid candidate => id 0 (cand_select's initial best_vid).
//   * out_k gets its final value once (cand_select writes 0 first, then s + 1 per emitted step: same final bytes);
//     ids[s] / probs[s] = (winner, 1.0f) for s < out_k;
//     drafting stops right AFTER emitting `eos_token_id` unless ignore_eos (the ONLY stop id cand_select knows; kTokImEnd /
//     kTokEndOfText do not stop it); slots >= out_k are left untouched (cand_select breaks out of its loop).
//   The per-rank argmax equals the head of the legacy per-rank top-16 (value descending, ties -> lower id) whenever the row max is
//   finite, so the outputs are 0-bit-diff for output_multiplier > 0 when no two DIFFERENT raw logits of one shard collide after
//   `* output_multiplier` (always true for a power-of-two multiplier, e.g. 1) and, with softcap > 0 (mode 2 only), after the tanh.
//
// P2P (TP == 2, rank 1 -> rank 0 argmax return): the SAME epoch channel as the top-16 return (`p2p_ctrl_` words, rank 0's
// `p2p_top_recv_` flag line), so every direction stays exactly one push per wait whatever head a proposal runs and
// `p2p_replay_recover` / `p2p_check_errors` / the P21 error staging stay valid unchanged. Payload = parity slot
// (epoch & 1) of kAmSlotBytes inside the receive buffer's payload area: [i32 ids[16] | f32 vals[16]]. SYSTEM release before the
// flag store (push), relaxed-or-acquire SYSTEM spin + one SYSTEM acquire fence (merge), bounded spin => ctrl[2] |= 1 (and the
// counters still advance), exactly `k_dflash_p2p_wait_flag`. 1 workgroup = 1 wave (32 threads): no workgroup barrier at all.
// Every launcher returns hipGetLastError() (0 == hipSuccess); invalid arguments return hipErrorInvalidValue WITHOUT launching.
// ---------------------------------------------------------------------------------------------------------------------
void     qwen4_set_df_head_greedy_p29w2_override_for_test(int mode) noexcept;  // -1 = env / default; 0 / 1 / 2; else -1
int      qwen4_df_head_greedy_p29w2_mode() noexcept;                           // 0 / 1 / 2
bool     qwen4_df_head_greedy_p29w2_enabled() noexcept;                        // mode() > 0
uint64_t qwen4_df_head_greedy_p29w2_launches_for_test() noexcept;  // greedy head output launches (finalize + merge_argmax)
uint64_t qwen4_df_p2p_wait_merge_p29w2_launches_for_test() noexcept;  // fused wait + merge_top16 launches
void     qwen4_reset_df_head_greedy_p29w2_launches_for_test() noexcept;  // resets both counters

// The env parse of MAGNETO_Q4_DF_HEAD_GREEDY_P29W2 (== qwen4_p29_parse_mode(s, 1)); exposed for the CPU tests.
constexpr int qwen4_df_head_greedy_p29w2_parse(const char* s) noexcept {
    if (s != nullptr && s[0] >= '0' && s[0] <= '2' && s[1] == '\0') return int(s[0] - '0');
    return 1;
}

namespace k_dflash_p29w2 {

inline constexpr uint32_t kAmMaxRows     = 16u;   // rows (draft steps) per greedy launch (== kMaxDraftTokens)
inline constexpr uint64_t kAmFlagBytes   = 256u;  // == k_dflash_p2p::kFlagBytes (flag line at the head of the receive buffer)
inline constexpr uint64_t kAmSlotBytes   = 128u;  // one parity slot: [i32 ids[16] | f32 vals[16]]
inline constexpr uint64_t kAmPayloadBytes = 2u * kAmSlotBytes;  // both parity slots (must fit the receive buffer's payload area)
inline constexpr uint32_t kTop16         = 16u;

// TP == 1 greedy head output. ids0 / vals0: [M] rank-0 argmax (rank-local I32 id, raw F32 logit). Writes *out_k (U32),
// out_ids[0, out_k) (I32 global ids) and out_probs[0, out_k) (1.0f) exactly like cand_select (see the contract above; no
// non-finite flooring at TP == 1: the direct top-16 head feeds cand_select raw logits). 1 <= M <= 16.
int32_t launch_dflash_greedy_finalize_p29w2(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t id_offset0,
                                            float output_multiplier, float softcap, uint32_t vocab, int32_t eos_token_id,
                                            uint32_t ignore_eos, uint32_t M, void* out_k_u32, void* out_ids_i32,
                                            void* out_probs_f32);

// TP == 2, rank 1: M (id, raw logit) pairs -> parity slot (ctrl[0] + 1) & 1 of rank 0's fine-grained receive buffer
// `peer_recv` ([flag line kAmFlagBytes | slot 0 | slot 1]), SYSTEM release, then posts epoch ctrl[0] + 1 into the flag word at
// `peer_recv` + 0 and ctrl[0]++ (`ctrl_u64` = rank 1's u64[3] ctrl words, plain local VRAM). 1 <= M <= 16.
int32_t launch_dflash_p2p_push_argmax_p29w2(void* hip_stream, const void* ids_i32, const void* vals_f32, uint32_t M,
                                            void* peer_recv, void* ctrl_u64);

// TP == 2, rank 0: spins until its local flag (`local_recv` + 0) reaches ctrl[1] + 1 (bounded by spin_limit when != 0: timeout
// => ctrl[2] |= 1), SYSTEM acquire, ctrl[1]++, then merges rank 0's (ids0 + id_offset0, vals0) with rank 1's pairs from parity
// slot (ctrl[1] + 1) & 1 (+ id_offset1) per row, with the TP == 2 sanitize, into out_k / out_ids / out_probs (cand_select bytes).
// `relax` = MAGNETO_Q4_DF_P2P_RELAX_P18 (k_dflash_p2p_wait_flag's argument). 1 <= M <= 16.
int32_t launch_dflash_p2p_merge_argmax_p29w2(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t id_offset0,
                                             const void* local_recv, int32_t id_offset1, void* ctrl_u64, uint64_t spin_limit,
                                             uint32_t relax, float output_multiplier, float softcap, uint32_t vocab,
                                             int32_t eos_token_id, uint32_t ignore_eos, uint32_t M, void* out_k_u32,
                                             void* out_ids_i32, void* out_probs_f32);

// == k_dflash_p2p::launch_dflash_p2p_wait_flag(local_flag, ctrl, spin_limit, relax) followed by
//    k_dflash_p2p::launch_dflash_p2p_merge_top16(ids0, vals0, base0, ids1, vals1, base1, n_remote, output_multiplier, out_ids,
//    out_vals, k) in ONE single-wave launch (rows merged one after the other by the same wave with the identical per-row
//    rank count): same epoch advance / error bit on ctrl, 0-bit-diff out_ids / out_vals. n_remote in {0, 16}, k <= 16 (k == 0:
//    the wait alone, like the unfused pair).
int32_t launch_dflash_p2p_wait_merge_top16_p29w2(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                                 uint32_t relax, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                                 const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                                 float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k);

} // namespace k_dflash_p29w2

// ---------------------------------------------------------------------------------------------------------------------
// (6) [P29W4] DFlash2 draft-step fast paths, defined in qwen4_dflash_q8.hip (the knob string parse `qwen4_p29w4_knob_parse` and
//     (1A) MAGNETO_Q4_DF_ATTN_1PASS_P29W4 live in ../kernels/qwen4_dflash.hpp). Default 1 (a value starting with '0' disables),
//     read ONCE per process (HipGraph-invariant), host test override wins, host-side launch counters. 0-bit-diff.
//
// (1B) MAGNETO_Q4_DF_SEL_FAST_P29W4: on the TP == 2 hoisted P2P top-16 head (head_p29w2_ != legacy, i.e. where
//      `launch_dflash_p2p_wait_merge_top16_p29w2` runs) of a GREEDY proposal (temperature <= 0) with K_draft = k <= 8 and selector
//      top_k == 16, the rank-0 wait + merge AND the following `k_dflash::hip_launch_dflash_cand_select` become ONE 256-thread launch
//      (`launch_dflash_p2p_wait_merge_select_p29w4`, kernel k_dflash_p2p_wait_merge_select_p29w4):
//        * wait: wave 0 reads ctrl[1], lane 0 spins on the epoch (bounded => ctrl[2] |= 1), LDS barrier, every thread issues the
//          SYSTEM acquire, ctrl[1] advances (same epoch protocol as the replaced P29W2 kernel);
//        * merge: wave w merges row w with the P29W2 per-row body verbatim and writes it to out_ids / out_vals (cand_ids_dev_ /
//          cand_base_dev_ keep their bytes for the P25 tree table and the P23 probe) AND to LDS;
//        * select: cand_select's step loop for batch 0 (pred_cb / succ_cb x hidden_proj pairwise score with the same strided dot4
//          chain and 16-lane butterfly, softcap) with the reference's serial thread-0 loops replaced by wave-parallel ones
//          (fmaxf / argmax butterflies over a strict total order, expf per lane, the 16-term sum_e as the reference's left fold in
//          slot order), the exact eff_tau / cum_cut / min_draft_k stop rule, out_k / ids / probs (1.0f) for emitted steps only,
//          stop right after eos_token_id unless ignore_eos. Ties, NaN / Inf and invalid ids follow cand_select bit for bit.
//      Contract (`p29w4_sel_fast_supported`): batch_count 1, 1 <= K_draft == k <= 8, top_k >= 16, NOT sampled (stream_temp[0] <= 0),
//      d_step_params == nullptr, out_cand_probs == nullptr, rank <= 256 and rank % 4 == 0, rank == 0 or (hidden_proj, pred_cb,
//      succ_cb) non-null, out_ids / out_probs / out_k non-null, n_remote in {0, 16}. Violations return hipErrorInvalidValue
//      WITHOUT launching (the caller keeps the P29W2 wait + merge + cand_select). Counters: the P29W4 select counter AND the P29W2
//      wait + merge counter (the launch it replaces).
// (1C) MAGNETO_Q4_DF_SWIGLU_W8_P29W4: inside `k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29`, wherever it would launch
//      k_p29_swiglu_gu_q8<4u> (16 waves, 8 KiB LDS), it launches k_p29w4_swiglu_gu_q8_w8 (8 waves, 4 KiB LDS): each wave runs two of
//      the four split-K slice chains of its (tile, gate | up) unit (the identical q4_tile_partial_p29 chain per slice) and the
//      wave-ordered sum stays the left fold ((r0 + r1) + r2) + r3; the fused SwiGLU + Q8_0 epilogue is verbatim (wave w: padded rows
//      w and w + 8). Counters: P29 + P27 (as the replaced launch) + the P29W4 swiglu counter.
// ---------------------------------------------------------------------------------------------------------------------
void     qwen4_set_df_sel_fast_p29w4_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, else on
bool     qwen4_df_sel_fast_p29w4_enabled() noexcept;
uint64_t qwen4_df_sel_fast_p29w4_launches_for_test() noexcept;
void     qwen4_reset_df_sel_fast_p29w4_launches_for_test() noexcept;
void     qwen4_set_df_swiglu_w8_p29w4_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, else on
bool     qwen4_df_swiglu_w8_p29w4_enabled() noexcept;
uint64_t qwen4_df_swiglu_w8_p29w4_launches_for_test() noexcept;
void     qwen4_reset_df_swiglu_w8_p29w4_launches_for_test() noexcept;
void     q4_df_swiglu_w8_p29w4_bump_launch_for_internal() noexcept;  // device-library internal

namespace k_dflash_p29w4 {

inline constexpr uint32_t kSelMaxRowsP29W4 = 8u;   // K_draft rows of the fused select (one wave per merged row)
inline constexpr uint32_t kSelTopKP29W4    = 16u;  // candidates per row (== k_dflash::kDFlashTopK)
inline constexpr uint32_t kSelMaxRankP29W4 = 256u; // selector rank (one s_ph entry per thread)

// The k_dflash::DFlashSelectorLaunchArgs fields the fused select reads (batch 0), as a kernel-argument POD.
struct DfSelArgsP29W4 {
    const void* hidden_proj     = nullptr;  // [K_draft, rank] F32
    const void* pred_cb         = nullptr;  // [vocab_cb, rank] BF16
    const void* succ_cb         = nullptr;  // [vocab_cb, rank] BF16
    const void* anchor_ids      = nullptr;  // [1] I32 (nullptr => anchor id 0, like cand_select without d_step_params)
    void*       out_ids         = nullptr;  // [K_draft] I32
    void*       out_probs       = nullptr;  // [K_draft] F32
    void*       out_k           = nullptr;  // [1] U32
    uint32_t    K_draft         = 0u;
    uint32_t    top_k           = 0u;
    uint32_t    rank            = 0u;
    uint32_t    batch_count     = 1u;
    uint32_t    out_stride      = 0u;
    int32_t     eos_token_id    = -1;
    uint32_t    ignore_eos_mask = 0u;
    uint32_t    min_draft_k     = 1u;
    uint32_t    vocab_cb        = 0u;
    float       softcap         = 0.0f;
    float       step_tau        = 0.0f;
    float       cum_cut         = 0.0f;
    float       temperature     = 0.0f;  // stream_temp[0]
    uint32_t    has_step_params = 0u;    // d_step_params != nullptr
    uint32_t    has_cand_probs  = 0u;    // out_cand_probs != nullptr
};

// From any k_dflash::DFlashSelectorLaunchArgs-shaped struct (template: this header stays free of the core launcher header).
template <class SelArgs>
DfSelArgsP29W4 p29w4_sel_args_from(const SelArgs& s) noexcept {
    DfSelArgsP29W4 a;
    a.hidden_proj     = s.hidden_proj;
    a.pred_cb         = s.pred_cb;
    a.succ_cb         = s.succ_cb;
    a.anchor_ids      = s.anchor_ids;
    a.out_ids         = s.out_ids;
    a.out_probs       = s.out_probs;
    a.out_k           = s.out_k;
    a.K_draft         = s.K_draft;
    a.top_k           = s.top_k;
    a.rank            = s.rank;
    a.batch_count     = s.batch_count;
    a.out_stride      = s.out_stride;
    a.eos_token_id    = s.eos_token_id;
    a.ignore_eos_mask = s.ignore_eos_mask;
    a.min_draft_k     = s.min_draft_k;
    a.vocab_cb        = s.vocab_cb;
    a.softcap         = s.softcap;
    a.step_tau        = s.step_tau;
    a.cum_cut         = s.cum_cut;
    a.temperature     = s.stream_temp[0];
    a.has_step_params = s.d_step_params != nullptr ? 1u : 0u;
    a.has_cand_probs  = s.out_cand_probs != nullptr ? 1u : 0u;
    return a;
}

// Shape / mode predicate of the fused select (the launcher additionally null-checks the P2P / merge pointers).
constexpr bool p29w4_sel_fast_supported(const DfSelArgsP29W4& a, uint32_t k, uint32_t n_remote) noexcept {
    return k >= 1u && k <= kSelMaxRowsP29W4 && a.K_draft == k && a.batch_count == 1u && a.top_k >= kSelTopKP29W4 &&
           !(a.temperature > 0.0f) && a.has_step_params == 0u && a.has_cand_probs == 0u && a.rank <= kSelMaxRankP29W4 &&
           (a.rank % 4u) == 0u &&
           (a.rank == 0u || (a.hidden_proj != nullptr && a.pred_cb != nullptr && a.succ_cb != nullptr)) &&
           a.out_ids != nullptr && a.out_probs != nullptr && a.out_k != nullptr && (n_remote == 0u || n_remote == kSelTopKP29W4);
}

// == k_dflash_p29w2::launch_dflash_p2p_wait_merge_top16_p29w2(local_flag, ctrl, spin_limit, relax, ids0, vals0, base0, ids1, vals1,
//    base1, n_remote, output_multiplier, out_ids, out_vals, k) followed by k_dflash::hip_launch_dflash_cand_select(sel') where sel'
//    is `sel` with cand_ids = out_ids, cand_base = out_vals: same ctrl advance / error bit, same out_ids / out_vals, same packed
//    selector output (out_k / out_ids / out_probs of `sel`), 0-bit-diff. ONE launch (grid 1, block 256).
int32_t launch_dflash_p2p_wait_merge_select_p29w4(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                                  uint32_t relax, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                                  const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                                  float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k,
                                                  const DfSelArgsP29W4& sel);

} // namespace k_dflash_p29w4

// ---------------------------------------------------------------------------------------------------------------------
// (7) [P29W5] TP == 2 sharded DFlash2 body helpers (MAGNETO_Q4_DF_TP2_BODY_P29W5; the knob itself lives in
//     models/qwen4/src/qwen4_dflash.hpp, the body in qwen4_dflash.cpp). Defined in qwen4_dflash_q8.hip.
//
// (7a) `launch_dflash_tp2_copy_rows_p29w5`: ONE pure copy launch for every strided byte move the sharded body needs (no math, no
//      atomics, no barriers: g_inv = 0, PRIV / VSP / SSP = 0). For plane p < planes and row i < rows:
//          src row  sr = src_ring ? (src_row0 + i) % src_ring : src_row0 + i      (same for dst)
//          dst + p * dst_plane_stride + dr * dst_row_pitch + dst_col_off  <-  row_bytes bytes of
//          src + p * src_plane_stride + sr * src_row_pitch + src_col_off
//      Uses 16 B (else 4 B, else 1 B) vectors when every base / offset / pitch / stride / row_bytes allows it. Grid (rows, planes),
//      256 threads. Users: (i) startup column / row slices of the Q4_0 / Q8_0 g32 matrices (`p29w5_*_slice_*` below), (ii) the
//      per-ingest KV mirror: head block r of the rank-0 FULL ring rows [row0, row0 + n) (mod ring_cap) -> rank r's half ring /
//      a packed staging block [planes][n][row] and the packed block -> rank 1's half ring.
//      Returns hipGetLastError() (0 also for an empty copy); null pointers / planes > 65535 return hipErrorInvalidValue WITHOUT
//      launching. Graph-capturable (pure kernel launch, fixed arguments).
// (7b) Slice geometry of the quantized DFlash2 matrices (pure, CPU-tested). A Q4_0 row stores group g at byte
//      64 (g >> 2) + .. (4-group superblocks of 64 B), so a column slice [c0, c0 + kc) with c0 % 128 == 0 and kc % 128 == 0 is the
//      contiguous byte range [c0 / 2, (c0 + kc) / 2) of every row and keeps the in-superblock layout; its tiled fp16 scales
//      [N / 16][G][16] slice to [N / 16][kc / 32][16] (one contiguous run of kc / 32 * 16 halves per 16-row tile). Q8_0: bytes
//      [c0, c0 + kc) of every row, scales [N][G] -> [N][kc / 32] (c0, kc multiples of 32). Row slices of 16-row tiles are contiguous
//      in both layouts (byte offset row0 * row_bytes / row0 * G * 2). The slices are BIT-IDENTICAL to quantizing the BF16 slice
//      directly (every group is quantized on its own), so a sharded linear uses exactly the TP == 1 quantized weights.
// ---------------------------------------------------------------------------------------------------------------------
namespace k_dflash_p29w5 {

struct Tp2CopyRowsP29W5 {
    const void* src              = nullptr;
    void*       dst              = nullptr;
    uint64_t    src_plane_stride = 0u;  // bytes between planes
    uint64_t    dst_plane_stride = 0u;
    uint64_t    src_row_pitch    = 0u;  // bytes between rows
    uint64_t    dst_row_pitch    = 0u;
    uint64_t    src_col_off      = 0u;  // byte offset inside a row
    uint64_t    dst_col_off      = 0u;
    uint64_t    row_bytes        = 0u;  // bytes copied per row
    uint32_t    src_row0         = 0u;
    uint32_t    dst_row0         = 0u;
    uint32_t    src_ring         = 0u;  // 0 = no wrap
    uint32_t    dst_ring         = 0u;
    uint32_t    rows             = 0u;
    uint32_t    planes           = 1u;
};
int32_t launch_dflash_tp2_copy_rows_p29w5(void* hip_stream, const Tp2CopyRowsP29W5& a);

// One 2-D slice: `rows` rows of `row_bytes` starting `src_off` bytes into the source, source / destination pitches in bytes.
struct Tp2SliceP29W5 {
    uint64_t src_off   = 0u;
    uint64_t src_pitch = 0u;
    uint64_t dst_pitch = 0u;
    uint64_t row_bytes = 0u;
    uint32_t rows      = 0u;
};
// Column slice [c0, c0 + kc) of an [N, K] Q4_0 (bits 4) / Q8_0 (bits 8) g32 matrix is representable (see (7b)).
constexpr bool p29w5_col_slice_ok(uint32_t bits, uint32_t N, uint32_t K, uint32_t c0, uint32_t kc) noexcept {
    const uint32_t q = bits == 4u ? 128u : 32u;
    return (bits == 4u || bits == 8u) && N != 0u && (N % 16u) == 0u && kc != 0u && (K % q) == 0u && (c0 % q) == 0u &&
           (kc % q) == 0u && uint64_t(c0) + kc <= K;
}
// Weight bytes of the column slice.
constexpr Tp2SliceP29W5 p29w5_col_slice_w(uint32_t bits, uint32_t N, uint32_t K, uint32_t c0, uint32_t kc) noexcept {
    Tp2SliceP29W5 s;
    const uint64_t div = bits == 4u ? 2u : 1u;
    s.src_off   = c0 / div;
    s.src_pitch = K / div;
    s.dst_pitch = kc / div;
    s.row_bytes = kc / div;
    s.rows      = N;
    return s;
}
// fp16 scale bytes of the column slice (Q4_0: tiled [N / 16][G][16]; Q8_0: [N][G]).
constexpr Tp2SliceP29W5 p29w5_col_slice_s(uint32_t bits, uint32_t N, uint32_t K, uint32_t c0, uint32_t kc) noexcept {
    Tp2SliceP29W5  s;
    const uint64_t G = K / 32u, g0 = c0 / 32u, gc = kc / 32u;
    const uint64_t lane = bits == 4u ? 16u : 1u;  // halves per (tile row, group)
    s.src_off   = g0 * lane * 2u;
    s.src_pitch = G * lane * 2u;
    s.dst_pitch = gc * lane * 2u;
    s.row_bytes = gc * lane * 2u;
    s.rows      = bits == 4u ? N / 16u : N;
    return s;
}
// Row slice [row0, row0 + n) (16-row tiles): byte offset / size of the weights and of the scales.
constexpr uint64_t p29w5_row_bytes_w(uint32_t bits, uint32_t K) noexcept { return bits == 4u ? uint64_t(K) / 2u : uint64_t(K); }
constexpr uint64_t p29w5_row_bytes_s(uint32_t K) noexcept { return uint64_t(K / 32u) * 2u; }
constexpr bool     p29w5_row_slice_ok(uint32_t N, uint32_t row0, uint32_t n) noexcept {
    return n != 0u && (row0 % 16u) == 0u && (n % 16u) == 0u && uint64_t(row0) + n <= N;
}

} // namespace k_dflash_p29w5
uint64_t qwen4_df_tp2_copy_p29w5_launches_for_test() noexcept;  // successful copy launches (process total, host enqueues)
void     qwen4_reset_df_tp2_copy_p29w5_launches_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// (8) [P29W6] TP == 2 sharded DFlash2 body fast paths (defined in qwen4_dflash_q8.hip). (8a) MAGNETO_Q4_DF_SWIGLU_TP2_P29W6: default 1
//     (unset / empty / anything not starting with '0'; a leading '0' disables: qwen4_p29w6_knob_parse). (8b)
//     MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6: opt-in, default 0 (non-empty and leading char != '0' enables; pruned after A/B #19894: the
//     single-block 33 KB LDS AR + conv regressed -15.3 tok/s sum). Both read ONCE per process (HipGraph-invariant), host test
//     override wins (-1 = env / default, 0 = off, anything else = on), host-side launch counters. Both paths are 0-bit-diff.
//
// (8a) MAGNETO_Q4_DF_SWIGLU_TP2_P29W6: TP == 2 halves the drafter MLP width (I = 6144 -> I / 2 = 3072 at K = H = 2048). The split-K
//      wave count p29_q4_waves(3072, 2048) is 8 (6144: 4), so `p29_swiglu_applies` (kW == 4 only) failed and the sharded MLP ran the
//      legacy k_q4_swiglu_gu_q8_w14<8u> (~19.7 us x 5 per proposal, rocprofv3 p29w5_df_lru). Inside
//      `k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29`, wherever `p29w6_swiglu_w8_applies` holds (M <= 8, kW == 8), the P29 knob is
//      on and MAGNETO_Q4_DF_KERN_P25 is off (the exact shapes / conditions where the legacy launcher runs W14<8u>), it launches
//      k_p29w6_swiglu_gu_q8_w8: the k_p29_swiglu_gu_q8 design at kW = 8 with 16 waves (512 threads, 16 KiB LDS): unit u = wave / 4
//      (tile u >> 1 of the 32-column group, matrix u & 1), wave wl = wave % 4 runs the split-K slices wl and wl + 4 ONE AFTER THE
//      OTHER through the unchanged q4_tile_partial_p29<8u> chain (only one accumulator set live: the P29 <4u> register footprint),
//      each slice into its own LDS partial; the 8-slice wave-ordered left fold v = red[0]; v += red[1..7] and the fused SwiGLU + Q8_0
//      epilogue (wave = padded row) are k_p29_swiglu_gu_q8's verbatim => 0-bit-diff vs W14<8u> (same slices: G / 8 groups per slice,
//      same ascending q4_group_fma sequence, same 8-wave sum, same bf16 rounding, same quantizer). Counter: ONLY the P29W6 swiglu
//      counter (the P29 counter keeps counting p29_swiglu_applies launches, which the existing P29 / P29W4 tests assert for the kW == 8
//      shape I = K = 2048; the W14 counter lives in qwen4_dflash.hip and is not bumped, like every P29 swiglu launch).
//      The existing `p29_swiglu_applies` predicate (kW == 4) and the P29W4 W8 knob path (kW == 4) are unchanged.
//
// (8b) MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6 (opt-in, default 0; caller-gated: `Qwen4DFlashDrafter::tp2_body_p29w5`): the 9 per-block pairs
//          k_p2p::launch_p2p_allreduce(o, o)  (BF16 [B, H], 1 block x 512 threads, one main-channel epoch)
//          k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8(o, dyn, base, residual, norm_w, out_res, n, a8, a8s, B, H, G, Kc,
//                                                          branch_idx = 1, seq_len, eps)
//      (attention res_norm of every layer, MLP res_norm of layers 0 .. L - 2) become ONE launch,
//      `launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6` (kernel k_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6, grid 1, block 512):
//        * AllReduce = k_p2p_allreduce_2rank<BF16, BF16, no residual> of a num_blocks == 1 state, block 0, verbatim protocol: epoch =
//          seq[0] + 1 read by every wave first, parity = epoch & 1, 16 B pushes of the whole local partial into
//          peer_recv + parity * slot_bytes, per-wave SYSTEM release + LDS-only barrier, thread 0 RELEASE / SYSTEM store of the epoch
//          into the peer's flag [parity][block 0] and seq[0] = epoch, wait on the local flag, F32 sum in FIXED rank order
//          (x_rank0 + x_rank1), one RNE to BF16 (the p2p rounding). ONE epoch on the main channel, identical wire bytes / flag words /
//          seq word => it interleaves freely with plain `launch_p2p_allreduce` calls on the same state (the block-input AllReduce, the
//          last layer's MLP AllReduce, `tp2_balance_p29w5`, `p2p_replay_recover`), on either rank, eager or captured.
//          Wait: wave 0 spins (bounded by spin_limit when != 0, s_sleep(1) per failed poll when spin_sleep != 0; timeout => the
//          state's error word |= err_bit) and publishes the verdict through LDS (barriers follow, so no wave may return alone); on
//          success every wave re-observes the (monotone) flag and issues its own SYSTEM acquire (`p2p_acquire_observed_flag`); on
//          timeout the whole block returns before writing any output (like the unfused AllReduce skipping its output).
//        * The reduced rows stay in LDS (B x H BF16 <= 32 KiB), so dyn_conv's row t - 1 never goes through global memory; they are
//          stored to `x_out_bf16` only when it is non-null (the drafter passes nullptr: nothing reads the reduced o afterwards).
//        * dyn_conv (branch 1) + residual + RMSNorm -> BF16 out_res / out_norm + Q8_0 a8 / a_scales = k_w15_dyn_conv_res_norm_q8 bit
//          for bit: wave w handles row t = w >> 1 and the reference waves [4 (w & 1), 4 (w & 1) + 4) of that row's 256-thread
//          reference block (lane == reference lane, so every 32-channel quantization group is one of OUR waves): per reference thread
//          `b * v + dk * v` (two products + add, contraction off), tap 1 only for K_conv >= 2 && t % seq_len > 0, `+= residual`,
//          ss = fmaf(acc, acc, ss) in ri order, the xor-16..1 wave sum, the 0-seeded sequential 8-wave total, rsqrtf(tot / H + eps)
//          (every thread evaluates it: the P25 twin's exact rule), ((y * inv) * w) -> core f32_to_bf16, the 0-seeded fmaxf butterfly,
//          d = amax / 127, inv = d > 0 ? 1 / d : 0, rint + clamp. Padded rows [T, 16) get int8 0 / scale 0.0f (the reference grid is
//          Mpad = 16 rows). ONE barrier for all rows (the reference: 2 per row).
//      => o (when stored), out_res, out_norm, a8 [16, H], a_scales [H / 32][16] 0-bit-diff vs the unfused pair, rank0 == rank1.
//      Contract (`p29w6_ar_res_norm_supported` + launcher checks): 1 <= T <= 8, H % 512 == 0, H <= 2048, K_conv in {1, 2}, G != 0;
//      the state is connected with num_blocks == 1 and T * H * 2 <= slot_bytes; in / x_out / a8 16 B aligned, a_scales 4 B aligned;
//      x_out may alias `in` only exactly; outputs pairwise disjoint. Violations return hipErrorInvalidValue WITHOUT launching (and
//      without touching the epoch: the caller keeps the unfused pair). Graph-capturable (pure kernel launch, fixed arguments).
//      Scope: the 10th main-channel call (the last layer's MLP AllReduce, followed by the plain BF16 final norm) and the block-input
//      AllReduce (followed by rmsnorm -> q8) stay plain launch_p2p_allreduce calls; 1 + 2 L epochs per block are unchanged.
// ---------------------------------------------------------------------------------------------------------------------
// Knob string rule of the default-ON (8a) MAGNETO_Q4_DF_SWIGLU_TP2_P29W6 (CPU-tested): unset / empty => on, a leading '0' => off,
// anything else => on. (8b) MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6 does NOT use it (opt-in: non-empty and leading char != '0' enables).
constexpr bool qwen4_p29w6_knob_parse(const char* s) noexcept { return s == nullptr || s[0] != '0'; }

void     qwen4_set_df_swiglu_tp2_p29w6_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, else on
int      qwen4_get_df_swiglu_tp2_p29w6_override_for_test() noexcept;          // -1 / 0 / 1
bool     qwen4_df_swiglu_tp2_p29w6_enabled() noexcept;                        // override / cached env (default 1)
uint64_t qwen4_df_swiglu_tp2_p29w6_launches_for_test() noexcept;
void     qwen4_reset_df_swiglu_tp2_p29w6_launches_for_test() noexcept;

void     qwen4_set_df_tp2_fuse_ar_p29w6_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, else on
int      qwen4_get_df_tp2_fuse_ar_p29w6_override_for_test() noexcept;          // -1 / 0 / 1
bool     qwen4_df_tp2_fuse_ar_p29w6_enabled() noexcept;                        // override / cached env (opt-in, default 0)
uint64_t qwen4_df_tp2_fuse_ar_p29w6_launches_for_test() noexcept;
void     qwen4_reset_df_tp2_fuse_ar_p29w6_launches_for_test() noexcept;
void     q4_df_swiglu_tp2_p29w6_bump_launch_for_internal() noexcept;  // device-library internal
void     q4_df_tp2_fuse_ar_p29w6_bump_launch_for_internal() noexcept;  // device-library internal

// ---------------------------------------------------------------------------------------------------------------------
// (9) [P32] MAGNETO_Q4_DF_TP2_F32_AR_P32 (opt-in default 0 after P32 Slot 1 pruning; ONLY the exact string "1" enables; unset / "" / "0" / anything else => off;
//     read ONCE per process => HipGraph-invariant; the host test override wins: -1 = env / default, 0 = off, else on).
//     TP == 2 sharded DFlash2 body: the column-sharded o_proj / down_proj partials stay F32 (the linear epilogue stores the raw
//     split-K sum instead of its BF16 RNE), the in-graph P2P AllReduce reduces F32 -> BF16 (y = bf16(f32(p0) + f32(p1)), ONE rounding
//     like the TP == 1 linear's single BF16 store) instead of bf16(p0) + bf16(p1) -> BF16 (THREE roundings: the double-rounding drift
//     that flipped a FITQ draft token). The decision is latched at Qwen4DFlashDrafter create (the AllReduce payload is B * H * 4).
//     Launchers (F32 [M, N] out, M <= 8): launch_linear_q4_0_f32_p32 (P29 chain ONLY: returns hipErrorInvalidValue WITHOUT launching
//     when !p29_linear_applies or the P29 knob is off: the caller keeps the BF16 path) / launch_linear_q8_0_f32_p32 (k_q8_linear chain).
//     Counter: successful F32-output linear launches (process total, host enqueues).
// ---------------------------------------------------------------------------------------------------------------------
constexpr bool qwen4_p32_knob_parse(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
static_assert(!qwen4_p32_knob_parse(nullptr) && !qwen4_p32_knob_parse("") && qwen4_p32_knob_parse("1") &&
                  !qwen4_p32_knob_parse("00") && !qwen4_p32_knob_parse("0x") && !qwen4_p32_knob_parse("0") &&
                  !qwen4_p32_knob_parse("11"),
              "P32: opt-in default OFF — only exact \"1\" enables MAGNETO_Q4_DF_TP2_F32_AR_P32");

void     qwen4_set_df_tp2_f32_ar_p32_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, else on
int      qwen4_get_df_tp2_f32_ar_p32_override_for_test() noexcept;          // -1 / 0 / 1
bool     qwen4_df_tp2_f32_ar_p32_enabled() noexcept;                        // override / cached env (default 0)
uint64_t qwen4_df_tp2_f32_ar_p32_launches_for_test() noexcept;              // F32-output linear launches
void     qwen4_reset_df_tp2_f32_ar_p32_launches_for_test() noexcept;
void     q4_df_tp2_f32_ar_p32_bump_launch_for_internal() noexcept;  // device-library internal

namespace k_dflash_p29 {
// [P32] y[M, N] F32 = Q8_0 activation [Mpad, K] x Q4_0 W[N, K]^T: exactly launch_linear_q4_0_p29's P29 chain (same grid / waves / wave-ordered
// sum) with the raw F32 sum stored (no BF16 RNE). Needs q4_dflash_q4_opt_p29_enabled() && p29_linear_applies(M, N, K) (checked inside;
// otherwise hipErrorInvalidValue WITHOUT launching). out_f32 16 B aligned.
int32_t launch_linear_q4_0_f32_p32(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                                   const void* w_scales_f16, void* out_f32, uint32_t M, uint32_t N, uint32_t K);
} // namespace k_dflash_p29

namespace k_dflash_q8 {
// [P32] y[M, N] F32 = Q8_0 activation x Q8_0 W^T: k_q8_linear's chain, raw F32 sum stored. 1 <= M <= 8 only (else hipErrorInvalidValue).
int32_t launch_linear_q8_0_f32_p32(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8,
                                   const void* w_scales_f16, void* out_f32, uint32_t M, uint32_t N, uint32_t K);
} // namespace k_dflash_q8

namespace k_dflash_p29 {
// (8a) Shape predicate of the P29W6 kW == 8 gate|up|SwiGLU -> Q8_0 (inside launch_swiglu_gu_q4_0_to_q8_p29): 1 <= M <= 8, I % 32 == 0,
// K % 512 == 0 and the launcher's kW == 8 (e.g. the TP == 2 shard I = 3072 at K = 2048; kW == 4 shapes keep p29_swiglu_applies).
constexpr bool p29w6_swiglu_w8_applies(uint32_t M, uint32_t I, uint32_t K) noexcept {
    return M >= 1u && M <= kP29MaxM && I != 0u && (I % 32u) == 0u && K != 0u && (K % 512u) == 0u && p29_q4_waves(I, K) == 8u;
}
static_assert(p29w6_swiglu_w8_applies(8u, 3072u, 2048u) && !p29_swiglu_applies(8u, 3072u, 2048u),
              "TP == 2 shard I = 3072: kW == 8 (P29W6), not the kW == 4 P29 kernel");
static_assert(!p29w6_swiglu_w8_applies(8u, 6144u, 2048u) && p29_swiglu_applies(8u, 6144u, 2048u),
              "TP == 1 I = 6144: kW == 4 (P29), not P29W6");
} // namespace k_dflash_p29

namespace k_dflash_p29w6 {

inline constexpr uint32_t kArMaxRowsP29W6 = 8u;     // rows (B) of the fused AllReduce + res_norm (LDS: 8 x 2048 BF16 = 32 KiB)
inline constexpr uint32_t kArMaxHP29W6    = 2048u;  // H bound (== k_w15_dyn_conv_res_norm_q8's 8 channels per reference thread)
inline constexpr uint32_t kArThreadsP29W6 = 512u;   // == k_p2p::kP2PTinyThreads (the num_blocks == 1 main-channel block)

// One rank's k_p2p::P2PAllReduceState main channel as raw pointers (block 0 of a num_blocks == 1 state). Build it with
// `p29w6_ar_from_state` (header-only; this header stays free of the core P2P header).
struct DfArP29W6 {
    void*       peer_recv              = nullptr;  // peer.recv base (P2P pointer), [2 parity][slot_bytes]
    const void* local_recv             = nullptr;  // own recv base (written by the peer)
    void*       peer_flags             = nullptr;  // peer.flags base (u64 words)
    void*       local_flags            = nullptr;  // own flags base (u64 words, written by the peer)
    void*       seq                    = nullptr;  // own ctrl seq[] (u64); seq[0] = block 0
    void*       err                    = nullptr;  // own error word (u32)
    uint64_t    slot_bytes             = 0u;       // per-parity payload capacity
    uint64_t    flag_parity_stride_u64 = 0u;       // u64 words from flag[0][block 0] to flag[1][block 0] (kP2PMaxBlocks * stride)
    uint64_t    spin_limit             = 0u;       // 0 = unbounded
    uint32_t    spin_sleep             = 0u;       // MAGNETO_Q4_P2P_SPIN_SLEEP (k_p2p::p2p_spin_sleep())
    uint32_t    rank                   = 0u;       // 0 / 1 (fixed reduction order x_rank0 + x_rank1)
    uint32_t    err_bit                = 0u;       // k_p2p::kP2PErrSpinTimeout
    uint32_t    num_blocks             = 0u;       // the state's main-channel grid (must be 1)
};

// From a connected k_p2p::P2PAllReduceState (template: no core header here). Pass k_p2p::kP2PMaxBlocks * k_p2p::kP2PFlagStrideU64,
// k_p2p::kP2PCtrlSeqBytes, k_p2p::kP2PErrSpinTimeout and k_p2p::p2p_spin_sleep().
template <class P2PState>
DfArP29W6 p29w6_ar_from_state(const P2PState& s, uint64_t flag_parity_stride_u64, uint64_t err_off_bytes, uint32_t err_bit,
                              uint32_t spin_sleep) noexcept {
    DfArP29W6   a;
    void* const ctrl         = const_cast<void*>(static_cast<const void*>(s.ctrl.dev_ptr()));
    a.peer_recv              = const_cast<void*>(static_cast<const void*>(s.peer_recv.dev_ptr));
    a.local_recv             = static_cast<const void*>(s.recv.dev_ptr());
    a.peer_flags             = const_cast<void*>(static_cast<const void*>(s.peer_flags.dev_ptr));
    a.local_flags            = const_cast<void*>(static_cast<const void*>(s.flags.dev_ptr()));
    a.seq                    = ctrl;
    a.err                    = ctrl != nullptr ? static_cast<void*>(static_cast<uint8_t*>(ctrl) + err_off_bytes) : nullptr;
    a.slot_bytes             = s.slot_bytes;
    a.flag_parity_stride_u64 = flag_parity_stride_u64;
    a.spin_limit             = s.spin_limit;
    a.spin_sleep             = spin_sleep;
    a.rank                   = s.rank > 0 ? static_cast<uint32_t>(s.rank) : 0u;
    a.err_bit                = err_bit;
    a.num_blocks             = s.num_blocks;
    return a;
}

// The k_w15_dyn_conv_res_norm_q8 (branch_idx 1) arguments; `in_bf16` is the AllReduce's local partial (the conv input x is the
// reduced block).
struct DfArResNormP29W6 {
    const void* in_bf16       = nullptr;  // [T, H] local partial (16 B aligned)
    void*       x_out_bf16    = nullptr;  // optional [T, H] reduced rows (nullptr = not stored); may alias in_bf16 exactly
    const void* dyn_kp_bf16   = nullptr;  // [T, 2 K_conv G] conv kernels (branch 1 columns read)
    const void* base_k_bf16   = nullptr;  // [2, K_conv, H]
    const void* residual_bf16 = nullptr;  // [T, H]
    const void* norm_w_bf16   = nullptr;  // [H]
    void*       out_res_bf16  = nullptr;  // [T, H]
    void*       out_norm_bf16 = nullptr;  // [T, H]
    void*       a8            = nullptr;  // [16, H] int8 (rows >= T zeroed; 16 B aligned)
    void*       a_scales_f32  = nullptr;  // [H / 32][16] f32 (rows >= T zeroed)
    uint32_t    T = 0u, H = 0u, G = 0u, K_conv = 0u, seq_len = 0u;
    float       eps = 0.0f;
};

constexpr bool p29w6_ar_res_norm_supported(uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv) noexcept {
    return T >= 1u && T <= kArMaxRowsP29W6 && H != 0u && (H % 512u) == 0u && H <= kArMaxHP29W6 && G != 0u &&
           (K_conv == 1u || K_conv == 2u);
}
static_assert(p29w6_ar_res_norm_supported(8u, 2048u, 128u, 2u), "the Qwen4 DFlash2 block (B = 8, H = 2048, G = 128, K_conv = 2)");

// == k_p2p::launch_p2p_allreduce(state, {in, out = x, BF16 -> BF16, T * H elements}) followed by
//    k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8(x, dyn, base_k, residual, norm_w, out_res, out_norm, a8, a_scales, T, H, G,
//    K_conv, branch_idx = 1, seq_len, eps), in ONE launch, see (8b). Returns hipGetLastError() (0 == hipSuccess); contract
//    violations return hipErrorInvalidValue WITHOUT launching. Bumps the P29W6 fuse counter once per successful launch.
int32_t launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(void* hip_stream, const DfArP29W6& ar, const DfArResNormP29W6& a);

} // namespace k_dflash_p29w6

// ---------------------------------------------------------------------------------------------------------------------
// (2) MAGNETO_Q4_TP2_LAUNCH_SYNC_P21 (default 1; "0" = the exact legacy serial launch order). Defined in
// `models/qwen4/src/qwen4_graph.cpp` (see the [P21-W4] notes there); read once per process, host test override.
//   qwen4_tp2_launch_graph_pair : submits g0 on s0 (calling thread, d0) and g1 on s1 (the owner's persistent rank-1 launcher
//                                 thread, d1) CONCURRENTLY and returns once BOTH hipGraphLaunch calls returned on the host
//                                 (stream-ordered: later enqueues on s0 / s1 follow g0 / g1). Leaves d1 current (legacy
//                                 for_each_rank contract). Knob off / no launcher: legacy serial order (rank 1 only after rank 0
//                                 launched successfully). `owner` keys the launcher (one per Qwen4Graph; tests use any address).
//   qwen4_tp2_launcher_prepare  : starts the owner's launcher (Qwen4Graph::create; never on the hot path).
//   qwen4_tp2_launcher_prewake  : asks an idle launcher to spin for an imminent job (no-op when absent / knob off).
//   qwen4_tp2_launcher_release  : joins + destroys the owner's launcher (Qwen4Graph::~Qwen4Graph; idempotent).
// Counters (process totals): concurrent paired launches, serial paired launches, launcher threads started, pre-wakes delivered,
// forward_tokens TP=2 P2P error-word stagings done by the P21 knob (spin-bounded runs only).
// ---------------------------------------------------------------------------------------------------------------------
void     qwen4_set_tp2_launch_sync_p21_override_for_test(int mode);  // -1 = env / default, 0 = off, else on
bool     qwen4_tp2_launch_sync_p21_enabled() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_launches_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_serial_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_activations_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_prewakes_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_err_staged_for_test() noexcept;
Status   qwen4_tp2_launch_graph_pair(const void* owner, HipDevice& d0, HipStream& s0, const HipGraphExec& g0, HipDevice& d1,
                                     HipStream& s1, const HipGraphExec& g1);
Status   qwen4_tp2_launcher_prepare(const void* owner);
void     qwen4_tp2_launcher_prewake(const void* owner) noexcept;
void     qwen4_tp2_launcher_release(const void* owner) noexcept;
bool     qwen4_tp2_launcher_active_for_test(const void* owner) noexcept;

// [P21-W4] DFlash2 TP=2 P2P error-word stagings done instead of `p2p_check_errors`' two pageable download_syncs (spin-bounded
// runs only; defined in qwen4_dflash.cpp).
uint64_t qwen4_dflash_p21_err_staged_for_test() noexcept;

} // namespace magneto::qwen4
