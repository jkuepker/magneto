#pragma once

// models/qwen4/kernels/qwen4_dflash_q8.hpp — [P21-W4] DFlash2 draft-loop launch fusion + TP=2 runtime hooks.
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

#include <cstdint>

namespace magneto {
struct Status;
class HipDevice;
class HipStream;
class HipGraphExec;
} // namespace magneto

namespace magneto::qwen4 {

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
