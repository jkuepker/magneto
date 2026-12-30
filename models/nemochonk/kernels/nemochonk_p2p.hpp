#pragma once

// models/nemochonk/kernels/nemochonk_p2p.hpp -- NemoChonk TP = 2 P2P collectives built on the PUBLIC fields of
// `k_p2p::P2PAllReduceState` (core/kernels/p2p_allreduce.hpp; core is not modified), plus the host knobs of the W4
// decode GEMV (`k_nc_gemv`, nemochonk_linear.hip).
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header. Kernels live in nemochonk_p2p.hip (NOT `*_wmma*`, so it compiles
// IEEE-strict: `-fno-fast-math -ffp-contract=off`). Conventions as in nemochonk_linear.hpp / nemochonk_wide_gdp.hpp:
// BF16 = raw uint16 bits (RNE, NaN -> quiet NaN), argument errors -> Status::Err(InvalidArgument) WITHOUT enqueuing
// anything (no epoch / counter advanced on this rank), num_tokens / num_rows == 0 -> symmetric no-op (Ok, no launch).
//
// Channel ownership on one state (all three interleave freely with every core call on the same state):
//   wide_fused   : the 1wg channel (recv [2 * slot_bytes, + 2 * kP2P1wgSlotBytes), flags bank 1 (kP2P1wgFlagsOffsetU64),
//                  ctrl seq1wg line (kP2PCtrlSeq1wgOffset)); index t <-> token t <-> data region t <-> flag t <-> seq1wg[t]
//                  is the core FIXED map, every index is its own one-block parity protocol.
//   bulk_bf16    : the mode-2 / 3 bulk channel (recv bulk region [2 * slot_bytes + kP2P1wgRecvBytes, + slot_bytes), flags
//                  bank 3 [data, ack] (kP2PBulkFlagsOffsetU64), ctrl bulk counter (kP2PCtrlBulkOffset)) with the core
//                  cross-mode guard (the gate also waits for the peer's mode-4 pipe acks >= our pipe counter).
//   argmax_2rank : the MAIN channel (recv [0, 2 * slot_bytes), flags bank 0, seq[0 .. num_blocks)); fixed grid =
//                  state.num_blocks, every block handshakes, so seq[b] / the data parity stay in lockstep with
//                  launch_p2p_allreduce and every other main-channel kernel.
// Both ranks MUST issue the same sequence of calls with the same symmetric arguments (num_tokens, hidden, num_streams,
// num_reads, num_rows, capture status); every route decision below is a pure function of those + the symmetric state.

#include "nemochonk_wide_gdp.hpp"
#include "p2p_allreduce.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// ---- W4 decode GEMV knobs (defined in nemochonk_linear.hip) ---------------------------------------------------------
// MAGNETO_NC_GEMV_W4 (default 1; exactly "0" = the legacy `k_nc_gemv` kernel): launch_nc_gemv runs `k_nc_gemv_w4`
// (row bounds hoisted out of the K loop, FP8 decoded one 4-byte word at a time straight into 4 fmaf per (row, m)
// instead of a live wf[kRW][16] tile, the next chunk's uint4 weights prefetched into registers across the c16 loop,
// FP8-only kernel flavour when every segment is FP8, kRW up to 8 for M = 1 lm_head shapes). The per-output fmaf chain
// (lanes per row L = lpr(K), chunk order c16 = g, g + L, ..., element order 0..15, xor butterfly, store lane) is the
// legacy one verbatim: outputs are 0-bit-diff vs "0" for every M = 1..16, segment mix and kRW.
// Read once and cached; the test override wins (-1 = env / default, 0 = legacy, other = W4).
bool nc_gemv_w4_enabled() noexcept;
void nc_set_gemv_w4_override_for_test(int mode) noexcept;
// MAGNETO_NC_GEMV_W4_RW (default unset / "0" = heuristic; 1 | 2 | 4 | 8): rows per lane-group of the W4 kernel (a sweep
// knob for tatooine; results are bit-identical for every value). Clamped to what the M bucket supports (kRW = 8 only for
// M = 1 with all-FP8 segments, M >= 8 caps at 2). Read once and cached; the test override wins (-1 = env, 0 = heuristic).
void nc_set_gemv_w4_rw_override_for_test(int rw) noexcept;
// The kRW the W4 kernel uses for one launch (heuristic / knob as above; exposed for tests and the bench).
uint32_t nc_gemv_w4_rows_per_lane(uint32_t M, uint64_t total_rows, bool all_fp8) noexcept;

// ---- (a) fused P2P AllReduce + wide residual write + 0..2 read_rmsnorm (decode T <= 16) -----------------------------
// y      = bf16_rne(f32(update_rank0) + f32(update_rank1))           (fixed rank order on BOTH ranks)
// update = y                                                          (stored in place, == the in-place BF16
//                                                                       launch_p2p_allreduce of the 2-launch path)
// then exactly launch_wide_residual_fused(streams, {y, extra, logits, max_forget}, reads, ...): streams / outputs are
// 0-bit-diff vs `launch_p2p_allreduce(update -> update, BF16) + launch_wide_residual_fused` and rank0 == rank1 bit-exact.
// Fused route (ONE kernel, grid = T blocks x 256 threads, 1wg channel) iff nc_p2p_wide_fused_supported(); otherwise the
// call runs that 2-launch reference sequence itself (main channel), so the function is valid for every T.
inline constexpr uint32_t kNcP2PWideMaxTokens = k_p2p::kP2P1wgMaxTokens;  // 16
inline constexpr uint32_t kNcP2PWideStreams   = 3u;                       // NemoChonk wide residual (S)
inline constexpr uint32_t kNcP2PWideMaxHidden = 4096u;                    // 256 threads x 8 x 2 chunks; 8 KiB 1wg region
// Pure function of symmetric inputs: state connected with the 1wg channel on both sides, 1 <= T <= 16, num_streams == 3,
// hidden % 8 == 0, 8 <= hidden <= 4096 (hidden * 2 <= kP2P1wgTokenBytes), num_reads <= 2.
bool nc_p2p_wide_fused_supported(const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens, uint32_t num_streams,
                                 uint32_t hidden_size, uint32_t num_reads) noexcept;
// write.update = this rank's BF16 partial [T, D] (16 B aligned, reduced in place); write.extra optional (LOCAL, not
// reduced). Fused route additionally requires every pointer (streams, update, extra, norm_w, out) 16 B aligned
// (InvalidArgument otherwise: alignment never changes the route, so the two ranks cannot diverge). Capturable.
Status launch_nc_p2p_allreduce_wide_fused(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView streams_bf16,
                                          const NcWideWrite& write, const NcWideRead* reads, uint32_t num_reads,
                                          uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_size, float eps);

// ---- (a2) [W9] fused 1-WG P2P AllReduce of [mix_out | moe_y] + wide residual write + read_rmsnorm + moe_y RMSNorm ---
// Eliminates the 3-launch serialization (`allreduce_shaped([moe_y|mix_out])` + `launch_wide_residual_fused` +
// `launch_rmsnorm_bf16(moe_y -> moe_yn)`) on all 28 NemoChonk Shortcut-MoE trunk blocks when `T <= 16` and
// `(hidden_size + latent_dim) * 2 <= kP2P1wgTokenBytes` (e.g. `3072 + 768 = 3840 BF16 = 7680 B <= 8192 B`).
// 0-bit identical to the 3-launch reference on `mix_out` (in-place), `moe_y` (in-place), `moe_yn`, `streams`, and
// `reads[0..num_reads-1]` (exact `k_nc_rmsnorm` reduction order for both `latent_dim <= 256` and `latent_dim > 256`).
// Falls back to the exact reference sequence when `!nc_p2p_mixmoe_wide_norm_supported(...)`.
inline constexpr uint32_t kNcP2PMixMoeMaxLat = 2048u;  // 1 uint4 / thread x 256 threads; 4 KiB LDS staging
bool nc_p2p_mixmoe_wide_norm_supported(const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens, uint32_t num_streams,
                                       uint32_t hidden_size, uint32_t latent_dim, uint32_t num_reads) noexcept;
Status launch_nc_p2p_mixmoe_wide_norm_fused(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView streams_bf16,
                                            const NcWideWrite& write, const NcWideRead* reads, uint32_t num_reads,
                                            DeviceView moe_y_bf16, DeviceView moe_norm_w_bf16, DeviceView moe_yn_bf16,
                                            uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_size,
                                            uint32_t latent_dim, float eps);

// ---- (a3) [W9] fused 1-WG P2P AllReduce of [mix_out | moe_y] + MTP single-stream residual add + xf & moe_yn norms ---
// Collapses MTP `allreduce(mix_out)` + `add(mtp_x0, mix_out -> mtp_h1)` + `rmsnorm(mtp_h1 -> xf)` + `allreduce(moe_y)`
// + `rmsnorm(moe_y -> moe_yn)` into ONE 1-WG P2P kernel launch (0-bit identical on every output buffer).
bool nc_p2p_mixmoe_mtp_norm_supported(const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens, uint32_t hidden_size,
                                      uint32_t latent_dim) noexcept;
Status launch_nc_p2p_mixmoe_mtp_norm_fused(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView mtp_x0_bf16,
                                           DeviceView mix_out_bf16, DeviceView mtp_h1_bf16, DeviceView ffn_norm_w_bf16,
                                           DeviceView xf_bf16, DeviceView moe_y_bf16, DeviceView moe_norm_w_bf16,
                                           DeviceView moe_yn_bf16, uint32_t num_tokens, uint32_t hidden_size,
                                           uint32_t latent_dim, float eps);

// ---- (b) eager prefill BF16 AllReduce over the copy-engine bulk channel ----------------------------------------------
// out = bf16_rne(f32(in_rank0) + f32(in_rank1)) element-wise (== launch_p2p_allreduce BF16 -> BF16, bit for bit, on both
// ranks). Sequence on `stream` (+ the state's PRIVATE `copy_stream` when the pipe is connected), the core mode-2 / 3
// protocol word for word:
//   gate (peer's bulk ack >= our counter, every peer pipe ack >= our pipe counter) -> [pack_ev[0] -> copy_stream:
//   hipMemcpyPeerAsync(in -> peer bulk region) -> post data flag -> copy_done_ev] -> wait for the peer's data flag ->
//   wait copy_done_ev -> reduce (240 x 256 grid-stride, per-wave SYSTEM acquire) -> ack + counter advance.
// Without the pipe the copy + post run in-stream (core `k_p2p_bulk_ctl<1>` semantics); same flag words / values, so
// either form interoperates per call with a peer on the other one and with every core bulk call on the state.
inline constexpr uint32_t kNcP2PBulkMinTokens = k_p2p::kP2PPrefillMinTokens;  // 256
// Pure function of symmetric inputs: T >= 256, hidden % 8 == 0, T * hidden * 2 <= slot_bytes, symmetric bulk channel
// (`bulk_connected` + buffers + flag / ctrl tails), `stream` on the state's device and NOT capturing (a failing capture
// query counts as capturing). Decide BEFORE enqueuing.
bool nc_p2p_bulk_bf16_supported(HipStream& stream, const k_p2p::P2PAllReduceState& ar, uint32_t num_tokens,
                                uint32_t hidden) noexcept;
// in / out BF16 [T, hidden], 16 B aligned, out may alias in EXACTLY (any other overlap is rejected). When
// !nc_p2p_bulk_bf16_supported the call runs launch_p2p_allreduce (main channel, same values). Passing the state's own
// copy stream as `stream` is an error.
Status launch_nc_p2p_allreduce_bulk_bf16(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView in_bf16,
                                         DeviceView out_bf16, uint32_t num_tokens, uint32_t hidden);

// ---- (c) TP = 2 vocab-sharded greedy argmax exchange ------------------------------------------------------------------
// Per row r < num_rows: rank 0 holds (id0, v0) over vocab [0, vocab_local), rank 1 (id1, v1) over [vocab_local,
// 2 vocab_local) (e.g. launch_nc_argmax_f32 outputs). NaN -> -inf on both; global winner = the larger value, ties ->
// the LOWER global id (gid0 = id0, gid1 = id1 + vocab_local). out_global_ids_i32[r] is identical on both GPUs.
// ONE launch on the MAIN channel: grid = ar.num_blocks (512 threads when num_blocks == 1, else 256), every block posts /
// waits its own flag and advances seq[b] (lockstep parity); block 0 pushes the 8 B (id, val) rows (num_rows * 8 B of the
// main slot) and combines. num_rows <= 64, num_rows * 8 <= slot_bytes, vocab_local <= INT32_MAX / 2. ids / vals / out
// 4 B aligned; out may alias local_ids exactly. Capturable. A spin timeout sets the error word and leaves out untouched.
inline constexpr uint32_t kNcP2PArgmaxMaxRows = 64u;
Status launch_nc_p2p_argmax_2rank(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView local_ids_i32,
                                  DeviceView local_vals_f32, DeviceView out_global_ids_i32, uint32_t num_rows,
                                  uint32_t vocab_local);

// ---- (d) TP = 2 vocab-sharded Early-Reject lm_head summary exchange ---------------------------------------------------
// Exchanges the 64 B (`uint4[4]`) per-rank seed/draft summary produced by `launch_nc_lmhead_early_reject_seed` over the
// MAIN P2P channel (fixed grid = ar.num_blocks, lockstep parity with launch_p2p_allreduce / launch_nc_p2p_argmax_2rank;
// zero hipEvent nodes, HipGraph-capturable). Combines rank 0 and rank 1 in fixed rank order on both GPUs and writes
// `*out_active_rows_u32 = m_first_reject + 1` (`1 <= active_rows <= R`, identical on both ranks). On spin timeout sets
// the state's error word and writes `*out_active_rows_u32 = R` (safe full-verify fallback).
inline constexpr uint32_t kNcP2PEarlyRejectMaxRows = 4u;
Status launch_nc_p2p_early_reject_2rank(HipStream& stream, k_p2p::P2PAllReduceState& ar, DeviceView local_summary_u4,
                                        DeviceView out_active_rows_u32, uint32_t R);

} // namespace magneto::nemochonk
