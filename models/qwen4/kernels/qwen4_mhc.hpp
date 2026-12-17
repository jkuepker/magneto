#pragma once

// models/qwen4/kernels/qwen4_mhc.hpp -- [P21] / [P22] mHC occupancy / decode knobs, launch counters and token-sliced Class F
// entry points.
//
// Pure C++20 (no HIP runtime headers): included by qwen4_mhc.hip, by host `.cpp` callers (qwen4_graph.cpp) and by the GPU tests.
// Every knob below is read from the environment ONCE (cached `static const`, HipGraph-invariant: a captured graph keeps the kernel
// choice of its capture); the test override wins over the environment (-1 = env / default, 0 = off, any other value = on). Launch
// counters are HOST enqueue counts (a captured graph counts once, at capture; replays never count).
//
// [P21] MAGNETO_Q4_MHC_DOWN_OCC_P21 (default 1; "0" disables = the exact pre-P21 dispatch): the Class F W16 INT8 prefill down of
//   every call whose BM = 64 variant was selected (hc_variant_tokens(T) >= 2048, i.e. the 8K prefill) runs
//   k_hc_norm_down_wmma_i8_p21 instead of k_hc_norm_down_wmma_i8_bm64_w16: the SAME 64-token tile (same W_down traffic per token),
//   but 512 threads = 16 waves, each wave owning ONE 16-row W_down tile x the 4 token tiles (32 accumulator VGPRs instead of 64;
//   2 staging passes instead of 4, so 8 inj chain VGPRs instead of 16). Every per-token quantity (r_inv / fused hc_write of
//   kWriteMode 1 / 2, the per-(token, 128-chunk) INT8 quantizer, the iu8 WMMA int32 dots, the ascending-chunk fmaf chain, the exact
//   F32 inj dot8 chains and their group8 + xor-8 merge, the silu epilogue) is the bm64_w16 arithmetic verbatim, so d / r_inv / inj /
//   h are 0-bit-diff vs bm64_w16 (and vs bm32_w16). `__launch_bounds__(512, 4)` (16 waves = 4 waves / SIMD, <= 128 VGPRs; natural
//   live set ~95 VGPRs), no register arrays with dynamic indices (PRIV = VSP = SSP = 0 must be confirmed by the tatooine ISA audit),
//   LDS-only barriers.
//
// [P21] MAGNETO_Q4_MHC_DEC_OCC_P21 (default 1; "0" disables): the decode / verify Class X kernels k_hc_down_x_i8_wide_p18 (T = 5..8)
//   and k_hc_up_mix_x_i8_rd16_vec16_w10 (T = 5..16) are replaced, in exactly their dispatch slots (same grid, same block, same launch
//   count), by k_hc_down_x_i8_wide_p21 / k_hc_up_mix_x_i8_rd16_vec16_p21: the kernel bodies verbatim (every FP32 instruction and
//   reduction order unchanged -> 0-bit-diff, rows_exact) plus an opaque register barrier on the packed INT8 weight words at the top
//   of every token / batch iteration, so the int8 -> f32 unpack of the register-resident weights is no longer hoisted out of the
//   token loop (128 / 64 live F32 copies of the weights were the bulk of the 176 / 144 VGPRs), under `__launch_bounds__(256, 4)` /
//   `__launch_bounds__(128, 4)` (4 waves / SIMD, <= 128 VGPRs). The P18 down launch counter still counts its (unchanged) dispatch slot.
//
//   NOTE (P22 audit): the code reads MAGNETO_Q4_MHC_DEC_OCC_P21 as OPT-IN (unset = off; any value but "0" = on), unlike the
//   "default 1" above; the default T = 5..8 down slot is therefore k_hc_down_x_i8_wide_p18 and the T = 5..16 up slot W10.
//
// [P22] MAGNETO_Q4_MHC_DEC_FAST_P22 (default 1; exactly "0" disables = the pre-P22 dispatch, byte for byte): the Class X decode /
//   verify down at T = 9..16 (launch_down_x_i8's last vec16 slot, reached by launch_hc_write_read on 1x, launch_hc_read_from_hn on
//   TP = 2 and launch_hc_read / launch_hc_mixer with MAGNETO_Q4_HC_MT8 = 0) ran k_hc_down_x_i8_wide_vec16<4u> on grid (65, 2) =
//   130 WGs (a second residency wave at 2 WG / CU, two serial 4-row x 8-token W_inj tail WGs): 17,472 calls / 272 ms on the
//   TP = 2 DFlash2 profile (T = 9..16 = c = 9..16 decode batches / multi-slot verify, and chain2 verify windows when the opt-in
//   MAGNETO_Q4_DF_CHAIN2_P19=1 is set; block_size 8 alone verifies T <= 8). It now runs k_hc_down_x_i8_wide_p22: the P18 W_down body per
//   8-token group on grid (lowrank / 4, ceil(T / 8)) = 128 WGs, the hc x nt W_inj (row, token) dots spread one per WG. The same
//   kernel (gy = 1, 64 WGs) also replaces k_hc_down_x_i8_opt_vec16 at T = 2..4 (W_down read once instead of ceil(T / 2) times, no
//   serial 4-row W_inj WG); T = 1 (t1_vec16) and T = 5..8 (P18) are unchanged. P22 never bumps the P18 / P21 / W15 counters. Every
//   FP32 instruction / reduction order per (row, token) is the wide_vec16 / P18 one => dws and inj are 0-bit-diff vs
//   MAGNETO_Q4_MHC_DEC_FAST_P22=0 and rows_exact (row t of a T-row call == the T = 1 call of that row). No GPU-side counter, no
//   atomics, no workspace state: HipGraph-invariant. The launch counter is a host enqueue count (a captured graph counts once).
//   Not changed (audit, see the P22 notes in qwen4_mhc.hip): k_hc_write_norm_x + down fusion (in-place h / inj races force a
//   staged write + commit, i.e. the legacy MAGNETO_Q4_HC_FUSE_WRITE_NORM=2 / DU_64WG_P17 designs that measured slower) and the
//   W10 up + mix (no LDS / barrier / grid overhead left to remove).
//   [P23] Superseded at T == 1 only: MAGNETO_Q4_DEC_MHC_P2P_P23 (below) runs the staged write + commit design for ONE token, where the
//   redundant per-WG write + norm is 1 x 8192 elements; T >= 2 keeps the split.
//
// [P21] Token-sliced Class F (MAGNETO_Q4_P2P_PIPE_MHC_P21's consumer, see core/kernels/p2p_allreduce.hpp): run the Class F collapse
//   of the token rows [tok_offset, tok_offset + tok_count) of a FULL T = full_tokens call. All views are the FULL-T views (h
//   [full, 4, 2048] BF16, y [full, 2048] BF16 / F32, inj [full, 4] F32, x_out [full, 2048] BF16, workspace sized for full_tokens);
//   the slice is addressed inside them with the exact per-token strides (h 16 KiB, y 4 / 8 KiB, inj 16 B, x_out 4 KiB, r_inv 16 B at
//   workspace + 0, d 1 KiB at workspace + q4_align256(full * 16)), i.e. the workspace layout of the unsliced call. The BM = 32 / 64 /
//   P21 down variant is keyed on full_tokens (like the [P17-W1] SP rows), and the sliced entry points are only "supported" when the
//   unsliced full-T call itself reaches the W16 INT8 pair (the only Class F path whose rows are token independent). Then running the
//   slices [0, T / 4), [T / 4, T / 2), ... in any order is 0-bit-diff vs ONE unsliced launch_hc_write_read_f / launch_hc_read_f /
//   launch_hc_mixer_f call: x_out, h (write mode), inj, r_inv and d. Enqueue-only (HipGraph-capturable), no host sync.

#include "qwen4_kernels.hpp"

#include <cstdint>

namespace magneto::qwen4 {

// ---- MAGNETO_Q4_MHC_DOWN_OCC_P21 -------------------------------------------------------------------------------------------------
bool     q4_mhc_down_occ_p21_enabled() noexcept;
void     set_mhc_down_occ_p21_override(int mode) noexcept;   // -1 = env / default (on), 0 = off, other = on
int      get_mhc_down_occ_p21_override() noexcept;
uint64_t get_mhc_down_occ_p21_launches() noexcept;           // k_hc_norm_down_wmma_i8_p21 enqueues
void     reset_mhc_down_occ_p21_launches() noexcept;

// ---- MAGNETO_Q4_MHC_DEC_OCC_P21 --------------------------------------------------------------------------------------------------
bool     q4_mhc_dec_occ_p21_enabled() noexcept;
void     set_mhc_dec_occ_p21_override(int mode) noexcept;    // -1 = env / default (on), 0 = off, other = on
int      get_mhc_dec_occ_p21_override() noexcept;
uint64_t get_mhc_dec_occ_p21_down_launches() noexcept;       // k_hc_down_x_i8_wide_p21 enqueues
uint64_t get_mhc_dec_occ_p21_up_launches() noexcept;         // k_hc_up_mix_x_i8_rd16_vec16_p21 enqueues
void     reset_mhc_dec_occ_p21_launches() noexcept;

// ---- MAGNETO_Q4_MHC_DEC_FAST_P22 -------------------------------------------------------------------------------------------------
bool     q4_mhc_dec_fast_p22_enabled() noexcept;
void     set_mhc_dec_fast_p22_override(int mode) noexcept;   // -1 = env / default (on), 0 = off, other = on
int      get_mhc_dec_fast_p22_override() noexcept;
uint64_t get_mhc_dec_fast_p22_launches() noexcept;           // k_hc_down_x_i8_wide_p22 enqueues
void     reset_mhc_dec_fast_p22_launches() noexcept;

// ---- MAGNETO_Q4_DEC_MHC_P2P_P23 --------------------------------------------------------------------------------------------------
// [P23] (default 1; exactly "0" disables = the [12-7] split byte for byte): launch_hc_write_read at T == 1 on the vec16 SIMT pair
// (production 1x c = 1 decode: no WMMA-exact / MT_WMMA / P20 / DU64) runs k_hc_write_norm_down_x_i8_t1_p23 (hc_write + RMSNorm +
// W_down / W_inj, ONE 130-WG launch, h' / new gains staged in the hc_write_read_workspace_bytes staging region) ->
// k_hc_up_mix_x_i8_rd4_vec16_cm_p23 (the rd4 up + mix + commit of h' / gains; MT_OPT = 0: k_hc_up_mix_x_i8_t1_vec16<4, true>)
// instead of k_hc_write_norm_x -> k_hc_down_x_i8_t1_vec16 -> k_hc_up_mix_x_i8_rd4_vec16: one launch (+ one launch gap) fewer per
// half-layer. h, inj, x_out, hn and dws are 0-bit-diff vs the knob off (rows_exact). No new signature: the existing
// launch_hc_write_read call sites pick it up. T >= 2 is unchanged (every block would redo T x 8192 write + norm: the measured
// [12-3] loss at T = 8). Launch counter: host enqueue count of the fused pair (+1 per launch_hc_write_read that takes it; a
// captured graph counts once).
// TP = 2 half of the same knob (core/kernels/p2p_allreduce.{hpp,hip}, its own core-local reader of the same env name): the 1wg
// launch_p2p_allreduce_hc_write_norm appends kP2PL2WarmBlocks L2 warm-up blocks when the caller fills the new defaulted
// P2PHcWriteNormArgs::l2_warm0 / l2_warm1 ranges -- NO protocol change (the blocks exit before touching seq / flags / recv / h).
// Wire-up (qwen4_graph.cpp, TP = 2 deferred-write branch right before launch_p2p_allreduce_hc_write_norm):
//     a.l2_warm0 = hw.w_down_i8.dev_ptr;  a.l2_warm0_bytes = hw.w_down_i8.size;
//     a.l2_warm1 = hw.w_up_i8.dev_ptr;    a.l2_warm1_bytes = hw.w_up_i8.size;
// so the launch_hc_read_from_hn that follows streams W_down / W_up from L2 instead of HBM. Without the wire-up nothing changes.
// Not done (documented in qwen4_mhc.hip): a single-launch P2P + norm + down (hn spans workgroups: it needs an inter-WG flag
// inside the spin-protocol kernel, a deadlock / epoch risk on production) and a T = 2..8 1x fusion (every WG would redo
// T x 8192 write + norm: the measured [12-3] loss).
bool     q4_dec_mhc_p2p_p23_enabled() noexcept;
void     set_dec_mhc_p2p_p23_override(int mode) noexcept;     // -1 = env / default (on), 0 = off, other = on
int      get_dec_mhc_p2p_p23_override() noexcept;
uint64_t get_dec_mhc_p2p_p23_launches() noexcept;             // fused P23 pairs enqueued
void     reset_dec_mhc_p2p_p23_launches() noexcept;

// ---- MAGNETO_Q4_PF_MHC_P23 -------------------------------------------------------------------------------------------------------
// [P23] (default 1; exactly "0" disables): the Class F W16 INT8 prefill down in P21's slot (k_hc_norm_down_wmma_i8_p21, every
// hc_variant_tokens(T) >= 2048 call: the 8K prefill, fused write modes 1 / 2 included) runs its kWPf = true instantiation: the next
// 128-wide K chunk's W_down fragment (and W_inj fragment with inj) is register-prefetched under the current chunk's 32 iu8 WMMAs
// instead of being loaded right in front of them (one exposed L2 round trip per chunk x 64 chunks per 64-token tile). Same grid /
// block / LDS / arithmetic => d / r_inv / inj / h 0-bit-diff vs P21 (KL21 unchanged by construction). The P21 counter keeps
// counting the slot; get_pf_mhc_p23_launches counts the kWPf enqueues. VGPR budget (+16 / +32 on P21's ~95, <= 128 required by
// __launch_bounds__(512, 4)) must be confirmed by the ISA audit.
bool     q4_pf_mhc_p23_enabled() noexcept;
void     set_pf_mhc_p23_override(int mode) noexcept;          // -1 = env / default (on), 0 = off, other = on
int      get_pf_mhc_p23_override() noexcept;
uint64_t get_pf_mhc_p23_launches() noexcept;
void     reset_pf_mhc_p23_launches() noexcept;

// ---- MAGNETO_Q4_MHC_DEC_I8_P24 ---------------------------------------------------------------------------------------------------
// [P24] (default 1; exactly "0" disables = the P23 FP32 SIMT Class X decode dispatch, byte for byte): every Class X decode / verify
// down + up + mix at T = 1..16 on the production geometry (hidden 2048, hc 4, lowrank 256, 16 B aligned INT8 shadows / W_inj) runs on
// INT8 integer dots instead of unpacking the INT8 weights to F32:
//   down : T = 1 k_hc_down_x_i8_sdot4_t1_p24 (v_dot4_i32_iu8 signed x signed), T = 2..16 k_hc_down_x_i8_wmma_p24 (iu8 WMMA), both ONE
//          launch of lowrank / 4 = 64 W_down workgroups (4 rows each) + 4 * T single-(token, row) W_inj workgroups (the legacy F32
//          dot8 inj arithmetic verbatim => inj is 0-bit-diff vs the knob off);
//   up   : T = 1 k_hc_up_mix_x_i8_sdot4_t1_p24, T = 2..16 k_hc_up_mix_x_i8_wmma_p24 (64 workgroups x 32 hidden columns).
// Activations are quantized per (token, 128-wide K chunk) to symmetric INT8 by ONE shared helper (amax = max |v| from 0, sc = amax /
// 127, q = clamp(rn(v * (127 / amax)), -127, 127); amax == 0 -> sc = 0, q = 0); the chunk integer dots are exact int32 and are folded
// as acc = fmaf(float(dot_c), sc_c, acc) in ascending chunk order (down: c = 0..63; up: fmaf(float(dot_1), sc_1, float(dot_0) * sc_0)),
// the stream mix in ascending s from 0.0f. T = 1 and every row of T = 2..16 therefore run the SAME arithmetic: dws / inj / x_out are
// rows_exact (row t of a T-row call == the T = 1 call of that row, bit for bit). vs the FP32 SIMT kernels: inj / hn / h bit-identical,
// dws / x_out within the INT8 activation quantization (rel_l2 < 5e-3).
// Entry points: launch_hc_read / launch_hc_mixer (hc_collapse skips the fused SIMT norm + down kernels and runs the standalone norm
// -> down -> up), launch_hc_write_read (the [12-7] split at every T, the P23 T == 1 fusion and the legacy mode 2 are bypassed) and
// launch_hc_read_from_hn. Precedence: the explicitly opted-in experimental decode paths (WMMA_EXACT, MT_WMMA, DEC_WMMA_P17, DU_64WG_P17,
// DOWN / UP_WMMA_P20) and the native int8_w32 path always win. With the override at -1 (env / default) P24 also yields when a legacy
// decode knob is switched off (T1_VEC16 / X_MTILE / MT_OPT) or a legacy decode dispatch is pinned by a test override (DEC_W10 / W12 /
// W15 / DOWN_P18 / UP_P18 / DEC_OCC_P21 / DEC_FAST_P22 / DEC_MHC_P2P_P23 override >= 0, or the opt-in DEC_W12 / W15 / UP_P18 envs);
// an override > 0 forces it on over those legacy pins. Launch counters: host enqueue counts (a captured graph counts once).
bool     q4_mhc_dec_i8_p24_enabled() noexcept;
void     set_mhc_dec_i8_p24_override(int mode) noexcept;      // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_mhc_dec_i8_p24_override() noexcept;
uint64_t get_mhc_dec_i8_p24_down_launches() noexcept;         // P24 sdot4 / wmma down enqueues
uint64_t get_mhc_dec_i8_p24_up_launches() noexcept;           // P24 sdot4 / wmma up_mix enqueues
void     reset_mhc_dec_i8_p24_launches() noexcept;

// ---- MAGNETO_Q4_MHC_PF_BM128_P24 -------------------------------------------------------------------------------------------------
// [P24] (default 1; exactly "0" disables = the P21 / P23 BM = 64 and BM = 32 selection, byte for byte): the Class F W16 INT8 prefill
// down of every call with hc_variant_tokens(T) >= 1024 (the FULL T of a token-sliced call) runs k_hc_norm_down_wmma_i8_bm128_p24: a
// 128-token tile (W_down read once per 128 tokens: half the BM = 64 / a quarter of the BM = 32 weight traffic), 512 threads = 16
// waves, wave w owning W_down rows 16 w .. 16 w + 15 x the 8 token tiles, single-buffered 19,968 B LDS (two LDS-only barriers per
// 128-wide K chunk). Every per-token quantity (r_inv / the fused hc_write of write modes 1 / 2, the per-(token, 128-chunk) INT8
// quantizer, the 8 iu8 WMMAs per chunk, the ascending-chunk fmaf chain, the exact F32 inj dot8 chains + group8 / xor-8 merge, the silu
// epilogue) is the P21 / bm64_w16 / bm32_w16 arithmetic verbatim => d / r_inv / inj / h / x_out 0-bit-diff vs the knob off. With the
// override at -1, P24 yields to an explicit MAGNETO_Q4_MHC_DOWN_OCC_P21 or MAGNETO_Q4_PF_MHC_P23 test override (>= 0). The launch
// counter counts k_hc_norm_down_wmma_i8_bm128_p24 enqueues (a captured graph counts once).
bool     q4_mhc_pf_bm128_p24_enabled() noexcept;
void     set_mhc_pf_bm128_p24_override(int mode) noexcept;    // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_mhc_pf_bm128_p24_override() noexcept;
uint64_t get_mhc_pf_bm128_p24_launches() noexcept;            // k_hc_norm_down_wmma_i8_bm128_p24 enqueues
void     reset_mhc_pf_bm128_p24_launches() noexcept;

// ---- token-sliced Class F (MAGNETO_Q4_P2P_PIPE_MHC_P21 consumer) ----------------------------------------------------------------
// Fused hc_write (h += inj * y, y BF16 or F32) + norm + down + up + mix of the rows [tok_offset, tok_offset + tok_count) of a
// full_tokens call == the same rows of launch_hc_write_read_f(full views, full_tokens), bit for bit. true iff
// hc_write_read_f_supported(full views, full_tokens) holds AND that unsliced call takes the W16 INT8 pair, 1 <= tok_count and
// tok_offset + tok_count <= full_tokens. A pure function of the cached knobs / test overrides, the weight views and the shapes.
bool   hc_write_read_f_tokens_p21_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                            const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                            uint32_t full_tokens, uint32_t tok_offset, uint32_t tok_count) noexcept;
Status launch_hc_write_read_f_tokens_p21(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                         Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                         const DeviceView& workspace, uint32_t full_tokens, uint32_t tok_offset,
                                         uint32_t tok_count, float eps);

// Class F read (inj_out != nullptr: launch_hc_read_f) / mixer (inj_out == nullptr: launch_hc_mixer_f) of the token slice; same
// contract as above vs the unsliced full_tokens call.
bool   hc_read_f_tokens_p21_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, const DeviceView* inj_out,
                                      const DeviceView& workspace, uint32_t full_tokens, uint32_t tok_offset,
                                      uint32_t tok_count) noexcept;
Status launch_hc_read_f_tokens_p21(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                   const DeviceView* inj_out, const DeviceView& workspace, uint32_t full_tokens,
                                   uint32_t tok_offset, uint32_t tok_count, float eps);

uint64_t get_mhc_tokens_p21_launches() noexcept;  // successful sliced Class F enqueues (one per slice)
void     reset_mhc_tokens_p21_launches() noexcept;

// ---- [P25] MAGNETO_Q4_MHC_CU_P25 -------------------------------------------------------------------------------------------------
// [P25] (default 1; exactly "0" disables = the pre-P25 SIMT Class X decode dispatch, byte for byte): CU-scaled Class X decode /
// verify down (`k_hc_down_x_i8_cu_p25`) and up + mix (`k_hc_up_mix_x_i8_cu_p25`) for T = 2..16 on the production geometry
// (hc == 4, H == 2048, lowrank % 4 == 0, 16 B aligned INT8 shadows / W_inj):
//   * down   : 4 W_down rows / WG (`nb = lowrank / 4 = 64`), token-tiled (`kTokGroup = 2` at T = 2..4 -> up to 128 WGs,
//              `kTokGroup = 4` at T = 5..16 -> 128 / 192 / 268 [stall-padded] WGs across 64 CUs), `W_inj` (row, token) dots
//              strided across WGs (no serial tail WG), `hc_p21_opaque` + `__launch_bounds__(256, 4)` (<= 128 VGPRs, 2+ WGs/CU).
//   * up_mix : 32 hidden columns / WG (`gx = 64`), 8 waves / WG, token-tiled (`kTokGroup = 2` at T = 2..4, `kTokGroup = 4` at
//              T = 5..16 -> 128..268 WGs across 64 CUs), coalesced 128 B `float4` loads of `hn` / `dws` into 6 KiB LDS and
//              coalesced `uint4` BF16 stores of `x_out`, `__launch_bounds__(256, 4)` (<= 128 VGPRs).
// Every per-(row, token) / per-(col, token) FP32 instruction and reduction order is verbatim the baseline vec16 SIMT order =>
// 0-bit-diff vs knob off and rows_exact across T = 1..16. With override == -1, yields when an explicit legacy decode-dispatch
// override is pinned (so P16..P24 unit tests keep their exact kernel routes); override > 0 forces P25 CU-scaled on.
bool     q4_mhc_cu_p25_enabled() noexcept;
void     set_mhc_cu_p25_override(int mode) noexcept;          // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_mhc_cu_p25_override() noexcept;
uint64_t get_mhc_cu_p25_down_launches() noexcept;             // k_hc_down_x_i8_cu_p25 enqueues
uint64_t get_mhc_cu_p25_up_launches() noexcept;               // k_hc_up_mix_x_i8_cu_p25 enqueues (non-commit)
void     reset_mhc_cu_p25_launches() noexcept;

// ---- [P25] MAGNETO_Q4_HC_WN_DOWN_P25 ---------------------------------------------------------------------------------------------
// [P25] (default 1; exactly "0" disables): fused 1x (TP = 1) residual write + zero-centered RMSNorm + W_down / W_inj in ONE launch
// (`k_hc_write_norm_down_p25`) paired with the CU-scaled commit up + mix (`k_hc_up_mix_x_i8_cu_p25<kFull, true>`): 2 launches
// instead of 3 across T = 1..16 (eliminating `k_hc_write_norm_x` = 80 launches / step on 1x EXL3 & FITQ!).
//   * Each WG computes write + RMSNorm once per token in its token tile (`kTokGroup = 1` at T = 1, `2` at T = 2..4, `4` at
//     T = 5..16) in 16.7 KiB LDS (reading BF16 `h` + `y` = 20-24 KiB/tok instead of 32 KiB FP32 `hn`), evaluates `inv_rms[0..3]`
//     without an extra `s_inv` barrier, streams `hn` in registers into `dot16_i8` / `dot8`, and stages `h'` / `inj'` / `hn` from
//     designated WGs; launch 2 commits `h'` -> `h` and `inj'` -> `inj` via coalesced `uint4` / `float4` stores alongside up + mix.
//   * Exact `hc_write8` / `k_rmsnorm<256>` / `hc_hn8` / `dot16_i8` / `dot8` arithmetic => h, inj, x_out, hn and dws are 0-bit-diff
//     vs `launch_hc_write_read` (knob off) and rows_exact across T = 1..16. HipGraph-invariant (zero atomics / device counters).
//   * `launch_hc_write_read` automatically routes here when enabled (unless an experimental or legacy test override is pinned);
//     callers (e.g. `qwen4_graph.cpp`) may also call `launch_hc_write_norm_down_p25` directly (falls back cleanly to
//     `launch_hc_write_read` when disabled or unsupported).
bool     qwen4_hc_wn_down_p25_enabled() noexcept;
void     set_hc_wn_down_p25_override(int mode) noexcept;      // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_hc_wn_down_p25_override() noexcept;
uint64_t get_hc_wn_down_p25_launches() noexcept;              // fused P25 write_norm_down + commit up_mix pairs enqueued
void     reset_hc_wn_down_p25_launches() noexcept;

bool     hc_write_norm_down_p25_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                          const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                          uint32_t num_tokens) noexcept;
Status   launch_hc_write_norm_down_p25(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                       Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                       const DeviceView& workspace, uint32_t num_tokens, float eps);

} // namespace magneto::qwen4
