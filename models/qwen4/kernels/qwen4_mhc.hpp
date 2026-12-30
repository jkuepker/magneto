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
#include "qwen4_router.hpp"  // [P28] Q4RouterDedupP22Moe / q4_router_dedup_p22_layout (pure C++20)
#include "qwen4_subframe_sp_plan.hpp"  // [SubFrame] pure C++20 SP2 planner & opt-in flag helpers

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

// ---- MAGNETO_Q4_PF_MHC_P27 -------------------------------------------------------------------------------------------------------
// [P27] (default 1; exactly "0" disables = the P21 / P23 slot byte for byte): every Class F W16 INT8 prefill down that reaches the P21
// slot (hc_variant_tokens(T) >= 2048 and T <= 2560 || T >= 6144: the 8K prefill; fused write modes 1 / 2, inj and no-inj variants) runs
// k_hc_norm_down_wmma_i8_p27: P21's tile / grid / block / LDS / arithmetic with pass 1 (r_inv, and the fused hc_write of write modes
// 1 / 2) split PER STREAM -- stream 0 up front, stream s + 1 spread one 256-column step per chunk iteration over stream s's 16 chunks
// (loads under the WMMAs) -- so pass 2 re-reads each stream of h ~one stream (256 KiB per block) after pass 1 touched it instead of
// ~1 MiB later (L2 / MALL hits instead of a second DRAM pass). Each wave normalizes exactly the tokens it stages: no new barrier.
// d / r_inv / inj / h / x_out are 0-bit-diff vs P21 (per-row chains, quantizer, WMMAs and epilogue verbatim). With the override at -1,
// P27 yields to an explicit DOWN_OCC_P21 / PF_MHC_P23 / MHC_PF_BM128_P24 override (>= 0); > 0 forces it wherever the P21 slot is
// reached. The P21 counter keeps counting the slot. Launch counter: host enqueue count (a captured graph counts once).
bool     q4_pf_mhc_p27_enabled() noexcept;                    // override / env (cached) value
bool     q4_pf_mhc_p27_env_enabled() noexcept;                // cached env value (on unless exactly "0")
void     set_pf_mhc_p27_override(int mode) noexcept;          // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_pf_mhc_p27_override() noexcept;
uint64_t get_pf_mhc_p27_launches() noexcept;                  // k_hc_norm_down_wmma_i8_p27 enqueues
void     reset_pf_mhc_p27_launches() noexcept;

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

// ---- [P28] MAGNETO_Q4_HC_ROUTER_FUSE_P28 -----------------------------------------------------------------------------------------
// (default 1; exactly "0" disables; env read ONCE, the test override wins). Decode / verify MoE block (T = 1..16, rows_exact):
// the mHC up + mix FUSED with the router + exact top-k / softmax (+ renorm) + W4A8 MoE dedup tables (+ the shared-expert sigmoid
// gate) in ONE launch.
//
// WHAT CAN BE FUSED. x = mean_s(sigmoid(W_up . silu(W_down . hn / 4))[s] * hn[s]) is produced by a TWO-stage collapse: down (h -> hn,
//   dws [T, 256], inj; W_down 256 x 8192 INT8 = 2 MiB) then up + mix (hn, dws -> x; W_up 8192 x 256 INT8 = 2 MiB). The production
//   decode dispatch (ZERO env: per-row INT8 shadows; P20 / P22 / P23 / P24 / P25 / DU64 / W15 / native int8_w32 are opt-in in code):
//     1x   (deferred residual write): k_hc_write_norm_x -> down (t1_vec16 / opt_vec16 / wide_p18) -> up + mix (rd4_vec16 at T <= 4,
//          rd16_vec16_w10 at T = 5..16; 256 WGs x 8 columns) -> router (P20 / dedup_p22, 16 WGs)                    = 4 launches
//     TP=2 : P2P all-reduce + write + norm -> down -> up + mix -> router                                             = 4 launches
//     plain: fused norm + down -> up + mix -> router                                                                = 3 launches
//   The down cannot join the router (x needs ALL of dws, dws needs ALL of hn: more cross-WG dependencies, or 64x weight re-reads if
//   replicated per WG). The up + mix CAN: P28 replaces "up + mix -> router" with ONE launch => one launch + one launch gap fewer per
//   MoE block (40 per decode / verify step), and no separate router kernel streaming x again.
//
// Kernel k_hc_up_mix_router_p28 (qwen4_mhc.hip), 128 WGs x 256 threads, bit-exact by construction:
//   phase 1 (all WGs): WG b computes x[:, 16 b .. 16 b + 15] with the legacy SIMT up + mix arithmetic verbatim (hc_up_mix_w12_batch =
//            the W10 loop body; rd4 / rd16 / W10 / W12 / W15 / P18 / P21 / P25-CU are 0-bit-diff per column) and stores x.
//   phase 2 (16 WGs): the 8th arriver of each 128-column chunk group j (self-resetting group ticket) computes P20's EXACT chunk
//            partial c[j][t][e] for all 256 experts (P20's lane / K permutation, 8 chained BF16 WMMA K-steps from 0; x read back with
//            agent-scope relaxed atomic loads) and stores it to ws.
//   phase 3 (1 WG): the 16th chunk finisher (self-resetting final ticket) forms logit = sum_sp (((c[4sp] + c[4sp+1]) + c[4sp+2]) +
//            c[4sp+3]) in P20's order, runs P20's tk_row from LDS, the sg rows (k_shared_sgate math) and the dedup_small tail.
//   => x / logits / ids / weights / sg / dedup tables 0-bit-diff vs (unfused up + mix) + launch_q4_router_topk_dedup_p22 (P20 route)
//      + k_shared_sgate, and rows_exact. NOT a 32- / 16-column K-split with a cross-WG partial-logit sum: that changes P20's
//      summation order (not bit-exact, KL drift, near-tie ids can flip) and leaves T x 256 x 64..128 partials to one WG (512 KiB+ at
//      T = 8); 128-column chunk groups keep P20's order and cut the final reduce to T x 16 KiB.
//   Coherence (RDNA 4, P20's hand-off at every level): producer stores -> __builtin_amdgcn_fence(RELEASE, "agent") -> LDS-only
//   barrier -> ONE relaxed agent fetch_add by tid 0; the arriver reads the other WGs' data ONLY with __hip_atomic_load(RELAXED, AGENT)
//   (served by L2, never by a stale per-CU L0 line). No acquire fence => no buffer_inv / global_inv. LDS-only barriers, ~17.5 KiB LDS.
//   Perf: UNMEASURED. W_router is fetched only once a chunk's x exists (P20 issues it at kernel start) and the final WG reads T x 16 KiB
//   of partials; the saving is one launch + gap. A/B on tatooine; MAGNETO_Q4_HC_ROUTER_FUSE_P28=0 is the rollback.
//
// Standalone k_q4_hc_router_shared_p28 (launch_q4_hc_router_shared_p28; 64 WGs x 4 experts, P20 arithmetic, ONE ticket): the
// bit-identical router used whenever the fused slot is not reached (a P24 / P20 / P17 / WMMA-exact / MT_WMMA / DU64 / native int8_w32 /
// P23 / P25-WN collapse, knob off, router arguments invalid). Same outputs as the fused path.
//
// Workspace `ws` (q4_hc_router_p28_ws_bytes() = kQ4HcRouterP28WsBytes = 278,784 B, 16 B aligned, PER RANK, shared by both kernels;
// one in-flight launch per workspace): layout constants below. The first kQ4HcRouterP28ZeroBytes (256) bytes hold the tickets and
// MUST be zeroed ONCE at arena init; every launch / HipGraph replay leaves them 0 (self-reset). Never memset per step.
//
// Dedup (`moe`, contract of qwen4_router.hpp's Q4RouterDedupP22Moe, identical words / values to dedup_small and to
// launch_q4_router_topk_dedup_p22): written iff out_dedup_done != nullptr (fused tail: Q4HcRouterP28Tail::want_dedup) AND 2 <= T AND T * topk <= 128 AND moe.ws non-null, 4 B
// aligned and >= q4_router_dedup_p22_layout(256, moe.n, T * topk).end AND moe.n % 128 == 0 (!= 0) AND moe.tile in {4, 8, 16}; then
// *out_dedup_done = true and the very next launch_exl3_w4a8_moe_p22(.., dedup_precomputed = *out_dedup_done, ..) on this stream must
// use THIS tile (= kernels::exl3_w4a8_moe_dedup_tile_p22(T, topk, gv, uv, dv), exactly what Qwen4Graph::exl3_moe_compute passes as
// moe_dedup_tile). Words written: counts[0] = U, counts[1] = n_valid, off[0 .. U), toff[0 .. U), sorted[0 .. n_valid); done[256] and
// every other byte of the MoE workspace are never touched. Otherwise *out_dedup_done = false and the MoE runs its own bucketing.
//
// Wiring (Qwen4Graph::exl3_moe_compute; fitq_moe_compute identically without `moe`). The Scope arms the fused tail for the NEXT
// launch_up_mix_x_i8<4> on this thread whose x_out / T match args.x / args.num_tokens, so it covers every Class X route of
// Qwen4Graph::hc_collapse (1x deferred write -> launch_hc_write_read, TP = 2 -> launch_hc_read_from_hn, plain -> launch_hc_read)
// without touching them; the predicate is exactly router_and_topk's w15 (P20) / dedup_p22 condition, so the switch is KL-neutral:
//     const uint32_t moe_dedup_tile = ...;   // compute it BEFORE hc_collapse (a pure host function of T / K / the group views)
//     Q4HcRouterP28Tail  tail;
//     Q4HcRouterP28Args& a = tail.args;
//     a.x = x;  a.w_router = L.router_w;  a.logits = lg;  a.ids = ids;  a.wts = wt;  a.ws = w.hc_router_p28_ws;  // new RankWs slot
//     a.num_tokens = T;  a.topk = K;  a.renorm = cfg_.norm_topk_prob;
//     if (moe_dedup_tile != 0u && q4_router_dedup_fuse_p22_enabled() && w.exl3_w4a8_moe_ws.valid())   // keep the P22 knob honest
//         a.moe = Q4RouterDedupP22Moe{w.exl3_w4a8_moe_ws, H_, moe_dedup_tile};
//     tail.want_dedup = true;
//     // a.gate_inp = L.shared.gate_inp; a.sg = sg;   ONLY once a shared-MLP consumer accepts a precomputed sg (today the core W4A8
//     //                                               shared MLP recomputes sg from x itself: leave a.sg null).
//     // q4_router_wmma_fused_w15_enabled() is REQUIRED: with it off router_and_topk runs launch_q4_router_topk_bf16_exact (the P15
//     // dense-GEMV summation order), which is NOT bit-identical to P20 / P28.
//     const bool p28 = qwen4_hc_router_fuse_p28_enabled() && q4_router_wmma_fused_w15_enabled() && d_exact && q4_topk_fast_enabled() &&
//                      !q4_router_wmma_enabled() && !q4_router_fast_enabled() && E == 256 && H_ == 2048 && K >= 1 && K <= 8 &&
//                      T <= 16 && q4_hc_router_p28_supported(a);
//     if (p28) {
//         { const Q4HcRouterP28Scope scope(tail);  Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact)); }
//         if (tail.fused) dedup_precomputed = tail.dedup_done;                       // up + mix + router ran as ONE launch
//         else            Q4_TRY(launch_q4_hc_router_shared_p28(stream(r), a, &dedup_precomputed));   // same bits, own launch
//     } else {
//         Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
//         Q4_TRY(router_and_topk(r, x, L.router_w, lg, ids, wt, T, E, K, d_exact, cfg_.norm_topk_prob, moe_dedup_tile, &dedup_precomputed));
//     }
// Enqueue-only, HipGraph-capturable (fixed grids; every decision is a host-shape / cached-knob / thread-local function taken at
// enqueue = capture time). The standalone launcher is knob-INDEPENDENT (explicit entry point, like launch_q4_router_topk_p20); the
// fused tail honours the knob (off => never fuses, the caller's fallback runs).

// Workspace layout (bytes from ws). Offsets are T-independent (partials use a fixed 16-token stride).
inline constexpr uint64_t kQ4HcRouterP28TicketOff  = 0u;    // u32 standalone-router ticket
inline constexpr uint64_t kQ4HcRouterP28GroupOff   = 64u;   // u32[16] fused chunk-group tickets
inline constexpr uint64_t kQ4HcRouterP28FinalOff   = 128u;  // u32 fused final ticket
inline constexpr uint64_t kQ4HcRouterP28ZeroBytes  = 256u;  // [0, 256): tickets, zero ONCE at init
inline constexpr uint64_t kQ4HcRouterP28PartOff    = 256u;  // F32 [16 chunks][16 tokens][256 experts] fused chunk partials
inline constexpr uint64_t kQ4HcRouterP28PartBytes  = 16u * 16u * 256u * 4u;                            // 262,144
inline constexpr uint64_t kQ4HcRouterP28LgStageOff = kQ4HcRouterP28PartOff + kQ4HcRouterP28PartBytes;  // F32 [16][256] logits
inline constexpr uint64_t kQ4HcRouterP28WsBytes    = kQ4HcRouterP28LgStageOff + 16u * 256u * 4u;       // 278,784

struct Q4HcRouterP28Args {
    DeviceView          x;               // [T, 2048] BF16 router input (the MoE block's hc_collapse x_out), 16 B aligned
    DeviceView          w_router;        // [256, 2048] BF16 router weight, 16 B aligned
    DeviceView          gate_inp;        // [2048] BF16 shared-expert gate vector, 16 B aligned (required iff sg is non-null)
    DeviceView          logits;          // [T, 256] F32, 4 B aligned; null view => staged at ws + kQ4HcRouterP28LgStageOff
    DeviceView          ids;             // [T, topk] I32, 4 B aligned
    DeviceView          wts;             // [T, topk] F32, 4 B aligned
    DeviceView          sg;              // [T] F32, 4 B aligned; null view => sg not computed (gate_inp ignored)
    DeviceView          ws;              // P28 workspace (>= q4_hc_router_p28_ws_bytes(), 16 B aligned, tickets zeroed once)
    Q4RouterDedupP22Moe moe;             // optional W4A8 MoE dedup tables (null moe.ws => none)
    uint32_t            num_tokens = 0;  // T, 1..16
    uint32_t            topk       = 8;  // 1..8
    bool                renorm     = true;  // norm_topk_prob
};

// The fused tail of ONE collapse: inputs (args, want_dedup = "write the dedup tables when args.moe qualifies", the
// out_dedup_done != nullptr of the standalone launcher) and outputs (fused = the up + mix + router launch was enqueued and every
// router output of args is written; dedup_done = the dedup tables were written). Both outputs are cleared by the Scope's constructor.
struct Q4FitqRotQuantP30;  // [P30W2] defined in the P30 section below
struct Q4HcRouterP28Tail {
    Q4HcRouterP28Args args;
    bool              want_dedup = false;
    bool              fused      = false;
    bool              dedup_done = false;
    // [P30W2] MAGNETO_Q4_HC_QUANT1_FUSE_P30W2 (see the P30W2 section): input `quant_p30w2` (armed BEFORE the Scope; must outlive it)
    // asks the fused launch to also write the FITQ A8 quantizer outputs of x; output `quant_done_p30w2` (cleared by the Scope) = it
    // did (launch_q4_fitq_router_finish_p30 then skips its own quantizer launch for that rq).
    const Q4FitqRotQuantP30* quant_p30w2      = nullptr;
    bool                     quant_done_p30w2 = false;
    // [P31W1] output (cleared by the Scope): the fused P31 launch staged x in quant_p30w2->ws_p30w2 (write_y == false) and did NOT
    // write args.x; launch_q4_fitq_router_finish_p30 then quantizes a different rq from that slab.
    bool                     x_staged_p31     = false;
};

// RAII: arms `tail` on the calling (enqueueing) thread for its lifetime; nests (restores the previous tail). Host-only state.
class Q4HcRouterP28Scope {
public:
    explicit Q4HcRouterP28Scope(Q4HcRouterP28Tail& tail) noexcept;
    ~Q4HcRouterP28Scope();
    Q4HcRouterP28Scope(const Q4HcRouterP28Scope&)            = delete;
    Q4HcRouterP28Scope& operator=(const Q4HcRouterP28Scope&) = delete;

private:
    Q4HcRouterP28Tail* prev_;
};

// == kQ4HcRouterP28WsBytes for every max_tokens (fixed: the chunk partials use a 16-token stride so every offset is T-independent
// and one workspace serves T = 1..16; the argument is kept for the brief's signature).
uint64_t q4_hc_router_p28_ws_bytes(uint32_t max_tokens = 8u) noexcept;
// Pure host predicate (shapes / sizes / alignment of every view, ws size); the standalone launcher returns InvalidArgument exactly
// when false, and the fused tail never fuses when false.
bool     q4_hc_router_p28_supported(const Q4HcRouterP28Args& a) noexcept;
// Standalone router (+ sg + dedup), ONE 64-WG launch. *out_dedup_done (optional) is cleared on entry and set true iff the dedup
// tables were written (see the dedup contract above).
Status   launch_q4_hc_router_shared_p28(HipStream& stream, const Q4HcRouterP28Args& a, bool* out_dedup_done = nullptr);
// launch_hc_read / launch_hc_mixer (inj_out null) of `w` + the router of `router`, with the up + mix and the router fused into ONE
// launch whenever the collapse reaches the legacy SIMT up + mix slot (otherwise the collapse runs unchanged and the standalone router
// follows). router.x must be x_out and router.num_tokens == num_tokens. x_out / inj_out / the hc workspace are bit-identical to
// launch_hc_read(stream, w, h, x_out, *inj_out, workspace, num_tokens, eps); the router outputs to launch_q4_hc_router_shared_p28.
// *out_fused (optional): true iff the fused launch ran. The 1x deferred-write and TP = 2 routes use Q4HcRouterP28Scope directly.
Status   launch_q4_hc_norm_down_router_shared_p28(HipStream& stream, const HcWeights& w, const DeviceView& h,
                                                  const DeviceView& x_out, const DeviceView* inj_out,
                                                  const DeviceView& workspace, uint32_t num_tokens, float eps,
                                                  const Q4HcRouterP28Args& router, bool* out_dedup_done = nullptr,
                                                  bool* out_fused = nullptr);

bool     qwen4_hc_router_fuse_p28_enabled() noexcept;          // override / cached env (on unless exactly "0")
void     set_hc_router_fuse_p28_override(int mode) noexcept;   // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_hc_router_fuse_p28_override() noexcept;
uint64_t get_hc_router_fuse_p28_launches() noexcept;           // successful launch_q4_hc_router_shared_p28 enqueues (standalone)
uint64_t get_hc_router_fuse_p28_fused_launches() noexcept;     // k_hc_up_mix_router_p28 enqueues (fused up + mix + router)
uint64_t get_hc_router_fuse_p28_dedup_launches() noexcept;     // enqueues of either kernel that wrote the dedup tables
void     reset_hc_router_fuse_p28_launches() noexcept;         // all three counters

// ---- [P28] MAGNETO_Q4_HC_PLANAR_PF_P28 -------------------------------------------------------------------------------------------
// (default 1; exactly "0" disables = the pre-P28 Class F W16 dispatch byte for byte; env read ONCE, the test override wins).
// Layout note: the Class F residual is per-token interleaved h [T, 4, 2048] BF16 in this codebase (no planar [4, stride_s, 2048]
// variant exists in qwen4_mhc.hip or qwen4_graph.cpp), so "planar" here names the prefill (T >= 512) slot, not a new layout.
// What it changes: the Class F W16 INT8 prefill DOWN in the BM = 32 slot (hc_collapse_f_i8_w16 with bm32 && !BM128 && !P21, i.e.
// hc_variant_tokens(T) in [512, 2048) -- [512, 1024) when the opt-in MAGNETO_Q4_MHC_PF_BM128_P24 is on) WITHOUT the fused hc_write (read_f /
// mixer_f / token-sliced read_f; write_read_f keeps bm32_w16 because two row-half WGs cannot both own the in-place h write) runs
// k_hc_norm_down_wmma_i8_bm32_p28: grid (ceil(T / 32) [stall-padded], 2) instead of (ceil(T / 32), 1) -- blockIdx.y selects the W_down
// row half (rows 128 y .. 128 y + 127, one 16-row tile per wave): at T = 512 the 16-WG grid (48 of 64 CUs idle) becomes 32 WGs, at
// T = 1023 32 -> 64, with half the WMMA / accumulator work (and VGPRs) per WG. Every per-(token, row) quantity is bm32_w16's verbatim
// (pass-1 r_inv chain, per-(token, 128-chunk) INT8 quantizer, 8 iu8 WMMAs per chunk, ascending-chunk fmaf chain, w_down_s epilogue,
// store_silu8; the inj dot8 chains + group8 / xor-8 merge run in the y = 0 WG only, which is also the only r_inv / inj writer) =>
// d / r_inv / inj / x 0-bit-diff vs the knob off; the up + mix (k_hc_up_mix_wmma_i8_bm64_w16, 128+ WGs already) is unchanged.
// Not done (documented): non-temporal h loads -- h is re-read by the up + mix right after the down (and by the next hc_write), so
// streaming it past L2 / MALL would turn those hits into DRAM reads; non-temporal x_out stores -- x feeds the very next launch.
// HipGraph-invariant (no device state). Launch counter: host enqueue count of the P28 down (a captured graph counts once).
bool     qwen4_hc_planar_pf_p28_enabled() noexcept;            // override / cached env (on unless exactly "0")
void     set_hc_planar_pf_p28_override(int mode) noexcept;     // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_hc_planar_pf_p28_override() noexcept;
uint64_t get_hc_planar_pf_p28_launches() noexcept;             // k_hc_norm_down_wmma_i8_bm32_p28 enqueues
void     reset_hc_planar_pf_p28_launches() noexcept;

// ---- [P29-W2] MAGNETO_Q4_HC_DOWN_P29W2 -------------------------------------------------------------------------------------------
// (opt-in default 0 after P29-W2 A/B; exactly "1" enables = k_hc_down_x_i8_wide_p29w2; env read ONCE, the test override wins).
// The Class X decode / verify down slot of k_hc_down_x_i8_wide_p18 (launch_down_x_i8: T = 5..8 on the production SIMT dispatch, i.e.
// DFlash2 R = 8 verify via launch_hc_read_from_hn on TP = 2, and every other launch_down_x_i8 caller that reaches that branch;
// rocprofv3 3.2bpw-moe34 TP = 2: 70.2 calls / step, 763 us / step) runs k_hc_down_x_i8_wide_p29w2 instead whenever
// q4_hc_down_p29w2_geometry_ok(hc, lowrank, inj != nullptr): kQ4HcDownP29w2Rows = 8 W_down rows per WG (P18: 4) -> lowrank / 8 W_down
// WGs + hc single-row W_inj WGs = 36 WGs at the production lowrank 256 (P18: 68 on 64 CUs = a 4-WG second residency wave) and 36
// instead of 68 sweeps over the T x 8192 F32 hn tensor. Body = k_hc_down_x_i8_wide_p21 with kR = 8 (hc_p21_opaque on the packed INT8
// words at the top of every token iteration keeps the int8 -> f32 unpack out of the hoisted live set: ~110 VGPRs under
// __launch_bounds__(256, 2); the tatooine ISA audit must confirm PRIV = VSP = SSP = 0). Per (row, token) every FP32 instruction and
// reduction order is P18's => dws / inj 0-bit-diff vs MAGNETO_Q4_HC_DOWN_P29W2=0 and rows_exact (row t of a T = 5..8 call == the T = 1
// call of that row). Precedence: everything that pre-empts the P18 slot still does (P24 / P25-CU / P20 / P17 / W15 / W12 / DU64 /
// WMMA-exact / MT_WMMA / native w32), and an explicitly opted-in MAGNETO_Q4_MHC_DEC_OCC_P21 keeps the slot for k_hc_down_x_i8_wide_p21.
// T = 1..4 keep their t1_vec16 / opt_vec16 / P22 kernels and T = 9..16 their P22 / wide_vec16 kernels (the knob only replaces P18).
// The P18 launch counter (q4_hc_down_p18_launches_for_test) still counts the slot; get_hc_down_p29w2_launches counts the P29W2
// enqueues (host enqueue counts: a captured graph counts once, replays never). No device state: HipGraph-invariant.
// NOTE: hc_collapse rejects lowrank % 8 != 0 and launch_hc_read_from_hn requires lowrank == 256, so the lowrank % 8 guard of the
// predicate is defensive (not reachable through the public entry points); the 64-WG cap is reachable with lowrank > 480 (+ inj).
inline constexpr uint32_t kQ4HcDownP29w2Rows   = 8u;   // W_down rows per k_hc_down_x_i8_wide_p29w2 workgroup
inline constexpr uint32_t kQ4HcDownP29w2MaxWgs = 64u;  // one WG per CU on the 64-CU R9700 (a single residency wave)
// Pure geometry part of the dispatch predicate (the slot itself -- T = 5..8, K == 8192, the P18 knob / co-residency guard and every
// precedence above -- is the enclosing launch_down_x_i8 branch).
constexpr bool q4_hc_down_p29w2_geometry_ok(uint32_t hc, uint32_t lowrank, bool with_inj) noexcept {
    return hc == 4u && lowrank >= kQ4HcDownP29w2Rows && (lowrank % kQ4HcDownP29w2Rows) == 0u &&
           lowrank / kQ4HcDownP29w2Rows + (with_inj ? hc : 0u) <= kQ4HcDownP29w2MaxWgs;
}
bool     qwen4_hc_down_p29w2_enabled() noexcept;               // override / cached env (on unless exactly "0")
void     set_hc_down_p29w2_override(int mode) noexcept;        // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_hc_down_p29w2_override() noexcept;
uint64_t get_hc_down_p29w2_launches() noexcept;                // k_hc_down_x_i8_wide_p29w2 enqueues
void     reset_hc_down_p29w2_launches() noexcept;

// ---- [P29-W3] MAGNETO_Q4_HC_DOWN_P29W3 -------------------------------------------------------------------------------------------
// (default 1; exactly "0" disables = the P18 slot byte for byte; env read ONCE, the test override wins). The Class X decode / verify
// down slot of k_hc_down_x_i8_wide_p18 (launch_down_x_i8, T = 5..8 on the production SIMT dispatch) runs k_hc_down_x_i8_wide_p29w3
// whenever q4_hc_down_p29w3_geometry_ok(hc, lowrank, inj != nullptr): kQ4HcDownP29w3Rows = 2 W_down rows per WG (P18: 4) -> lowrank / 2
// W_down WGs + hc single-row W_inj WGs = 128 + 4 = 132 WGs at lowrank 256 (P18: 68 WGs = ~1 WG / CU with 4 serial weight rows each),
// __launch_bounds__(256, 4) (<= 128 VGPRs: wv[2][2] = 16 + two 16-VGPR hn buffers + acc[2]; >= 2 co-resident WGs / CU, the 132 WGs
// are ONE residency wave). The P18 body's q4_w10_fence inside every (t, k16) step (k16 = 1 hn loads issued only after the k16 = 0
// dots: one exposed L2 round trip per step) is replaced by a double-buffered hn prefetch across (t, k16): both k16 halves of token 0
// are primed before the token loop, and each half's buffer is refilled with token min(t + 1, T - 1) right after its dot16_i8 consumed
// it (so the next step's load is always in flight under the current step's dots; the clamp keeps the last refill in bounds without a
// branch). The W_inj WGs prefetch the next token's 8 hn float4s under the current token's dot8 chain the same way.
// Per (row, token) every FP32 instruction is P18's: dot16_i8 over k16 = 0 then 1 (W_down) / dot8 over j = 0..3 at (j * 256 + tid) * 8
// (W_inj) from 0.0f, wave32_sum, the ascending-wave LDS merge s_part[(t * kR + q) * kWaves + wave], silu_f32((sum * w_down_s[r]) / hc)
// / 2 * sigmoid_f32(sum / hc) => dws / inj 0-bit-diff vs MAGNETO_Q4_HC_DOWN_P29W3=0 and rows_exact. Precedence: everything that
// pre-empts the P18 slot still does; inside the slot an explicitly enabled MAGNETO_Q4_MHC_DEC_OCC_P21 (k_hc_down_x_i8_wide_p21) and
// MAGNETO_Q4_HC_DOWN_P29W2=1 (k_hc_down_x_i8_wide_p29w2, when its geometry fits) keep their kernels. The P18 slot counter still
// counts the slot; the P29W3 counter counts k_hc_down_x_i8_wide_p29w3 enqueues (host enqueue counts: a captured graph counts once).
// No device state: HipGraph-invariant.
inline constexpr uint32_t kQ4HcDownP29w3Rows   = 2u;    // W_down rows per k_hc_down_x_i8_wide_p29w3 workgroup
inline constexpr uint32_t kQ4HcDownP29w3MaxWgs = 192u;  // 3 WGs / CU on 64 CUs (1,536 waves: clear of the 2048 k +- 64 stall)
// Pure geometry part of the dispatch predicate (the slot itself is the enclosing launch_down_x_i8 P18 branch).
constexpr bool q4_hc_down_p29w3_geometry_ok(uint32_t hc, uint32_t lowrank, bool with_inj) noexcept {
    return hc == 4u && lowrank >= kQ4HcDownP29w3Rows && (lowrank % kQ4HcDownP29w3Rows) == 0u &&
           lowrank / kQ4HcDownP29w3Rows + (with_inj ? hc : 0u) <= kQ4HcDownP29w3MaxWgs;
}
bool     qwen4_hc_down_p29w3_enabled() noexcept;                         // override / cached env (opt-in default 0; "1" enables)
void     qwen4_hc_set_down_p29w3_override_for_test(int mode) noexcept;   // -1 = env / default (off), 0 = off, other = on (stored 1)
int      qwen4_hc_get_down_p29w3_override_for_test() noexcept;
uint64_t qwen4_hc_down_p29w3_launches_for_test() noexcept;               // k_hc_down_x_i8_wide_p29w3 enqueues
void     qwen4_hc_reset_down_p29w3_launches_for_test() noexcept;

// ---- [P29-W3] MAGNETO_Q4_HC_ROUTER_P29W3 -----------------------------------------------------------------------------------------
// (default 1; exactly "0" disables = k_hc_up_mix_router_p28 byte for byte; env read ONCE, the test override wins). Whenever the fused
// P28 up + mix + router tail fires (hc_p28_up_router_try: MAGNETO_Q4_HC_ROUTER_FUSE_P28 on, legacy SIMT up + mix slot, valid router
// args) it launches k_hc_up_mix_router_p29w3 instead of k_hc_up_mix_router_p28: identical grid (128 WGs) / block (256) / workspace /
// tickets / argument list, and
//   phase 1: the T x 256 F32 dws tile is staged ONCE per WG into LDS (aliased onto the phase-3 logits tile s_lg, 16 KiB at T = 16)
//            behind one LDS-only barrier, after the register-resident W_up words / scale are issued; every half-wave then reads its
//            16 dws per token from LDS (hc_up_mix_p18_batch = hc_up_mix_w12_batch with the operand from LDS: the same F32 values, the
//            same dot16 / reduce_scatter16 / sigmoid / shuffle-mix instructions) instead of 16 half-waves re-reading it from L2;
//   phase 2: the chunk reducer issues its W_router tile loads BEFORE the agent-scope relaxed atomic loads of x.
// Hand-off / release fences / relaxed agent tickets / phase 3 are P28's verbatim (no acquire fence, LDS-only barriers; phase 1 reads of
// the aliased LDS are separated from phase 3a's writes by the two ticket barrier pairs) => x / logits / ids / weights / sg / dedup
// tables 0-bit-diff vs MAGNETO_Q4_HC_ROUTER_P29W3=0, rows_exact. get_hc_router_fuse_p28_fused_launches keeps counting the fused slot;
// the P29W3 counter counts k_hc_up_mix_router_p29w3 enqueues (host enqueue counts: a captured graph counts once).
bool     qwen4_hc_router_p29w3_enabled() noexcept;                       // override / cached env (opt-in default 0; "1" enables)
void     qwen4_hc_set_router_p29w3_override_for_test(int mode) noexcept; // -1 = env / default (off), 0 = off, other = on (stored 1)
int      qwen4_hc_get_router_p29w3_override_for_test() noexcept;
uint64_t qwen4_hc_router_p29w3_launches_for_test() noexcept;             // k_hc_up_mix_router_p29w3 enqueues
void     qwen4_hc_reset_router_p29w3_launches_for_test() noexcept;

// ---- [P29-W5] MAGNETO_Q4_HC_ROUTER_P29W5 -----------------------------------------------------------------------------------------
// (default 1; exactly "0" disables = k_hc_up_mix_router_p28 byte for byte; env read ONCE, the test override wins). Whenever the fused
// P28 up + mix + router tail fires (hc_p28_up_router_try) it launches k_hc_up_mix_router_p29w5 instead of k_hc_up_mix_router_p28:
// identical grid (128 WGs) / block (256) / workspace / tickets / argument list. Register / LDS diet (data movement only):
//   phase 1 : P28's per-column up + mix (hc_up_mix_w12_batch, dws from global) with hc_p21_opaque on the packed W_up words w0..w3 at the
//             top of every 4-token batch (the P21 idiom: the int8 -> f32 unpack is no longer hoisted out of the batch loop, i.e. no
//             64 live F32 weight copies);
//   phase 2 : the shared x operand xv[2][4] (32 VGPRs) is loaded once, the W_router tile of ONE expert tile u at a time (wv[2][4], 32
//             VGPRs instead of P28's wv[2][2][4] = 64): u = 0's tile is issued before the x atomic loads, u = 1's after u = 0's WMMA
//             chain + partial store (q4_w10_fence);
//   LDS     : ONE 16,384 B array s_lg[16][256] (P28: 17,924 B). The hand-off flag lives in s_lg[0][0] (s_lg is unused before phase 3a;
//             one extra LDS-only barrier in the final WG separates every wave's last flag read from phase 3a's first s_lg write);
//             the top-k ids stay in registers (tk_row's lane < topk value) until a barrier ends every tk_row read of s_lg, and only
//             then are s_tk / s_id / s_lead laid out over the dead s_lg (s_lg words [0, 128) / [128, 256) / [256, 384)).
//   launch bounds (kThreads = 256, 4): waves / SIMD (this repo's convention, see the note at the top of qwen4_mhc.hip), i.e. <= 128
//             VGPRs; the reduction is structural (natural live set ~90 VGPRs: phase 1 ~= k_hc_up_mix_x_i8_rd16_vec16_p21's body).
// Every FP32 instruction / WMMA K-step / reduction order is P28's => x / logits / ids / weights / sg / dedup tables 0-bit-diff vs
// MAGNETO_Q4_HC_ROUTER_P29W5=0, rows_exact. No acquire fence / buffer_inv / global_inv; LDS-only barriers.
// Precedence: an enabled MAGNETO_Q4_HC_ROUTER_P29W3 (env "1" or override > 0) keeps k_hc_up_mix_router_p29w3; with the P29W5 override at
// -1, P29W5 also yields whenever the P29W3 router override is pinned (>= 0), so the P29W3 suite keeps its exact routes. An override > 0
// forces P29W5 over everything but an enabled P29W3. get_hc_router_fuse_p28_fused_launches keeps counting the fused slot; the P29W5
// counter counts k_hc_up_mix_router_p29w5 enqueues (host enqueue counts: a captured graph counts once). The tatooine ISA audit must
// confirm VGPR / LDS = 16,384 B / PRIV = VSP = SSP = 0.
inline constexpr uint32_t kQ4HcRouterP29w5LdsBytes = 16384u;  // the kernel's ONLY __shared__ array (static_assert'ed in the .hip)
bool     qwen4_hc_router_p29w5_enabled() noexcept;                       // override / cached env (default 1; exactly "0" disables)
void     qwen4_hc_set_router_p29w5_override_for_test(int mode) noexcept; // -1 = env / default (on), 0 = off, other = on (stored 1)
int      qwen4_hc_get_router_p29w5_override_for_test() noexcept;
uint64_t qwen4_hc_router_p29w5_launches_for_test() noexcept;             // k_hc_up_mix_router_p29w5 enqueues
void     qwen4_hc_reset_router_p29w5_launches_for_test() noexcept;

// ---- [P29-W6] MAGNETO_Q4_HC_ROUTER_P29W6 -----------------------------------------------------------------------------------------
// (default 0, opt-in: non-empty and != "0" enables; off = the pre-P29W6 fused-slot dispatch byte for byte; env read ONCE, the test
// override wins; pruned after A/B #19894: 156 VGPR regressed -14.9 tok/s sum). When enabled, whenever
// the fused P28 up + mix + router tail fires (hc_p28_up_router_try) it launches k_hc_up_mix_router_p29w6 instead of the P29W3 / P29W5 /
// P28 kernel: identical grid (128 WGs) / block (256) / workspace / tickets / argument list. k_hc_up_mix_router_p29w5 (16,384 B LDS,
// opaque W_up words, flag in s_lg[0][0], register-parked top-k ids) with the two live sets P29W5 left at P28's size streamed
// (P28: 141 VGPRs / 17,924 B LDS; P29W5: 157 VGPRs / 16,384 B):
//   phase 2 : K half g = 0, 1 is the OUTER (unroll 1) loop: x operand xv[4] (16 VGPRs) per g, ONE W_router register set wv[4] (16)
//             reloaded for tile u = 0 then u = 1 (q4_w10_fence between), two accumulators => 48 operand + accumulator VGPRs (P28: 112);
//             each accumulator keeps P28's chain order (g = 0, q = 0..3) -> (g = 1, q = 0..3) from zero.
//   phase 3a: one 4-chunk split sp of an expert pair at a time (pv[4] instead of pv[16] + plo / phi[4]); sp = 0 assigned, sp = 1..3
//             added in ascending order = P28's (((p0 + p1) + p2) + p3).
//   launch bounds (kThreads = 256, 2) (the waves-per-EU request is non-binding on gfx1201: the reduction is structural). Target
//             <= 104 VGPRs with 16,384 B LDS.
// Every FP32 instruction / WMMA K-step / reduction order is P28's => x / logits / ids / weights / sg / dedup tables 0-bit-diff vs
// k_hc_up_mix_router_p28 (MAGNETO_Q4_HC_ROUTER_P29W6=0 with P29W3 / P29W5 at their opt-in default off), rows_exact. No acquire fence /
// buffer_inv / global_inv; LDS-only barriers. Precedence in the fused slot: P29W6 (when its dispatch holds) -> an enabled P29W3 ->
// an enabled P29W5 -> P28 (the pre-P29W6 P29W3-over-P29W5 order is kept). With the P29W6 override at -1 the knob yields (off) whenever
// the P29W3 or the P29W5 router override is pinned (>= 0), so those suites keep their exact routes; an override > 0 forces P29W6 over
// everything. get_hc_router_fuse_p28_fused_launches keeps counting the fused slot; the P29W6 counter counts k_hc_up_mix_router_p29w6
// enqueues (host enqueue counts: a captured graph counts once). The tatooine ISA audit must confirm VGPR <= 104 / LDS = 16,384 B /
// PRIV = VSP = SSP = 0.
inline constexpr uint32_t kQ4HcRouterP29w6LdsBytes = 16384u;  // the kernel's ONLY __shared__ array (static_assert'ed in the .hip)
bool     qwen4_hc_router_p29w6_enabled() noexcept;                       // override / cached env (default 0; non-empty != "0" enables)
void     qwen4_hc_set_router_p29w6_override_for_test(int mode) noexcept; // -1 = env / default (off), 0 = off, other = on (stored 1)
int      qwen4_hc_get_router_p29w6_override_for_test() noexcept;
uint64_t qwen4_hc_router_p29w6_launches_for_test() noexcept;             // k_hc_up_mix_router_p29w6 enqueues
void     qwen4_hc_reset_router_p29w6_launches_for_test() noexcept;

// ---- [P29-W5] MAGNETO_Q4_HC_DOWN_P29W5 -------------------------------------------------------------------------------------------
// (default 1; "0" disables = the pre-P29W5 dispatch byte for byte, "2" selects mode 2, anything else non-empty mode 1; env read ONCE, the
// test override wins: -1 = env / default, 0 = off, 2 = mode 2, any other value = mode 1). The Class X decode / verify down at
// T = 5..16 on the production SIMT dispatch (launch_down_x_i8: the P18 slot at T = 5..8 and the P22 / wide_vec16<4u> slot at T = 9..16)
// runs k_hc_down_x_i8_wide_p29w5<kTokGroup, kInjWgs> (4 W_down rows / WG, lowrank / 4 = 64 W_down WGs at production):
//   mode 1 (default): <16, false>, grid (lowrank / 4, 1): EVERY T = 5..16 token in one sweep (W_down read ONCE; the T = 9..16 slot used
//            to read it twice on 130 WGs incl. a serial 4-row x 8-token W_inj tail WG), the hc x T W_inj (row, token) dots folded one
//            per WG into WGs 0 .. hc * T - 1 (hc * 16 = 64 = every WG at T = 16; lowrank / 4 >= hc * min(T, 16) required).
//   mode 2   : T = 9..16 <8, false>, grid (lowrank / 4, 2) = 128 WGs (the P22 layout: 8-token groups, W_inj folded per group);
//              T = 5..8  <8, true>,  grid (lowrank / 4 + hc, 1) = 68 WGs (the P18 / P21 layout: hc dedicated single-row W_inj WGs).
// Body (both modes): the W_down words stay PACKED in registers (wv[4][2] = 32 VGPRs) with hc_p21_opaque at the top of every token
// iteration (no hoisted int8 -> f32 unpack: P18 measured 173 VGPRs without it), hn streamed through a double buffer (xa0 / xa1: both k16
// halves of token 0 primed, each refilled with token min(t + 1, nt - 1) right after its dot16_i8 consumed it), __launch_bounds__(256, 4)
// (<= 128 VGPRs by this repo's waves-per-EU convention; natural live set ~80). ONE LDS-only barrier, every early exit block-uniform and
// before it. Per (row, token) every FP32 instruction is P18's: dot16_i8 over k16 = 0 then 1 (W_down) / dot8 over j = 0..3 at
// (j * 256 + tid) * 8 (W_inj) from 0.0f, wave32_sum, the ascending 8-wave LDS merge, silu_f32((sum * w_down_s[r]) / hc) /
// 2 * sigmoid_f32(sum / hc) => dws / inj 0-bit-diff vs k_hc_down_x_i8_wide_p18 / _p21 / _p22 / wide_vec16<4u> (knob 0) and rows_exact.
// Precedence (launch_down_x_i8): everything that pre-empts the T = 5..16 SIMT slots still does (P24 / P20 / P17 / P25-CU / W15 / W12 /
// MT_WMMA / WMMA-exact / native w32 / the P18 knob for T = 5..8), and inside the slots an enabled MAGNETO_Q4_MHC_DEC_OCC_P21,
// MAGNETO_Q4_HC_DOWN_P29W2 / _P29W3 (T = 5..8) or MAGNETO_Q4_MHC_DEC_FAST_P22 (T = 9..16) keeps its kernel. With the P29W5 override at -1
// the knob also yields (mode 0) whenever one of the OCC_P21 / P29W2 / P29W3 / DEC_FAST_P22 overrides is pinned (>= 0), so the legacy suites
// keep their exact routes; an override > 0 forces P29W5 wherever its slot is reached. T = 1..4 are unchanged. The P18 slot counter
// (q4_hc_down_p18_launches_for_test) still counts the T = 5..8 slot; the P29W5 counter counts k_hc_down_x_i8_wide_p29w5 enqueues (host
// enqueue counts: a captured graph counts once). No device state: HipGraph-invariant.
inline constexpr uint32_t kQ4HcDownP29w5Rows    = 4u;    // W_down rows per k_hc_down_x_i8_wide_p29w5 workgroup
inline constexpr uint32_t kQ4HcDownP29w5Mode1Tg = 16u;   // mode 1 token group (every T <= 16 in one sweep)
inline constexpr uint32_t kQ4HcDownP29w5Mode2Tg = 8u;    // mode 2 token group
inline constexpr uint32_t kQ4HcDownP29w5MaxWgs  = 128u;  // 64 CUs x 2 WGs / CU (one residency wave)
// Pure geometry part of the dispatch predicate for mode (1 | 2) at T (5..16): hc == 4, lowrank % 4 == 0, every folded W_inj unit of a
// token group has a W_down WG, and the grid fits one residency wave.
constexpr bool q4_hc_down_p29w5_geometry_ok(uint32_t hc, uint32_t lowrank, bool with_inj, uint32_t T, uint32_t mode) noexcept {
    if (hc != 4u || lowrank < kQ4HcDownP29w5Rows || (lowrank % kQ4HcDownP29w5Rows) != 0u || T < 5u || T > 16u) return false;
    if (mode != 1u && mode != 2u) return false;
    const uint32_t nb = lowrank / kQ4HcDownP29w5Rows;
    if (mode == 2u && T <= kQ4HcDownP29w5Mode2Tg) return nb + (with_inj ? hc : 0u) <= kQ4HcDownP29w5MaxWgs;  // dedicated W_inj WGs
    const uint32_t tg = (mode == 1u) ? kQ4HcDownP29w5Mode1Tg : kQ4HcDownP29w5Mode2Tg;
    const uint32_t gy = (T + tg - 1u) / tg;
    const uint32_t nt = T < tg ? T : tg;  // largest token group
    return (!with_inj || nb >= hc * nt) && nb * gy <= kQ4HcDownP29w5MaxWgs;
}
static_assert(q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 16u, 1u) && q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 5u, 1u) &&
                  q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 8u, 2u) && q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 16u, 2u),
              "P29W5 down: production lowrank 256 fits both modes at T = 5..16");
static_assert(!q4_hc_down_p29w5_geometry_ok(4u, 252u, true, 16u, 1u) && q4_hc_down_p29w5_geometry_ok(4u, 252u, false, 16u, 1u) &&
                  !q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 4u, 1u) && !q4_hc_down_p29w5_geometry_ok(3u, 256u, true, 8u, 1u) &&
                  !q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 8u, 0u),
              "P29W5 down: W_inj units need hc * 16 W_down WGs in mode 1; T < 5 / hc != 4 / mode 0 fall back");
uint32_t qwen4_hc_down_p29w5_mode() noexcept;                            // override / cached env mode (0 / 1 / 2), no yield rule
bool     qwen4_hc_down_p29w5_enabled() noexcept;                         // qwen4_hc_down_p29w5_mode() != 0
void     qwen4_hc_set_down_p29w5_override_for_test(int mode) noexcept;   // -1 = env / default (1), 0 = off, 2 = mode 2, other = 1
int      qwen4_hc_get_down_p29w5_override_for_test() noexcept;
uint64_t qwen4_hc_down_p29w5_launches_for_test() noexcept;               // k_hc_down_x_i8_wide_p29w5 enqueues (any mode)
void     qwen4_hc_reset_down_p29w5_launches_for_test() noexcept;

// =====================================================================================================================================
// [P30] Slice D: fused resident BF16 HC mixer, FITQ HC + router hook, lossless sequence-parallel prefill HC (TP = 2).
// =====================================================================================================================================
//
// ---- [P30] MAGNETO_Q4_HC_BF16_FUSED_P30 ---------------------------------------------------------------------------------------------
// (default 1; exactly "0" disables = the split BF16 Class X dispatch byte for byte; env read ONCE, the test override wins).
// Geometry: THIS repo's Qwen4-35B-A3B config is hidden 2048, hc 4, lowrank 256 (kQ4Hidden / kQ4HcCount / kQ4HcLowrank), NOT the
// lowrank 128 / 141 of other engines' HC mixers; the kernel is specialized for exactly (2048, 4, 256).
// Slot: the "split BF16" Class X collapse of hc_collapse (launch_hc_read / launch_hc_mixer, also reached through
// launch_q4_hc_norm_down_router_shared_p28 and launch_q4_fitq_hc_router_p30) = a module WITHOUT per-row INT8 shadows and without
// native int8_w32 tensors, whose split sequence is k_hc_norm_w32_x<0, false> (or k_rmsnorm) -> k_hc_down_x<4, true> /
// k_hc_down_x_t1<4, true> -> k_hc_up_mix_x<4> / k_hc_up_mix_x_t1<4> (3 launches). At T = 1..24 (kQ4HcBf16P30MaxTokens) it runs
// ONE launch of k_hc_bf16_fused_p30 instead (the INT8-shadow production path is NOT touched):
//   grid = EXACTLY kQ4HcBf16P30Wgs = 64 workgroups x 256 threads (never stall-padded, every WG reaches the single grid barrier)
//   phase A (every WG, no cross-WG data): the exact inv_rms of all 4 T (token, stream) rows, one wave per row (hc_row_inv_rms_wave =
//            the k_hc_norm_w32_x / k_rmsnorm<256> order, bit for bit) into LDS; hn is NEVER materialized: every consumer forms it on
//            the fly with the k_hc_norm_w32_x expression (h * inv_rms) * (1 + norm_w) from the read-only BF16 residual.
//   phase B (WG b): W_down rows b, b + 64, b + 128, b + 192 (+ W_inj row b for b < 4 when inj is requested), the k_hc_down_x per-row
//            arithmetic verbatim (chunk c = (j * 256 + tid) * 8, ascending dot8 chain from 0.0f, wave32_sum, ascending 8-wave LDS merge,
//            z = sum / 4, strict silu_f32 / 2 * sigmoid_f32) -> dws (F32, at workspace + align256(T * 8192 * 4), the split path's slot)
//            and the new gains -> inj.
//   ONE grid barrier (agent scope, global_inv = 0): every wave fence(RELEASE, agent) -> LDS-only barrier -> thread 0 relaxed agent
//            arrival on a self-resetting magic | count word -> relaxed agent polls with s_sleep -> LDS-only barrier. NO acquire fence,
//            NO buffer_inv / global_inv: the only cross-WG data (dws, T x 1 KiB) is read back exclusively with
//            __hip_atomic_load(RELAXED, AGENT) (served by L2, never by a stale L0 line) and staged once per WG in LDS.
//   phase C (WG b, wave w): hidden column pairs p = 8 b + w, + 512 (k_hc_up_mix_x per-column arithmetic verbatim: W_up rows register
//            resident, lane chunk lane * 8, dot8 from 0.0f, wave32_sum, acc = fmaf(sigmoid_f32(da[s]), hn[s], acc) ascending s,
//            x = bf16_rne(acc / 4)).
//   => x_out / inj / dws are 0-bit-diff vs the split BF16 path (and rows_exact: T == 1 == row t of T >= 2). hn F32 is NOT written
//      (the split path's workspace hn is scratch, not an output); the BF16 intermediates of other engines' fused mixers are NOT used
//      here (they would break byte-exactness vs this repo's F32 dws).
// Why it cannot deadlock on the 64-CU gfx1201: (1) the grid is exactly 64 WGs (one per CU on average), (2) the host only takes the
// path when hipOccupancyMaxActiveBlocksPerMultiprocessor(k_hc_bf16_fused_p30) x CUs >= 64 (cached per device; otherwise the split
// launches run), so all 64 WGs fit co-resident on an idle device and any concurrently running finite kernel only delays (never
// prevents) the dispatch of the remaining WGs, (3) no WG returns or branches around the barrier, (4) the arrival word idles at 0
// after every launch (the last of the 128 arrivals resets it: HipGraph replay safe, no memset node, no device global) and a stale
// word without the 48-bit signaling-NaN magic is treated as 0, (5) a wait that never completes traps after a bounded number of
// s_sleep polls (fails loudly instead of hanging). Never launch it concurrently with another persistent / spin-waiting kernel that
// fills every CU (the TP = 2 P2P kernels run in stream order on the same stream).
// Workspace: hc_workspace_bytes(T) (the split path's), 16 B aligned; the arrival word is the first 8 B (the unused hn slot).
inline constexpr uint32_t kQ4HcBf16P30MaxTokens = 24u;
inline constexpr uint32_t kQ4HcBf16P30Wgs       = 64u;
bool     qwen4_hc_bf16_fused_p30_enabled() noexcept;                        // override / cached env (on unless exactly "0")
void     qwen4_hc_set_bf16_fused_p30_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      qwen4_hc_get_bf16_fused_p30_override_for_test() noexcept;
uint64_t qwen4_hc_bf16_fused_p30_launches_for_test() noexcept;              // k_hc_bf16_fused_p30 enqueues
void     qwen4_hc_reset_bf16_fused_p30_launches_for_test() noexcept;
// True iff launch_hc_read (inj_out != nullptr) / launch_hc_mixer (inj_out == nullptr) of this call runs k_hc_bf16_fused_p30
// (knob, T, geometry, the split-BF16 slot, sizes / alignment, co-residency). A pure host function (cached knobs / device query).
bool     hc_bf16_fused_p30_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, const DeviceView* inj_out,
                                     const DeviceView& workspace, uint32_t num_tokens) noexcept;
// Direct entry (InvalidArgument when !hc_bf16_fused_p30_supported; nothing enqueued).
Status   launch_hc_bf16_fused_p30(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                  const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps = kQ4RmsEps);

// ---- [P30] MAGNETO_Q4_FITQ_HC_ROUTER_P30 --------------------------------------------------------------------------------------------
// (default 1; exactly "0" disables; env read ONCE, the test override wins). FITQ MoE block entry (T = 1..16) that runs
//     hc_collapse (launch_hc_read / launch_hc_mixer) + router logits + exact top-k softmax (+ renorm) [+ the FITQ A8 input quantizer]
// with the mHC up + mix and the router FUSED into ONE launch wherever the collapse reaches the legacy SIMT up + mix slot (the P28 /
// P29W3 / P29W5 / P29W6 kernel; else the bit-identical standalone P28 router follows). The FITQ path has no W4A8 dedup tables: the
// router args' `moe` view is ignored (cleared). Then, when `rq` is non-null and rq->enabled, launch_fitq_rotate_quant_a8(x, sign_in,
// a_i8, amax, suma, T, 2048, rot_in) -- the unchanged core launcher on the same x, so a_i8 / amax / suma are bit-identical to the
// separate sequence. It is NOT fused into the router kernel (an exact in-kernel WHT quantizer twin of every core rot_in variant is out
// of scope here): the saving is the up + mix / router launch pair -> 1 launch (+ 1 gap) per MoE block (40 per decode step).
// Outputs x / inj / logits / ids / wts (/ sg) are 0-bit-diff vs launch_hc_read + launch_q4_router_topk_p20 (+ k_shared_sgate) exactly
// when router_and_topk would take its P20 route (q4_router_wmma_fused_w15_enabled() && d_exact && q4_topk_fast_enabled() &&
// !q4_router_wmma_enabled() && !q4_router_fast_enabled(); the graph keeps that predicate, see the wiring snippet of the P28 block).
// Knob off: launch_hc_read / mixer + launch_q4_hc_router_shared_p28 (standalone, same bits) + the quantizer.
struct Q4FitqRotQuantP30 {
    bool       enabled = false;
    bool       is_fitq2 = false; // FITQ 2.0 block-128 A8 (`rot_in == 128`, `amax` = `scale_blk_f32 [T, 16]`, `suma` = `wsuma_f32 [T]`)
    DeviceView sign_in;    // U32 signs of the gate_up R_in rotation (required iff rot_in > 1)
    DeviceView a_i8;       // I8  [T, 2048]
    DeviceView amax;       // F32 [T] (FITQ 1.0) or F32 [T, 16] `scale_blk` (FITQ 2.0)
    DeviceView suma;       // I32 [T] (FITQ 1.0) or F32 [T] `wsuma` (FITQ 2.0)
    uint32_t   rot_in = 1;
    // [P30W2] fused-quantizer workspace (>= q4_hc_quant1_p30w2_ws_bytes(), 16 B aligned, first kQ4HcQuantP30W2ZeroBytes zeroed ONCE).
    // Null view => the quantizer always runs as its own launch (the pre-P30W2 behaviour).
    DeviceView ws_p30w2;
    // [P31W1] MAGNETO_Q4_HC_QUANT_P31 `write_y`: false => the caller consumes ONLY a_i8 / amax / suma (and the router outputs) of a
    // P31-fused launch, so the collapse's x is staged in the workspace (needs ws_p30w2 >= q4_hc_quant_p31_ws_bytes()) and the
    // caller's x_out is NOT written. Unfused / P30W2 / too-small-workspace paths always write x_out (false is a permission, not an
    // obligation). Default true = every pre-P31 caller unchanged.
    bool write_x_p31 = true;
};
bool     qwen4_fitq_hc_router_p30_enabled() noexcept;                        // override / cached env (on unless exactly "0")
void     qwen4_set_fitq_hc_router_p30_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      qwen4_get_fitq_hc_router_p30_override_for_test() noexcept;
uint64_t qwen4_fitq_hc_router_p30_launches_for_test() noexcept;              // successful entry calls
uint64_t qwen4_fitq_hc_router_p30_fused_launches_for_test() noexcept;        // calls whose up + mix + router ran as ONE launch
void     qwen4_reset_fitq_hc_router_p30_launches_for_test() noexcept;
// Full entry (launch_hc_read / launch_hc_mixer callers and tests). router.x must be x_out, router.num_tokens == num_tokens <= 16.
// *out_fused (optional): the up + mix and the router ran as ONE launch.
Status   launch_q4_fitq_hc_router_p30(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                      const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps,
                                      const Q4HcRouterP28Args& router, const Q4FitqRotQuantP30* rq = nullptr,
                                      bool* out_fused = nullptr);
// Graph tail: the caller ran ITS OWN hc_collapse (1x deferred write / TP = 2 read_from_hn / plain read) inside a Q4HcRouterP28Scope
// armed with `tail` (args.moe cleared, want_dedup = false). Runs the standalone router when !tail.fused, then the quantizer.
Status   launch_q4_fitq_router_finish_p30(HipStream& stream, const Q4HcRouterP28Tail& tail, const Q4FitqRotQuantP30* rq = nullptr);

// ---- [P30] MAGNETO_Q4_PF_HC_SP_P30 --------------------------------------------------------------------------------------------------
// (default 1; exactly "0" disables; env read ONCE, the test override wins; MAGNETO_Q4_PF_HC_SP_P17 is untouched, so "0" here restores
// the Phase-29 graph behaviour). Bit-exact TP = 2 sequence-parallel prefill HC: rank r runs the Class F W16 INT8 collapse of ITS token
// rows of a full-T prefill (T >= kQ4HcSpP30MinTokens) with the P21 token-sliced worker (launch_hc_*_f_tokens_p21: FULL-T views, FULL-T
// workspace hc_class_f_workspace_bytes(T), the BM = 32 / 64 / 128 / P21 / P27 variant keyed on the full T), whose rows are 0-bit-diff vs
// the unsliced launch for ANY slice -- so, unlike the P17 row entries (slice workspace, slice-keyed gates, >= 256 rows / rank and a
// rounded-UP split that rejects e.g. T = 520), every T >= 512 (odd / arbitrary included) splits cleanly:
//     m0 = floor(T / 2) rounded DOWN to 64 (T < 1024) / 128 (T >= 1024): rank 0 = [0, m0), rank 1 = [m0, T)   (m0 >= 256, T - m0 >= 256)
// The row exchange afterwards is the caller's (launch_p2p_exchange_rows_bf16), exactly like the P17 SP route.
inline constexpr uint32_t kQ4HcSpP30MinTokens = 512u;
constexpr bool q4_hc_sp_split_p30(uint32_t full_tokens, uint32_t rank, uint32_t* row_off, uint32_t* row_cnt) noexcept {
    const uint32_t align = full_tokens >= 1024u ? 128u : 64u;
    const uint32_t m0    = (full_tokens / 2u) & ~(align - 1u);
    *row_off             = rank == 0u ? 0u : m0;
    *row_cnt             = rank == 0u ? m0 : (full_tokens > m0 ? full_tokens - m0 : 0u);
    return full_tokens >= kQ4HcSpP30MinTokens && m0 != 0u && full_tokens > m0;
}
static_assert([] {
    uint32_t o0 = 0u, c0 = 0u, o1 = 0u, c1 = 0u;
    bool     ok = true;
    for (uint32_t t = 512u; t <= 4096u; ++t) {
        ok = ok && q4_hc_sp_split_p30(t, 0u, &o0, &c0) && q4_hc_sp_split_p30(t, 1u, &o1, &c1) && o0 == 0u && c0 == o1 &&
             c0 + c1 == t && c0 >= 256u && c1 >= 256u && c1 >= c0;
    }
    return ok;
}(), "P30 SP split: every T in [512, 4096] splits into two aligned slices of >= 256 rows (rank 1 takes the remainder)");
bool     q4_pf_hc_sp_p30_enabled() noexcept;                         // override / cached env (on unless exactly "0")
void     qwen4_set_pf_hc_sp_p30_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      qwen4_get_pf_hc_sp_p30_override_for_test() noexcept;
uint64_t qwen4_pf_hc_sp_p30_launches_for_test() noexcept;            // successful slice enqueues
void     qwen4_reset_pf_hc_sp_p30_launches_for_test() noexcept;
// Knob + T >= 512 + the P21 token-slice predicate of the slice (full-T views / workspace).
bool     hc_read_f_sp_p30_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, const DeviceView* inj_out,
                                    const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept;
bool     hc_write_read_f_sp_p30_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                          const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                          uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept;
// read_f (inj_out != nullptr) / mixer_f (inj_out == nullptr) of rows [row_off, row_off + row_cnt) of the full-T call.
Status   launch_hc_read_f_sp_p30(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                 const DeviceView* inj_out, const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off,
                                 uint32_t row_cnt, float eps = kQ4RmsEps);
// write (h += inj * y) + read_f of the rows (inj rows in / out).
Status   launch_hc_write_read_f_sp_p30(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                       Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                       uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt, float eps = kQ4RmsEps);


// =====================================================================================================================================
// [P30W2] MAGNETO_Q4_HC_QUANT1_FUSE_P30W2 -- the FITQ per-row A8 input quantizer fused into the decode mHC up + mix epilogue.
// =====================================================================================================================================
// (default 1; exactly "0" disables = the separate launch_fitq_rotate_quant_a8 byte for byte; env read ONCE, the test override wins).
// What it replaces: launch_fitq_rotate_quant_a8(x, sign_in, a_i8, amax, suma, T, K = 2048, rot_in) right after an hc_collapse that
// produced x. Production FITQ (Launch80 v1.0.3 / 5.00bpw) has rot_in == 2048 on the expert gate_up and on the GDN / GQA input
// projections, i.e. the profiled k_fitq_rotate_quant_a8_fast2048<1u> (NBLKS = 1 => K = 2048; the template argument is NOT rot_in).
// Supported rot_in: 2048 (0-bit-diff vs k_fitq_rotate_quant_a8_fast2048<1u>) and 1 (no rotation; 0-bit-diff vs the generic
// k_fitq_rotate_quant_a8). Any other rot_in (128, 256, ...) keeps the separate launch.
// Two fused kernels, both the P28 phase-1 up + mix (128 WGs x 256 threads, hidden columns 16 b + 2 w + {0, 1}, hc_up_mix_w12_batch =
// the W10 loop body verbatim => x 0-bit-diff vs rd4 / W10 / W12 / W15 / P18 / P21 / P25-CU, rows_exact) + the quantizer tail:
//   * k_hc_up_mix_router_quant_p30w2 = k_hc_up_mix_router_p28 + tail: launched from P28's fused slot when Q4HcRouterP28Tail::quant_p30w2
//     is armed and the P28 kernel itself would run (P29W3 / P29W5 / P29W6 opt-ins keep their kernel + the separate quantizer).
//   * k_hc_up_mix_quant_p30w2 (no router): launched from the same legacy SIMT up + mix slot (hc_p28_fuse_slot_ok, T = 1..16) when a
//     Q4HcQuant1P30W2Scope is armed for this x_out / T (the attention-side collapse: launch_hc_read_quant1_p30w2 or the graph Scope).
// Tail (every decision kernel-uniform, no spin, no acquire fence / buffer_inv / global_inv, LDS-only barriers):
//   block stage: after its x stores, every WG: agent RELEASE fence -> LDS barrier -> tid 0 relaxed agent fetch_add on blk[p], p = b / 16
//            (the 256-column block of its 16 columns). The 16th arriver (self-resets blk[p]) runs, for rows t = w, w + 8 (< T) on wave w,
//            k_fitq_rotate_quant_a8_fast2048<1u>'s wave-p arithmetic verbatim (sign flip, in-register 8-point, 5 shfl_xor stages) on x
//            read back with relaxed agent atomic loads (L2) and stores the 256 F32 values to wht[t][p][256] (rot_in == 1: bf16 -> f32).
//   final stage: RELEASE fence -> LDS barrier -> fetch_add on fin; the 8th block finisher (self-resets fin) reads wht with relaxed agent
//            atomic loads, thread tid owning positions sb * 256 + tid (fast2048's / the generic kernel's ownership), the final 8-point
//            butterfly * 1/sqrt(2048) (rot_in == 1: identity), lmax from 1e-8f -> wave max -> red_f[t][wave] -> 127 / amax -> rintf,
//            clamp +-127 -> a_i8, integer sum -> suma. 8 rows per batch (one LDS barrier each) + one closing barrier.
//   => a_i8 / amax / suma 0-bit-diff vs the separate quantizer on the same x (same per-element dataflow; max / integer sums exact).
// Workspace (Q4FitqRotQuantP30::ws_p30w2, PER RANK, one in-flight launch per workspace; both kernels may share it on one stream):
// [0, 32) u32 blk[8], [64, 68) u32 fin (zeroed ONCE at init, every launch / HipGraph replay leaves them 0), [256, ..) F32 wht[16][2048].
inline constexpr uint64_t kQ4HcQuantP30W2BlkOff    = 0u;
inline constexpr uint64_t kQ4HcQuantP30W2FinOff    = 64u;
inline constexpr uint64_t kQ4HcQuantP30W2ZeroBytes = 256u;
inline constexpr uint64_t kQ4HcQuantP30W2WhtOff    = 256u;
inline constexpr uint32_t kQ4HcQuantP30W2MaxTokens = 16u;
inline constexpr uint64_t kQ4HcQuantP30W2WsBytes   = kQ4HcQuantP30W2WhtOff + uint64_t(kQ4HcQuantP30W2MaxTokens) * 2048u * 4u;  // 131,328
static_assert(kQ4HcQuantP30W2WsBytes == 131328u && kQ4HcQuantP30W2WhtOff % 16u == 0u, "P30W2 quantizer workspace layout");
constexpr bool q4_hc_quant1_p30w2_rot_ok(uint32_t rot_in) noexcept { return rot_in == 1u || rot_in == 2048u; }
static_assert(q4_hc_quant1_p30w2_rot_ok(1u) && q4_hc_quant1_p30w2_rot_ok(2048u) && !q4_hc_quant1_p30w2_rot_ok(128u) &&
                  !q4_hc_quant1_p30w2_rot_ok(256u) && !q4_hc_quant1_p30w2_rot_ok(0u),
              "P30W2 fuses exactly the rot_in == 1 / 2048 quantizers");
// Default ON unless exactly "0" (unset / empty / anything else => ON).
constexpr bool qwen4_hc_quant1_fuse_p30w2_parse(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }
static_assert(qwen4_hc_quant1_fuse_p30w2_parse(nullptr) && qwen4_hc_quant1_fuse_p30w2_parse("") &&
                  qwen4_hc_quant1_fuse_p30w2_parse("1") && qwen4_hc_quant1_fuse_p30w2_parse("00") && !qwen4_hc_quant1_fuse_p30w2_parse("0"),
              "P30W2: MAGNETO_Q4_HC_QUANT1_FUSE_P30W2 is on unless exactly 0");
bool     qwen4_hc_quant1_fuse_p30w2_enabled() noexcept;                        // override / cached env (on unless exactly "0")
void     qwen4_set_hc_quant1_fuse_p30w2_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      qwen4_get_hc_quant1_fuse_p30w2_override_for_test() noexcept;
uint64_t qwen4_hc_quant1_fuse_p30w2_router_launches_for_test() noexcept;       // k_hc_up_mix_router_quant_p30w2 enqueues
uint64_t qwen4_hc_quant1_fuse_p30w2_read_launches_for_test() noexcept;         // k_hc_up_mix_quant_p30w2 enqueues
void     qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test() noexcept;
uint64_t q4_hc_quant1_p30w2_ws_bytes() noexcept;  // == kQ4HcQuantP30W2WsBytes
// Knob + operands of a fusable quantizer for x [T, 2048] BF16: rq.enabled, rot_in 1 / 2048 (2048: sign_in >= 256 B, 4 B aligned),
// 1 <= T <= 16, x 16 B aligned and >= T * 4 KiB, a_i8 >= T * 2 KiB, amax / suma >= T * 4 B (4 B aligned), ws_p30w2 >= the workspace,
// 16 B aligned. A pure host function (cached knob). The slot predicate (legacy SIMT up + mix) is checked at enqueue.
bool     q4_hc_quant1_p30w2_supported(const Q4FitqRotQuantP30& rq, const DeviceView& x, uint32_t num_tokens) noexcept;

// The attention-side fused tail of ONE collapse (no router): arm it with a Q4HcQuant1P30W2Scope around the collapse; the next
// legacy SIMT up + mix of x / num_tokens on this thread then runs k_hc_up_mix_quant_p30w2 and sets `fused`. Afterwards ALWAYS call
// launch_hc_quant1_finish_p30w2 (runs the separate quantizer when !fused; a no-op when fused or !rq.enabled).
struct Q4HcQuant1P30W2Tail {
    Q4FitqRotQuantP30 rq;              // quantizer operands (+ rq.ws_p30w2)
    DeviceView        x;               // the collapse's x_out [T, 2048] BF16
    uint32_t          num_tokens = 0;  // T
    bool              fused      = false;  // out (cleared by the Scope): a_i8 / amax / suma were written by the fused launch
};
class Q4HcQuant1P30W2Scope {
public:
    explicit Q4HcQuant1P30W2Scope(Q4HcQuant1P30W2Tail& tail) noexcept;
    ~Q4HcQuant1P30W2Scope();
    Q4HcQuant1P30W2Scope(const Q4HcQuant1P30W2Scope&)            = delete;
    Q4HcQuant1P30W2Scope& operator=(const Q4HcQuant1P30W2Scope&) = delete;

private:
    Q4HcQuant1P30W2Tail* prev_;
};
Status   launch_hc_quant1_finish_p30w2(HipStream& stream, const Q4HcQuant1P30W2Tail& tail);
// launch_hc_read (inj_out valid) / launch_hc_mixer (inj_out == nullptr) of `w` followed by the FITQ quantizer of x_out, the quantizer
// fused into the up + mix launch whenever the collapse reaches the legacy SIMT slot (else the separate quantizer follows). x_out /
// inj_out / workspace / a_i8 / amax / suma bit-identical to launch_hc_read + launch_fitq_rotate_quant_a8(x_out, .., T, 2048, rot_in).
// *out_fused (optional): the fused kernel ran.
Status   launch_hc_read_quant1_p30w2(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                     const DeviceView* inj_out, const DeviceView& workspace, uint32_t num_tokens, float eps,
                                     const Q4FitqRotQuantP30& rq, bool* out_fused = nullptr);

// =====================================================================================================================================
// [P31W1] MAGNETO_Q4_HC_QUANT_P31 -- faster twins of the two P30W2 fused kernels (k_hc_up_mix_router_quant_p30w2 /
// k_hc_up_mix_quant_p30w2), 0-bit-diff on every output.
// =====================================================================================================================================
// (default 1; exactly "0" disables = the P30W2 kernels byte for byte; env read ONCE, the test override wins: -1 = env / default,
// 0 = off, anything else = on). Rides ON TOP of MAGNETO_Q4_HC_QUANT1_FUSE_P30W2: the P31 kernels replace the P30W2 ones exactly where
// those would run (same slots: P28 fused router slot with an armed Q4HcRouterP28Tail::quant_p30w2 / the armed Q4HcQuant1P30W2Scope,
// same p30w2 operand predicate) when, in addition, the knob is on and rq.a_i8 is 8 B aligned. Same grid (128 WGs x 256 threads), same
// tickets / workspace prefix, same counters as P30W2 (the P30W2 router / read counters ALSO count P31 launches: they count "the
// quantizer ran fused"), plus the P31 counters below. Changes (all pure re-orderings of independent work or order-free reductions):
//   * final stage (both kernels, `p31_q_final`): the 8th block finisher's per-row finalize is WAVE-OWNED: wave w finalizes rows w and
//     w + 8, lane l owns columns 8 l .. 8 l + 7 of every 256-column block (64 values per row), wht read with 4 x 64-bit relaxed agent
//     atomic loads per block (32 per row instead of 64 x 32-bit per thread-row), fast2048's final 8-point butterfly per column
//     verbatim, row max from 1e-8f over the lane's values + xor-16..1 wave max, 127 / amax, rintf / clamp +-127, a_i8 stored as 8-byte
//     row segments (one 64-bit store per block instead of 8 byte stores), integer sum via the xor wave sum. NO LDS and NO barrier (the
//     P30W2 final stage: one LDS barrier per 8 rows + one closing barrier, 2 KiB LDS). fmaxf over non-NaN values and int32 sums are
//     order-independent, every element sees the same IEEE-strict expressions => a_i8 / amax / suma 0-bit-diff.
//   * router kernel (`k_hc_up_mix_router_quant_p31`): a WG that is BOTH a 256-column quantizer block finisher and a 128-column router
//     chunk finisher issues its phase-2 W_router tile loads (16 x uint4 / lane, independent of every other WG) BEFORE the quantizer
//     block stage (their latency hides behind it), and publishes its chunk partial (final router ticket) BEFORE the quantizer final
//     stage, which then runs before phase 3. The W_router loads are already 16-byte (uint4) vectors (P28); the in-register
//     WHT-256 + 5 shfl_xor stages (block stage) are already barrier-free (P30W2) and are reused verbatim.
//   * `write_y` (Q4FitqRotQuantP30::write_x_p31 == false and ws_p30w2 >= q4_hc_quant_p31_ws_bytes()): x is written to / read back
//     from the workspace slab [kQ4HcQuantP31XStageOff, + T * 4 KiB) instead of x_out (router phase 2, sg rows and the block stage read
//     the slab); the caller's x_out stays untouched. Only for callers that consume nothing but a_i8 / amax / suma (+ router outputs).
// Workspace: the P30W2 layout + an x staging slab (only needed for write_y == false).
inline constexpr uint64_t kQ4HcQuantP31XStageOff = kQ4HcQuantP30W2WsBytes;  // 131,328 (256 B aligned)
inline constexpr uint64_t kQ4HcQuantP31WsBytes   = kQ4HcQuantP31XStageOff + uint64_t(kQ4HcQuantP30W2MaxTokens) * 2048u * 2u;  // 196,864
static_assert(kQ4HcQuantP31XStageOff % 256u == 0u && kQ4HcQuantP31WsBytes == 196864u, "P31W1 quantizer workspace layout");
// Default ON unless exactly "0" (unset / empty / anything else => ON).
constexpr bool qwen4_hc_quant_p31_parse(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }
static_assert(qwen4_hc_quant_p31_parse(nullptr) && qwen4_hc_quant_p31_parse("") && qwen4_hc_quant_p31_parse("1") &&
                  qwen4_hc_quant_p31_parse("00") && !qwen4_hc_quant_p31_parse("0"),
              "P31W1: MAGNETO_Q4_HC_QUANT_P31 is on unless exactly 0");
bool     qwen4_hc_quant_p31_enabled() noexcept;                        // override / cached env (on unless exactly "0")
void     qwen4_set_hc_quant_p31_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      qwen4_get_hc_quant_p31_override_for_test() noexcept;          // -1 / 0 / 1
uint64_t qwen4_hc_quant_p31_router_launches_for_test() noexcept;       // k_hc_up_mix_router_quant_p31 enqueues
uint64_t qwen4_hc_quant_p31_read_launches_for_test() noexcept;         // k_hc_up_mix_quant_p31 enqueues
uint64_t qwen4_hc_quant_p31_noy_launches_for_test() noexcept;          // ... of those (both kernels) with write_y == false (x staged)
void     qwen4_reset_hc_quant_p31_launches_for_test() noexcept;
uint64_t q4_hc_quant_p31_ws_bytes() noexcept;                          // == kQ4HcQuantP31WsBytes
// q4_hc_quant1_p30w2_supported(rq, x, T) && knob && rq.a_i8 8 B aligned (the slot predicate is checked at enqueue).
bool     q4_hc_quant_p31_supported(const Q4FitqRotQuantP30& rq, const DeviceView& x, uint32_t num_tokens) noexcept;
// ... and the launch would stage x in the workspace (rq.write_x_p31 == false, ws_p30w2 >= q4_hc_quant_p31_ws_bytes()).
bool     q4_hc_quant_p31_skips_y(const Q4FitqRotQuantP30& rq, const DeviceView& x, uint32_t num_tokens) noexcept;

// =====================================================================================================================================
// [P31W2] Two more mHC knobs (both default 1; exactly "0" disables = the previous kernels byte for byte; env read ONCE per process =>
// HipGraph-invariant; the test override wins: -1 = env / default, 0 = off, anything else = on; the getter reports -1 / 0 / 1;
// launch counters = host enqueues, a captured graph counts once, replays never). Both are 0-bit-diff on every output.
// (a) MAGNETO_Q4_HC_DOWN_DEC_P31W2 -- Class X decode / verify down (+ W_inj), the two measured slots of launch_down_x_i8:
//       T = 5..8  : the k_hc_down_x_i8_wide_p18 slot (grid lowrank / 4 + hc) -> k_hc_down_x_i8_p31w2<8>  (256 threads)
//       T = 9..16 : the k_hc_down_x_i8_wide_vec16<4u> grid (65, 2) slot        -> k_hc_down_x_i8_p31w2<16> (512 threads, grid
//                   lowrank / 4 + hc: W_down read once, one residency wave)
//     Explicitly opted-in older twins of those slots (P21 / P29-W2 / P29-W3 / P29-W5 / P22) keep precedence. Token-per-wave: wave t
//     replays the 8 waves of the 256-thread reference workgroup in order (lane l = reference thread 32 vw + l: same loads, same
//     dot16_i8 / dot8 chains, same wave32_sum lane tree, tot = s[0], tot += s[1..7]), so no LDS, no barrier and no atomics at all; the
//     next virtual wave's W (uint4) + hn (float4) fragment is double-buffered under the current dots. dws / inj 0-bit-diff.
// (b) MAGNETO_Q4_HC_NORM_DOWN_PF_P31W2 -- Class F prefill, the fused-hc_write instantiations of the P21 slot
//     (k_hc_norm_down_wmma_i8_p21<true, 1u / 2u, kWPf>) -> the same kernel with kP31W2 = true: pass 1 (h += inj * y, the per-stream
//     sum of squares, r_inv) runs as one software pipeline over the wave's (token, column block) steps (next step's h / y / inj loads
//     issued before the current step's hc_write8 / store), instead of a dependent load -> store round trip per step. Pass 2 (the
//     double-buffered LDS INT8 staging + iu8 WMMA chunk loop) is unchanged. h / r_inv / d / inj / x 0-bit-diff.
// Neither knob adds a device-scope counter, atomic or global fence (no global_inv surface).
// [P31W2 pruned] MAGNETO_Q4_HC_DOWN_DEC_P31W2 is opt-in (default 0; "1" enables): slower on T=9..16 (15.3 vs 14.6 us) and regressed b4/b16.
constexpr bool qwen4_hc_down_dec_p31w2_parse(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
constexpr bool qwen4_hc_norm_down_pf_p31w2_parse(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }
static_assert(!qwen4_hc_down_dec_p31w2_parse(nullptr) && !qwen4_hc_down_dec_p31w2_parse("") && qwen4_hc_down_dec_p31w2_parse("1") &&
                  !qwen4_hc_down_dec_p31w2_parse("0") && qwen4_hc_norm_down_pf_p31w2_parse(nullptr) &&
                  !qwen4_hc_norm_down_pf_p31w2_parse("0") && qwen4_hc_norm_down_pf_p31w2_parse("00"),
              "P31W2: down_dec is opt-in (only 1 enables); norm_down_pf is on unless exactly 0");
bool     qwen4_hc_down_dec_p31w2_enabled() noexcept;
void     qwen4_set_hc_down_dec_p31w2_override_for_test(int mode) noexcept;
int      qwen4_get_hc_down_dec_p31w2_override_for_test() noexcept;
uint64_t qwen4_hc_down_dec_p31w2_launches_for_test() noexcept;
void     qwen4_reset_hc_down_dec_p31w2_launches_for_test() noexcept;
bool     qwen4_hc_norm_down_pf_p31w2_enabled() noexcept;
void     qwen4_set_hc_norm_down_pf_p31w2_override_for_test(int mode) noexcept;
int      qwen4_get_hc_norm_down_pf_p31w2_override_for_test() noexcept;
uint64_t qwen4_hc_norm_down_pf_p31w2_launches_for_test() noexcept;
void     qwen4_reset_hc_norm_down_pf_p31w2_launches_for_test() noexcept;

// =====================================================================================================================================
// [P32] MAGNETO_Q4_MHC_DEC_OPT_P32 (opt-in default 0 after P32 Slot 1 pruning; only exact "1" enables; env read ONCE per process =>
// HipGraph-invariant; the test override wins: -1 = env / default, 0 = off, anything else = on; the getter reports -1 / 0 / 1; the launch
// counter = host enqueues, a captured graph counts once, replays never). Decode / verify Class X down (+ W_inj), the two slots of
// launch_down_x_i8 that remain on legacy kernels: T = 5..8 (k_hc_down_x_i8_wide_p18) and T = 9..16 (k_hc_down_x_i8_wide_vec16<4u>,
// grid (65, 2)) run k_hc_down_x_i8_wide_p32<8 / 16>: the P18 body (256 threads, 4 W_down rows or ONE W_inj row per WG, grid lowrank / 4
// [+ hc], __launch_bounds__(256, 2)) with the next token's hn tile double-buffered in registers under the current dots; T = 9..16 reads
// W_down once in one residency wave. dws / inj 0-bit-diff, rows_exact; no atomics / fences / global_inv. Explicitly opted-in older twins
// (P21 / P29-W2 / P29-W3 / P29-W5 / P22 / P31W2) keep precedence. MAGNETO_Q4_HC_DOWN_DEC_P31W2 stays opt-in (default 0).
constexpr bool qwen4_mhc_dec_opt_p32_parse(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
static_assert(!qwen4_mhc_dec_opt_p32_parse(nullptr) && !qwen4_mhc_dec_opt_p32_parse("") && qwen4_mhc_dec_opt_p32_parse("1") &&
                  !qwen4_mhc_dec_opt_p32_parse("0") && !qwen4_mhc_dec_opt_p32_parse("00") && !qwen4_mhc_dec_opt_p32_parse("11"),
              "MAGNETO_Q4_MHC_DEC_OPT_P32 is opt-in default OFF (only exact \"1\" enables)");
bool     qwen4_mhc_dec_opt_p32_enabled() noexcept;
void     qwen4_set_mhc_dec_opt_p32_override_for_test(int mode) noexcept;
int      qwen4_get_mhc_dec_opt_p32_override_for_test() noexcept;
uint64_t qwen4_mhc_dec_opt_p32_launches_for_test() noexcept;
void     qwen4_reset_mhc_dec_opt_p32_launches_for_test() noexcept;

// =====================================================================================================================================
// [P33] Two mHC decode / verify knobs (both opt-in default 0 after Slot 1 pruning; ONLY the exact string "1" enables; env read ONCE per process => HipGraph-
// invariant; the test override wins: -1 = env / default, 0 = off, anything else = on; the getter reports -1 / 0 / 1; launch counters =
// host enqueues, a captured graph counts once, replays never).
// (a) MAGNETO_Q4_MHC_DOWN_WMMA_P33 -- Class X decode / verify down (+ W_inj), T = 1..16, hc == 4 / H == 2048 / lowrank == 256:
//       k_hc_down_x_i8_wmma_p33<kWithInj>, grid (lowrank / 16 + kWithInj, 4 K-splits of 2048), ONE launch (partials + the 4-block
//       K-ticket election + ascending-split sum + scale + silu / 2 * sigmoid epilogue). BF16 hi / lo WMMA over the INT8 shadows:
//       `rows_exact` (per (row, token) the WMMA instruction order, the wave merge (LDS) and the split order 0..3 never depend on T:
//       token columns are zero-padded to 16 at every T, so row i of a T = 8 launch == the T = 1 launch of that row). NOT bit-identical
//       to the SIMT / P24 kernels (BF16 hi + lo split of hn, rel_l2 ~1e-6 vs FP32). W_inj keeps the exact SIMT dot8 order.
//     Ticket: done[b_tile] (b_tile = 0..16) of the mHC workspace's kQ4HcDoneBytes slice (xw_layout_x().done); it is zeroed by the
//     preceding standalone norm launch (the P14-W2 hc_zero_done pattern, hc_collapse + hc_write_collapse only) and self-reset to 0 by
//     the last block of every launch (HipGraph-invariant). The last 8 B of the slice (the P17 DU64 barrier word) are never touched.
//     NOT used by hc_read_from_hn (TP = 2: the P2P write + norm does not run the zeroing norm).
//     Older explicitly opted-in / pinned decode knobs keep precedence (P20 / P24 / P25 / P22 / P23 / P21 / P29 / P31W2 / P32 / W10 / W12 /
//     W15 / DOWN_P18 / UP_P18 / MT_WMMA / DEC_WMMA_P17 / DU_64WG_P17 / WMMA_EXACT); override > 0 forces P33 over the legacy pins.
// (b) MAGNETO_Q4_MHC_UP_OPT_P33 -- the fused up + mix + (router +) FITQ A8 quantizer kernels of P31 (k_hc_up_mix_router_quant_p31 /
//       k_hc_up_mix_quant_p31) -> k_hc_up_mix_router_quant_p33 / k_hc_up_mix_quant_p33: vectorized phase 1 (hn loads of every token batch
//       hoisted, one 32-bit x store of the column pair) and the router phase 2 / sg read x_dst through ONE agent acquire fence + plain
//       coalesced uint4 loads (the P31 per-64-bit relaxed agent atomic loads removed). 0-bit-diff vs P31 on every output; the P30W2 /
//       P31 counters still count the launch.
constexpr bool qwen4_mhc_down_wmma_p33_parse(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
constexpr bool qwen4_mhc_up_opt_p33_parse(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
static_assert(!qwen4_mhc_down_wmma_p33_parse(nullptr) && !qwen4_mhc_down_wmma_p33_parse("") && !qwen4_mhc_down_wmma_p33_parse("0") &&
                  !qwen4_mhc_down_wmma_p33_parse("00") && qwen4_mhc_down_wmma_p33_parse("1") && !qwen4_mhc_down_wmma_p33_parse("11") &&
                  !qwen4_mhc_up_opt_p33_parse(nullptr) && !qwen4_mhc_up_opt_p33_parse("") && !qwen4_mhc_up_opt_p33_parse("0") &&
                  !qwen4_mhc_up_opt_p33_parse("00") && qwen4_mhc_up_opt_p33_parse("1") && !qwen4_mhc_up_opt_p33_parse("11"),
              "P33: MAGNETO_Q4_MHC_DOWN_WMMA_P33 / MAGNETO_Q4_MHC_UP_OPT_P33 are opt-in default OFF (only exact 1 enables)");
bool     qwen4_mhc_down_wmma_p33_enabled() noexcept;
void     qwen4_set_mhc_down_wmma_p33_override_for_test(int mode) noexcept;
int      qwen4_get_mhc_down_wmma_p33_override_for_test() noexcept;
uint64_t qwen4_mhc_down_wmma_p33_launches_for_test() noexcept;
void     qwen4_reset_mhc_down_wmma_p33_launches_for_test() noexcept;
bool     qwen4_mhc_up_opt_p33_enabled() noexcept;
void     qwen4_set_mhc_up_opt_p33_override_for_test(int mode) noexcept;
int      qwen4_get_mhc_up_opt_p33_override_for_test() noexcept;
uint64_t qwen4_mhc_up_opt_p33_launches_for_test() noexcept;
void     qwen4_reset_mhc_up_opt_p33_launches_for_test() noexcept;

// ---- [Q4-W10] token-sliced prefill Class F mHC ------------------------------------------------------------------------------------
// MAGNETO_NO_Q4_W10_MHC_SLICE=1 disables (env read once). A Class F collapse of T > slice tokens on the W16 INT8 pair is enqueued
// as down -> up per token slice, so the up pass re-reads only one slice of `h` (16 KiB / token) right behind the down pass.
//   MAGNETO_Q4_W10_MHC_SLICE_T   slice tokens (default 2048; rounded down to a multiple of 64, clamped to [512, 65536])
//   MAGNETO_Q4_W10_MHC_SLICE_BM  down tile of a slice: 32 (default; 64 WGs for a 2048 slice) or 64 (the unsliced call's variant)
// Every slice runs the P21 token-sliced worker on the FULL-T views / workspace => h, inj, x_out, r_inv, d are 0-bit-diff vs the
// unsliced call. Used by the graph only; launch_hc_{read,write_read,mixer}_f themselves are unchanged.
inline constexpr uint32_t kQ4W10MhcSliceDefault = 2048u;
inline constexpr uint32_t kQ4W10MhcSliceMin     = 512u;
inline constexpr uint32_t kQ4W10MhcSliceMax     = 65536u;
inline constexpr uint32_t kQ4W10MhcMinTail      = 64u;  // the W16 pair needs >= 64 tokens

constexpr uint32_t q4_w10_mhc_norm_slice(long long v) noexcept {
    if (v < static_cast<long long>(kQ4W10MhcSliceMin)) return kQ4W10MhcSliceMin;
    if (v > static_cast<long long>(kQ4W10MhcSliceMax)) return kQ4W10MhcSliceMax;
    return static_cast<uint32_t>(v) & ~63u;
}
// Slices of T tokens at (normalized) slice size `slice`; a tail below kQ4W10MhcMinTail is merged into the previous slice.
constexpr uint32_t q4_w10_mhc_num_slices(uint32_t T, uint32_t slice) noexcept {
    if (T == 0u) return 0u;
    if (slice == 0u || T <= slice) return 1u;
    const uint32_t n    = T / slice;
    const uint32_t tail = T - n * slice;
    return n + (tail >= kQ4W10MhcMinTail ? 1u : 0u);
}
constexpr void q4_w10_mhc_slice_range(uint32_t T, uint32_t slice, uint32_t i, uint32_t* off, uint32_t* cnt) noexcept {
    const uint32_t n = q4_w10_mhc_num_slices(T, slice);
    *off             = i < n ? i * slice : 0u;
    *cnt             = i >= n ? 0u : (i + 1u == n ? T - i * slice : slice);
}
static_assert(q4_w10_mhc_num_slices(4096u, 2048u) == 2u && q4_w10_mhc_num_slices(2048u, 2048u) == 1u &&
                  q4_w10_mhc_num_slices(4159u, 2048u) == 2u && q4_w10_mhc_num_slices(4160u, 2048u) == 3u,
              "W10 mHC slice plan");

uint32_t q4_w10_mhc_slice_tokens() noexcept;  // 0 = disabled; override / cached env
// Test override: -1 = env / default, 0 = off, else the slice size (normalized). bm: -1 = env / default, 32 or 64.
void     qwen4_set_w10_mhc_slice_override_for_test(int slice, int bm) noexcept;
uint64_t qwen4_w10_mhc_slice_launches_for_test() noexcept;  // successful per-slice enqueues
void     qwen4_reset_w10_mhc_slice_launches_for_test() noexcept;
// Same arguments / results as launch_hc_write_read_f / launch_hc_read_f (inj_out != nullptr) / launch_hc_mixer_f (inj_out ==
// nullptr); falls back to exactly that call when the knob is off, T <= slice, or the call is not the sliceable W16 pair.
Status   launch_hc_write_read_f_w10(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                    const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                    const DeviceView& workspace, uint32_t num_tokens, float eps = kQ4RmsEps);
Status   launch_hc_collapse_f_w10(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                  const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                                  uint32_t num_tokens, float eps = kQ4RmsEps);
// launch_hc_write_read_f_tokens_p21 with the W10 down variant (BM = 32 unless MAGNETO_Q4_W10_MHC_SLICE_BM=64): the consumer of one
// chunk of the 4K P2P pipe, where the full-T BM = 64 variant would put only 16 WGs on 64 CUs.
Status   launch_hc_write_read_f_tokens_w10(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                           Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                           const DeviceView& workspace, uint32_t full_tokens, uint32_t tok_offset,
                                           uint32_t tok_count, float eps = kQ4RmsEps);

// =====================================================================================================================================
// [SubFrame] Persistent Planar Sequence-Parallel (SP2) Prefill HC (MAGNETO_Q4_PF_SP2=1, opt-in default OFF)
// =====================================================================================================================================
// Separate from legacy PF_HC_SP_P17 / PF_HC_SP_P30 (both remain 100% untouched).
// Each rank owns ONLY its local half of planar h_planar[4, half_cap, 2176] BF16 (plane stride = half_cap * 2176 + 256) and
// local inj[local_rows, 4] F32 across the entire chunk, runs Reduce-Scatter before HC, runs zero-spill planar HC on half the
// rows (2x less HC compute & memory traffic — benefits BOTH FITQ2 and EXL3!), and AllGathers ONLY mixed[M, 2048].
bool     q4_pf_sp2_enabled() noexcept;                         // override / cached env (default ON; MAGNETO_NO_Q4_PF_SP2=1 or MAGNETO_Q4_PF_SP2=0 disables)
void     qwen4_set_pf_sp2_override_for_test(int mode) noexcept;  // -1 = env / default, 0 = off, >0 = on
int      qwen4_get_pf_sp2_override_for_test() noexcept;
uint64_t qwen4_pf_sp2_launches_for_test() noexcept;
void     qwen4_reset_pf_sp2_launches_for_test() noexcept;

bool     hc_planar_sp2_supported(const HcWeights& w, uint32_t local_rows) noexcept;

// Interleaved h[0..local_rows, 4, 2048] BF16 -> planar h_planar[4, half_cap, 2176] BF16 + r_inv[local_rows, 4] F32.
Status   launch_hc_interleaved_to_planar_sp2(HipStream& stream, const DeviceView& h_interleaved,
                                             const DeviceView& h_planar, const DeviceView& r_inv, uint32_t local_rows,
                                             uint32_t half_cap, float eps = kQ4RmsEps);

// Planar h_planar[4, half_cap, 2176] BF16 -> interleaved h[0..local_rows, 4, 2048] BF16.
Status   launch_hc_planar_to_interleaved_sp2(HipStream& stream, const DeviceView& h_planar,
                                             const DeviceView& h_interleaved, uint32_t local_rows, uint32_t half_cap);

// In-place planar residual inject (h_planar += inj * y) + recompute r_inv for local rows [row_off, row_off + row_cnt).
Status   launch_hc_planar_inject_rinv_sp2(HipStream& stream, const DeviceView& h_planar, const DeviceView& y_local,
                                          Q4DType y_dtype, const DeviceView& inj_local, const DeviceView& r_inv,
                                          uint32_t row_off, uint32_t row_cnt, uint32_t half_cap,
                                          float eps = kQ4RmsEps);

// Planar SP2 HC collapse on local rows [row_off, row_off + row_cnt): optional inject+rinv (when y_local != nullptr &&
// inj_in != nullptr) -> INT8 WMMA planar down (+ exact F32 inj_out if non-null) -> INT8 WMMA planar up+mix -> x_local_out.
// Works for BOTH FITQ2 and EXL3 (reads HcWeights::{norm_w, w_down_i8, w_down_s, w_up_i8, w_up_s, w_inj}).
Status   launch_hc_planar_collapse_sp2(HipStream& stream, const HcWeights& w, const DeviceView& h_planar,
                                       const DeviceView& r_inv, const DeviceView* y_local, Q4DType y_dtype,
                                       const DeviceView* inj_in, const DeviceView* inj_out,
                                       const DeviceView& x_local_out, const DeviceView& workspace, uint32_t row_off,
                                       uint32_t row_cnt, uint32_t half_cap, float eps = kQ4RmsEps);

// Final-layer 1-row logits handoff on last_row_owner (rank 1): extracts local_row from h_planar, optionally injects
// y_last[1, 2048] * inj_last[1, 4], and writes interleaved h_row_out[1, 4, 2048] BF16 for exact 1-row final_hc mixer.
Status   launch_hc_planar_1row_final_sp2(HipStream& stream, const DeviceView& h_planar, const DeviceView* y_last,
                                         Q4DType y_dtype, const DeviceView* inj_last, const DeviceView& h_row_out,
                                         uint32_t local_row, uint32_t half_cap);

} // namespace magneto::qwen4
