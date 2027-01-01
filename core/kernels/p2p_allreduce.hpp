#pragma once

// core/kernels/p2p_allreduce.hpp — Graph-safe 2-rank one-shot PCIe P2P-BAR AllReduce (TP=2 / EP=2).
//
// Pure C++20 contract (ZERO HIP runtime headers): kernels + host helpers live in `p2p_allreduce.hip`
// (compiled into `magneto_kernels_common_device`), so GCC `.cpp` callers / tests include only this file.
//
// ---------------------------------------------------------------------------------------------------
// Topology & memory (single process, both GPUs, see `HipDevice` in include/magneto/hip_ctx.hpp):
//   rank r owns, on its OWN GPU:
//     recv  : fine-grained VRAM [2 parity][slot_bytes]           <- written ONLY by the peer (P2P push)
//     flags : fine-grained VRAM [2 parity][kP2PMaxBlocks] u64    <- written ONLY by the peer (posted write)
//     ctrl  : plain VRAM  seq[kP2PMaxBlocks] u64 + error word     <- local only
//   and holds DeviceViews of the PEER's `recv` / `flags` (direct P2P pointers after
//   `enable_peer_access` in both directions; same-process UVA, no IPC handles).
//
// One-shot protocol (per call, per block b, epoch e = ++seq[b], parity p = e & 1):
//   1. push   : 16 B (`uint4`) coalesced stores of the local partial into peer.recv[p] (grid-stride);
//   2. release: every wave issues a SYSTEM-scope release fence (its PCIe posted writes are complete),
//               then an LDS-only workgroup barrier (`s_barrier`, no global_inv);
//   3. signal : thread 0 `__hip_atomic_store(peer.flags[p][b], e, RELEASE, SYSTEM)` and stores seq[b]=e;
//   4. wait   : every wave spins on its LOCAL flags[p][b] with a RELAXED SYSTEM-scope load (no cache invalidate
//               per poll; back-to-back polls by default, `s_sleep(1)` per failed poll on gfx1200/gfx1201 when
//               MAGNETO_Q4_P2P_SPIN_SLEEP=1), and issues ONE SYSTEM acquire fence once flag >= epoch (each wave
//               acquires for itself, so no second barrier is needed);
//   5. reduce : out = f32(x_rank0) + f32(x_rank1) [+ residual], in FP32, FIXED rank order, then one
//               RNE cast -> rank 0 and rank 1 produce BIT-IDENTICAL BF16/FP32 outputs (required: the
//               replicated qwen4 router top-8 must agree on both ranks).
//
// Why it is HipGraph-safe with ZERO cross-device `hipEvent` nodes: every dynamic value (epoch, parity)
// lives in device memory (`seq`), so a captured single-device graph (g0 on GPU 0, g1 on GPU 1) replays
// forever with fixed kernel arguments. Parity double-buffering is race-free because the peer can be at
// most ONE call ahead (it cannot pass call e+1 without our e+1 flag, which we only post after finishing
// call e), and call e+1 writes the other parity slot.
//
// HARD RULES:
//   - Main channel: block size is a function of the STATE only: `num_blocks == 1` launches ONE 512-thread block (16
//     waves; the single-block path for payloads <= kP2PSingleBlockMaxElems, larger payloads still work on that one
//     block), `num_blocks > 1` launches 256-thread blocks. Never vary the grid / slice mapping per call on one state's
//     main channel (it would break the per-block parity double buffering). The 1wg channel (below) always launches
//     (T * wg_per_tok) x kP2P1wgThreads (256) on any state (wg_per_tok = 1 | 2 | 4, see MAGNETO_Q4_P2P_1WG); [P20-W4] under
//     MAGNETO_Q4_P2P_1WG_WIDE_P20 the non-shard G = 1 / 2 dispatches launch T x kP2P1wgWideThreads (512) instead, one block owning the
//     same G channel indices per token (see `p2p_1wg_wide_p20`).
//   - Fixed grid per CHANNEL: every launch on the main channel (recv[0, 2 * slot_bytes), flags bank 0, seq[0..64))
//     uses exactly `state.num_blocks` blocks (blocks with no work still handshake), so every seq[b] advances in
//     lockstep and the data parity alternates globally per call. A varying grid would let a block of call e+1 land
//     on unread chunks of call e.
//   - The 1wg fused hc_write + RMSNorm (`k_p2p_allreduce_hc_write_norm_1wg`, grid = T * wg_per_tok) NEVER touches the
//     main channel: it owns a disjoint per-state 1wg channel (recv bytes [2 * slot_bytes, + kP2P1wgRecvBytes),
//     flags bank 1 [2][kP2P1wgMaxIndices], seq1wg[kP2P1wgMaxIndices]) in which INDEX i <-> data region i <-> flag i <->
//     seq1wg[i] <-> block i is a FIXED map. Which token / streams index i carries is decided per call by the 1wg mode
//     and T (mode 1: token i, all 4 streams; mode 2 with T <= kP2P1wg2MaxTokens: token i / 2, streams 2 (i % 2) + {0, 1};
//     [P16-W7] mode 4 with T <= kP2P1wg4MaxTokens: token i / 4, stream i % 4). Every index is its own one-block parity
//     protocol, so T and the mode may vary per call (graphs captured at different T / mode) and 1wg / main-channel calls
//     may interleave freely on one state. BOTH ranks must take the same 1wg decision (mode + T) for every call: e.g. a
//     rank-0 graph captured under mode 2 paired with a rank-1 graph captured under mode 1 is a protocol mismatch
//     (deadlock with spin_limit = 0). The channel CAPACITY is kP2P1wgMaxIndices (32 = 4 * kP2P1wg4MaxTokens) indices; the
//     dispatch T limit stays kP2P1wgMaxTokens (16); mode 2 falls back to 1 WG / token above T = 4.
//     [P18-W4] Under MAGNETO_Q4_P2P_1WG_SHARD_P18 (default on, 1wg mode 2, every T = 1..16) the 1wg dispatch instead runs the SHARD kernel
//     on a DISJOINT sub-channel (recv shard slots [2 * slot_bytes + kP2P1wgShardRecvOffset, + 2 * kP2P1wgShardSlotBytes), flags bank 5,
//     seq line kP2PCtrlSeq1wgShardOffset): the two indices {2 t, 2 t + 1} of token t share data region t (each pushes a HALF) and BOTH wait
//     on both flags. Only shard calls (always 2 WGs / token) advance that seq line, so seq_shard[2 t] == seq_shard[2 t + 1] holds
//     unconditionally and shard / legacy 1wg (modes 1 / 2 / 4) / main-channel calls interleave freely, no reset needed.
//     [P29] MAGNETO_Q4_P2P_1WG_OPT_P29 (default on) swaps the shard KERNEL for a barrier-lean twin with the identical wire protocol
//     (see `p2p_1wg_opt_p29_enabled`): same sub-channel, same flags / epochs / seq words, so P29 and legacy shard calls interleave.
//   - [P16-W4] Prefill hc_write modes (MAGNETO_Q4_P2P_PREFILL_MODE, `launch_p2p_allreduce_hc_write`, wire_bf16, T >= 256):
//       0 = legacy single-slice wbf16 kernel (main channel);
//       1 = chunked wbf16 kernel: the same main-channel data slots / seq / parity (ONE epoch per call, so it interleaves
//           freely with every other main-channel call), plus kP2PChunks flag words per block (flags bank 2, monotone epoch
//           values, no parity) so the PCIe push of chunk c + 1 overlaps the reduce + hc_write of chunk c;
//       5 = [P16-W9] (opt-in; the default stays mode 3) direct BAR1 INT8 posted-write FUSED single-kernel AllReduce on the MAIN
//           channel (`k_p2p_allreduce_hc_write_wi8`): mode 3's INT8 wire (same blob [ne int8][ne / 64 fp16 scale] = 2112 B / token at
//           H = 2048, same quantization groups and quantizer code, same reduce expressions -> h is 0-bit-diff vs mode 3 under either
//           BULK_OPT setting, rank0 == rank1 BIT-EXACT, lossy vs F32 exactly like mode 3), but NO copy engine and NO extra launches:
//           the kernel quantizes, posts the blob with plain 8 B / 2 B stores into the PEER's main-channel slot peer.recv[parity]
//           (and into its own `local_send`), runs the legacy per-block flag handshake (flags bank 0, seq[b]) and reduces + hc_writes
//           in the same launch. Block b owns the contiguous 64-element groups [G b / nb, G (b + 1) / nb) (G = ne / 64, identical on
//           both ranks, so flag[b] covers exactly the groups the peer's block b reads; contiguous groups = write-combining bursts).
//           ONE epoch per call and grid = num_blocks (every block handshakes, even one without groups), so seq[b] / the data
//           parity advance in lockstep with every other main-channel kernel (mode 0 / 1, small calls, F32 calls): mode 5 interleaves
//           freely with every mode (it never touches the bulk flags / bulk counter / pipe words, and `local_send` is only used by
//           kernels / copies of the launch stream, ordered by the stream) and mode 5 <-> 3 <-> 0 switching never desynchronizes either
//           channel. Eager only (mode 0 under capture). Needs the symmetric bulk buffers (`has_bulk_channel`: `local_send` is the
//           own-blob store; states created while mode >= 2 is requested carry them, else mode 5 resolves to mode 1 like modes 2 / 3 /
//           4), hidden % 64 == 0 and ne + ne / 32 <= slot_bytes (else it demotes at launch to mode 2, like modes 3 / 4).
//       4 = [P16-W6 / P16-W7] (opt-in; the default is mode 3 since [P16-W8]) mode 3 (same INT8 wire, same bulk channel buffers, same quantization groups, same
//           reduce expressions -> h is 0-bit-diff vs mode 3) with the T tokens split into C contiguous token chunks that are
//           PIPELINED across two streams of the state's device. C = p2p_pipe_chunks() (MAGNETO_Q4_P2P_PIPE_CHUNKS: "4" -> 4,
//           else 2; read on the host once per call, BOTH ranks must use the same C for a given call; kP2PChunks = 4 is the MAX
//           and sizes the flag banks). Tokens: nt[c] = T / C (+1 for the first T % C chunks), chunk 0 largest.
//           Regions: the bulk region / `local_send` are split into 4 fixed QUARTERS of qstride = (slot_bytes / 4) & ~255 B.
//           A C-chunk call (QPC = 4 / C quarters per chunk) puts chunk c at byte c * QPC * qstride, capacity QPC * qstride.
//           Sync (flags bank 4, 64 B per word, all written only by the peer, monotone call numbers n, waits are >= n):
//             DATA words [0, kP2PChunks): per chunk INDEX c (only c < C used by a C-chunk call);
//             ACK  words [kP2PChunks, 2 * kP2PChunks): per QUARTER q. After a rank finished reading chunk c of call n it posts
//                  ack[q] = n for EVERY quarter of chunk c, so every call acks all 4 quarters whatever C is.
//           The writer-side gate of chunk c of call n waits for the peer's ack[q] >= n - 1 for every quarter q of the chunk
//           (+ the cross-mode guard: peer's mode-2/3 ack >= our mode-2/3 call counter): a region is overwritten only after the
//           peer acked every quarter it overlaps, so C = 2 <-> C = 4 switching and growing T are race-free on one state. DATA
//           words stay per chunk index because the peer's copy stream is ONE FIFO: a data[c] >= n it posts implies that every
//           earlier copy of the call (all landed before the post kernel ran) is in our region -- never split the copies of a
//           call across several streams. Per-quarter ACKs cover the overwrite direction.
//           Streams / launches per call (C = 2: 7 kernels instead of 24 before): `hs` (the caller's stream): C packs (the
//           pack of chunk c also hosts the GATE: block 0 thread 0 spins, after its own packing, on the peer's quarter acks;
//           the copy is ordered after the pack kernel's completion through pack_ev[c]), ONE 1-wave wait kernel (data[0]) and
//           C FUSED wait + reduce + ack kernels `k_p2p_bulk_pipe_i8_hc_write` (relay: only the LAST block to arrive posts the
//           acks, advances the call counter on the last chunk, and spins on data[c + 1], so at most one block of the GPU waits
//           for a chunk and the next kernel starts exactly when that chunk landed); `copy_stream` (the state's PRIVATE
//           non-blocking stream `own_copy_stream`, no longer the shared `transfer_stream()`): per chunk
//           wait pack_ev[c] -> SDMA copy -> 1-thread post kernel, then copy_done_ev. The copy stream never spins on the peer.
//           Only SAME-DEVICE events are used (pack_ev[c]: hs -> copy_stream, copy_done_ev: copy_stream -> hs); never a
//           cross-device event. Its own ctrl line (kP2PCtrlBulkPipeOffset: word 0 = pipe call counter, + kP2PPipeArriveOffset
//           per-chunk block-arrival counters, all zero between kernels).
//           The mode-2/3 gate additionally waits for the peer's pipe acks and the pipe gate for the peer's mode-2/3 ack, so
//           mode 4 interleaves freely with modes 2 / 3 on one state.
//           Demotions (all pure functions of (state, T, hidden, C), identical on both ranks): no pipe on either rank
//           (`pipe_connected` false: events, stream or bulk buffers missing) -> mode 3; T < C, qstride == 0, or the chunk-0
//           wire blob > QPC * qstride -> mode 3 at launch; hidden % 64 != 0 -> mode 2 at launch (like mode 3). Passing the
//           state's own copy stream as the launch stream is an error (never a silent, rank-asymmetric demotion).
//       3 = [P16-W5] (DEFAULT since [P16-W8]) the mode-2 copy-engine channel with an INT8 wire: per 64-element group a symmetric fp16
//           scale (sc = fp16(amax / 127) rounded up, q = rint(x / sc) in [-127, 127]; amax == 0 -> sc = 0, q = 0; a group
//           with any non-finite element gets scale NaN so the whole group dequantizes to NaN). Wire blob = ne int8 + ne / 64
//           fp16 = 2112 B / token at H = 2048 (vs 4096 B BF16). LOSSY (~0.4 % rms vs F32 per partial) but BOTH ranks reduce
//           the dequantized INT8 payloads (their own included) in the fixed rank order -> rank0 == rank1 BIT-EXACT h.
//           Eager only (mode 0 under capture, so decode / HipGraph replays stay BF16 bit-exact); needs hidden % 64 == 0
//           (else this call runs mode 2) and the same bulk buffers as mode 2 (else mode 1).
//           [P16-W8] MAGNETO_Q4_P2P_BULK_OPT (opt-in since [P16-W9]: default 0 = the exact legacy launch sequence, "1" = turbo)
//           turbo-charges mode 3 (and the
//           launch-time demotion of mode 4 to mode 3, which goes through the same path) with ZERO protocol change (same flag
//           words, same counters, so a rank with BULK_OPT = 1 interoperates with a peer on BULK_OPT = 0, per call):
//             - the gate `k_p2p_bulk_ctl<0>` is fused into the INT8 pack kernel (the mode-4 gate with q0 = 0, nq = kP2PChunks:
//               block 0 thread 0 spins, after its block packed, on the peer's mode-2 / 3 ack and on all four pipe acks);
//             - the ack `k_p2p_bulk_ctl<2>` is fused into the reduce kernel (a u32 block-arrival counter at byte
//               kP2PBulkArriveOffset of the bulk ctrl line, zero between kernels; the LAST block posts ack = n and advances
//               the bulk call counter, exactly like the mode-4 fused kernel);
//             - the reduce kernel runs two vectors per thread (loads of both in flight) and loads each 64-element fp16 scale
//               once per 8-lane group (shuffle).
//             h is 0-bit-diff vs BULK_OPT = 0. Launches per call: pack, copy, rdy, reduce (was pack, gate, copy, rdy, reduce, ack).
//       2 = copy-engine: pack F32 -> BF16 into `local_send`, `copy_peer_async` into the peer's BULK recv region,
//           1-block flag kernels, local reduce + hc_write. It is a DISJOINT channel (recv bulk region, flags bank 3 =
//           [data, ack], ctrl bulk counter), NOT peer_recv[parity]: the host cannot know the device-resident epoch parity at
//           enqueue time once any graph replays on the state, so a parity-addressed copy could race the peer's reads. The
//           single bulk buffer is protected by an ack handshake instead (the sender's gate kernel waits for the peer's ack of
//           the previous call before the copy; the peer posts it after its reduce kernel). Mode 2 never touches seq[].
//     The mode decision (`p2p_hc_write_prefill_mode`) MUST be identical on both ranks for every call: it depends only on
//     the knob, T, wire_bf16, the capture status of the stream and the (symmetric) state, so both ranks must be eager (or
//     both captured) for the same call. Under HipGraph capture the legacy mode 0 is ALWAYS used (a failing
//     hipStreamIsCapturing query is treated as "capturing"): a graph captured at T >= 256 replays mode 0 on the main
//     channel, which interleaves safely with eager mode-1 / mode-2 calls on the same state (disjoint / lockstep channels).
//     Modes 2, 3, 4 and 5 fall back to mode 1 (symmetrically) when either rank could not allocate the bulk buffers (or the slot
//     is < kP2PBulkMinSlotBytes: decode / medium states never allocate them); mode 4 additionally falls back to mode 3 when
//     either rank lacks the pipe events (`pipe_connected`).
//   - MAGNETO_Q4_P2P_1WG, MAGNETO_Q4_P2P_1WG_PREFETCH, MAGNETO_Q4_P2P_PREFILL_MODE, MAGNETO_Q4_P2P_PIPE_CHUNKS and
//     MAGNETO_Q4_P2P_SPIN_SLEEP are read on
//     the host at LAUNCH time; a captured HipGraph keeps the values that were in effect at capture (kernel choice / grid
//     and the spin_sleep / prefetch kernel arguments).
//   - `num_blocks <= kP2PMaxBlocks (64)` = co-resident on one R9700 (64 CUs), so the two GPUs can never
//     deadlock waiting on non-resident peer blocks. Do not co-schedule persistent kernels.
//   - Both ranks MUST issue the same sequence of calls (same states, same num_elems / dtypes).
//   - Only plain stores go to peer memory; no PCIe read-modify-write atomics.
//   - The consumer-side SYSTEM acquire (cache invalidate) is inherent to a communication kernel; it is
//     not a violation of the compute-kernel `g_inv = 0` LDS-only barrier rule (which this kernel keeps:
//     its only workgroup barrier is LDS-only).
//   - Never reset one rank alone; use `p2p_allreduce_reset()` on both ranks while nothing is in flight.
//   - Kernels are IEEE-strict (`-fno-fast-math -ffp-contract=off`): the residual add is never fused.

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <array>
#include <cstdint>
#include <memory>

namespace magneto::k_p2p {

inline constexpr uint32_t kP2PMaxBlocks     = 64;   // <= 64 CUs: all blocks co-resident on gfx1201
inline constexpr uint32_t kP2PDefaultBlocks = 32;
inline constexpr uint32_t kP2PBlockThreads  = 256;  // 8 x wave32 (states with num_blocks > 1)
inline constexpr uint32_t kP2PTinyThreads   = 512;  // 16 x wave32 (states with num_blocks == 1, e.g. `ar_tiny_`)
inline constexpr uint32_t kP2PSingleBlockMaxElems = 16384; // T <= 8 at H = 2048: the single-block design point
inline constexpr uint32_t kP2PNormHidden    = 2048; // fused hc_write + RMSNorm: H
inline constexpr uint32_t kP2PNormHc        = 4;    // fused hc_write + RMSNorm: streams
inline constexpr uint32_t kP2PNormMaxTokens = 32;   // fused hc_write + RMSNorm: T (1..32, single- or multi-block)
inline constexpr uint32_t kP2PDoneBytes     = 256;  // size of the optional hc_ws `done[]` slice (64 x u32)
inline constexpr uint32_t kP2PFlagStrideU64 = 8;    // one 64 B line per flag word
inline constexpr uint64_t kP2PSlotAlign     = 256;  // slot_bytes rounded up to 256 B
inline constexpr uint64_t kP2PVecBytes      = 16;   // `uint4` push granularity / required alignment

// 1wg fused hc_write + RMSNorm channel (see HARD RULES): T <= 16 tokens (dispatch limit), kP2P1wgMaxIndices = 32 channel
// indices (capacity), 256-thread blocks; mode 1 = one block per token, mode 2 = two blocks per token (one per stream pair)
// for T <= kP2P1wg2MaxTokens, [P16-W7] mode 4 = four blocks per token (one per stream) for T <= kP2P1wg4MaxTokens.
inline constexpr uint32_t kP2P1wgMaxTokens  = 16;   // dispatch T limit
inline constexpr uint32_t kP2P1wgMaxIndices = 32;   // channel capacity (data regions / flags / seq1wg words)
// [P16-W9 fix] Reverted to 4 (T = 8 at 2 WGs/tok regressed TP=2 df c=1 by -5.6..-9.6 tok/s vs 1 WG/tok):
// T <= 4 -> 2 WGs / token, T in 5..16 -> 1 WG / token fallback.
inline constexpr uint32_t kP2P1wg2MaxTokens = 4;    // MAGNETO_Q4_P2P_1WG=2: T <= 4 -> 2 WGs / token (else 1)
inline constexpr uint32_t kP2P1wg4MaxTokens = 8;    // MAGNETO_Q4_P2P_1WG=4: T <= 8 -> 4 WGs / token (else 1)
static_assert(2u * kP2P1wg2MaxTokens <= kP2P1wgMaxIndices, "mode 2 needs 2 * T indices of the 1wg channel");
static_assert(kP2P1wg2MaxTokens <= kP2P1wgMaxTokens, "mode 2 never exceeds the 1wg dispatch T limit");
static_assert(4u * kP2P1wg4MaxTokens <= kP2P1wgMaxIndices, "mode 4 needs 4 * T indices of the 1wg channel");
static_assert(kP2P1wgMaxTokens <= kP2P1wgMaxIndices, "mode 1 needs T indices of the 1wg channel");
inline constexpr uint32_t kP2P1wgThreads    = 256;  // 8 x wave32, 8 elements of H per thread
// [P20-W4] MAGNETO_Q4_P2P_1WG_WIDE_P20: ONE 512-thread workgroup per token (two 256-thread halves, half h owns streams 2 h, 2 h + 1).
inline constexpr uint32_t kP2P1wgWideThreads = 2u * kP2P1wgThreads;  // 16 x wave32
inline constexpr uint64_t kP2P1wgTokenBytes = uint64_t(kP2PNormHidden) * sizeof(float);         // 8 KiB / index
inline constexpr uint64_t kP2P1wgSlotBytes  = kP2P1wgMaxIndices * kP2P1wgTokenBytes;           // 256 KiB / parity
// [P18-W4] 1wg SHARD sub-channel (MAGNETO_Q4_P2P_1WG_SHARD_P18): DISJOINT from the legacy 1wg channel (own data slots, own flag bank,
// own seq line), so its seq words advance ONLY on shard calls (2 WGs / token, every T = 1..16): seq1wg_shard[2 t] == seq1wg_shard[2 t + 1]
// holds unconditionally, whatever legacy 1wg / main-channel / bulk calls are interleaved on the state. One data region per TOKEN
// (kP2P1wgTokenBytes) per parity; flag / seq index = 2 t + sub (the flag bank keeps the legacy [2][kP2P1wgMaxIndices] shape).
inline constexpr uint64_t kP2P1wgShardSlotBytes = kP2P1wgMaxTokens * kP2P1wgTokenBytes;        // 128 KiB / parity
inline constexpr uint64_t kP2P1wgRecvBytes  = 2ULL * kP2P1wgSlotBytes + 2ULL * kP2P1wgShardSlotBytes;  // appended to recv (768 KiB)
// The shard slots start right after the two legacy 1wg parity slots: byte 2 * slot_bytes + kP2P1wgShardRecvOffset of `recv`.
inline constexpr uint64_t kP2P1wgShardRecvOffset = 2ULL * kP2P1wgSlotBytes;
static_assert(2u * kP2P1wgMaxTokens <= kP2P1wgMaxIndices, "shard: 2 WGs / token for every dispatchable T need 2 T indices");

// [P16-W4] Prefill hc_write channels (large wire_bf16 launch_p2p_allreduce_hc_write calls, T >= kP2PPrefillMinTokens, eager):
//   mode 1 (chunked): main-channel data slots + seq (one epoch per call) + the CHUNK flag bank below;
//   mode 2 (bulk / copy-engine): its OWN recv region (the last `slot_bytes` of recv, after the 1wg channel), its own flag
//   words (bulk bank: [data, ack]) and its own call counter (ctrl `bulk` line); the local BF16 pack lives in `local_send`;
//   mode 3: the same channel with an INT8 wire; mode 4 [P16-W6 / W7]: the mode-3 buffers split into C pipelined chunks
//   (C = p2p_pipe_chunks() <= kP2PChunks) with the pipe flag bank (per-chunk data / per-quarter ack words) and its own ctrl
//   line (pipe call counter + arrival counters).
inline constexpr uint32_t kP2PPrefillMinTokens = 256;  // MAGNETO_Q4_P2P_PREFILL_MODE applies from this T upward
// [P18-W4] MAGNETO_Q4_P2P_VEC8_CHUNK_P18: smallest T of an eager F32-wire `launch_p2p_allreduce_hc_write` call that takes the chunked
// vec8 kernel (4 chunk rounds cost ~4 release fences + flag round trips, so tiny payloads keep the single-slice vec8 kernel;
// the threshold is a pure function of T = identical on both ranks; UNTUNED: sweep it on tatooine).
inline constexpr uint32_t kP2PVec8ChunkMinTokens = 64;
// [P19-W2] MAGNETO_Q4_P2P_BULK_ATTN_P19: smallest T of an eager F32-wire `launch_p2p_allreduce_hc_write` call that moves its EXACT F32
// partial over the copy-engine bulk channel (`p2p_hc_write_bulk_f32_supported`). A pure function of T = identical on both ranks.
inline constexpr uint32_t kP2PBulkF32MinTokens = 512;
// Mode 1: chunks per block (PCIe push of chunk c + 1 overlaps reduce c). Mode 4: the MAX pipeline chunk count = the number
// of fixed bulk-region quarters = the size of the pipe flag banks (data words per chunk index, ack words per quarter).
inline constexpr uint32_t kP2PChunks           = 4;
// Smallest `slot_bytes` that can hold a T = kP2PPrefillMinTokens, H = 2048 BF16 wire payload: states with a smaller slot
// (decode / medium) never allocate the mode-2 buffers.
inline constexpr uint64_t kP2PBulkMinSlotBytes = uint64_t(kP2PPrefillMinTokens) * kP2PNormHidden * 2u;  // 1 MiB

// flags: bank 0 = main channel [2][kP2PMaxBlocks], bank 1 = 1wg channel [2][kP2P1wgMaxIndices], bank 2 = mode-1 chunk
// flags [kP2PMaxBlocks][kP2PChunks] (monotone epoch values, no parity), bank 3 = mode-2/3 bulk flags [data, ack] (64 B per
// word), bank 4 = [P16-W6 / W7] mode-4 pipe flags: words [0, kP2PChunks) = per-chunk-INDEX DATA flags, [kP2PChunks,
// 2 * kP2PChunks) = per-QUARTER ACK flags (64 B per word, written only by the peer, monotone call numbers).
inline constexpr uint64_t kP2P1wgFlagsOffsetU64   = 2ULL * kP2PMaxBlocks * kP2PFlagStrideU64;
inline constexpr uint64_t kP2PChunkFlagsOffsetU64 = kP2P1wgFlagsOffsetU64 + 2ULL * kP2P1wgMaxIndices * kP2PFlagStrideU64;
inline constexpr uint64_t kP2PBulkFlagsOffsetU64  = kP2PChunkFlagsOffsetU64 + uint64_t(kP2PMaxBlocks) * kP2PChunks * kP2PFlagStrideU64;
inline constexpr uint64_t kP2PBulkPipeFlagsOffsetU64 = kP2PBulkFlagsOffsetU64 + 2ULL * kP2PFlagStrideU64;
// [P18-W4] bank 5 = 1wg SHARD flags [2 parity][kP2P1wgMaxIndices] (64 B words, +4 KiB), appended LAST so every older offset is unchanged.
inline constexpr uint64_t kP2P1wgShardFlagsOffsetU64 = kP2PBulkPipeFlagsOffsetU64 + 2ULL * kP2PChunks * kP2PFlagStrideU64;
// [P30] bank 6 = pull-SDMA flags [READY, ACK] (64 B words, +128 B), appended LAST so every older offset is unchanged (every
// user of kP2PFlagsBytes compares with >=; the flags buffer just grows by two lines).
inline constexpr uint64_t kP2PPullFlagsOffsetU64 = kP2P1wgShardFlagsOffsetU64 + 2ULL * kP2P1wgMaxIndices * kP2PFlagStrideU64;
// [SubFrame] bank 7 = single-flag bulk P2P flags [parity 0, parity 1] (64 B words, +128 B).
inline constexpr uint64_t kP2PSfFlagsOffsetU64   = kP2PPullFlagsOffsetU64 + 2ULL * kP2PFlagStrideU64;
inline constexpr uint64_t kP2PFlagsBytes         = (kP2PSfFlagsOffsetU64 + 2ULL * kP2PFlagStrideU64) * sizeof(uint64_t);
// ctrl: seq[kP2PMaxBlocks] (512 B) | error word (256 B line) | seq1wg[kP2P1wgMaxIndices] (256 B line) | bulk line (256 B: word 0 =
// mode-2 / 3 call counter, [P16-W8] u32 block-arrival counter at byte kP2PBulkArriveOffset) | [P16-W6 / W7] pipe line (256 B: word 0 = mode-4 call counter, u32 arrive[kP2PChunks] at byte kP2PPipeArriveOffset).
inline constexpr uint64_t kP2PCtrlSeqBytes     = kP2PMaxBlocks * sizeof(uint64_t);       // 512 B
inline constexpr uint64_t kP2PCtrlSeq1wgOffset = kP2PCtrlSeqBytes + kP2PSlotAlign;       // after the error word
inline constexpr uint64_t kP2PCtrlBulkOffset   = kP2PCtrlSeq1wgOffset + kP2PSlotAlign;   // after the seq1wg line
inline constexpr uint64_t kP2PCtrlBulkPipeOffset = kP2PCtrlBulkOffset + kP2PSlotAlign;      // after the bulk counter line
// [P18-W4] 1wg SHARD seq line (seq1wg_shard[kP2P1wgMaxIndices], 256 B), appended LAST (older offsets unchanged).
inline constexpr uint64_t kP2PCtrlSeq1wgShardOffset = kP2PCtrlBulkPipeOffset + kP2PSlotAlign;
inline constexpr uint64_t kP2PCtrlBytes        = kP2PCtrlSeq1wgShardOffset + kP2PSlotAlign;
// [P30] pull-SDMA call counter: one u64 in the otherwise unused tail of the error-word line (the error word is the line's first
// 4 B and the only other user of the line). kP2PCtrlBytes is UNCHANGED (test_p18_w4 static_asserts its value).
inline constexpr uint64_t kP2PCtrlPullP30Offset = kP2PCtrlSeqBytes + 128u;
static_assert(kP2PCtrlPullP30Offset + sizeof(uint64_t) <= kP2PCtrlSeq1wgOffset, "pull counter must stay inside the error line");
// [SubFrame] single-flag bulk P2P epoch (u64 @ +64 B) and WG completion counter (u32 @ +192 B), each on its own 64 B line
// inside the unused cache lines of the error-word 256 B region. kP2PCtrlBytes is UNCHANGED.
inline constexpr uint64_t kP2PCtrlSfEpochOffset = kP2PCtrlSeqBytes + 64u;
inline constexpr uint64_t kP2PCtrlSfDoneOffset  = kP2PCtrlSeqBytes + 192u;
static_assert(kP2PCtrlSfEpochOffset + sizeof(uint64_t) <= kP2PCtrlPullP30Offset, "sf epoch fits before pull counter");
static_assert(kP2PCtrlSfDoneOffset + sizeof(uint32_t) <= kP2PCtrlSeq1wgOffset, "sf done counter fits inside error line");
// [P16-W7] byte offset (inside the pipe line) of the per-chunk u32 block-arrival counters of the fused mode-4 kernels.
inline constexpr uint64_t kP2PPipeArriveOffset = 64;
// [P16-W8] byte offset (inside the bulk line) of the u32 block-arrival counter of the fused mode-3 reduce + ack kernel.
inline constexpr uint64_t kP2PBulkArriveOffset = 64;
static_assert(kP2PBulkArriveOffset + sizeof(uint32_t) <= kP2PSlotAlign, "bulk arrive counter must fit the bulk line");
static_assert(kP2P1wgMaxIndices * sizeof(uint64_t) <= kP2PSlotAlign, "seq1wg must fit its 256 B line");
static_assert(kP2PPipeArriveOffset + kP2PChunks * sizeof(uint32_t) <= kP2PSlotAlign, "pipe arrive counters must fit the pipe line");

// Error word bits (`p2p_allreduce_read_error`).
inline constexpr uint32_t kP2PErrSpinTimeout = 1u << 0;

enum class P2PDType : uint8_t { BF16 = 0, F32 = 1 };

constexpr uint64_t p2p_dtype_bytes(P2PDType t) noexcept {
    return t == P2PDType::BF16 ? 2u : 4u;
}

// Per-rank state (move-only: owns its DeviceBuffers; holds non-owning views of the peer's buffers).
struct P2PAllReduceState {
    int32_t  rank           = -1;   // 0 or 1 (fixed reduction order: x_rank0 + x_rank1)
    int32_t  device_id      = -1;   // GPU owning recv / flags / ctrl
    int32_t  peer_device_id = -1;   // GPU owning peer_recv / peer_flags (== device_id for loopback)
    uint32_t num_blocks     = 0;    // fixed grid for every MAIN-channel launch (1..kP2PMaxBlocks); 1wg launches use T
    uint64_t slot_bytes     = 0;    // per-parity payload capacity (multiple of 256 B)
    // Max poll iterations per wave before giving up (sets kP2PErrSpinTimeout and skips the output).
    // 0 = spin forever (production default). Tests MUST set a bound so a protocol bug cannot hang a GPU.
    uint64_t spin_limit     = 0;

    DeviceBuffer recv;              // fine-grained, [2][slot_bytes] + kP2P1wgRecvBytes (1wg channel) [+ slot_bytes bulk
                                    // region when `bulk_capable()`], written by the peer
    DeviceBuffer flags;             // fine-grained, kP2PFlagsBytes (main + 1wg + chunk + bulk + pipe banks), written by the peer
    DeviceBuffer ctrl;              // plain VRAM, seq[kP2PMaxBlocks] + error word + seq1wg[..] + bulk counter + pipe counter
    DeviceBuffer local_send;        // [P16-W4] plain VRAM, slot_bytes: local BF16 pack for the mode-2 copy (empty = no bulk)
    DeviceView   peer_recv;         // peer.recv (P2P pointer)
    DeviceView   peer_flags;        // peer.flags (P2P pointer)
    // Set by connect / connect_loopback: BOTH ranks carry the mode-2 buffers (so the mode decision is symmetric).
    bool         bulk_connected = false;
    // [P16-W6 / W7] mode-4 pipeline: the copy stream, same-device events (one "chunk packed" event per chunk recorded on the
    // launch stream, one "copies done" event recorded on `copy_stream`), all created by p2p_allreduce_create when the bulk
    // buffers were allocated (a failed event creation just leaves the state without the pipe: mode 4 then runs as mode 3).
    // [P16-W7] `copy_stream` is the state's PRIVATE non-blocking stream `own_copy_stream` (so the KV-cache drains, DFlash and
    // loaders that share the device's `transfer_stream()` can neither delay our chunk copies nor be blocked by us); if its
    // creation failed it falls back to the non-owning `&dev.transfer_stream()` (still correct, just not isolated). The state
    // must be destroyed only after all work of both of its streams drained (p2p_allreduce_reset syncs `copy_stream`).
    // `pipe_connected` is set by connect / connect_loopback when BOTH ranks can pipe.
    std::unique_ptr<HipStream>                        own_copy_stream;
    HipStream*                                        copy_stream = nullptr;
    std::array<std::unique_ptr<HipEvent>, kP2PChunks> pack_ev;
    std::unique_ptr<HipEvent>                         copy_done_ev;
    bool                                              pipe_connected = false;
    // [P31] multi-WG decode hc_write_norm sub-channel (MAGNETO_Q4_DEC_P2P_MWG_P31): ONE fine-grained buffer of kP2PMwgBytes per rank
    // ([flags, written only by the peer][seq words, local only][2 parity data slots, written only by the peer]), allocated by
    // p2p_allreduce_create (an allocation failure just leaves it empty: the knob then falls back to the 1wg kernels on BOTH ranks,
    // `mwg_connected` is symmetric). Disjoint from every other channel, so mwg / 1wg / shard / main / bulk calls interleave freely.
    DeviceBuffer mwg;
    DeviceView   peer_mwg;          // peer.mwg (P2P pointer)
    bool         mwg_connected = false;
    // [SubFrame] single-flag bulk P2P receive ring ([2 parity][slot_bytes] fine-grained VRAM), physically disjoint from
    // main-channel `recv[0..2*slot_bytes)` and 1wg/bulk/mwg channels so single-flag calls interleave freely with every
    // other channel with ZERO data-slot parity aliasing. Allocated ONLY when opted in (`MAGNETO_Q4_P2P_SINGLE_FLAG=1`,
    // `MAGNETO_Q4_PF_SP2=1`, test override, or `p2p_allreduce_alloc_sf_channel`); `sf_connected` is symmetric.
    DeviceBuffer sf_recv;
    DeviceView   peer_sf_recv;      // peer.sf_recv (P2P pointer)
    bool         sf_connected = false;

    bool created() const noexcept { return recv.valid() && flags.valid() && ctrl.valid() && num_blocks > 0; }
    bool connected() const noexcept { return created() && peer_recv.valid() && peer_flags.valid(); }
    bool sf_capable() const noexcept { return sf_recv.valid() && sf_recv.size() >= 2ULL * slot_bytes; }
    // This rank allocated the mode-2 buffers (recv bulk region + local_send).
    bool bulk_capable() const noexcept {
        return local_send.valid() && local_send.size() >= slot_bytes &&
               recv.size() >= 3ULL * slot_bytes + kP2P1wgRecvBytes;
    }
    // [P16-W6] This rank can run the mode-4 pipeline (bulk buffers + same-device copy stream + all same-device events).
    bool pipe_capable() const noexcept {
        if (!bulk_capable() || copy_stream == nullptr || copy_done_ev == nullptr) return false;
        if (copy_stream->device_id() >= 0 && copy_stream->device_id() != device_id) return false;
        for (const std::unique_ptr<HipEvent>& e : pack_ev) {
            if (e == nullptr) return false;
        }
        return true;
    }
};

struct P2PAllReduceArgs {
    DeviceView input;                    // local partial [num_elems] of in_dtype (16 B aligned)
    DeviceView output;                   // [num_elems] of out_dtype (16 B aligned); may alias `input`
                                         // (only if in_dtype == out_dtype) or `residual` exactly
    DeviceView residual;                 // optional [num_elems] of out_dtype: out = (x0 + x1) + residual
    uint64_t   num_elems = 0;            // e.g. tokens * hidden
    P2PDType   in_dtype  = P2PDType::BF16;
    P2PDType   out_dtype = P2PDType::BF16;
};

struct P2PAllReduceHcWriteArgs {
    DeviceView input;                    // local F32 partial [num_tokens * hidden] (16 B aligned)
    DeviceView h;                        // in-place BF16 [num_tokens, hc, hidden] (16 B aligned)
    DeviceView inj;                      // F32 [num_tokens, hc] (16 B aligned)
    uint32_t   num_tokens = 0;
    uint32_t   hidden     = 0;           // must be a non-zero multiple of 4 (multiple of 8 if wire_bf16)
    uint32_t   hc         = 0;           // must be non-zero (fast path: hc == 4)
    bool       round_bf16 = false;       // true: 1x RNE cast to BF16 before hc_write (MoE); false: exact F32 (mixer)
    bool       wire_bf16  = false;       // true: quantize F32 partials to BF16 over PCIe BAR (halves wire traffic)
    // [P20-W4] true: a decode / verify (recurrent) call. It NEVER takes a prefill hc_write mode (MAGNETO_Q4_P2P_PREFILL_MODE) even at
    // T >= kP2PPrefillMinTokens, so a BF16-wire recurrent call runs the main-channel wbf16 kernel at EVERY T, eager or captured (a batched
    // c = 16 verify reaches T = 256: without the flag the eager call would take the lossy INT8 mode 3 and the captured one mode 0, so
    // eager warm-up and graph replay would disagree). Both ranks pass the same value (static config / step shape). Default false = the
    // exact pre-P20 dispatch.
    bool       recurrent  = false;
};

// Fused F32 P2P AllReduce + (optional 1x BF16 RNE) + mHC residual write + zero-centered RMSNorm of every stream:
//   y  = (x_rank0 + x_rank1)               [wire_bf16: both partials are first RNE-rounded to BF16]
//   h' = bf16(bf16(h) + inj[t, s] * y[t])  stored in place (== `P2PAllReduceHcWriteArgs` semantics)
//   hn = (h' * inv_rms) * (1 + norm_w[s * H + c]),  inv_rms = 1 / sqrtf(sum(h'^2) / H + eps)   [FP32, stored]
// The sum of squares uses the `k_rmsnorm<256>` / `k_hc_norm_w32_x` order EXACTLY (virtual thread v = 32 w + l
// sums elements 256 k + v, k = 0..7, with fmaf; wave32 butterfly tree; the 8 wave sums added ascending), so hn is
// 0-bit-diff vs `launch_zero_centered_rmsnorm(h', norm_w, hn F32, weight_groups = hc)`.
// Only H == 2048, hc == 4, 1 <= T <= kP2PNormMaxTokens (checked). Both ranks produce bit-identical h' and hn.
struct P2PHcWriteNormArgs {
    DeviceView input;                    // local F32 partial [num_tokens * 2048] (16 B aligned)
    DeviceView h;                        // in-place BF16 [num_tokens, 4, 2048] (16 B aligned)
    DeviceView inj;                      // F32 [num_tokens, 4] (16 B aligned)
    DeviceView norm_w;                   // BF16 [4 * 2048] per-stream zero-centered weights (16 B aligned)
    DeviceView hn;                       // F32 [num_tokens, 4, 2048] (16 B aligned)
    uint32_t   num_tokens = 0;           // 1..kP2PNormMaxTokens
    uint32_t   hidden     = kP2PNormHidden;  // must be 2048
    uint32_t   hc         = kP2PNormHc;      // must be 4
    float      eps        = 1e-6f;       // kQ4RmsEps
    bool       round_bf16 = false;       // true: 1x RNE cast of y to BF16 before the write (MoE); false: exact F32
    bool       wire_bf16  = false;       // true: BF16 partials over PCIe (payload = num_tokens * 2048 * 2 B)
    // Optional: the caller's 256-byte (kP2PDoneBytes) hc_ws `done[]` slice (64 x u32, 4 B aligned, must not overlap
    // h / hn). When non-null the kernel stores 0u to all 64 words from block 0 (threads 0..63), at kernel start, so
    // the slice is zeroed even if the wait later times out. The stores are ordered before every later kernel on the
    // stream (kernel boundary); no extra launch or barrier. The caller must guarantee the view really spans 256 B.
    void*      done_buf   = nullptr;
    // [P23] Optional L2 warm-up (MAGNETO_Q4_DEC_MHC_P2P_P23, default 1; exactly "0" disables): up to two read-only byte ranges the
    // kernels that FOLLOW this call on the stream will stream -- for the TP = 2 decode / verify half-layer, the INT8 shadows of the
    // next `launch_hc_read_from_hn` (HcWeights::w_down_i8: lowrank x 8192 B, HcWeights::w_up_i8: 8192 x lowrank B). When the 1wg
    // dispatch (legacy or shard, the production TP = 2 path) runs and the knob is on, the launch appends kP2PL2WarmBlocks blocks
    // after the T * G channel blocks; each touches one 4 B word per 128 B line of its share of the ranges (one plain load per
    // thread and line, consumed by an empty asm) and returns at the top of the kernel BEFORE reading seq / flags / recv / h: the
    // P2P protocol (epochs, parity, flags, data slots), h' and hn are untouched (0-bit-diff), the blocks only run on the CUs the
    // 2 WG / token channel leaves idle while its thread 0 polls the peer flag, and the next kernels find W_down / W_up in L2
    // instead of HBM. nullptr / 0 bytes (the default) = no extra blocks = the pre-P23 launch exactly. Any alignment is accepted
    // (loads are 4 B aligned inside the range; the first / last partial line may be skipped).
    const void* l2_warm0       = nullptr;
    uint64_t    l2_warm0_bytes = 0;
    const void* l2_warm1       = nullptr;
    uint64_t    l2_warm1_bytes = 0;
};

// [P23] Warm-up blocks appended to a 1wg hc_write_norm launch when P2PHcWriteNormArgs::l2_warm* is set and the knob is on.
inline constexpr uint32_t kP2PL2WarmBlocks = 64u;
// MAGNETO_Q4_DEC_MHC_P2P_P23 (shared name with qwen4_mhc.hpp; this reader is core-local): env read once and cached; test override
// -1 = env / default (on), 0 = off, other = on. Launch counter: 1wg hc_write_norm launches that appended warm-up blocks (host
// enqueue count; a captured graph counts once).
bool     p2p_dec_mhc_p2p_p23_enabled() noexcept;
void     p2p_set_dec_mhc_p2p_p23_override_for_test(int mode) noexcept;
uint64_t p2p_dec_mhc_p2p_p23_warm_launches_for_test() noexcept;
void     p2p_reset_dec_mhc_p2p_p23_warm_launches_for_test() noexcept;

// [P16-W15] Prefill INT8-wire AllReduce WITHOUT the hc_write (`launch_p2p_allreduce_bulk_i8_out`): the mode-3 bulk channel /
// wire / handshake of `launch_p2p_allreduce_hc_write` (same quantizer, same 64-element groups, same flag words and counters), but
// the reduced y is STORED instead of being applied to h:
//   y = dq(x_rank0) + dq(x_rank1)        (F32, fixed rank order: r0 ? a : b first, on BOTH ranks -> rank0 == rank1 bit-exact)
//   round_bf16 == true : y_out BF16 [T, hidden] = 1x RNE of y  (== the y the MoE hc_write consumes, kRoundBf16)
//   round_bf16 == false: y_out F32  [T, hidden] = y exactly    (== the y the mixer hc_write consumes)
// so `launch_hc_write(h, y_out, round_bf16 ? BF16 : F32, inj)` (or a fused hc_write + read that is 0-bit-diff vs it) reproduces
// the h of the mode-3 `launch_p2p_allreduce_hc_write` bit for bit (the caller can defer the residual write into its next collapse).
struct P2PAllReduceBulkOutArgs {
    DeviceView input;                    // local F32 partial [num_tokens * hidden] (16 B aligned)
    DeviceView y_out;                    // [num_tokens * hidden] BF16 (round_bf16) or F32 (16 B aligned). May alias `input`
                                         // EXACTLY when F32 (the pack consumes `input` before the reduce writes y_out, stream
                                         // order); any other overlap with `input` is rejected.
    uint32_t   num_tokens = 0;           // >= kP2PPrefillMinTokens
    uint32_t   hidden     = 0;           // non-zero multiple of 64 (whole quantization groups per token)
    bool       round_bf16 = false;       // true: BF16 y_out (MoE); false: exact F32 y_out (mixer)
};

// Allocates and zeroes one rank's buffers on `dev` (synchronous; uses `dev.compute_stream()`), including the
// 512 KiB 1wg channel (kP2P1wgRecvBytes) appended to `recv` (always allocated, so the 1wg dispatch never depends on the state).
// `max_payload_bytes` = largest `num_elems * in_dtype bytes` ever reduced. `num_blocks == 0` selects
// kP2PDefaultBlocks. The state is not usable until connected.
Status p2p_allreduce_create(HipDevice& dev, int32_t rank, uint64_t max_payload_bytes, uint32_t num_blocks,
                            P2PAllReduceState* out);

// Wires two ranks (rank 0 <-> rank 1; equal slot_bytes / num_blocks). If they live on different GPUs,
// `enable_peer_access` MUST already be enabled in BOTH directions (each kernel writes into the peer).
Status p2p_allreduce_connect(P2PAllReduceState& a, P2PAllReduceState& b);

// Single-GPU loopback: the rank's peer is itself (out = x + x [+ residual]); exercises the full protocol.
Status p2p_allreduce_connect_loopback(P2PAllReduceState& s);

// Joint reset (flags, seq, error word -> 0) of BOTH ranks; synchronizes both streams. Call only while
// no AllReduce kernel of either rank is queued or running. For loopback pass the same state twice.
Status p2p_allreduce_reset(HipStream& stream_a, P2PAllReduceState& a, HipStream& stream_b, P2PAllReduceState& b);

// Synchronous read of the error word (0 = healthy).
Status p2p_allreduce_read_error(HipStream& stream, const P2PAllReduceState& s, uint32_t* out_err);

// Enqueues one AllReduce on `stream` (must belong to `s.device_id`); capturable into a single-device
// HipGraph. `num_elems == 0` is a no-op on BOTH ranks (no launch, no epoch advance).
Status launch_p2p_allreduce(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceArgs& args);

// Fused F32 P2P AllReduce + optional 1x BF16 RNE + mHC residual update (`h = bf16(h + inj * y)`), bit-identical
// to `launch_p2p_allreduce(..., F32/BF16)` followed by `launch_hc_write`. Same fixed-grid parity protocol.
// [P16-W4] Large wire_bf16 calls (T >= kP2PPrefillMinTokens, not captured) dispatch on MAGNETO_Q4_P2P_PREFILL_MODE (see
// HARD RULES): modes 0 / 1 / 2 produce 0-bit-diff h on both ranks; modes 3 / 4 / 5 (INT8 wire; modes 4 and 5 == mode 3 bitwise) are
// lossy vs those but still rank0 == rank1 bit-exact. Mode 5 is ONE fused main-channel kernel (BAR1 posted writes, no copy engine).
// Modes 2 / 3 enqueue kernels AND a peer copy on `stream` (never inside
// a graph capture) and need `HipStream::copy_peer_async`; mode 4 additionally uses the state's private `copy_stream` with
// same-device events, so `stream` must NOT be that copy stream (error). [P16-W7] The copy stream carries only 1-thread
// post kernels and the SDMA copies (it never spins on the peer) and is not shared with any other user.
Status launch_p2p_allreduce_hc_write(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& args);

// Fused `launch_p2p_allreduce_hc_write` + `launch_zero_centered_rmsnorm` (see `P2PHcWriteNormArgs`). Same fixed-grid
// parity protocol; work is partitioned by whole tokens (block b owns tokens b, b + num_blocks, ...), so every block
// waits only for its own peer flag. T = 1..kP2PNormMaxTokens (32) on any state: `num_blocks == 1` runs everything on
// one 512-thread block (T <= 8 is the single-block design point, larger T just takes more waves-loops), `num_blocks > 1`
// splits whole tokens across blocks. The state's slot must hold T * 2048 * (wire_bf16 ? 2 : 4) bytes. Capturable; `num_tokens == 0` is a symmetric no-op (no epoch advance).
//
// [P15-W4] When `p2p_hc_write_norm_1wg_blocks_per_token(T)` = G != 0 (1 <= T <= kP2P1wgMaxTokens and the 1wg mode is
// on; H == 2048 and hc == 4 are already required), the launch instead runs `k_p2p_allreduce_hc_write_norm_1wg`:
// grid = T * G blocks x 256 threads on the state's 1wg channel. Block i (token t = i / G) pushes the FULL y_local[t, :]
// (F32: 2 uint4 / thread, BF16 wire: 1) to 1wg region i, releases, thread 0 signals peer flag i and is the ONLY poller
// of local flag i (the other waves park on the LDS barrier), then wave 0 issues its SYSTEM acquire and waves 1..7
// observe the flag + acquire; the block reduces x_rank0 + x_rank1, updates its 4 / G streams of h[t, :, :] in
// registers and stages h' in LDS (16 KiB for G = 1, 8 KiB for G = 2, 4 KiB for G = 4) for the k_hc_norm_w32_x / k_rmsnorm<256>
// sum-of-squares order (per stream: fmaf chain over elements 256 k + tid, k ascending; wave32 xor butterfly; 8 wave
// sums ascending) -> h' and hn are 0-bit-diff vs `launch_p2p_allreduce_hc_write` + k_hc_norm_w32_x (and vs the
// multi-block fused kernel above, and G = 2 / 4 vs G = 1). G = 2 / 4 put 2x / 4x the wire bytes per token on PCIe (each of
// the blocks pushes the full partial, so none waits on a sibling's flag; G = 4: one stream per block, 4 KiB LDS). No global
// atomics on the success path;
// `done_buf` is still zeroed (block 0, plain stores) so callers are unaffected by the knob.
// The argument validation (incl. the main-channel slot size check) is identical with the knob on or off.
Status launch_p2p_allreduce_hc_write_norm(HipStream& stream, const P2PAllReduceState& s, const P2PHcWriteNormArgs& args);

// [P16-W15] Exact dispatch predicate of `launch_p2p_allreduce_bulk_i8_out`: true iff MAGNETO_Q4_P2P_DEFER_PREFILL_W15 is on, the
// call would take an INT8-wire prefill mode in `launch_p2p_allreduce_hc_write` (wire_bf16, T >= kP2PPrefillMinTokens, `stream`
// NOT capturing, `p2p_hc_write_prefill_mode` resolves to 3, 4 or 5 -- all three are bitwise equal on h, so routing them through
// the mode-3 bulk protocol is value-preserving; modes 0 / 1 / 2 keep their own wire and are never switched), the state carries the
// symmetric bulk channel, hidden is a non-zero multiple of 64 and the INT8 blob (ne + ne / 32 B) fits `slot_bytes`. Every input is
// identical on both ranks (static knobs, T, hidden, symmetric state, both ranks eager), so both ranks take the same decision; the
// caller MUST decide with this predicate BEFORE enqueuing anything of the call (never fall back mid-protocol).
bool p2p_bulk_i8_out_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden,
                               bool wire_bf16) noexcept;

// [P16-W15] Mode-3 INT8 bulk AllReduce of `args.input` into `args.y_out` (see P2PAllReduceBulkOutArgs), eager only. Launch
// sequence = the mode-3 sequence of `launch_p2p_allreduce_hc_write`, honouring MAGNETO_Q4_P2P_BULK_OPT the same way (same flag
// words / counters, so it interoperates with a peer running either sequence or the hc_write variant for the same call):
//   BULK_OPT = 0 (default): INT8 pack -> gate -> copy_peer_async -> ready (post data, wait peer data) -> reduce + y_out store -> ack;
//   BULK_OPT = 1: gated INT8 pack -> copy -> ready -> reduce + y_out store + the last-arriving block's ack / counter advance.
// Returns Ok when the whole call was enqueued. Validation failures, and a call the
// predicate above rejects, return an error WITHOUT enqueuing anything (no epoch / counter advanced on this rank); since the
// predicate is symmetric, a caller that checked it gets an error only for a rank-local argument bug. A timeout of a flag wait sets
// the state's error word and skips the y_out stores (y_out then holds stale data: check `p2p_allreduce_read_error` like every
// other call); the ack and the counter still advance so the channel stays in sync.
Status launch_p2p_allreduce_bulk_i8_out(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& args);

// ---- [P17-W1] WHT6 wire + zero-CU SDMA side-stream transfer + sequence-parallel row exchange (eager prefill only) ------------------
// WHT6 = 64-point orthonormal Walsh-Hadamard rotation of every 64-element group followed by SYMMETRIC 6-bit quantization:
//   y = H64 x / 8, sc = fp16(max|y| / 31) rounded UP (clamped to 65504), q = rint(y / sc) in [-31, 31], x_hat = H64 (q sc) / 8.
// Wire blob of ne = 64 G elements: [G x 48 B codes (6 bit, 4 codes per 3 B)][G x fp16 scale] = 50 B / group = 0.78 B / element
// (INT8 wire 1.03, BF16 2.0). A group with any non-finite element gets scale NaN: the whole group dequantizes to NaN. LOSSY (the
// orthonormal rotation preserves the error budget sc / sqrt(12) per element; ~2x the rms error of the INT8 wire at equal outlier
// content): it needs its own KL / GSM8K gate before it is switched on in a model path.
// Transport: the mode-3 bulk channel (same flag words / counters / buffers, so it interleaves with every bulk call on the state). The
// copy is a ZERO-CU SDMA transfer (`copy_peer_async`) on the state's PRIVATE non-blocking `copy_stream` (same-device `pack_ev[0]` /
// `copy_done_ev` events, never a cross-device event; falls back to the launch stream when the state has no pipe), followed by a
// 1-thread data-flag post on the copy stream; the launch stream waits with ONE sleeping wave (`s_sleep` between polls, so no busy CU:
// the epoch lives in device memory, which is why the wait is not a host-immediate hipStreamWaitValue). Eager only; never captured.
// MAGNETO_Q4_PF_SDMA_WHT6_P17 (default 1; "0" disables): the knob a model path consults to prefer `launch_p2p_allreduce_wht6_out` over
// `launch_p2p_allreduce_bulk_i8_out`. NEITHER launch function reads it implicitly (bulk_i8_out stays byte-identical);
// `p2p_wht6_out_supported` includes it. Read once and cached; the test override wins.
bool p2p_pf_sdma_wht6_enabled() noexcept;
void p2p_set_pf_sdma_wht6_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on

constexpr uint64_t p2p_wht6_wire_bytes(uint64_t num_elems) noexcept { return (num_elems / 64u) * 50u; }  // num_elems % 64 == 0

// Standalone primitives (no peer, no flags; any stream; testable on one GPU). `ne` = element count, multiple of 64.
// pack: F32 [ne] (16 B aligned) -> blob (p2p_wht6_wire_bytes(ne) B, 16 B aligned). input / blob must not overlap.
Status launch_p2p_wht6_pack(HipStream& stream, const DeviceView& in_f32, const DeviceView& blob, uint64_t num_elems);
// unpack_add: y = dq(blob_rank0) + dq(blob_rank1) (F32 add in this FIXED rank order, then 1x BF16 RNE when bf16_out) -> y_out
// F32 / BF16 [ne] (16 B aligned, must not overlap a blob).
Status launch_p2p_wht6_unpack_add(HipStream& stream, const DeviceView& blob_rank0, const DeviceView& blob_rank1,
                                  const DeviceView& y_out, uint64_t num_elems, bool bf16_out);

// Exact dispatch predicate of `launch_p2p_allreduce_wht6_out` (identical on both ranks: static knob, T, hidden, symmetric state, both
// eager): knob on, T >= kP2PPrefillMinTokens, hidden % 64 == 0, connected state with the bulk channel, `stream` on the state's device
// and not capturing / not the state's copy stream, blob <= slot_bytes. Decide with it BEFORE enqueuing anything of the call.
bool p2p_wht6_out_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden) noexcept;
// Same contract as `launch_p2p_allreduce_bulk_i8_out` (P2PAllReduceBulkOutArgs: F32 partial in, y_out F32 / BF16 out, may alias
// `input` exactly) with the WHT6 wire: y = dq(x_rank0) + dq(x_rank1) in the fixed rank order on BOTH ranks -> bit-identical y.
// Returns Unsupported (nothing enqueued) when !p2p_wht6_out_supported.
Status launch_p2p_allreduce_wht6_out(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& args);

// Sequence-parallel prefill HC row exchange: after each rank computed ITS rows of a BF16 tensor, both ranks push their rows to the
// peer. `send` = this rank's rows (contiguous, 16 B aligned), `recv_dst` = where the PEER's rows land in this rank's tensor (contiguous
// rows, 16 B aligned). The bytes travel through the peer's bulk region (so the peer's tensor is never written by us and the single
// bulk region keeps its ack protocol) and are copied into `recv_dst` by a local kernel; SDMA + side stream as above. send_bytes of this
// rank == recv_bytes of the peer and vice versa (multiples of 16, non-zero on both ranks, <= slot_bytes). Eager only.
struct P2PRowExchangeArgs {
    DeviceView send;
    DeviceView recv_dst;
    uint64_t   send_bytes = 0;
    uint64_t   recv_bytes = 0;
};
bool   p2p_rows_exchange_supported(HipStream& stream, const P2PAllReduceState& s, uint64_t send_bytes, uint64_t recv_bytes) noexcept;
Status launch_p2p_exchange_rows_bf16(HipStream& stream, const P2PAllReduceState& s, const P2PRowExchangeArgs& args);

// MAGNETO_Q4_P2P_1WG ([P16-W7] default 2; unset or empty -> 2): "0" = off (multi-block fused kernel), "1" = 1 WG / token,
// "2" = 2 WGs / token for T <= kP2P1wg2MaxTokens (4, else 1 WG / token for T <= 16), "4" = 4 WGs / token (one stream each) for
// T <= kP2P1wg4MaxTokens (1 WG / token for larger T), any other value = 1 WG / token. Read once and cached; the test
// override wins. Returns 0, 1, 2 or 4.
int p2p_1wg_mode() noexcept;
// p2p_1wg_mode() != 0.
bool p2p_1wg_enabled() noexcept;
// Test hook: -1 = env / default (2), 0 = off, 2 = mode 2, 4 = mode 4, any other value = mode 1.
void p2p_set_1wg_override_for_test(int mode) noexcept;
// Workgroups per token the 1wg dispatch uses at T (state-independent part): 0 = not 1wg (T == 0, T > kP2P1wgMaxTokens
// or mode 0), 4 = mode 4 and T <= kP2P1wg4MaxTokens, 2 = mode 2 and T <= kP2P1wg2MaxTokens (4), else 1 (the LEGACY non-shard
// answer; unaffected by the [P18-W4] shard knob, see `..._effective_blocks_per_token`)
// (mode 4 with T > kP2P1wg4MaxTokens, mode 1). The mode is read once per call.
uint32_t p2p_hc_write_norm_1wg_blocks_per_token(uint32_t num_tokens) noexcept;
// [P18-W4] The WGs / token `launch_p2p_allreduce_hc_write_norm` really dispatches at T: 0 = not 1wg (as above), 2 for every T = 1..16 when
// p2p_1wg_mode() == 2 and p2p_1wg_shard_p18() (the shard kernel, disjoint sub-channel), else p2p_hc_write_norm_1wg_blocks_per_token(T).
uint32_t p2p_hc_write_norm_1wg_effective_blocks_per_token(uint32_t num_tokens) noexcept;
// p2p_hc_write_norm_1wg_blocks_per_token(T) != 0.
bool p2p_hc_write_norm_uses_1wg(uint32_t num_tokens) noexcept;
// Exact dispatch decision of launch_p2p_allreduce_hc_write_norm(s, T): the predicate above AND the state (and its
// peer view) carry the 1wg channel (always true for states made by p2p_allreduce_create).
bool p2p_hc_write_norm_uses_1wg(const P2PAllReduceState& s, uint32_t num_tokens) noexcept;

// [P18-W4] MAGNETO_Q4_P2P_1WG_SHARD_P18 (default 1; "0" disables): in 1wg mode 2 (the default) EVERY T = 1..16 runs 2 WGs / token
// (grid 2 T <= kP2P1wgMaxIndices) with the SHARD protocol: WG i = 2 t + sub pushes only its half of y_local[t, :] (1x PCIe wire
// bytes; the legacy 2 WG kernel pushes the full token from each WG = 2x) into the peer's token region t, signals flag i, waits for
// BOTH flags {2 t, 2 t + 1}, acquires once and reduces + RMSNorms its 2 streams from the full local region (waves 1..7 prefetch
// h / norm_w during the wait). h' / hn are 0-bit-diff vs the legacy 1 / 2 WG kernels. The shard kernel owns a DISJOINT sub-channel
// (data slots / flag bank / seq line, see kP2P1wgShardSlotBytes), so its token-pair seq words stay in lockstep by construction and
// the knob / the 1wg mode may be switched on a LIVE state with no `p2p_allreduce_reset`. Both ranks MUST agree (same process env).
// `p2p_hc_write_norm_1wg_blocks_per_token` is UNCHANGED (the legacy non-shard answer: mode 2 -> 2 for T <= 4, else 1);
// `p2p_hc_write_norm_1wg_effective_blocks_per_token` (what the launcher dispatches) returns 2 for T = 1..16 when mode == 2 and the knob
// is on, else the legacy answer. Modes 1 / 4 are unaffected. Read once and cached; the test override wins.
bool p2p_1wg_shard_p18() noexcept;
void p2p_set_1wg_shard_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on

// [P18-W4] MAGNETO_Q4_P2P_VEC8_CHUNK_P18 (default 1; "0" disables): eager F32-wire `launch_p2p_allreduce_hc_write` calls with
// hidden % 8 == 0 and T >= kP2PVec8ChunkMinTokens, on a state carrying the chunk channel, run `k_p2p_allreduce_hc_write_vec8_chunked`:
// the vec8 slice is pushed / reduced in kP2PChunks chunks (flag bank 2, ONE main-channel epoch per call, so it interleaves freely with
// every other main-channel call incl. the wbf16 chunked kernel) and h is 0-bit-diff vs the vec8 kernel. Never under HipGraph
// capture (the single-slice vec8 kernel is used there). Read once and cached; the test override wins.
bool p2p_vec8_chunk_p18() noexcept;
void p2p_set_vec8_chunk_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on

// [P19-W2] MAGNETO_Q4_P2P_BULK_ATTN_P19 (default 1; "0" disables): an eager F32-wire (`wire_bf16 == false`) `launch_p2p_allreduce_hc_write`
// call with T >= kP2PBulkF32MinTokens, hidden % 8 == 0, T * hidden * 4 <= slot_bytes on a state carrying the bulk channel (both
// `round_bf16` values) no longer runs the compute-kernel BAR-write vec8 kernel (one 4 B / element posted-write stream, ~3 ms for T = 8192,
// H = 2048): the EXACT F32 partial is copied by the copy engine into the peer's bulk region (gate -> peer copy -> post / wait ->
// `k_p2p_bulk_f32_hc_write` -> ack, the mode-2 / 3 flag words + counters, so it interleaves freely with every other bulk call) and h is
// 0-bit-diff vs the vec8 / vec8_chunked kernels (rank0 == rank1 bit-exact). The wire stays F32 (no quantization): callers that pass
// `wire_bf16 = true` keep the mode-3 INT8 / BF16 wire and are NOT affected. Never captured. Read once and cached; the test override wins.
bool p2p_bulk_attn_p19() noexcept;
void p2p_set_bulk_attn_p19_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
// Exact dispatch predicate (knob on, !wire_bf16, T >= kP2PBulkF32MinTokens, hidden % 8 == 0, bulk channel, stream eager + same device,
// payload fits `slot_bytes`). All inputs are identical on both ranks, so both ranks take the same decision.
bool p2p_hc_write_bulk_f32_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden,
                                     bool wire_bf16) noexcept;

// MAGNETO_Q4_P2P_SPIN_SLEEP (default 0), applies to EVERY flag wait of every kernel here (main and 1wg channel):
// 0 = back-to-back relaxed SYSTEM polls (minimal wake latency), anything else = `s_sleep(1)` (~64 clk) after every
// failed poll (the pre-P15-W4 behaviour). `spin_limit` counts failed polls identically in both modes. Read once and
// cached; the test override wins. Passed to the kernels as an argument at launch (graphs keep the capture-time value).
uint32_t p2p_spin_sleep() noexcept;
// Test hook: -1 = env / default, 0 = no sleep, any other value = s_sleep(1).
void p2p_set_spin_sleep_override_for_test(int mode) noexcept;

// MAGNETO_Q4_P2P_PREFILL_MODE ([P16-W8] default 3; unset or empty -> 3): "1" = chunked wbf16 kernel, "2" = copy-engine BF16 bulk
// channel, "3" = copy-engine INT8 bulk channel, "4" = C-chunk pipelined copy-engine INT8 channel (C = p2p_pipe_chunks()), "5" =
// [P16-W9] direct BAR1 INT8 posted-write fused single-kernel main-channel AllReduce (opt-in, see HARD RULES), "0" or any unrecognized
// value = legacy wbf16 kernel. Read once and cached; the test override wins. Returns 0..5 (the REQUESTED mode: the state /
// T / capture / hidden fallbacks are in `p2p_hc_write_prefill_mode` and at launch). Also read by `p2p_allreduce_create`:
// states created while the requested mode is >= 2 allocate the bulk buffers + the pipe events; states created while it is
// 0 or 1 skip them (and later resolve modes 2 / 3 / 4 / 5 -> 1).
int p2p_prefill_mode() noexcept;
// Test hook: -1 = env / default (3), 0 / 1 / 2 / 3 / 4 / 5 = that mode, any value >= 6 = 5.
void p2p_set_prefill_mode_override_for_test(int mode) noexcept;
// The mode `launch_p2p_allreduce_hc_write` really takes for one call: 0 unless (wire_bf16 && num_tokens >=
// kP2PPrefillMinTokens && !capturing); else the requested mode with the fallbacks 2 / 3 / 4 / 5 -> 1 (no symmetric bulk
// buffers), 4 -> 3 (no symmetric pipe: `pipe_connected`) and 1 -> 0 (no chunk-flag bank). Modes 3 / 4 / 5 additionally demote
// AT LAUNCH (not visible here): hidden % 64 != 0 -> mode 2; mode 4 with T < C (C = p2p_pipe_chunks()) or a chunk that does
// not fit its quarters of the bulk slot -> mode 3.
// `capturing` = the launch stream is under HipGraph capture.
int p2p_hc_write_prefill_mode(const P2PAllReduceState& s, uint32_t num_tokens, bool wire_bf16, bool capturing) noexcept;

// MAGNETO_Q4_P2P_PIPE_CHUNKS ([P16-W7] default 2): the chunk count C of a mode-4 prefill call. "4" -> 4, anything else /
// unset / empty -> 2. Read on the host at LAUNCH time, once per call (both ranks MUST use the same value for a given call;
// different calls may differ freely: the per-quarter acks keep C = 2 <-> C = 4 switching race-free). Read once and cached; the
// test override wins. Returns 2 or 4 (<= kP2PChunks).
uint32_t p2p_pipe_chunks() noexcept;
// Test hook: -1 = env / default (2), 4 = 4, any other value >= 0 = 2.
void p2p_set_pipe_chunks_override_for_test(int c) noexcept;

// MAGNETO_Q4_P2P_BULK_OPT ([P16-W9] default 0; unset, empty or anything but "1" -> 0): "1" = the fused turbo path (gate fused into the
// INT8 pack, ack fused into the reduce kernel; see HARD RULES, mode 3), otherwise the legacy mode-3 launch sequence (gate / ack as
// separate 1-thread kernels, per-vector reduce kernel). [P16-W8] had it default-on. Both settings produce 0-bit-diff h and use the same
// wire protocol, so ranks / calls may differ. Read on the host once per call (eager only); read once and cached; the test override wins.
bool p2p_bulk_opt() noexcept;
// Test hook: -1 = env / default (off), 0 = off, any other value = on.
void p2p_set_bulk_opt_override_for_test(int mode) noexcept;

// [P17-W2] MAGNETO_Q4_P2P_SDMA_BULK_P17 (opt-in default 0; "1" enables):
// `launch_p2p_allreduce_bulk_i8_out` takes the P17-W1 SDMA side-stream transport (`enqueue_sdma_exchange`): the INT8 blob is copied by the
// state's PRIVATE copy stream (zero-CU SDMA, same-device events only, never a cross-device event) which also posts the data flag; the
// launch stream runs pack, gate, ONE sleeping wait wave + copy_done_ev, then the reduce kernel with the ack / counter advance fused
// in (so the copy stream's last reads of `seq` / `local_send` precede the advance). States without the pipe, or a launch stream that
// IS the copy stream, run the mode-3 in-stream copy instead (still with the fused ack). Same flag words / values / counters =>
// y_out 0-bit-diff vs every other sequence and per-call interoperable with a peer on any of them. Takes precedence over BULK_OPT.
// Read once per call (eager only; the call is never captured); cached; the test override wins.
bool p2p_sdma_bulk_p17() noexcept;
// Test hook: -1 = env / default (off), 0 = off, any other value = on.
void p2p_set_sdma_bulk_p17_override_for_test(int mode) noexcept;

// [P16-W15] MAGNETO_Q4_P2P_DEFER_PREFILL_W15 (default 1; "0" disables): gates `p2p_bulk_i8_out_supported`, i.e. whether a TP=2
// prefill reduce may run the INT8 AllReduce into y_out now and defer the residual hc_write into the next (fused) collapse. Read
// once and cached; the test override wins.
bool p2p_defer_prefill_w15() noexcept;
// Test hook: -1 = env / default (on), 0 = off, any other value = on.
void p2p_set_defer_prefill_w15_override_for_test(int mode) noexcept;

// MAGNETO_Q4_P2P_1WG_PREFETCH ([P16-W5] default 0 = off; "1" opts in): while thread 0 polls the peer flag in
// `k_p2p_allreduce_hc_write_norm_1wg`, waves 1..7 prefetch h[t, owned streams, tid] and norm_w into registers (0-bit-diff).
// Read once and cached; the test override wins. Passed to the kernel as an argument (graphs keep the capture-time value).
bool p2p_1wg_prefetch() noexcept;
// Test hook: -1 = env / default (off), 0 = off, any other value = on.
void p2p_set_1wg_prefetch_override_for_test(int mode) noexcept;

// ---- [P20-W4] -------------------------------------------------------------------------------------------------------------------
// MAGNETO_Q4_P2P_1WG_WIDE_P20 (default 1; "0" disables = the exact pre-P20 1wg kernels): every NON-shard 1wg dispatch whose legacy
// geometry is G = 1 or 2 indices per token (mode 1, mode 2 incl. its 1 WG / token fallback above kP2P1wg2MaxTokens, mode 4 above
// kP2P1wg4MaxTokens) runs `k_p2p_allreduce_hc_write_norm_1wg_wide<.., G>` instead: grid = T blocks x kP2P1wgWideThreads (512).
//   - Wire bytes: ONE push of y_local[t, :] per token (the legacy G = 2 kernel pushes the full token from EACH of its 2 WGs = 2x), spread
//     over both halves (F32: 1 uint4 / thread; BF16: 1 uint4 / thread of the half that owns that quarter, 16 B coalesced posted writes).
//   - Channel accounting is the legacy one, index for index: the block of token t owns 1wg channel indices [G t, G t + G): it pushes
//     into data region G t, posts EVERY peer flag G t + j with its own epoch seq1wg[G t + j] + 1 (parity of that epoch), advances every
//     seq1wg[G t + j], and its thread 0 waits for every local flag G t + j (each index keeps the one-block parity protocol; region
//     G t + 1 is simply not used). So seq1wg words, flag banks, `p2p_hc_write_norm_1wg_{,effective_}blocks_per_token` and
//     `p2p_hc_write_norm_uses_1wg` are UNCHANGED, and wide / legacy 1wg / shard / main-channel calls interleave freely on a live state.
//   - Numerics: half h runs the mode-2 sub-WG h verbatim (thread ltid = tid & 255 owns elements 8 ltid .. 8 ltid + 7; per stream an
//     fmaf chain over hs[256 k + ltid], k ascending; wave32 xor butterfly; the 8 wave sums of the half added ascending) -> h' / hn are
//     0-bit-diff vs the legacy G = 1 / 2 / 4 kernels, the multi-block fused kernel and k_hc_norm_w32_x, and the per-token reduction
//     tree is independent of T (T = 1 x 8 calls == one T = 8 call, bit for bit).
// Shard calls (mode 2 + MAGNETO_Q4_P2P_1WG_SHARD_P18) and G = 4 calls keep their kernels. Both ranks must agree (same process env).
// Read once and cached; the test override wins. The choice is baked into a captured graph (kernel node).
bool p2p_1wg_wide_p20() noexcept;
void p2p_set_1wg_wide_p20_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
// Exact dispatch decision of launch_p2p_allreduce_hc_write_norm(s, T): true iff it launches the wide kernel.
bool p2p_hc_write_norm_uses_1wg_wide(const P2PAllReduceState& s, uint32_t num_tokens) noexcept;

// ---- [P29] -------------------------------------------------------------------------------------------------------------------
// MAGNETO_Q4_P2P_1WG_OPT_P29 (default 1; exactly "0" = the legacy shard kernel `k_p2p_allreduce_hc_write_norm_1wg<R, W, 2, true>`):
// every [P18-W4] 1wg SHARD dispatch of `launch_p2p_allreduce_hc_write_norm` (1wg mode 2 + MAGNETO_Q4_P2P_1WG_SHARD_P18, T = 1..16,
// 2 WGs / token x 256 threads, H = 2048, hc = 4; the [P25] kernel keeps precedence when it is selected) runs
// `k_p2p_allreduce_hc_write_norm_1wg_shard_p29` instead: 2 workgroup barriers instead of 4.
//   - Protocol: the legacy shard protocol byte for byte (same sub-channel: shard data slots / flag bank 5 / seq line kP2PCtrlSeq1wgShardOffset,
//     same pushed half / flag index / epoch / parity / seq advance, SYSTEM release before the signal, SYSTEM acquire after the wait,
//     the [P23] trailing warm-up blocks, done_buf zeroing). P29 and legacy shard calls therefore interleave freely on a live state.
//   - Waits: every wave polls both flags {2 t, 2 t + 1} itself (relaxed SYSTEM loads, the p2p_spin_flag spin_limit / spin_sleep
//     semantics) and issues its own SYSTEM acquire -- no thread-0-only poll + LDS publish barrier. A bounded-spin timeout of any
//     wave sets the error word and the whole block skips its h / hn stores (as legacy: h / hn untouched).
//   - Numerics: per stream the k_rmsnorm<256> / k_hc_norm_w32_x sum-of-squares order (fmaf chain of virtual thread v over elements
//     256 k + v, k ascending; wave32 xor 1..16 butterfly; the 8 wave sums added ascending) is reproduced with a thread -> 16 B vector
//     PERMUTATION (wave w owns exactly the 256 elements of virtual wave w) so the transpose is wave-private (no s_barrier); the
//     element-wise expressions (fixed rank order x_rank0 + x_rank1, hc_update_bf16x8, the hn expression) are the legacy ones.
//     => h' / hn 0-bit-diff vs the legacy shard kernel (and vs every other 1wg / multi-block kernel), rank0 == rank1 bit-exact.
// NOTE: MAGNETO_Q4_P2P_1WG_SHARD_P18 is opt-in (pruned to "=1" in [P18]), so with the shipped defaults no production dispatch reaches
// the shard kernel and this knob changes nothing until SHARD_P18 is enabled. Both ranks must use the same value (same process env).
// Read once and cached; the test override wins; the choice is baked into a captured graph (kernel node).
// Launch counter: host enqueues of the P29 kernel (a captured graph counts once, replays never).
bool     p2p_1wg_opt_p29_enabled() noexcept;
void     p2p_set_1wg_opt_p29_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      p2p_get_1wg_opt_p29_override_for_test() noexcept;           // -1 / 0 / 1
uint64_t p2p_1wg_opt_p29_launches_for_test() noexcept;
void     p2p_reset_1wg_opt_p29_launches_for_test() noexcept;
// Exact dispatch decision of launch_p2p_allreduce_hc_write_norm(s, T): true iff it launches the P29 shard kernel.
bool     p2p_hc_write_norm_uses_1wg_opt_p29(const P2PAllReduceState& s, uint32_t num_tokens) noexcept;

// ---- [P29-W2] -------------------------------------------------------------------------------------------------------------------
// MAGNETO_Q4_P2P_1WG_G1_P29W2 (opt-in default 0 after P29-W2 A/B; exactly "1" enables; 0 = legacy NON-shard kernels `k_p2p_allreduce_hc_write_norm_1wg<R, W, G, false>`,
// G = 1 | 2): every NON-shard 1wg dispatch of `launch_p2p_allreduce_hc_write_norm` with G = 1 or 2 workgroups per token -- the
// production TP = 2 decode / verify slot with the shipped defaults (MAGNETO_P2P_HC_NORM_P25, MAGNETO_Q4_P2P_1WG_WIDE_P20 and
// MAGNETO_Q4_P2P_1WG_SHARD_P18 are opt-in): 1wg mode 2 at T = 1..4 (G = 2: plain decode R = 1) and T = 5..16 (G = 1: DFlash2 R = 8
// verify), every mode-1 T and mode 4 above kP2P1wg4MaxTokens -- runs `k_p2p_allreduce_hc_write_norm_1wg_opt_p29w2<R, W, G>` instead:
// 2 workgroup barriers instead of 4 (the [P29] shard recipe applied to the non-shard kernel).
//   - Protocol: the legacy non-shard protocol byte for byte (same 1wg channel: recv tail data region i / flags bank 1 flag i / seq1wg[i],
//     the same full-token push with the same thread -> 16 B store mapping, epoch / parity / seq advance, SYSTEM release before the
//     signal, SYSTEM acquire after the wait, the [P23] trailing warm-up blocks, done_buf zeroing). P29W2 and legacy (and wide / mode-4 /
//     shard / main-channel) calls therefore interleave freely on a live state, and a P29W2 rank interoperates with a legacy rank.
//   - Waits: every wave polls its block's flag itself (relaxed SYSTEM loads, p2p_spin_flag spin_limit / spin_sleep semantics) and
//     issues its own SYSTEM acquire -- no thread-0-only poll + LDS publish barrier. A bounded-spin timeout of any wave sets the error
//     word and the whole block skips its h / hn stores (as legacy: h / hn untouched; done_buf zeroed and seq1wg advanced as legacy).
//   - Numerics: the k_rmsnorm<256> / k_hc_norm_w32_x per-stream sum-of-squares order is reproduced with the [P29] thread -> 16 B vector
//     PERMUTATION (wave w owns exactly the 256 elements of virtual wave w -> wave-private transpose, no s_barrier); the element-wise
//     expressions (fixed rank order x_rank0 + x_rank1 [+ 1x BF16 RNE], hc_update_bf16x8, the hn expression) are the legacy ones.
//     => h' / hn 0-bit-diff vs legacy (G = 1 and G = 2), rank0 == rank1 bit-exact, rows_exact.
// Precedence: [P25] (opt-in) > WIDE_P20 (opt-in) > SHARD_P18 (+ [P29]) > P29W2 > legacy. G = 4 (mode 4, T <= kP2P1wg4MaxTokens) keeps the
// legacy kernel. Both ranks should use the same value (same process env; mixing is protocol-safe). Read once and cached; the test
// override wins; the choice is baked into a captured graph (kernel node). Launch counter: host enqueues of the P29W2 kernel (a
// captured graph counts once, replays never); enqueues with [P23] warm-up blocks also bump p2p_dec_mhc_p2p_p23_warm_launches_for_test.
bool     p2p_1wg_g1_p29w2_enabled() noexcept;
void     set_p2p_1wg_g1_p29w2_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      get_p2p_1wg_g1_p29w2_override_for_test() noexcept;           // -1 / 0 / 1
uint64_t p2p_1wg_g1_p29w2_launches_for_test() noexcept;
void     reset_p2p_1wg_g1_p29w2_launches_for_test() noexcept;
// Exact dispatch decision of launch_p2p_allreduce_hc_write_norm(s, T): true iff it launches the P29W2 non-shard kernel.
bool     p2p_hc_write_norm_uses_1wg_g1_p29w2(const P2PAllReduceState& s, uint32_t num_tokens) noexcept;

// ---- [P32] -------------------------------------------------------------------------------------------------------------------
// MAGNETO_Q4_P2P_VEC8_FAST_P32 (default 1; exactly "0" disables). Removes the main-channel `k_p2p_allreduce_hc_write_vec8` launches of
// F32-wire `launch_p2p_allreduce_hc_write` calls (all results 0-bit-diff vs vec8, rank0 == rank1):
//   * eager (not capturing), hidden % 8 == 0, T >= kP2PVec8ChunkMinTokens (64) calls that would run vec8 now take the pipelined
//     copy-engine BulkF32 route (T >= 256 and the symmetric bulk channel + payload <= slot, i.e. `p2p_hc_write_bulk_f32_supported`
//     with a 256-token floor) or else the Vec8Chunked route (chunk channel present);
//   * 1 <= T <= kP2P1wgMaxTokens, hidden == 2048, hc == 4 (captured or eager: the decision never reads the capture status) calls on a
//     multi-block state run `k_p2p_allreduce_hc_write_1wg_p32` (route Vec8FastP32): grid = T workgroups x 256 threads, workgroup t
//     pushes / waits for / reduces token t only. LOCKSTEP: it runs the MAIN-channel epoch / parity protocol of vec8 -- every one of
//     the state's `num_blocks` seq words advances on every call (workgroup t owns indices t, t + T, t + 2T, ... < num_blocks and
//     posts their peer flags / advances their seq words, one thread per index; only index t carries data = token t at byte
//     t * hidden * 4 of the parity slot) -- so it interleaves freely with vec8 / chunked / wbf16 / norm calls on a live state.
//     Numerics: the vec8 expressions on the same elements (p2p_reduce8_f32, hc_update_bf16x8) -> 0-bit-diff. PRIV = 0, VSP = 0, SSP = 0,
//     LDS-only barriers, no extra global_inv (one SYSTEM acquire per wave, as vec8).
// The knob YIELDS (default on only) while a legacy route test override is pinned (vec8_chunk / bulk_attn_p19 / 8k_bulk_p20 / prefill
// mode / bulk_opt / sdma_bulk / pf_bulk_all_p31 / pipe_chunks), so the pre-P32 route suites keep their exact routes; the test override
// (1 = forced on, 0 = off, -1 = env / default) always wins. Read once and cached. Both ranks must agree (same process env).
// MAGNETO_Q4_P2P_ROUTE_LOG_P20=1 (exactly "1") additionally logs, once per distinct (T, wire_bf16, recurrent, capturing, route), every
// call that still reaches Vec8 / Vec8FastP32 (host-side diagnostic, nothing enqueued).
// Counters: `launches` = host enqueues of the 1wg_p32 kernel (a captured graph counts once, replays never); `reroutes` = host
// launches that took the BulkF32 / Vec8Chunked route instead of vec8 because of this knob.
bool     p2p_vec8_fast_p32() noexcept;  // knob value (override / env); route decisions also apply the yield rule above
void     p2p_set_vec8_fast_p32_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      p2p_get_vec8_fast_p32_override_for_test() noexcept;           // -1 / 0 / 1
uint64_t p2p_vec8_fast_p32_launches_for_test() noexcept;
void     p2p_reset_vec8_fast_p32_launches_for_test() noexcept;
uint64_t p2p_vec8_fast_p32_reroutes_for_test() noexcept;
void     p2p_reset_vec8_fast_p32_reroutes_for_test() noexcept;

// MAGNETO_Q4_P2P_1WG_OPT_P32 (opt-in default 0 after P32 Slot 1 showed +2.7 us regression on legacy `k_p2p_allreduce_hc_write_norm_1wg<R, W, G>`; only "1" enables): every NON-shard
// 1wg dispatch of `launch_p2p_allreduce_hc_write_norm` that would launch that legacy kernel (not P25 / wide / shard / P29 / P29W2 / mwg)
// runs its [P32] instantiation instead: the same kernel body and wire protocol (same 1wg channel region / flag / seq1wg index ->
// interleaves freely with every other 1wg call, and a P32 rank interoperates with a legacy rank), but waves 1..7 ALWAYS prefetch h,
// norm_w, `inj` and (F32 wire) the local partial before the LDS barrier that waits for wave 0's flag poll, so only the peer's recv
// loads follow the acquire. Same LDS-only barriers, PRIV = 0, h' / hn 0-bit-diff vs legacy. Read once and cached; the test override wins.
// Launch counter: host enqueues of the P32 instantiation (a captured graph counts once).
bool     p2p_1wg_opt_p32_enabled() noexcept;
void     p2p_set_1wg_opt_p32_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on (stored as 1)
int      p2p_get_1wg_opt_p32_override_for_test() noexcept;           // -1 / 0 / 1
uint64_t p2p_1wg_opt_p32_launches_for_test() noexcept;
void     p2p_reset_1wg_opt_p32_launches_for_test() noexcept;

// MAGNETO_Q4_P2P_8K_BULK_P20 (default 1; "0" disables = the exact pre-P20 F32-wire dispatch): an EAGER F32-wire
// `launch_p2p_allreduce_hc_write` call with hidden % 8 == 0 and T >= kP2PBulkF32MinTokens that the [P19-W2] copy-engine route
// (`p2p_hc_write_bulk_f32_supported`) REJECTS although MAGNETO_Q4_P2P_BULK_ATTN_P19 is on (i.e. the state has no symmetric bulk channel
// -- e.g. a silently failed bulk allocation -- or the payload exceeds the bulk slot) runs the chunked vec8 kernel (main channel, one
// epoch, flag bank 2; h 0-bit-diff vs vec8) instead of the single-slice 4 B / element BAR-push vec8 kernel, whatever
// MAGNETO_Q4_P2P_VEC8_CHUNK_P18 says. An explicit BULK_ATTN_P19 = 0 keeps the single-slice reference (no change). Never under capture.
// Independently of the knob, the first F32-wire call of a process (per reason) with T >= kP2PBulkF32MinTokens that ends on a vec8
// kernel prints ONE stderr line naming why the bulk route was not taken (MAGNETO_Q4_P2P_ROUTE_LOG_P20=0 silences it). Read once and
// cached; the test override wins.
bool p2p_8k_bulk_p20() noexcept;
void p2p_set_8k_bulk_p20_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on

// The kernel path `launch_p2p_allreduce_hc_write(stream, s, a)` takes for this call (a pure function of the knobs, the args, the
// symmetric state and the stream's capture status -- the launch itself dispatches through it). `None` = num_tokens == 0 (no-op).
// Modes 3 / 4 / 5 are reported as requested (their launch-time demotions inside the bulk pipeline are not visible here, except the
// hidden / slot checks that pick BulkBf16 / Wbf16, which are). Argument validation is NOT performed (an invalid call still errors).
enum class P2PHcWriteRoute : uint8_t {
    None = 0,      // num_tokens == 0
    Scalar,        // k_p2p_allreduce_hc_write          (F32 wire, hidden % 8 != 0)
    Vec8,          // k_p2p_allreduce_hc_write_vec8     (F32 wire, single slice, main channel)
    Vec8Chunked,   // k_p2p_allreduce_hc_write_vec8_chunked ([P18-W4] knob, or the [P20-W4] 8K fallback)
    BulkF32,       // [P19-W2] copy-engine exact F32 (bulk channel)
    Wbf16,         // k_p2p_allreduce_hc_write_wbf16    (BF16 wire, main channel; prefill mode 0)
    Wbf16Chunked,  // prefill mode 1
    BulkBf16,      // prefill mode 2 (and the mode 3 / 4 / 5 demotions to it)
    BulkI8,        // prefill mode 3
    BulkPipeI8,    // prefill mode 4
    Wi8,           // prefill mode 5
    BulkPipeP31,   // [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_P31: 4-chunk pipelined copy-engine hc_write (F32 / BF16 / INT8 wire, see below)
    Vec8FastP32,   // [P32] k_p2p_allreduce_hc_write_1wg_p32 (F32 wire, T = 1..16, H = 2048, hc = 4, main channel, 1 WG / token)
};
P2PHcWriteRoute p2p_hc_write_route(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a) noexcept;
const char*     p2p_hc_write_route_name(P2PHcWriteRoute r) noexcept;

// ---- [P21] MAGNETO_Q4_P2P_PIPE_MHC_P21: 4-chunk pipelined INT8 bulk AllReduce into y_out + per-chunk consumer (eager prefill) -----
// MAGNETO_Q4_P2P_PIPE_MHC_P21 (default 1; "0" disables): a TP = 2 prefill reduce that would run `launch_p2p_allreduce_bulk_i8_out` and
// then hand y_out to a token-independent consumer (the deferred hc_write + Class F mHC collapse, `launch_hc_write_read_f_tokens_p21`)
// may instead split the T tokens into kP2PPipeMhcChunks = 4 contiguous chunks of T / 4 tokens and overlap the zero-CU SDMA transfer
// of chunk q + 1.. with the reduce + consumer of chunk q on the launch stream.
//   Values: the wire blob of every chunk is the mode-3 INT8 blob of its tokens (same 64-element quantization groups -- hidden % 64 ==
//   0, so a group never straddles a token, and chunks start on token boundaries -- same `q8_quant8` code), and the per-chunk reduce
//   is the `launch_p2p_allreduce_bulk_i8_out` expression verbatim (y = (r0 ? a : b) + (r0 ? b : a), 1x BF16 RNE when round_bf16), so
//   y_out is 0-bit-diff vs the unpipelined call on BOTH ranks (and rank0 == rank1 bit-exact).
//   Transport: the [P16-W7] mode-4 PIPE channel of the state, unchanged (no new VRAM, no new flag words): the bulk region /
//   `local_send` quarters (chunk q <-> quarter q, qstride = (slot_bytes / 4) & ~255), the pipe flag bank (DATA word q, ACK word of
//   quarter q), the pipe call counter, the per-chunk arrival counters, the state's PRIVATE `copy_stream` and its SAME-DEVICE events
//   pack_ev[q] / copy_done_ev (never a cross-device event, never inside a HipGraph). So it interleaves freely, per call, with mode-4
//   hc_write calls, the mode-3 / bulk_i8_out / wht6 / row-exchange bulk calls (the cross-mode guards: every pipe gate waits for the
//   peer's mode-2 / 3 ack, every mode-2 / 3 gate for the peer's ack of all 4 pipe quarters) and every main-channel / 1wg call.
//   Enqueue order of one call (rank-symmetric, deadlock-free for ANY host enqueue order of the two ranks, incl. loopback):
//     prepare : `stream`: gated INT8 pack(q) + record pack_ev[q], q = 0..3 (ALL four before any wait kernel; the gate of pack(q) = one
//               thread of block 0 waits for the peer's ack of quarter q of the previous pipe call + its mode-2 / 3 ack);
//               `copy_stream`: per q wait pack_ev[q] -> SDMA copy of chunk q into the peer's quarter q -> 1-thread post DATA[q] = n;
//               then record copy_done_ev. The copy stream never spins.
//     chunk_reduce(q), q = 0..3 in order: `stream`: ONE 1-wave wait for DATA[q] >= n, [q == 3: wait copy_done_ev], the reduce of chunk
//               q into y_out rows [q T / 4, (q + 1) T / 4) whose LAST-arriving block posts ACK[quarter q] = n to the peer (and on q == 3
//               advances the pipe counter to n). No relay spin: the kernel ends as soon as its own chunk is reduced, so the caller's
//               consumer of chunk q runs on `stream` while chunks q + 1.. are still in flight on the copy engines.
//     finish  : enqueues any chunk the caller did not reduce (so an early-exiting caller never desynchronizes the channel), then closes
//               the handle. The counter / ack invariants after finish are exactly those of a mode-4 call (n = counter, every quarter
//               acked with n), so pipelined and non-pipelined calls may alternate on one state with no reset.
//   Deadlock-freedom: pack(q, n) waits only for peer acks of call n - 1 (posted by the peer's chunk reduces of call n - 1, which need
//   only OUR DATA of call n - 1, posted by our copy stream behind our pack events of call n - 1); the waits on `stream` depend only on
//   the peer's copy stream, which depends only on the peer's (already recorded) pack events. Only one wave per GPU ever spins.
//   Eligibility (`p2p_bulk_i8_pipe_supported`): knob on, T >= kP2PPipeMhcMinTokens, T % 4 == 0, `p2p_bulk_i8_out_supported`
//   (W15 knob, INT8 prefill mode, eager, bulk channel, hidden % 64 == 0, blob <= slot), the symmetric pipe (`pipe_connected`), `stream`
//   != the copy stream, and every chunk blob fits its quarter. Every input is identical on both ranks: decide BEFORE enqueuing.
inline constexpr uint32_t kP2PPipeMhcChunks    = kP2PChunks;  // 4 (fixed: independent of MAGNETO_Q4_P2P_PIPE_CHUNKS)
inline constexpr uint32_t kP2PPipeMhcMinTokens = 8192;        // T / 4 >= 2048: INT8 8K/16K saturation; skips 4K and FITQ 2048
// [Q4-W10] MAGNETO_Q4_W10_P2P_PIPE_4K=1 (opt-in, default off: P21 raised the threshold 1024 -> 8192) lowers it to 4096.
inline constexpr uint32_t kP2PPipeMhcMinTokens4K = 4096;
uint32_t p2p_pipe_mhc_min_tokens() noexcept;                    // the threshold in effect
void     set_p2p_pipe_mhc_4k_override(int mode) noexcept;       // -1 = env / default (off), 0 = off, other = on

bool     p2p_pipe_mhc_p21_enabled() noexcept;
void     set_p2p_pipe_mhc_p21_override(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      get_p2p_pipe_mhc_p21_override() noexcept;
uint64_t get_p2p_pipe_mhc_p21_launches() noexcept;          // successful pipelined calls (prepare)
void     reset_p2p_pipe_mhc_p21_launches() noexcept;

bool p2p_bulk_i8_pipe_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden,
                                bool wire_bf16) noexcept;

// Host-side bookkeeping of ONE in-flight pipelined call (plain value, no device state; the device-side epoch lives in the state).
struct P2PBulkPipeHandle {
    const P2PAllReduceState*          state      = nullptr;
    void*                             stream     = nullptr;  // launch stream native handle (chunk_reduce / finish: same stream)
    void*                             y_out      = nullptr;  // y_out base [num_tokens, hidden] BF16 (round_bf16) / F32
    uint32_t                          num_tokens = 0;
    uint32_t                          hidden     = 0;
    uint32_t                          chunks     = 0;        // kP2PPipeMhcChunks while active
    uint32_t                          next       = 0;        // the next chunk chunk_reduce accepts (in order 0..chunks - 1)
    bool                              round_bf16 = false;
    bool                              active     = false;
    std::array<uint32_t, kP2PChunks>  tok_off{};             // chunk q = tokens [tok_off[q], tok_off[q] + tok_cnt[q])
    std::array<uint32_t, kP2PChunks>  tok_cnt{};
};

// Same argument contract as `launch_p2p_allreduce_bulk_i8_out` (F32 input, y_out BF16 / F32, y_out may alias input exactly when F32).
// Unsupported (nothing enqueued, handle inactive) unless p2p_bulk_i8_pipe_supported(stream, s, T, hidden, true).
Status launch_p2p_bulk_i8_pipe_prepare(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& args,
                                       P2PBulkPipeHandle* handle);
// Reduce chunk q (== handle.next) into its y_out rows; afterwards those rows are final on `stream` (the consumer may run).
Status launch_p2p_bulk_i8_pipe_chunk_reduce(HipStream& stream, const P2PAllReduceState& s, P2PBulkPipeHandle& handle, uint32_t q);
// Reduces every chunk not reduced yet (in order), then closes the handle. Ok on an inactive handle (no-op).
Status launch_p2p_bulk_i8_pipe_finish(HipStream& stream, const P2PAllReduceState& s, P2PBulkPipeHandle& handle);

// Convenience: the pipelined AllReduce with `body(chunk, tok_offset, tok_count) -> Status` enqueued on `stream` right after each chunk
// reduce (e.g. launch_hc_write_read_f_tokens_p21 over the full-T views). When the pipe is not eligible it runs the unpipelined
// `launch_p2p_allreduce_bulk_i8_out` + ONE body(0, 0, T) (same values). A body error stops further bodies but every remaining chunk
// is still reduced / acked (the channel stays in sync); the first error is returned.
template <class Body>
Status launch_p2p_bulk_i8_out_pipe(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceBulkOutArgs& args, Body&& body) {
    if (!p2p_bulk_i8_pipe_supported(stream, s, args.num_tokens, args.hidden, /*wire_bf16=*/true)) {
        if (Status st = launch_p2p_allreduce_bulk_i8_out(stream, s, args); !st.ok()) return st;
        if (args.num_tokens == 0u) return Status::Ok();
        return body(0u, 0u, args.num_tokens);
    }
    P2PBulkPipeHandle h;
    if (Status st = launch_p2p_bulk_i8_pipe_prepare(stream, s, args, &h); !st.ok()) return st;
    Status first = Status::Ok();
    for (uint32_t q = 0; q < h.chunks; ++q) {
        Status sr = launch_p2p_bulk_i8_pipe_chunk_reduce(stream, s, h, q);
        if (!sr.ok()) {
            first = sr;
            break;
        }
        if (first.ok()) {
            Status sb = body(q, h.tok_off[q], h.tok_cnt[q]);
            if (!sb.ok()) first = sb;
        }
    }
    Status sf = launch_p2p_bulk_i8_pipe_finish(stream, s, h);
    return first.ok() ? sf : first;
}

// ---- [P30] MAGNETO_Q4_P2P_SDMA_PULL_P30: lossless ZERO-CU PULL SDMA AllReduce (2-slice pipelined, eager prefill only) ------------
// MAGNETO_Q4_P2P_SDMA_PULL_P30 (default 1; exactly "0" disables; env read ONCE, the test override wins). Like the WHT6 knob it is a
// MODEL-PATH knob: `p2p_pull_sdma_p30_supported` includes it, the launch functions return Unsupported (nothing enqueued) when it is
// false, and no existing launch function changes behaviour.
//
// Values (LOSSLESS: no WHT6 / INT8 / BF16 re-quantization of the partials on the wire): the PEER's partial is pulled byte for byte
// and both ranks compute
//     y = f32(x_rank0) + f32(x_rank1)        (one IEEE F32 add in the FIXED rank order: rank 0's operand first, on BOTH ranks)
//     y_out = out_bf16 ? bf16_rne(y) : y     (one RNE)
// so y_out is bit-identical on both ranks and bit-identical to the host reference sum of the two partials (BF16 or F32 input).
//
// Transport (no new VRAM: the caller owns every byte): the copy engine of THIS device reads the PEER's partial `peer_input` directly
// (P2P read, `copy_peer_async(peer_input -> landing)`) on the state's PRIVATE non-blocking copy stream. No pack kernel, no bulk region,
// no ack-gated region reuse: the only shared resources are the two flag words of bank 6 (kP2PPullFlagsOffsetU64: READY, ACK; written
// only by the peer) and the pull call counter (ctrl + kP2PCtrlPullP30Offset, n = counter + 1). Sequence of call n on rank r
// (`hs` = the caller's stream, `cs` = the state's copy stream):
//   hs : K_ready  (1 thread)  SYSTEM release fence, peer.READY = n            ("my partial is complete in VRAM")
//   hs : K_wait   (1 wave)    wait own READY >= n (s_sleep between polls)   ("the peer's partial is complete")
//   hs : record pack_ev[0]
//   cs : wait pack_ev[0] (SAME-device event) -> copy slice 0 -> record pack_ev[1] -> copy slice 1
//        -> K_ack (1 thread) peer.ACK = n (RELEASE, SYSTEM: "I finished reading your partial") -> record copy_done_ev
//   hs : wait pack_ev[1] -> reduce slice 0 [-> caller body(0)]            (overlaps the SDMA copy of slice 1)
//   hs : wait copy_done_ev -> reduce slice 1 [-> caller body(1)]
//   hs : K_fin    (1 wave)    wait own ACK >= n (the peer finished reading OUR partial), counter = n
// The copy stream NEVER spins on the peer (same-device event waits, copies and one posted store only). Every wait sits on `hs` and
// depends only on the peer's K_ready (posted first, unconditionally) or on the peer's cs, which depends only on the peer's own
// K_wait -> our K_ready: no wait cycle for ANY host enqueue order of the two ranks (also loopback, peer == self, one stream).
// After K_fin returns, `input` may be overwritten by later work on `hs`. Repeated / interleaved calls: call n + 1's K_ready is
// stream-ordered after call n's K_fin; bank 6 / the pull counter are touched by nothing else, so pull calls interleave freely with
// every main-channel / 1wg / bulk / pipe / WHT6 / row-exchange call on the same state.
// Eager only (never inside a HipGraph capture: copies + events), `stream` != the state's copy stream, the state must carry its
// private copy stream + same-device events (`pipe_connected`). Both ranks must issue the same sequence of pull calls (same T /
// hidden / dtypes); a spin timeout (spin_limit) sets the state's error word, skips the reduce and still advances the counter.
struct P2PPullSdmaArgs {
    DeviceView input;       // own partial [num_tokens * hidden] (in_dtype, 16 B aligned); must stay unmodified until the call ended
                            // on `stream` (the PEER reads it until its ACK, which K_fin waits for)
    DeviceView peer_input;  // the PEER rank's partial of the same call (same shape / dtype; P2P-readable from this device;
                            // loopback: == input)
    DeviceView landing;     // own scratch (>= num_tokens * hidden * in_bytes, 16 B aligned) receiving the pulled peer partial.
                            // Null view => land in y_out (requires in_dtype BF16 == out_bf16 or F32 == !out_bf16: in-place reduce)
    DeviceView y_out;       // [num_tokens * hidden] BF16 (out_bf16) or F32, 16 B aligned; must NOT overlap input (the peer may
                            // still be reading input while we store y_out)
    uint32_t   num_tokens = 0;      // >= 1 (any T; two token slices: [0, ceil(T / 2)), [ceil(T / 2), T))
    uint32_t   hidden     = 0;      // non-zero multiple of 8 (16 B rows)
    P2PDType   in_dtype   = P2PDType::BF16;
    bool       out_bf16   = true;
};

inline constexpr uint32_t kP2PPullSlices = 2u;

bool     p2p_sdma_pull_p30_enabled() noexcept;
void     p2p_set_sdma_pull_p30_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
int      p2p_get_sdma_pull_p30_override_for_test() noexcept;
uint64_t p2p_sdma_pull_p30_launches_for_test() noexcept;              // successful pull calls (begin)
void     p2p_reset_sdma_pull_p30_launches_for_test() noexcept;

// Exact dispatch predicate (identical on both ranks: static knob, shapes, symmetric state, both eager). Decide with it BEFORE
// enqueuing anything of the call. Argument / overlap validation is done by the launch functions (InvalidArgument).
bool p2p_pull_sdma_p30_supported(HipStream& stream, const P2PAllReduceState& s, uint32_t num_tokens, uint32_t hidden) noexcept;

// Host-side bookkeeping of ONE in-flight pull call (plain value; the device-side epoch lives in the state's ctrl).
struct P2PPullSdmaHandle {
    const P2PAllReduceState*              state      = nullptr;
    void*                                 stream     = nullptr;
    const void*                           input      = nullptr;
    const void*                           landing    = nullptr;
    void*                                 y_out      = nullptr;
    uint32_t                              num_tokens = 0;
    uint32_t                              hidden     = 0;
    uint32_t                              next       = 0;  // next slice slice_reduce accepts (in order)
    bool                                  in_bf16    = true;
    bool                                  out_bf16   = true;
    bool                                  active     = false;
    std::array<uint32_t, kP2PPullSlices>  tok_off{};
    std::array<uint32_t, kP2PPullSlices>  tok_cnt{};
};

// K_ready, K_wait, and the whole copy-stream side of call n. Unsupported / InvalidArgument (nothing enqueued, handle inactive) on
// any rejected call.
Status launch_p2p_pull_sdma_p30_begin(HipStream& stream, const P2PAllReduceState& s, const P2PPullSdmaArgs& args,
                                      P2PPullSdmaHandle* handle);
// Reduce slice q (== handle.next) into its y_out rows; afterwards those rows are final on `stream` (a consumer may run).
Status launch_p2p_pull_sdma_p30_slice(HipStream& stream, const P2PAllReduceState& s, P2PPullSdmaHandle& handle, uint32_t q);
// Reduces every slice not reduced yet (in order), enqueues K_fin and closes the handle. Ok on an inactive handle (no-op).
Status launch_p2p_pull_sdma_p30_finish(HipStream& stream, const P2PAllReduceState& s, P2PPullSdmaHandle& handle);

// begin + both slices + finish.
Status launch_p2p_allreduce_pull_sdma_bf16_p30(HipStream& stream, const P2PAllReduceState& s, const P2PPullSdmaArgs& args);

// Convenience: the pull AllReduce with `body(slice, tok_offset, tok_count) -> Status` enqueued on `stream` right after each slice
// reduce (e.g. a token-independent consumer of y_out, which then overlaps the SDMA pull of slice 1). A body error stops further
// bodies, but the remaining slices are still reduced and K_fin is still enqueued (the channel stays in sync); the first error is
// returned. Unsupported calls return the begin error and run no body.
template <class Body>
Status launch_p2p_allreduce_pull_sdma_p30_pipe(HipStream& stream, const P2PAllReduceState& s, const P2PPullSdmaArgs& args,
                                               Body&& body) {
    P2PPullSdmaHandle h;
    if (Status st = launch_p2p_pull_sdma_p30_begin(stream, s, args, &h); !st.ok()) return st;
    Status first = Status::Ok();
    for (uint32_t q = 0; q < kP2PPullSlices; ++q) {
        Status sr = launch_p2p_pull_sdma_p30_slice(stream, s, h, q);
        if (!sr.ok()) {
            first = sr;
            break;
        }
        if (first.ok() && h.tok_cnt[q] != 0u) {
            Status sb = body(q, h.tok_off[q], h.tok_cnt[q]);
            if (!sb.ok()) first = sb;
        }
    }
    Status sf = launch_p2p_pull_sdma_p30_finish(stream, s, h);
    return first.ok() ? sf : first;
}

// ---- [P31] MAGNETO_Q4_PF_P2P_BULK_ALL_P31: 4-chunk pipelined copy-engine AllReduce + hc_write for EVERY eager prefill call ---------
// ROOT CAUSE this closes (read off `hc_write_route_impl`): the ONLY pipelined hc_write channel (mode 4, `launch_hc_write_bulk_pipe`)
// is reachable only through `p2p_hc_write_prefill_mode`, which returns 0 for every F32-wire call (`wire_bf16 == false`) and which the
// shipped default resolves to the UNPIPELINED mode 3 (BulkI8) for BF16-wire calls. F32-wire calls fall through to BulkF32 (copy engine,
// serial gate -> copy -> wait -> reduce -> ack; T >= kP2PBulkF32MinTokens and a bulk channel only), else to Vec8Chunked (gated by TWO
// knobs that are both pruned to opt-in: MAGNETO_Q4_P2P_VEC8_CHUNK_P18 / MAGNETO_Q4_P2P_8K_BULK_P20), else to the single-slice
// `k_p2p_allreduce_hc_write_vec8` BAR-push kernel. So every F32-wire call with T < kP2PBulkF32MinTokens (16 < T < 64 non-recurrent
// prefill tails -- `p2p_reduce_wire_bf16` keeps T < 64 on F32 -- and every recurrent call above the 1wg limit) lands on the
// single-slice vec8 kernel, whose duration is dominated by its flag spin (the peer's arrival), not by its <= 4 MiB payload.
//
// The P31 route (`P2PHcWriteRoute::BulkPipeP31`, taken INSIDE `launch_p2p_allreduce_hc_write`, so no call site changes): an eager
// (not captured), non-`recurrent` call with T >= p2p_pf_p2p_bulk_all_p31_min_tokens() (default kP2PPrefillMinTokens), hidden % 8 == 0
// (INT8: % 64), on a state with the symmetric bulk channel + pipe (`pipe_connected`), `stream` != the state's copy stream and every
// chunk's wire blob <= one bulk quarter, runs the [P16-W7] mode-4 PIPE protocol VERBATIM with C = kP2PChunks = 4 chunks (same pipe
// flag bank: DATA per chunk index, ACK per quarter; same pipe call counter / arrival counters; same cross-mode guards against the
// mode-2 / 3 channel; same private copy stream + SAME-DEVICE events only, never a cross-device event, never inside a HipGraph), so P31
// calls interleave freely with mode-4 / P21 pipe-mHC / bulk / WHT6 / row-exchange / main-channel / 1wg calls. Per chunk c the copy of
// chunk c + 1 is in flight while the fused reduce + hc_write + ack kernel of chunk c runs (the relay kernel of mode 4).
// The WIRE of a P31 call (identical on both ranks: knob + args):
//   mode 1 (default, "exact"): the caller's wire. wire_bf16 -> BF16 partials (h 0-bit-diff vs Wbf16 / Wbf16Chunked / BulkBf16);
//          F32 -> the exact F32 partial copied straight from `input` (no pack kernel; h 0-bit-diff vs vec8 / vec8_chunked / BulkF32);
//   mode 2 ("compact"): wire_bf16 calls take the mode-3 INT8 wire (h 0-bit-diff vs BulkI8 / BulkPipeI8; needs hidden % 64 == 0, else
//          BF16); F32-wire callers keep the exact F32 wire (an F32 caller is never quantized).
// rank0 == rank1 bit-exact in every mode (fixed rank order, both ranks reduce the same wire bytes).
// Env: MAGNETO_Q4_PF_P2P_BULK_ALL_P31 unset / empty / "1" -> 1, "0" -> 0, "2" -> 2 (anything else -> 1); read once and cached.
// Test override: -1 = env / default, 0 = off, 1 = exact, >= 2 = compact. With the override at -1 the env / default engages only when
// NO legacy prefill-route test override is pinned (PREFILL_MODE, BULK_OPT, SDMA_BULK_P17, VEC8_CHUNK_P18, BULK_ATTN_P19, 8K_BULK_P20,
// PIPE_CHUNKS), so the pre-P31 suites keep their exact routes. MAGNETO_Q4_PF_P2P_BULK_ALL_MIN_T_P31 (default 256, clamped to >= 4)
// moves the T threshold (sweep knob). Counters: successful P31 enqueues (total and per wire: 0 = F32, 1 = BF16, 2 = INT8).
int      p2p_pf_p2p_bulk_all_p31_mode() noexcept;  // the mode in effect for an unpinned dispatch: 0, 1 or 2
void     p2p_set_pf_p2p_bulk_all_p31_override_for_test(int mode) noexcept;
int      p2p_get_pf_p2p_bulk_all_p31_override_for_test() noexcept;  // -1 / 0 / 1 / 2
uint32_t p2p_pf_p2p_bulk_all_p31_min_tokens() noexcept;
uint64_t p2p_pf_p2p_bulk_all_p31_launches_for_test() noexcept;
uint64_t p2p_pf_p2p_bulk_all_p31_wire_launches_for_test(uint32_t wire) noexcept;  // wire 0 = F32, 1 = BF16, 2 = INT8
void     p2p_reset_pf_p2p_bulk_all_p31_launches_for_test() noexcept;
// The wire `launch_p2p_allreduce_hc_write` would use for this call on the P31 route: 0 = F32, 1 = BF16, 2 = INT8, -1 = not P31.
int      p2p_hc_write_p31_wire(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& a) noexcept;

// ---- [P31] MAGNETO_Q4_DEC_P2P_MWG_P31: multi-WG (4 WGs / token, one stream each) decode AllReduce + hc_write + RMSNorm -------------
// Why: the production TP = 2 decode / verify slot is the legacy `k_p2p_allreduce_hc_write_norm_1wg<R, W, G>` (P25 / WIDE_P20 / SHARD_P18 /
// G1_P29W2 are opt-in), i.e. G = 1 WG / token for T = 5..16 (one 256-thread WG pushes, waits for, reduces and RMSNorms all 4 streams
// of its token: 16-64 KiB of payload across only T WGs) and G = 2 (each WG pushes the FULL token = 2x wire) for T <= 4.
// `k_p2p_allreduce_hc_write_norm_mwg_p31` runs grid = 4 T WGs x 256 threads (+ the [P23] trailing L2 warm-up blocks when requested):
// WG i = 4 t + j owns stream j of token t AND quarter j of the token's wire payload:
//   1. push    : quarter j of y_local[t, :] (F32: 128 uint4 = 2 KiB; BF16 wire: the 64 thread-packed uint4 of threads [64 j, 64 j + 64))
//                into the peer's token region t of parity epoch & 1 (1x PCIe wire bytes per token, like the P18 shard);
//   2. release : per-wave SYSTEM release + LDS-only barrier;
//   3. signal  : thread 0: peer flag[4 t + j] = epoch (RELEASE, SYSTEM posted write), seq[4 t + j] = epoch;
//   4. wait    : thread 0 polls the 4 local flags {4 t .. 4 t + 3} (relaxed SYSTEM loads, spin_limit / spin_sleep semantics) -> LDS
//                ok word -> LDS-only barrier (block-uniform timeout exit) -> every wave observes the 4 flags + ONE SYSTEM acquire;
//                waves 1..7 prefetch h[t, j, :] / norm_w[j, :] during the wait;
//   5..8.      : the kWgPerTok == 4 (kSpw == 1) body of the legacy 1wg kernel VERBATIM (full-token reduce in the fixed rank order,
//                hc_update_bf16x8, LDS-staged k_rmsnorm<256> sum-of-squares order, p2p_hn8) -> h' / hn are 0-bit-diff vs the legacy
//                G = 1 / 2 / 4 kernels (and vs k_hc_norm_w32_x), rank0 == rank1 bit-exact, rows_exact (per-token tree independent of T).
// Channel: the state's own `mwg` buffer (flags [kP2PMwgIndices] x 64 B, NO parity: monotone epochs, the peer is at most one call ahead
// and its next push targets the other data parity; seq words [kP2PMwgIndices] local; data [2 parity][kP2PMwgMaxTokens] x 8 KiB). Every
// WG only ever waits on PEER WGs (never on a sibling of its own GPU), so the protocol needs no intra-GPU co-residency on TP = 2; the
// grid is <= 64 + 64 blocks (all co-resident on a 64-CU R9700, which the single-GPU loopback / dual-rank-on-one-GPU tests rely on).
// The epoch / parity live in device memory -> HipGraph-invariant (fixed kernel args), no cross-device event, no RMW over PCIe.
// Lockstep invariant: seq[4 t + 0..3] are equal on every call (only this kernel touches the channel and always runs all 4 WGs of a
// token), so the 4 WGs of a token use one epoch / parity. Both ranks must take the same decision (same knob, T, symmetric state).
// Selection inside `launch_p2p_allreduce_hc_write_norm` (1wg dispatch only, H = 2048, hc = 4): override 1 forces it for every
// T in [min_tokens, kP2PMwgMaxTokens] on a state with the channel (precedence over every 1wg kernel); override -1 + env on takes it
// only where the dispatch would otherwise launch the legacy NON-shard G = 1 / 2 kernel (P25 / wide / shard / P29W2 keep precedence,
// and any pinned 1wg-family test override keeps the legacy kernels, so the pre-P31 suites are unaffected).
// Env: MAGNETO_Q4_DEC_P2P_MWG_P31 (default on; exactly "0" disables), MAGNETO_Q4_DEC_P2P_MWG_MIN_T_P31 (default 4, clamped 1..16).
// Read once and cached; the overrides win. Counter: host enqueues of the mwg kernel (a captured graph counts once).
inline constexpr uint32_t kP2PMwgWgPerTok    = 4u;                                    // one WG per mHC stream
inline constexpr uint32_t kP2PMwgMaxTokens   = kP2P1wgMaxTokens;                      // 16
inline constexpr uint32_t kP2PMwgIndices     = kP2PMwgWgPerTok * kP2PMwgMaxTokens;    // 64 flags / seq words
inline constexpr uint64_t kP2PMwgFlagsBytes  = uint64_t(kP2PMwgIndices) * kP2PFlagStrideU64 * sizeof(uint64_t);  // 4 KiB
inline constexpr uint64_t kP2PMwgSeqOffset   = kP2PMwgFlagsBytes;                     // 64 x u64 (512 B), local only
inline constexpr uint64_t kP2PMwgDataOffset  = 8192u;                                 // data slots (256 B aligned)
inline constexpr uint64_t kP2PMwgSlotBytes   = uint64_t(kP2PMwgMaxTokens) * kP2P1wgTokenBytes;  // 128 KiB / parity
inline constexpr uint64_t kP2PMwgBytes       = kP2PMwgDataOffset + 2ULL * kP2PMwgSlotBytes;
inline constexpr uint32_t kP2PMwgDefaultMinTokens = 4u;
static_assert(kP2PMwgSeqOffset + kP2PMwgIndices * sizeof(uint64_t) <= kP2PMwgDataOffset, "mwg seq words must end before the data");
static_assert(kP2PMwgIndices * kP2P1wgThreads / 32u <= 2048u - 64u, "mwg grid must stay below the 2048-wave stall band");

bool     p2p_dec_mwg_p31_enabled() noexcept;                         // env / override (not the per-call decision)
void     p2p_set_dec_mwg_p31_override_for_test(int mode) noexcept;   // -1 = env / default, 0 = off, other = forced on (stored 1)
int      p2p_get_dec_mwg_p31_override_for_test() noexcept;
uint32_t p2p_dec_mwg_p31_min_tokens() noexcept;                      // 1..16
void     p2p_set_dec_mwg_p31_min_tokens_for_test(int t) noexcept;    // <= 0 = env / default, else clamped 1..16
uint64_t p2p_dec_mwg_p31_launches_for_test() noexcept;
void     p2p_reset_dec_mwg_p31_launches_for_test() noexcept;
// Exact dispatch decision of launch_p2p_allreduce_hc_write_norm(s, T): true iff it launches the mwg kernel.
bool     p2p_hc_write_norm_uses_mwg_p31(const P2PAllReduceState& s, uint32_t num_tokens) noexcept;

// ---- [SubFrame] MAGNETO_Q4_P2P_SINGLE_FLAG (opt-in default 0; exact "1" enables) ------------------------------------------------
// Multi-WG bulk P2P push/reduce where every WG executes an AGENT-scope release fence + device-scope atomicAdd(done_counter, 1),
// and ONLY the single last finishing WG resets done_counter to 0, executes ONE SYSTEM-scope release fence, and publishes ONE
// peer flag (flags bank 7, parity = epoch & 1). The receiver does a relaxed spin-wait + ONE SYSTEM-scope acquire fence.
// Uses a physically DISJOINT fine-grained receive ring (`sf_recv[2][slot_bytes]`), bank-7 flags, and dedicated sf_epoch/sf_done
// words in ctrl, so single-flag calls interleave freely with main-channel / 1wg / bulk / pipe / mwg calls with ZERO slot aliasing.
// Note on standalone bandwidth: when MAGNETO_Q4_P2P_SINGLE_FLAG=1 intercepts launch_p2p_allreduce_hc_write at T >= 256, it sends
// BF16 wire (4096 B/token at H=2048) vs default mode-3 copy-engine INT8 wire (2112 B/token); benchmark A/B before enabling standalone.
enum class P2PSfWire : uint8_t {
    F32      = 0,  // exact F32 elements (4 B/elem)
    BF16     = 1,  // exact BF16 elements (2 B/elem)
    INT8_G64 = 2,  // per-64 symmetric INT8 + FP16 scale blob ([ne int8][ne/64 fp16], 1.03125 B/elem)
};

struct P2PSingleFlagPushArgs {
    DeviceView input;                // local input [num_elems] (F32 unless in_is_bf16 == true; 16 B aligned)
    DeviceView local_q_copy;         // optional (INT8_G64 only): local copy of own quantized blob for bit-symmetric reduce
    uint64_t   num_elems  = 0;       // element count to push (multiple of 8 for BF16/F32; multiple of 64 for INT8_G64)
    P2PSfWire  wire       = P2PSfWire::BF16;
    bool       in_is_bf16 = false;   // true when `input` is already BF16 (e.g. SP2 AllGather of mixed)
};

struct P2PSingleFlagReduceArgs {
    DeviceView local_in;             // local partial [num_elems] (F32, or INT8_G64 blob when local_is_q8 == true)
    DeviceView output;               // [num_elems] F32 or BF16 (out_bf16); may alias local_in only if F32 == !out_bf16 & !local_is_q8
    DeviceView residual;             // optional [num_elems] of output dtype
    uint64_t   num_elems   = 0;
    P2PSfWire  wire        = P2PSfWire::BF16;
    bool       out_bf16    = false;  // BF16 wire + F32 output keeps local_in exact: rank sums differ, use for row-disjoint RS only
    bool       local_is_q8 = false;  // true: local_in holds this rank's INT8_G64 blob -> rank0 == rank1 bit-exact
};

struct P2PSingleFlagUnpackArgs {
    DeviceView dst;                  // [num_elems] BF16 destination for peer's pushed rows (16 B aligned)
    uint64_t   num_elems = 0;
    P2PSfWire  wire      = P2PSfWire::BF16;
};

bool     p2p_single_flag_enabled() noexcept;
void     p2p_set_single_flag_override_for_test(int mode) noexcept;  // -1 = env / default (OFF), 0 = off, >0 = on
int      p2p_get_single_flag_override_for_test() noexcept;
uint64_t p2p_single_flag_launches_for_test() noexcept;
void     p2p_reset_single_flag_launches_for_test() noexcept;

// Allocates the disjoint single-flag receive ring (`sf_recv[2][slot_bytes]`) on `s` before `p2p_allreduce_connect`
// (idempotent; non-fatal if caller ignores error and relies on symmetric `sf_connected`).
Status p2p_allreduce_alloc_sf_channel(HipDevice& dev, P2PAllReduceState& s);

// Single-flag P2P primitives (HipGraph-capturable; parity & epoch live in device memory; require `s.sf_connected`).
Status launch_p2p_sf_push_signal(HipStream& stream, const P2PAllReduceState& s, const P2PSingleFlagPushArgs& args);
Status launch_p2p_sf_wait_reduce(HipStream& stream, const P2PAllReduceState& s, const P2PSingleFlagReduceArgs& args);
Status launch_p2p_sf_wait_unpack(HipStream& stream, const P2PAllReduceState& s, const P2PSingleFlagUnpackArgs& args);

// Convenience full AllReduce / AllReduce+hc_write using single-flag bulk push + wait/reduce.
Status launch_p2p_single_flag_allreduce(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceArgs& args);
Status launch_p2p_single_flag_allreduce_hc_write(HipStream& stream, const P2PAllReduceState& s,
                                                 const P2PAllReduceHcWriteArgs& args);

// Creates an isolated non-blocking HipStream bound to `device_id` (used by eager prefill aux queue; nullptr on HIP-off).
std::unique_ptr<HipStream> p2p_create_nonblocking_stream(int32_t device_id);

} // namespace magneto::k_p2p
