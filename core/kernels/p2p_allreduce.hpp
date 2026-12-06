#pragma once

// core/kernels/p2p_allreduce.hpp — Graph-safe 2-rank one-shot PCIe P2P-BAR AllReduce (TP=2 / EP=2).
//
// Pure C++20 contract (ZERO <hip/hip_runtime.h>): kernels + host helpers live in `p2p_allreduce.hip`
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
//   4. wait   : every wave spins on its LOCAL flags[p][b] with
//               `__hip_atomic_load(..., ACQUIRE, SYSTEM)` + `__builtin_amdgcn_s_sleep(1)` until >= e
//               (each wave acquires for itself, so no second barrier is needed);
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
//   - Fixed grid per state: every launch uses exactly `state.num_blocks` blocks (blocks with no work
//     still handshake). A varying grid would let a block of call e+1 land on unread chunks of call e.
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

#include <cstdint>

namespace magneto::k_p2p {

inline constexpr uint32_t kP2PMaxBlocks     = 64;   // <= 64 CUs: all blocks co-resident on gfx1201
inline constexpr uint32_t kP2PDefaultBlocks = 32;
inline constexpr uint32_t kP2PBlockThreads  = 256;  // 8 x wave32
inline constexpr uint32_t kP2PFlagStrideU64 = 8;    // one 64 B line per flag word
inline constexpr uint64_t kP2PSlotAlign     = 256;  // slot_bytes rounded up to 256 B
inline constexpr uint64_t kP2PVecBytes      = 16;   // `uint4` push granularity / required alignment
inline constexpr uint64_t kP2PFlagsBytes    = 2ULL * kP2PMaxBlocks * kP2PFlagStrideU64 * sizeof(uint64_t);
inline constexpr uint64_t kP2PCtrlSeqBytes  = kP2PMaxBlocks * sizeof(uint64_t);       // 512 B
inline constexpr uint64_t kP2PCtrlBytes     = kP2PCtrlSeqBytes + kP2PSlotAlign;      // + error word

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
    uint32_t num_blocks     = 0;    // fixed grid for every launch (1..kP2PMaxBlocks)
    uint64_t slot_bytes     = 0;    // per-parity payload capacity (multiple of 256 B)
    // Max poll iterations per wave before giving up (sets kP2PErrSpinTimeout and skips the output).
    // 0 = spin forever (production default). Tests MUST set a bound so a protocol bug cannot hang a GPU.
    uint64_t spin_limit     = 0;

    DeviceBuffer recv;              // fine-grained, [2][slot_bytes], written by the peer
    DeviceBuffer flags;             // fine-grained, kP2PFlagsBytes, written by the peer
    DeviceBuffer ctrl;              // plain VRAM, seq[kP2PMaxBlocks] + error word
    DeviceView   peer_recv;         // peer.recv (P2P pointer)
    DeviceView   peer_flags;        // peer.flags (P2P pointer)

    bool created() const noexcept { return recv.valid() && flags.valid() && ctrl.valid() && num_blocks > 0; }
    bool connected() const noexcept { return created() && peer_recv.valid() && peer_flags.valid(); }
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
};

// Allocates and zeroes one rank's buffers on `dev` (synchronous; uses `dev.compute_stream()`).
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
Status launch_p2p_allreduce_hc_write(HipStream& stream, const P2PAllReduceState& s, const P2PAllReduceHcWriteArgs& args);

} // namespace magneto::k_p2p
