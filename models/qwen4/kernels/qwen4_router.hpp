#pragma once

// models/qwen4/kernels/qwen4_router.hpp -- [P22-W2] fused router + top-k + W4A8 MoE expert-dedup bucketing
// (MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22, default 1; "0" disables). PURE C++20: no HIP / ROCm header (AGENTS.md rule 3); the
// kernel lives in qwen4_router.hip (IEEE-strict TU).
//
// What it fuses. The decode / verify EXL3 MoE runs, back to back,
//   k_q4_router_topk_p20               (16 WGs x 8 waves; the 16th arriver of the one-ticket hand-off runs the exact fast
//                                       top-k + softmax for EVERY token of the launch)
//   k_exl3_w4a8_moe_dedup_small        (1 WG x 128 threads: groups the P = m * topk (token, expert) pairs by expert and
//                                       writes the dedup tile table into the W4A8 MoE workspace)
// k_q4_router_topk_dedup_p22 is k_q4_router_topk_p20 verbatim (same logits / ids / weights, bit for bit) whose 16th arriver,
// after the top-k, also runs the dedup_small body verbatim on the ids it just produced (mirrored into LDS, never re-read
// from memory): ONE launch less per MoE layer, and NO new cross-WG counter -- the dedup inputs are produced inside one WG.
//
// W4A8 MoE workspace (`W4MoeWs`, core/kernels/exl3_w4a8_wmma.hip `w4_moe_layout`, which is file-local there, so its header
// prefix is mirrored here; keep in sync). For every call with M <= 64 rows (acc_rows = max(M, 64) = 64) the offsets
// below depend on (E, N) ONLY, never on M / topk / K / I:
//   done[256]       @ 0                                       1024 B      (NEVER touched by this kernel)
//   counts[E]       @ 1024                                    a256(4 max(E, 2))
//   acc_i64[64][N]  @ counts + a256(4 max(E, 2))              a256(8 * 64 * N)
//   cursor[E]       @ acc_i64 + a256(512 N)                   a256(4 E)
//   off[]           @ cursor + a256(4 E)                      a256(4 max(E + 1, 128))
//   toff[]          @ off + a256(4 max(E + 1, 128))           a256(4 max(E + 1, 128))
//   sorted[P]       @ toff + a256(4 max(E + 1, 128))          a256(4 P)
// dedup_small writes exactly: sorted[0 .. n_valid), off[0 .. U), toff[0 .. U), counts[0] = U, counts[1] = n_valid (U = number
// of tiles, n_valid = number of pairs with an id in [0, E)). This kernel writes exactly the same words with the same values.
//
// Caller contract (the coordinator wires it in Qwen4Graph::router_and_topk / exl3_moe_compute):
//   * pass `moe.ws` ONLY when the very next W4A8 MoE launch on this stream takes the expert-dedup route with
//     `dedup_precomputed = true` and THIS `moe.tile` (the tile the MoE launcher would hand to dedup_small /
//     dedup_prep_w14). Writing counts[0..1] ahead of a NON-dedup MoE route would break its counts[]-zero entry contract.
//   * nothing may write counts / off / toff / sorted of `moe.ws` between this launch and that MoE launch.
// Fallback (no fusion, *out_dedup_done = false, the unfused router launcher launch_q4_router_topk_bf16_wmma_w15 runs with the
// same arguments -> identical logits / ids / weights): knob off, out_dedup_done == nullptr, m < 2 (the MoE dedup route needs
// M >= 2), n != 256, topk not in [1, 8], m * topk > 128, k != 2048, moe.ws null / too small / not 4 B aligned, moe.n == 0 or
// not a multiple of 128, moe.tile not in {4, 8, 16}. m == 0 / m > 16 and every other bad router argument return the same
// InvalidArgument the unfused launcher returns (no launch, *out_dedup_done = false).

#include "qwen4_kernels.hpp"

#include <cstdint>

namespace magneto::qwen4 {

// ---- W4MoeWs header prefix (mirror of w4_moe_layout for M <= 64) ---------------------------------------------------------
inline constexpr uint32_t kQ4RouterDedupP22MaxP      = 128u;   // = kW4DedupMaxP (dedup_small: one thread per pair)
inline constexpr uint32_t kQ4RouterDedupP22MaxM      = 16u;    // router m bound (rows_exact router tail)
inline constexpr uint64_t kQ4RouterDedupP22DoneBytes = 1024u;  // W4MoeWs done[256]
inline constexpr uint64_t kQ4RouterDedupP22AccRows   = 64u;    // kW4MoeAccFixedRows (acc_rows for every M <= 64)

struct Q4RouterDedupP22Layout {
    uint64_t counts = 0;  // byte offsets inside the W4A8 MoE workspace
    uint64_t off    = 0;
    uint64_t toff   = 0;
    uint64_t sorted = 0;
    uint64_t end    = 0;  // sorted + 4 * P: minimum workspace bytes for P pairs
};

constexpr Q4RouterDedupP22Layout q4_router_dedup_p22_layout(uint32_t E, uint32_t N, uint32_t P) noexcept {
    const uint64_t e     = E;
    const uint64_t n_off = (e + 1u > kQ4RouterDedupP22MaxP) ? (e + 1u) : uint64_t(kQ4RouterDedupP22MaxP);
    Q4RouterDedupP22Layout L{};
    uint64_t o = kQ4RouterDedupP22DoneBytes;                     // done[256]
    L.counts   = o;
    o += q4_align256(4u * (e < 2u ? 2u : e));                   // counts[E]
    o += q4_align256(8u * kQ4RouterDedupP22AccRows * uint64_t(N));  // acc_i64[64][N]
    o += q4_align256(4u * e);                                   // cursor[E]
    L.off = o;
    o += q4_align256(4u * n_off);
    L.toff = o;
    o += q4_align256(4u * n_off);
    L.sorted = o;
    L.end    = o + 4u * uint64_t(P);
    return L;
}

// Production geometry (E = 256 experts, N = hidden 2048): verified by hand against w4_moe_layout.
static_assert(q4_router_dedup_p22_layout(256u, 2048u, 128u).counts == 1024u, "W4MoeWs counts offset");
static_assert(q4_router_dedup_p22_layout(256u, 2048u, 128u).off == 1051648u, "W4MoeWs off offset");
static_assert(q4_router_dedup_p22_layout(256u, 2048u, 128u).toff == 1052928u, "W4MoeWs toff offset");
static_assert(q4_router_dedup_p22_layout(256u, 2048u, 128u).sorted == 1054208u, "W4MoeWs sorted offset");
static_assert(q4_router_dedup_p22_layout(256u, 2048u, 128u).end == 1054208u + 512u, "W4MoeWs minimum bytes");

// True for the dedup tile sizes the W4A8 MoE launcher hands to dedup_small (4 / 8 SIMT, 16 WMMA).
constexpr bool q4_router_dedup_p22_tile_ok(uint32_t tile) noexcept { return tile == 4u || tile == 8u || tile == 16u; }

// The W4A8 MoE side of the fused launch.
struct Q4RouterDedupP22Moe {
    DeviceView ws;        // persistent W4A8 MoE workspace (Qwen4 graph: RankWs::exl3_w4a8_moe_ws); null view => no fusion
    uint32_t   n    = 0;  // MoE down-projection N (= hidden; fixes the W4MoeWs acc_i64 slot size), multiple of 128
    uint32_t   tile = 0;  // the dedup tile the MoE launch will use (4, 8 or 16)
};

// Router (k = 2048 BF16 x, n = 256 experts) + exact top-k / softmax (+ renorm) + -- when fused -- the expert-dedup bucketing.
// Same x / w / lg / ids / wts / router_ws contract as launch_q4_router_topk_bf16_wmma_w15 (router_ws = the per-rank w15
// workspace, q4_router_wmma_fused_w15_ws_bytes(); its done[0] ticket self-resets). *out_dedup_done = true iff the fused
// kernel ran (W4MoeWs tile table written); otherwise the unfused router ran (or the arguments were rejected) and the MoE
// must run its own bucketing. Enqueue-only, HipGraph-capturable (fixed 16-WG grid, decisions are host-shape functions).
Status launch_q4_router_topk_dedup_p22(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                       const DeviceView& ids, const DeviceView& wts, const DeviceView& router_ws, uint32_t m,
                                       uint32_t n, uint32_t k, uint32_t topk, bool renorm, const Q4RouterDedupP22Moe& moe,
                                       bool* out_dedup_done);

// Knob + test hooks. override: -1 = env / default (MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22 != "0" -> on), 0 = off, > 0 = on.
// Host-side only (must not flip while a captured graph is alive); the env is read once per process (HipGraph-invariant).
// The launch counter counts fused enqueues / captures (not replays); fallbacks never count.
void     qwen4_router_set_dedup_fuse_p22_override_for_test(int mode);
bool     q4_router_dedup_fuse_p22_enabled() noexcept;
uint64_t q4_router_dedup_fuse_p22_launches_for_test() noexcept;
void     q4_router_reset_dedup_fuse_p22_launches_for_test() noexcept;

// ---- [SubFrame] 1-Term FP16 WMMA 64x256x32 + DPP Top-8 Prefill Router (MAGNETO_Q4_PF_ROUTER_WMMA=1, opt-in default OFF) ----
// Single-launch FP16 WMMA router + wave32 DPP top-k + softmax for prefill (bypassed when rows_exact / strict or m < 64).
// 20 KiB XOR-swizzled LDS (2 WGs/CU on gfx1201), LDS-only barriers, zero spills, avoids 2048-wave dispatch stall band.
inline constexpr uint32_t kQ4PfRouterWmmaMinM = 64u;

bool     q4_pf_router_wmma_enabled() noexcept;
void     qwen4_router_set_pf_wmma_override_for_test(int mode) noexcept;  // -1 = env / default (OFF), 0 = off, >0 = on
int      qwen4_router_get_pf_wmma_override_for_test() noexcept;
uint64_t q4_pf_router_wmma_launches_for_test() noexcept;
void     q4_pf_router_wmma_reset_launches_for_test() noexcept;

bool     q4_pf_router_wmma_supported(uint32_t m, uint32_t n, uint32_t k, uint32_t topk, bool rows_exact) noexcept;

Status   launch_q4_pf_router_f16_wmma(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                      const DeviceView& ids, const DeviceView& wts, uint32_t m, uint32_t n, uint32_t k,
                                      uint32_t topk, bool renorm);

} // namespace magneto::qwen4
