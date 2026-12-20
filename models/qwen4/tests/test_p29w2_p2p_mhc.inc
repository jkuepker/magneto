// models/qwen4/tests/test_p29w2_p2p_mhc.inc -- [P29-W2] MAGNETO_Q4_P2P_1WG_G1_P29W2 (barrier-lean NON-shard 1wg fused AllReduce + hc_write
// + RMSNorm P2P kernel, G = 1 / 2) and MAGNETO_Q4_HC_DOWN_P29W2 (8-row k_hc_down_x_i8_wide_p29w2 in the k_hc_down_x_i8_wide_p18 slot)
// property tests (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `uni_bf16`, `CHECK`,
// `CHECK_OK`) and `#include "p2p_allreduce.hpp"`. Like test_p29_dflash_p2p.inc it closes / reopens that anonymous namespace to include
// headers and forward-declare device-library hooks (verbatim signatures, so it is order-independent w.r.t. the other .inc files).
// Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29w2_p2p_mhc.inc"        // after #include "test_p29_dflash_p2p.inc", before the closing `} // namespace`
//     CHECK(qwen4_p29w2_p2p_mhc_gpu_test());   // in main(), after CHECK(qwen4_p29_dflash_p2p_gpu_test());
//
// (`run_p29w2_p2p_mhc_tests()` is an alias of the same entry point.) Both knobs are 0-bit-diff and keep every pre-existing launch counter
// (the P18 down counter still counts its slot; no legacy P2P counter changes), so the earlier suites need no new pins in main().
//
// Every override this file touches is pinned per run and reset to -1 by an RAII Guard. P2P runs pin the NON-shard 1wg dispatch (1wg mode
// 1 / 2 / 4 explicitly, MAGNETO_Q4_P2P_1WG_SHARD_P18 = 0, WIDE_P20 = 0, PREFETCH = 0, DEC_MHC_P2P_P23 = 0, HC_NORM_P25 = 0) so P29W2 = 0 is
// EXACTLY the legacy k_p2p_allreduce_hc_write_norm_1wg<R, W, G, false>. mHC runs pin the production Class X SIMT decode dispatch (every
// opt-in experimental path off, P24 / P25-CU / P25-WN / P22 / OCC_P21 off, W10 + DOWN_P18 on, MT8 = 0) so P29W2 = 0 is exactly
// k_hc_down_x_i8_wide_p18 at T = 5..8. Asserts:
//   KNOBS.      both knobs: override 0 / 1 / 7 / -5 round trips + getters, env default ON (unless exactly "0"), counter resets; the
//               constexpr mHC geometry predicate (lowrank 252 / non-multiple of 8, the 64-WG cap, hc != 4); the P2P dispatch predicate
//               incl. P25 / WIDE / SHARD precedence, mode 4 (G = 4: never P29W2, G = 1 above T = 8: P29W2), T = 0 / 17, knob off.
//   P2P LOOP.   single-GPU loopback, 1wg modes 1 / 2 x T in {1, 2, 4, 5, 8} (G = 2 at T <= 4 in mode 2, G = 1 otherwise) x F32 / BF16 wire
//               x round_bf16: P29W2 == legacy 0-bit-diff on h' and hn (edge tokens: zero partials + zero h, x4096 partials, negative
//               partials), done_buf zeroed, err == 0, seq1wg line [0, G T) == 1 and [G T, 32) == 0, predicate, launch counter;
//               rows_exact (every row of T = 8 [G = 1] == a T = 1 [G = 2] call); a 7-call chain WITHOUT reset mixing T = 1 / 8 / 2 / 5 / 4
//               / 8 / 1 (G = 2 and G = 1 share channel indices 0..1) with P29W2 1 / 0 alternating == the all-legacy chain after every call
//               (h in place, seq lines equal); [P23] trailing L2 warm-up blocks (warm counter, P29W2 counter); bounded-spin TIMEOUT (rank 0
//               alone on a 2-rank state): err set, h untouched, hn untouched, done zeroed, seq advanced -- same as legacy, G = 1 and 2.
//   P2P GRAPH.  loopback HipGraph capture with P29W2 = 1 at T = 1 (G = 2, F32) and T = 8 (G = 1, BF16 + round): counter +1 at capture,
//               20 replays (new tokens every replay, parity wrap) == an eager legacy run on a lock-stepped reference state.
//   P2P RANKS.  two ranks on ONE GPU (rank 1 on the transfer stream; WARN + skip when the GPU serializes the streams) and, when 2 GPUs
//               with P2P are visible, REAL dual-GPU ranks: per (T, wire, round) the rank modes {legacy, legacy}, {P29W2, P29W2},
//               {P29W2, legacy}, {legacy, P29W2} (wire-protocol interop) all give rank0 == rank1 == the legacy pair, bit for bit.
//               Dual GPU also: paired single-device HipGraphs (P29W2, T = 8 and T = 1) replayed 20x interleaved with eager legacy calls.
//   MHC DOWN.   P29W2 1 vs 0 through launch_hc_norm_w32_x + launch_hc_read_from_hn (TP = 2 route, inj != nullptr), launch_hc_read
//               (inj != nullptr) and launch_hc_mixer (inj == nullptr) at T in {5, 6, 7, 8} (P29W2 fires: counter == calls, P18 slot
//               counter unchanged) and the fallback T in {1, 2, 4, 9, 16} (counter 0): 0-bit-diff on x, inj, dws; rows_exact (every
//               row of T = 8 == the T = 1 call of that row); [P21] precedence (OCC_P21 = 1 keeps k_hc_down_x_i8_wide_p21, P29W2 counter
//               0, same bits); HipGraph capture with P29W2 = 1 at T = 8 (counter +1) + 5 replays == eager P29W2 = 0.

} // namespace

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include "../kernels/qwen4_mhc.hpp"
#include "p2p_allreduce.hpp"

namespace magneto::qwen4 {
// Legacy mHC decode hooks (defined in qwen4_mhc.hip; forward-declared verbatim, like test_p25_w3_mhc_p2p.inc).
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_dec_w12_override_for_test(int mode);
void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
} // namespace magneto::qwen4

namespace magneto::k_p2p {
// [P25] P2P hc_write_norm override (defined in p2p_allreduce.hip; forward-declared verbatim, like test_p25_w3_mhc_p2p.inc).
void p2p_set_hc_norm_p25_override_for_test(int mode) noexcept;
} // namespace magneto::k_p2p

namespace {
namespace p29w2_test {

namespace mq = ::magneto::qwen4;
namespace kp = ::magneto::k_p2p;

// ---------------------------------------------------------------------------------------------------------------- shared
constexpr uint32_t kH    = kp::kP2PNormHidden;    // 2048
constexpr uint32_t kHc   = kp::kP2PNormHc;        // 4
constexpr uint32_t kRow  = kHc * kH;              // 8192 h / hn elements per token
constexpr uint32_t kTmax = kp::kP2P1wgMaxTokens;  // 16
constexpr uint64_t kSpin = 4000000u;
constexpr float    kEps  = 1e-6f;
constexpr uint32_t kTs[] = {1u, 2u, 4u, 5u, 8u};

// The mHC geometry predicate of the P29W2 down dispatch (pure constexpr: the lowrank % 8 guard is not reachable through the public
// entry points -- hc_collapse rejects lowrank % 8 != 0 and launch_hc_read_from_hn requires lowrank == 256 -- so it is asserted here).
static_assert(mq::kQ4HcDownP29w2Rows == 8u && mq::kQ4HcDownP29w2MaxWgs == 64u, "P29W2 down: 8 rows / WG, <= 64 WGs");
static_assert(mq::q4_hc_down_p29w2_geometry_ok(4u, 256u, true) && mq::q4_hc_down_p29w2_geometry_ok(4u, 256u, false),
              "production lowrank 256: 32 + 4 = 36 WGs (with inj) / 32 WGs (without)");
static_assert(!mq::q4_hc_down_p29w2_geometry_ok(4u, 252u, true) && !mq::q4_hc_down_p29w2_geometry_ok(4u, 252u, false) &&
                  !mq::q4_hc_down_p29w2_geometry_ok(4u, 4u, false) && !mq::q4_hc_down_p29w2_geometry_ok(4u, 0u, false),
              "lowrank % 8 != 0 / lowrank < 8 -> P18 fallback");
static_assert(mq::q4_hc_down_p29w2_geometry_ok(4u, 480u, true) && !mq::q4_hc_down_p29w2_geometry_ok(4u, 488u, true) &&
                  mq::q4_hc_down_p29w2_geometry_ok(4u, 488u, false) && mq::q4_hc_down_p29w2_geometry_ok(4u, 512u, false) &&
                  !mq::q4_hc_down_p29w2_geometry_ok(4u, 520u, false),
              "the 64-WG cap: lowrank / 8 + (inj ? hc : 0) <= 64");
static_assert(!mq::q4_hc_down_p29w2_geometry_ok(3u, 256u, true) && !mq::q4_hc_down_p29w2_geometry_ok(8u, 256u, false),
              "hc == 4 only");

struct Guard {
    ~Guard() {
        // P29-W2 knobs
        kp::set_p2p_1wg_g1_p29w2_override_for_test(-1);
        mq::set_hc_down_p29w2_override(-1);
        // P2P 1wg legacy pins
        kp::p2p_set_1wg_opt_p29_override_for_test(-1);
        kp::p2p_set_1wg_override_for_test(-1);
        kp::p2p_set_1wg_shard_override_for_test(-1);
        kp::p2p_set_1wg_wide_p20_override_for_test(-1);
        kp::p2p_set_1wg_prefetch_override_for_test(-1);
        kp::p2p_set_dec_mhc_p2p_p23_override_for_test(-1);
        kp::p2p_set_hc_norm_p25_override_for_test(-1);
        // mHC legacy decode pins
        mq::set_mhc_dec_i8_p24_override(-1);
        mq::set_dec_mhc_p2p_p23_override(-1);
        mq::set_mhc_dec_fast_p22_override(-1);
        mq::set_mhc_dec_occ_p21_override(-1);
        mq::set_mhc_cu_p25_override(-1);
        mq::set_hc_wn_down_p25_override(-1);
        mq::qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
        mq::qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
        mq::q4_set_hc_dec_wmma_p17_override_for_test(-1);
        mq::qwen4_hc_set_du_64wg_p17_override_for_test(-1);
        mq::hc_set_wmma_exact_override_for_test(-1);
        mq::hc_set_int8_direct_override_for_test(-1);
        mq::hc_set_mt_wmma_override_for_test(-1);
        mq::hc_set_t1_vec16_override_for_test(-1);
        mq::hc_set_x_mtile_override_for_test(-1);
        mq::hc_set_mt_opt_override_for_test(-1);
        mq::hc_set_mt8_override_for_test(-1);
        mq::hc_set_mt_wide_override_for_test(-1);
        mq::hc_set_fuse_write_norm_override_for_test(-1);
        mq::hc_set_norm_x_override_for_test(-1);
        mq::qwen4_hc_set_dec_w10_override_for_test(-1);
        mq::qwen4_hc_set_dec_w12_override_for_test(-1);
        mq::qwen4_hc_set_dec_w15_override_for_test(-1);
        mq::q4_set_hc_down_p18_override_for_test(-1);
        mq::q4_set_hc_up_p18_override_for_test(-1);
    }
};

bool env_is_exact1(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::string_view(e) == "1";
}

template <class T>
bool same_vec(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Row r (len elements) of a == row s of b.
template <class T>
bool same_rows(const std::vector<T>& a, size_t r, const std::vector<T>& b, size_t s, size_t len) {
    if ((r + 1u) * len > a.size() || (s + 1u) * len > b.size()) return false;
    return len == 0u || std::memcmp(a.data() + r * len, b.data() + s * len, len * sizeof(T)) == 0;
}

// ================================================================================================================ 2. P2P helpers
// One rank's device + stream (rank buffers live on that device; synchronous uploads / downloads on that stream).
struct RankIo {
    HipDevice* dev = nullptr;
    HipStream* st  = nullptr;
};

DeviceBuffer ralloc(const RankIo& r, uint64_t bytes) {
    DeviceBuffer b;
    CHECK_OK(r.dev->alloc_device(bytes == 0u ? 256u : bytes, &b));
    return b;
}

template <class T>
void rup(const RankIo& r, const DeviceBuffer& b, const T* src, size_t n) {
    CHECK_OK(r.st->upload_sync(src, b.view(), uint64_t(n) * sizeof(T)));
}

template <class T>
std::vector<T> rdown(const RankIo& r, const DeviceView& v, size_t n) {
    std::vector<T> out(n);
    if (n != 0u) CHECK_OK(r.st->download_sync(v, out.data(), uint64_t(n) * sizeof(T)));
    return out;
}

// Pins the legacy NON-shard 1wg dispatch in 1wg mode `mode` (P29W2 = 0 is exactly k_p2p_allreduce_hc_write_norm_1wg<R, W, G, false>)
// and the P29W2 knob.
void pin_nonshard(int mode, int p29w2) {
    kp::p2p_set_1wg_override_for_test(mode);
    kp::p2p_set_1wg_shard_override_for_test(0);
    kp::p2p_set_1wg_wide_p20_override_for_test(0);
    kp::p2p_set_1wg_prefetch_override_for_test(0);
    kp::p2p_set_dec_mhc_p2p_p23_override_for_test(0);
    kp::p2p_set_hc_norm_p25_override_for_test(0);
    kp::p2p_set_1wg_opt_p29_override_for_test(-1);  // shard-only knob: irrelevant here
    kp::set_p2p_1wg_g1_p29w2_override_for_test(p29w2);
}

std::vector<float> rand_f32(Rng& rg, size_t n, double scale) {
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(rg.gauss() * scale);
    return v;
}

// Host data for up to kTmax tokens: per-rank F32 partials, replicated BF16 h, F32 inj, BF16 zero-centered norm weights.
struct NormCase {
    std::vector<float>    x0, x1, inj;
    std::vector<uint16_t> h, nw;
};

NormCase make_norm_case(Rng& rg) {
    NormCase c;
    c.x0  = rand_f32(rg, size_t(kTmax) * kH, 1.0);
    c.x1  = rand_f32(rg, size_t(kTmax) * kH, 1.0);
    c.h   = rand_bf16(rg, size_t(kTmax) * kRow, 1.0);
    c.nw  = rand_bf16(rg, size_t(kHc) * kH, 0.1);
    c.inj = std::vector<float>(size_t(kTmax) * kHc);
    for (float& v : c.inj) v = static_cast<float>(0.5 + rg.uni());
    for (uint32_t e = 0u; e < kH; ++e) {
        c.x0[size_t(1u) * kH + e] = 0.0f;  // token 1: y == 0 and h == 0 => h' == 0, sum of squares 0 (inv_rms = 1 / sqrtf(eps))
        c.x1[size_t(1u) * kH + e] = 0.0f;
        c.x0[size_t(2u) * kH + e] *= 4096.0f;  // token 2: large partials (BF16 wire / round_bf16 rounding at large exponents)
        c.x1[size_t(2u) * kH + e] *= 4096.0f;
        c.x0[size_t(5u) * kH + e] = -std::fabs(c.x0[size_t(5u) * kH + e]);  // token 5: all-negative partials
        c.x1[size_t(5u) * kH + e] = -std::fabs(c.x1[size_t(5u) * kH + e]);
    }
    for (uint32_t e = 0u; e < kRow; ++e) c.h[size_t(1u) * kRow + e] = uint16_t(0u);
    return c;
}

struct NormBufs {
    DeviceBuffer x, h, inj, nw, hn, done;
};

// Rank `rank`'s buffers for tokens [row0, row0 + T) of the case (hn poisoned 0xFF, done poisoned 0x5A).
NormBufs make_norm_bufs(const RankIo& r, const NormCase& c, uint32_t row0, uint32_t T, int rank) {
    NormBufs b;
    b.x    = ralloc(r, uint64_t(T) * kH * 4u);
    b.h    = ralloc(r, uint64_t(T) * kRow * 2u);
    b.inj  = ralloc(r, uint64_t(T) * kHc * 4u);
    b.nw   = ralloc(r, uint64_t(kHc) * kH * 2u);
    b.hn   = ralloc(r, uint64_t(T) * kRow * 4u);
    b.done = ralloc(r, kp::kP2PDoneBytes);
    const std::vector<float>& x = (rank == 0) ? c.x0 : c.x1;
    rup(r, b.x, x.data() + size_t(row0) * kH, size_t(T) * kH);
    rup(r, b.h, c.h.data() + size_t(row0) * kRow, size_t(T) * kRow);
    rup(r, b.inj, c.inj.data() + size_t(row0) * kHc, size_t(T) * kHc);
    rup(r, b.nw, c.nw.data(), c.nw.size());
    CHECK_OK(r.st->memset_async(b.hn.view(), 0xFFu, uint64_t(T) * kRow * 4u));
    CHECK_OK(r.st->memset_async(b.done.view(), 0x5Au, kp::kP2PDoneBytes));
    CHECK_OK(r.st->synchronize());
    return b;
}

// Re-uploads tokens [row0, row0 + T) (x of `rank`, h, inj) into existing buffers and re-poisons hn / done.
void load_norm_bufs(const RankIo& r, const NormBufs& b, const NormCase& c, uint32_t row0, uint32_t T, int rank) {
    const std::vector<float>& x = (rank == 0) ? c.x0 : c.x1;
    rup(r, b.x, x.data() + size_t(row0) * kH, size_t(T) * kH);
    rup(r, b.h, c.h.data() + size_t(row0) * kRow, size_t(T) * kRow);
    rup(r, b.inj, c.inj.data() + size_t(row0) * kHc, size_t(T) * kHc);
    CHECK_OK(r.st->memset_async(b.hn.view(), 0xFFu, uint64_t(T) * kRow * 4u));
    CHECK_OK(r.st->memset_async(b.done.view(), 0x5Au, kp::kP2PDoneBytes));
    CHECK_OK(r.st->synchronize());
}

kp::P2PHcWriteNormArgs norm_args(const NormBufs& b, uint32_t T, bool wire, bool rnd) {
    kp::P2PHcWriteNormArgs a;
    a.input      = b.x.view(0, uint64_t(T) * kH * 4u);
    a.h          = b.h.view(0, uint64_t(T) * kRow * 2u);
    a.inj        = b.inj.view(0, uint64_t(T) * kHc * 4u);
    a.norm_w     = b.nw.view(0, uint64_t(kHc) * kH * 2u);
    a.hn         = b.hn.view(0, uint64_t(T) * kRow * 4u);
    a.num_tokens = T;
    a.eps        = kEps;
    a.round_bf16 = rnd;
    a.wire_bf16  = wire;
    a.done_buf   = b.done.dev_ptr();
    return a;
}

struct NormOut {
    std::vector<uint16_t> h;
    std::vector<uint32_t> hn, done;
    std::vector<uint64_t> seq;  // the NON-shard seq1wg line (kP2P1wgMaxIndices words)
    uint32_t              err = 0;
};

NormOut read_norm(const RankIo& r, const kp::P2PAllReduceState& st, const NormBufs& b, uint32_t T) {
    NormOut o;
    o.h    = rdown<uint16_t>(r, b.h.view(), size_t(T) * kRow);
    o.hn   = rdown<uint32_t>(r, b.hn.view(), size_t(T) * kRow);
    o.done = rdown<uint32_t>(r, b.done.view(), size_t(kp::kP2PDoneBytes / 4u));
    o.seq  = rdown<uint64_t>(r, st.ctrl.view(kp::kP2PCtrlSeq1wgOffset, uint64_t(kp::kP2P1wgMaxIndices) * 8u),
                            size_t(kp::kP2P1wgMaxIndices));
    CHECK_OK(kp::p2p_allreduce_read_error(*r.st, st, &o.err));
    return o;
}

bool same_norm(const NormOut& a, const NormOut& b) { return a.h == b.h && a.hn == b.hn; }

bool done_zero(const NormOut& o) {
    for (const uint32_t v : o.done) {
        if (v != 0u) return false;
    }
    return true;
}

// seq1wg line after `calls` calls using channel indices [0, n_idx) (since the last reset): [0, n_idx) == calls, the rest == 0.
bool seq_is(const NormOut& o, uint32_t n_idx, uint64_t calls) {
    if (o.seq.size() != size_t(kp::kP2P1wgMaxIndices)) return false;
    for (uint32_t i = 0u; i < kp::kP2P1wgMaxIndices; ++i) {
        const uint64_t want = (i < n_idx) ? calls : 0u;
        if (o.seq[i] != want) return false;
    }
    return true;
}

// Channel indices a call at T uses in the pinned 1wg mode (G * T).
uint32_t idx_count(uint32_t T) { return kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) * T; }

kp::P2PAllReduceState make_loopback_state() {
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &st));
    st.spin_limit = kSpin;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    return st;
}

// ================================================================================================================ 1. KNOBS
bool knobs_test() {
    bool ok = true;
    // MAGNETO_Q4_P2P_1WG_G1_P29W2
    kp::set_p2p_1wg_g1_p29w2_override_for_test(0);
    ok = ok && !kp::p2p_1wg_g1_p29w2_enabled() && kp::get_p2p_1wg_g1_p29w2_override_for_test() == 0;
    kp::set_p2p_1wg_g1_p29w2_override_for_test(1);
    ok = ok && kp::p2p_1wg_g1_p29w2_enabled() && kp::get_p2p_1wg_g1_p29w2_override_for_test() == 1;
    kp::set_p2p_1wg_g1_p29w2_override_for_test(7);
    ok = ok && kp::p2p_1wg_g1_p29w2_enabled() && kp::get_p2p_1wg_g1_p29w2_override_for_test() == 1;
    kp::set_p2p_1wg_g1_p29w2_override_for_test(-5);
    ok = ok && kp::get_p2p_1wg_g1_p29w2_override_for_test() == -1 &&
         kp::p2p_1wg_g1_p29w2_enabled() == env_is_exact1("MAGNETO_Q4_P2P_1WG_G1_P29W2");
    kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
    ok = ok && kp::p2p_1wg_g1_p29w2_launches_for_test() == 0u;
    // MAGNETO_Q4_HC_DOWN_P29W2
    mq::set_hc_down_p29w2_override(0);
    ok = ok && !mq::qwen4_hc_down_p29w2_enabled() && mq::get_hc_down_p29w2_override() == 0;
    mq::set_hc_down_p29w2_override(1);
    ok = ok && mq::qwen4_hc_down_p29w2_enabled() && mq::get_hc_down_p29w2_override() == 1;
    mq::set_hc_down_p29w2_override(7);
    ok = ok && mq::qwen4_hc_down_p29w2_enabled() && mq::get_hc_down_p29w2_override() == 1;
    mq::set_hc_down_p29w2_override(-5);
    ok = ok && mq::get_hc_down_p29w2_override() == -1 &&
         mq::qwen4_hc_down_p29w2_enabled() == env_is_exact1("MAGNETO_Q4_HC_DOWN_P29W2");
    mq::reset_hc_down_p29w2_launches();
    ok = ok && mq::get_hc_down_p29w2_launches() == 0u;
    if (!ok) std::fprintf(stderr, "  FAIL p29w2 knobs (override / getter / env default / counter reset)\n");

    // P2P dispatch predicate: knob, G, mode 4, T range, and the P25 / WIDE / SHARD precedence.
    bool                  pok = true;
    kp::P2PAllReduceState st  = make_loopback_state();
    for (const uint32_t T : {1u, 2u, 4u, 5u, 8u, 16u}) {
        pin_nonshard(2, 1);
        pok = pok && kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T) &&
              kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) == (T <= kp::kP2P1wg2MaxTokens ? 2u : 1u);
        pin_nonshard(1, 1);
        pok = pok && kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T) && kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) == 1u;
        pin_nonshard(2, 0);  // knob off
        pok = pok && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T);
        pin_nonshard(4, 1);  // mode 4: G = 4 (legacy) up to kP2P1wg4MaxTokens, then G = 1 (P29W2)
        pok = pok && kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T) == (T > kp::kP2P1wg4MaxTokens);
        pin_nonshard(2, 1);
        kp::p2p_set_1wg_shard_override_for_test(1);  // SHARD_P18 (mode 2: every T is a 2-WG shard call) wins
        pok = pok && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T);
        pin_nonshard(2, 1);
        kp::p2p_set_1wg_wide_p20_override_for_test(1);  // WIDE_P20 wins
        pok = pok && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T) && kp::p2p_hc_write_norm_uses_1wg_wide(st, T);
        pin_nonshard(2, 1);
        kp::p2p_set_hc_norm_p25_override_for_test(1);  // P25 forced on wins
        pok = pok && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T);
    }
    pin_nonshard(2, 1);
    pok = pok && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, 0u) && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, 17u);
    pin_nonshard(0, 1);  // 1wg mode 0: the main channel
    pok = pok && !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, 4u);
    if (!pok) std::fprintf(stderr, "  FAIL p29w2 P2P dispatch predicate / precedence\n");
    ok = ok && pok;
    CHECK(ok);
    std::printf("  [p29w2] KNOBS (both knobs: override 0/1/7/-5, getters, env opt-in default 0, counter reset, mHC geometry "
                "constexpr, P2P predicate + P25 / WIDE / SHARD / mode-4 precedence): %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================================ 2. P2P LOOPBACK
// One loopback call on fresh buffers after a reset; *cnt = P29W2 launches of this call.
NormOut run_loopback(kp::P2PAllReduceState& st, const NormCase& c, uint32_t row0, uint32_t T, bool wire, bool rnd, int mode,
                     int p29w2, uint64_t* cnt) {
    const RankIo r{gpu.dev.get(), gpu.st};
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    pin_nonshard(mode, p29w2);
    const NormBufs b = make_norm_bufs(r, c, row0, T, 0);
    kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, norm_args(b, T, wire, rnd)));
    CHECK_OK(gpu.st->synchronize());
    if (cnt != nullptr) *cnt = kp::p2p_1wg_g1_p29w2_launches_for_test();
    return read_norm(r, st, b, T);
}

bool p2p_loopback_test(const NormCase& c) {
    kp::P2PAllReduceState st     = make_loopback_state();
    bool                  all_ok = true;

    // (a) P29W2 == legacy non-shard, modes 1 / 2 x every T / wire / round
    for (const int mode : {1, 2}) {
        for (const bool wire : {false, true}) {
            for (const bool rnd : {false, true}) {
                for (const uint32_t T : kTs) {
                    pin_nonshard(mode, 0);
                    const bool pred0 = !kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T);
                    pin_nonshard(mode, 1);
                    const bool     pred1 = kp::p2p_hc_write_norm_uses_1wg_g1_p29w2(st, T);
                    const uint32_t nidx  = idx_count(T);
                    uint64_t       c0 = 0u, c1 = 0u;
                    const NormOut  ref = run_loopback(st, c, 0u, T, wire, rnd, mode, 0, &c0);
                    const NormOut  opt = run_loopback(st, c, 0u, T, wire, rnd, mode, 1, &c1);
                    const bool     ok  = pred0 && pred1 && same_norm(opt, ref) && done_zero(opt) && done_zero(ref) &&
                                    seq_is(opt, nidx, 1u) && seq_is(ref, nidx, 1u) && opt.err == 0u && ref.err == 0u &&
                                    c0 == 0u && c1 == 1u;
                    if (!ok) {
                        std::fprintf(stderr,
                                     "  FAIL p29w2 P2P loopback mode=%d wire=%d round=%d T=%u: pred=%d/%d bits=%d done=%d/%d "
                                     "seq=%d/%d err=%u/%u cnt=%llu/%llu\n",
                                     mode, int(wire), int(rnd), T, int(pred0), int(pred1), int(same_norm(opt, ref)),
                                     int(done_zero(opt)), int(done_zero(ref)), int(seq_is(opt, nidx, 1u)),
                                     int(seq_is(ref, nidx, 1u)), opt.err, ref.err, static_cast<unsigned long long>(c0),
                                     static_cast<unsigned long long>(c1));
                    }
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
        }
    }

    // (b) rows_exact: every row of a T = 8 P29W2 call (G = 1) == a T = 1 P29W2 call (G = 2) on that token alone
    for (const bool wire : {false, true}) {
        const NormOut full = run_loopback(st, c, 0u, 8u, wire, wire, 2, 1, nullptr);
        bool          ok   = true;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const NormOut one = run_loopback(st, c, r, 1u, wire, wire, 2, 1, nullptr);
            ok = ok && same_rows(one.h, 0u, full.h, r, kRow) && same_rows(one.hn, 0u, full.hn, r, kRow);
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29w2 P2P rows_exact wire=%d\n", int(wire));
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (c) 7-call chain WITHOUT reset (h in place; G = 2 / G = 1 calls share channel indices 0..1): P29W2 1 / 0 / 1 / .. == all legacy
    {
        constexpr uint32_t kChainT[] = {1u, 8u, 2u, 5u, 4u, 8u, 1u};
        for (const bool wire : {false, true}) {
            const RankIo          r{gpu.dev.get(), gpu.st};
            kp::P2PAllReduceState sa = make_loopback_state();
            kp::P2PAllReduceState sb = make_loopback_state();
            const NormBufs        ba = make_norm_bufs(r, c, 0u, 8u, 0);
            const NormBufs        bb = make_norm_bufs(r, c, 0u, 8u, 0);
            kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
            bool     ok   = true;
            uint64_t want = 0u;
            for (uint32_t step = 0u; step < 7u; ++step) {
                const uint32_t            T  = kChainT[step];
                const std::vector<float>& xs = ((step & 1u) != 0u) ? c.x1 : c.x0;  // a fresh partial every call
                rup(r, ba.x, xs.data(), size_t(T) * kH);
                rup(r, bb.x, xs.data(), size_t(T) * kH);
                pin_nonshard(2, 0);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, sa, norm_args(ba, T, wire, true)));
                const int on = (step & 1u) == 0u ? 1 : 0;
                want += uint64_t(on);
                pin_nonshard(2, on);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, sb, norm_args(bb, T, wire, true)));
                CHECK_OK(gpu.st->synchronize());
                const NormOut oa = read_norm(r, sa, ba, 8u);
                const NormOut ob = read_norm(r, sb, bb, 8u);
                ok = ok && same_norm(oa, ob) && oa.seq == ob.seq && oa.err == 0u && ob.err == 0u && done_zero(ob);
            }
            ok = ok && kp::p2p_1wg_g1_p29w2_launches_for_test() == want;
            if (!ok) std::fprintf(stderr, "  FAIL p29w2 P2P 7-call mixed-T chain wire=%d\n", int(wire));
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // (d) [P23] trailing L2 warm-up blocks (MAGNETO_Q4_DEC_MHC_P2P_P23 = 1 with l2_warm set): P29W2 == legacy, warm counter both
    for (const uint32_t T : {1u, 8u}) {
        const RankIo r{gpu.dev.get(), gpu.st};
        DeviceBuffer warm = dalloc(64u << 10);
        NormOut      out[2];
        uint64_t     wc[2] = {0u, 0u}, pc[2] = {0u, 0u};
        for (const int opt : {0, 1}) {
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            pin_nonshard(2, opt);
            kp::p2p_set_dec_mhc_p2p_p23_override_for_test(1);
            kp::p2p_reset_dec_mhc_p2p_p23_warm_launches_for_test();
            kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
            const NormBufs         b = make_norm_bufs(r, c, 0u, T, 0);
            kp::P2PHcWriteNormArgs a = norm_args(b, T, true, true);
            a.l2_warm0               = warm.dev_ptr();
            a.l2_warm0_bytes         = 64u << 10;
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a));
            CHECK_OK(gpu.st->synchronize());
            wc[opt]  = kp::p2p_dec_mhc_p2p_p23_warm_launches_for_test();
            pc[opt]  = kp::p2p_1wg_g1_p29w2_launches_for_test();
            out[opt] = read_norm(r, st, b, T);
            kp::p2p_set_dec_mhc_p2p_p23_override_for_test(0);
        }
        const bool ok = same_norm(out[1], out[0]) && out[0].err == 0u && out[1].err == 0u && done_zero(out[1]) && wc[0] == 1u &&
                        wc[1] == 1u && pc[0] == 0u && pc[1] == 1u && seq_is(out[1], idx_count(T), 1u);
        if (!ok) {
            std::fprintf(stderr, "  FAIL p29w2 P2P P23 warm-up T=%u (warm=%llu/%llu p29w2=%llu/%llu)\n", T,
                         static_cast<unsigned long long>(wc[0]), static_cast<unsigned long long>(wc[1]),
                         static_cast<unsigned long long>(pc[0]), static_cast<unsigned long long>(pc[1]));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (e) bounded-spin TIMEOUT: rank 0 of a 2-rank state launched alone (the peer never posts). P29W2 must behave exactly like legacy:
    //     error word set, h and hn untouched, done_buf zeroed, seq1wg advanced; then a joint reset restores a clean channel.
    {
        const RankIo          r{gpu.dev.get(), gpu.st};
        kp::P2PAllReduceState s0, s1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &s0));
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 1, uint64_t(kTmax) * kH * 4u, 1u, &s1));
        CHECK_OK(kp::p2p_allreduce_connect(s0, s1));
        s0.spin_limit = 2000u;
        s1.spin_limit = 2000u;
        for (const uint32_t T : {1u, 8u}) {
            NormOut  out[2];
            uint64_t pc[2] = {0u, 0u};
            for (const int opt : {0, 1}) {
                CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, s0, *gpu.st, s1));
                pin_nonshard(2, opt);
                kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
                const NormBufs b = make_norm_bufs(r, c, 0u, T, 0);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, s0, norm_args(b, T, false, false)));
                CHECK_OK(gpu.st->synchronize());
                pc[opt]  = kp::p2p_1wg_g1_p29w2_launches_for_test();
                out[opt] = read_norm(r, s0, b, T);
            }
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, s0, *gpu.st, s1));
            std::vector<uint16_t> h_in(c.h.begin(), c.h.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kRow));
            bool                  hn_poison = true;
            for (const uint32_t v : out[1].hn) hn_poison = hn_poison && (v == 0xFFFFFFFFu);
            const bool ok = (out[0].err & kp::kP2PErrSpinTimeout) != 0u && (out[1].err & kp::kP2PErrSpinTimeout) != 0u &&
                            out[1].h == h_in && out[0].h == h_in && hn_poison && out[1].hn == out[0].hn && done_zero(out[0]) &&
                            done_zero(out[1]) && seq_is(out[0], idx_count(T), 1u) && seq_is(out[1], idx_count(T), 1u) &&
                            pc[0] == 0u && pc[1] == 1u;
            if (!ok) {
                std::fprintf(stderr, "  FAIL p29w2 P2P timeout T=%u: err=%u/%u h_untouched=%d/%d hn_poison=%d done=%d/%d\n", T,
                             out[0].err, out[1].err, int(out[0].h == h_in), int(out[1].h == h_in), int(hn_poison),
                             int(done_zero(out[0])), int(done_zero(out[1])));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
        uint32_t err = 0u;
        CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, s0, &err));
        CHECK(err == 0u);  // the joint reset cleared the error word
        all_ok = all_ok && err == 0u;
    }
    std::printf("  [p29w2] P2P loopback (modes 1/2 x T = 1/2/4/5/8 x wire x round: P29W2 == legacy, rows_exact, 7-call mixed-T "
                "chain, P23 warm, timeout): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 3. P2P GRAPH
bool p2p_graph_test(const NormCase& c) {
    bool all_ok = true;
    for (const uint32_t T : {1u, 8u}) {
        const bool            wire = (T == 8u);
        const bool            rnd  = (T == 8u);
        const RankIo          r{gpu.dev.get(), gpu.st};
        kp::P2PAllReduceState st   = make_loopback_state();
        kp::P2PAllReduceState sref = make_loopback_state();  // eager legacy reference, lock-stepped with the replays
        const NormBufs        b    = make_norm_bufs(r, c, 0u, T, 0);
        const NormBufs        bref = make_norm_bufs(r, c, 0u, T, 0);
        pin_nonshard(2, 1);
        kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, norm_args(b, T, wire, rnd)));
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = exec != nullptr && exec->valid() && kp::p2p_1wg_g1_p29w2_launches_for_test() == 1u;
        for (uint32_t rep = 0u; rep < 20u && exec != nullptr && exec->valid(); ++rep) {
            const uint32_t row0 = rep % (kTmax - T + 1u);  // different tokens every replay
            load_norm_bufs(r, b, c, row0, T, 0);
            CHECK_OK(gpu.st->launch_graph(*exec));
            CHECK_OK(gpu.st->synchronize());
            const NormOut g = read_norm(r, st, b, T);
            load_norm_bufs(r, bref, c, row0, T, 0);
            pin_nonshard(2, 0);
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, sref, norm_args(bref, T, wire, rnd)));
            CHECK_OK(gpu.st->synchronize());
            pin_nonshard(2, 1);
            const NormOut e    = read_norm(r, sref, bref, T);
            const bool    same = same_norm(g, e) && g.err == 0u && e.err == 0u && done_zero(g) &&
                              seq_is(g, idx_count(T), rep + 1u) && g.seq == e.seq;
            if (!same) std::fprintf(stderr, "  FAIL p29w2 P2P graph T=%u replay %u != eager legacy\n", T, rep);
            ok = ok && same;
        }
        ok = ok && kp::p2p_1wg_g1_p29w2_launches_for_test() == 1u;  // replays never bump the host counter
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29w2] P2P HipGraph (loopback, T = 1 [G = 2] F32 / 8 [G = 1] BF16 + round, capture P29W2 + 20 replays == eager "
                "legacy): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 4. P2P RANKS
// Two ranks (s0 rank 0 on r0, s1 rank 1 on r1): per (T, wire, round) the rank modes {L, L}, {P, P}, {P, L}, {L, P} after one joint
// reset; every mode must give rank0 == rank1 == the {L, L} pair bit for bit, err == 0 and seq == calls. `allow_serialized` (one GPU):
// a rank-0 timeout with a clean rank 1 means the GPU serialized the two streams -> WARN, reset, *skipped = true.
bool p2p_two_rank_test(const NormCase& c, const RankIo& r0, const RankIo& r1, kp::P2PAllReduceState& s0,
                       kp::P2PAllReduceState& s1, bool allow_serialized, const char* what, bool* skipped) {
    constexpr int kModes[4][2] = {{0, 0}, {1, 1}, {1, 0}, {0, 1}};
    bool          all_ok       = true;
    *skipped                   = false;
    for (const uint32_t T : kTs) {
        for (const bool wire : {false, true}) {
            for (const bool rnd : {false, true}) {
                CHECK_OK(kp::p2p_allreduce_reset(*r0.st, s0, *r1.st, s1));
                NormOut ref;
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    const NormBufs b0 = make_norm_bufs(r0, c, 0u, T, 0);
                    const NormBufs b1 = make_norm_bufs(r1, c, 0u, T, 1);
                    kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
                    pin_nonshard(2, kModes[mi][0]);
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r0.st, s0, norm_args(b0, T, wire, rnd)));
                    pin_nonshard(2, kModes[mi][1]);
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r1.st, s1, norm_args(b1, T, wire, rnd)));
                    CHECK_OK(r0.st->synchronize());
                    CHECK_OK(r1.st->synchronize());
                    const uint64_t cnt = kp::p2p_1wg_g1_p29w2_launches_for_test();
                    const NormOut  o0  = read_norm(r0, s0, b0, T);
                    const NormOut  o1  = read_norm(r1, s1, b1, T);
                    if (allow_serialized && o0.err == kp::kP2PErrSpinTimeout && o1.err == 0u) {
                        std::printf("  [WARN] p29w2 %s: streams serialized on one GPU (rank 0 timed out, rank 1 completed); "
                                    "two-rank coverage skipped\n",
                                    what);
                        CHECK_OK(kp::p2p_allreduce_reset(*r0.st, s0, *r1.st, s1));
                        *skipped = true;
                        return all_ok;
                    }
                    const uint64_t want = uint64_t(kModes[mi][0]) + uint64_t(kModes[mi][1]);
                    const uint32_t nidx = idx_count(T);
                    bool ok = o0.err == 0u && o1.err == 0u && same_norm(o0, o1) && done_zero(o0) && done_zero(o1) &&
                              seq_is(o0, nidx, mi + 1u) && seq_is(o1, nidx, mi + 1u) && cnt == want;
                    if (mi == 0u) {
                        ref = o0;
                    } else {
                        ok = ok && same_norm(o0, ref);
                    }
                    if (!ok) {
                        std::fprintf(stderr,
                                     "  FAIL p29w2 %s T=%u wire=%d round=%d modes={%d,%d}: r0==r1=%d ==ref=%d err=%u/%u cnt=%llu\n",
                                     what, T, int(wire), int(rnd), kModes[mi][0], kModes[mi][1], int(same_norm(o0, o1)),
                                     int(same_norm(o0, ref)), o0.err, o1.err, static_cast<unsigned long long>(cnt));
                    }
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
        }
    }
    return all_ok;
}

bool p2p_ranks_test(const NormCase& c) {
    bool all_ok = true;
    // (a) two ranks on ONE GPU (rank 1 on the transfer stream)
    {
        const RankIo          r0{gpu.dev.get(), gpu.st};
        const RankIo          r1{gpu.dev.get(), &gpu.dev->transfer_stream()};
        kp::P2PAllReduceState s0, s1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &s0));
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 1, uint64_t(kTmax) * kH * 4u, 1u, &s1));
        CHECK_OK(kp::p2p_allreduce_connect(s0, s1));
        s0.spin_limit = kSpin;
        s1.spin_limit = kSpin;
        bool       skipped = false;
        const bool ok      = p2p_two_rank_test(c, r0, r1, s0, s1, true, "two-rank (one GPU)", &skipped);
        CHECK_OK(r1.st->synchronize());
        std::printf("  [p29w2] P2P two ranks on one GPU (modes LL/PP/PL/LP, rank0 == rank1 == legacy): %s\n",
                    skipped ? "SKIPPED (serialized streams)" : (ok ? "PASS" : "FAIL"));
        all_ok = all_ok && ok;
    }
    // (b) real dual-GPU ranks (only when a second GPU with P2P in both directions is visible)
    std::unique_ptr<HipDevice> dev1;
    const Status               cs = HipDevice::create(1, 16ULL << 20, &dev1);
    CHECK_OK(gpu.dev->set_current());
    if (!cs.ok() || dev1 == nullptr) {
        std::printf("  [p29w2] P2P dual-GPU ranks: SKIPPED (< 2 HIP devices: %s)\n", cs.message.c_str());
        return all_ok;
    }
    const int32_t id0 = gpu.dev->caps().device_id;
    const int32_t id1 = dev1->caps().device_id;
    bool          c01 = false, c10 = false;
    CHECK_OK(gpu.dev->can_access_peer(id1, &c01));
    CHECK_OK(dev1->can_access_peer(id0, &c10));
    if (!c01 || !c10) {
        std::printf("  [p29w2] P2P dual-GPU ranks: SKIPPED (P2P unavailable 0->1 %d, 1->0 %d)\n", int(c01), int(c10));
        CHECK_OK(gpu.dev->set_current());
        return all_ok;
    }
    CHECK_OK(gpu.dev->enable_peer_access(id1));
    CHECK_OK(dev1->enable_peer_access(id0));
    {
        const RankIo          r0{gpu.dev.get(), gpu.st};
        const RankIo          r1{dev1.get(), &dev1->compute_stream()};
        kp::P2PAllReduceState s0, s1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kTmax) * kH * 4u, 1u, &s0));
        CHECK_OK(kp::p2p_allreduce_create(*dev1, 1, uint64_t(kTmax) * kH * 4u, 1u, &s1));
        CHECK_OK(kp::p2p_allreduce_connect(s0, s1));
        s0.spin_limit = kSpin;
        s1.spin_limit = kSpin;
        bool skipped  = false;
        bool ok       = p2p_two_rank_test(c, r0, r1, s0, s1, false, "dual-GPU", &skipped);

        // paired single-device HipGraphs (P29W2 on both ranks), 20 replays interleaved with the eager legacy pair on the same states
        for (const uint32_t T : {8u, 1u}) {
            CHECK_OK(kp::p2p_allreduce_reset(*r0.st, s0, *r1.st, s1));
            const NormBufs b0 = make_norm_bufs(r0, c, 0u, T, 0);
            const NormBufs b1 = make_norm_bufs(r1, c, 0u, T, 1);
            pin_nonshard(2, 1);
            kp::reset_p2p_1wg_g1_p29w2_launches_for_test();
            std::unique_ptr<HipGraphExec> g0, g1;
            CHECK_OK(gpu.dev->set_current());
            CHECK_OK(r0.st->begin_capture());
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r0.st, s0, norm_args(b0, T, true, false)));
            CHECK_OK(r0.st->end_capture(&g0));
            CHECK_OK(dev1->set_current());
            CHECK_OK(r1.st->begin_capture());
            CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r1.st, s1, norm_args(b1, T, true, false)));
            CHECK_OK(r1.st->end_capture(&g1));
            CHECK_OK(gpu.dev->set_current());
            const bool graphs = g0 != nullptr && g1 != nullptr && g0->valid() && g1->valid();
            ok                = ok && graphs && kp::p2p_1wg_g1_p29w2_launches_for_test() == 2u;
            uint64_t calls    = 0u;
            for (uint32_t rep = 0u; rep < 20u && graphs; ++rep) {
                const uint32_t row0 = rep % (kTmax - T + 1u);
                load_norm_bufs(r0, b0, c, row0, T, 0);
                load_norm_bufs(r1, b1, c, row0, T, 1);
                CHECK_OK(r0.st->launch_graph(*g0));
                CHECK_OK(r1.st->launch_graph(*g1));
                CHECK_OK(r0.st->synchronize());
                CHECK_OK(r1.st->synchronize());
                ++calls;
                const NormOut gr0 = read_norm(r0, s0, b0, T);
                const NormOut gr1 = read_norm(r1, s1, b1, T);
                load_norm_bufs(r0, b0, c, row0, T, 0);
                load_norm_bufs(r1, b1, c, row0, T, 1);
                pin_nonshard(2, 0);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r0.st, s0, norm_args(b0, T, true, false)));
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*r1.st, s1, norm_args(b1, T, true, false)));
                CHECK_OK(r0.st->synchronize());
                CHECK_OK(r1.st->synchronize());
                pin_nonshard(2, 1);
                ++calls;
                const NormOut er0  = read_norm(r0, s0, b0, T);
                const NormOut er1  = read_norm(r1, s1, b1, T);
                const bool    same = gr0.err == 0u && gr1.err == 0u && er0.err == 0u && er1.err == 0u && same_norm(gr0, gr1) &&
                                  same_norm(gr0, er0) && same_norm(er0, er1) && seq_is(er0, idx_count(T), calls) &&
                                  seq_is(er1, idx_count(T), calls);
                if (!same) std::fprintf(stderr, "  FAIL p29w2 dual-GPU paired graph T=%u replay %u\n", T, rep);
                ok = ok && same;
            }
            ok = ok && kp::p2p_1wg_g1_p29w2_launches_for_test() == 2u;
        }
        CHECK(ok);
        std::printf("  [p29w2] P2P dual-GPU ranks (modes LL/PP/PL/LP + paired HipGraphs x 20, rank0 == rank1 == legacy): %s\n",
                    ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    CHECK_OK(gpu.dev->set_current());
    return all_ok;
}

// ================================================================================================================ 5. MHC DOWN
constexpr size_t   kMN    = size_t(kQ4HcCount) * kQ4Hidden;  // 8192
constexpr size_t   kMH    = kQ4Hidden;                       // 2048
constexpr size_t   kMHC   = kQ4HcCount;                      // 4
constexpr size_t   kMLR   = kQ4HcLowrank;                    // 256
constexpr uint32_t kMPool = 16u;

// Pin the production Class X SIMT decode dispatch (every opt-in experimental path off; W10 + DOWN_P18 on; MT8 = 0 so hc_collapse at
// T >= 2 runs the standalone norm + launch_down_x_i8) and the P29W2 down knob.
void pin_mhc(int p29w2) {
    mq::set_mhc_dec_i8_p24_override(0);
    mq::set_dec_mhc_p2p_p23_override(0);
    mq::set_mhc_dec_fast_p22_override(0);
    mq::set_mhc_dec_occ_p21_override(0);
    mq::set_mhc_cu_p25_override(0);
    mq::set_hc_wn_down_p25_override(0);
    mq::qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    mq::qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    mq::q4_set_hc_dec_wmma_p17_override_for_test(0);
    mq::qwen4_hc_set_du_64wg_p17_override_for_test(0);
    mq::hc_set_wmma_exact_override_for_test(0);
    mq::hc_set_int8_direct_override_for_test(0);
    mq::hc_set_mt_wmma_override_for_test(0);
    mq::hc_set_t1_vec16_override_for_test(1);
    mq::hc_set_x_mtile_override_for_test(1);
    mq::hc_set_mt_opt_override_for_test(1);
    mq::hc_set_mt8_override_for_test(0);
    mq::hc_set_mt_wide_override_for_test(1);
    mq::hc_set_fuse_write_norm_override_for_test(1);
    mq::hc_set_norm_x_override_for_test(-1);
    mq::qwen4_hc_set_dec_w10_override_for_test(1);
    mq::qwen4_hc_set_dec_w12_override_for_test(0);
    mq::qwen4_hc_set_dec_w15_override_for_test(0);
    mq::q4_set_hc_down_p18_override_for_test(1);
    mq::q4_set_hc_up_p18_override_for_test(0);
    mq::set_hc_down_p29w2_override(p29w2);
}

struct MhcBufs {
    DeviceBuffer nw, wd, wu, wi, wd_i8, wd_s, wu_i8, wu_s;
    HcWeights    hw;
};

void make_mhc_weights(Rng& rg, MhcBufs& b) {
    const auto nw_b = uni_bf16(rg, kMN, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, kMLR * kMN, 1.0 / std::sqrt(static_cast<double>(kMN)));
    const auto wu_b = rand_bf16(rg, kMN * kMLR, 3.0 / std::sqrt(static_cast<double>(kMLR)));
    const auto wi_b = rand_bf16(rg, kMHC * kMN, 3.0 / std::sqrt(static_cast<double>(kMN)));
    b.nw    = dup(nw_b);
    b.wd    = dup(wd_b);
    b.wu    = dup(wu_b);
    b.wi    = dup(wi_b);
    b.wd_i8 = dalloc(kMLR * kMN);
    b.wd_s  = dalloc(kMLR * 4u);
    b.wu_i8 = dalloc(kMN * kMLR);
    b.wu_s  = dalloc(kMN * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wd.view(), b.wd_i8.view(), b.wd_s.view(), uint32_t(kMLR), uint32_t(kMN)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wu.view(), b.wu_i8.view(), b.wu_s.view(), uint32_t(kMN), uint32_t(kMLR)));
    sync();
    b.hw = HcWeights{b.nw.view(),    b.wd.view(),   b.wu.view(),    b.wi.view(),   b.wd_i8.view(), b.wd_s.view(),
                     b.wu_i8.view(), b.wu_s.view(), uint32_t(kMH),  uint32_t(kMHC), uint32_t(kMLR)};
}

// h pool [kMPool, 4, 2048] BF16 with edge rows: 0 = zero, 3 = BF16 subnormals, 5 = large, 7 = all-negative, 11 = outliers.
std::vector<uint16_t> make_mhc_pool(Rng& rg) {
    std::vector<uint16_t> h = rand_bf16(rg, size_t(kMPool) * kMN, 1.5);
    for (size_t i = 0; i < kMN; ++i) h[size_t(0u) * kMN + i] = uint16_t(0u);
    for (size_t i = 0; i < kMN; ++i) h[size_t(3u) * kMN + i] = static_cast<uint16_t>((i & 1u) ? 0x8001u : 0x0001u);
    for (size_t i = 0; i < kMN; ++i) h[size_t(5u) * kMN + i] = f2b(static_cast<float>(rg.gauss() * 1.0e4));
    for (size_t i = 0; i < kMN; ++i) h[size_t(7u) * kMN + i] = f2b(-std::fabs(static_cast<float>(rg.gauss() * 2.0) + 0.05f));
    for (size_t s = 0; s < kMHC; ++s) h[size_t(11u) * kMN + s * kMH + (s * 37u + 13u)] = f2b((s & 1u) ? -3.0e4f : 3.0e4f);
    return h;
}

struct MhcOut {
    std::vector<uint16_t> xh, xr, xm;    // x of read_from_hn / read / mixer
    std::vector<float>    injh, injr;    // inj of read_from_hn / read
    std::vector<float>    dwsh, dwsr, dwsm;
    uint64_t              p29w2 = 0, p18 = 0, p21 = 0;
};

bool same_mhc(const MhcOut& a, const MhcOut& b) {
    return same_vec(a.xh, b.xh) && same_vec(a.xr, b.xr) && same_vec(a.xm, b.xm) && same_vec(a.injh, b.injh) &&
           same_vec(a.injr, b.injr) && same_vec(a.dwsh, b.dwsh) && same_vec(a.dwsr, b.dwsr) && same_vec(a.dwsm, b.dwsm);
}

// Rows [row0, row0 + T) of the pool through (1) launch_hc_norm_w32_x + launch_hc_read_from_hn (TP = 2 route, inj != nullptr),
// (2) launch_hc_read (inj != nullptr), (3) launch_hc_mixer (inj == nullptr). Counters are the totals of the 3 calls.
MhcOut run_mhc(const HcWeights& hw, const std::vector<uint16_t>& pool, uint32_t row0, uint32_t T, int p29w2, int occ_p21) {
    pin_mhc(p29w2);
    mq::set_mhc_dec_occ_p21_override(occ_p21);
    mq::reset_hc_down_p29w2_launches();
    mq::q4_hc_p18_reset_launches_for_test();
    mq::reset_mhc_dec_occ_p21_launches();
    const uint64_t        wsb      = hc_write_read_workspace_bytes(T);
    const uint64_t        hn_bytes = q4_align256(uint64_t(T) * kMN * 4u);
    std::vector<uint16_t> h0(pool.begin() + static_cast<std::ptrdiff_t>(size_t(row0) * kMN),
                             pool.begin() + static_cast<std::ptrdiff_t>(size_t(row0 + T) * kMN));
    DeviceBuffer dh   = dup(h0);
    DeviceBuffer ws   = dalloc(wsb, false);
    DeviceBuffer dx   = dalloc(uint64_t(T) * kMH * 2u, false);
    DeviceBuffer dinj = dalloc(uint64_t(T) * kMHC * 4u, false);
    MhcOut       o;
    // 1. TP = 2 route: norm -> read_from_hn
    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
    CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
    CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kMHC * 4u));
    CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, dh.view(), ws.view(), T, kQ4RmsEps));
    CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
    sync();
    o.xh   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.injh = dl<float>(dinj.view(), size_t(T) * kMHC);
    o.dwsh = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    // 2. launch_hc_read
    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
    CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
    CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kMHC * 4u));
    CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
    sync();
    o.xr   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.injr = dl<float>(dinj.view(), size_t(T) * kMHC);
    o.dwsr = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    // 3. launch_hc_mixer (inj == nullptr)
    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
    CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
    CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dx.view(), ws.view(), T, kQ4RmsEps));
    sync();
    o.xm   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.dwsm = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    o.p29w2 = mq::get_hc_down_p29w2_launches();
    o.p18   = mq::q4_hc_down_p18_launches_for_test();
    o.p21   = mq::get_mhc_dec_occ_p21_down_launches();
    return o;
}

bool mhc_down_test(Rng& rg) {
    MhcBufs mb;
    make_mhc_weights(rg, mb);
    const std::vector<uint16_t> pool   = make_mhc_pool(rg);
    bool                        all_ok = true;

    // (a) P29W2 1 vs 0: slot T = 5..8 (fires on all 3 routes) and fallback T = 1 / 2 / 4 / 9 / 16 (never fires)
    for (const uint32_t T : {5u, 6u, 7u, 8u, 1u, 2u, 4u, 9u, 16u}) {
        const bool     slot = T >= 5u && T <= 8u;
        const uint32_t row0 = (T <= 8u) ? 3u : 0u;  // T <= 8 windows start at the subnormal row (covers rows 3, 5, 7, 11 at T = 8 + 1)
        const MhcOut   off  = run_mhc(mb.hw, pool, row0, T, 0, 0);
        const MhcOut   on   = run_mhc(mb.hw, pool, row0, T, 1, 0);
        const uint64_t want = slot ? 3u : 0u;
        const bool     ok   = same_mhc(on, off) && off.p29w2 == 0u && on.p29w2 == want && on.p18 == off.p18 &&
                        on.p18 == want && on.p21 == 0u;
        if (!ok) {
            std::fprintf(stderr, "  FAIL p29w2 mHC down T=%u: bits=%d p29w2=%llu/%llu p18=%llu/%llu (want %llu)\n", T,
                         int(same_mhc(on, off)), static_cast<unsigned long long>(off.p29w2),
                         static_cast<unsigned long long>(on.p29w2), static_cast<unsigned long long>(off.p18),
                         static_cast<unsigned long long>(on.p18), static_cast<unsigned long long>(want));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (b) rows_exact: every row of a T = 8 P29W2 call == the T = 1 call of that row (x, inj, dws; all three routes)
    {
        constexpr uint32_t kRow0 = 4u;  // rows 4..11: incl. the large (5), all-negative (7) and outlier (11) rows
        const MhcOut       full  = run_mhc(mb.hw, pool, kRow0, 8u, 1, 0);
        bool               ok    = full.p29w2 == 3u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const MhcOut one = run_mhc(mb.hw, pool, kRow0 + r, 1u, 1, 0);
            ok = ok && same_rows(one.xh, 0u, full.xh, r, kMH) && same_rows(one.xr, 0u, full.xr, r, kMH) &&
                 same_rows(one.xm, 0u, full.xm, r, kMH) && same_rows(one.injh, 0u, full.injh, r, kMHC) &&
                 same_rows(one.injr, 0u, full.injr, r, kMHC) && same_rows(one.dwsh, 0u, full.dwsh, r, kMLR) &&
                 same_rows(one.dwsr, 0u, full.dwsr, r, kMLR) && same_rows(one.dwsm, 0u, full.dwsm, r, kMLR);
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29w2 mHC down rows_exact (T = 8 rows vs T = 1)\n");
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (c) [P21] precedence: an explicitly opted-in MAGNETO_Q4_MHC_DEC_OCC_P21 keeps the slot (k_hc_down_x_i8_wide_p21), same bits
    {
        const MhcOut ref = run_mhc(mb.hw, pool, 0u, 8u, 0, 0);
        const MhcOut p21 = run_mhc(mb.hw, pool, 0u, 8u, 1, 1);
        const bool   ok  = same_mhc(p21, ref) && p21.p29w2 == 0u && p21.p21 == 3u && p21.p18 == 3u;
        if (!ok) {
            std::fprintf(stderr, "  FAIL p29w2 mHC down P21 precedence: bits=%d p29w2=%llu p21=%llu\n", int(same_mhc(p21, ref)),
                         static_cast<unsigned long long>(p21.p29w2), static_cast<unsigned long long>(p21.p21));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (d) HipGraph: norm + read_from_hn captured with P29W2 = 1 at T = 8 (counter +1 at capture), 5 replays on new rows == eager P29W2 = 0
    {
        constexpr uint32_t T        = 8u;
        const uint64_t     wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t     hn_bytes = q4_align256(uint64_t(T) * kMN * 4u);
        DeviceBuffer       dh       = dalloc(uint64_t(T) * kMN * 2u, false);
        DeviceBuffer       ws       = dalloc(wsb, false);
        DeviceBuffer       dx       = dalloc(uint64_t(T) * kMH * 2u, false);
        DeviceBuffer       dinj     = dalloc(uint64_t(T) * kMHC * 4u, false);
        pin_mhc(1);
        mq::reset_hc_down_p29w2_launches();
        upload_bytes(dh.view(), pool.data(), uint64_t(T) * kMN * 2u);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, mb.hw, dh.view(), ws.view(), T, kQ4RmsEps));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, mb.hw, dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = exec != nullptr && exec->valid() && mq::get_hc_down_p29w2_launches() == 1u;
        for (uint32_t rep = 0u; rep < 5u && exec != nullptr && exec->valid(); ++rep) {
            const uint32_t row0 = rep + 1u;  // row0 + T <= kMPool
            upload_bytes(dh.view(), pool.data() + size_t(row0) * kMN, uint64_t(T) * kMN * 2u);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            const auto gx   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
            const auto ginj = dl<float>(dinj.view(), size_t(T) * kMHC);
            const auto gdws = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
            const MhcOut e  = run_mhc(mb.hw, pool, row0, T, 0, 0);  // eager P29W2 = 0 (re-pins; the graph keeps its capture choice)
            const bool same = same_vec(gx, e.xh) && same_vec(ginj, e.injh) && same_vec(gdws, e.dwsh) && e.p29w2 == 0u;
            if (!same) std::fprintf(stderr, "  FAIL p29w2 mHC down graph replay %u != eager P29W2 = 0\n", rep);
            ok = ok && same;
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29w2] mHC down (read_from_hn / read / mixer: T = 5..8 P29W2 == P18, fallback T = 1/2/4/9/16, rows_exact, P21 "
                "precedence, HipGraph capture + 5 replays): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

} // namespace p29w2_test

// ==================================================================================================================== ENTRY
[[maybe_unused]] inline bool qwen4_p29w2_p2p_mhc_gpu_test() {
    namespace pt = p29w2_test;
    const pt::Guard guard;
    std::printf("[p29w2] MAGNETO_Q4_P2P_1WG_G1_P29W2 (1wg non-shard G = 1 / 2) + MAGNETO_Q4_HC_DOWN_P29W2 (8-row wide down), 0-bit-diff "
                "vs legacy\n");
    Rng                rg(0x29A2B2C3ULL);
    const pt::NormCase nc = pt::make_norm_case(rg);
    bool               ok = pt::knobs_test();
    ok                    = pt::p2p_loopback_test(nc) && ok;
    ok                    = pt::p2p_graph_test(nc) && ok;
    ok                    = pt::p2p_ranks_test(nc) && ok;
    ok                    = pt::mhc_down_test(rg) && ok;
    std::printf("[p29w2] %s\n", ok ? "ALL PASS" : "FAILURES (see above)");
    return ok;
}

// Alias entry point (same run).
[[maybe_unused]] inline bool run_p29w2_p2p_mhc_tests() { return qwen4_p29w2_p2p_mhc_gpu_test(); }
