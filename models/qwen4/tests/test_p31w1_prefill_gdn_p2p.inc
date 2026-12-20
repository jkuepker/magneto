// models/qwen4/tests/test_p31w1_prefill_gdn_p2p.inc -- [P31 Wave 1] prefill P2P / decode multi-WG P2P / prefill GDN (gfx1201):
//   * MAGNETO_Q4_PF_P2P_BULK_ALL_P31 : P2PHcWriteRoute::BulkPipeP31 inside launch_p2p_allreduce_hc_write (4-chunk mode-4 pipe protocol,
//                                      mode 1 = the caller's exact wire (F32 / BF16), mode 2 = INT8 for BF16-wire calls)
//   * MAGNETO_Q4_DEC_P2P_MWG_P31     : k_p2p_allreduce_hc_write_norm_mwg_p31 (4 WGs / token, own `mwg` sub-channel)
//   * MAGNETO_Q4_PF_GDN_P31          : k_gdn_chunk_prep_p20<false> + k_gdn_chunk_scan<7, true, true, true> in the W17 slots
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness helpers (gpu, sync,
// dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, iota_i, make_batch, gdn_gen, gdn_upload, gdn_run, kPinnedCap, CHECK,
// CHECK_OK, g_failures) -- i.e. after `#include "test_p30w2_prefill_attn.inc"`. It briefly closes the anonymous namespace to include the
// kernel headers and redeclare hooks verbatim, then reopens it. Every helper lives in `p31w1_gp_test`; an RAII guard restores every
// override this suite touches to -1 (also on early exit / failed CHECKs).
//
// WIRING (coordinator, 3 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p30w2_prefill_attn.inc"` (before the closing `} // namespace`):
//          #include "test_p31w1_prefill_gdn_p2p.inc"
//   2. in main(), next to the other startup pins (all three P31 knobs default ON: pin them OFF so every legacy P2P / GDN suite keeps
//      its exact route, counters and bits, and a P31 defect can only surface in this suite):
//          k_p2p::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
//          k_p2p::p2p_set_dec_mwg_p31_override_for_test(0);
//          qwen4_gdn_set_pf_p31_override_for_test(0);
//   3. at the end of main(), after `p30w2_prefill_attn_gpu_test();`:
//          k_p2p::p2p_set_pf_p2p_bulk_all_p31_override_for_test(-1);
//          k_p2p::p2p_set_dec_mwg_p31_override_for_test(-1);
//          qwen4_gdn_set_pf_p31_override_for_test(-1);
//          CHECK(qwen4_p31w1_prefill_gdn_p2p_gpu_test());
//
// Asserts (entry point `bool qwen4_p31w1_prefill_gdn_p2p_gpu_test()`, true iff no CHECK of this suite failed):
//   K.  Knobs: every override normalizes (-5 / 0 / 1 / 2 / 7), env defaults (all three ON unless exactly "0"), counter resets.
//   M1. mwg vs legacy 1wg, single-GPU LOOPBACK: T = 1, 2, 3, 4, 5, 8, 12, 16 x round {0, 1} x wire {F32, BF16} x [P23] warm-up
//       {off, on}: h' and hn BIT-identical to the legacy kernel, done_buf zeroed, error word 0, mwg counter +1 per forced launch,
//       p2p_hc_write_norm_uses_mwg_p31 true when forced, the default (-1) dispatch engages it for T >= min iff the env default is on.
//   M2. Dual rank on ONE GPU (rank 0: compute stream, rank 1: transfer stream) and, when >= 2 GPUs with P2P are visible, dual GPU:
//       32 back-to-back iterations (no sync in between) cycling T = 4, 5, 8, 16, 1, 2, 3, 13 / round / wire / warm-up, with legacy 1wg
//       calls and main-channel BF16 AllReduces interleaved on the SAME states: every h' / hn == the legacy reference (computed first),
//       rank0 == rank1, main-channel sums == the host sum, error words 0, no hang (spin_limit set).
//   B1. Bulk P31, dual rank on one GPU, H = 2048 and H = 512, T = 256, 259, 300, 640, 1031 x round {0, 1} x wire {F32, BF16}:
//       route == BulkPipeP31 with the expected wire, h BIT-identical to the legacy reference (F32: vec8; BF16 mode 1: wbf16; BF16 mode 2:
//       mode-3 BulkI8), rank0 == rank1, per-wire counters; not taken: captured stream, recurrent, T below the minimum, the state's copy
//       stream as launch stream, override 0; the unpinned default (-1) yields while a legacy prefill-route override is pinned.
//   B2. 16-iteration cross-mode stress on the same dual-rank states (no sync in between): P31 mode 1 / mode 2, legacy BulkI8 (mode 3),
//       mode-4 pipe, BulkF32, main-channel wbf16 interleaved: every h == its sequential reference, rank0 == rank1, error words 0.
//   G.  GDN (W17 slots pinned, P19 slicing): TP = 2 / TP = 1 head counts, T = 64 / 65 / 300 / 1000 / 2048, carried and fresh state,
//       ragged batches: P31 prep + scan / prep only / scan only vs the pinned w10<true> + scan<6, t, t, t> path: S BIT-identical in
//       every mode, prep only: W / U BIT-identical and P within 1e-4 (un-sliced), o within 2e-3 of the pinned path and within 5e-3 /
//       max(2e-3, 1.5 x pinned) of the exact recurrent step, 0 nonfinite; counters; HipGraph capture + 2 replays == eager; default
//       routing engages iff the env mode is non-zero.
// Not covered here (needs tatooine): rocprofv3 timings, the ISA PRIV / VSP / SSP / VGPR / LDS audit of the new kernels, KL21 of the
// lossy modes (P31 bulk mode 2, the FP16 P v' of the GDN scan), and the wired engine.

} // namespace
#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_gdn_wmma.hpp"
#include "p2p_allreduce.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// GDN hooks (defined in qwen4_gdn_wmma.hip; verbatim redeclarations, duplicates of earlier .inc declarations are legal).
void     gdn_set_w15_override_for_test(int mode);
void     gdn_set_w16_override_for_test(int mode);
void     gdn_set_w17_override_for_test(int mode);
uint64_t qwen4_gdn_w17_prep_launches_for_test();
uint64_t qwen4_gdn_w17_scan_launches_for_test();
void     qwen4_gdn_reset_w17_launches_for_test();
void     qwen4_gdn_set_prep_wmma_p20_override_for_test(int mode);
void     qwen4_gdn_set_scan_opt_p20_override_for_test(int mode);
void     qwen4_gdn_set_subchunk_p19_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {
namespace p31w1_gp_test {

namespace kp = ::magneto::k_p2p;

constexpr uint32_t kH   = kp::kP2PNormHidden;  // 2048
constexpr uint32_t kHc  = kp::kP2PNormHc;      // 4
constexpr uint64_t kSpin = 4000000u;           // bounded spins: a protocol bug fails instead of hanging

// ---- override hygiene -----------------------------------------------------------------------------------------------------
[[maybe_unused]] void p2p_reset_overrides() {
    kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(-1);
    kp::p2p_set_dec_mwg_p31_override_for_test(-1);
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(-1);
    kp::p2p_set_prefill_mode_override_for_test(-1);
    kp::p2p_set_bulk_opt_override_for_test(-1);
    kp::p2p_set_sdma_bulk_p17_override_for_test(-1);
    kp::p2p_set_vec8_chunk_override_for_test(-1);
    kp::p2p_set_bulk_attn_p19_override_for_test(-1);
    kp::p2p_set_8k_bulk_p20_override_for_test(-1);
    kp::p2p_set_pipe_chunks_override_for_test(-1);
    kp::p2p_set_1wg_override_for_test(-1);
    kp::p2p_set_1wg_shard_override_for_test(-1);
    kp::p2p_set_1wg_wide_p20_override_for_test(-1);
    kp::p2p_set_1wg_opt_p29_override_for_test(-1);
    kp::set_p2p_1wg_g1_p29w2_override_for_test(-1);
    kp::p2p_set_1wg_prefetch_override_for_test(-1);
    kp::p2p_set_dec_mhc_p2p_p23_override_for_test(-1);
}

[[maybe_unused]] void gdn_reset_overrides() {
    qwen4_gdn_set_pf_p31_override_for_test(-1);
    qwen4_gdn_set_prep_p31w2_override_for_test(-1);
    qwen4_gdn_set_scan6_opt_p31w2_override_for_test(-1);
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(-1);
    qwen4_gdn_set_pf_p27_override_for_test(-1);
    qwen4_gdn_set_pf_p23_override_for_test(-1);
    qwen4_gdn_set_scan_p22_override_for_test(-1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(-1);
    qwen4_gdn_set_scan_opt_p20_override_for_test(-1);
    gdn_set_w15_override_for_test(-1);
    gdn_set_w16_override_for_test(-1);
    gdn_set_w17_override_for_test(-1);
    qwen4_gdn_set_subchunk_p19_override_for_test(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        p2p_reset_overrides();
        gdn_reset_overrides();
        kp::p2p_reset_pf_p2p_bulk_all_p31_launches_for_test();
        kp::p2p_reset_dec_mwg_p31_launches_for_test();
        qwen4_gdn_reset_pf_p31_launches_for_test();
        qwen4_gdn_reset_prep_p31w2_launches_for_test();
        qwen4_gdn_reset_scan6_opt_p31w2_launches_for_test();
    }
};

[[maybe_unused]] bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

// ---- per-rank device context (rank 1 may live on a second GPU) ----------------------------------------------------------------
struct RankCtx {
    HipDevice*                dev = nullptr;
    HipStream*                st  = nullptr;
    kp::P2PAllReduceState*    s   = nullptr;
};

[[maybe_unused]] DeviceBuffer ralloc(const RankCtx& r, uint64_t bytes) {
    DeviceBuffer b;
    CHECK_OK(r.dev->set_current());
    CHECK_OK(r.dev->alloc_device(bytes == 0u ? 256u : bytes, &b));
    return b;
}

template <class T>
[[maybe_unused]] DeviceBuffer rup(const RankCtx& r, const std::vector<T>& v) {
    DeviceBuffer b = ralloc(r, v.size() * sizeof(T));
    if (b.valid() && !v.empty()) CHECK_OK(r.st->upload_sync(v.data(), b.view(), v.size() * sizeof(T)));
    return b;
}

template <class T>
[[maybe_unused]] std::vector<T> rdl(const RankCtx& r, const DeviceView& v, size_t n) {
    std::vector<T> out(n);
    CHECK_OK(r.dev->set_current());
    if (n != 0u) CHECK_OK(r.st->download_sync(v, out.data(), n * sizeof(T)));
    return out;
}

[[maybe_unused]] void rsync(const RankCtx& r) {
    CHECK_OK(r.dev->set_current());
    CHECK_OK(r.st->synchronize());
}

[[maybe_unused]] uint32_t rerr(const RankCtx& r) {
    uint32_t e = 0u;
    CHECK_OK(r.dev->set_current());
    CHECK_OK(kp::p2p_allreduce_read_error(*r.st, *r.s, &e));
    return e;
}

[[maybe_unused]] std::vector<float> rand_f32(Rng& rg, size_t n, double scale) {
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(rg.gauss() * scale);
    return v;
}

template <class T>
[[maybe_unused]] bool same_vec(const std::string& what, const std::vector<T>& a, const std::vector<T>& b) {
    const bool ok = a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    CHECK(ok);
    if (!ok) {
        size_t      i  = 0;
        const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
        const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
        const size_t nb = std::min(a.size(), b.size()) * sizeof(T);
        while (i < nb && pa[i] == pb[i]) ++i;
        std::fprintf(stderr, "  p31w1 MISMATCH [%s]: first diff at byte %zu of %zu\n", what.c_str(), i, nb);
    }
    return ok;
}

// ============================================================================================================== decode mwg helpers
struct NormCase {
    uint32_t              T     = 0u;
    bool                  round = false, wire = false, warm = false;
    std::vector<float>    x0, x1, inj;
    std::vector<uint16_t> h0, nw;
};

struct NormBufs {
    DeviceBuffer x, h, inj, nw, hn, done;
};

[[maybe_unused]] NormCase make_norm_case(Rng& rg, uint32_t T, bool round, bool wire, bool warm) {
    NormCase c;
    c.T     = T;
    c.round = round;
    c.wire  = wire;
    c.warm  = warm;
    c.x0    = rand_f32(rg, size_t(T) * kH, 1.0);
    c.x1    = rand_f32(rg, size_t(T) * kH, 1.0);
    c.inj   = rand_f32(rg, size_t(T) * kHc, 0.5);
    c.h0    = rand_bf16(rg, size_t(T) * kHc * kH, 1.0);
    c.nw    = rand_bf16(rg, size_t(kHc) * kH, 0.1);
    return c;
}

// Fresh buffers of one rank for one call (h is updated in place, so every call gets its own copy of h0).
[[maybe_unused]] NormBufs make_norm_bufs(const RankCtx& r, const NormCase& c, uint32_t rank) {
    NormBufs b;
    b.x   = rup(r, rank == 0u ? c.x0 : c.x1);
    b.h   = rup(r, c.h0);
    b.inj = rup(r, c.inj);
    b.nw  = rup(r, c.nw);
    b.hn  = ralloc(r, uint64_t(c.T) * kHc * kH * 4u);
    b.done = rup(r, std::vector<uint32_t>(64u, 0xA5A5A5A5u));
    CHECK_OK(r.st->memset_async(b.hn.view(), 0xFF, b.hn.size()));
    return b;
}

// One launch_p2p_allreduce_hc_write_norm of rank r with the mwg override `mwg_ov` (read at launch: per-call switching is legal).
[[maybe_unused]] Status run_norm(const RankCtx& r, NormBufs& b, const NormCase& c, int mwg_ov) {
    kp::p2p_set_dec_mwg_p31_override_for_test(mwg_ov);
    kp::P2PHcWriteNormArgs a;
    a.input      = b.x.view();
    a.h          = b.h.view();
    a.inj        = b.inj.view();
    a.norm_w     = b.nw.view();
    a.hn         = b.hn.view();
    a.num_tokens = c.T;
    a.hidden     = kH;
    a.hc         = kHc;
    a.eps        = 1e-6f;
    a.round_bf16 = c.round;
    a.wire_bf16  = c.wire;
    a.done_buf   = b.done.dev_ptr();
    if (c.warm) {
        a.l2_warm0       = b.nw.dev_ptr();
        a.l2_warm0_bytes = b.nw.size();
    }
    CHECK_OK(r.dev->set_current());
    return kp::launch_p2p_allreduce_hc_write_norm(*r.st, *r.s, a);
}

struct NormOut {
    std::vector<uint16_t> h;
    std::vector<float>    hn;
    std::vector<uint32_t> done;
};

[[maybe_unused]] NormOut collect_norm(const RankCtx& r, const NormBufs& b, uint32_t T) {
    NormOut o;
    o.h    = rdl<uint16_t>(r, b.h.view(), size_t(T) * kHc * kH);
    o.hn   = rdl<float>(r, b.hn.view(), size_t(T) * kHc * kH);
    o.done = rdl<uint32_t>(r, b.done.view(), 64u);
    return o;
}

// ================================================================================================================== K: knobs
[[maybe_unused]] void p31_knobs_test() {
    std::printf("[p31w1] knobs: PF_P2P_BULK_ALL_P31 / DEC_P2P_MWG_P31 / PF_GDN_P31\n");
    Guard guard;
    bool  ok = true;
    kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
    ok = ok && kp::p2p_get_pf_p2p_bulk_all_p31_override_for_test() == 0 && kp::p2p_pf_p2p_bulk_all_p31_mode() == 0;
    kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(1);
    ok = ok && kp::p2p_get_pf_p2p_bulk_all_p31_override_for_test() == 1 && kp::p2p_pf_p2p_bulk_all_p31_mode() == 1;
    kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(7);
    ok = ok && kp::p2p_get_pf_p2p_bulk_all_p31_override_for_test() == 2 && kp::p2p_pf_p2p_bulk_all_p31_mode() == 2;
    kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(-5);
    ok = ok && kp::p2p_get_pf_p2p_bulk_all_p31_override_for_test() == -1;
    if (!env_set("MAGNETO_Q4_PF_P2P_BULK_ALL_P31")) {
        ok = ok && kp::p2p_pf_p2p_bulk_all_p31_mode() == 0;  // [P31 pruned] opt-in default 0
        kp::p2p_set_prefill_mode_override_for_test(3);
        ok = ok && kp::p2p_pf_p2p_bulk_all_p31_mode() == 0;
        kp::p2p_set_prefill_mode_override_for_test(-1);
    }
    if (!env_set("MAGNETO_Q4_PF_P2P_BULK_ALL_MIN_T_P31")) ok = ok && kp::p2p_pf_p2p_bulk_all_p31_min_tokens() == kp::kP2PPrefillMinTokens;

    kp::p2p_set_dec_mwg_p31_override_for_test(0);
    ok = ok && kp::p2p_get_dec_mwg_p31_override_for_test() == 0 && !kp::p2p_dec_mwg_p31_enabled();
    kp::p2p_set_dec_mwg_p31_override_for_test(5);
    ok = ok && kp::p2p_get_dec_mwg_p31_override_for_test() == 1 && kp::p2p_dec_mwg_p31_enabled();
    kp::p2p_set_dec_mwg_p31_override_for_test(-7);
    ok = ok && kp::p2p_get_dec_mwg_p31_override_for_test() == -1;
    if (!env_set("MAGNETO_Q4_DEC_P2P_MWG_P31")) ok = ok && !kp::p2p_dec_mwg_p31_enabled();  // [P31 pruned] opt-in default 0
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(2);
    ok = ok && kp::p2p_dec_mwg_p31_min_tokens() == 2u;
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(99);
    ok = ok && kp::p2p_dec_mwg_p31_min_tokens() == kp::kP2PMwgMaxTokens;
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(-1);
    if (!env_set("MAGNETO_Q4_DEC_P2P_MWG_MIN_T_P31")) ok = ok && kp::p2p_dec_mwg_p31_min_tokens() == kp::kP2PMwgDefaultMinTokens;

    qwen4_gdn_set_pf_p31_override_for_test(0);
    ok = ok && qwen4_gdn_get_pf_p31_override_for_test() == 0;
    qwen4_gdn_set_pf_p31_override_for_test(2);
    ok = ok && qwen4_gdn_get_pf_p31_override_for_test() == 2;
    qwen4_gdn_set_pf_p31_override_for_test(3);
    ok = ok && qwen4_gdn_get_pf_p31_override_for_test() == 3;
    qwen4_gdn_set_pf_p31_override_for_test(9);
    ok = ok && qwen4_gdn_get_pf_p31_override_for_test() == 1;
    qwen4_gdn_set_pf_p31_override_for_test(-3);
    ok = ok && qwen4_gdn_get_pf_p31_override_for_test() == -1;
    if (!env_set("MAGNETO_Q4_PF_GDN_P31")) ok = ok && qwen4_gdn_pf_p31_env_mode_for_test() == 0;  // [P31 pruned] opt-in default 0

    kp::p2p_reset_pf_p2p_bulk_all_p31_launches_for_test();
    kp::p2p_reset_dec_mwg_p31_launches_for_test();
    qwen4_gdn_reset_pf_p31_launches_for_test();
    ok = ok && kp::p2p_pf_p2p_bulk_all_p31_launches_for_test() == 0u && kp::p2p_dec_mwg_p31_launches_for_test() == 0u &&
         qwen4_gdn_pf_p31_prep_launches_for_test() == 0u && qwen4_gdn_pf_p31_scan_launches_for_test() == 0u;
    for (uint32_t w = 0u; w < 3u; ++w) ok = ok && kp::p2p_pf_p2p_bulk_all_p31_wire_launches_for_test(w) == 0u;
    CHECK(ok);
    std::printf("  %s p31w1 knobs\n", ok ? "ok  " : "FAIL");
}

// ========================================================================================================= M1: mwg loopback
[[maybe_unused]] void p31_mwg_loopback_test() {
    std::printf("[p31w1] DEC_P2P_MWG_P31 loopback: 4 WGs / token vs the legacy 1wg kernel (0-bit-diff)\n");
    Guard guard;
    p2p_reset_overrides();
    Rng                   rg(0x31A1B1ULL);
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kp::kP2P1wgMaxTokens) * kH * 4u, 8u, &st));
    st.spin_limit = kSpin;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    CHECK(st.mwg_connected);
    if (!st.mwg_connected) return;
    const RankCtx r{gpu.dev.get(), gpu.st, &st};
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(1);  // T = 1..3 too (the default minimum is 4)

    bool all_ok = true;
    for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 8u, 12u, 16u}) {
        for (uint32_t v = 0u; v < 8u; ++v) {
            const bool     round = (v & 1u) != 0u, wire = (v & 2u) != 0u, warm = (v & 4u) != 0u;
            const NormCase c     = make_norm_case(rg, T, round, wire, warm);
            const std::string tg = "mwg loopback T=" + std::to_string(T) + (round ? " round" : "") + (wire ? " bf16" : " f32") +
                                   (warm ? " warm" : "");
            NormBufs ref = make_norm_bufs(r, c, 0u);
            CHECK_OK(run_norm(r, ref, c, 0));
            sync();
            const NormOut o_ref = collect_norm(r, ref, T);
            kp::p2p_set_dec_mwg_p31_override_for_test(1);
            const bool uses = kp::p2p_hc_write_norm_uses_mwg_p31(st, T);
            kp::p2p_reset_dec_mwg_p31_launches_for_test();
            NormBufs got = make_norm_bufs(r, c, 0u);
            CHECK_OK(run_norm(r, got, c, 1));
            sync();
            const NormOut  o_got = collect_norm(r, got, T);
            const uint64_t cnt   = kp::p2p_dec_mwg_p31_launches_for_test();
            bool ok = uses && cnt == 1u && rerr(r) == 0u;
            ok      = same_vec(tg + " h'", o_got.h, o_ref.h) && ok;
            ok      = same_vec(tg + " hn", o_got.hn, o_ref.hn) && ok;
            ok      = same_vec(tg + " done", o_got.done, std::vector<uint32_t>(64u, 0u)) && ok;
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }
    // Default (-1) dispatch: engages for T >= min iff the env default is on and nothing 1wg-family is pinned.
    kp::p2p_set_dec_mwg_p31_override_for_test(-1);
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(-1);
    {
        const bool want_on = !env_set("MAGNETO_Q4_DEC_P2P_MWG_P31") && !env_set("MAGNETO_Q4_P2P_1WG") &&
                             !env_set("MAGNETO_Q4_P2P_1WG_SHARD_P18") && !env_set("MAGNETO_Q4_P2P_1WG_WIDE_P20") &&
                             !env_set("MAGNETO_P2P_HC_NORM_P25") && !env_set("MAGNETO_Q4_P2P_1WG_G1_P29W2") &&
                             !env_set("MAGNETO_Q4_P2P_1WG_PREFETCH") && !env_set("MAGNETO_Q4_DEC_P2P_MWG_MIN_T_P31");
        if (want_on) {
            bool dok = !kp::p2p_hc_write_norm_uses_mwg_p31(st, 1u) && !kp::p2p_hc_write_norm_uses_mwg_p31(st, 4u) &&
                       !kp::p2p_hc_write_norm_uses_mwg_p31(st, 16u);  // [P31 pruned] opt-in default 0
            CHECK(dok);
            all_ok = all_ok && dok;
        } else {
            std::printf("  note p31w1: a 1wg / mwg env var is set: default-dispatch checks skipped\n");
        }
    }
    std::printf("  %s p31w1 mwg loopback (T = 1..16 x round x wire x warm-up: h' / hn == legacy bits)\n", all_ok ? "ok  " : "FAIL");
}

// ================================================================================== M2: dual rank (one GPU or two GPUs) + stress
// The legacy reference of every iteration is computed first (sequential, synchronized); then 32 iterations are enqueued on both ranks
// back-to-back with legacy 1wg calls and main-channel AllReduces interleaved on the same states, synchronized once at the end.
[[maybe_unused]] bool p31_mwg_dual_stress(const RankCtx& r0, const RankCtx& r1, const char* tag) {
    const int f0 = g_failures;
    Rng       rg(0x31D2A5ULL);
    kp::p2p_set_dec_mwg_p31_min_tokens_for_test(1);
    constexpr uint32_t kIters = 32u;
    const uint32_t     Ts[8]  = {4u, 5u, 8u, 16u, 1u, 2u, 3u, 13u};
    std::vector<NormCase> cs;
    for (uint32_t i = 0u; i < kIters; ++i) {
        cs.push_back(make_norm_case(rg, Ts[i % 8u], ((i >> 1) & 1u) != 0u, ((i >> 2) & 1u) != 0u, (i % 5u) == 0u));
    }
    // ---- references: legacy 1wg (mwg override 0), both ranks, synchronized per call ----
    std::vector<NormOut> ref0(kIters), ref1(kIters);
    for (uint32_t i = 0u; i < kIters; ++i) {
        NormBufs b0 = make_norm_bufs(r0, cs[i], 0u), b1 = make_norm_bufs(r1, cs[i], 1u);
        rsync(r0);
        rsync(r1);
        CHECK_OK(run_norm(r0, b0, cs[i], 0));
        CHECK_OK(run_norm(r1, b1, cs[i], 0));
        rsync(r0);
        rsync(r1);
        ref0[i] = collect_norm(r0, b0, cs[i].T);
        ref1[i] = collect_norm(r1, b1, cs[i].T);
    }
    // ---- stress buffers (allocated + uploaded BEFORE the enqueue loop) ----
    std::vector<NormBufs> g0, g1, l0, l1;
    for (uint32_t i = 0u; i < kIters; ++i) {
        g0.push_back(make_norm_bufs(r0, cs[i], 0u));
        g1.push_back(make_norm_bufs(r1, cs[i], 1u));
        l0.push_back(make_norm_bufs(r0, cs[i], 0u));  // interleaved legacy calls (own h copies)
        l1.push_back(make_norm_bufs(r1, cs[i], 1u));
    }
    const std::vector<uint16_t> m0 = rand_bf16(rg, 4096u, 1.0), m1 = rand_bf16(rg, 4096u, 1.0);
    std::vector<uint16_t>       msum(4096u);
    for (size_t e = 0; e < msum.size(); ++e) msum[e] = f2b(b2f(m0[e]) + b2f(m1[e]));
    DeviceBuffer dm0 = rup(r0, m0), dm1 = rup(r1, m1);
    std::vector<DeviceBuffer> mo0, mo1;
    for (uint32_t i = 0u; i < kIters; ++i) {
        mo0.push_back(ralloc(r0, 4096u * 2u));
        mo1.push_back(ralloc(r1, 4096u * 2u));
    }
    rsync(r0);
    rsync(r1);
    kp::p2p_reset_dec_mwg_p31_launches_for_test();
    uint32_t mwg_calls = 0u, main_calls = 0u;
    for (uint32_t i = 0u; i < kIters; ++i) {
        CHECK_OK(run_norm(r0, g0[i], cs[i], 1));
        CHECK_OK(run_norm(r1, g1[i], cs[i], 1));
        ++mwg_calls;
        if (i % 3u == 2u) {  // interleaved legacy 1wg call (same states, disjoint channel)
            CHECK_OK(run_norm(r0, l0[i], cs[i], 0));
            CHECK_OK(run_norm(r1, l1[i], cs[i], 0));
        }
        if (i % 4u == 1u) {  // interleaved main-channel BF16 AllReduce
            for (uint32_t rk = 0u; rk < 2u; ++rk) {
                const RankCtx&      rc = rk == 0u ? r0 : r1;
                kp::P2PAllReduceArgs a;
                a.input     = rk == 0u ? dm0.view() : dm1.view();
                a.output    = rk == 0u ? mo0[i].view() : mo1[i].view();
                a.num_elems = 4096u;
                a.in_dtype  = kp::P2PDType::BF16;
                a.out_dtype = kp::P2PDType::BF16;
                CHECK_OK(rc.dev->set_current());
                CHECK_OK(kp::launch_p2p_allreduce(*rc.st, *rc.s, a));
            }
            ++main_calls;
        }
    }
    rsync(r0);
    rsync(r1);
    bool ok = kp::p2p_dec_mwg_p31_launches_for_test() == 2u * mwg_calls && rerr(r0) == 0u && rerr(r1) == 0u;
    for (uint32_t i = 0u; i < kIters; ++i) {
        const std::string tg = std::string(tag) + " it " + std::to_string(i) + " T=" + std::to_string(cs[i].T);
        const NormOut     o0 = collect_norm(r0, g0[i], cs[i].T), o1 = collect_norm(r1, g1[i], cs[i].T);
        ok = same_vec(tg + " r0 h'", o0.h, ref0[i].h) && ok;
        ok = same_vec(tg + " r0 hn", o0.hn, ref0[i].hn) && ok;
        ok = same_vec(tg + " r1 h'", o1.h, ref1[i].h) && ok;
        ok = same_vec(tg + " r1 hn", o1.hn, ref1[i].hn) && ok;
        ok = same_vec(tg + " rank0 == rank1 h'", o0.h, o1.h) && ok;
        ok = same_vec(tg + " rank0 == rank1 hn", o0.hn, o1.hn) && ok;
        if (i % 3u == 2u) {
            ok = same_vec(tg + " r0 legacy interleaved", collect_norm(r0, l0[i], cs[i].T).h, ref0[i].h) && ok;
            ok = same_vec(tg + " r1 legacy interleaved", collect_norm(r1, l1[i], cs[i].T).h, ref1[i].h) && ok;
        }
        if (i % 4u == 1u) {
            ok = same_vec(tg + " main r0", rdl<uint16_t>(r0, mo0[i].view(), 4096u), msum) && ok;
            ok = same_vec(tg + " main r1", rdl<uint16_t>(r1, mo1[i].view(), 4096u), msum) && ok;
        }
    }
    CHECK(ok);
    std::printf("  %s p31w1 mwg %s: 32-iteration interleaved stress (%u mwg x 2 ranks, %u main AllReduces) == legacy bits\n",
                ok ? "ok  " : "FAIL", tag, mwg_calls, main_calls);
    return g_failures == f0;
}

[[maybe_unused]] void p31_mwg_dual_test() {
    std::printf("[p31w1] DEC_P2P_MWG_P31 dual rank: one GPU (2 streams) and, if present, two GPUs\n");
    Guard guard;
    p2p_reset_overrides();
    {
        kp::P2PAllReduceState a0, a1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kp::kP2P1wgMaxTokens) * kH * 4u, 8u, &a0));
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 1, uint64_t(kp::kP2P1wgMaxTokens) * kH * 4u, 8u, &a1));
        a0.spin_limit = a1.spin_limit = kSpin;
        CHECK_OK(kp::p2p_allreduce_connect(a0, a1));
        HipStream& s1 = gpu.dev->transfer_stream();
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, a0, s1, a1));
        CHECK(a0.mwg_connected && a1.mwg_connected);
        if (a0.mwg_connected && a1.mwg_connected) {
            const RankCtx r0{gpu.dev.get(), gpu.st, &a0}, r1{gpu.dev.get(), &s1, &a1};
            (void)p31_mwg_dual_stress(r0, r1, "1-GPU dual-rank");
        }
    }
    // ---- two GPUs (P2P BAR) ----
    std::unique_ptr<HipDevice> d1;
    const Status               st1 = HipDevice::create(1, kPinnedCap, &d1);
    if (!st1.ok() || !d1) {
        std::printf("  note p31w1: < 2 usable HIP devices (%s): dual-GPU mwg stress skipped\n", st1.message.c_str());
        CHECK_OK(gpu.dev->set_current());
        return;
    }
    const int32_t id0 = gpu.dev->caps().device_id, id1 = d1->caps().device_id;
    bool          can01 = false, can10 = false;
    CHECK_OK(gpu.dev->can_access_peer(id1, &can01));
    CHECK_OK(d1->can_access_peer(id0, &can10));
    if (!can01 || !can10) {
        std::printf("  note p31w1: 2 GPUs but no P2P (0->1 %d, 1->0 %d): dual-GPU mwg stress skipped\n", int(can01), int(can10));
        CHECK_OK(gpu.dev->set_current());
        return;
    }
    // Peer access may already be enabled by an earlier suite of this process: a non-Ok status is only reported.
    if (Status e = gpu.dev->enable_peer_access(id1); !e.ok()) std::printf("  note p31w1: enable_peer_access 0->1: %s\n", e.message.c_str());
    if (Status e = d1->enable_peer_access(id0); !e.ok()) std::printf("  note p31w1: enable_peer_access 1->0: %s\n", e.message.c_str());
    {
        kp::P2PAllReduceState u0, u1;
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(kp::kP2P1wgMaxTokens) * kH * 4u, 8u, &u0));
        CHECK_OK(d1->set_current());
        CHECK_OK(kp::p2p_allreduce_create(*d1, 1, uint64_t(kp::kP2P1wgMaxTokens) * kH * 4u, 8u, &u1));
        u0.spin_limit = u1.spin_limit = kSpin;
        CHECK_OK(kp::p2p_allreduce_connect(u0, u1));
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, u0, d1->compute_stream(), u1));
        CHECK(u0.mwg_connected && u1.mwg_connected);
        if (u0.mwg_connected && u1.mwg_connected) {
            const RankCtx r0{gpu.dev.get(), gpu.st, &u0}, r1{d1.get(), &d1->compute_stream(), &u1};
            (void)p31_mwg_dual_stress(r0, r1, "2-GPU");
        }
        CHECK_OK(d1->compute_stream().synchronize());
    }
    CHECK_OK(gpu.dev->set_current());
}

// ================================================================================================== B: bulk P31 hc_write
struct HcwCase {
    uint32_t              T = 0u, H = 0u;
    bool                  round = false, wire = false;
    std::vector<float>    x0, x1, inj;
    std::vector<uint16_t> h0;
};

[[maybe_unused]] HcwCase make_hcw_case(Rng& rg, uint32_t T, uint32_t H, bool round, bool wire) {
    HcwCase c;
    c.T     = T;
    c.H     = H;
    c.round = round;
    c.wire  = wire;
    c.x0    = rand_f32(rg, size_t(T) * H, 1.0);
    c.x1    = rand_f32(rg, size_t(T) * H, 1.0);
    c.inj   = rand_f32(rg, size_t(T) * kHc, 0.5);
    c.h0    = rand_bf16(rg, size_t(T) * kHc * H, 1.0);
    return c;
}

struct HcwBufs {
    DeviceBuffer x, h, inj;
};

[[maybe_unused]] HcwBufs make_hcw_bufs(const RankCtx& r, const HcwCase& c, uint32_t rank) {
    HcwBufs b;
    b.x   = rup(r, rank == 0u ? c.x0 : c.x1);
    b.h   = rup(r, c.h0);
    b.inj = rup(r, c.inj);
    return b;
}

[[maybe_unused]] kp::P2PAllReduceHcWriteArgs hcw_args(const HcwBufs& b, const HcwCase& c, bool recurrent = false) {
    kp::P2PAllReduceHcWriteArgs a;
    a.input      = b.x.view();
    a.h          = b.h.view();
    a.inj        = b.inj.view();
    a.num_tokens = c.T;
    a.hidden     = c.H;
    a.hc         = kHc;
    a.round_bf16 = c.round;
    a.wire_bf16  = c.wire;
    a.recurrent  = recurrent;
    return a;
}

// Route kinds of the bulk suite (the knob set of one call, applied right before its enqueue on BOTH ranks).
enum class Kind : uint8_t { P31Exact, P31Compact, LegacyVec8, LegacyWbf16, LegacyBulkI8, LegacyPipe4, LegacyBulkF32 };

[[maybe_unused]] void set_kind(Kind k) {
    p2p_reset_overrides();
    switch (k) {
        case Kind::P31Exact: kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(1); break;
        case Kind::P31Compact: kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(2); break;
        case Kind::LegacyVec8:
            kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
            kp::p2p_set_bulk_attn_p19_override_for_test(0);
            kp::p2p_set_8k_bulk_p20_override_for_test(0);
            kp::p2p_set_vec8_chunk_override_for_test(0);
            break;
        case Kind::LegacyWbf16:
            kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
            kp::p2p_set_prefill_mode_override_for_test(0);
            break;
        case Kind::LegacyBulkI8:
            kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
            kp::p2p_set_prefill_mode_override_for_test(3);
            kp::p2p_set_bulk_opt_override_for_test(0);
            kp::p2p_set_sdma_bulk_p17_override_for_test(0);
            break;
        case Kind::LegacyPipe4:
            kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
            kp::p2p_set_prefill_mode_override_for_test(4);
            break;
        case Kind::LegacyBulkF32:
            kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
            kp::p2p_set_bulk_attn_p19_override_for_test(1);
            break;
    }
}

[[maybe_unused]] Status run_hcw(const RankCtx& r, HcwBufs& b, const HcwCase& c, Kind k) {
    set_kind(k);
    CHECK_OK(r.dev->set_current());
    return kp::launch_p2p_allreduce_hc_write(*r.st, *r.s, hcw_args(b, c));
}

// The legacy reference kind P31 must match bit for bit.
[[maybe_unused]] Kind ref_kind(const HcwCase& c, Kind p31) {
    if (!c.wire) return Kind::LegacyVec8;                                                   // F32 wire: exact in both modes
    if (p31 == Kind::P31Compact && (c.H % 64u) == 0u) return Kind::LegacyBulkI8;            // INT8 wire
    return Kind::LegacyWbf16;                                                               // BF16 wire
}

[[maybe_unused]] void p31_bulk_test() {
    std::printf("[p31w1] PF_P2P_BULK_ALL_P31: 4-chunk pipelined hc_write (exact F32 / BF16, compact INT8) vs legacy routes\n");
    Guard guard;
    p2p_reset_overrides();
    Rng                rg(0x31B0C1ULL);
    constexpr uint64_t kSlot = 6ULL << 20;  // >= 640 x 2048 x 4 B; quarter 1.5 MiB >= ceil(T / 4) x H x 4 B for every case
    kp::P2PAllReduceState a0, a1;
    kp::p2p_set_prefill_mode_override_for_test(3);  // the bulk buffers + private copy stream exist only while the mode >= 2
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, kSlot, 8u, &a0));
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 1, kSlot, 8u, &a1));
    kp::p2p_set_prefill_mode_override_for_test(-1);
    a0.spin_limit = a1.spin_limit = kSpin;
    CHECK_OK(kp::p2p_allreduce_connect(a0, a1));
    HipStream& s1 = gpu.dev->transfer_stream();
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, a0, s1, a1));
    CHECK(a0.bulk_connected && a0.pipe_connected && a1.pipe_connected);
    if (!(a0.bulk_connected && a0.pipe_connected && a1.pipe_connected)) return;
    const RankCtx r0{gpu.dev.get(), gpu.st, &a0}, r1{gpu.dev.get(), &s1, &a1};

    struct Spec {
        uint32_t T, H;
    };
    const Spec specs[] = {{256u, 2048u}, {259u, 2048u}, {300u, 2048u}, {640u, 2048u}, {1031u, 512u}};
    bool       all_ok  = true;
    for (const Spec& sp : specs) {
        for (uint32_t v = 0u; v < 4u; ++v) {
            const HcwCase c = make_hcw_case(rg, sp.T, sp.H, (v & 1u) != 0u, (v & 2u) != 0u);
            for (const Kind pk : {Kind::P31Exact, Kind::P31Compact}) {
                const Kind        rk = ref_kind(c, pk);
                const std::string tg = std::string(pk == Kind::P31Exact ? "p31 exact" : "p31 compact") + " T=" + std::to_string(c.T) +
                                       " H=" + std::to_string(c.H) + (c.round ? " round" : "") + (c.wire ? " bf16" : " f32");
                // reference (both ranks, synchronized)
                HcwBufs rb0 = make_hcw_bufs(r0, c, 0u), rb1 = make_hcw_bufs(r1, c, 1u);
                rsync(r0);
                rsync(r1);
                CHECK_OK(run_hcw(r0, rb0, c, rk));
                CHECK_OK(run_hcw(r1, rb1, c, rk));
                rsync(r0);
                rsync(r1);
                const auto h_ref0 = rdl<uint16_t>(r0, rb0.h.view(), size_t(c.T) * kHc * c.H);
                const auto h_ref1 = rdl<uint16_t>(r1, rb1.h.view(), size_t(c.T) * kHc * c.H);
                // P31 (both ranks)
                HcwBufs gb0 = make_hcw_bufs(r0, c, 0u), gb1 = make_hcw_bufs(r1, c, 1u);
                rsync(r0);
                rsync(r1);
                set_kind(pk);
                const kp::P2PHcWriteRoute route = kp::p2p_hc_write_route(*gpu.st, a0, hcw_args(gb0, c));
                const int                 wire  = kp::p2p_hc_write_p31_wire(*gpu.st, a0, hcw_args(gb0, c));
                const int want_wire = !c.wire ? 0 : ((pk == Kind::P31Compact && (c.H % 64u) == 0u) ? 2 : 1);
                kp::p2p_reset_pf_p2p_bulk_all_p31_launches_for_test();
                CHECK_OK(run_hcw(r0, gb0, c, pk));
                CHECK_OK(run_hcw(r1, gb1, c, pk));
                rsync(r0);
                rsync(r1);
                const auto h0 = rdl<uint16_t>(r0, gb0.h.view(), size_t(c.T) * kHc * c.H);
                const auto h1 = rdl<uint16_t>(r1, gb1.h.view(), size_t(c.T) * kHc * c.H);
                bool ok = route == kp::P2PHcWriteRoute::BulkPipeP31 && wire == want_wire &&
                          kp::p2p_pf_p2p_bulk_all_p31_launches_for_test() == 2u &&
                          kp::p2p_pf_p2p_bulk_all_p31_wire_launches_for_test(uint32_t(want_wire)) == 2u && rerr(r0) == 0u &&
                          rerr(r1) == 0u;
                if (!ok) {
                    std::fprintf(stderr, "  FAIL p31w1 bulk (%s): route %s wire %d (want %d) launches %llu\n", tg.c_str(),
                                 kp::p2p_hc_write_route_name(route), wire, want_wire,
                                 static_cast<unsigned long long>(kp::p2p_pf_p2p_bulk_all_p31_launches_for_test()));
                }
                ok = same_vec(tg + " r0 h == legacy", h0, h_ref0) && ok;
                ok = same_vec(tg + " r1 h == legacy", h1, h_ref1) && ok;
                ok = same_vec(tg + " rank0 == rank1", h0, h1) && ok;
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }
    // ---- not taken (the predicate is pure: nothing is enqueued here) ----
    {
        const HcwCase c  = make_hcw_case(rg, 300u, 2048u, false, true);
        HcwBufs       b0 = make_hcw_bufs(r0, c, 0u);
        set_kind(Kind::P31Exact);
        bool nok = kp::p2p_hc_write_p31_wire(*gpu.st, a0, hcw_args(b0, c, /*recurrent=*/true)) < 0;  // recurrent
        HcwCase small = c;
        small.T       = kp::p2p_pf_p2p_bulk_all_p31_min_tokens() - 1u;
        nok = nok && kp::p2p_hc_write_p31_wire(*gpu.st, a0, hcw_args(b0, small)) < 0;                // below the minimum
        if (a0.copy_stream != nullptr) nok = nok && kp::p2p_hc_write_p31_wire(*a0.copy_stream, a0, hcw_args(b0, c)) < 0;
        kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(0);
        nok = nok && kp::p2p_hc_write_p31_wire(*gpu.st, a0, hcw_args(b0, c)) < 0;                    // knob off
        kp::p2p_set_pf_p2p_bulk_all_p31_override_for_test(-1);
        kp::p2p_set_prefill_mode_override_for_test(3);
        nok = nok && kp::p2p_hc_write_p31_wire(*gpu.st, a0, hcw_args(b0, c)) < 0;                    // default yields to pins
        kp::p2p_set_prefill_mode_override_for_test(-1);
        set_kind(Kind::P31Exact);
        {
            auto                          scratch = dalloc(256u);
            std::unique_ptr<HipGraphExec> gexec;
            CHECK_OK(gpu.st->begin_capture());
            const int cap_w = kp::p2p_hc_write_p31_wire(*gpu.st, a0, hcw_args(b0, c));               // captured
            CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
            CHECK_OK(gpu.st->end_capture(&gexec));
            nok = nok && cap_w < 0;
        }
        CHECK(nok);
        all_ok = all_ok && nok;
        sync();
    }
    std::printf("  %s p31w1 bulk parity (route, wire, counters, h == legacy bits, rank0 == rank1, rejections)\n",
                all_ok ? "ok  " : "FAIL");

    // ---- B2: 16-iteration cross-mode stress on the same states, no sync in between ----
    {
        constexpr uint32_t kIters = 16u;
        const Kind kinds[6] = {Kind::P31Exact, Kind::LegacyBulkI8, Kind::P31Compact, Kind::LegacyPipe4, Kind::LegacyBulkF32,
                               Kind::LegacyWbf16};
        const uint32_t      Ts[4] = {256u, 300u, 513u, 1031u};
        std::vector<HcwCase> cs;
        std::vector<Kind>    ks;
        for (uint32_t i = 0u; i < kIters; ++i) {
            const Kind k    = kinds[i % 6u];
            const bool wire = !(k == Kind::LegacyBulkF32 || (k == Kind::P31Exact && (i & 1u) != 0u));
            cs.push_back(make_hcw_case(rg, Ts[i % 4u], 512u, (i & 2u) != 0u, wire));
            ks.push_back(k);
        }
        std::vector<std::vector<uint16_t>> ref0(kIters), ref1(kIters);
        for (uint32_t i = 0u; i < kIters; ++i) {
            HcwBufs b0 = make_hcw_bufs(r0, cs[i], 0u), b1 = make_hcw_bufs(r1, cs[i], 1u);
            rsync(r0);
            rsync(r1);
            CHECK_OK(run_hcw(r0, b0, cs[i], ks[i]));
            CHECK_OK(run_hcw(r1, b1, cs[i], ks[i]));
            rsync(r0);
            rsync(r1);
            ref0[i] = rdl<uint16_t>(r0, b0.h.view(), size_t(cs[i].T) * kHc * cs[i].H);
            ref1[i] = rdl<uint16_t>(r1, b1.h.view(), size_t(cs[i].T) * kHc * cs[i].H);
        }
        std::vector<HcwBufs> g0, g1;
        for (uint32_t i = 0u; i < kIters; ++i) {
            g0.push_back(make_hcw_bufs(r0, cs[i], 0u));
            g1.push_back(make_hcw_bufs(r1, cs[i], 1u));
        }
        rsync(r0);
        rsync(r1);
        for (uint32_t i = 0u; i < kIters; ++i) {
            CHECK_OK(run_hcw(r0, g0[i], cs[i], ks[i]));
            CHECK_OK(run_hcw(r1, g1[i], cs[i], ks[i]));
        }
        rsync(r0);
        rsync(r1);
        CHECK_OK(s1.synchronize());
        bool sok = rerr(r0) == 0u && rerr(r1) == 0u;
        for (uint32_t i = 0u; i < kIters; ++i) {
            const std::string tg = "bulk stress it " + std::to_string(i) + " kind " + std::to_string(int(ks[i]));
            const auto        h0 = rdl<uint16_t>(r0, g0[i].h.view(), size_t(cs[i].T) * kHc * cs[i].H);
            const auto        h1 = rdl<uint16_t>(r1, g1[i].h.view(), size_t(cs[i].T) * kHc * cs[i].H);
            sok = same_vec(tg + " r0", h0, ref0[i]) && sok;
            sok = same_vec(tg + " r1", h1, ref1[i]) && sok;
            sok = same_vec(tg + " rank0 == rank1", h0, h1) && sok;
        }
        CHECK(sok);
        std::printf("  %s p31w1 bulk cross-mode stress (16 iterations: P31 exact / compact, BulkI8, pipe-4, BulkF32, wbf16)\n",
                    sok ? "ok  " : "FAIL");
    }
    p2p_reset_overrides();
}

// ================================================================================================================ G: GDN P31
struct GDiff {
    double rel       = 0.0;
    size_t nonfinite = 0;
};

template <class T, class F>
[[maybe_unused]] GDiff gdiff(const std::vector<T>& got, const std::vector<T>& ref, F to_d) {
    GDiff        d;
    double       num = 0.0, den = 0.0;
    const size_t n   = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double x = to_d(got[i]), y = to_d(ref[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

[[maybe_unused]] GDiff gdiff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    return gdiff(a, b, [](uint16_t x) { return double(b2f(x)); });
}
[[maybe_unused]] GDiff gdiff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    return gdiff(a, b, [](float x) { return double(x); });
}

// The W17 slots (w10<true> / scan<6, t, t, t> or P31), P19 1024-token slicing, no P20 / P22 / P23 / P27 / P30W2.
[[maybe_unused]] void gdn_pin_w17(int p31) {
    gdn_set_w15_override_for_test(0);
    gdn_set_w16_override_for_test(0);
    gdn_set_w17_override_for_test(1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(0);
    qwen4_gdn_set_scan_opt_p20_override_for_test(0);
    qwen4_gdn_set_scan_p22_override_for_test(0);
    qwen4_gdn_set_pf_p23_override_for_test(0);
    qwen4_gdn_set_pf_p27_override_for_test(0);
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(0);
    qwen4_gdn_set_subchunk_p19_override_for_test(1);
    qwen4_gdn_set_pf_p31_override_for_test(p31);
}

[[maybe_unused]] void p31_gdn_test() {
    std::printf("[p31w1] PF_GDN_P31 (prep_p20<false> + scan<7, t, t, t>) vs w10<true> + scan<6, t, t, t> / exact recurrent\n");
    Guard             guard;
    const char* const kEnv[] = {"MAGNETO_Q4_GDN_PREFILL_SUBCHUNK", "MAGNETO_Q4_GDN_FAST_PREFILL", "MAGNETO_Q4_GDN_FP16_WMMA",
                                "MAGNETO_Q4_GDN_FP16_RC",          "MAGNETO_Q4_GDN_PREP_OPT",     "MAGNETO_Q4_GDN_PREP_WMMA_LP",
                                "MAGNETO_Q4_GDN_PREP_WMMA_P",      "MAGNETO_Q4_GDN_PREP_WMMA3_P", "MAGNETO_Q4_GDN_W7_OPT",
                                "MAGNETO_Q4_GDN_W8_OPT",           "MAGNETO_Q4_GDN_W9_PREP",      "MAGNETO_Q4_GDN_W10_PREP",
                                "MAGNETO_Q4_GDN_PREP_W13",         "MAGNETO_Q4_GDN_SCAN_W12",     "MAGNETO_Q4_GDN_W15",
                                "MAGNETO_Q4_GDN_W16",              "MAGNETO_Q4_GDN_W17",          "MAGNETO_Q4_GDN_PREP_WMMA_P20",
                                "MAGNETO_Q4_GDN_SCAN_OPT_P20",     "MAGNETO_Q4_GDN_SCAN_P22",     "MAGNETO_Q4_GDN_SUBCHUNK_P19",
                                "MAGNETO_Q4_PF_GDN_P23",           "MAGNETO_Q4_PF_GDN_P27",       "MAGNETO_Q4_PF_GDN_BF16_P30W2",
                                "MAGNETO_Q4_PF_GDN_P31"};
    bool counts_ok = true;
    for (const char* e : kEnv) counts_ok = counts_ok && !env_set(e);
    if (!counts_ok) std::printf("  note p31w1: a GDN dispatch env var is set: launch-count / routing checks skipped\n");

    // Prep (= scan) launches of one call with a workspace of exactly gdn_chunk64_workspace_bytes(T) (the P30W2 / P27 suites' rule).
    const auto expected_launches = [](size_t T, size_t num_seqs) -> uint64_t {
        if (num_seqs != 1u || T <= 512u) return 1u;
        return (T <= 1024u) ? 2u : (T + 1023u) / 1024u;
    };
    struct C {
        const char*          tag;
        uint32_t             nk, nv;
        std::vector<int32_t> lens;
        std::vector<int32_t> in_rec;  // 0 = carried (record 0), -1 = fresh
    };
    const C cases[] = {
        {"TP=2 T=64 (one full chunk)", 8u, 16u, {64}, {0}},
        {"TP=2 T=65 (tail n=1)", 8u, 16u, {65}, {0}},
        {"TP=2 T=300 fresh (tail n=44)", 8u, 16u, {300}, {-1}},
        {"TP=1 T=1000 (2 slices, tail n=40)", 16u, 32u, {1000}, {0}},
        {"TP=2 T=2048 (2 slices + carry)", 8u, 16u, {2048}, {0}},
        {"TP=2 ragged {700, 333}", 8u, 16u, {700, 333}, {0, -1}},
        {"TP=1 ragged {129, 64, 7}", 16u, 32u, {129, 64, 7}, {-1, 0, 0}},
    };
    Rng  rng(0x31F6D1ULL);
    bool all_ok       = true;
    bool routing_done = false;
    for (const C& tc : cases) {
        GdnDims d;
        d.num_k_heads          = tc.nk;
        d.num_v_heads          = tc.nv;
        d.qk_repeated_by_ratio = true;
        const size_t         ns = tc.lens.size();
        std::vector<int32_t> cu{0};
        for (const int32_t L : tc.lens) cu.push_back(cu.back() + L);
        const size_t   T  = size_t(cu.back());
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec = uint64_t(SZ) * 4u;
        const size_t       nrec   = 1u + 2u * ns;  // 0 = initial, 1..ns = chunk outputs, 1 + ns .. 2 ns = recurrent outputs
        auto               dstate = dalloc(nrec * rec, false);
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);
        const SlotStateView  sv{dstate.view(), rec};
        const GdnIn          in  = gdn_gen(rng, T, d);
        GdnDev               dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[size_t(cu[s + 1]) - 1u] = int32_t(1u + s);
        auto           bt   = make_batch(cu, tc.in_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws   = dalloc(wsb, false);
        auto           o    = dalloc(T * orow, false);
        const uint64_t want     = expected_launches(T, ns);
        const bool     unsliced = want == 1u;
        struct Res {
            std::vector<uint16_t> o;
            std::vector<float>    s, wsf;
            uint64_t              pp = 0, ps = 0, wp = 0, wsc = 0;
        };
        const auto enqueue = [&]() {
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                                dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                                o.view(), ws.view()));
        };
        const auto poison = [&]() {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(o.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view(rec, ns * rec), 0xFF, ns * rec));
        };
        const auto collect = [&]() {
            Res r;
            r.o = dl<uint16_t>(o.view(), T * ROW);
            r.s = dl<float>(dstate.view(rec, ns * rec), ns * SZ);
            if (unsliced) r.wsf = dl<float>(ws.view(), T * nv * (2u * HD + 64u));  // W | U | P of the whole call
            return r;
        };
        const auto run = [&](int mode) {
            poison();
            gdn_pin_w17(mode);
            qwen4_gdn_reset_pf_p31_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            enqueue();
            sync();
            Res r = collect();
            r.pp  = qwen4_gdn_pf_p31_prep_launches_for_test();
            r.ps  = qwen4_gdn_pf_p31_scan_launches_for_test();
            r.wp  = qwen4_gdn_w17_prep_launches_for_test();
            r.wsc = qwen4_gdn_w17_scan_launches_for_test();
            gdn_reset_overrides();
            return r;
        };
        const Res off   = run(0);
        const Res both  = run(1);
        const Res prepo = run(2);
        const Res scano = run(3);

        // exact FP32 recurrent reference, one launch per sequence (state in record in_rec[s], out 1 + ns + s)
        auto oref = dalloc(T * orow);
        for (size_t s = 0; s < ns; ++s) {
            const int32_t        L = cu[s + 1] - cu[s];
            std::vector<int32_t> so_ref(size_t(L), -1);
            so_ref.back() = int32_t(1u + ns + s);
            auto bref = make_batch({0, L}, {tc.in_rec[s]}, so_ref, iota_i(size_t(L)), std::vector<int32_t>(size_t(L), 0));
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bref, d, dvi, size_t(cu[s]), size_t(L), sv, oref, size_t(cu[s])));
        }
        sync();
        const auto o_rec = dl<uint16_t>(oref.view(), T * ROW);

        // (1) S BIT-identical in every mode (A / W / U are bit-identical, S never sees P / Q S).
        const bool s_ok = same_vec(std::string(tc.tag) + " S both", both.s, off.s) &&
                          same_vec(std::string(tc.tag) + " S prep-only", prepo.s, off.s) &&
                          same_vec(std::string(tc.tag) + " S scan-only", scano.s, off.s);
        // (2) o tight vs the pinned path and accurate vs the exact recurrent step.
        const GDiff ob_r = gdiff_bf16(off.o, o_rec), o1_r = gdiff_bf16(both.o, o_rec);
        const GDiff o1_o = gdiff_bf16(both.o, off.o), o2_o = gdiff_bf16(prepo.o, off.o), o3_o = gdiff_bf16(scano.o, off.o);
        const bool  o_ok = o1_r.nonfinite == 0u && o1_o.nonfinite == 0u && o2_o.nonfinite == 0u && o3_o.nonfinite == 0u &&
                          o1_o.rel <= 2e-3 && o2_o.rel <= 2e-3 && o3_o.rel <= 2e-3 && o1_r.rel < 5e-3 &&
                          o1_r.rel <= std::max(2e-3, 1.5 * ob_r.rel);
        // (3) prep only: W / U bit-identical, P within 1e-4 (3-term FP16 WMMA P_raw), un-sliced launches only.
        bool  prep_ok = true;
        GDiff dp;
        if (unsliced) {
            const size_t nW = T * nv * HD, nP = T * nv * 64u;
            const auto   cut = [](const std::vector<float>& x, size_t a, size_t n) {
                return std::vector<float>(x.begin() + static_cast<std::ptrdiff_t>(a), x.begin() + static_cast<std::ptrdiff_t>(a + n));
            };
            prep_ok = same_vec(std::string(tc.tag) + " W", cut(prepo.wsf, 0u, nW), cut(off.wsf, 0u, nW)) && prep_ok;
            prep_ok = same_vec(std::string(tc.tag) + " U", cut(prepo.wsf, nW, nW), cut(off.wsf, nW, nW)) && prep_ok;
            // P: compared where the w10<true> reference wrote a finite value (entries the scan never reads may keep the NaN poison
            // in both); a non-finite P31 value at such a position counts as a failure.
            const std::vector<float> pg = cut(prepo.wsf, 2u * nW, nP), pr = cut(off.wsf, 2u * nW, nP);
            double                   num = 0.0, den = 0.0;
            for (size_t i = 0; i < pr.size(); ++i) {
                if (!std::isfinite(pr[i])) continue;
                if (!std::isfinite(pg[i])) {
                    ++dp.nonfinite;
                    continue;
                }
                num += (double(pg[i]) - double(pr[i])) * (double(pg[i]) - double(pr[i]));
                den += double(pr[i]) * double(pr[i]);
            }
            dp.rel  = std::sqrt(num / std::max(den, 1e-30));
            prep_ok = prep_ok && dp.nonfinite == 0u && dp.rel <= 1e-4;
        }
        // (4) counters: one P31 prep / scan per prep / scan launch; the W17 slot counters keep counting the slots.
        bool cnt_ok = true;
        if (counts_ok) {
            cnt_ok = off.pp == 0u && off.ps == 0u && both.pp == want && both.ps == want && prepo.pp == want && prepo.ps == 0u &&
                     scano.pp == 0u && scano.ps == want && off.wp == want && off.wsc == want && both.wp == want &&
                     both.wsc == want;
        }
        const bool ok = s_ok && o_ok && prep_ok && cnt_ok;
        std::printf("  %s p31w1 gdn %s: S %s | o vs pinned both %.2e prep %.2e scan %.2e | vs recurrent %.3e (pinned %.3e) | P %.2e | "
                    "launches %llu/%llu (want %llu)\n",
                    ok ? "ok  " : "FAIL", tc.tag, s_ok ? "==" : "!=", o1_o.rel, o2_o.rel, o3_o.rel, o1_r.rel, ob_r.rel, dp.rel,
                    static_cast<unsigned long long>(both.pp), static_cast<unsigned long long>(both.ps),
                    static_cast<unsigned long long>(want));
        CHECK(s_ok);
        CHECK(o_ok);
        CHECK(prep_ok);
        CHECK(cnt_ok);
        all_ok = all_ok && ok;

        // HipGraph (the 2048-token single-sequence case: 2 slices + the S carry): capture once, 2 replays == eager.
        if (T == 2048u && ns == 1u) {
            gdn_pin_w17(1);
            qwen4_gdn_reset_pf_p31_launches_for_test();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            enqueue();
            CHECK_OK(gpu.st->end_capture(&exec));
            gdn_reset_overrides();
            bool gok = exec != nullptr && exec->valid();
            if (counts_ok) gok = gok && qwen4_gdn_pf_p31_prep_launches_for_test() == want;
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    poison();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const Res  g      = collect();
                    const bool rep_ok = same_vec(std::string(tc.tag) + " graph o", g.o, both.o) &&
                                        same_vec(std::string(tc.tag) + " graph S", g.s, both.s);
                    gok = gok && rep_ok;
                }
            }
            if (counts_ok) gok = gok && qwen4_gdn_pf_p31_scan_launches_for_test() == want;  // replays never count
            CHECK(gok);
            all_ok = all_ok && gok;
            std::printf("  %s p31w1 gdn HipGraph %s (capture + 2 replays == eager)\n", gok ? "ok  " : "FAIL", tc.tag);
        }

        // Default routing (every GDN override -1, env unset) on the first multi-slice case.
        if (counts_ok && !routing_done && want > 1u) {
            routing_done = true;
            gdn_reset_overrides();
            poison();
            qwen4_gdn_reset_pf_p31_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            enqueue();
            sync();
            const Res      dr   = collect();
            const uint64_t w17p = qwen4_gdn_w17_prep_launches_for_test();
            const uint64_t w17s = qwen4_gdn_w17_scan_launches_for_test();
            const uint64_t p31p = qwen4_gdn_pf_p31_prep_launches_for_test();
            const uint64_t p31s = qwen4_gdn_pf_p31_scan_launches_for_test();
            const int      em   = qwen4_gdn_pf_p31_env_mode_for_test();
            const bool     on   = em != 0;
            // Engages exactly on the default W17 slots when the env mode is on (mode 1 here: env unset), then == the forced run.
            const bool dok = (on ? (p31p == w17p && p31s == w17s) : (p31p == 0u && p31s == 0u)) &&
                             (w17p == 0u || !on || (same_vec("gdn default o", dr.o, both.o) && same_vec("gdn default S", dr.s, both.s)));
            std::printf("  %s p31w1 gdn default routing %s (W17 preps %llu scans %llu, P31 preps %llu scans %llu)\n",
                        dok ? "ok  " : "FAIL", tc.tag, static_cast<unsigned long long>(w17p), static_cast<unsigned long long>(w17s),
                        static_cast<unsigned long long>(p31p), static_cast<unsigned long long>(p31s));
            CHECK(dok);
            all_ok = all_ok && dok;
        }
    }
    gdn_reset_overrides();
    std::printf("  PF_GDN_P31 (S bits, prep-only W / U bits, o tolerance, counters, graph, routing): %s\n", all_ok ? "PASS" : "FAIL");
}

// ====================================================================================== G2: GDN_PREP_P31W2 (prep_p20<false> + exact scan<6>)
[[maybe_unused]] void p31w2_prep_test() {
    std::printf("[p31w2] MAGNETO_Q4_GDN_PREP_P31W2 (prep_p20<false>, exact scan<6, t, t, t>) vs w10<true> + scan<6, t, t, t>\n");
    Guard guard;
    // override normalization (-5 -> -1, 0, 1, 7 -> 1) + env default
    bool knob_ok = true;
    qwen4_gdn_set_prep_p31w2_override_for_test(-5);
    knob_ok = knob_ok && qwen4_gdn_get_prep_p31w2_override_for_test() == -1;
    qwen4_gdn_set_prep_p31w2_override_for_test(0);
    knob_ok = knob_ok && qwen4_gdn_get_prep_p31w2_override_for_test() == 0;
    qwen4_gdn_set_prep_p31w2_override_for_test(7);
    knob_ok = knob_ok && qwen4_gdn_get_prep_p31w2_override_for_test() == 1;
    qwen4_gdn_set_prep_p31w2_override_for_test(-1);
    if (!env_set("MAGNETO_Q4_GDN_PREP_P31W2")) knob_ok = knob_ok && !qwen4_gdn_prep_p31w2_env_enabled_for_test();  // [P31W2 pruned] opt-in default 0
    qwen4_gdn_reset_prep_p31w2_launches_for_test();
    knob_ok = knob_ok && qwen4_gdn_prep_p31w2_launches_for_test() == 0u;
    CHECK(knob_ok);
    std::printf("  %s p31w2 prep knobs\n", knob_ok ? "ok  " : "FAIL");

    struct C {
        const char*          tag;
        std::vector<int32_t> lens;
        std::vector<int32_t> in_rec;
    };
    const C cases[] = {
        {"T=65 carried", {65}, {0}},
        {"T=300 fresh", {300}, {-1}},
        {"ragged {200, 99}", {200, 99}, {0, -1}},
    };  // all <= 512 tokens: one un-sliced launch, so the workspace holds W | U | P of the whole call
    Rng rng(0x31A2B3ULL);
    for (const C& tc : cases) {
        GdnDims d;
        d.num_k_heads          = 8u;
        d.num_v_heads          = 16u;
        d.qk_repeated_by_ratio = true;
        const size_t         ns = tc.lens.size();
        std::vector<int32_t> cu{0};
        for (const int32_t L : tc.lens) cu.push_back(cu.back() + L);
        const size_t   T  = size_t(cu.back());
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec = uint64_t(SZ) * 4u;
        auto           dstate = dalloc((1u + ns) * rec, false);
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);
        const SlotStateView  sv{dstate.view(), rec};
        const GdnIn          in  = gdn_gen(rng, T, d);
        GdnDev               dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[size_t(cu[s + 1]) - 1u] = int32_t(1u + s);
        auto           bt   = make_batch(cu, tc.in_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws   = dalloc(wsb, false);
        auto           o    = dalloc(T * orow, false);
        struct Res {
            std::vector<uint16_t> o;
            std::vector<float>    s, wsf;
            uint64_t              prep = 0, scan6 = 0, w17p = 0, w17s = 0, p31p = 0, p31s = 0;
        };
        const auto run = [&](int ov) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(o.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view(rec, ns * rec), 0xFF, ns * rec));
            gdn_pin_w17(0);                                    // W17 slots, P31 off, P20 / P22 / P23 / P27 / P30W2 off
            qwen4_gdn_set_scan6_opt_p31w2_override_for_test(0);  // exact legacy scan<6, t, t, t> block order
            qwen4_gdn_set_prep_p31w2_override_for_test(ov);
            qwen4_gdn_reset_prep_p31w2_launches_for_test();
            qwen4_gdn_reset_scan6_opt_p31w2_launches_for_test();
            qwen4_gdn_reset_pf_p31_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                                dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                                o.view(), ws.view()));
            sync();
            Res r;
            r.o     = dl<uint16_t>(o.view(), T * ROW);
            r.s     = dl<float>(dstate.view(rec, ns * rec), ns * SZ);
            r.wsf   = dl<float>(ws.view(), T * nv * (2u * HD + 64u));
            r.prep  = qwen4_gdn_prep_p31w2_launches_for_test();
            r.scan6 = qwen4_gdn_scan6_opt_p31w2_launches_for_test();
            r.w17p  = qwen4_gdn_w17_prep_launches_for_test();
            r.w17s  = qwen4_gdn_w17_scan_launches_for_test();
            r.p31p  = qwen4_gdn_pf_p31_prep_launches_for_test();
            r.p31s  = qwen4_gdn_pf_p31_scan_launches_for_test();
            gdn_reset_overrides();
            return r;
        };
        const Res off = run(0);
        const Res on  = run(1);
        const Res dflt = run(-1);  // P31 pinned to 0 by gdn_pin_w17: the unpinned env default must yield to the explicit pin

        const size_t nW = T * nv * HD, nP = T * nv * 64u;
        const auto   cut = [](const std::vector<float>& x, size_t a, size_t n) {
            return std::vector<float>(x.begin() + static_cast<std::ptrdiff_t>(a), x.begin() + static_cast<std::ptrdiff_t>(a + n));
        };
        const std::string tg = std::string(tc.tag);
        bool ok = same_vec(tg + " S", on.s, off.s) && same_vec(tg + " W", cut(on.wsf, 0u, nW), cut(off.wsf, 0u, nW)) &&
                  same_vec(tg + " U", cut(on.wsf, nW, nW), cut(off.wsf, nW, nW)) && same_vec(tg + " dflt o", dflt.o, off.o) &&
                  same_vec(tg + " dflt S", dflt.s, off.s);
        // P: 3-term FP16 WMMA vs exact w10 P_raw where the reference wrote a finite value
        const std::vector<float> pg = cut(on.wsf, 2u * nW, nP), pr = cut(off.wsf, 2u * nW, nP);
        double                   num = 0.0, den = 0.0;
        size_t                   nonfinite = 0;
        for (size_t i = 0; i < pr.size(); ++i) {
            if (!std::isfinite(pr[i])) continue;
            if (!std::isfinite(pg[i])) {
                ++nonfinite;
                continue;
            }
            num += (double(pg[i]) - double(pr[i])) * (double(pg[i]) - double(pr[i]));
            den += double(pr[i]) * double(pr[i]);
        }
        const double prel = std::sqrt(num / std::max(den, 1e-30));
        const GDiff  od   = gdiff_bf16(on.o, off.o);
        ok = ok && nonfinite == 0u && prel <= 1e-4 && od.nonfinite == 0u && od.rel <= 2e-3;
        // counters: one prep_p31w2 launch per W17 prep; the scan slot stays the exact scan<6> (no P31 scan, no P31W2 block order)
        const bool cnt_ok = off.prep == 0u && on.prep == 1u && dflt.prep == 0u && on.w17p == 1u && on.w17s == 1u &&
                            on.p31p == 0u && on.p31s == 0u && on.scan6 == 0u && off.w17s == 1u && off.p31s == 0u;
        CHECK(ok);
        CHECK(cnt_ok);
        std::printf("  %s p31w2 prep %s: S/W/U == | P %.2e | o vs baseline %.2e | prep launches %llu (want 1)\n",
                    (ok && cnt_ok) ? "ok  " : "FAIL", tc.tag, prel, od.rel, static_cast<unsigned long long>(on.prep));
    }
    gdn_reset_overrides();
}

} // namespace p31w1_gp_test

// ==================================================================================================================== entry point
[[maybe_unused]] bool qwen4_p31w1_prefill_gdn_p2p_gpu_test() {
    namespace pt = p31w1_gp_test;
    const int f0 = g_failures;
    std::printf("[p31w1] Phase 31 Wave 1: PF_P2P_BULK_ALL_P31 / DEC_P2P_MWG_P31 / PF_GDN_P31\n");
    pt::Guard guard;
    pt::p31_knobs_test();
    pt::p31_mwg_loopback_test();
    pt::p31_mwg_dual_test();
    pt::p31_bulk_test();
    pt::p31_gdn_test();
    pt::p31w2_prep_test();
    return g_failures == f0;
}
