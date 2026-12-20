// models/qwen4/tests/test_p28_hc_router.inc -- [P28] property tests (gfx1201):
//   * MAGNETO_Q4_HC_ROUTER_FUSE_P28 : k_hc_up_mix_router_p28 (decode mHC up + mix FUSED with router + top-k + sg + dedup, ONE launch;
//                                     launch_q4_hc_norm_down_router_shared_p28 / Q4HcRouterP28Scope) and its standalone twin
//                                     k_q4_hc_router_shared_p28 (launch_q4_hc_router_shared_p28)
//   * MAGNETO_Q4_HC_PLANAR_PF_P28  : k_hc_norm_down_wmma_i8_bm32_p28 (row-split BM = 32 Class F W16 down at T >= 512; 0-bit vs bm32_w16)
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness helpers (gpu, sync,
// dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, CHECK, CHECK_OK) and AFTER `test_p24_w1_mhc.inc` (reuses
// p24_w1_test::make_weights / pin_prefill_w16 / Guard, exactly like test_p27b_nonmoe_pf.inc). It briefly closes the anonymous namespace
// to include the kernel headers and redeclare hooks verbatim, then reopens it. Every helper lives in `p28_test`; an RAII guard restores
// every override this suite touches to -1 (also on early exit / failed CHECKs).
//
// WIRING (coordinator, 3 places in `test_qwen4_kernels_gpu.cpp`, the test_p27b pattern):
//   1. after `#include "test_p27b_nonmoe_pf.inc"` (before the closing `} // namespace`):
//          #include "test_p28_hc_router.inc"
//   2. in main(), next to the other startup pins (MAGNETO_Q4_HC_PLANAR_PF_P28 defaults ON inside hc_collapse_f_i8_w16 for every
//      read_f / mixer_f at T in [512, 2048): pin it OFF so the legacy P16..P27 Class F suites keep running the exact bm32_w16 kernel
//      and a P28 defect can only surface in this suite):
//          set_hc_planar_pf_p28_override(0);
//   3. at the end of main(), after `p27b_nonmoe_pf_gpu_test();`:
//          set_hc_router_fuse_p28_override(-1); set_hc_planar_pf_p28_override(-1);
//          qwen4_p28_hc_router_gpu_test();
//      (MAGNETO_Q4_HC_ROUTER_FUSE_P28 only acts through launch_q4_hc_router_shared_p28 / the graph wiring: no startup pin needed.)
//
// Asserts (entry point `bool qwen4_p28_hc_router_gpu_test()`, true iff no CHECK of this suite failed):
//   K.  Both knobs: override -1 / 0 / 1 / 5 -> -1 / 0 / 1 / 1, env default ON unless exactly "0", counter resets.
//   R1. P28 == explicit P20 (launch_q4_router_topk_p20: logits / ids / weights) bit for bit, sg == k_shared_sgate
//       (launch_moe_shared_act) bit for bit, over T = 1, 2, 3, 4, 5, 8, 12, 16 x {uniform, 8 hot identical rows (exact ties),
//       all-zero x (all-tie row: ids 0..7), mixed, all-negative logits, extreme logits (|l| ~ 1e3: softmax underflow -> zero-prob
//       ties)}; T >= 2 with the dedup tables (tile 4 / 8 / 16 cycling) == launch_q4_router_topk_dedup_p22's WHOLE MoE workspace
//       image bit for bit (out flag true), T == 1: flag false, MoE workspace untouched; topk 1 / 3 / 6 with renorm off; ticket word
//       == 0 after every launch; weights / logits nonfinite == 0.
//   R2. rows_exact: P28 at T = 16 and T = 8: row t == P28 at T = 1 on row t alone (logits, ids, weights, sg).
//   R3. Null logits view: the logits staged in the workspace (+ 256 B) == P20 logits, ids / weights / sg unchanged.
//   R4. 16 back-to-back launches (T cycling 1..16, distinct output sets, no sync in between): each == its P20 / sg reference, ticket
//       == 0 at the end; then 16 more on the SAME outputs: deterministic (bit-identical to the first set).
//   R5. Rejections (InvalidArgument, nothing launched, counter unchanged): T = 0 / 17, topk 0 / 9, misaligned x, ws too small without
//       logits, sg without gate_inp. Dedup fallbacks (flag false, MoE workspace untouched, router outputs == P20): tile 3 / 32,
//       moe.n 100, MoE workspace 4 B short, misaligned MoE view, out flag nullptr.
//   R6. HipGraph: T = 8 with dedup + sg captured ONCE (counter +1), 12 replays with fresh x (uniform / tie / mixed) and the MoE
//       pre-image restored == eager P20 + P22 dedup + k_shared_sgate, ticket 0 after every replay, counter unchanged by replays.
//   F1. Fused up + mix + router through all three Class X routes of the MoE block (launch_q4_hc_norm_down_router_shared_p28 = read;
//       Scope + launch_hc_write_read = 1x deferred write; launch_hc_norm_w32_x + Scope + launch_hc_read_from_hn = TP = 2), legacy SIMT
//       decode pins, T = 1, 2, 3, 4, 5, 8, 12, 16 x {uniform, 8 identical router rows (exact ties)} x dedup tile 0 / 4 / 8 / 16:
//       fused == unfused mHC + P20 / P22 + k_shared_sgate bit for bit (x, inj, h, logits, ids, weights, sg, WHOLE MoE ws image),
//       fused counter +1, standalone counter +0, every ticket word 0.
//   F2. rows_exact of the fused path: T = 16 / 8 row t == T = 1 on row t (x, inj, logits, ids, weights, sg).
//   F3. Not fused (knob 0; P24 forced on = a different up + mix arithmetic): the standalone router follows, outputs == unfused.
//   F4. 8 back-to-back fused launches (T = 1..8, no sync between): tickets 0, each == unfused.
//   F5. HipGraph: fused entry (T = 8, dedup + sg) captured once, 6 replays with fresh h == eager unfused, counter +1 at capture only.
//   P1. PLANAR_PF_P28 = 1 vs 0 (pin_prefill_w16, BM128 0): read_f (inj) / mixer_f / write_read_f BF16 y at T = 512, 577 (tail tile),
//       1100 -> h / x / r_inv / d / inj bit-identical, x nonfinite == 0; P28 counter +1 for read_f / mixer_f, +0 for write_read_f
//       (fused write keeps bm32_w16) and for P28 = 0; the W16 pair counter +1 both ways. Not taken: T = 256 (< 512), T = 1100 with
//       BM128 forced on.
//   P2. Token-sliced read_f (3 unaligned slices of T = 1100) == unsliced, P28 +1 per slice.
//   P3. HipGraph: read_f T = 577 captured once with P28 = 1, 2 replays (fresh h / inj, 0xFF-poisoned x / workspace) == eager P28 = 0.
// Not covered here (needs tatooine): rocprofv3 timings, the ISA PRIV / VSP / SSP / VGPR / LDS audit of the two new kernels, end-to-end
// KL / T = 0 parity of the wired engine.

} // namespace
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"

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
// Verbatim redeclarations (definitions: qwen4_router.hip / qwen4_mhc.hip; duplicates of earlier .inc declarations are legal).
Status   launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t topk, bool renorm);
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;
} // namespace magneto::qwen4

namespace {
namespace p28_test {

constexpr uint32_t kE     = 256u;   // experts
constexpr uint32_t kK     = 2048u;  // hidden
constexpr uint32_t kMaxT  = 16u;
constexpr uint32_t kTopk  = 8u;
constexpr uint32_t kInter = 8u;     // dummy shared intermediate of the launch_moe_shared_act sg reference

void reset_all() {
    set_hc_router_fuse_p28_override(-1);
    set_hc_planar_pf_p28_override(-1);
    qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
    set_mhc_pf_bm128_p24_override(-1);
    set_mhc_down_occ_p21_override(-1);
    set_pf_mhc_p23_override(-1);
    set_mhc_dec_i8_p24_override(-1);
    set_mhc_cu_p25_override(-1);
    set_hc_wn_down_p25_override(-1);
    set_dec_mhc_p2p_p23_override(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

// One CHECK; prints the first differing byte on failure only.
bool same(const std::string& what, const void* a, const void* b, size_t bytes) {
    const bool ok = (bytes == 0u) || std::memcmp(a, b, bytes) == 0;
    CHECK(ok);
    if (!ok) {
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        size_t      i  = 0;
        while (i < bytes && pa[i] == pb[i]) ++i;
        std::fprintf(stderr, "  p28 MISMATCH [%s]: first diff at byte %zu of %zu (0x%02x vs 0x%02x)\n", what.c_str(), i, bytes,
                     static_cast<unsigned>(pa[i]), static_cast<unsigned>(pb[i]));
    }
    return ok;
}

template <class V>
bool same_vec(const std::string& what, const V& a, const V& b) {
    if (a.size() != b.size()) {
        CHECK(a.size() == b.size());
        std::fprintf(stderr, "  p28 SIZE MISMATCH [%s]: %zu vs %zu\n", what.c_str(), a.size(), b.size());
        return false;
    }
    return same(what, a.data(), b.data(), a.size() * sizeof(a[0]));
}

size_t nonfinite(const std::vector<float>& v) {
    size_t n = 0;
    for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
    return n;
}

// OR of every ticket word of a P28 workspace ([0, kQ4HcRouterP28ZeroBytes)): 0 iff every ticket self-reset.
uint32_t tickets_or(const DeviceBuffer& ws) {
    const auto w = dl<uint32_t>(ws.view(0u, kQ4HcRouterP28ZeroBytes), size_t(kQ4HcRouterP28ZeroBytes / 4u));
    uint32_t   r = 0u;
    for (const uint32_t v : w) r |= v;
    return r;
}

// W4A8 MoE workspace pre-image: done[256] zero + a byte pattern elsewhere (every byte the dedup tail must not touch is compared).
std::vector<uint8_t> moe_image(uint64_t bytes) {
    std::vector<uint8_t> img(bytes);
    for (size_t i = 0; i < img.size(); ++i) img[i] = (i < 1024u) ? uint8_t(0u) : uint8_t((i * 131u + 7u) & 0xFFu);
    return img;
}

// Router-side outputs of one launch (P28 or reference) + the MoE workspace image after it.
struct Rt {
    bool                 ok     = false;
    bool                 done   = false;  // out_dedup_done
    uint32_t             ticket = 0xFFFFFFFFu;
    std::vector<float>   lg, wts, sg;
    std::vector<int32_t> ids;
    std::vector<uint8_t> moe;
};

struct Dist {
    const char*         name;
    const DeviceBuffer* x;
    const DeviceBuffer* w;
};

// ==================================================================================================================== KNOBS
bool knobs_test() {
    const auto env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    };
    const auto env_opt_in = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    };
    bool ok = true;
    set_hc_router_fuse_p28_override(0);
    ok = ok && !qwen4_hc_router_fuse_p28_enabled() && get_hc_router_fuse_p28_override() == 0;
    set_hc_router_fuse_p28_override(5);
    ok = ok && qwen4_hc_router_fuse_p28_enabled() && get_hc_router_fuse_p28_override() == 1;
    set_hc_router_fuse_p28_override(1);
    ok = ok && qwen4_hc_router_fuse_p28_enabled() && get_hc_router_fuse_p28_override() == 1;
    set_hc_router_fuse_p28_override(-7);
    ok = ok && get_hc_router_fuse_p28_override() == -1 &&
         qwen4_hc_router_fuse_p28_enabled() == env_on("MAGNETO_Q4_HC_ROUTER_FUSE_P28");
    reset_hc_router_fuse_p28_launches();
    ok = ok && get_hc_router_fuse_p28_launches() == 0u && get_hc_router_fuse_p28_dedup_launches() == 0u;

    set_hc_planar_pf_p28_override(0);
    ok = ok && !qwen4_hc_planar_pf_p28_enabled() && get_hc_planar_pf_p28_override() == 0;
    set_hc_planar_pf_p28_override(5);
    ok = ok && qwen4_hc_planar_pf_p28_enabled() && get_hc_planar_pf_p28_override() == 1;
    set_hc_planar_pf_p28_override(1);
    ok = ok && qwen4_hc_planar_pf_p28_enabled() && get_hc_planar_pf_p28_override() == 1;
    set_hc_planar_pf_p28_override(-7);
    ok = ok && get_hc_planar_pf_p28_override() == -1 &&
         qwen4_hc_planar_pf_p28_enabled() == env_opt_in("MAGNETO_Q4_HC_PLANAR_PF_P28");
    reset_hc_planar_pf_p28_launches();
    ok = ok && get_hc_planar_pf_p28_launches() == 0u;

    // Workspace layout: tickets [0, 256), chunk partials [256, 256 + 256 KiB), logits staging 16 KiB.
    ok = ok && q4_hc_router_p28_ws_bytes() == kQ4HcRouterP28WsBytes && q4_hc_router_p28_ws_bytes(1u) == kQ4HcRouterP28WsBytes &&
         q4_hc_router_p28_ws_bytes(16u) == kQ4HcRouterP28WsBytes && kQ4HcRouterP28WsBytes == 278784u &&
         kQ4HcRouterP28LgStageOff == 256u + 262144u && kQ4HcRouterP28ZeroBytes == 256u &&
         kQ4HcRouterP28GroupOff + 16u * 4u <= kQ4HcRouterP28FinalOff && kQ4HcRouterP28FinalOff + 4u <= kQ4HcRouterP28ZeroBytes;
    CHECK(ok);
    std::printf("  knobs HC_ROUTER_FUSE_P28 / HC_PLANAR_PF_P28 (override -1 / 0 / 1 / 5, env default on, counters, ws bytes): %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// ==================================================================================================================== ROUTER
bool router_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_all();

    const Q4RouterDedupP22Layout L = q4_router_dedup_p22_layout(kE, kK, kQ4RouterDedupP22MaxP);  // N = hidden = 2048
    CHECK(L.counts == 1024u && L.off == 1051648u && L.toff == 1052928u && L.sorted == 1054208u);

    // MoE workspace pre-image: done[256] zero + a byte pattern elsewhere (every byte P28 / P22 must not touch is compared too).
    const uint64_t       moe_bytes = q4_align256(L.end) + 4096u;
    std::vector<uint8_t> img0(moe_bytes);
    for (size_t i = 0; i < img0.size(); ++i) img0[i] = (i < 1024u) ? uint8_t(0u) : uint8_t((i * 131u + 7u) & 0xFFu);
    auto dmoe_a = dalloc(moe_bytes, false);  // P28
    auto dmoe_b = dalloc(moe_bytes, false);  // P22 reference

    auto p28ws = dalloc(q4_hc_router_p28_ws_bytes());             // zeroed ONCE: self-reset contract from here on
    auto rws   = dalloc(q4_router_wmma_fused_w15_ws_bytes());     // w15 / P20 / P22 router workspace, zeroed ONCE

    Rng rg(0x28A0C0DEULL);
    // Weights: uniform; 8 hot IDENTICAL rows (exact logit ties under a constant x); all-negative rows (x = +1 -> every logit < 0);
    // large-scale rows (with the large x: |logit| ~ 1e3 -> softmax underflow, zero-probability ties broken by the lowest id).
    auto                  dw  = dup(rand_bf16(rg, size_t(kE) * kK, 0.02));
    std::vector<uint16_t> wsk = rand_bf16(rg, size_t(kE) * kK, 0.02);
    const uint32_t        hot[8] = {5u, 17u, 33u, 64u, 99u, 128u, 200u, 255u};
    for (const uint32_t e : hot) {
        for (size_t i = 0; i < kK; ++i) wsk[size_t(e) * kK + i] = f2b(0.01f);
    }
    auto                  dwsk = dup(wsk);
    std::vector<uint16_t> wng  = rand_bf16(rg, size_t(kE) * kK, 0.02);
    for (auto& v : wng) v = static_cast<uint16_t>(v | 0x8000u);  // -|w| (and -0 for zeros)
    auto dwng = dup(wng);
    auto dwbg = dup(rand_bf16(rg, size_t(kE) * kK, 1.0));

    const size_t          rows = kMaxT + 1u;  // 17 rows (T = 17 rejection)
    std::vector<uint16_t> xr   = rand_bf16(rg, rows * kK, 1.0);
    std::vector<uint16_t> xs(rows * kK, f2b(1.0f));
    std::vector<uint16_t> xz(rows * kK, uint16_t(0u));
    std::vector<uint16_t> xm = xr;
    for (size_t t = 0; t < rows; ++t) {
        for (size_t i = 0; i < kK; ++i) {
            if (t % 2u == 1u) xm[t * kK + i] = f2b(1.0f);
            if (t == 3u || t == 11u) xm[t * kK + i] = 0u;
        }
    }
    std::vector<uint16_t> xb  = rand_bf16(rg, rows * kK, 24.0);
    auto                  dxr = dup(xr), dxs = dup(xs), dxz = dup(xz), dxm = dup(xm), dxb = dup(xb);
    auto                  dgi = dup(rand_bf16(rg, kK, 0.05));
    sync();

    const Dist dists[] = {{"uniform", &dxr, &dw},       {"8hot-ties", &dxs, &dwsk}, {"all-zero-x", &dxz, &dw},
                          {"mixed", &dxm, &dwsk},       {"all-negative", &dxs, &dwng}, {"extreme", &dxb, &dwbg}};

    const auto xrows = [&](const DeviceBuffer& dx, uint32_t t0, uint32_t m) {
        return dx.view(uint64_t(t0) * kK * 2u, uint64_t(m) * kK * 2u);
    };
    const auto ticket_now = [&]() { return tickets_or(p28ws); };

    // ---- P28 run (fresh poisoned outputs; MoE pre-image uploaded first) ----
    const auto run_p28 = [&](const DeviceView& wv, const DeviceView& xv, uint32_t m, uint32_t topk, bool renorm, bool use_lg,
                             bool use_sg, const Q4RouterDedupP22Moe& moe, bool pass_flag) {
        Rt   o;
        auto dlg = dalloc(uint64_t(kMaxT) * kE * 4u, false), di = dalloc(uint64_t(kMaxT) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(kMaxT) * kTopk * 4u, false), dsg = dalloc(uint64_t(kMaxT) * 4u, false);
        CHECK_OK(gpu.st->memset_async(dlg.view(), 0xA5, dlg.size()));
        CHECK_OK(gpu.st->memset_async(di.view(), 0xA5, di.size()));
        CHECK_OK(gpu.st->memset_async(dwt.view(), 0xA5, dwt.size()));
        CHECK_OK(gpu.st->memset_async(dsg.view(), 0xA5, dsg.size()));
        upload_bytes(dmoe_a.view(), img0.data(), img0.size());
        Q4HcRouterP28Args a;
        a.x          = xv;
        a.w_router   = wv;
        a.logits     = use_lg ? dlg.view() : DeviceView{};
        a.ids        = di.view();
        a.wts        = dwt.view();
        a.ws         = p28ws.view();
        a.moe        = moe;
        a.num_tokens = m;
        a.topk       = topk;
        a.renorm     = renorm;
        if (use_sg) {
            a.gate_inp = dgi.view();
            a.sg       = dsg.view();
        }
        bool         flag = true;  // must be cleared by the launcher on every non-dedup outcome
        const Status st   = launch_q4_hc_router_shared_p28(*gpu.st, a, pass_flag ? &flag : nullptr);
        sync();
        o.ok     = st.ok();
        o.done   = pass_flag && flag;
        o.ticket = ticket_now();
        if (o.ok) {
            o.lg  = use_lg ? dl<float>(dlg.view(), size_t(m) * kE)
                           : dl<float>(p28ws.view(kQ4HcRouterP28LgStageOff, uint64_t(m) * kE * 4u), size_t(m) * kE);
            o.ids = dl<int32_t>(di.view(), size_t(m) * topk);
            o.wts = dl<float>(dwt.view(), size_t(m) * topk);
            if (use_sg) o.sg = dl<float>(dsg.view(), size_t(m));
        }
        o.moe = dl<uint8_t>(dmoe_a.view(), size_t(moe_bytes));
        return o;
    };

    // ---- reference: explicit P20 (or P22 with the dedup tables into dmoe_b when tile != 0) + k_shared_sgate ----
    const auto run_ref = [&](const DeviceView& wv, const DeviceView& xv, uint32_t m, uint32_t topk, bool renorm, uint32_t tile) {
        Rt   o;
        auto dlg = dalloc(uint64_t(kMaxT) * kE * 4u, false), di = dalloc(uint64_t(kMaxT) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(kMaxT) * kTopk * 4u, false), dsg = dalloc(uint64_t(kMaxT) * 4u, false);
        auto dga = dalloc(uint64_t(kMaxT) * kInter * 4u), dupv = dalloc(uint64_t(kMaxT) * kInter * 4u);
        auto dmid = dalloc(uint64_t(kMaxT) * kInter * 2u);
        upload_bytes(dmoe_b.view(), img0.data(), img0.size());
        Status st;
        if (tile == 0u) {
            st = launch_q4_router_topk_p20(*gpu.st, xv, wv, dlg.view(), di.view(), dwt.view(), rws.view(), m, kE, kK, topk, renorm);
        } else {
            Q4RouterDedupP22Moe moe;
            moe.ws   = dmoe_b.view();
            moe.n    = kK;
            moe.tile = tile;
            bool flag = false;
            qwen4_router_set_dedup_fuse_p22_override_for_test(1);
            st = launch_q4_router_topk_dedup_p22(*gpu.st, xv, wv, dlg.view(), di.view(), dwt.view(), rws.view(), m, kE, kK, topk,
                                                 renorm, moe, &flag);
            qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
            o.done = flag;
        }
        const Status ss = launch_moe_shared_act(*gpu.st, dga.view(), dupv.view(), xv, dgi.view(), dmid.view(), dsg.view(), m, kK,
                                                kInter);
        sync();
        o.ok = st.ok() && ss.ok();
        CHECK(o.ok);
        if (o.ok) {
            o.lg  = dl<float>(dlg.view(), size_t(m) * kE);
            o.ids = dl<int32_t>(di.view(), size_t(m) * topk);
            o.wts = dl<float>(dwt.view(), size_t(m) * topk);
            o.sg  = dl<float>(dsg.view(), size_t(m));
        }
        o.moe = dl<uint8_t>(dmoe_b.view(), size_t(moe_bytes));
        return o;
    };

    // Rows [a0, a0 + n) of a == rows [b0, b0 + n) of b (logits / ids / weights, + sg when both have it).
    const auto same_rt = [&](const std::string& tag, const Rt& a, size_t a0, const Rt& b, size_t b0, size_t n, uint32_t topk) {
        const bool sized = a.ok && b.ok && a.lg.size() >= (a0 + n) * kE && b.lg.size() >= (b0 + n) * kE &&
                           a.ids.size() >= (a0 + n) * topk && b.ids.size() >= (b0 + n) * topk;
        CHECK(sized);
        if (!sized) {
            std::fprintf(stderr, "  p28 [%s]: launch failed or outputs missing\n", tag.c_str());
            return;
        }
        same("logits" + tag, &a.lg[a0 * kE], &b.lg[b0 * kE], n * kE * 4u);
        same("ids" + tag, &a.ids[a0 * topk], &b.ids[b0 * topk], n * topk * 4u);
        same("weights" + tag, &a.wts[a0 * topk], &b.wts[b0 * topk], n * topk * 4u);
        if (a.sg.size() >= a0 + n && b.sg.size() >= b0 + n) same("sg" + tag, &a.sg[a0], &b.sg[b0], n * 4u);
    };

    // ---- R1. P28 == P20 (+ P22 dedup image) + k_shared_sgate ----
    size_t   n_cases = 0;
    uint32_t tile_i  = 0;
    for (const Dist& d : dists) {
        for (const uint32_t m : {1u, 2u, 3u, 4u, 5u, 8u, 12u, 16u}) {
            const uint32_t      tile = (m >= 2u) ? (4u << (tile_i++ % 3u)) : 4u;  // 4, 8, 16 cycling
            const std::string   tg   = std::string(" ") + d.name + " T=" + std::to_string(m) + " tile=" + std::to_string(tile);
            Q4RouterDedupP22Moe moe;
            moe.ws   = dmoe_a.view();
            moe.n    = kK;
            moe.tile = tile;
            const Rt ref = run_ref(d.w->view(), xrows(*d.x, 0u, m), m, kTopk, true, m >= 2u ? tile : 0u);
            const Rt got = run_p28(d.w->view(), xrows(*d.x, 0u, m), m, kTopk, true, true, true, moe, true);
            CHECK(got.ok && got.ticket == 0u && got.done == (m >= 2u));
            if (!(got.ok && got.ticket == 0u && got.done == (m >= 2u))) {
                std::fprintf(stderr, "  p28 R1%s: ok %d ticket %u done %d\n", tg.c_str(), int(got.ok), got.ticket, int(got.done));
            }
            same_rt(" R1" + tg, got, 0u, ref, 0u, m, kTopk);
            if (m >= 2u) {
                CHECK(ref.done);
                same_vec("R1 MoE ws image vs dedup_p22" + tg, got.moe, ref.moe);
            } else {
                same_vec("R1 MoE ws untouched at T = 1" + tg, got.moe, img0);
            }
            CHECK(nonfinite(got.wts) == 0u && nonfinite(got.lg) == 0u && nonfinite(got.sg) == 0u);
            ++n_cases;
        }
    }
    // topk 1 / 3 / 6, renorm off (P = T * topk not a multiple of 8)
    for (const uint32_t topk : {1u, 3u, 6u}) {
        for (const uint32_t m : {3u, 16u}) {
            const std::string   tg = " topk=" + std::to_string(topk) + " T=" + std::to_string(m) + " no-renorm";
            Q4RouterDedupP22Moe moe;
            moe.ws   = dmoe_a.view();
            moe.n    = kK;
            moe.tile = 4u;
            const Rt ref = run_ref(dw.view(), xrows(dxm, 0u, m), m, topk, false, 4u);
            const Rt got = run_p28(dw.view(), xrows(dxm, 0u, m), m, topk, false, true, true, moe, true);
            CHECK(got.ok && got.done && got.ticket == 0u);
            same_rt(" R1" + tg, got, 0u, ref, 0u, m, topk);
            same_vec("R1 MoE ws image vs dedup_p22" + tg, got.moe, ref.moe);
            ++n_cases;
        }
    }
    std::printf("  R1 P28 == P20 / dedup_p22 / k_shared_sgate: %zu cases compared bit for bit (failures reported above)\n", n_cases);

    // ---- R2. rows_exact ----
    for (const Dist* d : {&dists[0], &dists[3], &dists[5]}) {
        const std::string tg  = std::string(" R2 ") + d->name;
        const Rt          r16 = run_p28(d->w->view(), xrows(*d->x, 0u, kMaxT), kMaxT, kTopk, true, true, true, Q4RouterDedupP22Moe{},
                                        false);
        const Rt          r8  = run_p28(d->w->view(), xrows(*d->x, 0u, 8u), 8u, kTopk, true, true, true, Q4RouterDedupP22Moe{}, false);
        same_rt(tg + " T=8 vs T=16", r8, 0u, r16, 0u, 8u, kTopk);
        for (uint32_t t = 0u; t < kMaxT; ++t) {
            const Rt solo = run_p28(d->w->view(), xrows(*d->x, t, 1u), 1u, kTopk, true, true, true, Q4RouterDedupP22Moe{}, false);
            same_rt(tg + " row " + std::to_string(t) + " T=16 vs T=1", r16, t, solo, 0u, 1u, kTopk);
        }
    }
    std::printf("  R2 rows_exact (T = 16 / 8 rows == T = 1 alone): done\n");

    // ---- R3. null logits view: staged in the workspace ----
    for (const uint32_t m : {1u, 7u, 16u}) {
        const std::string tg  = " R3 staged logits T=" + std::to_string(m);
        const Rt          ref = run_ref(dwsk.view(), xrows(dxm, 0u, m), m, kTopk, true, 0u);
        const Rt          got = run_p28(dwsk.view(), xrows(dxm, 0u, m), m, kTopk, true, false, true, Q4RouterDedupP22Moe{}, true);
        CHECK(got.ok && !got.done && got.ticket == 0u);
        same_rt(tg, got, 0u, ref, 0u, m, kTopk);
    }

    // ---- R4. back-to-back launches (no sync in between) ----
    {
        struct Set {
            DeviceBuffer lg, ids, wts, sg;
        };
        std::vector<Set> sets(16);
        const auto       enqueue_all = [&]() {
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t    m = i + 1u;
                Q4HcRouterP28Args a;
                a.x          = xrows(dxr, 0u, m);
                a.w_router   = dw.view();
                a.gate_inp   = dgi.view();
                a.logits     = sets[i].lg.view();
                a.ids        = sets[i].ids.view();
                a.wts        = sets[i].wts.view();
                a.sg         = sets[i].sg.view();
                a.ws         = p28ws.view();
                a.num_tokens = m;
                a.topk       = kTopk;
                a.renorm     = true;
                CHECK_OK(launch_q4_hc_router_shared_p28(*gpu.st, a, nullptr));
            }
        };
        for (Set& s : sets) {
            s.lg  = dalloc(uint64_t(kMaxT) * kE * 4u);
            s.ids = dalloc(uint64_t(kMaxT) * kTopk * 4u);
            s.wts = dalloc(uint64_t(kMaxT) * kTopk * 4u);
            s.sg  = dalloc(uint64_t(kMaxT) * 4u);
        }
        sync();
        enqueue_all();
        sync();
        CHECK(ticket_now() == 0u);
        std::vector<Rt> first(16);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t m = i + 1u;
            Rt&            g = first[i];
            g.ok             = true;
            g.lg             = dl<float>(sets[i].lg.view(), size_t(m) * kE);
            g.ids            = dl<int32_t>(sets[i].ids.view(), size_t(m) * kTopk);
            g.wts            = dl<float>(sets[i].wts.view(), size_t(m) * kTopk);
            g.sg             = dl<float>(sets[i].sg.view(), size_t(m));
            const Rt ref     = run_ref(dw.view(), xrows(dxr, 0u, m), m, kTopk, true, 0u);
            same_rt(" R4 back-to-back #" + std::to_string(i), g, 0u, ref, 0u, m, kTopk);
        }
        enqueue_all();  // 16 more on the SAME outputs: deterministic
        sync();
        CHECK(ticket_now() == 0u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t m = i + 1u;
            Rt             g;
            g.ok  = true;
            g.lg  = dl<float>(sets[i].lg.view(), size_t(m) * kE);
            g.ids = dl<int32_t>(sets[i].ids.view(), size_t(m) * kTopk);
            g.wts = dl<float>(sets[i].wts.view(), size_t(m) * kTopk);
            g.sg  = dl<float>(sets[i].sg.view(), size_t(m));
            same_rt(" R4 second pass #" + std::to_string(i), g, 0u, first[i], 0u, m, kTopk);
        }
        std::printf("  R4 32 back-to-back launches (T = 1..16 twice, no sync between): ticket 0, == P20, deterministic\n");
    }

    // ---- R5. rejections + dedup fallbacks ----
    {
        auto       dlg = dalloc(uint64_t(rows) * kE * 4u), di = dalloc(uint64_t(rows) * kTopk * 4u);
        auto       dwt = dalloc(uint64_t(rows) * kTopk * 4u), dsg = dalloc(uint64_t(rows) * 4u);
        auto       small_ws = dalloc(256u);
        const auto base = [&](uint32_t m) {
            Q4HcRouterP28Args a;
            a.x          = xrows(dxr, 0u, m);
            a.w_router   = dw.view();
            a.logits     = dlg.view();
            a.ids        = di.view();
            a.wts        = dwt.view();
            a.ws         = p28ws.view();
            a.num_tokens = m;
            a.topk       = kTopk;
            return a;
        };
        const auto reject = [&](const std::string& what, const Q4HcRouterP28Args& a) {
            const uint64_t c0   = get_hc_router_fuse_p28_launches();
            bool           flag = true;
            const Status   st   = launch_q4_hc_router_shared_p28(*gpu.st, a, &flag);
            sync();
            const bool ok = !st.ok() && st.code == ErrorCode::InvalidArgument && !flag && !q4_hc_router_p28_supported(a) &&
                            get_hc_router_fuse_p28_launches() == c0 && ticket_now() == 0u;
            if (!ok) std::fprintf(stderr, "  p28 R5 reject [%s] not rejected cleanly\n", what.c_str());
            CHECK(ok);
        };
        Q4HcRouterP28Args a = base(4u);
        CHECK(q4_hc_router_p28_supported(a));
        a.num_tokens = 0u;
        reject("T = 0", a);
        a            = base(4u);
        a.num_tokens = 17u;
        a.x          = xrows(dxr, 0u, 17u);
        reject("T = 17", a);
        a      = base(4u);
        a.topk = 0u;
        reject("topk 0", a);
        a.topk = 9u;
        reject("topk 9", a);
        a   = base(4u);
        a.x = dxr.view(2u, uint64_t(4u) * kK * 2u);
        reject("misaligned x", a);
        a        = base(4u);
        a.logits = DeviceView{};
        a.ws     = small_ws.view();
        reject("ws too small without logits", a);
        a    = base(4u);
        a.sg = dsg.view();
        reject("sg without gate_inp", a);

        // Dedup fallbacks: router outputs == P20, flag false, MoE workspace untouched.
        constexpr uint32_t m   = 8u;
        const Rt           ref = run_ref(dw.view(), xrows(dxr, 0u, m), m, kTopk, true, 0u);
        Q4RouterDedupP22Moe good;
        good.ws   = dmoe_a.view();
        good.n    = kK;
        good.tile = 4u;
        const auto fb = [&](const std::string& what, const Q4RouterDedupP22Moe& moe, bool pass_flag) {
            const uint64_t d0  = get_hc_router_fuse_p28_dedup_launches();
            const Rt       got = run_p28(dw.view(), xrows(dxr, 0u, m), m, kTopk, true, true, true, moe, pass_flag);
            CHECK(got.ok && !got.done && got.ticket == 0u && get_hc_router_fuse_p28_dedup_launches() == d0);
            same_rt(" R5 fallback " + what, got, 0u, ref, 0u, m, kTopk);
            same_vec("R5 fallback " + what + ": MoE ws untouched", got.moe, img0);
        };
        Q4RouterDedupP22Moe bad = good;
        bad.tile                = 3u;
        fb("tile 3", bad, true);
        bad.tile = 32u;
        fb("tile 32", bad, true);
        bad   = good;
        bad.n = 100u;
        fb("moe.n 100", bad, true);
        bad    = good;
        bad.ws = dmoe_a.view(0u, L.sorted + 4u * uint64_t(m) * kTopk - 4u);
        fb("MoE ws 4 B short", bad, true);
        bad    = good;
        bad.ws = dmoe_a.view(2u, moe_bytes - 2u);
        fb("misaligned MoE ws", bad, true);
        fb("out_dedup_done nullptr", good, false);
        std::printf("  R5 rejections (7) + dedup fallbacks (6): done\n");
    }

    // ---- R6. HipGraph: capture once, replay with fresh x in place ----
    {
        constexpr uint32_t M    = 8u;
        constexpr uint32_t tile = 8u;
        auto gx = dalloc(uint64_t(M) * kK * 2u, false), gl = dalloc(uint64_t(M) * kE * 4u), gi = dalloc(uint64_t(M) * kTopk * 4u);
        auto gw = dalloc(uint64_t(M) * kTopk * 4u), gs = dalloc(uint64_t(M) * 4u);
        upload_bytes(gx.view(), xr.data(), uint64_t(M) * kK * 2u);
        upload_bytes(dmoe_a.view(), img0.data(), img0.size());
        Q4HcRouterP28Args a;
        a.x          = gx.view();
        a.w_router   = dwsk.view();
        a.gate_inp   = dgi.view();
        a.logits     = gl.view();
        a.ids        = gi.view();
        a.wts        = gw.view();
        a.sg         = gs.view();
        a.ws         = p28ws.view();
        a.moe.ws     = dmoe_a.view();
        a.moe.n      = kK;
        a.moe.tile   = tile;
        a.num_tokens = M;
        a.topk       = kTopk;
        a.renorm     = true;
        std::unique_ptr<HipGraphExec> exec;
        bool                          flag = false;
        const uint64_t                c0   = get_hc_router_fuse_p28_launches();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_hc_router_shared_p28(*gpu.st, a, &flag));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(flag && get_hc_router_fuse_p28_launches() == c0 + 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 12; ++rep) {
                const std::vector<uint16_t>& src = (rep % 3 == 0) ? xr : ((rep % 3 == 1) ? xs : xm);
                std::vector<uint16_t>        nx(src.begin(), src.begin() + std::ptrdiff_t(size_t(M) * kK));
                if (rep % 3 == 0) nx = rand_bf16(rg, size_t(M) * kK, 1.0);
                upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                upload_bytes(dmoe_a.view(), img0.data(), img0.size());
                CHECK_OK(gpu.st->memset_async(gl.view(), 0xA5, gl.size()));
                CHECK_OK(gpu.st->memset_async(gi.view(), 0xA5, gi.size()));
                CHECK_OK(gpu.st->memset_async(gs.view(), 0xA5, gs.size()));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const std::string tg = " R6 graph replay " + std::to_string(rep);
                CHECK(ticket_now() == 0u);
                Rt g;
                g.ok        = true;
                g.lg        = dl<float>(gl.view(), size_t(M) * kE);
                g.ids       = dl<int32_t>(gi.view(), size_t(M) * kTopk);
                g.wts       = dl<float>(gw.view(), size_t(M) * kTopk);
                g.sg        = dl<float>(gs.view(), size_t(M));
                g.moe       = dl<uint8_t>(dmoe_a.view(), size_t(moe_bytes));
                auto     ex = dup(nx);
                const Rt e  = run_ref(dwsk.view(), ex.view(), M, kTopk, true, tile);
                same_rt(tg + " vs eager P22 + sgate", g, 0u, e, 0u, M, kTopk);
                same_vec("MoE ws image" + tg, g.moe, e.moe);
            }
        }
        CHECK(get_hc_router_fuse_p28_launches() == c0 + 1u);  // replays never count
        std::printf("  R6 HipGraph (T = 8, dedup + sg, 12 replays): done\n");
    }

    const bool ok = g_failures == f0;
    std::printf("  HC_ROUTER_FUSE_P28 router overall: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ==================================================================================================================== FUSED
// k_hc_up_mix_router_p28 through the three Class X collapse routes of the MoE block:
//   kind 0 = launch_q4_hc_norm_down_router_shared_p28 (plain read, == launch_hc_read + router),
//   kind 1 = Q4HcRouterP28Scope + launch_hc_write_read (1x deferred residual write),
//   kind 2 = launch_hc_norm_w32_x + Q4HcRouterP28Scope + launch_hc_read_from_hn (the TP = 2 post-norm half).
// Reference = the same mHC entry WITHOUT the scope + explicit P20 (tile == 0) / P22 dedup (tile != 0) + k_shared_sgate.
bool fused_test() {
    namespace pt = p24_w1_test;
    using pt::kH;
    using pt::kHC;
    using pt::kN;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();  // the production legacy SIMT Class X dispatch (every experimental decode path off)
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);  // T == 1 write_read must take the [12-7] split (env-independent), not the P23 commit pair

    Rng        rg(0x28F05EDULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const HcWeights& hw = wb.hw;

    const Q4RouterDedupP22Layout L         = q4_router_dedup_p22_layout(kE, kK, kQ4RouterDedupP22MaxP);
    const uint64_t               moe_bytes = q4_align256(L.end) + 4096u;
    const std::vector<uint8_t>   img0      = moe_image(moe_bytes);
    auto                         dmoe      = dalloc(moe_bytes, false);
    auto                         p28ws     = dalloc(q4_hc_router_p28_ws_bytes());          // zeroed ONCE
    auto                         rws       = dalloc(q4_router_wmma_fused_w15_ws_bytes());  // zeroed ONCE

    auto                  dw  = dup(rand_bf16(rg, size_t(kE) * kK, 0.02));
    std::vector<uint16_t> wsk = rand_bf16(rg, size_t(kE) * kK, 0.02);
    for (const uint32_t e : {3u, 40u, 77u, 128u, 129u, 200u, 201u, 255u}) {  // 8 identical rows: exact logit ties for ANY x
        for (size_t i = 0; i < kK; ++i) wsk[size_t(e) * kK + i] = wsk[size_t(3u) * kK + i];
    }
    auto dwsk = dup(wsk);
    auto dgi  = dup(rand_bf16(rg, kK, 0.05));

    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kMaxT) * kN, 1.5);
    std::vector<float>          injpool(size_t(kMaxT) * kHC);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    const std::vector<uint16_t> ypool = rand_bf16(rg, size_t(kMaxT) * kH, 0.75);
    sync();

    struct FuOut {
        Rt                    rt;
        std::vector<uint16_t> x, h;
        std::vector<float>    inj;
        bool                  fused = false;
    };
    // p28: arm the fused tail (kind 0: the convenience entry; kinds 1 / 2: the Scope, then the standalone router if not fused).
    // Inputs are rows [t0, t0 + T) of the pools (hsrc != nullptr replaces hpool, >= T rows from row 0).
    const auto run = [&](int kind, uint32_t T, const DeviceView& wv, uint32_t tile, bool p28, uint32_t t0,
                         const std::vector<uint16_t>* hsrc) {
        FuOut          o;
        const uint64_t wsb = hc_write_read_workspace_bytes(T);  // >= hc_workspace_bytes(T)
        auto           dh  = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kK * 2u, false);
        auto           di  = dalloc(uint64_t(T) * kHC * 4u, false), dy = dalloc(uint64_t(T) * kH * 2u, false);
        auto           dws = dalloc(wsb);
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false), dsg = dalloc(uint64_t(T) * 4u, false);
        auto dga = dalloc(uint64_t(T) * kInter * 4u), dup2 = dalloc(uint64_t(T) * kInter * 4u), dmid = dalloc(uint64_t(T) * kInter * 2u);
        const uint16_t* hs = hsrc != nullptr ? hsrc->data() : hpool.data() + size_t(t0) * kN;
        upload_bytes(dh.view(), hs, uint64_t(T) * kN * 2u);
        upload_bytes(di.view(), injpool.data() + size_t(t0) * kHC, uint64_t(T) * kHC * 4u);
        upload_bytes(dy.view(), ypool.data() + size_t(t0) * kH, uint64_t(T) * kH * 2u);
        upload_bytes(dmoe.view(), img0.data(), img0.size());
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, dx.size()));
        CHECK_OK(gpu.st->memset_async(dlg.view(), 0xA5, dlg.size()));
        CHECK_OK(gpu.st->memset_async(dids.view(), 0xA5, dids.size()));
        CHECK_OK(gpu.st->memset_async(dsg.view(), 0xA5, dsg.size()));
        sync();
        const DeviceView hv = dh.view(), xv = dx.view(), iv = di.view(), wsv = dws.view();
        if (kind == 2) CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hv, wsv, T, kQ4RmsEps));
        const auto mhc = [&]() {
            if (kind == 0) {
                CHECK_OK(launch_hc_read(*gpu.st, hw, hv, xv, iv, wsv, T, kQ4RmsEps));
            } else if (kind == 1) {
                CHECK_OK(launch_hc_write_read(*gpu.st, hw, hv, dy.view(), Q4DType::BF16, iv, xv, wsv, T, kQ4RmsEps));
            } else {
                CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, xv, iv, wsv, T));
            }
        };
        Q4HcRouterP28Args a;
        a.x          = xv;
        a.w_router   = wv;
        a.gate_inp   = dgi.view();
        a.logits     = dlg.view();
        a.ids        = dids.view();
        a.wts        = dwt.view();
        a.sg         = dsg.view();
        a.ws         = p28ws.view();
        a.num_tokens = T;
        a.topk       = kTopk;
        a.renorm     = true;
        if (tile != 0u) {
            a.moe.ws   = dmoe.view();
            a.moe.n    = kK;
            a.moe.tile = tile;
        }
        bool done = false;
        if (p28 && kind == 0) {
            bool fu = false;
            CHECK_OK(launch_q4_hc_norm_down_router_shared_p28(*gpu.st, hw, hv, xv, &iv, wsv, T, kQ4RmsEps, a, &done, &fu));
            o.fused = fu;
        } else if (p28) {
            Q4HcRouterP28Tail tail;
            tail.args       = a;
            tail.want_dedup = true;
            {
                const Q4HcRouterP28Scope scope(tail);
                mhc();
            }
            o.fused = tail.fused;
            if (tail.fused) {
                done = tail.dedup_done;
            } else {
                CHECK_OK(launch_q4_hc_router_shared_p28(*gpu.st, a, &done));
            }
        } else {
            mhc();
            if (tile == 0u) {
                CHECK_OK(launch_q4_router_topk_p20(*gpu.st, xv, wv, dlg.view(), dids.view(), dwt.view(), rws.view(), T, kE, kK, kTopk,
                                                   true));
            } else {
                qwen4_router_set_dedup_fuse_p22_override_for_test(1);
                CHECK_OK(launch_q4_router_topk_dedup_p22(*gpu.st, xv, wv, dlg.view(), dids.view(), dwt.view(), rws.view(), T, kE, kK,
                                                         kTopk, true, a.moe, &done));
                qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
            }
            CHECK_OK(launch_moe_shared_act(*gpu.st, dga.view(), dup2.view(), xv, dgi.view(), dmid.view(), dsg.view(), T, kK, kInter));
        }
        sync();
        o.rt.ok     = true;
        o.rt.done   = done;
        o.rt.ticket = tickets_or(p28ws);
        o.rt.lg     = dl<float>(dlg.view(), size_t(T) * kE);
        o.rt.ids    = dl<int32_t>(dids.view(), size_t(T) * kTopk);
        o.rt.wts    = dl<float>(dwt.view(), size_t(T) * kTopk);
        o.rt.sg     = dl<float>(dsg.view(), size_t(T));
        o.rt.moe    = dl<uint8_t>(dmoe.view(), size_t(moe_bytes));
        o.x         = dl<uint16_t>(xv, size_t(T) * kK);
        o.inj       = dl<float>(iv, size_t(T) * kHC);
        if (kind == 1) o.h = dl<uint16_t>(hv, size_t(T) * kN);
        return o;
    };
    const auto same_fu = [&](const std::string& tg, const FuOut& a, const FuOut& b) {
        same_vec(tg + " x", a.x, b.x);
        same_vec(tg + " inj", a.inj, b.inj);
        same_vec(tg + " h", a.h, b.h);
        same_vec(tg + " logits", a.rt.lg, b.rt.lg);
        same_vec(tg + " ids", a.rt.ids, b.rt.ids);
        same_vec(tg + " weights", a.rt.wts, b.rt.wts);
        same_vec(tg + " sg", a.rt.sg, b.rt.sg);
        same_vec(tg + " MoE ws image", a.rt.moe, b.rt.moe);
        CHECK(a.rt.done == b.rt.done && a.rt.ticket == 0u && nonfinite(a.rt.wts) == 0u);
    };

    // ---- F1. fused == unfused for every route, T = 1..16, tile cycling (0 = no dedup), uniform and tied router weights ----
    size_t   n_cases = 0;
    uint32_t ti      = 0;
    for (const int kind : {0, 1, 2}) {
        for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 8u, 12u, 16u}) {
            for (const DeviceBuffer* wbuf : {&dw, &dwsk}) {
                const uint32_t    sel  = ti++ % 4u;
                const uint32_t    tile = (T >= 2u && sel != 0u) ? (2u << sel) : 0u;  // 0 (no dedup) / 4 / 8 / 16
                const std::string tg   = " F1 kind=" + std::to_string(kind) + " T=" + std::to_string(T) +
                                       " tile=" + std::to_string(tile) + (wbuf == &dwsk ? " ties" : "");
                const FuOut ref = run(kind, T, wbuf->view(), tile, false, 0u, nullptr);
                reset_hc_router_fuse_p28_launches();
                const FuOut got = run(kind, T, wbuf->view(), tile, true, 0u, nullptr);
                const bool  fok = got.fused && get_hc_router_fuse_p28_fused_launches() == 1u &&
                                 get_hc_router_fuse_p28_launches() == 0u && got.rt.done == (tile != 0u);
                if (!fok) std::fprintf(stderr, "  p28%s: fused %d done %d\n", tg.c_str(), int(got.fused), int(got.rt.done));
                CHECK(fok);
                same_fu(tg, got, ref);
                ++n_cases;
            }
        }
    }
    std::printf("  F1 fused up + mix + router == unfused (read / write_read / read_from_hn): %zu cases (failures above)\n", n_cases);

    // ---- F2. rows_exact: fused T = 16 / 8 rows == fused T = 1 of each row (x, inj, logits, ids, weights, sg) ----
    for (const uint32_t TT : {kMaxT, 8u}) {
        const FuOut full = run(0, TT, dwsk.view(), 0u, true, 0u, nullptr);
        CHECK(full.fused);
        for (uint32_t t = 0u; t < TT; ++t) {
            const FuOut       solo = run(0, 1u, dwsk.view(), 0u, true, t, nullptr);
            const std::string tg   = " F2 T=" + std::to_string(TT) + " row " + std::to_string(t) + " vs T=1";
            CHECK(solo.fused);
            same(tg + " x", &full.x[size_t(t) * kK], solo.x.data(), size_t(kK) * 2u);
            same(tg + " inj", &full.inj[size_t(t) * kHC], solo.inj.data(), size_t(kHC) * 4u);
            same(tg + " logits", &full.rt.lg[size_t(t) * kE], solo.rt.lg.data(), size_t(kE) * 4u);
            same(tg + " ids", &full.rt.ids[size_t(t) * kTopk], solo.rt.ids.data(), size_t(kTopk) * 4u);
            same(tg + " weights", &full.rt.wts[size_t(t) * kTopk], solo.rt.wts.data(), size_t(kTopk) * 4u);
            same(tg + " sg", &full.rt.sg[t], solo.rt.sg.data(), 4u);
        }
    }
    std::printf("  F2 fused rows_exact (T = 16 / 8 rows == T = 1 alone): done\n");

    // ---- F3. not fused (knob off; P24 forced on => non-legacy up + mix slot): the standalone router follows, same bits ----
    {
        set_hc_router_fuse_p28_override(0);
        const FuOut ref0 = run(1, 8u, dw.view(), 8u, false, 0u, nullptr);
        reset_hc_router_fuse_p28_launches();
        const FuOut off = run(1, 8u, dw.view(), 8u, true, 0u, nullptr);
        CHECK(!off.fused && get_hc_router_fuse_p28_fused_launches() == 0u && get_hc_router_fuse_p28_launches() == 1u);
        same_fu(" F3 knob off", off, ref0);
        set_hc_router_fuse_p28_override(1);
        set_mhc_dec_i8_p24_override(1);  // P24 INT8-activation up + mix: a different arithmetic, the fused tail must not take it
        const FuOut ref24 = run(0, 4u, dw.view(), 4u, false, 0u, nullptr);
        reset_hc_router_fuse_p28_launches();
        const FuOut p24 = run(0, 4u, dw.view(), 4u, true, 0u, nullptr);
        CHECK(!p24.fused && get_hc_router_fuse_p28_fused_launches() == 0u && get_hc_router_fuse_p28_launches() == 1u);
        same_fu(" F3 P24 slot", p24, ref24);
        set_mhc_dec_i8_p24_override(0);
        set_hc_router_fuse_p28_override(-1);
        // P25-CU up + mix (opt-in) is documented 0-bit-diff per column vs the vec16 family, so the fused tail DOES take its slot:
        // the fused x must equal the unfused P25-CU x.
        set_mhc_cu_p25_override(1);
        const FuOut ref25 = run(0, 8u, dw.view(), 0u, false, 0u, nullptr);
        reset_hc_router_fuse_p28_launches();
        const FuOut f25 = run(0, 8u, dw.view(), 0u, true, 0u, nullptr);
        CHECK(f25.fused && get_hc_router_fuse_p28_fused_launches() == 1u);
        same_fu(" F3 fused vs unfused P25-CU up + mix", f25, ref25);
        set_mhc_cu_p25_override(0);
        std::printf("  F3 not-fused fallbacks (knob off, P24 slot) == unfused; fused == P25-CU slot: done\n");
    }

    // ---- F4. back-to-back: 8 fused launches (T = 1..8, distinct outputs, no sync in between), tickets 0, each == unfused ----
    {
        struct Set {
            DeviceBuffer h, x, inj, ws, lg, ids, wts, sg;
        };
        std::vector<Set> sets(8);
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t T = i + 1u;
            Set&           s = sets[i];
            s.h              = dalloc(uint64_t(T) * kN * 2u, false);
            s.x              = dalloc(uint64_t(T) * kK * 2u, false);
            s.inj            = dalloc(uint64_t(T) * kHC * 4u, false);
            s.ws             = dalloc(hc_workspace_bytes(T));
            s.lg             = dalloc(uint64_t(T) * kE * 4u);
            s.ids            = dalloc(uint64_t(T) * kTopk * 4u);
            s.wts            = dalloc(uint64_t(T) * kTopk * 4u);
            s.sg             = dalloc(uint64_t(T) * 4u);
            upload_bytes(s.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
            upload_bytes(s.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
        }
        sync();
        reset_hc_router_fuse_p28_launches();
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t    T = i + 1u;
            Set&              s = sets[i];
            Q4HcRouterP28Args a;
            a.x          = s.x.view();
            a.w_router   = dwsk.view();
            a.gate_inp   = dgi.view();
            a.logits     = s.lg.view();
            a.ids        = s.ids.view();
            a.wts        = s.wts.view();
            a.sg         = s.sg.view();
            a.ws         = p28ws.view();
            a.num_tokens = T;
            const DeviceView iv = s.inj.view();
            CHECK_OK(launch_q4_hc_norm_down_router_shared_p28(*gpu.st, hw, s.h.view(), s.x.view(), &iv, s.ws.view(), T, kQ4RmsEps, a));
        }
        sync();
        CHECK(tickets_or(p28ws) == 0u && get_hc_router_fuse_p28_fused_launches() == 8u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t T   = i + 1u;
            const FuOut    ref = run(0, T, dwsk.view(), 0u, false, 0u, nullptr);
            const auto     tg  = " F4 back-to-back T=" + std::to_string(T);
            same_vec(tg + " x", dl<uint16_t>(sets[i].x.view(), size_t(T) * kK), ref.x);
            same_vec(tg + " logits", dl<float>(sets[i].lg.view(), size_t(T) * kE), ref.rt.lg);
            same_vec(tg + " ids", dl<int32_t>(sets[i].ids.view(), size_t(T) * kTopk), ref.rt.ids);
            same_vec(tg + " weights", dl<float>(sets[i].wts.view(), size_t(T) * kTopk), ref.rt.wts);
            same_vec(tg + " sg", dl<float>(sets[i].sg.view(), size_t(T)), ref.rt.sg);
        }
        std::printf("  F4 8 back-to-back fused launches: tickets 0, == unfused: done\n");
    }

    // ---- F5. HipGraph: the fused entry (T = 8, dedup tile 8 + sg) captured ONCE, 6 replays with fresh h / restored inj and MoE ws ----
    {
        constexpr uint32_t T    = 8u;
        constexpr uint32_t tile = 8u;
        auto gh = dalloc(uint64_t(T) * kN * 2u, false), gx = dalloc(uint64_t(T) * kK * 2u, false);
        auto gi = dalloc(uint64_t(T) * kHC * 4u, false), gws = dalloc(hc_workspace_bytes(T));
        auto gl = dalloc(uint64_t(T) * kE * 4u), gids = dalloc(uint64_t(T) * kTopk * 4u), gw = dalloc(uint64_t(T) * kTopk * 4u);
        auto gs = dalloc(uint64_t(T) * 4u);
        upload_bytes(gh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        upload_bytes(gi.view(), injpool.data(), uint64_t(T) * kHC * 4u);
        upload_bytes(dmoe.view(), img0.data(), img0.size());
        Q4HcRouterP28Args a;
        a.x          = gx.view();
        a.w_router   = dwsk.view();
        a.gate_inp   = dgi.view();
        a.logits     = gl.view();
        a.ids        = gids.view();
        a.wts        = gw.view();
        a.sg         = gs.view();
        a.ws         = p28ws.view();
        a.moe.ws     = dmoe.view();
        a.moe.n      = kK;
        a.moe.tile   = tile;
        a.num_tokens = T;
        const DeviceView              iv = gi.view();
        std::unique_ptr<HipGraphExec> exec;
        bool                          dd = false, fu = false;
        reset_hc_router_fuse_p28_launches();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_hc_norm_down_router_shared_p28(*gpu.st, hw, gh.view(), gx.view(), &iv, gws.view(), T, kQ4RmsEps, a, &dd,
                                                          &fu));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(dd && fu && get_hc_router_fuse_p28_fused_launches() == 1u && exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 6; ++rep) {
                const std::vector<uint16_t> nh = rand_bf16(rg, size_t(T) * kN, 1.5);
                upload_bytes(gh.view(), nh.data(), nh.size() * 2u);
                upload_bytes(gi.view(), injpool.data(), uint64_t(T) * kHC * 4u);
                upload_bytes(dmoe.view(), img0.data(), img0.size());
                CHECK_OK(gpu.st->memset_async(gx.view(), 0xFF, gx.size()));
                CHECK_OK(gpu.st->memset_async(gl.view(), 0xA5, gl.size()));
                CHECK_OK(gpu.st->memset_async(gids.view(), 0xA5, gids.size()));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                FuOut g;
                g.rt.ok     = true;
                g.rt.done   = true;
                g.rt.ticket = tickets_or(p28ws);
                g.rt.lg     = dl<float>(gl.view(), size_t(T) * kE);
                g.rt.ids    = dl<int32_t>(gids.view(), size_t(T) * kTopk);
                g.rt.wts    = dl<float>(gw.view(), size_t(T) * kTopk);
                g.rt.sg     = dl<float>(gs.view(), size_t(T));
                g.rt.moe    = dl<uint8_t>(dmoe.view(), size_t(moe_bytes));
                g.x         = dl<uint16_t>(gx.view(), size_t(T) * kK);
                g.inj       = dl<float>(gi.view(), size_t(T) * kHC);
                const FuOut e = run(0, T, dwsk.view(), tile, false, 0u, &nh);
                same_fu(" F5 graph replay " + std::to_string(rep) + " vs eager unfused", g, e);
            }
        }
        CHECK(get_hc_router_fuse_p28_fused_launches() == 1u);  // replays never count
        std::printf("  F5 HipGraph (fused entry T = 8, dedup + sg, 6 replays) == eager unfused: done\n");
    }

    const bool ok = g_failures == f0;
    std::printf("  HC_ROUTER_FUSE_P28 fused up + mix + router overall: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ==================================================================================================================== PREFILL
bool planar_pf_test() {
    namespace pt = p24_w1_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    const int     f0 = g_failures;
    Guard         guard;
    pt::Guard     pguard;
    Rng           rg(0x28B1F00DULL);
    pt::HcBufs    wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const HcWeights&  hw = wb.hw;
    HipBlasLtContext& bl = gpu.dev->blaslt();

    constexpr uint32_t          kPool = 1100u;
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    std::vector<float>          injpool(size_t(kPool) * kHC);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);

    struct Out {
        std::vector<uint16_t> h, x;
        std::vector<float>    inj, rinv, d;
    };
    struct Bufs {
        DeviceBuffer h, x, inj, y, ws;
    };
    // kind: 0 read_f (inj), 1 mixer_f, 2 write_read_f BF16 y.
    const auto make = [&](uint32_t T, int kind) {
        Bufs           b;
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        b.h                = dalloc(uint64_t(T) * kN * 2u, false);
        b.x                = dalloc(uint64_t(T) * kH * 2u, false);
        b.inj              = dalloc(uint64_t(T) * kHC * 4u, false);
        b.y                = dalloc(uint64_t(T) * kH * 2u, false);
        b.ws               = dalloc(wsb, false);
        CHECK_OK(gpu.st->memset_async(b.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xFFu, wsb));
        sync();
        upload_bytes(b.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
        upload_bytes(b.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
        if (kind == 2) upload_bytes(b.y.view(), ybpool.data(), uint64_t(T) * kH * 2u);
        return b;
    };
    const auto enqueue = [&](const Bufs& b, uint32_t T, int kind) {
        const DeviceView hv = b.h.view(0, uint64_t(T) * kN * 2u), xv = b.x.view(0, uint64_t(T) * kH * 2u);
        const DeviceView iv = b.inj.view(0, uint64_t(T) * kHC * 4u);
        if (kind == 0) {
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, hv, xv, iv, b.ws.view(), T, kQ4RmsEps));
        } else if (kind == 1) {
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, hv, xv, b.ws.view(), T, kQ4RmsEps));
        } else {
            CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, hv, b.y.view(0, uint64_t(T) * kH * 2u), Q4DType::BF16, iv, xv,
                                            b.ws.view(), T, kQ4RmsEps));
        }
    };
    const auto collect = [&](const Bufs& b, uint32_t T, int kind) {
        Out            o;
        const uint64_t rbytes = q4_align256(uint64_t(T) * 16u);
        o.h                   = dl<uint16_t>(b.h.view(0, uint64_t(T) * kN * 2u), size_t(T) * kN);
        o.x                   = dl<uint16_t>(b.x.view(0, uint64_t(T) * kH * 2u), size_t(T) * kH);
        if (kind != 1) o.inj = dl<float>(b.inj.view(0, uint64_t(T) * kHC * 4u), size_t(T) * kHC);
        o.rinv = dl<float>(b.ws.view(0, uint64_t(T) * 16u), size_t(T) * 4u);
        o.d    = dl<float>(b.ws.view(rbytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        return o;
    };
    const auto same_out = [](const std::string& tag, const Out& a, const Out& b) {
        bool ok = same_vec(tag + " h", a.h, b.h);
        ok      = same_vec(tag + " x", a.x, b.x) && ok;
        ok      = same_vec(tag + " r_inv", a.rinv, b.rinv) && ok;
        ok      = same_vec(tag + " d", a.d, b.d) && ok;
        ok      = same_vec(tag + " inj", a.inj, b.inj) && ok;
        size_t nf = 0;
        for (const uint16_t v : a.x) nf += std::isfinite(b2f(v)) ? 0u : 1u;
        CHECK(nf == 0u);
        return ok && nf == 0u;
    };
    struct Run {
        Out      out;
        uint64_t p28 = 0, w16 = 0;
    };
    const auto run_pf = [&](uint32_t T, int kind, int p28, int bm128) {
        set_hc_planar_pf_p28_override(p28);
        set_mhc_pf_bm128_p24_override(bm128);
        Bufs b = make(T, kind);
        reset_hc_planar_pf_p28_launches();
        qwen4_hc_reset_w16_launches_for_test();
        enqueue(b, T, kind);
        sync();
        Run r;
        r.p28 = get_hc_planar_pf_p28_launches();
        r.w16 = qwen4_hc_prefill_i8_w16_launches_for_test();
        r.out = collect(b, T, kind);
        return r;
    };

    pt::pin_prefill_w16();
    set_mhc_down_occ_p21_override(-1);
    set_pf_mhc_p23_override(-1);

    // ---- P1. P28 = 1 vs 0 ----
    for (const uint32_t T : {512u, 577u, 1100u}) {
        for (const int kind : {0, 1, 2}) {
            const std::string tg   = " P1 T=" + std::to_string(T) + " kind=" + std::to_string(kind);
            const Run         on   = run_pf(T, kind, 1, 0);
            const Run         off  = run_pf(T, kind, 0, 0);
            const uint64_t    want = (kind == 2) ? 0u : 1u;
            const bool        cnt  = on.p28 == want && off.p28 == 0u && on.w16 == 1u && off.w16 == 1u;
            if (!cnt) {
                std::fprintf(stderr, "  p28%s: counters p28 %llu / %llu (want %llu / 0), w16 %llu / %llu\n", tg.c_str(),
                             static_cast<unsigned long long>(on.p28), static_cast<unsigned long long>(off.p28),
                             static_cast<unsigned long long>(want), static_cast<unsigned long long>(on.w16),
                             static_cast<unsigned long long>(off.w16));
            }
            CHECK(cnt);
            same_out(tg, on.out, off.out);
        }
    }
    {  // not taken: below the threshold, and with the BM = 128 down forced on
        const Run lo = run_pf(256u, 0, 1, 0);
        const Run bm = run_pf(1100u, 0, 1, 1);
        CHECK(lo.p28 == 0u && lo.w16 == 1u && bm.p28 == 0u && bm.w16 == 1u);
    }
    std::printf("  P1 PLANAR_PF_P28 == bm32_w16 (read_f / mixer_f / write_read_f, T = 512 / 577 / 1100) + counters: done\n");

    // ---- P2. token-sliced read_f ----
    {
        const uint32_t T   = 1100u;
        const Run      ref = run_pf(T, 0, 0, 0);
        set_hc_planar_pf_p28_override(1);
        set_mhc_pf_bm128_p24_override(0);
        Bufs             b  = make(T, 0);
        const DeviceView hv = b.h.view(0, uint64_t(T) * kN * 2u), xv = b.x.view(0, uint64_t(T) * kH * 2u);
        const DeviceView iv = b.inj.view(0, uint64_t(T) * kHC * 4u);
        const uint32_t   cuts[4] = {0u, 300u, 777u, T};
        bool             sup     = true;
        reset_hc_planar_pf_p28_launches();
        for (int si = 0; si < 3; ++si) {
            const uint32_t off = cuts[si], cnt = cuts[si + 1] - cuts[si];
            sup = sup && hc_read_f_tokens_p21_supported(hw, hv, xv, &iv, b.ws.view(), T, off, cnt);
            CHECK_OK(launch_hc_read_f_tokens_p21(*gpu.st, hw, hv, xv, &iv, b.ws.view(), T, off, cnt, kQ4RmsEps));
        }
        sync();
        CHECK(sup && get_hc_planar_pf_p28_launches() == 3u);
        same_out(" P2 3 slices of T=1100 vs unsliced", collect(b, T, 0), ref.out);
        std::printf("  P2 token-sliced read_f (3 slices of T = 1100) == unsliced, +1 per slice: done\n");
    }

    // ---- P3. HipGraph ----
    {
        const uint32_t T     = 577u;
        const Run      eager = run_pf(T, 0, 0, 0);
        set_hc_planar_pf_p28_override(1);
        set_mhc_pf_bm128_p24_override(0);
        Bufs gb = make(T, 0);
        reset_hc_planar_pf_p28_launches();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(gb, T, 0);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(get_hc_planar_pf_p28_launches() == 1u && exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                upload_bytes(gb.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
                upload_bytes(gb.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
                CHECK_OK(gpu.st->memset_async(gb.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->memset_async(gb.ws.view(), 0xFFu, hc_class_f_workspace_bytes(T)));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                same_out(" P3 graph replay " + std::to_string(rep) + " vs eager P28 = 0", collect(gb, T, 0), eager.out);
            }
        }
        CHECK(get_hc_planar_pf_p28_launches() == 1u);  // replays never count
        std::printf("  P3 HipGraph (read_f T = 577, 2 replays) == eager P28 = 0: done\n");
    }

    const bool ok = g_failures == f0;
    std::printf("  HC_PLANAR_PF_P28 overall: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace p28_test

// ==================================================================================================================== entry point
[[maybe_unused]] bool qwen4_p28_hc_router_gpu_test() {
    std::printf("[p28] HC_ROUTER_FUSE_P28 (64-WG router + sg + top-k + dedup, ONE launch) + HC_PLANAR_PF_P28 (row-split BM32 down)\n");
    const int       f0 = g_failures;
    p28_test::Guard guard;
    p28_test::reset_all();
    const bool k  = p28_test::knobs_test();
    const bool r  = p28_test::router_test();
    const bool fu = p28_test::fused_test();
    const bool p  = p28_test::planar_pf_test();
    const bool ok = k && r && fu && p && g_failures == f0;
    std::printf("[p28] overall: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
