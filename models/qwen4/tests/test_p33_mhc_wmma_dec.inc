// models/qwen4/tests/test_p33_mhc_wmma_dec.inc -- [p33] Phase 33 `p33-mhc-wmma-dec` property tests (gfx1201):
//   * MAGNETO_Q4_MHC_DOWN_WMMA_P33 (default 1; ONLY the exact string "0" disables): Class X decode / verify down (+ W_inj) as ONE
//     launch of `k_hc_down_x_i8_wmma_p33<kWithInj>` (BF16 hi / lo WMMA, 4 K-splits, K-ticket election, self-resetting tickets in the
//     mHC workspace `done` slice). rows_exact; rel_l2 vs the FP32 SIMT kernels; HipGraph-invariant.
//   * MAGNETO_Q4_MHC_UP_OPT_P33 (default 1; ONLY the exact string "0" disables): the fused up + mix + (router +) FITQ A8 quantizer
//     kernels of P31 -> `k_hc_up_mix_router_quant_p33` / `k_hc_up_mix_quant_p33`; 0-bit-diff vs P31.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` AFTER `test_p32_fitq_dense_mhc.inc`
// (reuses `p24_w1_test::{Guard, HcBufs, make_weights, pin_decode}`, `p30_test::same_vec`, the harness helpers CHECK / CHECK_OK /
// dalloc / dup / dl / upload_bytes / rand_bf16 / sync / Rng / gpu). It closes / reopens the anonymous namespace ONCE to include the
// pure C++20 header at namespace scope.
//
// WIRING (coordinator, 2 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p32_fitq_dense_mhc.inc"` (before the closing `} // namespace`):  #include "test_p33_mhc_wmma_dec.inc"
//   2. at the end of main(), after `CHECK(qwen4_p32_fitq_dense_mhc_gpu_test());`:             CHECK(qwen4_p33_mhc_wmma_dec_gpu_test());
//
//   [p33-1] knobs: parse / override round trips (-1 / 0 / 1) / env defaults / counter getter + reset.
//   [p33-2] down: T {1, 4, 5, 8, 9, 16} x {inj, no inj}: rel_l2 < 3e-3 vs the FP32 SIMT path (knob 0), rows_exact (T = 8 / 16 row i ==
//           T = 1 of row i), alternating T = 1 / T = 8 on ONE workspace (ticket zeroing + self-reset), HipGraph capture / replay x3 ==
//           eager, launch counter > 0.
//   [p33-3] up opt: knob 1 vs knob 0 (P31) 0-bit-diff on x_dst, logits, ids, weights, sg, a_i8, amax, suma; counter > 0 / == 0.
// Not covered here (needs tatooine): rocprofv3 timings, the ROCm ISA audit.

} // namespace
#include "../kernels/qwen4_mhc.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace p33_test {

constexpr size_t   kH    = kQ4Hidden;   // 2048
constexpr size_t   kHC   = kQ4HcCount;  // 4
constexpr size_t   kN    = kHC * kH;    // 8192
constexpr uint32_t kE    = 256u;
constexpr uint32_t kTopk = 8u;
int                g_msgs = 0;

void expect(bool ok, const std::string& what) {
    CHECK(ok);
    if (!ok && g_msgs++ < 48) std::fprintf(stderr, "[p33] FAIL %s\n", what.c_str());
}

void reset_all() {
    qwen4_set_mhc_down_wmma_p33_override_for_test(-1);
    qwen4_set_mhc_up_opt_p33_override_for_test(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

inline float bf2f(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

double rel_l2_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& ref) {
    double n = 0.0, d = 0.0;
    for (size_t i = 0; i < a.size() && i < ref.size(); ++i) {
        const double r = bf2f(ref[i]), e = bf2f(a[i]) - r;
        n += e * e;
        d += r * r;
    }
    return d > 0.0 ? std::sqrt(n / d) : std::sqrt(n);
}

double rel_l2_f32(const std::vector<float>& a, const std::vector<float>& ref) {
    double n = 0.0, d = 0.0;
    for (size_t i = 0; i < a.size() && i < ref.size(); ++i) {
        const double r = ref[i], e = double(a[i]) - r;
        n += e * e;
        d += r * r;
    }
    return d > 0.0 ? std::sqrt(n / d) : std::sqrt(n);
}

// ==================================================================================================================== K
bool knobs_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    const auto env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    };
    // parse: opt-in default OFF, ONLY the exact "1" enables.
    CHECK(!qwen4_mhc_down_wmma_p33_parse(nullptr) && !qwen4_mhc_down_wmma_p33_parse("") && qwen4_mhc_down_wmma_p33_parse("1") &&
          !qwen4_mhc_down_wmma_p33_parse("0") && !qwen4_mhc_down_wmma_p33_parse("00") && !qwen4_mhc_down_wmma_p33_parse("11"));
    CHECK(!qwen4_mhc_up_opt_p33_parse(nullptr) && !qwen4_mhc_up_opt_p33_parse("") && qwen4_mhc_up_opt_p33_parse("1") &&
          !qwen4_mhc_up_opt_p33_parse("0") && !qwen4_mhc_up_opt_p33_parse("00") && !qwen4_mhc_up_opt_p33_parse("11"));
    // env default
    expect(qwen4_mhc_down_wmma_p33_enabled() == env_on("MAGNETO_Q4_MHC_DOWN_WMMA_P33"), "down env default (opt-in OFF unless exactly 1)");
    expect(qwen4_mhc_up_opt_p33_enabled() == env_on("MAGNETO_Q4_MHC_UP_OPT_P33"), "up env default (opt-in OFF unless exactly 1)");
    if (std::getenv("MAGNETO_Q4_MHC_DOWN_WMMA_P33") == nullptr) CHECK(!qwen4_mhc_down_wmma_p33_enabled());
    if (std::getenv("MAGNETO_Q4_MHC_UP_OPT_P33") == nullptr) CHECK(!qwen4_mhc_up_opt_p33_enabled());
    // override round trips: {set, expected getter}
    const int ovs[][2] = {{0, 0}, {1, 1}, {5, 1}, {-7, -1}, {-1, -1}};
    for (const auto& p : ovs) {
        qwen4_set_mhc_down_wmma_p33_override_for_test(p[0]);
        expect(qwen4_get_mhc_down_wmma_p33_override_for_test() == p[1], "down override getter " + std::to_string(p[0]));
        if (p[1] >= 0) expect(qwen4_mhc_down_wmma_p33_enabled() == (p[1] != 0), "down override enabled " + std::to_string(p[0]));
        qwen4_set_mhc_up_opt_p33_override_for_test(p[0]);
        expect(qwen4_get_mhc_up_opt_p33_override_for_test() == p[1], "up override getter " + std::to_string(p[0]));
        if (p[1] >= 0) expect(qwen4_mhc_up_opt_p33_enabled() == (p[1] != 0), "up override enabled " + std::to_string(p[0]));
    }
    reset_all();
    expect(qwen4_get_mhc_down_wmma_p33_override_for_test() == -1 && qwen4_get_mhc_up_opt_p33_override_for_test() == -1,
           "overrides restored to -1");
    // counters
    qwen4_reset_mhc_down_wmma_p33_launches_for_test();
    qwen4_reset_mhc_up_opt_p33_launches_for_test();
    CHECK(qwen4_mhc_down_wmma_p33_launches_for_test() == 0u && qwen4_mhc_up_opt_p33_launches_for_test() == 0u);
    std::printf("  %s  p33 knobs\n", g_failures == f0 ? "ok  " : "FAIL");
    return g_failures == f0;
}

// ==================================================================================================================== D
struct XOut {
    std::vector<uint16_t> x;
    std::vector<float>    inj;
};

// Production legacy SIMT Class X decode dispatch pinned (the FP32 reference; P33 override 1 forces P33 over these pins).
void pin_mhc() {
    hc_set_mt8_override_for_test(0);
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_mhc_dec_fast_p22_override(0);
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);
}

void unpin_mhc() {
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w15_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
}

// One launch_hc_read / launch_hc_mixer of T tokens (h rows t0 .. t0 + T - 1 of `hpool`) on workspace `dws` (>= hc_workspace_bytes(T)).
XOut run_down(const p24_w1_test::HcBufs& wb, const std::vector<uint16_t>& hpool, uint32_t t0, uint32_t T, bool with_inj, int knob,
              DeviceBuffer* shared_ws = nullptr) {
    auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
    auto di = dalloc(uint64_t(T) * kHC * 4u, false);
    auto own = dalloc(hc_workspace_bytes(T));
    DeviceBuffer& dws = shared_ws != nullptr ? *shared_ws : own;
    upload_bytes(dh.view(), hpool.data() + size_t(t0) * kN, uint64_t(T) * kN * 2u);
    for (DeviceBuffer* b : {&dx, &di}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
    sync();
    qwen4_set_mhc_down_wmma_p33_override_for_test(knob);
    if (with_inj) {
        CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
    } else {
        CHECK_OK(launch_hc_mixer(*gpu.st, wb.hw, dh.view(), dx.view(), dws.view(), T, kQ4RmsEps));
    }
    sync();
    XOut o;
    o.x = dl<uint16_t>(dx.view(), size_t(T) * kH);
    if (with_inj) o.inj = dl<float>(di.view(), size_t(T) * kHC);
    return o;
}

bool down_test() {
    namespace pt = p24_w1_test;
    namespace p3 = p30_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();
    pin_mhc();

    Rng        rg(0x33D0D0ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(32) * kN, 1.5);
    uint32_t                    cases = 0u;

    // (a) T x inj: P33 (knob 1) vs the FP32 SIMT reference (knob 0); counters.
    for (const uint32_t T : {1u, 4u, 5u, 8u, 9u, 16u}) {
        for (const bool with_inj : {true, false}) {
            const std::string tg = "p33 down T=" + std::to_string(T) + (with_inj ? " inj" : " no_inj");
            qwen4_reset_mhc_down_wmma_p33_launches_for_test();
            const XOut ref = run_down(wb, hpool, 0u, T, with_inj, 0);
            expect(qwen4_mhc_down_wmma_p33_launches_for_test() == 0u, tg + " knob 0 counter == 0");
            const XOut on = run_down(wb, hpool, 0u, T, with_inj, 1);
            expect(qwen4_mhc_down_wmma_p33_launches_for_test() > 0u, tg + " knob 1 counter > 0");
            const double rx = rel_l2_u16(on.x, ref.x);
            expect(rx < 3e-3, tg + " x rel_l2 " + std::to_string(rx));
            if (with_inj) {
                const double ri = rel_l2_f32(on.inj, ref.inj);
                expect(ri < 3e-3, tg + " inj rel_l2 " + std::to_string(ri));
            }
            ++cases;
        }
    }

    // (b) rows_exact: row i of a T = 8 / 16 launch == the T = 1 launch of that row (0 bit diff, P33 knob 1).
    for (const uint32_t T : {8u, 16u}) {
        const XOut big = run_down(wb, hpool, 0u, T, true, 1);
        for (uint32_t i = 0; i < T; ++i) {
            const XOut one = run_down(wb, hpool, i, 1u, true, 1);
            const std::vector<uint16_t> xr(big.x.begin() + std::ptrdiff_t(i * kH), big.x.begin() + std::ptrdiff_t((i + 1) * kH));
            const std::vector<float>    ir(big.inj.begin() + std::ptrdiff_t(i * kHC), big.inj.begin() + std::ptrdiff_t((i + 1) * kHC));
            p3::same_vec("p33 rows_exact x T=" + std::to_string(T) + " row " + std::to_string(i), one.x, xr);
            p3::same_vec("p33 rows_exact inj T=" + std::to_string(T) + " row " + std::to_string(i), one.inj, ir);
        }
    }

    // (c) alternating T = 1 / T = 8 on ONE workspace: the ticket zeroing (preceding norm) + self-reset must keep every launch equal
    //     to a fresh-workspace launch (0 bit diff).
    {
        auto shared = dalloc(hc_workspace_bytes(16u));
        const XOut f1 = run_down(wb, hpool, 3u, 1u, true, 1);
        const XOut f8 = run_down(wb, hpool, 8u, 8u, true, 1);
        for (int rep = 0; rep < 4; ++rep) {
            const XOut a = run_down(wb, hpool, 3u, 1u, true, 1, &shared);
            p3::same_vec("p33 alt T=1 rep " + std::to_string(rep) + " x", a.x, f1.x);
            p3::same_vec("p33 alt T=1 rep " + std::to_string(rep) + " inj", a.inj, f1.inj);
            const XOut b = run_down(wb, hpool, 8u, 8u, true, 1, &shared);
            p3::same_vec("p33 alt T=8 rep " + std::to_string(rep) + " x", b.x, f8.x);
            p3::same_vec("p33 alt T=8 rep " + std::to_string(rep) + " inj", b.inj, f8.inj);
        }
    }

    // (d) HipGraph: capture once (counted once), replay x3 with fresh h == eager P33.
    for (const uint32_t T : {1u, 8u, 16u}) {
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        sync();
        qwen4_set_mhc_down_wmma_p33_override_for_test(1);
        qwen4_reset_mhc_down_wmma_p33_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
        CHECK_OK(gpu.st->end_capture(&exec));
        expect(qwen4_mhc_down_wmma_p33_launches_for_test() > 0u, "p33 graph T=" + std::to_string(T) + " counted at capture");
        CHECK(exec != nullptr && exec->valid());
        if (exec == nullptr || !exec->valid()) continue;
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<uint16_t> h(size_t(T) * kN);
            for (size_t i = 0; i < h.size(); ++i) h[i] = hpool[(i + size_t(rep + 1) * kN) % hpool.size()];
            upload_bytes(dh.view(), h.data(), h.size() * 2u);
            sync();
            for (DeviceBuffer* b : {&dx, &di}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
            const uint64_t pre = qwen4_mhc_down_wmma_p33_launches_for_test();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            expect(qwen4_mhc_down_wmma_p33_launches_for_test() == pre, "p33 graph replays never count");
            const std::vector<uint16_t> xg = dl<uint16_t>(dx.view(), size_t(T) * kH);
            const std::vector<float>    ig = dl<float>(di.view(), size_t(T) * kHC);
            // eager P33 on the same h (separate workspace)
            auto dx2 = dalloc(uint64_t(T) * kH * 2u, false), di2 = dalloc(uint64_t(T) * kHC * 4u, false);
            auto dws2 = dalloc(hc_workspace_bytes(T));
            CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx2.view(), di2.view(), dws2.view(), T, kQ4RmsEps));
            sync();
            const std::string tg = "p33 graph T=" + std::to_string(T) + " replay " + std::to_string(rep);
            p3::same_vec(tg + " x == eager", xg, dl<uint16_t>(dx2.view(), size_t(T) * kH));
            p3::same_vec(tg + " inj == eager", ig, dl<float>(di2.view(), size_t(T) * kHC));
        }
        std::printf("  ok   p33 graph T=%u (3 replays == eager)\n", T);
    }

    unpin_mhc();
    reset_all();
    std::printf("  %s  p33 MHC_DOWN_WMMA_P33: %u (T, inj) cases\n", g_failures == f0 ? "ok  " : "FAIL", cases);
    return g_failures == f0;
}

// ==================================================================================================================== U
struct UOut {
    std::vector<uint16_t> x, xstage;
    std::vector<float>    inj, lg, wt, sg, amax;
    std::vector<int32_t>  ids, suma;
    std::vector<int8_t>   a8;
};

bool up_test() {
    namespace pt = p24_w1_test;
    namespace p3 = p30_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_hc_router_fuse_p28_override(1);
    qwen4_hc_set_router_p29w3_override_for_test(0);
    qwen4_hc_set_router_p29w5_override_for_test(0);
    qwen4_hc_set_router_p29w6_override_for_test(0);
    qwen4_set_fitq_hc_router_p30_override_for_test(1);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);
    qwen4_set_hc_quant_p31_override_for_test(1);
    qwen4_set_mhc_down_wmma_p33_override_for_test(0);  // isolate the up kernels from the P33 down

    Rng        rg(0x33E1D3F1ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    auto dw    = dup(rand_bf16(rg, size_t(kE) * kH, 0.02));
    auto dgate = dup(rand_bf16(rg, kH, 0.05));
    auto p28ws = dalloc(q4_hc_router_p28_ws_bytes());  // zeroed ONCE
    auto qws   = dalloc(q4_hc_quant_p31_ws_bytes());   // zeroed ONCE
    std::vector<uint32_t> sgn(kH / 32u);
    for (auto& v : sgn) v = static_cast<uint32_t>(rg.u64() >> 32);
    auto                        dsgn  = dup(sgn);
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16) * kN, 1.5);
    sync();

    const auto run = [&](uint32_t T, uint32_t rot_in, bool router, bool write_y, int knob) {
        UOut o;
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false), dsg = dalloc(uint64_t(T) * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH + 16u, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        for (DeviceBuffer* b : {&dx, &di, &dlg, &dids, &dwt, &dsg, &da8, &dam, &dsu}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
        CHECK_OK(gpu.st->memset_async(qws.view(kQ4HcQuantP31XStageOff, uint64_t(16) * kH * 2u), 0x5A, uint64_t(16) * kH * 2u));
        sync();
        const DeviceView  a8v = da8.view(0u, uint64_t(T) * kH);
        const DeviceView  iv  = di.view();
        Q4FitqRotQuantP30 rq;
        rq.enabled     = true;
        rq.sign_in     = dsgn.view();
        rq.a_i8        = a8v;
        rq.amax        = dam.view();
        rq.suma        = dsu.view();
        rq.rot_in      = rot_in;
        rq.ws_p30w2    = qws.view();
        rq.write_x_p31 = write_y;
        qwen4_set_mhc_up_opt_p33_override_for_test(knob);
        qwen4_reset_mhc_up_opt_p33_launches_for_test();
        if (router) {
            Q4HcRouterP28Args a;
            a.x          = dx.view();
            a.w_router   = dw.view();
            a.gate_inp   = dgate.view();
            a.logits     = dlg.view();
            a.ids        = dids.view();
            a.wts        = dwt.view();
            a.sg         = dsg.view();
            a.ws         = p28ws.view();
            a.num_tokens = T;
            a.topk       = kTopk;
            a.renorm     = true;
            bool fu      = false;
            CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, a, &rq, &fu));
            CHECK(fu);
        } else {
            bool fu = false;
            CHECK_OK(launch_hc_read_quant1_p30w2(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, rq, &fu));
            CHECK(fu);
        }
        sync();
        o.x      = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.xstage = dl<uint16_t>(qws.view(kQ4HcQuantP31XStageOff, uint64_t(T) * kH * 2u), size_t(T) * kH);
        o.inj    = dl<float>(di.view(), size_t(T) * kHC);
        if (router) {
            o.lg  = dl<float>(dlg.view(), size_t(T) * kE);
            o.ids = dl<int32_t>(dids.view(), size_t(T) * kTopk);
            o.wt  = dl<float>(dwt.view(), size_t(T) * kTopk);
            o.sg  = dl<float>(dsg.view(), size_t(T));
        }
        o.a8   = dl<int8_t>(a8v, size_t(T) * kH);
        o.amax = dl<float>(dam.view(), size_t(T));
        o.suma = dl<int32_t>(dsu.view(), size_t(T));
        return o;
    };

    uint32_t cases = 0u;
    for (const bool router : {true, false}) {
        for (const uint32_t rot_in : {1u, 2048u}) {
            for (const uint32_t T : {1u, 4u, 8u, 16u}) {
                for (const bool write_y : {true, false}) {
                    const std::string tg = std::string("p33 up ") + (router ? "router" : "read") + " T=" + std::to_string(T) +
                                           " rot_in=" + std::to_string(rot_in) + (write_y ? " write_y" : " no_y");
                    const UOut off = run(T, rot_in, router, write_y, 0);
                    expect(qwen4_mhc_up_opt_p33_launches_for_test() == 0u, tg + " knob 0 counter == 0");
                    const UOut on = run(T, rot_in, router, write_y, 1);
                    expect(qwen4_mhc_up_opt_p33_launches_for_test() > 0u, tg + " knob 1 counter > 0");
                    p3::same_vec(tg + " x_dst", write_y ? on.x : on.xstage, write_y ? off.x : off.xstage);
                    p3::same_vec(tg + " inj", on.inj, off.inj);
                    p3::same_vec(tg + " logits", on.lg, off.lg);
                    p3::same_vec(tg + " ids", on.ids, off.ids);
                    p3::same_vec(tg + " weights", on.wt, off.wt);
                    p3::same_vec(tg + " sg", on.sg, off.sg);
                    p3::same_vec(tg + " a_i8", on.a8, off.a8);
                    p3::same_vec(tg + " amax", on.amax, off.amax);
                    p3::same_vec(tg + " suma", on.suma, off.suma);
                    ++cases;
                }
            }
        }
    }
    reset_all();
    qwen4_set_hc_quant_p31_override_for_test(-1);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(-1);
    qwen4_set_fitq_hc_router_p30_override_for_test(-1);
    qwen4_hc_set_router_p29w3_override_for_test(-1);
    qwen4_hc_set_router_p29w5_override_for_test(-1);
    qwen4_hc_set_router_p29w6_override_for_test(-1);
    set_hc_router_fuse_p28_override(-1);
    std::printf("  %s  p33 MHC_UP_OPT_P33 0-bit-diff vs P31: %u cases\n", g_failures == f0 ? "ok  " : "FAIL", cases);
    return g_failures == f0;
}

} // namespace p33_test

bool qwen4_p33_mhc_wmma_dec_gpu_test() {
    std::printf("[p33] Q4_MHC_DOWN_WMMA_P33 / Q4_MHC_UP_OPT_P33\n");
    const int          f0 = g_failures;
    p33_test::Guard    guard;  // restores both overrides to -1 on every return
    CHECK(p33_test::knobs_test());
    CHECK(p33_test::down_test());
    CHECK(p33_test::up_test());
    std::printf("[p33] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
