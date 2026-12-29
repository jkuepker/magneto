// models/qwen4/tests/test_qwen4_mhc_fitq2_p33_gpu.inc -- [P33] 0-bit-diff property test of qwen4_mhc_fitq2_p33.hip against
// the qwen4_mhc.hip kernels, through the public entry points (so it REQUIRES the dispatch wiring; the launch counters fail
// loudly if the P33 kernels did not run).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of test_qwen4_kernels_gpu.cpp AFTER test_p30w2_dflash_mhc.inc
// (reuses p24_w1_test::{make_weights, pin_decode, Guard, same_bytes, same_rows}). It briefly closes the namespace to include
// its header. Wiring:
//   1. #include "test_qwen4_mhc_fitq2_p33_gpu.inc"   // after #include "test_p30w2_dflash_mhc.inc"
//   2. startup pins in main(), so that older suites keep seeing the kernels they count:
//          magneto::qwen4::qwen4_set_mhc_fitq2_up_p33_override_for_test(0);
//          magneto::qwen4::qwen4_set_mhc_down_p33_override_for_test(0);
//   3. at the end of main():  test_qwen4_mhc_fitq2_p33(*gpu.dev);
//
// Matrix: T = 1, 2, 4, 8, 16; reference = both P33 knobs 0.
//   A. up + mix + quant        (launch_hc_read_quant1_p30w2)   W16 and W64: x, inj, a_i8, scale_blk, wsuma
//   B. up + mix + router + quant (launch_q4_fitq_hc_router_p30) W16 and W64: the above + logits, ids, wts, sg
//   C. down (launch_hc_read, up knob 0)                        x, inj; T = 1 must not take the P33 kernel
//   D. rows_exact: row t of a T = 16 run == the T = 1 run of that row (A, W16 and W64, all knobs on)

} // namespace
#include "../kernels/qwen4_mhc_fitq2_p33.hpp"
namespace {
namespace p33_fitq2_mhc_test {

constexpr size_t   kH    = kQ4Hidden;
constexpr size_t   kN    = kQ4HcCount * kH;
constexpr uint32_t kE    = 256u;
constexpr uint32_t kTopk = 8u;
constexpr uint32_t kMaxT = 16u;

struct Out {
    std::vector<uint16_t> x;
    std::vector<float>    inj, scale, wsuma, lg, wts, sg;
    std::vector<int8_t>   a;
    std::vector<int32_t>  ids;
};

struct Fix {
    p24_w1_test::HcBufs wb;
    DeviceBuffer        h, router, gate, sign, p28ws, qws, hcws;
};

inline Out run(Fix& f, uint32_t T, uint32_t row0, bool router) {
    Out  o;
    auto x = dalloc(T * kH * 2u), inj = dalloc(T * kQ4HcCount * 4u), a = dalloc(T * kH);
    auto sc = dalloc(T * 16u * 4u), wsm = dalloc(T * 4u);
    auto lg = dalloc(T * kE * 4u), ids = dalloc(T * kTopk * 4u), wts = dalloc(T * kTopk * 4u), sg = dalloc(T * 4u);

    Q4FitqRotQuantP30 rq;
    rq.enabled  = true;
    rq.is_fitq2 = true;
    rq.rot_in   = 128u;
    rq.sign_in  = f.sign.view();
    rq.a_i8     = a.view();
    rq.amax     = sc.view();
    rq.suma     = wsm.view();
    rq.ws_p30w2 = f.qws.view();

    const DeviceView h = f.h.view().slice(uint64_t(row0) * kN * 2u, uint64_t(T) * kN * 2u);
    const DeviceView iv = inj.view();
    bool             fused = false;
    if (router) {
        Q4HcRouterP28Args r;
        r.x          = x.view();
        r.w_router   = f.router.view();
        r.gate_inp   = f.gate.view();
        r.logits     = lg.view();
        r.ids        = ids.view();
        r.wts        = wts.view();
        r.sg         = sg.view();
        r.ws         = f.p28ws.view();
        r.num_tokens = T;
        r.topk       = kTopk;
        r.renorm     = true;
        CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, f.wb.hw, h, x.view(), &iv, f.hcws.view(), T, kQ4RmsEps, r, &rq, &fused));
    } else {
        CHECK_OK(launch_hc_read_quant1_p30w2(*gpu.st, f.wb.hw, h, x.view(), &iv, f.hcws.view(), T, kQ4RmsEps, rq, &fused));
    }
    CHECK(fused);
    sync();
    o.x     = dl<uint16_t>(x.view(), T * kH);
    o.inj   = dl<float>(inj.view(), T * kQ4HcCount);
    o.a     = dl<int8_t>(a.view(), T * kH);
    o.scale = dl<float>(sc.view(), T * 16u);
    o.wsuma = dl<float>(wsm.view(), T);
    if (router) {
        o.lg  = dl<float>(lg.view(), T * kE);
        o.ids = dl<int32_t>(ids.view(), T * kTopk);
        o.wts = dl<float>(wts.view(), T * kTopk);
        o.sg  = dl<float>(sg.view(), T);
    }
    // Every ticket must be back at zero (self-reset), or the next launch deadlocks its election.
    for (const uint32_t v : dl<uint32_t>(f.p28ws.view(), kQ4HcRouterP28ZeroBytes / 4u)) CHECK(v == 0u);
    for (const uint32_t v : dl<uint32_t>(f.qws.view(), kQ4HcQuantP30W2ZeroBytes / 4u)) CHECK(v == 0u);
    return o;
}

inline bool same(const Out& a, const Out& b) {
    using p24_w1_test::same_bytes;
    return same_bytes(a.x, b.x) && same_bytes(a.inj, b.inj) && same_bytes(a.a, b.a) && same_bytes(a.scale, b.scale) &&
           same_bytes(a.wsuma, b.wsuma) && same_bytes(a.lg, b.lg) && same_bytes(a.ids, b.ids) && same_bytes(a.wts, b.wts) &&
           same_bytes(a.sg, b.sg);
}

inline bool same_row(const Out& big, uint32_t t, const Out& one) {
    using p24_w1_test::same_rows;
    return same_rows(big.x, t, one.x, 0u, 1u, kH) && same_rows(big.inj, t, one.inj, 0u, 1u, kQ4HcCount) &&
           same_rows(big.a, t, one.a, 0u, 1u, kH) && same_rows(big.scale, t, one.scale, 0u, 1u, 16u) &&
           same_rows(big.wsuma, t, one.wsuma, 0u, 1u, 1u);
}

}  // namespace p33_fitq2_mhc_test

void test_qwen4_mhc_fitq2_p33([[maybe_unused]] HipDevice& dev) {
    namespace pt = p24_w1_test;
    namespace ft = p33_fitq2_mhc_test;
    namespace mq = ::magneto::qwen4;
    const int f0 = g_failures;

    pt::Guard pguard;  // restores the decode pins
    struct Restore {
        ~Restore() {
            set_mhc_dec_i8_p24_override(-1);
            set_mhc_cu_p25_override(-1);
            set_hc_wn_down_p25_override(-1);
            set_hc_router_fuse_p28_override(-1);
            qwen4_hc_set_router_p29w3_override_for_test(-1);
            qwen4_hc_set_router_p29w5_override_for_test(-1);
            qwen4_hc_set_router_p29w6_override_for_test(-1);
            qwen4_set_fitq_hc_router_p30_override_for_test(-1);
            qwen4_set_hc_quant1_fuse_p30w2_override_for_test(-1);
            ::magneto::qwen4::qwen4_set_mhc_fitq2_up_p33_override_for_test(0);  // the suite-wide pin (wiring step 2)
            ::magneto::qwen4::qwen4_set_mhc_down_p33_override_for_test(0);
        }
    } restore;
    pt::pin_decode();  // production legacy SIMT Class X dispatch
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_hc_router_fuse_p28_override(1);
    qwen4_hc_set_router_p29w3_override_for_test(0);
    qwen4_hc_set_router_p29w5_override_for_test(0);
    qwen4_hc_set_router_p29w6_override_for_test(0);
    qwen4_set_fitq_hc_router_p30_override_for_test(1);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);

    Rng     rg(3331);
    ft::Fix f;
    pt::make_weights(rg, /*unit_gain=*/false, f.wb);
    auto h = rand_bf16(rg, ft::kMaxT * ft::kN, 1.0);
    for (size_t i = 0; i < ft::kN; ++i) h[3u * ft::kN + i] = 0u;  // one all-zero row: x == 0, amax floor
    std::vector<uint32_t> sign(ft::kH / 32u);
    for (auto& s : sign) s = static_cast<uint32_t>(rg.u64());
    f.h      = dup(h);
    f.router = dup(rand_bf16(rg, ft::kE * ft::kH, 0.05));
    f.gate   = dup(rand_bf16(rg, ft::kH, 0.05));
    f.sign   = dup(sign);
    f.p28ws  = dalloc(q4_hc_router_p28_ws_bytes(8u));
    f.qws    = dalloc(q4_hc_quant1_p30w2_ws_bytes());
    f.hcws   = dalloc(hc_workspace_bytes(ft::kMaxT));
    sync();

    const auto up   = [](int v) { mq::qwen4_set_mhc_fitq2_up_p33_override_for_test(v); };
    const auto down = [](int v) { mq::qwen4_set_mhc_down_p33_override_for_test(v); };

    for (const uint32_t T : {1u, 2u, 4u, 8u, 16u}) {
        for (const bool router : {false, true}) {
            up(0);
            down(0);
            const ft::Out ref = ft::run(f, T, 0u, router);
            // A / B: up layouts
            for (const int mode : {16, 64}) {
                up(mode);
                mq::qwen4_reset_mhc_fitq2_p33_launches_for_test();
                const ft::Out got = ft::run(f, T, 0u, router);
                const bool    ok  = ft::same(ref, got);
                if (!ok) std::fprintf(stderr, "  FAIL p33 up W%d router=%d T=%u\n", mode, int(router), T);
                CHECK(ok);
                CHECK(mq::qwen4_mhc_fitq2_up_p33_w16_launches_for_test() == (mode == 16 ? 1u : 0u));
                CHECK(mq::qwen4_mhc_fitq2_up_p33_w64_launches_for_test() == (mode == 64 ? 1u : 0u));
            }
            // C: down alone (TP=2 launch_hc_read_from_hn path)
            if (!router) {
                up(0);
                down(0);
                auto x0   = dalloc(T * ft::kH * 2u);
                auto inj0 = dalloc(T * kQ4HcCount * 4u);
                auto x1   = dalloc(T * ft::kH * 2u);
                auto inj1 = dalloc(T * kQ4HcCount * 4u);
                const DeviceView h_sl = f.h.view(0u, uint64_t(T) * kQ4HcCount * ft::kH * 2u);
                CHECK_OK(launch_hc_norm_w32_x(*gpu.st, f.wb.hw, h_sl, f.hcws.view(), T, kQ4RmsEps));
                CHECK_OK(launch_hc_read_from_hn(*gpu.st, f.wb.hw, x0.view(), inj0.view(), f.hcws.view(), T));
                sync();
                const auto rx = dl<uint16_t>(x0.view(), T * ft::kH);
                const auto ri = dl<float>(inj0.view(), T * kQ4HcCount);

                down(1);
                mq::qwen4_reset_mhc_fitq2_p33_launches_for_test();
                CHECK_OK(launch_hc_norm_w32_x(*gpu.st, f.wb.hw, h_sl, f.hcws.view(), T, kQ4RmsEps));
                CHECK_OK(launch_hc_read_from_hn(*gpu.st, f.wb.hw, x1.view(), inj1.view(), f.hcws.view(), T));
                sync();
                const auto gx = dl<uint16_t>(x1.view(), T * ft::kH);
                const auto gi = dl<float>(inj1.view(), T * kQ4HcCount);
                const bool ok = pt::same_bytes(rx, gx) && pt::same_bytes(ri, gi);
                if (!ok) std::fprintf(stderr, "  FAIL p33 down from_hn T=%u\n", T);
                CHECK(ok);
                CHECK(mq::qwen4_mhc_down_p33_launches_for_test() == (T >= 2u ? 1u : 0u));
            }
        }
    }
    // D: rows_exact with everything on
    for (const int mode : {16, 64}) {
        up(mode);
        down(1);
        const ft::Out big = ft::run(f, 16u, 0u, false);
        for (const uint32_t t : {0u, 3u, 7u, 8u, 15u}) {
            const ft::Out one = ft::run(f, 1u, t, false);
            CHECK(ft::same_row(big, t, one));
        }
    }
    sync();
    std::printf("[p33] qwen4 mHC fitq2 up / down: %s\n", g_failures == f0 ? "PASS" : "FAIL");
}
