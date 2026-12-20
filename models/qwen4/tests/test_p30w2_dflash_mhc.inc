// models/qwen4/tests/test_p30w2_dflash_mhc.inc -- [P30W2] slice `p30w2-dflash-mhc` property tests (gfx1201):
//   * MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2 (default 0, opt-in): the FITQ -> Q4_0 DFlash2 drafter keeps the rank-0 body under TP == 2
//     (qwen4_df_tp2_body_allowed_p30w2: Q4_0 vs Q8_0, FITQ vs BF16-safetensors source), knob / override / counter round trips.
//   * MAGNETO_Q4_HC_QUANT1_FUSE_P30W2 (default 1): the FITQ rot_in 1 / 2048 A8 quantizer fused into the decode mHC up + mix:
//       R. k_hc_up_mix_router_quant_p30w2 via launch_q4_fitq_hc_router_p30 (rq.ws_p30w2 set) vs launch_hc_read +
//          launch_q4_router_topk_p20 + launch_fitq_rotate_quant_a8 (the separate sequence),
//       Q. k_hc_up_mix_quant_p30w2 via launch_hc_read_quant1_p30w2 (read with inj + mixer) vs launch_hc_read / launch_hc_mixer +
//          launch_fitq_rotate_quant_a8,
//       G. HipGraph capture once / replay x 3 of both entries.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` AFTER `test_p30_mhc_p2p.inc` (reuses
// p30_test::same / same_vec / bf16_view and p24_w1_test::make_weights / pin_decode / Guard). It briefly closes the anonymous namespace to
// include headers and redeclare hooks verbatim, then reopens it. RAII guards restore every override this suite touches to -1.
//
// WIRING (coordinator, 3 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p30_mhc_p2p.inc"` (before the closing `} // namespace`):
//          #include "test_p30w2_dflash_mhc.inc"
//   2. in main(), next to the other startup pins (MAGNETO_Q4_HC_QUANT1_FUSE_P30W2 defaults ON but only fires when a caller supplies
//      Q4FitqRotQuantP30::ws_p30w2 or arms a Q4HcQuant1P30W2Scope, so legacy suites are unaffected; no pin is required):
//          (none)
//   3. at the end of main(), after `CHECK(qwen4_p30_mhc_p2p_gpu_test());`:
//          CHECK(qwen4_p30w2_dflash_mhc_gpu_test());
//
// Asserts (entry point `bool qwen4_p30w2_dflash_mhc_gpu_test()`, true iff no CHECK of this suite failed):
//   K1. DF_TP2_BODY_FITQ_P30W2: override -1 / 0 / 5 / -7 -> -1 / 0 / 1 / -1, env default OFF unless set (opt-in), kept counter reset;
//       qwen4_df_tp2_body_allowed_p30w2 truth table (FITQ Q4_0 on a non-EXL3 target off unless opted in; Q8_0, EXL3 targets and
//       BF16-sourced Q4_0 follow TP2_BODY_P29W5).
//   K2. HC_QUANT1_FUSE_P30W2: override -1 / 0 / 5 / -7 -> -1 / 0 / 1 / -1, env default ON unless exactly "0", counters reset,
//       ws bytes == kQ4HcQuantP30W2WsBytes, q4_hc_quant1_p30w2_rot_ok {1, 2048} only, supported() rejections (knob 0, rot 128, T 0 / 17,
//       null ws, small a_i8, missing sign_in).
//   R.  T = 1, 2, 4, 8, 16 x rot_in {1, 2048} (+ T = 8 x rot_in 128 not fused), production legacy SIMT decode pins: x / inj / logits /
//       ids / weights / a_i8 / amax / suma bit-identical to the separate sequence; knob 1 -> router counter +1 (quantizer fused), knob 0
//       -> +0 (P28 router still fused, quantizer separate); the pool has an all-zero row (x row == 0 => a_i8 0, amax 1e-8, suma 0) and a
//       large-norm-weight variant (|x| ~ 1e3); P28 + P30W2 tickets 0 after every call.
//   Q.  launch_hc_read_quant1_p30w2 with inj and as mixer, same T / rot_in grid: x / inj / a_i8 / amax / suma bit-identical to the
//       separate sequence, read counter +1 (knob 1) / +0 (knob 0, rot 128), *out_fused matches, tickets 0.
//   P.  The graph's own MoE route: Q4HcRouterP28Tail armed with quant_p30w2 + Q4HcRouterP28Scope + launch_hc_read +
//       launch_q4_fitq_router_finish_p30, T = 1, 8, 16 x rot_in {1, 2048}: quant_done_p30w2 set, router counter +1, every output == the
//       separate sequence; a finisher rq with OTHER a_i8 / amax / suma buffers is not "the armed rq" => the separate quantizer runs
//       into them (== reference) while the fused outputs stay == reference too.
//   G.  Router + quant and read + quant at T = 8, rot_in 2048: captured once (counter +1), 3 replays with fresh h and poisoned outputs
//       == the eager separate sequence, counters unchanged by replays, tickets 0.
// Not covered here (needs tatooine): rocprofv3 timings, the ROCm ISA PRIV / VSP / SSP / VGPR / LDS audit of k_hc_up_mix_quant_p30w2 /
// k_hc_up_mix_router_quant_p30w2, end-to-end KL / T = 0 parity of the wired engine, a real TP == 2 DFlash2 create (startup log).

} // namespace
#include "../kernels/qwen4_mhc.hpp"
#include "../src/qwen4_dflash.hpp"
#include "fitq_launchers.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// Verbatim redeclaration (definition: qwen4_router.hip; duplicates of earlier .inc declarations are legal).
Status launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                 const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t topk, bool renorm);
} // namespace magneto::qwen4

namespace {
namespace p30w2_test {

constexpr size_t   kH    = kQ4Hidden;     // 2048
constexpr size_t   kHC   = kQ4HcCount;    // 4
constexpr size_t   kN    = kHC * kH;      // 8192
constexpr uint32_t kE    = 256u;
constexpr uint32_t kTopk = 8u;
constexpr uint32_t kZeroRow = 1u;         // all-zero h row of the pool (=> x row exactly 0)

static_assert(::magneto::qwen4::qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, false, false) == false &&
                  ::magneto::qwen4::qwen4_df_tp2_body_allowed_p30w2(true, true, 8u, false, false) &&
                  ::magneto::qwen4::qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, true, false),
              "P30W2: FITQ Q4_0 (non-EXL3 target) keeps the rank-0 body by default; Q8_0 and EXL3 targets shard");

void reset_all() {
    ::magneto::qwen4::qwen4_set_df_tp2_body_fitq_p30w2_override_for_test(-1);
    ::magneto::qwen4::qwen4_set_df_tp2_body_p29w5_override_for_test(-1);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(-1);
    qwen4_set_fitq_hc_router_p30_override_for_test(-1);
    qwen4_hc_set_bf16_fused_p30_override_for_test(-1);
    qwen4_hc_set_router_p29w3_override_for_test(-1);
    qwen4_hc_set_router_p29w5_override_for_test(-1);
    qwen4_hc_set_router_p29w6_override_for_test(-1);
    set_hc_router_fuse_p28_override(-1);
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

// ==================================================================================================================== K1 / K2
bool knobs_test() {
    namespace mq = ::magneto::qwen4;
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    const auto env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    };
    const auto env_opt_in = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    };

    // ---- K1: DF_TP2_BODY_FITQ_P30W2 ----
    mq::qwen4_set_df_tp2_body_fitq_p30w2_override_for_test(0);
    CHECK(!mq::qwen4_df_tp2_body_fitq_p30w2_enabled() && mq::qwen4_get_df_tp2_body_fitq_p30w2_override_for_test() == 0);
    mq::qwen4_set_df_tp2_body_fitq_p30w2_override_for_test(5);
    CHECK(mq::qwen4_df_tp2_body_fitq_p30w2_enabled() && mq::qwen4_get_df_tp2_body_fitq_p30w2_override_for_test() == 1);
    mq::qwen4_set_df_tp2_body_fitq_p30w2_override_for_test(-7);
    CHECK(mq::qwen4_get_df_tp2_body_fitq_p30w2_override_for_test() == -1);
    CHECK(mq::qwen4_df_tp2_body_fitq_p30w2_enabled() == env_opt_in("MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2"));
    if (std::getenv("MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2") == nullptr) CHECK(!mq::qwen4_df_tp2_body_fitq_p30w2_enabled());
    mq::qwen4_reset_df_tp2_body_fitq_p30w2_kept_for_test();
    CHECK(mq::qwen4_df_tp2_body_fitq_p30w2_kept_for_test() == 0u);
    CHECK(!mq::qwen4_df_tp2_body_fitq_p30w2_parse(nullptr) && !mq::qwen4_df_tp2_body_fitq_p30w2_parse("") &&
          !mq::qwen4_df_tp2_body_fitq_p30w2_parse("0") && mq::qwen4_df_tp2_body_fitq_p30w2_parse("1"));
    // Decision table: (P29W5 knob, FITQ source, lin bits, EXL3 target, P30W2 opt-in) -> sharded body allowed.
    for (const bool tp2 : {false, true}) {
        for (const bool fitq : {false, true}) {
            for (const uint32_t lb : {4u, 8u}) {
                for (const bool exl3 : {false, true}) {
                    for (const bool opt : {false, true}) {
                        const bool want = tp2 && !(fitq && lb == 4u && !exl3 && !opt);
                        CHECK(mq::qwen4_df_tp2_body_allowed_p30w2(tp2, fitq, lb, exl3, opt) == want);
                    }
                }
            }
        }
    }
    // Q8_0 never changes with the P30W2 knob; FITQ Q4_0 on a FITQ target follows it; EXL3 targets and BF16-sourced Q4_0 ignore it.
    for (const bool opt : {false, true}) {
        CHECK(mq::qwen4_df_tp2_body_allowed_p30w2(true, true, 8u, false, opt));
        CHECK(mq::qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, true, opt));
        CHECK(mq::qwen4_df_tp2_body_allowed_p30w2(true, false, 4u, false, opt));
    }
    CHECK(!mq::qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, false, false) &&
          mq::qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, false, true));

    // ---- K2: HC_QUANT1_FUSE_P30W2 ----
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(0);
    CHECK(!qwen4_hc_quant1_fuse_p30w2_enabled() && qwen4_get_hc_quant1_fuse_p30w2_override_for_test() == 0);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(5);
    CHECK(qwen4_hc_quant1_fuse_p30w2_enabled() && qwen4_get_hc_quant1_fuse_p30w2_override_for_test() == 1);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(-7);
    CHECK(qwen4_get_hc_quant1_fuse_p30w2_override_for_test() == -1);
    CHECK(qwen4_hc_quant1_fuse_p30w2_enabled() == env_on("MAGNETO_Q4_HC_QUANT1_FUSE_P30W2"));
    if (std::getenv("MAGNETO_Q4_HC_QUANT1_FUSE_P30W2") == nullptr) CHECK(qwen4_hc_quant1_fuse_p30w2_enabled());
    qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
    CHECK(qwen4_hc_quant1_fuse_p30w2_router_launches_for_test() == 0u && qwen4_hc_quant1_fuse_p30w2_read_launches_for_test() == 0u);
    CHECK(q4_hc_quant1_p30w2_ws_bytes() == kQ4HcQuantP30W2WsBytes);
    CHECK(q4_hc_quant1_p30w2_rot_ok(1u) && q4_hc_quant1_p30w2_rot_ok(2048u) && !q4_hc_quant1_p30w2_rot_ok(128u) &&
          !q4_hc_quant1_p30w2_rot_ok(256u) && !q4_hc_quant1_p30w2_rot_ok(4096u));
    CHECK(qwen4_hc_quant1_fuse_p30w2_parse(nullptr) && !qwen4_hc_quant1_fuse_p30w2_parse("0") &&
          qwen4_hc_quant1_fuse_p30w2_parse("1"));

    // supported(): operand rejections (pure host).
    {
        auto dx  = dalloc(uint64_t(16) * kH * 2u), da8 = dalloc(uint64_t(16) * kH), dam = dalloc(64u), dsu = dalloc(64u);
        auto dsg = dalloc(kH / 8u), dws = dalloc(q4_hc_quant1_p30w2_ws_bytes());
        Q4FitqRotQuantP30 rq;
        rq.enabled  = true;
        rq.sign_in  = dsg.view();
        rq.a_i8     = da8.view();
        rq.amax     = dam.view();
        rq.suma     = dsu.view();
        rq.rot_in   = 2048u;
        rq.ws_p30w2 = dws.view();
        qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);
        CHECK(q4_hc_quant1_p30w2_supported(rq, dx.view(), 8u));
        CHECK(q4_hc_quant1_p30w2_supported(rq, dx.view(), 16u) && !q4_hc_quant1_p30w2_supported(rq, dx.view(), 17u) &&
              !q4_hc_quant1_p30w2_supported(rq, dx.view(), 0u));
        Q4FitqRotQuantP30 r = rq;
        r.rot_in            = 128u;
        CHECK(!q4_hc_quant1_p30w2_supported(r, dx.view(), 8u));
        r          = rq;
        r.rot_in   = 1u;
        r.sign_in  = DeviceView{};
        CHECK(q4_hc_quant1_p30w2_supported(r, dx.view(), 8u));  // rot_in 1 needs no signs
        r          = rq;
        r.sign_in  = DeviceView{};
        CHECK(!q4_hc_quant1_p30w2_supported(r, dx.view(), 8u));
        r          = rq;
        r.ws_p30w2 = DeviceView{};
        CHECK(!q4_hc_quant1_p30w2_supported(r, dx.view(), 8u));
        r          = rq;
        r.a_i8     = da8.view(0u, uint64_t(4) * kH);
        CHECK(!q4_hc_quant1_p30w2_supported(r, dx.view(), 8u));
        r          = rq;
        r.enabled  = false;
        CHECK(!q4_hc_quant1_p30w2_supported(r, dx.view(), 8u));
        qwen4_set_hc_quant1_fuse_p30w2_override_for_test(0);
        CHECK(!q4_hc_quant1_p30w2_supported(rq, dx.view(), 8u));
        qwen4_set_hc_quant1_fuse_p30w2_override_for_test(-1);
    }
    return g_failures == f0;
}

// ==================================================================================================================== R / Q / G
struct Out {
    std::vector<uint16_t> x;
    std::vector<float>    inj, lg, wt, amax;
    std::vector<int32_t>  ids, suma;
    std::vector<int8_t>   a8;
    bool                  fused = false;
};

bool quant_fuse_test() {
    namespace pt = p24_w1_test;
    namespace p3 = p30_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();  // the production legacy SIMT Class X dispatch (the P28 fused slot)
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_hc_router_fuse_p28_override(1);
    qwen4_hc_set_router_p29w3_override_for_test(0);  // the quantizer rides on the P28 kernel only
    qwen4_hc_set_router_p29w5_override_for_test(0);
    qwen4_hc_set_router_p29w6_override_for_test(0);
    qwen4_set_fitq_hc_router_p30_override_for_test(1);

    Rng        rg(0x30E2D3F1ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    // Large-magnitude variant: norm weights ~ U[1000, 3000) => |x| ~ 1e3 (amax / inv_s far from 1).
    std::vector<uint16_t> big_nw(kN);
    for (auto& v : big_nw) v = f2b(static_cast<float>(1000.0 + 2000.0 * rg.uni()));
    auto      dbig_nw = dup(big_nw);
    HcWeights big     = wb.hw;
    big.norm_w        = dbig_nw.view();

    auto dw    = dup(rand_bf16(rg, size_t(kE) * kH, 0.02));
    auto p28ws = dalloc(q4_hc_router_p28_ws_bytes());          // zeroed ONCE
    auto qws   = dalloc(q4_hc_quant1_p30w2_ws_bytes());        // zeroed ONCE (tickets)
    auto rws   = dalloc(q4_router_wmma_fused_w15_ws_bytes());  // zeroed ONCE
    std::vector<uint32_t> sgn(kH / 32u);
    for (auto& v : sgn) v = static_cast<uint32_t>(rg.u64() >> 32);
    auto                  dsgn  = dup(sgn);
    std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16 + 24) * kN, 1.5);  // rows 16.. feed the graph replays
    for (size_t i = 0; i < kN; ++i) hpool[size_t(kZeroRow) * kN + i] = 0u;     // all-zero row
    sync();

    // mode 0 = separate reference (read or mixer + [P20 router] + quantizer), 1 = fused entry with the P30W2 knob = knob.
    // router: MoE entry (launch_q4_fitq_hc_router_p30) / attention entry (launch_hc_read_quant1_p30w2).
    const auto run = [&](const HcWeights& w, uint32_t T, uint32_t rot_in, bool router, bool with_inj, int mode, int knob,
                         uint32_t t0) {
        Out  o;
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data() + size_t(t0) * kN, uint64_t(T) * kN * 2u);
        for (DeviceBuffer* b : {&dx, &di, &dlg, &dids, &dwt, &da8, &dam, &dsu}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
        sync();
        const DeviceView  iv  = di.view();
        const DeviceView* ivp = with_inj ? &iv : nullptr;
        Q4FitqRotQuantP30 rq;
        rq.enabled  = true;
        rq.sign_in  = dsgn.view();
        rq.a_i8     = da8.view();
        rq.amax     = dam.view();
        rq.suma     = dsu.view();
        rq.rot_in   = rot_in;
        rq.ws_p30w2 = qws.view();
        if (mode == 0) {
            if (with_inj) {
                CHECK_OK(launch_hc_read(*gpu.st, w, dh.view(), dx.view(), iv, dws.view(), T, kQ4RmsEps));
            } else {
                CHECK_OK(launch_hc_mixer(*gpu.st, w, dh.view(), dx.view(), dws.view(), T, kQ4RmsEps));
            }
            if (router) {
                CHECK_OK(launch_q4_router_topk_p20(*gpu.st, dx.view(), dw.view(), dlg.view(), dids.view(), dwt.view(), rws.view(), T,
                                                   kE, uint32_t(kH), kTopk, true));
            }
            kernels::launch_fitq_rotate_quant_a8(gpu.st->native_handle(), dx.view().dev_ptr,
                                                 rot_in > 1u ? dsgn.view().dev_ptr : nullptr, da8.view().dev_ptr, dam.view().dev_ptr,
                                                 dsu.view().dev_ptr, T, uint32_t(kH), rot_in);
        } else {
            qwen4_set_hc_quant1_fuse_p30w2_override_for_test(knob);
            if (router) {
                Q4HcRouterP28Args a;
                a.x          = dx.view();
                a.w_router   = dw.view();
                a.logits     = dlg.view();
                a.ids        = dids.view();
                a.wts        = dwt.view();
                a.ws         = p28ws.view();
                a.num_tokens = T;
                a.topk       = kTopk;
                a.renorm     = true;
                bool fu      = false;
                CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, w, dh.view(), dx.view(), ivp, dws.view(), T, kQ4RmsEps, a, &rq, &fu));
                CHECK(fu);  // the P28 slot fuses up + mix + router independently of the quantizer knob
            } else {
                bool fu = false;
                CHECK_OK(launch_hc_read_quant1_p30w2(*gpu.st, w, dh.view(), dx.view(), ivp, dws.view(), T, kQ4RmsEps, rq, &fu));
                o.fused = fu;
            }
        }
        sync();
        o.x    = dl<uint16_t>(dx.view(), size_t(T) * kH);
        if (with_inj) o.inj = dl<float>(di.view(), size_t(T) * kHC);
        if (router) {
            o.lg  = dl<float>(dlg.view(), size_t(T) * kE);
            o.ids = dl<int32_t>(dids.view(), size_t(T) * kTopk);
            o.wt  = dl<float>(dwt.view(), size_t(T) * kTopk);
        }
        o.a8   = dl<int8_t>(da8.view(), size_t(T) * kH);
        o.amax = dl<float>(dam.view(), size_t(T));
        o.suma = dl<int32_t>(dsu.view(), size_t(T));
        return o;
    };
    const auto same_out = [&](const std::string& tg, const Out& a, const Out& b) {
        p3::same_vec(tg + " x", a.x, b.x);
        p3::same_vec(tg + " inj", a.inj, b.inj);
        p3::same_vec(tg + " logits", a.lg, b.lg);
        p3::same_vec(tg + " ids", a.ids, b.ids);
        p3::same_vec(tg + " weights", a.wt, b.wt);
        p3::same_vec(tg + " a_i8", a.a8, b.a8);
        p3::same_vec(tg + " amax", a.amax, b.amax);
        p3::same_vec(tg + " suma", a.suma, b.suma);
    };
    const auto tickets = [&]() {
        uint32_t r = 0u;
        for (const uint32_t v : dl<uint32_t>(p28ws.view(0u, kQ4HcRouterP28ZeroBytes), size_t(kQ4HcRouterP28ZeroBytes / 4u))) r |= v;
        for (const uint32_t v : dl<uint32_t>(qws.view(0u, kQ4HcQuantP30W2ZeroBytes), size_t(kQ4HcQuantP30W2ZeroBytes / 4u))) r |= v;
        return r;
    };
    // The all-zero h row gives an exactly-zero x row: a_i8 0, amax 1e-8f (the quantizer's floor), suma 0.
    const auto zero_row = [&](const std::string& tg, const Out& o, uint32_t T) {
        if (T <= kZeroRow) return;
        bool zx = true, za = true;
        for (size_t c = 0; c < kH; ++c) {
            zx = zx && (o.x[size_t(kZeroRow) * kH + c] & 0x7FFFu) == 0u;
            za = za && o.a8[size_t(kZeroRow) * kH + c] == 0;
        }
        CHECK(zx && za && o.amax[kZeroRow] == 1e-8f && o.suma[kZeroRow] == 0);
        if (!(zx && za)) std::fprintf(stderr, "  p30w2 zero-row property failed [%s]\n", tg.c_str());
    };

    struct Case {
        uint32_t rot_in;
        bool     fuse;  // the quantizer is fusable at knob 1
    };
    for (const Case cs : {Case{1u, true}, Case{2048u, true}, Case{128u, false}}) {
        for (const uint32_t T : {1u, 2u, 4u, 8u, 16u}) {
            if (!cs.fuse && T != 8u) continue;  // rot_in 128: one not-fused shape is enough
            for (const bool large : {false, true}) {
                if (large && T != 8u && T != 1u) continue;
                const HcWeights&  w  = large ? big : wb.hw;
                const std::string tg = "p30w2 T=" + std::to_string(T) + " rot_in=" + std::to_string(cs.rot_in) + (large ? " big" : "");
                // ---- R: MoE entry (up + mix + router [+ quantizer]) ----
                {
                    const Out ref = run(w, T, cs.rot_in, true, true, 0, -1, 0u);
                    qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
                    const Out on = run(w, T, cs.rot_in, true, true, 1, 1, 0u);
                    CHECK(qwen4_hc_quant1_fuse_p30w2_router_launches_for_test() == (cs.fuse ? 1u : 0u));
                    same_out(tg + " R knob1", on, ref);
                    qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
                    const Out off = run(w, T, cs.rot_in, true, true, 1, 0, 0u);
                    CHECK(qwen4_hc_quant1_fuse_p30w2_router_launches_for_test() == 0u);
                    same_out(tg + " R knob0", off, ref);
                    if (!large) zero_row(tg + " R", on, T);
                    CHECK(tickets() == 0u);
                }
                // ---- Q: attention entry (read with inj / mixer + quantizer) ----
                for (const bool with_inj : {true, false}) {
                    const std::string tq  = tg + (with_inj ? " Q read" : " Q mixer");
                    const Out         ref = run(w, T, cs.rot_in, false, with_inj, 0, -1, 0u);
                    qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
                    const Out on = run(w, T, cs.rot_in, false, with_inj, 1, 1, 0u);
                    CHECK(on.fused == cs.fuse);
                    CHECK(qwen4_hc_quant1_fuse_p30w2_read_launches_for_test() == (cs.fuse ? 1u : 0u));
                    same_out(tq + " knob1", on, ref);
                    const Out off = run(w, T, cs.rot_in, false, with_inj, 1, 0, 0u);
                    CHECK(!off.fused);
                    same_out(tq + " knob0", off, ref);
                    if (!large) zero_row(tq, on, T);
                    CHECK(tickets() == 0u);
                }
            }
        }
    }

    // ---- P: the graph's own MoE route (armed tail + Scope + launch_hc_read + launch_q4_fitq_router_finish_p30) ----
    for (const uint32_t rot_in : {1u, 2048u}) {
        for (const uint32_t T : {1u, 8u, 16u}) {
            for (const bool other_rq : {false, true}) {
                const std::string tg  = "p30w2 P T=" + std::to_string(T) + " rot_in=" + std::to_string(rot_in) + (other_rq ? " other-rq" : "");
                const Out         ref = run(wb.hw, T, rot_in, true, true, 0, -1, 0u);
                auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
                auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
                auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
                auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
                auto da8 = dalloc(uint64_t(T) * kH, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
                auto db8 = dalloc(uint64_t(T) * kH, false), dbm = dalloc(uint64_t(T) * 4u, false), dbs = dalloc(uint64_t(T) * 4u, false);
                upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
                for (DeviceBuffer* b : {&dx, &di, &dlg, &dids, &dwt, &da8, &dam, &dsu, &db8, &dbm, &dbs}) {
                    CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
                }
                sync();
                Q4FitqRotQuantP30 rq;
                rq.enabled  = true;
                rq.sign_in  = dsgn.view();
                rq.a_i8     = da8.view();
                rq.amax     = dam.view();
                rq.suma     = dsu.view();
                rq.rot_in   = rot_in;
                rq.ws_p30w2 = qws.view();
                Q4FitqRotQuantP30 rq_fin = rq;
                if (other_rq) {
                    rq_fin.a_i8 = db8.view();
                    rq_fin.amax = dbm.view();
                    rq_fin.suma = dbs.view();
                }
                Q4HcRouterP28Tail tail;
                Q4HcRouterP28Args& a = tail.args;
                a.x                  = dx.view();
                a.w_router           = dw.view();
                a.logits             = dlg.view();
                a.ids                = dids.view();
                a.wts                = dwt.view();
                a.ws                 = p28ws.view();
                a.num_tokens         = T;
                a.topk               = kTopk;
                a.renorm             = true;
                tail.want_dedup      = false;
                tail.quant_p30w2     = &rq;
                qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);
                qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
                {
                    const Q4HcRouterP28Scope scope(tail);
                    CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
                }
                CHECK(tail.fused && tail.quant_done_p30w2);
                CHECK_OK(launch_q4_fitq_router_finish_p30(*gpu.st, tail, &rq_fin));
                sync();
                CHECK(qwen4_hc_quant1_fuse_p30w2_router_launches_for_test() == 1u);
                Out o;
                o.x    = dl<uint16_t>(dx.view(), size_t(T) * kH);
                o.inj  = dl<float>(di.view(), size_t(T) * kHC);
                o.lg   = dl<float>(dlg.view(), size_t(T) * kE);
                o.ids  = dl<int32_t>(dids.view(), size_t(T) * kTopk);
                o.wt   = dl<float>(dwt.view(), size_t(T) * kTopk);
                o.a8   = dl<int8_t>(da8.view(), size_t(T) * kH);
                o.amax = dl<float>(dam.view(), size_t(T));
                o.suma = dl<int32_t>(dsu.view(), size_t(T));
                same_out(tg, o, ref);  // the fused quantizer outputs (armed rq)
                if (other_rq) {        // the separate quantizer ran into the finisher's own buffers
                    p3::same_vec(tg + " fin a_i8", dl<int8_t>(db8.view(), size_t(T) * kH), ref.a8);
                    p3::same_vec(tg + " fin amax", dl<float>(dbm.view(), size_t(T)), ref.amax);
                    p3::same_vec(tg + " fin suma", dl<int32_t>(dbs.view(), size_t(T)), ref.suma);
                }
                CHECK(tickets() == 0u);
            }
        }
    }

    // ---- G: HipGraph capture once, replay x 3 with fresh h (router + quant, read + quant), T = 8, rot_in = 2048 ----
    for (const bool router : {true, false}) {
        constexpr uint32_t T = 8u;
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        sync();
        const DeviceView  iv = di.view();
        Q4FitqRotQuantP30 rq;
        rq.enabled  = true;
        rq.sign_in  = dsgn.view();
        rq.a_i8     = da8.view();
        rq.amax     = dam.view();
        rq.suma     = dsu.view();
        rq.rot_in   = 2048u;
        rq.ws_p30w2 = qws.view();
        Q4HcRouterP28Args a;
        a.x          = dx.view();
        a.w_router   = dw.view();
        a.logits     = dlg.view();
        a.ids        = dids.view();
        a.wts        = dwt.view();
        a.ws         = p28ws.view();
        a.num_tokens = T;
        a.topk       = kTopk;
        a.renorm     = true;
        qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);
        qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        bool                          fu = false;
        CHECK_OK(gpu.st->begin_capture());
        if (router) {
            CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, a, &rq, &fu));
        } else {
            CHECK_OK(launch_hc_read_quant1_p30w2(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, rq, &fu));
        }
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(fu);
        const uint64_t cap_r = qwen4_hc_quant1_fuse_p30w2_router_launches_for_test();
        const uint64_t cap_q = qwen4_hc_quant1_fuse_p30w2_read_launches_for_test();
        CHECK(cap_r == (router ? 1u : 0u) && cap_q == (router ? 0u : 1u));
        if (exec != nullptr) {
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const uint32_t t0 = 16u + rep * T;
                upload_bytes(dh.view(), hpool.data() + size_t(t0) * kN, uint64_t(T) * kN * 2u);
                for (DeviceBuffer* b : {&dx, &da8, &dam, &dsu}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                Out g;
                g.x    = dl<uint16_t>(dx.view(), size_t(T) * kH);
                g.inj  = dl<float>(di.view(), size_t(T) * kHC);
                if (router) {
                    g.lg  = dl<float>(dlg.view(), size_t(T) * kE);
                    g.ids = dl<int32_t>(dids.view(), size_t(T) * kTopk);
                    g.wt  = dl<float>(dwt.view(), size_t(T) * kTopk);
                }
                g.a8   = dl<int8_t>(da8.view(), size_t(T) * kH);
                g.amax = dl<float>(dam.view(), size_t(T));
                g.suma = dl<int32_t>(dsu.view(), size_t(T));
                const uint64_t    r_before = qwen4_hc_quant1_fuse_p30w2_router_launches_for_test();
                const uint64_t    q_before = qwen4_hc_quant1_fuse_p30w2_read_launches_for_test();
                CHECK(r_before == cap_r && q_before == cap_q);  // replays never count
                const Out         ref = run(wb.hw, T, 2048u, router, true, 0, -1, t0);
                const std::string tg  = std::string("p30w2 G ") + (router ? "router" : "read") + " rep=" + std::to_string(rep);
                same_out(tg, g, ref);
                CHECK(tickets() == 0u);
            }
        }
    }
    return g_failures == f0;
}

} // namespace p30w2_test

bool qwen4_p30w2_dflash_mhc_gpu_test() {
    std::printf("[p30w2] DF_TP2_BODY_FITQ_P30W2 decision / HC_QUANT1_FUSE_P30W2 fused up + mix (+ router) + FITQ A8 quantizer\n");
    const int f0 = g_failures;
    p30w2_test::Guard guard;
    CHECK(p30w2_test::knobs_test());
    CHECK(p30w2_test::quant_fuse_test());
    std::printf("[p30w2] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
