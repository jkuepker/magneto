// [P16-W15] Router + DFlash2 unit tests (included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp, AFTER the
// harness helpers it uses: `gpu`, `dalloc`, `dup`, `dl`, `upload_bytes`, `sync`, `CHECK`, `CHECK_OK`, `check_bits`, `Rng`,
// `rand_bf16`, `uni_bf16`; and after test_p15_w2.inc / test_p16_w14_dec_q4.inc). Entry point: `p16w15_router_df_test()`.
//   A. MAGNETO_Q4_ROUTER_WMMA_FUSED_W15 (`k_q4_router_topk_bf16_wmma_w15`, 64 WGs = 16 expert tiles x 4 K splits):
//      knob / override (-1/0/1) / default-on / ws_bytes / launch counter; rows_exact: logits, ids AND weights of M = 1 / 2 / 3 /
//      4 / 8 / 16 launches == the M = 16 rows, bit for bit, and every single token launched ALONE (m = 1, any row of the batch)
//      == its row of the M = 16 launch; in-kernel top-k tail == launch_q4_topk_softmax_fast on the SAME logits (ids + weights
//      bit-eq, ids also vs launch_moe_topk_softmax); parity vs launch_q4_router_bf16_exact_fast (different K-summation order =>
//      logits within 1e-3, ids equal up to near-ties); the workspace's done[17] counters are 0 after EVERY launch (self-reset)
//      and the 64 KiB part region is never required to be re-zeroed; m switching M = 16 -> 1 -> 16 on one workspace; HipGraph
//      capture (counter +1 per capture, NOT per replay) + 3 replays with fresh x == eager, done[] == 0 after each replay;
//      argument validation.
//   B. MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15 (`k_dflash_q8::launch_dflash_{rmsnorm, dyn_conv, dyn_conv_res_norm}_q8`):
//      knob / override / default-on / launch counter; BF16 outputs AND the Q8_0 activation (int8 [Mpad, H] incl. zeroed padded
//      rows, f32 scales [Mpad / 16][H / 32][16]) 0-bit-diff vs k_dflash::hip_launch_dflash_{rmsnorm, dyn_conv,
//      dyn_conv_res_norm} + launch_quantize_act_q8_0, T in {1, 4, 8, 12, 16, 17}, H in {1024, 2048}, a8 / a8s pre-poisoned
//      0xA5 (stale padded rows must be overwritten), an all-zero input row (d == 0 group); invalid-argument / M == 0 guards
//      (no launch, no counter bump); determinism; HipGraph capture (3 fused launches) + 2 replays == eager.

} // namespace

namespace magneto::qwen4 {

void     q4_router_set_wmma_fused_w15_override_for_test(int mode);
bool     q4_router_wmma_fused_w15_enabled() noexcept;
uint64_t q4_router_wmma_fused_w15_launches_for_test() noexcept;
uint64_t q4_router_wmma_fused_w15_ws_bytes() noexcept;
Status   launch_q4_router_topk_bf16_wmma_w15(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                             const DeviceView& lg, const DeviceView& ids, const DeviceView& wts,
                                             const DeviceView& wmma_ws, uint32_t m, uint32_t n, uint32_t k,
                                             uint32_t topk, bool renorm);

} // namespace magneto::qwen4

namespace {

struct P16W15RouterOut {
    std::vector<float>   lg;
    std::vector<int32_t> ids;
    std::vector<float>   wts;
};

[[maybe_unused]] void p16w15_test_router() {
    std::printf("[p16-w15] ROUTER_WMMA_FUSED_W15 (k_q4_router_topk_bf16_wmma_w15, 64 WGs): rows_exact + self-reset + HipGraph\n");

    q4_router_set_wmma_fused_w15_override_for_test(0);
    CHECK(!q4_router_wmma_fused_w15_enabled());
    q4_router_set_wmma_fused_w15_override_for_test(1);
    CHECK(q4_router_wmma_fused_w15_enabled());
    q4_router_set_wmma_fused_w15_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_ROUTER_WMMA_FUSED_W15") == nullptr) CHECK(q4_router_wmma_fused_w15_enabled());

    constexpr uint32_t E = 256u, K = 2048u, kMax = 16u, kTopk = 8u;
    const uint64_t     ws_bytes = q4_router_wmma_fused_w15_ws_bytes();
    CHECK(ws_bytes == 65536u + 17u * 4u);
    const uint64_t done_off = 65536u;

    Rng  rg(0x1615A001ULL);
    auto dw = dup(rand_bf16(rg, size_t(E) * K, 0.02));
    auto xb = rand_bf16(rg, size_t(kMax) * K, 1.0);
    auto dx = dup(xb);
    // ONE zeroed-once per-rank workspace for every launch below (self-resetting contract).
    auto ws = dalloc(ws_bytes);
    sync();

    const auto done_all_zero = [&](const char* what) {
        const auto d = dl<uint32_t>(ws.view(done_off, 17u * 4u), 17u);
        bool       z = true;
        for (const uint32_t v : d) z = z && (v == 0u);
        CHECK(z);
        if (!z) {
            std::fprintf(stderr, "  done[] not self-reset after %s:", what);
            for (const uint32_t v : d) std::fprintf(stderr, " %u", v);
            std::fprintf(stderr, "\n");
        }
    };

    // Launch with the first `m` rows of `xin` (a device buffer of >= m rows), poisoned outputs, return the host copies.
    const auto run_fused = [&](const DeviceBuffer& xin, uint32_t m, bool renorm = true) {
        auto dl_ = dalloc(size_t(kMax) * E * 4u), di = dalloc(size_t(kMax) * kTopk * 4u),
             dwt = dalloc(size_t(kMax) * kTopk * 4u);
        CHECK_OK(gpu.st->memset_async(dl_.view(), 0xA5, dl_.size()));
        CHECK_OK(gpu.st->memset_async(di.view(), 0xA5, di.size()));
        CHECK_OK(gpu.st->memset_async(dwt.view(), 0xA5, dwt.size()));
        const uint64_t c0 = q4_router_wmma_fused_w15_launches_for_test();
        CHECK_OK(launch_q4_router_topk_bf16_wmma_w15(*gpu.st, xin.view(), dw.view(), dl_.view(), di.view(), dwt.view(),
                                                     ws.view(), m, E, K, kTopk, renorm));
        CHECK(q4_router_wmma_fused_w15_launches_for_test() == c0 + 1u);
        sync();
        done_all_zero("launch");
        P16W15RouterOut o;
        o.lg  = dl<float>(dl_.view(), size_t(m) * E);
        o.ids = dl<int32_t>(di.view(), size_t(m) * kTopk);
        o.wts = dl<float>(dwt.view(), size_t(m) * kTopk);
        return o;
    };

    const auto ref16 = run_fused(dx, kMax);

    // ---- rows_exact: M = 1 / 2 / 3 / 4 / 8 / 16 == the M = 16 rows (logits, ids, weights) ----
    for (const uint32_t m : {1u, 2u, 3u, 4u, 8u, 16u, 5u, 12u}) {
        const auto o = run_fused(dx, m);
        const auto tag = " M=" + std::to_string(m);
        check_bits(("p16w15 router logits rows_exact" + tag).c_str(), o.lg.data(), ref16.lg.data(), size_t(m) * E * 4u);
        check_bits(("p16w15 router ids rows_exact" + tag).c_str(), o.ids.data(), ref16.ids.data(), size_t(m) * kTopk * 4u);
        check_bits(("p16w15 router weights rows_exact" + tag).c_str(), o.wts.data(), ref16.wts.data(),
                   size_t(m) * kTopk * 4u);
    }
    // ---- every token ALONE (m = 1) == its row of the M = 16 launch (position independence), m switching on one ws ----
    for (uint32_t t = 0u; t < kMax; ++t) {
        auto       one = dup(std::vector<uint16_t>(xb.begin() + size_t(t) * K, xb.begin() + size_t(t + 1u) * K));
        const auto o   = run_fused(one, 1u);
        const auto tag = " token " + std::to_string(t) + " alone";
        check_bits(("p16w15 router logits" + tag).c_str(), o.lg.data(), ref16.lg.data() + size_t(t) * E, E * 4u);
        check_bits(("p16w15 router ids" + tag).c_str(), o.ids.data(), ref16.ids.data() + size_t(t) * kTopk, kTopk * 4u);
        check_bits(("p16w15 router weights" + tag).c_str(), o.wts.data(), ref16.wts.data() + size_t(t) * kTopk,
                   kTopk * 4u);
    }
    {  // M = 16 again after the m = 1 launches (stale part[] must not matter) == first M = 16 run
        const auto o = run_fused(dx, kMax);
        check_bits("p16w15 router logits M=16 repeat after m=1", o.lg.data(), ref16.lg.data(), ref16.lg.size() * 4u);
        check_bits("p16w15 router ids M=16 repeat", o.ids.data(), ref16.ids.data(), ref16.ids.size() * 4u);
    }

    // ---- in-kernel tail == separate fast top-k / softmax on the SAME logits; ids also vs launch_moe_topk_softmax ----
    for (const bool renorm : {true, false}) {
        const auto o   = run_fused(dx, kMax, renorm);
        auto       dlg = dup(o.lg);
        auto       si = dalloc(size_t(kMax) * kTopk * 4u), sw = dalloc(size_t(kMax) * kTopk * 4u);
        auto       mi = dalloc(size_t(kMax) * kTopk * 4u), mw = dalloc(size_t(kMax) * kTopk * 4u);
        CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), si.view(), sw.view(), kMax, E, kTopk, renorm));
        CHECK_OK(launch_moe_topk_softmax(*gpu.st, dlg.view(), mi.view(), mw.view(), kMax, E, kTopk, renorm));
        sync();
        const auto sid = dl<int32_t>(si.view(), size_t(kMax) * kTopk);
        const auto swt = dl<float>(sw.view(), size_t(kMax) * kTopk);
        const auto mid = dl<int32_t>(mi.view(), size_t(kMax) * kTopk);
        const auto mwt = dl<float>(mw.view(), size_t(kMax) * kTopk);
        const std::string tag = renorm ? " renorm" : " no-renorm";
        check_bits(("p16w15 router tail ids vs topk_fast" + tag).c_str(), o.ids.data(), sid.data(), sid.size() * 4u);
        check_bits(("p16w15 router tail weights vs topk_fast" + tag).c_str(), o.wts.data(), swt.data(), swt.size() * 4u);
        check_bits(("p16w15 router tail ids vs moe_topk_softmax" + tag).c_str(), o.ids.data(), mid.data(), mid.size() * 4u);
        check_bits(("p16w15 router tail weights vs moe_topk_softmax" + tag).c_str(), o.wts.data(), mwt.data(),
                   mwt.size() * 4u);
    }

    // ---- parity vs the SIMT exact_fast router (different K-summation order: tolerance, ids up to near-ties) ----
    {
        auto dy = dalloc(size_t(kMax) * E * 4u);
        CHECK_OK(launch_q4_router_bf16_exact_fast(*gpu.st, dx.view(), dw.view(), dy.view(), kMax, E, K));
        sync();
        const auto ref = dl<float>(dy.view(), size_t(kMax) * E);
        double     max_err = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(double(ref16.lg[i]) - double(ref[i])));
        std::printf("  p16w15 router logits vs exact_fast: max_abs_err=%.3g\n", max_err);
        CHECK(max_err <= 1e-3);
        auto si = dalloc(size_t(kMax) * kTopk * 4u), sw = dalloc(size_t(kMax) * kTopk * 4u);
        CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, dy.view(), si.view(), sw.view(), kMax, E, kTopk, true));
        sync();
        const auto sid = dl<int32_t>(si.view(), size_t(kMax) * kTopk);
        uint32_t   bad_rows = 0u;
        for (uint32_t t = 0u; t < kMax; ++t) {
            if (std::memcmp(&ref16.ids[size_t(t) * kTopk], &sid[size_t(t) * kTopk], kTopk * 4u) != 0) ++bad_rows;
        }
        std::printf("  p16w15 router ids vs exact_fast: %u / %u rows differ (near-tie tolerance)\n", bad_rows, kMax);
        CHECK(bad_rows <= 1u);
    }

    // ---- HipGraph: capture ONCE (counter +1), replay 3x with fresh x == eager, done[] == 0 after every replay ----
    {
        constexpr uint32_t M    = 4u;
        auto               gx   = dup(rand_bf16(rg, size_t(M) * K, 1.0));
        auto               gl   = dalloc(size_t(M) * E * 4u), gi = dalloc(size_t(M) * kTopk * 4u),
             gwt = dalloc(size_t(M) * kTopk * 4u);
        std::unique_ptr<HipGraphExec> exec;
        const uint64_t                c0 = q4_router_wmma_fused_w15_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_router_topk_bf16_wmma_w15(*gpu.st, gx.view(), dw.view(), gl.view(), gi.view(), gwt.view(),
                                                     ws.view(), M, E, K, kTopk, true));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(q4_router_wmma_fused_w15_launches_for_test() == c0 + 1u);  // host counter: once per capture, not per replay
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                const auto nx = rand_bf16(rg, size_t(M) * K, 1.0);
                upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                const uint64_t before_replay = q4_router_wmma_fused_w15_launches_for_test();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                done_all_zero("graph replay");
                CHECK(q4_router_wmma_fused_w15_launches_for_test() == before_replay);
                const auto lg_g = dl<float>(gl.view(), size_t(M) * E);
                const auto id_g = dl<int32_t>(gi.view(), size_t(M) * kTopk);
                const auto wt_g = dl<float>(gwt.view(), size_t(M) * kTopk);
                auto       ex   = dup(nx);
                const auto o    = run_fused(ex, M);  // eager on the same workspace
                const auto rt   = " replay " + std::to_string(rep);
                check_bits(("p16w15 router graph logits vs eager" + rt).c_str(), lg_g.data(), o.lg.data(), o.lg.size() * 4u);
                check_bits(("p16w15 router graph ids vs eager" + rt).c_str(), id_g.data(), o.ids.data(), o.ids.size() * 4u);
                check_bits(("p16w15 router graph weights vs eager" + rt).c_str(), wt_g.data(), o.wts.data(),
                           o.wts.size() * 4u);
            }
        }
    }

    // ---- argument validation (no launch, no counter bump) ----
    {
        auto dy = dalloc(size_t(kMax) * E * 4u), di = dalloc(size_t(kMax) * kTopk * 4u), dwt = dalloc(size_t(kMax) * kTopk * 4u);
        const uint64_t c0 = q4_router_wmma_fused_w15_launches_for_test();
        const auto     bad = [&](const DeviceView& x, const DeviceView& w, const DeviceView& lgv, const DeviceView& wsv,
                             uint32_t m, uint32_t n, uint32_t k, uint32_t topk) {
            return !launch_q4_router_topk_bf16_wmma_w15(*gpu.st, x, w, lgv, di.view(), dwt.view(), wsv, m, n, k, topk, true).ok();
        };
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(), 0u, E, K, kTopk));
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(), 17u, E, K, kTopk));
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(), 4u, 128u, K, kTopk));
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(), 4u, E, 1024u, kTopk));
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(), 4u, E, K, 0u));
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(), 4u, E, K, 9u));
        CHECK(bad(dx.view(), dw.view(), dy.view(0, 16u), ws.view(), 4u, E, K, kTopk));         // logits too small
        CHECK(bad(dx.view(), dw.view(), dy.view(), ws.view(0, ws_bytes - 4u), 4u, E, K, kTopk));  // workspace too small
        CHECK(bad(dx.view(2u, uint64_t(4u) * K * 2u), dw.view(), dy.view(), ws.view(), 4u, E, K, kTopk));  // x misaligned
        CHECK(q4_router_wmma_fused_w15_launches_for_test() == c0);
    }
}

// ---------------------------------------------------------------------------------------------------------------------

[[maybe_unused]] void p16w15_test_dflash_actq8() {
    namespace kq = magneto::qwen4::k_dflash_q8;
    std::printf("[p16-w15] DFLASH_FUSE_ACTQ8_W15 (rmsnorm / dyn_conv / dyn_conv_res_norm -> q8) vs unfused + quantize_act_q8_0: 0-bit-diff\n");

    qwen4_dflash_set_fuse_actq8_w15_override_for_test(0);
    CHECK(!q4_dflash_fuse_actq8_w15_enabled());
    qwen4_dflash_set_fuse_actq8_w15_override_for_test(1);
    CHECK(q4_dflash_fuse_actq8_w15_enabled());
    qwen4_dflash_set_fuse_actq8_w15_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15") == nullptr) CHECK(q4_dflash_fuse_actq8_w15_enabled());

    Rng         rg(0x1615B002ULL);
    void* const hs  = gpu.st->native_handle();
    const float eps = 1e-6f;

    constexpr uint32_t kGroupSz = 16u;  // conv_group_size
    constexpr uint32_t Kc       = 2u;   // conv_kernel_size

    // M == 0 is a no-op: no launch, no counter bump.
    {
        const uint64_t c0 = q4_dflash_fuse_actq8_w15_launches_for_test();
        CHECK(kq::launch_dflash_rmsnorm_q8(hs, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 2048u, eps) == 0);
        CHECK(q4_dflash_fuse_actq8_w15_launches_for_test() == c0);
    }

    for (const uint32_t H : {1024u, 2048u}) {
        const uint32_t G = H / kGroupSz, G32 = H / kq::kQ8Group, kp = 2u * Kc * G;
        const auto     nw_b  = uni_bf16(rg, H, 0.5, 1.5);
        auto           d_nw  = dup(nw_b);
        const auto     base_b = rand_bf16(rg, size_t(2u) * Kc * H, 0.7);
        auto           d_base = dup(base_b);

        for (const uint32_t T : {1u, 4u, 8u, 12u, 16u, 17u}) {
            const uint32_t mpad    = kq::q8_pad_rows(T);
            const uint64_t a8_b    = kq::q8_act_bytes(T, H);
            const uint64_t as_b    = kq::q8_act_scale_bytes(T, H);
            const uint64_t row_b   = uint64_t(T) * H * 2u;
            auto           xb      = rand_bf16(rg, size_t(T) * H, 2.0);
            if (T > 1u) std::fill(xb.begin() + H, xb.begin() + 2u * H, uint16_t(0));  // all-zero row -> d == 0 groups
            auto       d_x   = dup(xb);
            auto       d_res = dup(rand_bf16(rg, size_t(T) * H, 1.5));
            auto       d_kp  = dup(rand_bf16(rg, size_t(T) * kp, 0.5));
            const auto tag   = " H=" + std::to_string(H) + " T=" + std::to_string(T);

            DeviceBuffer ref_y = dalloc(row_b), ref_r = dalloc(row_b), ref_a8 = dalloc(a8_b), ref_as = dalloc(as_b);
            DeviceBuffer fus_y = dalloc(row_b), fus_r = dalloc(row_b), fus_a8 = dalloc(a8_b), fus_as = dalloc(as_b);
            const auto   poison = [&]() {
                CHECK_OK(gpu.st->memset_async(fus_a8.view(), 0xA5, a8_b));
                CHECK_OK(gpu.st->memset_async(fus_as.view(), 0xA5, as_b));
                CHECK_OK(gpu.st->memset_async(fus_y.view(), 0xA5, row_b));
                CHECK_OK(gpu.st->memset_async(fus_r.view(), 0xA5, row_b));
            };
            const auto compare = [&](const char* what, const DeviceBuffer& ry, const DeviceBuffer& fy) {
                const auto a = dl<uint16_t>(ry.view(), size_t(T) * H), b = dl<uint16_t>(fy.view(), size_t(T) * H);
                const auto qa = dl<int8_t>(ref_a8.view(), a8_b), qb = dl<int8_t>(fus_a8.view(), a8_b);
                const auto sa = dl<float>(ref_as.view(), as_b / 4u), sb = dl<float>(fus_as.view(), as_b / 4u);
                check_bits((std::string("p16w15 ") + what + " bf16 out" + tag).c_str(), a.data(), b.data(), a.size() * 2u);
                check_bits((std::string("p16w15 ") + what + " q8 a8 (incl. pad rows)" + tag).c_str(), qa.data(), qb.data(),
                           qa.size());
                check_bits((std::string("p16w15 ") + what + " q8 scales (incl. pad rows)" + tag).c_str(), sa.data(), sb.data(),
                           sa.size() * 4u);
            };

            // ---- rmsnorm -> q8 ----
            {
                k_dflash::hip_launch_dflash_rmsnorm(hs, d_x.dev_ptr(), d_nw.dev_ptr(), ref_y.dev_ptr(), T, H, 0u, 0u, 0u, eps);
                CHECK(kq::launch_quantize_act_q8_0(hs, ref_y.dev_ptr(), ref_a8.dev_ptr(), ref_as.dev_ptr(), T, H) == 0);
                poison();
                const uint64_t c0 = q4_dflash_fuse_actq8_w15_launches_for_test();
                CHECK(kq::launch_dflash_rmsnorm_q8(hs, d_x.dev_ptr(), d_nw.dev_ptr(), fus_y.dev_ptr(), fus_a8.dev_ptr(),
                                                   fus_as.dev_ptr(), T, H, eps) == 0);
                CHECK(q4_dflash_fuse_actq8_w15_launches_for_test() == c0 + 1u);
                sync();
                compare("rmsnorm->q8", ref_y, fus_y);
            }
            // ---- dyn_conv (branch 0) -> q8 ----
            {
                k_dflash::hip_launch_dflash_dyn_conv(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), ref_y.dev_ptr(), T, H,
                                                     G, Kc, 0u, T);
                CHECK(kq::launch_quantize_act_q8_0(hs, ref_y.dev_ptr(), ref_a8.dev_ptr(), ref_as.dev_ptr(), T, H) == 0);
                poison();
                const uint64_t c0 = q4_dflash_fuse_actq8_w15_launches_for_test();
                CHECK(kq::launch_dflash_dyn_conv_q8(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), fus_y.dev_ptr(),
                                                    fus_a8.dev_ptr(), fus_as.dev_ptr(), T, H, G, Kc, 0u, T) == 0);
                CHECK(q4_dflash_fuse_actq8_w15_launches_for_test() == c0 + 1u);
                sync();
                compare("dyn_conv->q8", ref_y, fus_y);
                // determinism: a second fused run is bit-identical to the first
                const auto first = dl<int8_t>(fus_a8.view(), a8_b);
                poison();
                CHECK(kq::launch_dflash_dyn_conv_q8(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), fus_y.dev_ptr(),
                                                    fus_a8.dev_ptr(), fus_as.dev_ptr(), T, H, G, Kc, 0u, T) == 0);
                sync();
                const auto second = dl<int8_t>(fus_a8.view(), a8_b);
                check_bits(("p16w15 dyn_conv->q8 deterministic" + tag).c_str(), first.data(), second.data(), first.size());
            }
            // ---- dyn_conv (branch 1) + residual + norm -> q8 (pack_k == 0: the non-last layers of block_body) ----
            {
                DeviceBuffer ref_n = dalloc(row_b), fus_n = dalloc(row_b);
                k_dflash::hip_launch_dflash_dyn_conv_res_norm(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(),
                                                              d_res.dev_ptr(), d_nw.dev_ptr(), ref_r.dev_ptr(),
                                                              ref_n.dev_ptr(), T, H, G, Kc, 1u, T, 0u, eps);
                CHECK(kq::launch_quantize_act_q8_0(hs, ref_n.dev_ptr(), ref_a8.dev_ptr(), ref_as.dev_ptr(), T, H) == 0);
                poison();
                CHECK_OK(gpu.st->memset_async(fus_n.view(), 0xA5, row_b));
                const uint64_t c0 = q4_dflash_fuse_actq8_w15_launches_for_test();
                CHECK(kq::launch_dflash_dyn_conv_res_norm_q8(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(),
                                                             d_res.dev_ptr(), d_nw.dev_ptr(), fus_r.dev_ptr(), fus_n.dev_ptr(),
                                                             fus_a8.dev_ptr(), fus_as.dev_ptr(), T, H, G, Kc, 1u, T, eps) == 0);
                CHECK(q4_dflash_fuse_actq8_w15_launches_for_test() == c0 + 1u);
                sync();
                compare("dyn_conv_res_norm->q8 (norm out)", ref_n, fus_n);
                const auto rr = dl<uint16_t>(ref_r.view(), size_t(T) * H), fr = dl<uint16_t>(fus_r.view(), size_t(T) * H);
                check_bits(("p16w15 dyn_conv_res_norm->q8 residual out" + tag).c_str(), rr.data(), fr.data(), rr.size() * 2u);
            }
            (void)mpad;
            (void)G32;
        }
    }

    // ---- invalid arguments: no launch, no counter bump ----
    {
        const uint32_t H = 2048u, T = 8u, G = H / kGroupSz;
        auto           d_x = dup(rand_bf16(rg, size_t(T) * H, 1.0)), d_nw = dup(uni_bf16(rg, H, 0.5, 1.5));
        auto           d_kp = dup(rand_bf16(rg, size_t(T) * 2u * Kc * G, 0.5)), d_base = dup(rand_bf16(rg, size_t(2u) * Kc * H, 0.7));
        auto           d_y = dalloc(size_t(T) * H * 2u), d_a8 = dalloc(kq::q8_act_bytes(T, H) + 64u),
             d_as = dalloc(kq::q8_act_scale_bytes(T, H));
        const uint64_t c0 = q4_dflash_fuse_actq8_w15_launches_for_test();
        CHECK(kq::launch_dflash_rmsnorm_q8(hs, d_x.dev_ptr(), d_nw.dev_ptr(), d_y.dev_ptr(), d_a8.dev_ptr(), d_as.dev_ptr(), T,
                                           1920u, eps) != 0);  // dim % 512 != 0
        CHECK(kq::launch_dflash_rmsnorm_q8(hs, d_x.dev_ptr(), d_nw.dev_ptr(), d_y.dev_ptr(),
                                           static_cast<uint8_t*>(d_a8.dev_ptr()) + 4, d_as.dev_ptr(), T, H, eps) != 0);  // a8 unaligned
        CHECK(kq::launch_dflash_dyn_conv_q8(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), d_y.dev_ptr(), d_a8.dev_ptr(),
                                            d_as.dev_ptr(), T, 1920u, G, Kc, 0u, T) != 0);
        CHECK(kq::launch_dflash_dyn_conv_q8(hs, static_cast<uint8_t*>(d_x.dev_ptr()) + 2, d_kp.dev_ptr(), d_base.dev_ptr(),
                                            d_y.dev_ptr(), d_a8.dev_ptr(), d_as.dev_ptr(), T, H, G, Kc, 0u, T) != 0);  // x unaligned
        CHECK(kq::launch_dflash_dyn_conv_res_norm_q8(hs, d_x.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), d_x.dev_ptr(),
                                                     d_nw.dev_ptr(), d_y.dev_ptr(), d_y.dev_ptr(), d_a8.dev_ptr(),
                                                     d_as.dev_ptr(), T, 4096u, G, Kc, 1u, T, eps) != 0);  // H > 2048
        CHECK(q4_dflash_fuse_actq8_w15_launches_for_test() == c0);
    }

    // ---- HipGraph: capture rmsnorm -> dyn_conv -> res_norm (all fused) once, replay 2x == eager ----
    {
        const uint32_t H = 2048u, T = 8u, G = H / kGroupSz, kp = 2u * Kc * G;
        const uint64_t a8_b = kq::q8_act_bytes(T, H), as_b = kq::q8_act_scale_bytes(T, H), row_b = uint64_t(T) * H * 2u;
        auto           d_x = dup(rand_bf16(rg, size_t(T) * H, 1.5)), d_res = dup(rand_bf16(rg, size_t(T) * H, 1.5));
        auto           d_nw = dup(uni_bf16(rg, H, 0.5, 1.5)), d_kp = dup(rand_bf16(rg, size_t(T) * kp, 0.5));
        auto           d_base = dup(rand_bf16(rg, size_t(2u) * Kc * H, 0.7));
        auto           n = dalloc(row_b), c = dalloc(row_b), r = dalloc(row_b), o = dalloc(row_b);
        auto           a8 = dalloc(a8_b), as = dalloc(as_b);
        const auto     enqueue = [&](void* stream) {
            CHECK(kq::launch_dflash_rmsnorm_q8(stream, d_x.dev_ptr(), d_nw.dev_ptr(), n.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), T,
                                               H, eps) == 0);
            CHECK(kq::launch_dflash_dyn_conv_q8(stream, n.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), c.dev_ptr(), a8.dev_ptr(),
                                                as.dev_ptr(), T, H, G, Kc, 0u, T) == 0);
            CHECK(kq::launch_dflash_dyn_conv_res_norm_q8(stream, c.dev_ptr(), d_kp.dev_ptr(), d_base.dev_ptr(), d_res.dev_ptr(),
                                                         d_nw.dev_ptr(), r.dev_ptr(), o.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), T,
                                                         H, G, Kc, 1u, T, eps) == 0);
        };
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(gpu.st->native_handle());
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                const auto nx = rand_bf16(rg, size_t(T) * H, 1.5);
                upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto go = dl<uint16_t>(o.view(), size_t(T) * H), gr = dl<uint16_t>(r.view(), size_t(T) * H);
                const auto ga = dl<int8_t>(a8.view(), a8_b);
                const auto gs = dl<float>(as.view(), as_b / 4u);
                enqueue(gpu.st->native_handle());  // eager on the same inputs
                sync();
                const auto eo = dl<uint16_t>(o.view(), size_t(T) * H), er = dl<uint16_t>(r.view(), size_t(T) * H);
                const auto ea = dl<int8_t>(a8.view(), a8_b);
                const auto es = dl<float>(as.view(), as_b / 4u);
                const auto rt = " replay " + std::to_string(rep);
                check_bits(("p16w15 dflash graph norm out vs eager" + rt).c_str(), go.data(), eo.data(), go.size() * 2u);
                check_bits(("p16w15 dflash graph residual vs eager" + rt).c_str(), gr.data(), er.data(), gr.size() * 2u);
                check_bits(("p16w15 dflash graph a8 vs eager" + rt).c_str(), ga.data(), ea.data(), ga.size());
                check_bits(("p16w15 dflash graph a8 scales vs eager" + rt).c_str(), gs.data(), es.data(), gs.size() * 4u);
            }
        }
    }
}

[[maybe_unused]] void p16w15_router_df_test() {
    struct OverrideGuard {
        ~OverrideGuard() {
            q4_router_set_wmma_fused_w15_override_for_test(-1);
            qwen4_dflash_set_fuse_actq8_w15_override_for_test(-1);
        }
    } guard;
    p16w15_test_router();
    p16w15_test_dflash_actq8();
}
