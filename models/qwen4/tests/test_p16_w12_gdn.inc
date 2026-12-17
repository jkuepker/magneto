// [P16-W12] GDN Wave 12 tests (included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp, after test_p15_w3.inc).
//   A. MAGNETO_Q4_GDN_SCAN_W12 (k_gdn_chunk_scan_w12, FAST_PREFILL=4 + W7 + W8 scan): knob / override / default-on; o and
//      every sequence's S bit-identical vs SCAN_W12=0 (k_gdn_chunk_scan<6u, true, true>) at T = 64 .. 1024, ragged batches,
//      fresh (sin = -1) and carried states, default and explicit sub-chunking (carry), nv = 16 / 32; deterministic; finite;
//      workspace tail guard intact; vs the exact recurrent step o rel_l2 < 1.2e-3, S rel_l2 < 2e-4.
//   B. MAGNETO_Q4_GDN_STEP_W12 (k_gdn_fused_mt_step<kVec8, kMaxT = 1 / 4 / 8 / 16>): knob / override / default-on; conv
//      records, recurrent records and o bit-identical vs STEP_W12=0 and vs launch_gdn_conv_qk_beta_g +
//      launch_gdn_recurrent_step for T = 1 .. 16, multi-sequence, in-place, fresh, nk / nv = 8 / 16 and 16 / 32, the
//      !vec8 path (conv record stride % 16 != 0; W12 on vs off), HipGraph capture + 2 replays (T = 4, 8); rows_exact:
//      R in {1, 4, 8} single-token sequences in one batch == each row run alone (T = 1) bit for bit.
//   C. MAGNETO_Q4_GDN_STEP_W12 on k_gdn_conv_qk_norm_prefill<kPipe> (FUSE_PREFILL_CONV_QK=1, T >= 64): q / k / v / beta /
//      g and every conv record bit-identical vs STEP_W12=0.

// The test hooks below are external functions of magneto::qwen4 (not in the project header): close the including TU's
// anonymous namespace, declare them, reopen it (same unnamed namespace). Redeclarations of test_p15_w3.inc's are harmless.
} // namespace
namespace magneto::qwen4 {
void gdn_set_fuse_prefill_conv_qk_override_for_test(int mode);  // qwen4_gdn.hip: MAGNETO_Q4_GDN_FUSE_PREFILL_CONV_QK
void gdn_wmma_set_w7_opt_override_for_test(int mode);           // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W7_OPT
void qwen4_gdn_set_w8_opt_override_for_test(int mode);          // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W8_OPT
void qwen4_gdn_set_w9_prep_override_for_test(int mode);         // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W9_PREP
void qwen4_gdn_set_w10_prep_override_for_test(int mode);        // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W10_PREP
} // namespace magneto::qwen4
namespace {

template <class V>
bool p16w12_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

// ------------------------------------------------------------------------------------------------ A. SCAN_W12
[[maybe_unused]] void p16w12_scan_w12() {
    std::printf("[p16-w12] GDN SCAN_W12=1 (k_gdn_chunk_scan_w12) vs =0 (scan<6, true, true>): 0-bit-diff o / S\n");
    gdn_set_scan_w12_override_for_test(0);
    CHECK(!q4_gdn_scan_w12_enabled());
    gdn_set_scan_w12_override_for_test(1);
    CHECK(q4_gdn_scan_w12_enabled());
    gdn_set_scan_w12_override_for_test(-1);
    const bool env_unset = std::getenv("MAGNETO_Q4_GDN_SCAN_W12") == nullptr;
    if (env_unset) CHECK(!q4_gdn_scan_w12_enabled());

    Rng r(0x16D12ULL);
    constexpr size_t   kIn     = 2;  // input state records 0, 1 (never written)
    constexpr size_t   kMaxSeq = 3;
    constexpr uint64_t kGuard  = 4096;
    struct Case {
        const char*          tag;
        uint32_t             nk, nv;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        int                  sub;  // subchunk override (-1 = env / default 512)
        bool                 ref;  // also compare vs the exact recurrent step
    };
    const std::vector<Case> cases = {
        {"T=64", 8u, 16u, {0, 64}, {0}, -1, true},
        {"T=65 fresh", 8u, 16u, {0, 65}, {-1}, -1, true},
        {"T=192", 8u, 16u, {0, 192}, {1}, -1, false},
        {"T=257", 8u, 16u, {0, 257}, {0}, -1, true},
        {"T=512", 8u, 16u, {0, 512}, {0}, -1, false},
        {"T=1024 (sub 512)", 8u, 16u, {0, 1024}, {0}, -1, true},
        {"T=1024 sub=0", 8u, 16u, {0, 1024}, {1}, 0, false},
        {"T=640 sub=256", 8u, 16u, {0, 640}, {0}, 256, true},
        {"ragged {65,127,320}", 8u, 16u, {0, 65, 192, 512}, {0, -1, 1}, -1, true},
        {"nv=32 T=257", 16u, 32u, {0, 257}, {0}, -1, true},
        {"nv=32 ragged {64,129}", 16u, 32u, {0, 64, 193}, {-1, 1}, -1, false},
    };
    for (const auto& tc : cases) {
        GdnDims d;
        d.num_k_heads = tc.nk;
        d.num_v_heads = tc.nv;
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
        auto           dstate = dalloc((kIn + 2u * kMaxSeq) * rec);
        const SlotStateView sv{dstate.view(), rec};
        for (size_t i = 0; i < kIn; ++i) {
            std::vector<float> init(SZ);
            for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
            upload_bytes(dstate.view(i * rec, rec), init.data(), rec);
        }
        const size_t T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        const GdnIn  in = gdn_gen(r, T, d);
        const GdnDev dv = gdn_upload(in);
        auto make = [&](size_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(rec0 + s);
            return make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto           b_ref = make(kIn), b_chk = make(kIn + kMaxSeq);
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto           o_ref = dalloc(T * orow), o_chk = dalloc(T * orow);
        std::vector<float>              f_ref;
        std::vector<std::vector<float>> s_ref(ns);
        if (tc.ref) {
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, b_ref, d, dv, 0, T, sv, o_ref, 0));
            sync();
            const auto ob = dl<uint16_t>(o_ref.view(), T * ROW);
            f_ref.resize(ob.size());
            for (size_t i = 0; i < ob.size(); ++i) f_ref[i] = b2f(ob[i]);
            for (size_t s = 0; s < ns; ++s) s_ref[s] = dl<float>(dstate.view((kIn + s) * rec, rec), SZ);
        }
        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws  = dalloc(wsb + kGuard, false);
        struct Res {
            std::vector<uint16_t>           o;
            std::vector<std::vector<float>> s;
            bool                            guard_ok = true;
        };
        auto run_mode = [&](int w12) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb + kGuard));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuard), 0xA5, kGuard));
            CHECK_OK(gpu.st->memset_async(o_chk.view(), 0xFF, T * orow));
            gdn_wmma_set_fast_prefill_override_for_test(4);
            gdn_wmma_set_w7_opt_override_for_test(1);
            qwen4_gdn_set_w8_opt_override_for_test(2);
            qwen4_gdn_set_w9_prep_override_for_test(0);
            qwen4_gdn_set_w10_prep_override_for_test(1);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            gdn_set_scan_w12_override_for_test(w12);
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b_chk.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                dv.g.view(0, T * brow), sv, o_chk.view(0, T * orow), ws.view(0, wsb)));
            sync();
            gdn_set_scan_w12_override_for_test(-1);
            std::vector<uint8_t> guard(kGuard);
            download_bytes(ws.view(wsb, kGuard), guard.data(), kGuard);
            Res res;
            res.guard_ok = std::all_of(guard.begin(), guard.end(), [](uint8_t b) { return b == 0xA5u; });
            res.o        = dl<uint16_t>(o_chk.view(), T * ROW);
            res.s.resize(ns);
            for (size_t s = 0; s < ns; ++s) res.s[s] = dl<float>(dstate.view((kIn + kMaxSeq + s) * rec, rec), SZ);
            return res;
        };
        const Res off = run_mode(0);
        const Res on  = run_mode(1);
        const Res on2 = run_mode(1);
        const Res def = run_mode(-1);

        bool   eq_o = p16w12_same(on.o, off.o), eq_s = true, determ = p16w12_same(on.o, on2.o);
        bool   def_eq = p16w12_same(def.o, on.o);
        size_t nonfinite = 0;
        std::vector<float> f_on(on.o.size());
        for (size_t i = 0; i < on.o.size(); ++i) {
            f_on[i] = b2f(on.o[i]);
            nonfinite += std::isfinite(f_on[i]) ? 0u : 1u;
        }
        double rs = 0.0;
        for (size_t s = 0; s < ns; ++s) {
            eq_s   = eq_s && p16w12_same(on.s[s], off.s[s]);
            determ = determ && p16w12_same(on.s[s], on2.s[s]);
            def_eq = def_eq && p16w12_same(def.s[s], on.s[s]);
            for (const float x : on.s[s]) nonfinite += std::isfinite(x) ? 0u : 1u;
            if (tc.ref) rs = std::max(rs, rel_l2(on.s[s].data(), s_ref[s].data(), SZ));
        }
        if (!env_unset) def_eq = true;  // the env may select either kernel
        const bool guards = off.guard_ok && on.guard_ok && on2.guard_ok && def.guard_ok;
        const double ro   = tc.ref ? rel_l2(f_on.data(), f_ref.data(), f_ref.size()) : 0.0;
        const bool   pass = eq_o && eq_s && determ && def_eq && nonfinite == 0u && guards &&
                          (!tc.ref || (ro < 1.2e-3 && rs < 2e-4));
        std::printf("  %s %-24s W12 vs scan<6,t,t>: o=%s S=%s | det=%s def=%s | rec o=%.3e S=%.3e | guard=%s\n",
                    pass ? "ok  " : "FAIL", tc.tag, eq_o ? "bit-eq" : "DIFF", eq_s ? "bit-eq" : "DIFF",
                    determ ? "bit-eq" : "DIFF", def_eq ? "bit-eq" : "DIFF", ro, rs, guards ? "ok" : "OVERRUN");
        CHECK(eq_o);
        CHECK(eq_s);
        CHECK(determ);
        CHECK(def_eq);
        CHECK(nonfinite == 0u);
        CHECK(guards);
        if (tc.ref) {
            CHECK(ro < 1.2e-3);
            CHECK(rs < 2e-4);
        }
    }
}

// ------------------------------------------------------------------------------------------------ B. STEP_W12 (fused mt step)
struct P16W12StepOut {
    std::vector<uint16_t> conv, o;
    std::vector<float>    st;
};

[[maybe_unused]] void p16w12_step_w12() {
    std::printf("[p16-w12] GDN STEP_W12=1 (k_gdn_fused_mt_step<kVec8, kMaxT>) vs =0 / separate launches: 0-bit-diff\n");
    gdn_set_step_w12_override_for_test(0);
    CHECK(!q4_gdn_step_w12_enabled());
    gdn_set_step_w12_override_for_test(1);
    CHECK(q4_gdn_step_w12_enabled());
    gdn_set_step_w12_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_STEP_W12") == nullptr) CHECK(q4_gdn_step_w12_enabled());

    Rng rg(0x16D13ULL);
    struct Cfg {
        std::vector<int32_t> lens;       // tokens per sequence
        bool                 inplace;    // seq_state_in == tok_state_out == the sequence's own record
        bool                 unaligned;  // conv record stride % 16 != 0 -> kVec8 = false (W12 on vs off only)
    };
    const std::vector<Cfg> cfgs = {
        {{1}, false, false},          {{2}, false, false},       {{3}, false, false},     {{4}, false, false},
        {{5}, false, false},          {{8}, false, false},       {{1, 2, 3, 2}, false, false},
        {{1, 3, 4}, false, false},    {{4}, true, false},        {{8}, true, false},      {{1, 1, 1, 1}, true, false},
        {{9}, false, false},          {{16}, true, false},       {{1}, false, true},      {{3}, false, true},
        {{1, 2, 3, 2}, false, true},
    };
    struct Dims {
        uint32_t nk, nv;
    };
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}}) {
        GdnDims d;
        d.num_k_heads = dd.nk;
        d.num_v_heads = dd.nv;
        const uint32_t nv    = dd.nv;
        const uint32_t C     = d.conv_channels();
        const uint64_t rec_f = uint64_t(nv) * 128u * 128u;                         // F32 per recurrent record
        const uint64_t crec  = q4_align256(uint64_t(kQ4GdnConvHistory) * C * 2u);  // conv record bytes (aligned)
        const auto     cw    = rand_bf16(rg, size_t(C) * kQ4GdnConvK, 0.5);
        const auto     A_log = uni_bf16(rg, nv, -1.0, 1.5);
        const auto     dtb   = uni_bf16(rg, nv, -1.0, 1.0);
        auto           dcw = dup(cw), dA = dup(A_log), ddt = dup(dtb);

        for (const auto& c : cfgs) {
            const uint32_t       S = uint32_t(c.lens.size());
            std::vector<int32_t> cu(S + 1u, 0), sin(S);
            for (uint32_t s = 0; s < S; ++s) cu[s + 1u] = cu[s] + c.lens[s];
            const uint32_t       T = uint32_t(cu[S]), R = S + T;
            std::vector<int32_t> sout(T), pos(T), slot(T, 0);
            for (uint32_t s = 0; s < S; ++s) {
                sin[s] = (s == 0u && !c.inplace) ? -1 : int32_t(s);  // sequence 0 starts from zero history / state
                for (int32_t t = cu[s]; t < cu[s + 1u]; ++t) sout[uint32_t(t)] = c.inplace ? int32_t(s) : int32_t(S) + t;
            }
            for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(t);
            auto b = make_batch(cu, sin, sout, pos, slot);
            CHECK(gdn_fused_mt_step_supported(b.b, d));
            const uint64_t     cstride = crec + (c.unaligned ? 4u : 0u);
            const auto         conv0   = rand_bf16(rg, size_t(R) * (cstride / 2u), 1.0);
            std::vector<float> st0(size_t(R) * rec_f, 0.0f);
            for (size_t i = 0; i < size_t(S) * rec_f; ++i) st0[i] = static_cast<float>(rg.gauss() * 0.1);

            // mode 0: launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step; 1: fused (FUSE_CONV_MT=1) with STEP_W12 = step.
            const auto run = [&](int mode, int step, const DeviceBuffer& dqkv, const DeviceBuffer& da,
                                 const DeviceBuffer& db) {
                P16W12StepOut o;
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                const SlotStateView csv{cv.view(), cstride}, ssv{sv.view(), rec_f * 4u};
                if (mode == 0) {
                    auto q = dalloc(size_t(T) * d.v_dim() * 4u), k = dalloc(size_t(T) * d.v_dim() * 4u);
                    auto v = dalloc(size_t(T) * d.v_dim() * 4u), be = dalloc(size_t(T) * nv * 4u);
                    auto g = dalloc(size_t(T) * nv * 4u);
                    CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                       dA.view(), ddt.view(), csv, q.view(), k.view(), v.view(),
                                                       be.view(), g.view(), ws.view()));
                    CHECK_OK(launch_gdn_recurrent_step(*gpu.st, b.b, d, q.view(), k.view(), v.view(), be.view(),
                                                       g.view(), ssv, oo.view()));
                    sync();  // q / k / v / beta / g die with this scope
                } else {
                    gdn_set_fuse_conv_mt_override_for_test(1);
                    gdn_set_step_w12_override_for_test(step);
                    CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                      dA.view(), ddt.view(), csv, ssv, oo.view(), ws.view()));
                    gdn_set_step_w12_override_for_test(-1);
                    gdn_set_fuse_conv_mt_override_for_test(-1);
                }
                sync();
                o.conv = dl<uint16_t>(cv.view(), conv0.size());
                o.st   = dl<float>(sv.view(), st0.size());
                o.o    = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                return o;
            };
            const auto same = [&](const std::string& tg, const P16W12StepOut& a, const P16W12StepOut& e) {
                check_bits(("p16-w12 step conv records" + tg).c_str(), a.conv.data(), e.conv.data(), a.conv.size() * 2u);
                check_bits(("p16-w12 step state records" + tg).c_str(), a.st.data(), e.st.data(), a.st.size() * 4u);
                check_bits(("p16-w12 step o" + tg).c_str(), a.o.data(), e.o.data(), a.o.size() * 2u);
            };

            auto dqkv = dup(rand_bf16(rg, size_t(T) * C, 1.0));
            auto da   = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
            auto db   = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
            const std::string tg = " nk=" + std::to_string(dd.nk) + " nv=" + std::to_string(nv) + " T=" +
                                   std::to_string(T) + " seqs=" + std::to_string(S) + (c.inplace ? " in-place" : "") +
                                   (c.unaligned ? " !vec8" : "");
            const P16W12StepOut on = run(1, 1, dqkv, da, db);
            same(tg + " W12=1 vs W12=0", on, run(1, 0, dqkv, da, db));
            if (!c.unaligned) same(tg + " W12=1 vs separate", on, run(0, 0, dqkv, da, db));

            // HipGraph: capture the fused W12 launch once, replay twice with fresh qkv / a / b and reset records.
            if (dd.nk == 8u && !c.unaligned && !c.inplace && S == 1u && (T == 4u || T == 8u)) {
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                auto gq = dup(rand_bf16(rg, size_t(T) * C, 1.0)), ga = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
                auto gb = dup(rand_bf16(rg, size_t(T) * nv, 1.0));
                const SlotStateView           csv{cv.view(), cstride}, ssv{sv.view(), rec_f * 4u};
                std::unique_ptr<HipGraphExec> exec;
                gdn_set_fuse_conv_mt_override_for_test(1);
                gdn_set_step_w12_override_for_test(1);
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b.b, d, gq.view(), ga.view(), gb.view(), dcw.view(), dA.view(),
                                                  ddt.view(), csv, ssv, oo.view(), ws.view()));
                CHECK_OK(gpu.st->end_capture(&exec));
                gdn_set_step_w12_override_for_test(-1);
                gdn_set_fuse_conv_mt_override_for_test(-1);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        const auto nq_ = rand_bf16(rg, size_t(T) * C, 1.0);
                        const auto na_ = rand_bf16(rg, size_t(T) * nv, 1.0), nb_ = rand_bf16(rg, size_t(T) * nv, 1.0);
                        upload_bytes(gq.view(), nq_.data(), nq_.size() * 2u);
                        upload_bytes(ga.view(), na_.data(), na_.size() * 2u);
                        upload_bytes(gb.view(), nb_.data(), nb_.size() * 2u);
                        upload_bytes(cv.view(), conv0.data(), conv0.size() * 2u);
                        upload_bytes(sv.view(), st0.data(), st0.size() * 4u);
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        P16W12StepOut g;
                        g.conv = dl<uint16_t>(cv.view(), conv0.size());
                        g.st   = dl<float>(sv.view(), st0.size());
                        g.o    = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                        auto eq = dup(nq_), ea = dup(na_), eb = dup(nb_);
                        same(tg + " graph replay " + std::to_string(rep) + " vs eager separate", g, run(0, 0, eq, ea, eb));
                    }
                }
            }
        }

        // rows_exact: R independent single-token sequences in ONE batch (kMaxT = 1 / 4 / 8) == each row alone (kMaxT = 1).
        for (const uint32_t R : {1u, 4u, 8u}) {
            std::vector<int32_t> cu(R + 1u), sin(R), sout(R);
            for (uint32_t j = 0; j <= R; ++j) cu[j] = int32_t(j);
            for (uint32_t j = 0; j < R; ++j) {
                sin[j]  = (j % 3u == 2u) ? -1 : int32_t(j);  // mix carried and fresh records
                sout[j] = int32_t(R + j);
            }
            const uint32_t     NR    = 2u * R;
            const auto         conv0 = rand_bf16(rg, size_t(NR) * (crec / 2u), 1.0);
            std::vector<float> st0(size_t(NR) * rec_f, 0.0f);
            for (size_t i = 0; i < size_t(R) * rec_f; ++i) st0[i] = static_cast<float>(rg.gauss() * 0.1);
            const auto qkv = rand_bf16(rg, size_t(R) * C, 1.0), av = rand_bf16(rg, size_t(R) * nv, 1.0),
                       bv  = rand_bf16(rg, size_t(R) * nv, 1.0);
            auto dqkv = dup(qkv), da = dup(av), db = dup(bv);

            // Runs the fused W12 step on `rows` tokens starting at token row0 (one single-token sequence per token).
            const auto run_rows = [&](uint32_t row0, uint32_t rows) {
                std::vector<int32_t> c2(rows + 1u), s2(rows), o2(rows);
                for (uint32_t j = 0; j <= rows; ++j) c2[j] = int32_t(j);
                for (uint32_t j = 0; j < rows; ++j) {
                    s2[j] = sin[row0 + j];
                    o2[j] = sout[row0 + j];
                }
                auto bb = make_batch(c2, s2, o2, std::vector<int32_t>(rows, 0), std::vector<int32_t>(rows, 0));
                auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(rows, d));
                auto oo = dalloc(size_t(rows) * d.v_dim() * 2u);
                const SlotStateView csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                gdn_set_fuse_conv_mt_override_for_test(1);
                gdn_set_step_w12_override_for_test(1);
                CHECK_OK(launch_gdn_fused_mt_step(
                    *gpu.st, bb.b, d, dqkv.view(uint64_t(row0) * C * 2u, uint64_t(rows) * C * 2u),
                    da.view(uint64_t(row0) * nv * 2u, uint64_t(rows) * nv * 2u),
                    db.view(uint64_t(row0) * nv * 2u, uint64_t(rows) * nv * 2u), dcw.view(), dA.view(), ddt.view(), csv,
                    ssv, oo.view(), ws.view()));
                gdn_set_step_w12_override_for_test(-1);
                gdn_set_fuse_conv_mt_override_for_test(-1);
                sync();
                P16W12StepOut o;
                o.conv = dl<uint16_t>(cv.view(), conv0.size());
                o.st   = dl<float>(sv.view(), st0.size());
                o.o    = dl<uint16_t>(oo.view(), size_t(rows) * d.v_dim());
                return o;
            };
            const P16W12StepOut all = run_rows(0u, R);
            bool                ok  = true;
            for (uint32_t j = 0; j < R; ++j) {
                const P16W12StepOut one = run_rows(j, 1u);
                const size_t        rec = R + j, ce = crec / 2u, oe = d.v_dim();
                ok = ok && std::memcmp(all.o.data() + size_t(j) * oe, one.o.data(), oe * 2u) == 0;
                ok = ok && std::memcmp(all.conv.data() + rec * ce, one.conv.data() + rec * ce, ce * 2u) == 0;
                ok = ok && std::memcmp(all.st.data() + rec * rec_f, one.st.data() + rec * rec_f, rec_f * 4u) == 0;
            }
            std::printf("  %s rows_exact nk=%u nv=%u R=%u single-token seqs: batch row == row alone (T=1)\n",
                        ok ? "ok  " : "FAIL", dd.nk, nv, R);
            CHECK(ok);
        }
    }
}

// ------------------------------------------------------------------------------------------------ C. STEP_W12 (prefill conv)
[[maybe_unused]] void p16w12_conv_prefill() {
    std::printf("[p16-w12] GDN STEP_W12=1 (k_gdn_conv_qk_norm_prefill<true>) vs =0 (<false>): 0-bit-diff\n");
    Rng            r(0x16D14ULL);
    const GdnDims  d{};
    const size_t   C = d.conv_channels(), nv = d.num_v_heads, HD = d.head_dim;
    const auto     cw = uni_bf16(r, C * 4, -0.5, 0.5), Alog = uni_bf16(r, nv, -1.0, 1.0), dtb = uni_bf16(r, nv, -1.0, 1.0);
    auto           dcw = dup(cw), dAlog = dup(Alog), ddtb = dup(dtb);
    const uint64_t stride = static_cast<uint64_t>(kQ4GdnConvHistory) * C * 2;
    constexpr int32_t kNumSlots = 6;

    struct Case {
        std::vector<int32_t> lens;
        std::vector<int32_t> sin_slot;  // -1 or a slot; sequence s writes its LAST token's record into slot s
    };
    const std::vector<Case> cases = {
        {{64}, {-1}},
        {{65}, {0}},
        {{193}, {3}},
        {{2, 63, 128}, {0, -1, 2}},  // cu {0, 2, 65, 193}
        {{100, 100, 57}, {-1, 1, -1}},
    };
    for (const auto& cs : cases) {
        std::vector<int32_t> cu = {0}, sin, sout;
        int32_t              T = 0;
        for (size_t s = 0; s < cs.lens.size(); ++s) {
            T += cs.lens[s];
            cu.push_back(T);
            sin.push_back(cs.sin_slot[s]);
            for (int32_t i = 0; i < cs.lens[s]; ++i) sout.push_back(i + 1 == cs.lens[s] ? static_cast<int32_t>(s) : -1);
        }
        if (T >= 100) sout[40] = 4;  // an intermediate record inside the first sequence (slot 4)

        const auto init_state = rand_bf16(r, size_t(kNumSlots) * (stride / 2), 1.0);
        const auto raw = rand_bf16(r, size_t(T) * C, 1.0), araw = rand_bf16(r, size_t(T) * nv, 1.5),
                   braw = rand_bf16(r, size_t(T) * nv, 1.5);
        auto draw = dup(raw), da = dup(araw), db = dup(braw);
        auto bt   = make_batch(cu, sin, sout, iota_i(size_t(T)), std::vector<int32_t>(size_t(T), 0));

        struct Out {
            std::vector<float>    q, k, v, beta, g;
            std::vector<uint16_t> state;
        };
        auto run = [&](int step) {
            auto                st = dup(init_state);
            const SlotStateView sv{st.view(), stride};
            auto q = dalloc(size_t(T) * nv * HD * 4), k = dalloc(size_t(T) * nv * HD * 4),
                 v = dalloc(size_t(T) * nv * HD * 4), be = dalloc(size_t(T) * nv * 4), g = dalloc(size_t(T) * nv * 4);
            auto ws = dalloc(gdn_conv_workspace_bytes(static_cast<uint32_t>(T), d));
            gdn_set_fuse_prefill_conv_qk_override_for_test(1);
            gdn_set_step_w12_override_for_test(step);
            CHECK_OK(launch_gdn_conv_qk_beta_g(*gpu.st, bt.b, d, draw.view(), da.view(), db.view(), dcw.view(),
                                               dAlog.view(), ddtb.view(), sv, q.view(), k.view(), v.view(), be.view(),
                                               g.view(), ws.view()));
            sync();
            gdn_set_step_w12_override_for_test(-1);
            gdn_set_fuse_prefill_conv_qk_override_for_test(-1);
            Out o;
            o.q     = dl<float>(q.view(), size_t(T) * nv * HD);
            o.k     = dl<float>(k.view(), size_t(T) * nv * HD);
            o.v     = dl<float>(v.view(), size_t(T) * nv * HD);
            o.beta  = dl<float>(be.view(), size_t(T) * nv);
            o.g     = dl<float>(g.view(), size_t(T) * nv);
            o.state = dl<uint16_t>(st.view(), size_t(kNumSlots) * (stride / 2));
            return o;
        };
        const Out base = run(0);
        const Out pipe = run(1);
        const std::string tag = "T=" + std::to_string(T) + " ns=" + std::to_string(cs.lens.size());
        const bool eq_q = p16w12_same(pipe.q, base.q), eq_k = p16w12_same(pipe.k, base.k),
                   eq_v = p16w12_same(pipe.v, base.v), eq_b = p16w12_same(pipe.beta, base.beta),
                   eq_g = p16w12_same(pipe.g, base.g), eq_s = p16w12_same(pipe.state, base.state);
        std::printf("  %s %-18s q=%s k=%s v=%s beta=%s g=%s conv_state=%s\n",
                    (eq_q && eq_k && eq_v && eq_b && eq_g && eq_s) ? "ok  " : "FAIL", tag.c_str(), eq_q ? "eq" : "DIFF",
                    eq_k ? "eq" : "DIFF", eq_v ? "eq" : "DIFF", eq_b ? "eq" : "DIFF", eq_g ? "eq" : "DIFF",
                    eq_s ? "eq" : "DIFF");
        CHECK(eq_q);
        CHECK(eq_k);
        CHECK(eq_v);
        CHECK(eq_b);
        CHECK(eq_g);
        CHECK(eq_s);
    }
}

[[maybe_unused]] void test_p16_w12_gdn() {
    // RAII: every GDN override goes back to env / default on ANY exit path of this function.
    struct OverrideGuard {
        ~OverrideGuard() {
            gdn_set_scan_w12_override_for_test(-1);
            gdn_set_step_w12_override_for_test(-1);
            gdn_wmma_set_fast_prefill_override_for_test(-1);
            gdn_wmma_set_w7_opt_override_for_test(-1);
            qwen4_gdn_set_w8_opt_override_for_test(-1);
            qwen4_gdn_set_w9_prep_override_for_test(-1);
            qwen4_gdn_set_w10_prep_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
            gdn_set_fuse_conv_mt_override_for_test(-1);
            gdn_set_fuse_prefill_conv_qk_override_for_test(-1);
        }
    } override_guard;
    p16w12_scan_w12();
    p16w12_step_w12();
    p16w12_conv_prefill();
}
