// [P16-W12] MAGNETO_Q4_GQA_W12: k_gqa_sparse_wmma_grouped_w12 (0-bit-identical to the 7b grouped sparse QSA kernel) and
// k_qsa_score_w12 (32-token x 64-group WMMA QSA score tiles for prefill T >= 16).
// Included inside test_qwen4_kernels_gpu.cpp's anonymous namespace (after test_p15_w3.inc): close it, declare the two
// external test hooks in magneto::qwen4, reopen it.
} // namespace
namespace magneto::qwen4 {
void gqa_wmma_set_w12_override_for_test(int mode);  // qwen4_gqa_wmma.hip: -1 env / default (on), 0 = 7b, >0 = W12
void qsa_set_w12_override_for_test(int mode);       // qwen4_gqa_qsa.hip:  -1 env / default (on), 0 = score_opt, >0 = W12
} // namespace magneto::qwen4
namespace {

[[maybe_unused]] void test_p16_w12_gqa() {
    std::printf("[p16-w12] GQA W12 grouped sparse QSA (0-bit vs 7b) + QSA k_qsa_score_w12\n");
    struct Reset {
        ~Reset() {
            gqa_wmma_set_w12_override_for_test(-1);
            qsa_set_w12_override_for_test(-1);
            qwen4_gqa_set_w10_override_for_test(-1);
            gqa_wmma_set_7b_opt_override_for_test(-1);
            gqa_wmma_set_w5_opt_override_for_test(-1);
            gqa_wmma_set_9c_sq_lds_override_for_test(-1);
            gqa_wmma_set_9d_qcache_override_for_test(-1);
            qsa_set_7b_opt_override_for_test(-1);
        }
    } reset_guard;

    const char* const kEnv[] = {"MAGNETO_Q4_GQA_W12",     "MAGNETO_Q4_GQA_W10",    "MAGNETO_Q4_GQA_W5_OPT",
                                "MAGNETO_Q4_QSA_7B_OPT",  "MAGNETO_Q4_QSA_SQ_LDS", "MAGNETO_Q4_QSA_Q_CACHE",
                                "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnv) env_unset = env_unset && std::getenv(e) == nullptr;

    Rng r(0x16C12ULL);
    const GqaDims gd{};
    const size_t  nq = gd.num_q_heads, nkv = gd.num_kv_heads, HD = gd.head_dim;
    const size_t  stride = kSelStride;

    // w12 >= 0: pin the 7b dispatch (W5 / W10 / 9c / 9d off) so only the W12 override picks w12 vs legacy 7b.
    // w12 < 0 : every override at -1 (production env / default dispatch).
    auto set_gqa = [](int w12) {
        const bool pin = w12 >= 0;
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(w12);
    };
    auto run_gqa = [&](int w12, const Q4Batch& b, const PagedKvView& kv, const DeviceView& q, const DeviceView& g,
                       const DeviceView& sel, const DeviceView& cnt) {
        const size_t T = b.num_tokens;
        auto out = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        set_gqa(w12);
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(),
                                            false));
        sync();
        set_gqa(-1);
        return dl<uint16_t>(out.view(), T * nq * HD);
    };
    auto all_finite = [](const std::vector<uint16_t>& v) {
        size_t bad = 0;
        for (double f : dec(v)) bad += std::isfinite(f) ? 0u : 1u;
        return bad == 0u;
    };
    // Sorted unique sparse list for query position p: aligned 16 / 8 / 4-key runs + singletons per 128-key block,
    // then the causal boundary keys [p - 7, p].
    auto sparse_list = [](int32_t p, int32_t shift) {
        std::vector<int32_t> lst;
        for (int32_t base = shift; base + 128 <= p - 8; base += 128) {
            for (int32_t d = 0; d < 16; ++d) lst.push_back(base + d);
            for (int32_t d = 32; d < 40; ++d) lst.push_back(base + d);
            for (int32_t d = 56; d < 60; ++d) lst.push_back(base + d);
            lst.push_back(base + 70);
            lst.push_back(base + 93);
        }
        for (int32_t k = std::max(0, p - 7); k <= p; ++k) lst.push_back(k);
        return lst;
    };

    // ================= Part 1a: dense S <= 2051 (exact [0..pos] lists), page_tokens 256 and 16 =================
    for (const uint32_t pt : {256u, 16u}) {
        const std::vector<int32_t> cu = {0, 19, 57};
        const size_t T = 57;
        std::vector<int32_t> pos(T), slot(T), cnt(T), sel(T * stride, 0x7FFFFFFF);
        for (size_t t = 0; t < T; ++t) {
            const bool s0 = t < 19u;
            pos[t]  = s0 ? int32_t(2000 + t) : int32_t(2013 + (t - 19u));  // seq 1 ends at pos 2050 (cnt 2051)
            slot[t] = s0 ? 0 : 1;
            cnt[t]  = pos[t] + 1;
            for (int32_t j = 0; j <= pos[t]; ++j) sel[t * stride + size_t(j)] = j;
        }
        const uint32_t max_pages = (2051u + pt - 1u) / pt + 1u;
        const size_t   kn        = size_t(2) * max_pages * pt * nkv * 256u;
        const auto     kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        auto kv = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv), pt);
        const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
        auto b  = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
        auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
        const auto v12 = run_gqa(1, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        const auto v7  = run_gqa(0, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        const auto vd  = run_gqa(-1, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        auto ddense = dalloc(T * nq * HD * 2u), dref = dalloc(T * nq * HD * 2u);
        auto dws    = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, ddense.view(), dws.view(),
                                            false));
        CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                dcnt.view(), uint32_t(stride), dref.view()));
        sync();
        const auto vde = dl<uint16_t>(ddense.view(), T * nq * HD), vr = dl<uint16_t>(dref.view(), T * nq * HD);
        const std::string tag = " (S<=2051 page_tokens=" + std::to_string(pt) + ")";
        CHECK(all_finite(v12));
        check_bits(("p16-w12 gqa W12=1 vs W12=0 (7b)" + tag).c_str(), v12.data(), v7.data(), v12.size() * 2u);
        if (env_unset) {
            check_bits(("p16-w12 gqa default == W12=1" + tag).c_str(), vd.data(), v12.data(), vd.size() * 2u);
        } else {
            std::printf("  skip p16-w12 gqa default == W12=1%s: QSA / GQA env set\n", tag.c_str());
        }
        check_close("p16-w12 gqa W12=1 vs dense" + tag, v12, vde, 5e-3, -1);
        check_close("p16-w12 gqa W12=1 vs ref" + tag, v12, vr, 5e-3, -1);
    }

    // ================= Part 1b: sparse S = 4096, ragged {0, 17, 48}, runs / singletons / empty row =================
    {
        const std::vector<int32_t> cu = {0, 17, 48};
        const size_t T = 48;
        std::vector<int32_t> pos(T), slot(T), cnt(T, 0), sel(T * stride, 0x7FFFFFFF);
        for (size_t t = 0; t < T; ++t) {
            const bool s0 = t < 17u;
            pos[t]  = s0 ? int32_t(4079 + t) : int32_t(4065 + (t - 17u));  // both sequences end at pos 4095
            slot[t] = s0 ? 0 : 1;
            if (t == 9u || t == 30u) continue;                              // empty lists (cnt = 0)
            const auto lst = sparse_list(pos[t], int32_t(t % 4u) * 32);
            CHECK(lst.size() <= stride);
            std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
            cnt[t] = int32_t(lst.size());
        }
        const size_t kn    = size_t(2) * 16u * 256u * nkv * 256u;
        const auto   kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        auto kv = make_kv(2, 16, &kinit, &vinit, uint32_t(nkv));
        const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
        auto b  = make_batch(cu, {-1, -1}, std::vector<int32_t>(T, -1), pos, slot);
        auto dq = dup(q), dg = dup(gate), dsel = dup(sel), dcnt = dup(cnt);
        const auto v12 = run_gqa(1, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        const auto v7  = run_gqa(0, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        auto dref = dalloc(T * nq * HD * 2u);
        CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                dcnt.view(), uint32_t(stride), dref.view()));
        sync();
        const auto vr = dl<uint16_t>(dref.view(), T * nq * HD);
        CHECK(all_finite(v12));
        check_bits("p16-w12 gqa W12=1 vs W12=0 (7b) (S=4096 sparse)", v12.data(), v7.data(), v12.size() * 2u);
        check_close("p16-w12 gqa W12=1 vs ref (S=4096 sparse)", v12, vr, 5e-3, -1);
    }

    // ================= Part 1c: 1-byte KV (kv_fp8 / kv_q8) via Qwen4StatePool, dense T=36 + sparse T=20 =================
    for (const bool q8 : {false, true}) {
        constexpr uint32_t S = 2560u;
        Qwen4StateConfig sc;
        sc.tp = 1; sc.num_slots = 2; sc.max_model_len = S; sc.page_tokens = 16; sc.num_pages = 2u * (S / 16u);
        sc.spec_rows = 0; sc.enable_snapshots = true;
        sc.num_linear_layers = 1; sc.gdn_nk_local = 1; sc.gdn_nv_local = 1;
        sc.num_ple_layers = 1; sc.ple_channels = 8; sc.num_full_layers = 1; sc.num_mtp_layers = 0;
        sc.nkv_local = uint32_t(nkv); sc.qsa_enabled = true;
        sc.kv_fp8 = !q8; sc.kv_q8 = q8;
        HipDevice* devs[1] = {gpu.dev.get()};
        std::unique_ptr<Qwen4StatePool> p;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &p));
        if (!p) continue;
        CHECK_OK(p->allocate_slot(0));
        CHECK_OK(p->ensure_capacity(0, S));
        const PagedKvView kv = p->kv(0, 0);
        CHECK(q8 ? (kv.kv_q8 && !kv.kv_fp8) : (kv.kv_fp8 && !kv.kv_q8));
        const char* mode = q8 ? "kv_q8" : "kv_fp8";

        // Fill the whole 1-byte cache (positions 0..S-1) once; q / gate rows double as the test queries.
        const auto qg = rand_bf16(r, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(r, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(r, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(r, HD, -0.4, 0.4), kw = uni_bf16(r, HD, -0.4, 0.4);
        auto dqg = dup(qg), dk = dup(kr), dv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t row = uint64_t(nq) * HD * 2u;
        auto dq = dalloc(S * row), dg = dalloc(S * row);
        auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S),
                                std::vector<int32_t>(S, 0));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(),
                                              dkw.view(), kv, dq.view(), dg.view()));
        sync();

        struct KvCase { const char* tag; size_t T; int32_t p0; bool dense; };
        const KvCase cases[] = {{"T=36 dense", 36u, 0, true}, {"T=20 sparse S=2560", 20u, int32_t(S) - 20, false}};
        for (const auto& kc : cases) {
            const size_t T = kc.T;
            std::vector<int32_t> pos(T), cnt(T, 0), sel(T * stride, 0x7FFFFFFF);
            for (size_t t = 0; t < T; ++t) {
                pos[t] = kc.p0 + int32_t(t);
                std::vector<int32_t> lst;
                if (kc.dense) {
                    for (int32_t j = 0; j <= pos[t]; ++j) lst.push_back(j);
                } else if (t != 6u) {                                        // row 6: empty list
                    lst = sparse_list(pos[t], int32_t(t % 4u) * 32);
                }
                CHECK(lst.size() <= stride);
                std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                cnt[t] = int32_t(lst.size());
            }
            auto b    = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
            auto dsel = dup(sel), dcnt = dup(cnt);
            const DeviceView q = dq.view(uint64_t(kc.p0) * row, T * row), g = dg.view(uint64_t(kc.p0) * row, T * row);
            const auto v12 = run_gqa(1, b.b, kv, q, g, dsel.view(), dcnt.view());
            const auto v7  = run_gqa(0, b.b, kv, q, g, dsel.view(), dcnt.view());
            CHECK(all_finite(v12));
            check_bits((std::string("p16-w12 gqa W12=1 vs W12=0 (7b) ") + mode + " " + kc.tag).c_str(), v12.data(),
                       v7.data(), v12.size() * 2u);
        }
    }

    // ================= Part 2: QSA k_qsa_score_w12 =================
    const QsaDims qd{};
    const auto qlw = uni_bf16(r, 128, -0.5, 0.5), klw = uni_bf16(r, 128, -0.5, 0.5);
    auto dqlw = dup(qlw), dklw = dup(klw);
    const size_t kPendB = size_t(kQ4QsaPendingSlots) * 256u;
    struct QsaOut {
        std::vector<float>   sc;
        std::vector<int32_t> sel, cnt;
    };
    // Fresh copies of the per-slot ik_groups / ik_pending state per run (the launch mutates both).
    auto run_qsa = [&](int w12, int opt7b, const Q4Batch& b, const std::vector<uint16_t>& iqk,
                       const std::vector<uint16_t>& grp0, const std::vector<uint16_t>& pend0, uint32_t maxg,
                       uint32_t max_ctx) {
        const size_t T = b.num_tokens;
        auto diqk = dup(iqk), dgrp = dup(grp0), dpend = dup(pend0);
        const QsaBuffers bufs{SlotStateView{dpend.view(), kPendB}, SlotStateView{dgrp.view(), size_t(maxg) * 256u},
                              maxg};
        auto diq = dalloc(T * 4u * 128u * 2u), dik = dalloc(T * 128u * 2u), dsc = dalloc(T * maxg * 4u);
        auto dsel = dalloc(T * stride * 4u), dcnt = dalloc(T * 4u);
        CHECK_OK(gpu.st->memset_async(dsc.view(), 0, T * maxg * 4u));
        CHECK_OK(gpu.st->memset_async(dsel.view(), 0, T * stride * 4u));
        qsa_set_7b_opt_override_for_test(opt7b);
        qsa_set_w12_override_for_test(w12);
        CHECK_OK(launch_qsa_index_and_select(*gpu.st, b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                             dik.view(), dsc.view(), dsel.view(), dcnt.view(), max_ctx));
        sync();
        qsa_set_w12_override_for_test(-1);
        qsa_set_7b_opt_override_for_test(-1);
        return QsaOut{dl<float>(dsc.view(), T * maxg), dl<int32_t>(dsel.view(), T * stride), dl<int32_t>(dcnt.view(), T)};
    };
    auto bits_eq = [&](const std::string& tag, const QsaOut& a, const QsaOut& c) {
        check_bits((tag + " scores").c_str(), a.sc.data(), c.sc.data(), a.sc.size() * 4u);
        check_bits((tag + " sel_count").c_str(), a.cnt.data(), c.cnt.data(), a.cnt.size() * 4u);
        check_bits((tag + " sel_idx").c_str(), a.sel.data(), c.sel.data(), a.sel.size() * 4u);
    };

    // ---- (a) mixed-slot + boundary-tile prefill: T = 72, 3 slots {24, 28, 20} tokens, L crossing 2051 -> 2052 inside
    //      tile [32, 64); the slot 1 / slot 2 boundary at t = 52 splits the 16-token half [48, 64) (one wave, 2 slots) ----
    {
        const size_t T = 72, ns = 3;
        const uint32_t maxg = 1100u;
        std::vector<int32_t> pos(T), slot(T);
        for (size_t t = 0; t < T; ++t) {
            const size_t s = t < 24u ? 0u : t < 52u ? 1u : 2u;
            const size_t i = t - (s == 0u ? 0u : s == 1u ? 24u : 52u);
            slot[t] = int32_t(s);
            pos[t]  = s == 0u ? int32_t(2027 + i) : s == 1u ? int32_t(2040 + i) : int32_t(4072 + i);
        }
        auto b = make_batch({0, 24, 52, 72}, {-1, -1, -1}, std::vector<int32_t>(T, -1), pos, slot);
        const auto iqk   = rand_bf16(r, T * 640u, 1.2);
        const auto grp0  = rand_bf16(r, ns * maxg * 128u, 1.0);
        const auto pend0 = rand_bf16(r, ns * kPendB / 2u, 1.0);
        const QsaOut w1 = run_qsa(1, 1, b.b, iqk, grp0, pend0, maxg, 0);
        const QsaOut w0 = run_qsa(0, 1, b.b, iqk, grp0, pend0, maxg, 0);
        const QsaOut s0 = run_qsa(0, 0, b.b, iqk, grp0, pend0, maxg, 0);
        const QsaOut df = run_qsa(-1, -1, b.b, iqk, grp0, pend0, maxg, 0);

        std::vector<int32_t> dense_got, dense_want, sp_got, sp_want;
        std::vector<float>   a1, a0, aref;
        size_t nonfinite = 0, n_dense = 0, n_sparse = 0;
        for (size_t t = 0; t < T; ++t) {
            const uint32_t L = uint32_t(pos[t]) + 1u;
            const int32_t* sl = &w1.sel[t * stride];
            if (L <= kQ4QsaMaxSelected) {
                ++n_dense;
                dense_got.push_back(w1.cnt[t]);
                dense_want.push_back(int32_t(L));
                for (uint32_t j = 0; j < L; ++j) {
                    dense_got.push_back(j < stride ? sl[j] : -1);
                    dense_want.push_back(int32_t(j));
                }
                continue;
            }
            ++n_sparse;
            const uint32_t n_c = L / 4u;
            const bool forced = (L % 4u) == 0u;
            const float* sr = &w1.sc[t * maxg];
            for (uint32_t g = 0; g < n_c; ++g) {
                a1.push_back(sr[g]);
                a0.push_back(w0.sc[t * maxg + g]);
                aref.push_back(s0.sc[t * maxg + g]);
                nonfinite += std::isfinite(sr[g]) ? 0u : 1u;
            }
            std::vector<uint32_t> cand;
            for (uint32_t g = 0; g < n_c; ++g)
                if (!(forced && g == n_c - 1u)) cand.push_back(g);
            std::stable_sort(cand.begin(), cand.end(), [&](uint32_t x, uint32_t y) { return sr[x] > sr[y]; });
            cand.resize(kQ4QsaTopkGroups - (forced ? 1u : 0u));
            if (forced) cand.push_back(n_c - 1u);
            std::sort(cand.begin(), cand.end());
            std::vector<int32_t> want;
            for (uint32_t g : cand)
                for (uint32_t i = 0; i < 4u; ++i) want.push_back(int32_t(4u * g + i));
            for (uint32_t tk = 4u * n_c; tk < L; ++tk) want.push_back(int32_t(tk));
            sp_got.push_back(w1.cnt[t]);
            sp_want.push_back(int32_t(want.size()));
            for (size_t j = 0; j < want.size(); ++j) sp_got.push_back(j < stride ? sl[j] : -1);
            sp_want.insert(sp_want.end(), want.begin(), want.end());
        }
        CHECK(n_dense > 0u && n_sparse > 0u);
        check_bits("p16-w12 qsa mixed L<=2051 exact-dense sel", dense_got.data(), dense_want.data(),
                   dense_want.size() * 4u);
        check_bits("p16-w12 qsa mixed L>2051 top-512 + tail sel", sp_got.data(), sp_want.data(), sp_want.size() * 4u);
        const double rl_opt = rel_l2(a1.data(), a0.data(), a1.size()), rl_ref = rel_l2(a1.data(), aref.data(), a1.size());
        std::printf("  %s p16-w12 qsa mixed T=72 scores rel_l2 vs score_opt=%.3e vs score=%.3e nonfinite=%zu "
                    "(dense rows=%zu sparse rows=%zu)\n",
                    (rl_opt <= 1e-5 && rl_ref <= 1e-5 && nonfinite == 0u) ? "ok  " : "FAIL", rl_opt, rl_ref, nonfinite,
                    n_dense, n_sparse);
        CHECK(rl_opt <= 1e-5);
        CHECK(rl_ref <= 1e-5);
        CHECK(nonfinite == 0u);
        if (env_unset) {
            bits_eq("p16-w12 qsa mixed default == W12=1", df, w1);
        } else {
            std::printf("  skip p16-w12 qsa default == W12=1: QSA / GQA env set\n");
        }
    }

    // ---- (b) all ties: ik = 0 (in-batch and stored groups), T = 40, pos 2200..2239 ----
    {
        const size_t T = 40;
        const uint32_t maxg = 600u;
        auto iqk = rand_bf16(r, T * 640u, 1.2);
        for (size_t t = 0; t < T; ++t)
            for (size_t d = 0; d < 128u; ++d) iqk[t * 640u + 512u + d] = 0;
        const std::vector<uint16_t> grp0(size_t(maxg) * 128u, uint16_t(0)), pend0(kPendB / 2u, uint16_t(0));
        std::vector<int32_t> pos(T);
        for (size_t t = 0; t < T; ++t) pos[t] = int32_t(2200 + t);
        auto b = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
        const QsaOut w1 = run_qsa(1, 1, b.b, iqk, grp0, pend0, maxg, 0);
        const QsaOut w0 = run_qsa(0, 1, b.b, iqk, grp0, pend0, maxg, 0);
        bits_eq("p16-w12 qsa all-ties T=40 W12=1 vs W12=0", w1, w0);
    }

    // ---- (c) small-T decode fallback (T < 16 keeps k_qsa_score_opt): T = 1 and T = 8, L = 4096 ----
    for (const size_t T : {size_t(1), size_t(8)}) {
        const uint32_t maxg = 1024u, L = 4096u;
        const auto iqk   = rand_bf16(r, T * 640u, 1.2);
        const auto grp0  = rand_bf16(r, size_t(maxg) * 128u, 1.0);
        const auto pend0 = rand_bf16(r, kPendB / 2u, 1.0);
        std::vector<int32_t> pos(T);
        for (size_t t = 0; t < T; ++t) pos[t] = int32_t(L - T + t);
        auto b = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
        const QsaOut w1 = run_qsa(1, 1, b.b, iqk, grp0, pend0, maxg, L);
        const QsaOut w0 = run_qsa(0, 1, b.b, iqk, grp0, pend0, maxg, L);
        bits_eq("p16-w12 qsa decode T=" + std::to_string(T) + " W12=1 vs W12=0", w1, w0);
    }
}
