// [P16-W14] MAGNETO_Q4_GQA_QPACK_W14: k_gqa_sparse_wmma_qpack_w14 (2 tokens x 8 Q heads = 16 M-rows per block, 4-wave D-split)
// + k_gqa_sparse_wmma_grouped_w12<0u, true> (exact-dense 16-token groups only).
// Included inside test_qwen4_kernels_gpu.cpp's anonymous namespace (after test_p16_w12_gqa.inc): close it, declare the
// external test hooks in magneto::qwen4, reopen it. (Duplicate declarations of the W10 / W12 hooks are legal.)
} // namespace
namespace magneto::qwen4 {
void     gqa_wmma_set_w12_override_for_test(int mode);          // qwen4_gqa_wmma.hip: -1 env / default (on), 0 = 7b
void     qwen4_gqa_set_w10_override_for_test(int mode);         // qwen4_gqa_wmma.hip
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);    // -1 env / default (opt-in 0; env "1" enables), 0 = W12 only, > 0 = qpack_w14
uint64_t qwen4_gqa_qpack_w14_launches_for_test();               // k_gqa_sparse_wmma_qpack_w14 launches enqueued / captured
void     qwen4_gqa_reset_w14_launches_for_test();
} // namespace magneto::qwen4
namespace {

[[maybe_unused]] void p16w14_gqa_test() {
    std::printf("[p16-w14] GQA W14 Q-packed grouped sparse QSA (qpack_w14 + w12<0u,true>) vs QPACK_W14=0 (W12)\n");
    struct Reset {
        ~Reset() {
            gqa_wmma_set_qpack_w14_override_for_test(-1);
            gqa_wmma_set_w12_override_for_test(-1);
            qwen4_gqa_set_w10_override_for_test(-1);
            gqa_wmma_set_7b_opt_override_for_test(-1);
            gqa_wmma_set_w5_opt_override_for_test(-1);
            gqa_wmma_set_9c_sq_lds_override_for_test(-1);
            gqa_wmma_set_9d_qcache_override_for_test(-1);
        }
    } reset_guard;

    const char* const kEnv[] = {"MAGNETO_Q4_GQA_QPACK_W14", "MAGNETO_Q4_GQA_W12",   "MAGNETO_Q4_GQA_W10",
                                "MAGNETO_Q4_GQA_W5_OPT",    "MAGNETO_Q4_QSA_7B_OPT", "MAGNETO_Q4_QSA_SQ_LDS",
                                "MAGNETO_Q4_QSA_Q_CACHE",   "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnv) env_unset = env_unset && std::getenv(e) == nullptr;

    Rng          r(0x16E14ULL);
    const size_t HD     = 256;
    const size_t stride = kSelStride;
    CHECK(stride >= 2051u);  // the exact-dense lists [0 .. 2050] must fit

    // Pin the W12 dispatch (7b opt on, W5 / W10 / 9c / 9d off, W12 on) and toggle ONLY the qpack override.
    auto set_gqa = [](int qpack) {
        const bool pin = qpack >= 0;
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_qpack_w14_override_for_test(qpack);
    };
    auto all_finite = [](const std::vector<uint16_t>& v) {
        size_t bad = 0;
        for (double f : dec(v)) bad += std::isfinite(f) ? 0u : 1u;
        return bad == 0u;
    };

    // ---- sorted unique key lists ----
    // Aligned 16 / 8 / 4-key runs + singletons per 128-key block, then the causal boundary keys [p - 7, p].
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
    // Random sorted subset of [0, p - 8) (~1000 keys) + the boundary keys: arbitrary gaps, no aligned runs.
    auto rand_list = [&r](int32_t p) {
        std::vector<int32_t> lst;
        const double         d = std::min(0.3, 1000.0 / double(std::max(1, p)));
        for (int32_t j = 0; j < p - 8; ++j) {
            if (r.uni() < d) lst.push_back(j);
        }
        for (int32_t k = std::max(0, p - 7); k <= p; ++k) lst.push_back(k);
        return lst;
    };

    struct Seq {
        int32_t len, pos0, slot;
    };
    struct Case {
        std::vector<int32_t> cu, pos, slot, cnt, sel;
        size_t               T = 0;
    };
    // pos <= 2050 -> the exact dense list [0 .. p] (cnt == pos + 1: W12 dense groups); else structured / random sparse
    // lists. `special`: empty list (token 4), 3-key list (token 7), mixed slots + one padding token (slot = pos = -1).
    auto build = [&](const std::vector<Seq>& seqs, bool special) {
        Case c;
        c.cu.push_back(0);
        for (const auto& s : seqs) c.cu.push_back(c.cu.back() + s.len);
        c.T = size_t(c.cu.back());
        c.pos.resize(c.T);
        c.slot.resize(c.T);
        c.cnt.assign(c.T, 0);
        c.sel.assign(c.T * stride, 0x7FFFFFFF);
        size_t t = 0;
        for (const auto& s : seqs) {
            for (int32_t i = 0; i < s.len; ++i, ++t) {
                c.pos[t]  = s.pos0 + i;
                c.slot[t] = s.slot;
                if (special && s.len >= 20 && i >= s.len / 2) c.slot[t] = 1 - s.slot;  // mixed slots in one sequence
                if (special && s.len >= 20 && i == 3) {  // padding token
                    c.pos[t]  = -1;
                    c.slot[t] = -1;
                    continue;
                }
                const int32_t p = c.pos[t];
                std::vector<int32_t> lst;
                if (p <= 2050) {
                    for (int32_t j = 0; j <= p; ++j) lst.push_back(j);
                } else if (special && i == 4) {
                    // empty list
                } else if (special && i == 7) {
                    lst = {p - 2, p - 1, p};
                } else if ((t % 5u) == 3u) {
                    lst = rand_list(p);
                } else {
                    lst = sparse_list(p, ((t / 2u) % 2u) ? int32_t(t % 4u) * 32 : 0);
                }
                CHECK(lst.size() <= stride);
                std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                c.cnt[t] = int32_t(lst.size());
            }
        }
        return c;
    };

    struct RunOut {
        std::vector<uint16_t> out;
        uint64_t              launches = 0;
    };
    // One eager launch. qpack: -1 = default dispatch (all overrides -1), 0 / 1 = pinned W12 dispatch with qpack off / on.
    // The output buffer is pre-filled with 0xFF (NaN) so any token no kernel wrote shows up as non-finite.
    auto run = [&](int qpack, const GqaDims& gd, const Case& c, const KvDev& kv, const DeviceBuffer& dq,
                   const DeviceBuffer& dg, const DeviceBuffer& dsel, const DeviceBuffer& dcnt,
                   const BatchDev& b) {
        const size_t T = c.T;
        auto out = dalloc(T * gd.num_q_heads * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, T * gd.num_q_heads * HD * 2u));
        set_gqa(qpack);
        qwen4_gqa_reset_w14_launches_for_test();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(), dcnt.view(),
                                            uint32_t(stride), out.view(), ws.view(), false));
        sync();
        RunOut ro;
        ro.launches = qwen4_gqa_qpack_w14_launches_for_test();
        set_gqa(-1);
        ro.out = dl<uint16_t>(out.view(), T * gd.num_q_heads * HD);
        return ro;
    };
    auto compare = [&](const std::string& tag, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
        double max_abs = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double x = double(b2f(got[i])), y = double(b2f(ref[i]));
            if (!std::isfinite(x) || !std::isfinite(y)) {
                ++nonfinite;
                continue;
            }
            max_abs = std::max(max_abs, std::fabs(x - y));
        }
        const auto   dg_ = dec(got), dr_ = dec(ref);
        const double rl  = rel_l2(dg_.data(), dr_.data(), dg_.size());
        // Cross-tiling BF16 WMMA tolerance (matches `qsa_7b_step16 vs orig` = 2e-3): 2-token union + 4-wave D-split
        // (`qpack_w14`) vs 16-token union + 16-slice sequential (`W12`) shifts softmax `m_new`/`corr` tile boundaries
        // and BF16 rounding points by ~1 BF16 ULP (`rel_l2 ~ 1.0e-3`).
        const bool   ok  = nonfinite == 0u && max_abs < 1.5e-2 && rl < 2e-3;
        std::printf("  %s p16-w14 %s max_abs=%.3e rel_l2=%.3e nonfinite=%zu\n", ok ? "ok  " : "FAIL", tag.c_str(),
                    max_abs, rl, nonfinite);
        CHECK(nonfinite == 0u);
        CHECK(max_abs < 1.5e-2);
        CHECK(rl < 2e-3);
    };

    // Host mirror of W12's per-16-token-group dense_block (groups aligned from each sequence's first token): token mask.
    auto dense_tokens = [](const Case& c) {
        std::vector<uint8_t> m(c.T, 0);
        for (size_t s = 0; s + 1 < c.cu.size(); ++s) {
            const size_t b0 = size_t(c.cu[s]), b1 = size_t(c.cu[s + 1]);
            for (size_t g0 = b0; g0 < b1; g0 += 16) {
                const size_t gn   = std::min<size_t>(16, b1 - g0);
                int32_t      slot = -1;
                for (size_t i = 0; i < gn && slot < 0; ++i) {
                    if (c.slot[g0 + i] >= 0 && c.pos[g0 + i] >= 0) slot = c.slot[g0 + i];
                }
                bool dense = slot >= 0;
                for (size_t i = 0; i < gn && dense; ++i) {
                    const bool    ok = c.slot[g0 + i] == slot && c.pos[g0 + i] >= 0;
                    const int32_t qp = ok ? c.pos[g0 + i] : -1;
                    const int32_t cn = ok ? std::max(0, c.cnt[g0 + i]) : 0;
                    dense            = qp >= 0 && qp <= 2050 && cn == qp + 1;
                }
                if (dense) std::fill(m.begin() + static_cast<std::ptrdiff_t>(g0),
                                     m.begin() + static_cast<std::ptrdiff_t>(g0 + gn), uint8_t(1));
            }
        }
        return m;
    };
    // QPACK=0 vs QPACK=1 on one case: launch counters, finiteness, determinism, tolerance (or 0-bit when `dense_only`),
    // and 0-bit per token for every token of a fully dense 16-token group (those stay on w12<0u, true>).
    auto verify = [&](const std::string& tag, const GqaDims& gd, const Case& c, const KvDev& kv, const DeviceBuffer& dq,
                      const DeviceBuffer& dg, const DeviceBuffer& dsel, const DeviceBuffer& dcnt, const BatchDev& b,
                      bool dense_only, bool expect_dense_tokens) {
        const RunOut off = run(0, gd, c, kv, dq, dg, dsel, dcnt, b);
        const RunOut on  = run(1, gd, c, kv, dq, dg, dsel, dcnt, b);
        const RunOut on2 = run(1, gd, c, kv, dq, dg, dsel, dcnt, b);
        CHECK(off.launches == 0u);
        CHECK(on.launches == 1u);
        CHECK(all_finite(off.out));
        CHECK(all_finite(on.out));
        check_bits(("p16-w14 deterministic QPACK=1 run 2 == run 1 (" + tag + ")").c_str(), on2.out.data(),
                   on.out.data(), on.out.size() * 2u);
        if (dense_only) {
            check_bits(("p16-w14 QPACK=1 vs QPACK=0 0-bit (" + tag + ")").c_str(), on.out.data(), off.out.data(),
                       on.out.size() * 2u);
        } else {
            compare(tag + " QPACK=1 vs QPACK=0", on.out, off.out);
        }
        const auto   dm  = dense_tokens(c);
        const size_t row = size_t(gd.num_q_heads) * HD;
        size_t       n_dense = 0, n_bad = 0;
        for (size_t t = 0; t < c.T; ++t) {
            if (dm[t] == 0u) continue;
            ++n_dense;
            if (std::memcmp(&on.out[t * row], &off.out[t * row], row * 2u) != 0) ++n_bad;
        }
        std::printf("  %s p16-w14 dense-group tokens 0-bit vs QPACK=0 (%s): %zu tokens, %zu mismatching\n",
                    n_bad == 0u ? "ok  " : "FAIL", tag.c_str(), n_dense, n_bad);
        CHECK(n_bad == 0u);
        if (expect_dense_tokens) CHECK(n_dense > 0u);
        return on;
    };

    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";
        std::printf("  -- %s\n", tp.c_str());

        const uint32_t max_pages = 17u;  // 17 * 256 > 4096
        const size_t   kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto     kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        KvDev          kv = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
            bool             special;
            bool             dense_only;  // every token pos <= 2050 -> W12 owns every block: bits must match QPACK=0
        };
        std::vector<Named> cases;
        // Part 1: S <= 2051 exact dense (full prefill T = 48; tail of a 512 / 2051 context): 0-bit-diff.
        cases.push_back({"S=48 dense T=48", {{48, 0, 0}}, false, true});
        cases.push_back({"S=512 dense T=48", {{48, 464, 0}}, false, true});
        cases.push_back({"S=2051 dense T=48 (pos 2003..2050)", {{48, 2003, 0}}, false, true});
        cases.push_back({"S<=2051 dense multi-seq {19,1,33}", {{19, 2000, 0}, {1, 700, 1}, {33, 2018, 1}}, false, true});
        // Part 2: sparse tail of an S-token context (37 tokens: odd count -> a final 1-token pair), single sequence.
        for (const int32_t S : {2065, 2100, 2501, 3072, 4096}) {
            cases.push_back({"S=" + std::to_string(S) + " sparse T=37", {{37, S - 37, 0}}, false, false});
        }
        // Default dispatch auto-activates qpack_w14 only for T > 64: T = 64 stays on plain W12, T = 70 uses qpack
        // (T = 37 / 48 stay on plain W12 too).
        cases.push_back({"S=4096 sparse T=64", {{64, 4096 - 64, 0}}, false, false});
        cases.push_back({"S=4096 sparse T=70", {{70, 4096 - 70, 0}}, false, false});
        // Part 3: mixed dense + sparse, multi-sequence, odd lengths, empty / short lists, mixed slots + padding token.
        cases.push_back({"mixed multi-seq {23,1,18,33} dense+sparse",
                         {{23, 2040, 0}, {1, 3000, 1}, {18, 100, 1}, {33, 3500, 0}}, false, false});
        cases.push_back({"mixed special rows (empty / short / slot mix / pad)",
                         {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}}, true, false});

        for (const auto& nc : cases) {
            const Case c  = build(nc.seqs, nc.special);
            const size_t T = c.T;
            const auto q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
            auto       b  = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1),
                                       c.pos, c.slot);
            auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);
            const std::string tag = nc.name + " " + tp;

            const bool expect_dense = nc.name.rfind("S=2065", 0) == 0 || nc.name.rfind("mixed multi-seq", 0) == 0;
            const RunOut on = verify(tag, gd, c, kv, dq, dg, dsel, dcnt, b, nc.dense_only, expect_dense);
            const RunOut off = run(0, gd, c, kv, dq, dg, dsel, dcnt, b);

            // Independent serial reference (sparse list semantics) on the tail / mixed cases without special rows.
            if (!nc.special && (nc.name.rfind("S=4096", 0) == 0 || nc.name.rfind("mixed multi-seq", 0) == 0)) {
                auto dref = dalloc(T * nq * HD * 2u);
                CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                        dcnt.view(), uint32_t(stride), dref.view()));
                sync();
                check_close("p16-w14 QPACK=1 vs serial ref (" + tag + ")", on.out, dl<uint16_t>(dref.view(), T * nq * HD),
                            5e-3, -1);
            }
            // Default dispatch (every override -1, no env): qpack_w14 is opt-in (default 0) and stays plain W12
            // (== QPACK=0 bits, no qpack launch) for all T.
            if (env_unset && (nc.name.rfind("S=4096", 0) == 0 || nc.name.rfind("mixed multi-seq", 0) == 0)) {
                const RunOut df     = run(-1, gd, c, kv, dq, dg, dsel, dcnt, b);
                const bool   active = false;
                const RunOut& want  = active ? on : off;
                check_bits(("p16-w14 default dispatch == " + std::string(active ? "QPACK=1" : "QPACK=0") + " (" + tag +
                            ")")
                               .c_str(),
                           df.out.data(), want.out.data(), want.out.size() * 2u);
                CHECK(df.launches == (active ? 1u : 0u));
            }

            // HipGraph: capture the QPACK=1 launch (grid from host shapes only) and replay twice; bitwise == eager.
            if (nc.name.rfind("S=4096", 0) == 0 || nc.name.rfind("mixed multi-seq", 0) == 0) {
                auto out_g = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
                std::unique_ptr<HipGraphExec> exec;
                set_gqa(1);
                qwen4_gqa_reset_w14_launches_for_test();
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                    dcnt.view(), uint32_t(stride), out_g.view(), ws.view(), false));
                CHECK_OK(gpu.st->end_capture(&exec));
                const uint64_t captured = qwen4_gqa_qpack_w14_launches_for_test();
                set_gqa(-1);
                CHECK(captured == 1u);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, T * nq * HD * 2u));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto g = dl<uint16_t>(out_g.view(), T * nq * HD);
                        check_bits(("p16-w14 HipGraph replay " + std::to_string(rep) + " == eager QPACK=1 (" + tag + ")")
                                       .c_str(),
                                   g.data(), on.out.data(), on.out.size() * 2u);
                    }
                    CHECK(qwen4_gqa_qpack_w14_launches_for_test() == captured);  // replay does not re-enqueue on the host
                }
            }
        }

        // page_tokens = 16 (non-default page geometry: 257 pages / slot), mixed dense + sparse multi-sequence batch.
        {
            const uint32_t pt = 16u, mp = 4096u / pt + 1u;
            const size_t   kn16 = size_t(2) * mp * pt * nkv * 256u;
            const auto     k16 = rand_bf16(r, kn16, 1.0), v16 = rand_bf16(r, kn16, 1.0);
            KvDev          kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pt);
            const Case     c    = build({{37, 2464, 0}, {23, 2040, 1}, {18, 100, 1}}, false);
            const size_t   T    = c.T;
            const auto     q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
            auto           b = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed {37,23,18} " + tp, gd, c, kv16, dq, dg, dsel, dcnt, b, false, true);
        }
    }

    // 1-byte KV (kv_fp8 / kv_q8): qpack_w14 is BF16-only, so QPACK=1 must launch nothing extra and equal QPACK=0 bitwise.
    for (const bool q8 : {false, true}) {
        constexpr uint32_t S = 2560u;
        const GqaDims      gd{};
        const size_t       nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        Qwen4StateConfig   sc;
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
        const std::string mode = q8 ? "kv_q8" : "kv_fp8";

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

        const size_t T = 20, p0 = S - T;
        std::vector<int32_t> pos(T), cnt(T, 0), sel(T * stride, 0x7FFFFFFF);
        for (size_t t = 0; t < T; ++t) {
            pos[t] = int32_t(p0 + t);
            if (t == 6u) continue;  // empty list
            const auto lst = sparse_list(pos[t], int32_t(t % 4u) * 32);
            CHECK(lst.size() <= stride);
            std::copy(lst.begin(), lst.end(), sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
            cnt[t] = int32_t(lst.size());
        }
        auto b    = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
        auto dsel = dup(sel), dcnt = dup(cnt);
        const DeviceView qv = dq.view(uint64_t(p0) * row, T * row), gv = dg.view(uint64_t(p0) * row, T * row);
        std::vector<uint16_t> outs[2];
        for (int qp = 0; qp < 2; ++qp) {
            auto out = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            set_gqa(qp);
            qwen4_gqa_reset_w14_launches_for_test();
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, qv, gv, kv, dsel.view(), dcnt.view(), uint32_t(stride),
                                                out.view(), ws.view(), false));
            sync();
            CHECK(qwen4_gqa_qpack_w14_launches_for_test() == 0u);
            set_gqa(-1);
            outs[qp] = dl<uint16_t>(out.view(), T * nq * HD);
            CHECK(all_finite(outs[qp]));
        }
        check_bits(("p16-w14 " + mode + " QPACK=1 == QPACK=0 (qpack not launched)").c_str(), outs[1].data(),
                   outs[0].data(), outs[0].size() * 2u);
    }
}
