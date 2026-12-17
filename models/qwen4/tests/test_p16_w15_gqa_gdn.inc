// [P16-W15] GQA + GDN Wave 15 test (included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp, after
// test_p16_w14_dec_q4.inc). Entry point: p16w15_gqa_gdn_test().
//
//   GQA  MAGNETO_Q4_GQA_W15 (k_gqa_sparse_wmma_grouped_w15: W12 + V^T register prefetch + log2-domain exp2f on sparse blocks):
//        * exact-dense groups (S <= 2051, lists [0 .. pos]): W15 == W12 0-bit (rel_l2 < 5e-4 reported) and within 5e-3 of the
//          dense entry point; every token of a fully dense 16-token group 0-bit in mixed batches;
//        * sparse tails (S = 2065 .. 4096, structured / random / empty / 3-key lists, mixed slots, padding token, page_tokens 16):
//          rel_l2 < 2e-3, max_abs < 1.5e-2 vs W12, nonfinite == 0, within 5e-3 of the serial reference;
//        * KV modes 0 / 1 / 2 (BF16 / FP8 E4M3 / INT8 paged KV from Qwen4StatePool): dense 0-bit, sparse rel_l2 < 2e-3;
//        * TP=1 (16 / 2) and TP=2 (8 / 1) head layouts; determinism (two runs 0-bit); launch counter (W15 = 1 launch, W12 = 0);
//          default dispatch (every override -1, env unset) == W15 bits; HipGraph capture + 2 replays == eager, counter unchanged.
//   GDN  MAGNETO_Q4_GDN_W15 (k_gdn_chunk_prep_w15: FP16 (hi, lo) WMMA Step 1; k_gdn_chunk_scan_w15: cross-chunk X prefetch):
//        * T in {64, 128, 512, 1024, 2048} (+ ragged batches, fresh / carried state, sub-chunk 0 / default 512) for modes 1 / 2 / 3
//          vs FAST_PREFILL=4 (prep_w10 + scan<6, true, true>) and FAST_PREFILL=0 (exact prep<0> + scan<0>):
//            mode 3 (scan only) == FAST_PREFILL=4 0-bit (o, every S, whole workspace);
//            mode 1 == mode 2 0-bit (scan_w15 == scan<6, true, true> on prep_w15's workspace);
//            mode 2 W / U / P rel_l2 < 5e-5 vs prep_w10 (sub-chunk 0: the whole workspace is one slice);
//            modes 1 / 2: o and final S rel_l2 < 5e-4 vs FAST_PREFILL=4; final S rel_l2 < 5e-4 vs FAST_PREFILL=0; o vs FAST_PREFILL=0
//            within max(5e-4, 1.1 x FAST_PREFILL=4's own o deviation from FAST_PREFILL=0 + 1e-5) (the FP16 Q S of scan<6> sets
//            that floor; W15 adds nothing to it); nonfinite == 0; workspace tail guard intact;
//        * determinism (mode 1 twice 0-bit), launch counters (one prep / scan launch per sub-chunk slice), knob / override parsing,
//          default dispatch (every override -1, env unset) == mode 1 bits, HipGraph capture + 2 replays == eager (T <= 512).
//
// The project header is not touched by this wave: close the anonymous namespace, declare the external test hooks in
// magneto::qwen4 (duplicate declarations of hooks declared by earlier .inc files are legal), reopen it.
} // namespace
namespace magneto::qwen4 {
void     gqa_wmma_set_w12_override_for_test(int mode);        // qwen4_gqa_wmma.hip: -1 env / default (on), 0 = 7b
void     qwen4_gqa_set_w10_override_for_test(int mode);       // qwen4_gqa_wmma.hip
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);  // qwen4_gqa_wmma.hip (opt-in 0)
void     qwen4_gqa_set_w15_override_for_test(int mode);       // -1 env / default (on, unpinned dispatch), 0 = W12, > 0 = W15
uint64_t qwen4_gqa_w15_launches_for_test();                   // k_gqa_sparse_wmma_grouped_w15 launches enqueued / captured
void     qwen4_gqa_reset_w15_launches_for_test();
void     gdn_wmma_set_w7_opt_override_for_test(int mode);     // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W7_OPT
void     qwen4_gdn_set_w8_opt_override_for_test(int mode);    // MAGNETO_Q4_GDN_W8_OPT
void     qwen4_gdn_set_w9_prep_override_for_test(int mode);   // MAGNETO_Q4_GDN_W9_PREP
void     qwen4_gdn_set_w10_prep_override_for_test(int mode);  // MAGNETO_Q4_GDN_W10_PREP
void     gdn_set_w15_override_for_test(int mode);             // -1 env / default (1), 0 off, 1 prep + scan, 2 prep, 3 scan
int      qwen4_gdn_w15_mode_for_test() noexcept;              // mode in effect on the unpinned dispatch
uint64_t qwen4_gdn_w15_prep_launches_for_test();              // k_gdn_chunk_prep_w15 launches enqueued / captured
uint64_t qwen4_gdn_w15_scan_launches_for_test();              // k_gdn_chunk_scan_w15 launches enqueued / captured
void     qwen4_gdn_reset_w15_launches_for_test();
} // namespace magneto::qwen4
namespace {

struct P16w15Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
};

P16w15Diff p16w15_diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    P16w15Diff d;
    double     num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        const double x = double(b2f(got[i])), y = double(b2f(ref[i]));
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(x - y));
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

P16w15Diff p16w15_diff_f32(const float* got, const float* ref, size_t n) {
    P16w15Diff d;
    double     num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = double(got[i]), y = double(ref[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(x - y));
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

template <class V>
bool p16w15_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

// ================================================ GQA ================================================
[[maybe_unused]] void p16w15_gqa_test() {
    std::printf("[p16-w15] GQA W15 (k_gqa_sparse_wmma_grouped_w15) vs W12: dense 0-bit, sparse rel_l2 < 2e-3, KV modes 0 / 1 / 2\n");
    struct Reset {
        ~Reset() {
            qwen4_gqa_set_w15_override_for_test(-1);
            gqa_wmma_set_qpack_w14_override_for_test(-1);
            gqa_wmma_set_w12_override_for_test(-1);
            qwen4_gqa_set_w10_override_for_test(-1);
            gqa_wmma_set_7b_opt_override_for_test(-1);
            gqa_wmma_set_w5_opt_override_for_test(-1);
            gqa_wmma_set_9c_sq_lds_override_for_test(-1);
            gqa_wmma_set_9d_qcache_override_for_test(-1);
        }
    } reset_guard;

    const char* const kEnv[] = {"MAGNETO_Q4_GQA_W15",     "MAGNETO_Q4_GQA_QPACK_W14", "MAGNETO_Q4_GQA_W12",
                                "MAGNETO_Q4_GQA_W10",     "MAGNETO_Q4_GQA_W5_OPT",    "MAGNETO_Q4_QSA_7B_OPT",
                                "MAGNETO_Q4_QSA_SQ_LDS",  "MAGNETO_Q4_QSA_Q_CACHE",   "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnv) env_unset = env_unset && std::getenv(e) == nullptr;

    Rng          r(0x16F15AULL);
    const size_t HD     = 256;
    const size_t stride = kSelStride;
    CHECK(stride >= 2051u);  // the exact-dense lists [0 .. 2050] must fit

    // w15 >= 0: pin the W12 dispatch (7b opt on, W5 / W10 / 9c / 9d / qpack off, W12 on) and toggle ONLY the W15 override.
    // w15 <  0: every override at -1 (production env / default dispatch).
    auto set_gqa = [](int w15) {
        const bool pin = w15 >= 0;
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w15_override_for_test(w15);
    };
    auto all_finite = [](const std::vector<uint16_t>& v) {
        size_t bad = 0;
        for (double f : dec(v)) bad += std::isfinite(f) ? 0u : 1u;
        return bad == 0u;
    };

    // ---- sorted unique key lists (test_p16_w14_gqa.inc's generators) ----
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
    // pos <= 2050 -> the exact dense list [0 .. p]; else structured / random sparse lists. `special`: empty list (token 4),
    // 3-key list (token 7), mixed slots + one padding token (slot = pos = -1).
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
                if (special && s.len >= 20 && i >= s.len / 2) c.slot[t] = 1 - s.slot;
                if (special && s.len >= 20 && i == 3) {
                    c.pos[t]  = -1;
                    c.slot[t] = -1;
                    continue;
                }
                const int32_t        p = c.pos[t];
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
    // Host mirror of the per-16-token-group dense_block test (groups aligned from each sequence's first token).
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
                if (dense) {
                    std::fill(m.begin() + static_cast<std::ptrdiff_t>(g0), m.begin() + static_cast<std::ptrdiff_t>(g0 + gn),
                              uint8_t(1));
                }
            }
        }
        return m;
    };

    struct RunOut {
        std::vector<uint16_t> out;
        uint64_t              launches = 0;
    };
    // One eager launch. The output is pre-filled with 0xFF (NaN): any token no kernel wrote shows up as non-finite.
    auto run = [&](int w15, const GqaDims& gd, size_t T, const Q4Batch& b, const PagedKvView& kv, const DeviceView& qv,
                   const DeviceView& gv, const DeviceView& sel, const DeviceView& cnt) {
        const size_t nq  = gd.num_q_heads;
        auto         out = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, T * nq * HD * 2u));
        set_gqa(w15);
        qwen4_gqa_reset_w15_launches_for_test();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, qv, gv, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(),
                                            false));
        sync();
        RunOut ro;
        ro.launches = qwen4_gqa_w15_launches_for_test();
        set_gqa(-1);
        ro.out = dl<uint16_t>(out.view(), T * nq * HD);
        return ro;
    };

    // W12 (override 0) vs W15 (override 1) on one case: counters, finiteness, determinism, tolerance (0-bit when dense_only),
    // 0-bit for every token of a fully dense 16-token group, default dispatch == W15, optional HipGraph replay.
    auto verify = [&](const std::string& tag, const GqaDims& gd, const Case& c, const Q4Batch& b, const PagedKvView& kv,
                      const DeviceView& qv, const DeviceView& gv, const DeviceView& sel, const DeviceView& cnt,
                      bool dense_only, bool graph) {
        const size_t T   = c.T;
        const RunOut w12 = run(0, gd, T, b, kv, qv, gv, sel, cnt);
        const RunOut w15 = run(1, gd, T, b, kv, qv, gv, sel, cnt);
        const RunOut w2  = run(1, gd, T, b, kv, qv, gv, sel, cnt);
        CHECK(w12.launches == 0u);
        CHECK(w15.launches == 1u);
        CHECK(all_finite(w12.out));
        const P16w15Diff d  = p16w15_diff_bf16(w15.out, w12.out);
        const bool       ok = d.nonfinite == 0u && (dense_only ? d.rel < 5e-4 : (d.rel < 2e-3 && d.max_abs < 1.5e-2));
        std::printf("  %s p16-w15 gqa %s W15 vs W12: rel_l2=%.3e max_abs=%.3e nonfinite=%zu\n", ok ? "ok  " : "FAIL",
                    tag.c_str(), d.rel, d.max_abs, d.nonfinite);
        CHECK(d.nonfinite == 0u);
        if (dense_only) {
            CHECK(d.rel < 5e-4);
            check_bits(("p16-w15 gqa W15 == W12 0-bit, exact dense (" + tag + ")").c_str(), w15.out.data(), w12.out.data(),
                       w15.out.size() * 2u);
        } else {
            CHECK(d.rel < 2e-3);
            CHECK(d.max_abs < 1.5e-2);
        }
        check_bits(("p16-w15 gqa deterministic W15 run 2 == run 1 (" + tag + ")").c_str(), w2.out.data(), w15.out.data(),
                   w15.out.size() * 2u);
        // Exact-dense 16-token groups keep W12's bits inside mixed batches too.
        const auto   dm  = dense_tokens(c);
        const size_t row = size_t(gd.num_q_heads) * HD;
        size_t       n_dense = 0, n_bad = 0;
        for (size_t t = 0; t < T; ++t) {
            if (dm[t] == 0u) continue;
            ++n_dense;
            if (std::memcmp(&w15.out[t * row], &w12.out[t * row], row * 2u) != 0) ++n_bad;
        }
        std::printf("  %s p16-w15 gqa dense-group tokens 0-bit vs W12 (%s): %zu tokens, %zu mismatching\n",
                    n_bad == 0u ? "ok  " : "FAIL", tag.c_str(), n_dense, n_bad);
        CHECK(n_bad == 0u);
        // Default dispatch (every override -1, env unset): W15 is on (1 launch) and bit-identical to the forced W15 run.
        if (env_unset) {
            const RunOut df = run(-1, gd, T, b, kv, qv, gv, sel, cnt);
            check_bits(("p16-w15 gqa default dispatch == W15 (" + tag + ")").c_str(), df.out.data(), w15.out.data(),
                       w15.out.size() * 2u);
            CHECK(df.launches == 1u);
        }
        // HipGraph: capture the W15 launch (grid from host shapes only) and replay twice; bitwise == eager.
        if (graph) {
            const size_t nq    = gd.num_q_heads;
            auto         out_g = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            std::unique_ptr<HipGraphExec> exec;
            set_gqa(1);
            qwen4_gqa_reset_w15_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, qv, gv, kv, sel, cnt, uint32_t(stride), out_g.view(),
                                                ws.view(), false));
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t captured = qwen4_gqa_w15_launches_for_test();
            set_gqa(-1);
            CHECK(captured == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, T * nq * HD * 2u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto g = dl<uint16_t>(out_g.view(), T * nq * HD);
                    check_bits(("p16-w15 gqa HipGraph replay " + std::to_string(rep) + " == eager W15 (" + tag + ")").c_str(),
                               g.data(), w15.out.data(), w15.out.size() * 2u);
                }
                CHECK(qwen4_gqa_w15_launches_for_test() == captured);  // replay does not re-enqueue on the host
            }
        }
        return w15;
    };

    // ---------------- Part 1: BF16 paged KV (random), TP=1 (16 / 2) and TP=2 (8 / 1) ----------------
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";

        const uint32_t max_pages = 17u;  // 17 * 256 > 4096
        const size_t   kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto     kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        KvDev          kv = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
            bool             special;
            bool             dense_only;
            bool             graph;
        };
        std::vector<Named> cases;
        cases.push_back({"S=48 dense T=48", {{48, 0, 0}}, false, true, false});
        cases.push_back({"S=2051 dense T=48 (pos 2003..2050)", {{48, 2003, 0}}, false, true, true});
        cases.push_back({"S<=2051 dense multi-seq {19,1,33}", {{19, 2000, 0}, {1, 700, 1}, {33, 2018, 1}}, false, true, false});
        for (const int32_t S : {2065, 2501, 3072, 4096}) {
            cases.push_back({"S=" + std::to_string(S) + " sparse T=37", {{37, S - 37, 0}}, false, false, S == 4096});
        }
        cases.push_back({"S=4096 sparse T=70", {{70, 4096 - 70, 0}}, false, false, false});
        cases.push_back({"mixed multi-seq {23,1,18,33} dense+sparse",
                         {{23, 2040, 0}, {1, 3000, 1}, {18, 100, 1}, {33, 3500, 0}}, false, false, true});
        cases.push_back({"mixed special rows (empty / short / slot mix / pad)",
                         {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}}, true, false, false});

        for (const auto& nc : cases) {
            const Case   c = build(nc.seqs, nc.special);
            const size_t T = c.T;
            const auto   q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
            auto b = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);
            const std::string tag = nc.name + " " + tp;
            const RunOut      w15 = verify(tag, gd, c, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view(),
                                           nc.dense_only, nc.graph);
            if (!nc.special) {
                // Independent serial reference (sparse-list semantics) on every non-special case.
                auto dref = dalloc(T * nq * HD * 2u);
                CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dsel.view(),
                                                        dcnt.view(), uint32_t(stride), dref.view()));
                sync();
                check_close("p16-w15 gqa W15 vs serial ref (" + tag + ")", w15.out, dl<uint16_t>(dref.view(), T * nq * HD),
                            5e-3, -1);
            }
            if (nc.dense_only) {
                // The QSA exact-dense gate: the sparse path over [0 .. pos] lists vs the dense attention entry point.
                auto ddense = dalloc(T * nq * HD * 2u), dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, ddense.view(),
                                                    dws.view(), false));
                sync();
                check_close("p16-w15 gqa W15 vs dense entry (" + tag + ")", w15.out,
                            dl<uint16_t>(ddense.view(), T * nq * HD), 5e-3, -1);
            }
        }

        // page_tokens = 16 (257 pages / slot): mixed dense + sparse multi-sequence batch (non-pow2-aligned page crossings).
        {
            const uint32_t pt = 16u, mp = 4096u / pt + 1u;
            const size_t   kn16 = size_t(2) * mp * pt * nkv * 256u;
            const auto     k16 = rand_bf16(r, kn16, 1.0), v16 = rand_bf16(r, kn16, 1.0);
            KvDev          kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pt);
            const Case     c    = build({{37, 2464, 0}, {23, 2040, 1}, {18, 100, 1}}, false);
            const size_t   T    = c.T;
            const auto     q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
            auto b = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed {37,23,18} " + tp, gd, c, b.b, kv16.view, dq.view(), dg.view(), dsel.view(),
                   dcnt.view(), false, false);
        }
    }

    // ---------------- Part 2: KV modes 0 / 1 / 2 (BF16 / FP8 E4M3 / INT8) through Qwen4StatePool ----------------
    for (int mode = 0; mode < 3; ++mode) {
        constexpr uint32_t S = 2560u;
        const GqaDims      gd{};
        const size_t       nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        Qwen4StateConfig   sc;
        sc.tp = 1; sc.num_slots = 2; sc.max_model_len = S; sc.page_tokens = 16; sc.num_pages = 2u * (S / 16u);
        sc.spec_rows = 0; sc.enable_snapshots = true;
        sc.num_linear_layers = 1; sc.gdn_nk_local = 1; sc.gdn_nv_local = 1;
        sc.num_ple_layers = 1; sc.ple_channels = 8; sc.num_full_layers = 1; sc.num_mtp_layers = 0;
        sc.nkv_local = uint32_t(nkv); sc.qsa_enabled = true;
        sc.kv_fp8 = mode == 1; sc.kv_q8 = mode == 2;
        HipDevice* devs[1] = {gpu.dev.get()};
        std::unique_ptr<Qwen4StatePool> p;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &p));
        if (!p) continue;
        CHECK_OK(p->allocate_slot(0));
        CHECK_OK(p->ensure_capacity(0, S));
        const PagedKvView kv = p->kv(0, 0);
        CHECK(kv.kv_fp8 == (mode == 1) && kv.kv_q8 == (mode == 2));
        const std::string kvm = mode == 0 ? "kv_bf16" : (mode == 1 ? "kv_fp8" : "kv_q8");

        // Fill all S positions of slot 0 (q / gate for every position, K / V written to the paged cache).
        const auto qg = rand_bf16(r, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(r, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(r, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(r, HD, -0.4, 0.4), kw = uni_bf16(r, HD, -0.4, 0.4);
        auto dqg = dup(qg), dk = dup(kr), dv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t row = uint64_t(nq) * HD * 2u;
        auto dq = dalloc(S * row), dg = dalloc(S * row);
        auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, 0));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                              kv, dq.view(), dg.view()));
        sync();

        // (a) sparse tail T = 20 at S - 20 (token 6: empty list); (b) exact-dense tail T = 20 at 2031 .. 2050;
        // (c) both as two sequences of slot 0 in one batch (one dense, one sparse 16-token group stream).
        struct Sub {
            const char* name;
            uint32_t    p0a, na, p0b, nb;  // sequence a / b: first position, length (nb = 0: one sequence)
            bool        dense_only;
            bool        graph;
        };
        const Sub subs[] = {{"sparse T=20 @2540", S - 20u, 20u, 0u, 0u, false, mode == 2},
                            {"dense T=20 @2031..2050", 2031u, 20u, 0u, 0u, true, false},
                            {"mixed {dense 20 @2031, sparse 20 @2540}", 2031u, 20u, S - 20u, 20u, false, false}};
        for (const Sub& sb : subs) {
            Case c;
            c.cu = {0, int32_t(sb.na)};
            if (sb.nb != 0u) c.cu.push_back(int32_t(sb.na + sb.nb));
            c.T = size_t(sb.na + sb.nb);
            c.pos.resize(c.T);
            c.slot.assign(c.T, 0);
            c.cnt.assign(c.T, 0);
            c.sel.assign(c.T * stride, 0x7FFFFFFF);
            for (size_t t = 0; t < c.T; ++t) {
                c.pos[t] = int32_t(t < sb.na ? sb.p0a + t : sb.p0b + (t - sb.na));
                const int32_t        ps = c.pos[t];
                std::vector<int32_t> lst;
                if (ps <= 2050) {
                    for (int32_t j = 0; j <= ps; ++j) lst.push_back(j);
                } else if (t != 6u) {
                    lst = (t % 5u) == 3u ? rand_list(ps) : sparse_list(ps, int32_t(t % 4u) * 32);
                }
                CHECK(lst.size() <= stride);
                std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                c.cnt[t] = int32_t(lst.size());
            }
            // q / gate rows of every token: the rows split_q_gate_rope wrote for its position (gathered on the host side
            // by position, so mixed batches see the right rows).
            std::vector<uint16_t> qh(c.T * nq * HD), gh(c.T * nq * HD);
            const auto            qall = dl<uint16_t>(dq.view(), size_t(S) * nq * HD);
            const auto            gall = dl<uint16_t>(dg.view(), size_t(S) * nq * HD);
            for (size_t t = 0; t < c.T; ++t) {
                std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
            }
            auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            std::vector<int32_t> sin(c.cu.size() - 1u, -1);
            auto b = make_batch(c.cu, sin, std::vector<int32_t>(c.T, -1), c.pos, c.slot);
            const std::string tag = kvm + " " + sb.name;
            const RunOut      w15 = verify(tag, gd, c, b.b, kv, dqt.view(), dgt.view(), dsel.view(), dcnt.view(),
                                           sb.dense_only, sb.graph);
            CHECK(all_finite(w15.out));
        }
    }
}

// ================================================ GDN ================================================
[[maybe_unused]] void p16w15_gdn_test() {
    std::printf("[p16-w15] GDN W15 modes 1 / 2 / 3 (prep_w15 FP16 (hi, lo) WMMA, scan_w15 X prefetch) vs FAST_PREFILL=4 / 0\n");
    struct OverrideGuard {
        ~OverrideGuard() {
            gdn_set_w15_override_for_test(-1);
            gdn_wmma_set_fast_prefill_override_for_test(-1);
            gdn_wmma_set_w7_opt_override_for_test(-1);
            qwen4_gdn_set_w8_opt_override_for_test(-1);
            qwen4_gdn_set_w9_prep_override_for_test(-1);
            qwen4_gdn_set_w10_prep_override_for_test(-1);
            gdn_set_prep_w13_override_for_test(-1);
            gdn_set_scan_w12_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
        }
    } override_guard;

    // ---- knob / override parsing ----
    gdn_set_w15_override_for_test(2);
    CHECK(qwen4_gdn_w15_mode_for_test() == 2);
    gdn_set_w15_override_for_test(3);
    CHECK(qwen4_gdn_w15_mode_for_test() == 3);
    gdn_set_w15_override_for_test(0);
    CHECK(qwen4_gdn_w15_mode_for_test() == 0);
    gdn_set_w15_override_for_test(9);
    CHECK(qwen4_gdn_w15_mode_for_test() == 1);  // > 3 forces the default mode
    gdn_set_w15_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_W15") == nullptr) CHECK(qwen4_gdn_w15_mode_for_test() == 0);

    const char* const kEnv[] = {"MAGNETO_Q4_GDN_W15",       "MAGNETO_Q4_GDN_FAST_PREFILL", "MAGNETO_Q4_GDN_W7_OPT",
                                "MAGNETO_Q4_GDN_W8_OPT",    "MAGNETO_Q4_GDN_W9_PREP",      "MAGNETO_Q4_GDN_W10_PREP",
                                "MAGNETO_Q4_GDN_PREP_W13",  "MAGNETO_Q4_GDN_SCAN_W12",     "MAGNETO_Q4_GDN_FP16_WMMA",
                                "MAGNETO_Q4_GDN_FP16_RC",   "MAGNETO_Q4_GDN_PREP_OPT",     "MAGNETO_Q4_GDN_PREP_WMMA_LP",
                                "MAGNETO_Q4_GDN_PREP_WMMA_P", "MAGNETO_Q4_GDN_PREP_WMMA3_P"};
    bool env_unset = true;
    for (const char* e : kEnv) env_unset = env_unset && std::getenv(e) == nullptr;
    const bool sub_env_unset = std::getenv("MAGNETO_Q4_GDN_PREFILL_SUBCHUNK") == nullptr;

    Rng                r(0x16F15BULL);
    constexpr size_t   kIn     = 2;  // input state records 0, 1 (never written)
    constexpr size_t   kMaxSeq = 4;
    constexpr uint64_t kGuard  = 4096;
    struct Case {
        const char*          tag;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        int                  sub;    // subchunk override: 0 = one slice (whole workspace comparable), -1 = env / default 512
        bool                 graph;  // HipGraph capture + replay (single-slice cases only)
    };
    const std::vector<Case> cases = {
        {"T=64", {0, 64}, {0}, 0, true},
        {"T=128 fresh", {0, 128}, {-1}, 0, true},
        {"T=512", {0, 512}, {1}, 0, true},
        {"T=1024 sub=0", {0, 1024}, {0}, 0, false},
        {"T=1024 (sub 512)", {0, 1024}, {0}, -1, false},
        {"T=2048 sub=0", {0, 2048}, {1}, 0, false},
        {"T=2048 (sub 512) fresh", {0, 2048}, {-1}, -1, false},
        {"ragged {65,127,320}", {0, 65, 192, 512}, {0, -1, 1}, 0, true},
        {"ragged {1,63,64,130}", {0, 1, 64, 128, 258}, {0, 1, -1, 0}, 0, false},
    };
    GdnDims d;
    d.num_k_heads = 8u;
    d.num_v_heads = 16u;
    const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;

    for (const auto& tc : cases) {
        auto                dstate = dalloc((kIn + 2u * kMaxSeq) * rec);
        const SlotStateView sv{dstate.view(), rec};
        for (size_t i = 0; i < kIn; ++i) {
            std::vector<float> init(SZ);
            for (auto& x : init) x = static_cast<float>(r.gauss() * 0.1);
            upload_bytes(dstate.view(i * rec, rec), init.data(), rec);
        }
        const size_t T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        CHECK(tc.sin_rec.size() == ns && ns <= kMaxSeq);
        const GdnIn  in = gdn_gen(r, T, d);  // L2-normalized q / k, beta in (0.1, 0.9), g in (-0.15, -0.005)
        const GdnDev dv = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(kIn + kMaxSeq + s);
        auto           b    = make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto           o_chk = dalloc(T * orow);
        const uint64_t wsb   = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws    = dalloc(wsb + kGuard, false);
        // Expected prep / scan launches per prefill: one per sub-chunk slice (single sequence, T > sub), else 1.
        const size_t slices   = (tc.sub < 0 && ns == 1u && T > 512u) ? (T + 511u) / 512u : 1u;
        const bool   slices_k = tc.sub >= 0 || sub_env_unset;  // slice count known

        // fast < 0: production default dispatch (every override -1); fast = 0: FAST_PREFILL=0; fast = 4: the pinned
        // FAST_PREFILL=4 stage chain (W7 on, W8 scan-only, W9 off, W10 on, W13 off, SCAN_W12 off) + W15 override `w15`.
        auto set_dispatch = [&](int fast, int w15) {
            const bool pin = fast >= 0;
            gdn_wmma_set_fast_prefill_override_for_test(fast);
            gdn_wmma_set_w7_opt_override_for_test(fast == 4 ? 1 : -1);
            qwen4_gdn_set_w8_opt_override_for_test(fast == 4 ? 2 : -1);
            qwen4_gdn_set_w9_prep_override_for_test(fast == 4 ? 0 : -1);
            qwen4_gdn_set_w10_prep_override_for_test(fast == 4 ? 1 : -1);
            gdn_set_prep_w13_override_for_test(fast == 4 ? 0 : -1);
            gdn_set_scan_w12_override_for_test(fast == 4 ? 0 : -1);
            gdn_set_w15_override_for_test(pin ? w15 : -1);
        };
        auto reset_dispatch = [&]() {
            set_dispatch(-1, -1);
            gdn_wmma_set_subchunk_override_for_test(-1);
        };
        auto launch = [&]() {
            return launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                              dv.v.view(0, T * qrow), dv.beta.view(0, T * brow), dv.g.view(0, T * brow),
                                              sv, o_chk.view(0, T * orow), ws.view(0, wsb));
        };
        struct Res {
            std::vector<uint16_t>           o;
            std::vector<std::vector<float>> s;
            std::vector<float>              ws;  // the F32 workspace (W | U | P [| carry])
            bool                            guard_ok = true;
            uint64_t                        prep_l = 0, scan_l = 0;
        };
        auto run_mode = [&](int fast, int w15) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb + kGuard));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuard), 0xA5, kGuard));
            CHECK_OK(gpu.st->memset_async(o_chk.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view((kIn + kMaxSeq) * rec, kMaxSeq * rec), 0xFF, kMaxSeq * rec));
            set_dispatch(fast, w15);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            qwen4_gdn_reset_w15_launches_for_test();
            CHECK_OK(launch());
            sync();
            Res res;
            res.prep_l = qwen4_gdn_w15_prep_launches_for_test();
            res.scan_l = qwen4_gdn_w15_scan_launches_for_test();
            reset_dispatch();
            std::vector<uint8_t> guard(kGuard);
            download_bytes(ws.view(wsb, kGuard), guard.data(), kGuard);
            res.guard_ok = std::all_of(guard.begin(), guard.end(), [](uint8_t x) { return x == 0xA5u; });
            res.ws.resize(wsb / 4u);
            download_bytes(ws.view(0, wsb), res.ws.data(), (wsb / 4u) * 4u);
            res.o = dl<uint16_t>(o_chk.view(), T * ROW);
            res.s.resize(ns);
            for (size_t s = 0; s < ns; ++s) res.s[s] = dl<float>(dstate.view((kIn + kMaxSeq + s) * rec, rec), SZ);
            return res;
        };
        const Res fp0 = run_mode(0, 0);
        const Res fp4 = run_mode(4, 0);
        const Res m1  = run_mode(4, 1);
        const Res m2  = run_mode(4, 2);
        const Res m3  = run_mode(4, 3);
        const Res m1b = run_mode(4, 1);

        // ---- launch counters ----
        CHECK(fp0.prep_l == 0u && fp0.scan_l == 0u);
        CHECK(fp4.prep_l == 0u && fp4.scan_l == 0u);
        if (slices_k) {
            CHECK(m1.prep_l == slices && m1.scan_l == slices);
            CHECK(m2.prep_l == slices && m2.scan_l == 0u);
            CHECK(m3.prep_l == 0u && m3.scan_l == slices);
        } else {
            CHECK(m1.prep_l > 0u && m1.scan_l == m1.prep_l);
            CHECK(m2.prep_l > 0u && m2.scan_l == 0u);
            CHECK(m3.prep_l == 0u && m3.scan_l > 0u);
        }

        // ---- 0-bit identities ----
        bool m3_eq = p16w15_same(m3.o, fp4.o) && p16w15_same(m3.ws, fp4.ws);
        bool m12_eq = p16w15_same(m1.o, m2.o) && p16w15_same(m1.ws, m2.ws);
        bool determ = p16w15_same(m1.o, m1b.o) && p16w15_same(m1.ws, m1b.ws);
        for (size_t s = 0; s < ns; ++s) {
            m3_eq  = m3_eq && p16w15_same(m3.s[s], fp4.s[s]);
            m12_eq = m12_eq && p16w15_same(m1.s[s], m2.s[s]);
            determ = determ && p16w15_same(m1.s[s], m1b.s[s]);
        }

        // ---- tolerances: o (BF16) and the concatenated final S of every sequence ----
        auto cat_s = [&](const Res& x) {
            std::vector<float> all;
            for (const auto& v : x.s) all.insert(all.end(), v.begin(), v.end());
            return all;
        };
        const auto s0 = cat_s(fp0), s4 = cat_s(fp4), s1 = cat_s(m1), s2 = cat_s(m2);
        const P16w15Diff o4_0 = p16w15_diff_bf16(fp4.o, fp0.o);  // the legacy FAST_PREFILL=4 floor vs exact mode 0
        const P16w15Diff o1_4 = p16w15_diff_bf16(m1.o, fp4.o), o2_4 = p16w15_diff_bf16(m2.o, fp4.o);
        const P16w15Diff o1_0 = p16w15_diff_bf16(m1.o, fp0.o);
        const P16w15Diff S1_4 = p16w15_diff_f32(s1.data(), s4.data(), s1.size());
        const P16w15Diff S2_4 = p16w15_diff_f32(s2.data(), s4.data(), s2.size());
        const P16w15Diff S1_0 = p16w15_diff_f32(s1.data(), s0.data(), s1.size());
        const double     o_floor = std::max(5e-4, 1.1 * o4_0.rel + 1e-5);
        size_t           nonfinite = o1_4.nonfinite + o2_4.nonfinite + S1_4.nonfinite + S2_4.nonfinite;
        for (const uint16_t x : m1.o) nonfinite += std::isfinite(b2f(x)) ? 0u : 1u;
        for (const float x : s1) nonfinite += std::isfinite(x) ? 0u : 1u;

        // ---- prep_w15 vs prep_w10: W / U / P (single-slice layout: W[T][nv][128] | U[T][nv][128] | P[T][nv][64]) ----
        P16w15Diff wd, ud, pd;
        if (tc.sub == 0) {
            const size_t nW = T * nv * HD, nP = T * nv * 64u;
            CHECK(m2.ws.size() >= 2u * nW + nP);
            wd = p16w15_diff_f32(m2.ws.data(), fp4.ws.data(), nW);
            ud = p16w15_diff_f32(m2.ws.data() + nW, fp4.ws.data() + nW, nW);
            pd = p16w15_diff_f32(m2.ws.data() + 2u * nW, fp4.ws.data() + 2u * nW, nP);
            CHECK(wd.nonfinite == 0u && ud.nonfinite == 0u && pd.nonfinite == 0u);
            CHECK(wd.rel < 5e-5);
            CHECK(ud.rel < 5e-5);
            CHECK(pd.rel < 5e-5);
        }

        const bool guards = fp0.guard_ok && fp4.guard_ok && m1.guard_ok && m2.guard_ok && m3.guard_ok && m1b.guard_ok;
        const bool tol_ok = o1_4.rel < 5e-4 && o2_4.rel < 5e-4 && S1_4.rel < 5e-4 && S2_4.rel < 5e-4 && S1_0.rel < 5e-4 &&
                            o1_0.rel < o_floor;
        const bool pass = m3_eq && m12_eq && determ && tol_ok && nonfinite == 0u && guards &&
                          (tc.sub != 0 || (wd.rel < 5e-5 && ud.rel < 5e-5 && pd.rel < 5e-5));
        std::printf("  %s p16-w15 gdn %-24s m3==fp4 %s | m1==m2 %s | det %s | o m1/fp4 %.2e m2/fp4 %.2e m1/fp0 %.2e (fp4/fp0 "
                    "%.2e) | S m1/fp4 %.2e m2/fp4 %.2e m1/fp0 %.2e | W %.2e U %.2e P %.2e | guard %s\n",
                    pass ? "ok  " : "FAIL", tc.tag, m3_eq ? "bit-eq" : "DIFF", m12_eq ? "bit-eq" : "DIFF",
                    determ ? "bit-eq" : "DIFF", o1_4.rel, o2_4.rel, o1_0.rel, o4_0.rel, S1_4.rel, S2_4.rel, S1_0.rel, wd.rel,
                    ud.rel, pd.rel, guards ? "ok" : "OVERRUN");
        CHECK(m3_eq);
        CHECK(m12_eq);
        CHECK(determ);
        CHECK(nonfinite == 0u);
        CHECK(guards);
        CHECK(o1_4.rel < 5e-4);
        CHECK(o2_4.rel < 5e-4);
        CHECK(S1_4.rel < 5e-4);
        CHECK(S2_4.rel < 5e-4);
        CHECK(S1_0.rel < 5e-4);
        CHECK(o1_0.rel < o_floor);

        // ---- default dispatch (every override -1, env unset): W15 mode 0 is default (opt-in 1..3), bit-identical to fp4 ----
        if (env_unset) {
            const Res df = run_mode(-1, -1);
            bool      eq = p16w15_same(df.o, fp4.o) && p16w15_same(df.ws, fp4.ws);
            for (size_t s = 0; s < ns; ++s) eq = eq && p16w15_same(df.s[s], fp4.s[s]);
            std::printf("  %s p16-w15 gdn %-24s default dispatch == W15 mode 0 (%s, prep %llu / scan %llu launches)\n",
                        eq ? "ok  " : "FAIL", tc.tag, eq ? "bit-eq" : "DIFF",
                        static_cast<unsigned long long>(df.prep_l), static_cast<unsigned long long>(df.scan_l));
            CHECK(eq);
            if (slices_k) CHECK(df.prep_l == 0u && df.scan_l == 0u);
        }

        // ---- HipGraph: capture the W15 mode-1 prefill (single slice), replay twice; o and every S bitwise == eager ----
        if (tc.graph) {
            std::unique_ptr<HipGraphExec> exec;
            set_dispatch(4, 1);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            qwen4_gdn_reset_w15_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch());
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t cap_p = qwen4_gdn_w15_prep_launches_for_test(), cap_s = qwen4_gdn_w15_scan_launches_for_test();
            reset_dispatch();
            CHECK(cap_p == 1u && cap_s == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(o_chk.view(), 0xFF, T * orow));
                    CHECK_OK(gpu.st->memset_async(dstate.view((kIn + kMaxSeq) * rec, kMaxSeq * rec), 0xFF, kMaxSeq * rec));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    bool eq = p16w15_same(dl<uint16_t>(o_chk.view(), T * ROW), m1.o);
                    for (size_t s = 0; s < ns; ++s) {
                        eq = eq && p16w15_same(dl<float>(dstate.view((kIn + kMaxSeq + s) * rec, rec), SZ), m1.s[s]);
                    }
                    std::printf("  %s p16-w15 gdn %-24s HipGraph replay %d == eager W15 mode 1\n", eq ? "ok  " : "FAIL",
                                tc.tag, rep);
                    CHECK(eq);
                }
                CHECK(qwen4_gdn_w15_prep_launches_for_test() == cap_p);  // replay does not re-enqueue on the host
                CHECK(qwen4_gdn_w15_scan_launches_for_test() == cap_s);
            }
        }
    }
}

[[maybe_unused]] void p16w15_gqa_gdn_test() {
    p16w15_gqa_test();
    p16w15_gdn_test();
}
