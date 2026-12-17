// [P17-W2] GQA / QSA sparse prefill + GDN chunk-64 prefill Wave 2 test (included inside the anonymous namespace of
// test_qwen4_kernels_gpu.cpp, after test_p16_w16_gqa_gdn.inc). Entry point: p17w2_attn_gdn_test().
//
//   GQA / QSA  MAGNETO_Q4_GQA_W17 (k_gqa_sparse_wmma_grouped_w15<kMode, true>: heaviest-first block order; bit-identical to
//              the plain W15 instantiation by construction):
//        * W15 pinned (override 1); W17 override 0 vs 1: output 0-bit equal, nonfinite == 0, launch counters (W15 counter 1 in
//          both, W17 counter 0 / 1), against the serial sparse-list reference (rel_l2 < 5e-3) and, for contexts <= 2051
//          (T = 128, T = 2051 = positions 0 .. 2050, T = 48 @ 2003 ending at 2050), against the DENSE attention entry point
//          (QSA exact-dense gate, rel_l2 < 5e-3); T = 2060 (positions 2051 .. 2059 are sparse) and sparse tails with tiny / empty
//          / 3-key lists (the n_keys <= 16 tiles) for TP=1 (16 / 2) and TP=2 (8 / 1) head layouts, page_tokens 256 and 16;
//        * in-process env toggle: with the override at -1, setenv("MAGNETO_Q4_GQA_W17", "0" / "1") switches the kernel at
//          the next launch (re-read per launch, never cached), default (unset) == on.
//   GDN        MAGNETO_Q4_GDN_W17 (knob only, currently no kernel is gated): T = 64 / 100 (tail) / 128 / 1024 and ragged {37, 128,
//              95}: o, final S and the whole F32 workspace 0-bit equal for W17 = 0 / 1, nonfinite == 0, counter 0 / 1, setenv toggle.
//
//   Dense Class F (launch_gqa_dense_attn_gate -> k_gqa_attn_wmma_w17, ratio == 8): W17 = 0 / 1 0-bit equal for T = 5 .. 2051, tail tiles
//              (kmax 4 / 15 / 16 / 32), multi-seq, TP=1 / TP=2, dense launch counter 0 / 1, vs the serial dense reference (5e-3).
//   GDN modes 0 / 1 / 2 / 3 (MAGNETO_Q4_GDN_W17: off / prep + scan / prep / scan): o, S and the whole F32 workspace 0-bit equal,
//   launch counters per mode, setenv toggling, FP64 recurrent reference, HipGraph capture + 2 replays (also for GQA sparse + dense).
//   Entry point p17w2_attn_gdn_test() runs all three parts.
//
// Close the anonymous namespace, declare the external test hooks in magneto::qwen4 (duplicate declarations are legal), reopen it.
} // namespace
namespace magneto::qwen4 {
void     gqa_wmma_set_w12_override_for_test(int mode);
void     qwen4_gqa_set_w10_override_for_test(int mode);
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);
void     qwen4_gqa_set_w15_override_for_test(int mode);
void     qwen4_gqa_set_w16_override_for_test(int mode);
uint64_t qwen4_gqa_w15_launches_for_test();
void     qwen4_gqa_reset_w15_launches_for_test();
void     qwen4_gqa_set_w17_override_for_test(int mode);   // -1 env / default (on), 0 = W15 kernel, > 0 = W17 instantiation
uint64_t qwen4_gqa_w17_launches_for_test();               // W17 instantiation launches enqueued / captured
void     qwen4_gqa_reset_w17_launches_for_test();
uint64_t qwen4_gqa_w17_dense_launches_for_test();         // k_gqa_attn_wmma_w17 (dense Class F) launches
void     gdn_set_w16_override_for_test(int mode);
void     gdn_set_w17_override_for_test(int mode);         // -1 env / default (1), 0 off, 1 prep + scan, 2 prep only, 3 scan only
int      qwen4_gdn_w17_mode_for_test() noexcept;          // mode in effect on the unpinned dispatch
uint64_t qwen4_gdn_w17_prep_launches_for_test();          // k_gdn_chunk_prep_w10<true> launches enqueued / captured
uint64_t qwen4_gdn_w17_scan_launches_for_test();          // k_gdn_chunk_scan<6, true, true, true> launches
void     qwen4_gdn_reset_w17_launches_for_test();
} // namespace magneto::qwen4
namespace {

struct P17w2Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
};

[[maybe_unused]] P17w2Diff p17w2_diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    P17w2Diff d;
    double    num = 0.0, den = 0.0;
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

template <class V>
[[maybe_unused]] bool p17w2_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

// Saves / restores one environment variable around a test (later tests compute `env_unset` themselves).
struct P17w2EnvGuard {
    std::string name;
    std::string saved;
    bool        had = false;
    explicit P17w2EnvGuard(const char* n) : name(n) {
        const char* e = std::getenv(n);
        had           = e != nullptr;
        if (had) saved = e;
    }
    ~P17w2EnvGuard() {
        if (had) setenv(name.c_str(), saved.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

// ================================================ GQA / QSA ================================================
[[maybe_unused]] void p17w2_gqa_test() {
    std::printf("[p17-w2] GQA / QSA W17 (W15 kernel + heaviest-first block order) vs W15: 0-bit, dense gate <= 2051, TP=1 / TP=2\n");
    P17w2EnvGuard env_guard("MAGNETO_Q4_GQA_W17");
    struct Reset {
        ~Reset() {
            qwen4_gqa_set_w17_override_for_test(-1);
            qwen4_gqa_set_w16_override_for_test(-1);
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

    Rng          r(0x17F2AULL);
    const size_t HD     = 256;
    const size_t stride = kSelStride;
    CHECK(stride >= 2051u);

    // Pinned dispatch: W15 forced (override 1), W16 / W14 / W12-only paths off. cfg < 0: every override at -1 (production).
    auto set_gqa = [](int cfg) {
        const bool pin = cfg >= 0;
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w15_override_for_test(pin ? 1 : -1);
        qwen4_gqa_set_w16_override_for_test(pin ? 0 : -1);
    };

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
    // tiny: every sparse token gets a 3-key / empty / <= 12-key list so the block key union has <= 16 keys (single short tile).
    auto build = [&](const std::vector<Seq>& seqs, bool tiny) {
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
                c.pos[t]          = s.pos0 + i;
                c.slot[t]         = s.slot;
                const int32_t p   = c.pos[t];
                std::vector<int32_t> lst;
                if (p <= 2050) {
                    for (int32_t j = 0; j <= p; ++j) lst.push_back(j);
                } else if (tiny) {
                    if (i % 5 == 4) {
                        // empty list
                    } else if (i % 5 == 2) {
                        lst = {p - 2, p - 1, p};
                    } else {
                        // the same keys for every token of a 16-token group -> the block's key union is 8 (even group) or
                        // exactly 16 (odd group) keys: one tile, n_keys <= 16 (short-tile boundary).
                        for (int32_t k = 0; k < ((i / 16) % 2 ? 16 : 8); ++k) lst.push_back(k);
                    }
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
        uint64_t              l15 = 0, l17 = 0;
    };
    // One eager launch. `w17`: override 0 / 1, or -1 = whatever the environment says. Output pre-filled with 0xFF (NaN).
    auto run = [&](int w17, const GqaDims& gd, size_t T, const Q4Batch& b, const PagedKvView& kv, const DeviceView& qv,
                   const DeviceView& gv, const DeviceView& sel, const DeviceView& cnt) {
        const size_t nq  = gd.num_q_heads;
        auto         out = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, T * nq * HD * 2u));
        set_gqa(15);
        qwen4_gqa_set_w17_override_for_test(w17);
        qwen4_gqa_reset_w15_launches_for_test();
        qwen4_gqa_reset_w17_launches_for_test();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, qv, gv, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(),
                                            false));
        sync();
        RunOut ro;
        ro.l15 = qwen4_gqa_w15_launches_for_test();
        ro.l17 = qwen4_gqa_w17_launches_for_test();
        set_gqa(-1);
        qwen4_gqa_set_w17_override_for_test(-1);
        ro.out = dl<uint16_t>(out.view(), T * nq * HD);
        return ro;
    };

    auto verify = [&](const std::string& tag, const GqaDims& gd, const Case& c, const Q4Batch& b, const PagedKvView& kv,
                      const DeviceView& qv, const DeviceView& gv, const DeviceView& sel, const DeviceView& cnt,
                      bool dense_gate, bool with_ref) {
        const size_t nq = gd.num_q_heads;
        const size_t T  = c.T;
        const RunOut a  = run(0, gd, T, b, kv, qv, gv, sel, cnt);
        const RunOut w  = run(1, gd, T, b, kv, qv, gv, sel, cnt);
        const RunOut w2 = run(1, gd, T, b, kv, qv, gv, sel, cnt);
        CHECK(a.l15 == 1u && a.l17 == 0u);
        CHECK(w.l15 == 1u && w.l17 == 1u);
        size_t bad = 0;
        for (const uint16_t x : w.out) bad += std::isfinite(double(b2f(x))) ? 0u : 1u;
        const bool same = p17w2_same(a.out, w.out);
        const P17w2Diff d = p17w2_diff_bf16(w.out, a.out);
        std::printf("  %s p17-w2 gqa %s W17 vs W15: %s (rel_l2=%.3e max_abs=%.3e) nonfinite=%zu\n",
                    (same && bad == 0u) ? "ok  " : "FAIL", tag.c_str(), same ? "0-bit" : "DIFF", d.rel, d.max_abs, bad);
        CHECK(bad == 0u);
        CHECK(same);  // W17 is a pure scheduling change: exact +0 terms skipped
        CHECK(d.rel < 1e-6);
        check_bits(("p17-w2 gqa deterministic W17 run 2 == run 1 (" + tag + ")").c_str(), w2.out.data(), w.out.data(),
                   w.out.size() * 2u);
        {  // HipGraph: capture the W17 dispatch (host-side kernel choice is baked in), replay twice; bitwise == eager W17
            auto out_g = dalloc(T * nq * HD * 2u), ws_g = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            std::unique_ptr<HipGraphExec> exec;
            set_gqa(15);
            qwen4_gqa_set_w17_override_for_test(1);
            qwen4_gqa_reset_w17_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, qv, gv, kv, sel, cnt, uint32_t(stride), out_g.view(),
                                                ws_g.view(), false));
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t captured = qwen4_gqa_w17_launches_for_test();
            set_gqa(-1);
            qwen4_gqa_set_w17_override_for_test(-1);
            CHECK(captured == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, T * nq * HD * 2u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto g = dl<uint16_t>(out_g.view(), T * nq * HD);
                    check_bits(("p17-w2 gqa HipGraph replay " + std::to_string(rep) + " == eager W17 (" + tag + ")").c_str(),
                               g.data(), w.out.data(), w.out.size() * 2u);
                }
                CHECK(qwen4_gqa_w17_launches_for_test() == captured);  // replay does not re-enqueue on the host
            }
        }
        if (with_ref) {  // independent serial sparse-list reference
            auto dref = dalloc(T * nq * HD * 2u);
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b, gd, qv, gv, kv, sel, cnt, uint32_t(stride), dref.view()));
            sync();
            check_close("p17-w2 gqa W17 vs serial ref (" + tag + ")", w.out, dl<uint16_t>(dref.view(), T * nq * HD), 5e-3,
                        -1);
        }
        if (dense_gate) {  // QSA exact-dense gate (contexts <= 2051): sparse path over [0 .. pos] lists == dense attention
            auto ddense = dalloc(T * nq * HD * 2u), dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b, gd, qv, gv, kv, ddense.view(), dws.view(), false));
            sync();
            check_close("p17-w2 gqa W17 vs dense entry (" + tag + ")", w.out, dl<uint16_t>(ddense.view(), T * nq * HD),
                        5e-3, -1);
        }
        return w;
    };

    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";

        const uint32_t max_pages = 17u;  // 17 * 256 = 4352 > 4096
        const size_t   kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto     kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        KvDev          kv = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
            bool             tiny;
            bool             dense_gate;
            bool             with_ref;
        };
        std::vector<Named> cases;
        cases.push_back({"dense T=128", {{128, 0, 0}}, false, true, true});
        cases.push_back({"dense T=2051 (pos 0..2050)", {{2051, 0, 0}}, false, true, tp1});
        cases.push_back({"S=2051 dense T=48 (pos 2003..2050)", {{48, 2003, 0}}, false, true, true});
        cases.push_back({"T=2060 (pos 0..2059, last 9 sparse)", {{2060, 0, 0}}, false, false, tp1});
        cases.push_back({"S=2065 sparse T=37", {{37, 2028, 0}}, false, false, true});
        cases.push_back({"S=4096 sparse T=70", {{70, 4026, 0}}, false, false, true});
        cases.push_back({"tiny-list tails (n_keys <= 16 tiles) T=37 @ S=3000", {{37, 2963, 0}}, true, false, true});
        cases.push_back({"tiny-list tails multi-seq {23,1,18}", {{23, 2990, 0}, {1, 3000, 1}, {18, 3500, 1}}, true, false, true});
        cases.push_back({"mixed dense+sparse multi-seq {23,1,18,33}",
                         {{23, 2040, 0}, {1, 3000, 1}, {18, 100, 1}, {33, 3500, 0}}, false, false, true});

        for (const auto& nc : cases) {
            const Case   c = build(nc.seqs, nc.tiny);
            const size_t T = c.T;
            const auto   q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
            auto b = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify(nc.name + " " + tp, gd, c, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view(), nc.dense_gate,
                   nc.with_ref);
        }

        // page_tokens = 16 (257 pages / slot): non-pow2-aligned page crossings, mixed dense + sparse, tiny tails.
        {
            const uint32_t pt = 16u, mp = 4096u / pt + 1u;
            const size_t   kn16 = size_t(2) * mp * pt * nkv * 256u;
            const auto     k16 = rand_bf16(r, kn16, 1.0), v16 = rand_bf16(r, kn16, 1.0);
            KvDev          kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pt);
            for (const bool tiny : {false, true}) {
                const Case   c = build({{37, 2464, 0}, {23, 2040, 1}, {18, 100, 1}}, tiny);
                const size_t T = c.T;
                const auto   q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
                auto b = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
                auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);
                verify(std::string("page_tokens=16 mixed {37,23,18}") + (tiny ? " tiny" : "") + " " + tp, gd, c, b.b,
                       kv16.view, dq.view(), dg.view(), dsel.view(), dcnt.view(), false, true);
            }
        }
    }

    // ---- in-process env toggle (override -1): setenv switches the W17 / W15 instantiation at the next launch ----
    {
        GqaDims      gd{};
        const size_t nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const size_t kn = size_t(2) * 17u * 256u * nkv * 256u;
        const auto   kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        KvDev        kv = make_kv(2, 17u, &kinit, &vinit, uint32_t(nkv));
        const Case   c  = build({{37, 2963, 0}}, true);
        const size_t T  = c.T;
        const auto   q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
        auto b = make_batch(c.cu, std::vector<int32_t>(1, -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
        auto dq = dup(q), dg = dup(gate), dsel = dup(c.sel), dcnt = dup(c.cnt);

        setenv("MAGNETO_Q4_GQA_W17", "0", 1);
        const RunOut e0 = run(-1, gd, T, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        setenv("MAGNETO_Q4_GQA_W17", "1", 1);
        const RunOut e1 = run(-1, gd, T, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        unsetenv("MAGNETO_Q4_GQA_W17");
        const RunOut ed = run(-1, gd, T, b.b, kv.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        std::printf("  %s p17-w2 gqa env toggle: W17=0 -> l17 %llu, W17=1 -> l17 %llu, unset -> l17 %llu\n",
                    (e0.l17 == 0u && e1.l17 == 1u && ed.l17 == 1u) ? "ok  " : "FAIL",
                    static_cast<unsigned long long>(e0.l17), static_cast<unsigned long long>(e1.l17),
                    static_cast<unsigned long long>(ed.l17));
        CHECK(e0.l17 == 0u && e0.l15 == 1u);
        CHECK(e1.l17 == 1u && e1.l15 == 1u);
        CHECK(ed.l17 == 1u);  // default on
        check_bits("p17-w2 gqa env W17=0 == W17=1", e0.out.data(), e1.out.data(), e0.out.size() * 2u);
        check_bits("p17-w2 gqa env default == W17=1", ed.out.data(), e1.out.data(), ed.out.size() * 2u);
    }

    // ---- KV modes 1 / 2 (FP8 E4M3 / INT8) through Qwen4StatePool: sparse W17 0 / 1 0-bit + dense gate (exact-dense <= 2051) ----
    for (int mode = 1; mode < 3; ++mode) {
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
        const std::string kvm = mode == 1 ? "kv_fp8" : "kv_q8";

        const auto qg = rand_bf16(r, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(r, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(r, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(r, HD, -0.4, 0.4), kw = uni_bf16(r, HD, -0.4, 0.4);
        auto       dqg = dup(qg), dk = dup(kr), dv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t row = uint64_t(nq) * HD * 2u;
        auto           dq = dalloc(S * row), dg = dalloc(S * row);
        auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, 0));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                              kv, dq.view(), dg.view()));
        sync();
        const auto qall = dl<uint16_t>(dq.view(), size_t(S) * nq * HD);
        const auto gall = dl<uint16_t>(dg.view(), size_t(S) * nq * HD);

        struct Sub {
            const char* name;
            Seq         s;
            bool        dense;
        };
        const Sub subs[] = {{"sparse T=20 @2540", {20, int32_t(S) - 20, 0}, false},
                            {"dense T=20 @2031..2050", {20, 2031, 0}, true},
                            {"dense T=20 @0 (tail tile)", {20, 0, 0}, true}};
        for (const Sub& sb : subs) {
            const Case   c = build({sb.s}, false);
            const size_t T = c.T;
            std::vector<uint16_t> qh(T * nq * HD), gh(T * nq * HD);
            for (size_t t = 0; t < T; ++t) {
                std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
            }
            auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            auto b = make_batch(c.cu, std::vector<int32_t>(1, -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            verify(kvm + " " + sb.name, gd, c, b.b, kv, dqt.view(), dgt.view(), dsel.view(), dcnt.view(), sb.dense, false);
        }
    }
}

// ================================================ dense Class-F GQA (launch_gqa_dense_attn_gate) ================================================
[[maybe_unused]] void p17w2_dense_test() {
    std::printf("[p17-w2] dense GQA (k_gqa_attn_wmma_w17) W17 = 0 vs 1: 0-bit, tail tiles, TP=1 / TP=2, multi-seq, serial ref\n");
    P17w2EnvGuard env_guard("MAGNETO_Q4_GQA_W17");
    struct Reset {
        ~Reset() { qwen4_gqa_set_w17_override_for_test(-1); }
    } reset_guard;

    Rng          r(0x17F2CULL);
    const size_t HD = 256;
    struct Seq {
        int32_t len, pos0, slot;
    };
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";
        const uint32_t    max_pages = 17u;
        const size_t      kn = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto        kinit = rand_bf16(r, kn, 1.0), vinit = rand_bf16(r, kn, 1.0);
        KvDev             kv = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
        };
        const std::vector<Named> cases = {
            {"T=5 (kmax 4)", {{5, 0, 0}}},
            {"T=16 (kmax 15: half tile)", {{16, 0, 0}}},
            {"T=17 (kmax 16: full tile)", {{17, 0, 0}}},
            {"T=33 (1-key tail tile)", {{33, 0, 0}}},
            {"T=37", {{37, 0, 0}}},
            {"T=128", {{128, 0, 0}}},
            {"T=512", {{512, 0, 0}}},
            {"T=2051", {{2051, 0, 0}}},
            {"T=48 @2003 (ends 2050)", {{48, 2003, 0}}},
            {"T=20 @3000 (long ctx)", {{20, 3000, 1}}},
            {"multi-seq {19,1,33}", {{19, 2000, 0}, {1, 700, 1}, {33, 2018, 1}}},
        };
        for (const auto& nc : cases) {
            std::vector<int32_t> cu{0}, pos, slot;
            for (const auto& s : nc.seqs) {
                cu.push_back(cu.back() + s.len);
                for (int32_t i = 0; i < s.len; ++i) {
                    pos.push_back(s.pos0 + i);
                    slot.push_back(s.slot);
                }
            }
            const size_t T = size_t(cu.back());
            const auto   q = rand_bf16(r, T * nq * HD, 1.0), gate = rand_bf16(r, T * nq * HD, 1.5);
            auto b = make_batch(cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), pos, slot);
            auto dq = dup(q), dg = dup(gate);
            const std::string tag = nc.name + " " + tp;
            struct Out {
                std::vector<uint16_t> o;
                uint64_t              dl = 0;
            };
            auto run = [&](int w17) {
                auto out = dalloc(T * nq * HD * 2u), ws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
                CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, T * nq * HD * 2u));
                qwen4_gqa_set_w17_override_for_test(w17);
                qwen4_gqa_reset_w17_launches_for_test();
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, out.view(), ws.view(),
                                                    false));
                sync();
                Out o;
                o.dl = qwen4_gqa_w17_dense_launches_for_test();
                qwen4_gqa_set_w17_override_for_test(-1);
                o.o = dl<uint16_t>(out.view(), T * nq * HD);
                return o;
            };
            const Out a = run(0), w = run(1), w2 = run(1);
            CHECK(a.dl == 0u);
            CHECK(w.dl == 1u);
            size_t bad = 0;
            for (const uint16_t x : w.o) bad += std::isfinite(double(b2f(x))) ? 0u : 1u;
            const bool same = p17w2_same(a.o, w.o);
            std::printf("  %s p17-w2 dense %s W17 vs legacy: %s nonfinite=%zu\n", (same && bad == 0u) ? "ok  " : "FAIL",
                        tag.c_str(), same ? "0-bit" : "DIFF", bad);
            CHECK(bad == 0u);
            CHECK(same);
            check_bits(("p17-w2 dense deterministic (" + tag + ")").c_str(), w2.o.data(), w.o.data(), w.o.size() * 2u);
            {  // HipGraph capture of the W17 dense dispatch + 2 replays, bitwise == eager W17
                auto out_g = dalloc(T * nq * HD * 2u), ws_g = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
                std::unique_ptr<HipGraphExec> exec;
                qwen4_gqa_set_w17_override_for_test(1);
                qwen4_gqa_reset_w17_launches_for_test();
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, out_g.view(),
                                                    ws_g.view(), false));
                CHECK_OK(gpu.st->end_capture(&exec));
                const uint64_t captured = qwen4_gqa_w17_dense_launches_for_test();
                qwen4_gqa_set_w17_override_for_test(-1);
                CHECK(captured == 1u);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, T * nq * HD * 2u));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto g = dl<uint16_t>(out_g.view(), T * nq * HD);
                        check_bits(("p17-w2 dense HipGraph replay " + std::to_string(rep) + " == eager W17 (" + tag + ")").c_str(),
                                   g.data(), w.o.data(), w.o.size() * 2u);
                    }
                }
            }
            auto dref = dalloc(T * nq * HD * 2u);
            CHECK_OK(launch_gqa_dense_attn_gate_ref(*gpu.st, b.b, gd, dq.view(), dg.view(), kv.view, dref.view()));
            sync();
            check_close("p17-w2 dense W17 vs serial ref (" + tag + ")", w.o, dl<uint16_t>(dref.view(), T * nq * HD), 5e-3, -1);
        }
    }
}

// ================================================ GDN ================================================
[[maybe_unused]] void p17w2_gdn_test() {
    std::printf("[p17-w2] GDN W17 modes 0 / 1 / 2 / 3 (prep_w10<true>, scan<6,true,true,true>): 0-bit o / S / workspace, FP64 ref, setenv, HipGraph\n");
    P17w2EnvGuard env_guard("MAGNETO_Q4_GDN_W17");
    struct Reset {
        ~Reset() {
            gdn_set_w17_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
        }
    } reset_guard;
    // Default-dispatch assumptions of this test: no legacy stage / W15 / W16 selection in the environment.
    const char* const kPinEnv[] = {"MAGNETO_Q4_GDN_W16", "MAGNETO_Q4_GDN_W15", "MAGNETO_Q4_GDN_FAST_PREFILL",
                                   "MAGNETO_Q4_GDN_W7_OPT", "MAGNETO_Q4_GDN_W8_OPT", "MAGNETO_Q4_GDN_W10_PREP",
                                   "MAGNETO_Q4_GDN_PREP_W13", "MAGNETO_Q4_GDN_SCAN_W12"};
    for (const char* e : kPinEnv) {
        if (std::getenv(e) != nullptr) {
            std::printf("  skip p17-w2 gdn: %s is set (W17 only engages on the unpinned default dispatch)\n", e);
            return;
        }
    }

    Rng                r(0x17F2BULL);
    constexpr size_t   kIn     = 2;
    constexpr size_t   kMaxSeq = 4;
    constexpr uint64_t kGuard  = 4096;
    struct Case {
        const char*          tag;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        int                  sub;    // sub-chunk override: 0 = one slice, -1 = default (512)
        bool                 graph;  // HipGraph capture + replay (single-slice cases)
    };
    const std::vector<Case> cases = {
        {"T=64", {0, 64}, {0}, 0, true},
        {"T=100 (tail)", {0, 100}, {1}, 0, true},
        {"T=128 fresh", {0, 128}, {-1}, 0, true},
        {"T=1024 sub=0", {0, 1024}, {0}, 0, false},
        {"T=1024 (sub 512)", {0, 1024}, {1}, -1, false},
        {"ragged tails {37,128,95}", {0, 37, 165, 260}, {1, 0, -1}, 0, true},
    };
    GdnDims d;
    d.num_k_heads = 8u;
    d.num_v_heads = 16u;
    const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;

    for (const auto& tc : cases) {
        auto                dstate = dalloc((kIn + 2u * kMaxSeq) * rec);
        const SlotStateView sv{dstate.view(), rec};
        std::vector<std::vector<float>> inits(kIn, std::vector<float>(SZ));
        for (size_t i = 0; i < kIn; ++i) {
            for (auto& x : inits[i]) x = static_cast<float>(r.gauss() * 0.1);
            upload_bytes(dstate.view(i * rec, rec), inits[i].data(), rec);
        }
        const size_t T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        CHECK(tc.sin_rec.size() == ns && ns <= kMaxSeq);
        const GdnIn          in = gdn_gen(r, T, d);
        const GdnDev         dv = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(kIn + kMaxSeq + s);
        auto           b    = make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto           o_chk = dalloc(T * orow);
        const uint64_t wsb   = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws    = dalloc(wsb + kGuard, false);

        struct Res {
            std::vector<uint16_t>           o;
            std::vector<std::vector<float>> s;
            std::vector<float>              ws;
            bool                            guard_ok = true;
            uint64_t                        prep_l   = 0;
            uint64_t                        scan_l   = 0;
        };
        auto launch = [&]() {
            return launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                              dv.v.view(0, T * qrow), dv.beta.view(0, T * brow), dv.g.view(0, T * brow), sv,
                                              o_chk.view(0, T * orow), ws.view(0, wsb));
        };
        // w17: override 0 / 1 / 2 / 3, or -1 = environment.
        auto run_mode = [&](int w17) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb + kGuard));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuard), 0xA5, kGuard));
            CHECK_OK(gpu.st->memset_async(o_chk.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view((kIn + kMaxSeq) * rec, kMaxSeq * rec), 0xFF, kMaxSeq * rec));
            gdn_set_w17_override_for_test(w17);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            qwen4_gdn_reset_w17_launches_for_test();
            CHECK_OK(launch());
            sync();
            Res res;
            res.prep_l = qwen4_gdn_w17_prep_launches_for_test();
            res.scan_l = qwen4_gdn_w17_scan_launches_for_test();
            gdn_set_w17_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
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

        const Res m0 = run_mode(0);
        const Res m1 = run_mode(1);
        const Res m2 = run_mode(2);
        const Res m3 = run_mode(3);
        const Res m1b = run_mode(1);
        // launch counters per mode (one launch per sub-chunk slice)
        CHECK(m0.prep_l == 0u && m0.scan_l == 0u);
        CHECK(m1.prep_l >= 1u && m1.scan_l == m1.prep_l);
        CHECK(m2.prep_l == m1.prep_l && m2.scan_l == 0u);
        CHECK(m3.prep_l == 0u && m3.scan_l == m1.scan_l);
        bool   s_eq      = true;
        bool   o_eq      = true;
        bool   ws_eq     = true;
        size_t nonfinite = 0;
        for (const Res* m : {&m1, &m2, &m3, &m1b}) {
            o_eq  = o_eq && p17w2_same(m0.o, m->o);
            ws_eq = ws_eq && p17w2_same(m0.ws, m->ws);
            for (size_t s = 0; s < ns; ++s) s_eq = s_eq && p17w2_same(m0.s[s], m->s[s]);
        }
        for (size_t s = 0; s < ns; ++s) {
            for (const float x : m1.s[s]) nonfinite += std::isfinite(x) ? 0u : 1u;
        }
        for (const uint16_t x : m1.o) nonfinite += std::isfinite(double(b2f(x))) ? 0u : 1u;
        const bool guards = m0.guard_ok && m1.guard_ok && m2.guard_ok && m3.guard_ok && m1b.guard_ok;
        const P17w2Diff od = p17w2_diff_bf16(m1.o, m0.o);
        const bool pass = s_eq && o_eq && ws_eq && nonfinite == 0u && guards;
        std::printf("  %s p17-w2 gdn %-24s modes 1/2/3 vs 0: o %s S %s ws %s | o rel %.2e max_abs %.2e | nonfinite %zu | guard %s | "
                    "launches prep %llu scan %llu\n",
                    pass ? "ok  " : "FAIL", tc.tag, o_eq ? "bit-eq" : "DIFF", s_eq ? "bit-eq" : "DIFF",
                    ws_eq ? "bit-eq" : "DIFF", od.rel, od.max_abs, nonfinite, guards ? "ok" : "OVERRUN",
                    static_cast<unsigned long long>(m1.prep_l), static_cast<unsigned long long>(m1.scan_l));
        CHECK(s_eq);
        CHECK(o_eq);
        CHECK(ws_eq);
        CHECK(nonfinite == 0u);
        CHECK(guards);

        // ---- FP64 token-by-token recurrent reference (o of every token, S after the last token of every sequence) ----
        {
            std::vector<double>              o64(T * ROW, 0.0);
            std::vector<std::vector<double>> s64(ns);
            for (size_t s = 0; s < ns; ++s) {
                std::vector<double> S(SZ, 0.0);
                if (tc.sin_rec[s] >= 0) {
                    for (size_t i = 0; i < SZ; ++i) S[i] = double(inits[size_t(tc.sin_rec[s])][i]);
                }
                for (size_t t = size_t(tc.cu[s]); t < size_t(tc.cu[s + 1]); ++t) {
                    gdn_ref_step(S, &in.q[t * ROW], &in.k[t * ROW], &in.v[t * ROW], &in.beta[t * nv], &in.g[t * nv], nv,
                                 &o64[t * ROW]);
                }
                s64[s] = std::move(S);
            }
            std::vector<float> of(m1.o.size());
            for (size_t i = 0; i < of.size(); ++i) of[i] = b2f(m1.o[i]);
            const double ro64 = rel_l2(of.data(), o64.data(), o64.size());
            double       rs64 = 0.0;
            for (size_t s = 0; s < ns; ++s) rs64 = std::max(rs64, rel_l2(m1.s[s].data(), s64[s].data(), SZ));
            // G0-Q gates of the chunk-64 prefill test: o vs FP64 <= 2.5e-3, S vs FP64 <= 5e-4.
            std::printf("  %s p17-w2 gdn %-24s W17 vs FP64 recurrent: o rel_l2 %.3e (<= 2.5e-3)  S rel_l2 %.3e (<= 5e-4)\n",
                        (ro64 <= 2.5e-3 && rs64 <= 5e-4) ? "ok  " : "FAIL", tc.tag, ro64, rs64);
            CHECK(ro64 <= 2.5e-3);
            CHECK(rs64 <= 5e-4);
        }

        if (&tc == &cases.front() || &tc == &cases.back()) {  // in-process env toggle (override -1)
            const char* const modes[] = {"0", "1", "2", "3"};
            for (int mi = 0; mi < 4; ++mi) {
                setenv("MAGNETO_Q4_GDN_W17", modes[mi], 1);
                CHECK(qwen4_gdn_w17_mode_for_test() == mi);
                const Res e = run_mode(-1);
                const bool counters_ok = (mi == 0) ? (e.prep_l == 0u && e.scan_l == 0u)
                                       : (mi == 1) ? (e.prep_l >= 1u && e.scan_l >= 1u)
                                       : (mi == 2) ? (e.prep_l >= 1u && e.scan_l == 0u)
                                                   : (e.prep_l == 0u && e.scan_l >= 1u);
                const bool bits_ok = p17w2_same(e.o, m0.o) && p17w2_same(e.ws, m0.ws);
                std::printf("  %s p17-w2 gdn %-24s setenv W17=%s: prep %llu scan %llu launches, bits %s\n",
                            (counters_ok && bits_ok) ? "ok  " : "FAIL", tc.tag, modes[mi],
                            static_cast<unsigned long long>(e.prep_l), static_cast<unsigned long long>(e.scan_l),
                            bits_ok ? "== W17=0" : "DIFF");
                CHECK(counters_ok);
                CHECK(bits_ok);
            }
            unsetenv("MAGNETO_Q4_GDN_W17");
            CHECK(qwen4_gdn_w17_mode_for_test() == 1);
            const Res ed = run_mode(-1);
            CHECK(ed.prep_l >= 1u && ed.scan_l >= 1u);  // default = prep + scan
            CHECK(p17w2_same(ed.o, m0.o) && p17w2_same(ed.ws, m0.ws));
        }

        // ---- HipGraph: capture the default-on (mode 1) prefill (single slice), replay twice; o and every S bitwise == eager ----
        if (tc.graph) {
            std::unique_ptr<HipGraphExec> exec;
            gdn_set_w17_override_for_test(1);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            qwen4_gdn_reset_w17_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch());
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t cap_p = qwen4_gdn_w17_prep_launches_for_test(), cap_s = qwen4_gdn_w17_scan_launches_for_test();
            gdn_set_w17_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
            CHECK(cap_p == 1u && cap_s == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(o_chk.view(), 0xFF, T * orow));
                    CHECK_OK(gpu.st->memset_async(dstate.view((kIn + kMaxSeq) * rec, kMaxSeq * rec), 0xFF, kMaxSeq * rec));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    bool eq = p17w2_same(dl<uint16_t>(o_chk.view(), T * ROW), m1.o);
                    for (size_t s = 0; s < ns; ++s) {
                        eq = eq && p17w2_same(dl<float>(dstate.view((kIn + kMaxSeq + s) * rec, rec), SZ), m1.s[s]);
                    }
                    std::printf("  %s p17-w2 gdn %-24s HipGraph replay %d == eager W17\n", eq ? "ok  " : "FAIL", tc.tag, rep);
                    CHECK(eq);
                }
                CHECK(qwen4_gdn_w17_prep_launches_for_test() == cap_p);  // replay does not re-enqueue on the host
                CHECK(qwen4_gdn_w17_scan_launches_for_test() == cap_s);
            }
        }
    }
}

[[maybe_unused]] void p17w2_attn_gdn_test() {
    p17w2_gqa_test();
    p17w2_dense_test();
    p17w2_gdn_test();
}
