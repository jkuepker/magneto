// models/qwen4/tests/test_p18_w2_fuse.inc — [p18w2] decode / verify (R = 1..8) macro-fusions (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after the p17 .inc files). The owner of
// that file must add:
//     #include "test_p18_w2_fuse.inc"
//     test_p18_w2_fuse();                          (in `main`, after the p17 tests)
// Every declaration it needs is in `qwen4_kernels.hpp` (namespace magneto::qwen4).
//
//   [p18w2-1] MAGNETO_Q4_GDN_AB_MT_P18: `launch_gdn_ab_t1_step_p18` (T == num_seqs) / `launch_gdn_ab_mt_step_p18` (T <= 16) are 0-bit-diff
//             (conv records, recurrent records, o) vs `launch_q4_gdn_ab_bf16` + `launch_gdn_fused_t1_step` / `launch_gdn_fused_mt_step`
//             for nk / nv in {8 / 16, 16 / 32}, several sequence layouts incl. in-place records; knob / support / launch counter;
//             HipGraph capture + replay.
//   [p18w2-2] MAGNETO_Q4_ROUTER_P18: `k_q4_router_topk_p18` is 0-bit-diff (logits, ids, weights) vs the w15 kernel for M = 1..16, ties /
//             all-zero rows, renorm on / off; the shared workspace stays self-reset (done[0..16] == 0) while w15 and p18 alternate on
//             ONE workspace; the w15 launcher dispatches to p18 while the knob is on; HipGraph replay.
//   [p18w2-3] MAGNETO_Q4_GQA_FUSE_P18: `launch_gqa_rope_qsa_update_p18` (+ `launch_qsa_score_select_p18`) is 0-bit-diff (q, gate, paged
//             KV cache, iq, ik, pending ring, compressed groups, scores, sel_idx, sel_count) vs `launch_gqa_split_q_gate_rope` +
//             `launch_qsa_index_and_select_ex` for T = 1..16 at several positions (incl. group-completing / ring-wrapping ones and a
//             > 2051-token context that exercises the score kernels); knob / support / counter.
//   [p18w2-4] rows_exact: row t of the fused GDN T=1-per-seq launch == the same row alone (R = 1 / 4 / 8).

struct P18W2GdnOut {
    std::vector<uint16_t> conv, o;
    std::vector<float>    st;
};

[[maybe_unused]] void p18w2_gdn_ab() {
    std::printf("[p18w2-1] GDN_AB_MT_P18 (gdn_ab + t1 / mt step in one launch) vs k_q4_gdn_ab_bf16 + step: 0-bit-diff\n");
    gdn_set_ab_mt_p18_override_for_test(0);
    CHECK(!q4_gdn_ab_mt_p18_enabled());
    gdn_set_ab_mt_p18_override_for_test(1);
    CHECK(q4_gdn_ab_mt_p18_enabled());
    gdn_set_ab_mt_p18_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_AB_MT_P18") == nullptr) CHECK(q4_gdn_ab_mt_p18_enabled());

    constexpr uint32_t K = 2048u;
    Rng                rg(0x18A2B000ULL);
    struct Cfg {
        std::vector<int32_t> lens;     // tokens per sequence
        bool                 inplace;  // seq_state_in == tok_state_out == the sequence's own record
    };
    const std::vector<Cfg> t1_cfgs = {{{1}, false},       {{1, 1}, false},       {{1, 1, 1, 1}, false}, {{1, 1, 1, 1}, true},
                                      {{1, 1, 1, 1, 1, 1, 1, 1}, false},         {{1, 1, 1, 1, 1, 1, 1, 1}, true}};
    const std::vector<Cfg> mt_cfgs = {{{2}, false}, {{3}, false},    {{4}, true},           {{5}, false},
                                      {{8}, false}, {{1, 2, 3, 2}, false}, {{1, 3, 4}, false}, {{16}, true}};
    struct Dims {
        uint32_t nk, nv;
    };
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}}) {
        GdnDims d;
        d.num_k_heads  = dd.nk;
        d.num_v_heads  = dd.nv;
        const uint32_t nv    = dd.nv;
        const uint32_t C     = d.conv_channels();
        const uint64_t rec_f = uint64_t(nv) * 128u * 128u;
        const uint64_t crec  = q4_align256(uint64_t(kQ4GdnConvHistory) * C * 2u);
        const auto     cw    = rand_bf16(rg, size_t(C) * kQ4GdnConvK, 0.5);
        const auto     A_log = uni_bf16(rg, nv, -1.0, 1.5);
        const auto     dtb   = uni_bf16(rg, nv, -1.0, 1.0);
        auto           dcw = dup(cw), dA = dup(A_log), ddt = dup(dtb);
        auto           dwa = dup(rand_bf16(rg, size_t(nv) * K, 0.08)), dwb = dup(rand_bf16(rg, size_t(nv) * K, 0.08));

        for (const bool t1 : {true, false}) {
            for (const auto& c : (t1 ? t1_cfgs : mt_cfgs)) {
                const uint32_t       S = uint32_t(c.lens.size());
                std::vector<int32_t> cu(S + 1u, 0), sin(S);
                for (uint32_t s = 0; s < S; ++s) cu[s + 1u] = cu[s] + c.lens[s];
                const uint32_t       T = uint32_t(cu[S]), R = S + T;
                std::vector<int32_t> sout(T), pos(T), slot(T, 0);
                for (uint32_t s = 0; s < S; ++s) {
                    sin[s] = (s == 0u && !c.inplace) ? -1 : int32_t(s);
                    for (int32_t t = cu[s]; t < cu[s + 1u]; ++t) sout[uint32_t(t)] = c.inplace ? int32_t(s) : int32_t(S) + t;
                }
                for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(t);
                auto b = make_batch(cu, sin, sout, pos, slot);
                CHECK(t1 ? (T == S) : gdn_fused_mt_step_supported(b.b, d));

                const auto         conv0 = rand_bf16(rg, size_t(R) * (crec / 2u), 1.0);
                std::vector<float> st0(size_t(R) * rec_f, 0.0f);
                for (size_t i = 0; i < size_t(S) * rec_f; ++i) st0[i] = static_cast<float>(rg.gauss() * 0.1);
                const auto qkv = rand_bf16(rg, size_t(T) * C, 1.0), xh = rand_bf16(rg, size_t(T) * K, 1.0);
                auto       dqkv = dup(qkv), dx = dup(xh);

                // mode 0: launch_q4_gdn_ab_bf16 + (t1 | mt) step; mode 1: the fused P18 launch.
                const auto run = [&](int mode) {
                    P18W2GdnOut o;
                    auto cv = dup(conv0), sv = dup(st0), ws = dalloc(gdn_conv_workspace_bytes(T, d));
                    auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                    auto da = dalloc(size_t(T) * nv * 2u), db = dalloc(size_t(T) * nv * 2u);
                    const SlotStateView csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                    if (mode == 0) {
                        CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, dx.view(), dwa.view(), dwb.view(), da.view(), db.view(), T, nv,
                                                       K));
                        if (t1) {
                            CHECK_OK(launch_gdn_fused_t1_step(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                              dA.view(), ddt.view(), csv, ssv, oo.view()));
                        } else {
                            gdn_set_fuse_conv_mt_override_for_test(1);
                            CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b.b, d, dqkv.view(), da.view(), db.view(), dcw.view(),
                                                              dA.view(), ddt.view(), csv, ssv, oo.view(), ws.view()));
                            gdn_set_fuse_conv_mt_override_for_test(-1);
                        }
                    } else {
                        gdn_set_ab_mt_p18_override_for_test(1);
                        const uint64_t c0 = q4_gdn_ab_mt_p18_launches_for_test();
                        CHECK((t1 ? gdn_ab_t1_step_p18_supported(b.b, d, dx.view(), dwa.view(), dwb.view(), K)
                                  : gdn_ab_mt_step_p18_supported(b.b, d, dx.view(), dwa.view(), dwb.view(), K)));
                        CHECK_OK(t1 ? launch_gdn_ab_t1_step_p18(*gpu.st, b.b, d, dx.view(), dwa.view(), dwb.view(), K,
                                                                dqkv.view(), dcw.view(), dA.view(), ddt.view(), csv, ssv,
                                                                oo.view())
                                    : launch_gdn_ab_mt_step_p18(*gpu.st, b.b, d, dx.view(), dwa.view(), dwb.view(), K,
                                                                dqkv.view(), dcw.view(), dA.view(), ddt.view(), csv, ssv,
                                                                oo.view()));
                        CHECK(q4_gdn_ab_mt_p18_launches_for_test() == c0 + 1u);
                        gdn_set_ab_mt_p18_override_for_test(-1);
                    }
                    sync();
                    o.conv = dl<uint16_t>(cv.view(), conv0.size());
                    o.st   = dl<float>(sv.view(), st0.size());
                    o.o    = dl<uint16_t>(oo.view(), size_t(T) * d.v_dim());
                    return o;
                };
                const std::string tg = std::string(t1 ? " t1" : " mt") + " nk=" + std::to_string(dd.nk) + " nv=" +
                                       std::to_string(nv) + " T=" + std::to_string(T) + " seqs=" + std::to_string(S) +
                                       (c.inplace ? " in-place" : "");
                const P18W2GdnOut ref = run(0), fused = run(1);
                check_bits(("p18w2 gdn conv records" + tg).c_str(), fused.conv.data(), ref.conv.data(), ref.conv.size() * 2u);
                check_bits(("p18w2 gdn state records" + tg).c_str(), fused.st.data(), ref.st.data(), ref.st.size() * 4u);
                check_bits(("p18w2 gdn o" + tg).c_str(), fused.o.data(), ref.o.data(), ref.o.size() * 2u);

                // knob off / unsupported hidden: reported unsupported, launcher rejects (the caller keeps the unfused path).
                if (c.lens.size() == 1u && T == 1u) {
                    gdn_set_ab_mt_p18_override_for_test(0);
                    CHECK(!gdn_ab_t1_step_p18_supported(b.b, d, dx.view(), dwa.view(), dwb.view(), K));
                    CHECK(!gdn_ab_mt_step_p18_supported(b.b, d, dx.view(), dwa.view(), dwb.view(), K));
                    gdn_set_ab_mt_p18_override_for_test(1);
                    CHECK(!gdn_ab_t1_step_p18_supported(b.b, d, dx.view(), dwa.view(), dwb.view(), 1024u));
                    CHECK(!gdn_ab_t1_step_p18_supported(b.b, d, dx.view(), dwa.view(), dwb.view().slice(2, 0), K));
                    gdn_set_ab_mt_p18_override_for_test(-1);
                }

                // HipGraph: capture the fused launch once, replay twice with fresh x / qkv and reset records.
                if (dd.nk == 8u && !c.inplace && S == 1u && (T == 1u || T == 4u || T == 8u)) {
                    auto cv = dup(conv0), sv = dup(st0);
                    auto oo = dalloc(size_t(T) * d.v_dim() * 2u);
                    auto gq = dup(qkv), gx = dup(xh);
                    const SlotStateView           csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                    std::unique_ptr<HipGraphExec> exec;
                    gdn_set_ab_mt_p18_override_for_test(1);
                    CHECK_OK(gpu.st->begin_capture());
                    CHECK_OK(t1 ? launch_gdn_ab_t1_step_p18(*gpu.st, b.b, d, gx.view(), dwa.view(), dwb.view(), K, gq.view(),
                                                            dcw.view(), dA.view(), ddt.view(), csv, ssv, oo.view())
                                : launch_gdn_ab_mt_step_p18(*gpu.st, b.b, d, gx.view(), dwa.view(), dwb.view(), K, gq.view(),
                                                            dcw.view(), dA.view(), ddt.view(), csv, ssv, oo.view()));
                    CHECK_OK(gpu.st->end_capture(&exec));
                    gdn_set_ab_mt_p18_override_for_test(-1);
                    CHECK(exec != nullptr && exec->valid());
                    if (exec != nullptr && exec->valid()) {
                        for (int rep = 0; rep < 2; ++rep) {
                            const auto nq_ = rand_bf16(rg, size_t(T) * C, 1.0), nx_ = rand_bf16(rg, size_t(T) * K, 1.0);
                            upload_bytes(gq.view(), nq_.data(), nq_.size() * 2u);
                            upload_bytes(gx.view(), nx_.data(), nx_.size() * 2u);
                            upload_bytes(cv.view(), conv0.data(), conv0.size() * 2u);
                            upload_bytes(sv.view(), st0.data(), st0.size() * 4u);
                            CHECK_OK(gpu.st->launch_graph(*exec));
                            sync();
                            // eager unfused reference on the same fresh inputs
                            auto rcv = dup(conv0), rsv = dup(st0), rws = dalloc(gdn_conv_workspace_bytes(T, d));
                            auto roo = dalloc(size_t(T) * d.v_dim() * 2u);
                            auto da = dalloc(size_t(T) * nv * 2u), db = dalloc(size_t(T) * nv * 2u);
                            auto rq = dup(nq_), rx = dup(nx_);
                            const SlotStateView rcsv{rcv.view(), crec}, rssv{rsv.view(), rec_f * 4u};
                            CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, rx.view(), dwa.view(), dwb.view(), da.view(), db.view(), T,
                                                           nv, K));
                            if (t1) {
                                CHECK_OK(launch_gdn_fused_t1_step(*gpu.st, b.b, d, rq.view(), da.view(), db.view(), dcw.view(),
                                                                  dA.view(), ddt.view(), rcsv, rssv, roo.view()));
                            } else {
                                gdn_set_fuse_conv_mt_override_for_test(1);
                                CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b.b, d, rq.view(), da.view(), db.view(), dcw.view(),
                                                                  dA.view(), ddt.view(), rcsv, rssv, roo.view(), rws.view()));
                                gdn_set_fuse_conv_mt_override_for_test(-1);
                            }
                            sync();
                            const std::string gt = tg + " graph replay " + std::to_string(rep);
                            check_bits(("p18w2 gdn conv" + gt).c_str(), dl<uint16_t>(cv.view(), conv0.size()).data(),
                                       dl<uint16_t>(rcv.view(), conv0.size()).data(), conv0.size() * 2u);
                            check_bits(("p18w2 gdn state" + gt).c_str(), dl<float>(sv.view(), st0.size()).data(),
                                       dl<float>(rsv.view(), st0.size()).data(), st0.size() * 4u);
                            check_bits(("p18w2 gdn o" + gt).c_str(),
                                       dl<uint16_t>(oo.view(), size_t(T) * d.v_dim()).data(),
                                       dl<uint16_t>(roo.view(), size_t(T) * d.v_dim()).data(),
                                       size_t(T) * d.v_dim() * 2u);
                        }
                    }
                }
            }
        }

        // [p18w2-4] rows_exact: R single-token sequences in ONE fused t1 launch == each row alone.
        for (const uint32_t Rn : {1u, 4u, 8u}) {
            std::vector<int32_t> cu(Rn + 1u), sin(Rn), sout(Rn);
            for (uint32_t j = 0; j <= Rn; ++j) cu[j] = int32_t(j);
            for (uint32_t j = 0; j < Rn; ++j) {
                sin[j]  = (j % 3u == 2u) ? -1 : int32_t(j);
                sout[j] = int32_t(Rn + j);
            }
            const uint32_t     NR    = 2u * Rn;
            const auto         conv0 = rand_bf16(rg, size_t(NR) * (crec / 2u), 1.0);
            std::vector<float> st0(size_t(NR) * rec_f, 0.0f);
            for (size_t i = 0; i < size_t(Rn) * rec_f; ++i) st0[i] = static_cast<float>(rg.gauss() * 0.1);
            const auto qkv = rand_bf16(rg, size_t(Rn) * C, 1.0), xh = rand_bf16(rg, size_t(Rn) * K, 1.0);
            auto       dqkv = dup(qkv), dx = dup(xh);
            const auto run_rows = [&](uint32_t row0, uint32_t rows) {
                std::vector<int32_t> c2(rows + 1u), s2(rows), o2(rows);
                for (uint32_t j = 0; j <= rows; ++j) c2[j] = int32_t(j);
                for (uint32_t j = 0; j < rows; ++j) {
                    s2[j] = sin[row0 + j];
                    o2[j] = sout[row0 + j];
                }
                auto bb = make_batch(c2, s2, o2, std::vector<int32_t>(rows, 0), std::vector<int32_t>(rows, 0));
                auto cv = dup(conv0), sv = dup(st0);
                auto oo = dalloc(size_t(rows) * d.v_dim() * 2u);
                const SlotStateView csv{cv.view(), crec}, ssv{sv.view(), rec_f * 4u};
                gdn_set_ab_mt_p18_override_for_test(1);
                CHECK_OK(launch_gdn_ab_t1_step_p18(*gpu.st, bb.b, d, dx.view(uint64_t(row0) * K * 2u, uint64_t(rows) * K * 2u),
                                                   dwa.view(), dwb.view(), K,
                                                   dqkv.view(uint64_t(row0) * C * 2u, uint64_t(rows) * C * 2u), dcw.view(),
                                                   dA.view(), ddt.view(), csv, ssv, oo.view()));
                gdn_set_ab_mt_p18_override_for_test(-1);
                sync();
                P18W2GdnOut o;
                o.conv = dl<uint16_t>(cv.view(), conv0.size());
                o.st   = dl<float>(sv.view(), st0.size());
                o.o    = dl<uint16_t>(oo.view(), size_t(rows) * d.v_dim());
                return o;
            };
            const P18W2GdnOut all = run_rows(0u, Rn);
            bool              ok  = true;
            for (uint32_t j = 0; j < Rn; ++j) {
                const P18W2GdnOut one = run_rows(j, 1u);
                const size_t      rec = Rn + j, ce = crec / 2u, oe = d.v_dim();
                ok = ok && std::memcmp(all.o.data() + size_t(j) * oe, one.o.data(), oe * 2u) == 0;
                ok = ok && std::memcmp(all.conv.data() + rec * ce, one.conv.data() + rec * ce, ce * 2u) == 0;
                ok = ok && std::memcmp(all.st.data() + rec * rec_f, one.st.data() + rec * rec_f, rec_f * 4u) == 0;
            }
            std::printf("  %s p18w2 rows_exact nk=%u nv=%u R=%u single-token seqs: batch row == row alone\n", ok ? "ok  " : "FAIL",
                        dd.nk, nv, Rn);
            CHECK(ok);
        }
    }
}

struct P18W2RouterOut {
    std::vector<float>   lg;
    std::vector<int32_t> ids;
    std::vector<float>   wts;
};

[[maybe_unused]] void p18w2_router() {
    std::printf("[p18w2-2] ROUTER_P18 (k_q4_router_topk_p18, one-ticket tail) vs w15: 0-bit-diff logits / ids / weights\n");
    q4_router_set_p18_override_for_test(0);
    CHECK(!q4_router_p18_enabled());
    q4_router_set_p18_override_for_test(1);
    CHECK(q4_router_p18_enabled());
    q4_router_set_p18_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_ROUTER_P18") == nullptr) CHECK(!q4_router_p18_enabled());

    constexpr uint32_t E = 256u, K = 2048u, kMax = 16u, kTopk = 8u;
    const uint64_t     ws_bytes = q4_router_wmma_fused_w15_ws_bytes();
    const uint64_t     done_off = 65536u;

    Rng  rg(0x18A2B100ULL);
    auto dw = dup(rand_bf16(rg, size_t(E) * K, 0.02));
    auto xb = rand_bf16(rg, size_t(kMax) * K, 1.0);
    // Row 3 all zero (every logit 0 -> a full tie: ids must come out in ascending expert order), row 5 == row 4 (identical rows).
    std::fill(xb.begin() + 3u * K, xb.begin() + 4u * K, uint16_t(0));
    std::copy(xb.begin() + 4u * K, xb.begin() + 5u * K, xb.begin() + 5u * K);
    auto dx = dup(xb);
    auto ws = dalloc(ws_bytes);  // ONE zeroed-once workspace shared by w15 and p18 (self-resetting contract)
    sync();

    const auto done_all_zero = [&](const char* what) {
        const auto d = dl<uint32_t>(ws.view(done_off, 17u * 4u), 17u);
        bool       z = true;
        for (const uint32_t v : d) z = z && (v == 0u);
        CHECK(z);
        if (!z) std::fprintf(stderr, "  p18w2 router: done[] not self-reset after %s\n", what);
    };
    // mode 0: w15 kernel (P18 off); 1: p18 via the w15 launcher (knob on); 2: launch_q4_router_topk_p18 directly.
    const auto run = [&](const DeviceBuffer& xin, uint32_t m, int mode, bool renorm) {
        auto dl_ = dalloc(size_t(kMax) * E * 4u), di = dalloc(size_t(kMax) * kTopk * 4u), dwt = dalloc(size_t(kMax) * kTopk * 4u);
        CHECK_OK(gpu.st->memset_async(dl_.view(), 0xA5, dl_.size()));
        CHECK_OK(gpu.st->memset_async(di.view(), 0xA5, di.size()));
        CHECK_OK(gpu.st->memset_async(dwt.view(), 0xA5, dwt.size()));
        const uint64_t p0 = q4_router_p18_launches_for_test();
        q4_router_set_p18_override_for_test(mode == 0 ? 0 : 1);
        if (mode == 2) {
            CHECK_OK(launch_q4_router_topk_p18(*gpu.st, xin.view(), dw.view(), dl_.view(), di.view(), dwt.view(), ws.view(), m,
                                               E, K, kTopk, renorm));
        } else {
            CHECK_OK(launch_q4_router_topk_bf16_wmma_w15(*gpu.st, xin.view(), dw.view(), dl_.view(), di.view(), dwt.view(),
                                                         ws.view(), m, E, K, kTopk, renorm));
        }
        q4_router_set_p18_override_for_test(-1);
        CHECK(q4_router_p18_launches_for_test() == p0 + (mode == 0 ? 0u : 1u));
        sync();
        done_all_zero(mode == 0 ? "w15" : "p18");
        P18W2RouterOut o;
        o.lg  = dl<float>(dl_.view(), size_t(m) * E);
        o.ids = dl<int32_t>(di.view(), size_t(m) * kTopk);
        o.wts = dl<float>(dwt.view(), size_t(m) * kTopk);
        return o;
    };
    const auto same = [&](const std::string& tag, const P18W2RouterOut& a, const P18W2RouterOut& e) {
        check_bits(("p18w2 router logits" + tag).c_str(), a.lg.data(), e.lg.data(), e.lg.size() * 4u);
        check_bits(("p18w2 router ids" + tag).c_str(), a.ids.data(), e.ids.data(), e.ids.size() * 4u);
        check_bits(("p18w2 router weights" + tag).c_str(), a.wts.data(), e.wts.data(), e.wts.size() * 4u);
    };

    for (const bool renorm : {true, false}) {
        for (const uint32_t m : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u}) {
            const std::string tag = " M=" + std::to_string(m) + (renorm ? "" : " no-renorm");
            const auto        ref = run(dx, m, 0, renorm);
            same(tag + " p18 (via w15 launcher)", run(dx, m, 1, renorm), ref);
            same(tag + " p18 (direct)", run(dx, m, 2, renorm), ref);
        }
    }
    // Every token alone (M = 1) == its row of the M = 16 launch (position independence), alternating kernels on one workspace.
    const auto ref16 = run(dx, kMax, 0, true);
    for (uint32_t t = 0u; t < kMax; ++t) {
        auto       one = dup(std::vector<uint16_t>(xb.begin() + size_t(t) * K, xb.begin() + size_t(t + 1u) * K));
        const auto o   = run(one, 1u, (t & 1u) ? 1 : 0, true);
        const auto tag = " token " + std::to_string(t) + " alone";
        check_bits(("p18w2 router logits" + tag).c_str(), o.lg.data(), ref16.lg.data() + size_t(t) * E, E * 4u);
        check_bits(("p18w2 router ids" + tag).c_str(), o.ids.data(), ref16.ids.data() + size_t(t) * kTopk, kTopk * 4u);
        check_bits(("p18w2 router weights" + tag).c_str(), o.wts.data(), ref16.wts.data() + size_t(t) * kTopk, kTopk * 4u);
    }
    {  // the all-zero row ties every expert: ids 0..7 ascending, weights 1 / 8 (renorm on) -- identical on both kernels
        const auto o = run(dx, kMax, 1, true);
        for (uint32_t j = 0; j < kTopk; ++j) CHECK(o.ids[3u * kTopk + j] == int32_t(j));
    }
    // HipGraph: capture p18 once, replay twice with fresh x; done[] must stay all zero between replays.
    {
        auto gx = dup(xb);
        auto gl = dalloc(size_t(kMax) * E * 4u), gi = dalloc(size_t(kMax) * kTopk * 4u), gw = dalloc(size_t(kMax) * kTopk * 4u);
        std::unique_ptr<HipGraphExec> exec;
        q4_router_set_p18_override_for_test(1);
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_router_topk_p18(*gpu.st, gx.view(), dw.view(), gl.view(), gi.view(), gw.view(), ws.view(), 8u, E, K,
                                           kTopk, true));
        CHECK_OK(gpu.st->end_capture(&exec));
        q4_router_set_p18_override_for_test(-1);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                const auto nx = rand_bf16(rg, size_t(kMax) * K, 1.0);
                upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                done_all_zero("graph replay");
                auto rx = dup(nx);
                const auto ref = run(rx, 8u, 0, true);
                P18W2RouterOut g;
                g.lg  = dl<float>(gl.view(), size_t(8u) * E);
                g.ids = dl<int32_t>(gi.view(), size_t(8u) * kTopk);
                g.wts = dl<float>(gw.view(), size_t(8u) * kTopk);
                same(" graph replay " + std::to_string(rep), g, ref);
            }
        }
    }
    {  // invalid arguments are rejected like the w15 launcher
        auto dsm = dalloc(size_t(kMax) * E * 4u), di = dalloc(size_t(kMax) * kTopk * 4u), dwt = dalloc(size_t(kMax) * kTopk * 4u);
        CHECK(!launch_q4_router_topk_p18(*gpu.st, dx.view(), dw.view(), dsm.view(), di.view(), dwt.view(), ws.view(0, ws_bytes - 4u),
                                         4u, E, K, kTopk, true).ok());
        CHECK(!launch_q4_router_topk_p18(*gpu.st, dx.view(), dw.view(), dsm.view(), di.view(), dwt.view(), ws.view(), 17u, E, K,
                                         kTopk, true).ok());
        CHECK(!launch_q4_router_topk_p18(*gpu.st, dx.view(), dw.view(), dsm.view(), di.view(), dwt.view(), ws.view(), 4u, 128u, K,
                                         kTopk, true).ok());
    }
}

struct P18W2GqaOut {
    std::vector<uint16_t> q, gate, iq, ik, pend, groups;
    std::vector<uint8_t>  k, v, ks, vs;  // raw cache bytes (BF16 / FP8 / INT8 codes) + the F32 scale pages
    std::vector<float>    scores;
    std::vector<int32_t>  sel, cnt;
};

[[maybe_unused]] void p18w2_gqa() {
    std::printf("[p18w2-3] GQA_FUSE_P18 (qk_norm_rope + QSA update in one launch) vs unfused: 0-bit-diff\n");
    gqa_set_fuse_p18_override_for_test(0);
    CHECK(!q4_gqa_fuse_p18_enabled());
    gqa_set_fuse_p18_override_for_test(1);
    CHECK(q4_gqa_fuse_p18_enabled());
    gqa_set_fuse_p18_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GQA_FUSE_P18") == nullptr) CHECK(q4_gqa_fuse_p18_enabled());

    // The merged launch replaces the W16 fused QSA update, so it is only supported (and only meaningful) while W16 is on.
    qsa_set_fuse_w16_override_for_test(1);
    struct W16Reset {
        ~W16Reset() { qsa_set_fuse_w16_override_for_test(-1); }
    } w16_reset;
    const GqaDims gd{};
    const QsaDims qd{};
    const size_t  nq = gd.num_q_heads, nkv = gd.num_kv_heads, HD = gd.head_dim;
    struct Case {
        uint32_t T;
        int32_t  pos0;
        uint32_t maxg;
        uint32_t max_ctx;
    };
    // pos0 chosen so groups complete (pos % 4 == 3) inside the batch, the pending ring wraps (pos + 16), and one case runs past
    // the 2051-token dense cutoff so k_qsa_score* runs in the tail.
    const std::vector<Case> cases = {{1, 0, 64, 0},   {1, 3, 64, 0},   {2, 2, 64, 0},   {4, 5, 64, 0},     {8, 13, 64, 0},
                                     {8, 61, 64, 0},  {16, 1, 64, 0},   {16, 14, 64, 0}, {16, 30, 64, 0},   {3, 2100, 600, 2400},
                                     {8, 2096, 600, 2400}};
    Rng                     rg(0x18A2B200ULL);
    // KV modes: 0 = BF16 (every case), 1 = FP8 E4M3 + scales, 2 = INT8 + scales (the short T > 1 cases; P14W2Kv is test_p14_w2.inc's).
    for (const uint32_t kvmode : {0u, 1u, 2u})
    for (const auto& c : cases) {
        if (kvmode != 0u && (c.max_ctx != 0u || c.T == 1u)) continue;
        const uint32_t T = c.T;
        const auto     qg = rand_bf16(rg, size_t(T) * nq * 2 * HD, 1.3), kraw = rand_bf16(rg, size_t(T) * nkv * HD, 1.3),
                       vraw = rand_bf16(rg, size_t(T) * nkv * HD, 1.0);
        const auto qw = uni_bf16(rg, HD, -0.5, 0.5), kw = uni_bf16(rg, HD, -0.5, 0.5);
        const auto iqk = rand_bf16(rg, size_t(T) * 640u, 1.2);
        const auto qlw = uni_bf16(rg, 128, -0.5, 0.5), klw = uni_bf16(rg, 128, -0.5, 0.5);
        const auto pend0 = rand_bf16(rg, size_t(kQ4QsaPendingSlots) * 128u, 1.0);
        const auto grp0  = rand_bf16(rg, size_t(c.maxg) * 128u, 1.0);
        std::vector<int32_t> pos(T);
        for (uint32_t t = 0; t < T; ++t) pos[t] = c.pos0 + int32_t(t);
        const uint32_t max_pages = uint32_t((c.pos0 + int32_t(T) + 255) / 256) + 1u;
        auto           b = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos, std::vector<int32_t>(T, 0));
        const bool     score_case = c.max_ctx > 2051u;

        const auto run = [&](bool fused) {
            auto dqg = dup(qg), dk = dup(kraw), dv = dup(vraw), dqw = dup(qw), dkw = dup(kw);
            auto diqk = dup(iqk), dqlw = dup(qlw), dklw = dup(klw);
            P14W2Kv kv = p14w2_make_kv(kvmode, 1u, max_pages, uint32_t(nkv));
            auto  dpend = dup(pend0), dgroups = dup(grp0);
            QsaBuffers bufs;
            bufs.ik_pending = SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u};
            bufs.ik_groups  = SlotStateView{dgroups.view(), uint64_t(c.maxg) * 256u};
            bufs.max_groups = c.maxg;
            auto dq = dalloc(size_t(T) * nq * HD * 2), dgate = dalloc(size_t(T) * nq * HD * 2);
            auto diq = dalloc(size_t(T) * 4 * 128 * 2), dik = dalloc(size_t(T) * 128 * 2);
            auto dscores = dalloc(size_t(T) * c.maxg * 4), dsel = dalloc(size_t(T) * kSelStride * 4), dcnt = dalloc(T * 4u);
            if (fused) {
                gqa_set_fuse_p18_override_for_test(1);
                const uint64_t c0 = q4_gqa_fuse_p18_launches_for_test();
                CHECK(gqa_rope_qsa_update_p18_supported(b.b));
                CHECK_OK(launch_gqa_rope_qsa_update_p18(*gpu.st, b.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                                        kv.view, dq.view(), dgate.view(), kQ4RmsEps, qd, diqk.view(), dqlw.view(),
                                                        dklw.view(), bufs, diq.view(), dik.view()));
                CHECK(q4_gqa_fuse_p18_launches_for_test() == c0 + 1u);
                CHECK_OK(launch_qsa_score_select_p18(*gpu.st, b.b, bufs, diq.view(), dscores.view(), dsel.view(), dcnt.view(),
                                                     c.max_ctx, /*skip_select=*/false));
                gqa_set_fuse_p18_override_for_test(-1);
            } else {
                CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b.b, gd, dqg.view(), dk.view(), dv.view(), dqw.view(), dkw.view(),
                                                      kv.view, dq.view(), dgate.view(), kQ4RmsEps));
                CHECK_OK(launch_qsa_index_and_select_ex(*gpu.st, b.b, qd, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                                        dik.view(), dscores.view(), dsel.view(), dcnt.view(), c.max_ctx,
                                                        kQ4RmsEps, /*skip_select=*/false));
            }
            sync();
            P18W2GqaOut o;
            o.q      = dl<uint16_t>(dq.view(), size_t(T) * nq * HD);
            o.gate   = dl<uint16_t>(dgate.view(), size_t(T) * nq * HD);
            o.k      = dl<uint8_t>(kv.k.view(), size_t(kv.phys) * kv.stride);
            o.v      = dl<uint8_t>(kv.v.view(), size_t(kv.phys) * kv.stride);
            if (kvmode != 0u) {
                o.ks = dl<uint8_t>(kv.ks.view(), size_t(kv.phys) * kv.sst);
                o.vs = dl<uint8_t>(kv.vs.view(), size_t(kv.phys) * kv.sst);
            }
            o.iq     = dl<uint16_t>(diq.view(), size_t(T) * 4 * 128);
            o.ik     = dl<uint16_t>(dik.view(), size_t(T) * 128);
            o.pend   = dl<uint16_t>(dpend.view(), pend0.size());
            o.groups = dl<uint16_t>(dgroups.view(), grp0.size());
            o.scores = dl<float>(dscores.view(), size_t(T) * c.maxg);
            o.sel    = dl<int32_t>(dsel.view(), size_t(T) * kSelStride);
            o.cnt    = dl<int32_t>(dcnt.view(), T);
            return o;
        };
        const P18W2GqaOut ref = run(false), fu = run(true);
        const std::string tg  = " T=" + std::to_string(T) + " pos0=" + std::to_string(c.pos0) + (score_case ? " (score)" : "") +
                               (kvmode == 0u ? "" : (kvmode == 1u ? " kv=fp8" : " kv=int8"));
        check_bits(("p18w2 gqa q" + tg).c_str(), fu.q.data(), ref.q.data(), ref.q.size() * 2u);
        check_bits(("p18w2 gqa gate" + tg).c_str(), fu.gate.data(), ref.gate.data(), ref.gate.size() * 2u);
        check_bits(("p18w2 gqa K cache" + tg).c_str(), fu.k.data(), ref.k.data(), ref.k.size());
        check_bits(("p18w2 gqa V cache" + tg).c_str(), fu.v.data(), ref.v.data(), ref.v.size());
        if (kvmode != 0u) {
            check_bits(("p18w2 gqa K scales" + tg).c_str(), fu.ks.data(), ref.ks.data(), ref.ks.size());
            check_bits(("p18w2 gqa V scales" + tg).c_str(), fu.vs.data(), ref.vs.data(), ref.vs.size());
        }
        check_bits(("p18w2 qsa iq" + tg).c_str(), fu.iq.data(), ref.iq.data(), ref.iq.size() * 2u);
        check_bits(("p18w2 qsa ik" + tg).c_str(), fu.ik.data(), ref.ik.data(), ref.ik.size() * 2u);
        check_bits(("p18w2 qsa pending ring" + tg).c_str(), fu.pend.data(), ref.pend.data(), ref.pend.size() * 2u);
        check_bits(("p18w2 qsa compressed groups" + tg).c_str(), fu.groups.data(), ref.groups.data(), ref.groups.size() * 2u);
        check_bits(("p18w2 qsa scores" + tg).c_str(), fu.scores.data(), ref.scores.data(), ref.scores.size() * 4u);
        check_bits(("p18w2 qsa sel_idx" + tg).c_str(), fu.sel.data(), ref.sel.data(), ref.sel.size() * 4u);
        check_bits(("p18w2 qsa sel_count" + tg).c_str(), fu.cnt.data(), ref.cnt.data(), ref.cnt.size() * 4u);

        if (kvmode == 0u && c.T == 1u && c.pos0 == 0) {  // knob off / T > 16 are reported unsupported
            gqa_set_fuse_p18_override_for_test(0);
            CHECK(!gqa_rope_qsa_update_p18_supported(b.b));
            gqa_set_fuse_p18_override_for_test(-1);
        }
    }
    {
        std::vector<int32_t> pos(17);
        std::iota(pos.begin(), pos.end(), 0);
        auto b17 = make_batch({0, 17}, {-1}, std::vector<int32_t>(17, -1), pos, std::vector<int32_t>(17, 0));
        gqa_set_fuse_p18_override_for_test(1);
        CHECK(!gqa_rope_qsa_update_p18_supported(b17.b));
        gqa_set_fuse_p18_override_for_test(-1);
    }
}

// ------------------------------------------------------------------------------------------------ [p18w2-5] mHC down / up P18
// Depends on test_p16_w15_mhc.inc being included earlier (it declares qwen4_hc_set_dec_w10 / w12_override_for_test and the
// Q4 mHC constants); same fixture and Part-A pins as p16w15_mhc_test.
//   DOWN_P18 (k_hc_down_x_i8_wide_p18, T = 5..8, W_down + 4 single-row W_inj WGs) and UP_P18 (k_hc_up_mix_x_i8_lds_p18, T = 5..8) on
//   vs off: launch_hc_read + launch_hc_mixer (inj / no inj), launch_hc_norm_w32_x + launch_hc_read_from_hn and launch_hc_write_read
//   (BF16 / F32 y) are 0-bit-diff (x, xm, inj, dws, hn) under MT8 = 1 and 0; rows_exact (T = 1 row t == row t of the T-token launch);
//   exact host launch counters (T = 4 / 9 / 12 never reach either kernel); each kernel alone; HipGraph capture + replay (T = 5, 8).
struct P18W2HcOut {
    std::vector<uint16_t> x, xm;
    std::vector<float>    inj, dws, hn;
};

[[maybe_unused]] void p18w2_hc() {
    std::printf("[p18w2-5] mHC DOWN_P18 (wide_p18, 68 WGs) + UP_P18 (lds_p18) at T = 5..8 vs the W10 kernels: 0-bit-diff\n");
    struct Reset {
        ~Reset() {
            q4_set_hc_down_p18_override_for_test(-1);
            q4_set_hc_up_p18_override_for_test(-1);
            qwen4_hc_set_dec_w15_override_for_test(-1);
            qwen4_hc_set_dec_w12_override_for_test(-1);
            qwen4_hc_set_dec_w10_override_for_test(-1);
            qwen4_hc_set_du_64wg_p17_override_for_test(-1);
            q4_set_hc_dec_wmma_p17_override_for_test(-1);
            hc_set_mt_wide_override_for_test(-1);
            hc_set_mt_opt_override_for_test(-1);
            hc_set_mt8_override_for_test(-1);
            hc_set_mt_wmma_override_for_test(-1);
            hc_set_fuse_write_norm_override_for_test(-1);
            hc_set_wmma_exact_override_for_test(-1);
            hc_set_int8_direct_override_for_test(-1);
            hc_set_t1_vec16_override_for_test(-1);
            hc_set_x_mtile_override_for_test(-1);
            hc_set_norm_x_override_for_test(-1);
        }
    } reset_guard;

    q4_set_hc_down_p18_override_for_test(0);
    CHECK(!q4_hc_down_p18_enabled());
    q4_set_hc_down_p18_override_for_test(1);
    CHECK(q4_hc_down_p18_enabled());
    q4_set_hc_down_p18_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_DOWN_P18") == nullptr) CHECK(q4_hc_down_p18_enabled());
    q4_set_hc_up_p18_override_for_test(0);
    CHECK(!q4_hc_up_p18_enabled());
    q4_set_hc_up_p18_override_for_test(1);
    CHECK(q4_hc_up_p18_enabled());
    q4_set_hc_up_p18_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_UP_P18") == nullptr) CHECK(!q4_hc_up_p18_enabled());

    Rng          rg(0x18C50ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    const auto   nw_b = uni_bf16(rg, N, -0.5, 1.0);
    const auto   wd_b = rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N)));
    const auto   wu_b = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto   wi_b = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights hw{dnw.view(),    dwd.view(),   dwu.view(),    dwi.view(),  dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(), uint32_t(H),   uint32_t(HC), uint32_t(LR)};

    // The W10 decode dispatch pins of p16w15_mhc_test (SIMT vec16 mtile on the per-row INT8 shadows, W12 / W15 / 64wg / P17-WMMA off).
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt_wide_override_for_test(1);
    hc_set_mt_wmma_override_for_test(0);
    qwen4_hc_set_dec_w10_override_for_test(1);
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    q4_set_hc_dec_wmma_p17_override_for_test(0);

    const uint32_t Tmax  = 12u;
    const auto     hall  = rand_bf16(rg, size_t(Tmax) * N, 1.5);
    auto           dhall = dup(hall);
    const auto     hv    = [&](uint32_t t0, uint32_t T) { return dhall.view(uint64_t(t0) * N * 2u, uint64_t(T) * N * 2u); };
    const auto         yb_all = rand_bf16(rg, size_t(Tmax) * H, 0.5);
    std::vector<float> yf_all(size_t(Tmax) * H), inj_all(size_t(Tmax) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    const auto run_read = [&](const HcWeights& w, const DeviceView& hview, uint32_t T) {
        P18W2HcOut     o;
        const uint32_t lr = w.lowrank;
        auto dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_read(*gpu.st, w, hview, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * N * 4u), size_t(T) * N);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * lr * 4u), size_t(T) * lr);
        CHECK_OK(launch_hc_mixer(*gpu.st, w, hview, dxm.view(), ws.view(), T));  // no inj: the down without W_inj
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto run_rfh = [&](const HcWeights& w, const DeviceView& hview, uint32_t T) {
        P18W2HcOut     o;
        const uint32_t lr = w.lowrank;
        auto           dx = dalloc(size_t(T) * H * 2u), dinj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), lr);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, w, hview, ws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, w, dx.view(), dinj.view(), ws.view(), T));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * N * 4u);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * lr * 4u), size_t(T) * lr);
        return o;
    };
    const auto run_wr = [&](const HcWeights& w, uint32_t t0, uint32_t T, bool ybf) {
        P18W2HcOut                  o;
        const std::vector<uint16_t> h0(hall.begin() + ptrdiff_t(size_t(t0) * N), hall.begin() + ptrdiff_t(size_t(t0 + T) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H), yb_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H), yf_all.begin() + ptrdiff_t(size_t(t0 + T) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC), inj_all.begin() + ptrdiff_t(size_t(t0 + T) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(T) * H * 2u);
        auto ws = dalloc(hc_write_read_workspace_bytes(T, uint32_t(H), uint32_t(HC), w.lowrank));
        const DeviceView yv = ybf ? dyb.view() : dyf.view();
        const Q4DType    yt = ybf ? Q4DType::BF16 : Q4DType::F32;
        CHECK(hc_write_read_supported(w, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        CHECK_OK(launch_hc_write_read(*gpu.st, w, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), T));
        sync();
        o.xm  = dl<uint16_t>(dhh.view(), size_t(T) * N);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * H);
        o.inj = dl<float>(dinj.view(), size_t(T) * HC);
        return o;
    };
    const auto set_p18 = [](int down, int up) {
        q4_set_hc_down_p18_override_for_test(down);
        q4_set_hc_up_p18_override_for_test(up);
    };
    const auto same = [&](const std::string& tag, const P18W2HcOut& a, const P18W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p18w2 hc x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        if (!a.xm.empty()) check_bits(("p18w2 hc xm" + tag).c_str(), a.xm.data(), &b.xm[row0_b * H], rows * H * 2u);
        check_bits(("p18w2 hc inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
        check_bits(("p18w2 hc dws" + tag).c_str(), a.dws.data(), &b.dws[row0_b * LR], rows * LR * 4u);
        if (!a.hn.empty()) check_bits(("p18w2 hc hn" + tag).c_str(), a.hn.data(), &b.hn[row0_b * N], rows * N * 4u);
    };
    const auto same_wr = [&](const std::string& tag, const P18W2HcOut& a, const P18W2HcOut& b, size_t rows, size_t row0_b) {
        check_bits(("p18w2 hc_write_read h" + tag).c_str(), a.xm.data(), &b.xm[row0_b * N], rows * N * 2u);
        check_bits(("p18w2 hc_write_read x" + tag).c_str(), a.x.data(), &b.x[row0_b * H], rows * H * 2u);
        check_bits(("p18w2 hc_write_read inj" + tag).c_str(), a.inj.data(), &b.inj[row0_b * HC], rows * HC * 4u);
    };
    const auto counted = [&](auto&& fn, uint64_t want_down, uint64_t want_up, const std::string& tag) {
        q4_hc_p18_reset_launches_for_test();
        auto           r  = fn();
        const uint64_t dn = q4_hc_down_p18_launches_for_test(), up = q4_hc_up_p18_launches_for_test();
        if (dn != want_down || up != want_up) {
            std::fprintf(stderr, "  FAIL p18w2 hc launch counters%s: down %llu (want %llu), up %llu (want %llu)\n", tag.c_str(),
                         static_cast<unsigned long long>(dn), static_cast<unsigned long long>(want_down),
                         static_cast<unsigned long long>(up), static_cast<unsigned long long>(want_up));
        }
        CHECK(dn == want_down && up == want_up);
        return r;
    };

    // T = 1 reference rows (the T = 1 kernels never depend on P18).
    set_p18(1, 1);
    std::vector<P18W2HcOut> one(8u);
    for (uint32_t t = 0u; t < 8u; ++t) one[t] = counted([&] { return run_read(hw, hv(t, 1u), 1u); }, 0u, 0u, " T=1 read");

    for (const int mt8 : {1, 0}) {
        hc_set_mt8_override_for_test(mt8);
        for (const uint32_t T : {4u, 5u, 6u, 7u, 8u, 9u, 12u}) {
            const std::string tg = " T=" + std::to_string(T) + " MT8=" + std::to_string(mt8);
            const bool        p  = T >= 5u && T <= 8u;
            // read + mixer: up twice; the down reaches launch_down_x_i8 only with MT8 = 0 (MT8 = 1 fuses norm + down).
            set_p18(1, 1);
            const P18W2HcOut a  = counted([&] { return run_read(hw, hv(0u, T), T); }, (p && mt8 == 0) ? 2u : 0u, p ? 2u : 0u,
                                          " read" + tg);
            const P18W2HcOut fa = counted([&] { return run_rfh(hw, hv(0u, T), T); }, p ? 1u : 0u, p ? 1u : 0u, " read_from_hn" + tg);
            set_p18(0, 0);
            const P18W2HcOut b  = counted([&] { return run_read(hw, hv(0u, T), T); }, 0u, 0u, " read off" + tg);
            const P18W2HcOut fb = counted([&] { return run_rfh(hw, hv(0u, T), T); }, 0u, 0u, " read_from_hn off" + tg);
            same(tg + " P18 on vs off", a, b, T, 0u);
            same(tg + " read_from_hn P18 on vs off", fa, fb, T, 0u);
            // each kernel alone
            set_p18(1, 0);
            same(tg + " DOWN only vs off", run_rfh(hw, hv(0u, T), T), fb, T, 0u);
            set_p18(0, 1);
            same(tg + " UP only vs off", run_rfh(hw, hv(0u, T), T), fb, T, 0u);

            if (p) {  // rows_exact: T = 1 row t == row t of the T-token launch (every row)
                for (uint32_t t = 0u; t < T; ++t) same(" T=1 row " + std::to_string(t) + " vs" + tg, one[t], a, 1u, t);
            }
            for (const bool ybf : {true, false}) {
                const std::string wt = tg + (ybf ? " y=BF16" : " y=F32");
                set_p18(1, 1);
                const P18W2HcOut wa = counted([&] { return run_wr(hw, 0u, T, ybf); }, p ? 1u : 0u, p ? 1u : 0u, " write_read" + wt);
                set_p18(0, 0);
                same_wr(wt + " P18 on vs off", wa, run_wr(hw, 0u, T, ybf), T, 0u);
                if (p && mt8 == 1) {
                    set_p18(1, 1);
                    for (const uint32_t t : {0u, T - 1u}) same_wr(" T=1 row " + std::to_string(t) + " vs" + wt, run_wr(hw, t, 1u, ybf), wa, 1u, t);
                }
            }
        }
    }
    hc_set_mt8_override_for_test(1);

    // HipGraph: capture norm + read_from_hn (down + up) under P18 at T = 5 and 8, replay twice with fresh h == eager P18 off.
    for (const uint32_t T : {5u, 8u}) {
        set_p18(1, 1);
        auto           gh  = dup(std::vector<uint16_t>(hall.begin(), hall.begin() + ptrdiff_t(size_t(T) * N)));
        auto           gx  = dalloc(size_t(T) * H * 2u), ginj = dalloc(size_t(T) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));
        auto           gws = dalloc(wsb);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, gh.view(), gws.view(), T));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, gx.view(), ginj.view(), gws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                const auto nh = rand_bf16(rg, size_t(T) * N, 1.5);
                upload_bytes(gh.view(), nh.data(), nh.size() * 2u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                auto rh = dup(nh);
                set_p18(0, 0);
                const P18W2HcOut ref = run_rfh(hw, rh.view(), T);
                check_bits((" p18w2 hc graph x T=" + std::to_string(T) + " rep " + std::to_string(rep)).c_str(),
                           dl<uint16_t>(gx.view(), size_t(T) * H).data(), ref.x.data(), ref.x.size() * 2u);
                check_bits((" p18w2 hc graph inj T=" + std::to_string(T) + " rep " + std::to_string(rep)).c_str(),
                           dl<float>(ginj.view(), size_t(T) * HC).data(), ref.inj.data(), ref.inj.size() * 4u);
                set_p18(1, 1);
            }
        }
    }
}

[[maybe_unused]] void test_p18_w2_fuse() {
    std::printf("[p18w2] decode / verify macro-fusions: GDN ab + step, router one-ticket tail, GQA rope + QSA update, mHC down / up\n");
    struct Reset {
        ~Reset() {
            gdn_set_ab_mt_p18_override_for_test(-1);
            q4_router_set_p18_override_for_test(-1);
            gqa_set_fuse_p18_override_for_test(-1);
            q4_set_hc_down_p18_override_for_test(-1);
            q4_set_hc_up_p18_override_for_test(-1);
        }
    } reset_guard;
    p18w2_gdn_ab();
    p18w2_router();
    p18w2_gqa();
    p18w2_hc();
}
