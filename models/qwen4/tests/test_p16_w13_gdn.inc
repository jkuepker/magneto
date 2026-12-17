// [P16-W13] GDN Wave 13 test (included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp, after test_p16_w12_gdn.inc).
//   MAGNETO_Q4_GDN_PREP_W13 (k_gdn_chunk_prep_w13_pair, FAST_PREFILL=4 + W7 + W10 prep; one block per KV-head pair when
//   GdnDims::qk_repeated_by_ratio && nv == 2 * nk): knob / override / default-on; the F32 W / U / P workspace (every byte,
//   incl. the sub-chunk carry area), o and every sequence's S bit-identical vs PREP_W13=0 (k_gdn_chunk_prep_w10) at
//   nk / nv = 8 / 16 and 16 / 32, T = 64 .. 1024, ragged batches, fresh and carried states, sub-chunks 512 / 256 / 0;
//   qk_repeated_by_ratio = false (distinct q / k per v-head) and nk == nv fall back to W10 bit for bit; the pair kernel
//   really engages (qk_repeated_by_ratio = true on distinct q / k breaks the head h0 + 1 workspace); deterministic; finite;
//   workspace tail guard intact.

// Redeclarations of the hooks of test_p15_w3.inc / test_p16_w12_gdn.inc are harmless.
} // namespace
namespace magneto::qwen4 {
void gdn_wmma_set_w7_opt_override_for_test(int mode);     // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W7_OPT
void qwen4_gdn_set_w8_opt_override_for_test(int mode);    // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W8_OPT
void qwen4_gdn_set_w9_prep_override_for_test(int mode);   // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W9_PREP
void qwen4_gdn_set_w10_prep_override_for_test(int mode);  // qwen4_gdn_wmma.hip: MAGNETO_Q4_GDN_W10_PREP
} // namespace magneto::qwen4
namespace {

template <class V>
bool p16w13_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

// Makes v-head h's q / k rows a bit copy of its KV head's first v-head (h - h % ratio): launch_gdn_conv_qk_beta_g's layout.
inline void p16w13_repeat_qk(GdnIn& in, size_t T, const GdnDims& d) {
    const size_t nv = d.num_v_heads, nk = d.num_k_heads, HD = d.head_dim, ratio = nv / nk;
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < nv; ++h) {
            const size_t src = h - h % ratio;
            if (src == h) continue;
            std::memcpy(&in.q[(t * nv + h) * HD], &in.q[(t * nv + src) * HD], HD * sizeof(float));
            std::memcpy(&in.k[(t * nv + h) * HD], &in.k[(t * nv + src) * HD], HD * sizeof(float));
        }
    }
}

[[maybe_unused]] void p16w13_gdn_prep_pair_test() {
    // RAII: every GDN override goes back to env / default on ANY exit path of this function.
    struct OverrideGuard {
        ~OverrideGuard() {
            gdn_set_prep_w13_override_for_test(-1);
            gdn_wmma_set_fast_prefill_override_for_test(-1);
            gdn_wmma_set_w7_opt_override_for_test(-1);
            qwen4_gdn_set_w8_opt_override_for_test(-1);
            qwen4_gdn_set_w9_prep_override_for_test(-1);
            qwen4_gdn_set_w10_prep_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
        }
    } override_guard;

    std::printf("[p16-w13] GDN PREP_W13=1 (k_gdn_chunk_prep_w13_pair) vs =0 (k_gdn_chunk_prep_w10): 0-bit-diff W / U / P / o / S\n");
    gdn_set_prep_w13_override_for_test(0);
    CHECK(!q4_gdn_prep_w13_enabled());
    gdn_set_prep_w13_override_for_test(1);
    CHECK(q4_gdn_prep_w13_enabled());
    gdn_set_prep_w13_override_for_test(-1);
    const char* env_w13 = std::getenv("MAGNETO_Q4_GDN_PREP_W13");
    if (env_w13 == nullptr) CHECK(!q4_gdn_prep_w13_enabled());
    {
        const GdnDims dd;
        CHECK(!dd.qk_repeated_by_ratio);  // the default contract: arbitrary q / k
    }

    Rng r(0x16D13AULL);
    constexpr size_t   kIn     = 2;  // input state records 0, 1 (never written)
    constexpr size_t   kMaxSeq = 4;
    constexpr uint64_t kGuard  = 4096;
    struct Case {
        const char*          tag;
        uint32_t             nk, nv;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        int                  sub;       // subchunk override (-1 = env / default 512)
        bool                 repeated;  // q / k of the v-heads of one KV head are bit copies (the qk_repeated_by_ratio contract)
        bool                 flag;      // GdnDims::qk_repeated_by_ratio
        bool                 engaged;   // the pair kernel is selected (flag && nv == 2 * nk)
    };
    const std::vector<Case> cases = {
        {"T=64", 8u, 16u, {0, 64}, {0}, -1, true, true, true},
        {"T=65 fresh", 8u, 16u, {0, 65}, {-1}, -1, true, true, true},
        {"T=192", 8u, 16u, {0, 192}, {1}, -1, true, true, true},
        {"T=257", 8u, 16u, {0, 257}, {0}, -1, true, true, true},
        {"T=512", 8u, 16u, {0, 512}, {0}, -1, true, true, true},
        {"T=1024 (sub 512)", 8u, 16u, {0, 1024}, {0}, -1, true, true, true},
        {"T=1024 sub=256", 8u, 16u, {0, 1024}, {1}, 256, true, true, true},
        {"T=1024 sub=0", 8u, 16u, {0, 1024}, {-1}, 0, true, true, true},
        {"T=640 sub=256", 8u, 16u, {0, 640}, {0}, 256, true, true, true},
        {"ragged {65,127,320}", 8u, 16u, {0, 65, 192, 512}, {0, -1, 1}, -1, true, true, true},
        {"ragged {1,63,64,130}", 8u, 16u, {0, 1, 64, 128, 258}, {0, 1, -1, 0},-1, true, true, true},
        {"nk16 T=64", 16u, 32u, {0, 64}, {0}, -1, true, true, true},
        {"nk16 T=257", 16u, 32u, {0, 257}, {1}, -1, true, true, true},
        {"nk16 T=1024 (sub 512)", 16u, 32u, {0, 1024}, {0}, -1, true, true, true},
        {"nk16 T=1024 sub=0", 16u, 32u, {0, 1024}, {-1}, 0, true, true, true},
        {"nk16 ragged {64,129}", 16u, 32u, {0, 64, 193}, {-1, 1}, -1, true, true, true},
        // Fallbacks: the flag is off (distinct q / k per v-head) / nk == nv: W13 on == W13 off == k_gdn_chunk_prep_w10.
        {"flag=0 distinct T=257", 8u, 16u, {0, 257}, {0}, -1, false, false, false},
        {"flag=0 distinct T=1024", 8u, 16u, {0, 1024}, {1}, -1, false, false, false},
        {"flag=0 nk16 ragged", 16u, 32u, {0, 65, 192}, {0, -1}, -1, false, false, false},
        {"flag=0 repeated T=192", 8u, 16u, {0, 192}, {0}, -1, true, false, false},
        {"nk=nv=8 flag=1 T=257", 8u, 8u, {0, 257}, {0}, -1, false, true, false},
        {"nv=3nk flag=1 T=130", 8u, 24u, {0, 130}, {0}, -1, true, true, false},
        // Contract violation (flag = 1 on distinct q / k): the pair kernel is engaged, so head h0 + 1 must differ from W10.
        {"engaged on distinct q/k", 8u, 16u, {0, 192}, {0}, -1, false, true, true},
    };
    for (const auto& tc : cases) {
        GdnDims d;
        d.num_k_heads          = tc.nk;
        d.num_v_heads          = tc.nv;
        d.qk_repeated_by_ratio = tc.flag;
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
        CHECK(tc.sin_rec.size() == ns && ns <= kMaxSeq);
        GdnIn in = gdn_gen(r, T, d);
        if (tc.repeated && nv % tc.nk == 0u) p16w13_repeat_qk(in, T, d);
        const GdnDev dv = gdn_upload(in);
        auto make = [&](size_t rec0) {
            std::vector<int32_t> so(T, -1);
            for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(rec0 + s);
            return make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        };
        auto           b_chk = make(kIn + kMaxSeq);
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto           o_chk = dalloc(T * orow);
        const uint64_t wsb = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws  = dalloc(wsb + kGuard, false);
        struct Res {
            std::vector<uint16_t>           o;
            std::vector<std::vector<float>> s;
            std::vector<uint8_t>            ws;  // the whole F32 W / U / P workspace (+ sub-chunk carry area)
            bool                            guard_ok = true;
        };
        auto run_mode = [&](int w13) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb + kGuard));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuard), 0xA5, kGuard));
            CHECK_OK(gpu.st->memset_async(o_chk.view(), 0xFF, T * orow));
            gdn_wmma_set_fast_prefill_override_for_test(4);
            gdn_wmma_set_w7_opt_override_for_test(1);
            qwen4_gdn_set_w8_opt_override_for_test(2);
            qwen4_gdn_set_w9_prep_override_for_test(0);
            qwen4_gdn_set_w10_prep_override_for_test(1);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            gdn_set_prep_w13_override_for_test(w13);
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b_chk.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow),
                                                dv.g.view(0, T * brow), sv, o_chk.view(0, T * orow), ws.view(0, wsb)));
            sync();
            gdn_set_prep_w13_override_for_test(-1);
            std::vector<uint8_t> guard(kGuard);
            download_bytes(ws.view(wsb, kGuard), guard.data(), kGuard);
            Res res;
            res.guard_ok = std::all_of(guard.begin(), guard.end(), [](uint8_t b) { return b == 0xA5u; });
            res.ws.resize(wsb);
            download_bytes(ws.view(0, wsb), res.ws.data(), wsb);
            res.o = dl<uint16_t>(o_chk.view(), T * ROW);
            res.s.resize(ns);
            for (size_t s = 0; s < ns; ++s) res.s[s] = dl<float>(dstate.view((kIn + kMaxSeq + s) * rec, rec), SZ);
            return res;
        };
        const Res off = run_mode(0);
        const Res on  = run_mode(1);
        const Res on2 = run_mode(1);

        const bool eq_ws = p16w13_same(on.ws, off.ws);
        bool       eq_o  = p16w13_same(on.o, off.o), eq_s = true, determ = p16w13_same(on.o, on2.o) && p16w13_same(on.ws, on2.ws);
        size_t     nonfinite = 0;
        for (const uint16_t x : on.o) nonfinite += std::isfinite(b2f(x)) ? 0u : 1u;
        for (size_t s = 0; s < ns; ++s) {
            eq_s   = eq_s && p16w13_same(on.s[s], off.s[s]);
            determ = determ && p16w13_same(on.s[s], on2.s[s]);
            for (const float x : on.s[s]) nonfinite += std::isfinite(x) ? 0u : 1u;
        }
        const bool guards = off.guard_ok && on.guard_ok && on2.guard_ok;
        const bool contract_break = tc.engaged && !tc.repeated;  // pair kernel on q / k that violate its contract
        bool       pass;
        if (contract_break) {
            // Only proves the pair kernel is selected: head h0 + 1 reads head h0's k / q, so the workspace must differ.
            pass = !eq_ws && determ && guards;
        } else {
            pass = eq_ws && eq_o && eq_s && determ && nonfinite == 0u && guards;
        }
        std::printf("  %s %-26s %s: ws=%s o=%s S=%s | det=%s | guard=%s\n", pass ? "ok  " : "FAIL", tc.tag,
                    tc.engaged ? "pair" : "w10 ", eq_ws ? "bit-eq" : "DIFF", eq_o ? "bit-eq" : "DIFF",
                    eq_s ? "bit-eq" : "DIFF", determ ? "bit-eq" : "DIFF", guards ? "ok" : "OVERRUN");
        if (contract_break) {
            CHECK(!eq_ws);  // the pair kernel did not run (or silently matches W10 on contract-violating inputs)
        } else {
            CHECK(eq_ws);
            CHECK(eq_o);
            CHECK(eq_s);
            CHECK(nonfinite == 0u);
        }
        CHECK(determ);
        CHECK(guards);
    }
}
