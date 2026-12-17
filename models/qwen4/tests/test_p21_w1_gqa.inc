// models/qwen4/tests/test_p21_w1_gqa.inc -- [P21-W1] split-D grouped sparse QSA prefill (MAGNETO_Q4_GQA_SPLITD_P21) tests.
// Included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp (after test_p20_w3_gqa_gdn.inc). Entry point:
// test_p21_w1_gqa_gpu(). Self-contained (no helper from another .inc); every override it touches is restored to -1 on exit
// (RAII guard, also on early returns) and every launch counter it reads is reset before the launch it measures.
//
// INTEGRATION (main(), not edited by this wave): P21 is default-ON on the unpinned production dispatch, so suites that assert
// the default-dispatch W15 / W17 counters or bits with every GQA override at -1 (test_p20_w3_gqa_gdn: "default dispatch == W15",
// df.w15 == 1) must run with P21 pinned off:
//   * add `qwen4_gqa_set_splitd_p21_override_for_test(0);` next to the [P20] pins at start-up, and
//   * call `qwen4_gqa_set_splitd_p21_override_for_test(-1);` immediately before `test_p21_w1_gqa_gpu();`, called LAST.
// Suites that run while any of the W10 / W12 / W15 / W17 / P20 GQA overrides is pinned (every pre-P20 suite: main pins P20 to 0)
// are unaffected even without that pin: P21's default activation requires all of them at -1.
//
//   GQA  k_gqa_sparse_wmma_grouped_p21 (4 Q heads x 2 D-halves per workgroup, Q fragment resident in VGPRs) vs the W15 slot
//        kernel (W15 / W17 instantiation) on the pinned W15 dispatch, ONLY the P21 override flipped (0 = W15, 1 = P21):
//        * exact-dense 16-token groups (S <= 2051, lists [0 .. pos]): rel_l2 < 1e-4 vs W15 over those tokens, and the QSA
//          exact-dense gate vs the dense entry (launch_gqa_dense_attn_gate) within max(1e-4, W15's own rel_l2 vs dense);
//        * everything (sparse / straddling 2048..2052 / S = 2100 / 4096, ragged multi-seq, special rows: empty / 3-key lists,
//          foreign-slot row, padding token, page_tokens 16): rel_l2 < 2e-3, max_abs < 1.5e-2 vs W15, within 5e-3 of the serial
//          reference; nonfinite == 0; output guard bytes untouched;
//        * T sweep 1 .. 2100 (16 / 17 / 33 / 64 / 100 / 129 / 255 / 1000 / 2047 .. 2052 / 2100 from position 0 and chunked);
//          T < 16 stays on Class X (both counters 0, P21 on == off bit-identical);
//        * KV modes 0 / 1 / 2 (BF16 / FP8 E4M3 / INT8 paged KV through Qwen4StatePool), TP=1 (16 / 2) and TP=2 (8 / 1) layouts;
//        * ratio = 4 (8 / 2, 4 / 1) and ratio = 2 (4 / 2): never reach the sparse WMMA dispatch (launch_gqa_paged_attn_gate
//          routes only nq == 8 nkv there) -> Class X, P21 / W15 counters 0, P21 on == off bit-identical, vs serial ref; the
//          host geometry predicate accepts ratio 4 / 8 and rejects ratio 2 / 6;
//        * launch counters (P21 = 1 launch, W15 / W17 = 0 and vice versa), determinism, kW17 heaviest-first vs ascending block
//          order 0-bit, default dispatch (every override -1, env unset) == forced P21, forced W15 with P21 at -1 == W15, P20
//          (override 1) keeps precedence over P21, HipGraph capture + replay on the captured inputs AND on new q / gate written
//          in place (== a fresh eager P21 run), counter unchanged by replays.
} // namespace
namespace magneto::qwen4 {
// [P21-W1] hooks (qwen4_gqa_wmma.hip; also declared in qwen4_gqa_internal.hpp).
void     qwen4_gqa_set_splitd_p21_override_for_test(int mode);
uint64_t qwen4_gqa_splitd_p21_launches_for_test();
void     qwen4_gqa_reset_splitd_p21_launches_for_test();
bool     qwen4_gqa_splitd_p21_env_enabled_for_test();
bool     qwen4_gqa_splitd_p21_geometry_ok_for_test(uint32_t nq, uint32_t nkv);
// Pre-P21 hooks used to pin the legacy dispatch (duplicate declarations of hooks declared elsewhere are legal and match).
void     qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode);
uint64_t qwen4_gqa_sparse_bq32_p20_launches_for_test();
void     qwen4_gqa_reset_sparse_bq32_p20_launches_for_test();
void     gqa_wmma_set_7b_opt_override_for_test(int mode);
void     gqa_wmma_set_w5_opt_override_for_test(int mode);
void     gqa_wmma_set_9c_sq_lds_override_for_test(int mode);
void     gqa_wmma_set_9d_qcache_override_for_test(int mode);
void     gqa_wmma_set_w12_override_for_test(int mode);
void     qwen4_gqa_set_w10_override_for_test(int mode);
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);
void     qwen4_gqa_set_w15_override_for_test(int mode);
uint64_t qwen4_gqa_w15_launches_for_test();
void     qwen4_gqa_reset_w15_launches_for_test();
void     qwen4_gqa_set_w16_override_for_test(int mode);
void     qwen4_gqa_set_w17_override_for_test(int mode);
uint64_t qwen4_gqa_w17_launches_for_test();
void     qwen4_gqa_reset_w17_launches_for_test();
} // namespace magneto::qwen4
namespace {

struct P21w1Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
    size_t n         = 0;  // compared elements
};

// rel_l2 / max_abs of got vs ref over the tokens t with (mask == nullptr || (*mask)[t] == want); `row` = elements per token.
[[maybe_unused]] P21w1Diff p21w1_diff_rows(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, size_t row,
                                           const std::vector<uint8_t>* mask, uint8_t want) {
    P21w1Diff    d;
    double       num = 0.0, den = 0.0;
    const size_t n   = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        if (mask != nullptr && (*mask)[i / row] != want) continue;
        ++d.n;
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
bool p21w1_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

[[maybe_unused]] size_t p21w1_nonfinite_bf16(const std::vector<uint16_t>& v) {
    size_t bad = 0;
    for (const uint16_t x : v) bad += std::isfinite(b2f(x)) ? 0u : 1u;
    return bad;
}

[[maybe_unused]] bool p21w1_all_bytes(const std::vector<uint8_t>& v, uint8_t value) {
    return std::all_of(v.begin(), v.end(), [value](uint8_t x) { return x == value; });
}

// Every override this file touches back to -1 (env / default): P21, P20, W17 and the legacy GQA pins.
[[maybe_unused]] void p21w1_reset_all() {
    qwen4_gqa_set_splitd_p21_override_for_test(-1);
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(-1);
    qwen4_gqa_set_w17_override_for_test(-1);
    gqa_wmma_set_7b_opt_override_for_test(-1);
    gqa_wmma_set_w5_opt_override_for_test(-1);
    qwen4_gqa_set_w10_override_for_test(-1);
    gqa_wmma_set_9c_sq_lds_override_for_test(-1);
    gqa_wmma_set_9d_qcache_override_for_test(-1);
    gqa_wmma_set_w12_override_for_test(-1);
    gqa_wmma_set_qpack_w14_override_for_test(-1);
    qwen4_gqa_set_w16_override_for_test(-1);
    qwen4_gqa_set_w15_override_for_test(-1);
}

[[maybe_unused]] void p21w1_reset_counters() {
    qwen4_gqa_reset_splitd_p21_launches_for_test();
    qwen4_gqa_reset_sparse_bq32_p20_launches_for_test();
    qwen4_gqa_reset_w15_launches_for_test();
    qwen4_gqa_reset_w17_launches_for_test();
}

// RAII: restores every override (and zeroes the counters this file reads) on scope exit, also when a subtest returns early.
struct P21w1OverrideGuard {
    P21w1OverrideGuard()                                     = default;
    P21w1OverrideGuard(const P21w1OverrideGuard&)            = delete;
    P21w1OverrideGuard& operator=(const P21w1OverrideGuard&) = delete;
    ~P21w1OverrideGuard() {
        p21w1_reset_all();
        p21w1_reset_counters();
    }
};

// Dispatch selection of one launch. pin = the pinned W15 dispatch (7b on; W5 / W10 / 9c / 9d / qpack_w14 / W16 off; W12 on;
// W15 forced; P20 = p20); !pin = every legacy / P20 override at -1 (production env / default dispatch). p21 / w17 are always
// applied as given (-1 = env / default).
struct P21w1Sel {
    int  p21 = -1;
    int  w17 = -1;
    bool pin = false;
    int  p20 = 0;
};

struct P21w1Seq {
    int32_t len, pos0, slot;
};
struct P21w1GCase {
    std::vector<int32_t> cu, pos, slot, cnt, sel;
    size_t               T = 0;
};
struct P21w1GOut {
    std::vector<uint16_t> out;
    uint64_t              p21      = 0;  // k_gqa_sparse_wmma_grouped_p21 launches
    uint64_t              w15      = 0;  // W15 slot kernel launches (W15 / W17 instantiations)
    uint64_t              w17      = 0;  // W17 instantiation launches (subset of w15)
    uint64_t              p20      = 0;  // k_gqa_sparse_wmma_grouped_p20 launches
    bool                  guard_ok = true;
};
struct P21w1GPair {
    P21w1GOut p21, w15;
};

[[maybe_unused]] void p21w1_gqa_test() {
    std::printf("[p21-w1] GQA k_gqa_sparse_wmma_grouped_p21 (split-D: 2 waves / Q head, Q in VGPRs) vs W15 / W17: dense 1e-4, "
                "sparse 2e-3, KV 0 / 1 / 2, TP=1 / TP=2, ratio 4 / 2 fallback, HipGraph\n");
    P21w1OverrideGuard guard_ov;
    p21w1_reset_all();
    p21w1_reset_counters();

    const char* const kEnvG[] = {"MAGNETO_Q4_GQA_SPLITD_P21", "MAGNETO_Q4_GQA_SPARSE_BQ32_P20", "MAGNETO_Q4_GQA_W15",
                                 "MAGNETO_Q4_GQA_W16",        "MAGNETO_Q4_GQA_W17",             "MAGNETO_Q4_GQA_QPACK_W14",
                                 "MAGNETO_Q4_GQA_W12",        "MAGNETO_Q4_GQA_W10",             "MAGNETO_Q4_GQA_W5_OPT",
                                 "MAGNETO_Q4_QSA_7B_OPT",     "MAGNETO_Q4_QSA_SQ_LDS",          "MAGNETO_Q4_QSA_Q_CACHE",
                                 "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnvG) env_unset = env_unset && std::getenv(e) == nullptr;

    // ---------------- knobs: env value, geometry predicate ----------------
    {
        const char* e        = std::getenv("MAGNETO_Q4_GQA_SPLITD_P21");
        const bool  env_want = (e != nullptr && !std::string(e).empty() && std::string(e) != "0");
        CHECK(qwen4_gqa_splitd_p21_env_enabled_for_test() == env_want);
        CHECK(qwen4_gqa_splitd_p21_env_enabled_for_test() == env_want);  // cached (HipGraph-invariant): same answer
        CHECK(qwen4_gqa_splitd_p21_geometry_ok_for_test(16u, 2u));       // TP=1, ratio 8
        CHECK(qwen4_gqa_splitd_p21_geometry_ok_for_test(8u, 1u));        // TP=2, ratio 8
        CHECK(qwen4_gqa_splitd_p21_geometry_ok_for_test(8u, 2u));        // ratio 4
        CHECK(qwen4_gqa_splitd_p21_geometry_ok_for_test(4u, 1u));        // ratio 4
        CHECK(qwen4_gqa_splitd_p21_geometry_ok_for_test(12u, 3u));       // ratio 4
        CHECK(!qwen4_gqa_splitd_p21_geometry_ok_for_test(4u, 2u));       // ratio 2 -> W15 / W17
        CHECK(!qwen4_gqa_splitd_p21_geometry_ok_for_test(2u, 2u));       // ratio 1
        CHECK(!qwen4_gqa_splitd_p21_geometry_ok_for_test(6u, 1u));       // ratio 6
        CHECK(!qwen4_gqa_splitd_p21_geometry_ok_for_test(8u, 0u));       // nkv 0
        CHECK(!qwen4_gqa_splitd_p21_geometry_ok_for_test(6u, 4u));       // nq % nkv != 0
    }

    Rng                rng(0x21A1C3ULL);
    const size_t       HD     = 256;
    const size_t       stride = kSelStride;
    constexpr uint64_t kGuardB = 4096;
    CHECK(stride >= 2051u);  // the exact-dense lists [0 .. 2050] must fit

    auto set_gqa = [](const P21w1Sel& s) {
        const bool pin = s.pin;
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w16_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w15_override_for_test(pin ? 1 : -1);
        qwen4_gqa_set_sparse_bq32_p20_override_for_test(pin ? s.p20 : -1);
        qwen4_gqa_set_w17_override_for_test(s.w17);
        qwen4_gqa_set_splitd_p21_override_for_test(s.p21);
    };
    const P21w1Sel kSelW15{0, -1, true, 0};    // pinned W15 slot, P21 off (W17 instantiation per env default)
    const P21w1Sel kSelP21{1, -1, true, 0};    // pinned W15 slot, P21 forced (kW17 per env default)
    const P21w1Sel kSelP21Asc{1, 0, true, 0};  // P21 forced, kW17 = false (ascending block order)
    const P21w1Sel kSelDef{-1, -1, false, 0};  // production default dispatch (every override -1)
    const P21w1Sel kSelW15Def{-1, -1, true, 0};  // forced W15 with P21 at -1 (P21 must stay off: pinned dispatch)
    const P21w1Sel kSelP20{1, -1, true, 1};    // P20 and P21 both forced: P20 keeps precedence

    // ---- sorted unique key lists (test_p16_w15 / test_p20_w3 generators) ----
    auto sparse_list = [](int32_t p, int32_t shift) {
        std::vector<int32_t> lst;
        for (int32_t base = shift; base + 128 <= p - 8; base += 128) {
            for (int32_t dd = 0; dd < 32; ++dd) lst.push_back(base + dd);  // one full 32-aligned run (step-16 rungs)
            for (int32_t dd = 40; dd < 48; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 56; dd < 60; ++dd) lst.push_back(base + dd);
            lst.push_back(base + 70);
            lst.push_back(base + 93);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };
    auto rand_list = [&rng](int32_t p) {
        std::vector<int32_t> lst;
        const double         dens = std::min(0.3, 1000.0 / double(std::max(1, p)));
        for (int32_t j = 0; j < p - 8; ++j) {
            if (rng.uni() < dens) lst.push_back(j);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };

    // pos <= 2050 -> the exact dense list [0 .. p]; else structured / random sparse lists. `special`: empty list (token 4),
    // 3-key list (token 7), one foreign-slot row (token 9) + one padding token (token 3: slot = pos = -1).
    auto build = [&](const std::vector<P21w1Seq>& seqs, bool special) {
        P21w1GCase c;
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
                if (special && s.len >= 20 && i == 9) c.slot[t] = 1 - s.slot;
                if (special && s.len >= 20 && i == 3) {
                    c.pos[t]  = -1;
                    c.slot[t] = -1;
                    continue;
                }
                const int32_t        p = c.pos[t];
                std::vector<int32_t> lst;
                if (p <= 2050) {
                    lst.resize(size_t(p) + 1u);
                    std::iota(lst.begin(), lst.end(), 0);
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
    // Host mirror of the W15 / P21 per-16-token-group exact-dense test (groups aligned from each sequence's first token).
    auto dense_tokens16 = [](const P21w1GCase& c) {
        std::vector<uint8_t> m(c.T, 0);
        for (size_t s = 0; s + 1 < c.cu.size(); ++s) {
            const size_t b0 = size_t(c.cu[s]), b1 = size_t(c.cu[s + 1]);
            for (size_t g0 = b0; g0 < b1; g0 += 16) {
                const size_t gn = std::min<size_t>(16, b1 - g0);
                int32_t      sl = -1;
                for (size_t i = 0; i < gn && sl < 0; ++i) {
                    if (c.slot[g0 + i] >= 0 && c.pos[g0 + i] >= 0) sl = c.slot[g0 + i];
                }
                bool dense = sl >= 0;
                for (size_t i = 0; i < gn && dense; ++i) {
                    const bool    ok = c.slot[g0 + i] == sl && c.pos[g0 + i] >= 0;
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

    // One eager launch; the output is pre-filled with 0xFF (NaN: a token no kernel wrote shows up as non-finite) and followed
    // by kGuardB bytes of 0xA5 (must stay untouched). Every override is back at -1 when this returns.
    auto run_gqa = [&](const P21w1Sel& a_sel_mode, const GqaDims& a_gd, size_t a_T, const Q4Batch& a_b, const PagedKvView& a_kv,
                       const DeviceView& a_q, const DeviceView& a_g, const DeviceView& a_sel, const DeviceView& a_cnt) {
        const uint64_t ob  = uint64_t(a_T) * a_gd.num_q_heads * HD * 2u;
        auto           out = dalloc(ob + kGuardB, false);
        auto           ws  = dalloc(gqa_attn_workspace_bytes(uint32_t(a_T), a_gd));
        CHECK_OK(gpu.st->memset_async(out.view(0, ob), 0xFF, ob));
        CHECK_OK(gpu.st->memset_async(out.view(ob, kGuardB), 0xA5, kGuardB));
        set_gqa(a_sel_mode);
        p21w1_reset_counters();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, a_b, a_gd, a_q, a_g, a_kv, a_sel, a_cnt, uint32_t(stride), out.view(0, ob),
                                            ws.view(), false));
        sync();
        P21w1GOut ro;
        ro.p21 = qwen4_gqa_splitd_p21_launches_for_test();
        ro.w15 = qwen4_gqa_w15_launches_for_test();
        ro.w17 = qwen4_gqa_w17_launches_for_test();
        ro.p20 = qwen4_gqa_sparse_bq32_p20_launches_for_test();
        p21w1_reset_all();
        std::vector<uint8_t> gb(kGuardB);
        download_bytes(out.view(ob, kGuardB), gb.data(), kGuardB);
        ro.guard_ok = p21w1_all_bytes(gb, 0xA5u);
        ro.out      = dl<uint16_t>(out.view(0, ob), size_t(ob / 2u));
        return ro;
    };

    // W15 (P21 override 0) vs P21 (override 1) on one case (sparse WMMA geometry: nq == 8 nkv, T >= 16): counters, guards,
    // finiteness, determinism, block order, dense-group 1e-4 / overall 2e-3 tolerances, default dispatch == P21, forced W15 at
    // P21 = -1 == W15, P20 precedence, optional HipGraph capture / replay (captured and in-place updated q / gate).
    auto verify = [&](const std::string& tag, const GqaDims& a_gd, const P21w1GCase& c, const Q4Batch& a_b,
                      const PagedKvView& a_kv, const DeviceView& a_q, const DeviceView& a_g, const std::vector<uint16_t>& qh,
                      const std::vector<uint16_t>& gh, const DeviceView& a_sel, const DeviceView& a_cnt, bool graph) {
        const size_t nt  = c.T;
        const size_t row = size_t(a_gd.num_q_heads) * HD;
        P21w1GPair   pr;
        pr.w15                = run_gqa(kSelW15, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        pr.p21                = run_gqa(kSelP21, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        const P21w1GOut again = run_gqa(kSelP21, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        const P21w1GOut asc   = run_gqa(kSelP21Asc, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        CHECK(pr.w15.p21 == 0u && pr.w15.w15 == 1u && pr.w15.p20 == 0u);
        CHECK(pr.p21.p21 == 1u && pr.p21.w15 == 0u && pr.p21.w17 == 0u && pr.p21.p20 == 0u);
        CHECK(asc.p21 == 1u && asc.w15 == 0u && asc.w17 == 0u && asc.p20 == 0u);
        CHECK(pr.w15.guard_ok && pr.p21.guard_ok && again.guard_ok && asc.guard_ok);
        const size_t nf_p21 = p21w1_nonfinite_bf16(pr.p21.out), nf_w15 = p21w1_nonfinite_bf16(pr.w15.out);
        CHECK(nf_p21 == 0u);
        CHECK(nf_w15 == 0u);
        check_bits(("p21-w1 gqa deterministic P21 run 2 == run 1 (" + tag + ")").c_str(), again.out.data(), pr.p21.out.data(),
                   pr.p21.out.size() * 2u);
        check_bits(("p21-w1 gqa P21 ascending (kW17 = 0) == heaviest-first (" + tag + ")").c_str(), asc.out.data(),
                   pr.p21.out.data(), pr.p21.out.size() * 2u);

        // Exact-dense 16-token groups: rel_l2 < 5e-4 vs W15 (only the S = lo + hi split-chain associative rounding differs); the whole
        // output: rel_l2 < 2e-3, max_abs < 1.5e-2.
        const auto      dm      = dense_tokens16(c);
        const P21w1Diff dd      = p21w1_diff_rows(pr.p21.out, pr.w15.out, row, &dm, uint8_t(1));
        const P21w1Diff ds      = p21w1_diff_rows(pr.p21.out, pr.w15.out, row, &dm, uint8_t(0));
        const P21w1Diff da      = p21w1_diff_rows(pr.p21.out, pr.w15.out, row, nullptr, uint8_t(0));
        const size_t    n_dense = size_t(std::count(dm.begin(), dm.end(), uint8_t(1)));
        const bool      ok_d    = dd.nonfinite == 0u && (dd.n == 0u || dd.rel < 5e-4);
        const bool      ok_a    = da.nonfinite == 0u && da.rel < 2e-3 && da.max_abs < 1.5e-2;
        std::printf("  %s p21-w1 gqa %s P21 vs W15: all rel_l2=%.3e max_abs=%.3e | dense-16 tokens %zu / %zu rel_l2=%.3e "
                    "max_abs=%.3e | sparse rel_l2=%.3e | nonfinite=%zu | guards %s\n",
                    (ok_d && ok_a) ? "ok  " : "FAIL", tag.c_str(), da.rel, da.max_abs, n_dense, nt, dd.rel, dd.max_abs, ds.rel,
                    da.nonfinite, (pr.w15.guard_ok && pr.p21.guard_ok) ? "ok" : "OVERRUN");
        CHECK(ok_d);
        CHECK(ok_a);

        // Default dispatch (every override -1, env unset): P21 is off (default 0), so W17 (in the W15 slot) runs (== the P21-off run).
        if (env_unset) {
            const P21w1GOut df = run_gqa(kSelDef, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
            check_bits(("p21-w1 gqa default dispatch == W15 (" + tag + ")").c_str(), df.out.data(), pr.w15.out.data(),
                       pr.w15.out.size() * 2u);
            CHECK(df.p21 == 0u && df.w15 == 1u && df.w17 == 1u && df.p20 == 0u);
        }
        // Forced W15 with P21 at -1: the default activation is production-only, so W15 runs (== the P21-off run).
        {
            const P21w1GOut fw = run_gqa(kSelW15Def, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
            check_bits(("p21-w1 gqa forced W15 @ P21 = -1 == W15 (" + tag + ")").c_str(), fw.out.data(), pr.w15.out.data(),
                       pr.w15.out.size() * 2u);
            CHECK(fw.p21 == 0u && fw.w15 == 1u);
        }

        // HipGraph: capture the P21 launch (grid from host shapes only), replay on the captured inputs, then on NEW q / gate
        // written in place (same device addresses); each replay must equal the eager P21 result on the same inputs.
        if (graph) {
            const uint64_t                ob    = uint64_t(nt) * row * 2u;
            auto                          out_g = dalloc(ob, false);
            auto                          ws_g  = dalloc(gqa_attn_workspace_bytes(uint32_t(nt), a_gd));
            std::unique_ptr<HipGraphExec> exec;
            set_gqa(kSelP21);
            p21w1_reset_counters();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, a_b, a_gd, a_q, a_g, a_kv, a_sel, a_cnt, uint32_t(stride), out_g.view(),
                                                ws_g.view(), false));
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t captured     = qwen4_gqa_splitd_p21_launches_for_test();
            const uint64_t captured_w15 = qwen4_gqa_w15_launches_for_test();
            p21w1_reset_all();
            CHECK(captured == 1u && captured_w15 == 0u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto g0 = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                check_bits(("p21-w1 gqa HipGraph replay (captured inputs) == eager P21 (" + tag + ")").c_str(), g0.data(),
                           pr.p21.out.data(), pr.p21.out.size() * 2u);
                const auto q2 = rand_bf16(rng, qh.size(), 1.0), g2 = rand_bf16(rng, gh.size(), 1.5);
                upload_bytes(a_q, q2.data(), q2.size() * 2u);
                upload_bytes(a_g, g2.data(), g2.size() * 2u);
                const P21w1GOut e2 = run_gqa(kSelP21, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
                CHECK(e2.p21 == 1u && e2.guard_ok && p21w1_nonfinite_bf16(e2.out) == 0u);
                CHECK(!p21w1_same(e2.out, pr.p21.out));  // the in-place update really changed the inputs
                CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                CHECK_OK(gpu.st->launch_graph(*exec));
                CHECK_OK(gpu.st->launch_graph(*exec));  // two replays: idempotent
                sync();
                const auto g1 = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                check_bits(("p21-w1 gqa HipGraph replay (updated q / gate) == eager P21 (" + tag + ")").c_str(), g1.data(),
                           e2.out.data(), e2.out.size() * 2u);
                CHECK(qwen4_gqa_splitd_p21_launches_for_test() == 1u);  // the eager run's; replays do not enqueue
                CHECK(qwen4_gqa_w15_launches_for_test() == 0u);
                upload_bytes(a_q, qh.data(), qh.size() * 2u);  // restore the case inputs for the caller's references
                upload_bytes(a_g, gh.data(), gh.size() * 2u);
            }
        }
        return pr;
    };

    // Geometry / T the sparse WMMA dispatch never takes (T < 16, nq != 8 nkv): Class X for both P21 settings -> P21 / W15 / W17 /
    // P20 counters all 0, P21 forced == P21 off bit-identical, both within 5e-3 of the serial reference, nonfinite == 0.
    auto verify_fallback = [&](const std::string& tag, const GqaDims& a_gd, const P21w1GCase& c, const Q4Batch& a_b,
                               const PagedKvView& a_kv, const DeviceView& a_q, const DeviceView& a_g, const DeviceView& a_sel,
                               const DeviceView& a_cnt) {
        const size_t    nt  = c.T;
        const P21w1GOut off = run_gqa(kSelW15, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        const P21w1GOut on  = run_gqa(kSelP21, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        const bool      cnt_ok = off.p21 == 0u && off.w15 == 0u && off.w17 == 0u && off.p20 == 0u && on.p21 == 0u &&
                            on.w15 == 0u && on.w17 == 0u && on.p20 == 0u;
        std::printf("  %s p21-w1 gqa fallback %s: P21 / W15 / W17 / P20 launches on=(%llu, %llu, %llu, %llu) off=(%llu, %llu, "
                    "%llu, %llu)\n",
                    cnt_ok ? "ok  " : "FAIL", tag.c_str(), static_cast<unsigned long long>(on.p21),
                    static_cast<unsigned long long>(on.w15), static_cast<unsigned long long>(on.w17),
                    static_cast<unsigned long long>(on.p20), static_cast<unsigned long long>(off.p21),
                    static_cast<unsigned long long>(off.w15), static_cast<unsigned long long>(off.w17),
                    static_cast<unsigned long long>(off.p20));
        CHECK(cnt_ok);
        CHECK(on.guard_ok && off.guard_ok);
        CHECK(p21w1_nonfinite_bf16(on.out) == 0u);
        check_bits(("p21-w1 gqa fallback P21 forced == P21 off (" + tag + ")").c_str(), on.out.data(), off.out.data(),
                   off.out.size() * 2u);
        if (env_unset) {
            const P21w1GOut df = run_gqa(kSelDef, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
            CHECK(df.p21 == 0u && df.w15 == 0u && df.w17 == 0u && df.p20 == 0u);
            check_bits(("p21-w1 gqa fallback default dispatch == P21 off (" + tag + ")").c_str(), df.out.data(), off.out.data(),
                       off.out.size() * 2u);
        }
        auto dref = dalloc(nt * a_gd.num_q_heads * HD * 2u);
        CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, a_b, a_gd, a_q, a_g, a_kv, a_sel, a_cnt, uint32_t(stride), dref.view()));
        sync();
        check_close("p21-w1 gqa fallback vs serial ref (" + tag + ")", on.out, dl<uint16_t>(dref.view(), nt * a_gd.num_q_heads * HD),
                    5e-3, -1);
    };

    // ---------------- Part 1: BF16 paged KV (random), TP=1 (16 / 2) and TP=2 (8 / 1): T sweep, edges, ragged ----------------
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";

        const uint32_t max_pages = 17u;  // 17 * 256 = 4352 > 4096
        const size_t   kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto     kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
        KvDev          kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string           name;
            std::vector<P21w1Seq> seqs;
            bool                  special;
            bool                  dense_only;  // every token's context <= 2051 with the full list (QSA exact-dense check)
            bool                  graph;
        };
        std::vector<Named> cases;
        // T sweep from position 0 (exact dense up to pos 2050, sparse tail beyond).
        cases.push_back({"T=16 dense @0 (one full group)", {{16, 0, 0}}, false, true, false});
        cases.push_back({"T=17 dense @0 (1-row tail group)", {{17, 0, 0}}, false, true, !tp1});
        cases.push_back({"T=33 dense @0", {{33, 0, 0}}, false, true, false});
        cases.push_back({"T=64 dense @0", {{64, 0, 0}}, false, true, false});
        cases.push_back({"T=100 dense @0 (4-row tail)", {{100, 0, 0}}, false, true, false});
        cases.push_back({"T=129 dense @0", {{129, 0, 0}}, false, true, tp1});
        cases.push_back({"T=255 dense @0", {{255, 0, 0}}, false, true, false});
        cases.push_back({"T=1000 dense @0", {{1000, 0, 0}}, false, true, false});
        cases.push_back({"T=2047 dense @0", {{2047, 0, 0}}, false, true, false});
        cases.push_back({"T=2048 dense @0", {{2048, 0, 0}}, false, true, false});
        cases.push_back({"T=2049 dense @0", {{2049, 0, 0}}, false, true, false});
        cases.push_back({"T=2050 dense @0", {{2050, 0, 0}}, false, true, false});
        cases.push_back({"T=2051 dense @0 (ctx 2051)", {{2051, 0, 0}}, false, true, false});
        cases.push_back({"T=2052 @0 (last token sparse)", {{2052, 0, 0}}, false, false, false});
        cases.push_back({"T=2100 @0 (dense ramp + sparse tail)", {{2100, 0, 0}}, false, false, !tp1});
        // Chunked prefill / dense <-> sparse boundary around 2048 .. 2052.
        cases.push_back({"T=48 dense pos 2003..2050 (ctx 2051)", {{48, 2003, 0}}, false, true, false});
        cases.push_back({"T=37 chunked dense @1000", {{37, 1000, 0}}, false, true, false});
        cases.push_back({"T=17 pos 2035..2051 (1 sparse row)", {{17, 2035, 0}}, false, false, false});
        cases.push_back({"T=16 pos 2036..2051", {{16, 2036, 0}}, false, false, false});
        cases.push_back({"T=21 pos 2032..2052", {{21, 2032, 0}}, false, false, false});
        cases.push_back({"T=40 pos 2016..2055 (dense group + tail)", {{40, 2016, 0}}, false, false, tp1});
        cases.push_back({"T=37 S=2052", {{37, 2052 - 37, 0}}, false, false, false});
        cases.push_back({"T=47 S=2100", {{47, 2100 - 47, 0}}, false, false, false});
        cases.push_back({"T=33 S=4096 (1-row tail group)", {{33, 4096 - 33, 0}}, false, false, !tp1});
        cases.push_back({"T=70 S=4096", {{70, 4096 - 70, 0}}, false, false, false});
        // Ragged multi-sequence batches.
        cases.push_back({"dense multi-seq {19,1,33}", {{19, 2000, 0}, {1, 700, 1}, {33, 2018, 1}}, false, true, false});
        cases.push_back({"mixed multi-seq {23,1,18,33} dense+sparse", {{23, 2040, 0}, {1, 3000, 1}, {18, 100, 1}, {33, 3500, 0}},
                         false, false, true});
        cases.push_back({"ragged {65,127,320}", {{65, 0, 0}, {127, 1900, 1}, {320, 2500, 0}}, false, false, false});
        cases.push_back({"ragged {1,63,64,130}", {{1, 4000, 1}, {63, 1987, 0}, {64, 2040, 1}, {130, 3000, 0}}, false, false,
                         false});
        cases.push_back({"mixed special rows (empty / short / slot mix / pad)", {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}},
                         true, false, false});

        for (const auto& nc : cases) {
            const P21w1GCase c  = build(nc.seqs, nc.special);
            const size_t     nt = c.T;
            const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            const std::string tag = nc.name + " " + tp;
            const P21w1GPair  pr  = verify(tag, gd, c, bt.b, kvd.view, dq.view(), dg.view(), qh, gh, dsel.view(), dcnt.view(),
                                           nc.graph);
            if (!nc.special) {  // independent serial reference (sparse-list semantics)
                auto dref = dalloc(nt * nq * HD * 2u);
                CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, bt.b, gd, dq.view(), dg.view(), kvd.view, dsel.view(),
                                                        dcnt.view(), uint32_t(stride), dref.view()));
                sync();
                check_close("p21-w1 gqa P21 vs serial ref (" + tag + ")", pr.p21.out, dl<uint16_t>(dref.view(), nt * nq * HD),
                            5e-3, -1);
            }
            if (nc.dense_only) {
                // The QSA exact-dense gate: P21 (sparse path over [0 .. pos] lists) vs the dense attention entry point, within
                // 5e-4 or no worse than W15's own deviation from the dense entry.
                auto ddense = dalloc(nt * nq * HD * 2u), dws = dalloc(gqa_attn_workspace_bytes(uint32_t(nt), gd));
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, bt.b, gd, dq.view(), dg.view(), kvd.view, ddense.view(), dws.view(),
                                                    false));
                sync();
                const auto      dref = dl<uint16_t>(ddense.view(), nt * nq * HD);
                const P21w1Diff dp   = p21w1_diff_rows(pr.p21.out, dref, nq * HD, nullptr, uint8_t(0));
                const P21w1Diff dw   = p21w1_diff_rows(pr.w15.out, dref, nq * HD, nullptr, uint8_t(0));
                const bool      okd  = dp.nonfinite == 0u && dp.rel <= std::max(5e-4, dw.rel);
                std::printf("  %s p21-w1 gqa exact-dense %s: P21 vs dense rel_l2=%.3e (W15 %.3e, gate max(5e-4, W15))\n",
                            okd ? "ok  " : "FAIL", tag.c_str(), dp.rel, dw.rel);
                CHECK(okd);
                check_close("p21-w1 gqa P21 vs dense entry (" + tag + ")", pr.p21.out, dref, 5e-3, -1);
            }
        }

        // page_tokens = 16 (257 pages / slot): mixed dense + sparse multi-sequence batch (non-pow2-aligned page crossings).
        {
            const uint32_t   pt = 16u, mp = 4096u / pt + 1u;
            const size_t     kn16 = size_t(2) * mp * pt * nkv * 256u;
            const auto       k16 = rand_bf16(rng, kn16, 1.0), v16 = rand_bf16(rng, kn16, 1.0);
            KvDev            kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pt);
            const P21w1GCase c    = build({{37, 2464, 0}, {40, 2016, 1}, {18, 100, 1}}, false);
            const size_t     nt   = c.T;
            const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            const P21w1GPair pr = verify("page_tokens=16 mixed {37,40,18} " + tp, gd, c, bt.b, kv16.view, dq.view(), dg.view(),
                                         qh, gh, dsel.view(), dcnt.view(), tp1);
            auto dref = dalloc(nt * nq * HD * 2u);
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, bt.b, gd, dq.view(), dg.view(), kv16.view, dsel.view(), dcnt.view(),
                                                    uint32_t(stride), dref.view()));
            sync();
            check_close("p21-w1 gqa P21 vs serial ref (page_tokens=16 " + tp + ")", pr.p21.out,
                        dl<uint16_t>(dref.view(), nt * nq * HD), 5e-3, -1);
        }

        // P20 precedence: both overrides forced -> P20 runs (P21 / W15 counters 0).
        {
            const P21w1GCase c  = build({{40, 2016, 0}}, false);
            const size_t     nt = c.T;
            const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(1, -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            const P21w1GOut both = run_gqa(kSelP20, gd, nt, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
            const bool      ok   = both.p20 == 1u && both.p21 == 0u && both.w15 == 0u && both.guard_ok &&
                            p21w1_nonfinite_bf16(both.out) == 0u;
            std::printf("  %s p21-w1 gqa P20 (override 1) keeps precedence over P21 (override 1) %s\n", ok ? "ok  " : "FAIL",
                        tp.c_str());
            CHECK(ok);
        }

        // T < 16 (kGqaSparseWmmaMinTokens): Class X for both settings.
        for (const int32_t tsmall : {1, 5, 15}) {
            const P21w1GCase c  = build({{tsmall, 2100 - tsmall, 0}}, false);
            const size_t     nt = c.T;
            const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(1, -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify_fallback("T=" + std::to_string(tsmall) + " S=2100 " + tp, gd, c, bt.b, kvd.view, dq.view(), dg.view(),
                            dsel.view(), dcnt.view());
        }
    }

    // ---------------- Part 2: ratio 4 (8 / 2, 4 / 1) and ratio 2 (4 / 2): never on the sparse WMMA dispatch ----------------
    {
        struct Geo {
            uint32_t nq, nkv;
        };
        const Geo geos[] = {{8u, 2u}, {4u, 1u}, {4u, 2u}};
        for (const Geo& g : geos) {
            GqaDims gd{};
            gd.num_q_heads  = g.nq;
            gd.num_kv_heads = g.nkv;
            const size_t      nq = g.nq, nkv = g.nkv;
            const std::string geo = "nq=" + std::to_string(g.nq) + " nkv=" + std::to_string(g.nkv) + " (ratio " +
                                    std::to_string(g.nq / g.nkv) + ")";
            CHECK(qwen4_gqa_splitd_p21_geometry_ok_for_test(g.nq, g.nkv) == ((g.nq / g.nkv) % 4u == 0u));
            const uint32_t max_pages = 17u;
            const size_t   kn        = size_t(2) * max_pages * 256u * nkv * 256u;
            const auto     kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
            KvDev          kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));
            struct Named {
                const char*           name;
                std::vector<P21w1Seq> seqs;
            };
            const Named subs[] = {{"T=20 dense @2031", {{20, 2031, 0}}},
                                  {"T=40 straddle @2016..2055", {{40, 2016, 0}}},
                                  {"ragged {33 @3000, 18 @100}", {{33, 3000, 0}, {18, 100, 1}}}};
            for (const Named& sb : subs) {
                const P21w1GCase c  = build(sb.seqs, false);
                const size_t     nt = c.T;
                const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
                auto bt = make_batch(c.cu, std::vector<int32_t>(sb.seqs.size(), -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
                auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
                verify_fallback(std::string(sb.name) + " " + geo, gd, c, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(),
                                dcnt.view());
            }
        }
    }

    // ---------------- Part 3: KV modes 0 / 1 / 2 (BF16 / FP8 E4M3 / INT8) through Qwen4StatePool, TP=1 and TP=2 ----------------
    for (int mode = 0; mode < 3; ++mode) {
        for (const bool tp1 : {false, true}) {
            constexpr uint32_t S = 2560u;
            GqaDims            gd{};
            gd.num_q_heads  = tp1 ? 16u : 8u;
            gd.num_kv_heads = tp1 ? 2u : 1u;
            const size_t     nq = gd.num_q_heads, nkv = gd.num_kv_heads;
            Qwen4StateConfig sc;
            sc.tp = 1; sc.num_slots = 2; sc.max_model_len = S; sc.page_tokens = 16; sc.num_pages = 2u * (S / 16u);
            sc.spec_rows = 0; sc.enable_snapshots = true;
            sc.num_linear_layers = 1; sc.gdn_nk_local = 1; sc.gdn_nv_local = 1;
            sc.num_ple_layers = 1; sc.ple_channels = 8; sc.num_full_layers = 1; sc.num_mtp_layers = 0;
            sc.nkv_local = uint32_t(nkv); sc.qsa_enabled = true;
            sc.kv_fp8 = mode == 1; sc.kv_q8 = mode == 2;
            HipDevice* devs[1] = {gpu.dev.get()};
            std::unique_ptr<Qwen4StatePool> pool;
            CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &pool));
            if (!pool) continue;
            CHECK_OK(pool->allocate_slot(0));
            CHECK_OK(pool->ensure_capacity(0, S));
            const PagedKvView kvp = pool->kv(0, 0);
            CHECK(kvp.kv_fp8 == (mode == 1) && kvp.kv_q8 == (mode == 2));
            const std::string kvm = std::string(mode == 0 ? "kv_bf16" : (mode == 1 ? "kv_fp8" : "kv_q8")) +
                                    (tp1 ? " TP=1 (16/2)" : " TP=2 (8/1)");

            // Fill all S positions of slot 0 (q / gate for every position, K / V written to the paged cache).
            const auto qg = rand_bf16(rng, size_t(S) * nq * 2u * HD, 1.2);
            const auto kr = rand_bf16(rng, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(rng, size_t(S) * nkv * HD, 1.1);
            const auto qw = uni_bf16(rng, HD, -0.4, 0.4), kw = uni_bf16(rng, HD, -0.4, 0.4);
            auto dqg = dup(qg), dkk = dup(kr), dvv = dup(vr), dqw = dup(qw), dkw = dup(kw);
            const uint64_t qrow_b = uint64_t(nq) * HD * 2u;
            auto dqa = dalloc(S * qrow_b), dga = dalloc(S * qrow_b);
            auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, 0));
            CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dkk.view(), dvv.view(), dqw.view(),
                                                  dkw.view(), kvp, dqa.view(), dga.view()));
            sync();
            const auto qall = dl<uint16_t>(dqa.view(), size_t(S) * nq * HD);
            const auto gall = dl<uint16_t>(dga.view(), size_t(S) * nq * HD);

            struct Sub {
                const char* name;
                uint32_t    p0a, na, p0b, nb;  // sequence a / b: first position, length (nb = 0: one sequence)
                bool        graph;
            };
            const Sub subs[] = {{"sparse T=20 @2540", S - 20u, 20u, 0u, 0u, mode == 2 && !tp1},
                                {"dense T=20 @2031..2050", 2031u, 20u, 0u, 0u, false},
                                {"straddle T=40 @2016..2055", 2016u, 40u, 0u, 0u, mode == 1 && tp1},
                                {"mixed {dense 20 @2031, sparse 33 @2527}", 2031u, 20u, S - 33u, 33u, false},
                                {"T=2100 @0 (dense ramp + sparse tail)", 0u, 2100u, 0u, 0u, mode == 0 && !tp1}};
            for (const Sub& sb : subs) {
                P21w1GCase c;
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
                        lst.resize(size_t(ps) + 1u);
                        std::iota(lst.begin(), lst.end(), 0);
                    } else if (t != 6u) {
                        lst = (t % 5u) == 3u ? rand_list(ps) : sparse_list(ps, int32_t(t % 4u) * 32);
                    }
                    CHECK(lst.size() <= stride);
                    std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                    c.cnt[t] = int32_t(lst.size());
                }
                // q / gate rows of every token: the rows split_q_gate_rope wrote for its position.
                std::vector<uint16_t> qh(c.T * nq * HD), gh(c.T * nq * HD);
                for (size_t t = 0; t < c.T; ++t) {
                    std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                    std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                }
                auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
                std::vector<int32_t> sin(c.cu.size() - 1u, -1);
                auto bt = make_batch(c.cu, sin, std::vector<int32_t>(c.T, -1), c.pos, c.slot);
                const std::string tag = kvm + " " + sb.name;
                const P21w1GPair  pr  = verify(tag, gd, c, bt.b, kvp, dqt.view(), dgt.view(), qh, gh, dsel.view(), dcnt.view(),
                                               sb.graph);
                CHECK(p21w1_nonfinite_bf16(pr.p21.out) == 0u);
                auto dref = dalloc(c.T * nq * HD * 2u);
                CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, bt.b, gd, dqt.view(), dgt.view(), kvp, dsel.view(), dcnt.view(),
                                                        uint32_t(stride), dref.view()));
                sync();
                check_close("p21-w1 gqa P21 vs serial ref (" + tag + ")", pr.p21.out, dl<uint16_t>(dref.view(), c.T * nq * HD),
                            5e-3, -1);
            }
        }
    }
}

[[maybe_unused]] void test_p21_w1_gqa_gpu() {
    p21w1_reset_all();
    p21w1_reset_counters();
    p21w1_gqa_test();
    p21w1_reset_all();
    p21w1_reset_counters();
}
