// models/qwen4/tests/test_p20_w3_gqa_gdn.inc -- [P20-W3] prefill GQA BQ32 + GDN prep / scan tests.
// Included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp (after test_p19_w2_prefill_fuse.inc).
// Entry point: test_p20_w3_gqa_gdn_gpu(); call it LAST in main(), after the three P20 overrides were restored to -1 (main pins them
// to 0 at start-up so the pre-P20 suites keep asserting the W15 / W17 default-dispatch counters and bits).
//
//   GQA  MAGNETO_Q4_GQA_SPARSE_BQ32_P20 (k_gqa_sparse_wmma_grouped_p20: 32 tokens x 8 heads per workgroup, 16 waves):
//        pinned W15 dispatch, ONLY the P20 override flipped (0 = W15 / W17 kernel, 1 = P20):
//        * exact-dense contexts (S <= 2051, lists [0 .. pos]; T = 19 / 33 / 65 / 129 from 0, T = 48 ending at pos 2050, chunked
//          T = 37 @ 1000, ragged multi-seq): P20 == W15 0-bit (whole output) and P20 vs the dense entry within
//          max(1e-4, W15's own rel_l2 vs dense) (bit-identical to W15, so the QSA exact-dense gate is inherited) + 5e-3 check_close;
//        * sparse / straddling contexts (2035..2051, 2016..2055, S = 2052 / 2100 / 4096, T = 17 / 33 / 37 / 40 / 47 / 70: strip 1
//          partially active or completely out of bounds, mixed slots, padding token, empty / 3-key lists, page_tokens 16): every
//          token of a fully exact-dense 32-token group 0-bit vs W15, the rest rel_l2 < 2e-3 / max_abs < 1.5e-2 vs W15 and within
//          5e-3 of the serial reference; nonfinite == 0; output guard bytes untouched;
//        * KV modes 0 / 1 / 2 (BF16 / FP8 E4M3 / INT8 paged KV from Qwen4StatePool) and TP=1 (16 / 2) / TP=2 (8 / 1) layouts;
//        * launch counters (P20 = 1 launch, W15 = 0 and vice versa), determinism, default dispatch (every override -1, env
//          unset) == forced P20, HipGraph capture + replay on the captured inputs AND on new q / gate written in place
//          (== a fresh eager P20 run on them), counter unchanged by replays.
//   GDN  MAGNETO_Q4_GDN_PREP_WMMA_P20 (k_gdn_chunk_prep_p20: P_raw on 3-term (hi, lo) FP16 WMMA; mode 2 also L_raw) and
//        MAGNETO_Q4_GDN_SCAN_OPT_P20 (scan<6, true, true, true, true>: next-chunk L2 warm-up), pinned FAST_PREFILL=4 dispatch with
//        the W17 slot kernels as the legacy reference (k_gdn_chunk_prep_w10<true> + k_gdn_chunk_scan<6, true, true, true>):
//        * T = 64 / 100 / 256 (TP=1 and TP=2 head counts, high-dynamic-range q / k) / 1024 / 2048 (one slice, 2 x 1024 slices) /
//          2100 (3 slices, tail) / ragged batches; carried and fresh state;
//        * scan only == legacy 0-bit (o, every S, whole workspace); prep mode 1: W / U and every S 0-bit vs legacy (L stays
//          exact FP32), P rel_l2 < 1e-4, o rel_l2 < 1e-4; prep + scan == prep only 0-bit; mode 2: W / U / P rel_l2 < 1e-4, S / o
//          rel_l2 < 5e-4; nonfinite == 0; workspace / o tail guards, input / unused state records untouched;
//        * launch counters per sub-chunk slice (P20 replaces the W17 counter of its stage), determinism, knob parsing, default
//          dispatch == prep + scan, HipGraph capture + replay on captured AND on new in-place q / k / v / beta / g inputs.
//
// The project header is not touched by this wave: close the anonymous namespace, declare the external test hooks in
// magneto::qwen4 (duplicate declarations of hooks declared elsewhere are legal and match their definitions), reopen it.
} // namespace
namespace magneto::qwen4 {
// [P20-W3] hooks (qwen4_gqa_wmma.hip / qwen4_gdn_wmma.hip): -1 = env / default (on, unpinned production dispatch), 0 = off,
// 1 = on (GDN prep: 2 = L_raw + P_raw on WMMA).
void     qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode);
uint64_t qwen4_gqa_sparse_bq32_p20_launches_for_test();
void     qwen4_gqa_reset_sparse_bq32_p20_launches_for_test();
void     qwen4_gdn_set_prep_wmma_p20_override_for_test(int mode);
void     qwen4_gdn_set_scan_opt_p20_override_for_test(int mode);
int      qwen4_gdn_p20_prep_mode_for_test() noexcept;
bool     qwen4_gdn_p20_scan_enabled_for_test() noexcept;
uint64_t qwen4_gdn_p20_prep_launches_for_test();
uint64_t qwen4_gdn_p20_scan_launches_for_test();
void     qwen4_gdn_reset_p20_launches_for_test();
// Pre-P20 hooks used to pin the legacy dispatch.
void     gqa_wmma_set_w12_override_for_test(int mode);
void     qwen4_gqa_set_w10_override_for_test(int mode);
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);
void     qwen4_gqa_set_w15_override_for_test(int mode);
uint64_t qwen4_gqa_w15_launches_for_test();
void     qwen4_gqa_reset_w15_launches_for_test();
void     qwen4_gqa_set_w16_override_for_test(int mode);
void     gdn_wmma_set_w7_opt_override_for_test(int mode);
void     qwen4_gdn_set_w8_opt_override_for_test(int mode);
void     qwen4_gdn_set_w9_prep_override_for_test(int mode);
void     qwen4_gdn_set_w10_prep_override_for_test(int mode);
void     gdn_set_prep_w13_override_for_test(int mode);
void     gdn_set_scan_w12_override_for_test(int mode);
void     gdn_set_w15_override_for_test(int mode);
void     gdn_set_w16_override_for_test(int mode);
void     gdn_set_w17_override_for_test(int mode);
uint64_t qwen4_gdn_w17_prep_launches_for_test();
uint64_t qwen4_gdn_w17_scan_launches_for_test();
void     qwen4_gdn_reset_w17_launches_for_test();
} // namespace magneto::qwen4
namespace {

struct P20w3Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
};

[[maybe_unused]] P20w3Diff p20w3_diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    P20w3Diff d;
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

[[maybe_unused]] P20w3Diff p20w3_diff_f32(const float* got, const float* ref, size_t n) {
    P20w3Diff d;
    double    num = 0.0, den = 0.0;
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
bool p20w3_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

[[maybe_unused]] size_t p20w3_nonfinite_bf16(const std::vector<uint16_t>& v) {
    size_t bad = 0;
    for (const uint16_t x : v) bad += std::isfinite(b2f(x)) ? 0u : 1u;
    return bad;
}

[[maybe_unused]] size_t p20w3_nonfinite_f32(const std::vector<float>& v) {
    size_t bad = 0;
    for (const float x : v) bad += std::isfinite(x) ? 0u : 1u;
    return bad;
}

[[maybe_unused]] bool p20w3_all_bytes(const std::vector<uint8_t>& v, uint8_t value) {
    return std::all_of(v.begin(), v.end(), [value](uint8_t x) { return x == value; });
}

// Every override this file touches back to -1 (env / default): the three P20 hooks and the legacy pins.
[[maybe_unused]] void p20w3_reset_all() {
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(-1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(-1);
    qwen4_gdn_set_scan_opt_p20_override_for_test(-1);
    gqa_wmma_set_7b_opt_override_for_test(-1);
    gqa_wmma_set_w5_opt_override_for_test(-1);
    qwen4_gqa_set_w10_override_for_test(-1);
    gqa_wmma_set_9c_sq_lds_override_for_test(-1);
    gqa_wmma_set_9d_qcache_override_for_test(-1);
    gqa_wmma_set_w12_override_for_test(-1);
    gqa_wmma_set_qpack_w14_override_for_test(-1);
    qwen4_gqa_set_w16_override_for_test(-1);
    qwen4_gqa_set_w15_override_for_test(-1);
    gdn_wmma_set_fast_prefill_override_for_test(-1);
    gdn_wmma_set_w7_opt_override_for_test(-1);
    qwen4_gdn_set_w8_opt_override_for_test(-1);
    qwen4_gdn_set_w9_prep_override_for_test(-1);
    qwen4_gdn_set_w10_prep_override_for_test(-1);
    gdn_set_prep_w13_override_for_test(-1);
    gdn_set_scan_w12_override_for_test(-1);
    gdn_set_w15_override_for_test(-1);
    gdn_set_w16_override_for_test(-1);
    gdn_set_w17_override_for_test(-1);
    gdn_wmma_set_subchunk_override_for_test(-1);
}

// RAII: restores every override on scope exit (also when a subtest returns early).
struct P20w3OverrideGuard {
    P20w3OverrideGuard()                                     = default;
    P20w3OverrideGuard(const P20w3OverrideGuard&)            = delete;
    P20w3OverrideGuard& operator=(const P20w3OverrideGuard&) = delete;
    ~P20w3OverrideGuard() { p20w3_reset_all(); }
};

// ================================================ GQA ================================================
struct P20w3Seq {
    int32_t len, pos0, slot;
};
struct P20w3GCase {
    std::vector<int32_t> cu, pos, slot, cnt, sel;
    size_t               T = 0;
};
struct P20w3GOut {
    std::vector<uint16_t> out;
    uint64_t              p20      = 0;  // k_gqa_sparse_wmma_grouped_p20 launches
    uint64_t              w15      = 0;  // k_gqa_sparse_wmma_grouped_w15 launches (W15 / W17 instantiations)
    bool                  guard_ok = true;
};
struct P20w3GPair {
    P20w3GOut p20, w15;
};

[[maybe_unused]] void p20w3_gqa_test() {
    std::printf("[p20-w3] GQA k_gqa_sparse_wmma_grouped_p20 (BQ = 32, 16 waves) vs W15: exact-dense 0-bit, sparse tol, KV 0 / 1 / 2\n");
    P20w3OverrideGuard guard_ov;

    const char* const kEnvG[] = {"MAGNETO_Q4_GQA_SPARSE_BQ32_P20", "MAGNETO_Q4_GQA_W15",     "MAGNETO_Q4_GQA_W16",
                                 "MAGNETO_Q4_GQA_W17",             "MAGNETO_Q4_GQA_QPACK_W14", "MAGNETO_Q4_GQA_W12",
                                 "MAGNETO_Q4_GQA_W10",             "MAGNETO_Q4_GQA_W5_OPT",  "MAGNETO_Q4_QSA_7B_OPT",
                                 "MAGNETO_Q4_QSA_SQ_LDS",          "MAGNETO_Q4_QSA_Q_CACHE", "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnvG) env_unset = env_unset && std::getenv(e) == nullptr;

    Rng                rng(0x20A3C1ULL);
    const size_t       HD     = 256;
    const size_t       stride = kSelStride;
    constexpr uint64_t kGuardB = 4096;
    CHECK(stride >= 2051u);  // the exact-dense lists [0 .. 2050] must fit

    // p20 >= 0: the pinned W15 dispatch (7b on; W5 / W10 / 9c / 9d / qpack_w14 / W16 off; W12 on; W15 forced) with ONLY the P20
    // override set (0 = the W15 / W17 kernel, 1 = P20). p20 < 0: every override at -1 (production env / default dispatch).
    auto set_gqa = [](int p20) {
        const bool pin = p20 >= 0;
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w16_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w15_override_for_test(pin ? 1 : -1);
        qwen4_gqa_set_sparse_bq32_p20_override_for_test(p20);
    };

    // ---- sorted unique key lists (test_p16_w15_gqa_gdn.inc's generators) ----
    auto sparse_list = [](int32_t p, int32_t shift) {
        std::vector<int32_t> lst;
        for (int32_t base = shift; base + 128 <= p - 8; base += 128) {
            for (int32_t dd = 0; dd < 32; ++dd) lst.push_back(base + dd);  // one full 32-aligned run (the step-32 rung)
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

    // pos <= 2050 -> the exact dense list [0 .. p]; else structured / random sparse lists. `special`: empty list (token 4), 3-key
    // list (token 7), one foreign-slot row (token 9) + one padding token (token 3: slot = pos = -1). Unlike W15's test the
    // foreign slot is a single row: a grouped kernel takes the slot of its group's first valid row, and a half-sequence slot flip
    // would be owned by different groups at 16 vs 32 tokens per group (an invalid batch either way: one sequence = one slot).
    auto build = [&](const std::vector<P20w3Seq>& seqs, bool special) {
        P20w3GCase c;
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
    // Host mirror of P20's per-32-token-group exact-dense test (groups aligned from each sequence's first token).
    auto dense_tokens32 = [](const P20w3GCase& c) {
        std::vector<uint8_t> m(c.T, 0);
        for (size_t s = 0; s + 1 < c.cu.size(); ++s) {
            const size_t b0 = size_t(c.cu[s]), b1 = size_t(c.cu[s + 1]);
            for (size_t g0 = b0; g0 < b1; g0 += 32) {
                const size_t gn = std::min<size_t>(32, b1 - g0);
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

    // One eager launch; the output is pre-filled with 0xFF (NaN: a token no kernel wrote shows up as non-finite) and followed by
    // kGuardB bytes of 0xA5 (must stay untouched).
    auto run_gqa = [&](int a_p20, const GqaDims& a_gd, size_t a_T, const Q4Batch& a_b, const PagedKvView& a_kv,
                       const DeviceView& a_q, const DeviceView& a_g, const DeviceView& a_sel, const DeviceView& a_cnt) {
        const uint64_t ob  = uint64_t(a_T) * a_gd.num_q_heads * HD * 2u;
        auto           out = dalloc(ob + kGuardB, false);
        auto           ws  = dalloc(gqa_attn_workspace_bytes(uint32_t(a_T), a_gd));
        CHECK_OK(gpu.st->memset_async(out.view(0, ob), 0xFF, ob));
        CHECK_OK(gpu.st->memset_async(out.view(ob, kGuardB), 0xA5, kGuardB));
        set_gqa(a_p20);
        qwen4_gqa_reset_sparse_bq32_p20_launches_for_test();
        qwen4_gqa_reset_w15_launches_for_test();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, a_b, a_gd, a_q, a_g, a_kv, a_sel, a_cnt, uint32_t(stride), out.view(0, ob),
                                            ws.view(), false));
        sync();
        P20w3GOut ro;
        ro.p20 = qwen4_gqa_sparse_bq32_p20_launches_for_test();
        ro.w15 = qwen4_gqa_w15_launches_for_test();
        set_gqa(-1);
        std::vector<uint8_t> gb(kGuardB);
        download_bytes(out.view(ob, kGuardB), gb.data(), kGuardB);
        ro.guard_ok = p20w3_all_bytes(gb, 0xA5u);
        ro.out      = dl<uint16_t>(out.view(0, ob), size_t(ob / 2u));
        return ro;
    };

    // W15 (P20 override 0) vs P20 (override 1) on one case: counters, guards, finiteness, determinism, 0-bit dense 32-groups,
    // tolerance elsewhere, default dispatch == P20, optional HipGraph capture / replay (captured and in-place updated q / gate).
    auto verify = [&](const std::string& tag, const GqaDims& a_gd, const P20w3GCase& c, const Q4Batch& a_b,
                      const PagedKvView& a_kv, const DeviceView& a_q, const DeviceView& a_g, const std::vector<uint16_t>& qh,
                      const std::vector<uint16_t>& gh, const DeviceView& a_sel, const DeviceView& a_cnt, bool graph) {
        const size_t nt  = c.T;
        const size_t row = size_t(a_gd.num_q_heads) * HD;
        P20w3GPair   pr;
        pr.w15                = run_gqa(0, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        pr.p20                = run_gqa(1, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        const P20w3GOut again = run_gqa(1, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
        CHECK(pr.w15.p20 == 0u && pr.w15.w15 == 1u);
        CHECK(pr.p20.p20 == 1u && pr.p20.w15 == 0u);
        CHECK(pr.w15.guard_ok && pr.p20.guard_ok && again.guard_ok);
        const size_t nf_p20 = p20w3_nonfinite_bf16(pr.p20.out), nf_w15 = p20w3_nonfinite_bf16(pr.w15.out);
        CHECK(nf_p20 == 0u);
        CHECK(nf_w15 == 0u);
        check_bits(("p20-w3 gqa deterministic P20 run 2 == run 1 (" + tag + ")").c_str(), again.out.data(), pr.p20.out.data(),
                   pr.p20.out.size() * 2u);

        // Every token of a fully exact-dense 32-token group: 0-bit vs W15 (fully masked extra tiles are exact no-ops).
        const auto dm      = dense_tokens32(c);
        size_t     n_dense = 0, n_bad = 0;
        for (size_t t = 0; t < nt; ++t) {
            if (dm[t] == 0u) continue;
            ++n_dense;
            if (std::memcmp(&pr.p20.out[t * row], &pr.w15.out[t * row], row * 2u) != 0) ++n_bad;
        }
        const P20w3Diff dd       = p20w3_diff_bf16(pr.p20.out, pr.w15.out);
        const bool      all_dense = n_dense == nt;
        const bool      tol_ok    = dd.nonfinite == 0u && (all_dense ? n_bad == 0u : (dd.rel < 2e-3 && dd.max_abs < 1.5e-2));
        std::printf("  %s p20-w3 gqa %s P20 vs W15: rel_l2=%.3e max_abs=%.3e nonfinite=%zu | dense-32 tokens %zu / %zu, %zu "
                    "mismatching | guards %s\n",
                    (tol_ok && n_bad == 0u) ? "ok  " : "FAIL", tag.c_str(), dd.rel, dd.max_abs, dd.nonfinite, n_dense, nt,
                    n_bad, (pr.w15.guard_ok && pr.p20.guard_ok) ? "ok" : "OVERRUN");
        CHECK(n_bad == 0u);
        CHECK(tol_ok);
        if (all_dense) {
            check_bits(("p20-w3 gqa P20 == W15 0-bit, exact dense (" + tag + ")").c_str(), pr.p20.out.data(), pr.w15.out.data(),
                       pr.p20.out.size() * 2u);
        }

        // Default dispatch (every override -1, env unset): opt-in P20 is off (W15 1 launch, P20 0) and bit-identical to the W15 run.
        if (env_unset) {
            const P20w3GOut df = run_gqa(-1, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
            check_bits(("p20-w3 gqa default dispatch == W15 (" + tag + ")").c_str(), df.out.data(), pr.w15.out.data(),
                       pr.w15.out.size() * 2u);
            CHECK(df.p20 == 0u && df.w15 == 1u);
        }

        // HipGraph: capture the P20 launch (grid from host shapes only), replay on the captured inputs, then on NEW q / gate
        // written in place (same device addresses); each replay must equal the eager P20 result on the same inputs.
        if (graph) {
            const uint64_t                ob    = uint64_t(nt) * row * 2u;
            auto                          out_g = dalloc(ob, false);
            auto                          ws_g  = dalloc(gqa_attn_workspace_bytes(uint32_t(nt), a_gd));
            std::unique_ptr<HipGraphExec> exec;
            set_gqa(1);
            qwen4_gqa_reset_sparse_bq32_p20_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, a_b, a_gd, a_q, a_g, a_kv, a_sel, a_cnt, uint32_t(stride), out_g.view(),
                                                ws_g.view(), false));
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t captured = qwen4_gqa_sparse_bq32_p20_launches_for_test();
            set_gqa(-1);
            CHECK(captured == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto g0 = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                check_bits(("p20-w3 gqa HipGraph replay (captured inputs) == eager P20 (" + tag + ")").c_str(), g0.data(),
                           pr.p20.out.data(), pr.p20.out.size() * 2u);
                const auto q2 = rand_bf16(rng, qh.size(), 1.0), g2 = rand_bf16(rng, gh.size(), 1.5);
                upload_bytes(a_q, q2.data(), q2.size() * 2u);
                upload_bytes(a_g, g2.data(), g2.size() * 2u);
                const P20w3GOut e2 = run_gqa(1, a_gd, nt, a_b, a_kv, a_q, a_g, a_sel, a_cnt);
                CHECK(e2.p20 == 1u && e2.guard_ok && p20w3_nonfinite_bf16(e2.out) == 0u);
                CHECK(!p20w3_same(e2.out, pr.p20.out));  // the in-place update really changed the inputs
                CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto g1 = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                check_bits(("p20-w3 gqa HipGraph replay (updated q / gate) == eager P20 (" + tag + ")").c_str(), g1.data(),
                           e2.out.data(), e2.out.size() * 2u);
                CHECK(qwen4_gqa_sparse_bq32_p20_launches_for_test() == 1u);  // the eager run's; replays do not enqueue
                upload_bytes(a_q, qh.data(), qh.size() * 2u);  // restore the case inputs for the caller's references
                upload_bytes(a_g, gh.data(), gh.size() * 2u);
            }
        }
        return pr;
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
        const auto     kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
        KvDev          kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string           name;
            std::vector<P20w3Seq> seqs;
            bool                  special;
            bool                  dense_only;  // every token's context <= 2051 with the full list (QSA exact-dense check)
            bool                  graph;
        };
        std::vector<Named> cases;
        cases.push_back({"T=19 dense @0", {{19, 0, 0}}, false, true, false});
        cases.push_back({"T=33 dense @0 (strip 1 of group 1 OOB)", {{33, 0, 0}}, false, true, false});
        cases.push_back({"T=65 dense @0", {{65, 0, 0}}, false, true, false});
        cases.push_back({"T=129 dense @0", {{129, 0, 0}}, false, true, tp1});
        cases.push_back({"T=48 dense pos 2003..2050 (ctx 2051)", {{48, 2003, 0}}, false, true, !tp1});
        cases.push_back({"T=37 chunked dense @1000", {{37, 1000, 0}}, false, true, false});
        cases.push_back({"dense multi-seq {19,1,33}", {{19, 2000, 0}, {1, 700, 1}, {33, 2018, 1}}, false, true, false});
        cases.push_back({"T=17 pos 2035..2051 (strip 1: 1 row)", {{17, 2035, 0}}, false, false, false});
        cases.push_back({"T=16 pos 2036..2051 (strip 1 OOB)", {{16, 2036, 0}}, false, false, false});
        cases.push_back({"T=40 pos 2016..2055 (dense group + 8-row tail)", {{40, 2016, 0}}, false, false, tp1});
        cases.push_back({"T=37 S=2052", {{37, 2052 - 37, 0}}, false, false, false});
        cases.push_back({"T=47 S=2100", {{47, 2100 - 47, 0}}, false, false, false});
        cases.push_back({"T=33 S=4096 (1-row tail group)", {{33, 4096 - 33, 0}}, false, false, !tp1});
        cases.push_back({"T=70 S=4096", {{70, 4096 - 70, 0}}, false, false, false});
        cases.push_back({"mixed multi-seq {23,1,18,33} dense+sparse", {{23, 2040, 0}, {1, 3000, 1}, {18, 100, 1}, {33, 3500, 0}},
                         false, false, true});
        cases.push_back({"mixed special rows (empty / short / slot mix / pad)", {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}},
                         true, false, false});

        for (const auto& nc : cases) {
            const P20w3GCase c  = build(nc.seqs, nc.special);
            const size_t     nt = c.T;
            const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            const std::string tag = nc.name + " " + tp;
            const P20w3GPair  pr  = verify(tag, gd, c, bt.b, kvd.view, dq.view(), dg.view(), qh, gh, dsel.view(), dcnt.view(),
                                           nc.graph);
            if (!nc.special) {  // independent serial reference (sparse-list semantics)
                auto dref = dalloc(nt * nq * HD * 2u);
                CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, bt.b, gd, dq.view(), dg.view(), kvd.view, dsel.view(),
                                                        dcnt.view(), uint32_t(stride), dref.view()));
                sync();
                check_close("p20-w3 gqa P20 vs serial ref (" + tag + ")", pr.p20.out, dl<uint16_t>(dref.view(), nt * nq * HD),
                            5e-3, -1);
            }
            if (nc.dense_only) {
                // The QSA exact-dense gate: P20 (sparse path over [0 .. pos] lists) vs the dense attention entry point. P20 is
                // 0-bit vs W15 here, so it must be within 1e-4 or no worse than W15's own deviation from the dense entry.
                auto ddense = dalloc(nt * nq * HD * 2u), dws = dalloc(gqa_attn_workspace_bytes(uint32_t(nt), gd));
                CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, bt.b, gd, dq.view(), dg.view(), kvd.view, ddense.view(), dws.view(),
                                                    false));
                sync();
                const auto      dref = dl<uint16_t>(ddense.view(), nt * nq * HD);
                const P20w3Diff dp   = p20w3_diff_bf16(pr.p20.out, dref);
                const P20w3Diff dw   = p20w3_diff_bf16(pr.w15.out, dref);
                const bool      okd  = dp.nonfinite == 0u && dp.rel <= std::max(1e-4, dw.rel);
                std::printf("  %s p20-w3 gqa exact-dense %s: P20 vs dense rel_l2=%.3e (W15 %.3e, gate max(1e-4, W15))\n",
                            okd ? "ok  " : "FAIL", tag.c_str(), dp.rel, dw.rel);
                CHECK(okd);
                check_close("p20-w3 gqa P20 vs dense entry (" + tag + ")", pr.p20.out, dref, 5e-3, -1);
            }
        }

        // page_tokens = 16 (257 pages / slot): mixed dense + sparse multi-sequence batch (non-pow2-aligned page crossings).
        {
            const uint32_t   pt = 16u, mp = 4096u / pt + 1u;
            const size_t     kn16 = size_t(2) * mp * pt * nkv * 256u;
            const auto       k16 = rand_bf16(rng, kn16, 1.0), v16 = rand_bf16(rng, kn16, 1.0);
            KvDev            kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pt);
            const P20w3GCase c    = build({{37, 2464, 0}, {40, 2016, 1}, {18, 100, 1}}, false);
            const size_t     nt   = c.T;
            const auto       qh = rand_bf16(rng, nt * nq * HD, 1.0), gh = rand_bf16(rng, nt * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(nt, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed {37,40,18} " + tp, gd, c, bt.b, kv16.view, dq.view(), dg.view(), qh, gh, dsel.view(),
                   dcnt.view(), false);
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
        std::unique_ptr<Qwen4StatePool> pool;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &pool));
        if (!pool) continue;
        CHECK_OK(pool->allocate_slot(0));
        CHECK_OK(pool->ensure_capacity(0, S));
        const PagedKvView kvp = pool->kv(0, 0);
        CHECK(kvp.kv_fp8 == (mode == 1) && kvp.kv_q8 == (mode == 2));
        const std::string kvm = mode == 0 ? "kv_bf16" : (mode == 1 ? "kv_fp8" : "kv_q8");

        // Fill all S positions of slot 0 (q / gate for every position, K / V written to the paged cache).
        const auto qg = rand_bf16(rng, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(rng, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(rng, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(rng, HD, -0.4, 0.4), kw = uni_bf16(rng, HD, -0.4, 0.4);
        auto dqg = dup(qg), dkk = dup(kr), dvv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t qrow_b = uint64_t(nq) * HD * 2u;
        auto dqa = dalloc(S * qrow_b), dga = dalloc(S * qrow_b);
        auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, 0));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dkk.view(), dvv.view(), dqw.view(), dkw.view(),
                                              kvp, dqa.view(), dga.view()));
        sync();
        const auto qall = dl<uint16_t>(dqa.view(), size_t(S) * nq * HD);
        const auto gall = dl<uint16_t>(dga.view(), size_t(S) * nq * HD);

        struct Sub {
            const char* name;
            uint32_t    p0a, na, p0b, nb;  // sequence a / b: first position, length (nb = 0: one sequence)
            bool        graph;
        };
        const Sub subs[] = {{"sparse T=20 @2540", S - 20u, 20u, 0u, 0u, mode == 2},
                            {"dense T=20 @2031..2050", 2031u, 20u, 0u, 0u, false},
                            {"straddle T=40 @2016..2055", 2016u, 40u, 0u, 0u, mode == 1},
                            {"mixed {dense 20 @2031, sparse 33 @2527}", 2031u, 20u, S - 33u, 33u, false}};
        for (const Sub& sb : subs) {
            P20w3GCase c;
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
            const P20w3GPair  pr  = verify(tag, gd, c, bt.b, kvp, dqt.view(), dgt.view(), qh, gh, dsel.view(), dcnt.view(),
                                           sb.graph);
            CHECK(p20w3_nonfinite_bf16(pr.p20.out) == 0u);
        }
    }
}

// ================================================ GDN ================================================
struct P20w3GdnRes {
    std::vector<uint16_t>           o;
    std::vector<std::vector<float>> s;   // final S of every sequence
    std::vector<float>              ws;  // the F32 workspace (W | U | P [| carry])
    bool                            ws_guard = true, o_guard = true, rec_ok = true;
    uint64_t                        p20p = 0, p20s = 0, w17p = 0, w17s = 0;
};

[[maybe_unused]] void p20w3_gdn_test() {
    std::printf("[p20-w3] GDN prep_p20 (3-term FP16 WMMA P_raw; mode 2: + L_raw) / scan_p20 (L2 warm-up) vs w10<true> + "
                "scan<6, t, t, t>\n");
    P20w3OverrideGuard guard_ov;

    // ---- knob / override parsing ----
    qwen4_gdn_set_prep_wmma_p20_override_for_test(2);
    CHECK(qwen4_gdn_p20_prep_mode_for_test() == 2);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(0);
    CHECK(qwen4_gdn_p20_prep_mode_for_test() == 0);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(7);
    CHECK(qwen4_gdn_p20_prep_mode_for_test() == 1);  // > 2 forces the default mode
    qwen4_gdn_set_scan_opt_p20_override_for_test(0);
    CHECK(!qwen4_gdn_p20_scan_enabled_for_test());
    qwen4_gdn_set_scan_opt_p20_override_for_test(5);
    CHECK(qwen4_gdn_p20_scan_enabled_for_test());
    qwen4_gdn_set_prep_wmma_p20_override_for_test(-1);
    qwen4_gdn_set_scan_opt_p20_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_PREP_WMMA_P20") == nullptr) CHECK(qwen4_gdn_p20_prep_mode_for_test() == 0);
    if (std::getenv("MAGNETO_Q4_GDN_SCAN_OPT_P20") == nullptr) CHECK(!qwen4_gdn_p20_scan_enabled_for_test());

    const char* const kEnvD[] = {"MAGNETO_Q4_GDN_PREP_WMMA_P20", "MAGNETO_Q4_GDN_SCAN_OPT_P20", "MAGNETO_Q4_GDN_W15",
                                 "MAGNETO_Q4_GDN_W16",           "MAGNETO_Q4_GDN_W17",          "MAGNETO_Q4_GDN_FAST_PREFILL",
                                 "MAGNETO_Q4_GDN_W7_OPT",        "MAGNETO_Q4_GDN_W8_OPT",       "MAGNETO_Q4_GDN_W9_PREP",
                                 "MAGNETO_Q4_GDN_W10_PREP",      "MAGNETO_Q4_GDN_PREP_W13",     "MAGNETO_Q4_GDN_SCAN_W12",
                                 "MAGNETO_Q4_GDN_FP16_WMMA",     "MAGNETO_Q4_GDN_FP16_RC",      "MAGNETO_Q4_GDN_PREP_OPT",
                                 "MAGNETO_Q4_GDN_PREP_WMMA_LP",  "MAGNETO_Q4_GDN_PREP_WMMA_P",  "MAGNETO_Q4_GDN_PREP_WMMA3_P"};
    bool env_unset = true;
    for (const char* e : kEnvD) env_unset = env_unset && std::getenv(e) == nullptr;

    Rng                rng(0x20A3D2ULL);
    constexpr size_t   kIn     = 2;  // input state records 0, 1 (never written)
    constexpr size_t   kMaxSeq = 4;
    constexpr uint64_t kGuardB = 4096;
    struct Case {
        const char*          tag;
        std::vector<int32_t> cu;
        std::vector<int32_t> sin_rec;
        int                  sub;    // sub-chunk override: 0 = one slice (whole workspace comparable), > 0 = slice tokens
        bool                 graph;  // HipGraph capture + replay (single-slice cases only)
        bool                 hdr;    // high-dynamic-range q (rows 2^-12 .. 2^12, tiny elements) and k (tiny elements, renormalized)
        uint32_t             nk, nv;
    };
    const std::vector<Case> cases = {
        {"T=64", {0, 64}, {0}, 0, true, false, 8u, 16u},
        {"T=100 tail fresh", {0, 100}, {-1}, 0, true, false, 8u, 16u},
        {"T=256 TP=1 heads (16/32)", {0, 256}, {0}, 0, false, false, 16u, 32u},
        {"T=256 high dynamic range", {0, 256}, {1}, 0, true, true, 8u, 16u},
        {"T=1024 sub=0", {0, 1024}, {0}, 0, false, false, 8u, 16u},
        {"T=2048 sub=0", {0, 2048}, {1}, 0, false, false, 8u, 16u},
        {"T=2048 sub=1024 (2 slices)", {0, 2048}, {0}, 1024, false, false, 8u, 16u},
        {"T=2100 sub=1024 fresh (3 slices)", {0, 2100}, {-1}, 1024, false, true, 8u, 16u},
        {"ragged {65,127,320}", {0, 65, 192, 512}, {0, -1, 1}, 0, true, false, 8u, 16u},
        {"ragged {1,63,64,130}", {0, 1, 64, 128, 258}, {0, 1, -1, 0}, 0, false, false, 8u, 16u},
    };

    // pp / ps < 0 with fast < 0: production default dispatch (every override -1). fast = 4: the pinned FAST_PREFILL=4 stage chain
    // (W7 on, W8 scan-only, W9 off, W10 on, W13 off, SCAN_W12 off, W15 / W16 off, W17 forced on = the legacy w10<true> +
    // scan<6, t, t, t> reference) with ONLY the P20 overrides pp (prep: 0 / 1 / 2) and ps (scan: 0 / 1) set.
    auto set_gdn = [](int fast, int pp, int ps) {
        const bool pin = fast >= 0;
        gdn_wmma_set_fast_prefill_override_for_test(fast);
        gdn_wmma_set_w7_opt_override_for_test(pin ? 1 : -1);
        qwen4_gdn_set_w8_opt_override_for_test(pin ? 2 : -1);
        qwen4_gdn_set_w9_prep_override_for_test(pin ? 0 : -1);
        qwen4_gdn_set_w10_prep_override_for_test(pin ? 1 : -1);
        gdn_set_prep_w13_override_for_test(pin ? 0 : -1);
        gdn_set_scan_w12_override_for_test(pin ? 0 : -1);
        gdn_set_w15_override_for_test(pin ? 0 : -1);
        gdn_set_w16_override_for_test(pin ? 0 : -1);
        gdn_set_w17_override_for_test(pin ? 1 : -1);
        qwen4_gdn_set_prep_wmma_p20_override_for_test(pin ? pp : -1);
        qwen4_gdn_set_scan_opt_p20_override_for_test(pin ? ps : -1);
    };
    // Rows 2^-12 .. 2^12 for q (+ every 7th element x 1e-5) and every 3rd k element x 1e-4 (k rows renormalized to unit L2).
    auto make_hdr = [](GdnIn& in, Rng& rr, size_t rows, size_t hd) {
        for (size_t rw = 0; rw < rows; ++rw) {
            const double qs = std::ldexp(1.0, int(rr.below(25u)) - 12);
            double       sk = 0.0;
            for (size_t x = 0; x < hd; ++x) {
                float& qe = in.q[rw * hd + x];
                qe        = static_cast<float>(double(qe) * qs * ((x % 7u) == 3u ? 1e-5 : 1.0));
                float& ke = in.k[rw * hd + x];
                ke        = static_cast<float>(double(ke) * ((x % 3u) == 1u ? 1e-4 : 1.0));
                sk += double(ke) * double(ke);
            }
            const double kn = 1.0 / std::sqrt(std::max(sk, 1e-300));
            for (size_t x = 0; x < hd; ++x) in.k[rw * hd + x] = static_cast<float>(double(in.k[rw * hd + x]) * kn);
        }
    };

    for (const auto& tc : cases) {
        GdnDims d;
        d.num_k_heads = tc.nk;
        d.num_v_heads = tc.nv;
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec = static_cast<uint64_t>(SZ) * 4u;
        const size_t   nrec = kIn + 2u * kMaxSeq;

        // State records: 0..kIn-1 inputs (random, never written), kIn..kIn+kMaxSeq-1 unused (0x5A canary), outputs after.
        auto dstate = dalloc(nrec * rec, false);
        CHECK_OK(gpu.st->memset_async(dstate.view(), 0x5A, nrec * rec));
        std::vector<std::vector<float>> init(kIn);
        for (size_t i = 0; i < kIn; ++i) {
            init[i].resize(SZ);
            for (auto& x : init[i]) x = static_cast<float>(rng.gauss() * 0.1);
            upload_bytes(dstate.view(i * rec, rec), init[i].data(), rec);
        }
        const SlotStateView sv{dstate.view(), rec};
        const size_t        T = static_cast<size_t>(tc.cu.back()), ns = tc.cu.size() - 1u;
        CHECK(tc.sin_rec.size() == ns && ns <= kMaxSeq);
        GdnIn in = gdn_gen(rng, T, d);  // L2-normalized q / k, beta in (0.1, 0.9), g in (-0.15, -0.005)
        if (tc.hdr) make_hdr(in, rng, T * nv, HD);
        GdnDev               dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[static_cast<size_t>(tc.cu[s + 1] - 1)] = static_cast<int32_t>(kIn + kMaxSeq + s);
        auto           bt    = make_batch(tc.cu, tc.sin_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow  = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        auto           o_buf = dalloc(T * orow + kGuardB, false);
        const uint64_t wsb   = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws    = dalloc(wsb + kGuardB, false);
        // Prep / scan launches per prefill: one per sub-chunk slice (single sequence, T > sub), else 1.
        const size_t slices =
            (tc.sub > 0 && ns == 1u && T > size_t(tc.sub)) ? (T + size_t(tc.sub) - 1u) / size_t(tc.sub) : 1u;

        auto launch = [&]() {
            return launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                              dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow),
                                              sv, o_buf.view(0, T * orow), ws.view(0, wsb));
        };
        auto prepare = [&]() {
            CHECK_OK(gpu.st->memset_async(ws.view(0, wsb), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(ws.view(wsb, kGuardB), 0xA5, kGuardB));
            CHECK_OK(gpu.st->memset_async(o_buf.view(0, T * orow), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(o_buf.view(T * orow, kGuardB), 0xA5, kGuardB));
            CHECK_OK(gpu.st->memset_async(dstate.view((kIn + kMaxSeq) * rec, kMaxSeq * rec), 0xFF, kMaxSeq * rec));
        };
        auto collect = [&](P20w3GdnRes& res) {
            std::vector<uint8_t> gb(kGuardB);
            download_bytes(ws.view(wsb, kGuardB), gb.data(), kGuardB);
            res.ws_guard = p20w3_all_bytes(gb, 0xA5u);
            download_bytes(o_buf.view(T * orow, kGuardB), gb.data(), kGuardB);
            res.o_guard = p20w3_all_bytes(gb, 0xA5u);
            res.ws.resize(wsb / 4u);
            download_bytes(ws.view(0, wsb), res.ws.data(), (wsb / 4u) * 4u);
            res.o = dl<uint16_t>(o_buf.view(0, T * orow), T * ROW);
            res.s.resize(ns);
            for (size_t s = 0; s < ns; ++s) res.s[s] = dl<float>(dstate.view((kIn + kMaxSeq + s) * rec, rec), SZ);
            // Canaries: input records bit-unchanged, the unused records still 0x5A, output records past ns still 0xFF.
            bool rok = true;
            for (size_t i = 0; i < kIn; ++i) rok = rok && p20w3_same(dl<float>(dstate.view(i * rec, rec), SZ), init[i]);
            std::vector<uint8_t> rb5(kMaxSeq * rec);
            download_bytes(dstate.view(kIn * rec, kMaxSeq * rec), rb5.data(), kMaxSeq * rec);
            rok = rok && p20w3_all_bytes(rb5, 0x5Au);
            if (ns < kMaxSeq) {
                std::vector<uint8_t> rbf((kMaxSeq - ns) * rec);
                download_bytes(dstate.view((kIn + kMaxSeq + ns) * rec, (kMaxSeq - ns) * rec), rbf.data(), rbf.size());
                rok = rok && p20w3_all_bytes(rbf, 0xFFu);
            }
            res.rec_ok = rok;
        };
        auto run = [&](int fast, int pp, int ps) {
            prepare();
            set_gdn(fast, pp, ps);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            qwen4_gdn_reset_p20_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            CHECK_OK(launch());
            sync();
            P20w3GdnRes res;
            res.p20p = qwen4_gdn_p20_prep_launches_for_test();
            res.p20s = qwen4_gdn_p20_scan_launches_for_test();
            res.w17p = qwen4_gdn_w17_prep_launches_for_test();
            res.w17s = qwen4_gdn_w17_scan_launches_for_test();
            set_gdn(-1, -1, -1);
            gdn_wmma_set_subchunk_override_for_test(-1);
            collect(res);
            return res;
        };

        const P20w3GdnRes lg  = run(4, 0, 0);  // legacy: w10<true> + scan<6, t, t, t>
        const P20w3GdnRes pm  = run(4, 1, 0);  // prep_p20 mode 1 only
        const P20w3GdnRes sm  = run(4, 0, 1);  // scan_p20 only
        const P20w3GdnRes bm  = run(4, 1, 1);  // both
        const P20w3GdnRes bm2 = run(4, 1, 1);  // determinism
        const P20w3GdnRes m2  = run(4, 2, 0);  // prep_p20 mode 2 (L_raw + P_raw on WMMA)

        // ---- launch counters (P20 takes over its stage's W17 slot) ----
        CHECK(lg.p20p == 0u && lg.p20s == 0u && lg.w17p == slices && lg.w17s == slices);
        CHECK(pm.p20p == slices && pm.p20s == 0u && pm.w17p == 0u && pm.w17s == slices);
        CHECK(sm.p20p == 0u && sm.p20s == slices && sm.w17p == slices && sm.w17s == 0u);
        CHECK(bm.p20p == slices && bm.p20s == slices && bm.w17p == 0u && bm.w17s == 0u);
        CHECK(m2.p20p == slices && m2.p20s == 0u && m2.w17p == 0u && m2.w17s == slices);

        // ---- 0-bit identities ----
        bool scan_eq = p20w3_same(sm.o, lg.o) && p20w3_same(sm.ws, lg.ws);  // scan_p20 == scan<6, t, t, t>
        bool both_eq = p20w3_same(bm.o, pm.o) && p20w3_same(bm.ws, pm.ws);  // scan_p20 on prep_p20's workspace
        bool determ  = p20w3_same(bm.o, bm2.o) && p20w3_same(bm.ws, bm2.ws);
        bool s_eq    = true;  // prep_p20 mode 1: L / A / W / U exact -> every S bit-identical to legacy
        for (size_t s = 0; s < ns; ++s) {
            scan_eq = scan_eq && p20w3_same(sm.s[s], lg.s[s]);
            both_eq = both_eq && p20w3_same(bm.s[s], pm.s[s]);
            determ  = determ && p20w3_same(bm.s[s], bm2.s[s]);
            s_eq    = s_eq && p20w3_same(pm.s[s], lg.s[s]);
        }

        // ---- W / U / P (single-slice layout: W[T][nv][128] | U[T][nv][128] | P[T][nv][64]) ----
        bool      wu_eq = true;
        P20w3Diff pd1, wd2, ud2, pd2;
        if (tc.sub == 0) {
            const size_t nW = T * nv * HD, nP = T * nv * 64u;
            CHECK(lg.ws.size() >= 2u * nW + nP);
            wu_eq = std::memcmp(pm.ws.data(), lg.ws.data(), 2u * nW * sizeof(float)) == 0;
            pd1   = p20w3_diff_f32(pm.ws.data() + 2u * nW, lg.ws.data() + 2u * nW, nP);
            wd2   = p20w3_diff_f32(m2.ws.data(), lg.ws.data(), nW);
            ud2   = p20w3_diff_f32(m2.ws.data() + nW, lg.ws.data() + nW, nW);
            pd2   = p20w3_diff_f32(m2.ws.data() + 2u * nW, lg.ws.data() + 2u * nW, nP);
        }

        // ---- tolerances: o (BF16) and the concatenated final S ----
        auto cat_s = [&](const P20w3GdnRes& x) {
            std::vector<float> all;
            for (const auto& v : x.s) all.insert(all.end(), v.begin(), v.end());
            return all;
        };
        const auto      sl = cat_s(lg), s2 = cat_s(m2), sb = cat_s(bm);
        const P20w3Diff o1 = p20w3_diff_bf16(pm.o, lg.o), ob = p20w3_diff_bf16(bm.o, lg.o), o2 = p20w3_diff_bf16(m2.o, lg.o);
        const P20w3Diff S2 = p20w3_diff_f32(s2.data(), sl.data(), sl.size());
        const size_t    nonfinite = p20w3_nonfinite_bf16(pm.o) + p20w3_nonfinite_bf16(bm.o) + p20w3_nonfinite_bf16(m2.o) +
                                 p20w3_nonfinite_bf16(lg.o) + p20w3_nonfinite_f32(sb) + p20w3_nonfinite_f32(s2) + o1.nonfinite +
                                 o2.nonfinite + S2.nonfinite + pd1.nonfinite + pd2.nonfinite + wd2.nonfinite + ud2.nonfinite;
        const bool guards = lg.ws_guard && pm.ws_guard && sm.ws_guard && bm.ws_guard && bm2.ws_guard && m2.ws_guard &&
                            lg.o_guard && pm.o_guard && sm.o_guard && bm.o_guard && bm2.o_guard && m2.o_guard && lg.rec_ok &&
                            pm.rec_ok && sm.rec_ok && bm.rec_ok && bm2.rec_ok && m2.rec_ok;
        const bool wup_ok = tc.sub != 0 || (wu_eq && pd1.rel < 1e-4 && wd2.rel < 1e-4 && ud2.rel < 1e-4 && pd2.rel < 1e-4);
        const bool tol_ok = o1.rel < 1e-4 && ob.rel < 1e-4 && o2.rel < 5e-4 && S2.rel < 5e-4;
        const bool pass   = scan_eq && both_eq && determ && s_eq && wup_ok && tol_ok && nonfinite == 0u && guards;
        std::printf("  %s p20-w3 gdn %-34s scan==legacy %s | prep+scan==prep %s | det %s | S(m1)==legacy %s | W/U(m1) %s P(m1) "
                    "%.2e | m2 W %.2e U %.2e P %.2e S %.2e o %.2e | o m1 %.2e both %.2e | guards %s\n",
                    pass ? "ok  " : "FAIL", tc.tag, scan_eq ? "bit-eq" : "DIFF", both_eq ? "bit-eq" : "DIFF",
                    determ ? "bit-eq" : "DIFF", s_eq ? "bit-eq" : "DIFF", tc.sub != 0 ? "n/a" : (wu_eq ? "bit-eq" : "DIFF"),
                    pd1.rel, wd2.rel, ud2.rel, pd2.rel, S2.rel, o2.rel, o1.rel, ob.rel, guards ? "ok" : "OVERRUN");
        CHECK(scan_eq);
        CHECK(both_eq);
        CHECK(determ);
        CHECK(s_eq);
        CHECK(wup_ok);
        CHECK(o1.rel < 1e-4);
        CHECK(ob.rel < 1e-4);
        CHECK(o2.rel < 5e-4);
        CHECK(S2.rel < 5e-4);
        CHECK(nonfinite == 0u);
        CHECK(guards);

        // ---- default dispatch (every override -1, env unset): legacy W17 prep + legacy W17 scan, bit-identical to lg ----
        if (env_unset) {
            const P20w3GdnRes df = run(-1, -1, -1);
            bool              eq = p20w3_same(df.o, lg.o) && p20w3_same(df.ws, lg.ws);
            for (size_t s = 0; s < ns; ++s) eq = eq && p20w3_same(df.s[s], lg.s[s]);
            std::printf("  %s p20-w3 gdn %-34s default dispatch == legacy W17 prep + scan (%s, P20 %llu / %llu, W17 %llu / %llu)\n",
                        eq ? "ok  " : "FAIL", tc.tag, eq ? "bit-eq" : "DIFF", static_cast<unsigned long long>(df.p20p),
                        static_cast<unsigned long long>(df.p20s), static_cast<unsigned long long>(df.w17p),
                        static_cast<unsigned long long>(df.w17s));
            CHECK(eq);
            CHECK(df.p20p == 0u && df.p20s == 0u && df.w17p == slices && df.w17s == slices);
        }

        // ---- HipGraph: capture prep_p20 + scan_p20 (single slice), replay on the captured inputs, then on NEW q / k / v /
        //      beta / g written in place; each replay must equal the eager prep_p20 + scan_p20 result on the same inputs ----
        if (tc.graph) {
            std::unique_ptr<HipGraphExec> exec;
            prepare();
            set_gdn(4, 1, 1);
            gdn_wmma_set_subchunk_override_for_test(tc.sub);
            qwen4_gdn_reset_p20_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch());
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t cap_p = qwen4_gdn_p20_prep_launches_for_test(), cap_s = qwen4_gdn_p20_scan_launches_for_test();
            set_gdn(-1, -1, -1);
            gdn_wmma_set_subchunk_override_for_test(-1);
            CHECK(cap_p == 1u && cap_s == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                auto replay = [&]() {
                    prepare();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    P20w3GdnRes res;
                    collect(res);
                    return res;
                };
                auto same_res = [&](const P20w3GdnRes& x, const P20w3GdnRes& y) {
                    bool eq = p20w3_same(x.o, y.o) && p20w3_same(x.ws, y.ws) && x.ws_guard && x.o_guard && x.rec_ok;
                    for (size_t s = 0; s < ns; ++s) eq = eq && p20w3_same(x.s[s], y.s[s]);
                    return eq;
                };
                const P20w3GdnRes g0  = replay();
                const bool        eq0 = same_res(g0, bm);
                // New inputs, same device addresses / host shapes (the per-step device data of a captured prefill).
                GdnIn in2 = gdn_gen(rng, T, d);
                if (tc.hdr) make_hdr(in2, rng, T * nv, HD);
                upload_bytes(dvi.q.view(0, T * qrow), in2.q.data(), T * qrow);
                upload_bytes(dvi.k.view(0, T * qrow), in2.k.data(), T * qrow);
                upload_bytes(dvi.v.view(0, T * qrow), in2.v.data(), T * qrow);
                upload_bytes(dvi.beta.view(0, T * brow), in2.beta.data(), T * brow);
                upload_bytes(dvi.g.view(0, T * brow), in2.g.data(), T * brow);
                const P20w3GdnRes e2  = run(4, 1, 1);
                const P20w3GdnRes g1  = replay();
                const bool        eq1 = same_res(g1, e2) && !p20w3_same(e2.o, bm.o);
                std::printf("  %s p20-w3 gdn %-34s HipGraph replay == eager (captured inputs %s, updated inputs %s)\n",
                            (eq0 && eq1) ? "ok  " : "FAIL", tc.tag, eq0 ? "bit-eq" : "DIFF", eq1 ? "bit-eq" : "DIFF");
                CHECK(eq0);
                CHECK(eq1);
                CHECK(e2.p20p == 1u && e2.p20s == 1u);
                CHECK(qwen4_gdn_p20_prep_launches_for_test() == 1u);  // the eager run's; replays do not enqueue
                CHECK(qwen4_gdn_p20_scan_launches_for_test() == 1u);
            }
        }
    }
}

[[maybe_unused]] void test_p20_w3_gqa_gdn_gpu() {
    p20w3_reset_all();
    p20w3_gqa_test();
    p20w3_reset_all();
    p20w3_gdn_test();
    p20w3_reset_all();
}
