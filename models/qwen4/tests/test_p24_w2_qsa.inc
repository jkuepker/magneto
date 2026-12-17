// models/qwen4/tests/test_p24_w2_qsa.inc -- [P24-W2] Low-BQ grouped QSA prefill kernels
// (`MAGNETO_Q4_PF_QSA_BQ4_P24`: mode 1 = kBQ=4 `k_gqa_sparse_wmma_bq4_p24`, mode 2 = kBQ=8 `k_gqa_sparse_wmma_bq8_p24`,
// mode 0 = P23 kBQ=16).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness
// helpers (gpu, sync, dalloc, dup, dl, f2b, b2f, Rng, rand_bf16, uni_bf16, iota_i, make_batch, make_kv, KvDev,
// CHECK, CHECK_OK, check_bits, check_close) and AFTER `test_p23_w2_nonmoe.inc`.
//
// INTEGRATION (coordinator, in `test_qwen4_kernels_gpu.cpp`):
//   P24 mode 1 (`bq4`) is default-ON on the unpinned production dispatch, so pre-P24 suites that assert default-dispatch
//   P23 / W15 counters or bits with every GQA override at -1 (e.g. `test_p23_w2_nonmoe_gpu`) must run with P24 pinned off:
//     1. `#include "test_p24_w2_qsa.inc"` after `#include "test_p23_w4_fitq.inc"`.
//     2. `qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(0);` next to the startup pins in `main()`.
//     3. `qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(-1); run_p24_w2_qsa_tests();` at the end of `main()`.
//
// Every helper lives in `p24_w2_qsa_test`; an RAII guard restores every override touched by this suite to -1 on exit.

} // namespace
#include "../kernels/qwen4_gqa_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// Pre-P24 GQA test hooks (defined in qwen4_gqa_wmma.hip; duplicate declarations are legal and match verbatim).
void     qwen4_gqa_set_pf_qsa_p23_override_for_test(int mode);
uint64_t qwen4_gqa_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_set_splitd_p21_override_for_test(int mode);
void     qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode);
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
namespace p24_w2_qsa_test {

struct Diff {
    double rel       = 0.0;
    double max_abs   = 0.0;
    size_t nonfinite = 0;
};

Diff diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    Diff         d;
    double       num = 0.0, den = 0.0;
    const size_t n   = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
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

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

void reset_all_overrides() {
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(-1);
    qwen4_gqa_set_pf_qsa_p23_override_for_test(-1);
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

void reset_counters() {
    qwen4_gqa_reset_pf_qsa_bq4_p24_launches_for_test();
    qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
    qwen4_gqa_reset_w15_launches_for_test();
    qwen4_gqa_reset_w17_launches_for_test();
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        reset_all_overrides();
        reset_counters();
    }
};

// Pin the W15 slot (so ONLY p24 / p23 / w17 decide the kernel), or leave all overrides at -1 (production default).
void set_dispatch(int p24, int p23, bool pin, int w17) {
    gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
    gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
    gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
    gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
    gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
    gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w16_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w15_override_for_test(pin ? 1 : -1);
    qwen4_gqa_set_sparse_bq32_p20_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_splitd_p21_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_w17_override_for_test(w17);
    qwen4_gqa_set_pf_qsa_p23_override_for_test(p23);
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(p24);
}

struct Seq {
    int32_t len, pos0, slot;
};

struct GCase {
    std::vector<int32_t> cu, pos, slot, cnt, sel;
    size_t               T = 0;
};

struct GOut {
    std::vector<uint16_t> out;
    uint64_t              p24   = 0;
    uint64_t              p24_1 = 0;
    uint64_t              p24_2 = 0;
    uint64_t              p23   = 0;
    uint64_t              w15   = 0;
    uint64_t              w17   = 0;
};

} // namespace p24_w2_qsa_test

[[maybe_unused]] void run_p24_w2_qsa_tests() {
    namespace pt = p24_w2_qsa_test;
    pt::Guard guard;
    std::printf("[p24-w2] Low-BQ grouped QSA prefill (MAGNETO_Q4_PF_QSA_BQ4_P24: mode 1 = bq4, mode 2 = bq8) vs P23\n");

    Rng          rng(0x24A5A2ULL);
    const size_t HD     = 256u;
    const size_t stride = kSelStride;
    CHECK(stride >= 2051u);

    const char* const kEnvG[] = {"MAGNETO_Q4_PF_QSA_BQ4_P24", "MAGNETO_Q4_PF_QSA_P23",   "MAGNETO_Q4_GQA_SPLITD_P21",
                                 "MAGNETO_Q4_GQA_SPARSE_BQ32_P20", "MAGNETO_Q4_GQA_W15", "MAGNETO_Q4_GQA_W16",
                                 "MAGNETO_Q4_GQA_W17",      "MAGNETO_Q4_GQA_QPACK_W14",  "MAGNETO_Q4_GQA_W12",
                                 "MAGNETO_Q4_GQA_W10",      "MAGNETO_Q4_GQA_W5_OPT",     "MAGNETO_Q4_QSA_7B_OPT",
                                 "MAGNETO_Q4_QSA_SQ_LDS",   "MAGNETO_Q4_QSA_Q_CACHE",    "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnvG) env_unset = env_unset && !pt::env_set(e);

    // ---- 1. Knob, override normalization & counter reset ----
    {
        bool ok = true;
        qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(0);
        ok = ok && qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test() == 0;
        qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(1);
        ok = ok && qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test() == 1;
        qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(2);
        ok = ok && qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test() == 2;
        qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(9);
        ok = ok && qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test() == 1;
        qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(-1);
        ok = ok && qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test() == -1;
        const char* e = std::getenv("MAGNETO_Q4_PF_QSA_BQ4_P24");
        int         want_env = 0;
        if (e != nullptr && e[0] != '\0') {
            if (std::strcmp(e, "0") == 0) want_env = 0;
            else if (std::strcmp(e, "2") == 0) want_env = 2;
            else want_env = 1;
        }
        ok = ok && qwen4_gqa_pf_qsa_bq4_p24_env_mode_for_test() == want_env;
        qwen4_gqa_reset_pf_qsa_bq4_p24_launches_for_test();
        ok = ok && qwen4_gqa_pf_qsa_bq4_p24_launches_for_test() == 0u &&
             qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(1) == 0u &&
             qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(2) == 0u;
        CHECK(ok);
        std::printf("  knob PF_QSA_BQ4_P24 (override -1/0/1/2/9, env mode=%d, counter reset): %s\n", want_env,
                    ok ? "PASS" : "FAIL");
    }

    const auto sparse_list = [](int32_t p, int32_t shift) {
        std::vector<int32_t> lst;
        for (int32_t base = shift; base + 128 <= p - 8; base += 128) {
            for (int32_t dd = 0; dd < 32; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 40; dd < 48; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 56; dd < 60; ++dd) lst.push_back(base + dd);
            lst.push_back(base + 70);
            lst.push_back(base + 93);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };
    const auto rand_list = [&rng](int32_t p) {
        std::vector<int32_t> lst;
        const double         dens = std::min(0.3, 1000.0 / double(std::max(1, p)));
        for (int32_t j = 0; j < p - 8; ++j) {
            if (rng.uni() < dens) lst.push_back(j);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };

    const auto build = [&](const std::vector<pt::Seq>& seqs, bool special) {
        pt::GCase c;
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

    const auto run_gqa = [&](int p24, int p23, bool pin, int w17, const GqaDims& gd, size_t T, const Q4Batch& b,
                             const PagedKvView& kv, const DeviceView& q, const DeviceView& g, const DeviceView& sel,
                             const DeviceView& cnt) {
        const uint64_t ob  = uint64_t(T) * gd.num_q_heads * HD * 2u;
        auto           out = dalloc(ob, false);
        auto           ws  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, ob));
        pt::set_dispatch(p24, p23, pin, w17);
        pt::reset_counters();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(),
                                            false));
        sync();
        pt::GOut o;
        o.p24   = qwen4_gqa_pf_qsa_bq4_p24_launches_for_test();
        o.p24_1 = qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(1);
        o.p24_2 = qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(2);
        o.p23   = qwen4_gqa_pf_qsa_p23_launches_for_test();
        o.w15   = qwen4_gqa_w15_launches_for_test();
        o.w17   = qwen4_gqa_w17_launches_for_test();
        pt::reset_all_overrides();
        o.out = dl<uint16_t>(out.view(), size_t(ob / 2u));
        return o;
    };

    bool all_ok = true;

    const auto verify = [&](const std::string& tag, const GqaDims& gd, const pt::GCase& c, const Q4Batch& b,
                            const PagedKvView& kv, const DeviceView& q, const DeviceView& g, const DeviceView& sel,
                            const DeviceView& cnt, bool dense_only, bool graph, bool check_ref) {
        const size_t   T   = c.T;
        const size_t   nq  = gd.num_q_heads;
        const pt::GOut p23 = run_gqa(0, 1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const pt::GOut m1  = run_gqa(1, 1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const pt::GOut m2  = run_gqa(2, 1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const pt::GOut m1a = run_gqa(1, 1, true, 0, gd, T, b, kv, q, g, sel, cnt);
        const pt::GOut m2a = run_gqa(2, 1, true, 0, gd, T, b, kv, q, g, sel, cnt);

        // Counter & override precedence checks:
        const bool cnt_ok = (p23.p24 == 0u && p23.p23 == 1u && p23.w15 == 1u) &&
                            (m1.p24 == 1u && m1.p24_1 == 1u && m1.p24_2 == 0u && m1.p23 == 0u && m1.w15 == 0u) &&
                            (m2.p24 == 1u && m2.p24_1 == 0u && m2.p24_2 == 1u && m2.p23 == 0u && m2.w15 == 0u) &&
                            (m1a.p24 == 1u && m1a.p24_1 == 1u) && (m2a.p24 == 1u && m2a.p24_2 == 1u);
        if (!cnt_ok) std::fprintf(stderr, "  FAIL p24w2 qsa counters (%s)\n", tag.c_str());
        CHECK(cnt_ok);

        // Pinned W15 with p24 == -1 must NOT engage P24:
        const pt::GOut pin_neg = run_gqa(-1, 1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const bool     pin_ok  = (pin_neg.p24 == 0u && pin_neg.p23 == 1u && pt::same_bytes(pin_neg.out, p23.out));
        CHECK(pin_ok);

        // kW17 heaviest-first vs ascending block order: bit-identical for BOTH mode 1 and mode 2:
        check_bits(("p24w2 qsa bq4 w17 == asc (" + tag + ")").c_str(), m1.out.data(), m1a.out.data(), m1.out.size() * 2u);
        check_bits(("p24w2 qsa bq8 w17 == asc (" + tag + ")").c_str(), m2.out.data(), m2a.out.data(), m2.out.size() * 2u);
        bool ok = cnt_ok && pin_ok && pt::same_bytes(m1.out, m1a.out) && pt::same_bytes(m2.out, m2a.out);

        // Production default dispatch (all overrides -1, env unset): pruned to P23 (kBQ = 16).
        if (env_unset) {
            const pt::GOut df = run_gqa(-1, -1, false, -1, gd, T, b, kv, q, g, sel, cnt);
            const bool     dok = (df.p24 == 0u && df.p24_1 == 0u && df.p24_2 == 0u && df.p23 == 1u &&
                              pt::same_bytes(df.out, p23.out));
            if (!dok) {
                std::fprintf(stderr, "  FAIL p24w2 qsa default dispatch (%s): p24=%llu/%llu/%llu p23=%llu same=%d\n",
                             tag.c_str(), static_cast<unsigned long long>(df.p24),
                             static_cast<unsigned long long>(df.p24_1), static_cast<unsigned long long>(df.p24_2),
                             static_cast<unsigned long long>(df.p23), int(pt::same_bytes(df.out, p23.out)));
            }
            CHECK(dok);
            ok = ok && dok;
        }

        // Accuracy vs P23 (D-split 2x8-step WMMA reduction; S = 2051 1-ULP BF16 rounding -> exact-dense rel_l2 <= 5e-4, sparse <= 2e-3, max_abs <= 2e-2):
        const pt::Diff d1      = pt::diff_bf16(m1.out, p23.out);
        const pt::Diff d2      = pt::diff_bf16(m2.out, p23.out);
        const double   rel_lim = dense_only ? 5e-4 : 2e-3;
        const double   abs_lim = 2e-2;
        const bool     ok1     = (d1.nonfinite == 0u && d1.rel <= rel_lim && d1.max_abs <= abs_lim);
        const bool     ok2     = (d2.nonfinite == 0u && d2.rel <= rel_lim && d2.max_abs <= abs_lim);
        if (!ok1 || !ok2) {
            std::fprintf(stderr,
                         "  FAIL p24w2 qsa vs P23 (%s): bq4(rel=%.3e max=%.3e nf=%zu) bq8(rel=%.3e max=%.3e nf=%zu) "
                         "lim(rel=%.1e max=%.1e)\n",
                         tag.c_str(), d1.rel, d1.max_abs, d1.nonfinite, d2.rel, d2.max_abs, d2.nonfinite, rel_lim,
                         abs_lim);
        }
        CHECK(ok1);
        CHECK(ok2);
        ok = ok && ok1 && ok2;

        if (check_ref) {
            auto dref = dalloc(T * nq * HD * 2u);
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), dref.view()));
            sync();
            const auto     ref = dl<uint16_t>(dref.view(), T * nq * HD);
            const pt::Diff r1  = pt::diff_bf16(m1.out, ref);
            const pt::Diff r2  = pt::diff_bf16(m2.out, ref);
            const bool     rok = (r1.nonfinite == 0u && r1.rel <= 5e-3 && r2.nonfinite == 0u && r2.rel <= 5e-3);
            if (!rok) {
                std::fprintf(stderr, "  FAIL p24w2 qsa vs serial ref (%s): bq4=%.3e bq8=%.3e\n", tag.c_str(), r1.rel,
                             r2.rel);
            }
            CHECK(rok);
            ok = ok && rok;
        }

        // Exact-dense gate (T <= 2051, full lists): BOTH bq4 and bq8 must match dense attention within tolerance.
        if (dense_only) {
            auto ddense = dalloc(T * nq * HD * 2u);
            auto dws    = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b, gd, q, g, kv, ddense.view(), dws.view(), false));
            sync();
            const auto     dr   = dl<uint16_t>(ddense.view(), T * nq * HD);
            const pt::Diff dd1  = pt::diff_bf16(m1.out, dr);
            const pt::Diff dd2  = pt::diff_bf16(m2.out, dr);
            const pt::Diff ddp  = pt::diff_bf16(p23.out, dr);
            // At S = 2051, random V averages to RMS ~0.022 so a 1-ULP BF16 flip gives rel_l2 ~1.5e-4.
            const double   dlim = std::max(5e-4, ddp.rel);
            const bool     dok1 = (dd1.nonfinite == 0u && dd1.rel <= dlim && dd1.max_abs <= 2e-2);
            const bool     dok2 = (dd2.nonfinite == 0u && dd2.rel <= dlim && dd2.max_abs <= 2e-2);
            std::printf("  %s p24w2 exact-dense %s: bq4(rel=%.3e max=%.3e) bq8(rel=%.3e max=%.3e) P23(rel=%.3e)\n",
                        (dok1 && dok2) ? "ok  " : "FAIL", tag.c_str(), dd1.rel, dd1.max_abs, dd2.rel, dd2.max_abs,
                        ddp.rel);
            CHECK(dok1);
            CHECK(dok2);
            ok = ok && dok1 && dok2;
        }

        // HipGraph capture + 2 replays for BOTH mode 1 and mode 2:
        if (graph) {
            for (const int mode : {1, 2}) {
                const uint64_t                ob    = uint64_t(T) * nq * HD * 2u;
                auto                          out_g = dalloc(ob, false);
                auto                          ws_g  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
                std::unique_ptr<HipGraphExec> exec;
                pt::set_dispatch(mode, 1, true, -1);
                pt::reset_counters();
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out_g.view(),
                                                    ws_g.view(), false));
                CHECK_OK(gpu.st->end_capture(&exec));
                pt::reset_all_overrides();
                CHECK(qwen4_gqa_pf_qsa_bq4_p24_launches_for_test() == 1u);
                CHECK(qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(mode) == 1u);
                CHECK(exec != nullptr && exec->valid());
                const auto& expected = (mode == 1) ? m1.out : m2.out;
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto gr = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                        check_bits(("p24w2 qsa graph replay mode=" + std::to_string(mode) + " (" + tag + ")").c_str(),
                                   gr.data(), expected.data(), expected.size() * 2u);
                        ok = ok && pt::same_bytes(gr, expected);
                    }
                }
                CHECK(qwen4_gqa_pf_qsa_bq4_p24_launches_for_test() == 1u);  // replays never count
            }
        }

        all_ok = all_ok && ok;
    };

    // ---- 2. T < 16 stays on Class X (P24 never engages; mode 0 == 1 == 2 bit-identical) ----
    {
        GqaDims gd{};
        gd.num_q_heads  = 8u;
        gd.num_kv_heads = 1u;
        const size_t nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const auto   kinit = rand_bf16(rng, size_t(2) * 256u * nkv * 256u, 1.0);
        const auto   vinit = rand_bf16(rng, size_t(2) * 256u * nkv * 256u, 1.0);
        KvDev        kvd   = make_kv(1, 2, &kinit, &vinit, uint32_t(nkv));
        const pt::GCase c  = build({{7, 0, 0}}, false);
        const auto   qh    = rand_bf16(rng, c.T * nq * HD, 1.0), gh = rand_bf16(rng, c.T * nq * HD, 1.5);
        auto         bt    = make_batch(c.cu, {-1}, std::vector<int32_t>(c.T, -1), c.pos, c.slot);
        auto         dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
        const pt::GOut o0 = run_gqa(0, 1, true, -1, gd, c.T, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        const pt::GOut o1 = run_gqa(1, 1, true, -1, gd, c.T, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        const pt::GOut o2 = run_gqa(2, 1, true, -1, gd, c.T, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view());
        const bool     ok = (o0.p24 == 0u && o1.p24 == 0u && o2.p24 == 0u && o0.p23 == 0u &&
                         pt::same_bytes(o1.out, o0.out) && pt::same_bytes(o2.out, o0.out));
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // ---- 3. BF16 paged KV (kKvMode = 0), TP=1 (16/2) and TP=2 (8/1) ----
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp        = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";
        const uint32_t    max_pages = 17u;  // 17 * 256 = 4352 > 4096
        const size_t      kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto        kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
        KvDev             kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));

        struct Named {
            std::string          name;
            std::vector<pt::Seq> seqs;
            bool                 special, dense_only, graph, check_ref;
        };
        std::vector<Named> cases = {
            {"T=16 dense @0", {{16, 0, 0}}, false, true, false, true},
            {"T=19 dense @0 (partial bq4/bq8)", {{19, 0, 0}}, false, true, false, true},
            {"T=33 dense @0", {{33, 0, 0}}, false, true, false, true},
            {"T=255 dense @0", {{255, 0, 0}}, false, true, false, false},
            {"T=2051 dense @0 (ctx 2051)", {{2051, 0, 0}}, false, true, false, false},
            {"T=48 dense pos 2003..2050", {{48, 2003, 0}}, false, true, tp1, true},
            {"T=2100 @0 (dense ramp + sparse tail)", {{2100, 0, 0}}, false, false, !tp1, false},
            {"T=17 pos 2035..2051 (1 sparse row)", {{17, 2035, 0}}, false, false, false, true},
            {"T=40 pos 2016..2055 (straddle)", {{40, 2016, 0}}, false, false, false, true},
            {"T=70 S=4096 (sparse tail)", {{70, 4096 - 70, 0}}, false, false, tp1, true},
            {"ragged {65,127,320}", {{65, 0, 0}, {127, 1900, 1}, {320, 2500, 0}}, false, false, !tp1, false},
            {"ragged odd {5,13,19,41}", {{5, 0, 0}, {13, 2044, 1}, {19, 3000, 0}, {41, 4050, 1}}, false, false, false, true},
            {"mixed special rows", {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}}, true, false, false, true},
        };
        if (!tp1) {
            cases.push_back({"T=4096 @0 (full 4K sparse+dense)", {{4096, 0, 0}}, false, false, false, false});
        }
        for (const auto& nc : cases) {
            const pt::GCase c  = build(nc.seqs, nc.special);
            const size_t    T  = c.T;
            const auto      qh = rand_bf16(rng, T * nq * HD, 1.0), gh = rand_bf16(rng, T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), c.pos,
                                 c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify(nc.name + " " + tp, gd, c, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view(),
                   nc.dense_only && !nc.special, nc.graph, nc.check_ref);
        }

        // page_tokens = 16 (frequent page crossings across merged tiles).
        {
            const uint32_t  pgt  = 16u;
            const uint32_t  mp   = 4096u / pgt + 1u;
            const size_t    kn16 = size_t(2) * mp * pgt * nkv * 256u;
            const auto      k16 = rand_bf16(rng, kn16, 1.0), v16 = rand_bf16(rng, kn16, 1.0);
            KvDev           kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pgt);
            const pt::GCase c    = build({{37, 2464, 0}, {40, 2016, 1}, {18, 100, 1}}, false);
            const auto      qh   = rand_bf16(rng, c.T * nq * HD, 1.0), gh = rand_bf16(rng, c.T * nq * HD, 1.5);
            auto            bt   = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(c.T, -1), c.pos,
                                              c.slot);
            auto            dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed " + tp, gd, c, bt.b, kv16.view, dq.view(), dg.view(), dsel.view(), dcnt.view(),
                   false, false, true);
        }
    }

    // ---- 4. FP8 (kKvMode = 1) and INT8 (kKvMode = 2) paged KV through Qwen4StatePool ----
    for (int kv_mode = 1; kv_mode < 3; ++kv_mode) {
        constexpr uint32_t S = 4096u;
        GqaDims            gd{};
        gd.num_q_heads  = 8u;
        gd.num_kv_heads = 1u;
        const size_t     nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        Qwen4StateConfig sc;
        sc.tp                = 1;
        sc.num_slots         = 2;
        sc.max_model_len     = S;
        sc.page_tokens       = 16;
        sc.num_pages         = 2u * (S / 16u);
        sc.spec_rows         = 0;
        sc.enable_snapshots  = true;
        sc.num_linear_layers = 1;
        sc.gdn_nk_local      = 1;
        sc.gdn_nv_local      = 1;
        sc.num_ple_layers    = 1;
        sc.ple_channels      = 8;
        sc.num_full_layers   = 1;
        sc.num_mtp_layers    = 0;
        sc.nkv_local         = uint32_t(nkv);
        sc.qsa_enabled       = true;
        sc.kv_fp8            = (kv_mode == 1);
        sc.kv_q8             = (kv_mode == 2);

        HipDevice*                      devs[1] = {gpu.dev.get()};
        std::unique_ptr<Qwen4StatePool> pool;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &pool));
        if (!pool) continue;
        CHECK_OK(pool->allocate_slot(0));
        CHECK_OK(pool->ensure_capacity(0, S));
        CHECK_OK(pool->allocate_slot(1));
        CHECK_OK(pool->ensure_capacity(1, S));
        const PagedKvView kvp = pool->kv(0, 0);

        const auto     qg = rand_bf16(rng, size_t(S) * nq * 2u * HD, 1.2);
        const auto     kr = rand_bf16(rng, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(rng, size_t(S) * nkv * HD, 1.1);
        const auto     qw = uni_bf16(rng, HD, -0.4, 0.4), kw = uni_bf16(rng, HD, -0.4, 0.4);
        auto           dqg = dup(qg), dkk = dup(kr), dvv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t qrow_b = uint64_t(nq) * HD * 2u;
        auto           dqa = dalloc(S * qrow_b), dga = dalloc(S * qrow_b);
        for (int32_t sl = 0; sl < 2; ++sl) {
            auto bfill =
                make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, sl));
            CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dkk.view(), dvv.view(), dqw.view(),
                                                  dkw.view(), kvp, dqa.view(), dga.view()));
        }
        sync();
        const auto qall = dl<uint16_t>(dqa.view(), size_t(S) * nq * HD);
        const auto gall = dl<uint16_t>(dga.view(), size_t(S) * nq * HD);

        struct Sub {
            const char*          name;
            std::vector<pt::Seq> seqs;
            bool                 dense, graph;
        };
        const Sub subs[] = {
            {"dense T=23 @2028..2050", {{23, 2028, 0}}, true, false},
            {"straddle T=40 @2016..2055", {{40, 2016, 0}}, false, kv_mode == 1},
            {"sparse T=35 @S=4096", {{35, int32_t(S) - 35, 0}}, false, kv_mode == 2},
            {"ragged {19,27,33}", {{19, 100, 0}, {27, 2040, 1}, {33, int32_t(S) - 33, 0}}, false, false},
        };
        for (const Sub& sb : subs) {
            const pt::GCase       c = build(sb.seqs, false);
            std::vector<uint16_t> qh(c.T * nq * HD), gh(c.T * nq * HD);
            for (size_t t = 0; t < c.T; ++t) {
                std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
            }
            auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            auto bt  = make_batch(c.cu, std::vector<int32_t>(sb.seqs.size(), -1), std::vector<int32_t>(c.T, -1), c.pos,
                                  c.slot);
            verify(std::string(kv_mode == 1 ? "kv_fp8 " : "kv_q8 ") + sb.name, gd, c, bt.b, kvp, dqt.view(), dgt.view(),
                   dsel.view(), dcnt.view(), sb.dense, sb.graph, true);
        }
    }

    pt::reset_all_overrides();
    std::printf("  PF_QSA_BQ4_P24 (mode 1 bq4 + mode 2 bq8) vs P23 (BF16/FP8/INT8 KV, dense<=2051, sparse 4K, ragged, "
                "w17, graph, counters): %s\n",
                all_ok ? "PASS" : "FAIL");
}
