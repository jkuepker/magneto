// models/qwen4/tests/test_p30w2_prefill_attn.inc -- [P30W2] prefill attention slice (gfx1201):
//   * MAGNETO_Q4_PF_QSA_P30W2       : k_gqa_sparse_wmma_grouped_p23<.., kDenseOnly> (exact-dense 16-token chunks, bit-identical)
//                                     + k_gqa_sparse_wmma_bq8_p30w2 (8-token blocks, exact LDS-bitmap key union, BF16 WMMA)
//   * MAGNETO_Q4_PF_GDN_BF16_P30W2  : k_gdn_chunk_prep_p30w2 (BF16 WMMA Step 1) + k_gdn_chunk_scan<6, t, t, t, f, f, kP30>
//                                     (all-BF16 scan: Q S on wmma3; S bit-identical to scan<6, t, t, t>)
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness helpers (gpu, sync,
// dalloc, dup, dl, upload_bytes, b2f, Rng, rand_bf16, uni_bf16, iota_i, make_batch, make_kv, KvDev, kSelStride, gdn_gen,
// gdn_upload, gdn_run, CHECK, CHECK_OK, check_bits). It briefly closes the anonymous namespace to include the kernel headers and
// forward-declare hooks no header declares (verbatim signatures), then reopens it. Every helper lives in `p30w2_pa_test`.
//
// WIRING (coordinator, 3 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p30_mhc_p2p.inc"` (before the closing `} // namespace`):
//          #include "test_p30w2_prefill_attn.inc"
//   2. in main(), next to the other startup pins (both P30W2 toggles default ON: legacy suites keep their pre-P30W2 kernels /
//      counters / bits -- p22-w4 / p23-w2 / p24-w2 / p27b / p29w6 default-dispatch and P23 / w10<true> counter asserts):
//          qwen4_gqa_set_pf_qsa_p30w2_override_for_test(0); qwen4_gdn_set_pf_bf16_p30w2_override_for_test(0);
//   3. at the end of main(), after `CHECK(qwen4_p30_mhc_p2p_gpu_test());`:
//          qwen4_gqa_set_pf_qsa_p30w2_override_for_test(-1); qwen4_gdn_set_pf_bf16_p30w2_override_for_test(-1);
//          p30w2_prefill_attn_gpu_test();
//
// Asserts:
//   KNOBS. Both overrides (-5 / 0 / 7 -> -1 / 0 / 1; GDN 2 / 3 kept), env defaults (on unless exactly "0"), counter resets.
//   QSA.   W15 slot pinned (7b / W12 / W15 = 1, P20 / P21 / BQ4_P24 / P27 = 0, P23 = 1): TP = 1 (16 / 2) and TP = 2 (8 / 1) BF16
//          paged KV with up to 8448 positions; exact-dense (T = 16 / 19 / 2051, pos 2003..2050), sparse rows past 2051,
//          straddles, S = 4096 and S = 8192 tails with top-2048-style lists (shared sinks / strides / local window + private
//          picks: unions of 8 tokens span several 3328-position bitmap windows) and clustered lists (whole windows skipped),
//          ragged batches, special rows (pos -1 / empty list / 3-key list), page_tokens = 16, full T = 4096 and T = 8192
//          prefills at TP = 2; FP8 and INT8 KV through Qwen4StatePool. P30W2 vs P23: every exact-dense 16-token chunk
//          BIT-identical, whole output rel_l2 <= 3e-3 / max_abs <= 2e-2 / 0 nonfinite; vs the serial reference rel_l2 <=
//          max(5e-3, 1.5 x P23's), 0 nonfinite; ctx <= 2051: whole output == P23 bits and within max(5e-4, P23's) of dense
//          attention; kW17 heaviest-first == ascending order bit for bit; counters (P30W2 +1, W15 slot +1, P23 +0, P27 +0); a
//          pinned W15 slot with P30W2 = -1 yields (P23 bits); default dispatch (all -1, env unset) engages P30W2 iff its env
//          default is on; HipGraph capture + 2 replays == eager.
//   GDN.   W17 slot pinned (W15 / W16 0, W17 1, P20 / P22 / P23 / P27 0, P19 1024-token slicing), TP = 1 (16 / 32) / TP = 2
//          (8 / 16), T = 64 / 65 / 300 / 1000 / 2048, carried and fresh state, ragged {700, 333} and {129, 64, 7}: P30W2 (prep +
//          scan) vs the exact FP32 recurrent step (per sequence): o rel_l2 < 5e-3, S rel_l2 < 5e-3, 0 nonfinite, and no worse
//          than max(2e-3, 1.5 x) the pinned w10<true> + scan<6> path; scan only: S BIT-identical to scan<6, t, t, t>, o within
//          2e-3; prep only: W / U / P (un-sliced launches) within 1e-3 of w10<true>; counters (P30W2 prep / scan == the
//          number of prep / scan launches, W17 slot counters unchanged); HipGraph (T = 2048: 2 slices + carry) capture + 2
//          replays == eager; default routing (all -1, env unset) engages iff the env default is on (then == forced bits).
// Not covered here (needs tatooine): rocprofv3 timings and the ISA audit of the new kernels (.vgpr_count,
// .private_segment_fixed_size == 0, .vgpr_spill_count == .sgpr_spill_count == 0, no buffer_gl*_inv / global_inv).

} // namespace
#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_gdn_wmma.hpp"
#include "../kernels/qwen4_gqa_internal.hpp"
#include "../kernels/qwen4_gqa_wmma.hpp"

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
// GQA hooks (defined in qwen4_gqa_wmma.hip; verbatim redeclarations).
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
// GDN hooks (defined in qwen4_gdn_wmma.hip).
void     gdn_set_w15_override_for_test(int mode);
void     gdn_set_w16_override_for_test(int mode);
void     gdn_set_w17_override_for_test(int mode);
uint64_t qwen4_gdn_w17_prep_launches_for_test();
uint64_t qwen4_gdn_w17_scan_launches_for_test();
void     qwen4_gdn_reset_w17_launches_for_test();
void     qwen4_gdn_set_prep_wmma_p20_override_for_test(int mode);
void     qwen4_gdn_set_scan_opt_p20_override_for_test(int mode);
void     qwen4_gdn_set_subchunk_p19_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {
namespace p30w2_pa_test {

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

Diff diff_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    Diff         d;
    double       num = 0.0, den = 0.0;
    const size_t n   = std::min(got.size(), ref.size());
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

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

// Default-ON knob semantics: on unless the variable is exactly "0".
bool env_default_on(const char* name) {
    const char* e = std::getenv(name);
    return !(e != nullptr && std::strcmp(e, "0") == 0);
}
bool env_default_off(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

// ---- QSA dispatch pins (the P27 suite's set + the P30W2 override) ----
void qsa_reset_overrides() {
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(-1);
    qwen4_gqa_set_pf_qsa_p27_override_for_test(-1);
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

void qsa_reset_counters() {
    qwen4_gqa_reset_pf_qsa_p30w2_launches_for_test();
    qwen4_gqa_reset_pf_qsa_p27_launches_for_test();
    qwen4_gqa_reset_pf_qsa_bq4_p24_launches_for_test();
    qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
    qwen4_gqa_reset_w15_launches_for_test();
    qwen4_gqa_reset_w17_launches_for_test();
}

// pin = true: the W15 slot with P20 / P21 / BQ4_P24 / P27 off and P23 on (only P30W2 / W17 decide). pin = false: all -1.
void qsa_set_dispatch(int p30, bool pin, int w17) {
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
    qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_pf_qsa_p27_override_for_test(pin ? 0 : -1);
    qwen4_gqa_set_pf_qsa_p23_override_for_test(pin ? 1 : -1);
    qwen4_gqa_set_w17_override_for_test(w17);
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(p30);
}

// ---- GDN dispatch pins ----
void gdn_reset_overrides() {
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(-1);
    qwen4_gdn_set_pf_p27_override_for_test(-1);
    qwen4_gdn_set_pf_p23_override_for_test(-1);
    qwen4_gdn_set_scan_p22_override_for_test(-1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(-1);
    qwen4_gdn_set_scan_opt_p20_override_for_test(-1);
    gdn_set_w15_override_for_test(-1);
    gdn_set_w16_override_for_test(-1);
    gdn_set_w17_override_for_test(-1);
    qwen4_gdn_set_subchunk_p19_override_for_test(-1);
}

// The W17 slots (k_gdn_chunk_prep_w10<true> / scan<6, t, t, t> or P30W2), P19 1024-token slicing, no P20 / P22 / P23 / P27.
// mode: 0 = off, 1 = prep + scan, 2 = prep only, 3 = scan only.
void gdn_pin_w17(int mode) {
    gdn_set_w15_override_for_test(0);
    gdn_set_w16_override_for_test(0);
    gdn_set_w17_override_for_test(1);
    qwen4_gdn_set_prep_wmma_p20_override_for_test(0);
    qwen4_gdn_set_scan_opt_p20_override_for_test(0);
    qwen4_gdn_set_scan_p22_override_for_test(0);
    qwen4_gdn_set_pf_p23_override_for_test(0);
    qwen4_gdn_set_pf_p27_override_for_test(0);
    qwen4_gdn_set_subchunk_p19_override_for_test(1);
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(mode);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        qsa_reset_overrides();
        qsa_reset_counters();
        gdn_reset_overrides();
        qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test();
    }
};

// ---- QSA selection lists (ascending, unique: k_qsa_select's contract) ----
// P27 suite's periodic sparse list (<= ~1.4K entries at p = 4096).
std::vector<int32_t> periodic_list(int32_t p, int32_t shift) {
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
}

// Top-2048-style list of a query at p > 2050: local window (256) + sinks (64) + a stride-7 set shared by every token +
// private random picks up to exactly 2048 entries. Unions of 8 tokens at p ~ 8K span ~6K positions (several bitmap windows).
std::vector<int32_t> topk_list(int32_t p, Rng& rng) {
    constexpr int32_t kBudget = 2048;
    std::vector<char> mark(size_t(p) + 1u, 0);
    int32_t           n   = 0;
    const auto        add = [&](int32_t j) {
        if (j >= 0 && j <= p && mark[size_t(j)] == 0 && n < kBudget) {
            mark[size_t(j)] = 1;
            ++n;
        }
    };
    for (int32_t j = std::max(0, p - 255); j <= p; ++j) add(j);
    for (int32_t j = 0; j < 64; ++j) add(j);
    for (int32_t j = 64; j < p - 255 && n < kBudget - 600; j += 7) add(j);
    while (n < kBudget) add(int32_t(rng.uni() * double(p - 255)));
    std::vector<int32_t> lst;
    lst.reserve(size_t(n));
    for (int32_t j = 0; j <= p; ++j) {
        if (mark[size_t(j)] != 0) lst.push_back(j);
    }
    return lst;
}

// Clustered list: 3 blocks of 560 keys 3500 positions apart (token-dependent shift) + a 64-key local window -> whole
// 3328-position bitmap windows contain no key (the next-window jump), tiles end exactly at window ends for some shifts.
std::vector<int32_t> cluster_list(int32_t p, uint32_t t) {
    std::vector<int32_t> lst;
    const int32_t        sh = int32_t((t * 8u) % 64u);
    for (int32_t b = 0; b < 3; ++b) {
        for (int32_t j = 0; j < 560; ++j) {
            const int32_t x = b * 3500 + sh + j;
            if (x <= p - 64) lst.push_back(x);
        }
    }
    for (int32_t x = std::max(0, p - 63); x <= p; ++x) {
        if (lst.empty() || x > lst.back()) lst.push_back(x);
    }
    return lst;
}

} // namespace p30w2_pa_test

// ==================================================================================================================== KNOBS
[[maybe_unused]] void p30w2_knobs_test() {
    namespace pt = p30w2_pa_test;
    bool ok = true;
    // QSA
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(0);
    ok = ok && qwen4_gqa_get_pf_qsa_p30w2_override_for_test() == 0;
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(7);
    ok = ok && qwen4_gqa_get_pf_qsa_p30w2_override_for_test() == 1;
    qwen4_gqa_set_pf_qsa_p30w2_override_for_test(-5);
    ok = ok && qwen4_gqa_get_pf_qsa_p30w2_override_for_test() == -1;
    ok = ok && qwen4_gqa_pf_qsa_p30w2_env_enabled_for_test() == pt::env_default_on("MAGNETO_Q4_PF_QSA_P30W2");
    qwen4_gqa_reset_pf_qsa_p30w2_launches_for_test();
    ok = ok && qwen4_gqa_pf_qsa_p30w2_launches_for_test() == 0u;
    // GDN
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(0);
    ok = ok && qwen4_gdn_get_pf_bf16_p30w2_override_for_test() == 0;
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(7);
    ok = ok && qwen4_gdn_get_pf_bf16_p30w2_override_for_test() == 1;
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(2);
    ok = ok && qwen4_gdn_get_pf_bf16_p30w2_override_for_test() == 2;
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(3);
    ok = ok && qwen4_gdn_get_pf_bf16_p30w2_override_for_test() == 3;
    qwen4_gdn_set_pf_bf16_p30w2_override_for_test(-5);
    ok = ok && qwen4_gdn_get_pf_bf16_p30w2_override_for_test() == -1;
    ok = ok && qwen4_gdn_pf_bf16_p30w2_env_enabled_for_test() == pt::env_default_off("MAGNETO_Q4_PF_GDN_BF16_P30W2");
    qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test();
    ok = ok && qwen4_gdn_pf_bf16_p30w2_prep_launches_for_test() == 0u &&
         qwen4_gdn_pf_bf16_p30w2_scan_launches_for_test() == 0u;
    CHECK(ok);
    std::printf("  knobs PF_QSA_P30W2 / PF_GDN_BF16_P30W2 (override -5 / 0 / 2 / 3 / 7, env defaults on unless \"0\", counter "
                "resets): %s\n",
                ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== QSA
[[maybe_unused]] void p30w2_qsa_test() {
    namespace pt = p30w2_pa_test;
    std::printf("[p30w2] QSA PF_QSA_P30W2 (P23 dense-only + bitmap-union bq8 sparse) vs P23 / serial reference / dense\n");
    Rng          rng(0x30F2A1ULL);
    const size_t HD     = 256u;
    const size_t stride = kSelStride;
    CHECK(stride >= 2051u);
    const char* const kEnvG[] = {"MAGNETO_Q4_PF_QSA_P30W2",  "MAGNETO_Q4_PF_QSA_P27",    "MAGNETO_Q4_PF_QSA_BQ4_P24",
                                 "MAGNETO_Q4_PF_QSA_P23",    "MAGNETO_Q4_GQA_SPLITD_P21", "MAGNETO_Q4_GQA_SPARSE_BQ32_P20",
                                 "MAGNETO_Q4_GQA_W15",       "MAGNETO_Q4_GQA_W16",       "MAGNETO_Q4_GQA_W17",
                                 "MAGNETO_Q4_GQA_QPACK_W14", "MAGNETO_Q4_GQA_W12",       "MAGNETO_Q4_GQA_W10",
                                 "MAGNETO_Q4_GQA_W5_OPT",    "MAGNETO_Q4_QSA_7B_OPT",    "MAGNETO_Q4_QSA_SQ_LDS",
                                 "MAGNETO_Q4_QSA_Q_CACHE",   "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnvG) env_unset = env_unset && !pt::env_set(e);
    if (!env_unset) std::printf("  note p30w2: a QSA dispatch env var is set: default-dispatch checks skipped\n");

    struct Seq {
        int32_t len, pos0, slot;
    };
    struct GCase {
        std::vector<int32_t> cu, pos, slot, cnt, sel;
        size_t               T = 0;
    };
    // lists: 0 = P27 suite's periodic / random mix, 1 = top-2048 style, 2 = clustered (window skips). Rows with p <= 2050 always
    // get the full (exact-dense) list 0..p.
    const auto build = [&](const std::vector<Seq>& seqs, bool special, int lists) {
        GCase c;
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
                } else if (lists == 1) {
                    lst = pt::topk_list(p, rng);
                } else if (lists == 2) {
                    lst = pt::cluster_list(p, uint32_t(t));
                } else if ((t % 5u) == 3u) {
                    const double dens = std::min(0.3, 1000.0 / double(std::max(1, p)));
                    for (int32_t j = 0; j < p - 8; ++j) {
                        if (rng.uni() < dens) lst.push_back(j);
                    }
                    for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
                } else {
                    lst = pt::periodic_list(p, ((t / 2u) % 2u) ? int32_t(t % 4u) * 32 : 0);
                }
                CHECK(lst.size() <= stride);
                std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                c.cnt[t] = int32_t(lst.size());
            }
        }
        return c;
    };
    // Host re-derivation of P23's s_dense rule per 16-token chunk.
    const auto dense_tokens = [](const GCase& c) {
        std::vector<char> dense(c.T, 0);
        for (size_t s = 0; s + 1u < c.cu.size(); ++s) {
            const int32_t b0 = c.cu[s], b1 = c.cu[s + 1u];
            for (int32_t t0 = b0; t0 < b1; t0 += 16) {
                const int32_t nrows = std::min(16, b1 - t0);
                int32_t       slot  = -1;
                for (int32_t r = 0; r < nrows; ++r) {
                    if (slot < 0 && c.slot[size_t(t0 + r)] >= 0 && c.pos[size_t(t0 + r)] >= 0) slot = c.slot[size_t(t0 + r)];
                }
                bool    bad = false;
                int32_t mq  = -1;
                for (int32_t r = 0; r < nrows; ++r) {
                    const size_t  t    = size_t(t0 + r);
                    const bool    ok_q = slot >= 0 && c.slot[t] == slot && c.pos[t] >= 0;
                    const int32_t qp   = ok_q ? c.pos[t] : -1;
                    const int32_t cnt  = ok_q ? std::max(0, c.cnt[t]) : 0;
                    if (!(qp >= 0 && qp <= 2050 && cnt == qp + 1)) bad = true;
                    mq = std::max(mq, qp);
                }
                const bool d = slot >= 0 && mq >= 0 && !bad;
                for (int32_t r = 0; r < nrows; ++r) dense[size_t(t0 + r)] = d ? 1 : 0;
            }
        }
        return dense;
    };

    struct GOut {
        std::vector<uint16_t> out;
        uint64_t              p30 = 0, p27 = 0, p23 = 0, w15 = 0, w17 = 0;
    };
    const auto run_gqa = [&](int p30, bool pin, int w17, const GqaDims& gd, size_t T, const Q4Batch& b, const PagedKvView& kv,
                             const DeviceView& q, const DeviceView& g, const DeviceView& sel, const DeviceView& cnt) {
        const uint64_t ob  = uint64_t(T) * gd.num_q_heads * HD * 2u;
        auto           out = dalloc(ob, false);
        auto           ws  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, ob));
        pt::qsa_set_dispatch(p30, pin, w17);
        pt::qsa_reset_counters();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(), false));
        sync();
        GOut o;
        o.p30 = qwen4_gqa_pf_qsa_p30w2_launches_for_test();
        o.p27 = qwen4_gqa_pf_qsa_p27_launches_for_test();
        o.p23 = qwen4_gqa_pf_qsa_p23_launches_for_test();
        o.w15 = qwen4_gqa_w15_launches_for_test();
        o.w17 = qwen4_gqa_w17_launches_for_test();
        pt::qsa_reset_overrides();
        o.out = dl<uint16_t>(out.view(), size_t(ob / 2u));
        return o;
    };

    bool       all_ok = true;
    const auto verify = [&](const std::string& tag, const GqaDims& gd, const GCase& c, const Q4Batch& b, const PagedKvView& kv,
                            const DeviceView& q, const DeviceView& g, const DeviceView& sel, const DeviceView& cnt,
                            bool dense_only, bool graph, bool check_ref) {
        const size_t T   = c.T;
        const size_t nq  = gd.num_q_heads;
        const size_t row = nq * HD;
        const GOut   p23 = run_gqa(0, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const GOut   on  = run_gqa(1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const GOut   asc = run_gqa(1, true, 0, gd, T, b, kv, q, g, sel, cnt);
        // counters: P23 = +1 P23, +1 W15 slot, +0 P30W2; P30W2 = +1 P30W2, +1 W15 slot, +0 P23 / P27.
        const bool cnt_ok = p23.p30 == 0u && p23.p23 == 1u && p23.w15 == 1u && on.p30 == 1u && on.p23 == 0u && on.p27 == 0u &&
                            on.w15 == 1u && asc.p30 == 1u && asc.w17 == 0u;
        if (!cnt_ok) std::fprintf(stderr, "  FAIL p30w2 qsa counters (%s)\n", tag.c_str());
        CHECK(cnt_ok);
        bool ok = cnt_ok;
        // kW17 heaviest-first == ascending block order, bit for bit.
        check_bits(("p30w2 qsa w17 == asc (" + tag + ")").c_str(), on.out.data(), asc.out.data(), on.out.size() * 2u);
        ok = ok && pt::same_bytes(on.out, asc.out);
        // Pinned W15 slot with P30W2 = -1 yields: P23 bits.
        const GOut pin_neg = run_gqa(-1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const bool pin_ok  = pin_neg.p30 == 0u && pt::same_bytes(pin_neg.out, p23.out);
        if (!pin_ok) std::fprintf(stderr, "  FAIL p30w2 qsa pinned slot did not yield (%s)\n", tag.c_str());
        CHECK(pin_ok);
        ok = ok && pin_ok;
        // Exact-dense 16-token chunks: bit-identical to P23.
        const std::vector<char> dense = dense_tokens(c);
        size_t                  ndense = 0u, dense_bad = 0u;
        for (size_t t = 0; t < T; ++t) {
            if (dense[t] == 0) continue;
            ++ndense;
            if (std::memcmp(&on.out[t * row], &p23.out[t * row], row * 2u) != 0) ++dense_bad;
        }
        const bool dbits_ok = dense_bad == 0u;
        if (!dbits_ok) {
            std::fprintf(stderr, "  FAIL p30w2 qsa exact-dense rows != P23 (%s): %zu / %zu\n", tag.c_str(), dense_bad, ndense);
        }
        CHECK(dbits_ok);
        ok = ok && dbits_ok;
        // Whole output vs P23 (sparse blocks differ by FP32 rounding of the split online softmax only).
        const pt::Diff d   = pt::diff_bf16(on.out, p23.out);
        const bool     aok = d.nonfinite == 0u && d.rel <= 3e-3 && d.max_abs <= 2e-2;
        if (!aok) {
            std::fprintf(stderr, "  FAIL p30w2 qsa vs P23 (%s): rel=%.3e max=%.3e nf=%zu\n", tag.c_str(), d.rel, d.max_abs,
                         d.nonfinite);
        }
        CHECK(aok);
        ok = ok && aok;
        double ref_rel = -1.0, ref_max = -1.0;
        if (check_ref) {
            auto dref = dalloc(T * nq * HD * 2u);
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), dref.view()));
            sync();
            const auto     ref = dl<uint16_t>(dref.view(), T * nq * HD);
            const pt::Diff r30 = pt::diff_bf16(on.out, ref);
            const pt::Diff r23 = pt::diff_bf16(p23.out, ref);
            ref_rel            = r30.rel;
            ref_max            = r30.max_abs;
            const bool rok     = r30.nonfinite == 0u && r30.rel <= std::max(5e-3, 1.5 * r23.rel);
            if (!rok) {
                std::fprintf(stderr, "  FAIL p30w2 qsa vs serial ref (%s): P30W2 %.3e P23 %.3e nf=%zu\n", tag.c_str(), r30.rel,
                             r23.rel, r30.nonfinite);
            }
            CHECK(rok);
            ok = ok && rok;
        }
        // QSA exact-dense gate (ctx <= 2051, full lists): the whole output is P23's (bit) and within tolerance of dense attention.
        if (dense_only) {
            const bool all_bits = pt::same_bytes(on.out, p23.out) && ndense == T;
            auto       ddense   = dalloc(T * nq * HD * 2u);
            auto       dws      = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b, gd, q, g, kv, ddense.view(), dws.view(), false));
            sync();
            const auto     dr  = dl<uint16_t>(ddense.view(), T * nq * HD);
            const pt::Diff dd  = pt::diff_bf16(on.out, dr);
            const pt::Diff ddp = pt::diff_bf16(p23.out, dr);
            const bool     dok = all_bits && dd.nonfinite == 0u && dd.rel <= std::max(5e-4, ddp.rel) && dd.max_abs <= 2e-2;
            std::printf("  %s p30w2 qsa exact-dense %s: P30W2 == P23 bits %d, vs dense rel=%.3e (P23 %.3e)\n",
                        dok ? "ok  " : "FAIL", tag.c_str(), int(all_bits), dd.rel, ddp.rel);
            CHECK(dok);
            ok = ok && dok;
        }
        // Production default dispatch (all overrides -1, env unset): follows the env default (on).
        if (env_unset) {
            const bool want = qwen4_gqa_pf_qsa_p30w2_env_enabled_for_test();
            const GOut df   = run_gqa(-1, false, -1, gd, T, b, kv, q, g, sel, cnt);
            const bool dok  = (df.p30 == (want ? 1u : 0u)) && pt::same_bytes(df.out, want ? on.out : p23.out);
            if (!dok) {
                std::fprintf(stderr, "  FAIL p30w2 qsa default dispatch (%s): p30=%llu same=%d\n", tag.c_str(),
                             static_cast<unsigned long long>(df.p30), int(pt::same_bytes(df.out, on.out)));
            }
            CHECK(dok);
            ok = ok && dok;
        }
        // HipGraph capture + 2 replays.
        if (graph) {
            const uint64_t                ob    = uint64_t(T) * nq * HD * 2u;
            auto                          out_g = dalloc(ob, false);
            auto                          ws_g  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            std::unique_ptr<HipGraphExec> exec;
            pt::qsa_set_dispatch(1, true, -1);
            pt::qsa_reset_counters();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out_g.view(), ws_g.view(),
                                                false));
            CHECK_OK(gpu.st->end_capture(&exec));
            pt::qsa_reset_overrides();
            bool gok = qwen4_gqa_pf_qsa_p30w2_launches_for_test() == 1u && exec != nullptr && exec->valid();
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto gr = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                    check_bits(("p30w2 qsa graph replay (" + tag + ")").c_str(), gr.data(), on.out.data(), on.out.size() * 2u);
                    gok = gok && pt::same_bytes(gr, on.out);
                }
            }
            gok = gok && qwen4_gqa_pf_qsa_p30w2_launches_for_test() == 1u;  // replays never count
            CHECK(gok);
            ok = ok && gok;
        }
        std::printf("  %s p30w2 qsa %s: dense rows %zu / %zu bit-identical, vs P23 rel=%.3e max=%.3e, vs ref rel=%.3e max=%.3e\n",
                    ok ? "ok  " : "FAIL", tag.c_str(), ndense - dense_bad, ndense, d.rel, d.max_abs, ref_rel, ref_max);
        all_ok = all_ok && ok;
    };

    // ---- BF16 paged KV (kKvMode = 0), TP = 1 (16 / 2) and TP = 2 (8 / 1); 33 pages x 256 = 8448 positions per slot ----
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp        = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";
        const uint32_t    max_pages = 33u;
        const size_t      kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto        kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
        KvDev             kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));
        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
            bool             special;
            int              lists;
            bool             dense_only, graph, check_ref;
        };
        std::vector<Named> cases = {
            {"T=16 dense @0", {{16, 0, 0}}, false, 0, true, false, true},
            {"T=19 dense @0 (partial chunk)", {{19, 0, 0}}, false, 0, true, false, true},
            {"T=2051 dense @0 (ctx 2051)", {{2051, 0, 0}}, false, 0, true, false, false},
            {"T=48 dense pos 2003..2050", {{48, 2003, 0}}, false, 0, true, tp1, true},
            {"T=17 pos 2035..2051 (1 sparse row)", {{17, 2035, 0}}, false, 0, false, false, true},
            {"T=25 pos 4000..4024 (16 + 8 + 1 rows)", {{25, 4000, 0}}, false, 0, false, false, true},
            {"T=40 pos 2016..2055 (straddle)", {{40, 2016, 0}}, false, 0, false, false, true},
            {"T=70 S=4096 (sparse tail)", {{70, 4096 - 70, 0}}, false, 0, false, tp1, true},
            {"T=64 S=8192 top-2048 lists", {{64, 8192 - 64, 0}}, false, 1, false, !tp1, true},
            {"T=33 pos 5000..5032 top-2048 lists", {{33, 5000, 1}}, false, 1, false, false, true},
            {"T=48 S=8192 clustered lists (window skips)", {{48, 8192 - 48, 0}}, false, 2, false, false, true},
            {"ragged {65,127,320}", {{65, 0, 0}, {127, 1900, 1}, {320, 2500, 0}}, false, 0, false, !tp1, false},
            {"ragged odd {5,13,19,41} top-2048", {{5, 0, 0}, {13, 2044, 1}, {19, 6000, 0}, {41, 8100, 1}}, false, 1, false,
             false, true},
            {"mixed special rows", {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}}, true, 0, false, false, true},
        };
        if (!tp1) {
            cases.push_back({"T=4096 @0 (full 4K: dense ramp + sparse)", {{4096, 0, 0}}, false, 0, false, false, false});
            cases.push_back({"T=8192 @0 (full 8K: dense ramp + top-2048 sparse)", {{8192, 0, 0}}, false, 1, false, false, false});
        }
        for (const auto& nc : cases) {
            const GCase  c  = build(nc.seqs, nc.special, nc.lists);
            const size_t T  = c.T;
            const auto   qh = rand_bf16(rng, T * nq * HD, 1.0), gh = rand_bf16(rng, T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify(nc.name + " " + tp, gd, c, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view(),
                   nc.dense_only && !nc.special, nc.graph, nc.check_ref);
        }
        // page_tokens = 16 (frequent page crossings inside a tile; one page lookup per slot).
        {
            const uint32_t pgt  = 16u;
            const uint32_t mp   = 8192u / pgt + 1u;
            const size_t   kn16 = size_t(2) * mp * pgt * nkv * 256u;
            const auto     k16 = rand_bf16(rng, kn16, 1.0), v16 = rand_bf16(rng, kn16, 1.0);
            KvDev          kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pgt);
            const GCase    c    = build({{37, 2464, 0}, {40, 7000, 1}, {18, 100, 1}}, false, 1);
            const auto     qh   = rand_bf16(rng, c.T * nq * HD, 1.0), gh = rand_bf16(rng, c.T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(c.T, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed " + tp, gd, c, bt.b, kv16.view, dq.view(), dg.view(), dsel.view(), dcnt.view(), false,
                   false, true);
        }
    }

    // ---- FP8 (kKvMode = 1) and INT8 (kKvMode = 2) paged KV through Qwen4StatePool ----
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
        const auto qg = rand_bf16(rng, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(rng, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(rng, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(rng, HD, -0.4, 0.4), kw = uni_bf16(rng, HD, -0.4, 0.4);
        auto       dqg = dup(qg), dkk = dup(kr), dvv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t qrow_b = uint64_t(nq) * HD * 2u;
        auto           dqa = dalloc(S * qrow_b), dga = dalloc(S * qrow_b);
        for (int32_t sl = 0; sl < 2; ++sl) {
            auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, sl));
            CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dkk.view(), dvv.view(), dqw.view(), dkw.view(),
                                                  kvp, dqa.view(), dga.view()));
        }
        sync();
        const auto qall = dl<uint16_t>(dqa.view(), size_t(S) * nq * HD);
        const auto gall = dl<uint16_t>(dga.view(), size_t(S) * nq * HD);
        struct Sub {
            const char*      name;
            std::vector<Seq> seqs;
            int              lists;
            bool             dense, graph;
        };
        const Sub subs[] = {
            {"dense T=23 @2028..2050", {{23, 2028, 0}}, 0, true, false},
            {"straddle T=40 @2016..2055", {{40, 2016, 0}}, 0, false, kv_mode == 1},
            {"sparse T=35 @S=4096 top-2048", {{35, int32_t(S) - 35, 0}}, 1, false, kv_mode == 2},
            {"ragged {19,27,33}", {{19, 100, 0}, {27, 2040, 1}, {33, int32_t(S) - 33, 0}}, 0, false, false},
        };
        for (const Sub& sb : subs) {
            const GCase           c = build(sb.seqs, false, sb.lists);
            std::vector<uint16_t> qh(c.T * nq * HD), gh(c.T * nq * HD);
            for (size_t t = 0; t < c.T; ++t) {
                std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
            }
            auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            auto bt  = make_batch(c.cu, std::vector<int32_t>(sb.seqs.size(), -1), std::vector<int32_t>(c.T, -1), c.pos, c.slot);
            verify(std::string(kv_mode == 1 ? "kv_fp8 " : "kv_q8 ") + sb.name, gd, c, bt.b, kvp, dqt.view(), dgt.view(),
                   dsel.view(), dcnt.view(), sb.dense, sb.graph, true);
        }
    }
    pt::qsa_reset_overrides();
    std::printf("  PF_QSA_P30W2 (dense bits == P23, sparse vs P23 / serial ref, top-2048 / clustered / periodic lists, BF16 / "
                "FP8 / INT8 KV, TP=1 / TP=2, w17, graph, counters, routing): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== GDN
[[maybe_unused]] void p30w2_gdn_test() {
    namespace pt = p30w2_pa_test;
    std::printf("[p30w2] GDN PF_GDN_BF16_P30W2 (BF16 WMMA prep Step 1 + all-BF16 scan) vs w10<true> + scan<6> / exact recurrent\n");
    const char* const kEnv[] = {"MAGNETO_Q4_GDN_PREFILL_SUBCHUNK", "MAGNETO_Q4_GDN_FAST_PREFILL", "MAGNETO_Q4_GDN_FP16_WMMA",
                                "MAGNETO_Q4_GDN_FP16_RC",          "MAGNETO_Q4_GDN_PREP_OPT",     "MAGNETO_Q4_GDN_PREP_WMMA_LP",
                                "MAGNETO_Q4_GDN_PREP_WMMA_P",      "MAGNETO_Q4_GDN_PREP_WMMA3_P", "MAGNETO_Q4_GDN_W7_OPT",
                                "MAGNETO_Q4_GDN_W8_OPT",           "MAGNETO_Q4_GDN_W9_PREP",      "MAGNETO_Q4_GDN_W10_PREP",
                                "MAGNETO_Q4_GDN_PREP_W13",         "MAGNETO_Q4_GDN_SCAN_W12",     "MAGNETO_Q4_GDN_W15",
                                "MAGNETO_Q4_GDN_W16",              "MAGNETO_Q4_GDN_W17",          "MAGNETO_Q4_GDN_PREP_WMMA_P20",
                                "MAGNETO_Q4_GDN_SCAN_OPT_P20",     "MAGNETO_Q4_GDN_SCAN_P22",     "MAGNETO_Q4_GDN_SUBCHUNK_P19",
                                "MAGNETO_Q4_PF_GDN_P23",           "MAGNETO_Q4_PF_GDN_P27",       "MAGNETO_Q4_PF_GDN_BF16_P30W2"};
    bool counts_ok = true;
    for (const char* e : kEnv) counts_ok = counts_ok && !pt::env_set(e);
    if (!counts_ok) std::printf("  note p30w2: a GDN dispatch env var is set: launch-count / routing checks skipped\n");

    // Prep (= scan) launches of one launch_gdn_chunk64_prefill call with a workspace of exactly gdn_chunk64_workspace_bytes(T):
    // single sequence -> P19 slicing (the 1024 slice + carry does not fit -> 512 below 1076 tokens), else 1 (the P27 suite's rule).
    const auto expected_launches = [](size_t T, size_t num_seqs) -> uint64_t {
        if (num_seqs != 1u || T <= 512u) return 1u;
        return (T <= 1024u) ? 2u : (T + 1023u) / 1024u;
    };

    struct C {
        const char*          tag;
        uint32_t             nk, nv;
        std::vector<int32_t> lens;    // sequence lengths
        std::vector<int32_t> in_rec;  // per sequence: 0 = carried (record 0), -1 = fresh
    };
    const C cases[] = {
        {"TP=2 T=64 (one full chunk)", 8u, 16u, {64}, {0}},
        {"TP=2 T=65 (tail n=1)", 8u, 16u, {65}, {0}},
        {"TP=2 T=300 fresh (tail n=44)", 8u, 16u, {300}, {-1}},
        {"TP=1 T=1000 (2 slices, tail n=40)", 16u, 32u, {1000}, {0}},
        {"TP=2 T=2048 (2 slices + carry)", 8u, 16u, {2048}, {0}},
        {"TP=1 T=2048 fresh (2 slices + carry)", 16u, 32u, {2048}, {-1}},
        {"TP=2 ragged {700, 333}", 8u, 16u, {700, 333}, {0, -1}},
        {"TP=1 ragged {129, 64, 7}", 16u, 32u, {129, 64, 7}, {-1, 0, 0}},
    };
    Rng  rng(0x30F2D1ULL);
    bool all_ok        = true;
    bool routing_done  = false;
    for (const C& tc : cases) {
        GdnDims d;
        d.num_k_heads          = tc.nk;
        d.num_v_heads          = tc.nv;
        d.qk_repeated_by_ratio = true;
        const size_t ns = tc.lens.size();
        std::vector<int32_t> cu{0};
        for (const int32_t L : tc.lens) cu.push_back(cu.back() + L);
        const size_t   T  = size_t(cu.back());
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t rec = uint64_t(SZ) * 4u;
        // Records: 0 = initial state (never written), 1 .. ns = chunk outputs, 1 + ns .. 2 ns = recurrent outputs.
        const size_t       nrec   = 1u + 2u * ns;
        auto               dstate = dalloc(nrec * rec, false);
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);
        const SlotStateView sv{dstate.view(), rec};
        const GdnIn         in  = gdn_gen(rng, T, d);
        GdnDev              dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        for (size_t s = 0; s < ns; ++s) so[size_t(cu[s + 1]) - 1u] = int32_t(1u + s);
        auto           bt   = make_batch(cu, tc.in_rec, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws   = dalloc(wsb, false);
        auto           o    = dalloc(T * orow, false);
        const uint64_t want     = expected_launches(T, ns);
        const bool     unsliced = want == 1u;
        struct Res {
            std::vector<uint16_t> o;
            std::vector<float>    s, wsf;
            uint64_t              pp = 0, ps = 0, wp = 0, wsc = 0;
        };
        const auto enqueue = [&]() {
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                                dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                                o.view(), ws.view()));
        };
        const auto poison = [&]() {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(o.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view(rec, ns * rec), 0xFF, ns * rec));
        };
        const auto collect = [&]() {
            Res r;
            r.o = dl<uint16_t>(o.view(), T * ROW);
            r.s = dl<float>(dstate.view(rec, ns * rec), ns * SZ);
            // Un-sliced launches: the whole F32 W | U | P workspace of this call (T * nv * (128 + 128 + 64) floats).
            if (unsliced) r.wsf = dl<float>(ws.view(), T * nv * (2u * HD + 64u));
            return r;
        };
        const auto run = [&](int mode) {
            poison();
            pt::gdn_pin_w17(mode);
            qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            enqueue();
            sync();
            Res r = collect();
            r.pp  = qwen4_gdn_pf_bf16_p30w2_prep_launches_for_test();
            r.ps  = qwen4_gdn_pf_bf16_p30w2_scan_launches_for_test();
            r.wp  = qwen4_gdn_w17_prep_launches_for_test();
            r.wsc = qwen4_gdn_w17_scan_launches_for_test();
            pt::gdn_reset_overrides();
            return r;
        };
        const Res off   = run(0);
        const Res both  = run(1);
        const Res prepo = run(2);
        const Res scano = run(3);

        // ---- exact FP32 recurrent reference, one launch per sequence (state in record in_rec[s], out 1 + ns + s) ----
        auto oref = dalloc(T * orow);
        for (size_t s = 0; s < ns; ++s) {
            const int32_t        L = cu[s + 1] - cu[s];
            std::vector<int32_t> so_ref(size_t(L), -1);
            so_ref.back() = int32_t(1u + ns + s);
            auto bref     = make_batch({0, L}, {tc.in_rec[s]}, so_ref, iota_i(size_t(L)), std::vector<int32_t>(size_t(L), 0));
            CHECK_OK(gdn_run(&launch_gdn_recurrent_step, bref, d, dvi, size_t(cu[s]), size_t(L), sv, oref, size_t(cu[s])));
        }
        sync();
        const auto o_rec = dl<uint16_t>(oref.view(), T * ROW);
        const auto s_rec = dl<float>(dstate.view((1u + ns) * rec, ns * rec), ns * SZ);

        const pt::Diff ob_r = pt::diff_bf16(off.o, o_rec), sb_r = pt::diff_f32(off.s, s_rec);
        const pt::Diff o1_r = pt::diff_bf16(both.o, o_rec), s1_r = pt::diff_f32(both.s, s_rec);
        const pt::Diff o2_r = pt::diff_bf16(prepo.o, o_rec), s2_r = pt::diff_f32(prepo.s, s_rec);
        const pt::Diff o3_o = pt::diff_bf16(scano.o, off.o);
        // (1) P30W2 (prep + scan) vs the exact recurrent step, and no regression vs the pinned w10<true> + scan<6> path.
        const bool acc_ok = o1_r.nonfinite == 0u && s1_r.nonfinite == 0u && o1_r.rel < 5e-3 && s1_r.rel < 5e-3 &&
                            o1_r.rel <= std::max(2e-3, 1.5 * ob_r.rel) && s1_r.rel <= std::max(1e-3, 1.5 * sb_r.rel) &&
                            o2_r.nonfinite == 0u && s2_r.nonfinite == 0u && o2_r.rel < 5e-3 && s2_r.rel < 5e-3;
        // (2) scan only: S bit-identical to scan<6, t, t, t> (Q S only reaches o), o within 2e-3.
        const bool scan_ok = pt::same_bytes(scano.s, off.s) && o3_o.nonfinite == 0u && o3_o.rel <= 2e-3;
        // (3) prep only: W / U / P of un-sliced launches within 1e-3 of w10<true> (3-term BF16 Step 1 ~ 2^-16 operand error).
        bool     prep_ok = true;
        pt::Diff dw, du, dp;
        if (unsliced) {
            const size_t nW = T * nv * HD, nP = T * nv * 64u;
            const auto   cut = [](const std::vector<float>& x, size_t a, size_t n) {
                return std::vector<float>(x.begin() + static_cast<std::ptrdiff_t>(a), x.begin() + static_cast<std::ptrdiff_t>(a + n));
            };
            dw      = pt::diff_f32(cut(prepo.wsf, 0u, nW), cut(off.wsf, 0u, nW));
            du      = pt::diff_f32(cut(prepo.wsf, nW, nW), cut(off.wsf, nW, nW));
            dp      = pt::diff_f32(cut(prepo.wsf, 2u * nW, nP), cut(off.wsf, 2u * nW, nP));
            prep_ok = dw.nonfinite == 0u && du.nonfinite == 0u && dp.nonfinite == 0u && dw.rel <= 1e-3 && du.rel <= 1e-3 &&
                      dp.rel <= 1e-3;
        }
        // (4) counters: one P30W2 prep / scan per prep / scan launch; the W17 slot counters keep counting the slots.
        bool cnt_ok = true;
        if (counts_ok) {
            cnt_ok = off.pp == 0u && off.ps == 0u && both.pp == want && both.ps == want && prepo.pp == want && prepo.ps == 0u &&
                     scano.pp == 0u && scano.ps == want && off.wp == want && off.wsc == want && both.wp == want &&
                     both.wsc == want;
        }
        const bool ok = acc_ok && scan_ok && prep_ok && cnt_ok;
        std::printf("  %s p30w2 gdn %s: vs recurrent o %.3e (pinned %.3e) S %.3e (pinned %.3e) | prep-only o %.3e S %.3e | "
                    "scan-only S %s o %.3e | W %.2e U %.2e P %.2e | launches %llu/%llu (want %llu)\n",
                    ok ? "ok  " : "FAIL", tc.tag, o1_r.rel, ob_r.rel, s1_r.rel, sb_r.rel, o2_r.rel, s2_r.rel,
                    pt::same_bytes(scano.s, off.s) ? "==" : "!=", o3_o.rel, dw.rel, du.rel, dp.rel,
                    static_cast<unsigned long long>(both.pp), static_cast<unsigned long long>(both.ps),
                    static_cast<unsigned long long>(want));
        CHECK(acc_ok);
        CHECK(scan_ok);
        CHECK(prep_ok);
        CHECK(cnt_ok);
        all_ok = all_ok && ok;

        // ---- HipGraph (2048-token single-sequence cases: 2 slices + the S carry): capture once, 2 replays == eager ----
        if (T == 2048u && ns == 1u) {
            pt::gdn_pin_w17(1);
            qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            enqueue();
            CHECK_OK(gpu.st->end_capture(&exec));
            pt::gdn_reset_overrides();
            bool gok = exec != nullptr && exec->valid();
            if (counts_ok) gok = gok && qwen4_gdn_pf_bf16_p30w2_prep_launches_for_test() == want;
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    poison();
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const Res  g      = collect();
                    const bool rep_ok = pt::same_bytes(g.o, both.o) && pt::same_bytes(g.s, both.s);
                    if (!rep_ok) std::fprintf(stderr, "  FAIL p30w2 gdn graph replay %d (%s) != eager\n", rep, tc.tag);
                    gok = gok && rep_ok;
                }
            }
            if (counts_ok) gok = gok && qwen4_gdn_pf_bf16_p30w2_scan_launches_for_test() == want;  // replays never count
            CHECK(gok);
            all_ok = all_ok && gok;
            std::printf("  %s p30w2 gdn HipGraph %s (capture + 2 replays == eager)\n", gok ? "ok  " : "FAIL", tc.tag);
        }

        // ---- default routing (every GDN override -1, env unset) on the first multi-slice case ----
        if (counts_ok && !routing_done && want > 1u) {
            routing_done = true;
            pt::gdn_reset_overrides();
            poison();
            qwen4_gdn_reset_pf_bf16_p30w2_launches_for_test();
            qwen4_gdn_reset_w17_launches_for_test();
            enqueue();
            sync();
            const Res      dr   = collect();
            const uint64_t w17p = qwen4_gdn_w17_prep_launches_for_test();
            const uint64_t w17s = qwen4_gdn_w17_scan_launches_for_test();
            const uint64_t p30p = qwen4_gdn_pf_bf16_p30w2_prep_launches_for_test();
            const uint64_t p30s = qwen4_gdn_pf_bf16_p30w2_scan_launches_for_test();
            const bool     on   = qwen4_gdn_pf_bf16_p30w2_env_enabled_for_test();
            // Engages exactly on the default W17 slots when its env default is on (then bit-identical to the forced run).
            const bool dok = (on ? (p30p == w17p && p30s == w17s) : (p30p == 0u && p30s == 0u)) &&
                             (w17p == 0u || !on || (pt::same_bytes(dr.o, both.o) && pt::same_bytes(dr.s, both.s)));
            std::printf("  %s p30w2 gdn default routing %s (W17 slot preps %llu scans %llu, P30W2 preps %llu scans %llu)\n",
                        dok ? "ok  " : "FAIL", tc.tag, static_cast<unsigned long long>(w17p),
                        static_cast<unsigned long long>(w17s), static_cast<unsigned long long>(p30p),
                        static_cast<unsigned long long>(p30s));
            CHECK(dok);
            all_ok = all_ok && dok;
        }
    }
    pt::gdn_reset_overrides();
    std::printf("  PF_GDN_BF16_P30W2 (vs exact recurrent, scan-only S bits, prep-only W / U / P, counters, graph, routing): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== entry point
[[maybe_unused]] void p30w2_prefill_attn_gpu_test() {
    namespace pt = p30w2_pa_test;
    std::printf("[p30w2] prefill attention: PF_QSA_P30W2 / PF_GDN_BF16_P30W2\n");
    pt::Guard guard;
    p30w2_knobs_test();
    p30w2_gdn_test();
    p30w2_qsa_test();
}
