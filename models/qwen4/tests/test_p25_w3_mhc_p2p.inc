// models/qwen4/tests/test_p25_w3_mhc_p2p.inc -- [P25-W3] CU-scaled mHC (MAGNETO_Q4_MHC_CU_P25),
// fused 1x write+norm+down (MAGNETO_Q4_HC_WN_DOWN_P25), lower-latency P2P 1wg hc_write_norm
// (MAGNETO_P2P_HC_NORM_P25), and faster DFlash2 5-layer block kernels (MAGNETO_Q4_DF_KERN_P25) (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there),
// AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `uni_bf16`,
// `CHECK`, `CHECK_OK`, `check_bits`) and `#include "../src/qwen4_dflash.hpp"` + `#include "p2p_allreduce.hpp"`.
// Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p25_w3_mhc_p2p.inc"   // after #include "test_p24_w4_fitq.inc", before the closing `} // namespace`
//     run_p25_w3_mhc_p2p_tests();          // in main(), after run_p24_w4_fitq_tests()
//
// Note for pre-P25 test suites in `test_qwen4_kernels_gpu.cpp`:
//   Because P25 knobs default to ON (1), pin the 4 P25 overrides to 0 alongside the P24 overrides at the top of `main()`,
//   and restore them to -1 right before `run_p25_w3_mhc_p2p_tests()`:
//     set_mhc_cu_p25_override(0);
//     set_hc_wn_down_p25_override(0);
//     magneto::k_p2p::p2p_set_hc_norm_p25_override_for_test(0);
//     qwen4_dflash_set_kern_p25_override_for_test(0);
//
// Every helper lives in the inner namespace `p25_w3_test`; EVERY override this file touches is reset to -1 by an RAII Guard.
//
// Asserts (across T in {1, 4, 8, 12, 16}, edge rows: zero / subnormal / large / all-negative / outlier):
//   KNOBS.      All 4 knobs: override 0 / 1 / 7 / -5, getters, env default ON (unless "0"), counter resets.
//   MHC_CU.     MAGNETO_Q4_MHC_CU_P25 = 1 vs 0 (HC_WN_DOWN_P25 = 0, production SIMT decode pinned):
//               0-bit-diff on x, inj, dws, hn, h across read, mixer, write_read (BF16 & F32 y), norm_w32_x + read_from_hn;
//               rows_exact (every row of T = 4 / 8 / 12 / 16 == T = 1 alone); down & up counters; HipGraph capture + 3 replays.
//   HC_WN_DOWN. MAGNETO_Q4_HC_WN_DOWN_P25 = 1 vs 0: launch_hc_write_norm_down_p25 AND launch_hc_write_read (BF16 & F32 y)
//               across T = 1 / 4 / 8 / 12 / 16: 0-bit-diff on h, inj, x, hn, dws; support predicate (incl. T = 0 / 17 / small ws);
//               4-step alternating F32/BF16 chain on the same h/inj; rows_exact; counter; HipGraph capture + 3 replays.
//   P2P_NORM.   MAGNETO_P2P_HC_NORM_P25 = 1 vs 0 (single-GPU loopback P2P, T = 1 / 4 / 8 / 12 / 16, F32 & BF16 wire,
//               round_bf16 = false / true): 0-bit-diff on h, hn, and subsequent launch_hc_read_from_hn (x, inj, dws), done_buf
//               zeroed, err == 0, shard seq line [0, 2T) == 1 & [2T, 32) == 0, rows_exact, counter, HipGraph capture + 3 replays.
//   DF_KERN.    MAGNETO_Q4_DF_KERN_P25 = 1 vs 0 across T = 1 / 4 / 8 / 12 / 16:
//               launch_linear_q4_0 (kW = 8 & kW = 4), launch_swiglu_gu_q4_0_to_q8 (kW = 8 & kW = 4), launch_dflash_rmsnorm_q8,
//               launch_dflash_dyn_conv_res_norm_q8, launch_dflash_block_attn_q8 (splits = 1 & splits = 8, wrapping ring),
//               launch_dflash_kp_dyn_conv_q8_p21 (Q4_0 & Q8_0), launch_dflash_qkv_rope_ring_q8_p22 (Q4_0 & Q8_0, wrapping ring):
//               0-bit-diff on ALL outputs (incl. zeroed padded rows & untouched ring slots), counters, HipGraph capture + 3 replays.

} // namespace
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_dflash_q8.hpp"
#include "../kernels/qwen4_mhc.hpp"
#include "p2p_allreduce.hpp"

namespace magneto::qwen4 {
// Legacy overrides (forward-declared verbatim for self-contained include order).
void     qwen4_hc_set_dec_w10_override_for_test(int mode);
void     qwen4_hc_set_dec_w12_override_for_test(int mode);
void     qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void     qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
void     qwen4_dflash_set_w13_override_for_test(int mode);
// [P25] DFlash2 block-kernel hooks (defined in qwen4_dflash.hip).
void     qwen4_dflash_set_kern_p25_override_for_test(int mode);
int      qwen4_dflash_get_kern_p25_override_for_test() noexcept;
bool     q4_dflash_kern_p25_enabled() noexcept;
uint64_t q4_dflash_kern_p25_launches_for_test() noexcept;
void     q4_dflash_reset_kern_p25_launches_for_test() noexcept;
} // namespace magneto::qwen4

namespace magneto::k_p2p {
// [P25] P2P hc_write_norm hooks (defined in p2p_allreduce.hip).
bool     p2p_hc_norm_p25_enabled() noexcept;
void     p2p_set_hc_norm_p25_override_for_test(int mode) noexcept;
int      p2p_get_hc_norm_p25_override_for_test() noexcept;
uint64_t p2p_hc_norm_p25_launches_for_test() noexcept;
void     p2p_reset_hc_norm_p25_launches_for_test() noexcept;
} // namespace magneto::k_p2p

namespace {
namespace p25_w3_test {

constexpr size_t   kH       = kQ4Hidden;     // 2048
constexpr size_t   kHC      = kQ4HcCount;    // 4
constexpr size_t   kLR      = kQ4HcLowrank;  // 256
constexpr size_t   kN       = kHC * kH;      // 8192
constexpr uint32_t kPool    = 24u;
constexpr uint32_t kZeroRow = 0u;
constexpr uint32_t kTinyRow = 3u;
constexpr uint32_t kBigRow  = 5u;
constexpr uint32_t kNegRow  = 7u;
constexpr uint32_t kOutRow  = 11u;

constexpr uint32_t pad16(uint32_t M) noexcept { return (M + 15u) / 16u * 16u; }

struct Guard {
    ~Guard() {
        // P25 knobs
        set_mhc_cu_p25_override(-1);
        set_hc_wn_down_p25_override(-1);
        ::magneto::k_p2p::p2p_set_hc_norm_p25_override_for_test(-1);
        qwen4_dflash_set_kern_p25_override_for_test(-1);
        // Legacy mHC decode pins
        set_mhc_dec_i8_p24_override(-1);
        set_dec_mhc_p2p_p23_override(-1);
        set_mhc_dec_fast_p22_override(-1);
        set_mhc_dec_occ_p21_override(-1);
        qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
        qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        qwen4_hc_set_du_64wg_p17_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(-1);
        hc_set_int8_direct_override_for_test(-1);
        hc_set_mt_wmma_override_for_test(-1);
        hc_set_t1_vec16_override_for_test(-1);
        hc_set_x_mtile_override_for_test(-1);
        hc_set_mt_opt_override_for_test(-1);
        hc_set_mt8_override_for_test(-1);
        hc_set_mt_wide_override_for_test(-1);
        hc_set_fuse_write_norm_override_for_test(-1);
        hc_set_norm_x_override_for_test(-1);
        qwen4_hc_set_dec_w10_override_for_test(-1);
        qwen4_hc_set_dec_w12_override_for_test(-1);
        qwen4_hc_set_dec_w15_override_for_test(-1);
        q4_set_hc_down_p18_override_for_test(-1);
        q4_set_hc_up_p18_override_for_test(-1);
        // P2P 1wg legacy pins
        ::magneto::k_p2p::p2p_set_1wg_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_shard_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_wide_p20_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_prefetch_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_dec_mhc_p2p_p23_override_for_test(-1);
        // DFlash legacy pins
        qwen4_dflash_set_w13_override_for_test(-1);
        qwen4_dflash_set_fuse_actq8_w15_override_for_test(-1);
        qwen4_dflash_set_fuse_w16_override_for_test(-1);
        qwen4_dflash_set_fuse_p21_override_for_test(-1);
        qwen4_dflash_set_fuse_p22_override_for_test(-1);
    }
};

// Pin the exact production Class X SIMT baseline (all opt-in experimental mHC paths OFF, baseline vec16 SIMT ON).
void pin_mhc_simt_baseline(int mt8) {
    set_mhc_dec_i8_p24_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_mhc_dec_fast_p22_override(0);
    set_mhc_dec_occ_p21_override(0);
    qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_mt_wmma_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(mt8);
    hc_set_mt_wide_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    qwen4_hc_set_dec_w10_override_for_test(1);
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);
    q4_set_hc_down_p18_override_for_test(1);
    q4_set_hc_up_p18_override_for_test(0);
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

template <class T>
bool same_row(const std::vector<T>& a, size_t ra, const std::vector<T>& b, size_t rb, size_t len) {
    if ((ra + 1u) * len > a.size() || (rb + 1u) * len > b.size()) return false;
    return len == 0u || std::memcmp(a.data() + ra * len, b.data() + rb * len, len * sizeof(T)) == 0;
}

struct HcBufs {
    DeviceBuffer nw, wd, wu, wi, wd_i8, wd_s, wu_i8, wu_s;
    HcWeights    hw;
};

void make_weights(Rng& rg, HcBufs& b) {
    const auto nw_b = uni_bf16(rg, kN, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, kLR * kN, 1.0 / std::sqrt(static_cast<double>(kN)));
    const auto wu_b = rand_bf16(rg, kN * kLR, 3.0 / std::sqrt(static_cast<double>(kLR)));
    const auto wi_b = rand_bf16(rg, kHC * kN, 3.0 / std::sqrt(static_cast<double>(kN)));
    b.nw    = dup(nw_b);
    b.wd    = dup(wd_b);
    b.wu    = dup(wu_b);
    b.wi    = dup(wi_b);
    b.wd_i8 = dalloc(kLR * kN);
    b.wd_s  = dalloc(kLR * 4u);
    b.wu_i8 = dalloc(kN * kLR);
    b.wu_s  = dalloc(kN * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wd.view(), b.wd_i8.view(), b.wd_s.view(), uint32_t(kLR), uint32_t(kN)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wu.view(), b.wu_i8.view(), b.wu_s.view(), uint32_t(kN), uint32_t(kLR)));
    sync();
    b.hw = HcWeights{b.nw.view(),    b.wd.view(),   b.wu.view(),    b.wi.view(),   b.wd_i8.view(), b.wd_s.view(),
                     b.wu_i8.view(), b.wu_s.view(), uint32_t(kH),   uint32_t(kHC), uint32_t(kLR)};
}

struct PoolData {
    std::vector<uint16_t> h;
    std::vector<uint16_t> yb;
    std::vector<float>    yf;
    std::vector<float>    inj;
};

PoolData make_pool(Rng& rg) {
    PoolData p;
    p.h  = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    p.yb = rand_bf16(rg, size_t(kPool) * kH, 0.75);
    p.yf.resize(size_t(kPool) * kH);
    p.inj.resize(size_t(kPool) * kHC);
    for (float& v : p.yf) v = static_cast<float>(rg.gauss() * 0.75);
    for (float& v : p.inj) v = static_cast<float>(0.1 + 1.8 * rg.uni());

    // Edge rows: zero, BF16 subnormal, large, all-negative, outlier.
    for (size_t i = 0; i < kN; ++i) p.h[size_t(kZeroRow) * kN + i] = uint16_t(0u);
    for (size_t i = 0; i < kH; ++i) {
        p.yb[size_t(kZeroRow) * kH + i] = uint16_t(0u);
        p.yf[size_t(kZeroRow) * kH + i] = 0.0f;
    }
    for (size_t i = 0; i < kN; ++i) p.h[size_t(kTinyRow) * kN + i] = static_cast<uint16_t>((i & 1u) ? 0x8001u : 0x0001u);
    for (size_t i = 0; i < kH; ++i) p.yf[size_t(kTinyRow) * kH + i] = (i & 1u) ? -1e-39f : 1e-39f;
    for (size_t i = 0; i < kN; ++i) p.h[size_t(kBigRow) * kN + i] = f2b(static_cast<float>(rg.gauss() * 1.0e4));
    for (size_t i = 0; i < kN; ++i) {
        const float v = -std::abs(static_cast<float>(rg.gauss() * 2.0) + 0.05f);
        p.h[size_t(kNegRow) * kN + i] = f2b(v);
    }
    for (size_t s = 0; s < kHC; ++s) p.h[size_t(kOutRow) * kN + s * kH + (s * 37u + 13u)] = f2b((s & 1u) ? -3.0e4f : 3.0e4f);
    p.yf[size_t(kOutRow) * kH + 17u] = 3.0e4f;
    return p;
}

struct DecOut {
    std::vector<uint16_t> x, xm, hw_b, xw_b, hw_f, xw_f, xh;
    std::vector<float>    hn, dws, inj, dwsm, injw_b, dwsw_b, hnw_b, injw_f, dwsw_f, hnw_f, injh, dwsh;
};

bool same_dec(const DecOut& a, const DecOut& b) {
    return same_bytes(a.x, b.x) && same_bytes(a.xm, b.xm) && same_bytes(a.hw_b, b.hw_b) && same_bytes(a.xw_b, b.xw_b) &&
           same_bytes(a.hw_f, b.hw_f) && same_bytes(a.xw_f, b.xw_f) && same_bytes(a.xh, b.xh) && same_bytes(a.hn, b.hn) &&
           same_bytes(a.dws, b.dws) && same_bytes(a.inj, b.inj) && same_bytes(a.dwsm, b.dwsm) &&
           same_bytes(a.injw_b, b.injw_b) && same_bytes(a.dwsw_b, b.dwsw_b) && same_bytes(a.hnw_b, b.hnw_b) &&
           same_bytes(a.injw_f, b.injw_f) && same_bytes(a.dwsw_f, b.dwsw_f) && same_bytes(a.hnw_f, b.hnw_f) &&
           same_bytes(a.injh, b.injh) && same_bytes(a.dwsh, b.dwsh);
}

bool same_dec_row(const DecOut& a, size_t r, const DecOut& b, size_t s) {
    return same_row(a.x, r, b.x, s, kH) && same_row(a.xm, r, b.xm, s, kH) && same_row(a.hw_b, r, b.hw_b, s, kN) &&
           same_row(a.xw_b, r, b.xw_b, s, kH) && same_row(a.hw_f, r, b.hw_f, s, kN) && same_row(a.xw_f, r, b.xw_f, s, kH) &&
           same_row(a.xh, r, b.xh, s, kH) && same_row(a.hn, r, b.hn, s, kN) && same_row(a.dws, r, b.dws, s, kLR) &&
           same_row(a.inj, r, b.inj, s, kHC) && same_row(a.dwsm, r, b.dwsm, s, kLR) &&
           same_row(a.injw_b, r, b.injw_b, s, kHC) && same_row(a.dwsw_b, r, b.dwsw_b, s, kLR) &&
           same_row(a.hnw_b, r, b.hnw_b, s, kN) && same_row(a.injw_f, r, b.injw_f, s, kHC) &&
           same_row(a.dwsw_f, r, b.dwsw_f, s, kLR) && same_row(a.hnw_f, r, b.hnw_f, s, kN) &&
           same_row(a.injh, r, b.injh, s, kHC) && same_row(a.dwsh, r, b.dwsh, s, kLR);
}

struct WrOut {
    std::vector<uint16_t> h, x;
    std::vector<float>    inj, hn, dws;
};

bool same_wr(const WrOut& a, const WrOut& b) {
    return same_bytes(a.h, b.h) && same_bytes(a.x, b.x) && same_bytes(a.inj, b.inj) && same_bytes(a.hn, b.hn) &&
           same_bytes(a.dws, b.dws);
}

bool same_wr_row(const WrOut& a, size_t r, const WrOut& b, size_t s) {
    return same_row(a.h, r, b.h, s, kN) && same_row(a.x, r, b.x, s, kH) && same_row(a.inj, r, b.inj, s, kHC) &&
           same_row(a.hn, r, b.hn, s, kN) && same_row(a.dws, r, b.dws, s, kLR);
}

// Quantize a BF16 [N, K] weight matrix to Q4_0 or Q8_0 on the GPU.
struct DfQWeight {
    DeviceBuffer w, s;
    uint32_t     N = 0, K = 0, bits = 4;
};

DfQWeight make_df_qweight(Rng& rg, uint32_t N, uint32_t K, uint32_t bits) {
    DfQWeight q;
    q.N    = N;
    q.K    = K;
    q.bits = bits;
    DeviceBuffer wbf = dup(rand_bf16(rg, size_t(N) * K, 0.05));
    q.w              = dalloc(bits == 4u ? uint64_t(N) * K / 2u : uint64_t(N) * K);
    q.s              = dalloc(uint64_t(N) * (K / 32u) * 2u);
    void* const hs   = gpu.st->native_handle();
    const int32_t rc = bits == 4u ? ::magneto::qwen4::k_dflash_q8::launch_quantize_weight_q4_0(hs, wbf.dev_ptr(), q.w.dev_ptr(),
                                                                                               q.s.dev_ptr(), N, K)
                                  : ::magneto::qwen4::k_dflash_q8::launch_quantize_weight_q8_0(hs, wbf.dev_ptr(), q.w.dev_ptr(),
                                                                                               q.s.dev_ptr(), N, K);
    CHECK(rc == 0);
    sync();
    return q;
}

} // namespace p25_w3_test

// ==================================================================================================================== 1. KNOBS
[[maybe_unused]] void p25w3_knobs_test() {
    namespace kp = ::magneto::k_p2p;
    bool ok      = true;

    const auto env_default_off_exact0 = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    };
    const auto env_default_off_lead0 = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    };

    // MAGNETO_Q4_MHC_CU_P25
    set_mhc_cu_p25_override(0);
    ok = ok && !q4_mhc_cu_p25_enabled() && get_mhc_cu_p25_override() == 0;
    set_mhc_cu_p25_override(7);
    ok = ok && q4_mhc_cu_p25_enabled() && get_mhc_cu_p25_override() == 1;
    set_mhc_cu_p25_override(1);
    ok = ok && q4_mhc_cu_p25_enabled() && get_mhc_cu_p25_override() == 1;
    set_mhc_cu_p25_override(-5);
    ok = ok && get_mhc_cu_p25_override() == -1 && q4_mhc_cu_p25_enabled() == env_default_off_exact0("MAGNETO_Q4_MHC_CU_P25");
    reset_mhc_cu_p25_launches();
    ok = ok && get_mhc_cu_p25_down_launches() == 0u && get_mhc_cu_p25_up_launches() == 0u;

    // MAGNETO_Q4_HC_WN_DOWN_P25
    set_hc_wn_down_p25_override(0);
    ok = ok && !qwen4_hc_wn_down_p25_enabled() && get_hc_wn_down_p25_override() == 0;
    set_hc_wn_down_p25_override(7);
    ok = ok && qwen4_hc_wn_down_p25_enabled() && get_hc_wn_down_p25_override() == 1;
    set_hc_wn_down_p25_override(1);
    ok = ok && qwen4_hc_wn_down_p25_enabled() && get_hc_wn_down_p25_override() == 1;
    set_hc_wn_down_p25_override(-5);
    ok = ok && get_hc_wn_down_p25_override() == -1 &&
         qwen4_hc_wn_down_p25_enabled() == env_default_off_exact0("MAGNETO_Q4_HC_WN_DOWN_P25");
    reset_hc_wn_down_p25_launches();
    ok = ok && get_hc_wn_down_p25_launches() == 0u;

    // MAGNETO_P2P_HC_NORM_P25
    kp::p2p_set_hc_norm_p25_override_for_test(0);
    ok = ok && !kp::p2p_hc_norm_p25_enabled() && kp::p2p_get_hc_norm_p25_override_for_test() == 0;
    kp::p2p_set_hc_norm_p25_override_for_test(7);
    ok = ok && kp::p2p_hc_norm_p25_enabled() && kp::p2p_get_hc_norm_p25_override_for_test() == 1;
    kp::p2p_set_hc_norm_p25_override_for_test(1);
    ok = ok && kp::p2p_hc_norm_p25_enabled() && kp::p2p_get_hc_norm_p25_override_for_test() == 1;
    kp::p2p_set_hc_norm_p25_override_for_test(-5);
    ok = ok && kp::p2p_get_hc_norm_p25_override_for_test() == -1 &&
         kp::p2p_hc_norm_p25_enabled() == env_default_off_exact0("MAGNETO_P2P_HC_NORM_P25");
    kp::p2p_reset_hc_norm_p25_launches_for_test();
    ok = ok && kp::p2p_hc_norm_p25_launches_for_test() == 0u;

    // MAGNETO_Q4_DF_KERN_P25
    qwen4_dflash_set_kern_p25_override_for_test(0);
    ok = ok && !q4_dflash_kern_p25_enabled() && qwen4_dflash_get_kern_p25_override_for_test() == 0;
    qwen4_dflash_set_kern_p25_override_for_test(7);
    ok = ok && q4_dflash_kern_p25_enabled() && qwen4_dflash_get_kern_p25_override_for_test() == 1;
    qwen4_dflash_set_kern_p25_override_for_test(1);
    ok = ok && q4_dflash_kern_p25_enabled() && qwen4_dflash_get_kern_p25_override_for_test() == 1;
    qwen4_dflash_set_kern_p25_override_for_test(-5);
    ok = ok && qwen4_dflash_get_kern_p25_override_for_test() == -1 &&
         q4_dflash_kern_p25_enabled() == env_default_off_lead0("MAGNETO_Q4_DF_KERN_P25");
    q4_dflash_reset_kern_p25_launches_for_test();
    ok = ok && q4_dflash_kern_p25_launches_for_test() == 0u;

    CHECK(ok);
    std::printf("  [p25-w3] KNOBS (4 env defaults + overrides -1/0/1/7 + counter resets): %s\n", ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== 2. MHC_CU
[[maybe_unused]] void p25w3_mhc_cu_test(const HcWeights& hw, const p25_w3_test::PoolData& pool) {
    namespace pt = p25_w3_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;

    const auto run_all = [&](uint32_t row0, uint32_t T, int cu_p25, int mt8, uint64_t* out_down, uint64_t* out_up) {
        pt::pin_mhc_simt_baseline(mt8);
        set_hc_wn_down_p25_override(0);  // isolate CU-scaled down + up from fused write_norm_down
        set_mhc_cu_p25_override(cu_p25);
        reset_mhc_cu_p25_launches();

        const uint64_t wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
        const auto     slice_h  = [&](std::vector<uint16_t>& dst) {
            dst.assign(pool.h.begin() + static_cast<std::ptrdiff_t>(size_t(row0) * kN),
                       pool.h.begin() + static_cast<std::ptrdiff_t>(size_t(row0 + T) * kN));
        };
        std::vector<uint16_t> h0;
        slice_h(h0);
        std::vector<uint16_t> yb0(pool.yb.begin() + static_cast<std::ptrdiff_t>(size_t(row0) * kH),
                                  pool.yb.begin() + static_cast<std::ptrdiff_t>(size_t(row0 + T) * kH));
        std::vector<float>    yf0(pool.yf.begin() + static_cast<std::ptrdiff_t>(size_t(row0) * kH),
                                  pool.yf.begin() + static_cast<std::ptrdiff_t>(size_t(row0 + T) * kH));
        std::vector<float>    in0(pool.inj.begin() + static_cast<std::ptrdiff_t>(size_t(row0) * kHC),
                                  pool.inj.begin() + static_cast<std::ptrdiff_t>(size_t(row0 + T) * kHC));

        auto dh   = dup(h0);
        auto dyb  = dup(yb0);
        auto dyf  = dup(yf0);
        auto ws   = dalloc(wsb, false);
        auto dx   = dalloc(uint64_t(T) * kH * 2u, false);
        auto dinj = dalloc(uint64_t(T) * kHC * 4u, false);

        pt::DecOut o;
        // 1. launch_hc_read
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
        sync();
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.inj = dl<float>(dinj.view(), size_t(T) * kHC);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);

        // 2. launch_hc_mixer
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dx.view(), ws.view(), T, kQ4RmsEps));
        sync();
        o.xm   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.dwsm = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);

        // 3. launch_hc_write_read (BF16 y)
        auto dhb  = dup(h0);
        auto dinb = dup(in0);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhb.view(), dyb.view(), Q4DType::BF16, dinb.view(), dx.view(), ws.view(), T,
                                      kQ4RmsEps));
        sync();
        o.hw_b   = dl<uint16_t>(dhb.view(), size_t(T) * kN);
        o.xw_b   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.injw_b = dl<float>(dinb.view(), size_t(T) * kHC);
        o.hnw_b  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        o.dwsw_b = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);

        // 4. launch_hc_write_read (F32 y)
        auto dhf  = dup(h0);
        auto dinf = dup(in0);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhf.view(), dyf.view(), Q4DType::F32, dinf.view(), dx.view(), ws.view(), T,
                                      kQ4RmsEps));
        sync();
        o.hw_f   = dl<uint16_t>(dhf.view(), size_t(T) * kN);
        o.xw_f   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.injw_f = dl<float>(dinf.view(), size_t(T) * kHC);
        o.hnw_f  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        o.dwsw_f = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);

        // 5. launch_hc_norm_w32_x + launch_hc_read_from_hn
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, dh.view(), ws.view(), T, kQ4RmsEps));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
        sync();
        o.xh   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.injh = dl<float>(dinj.view(), size_t(T) * kHC);
        o.dwsh = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);

        if (out_down != nullptr) *out_down = get_mhc_cu_p25_down_launches();
        if (out_up != nullptr) *out_up = get_mhc_cu_p25_up_launches();
        return o;
    };

    bool all_ok = true;
    // Reference T = 1 for every pool row (rows_exact ground truth).
    std::vector<pt::DecOut> ref_t1(16u);
    for (uint32_t r = 0u; r < 16u; ++r) ref_t1[r] = run_all(r, 1u, 0, 0, nullptr, nullptr);

    for (const int mt8 : {0, 1}) {
        for (const uint32_t T : {1u, 4u, 8u, 12u, 16u}) {
            uint64_t d_off = 0, u_off = 0, d_on = 0, u_on = 0;
            const pt::DecOut off = run_all(0u, T, 0, mt8, &d_off, &u_off);
            const pt::DecOut on  = run_all(0u, T, 1, mt8, &d_on, &u_on);
            const bool       eq  = pt::same_dec(on, off);
            bool             rex = true;
            for (uint32_t r = 0u; r < T; ++r) rex = rex && pt::same_dec_row(on, r, ref_t1[r], 0u);
            // Expected counters:
            //   - k_hc_down_x_i8_cu_p25 engages for T >= 2 on launch_down_x_i8 calls:
            //       mt8 == 0 -> all 5 entry points; mt8 == 1 & T <= 8 -> write_read BF16/F32 + read_from_hn (3);
            //       mt8 == 1 & T >= 9 -> all 5 (hc_norm_down_mt_geometry_ok holds for T <= 16? Wait: check mt8 <= 16!).
            //   - k_hc_up_mix_x_i8_cu_p25 engages for T >= 2 on all 5 entry points.
            const bool cnt_off = (d_off == 0u && u_off == 0u);
            const bool cnt_on  = (T == 1u) ? (d_on == 0u && u_on == 0u) : (d_on >= 3u && u_on == 5u);
            const bool ok      = eq && rex && cnt_off && cnt_on;
            if (!ok) {
                std::fprintf(stderr,
                             "  FAIL p25w3 MHC_CU mt8=%d T=%u: eq=%d rex=%d off=(%llu,%llu) on=(%llu,%llu)\n",
                             mt8, T, int(eq), int(rex), static_cast<unsigned long long>(d_off),
                             static_cast<unsigned long long>(u_off), static_cast<unsigned long long>(d_on),
                             static_cast<unsigned long long>(u_on));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // HipGraph capture + 3 replays at T = 8 and T = 16 (write_read F32 + read_from_hn) == eager baseline.
    for (const uint32_t T : {8u, 16u}) {
        const uint64_t wsb = hc_write_read_workspace_bytes(T);
        auto           dh  = dalloc(uint64_t(T) * kN * 2u, false);
        auto           dyf = dalloc(uint64_t(T) * kH * 4u, false);
        auto           din = dalloc(uint64_t(T) * kHC * 4u, false);
        auto           dx  = dalloc(uint64_t(T) * kH * 2u, false);
        auto           ws  = dalloc(wsb, false);

        pt::pin_mhc_simt_baseline(1);
        set_hc_wn_down_p25_override(0);
        set_mhc_cu_p25_override(1);
        reset_mhc_cu_p25_launches();

        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), dyf.view(), Q4DType::F32, din.view(), dx.view(), ws.view(), T,
                                      kQ4RmsEps));
        CHECK_OK(gpu.st->end_capture(&exec));
        const uint64_t d_cap = get_mhc_cu_p25_down_launches();
        const uint64_t u_cap = get_mhc_cu_p25_up_launches();
        CHECK(d_cap == 1u && u_cap == 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const uint32_t r0 = rep * 2u;  // 0, 2, 4 (all fit kPool = 24 with T = 16 -> 4+16=20)
                upload_bytes(dh.view(), pool.h.data() + size_t(r0) * kN, uint64_t(T) * kN * 2u);
                upload_bytes(dyf.view(), pool.yf.data() + size_t(r0) * kH, uint64_t(T) * kH * 4u);
                upload_bytes(din.view(), pool.inj.data() + size_t(r0) * kHC, uint64_t(T) * kHC * 4u);
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto gh = dl<uint16_t>(dh.view(), size_t(T) * kN);
                const auto gx = dl<uint16_t>(dx.view(), size_t(T) * kH);
                const auto gi = dl<float>(din.view(), size_t(T) * kHC);
                const pt::DecOut eager = run_all(r0, T, 0, 1, nullptr, nullptr);
                const bool ok = pt::same_bytes(gh, eager.hw_f) && pt::same_bytes(gx, eager.xw_f) && pt::same_bytes(gi, eager.injw_f);
                if (!ok) std::fprintf(stderr, "  FAIL p25w3 MHC_CU graph T=%u rep=%u != eager\n", T, rep);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }
    // Verify graph replays do not bump counters.
    {
        const uint32_t T   = 8u;
        const uint64_t wsb = hc_write_read_workspace_bytes(T);
        auto dh = dup(std::vector<uint16_t>(pool.h.begin(), pool.h.begin() + size_t(T) * kN));
        auto dy = dup(std::vector<float>(pool.yf.begin(), pool.yf.begin() + size_t(T) * kH));
        auto di = dup(std::vector<float>(pool.inj.begin(), pool.inj.begin() + size_t(T) * kHC));
        auto dx = dalloc(uint64_t(T) * kH * 2u);
        auto ws = dalloc(wsb);
        pt::pin_mhc_simt_baseline(1);
        set_hc_wn_down_p25_override(0);
        set_mhc_cu_p25_override(1);
        reset_mhc_cu_p25_launches();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T,
                                      kQ4RmsEps));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(get_mhc_cu_p25_down_launches() == 1u && get_mhc_cu_p25_up_launches() == 1u);
        if (exec != nullptr && exec->valid()) {
            CHECK_OK(gpu.st->launch_graph(*exec));
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
        }
        const bool ok = get_mhc_cu_p25_down_launches() == 1u && get_mhc_cu_p25_up_launches() == 1u;
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    std::printf("  [p25-w3] MHC_CU (T = 1/4/8/12/16, 0-bit-diff, rows_exact, counters, HipGraph): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== 3. HC_WN_DOWN
[[maybe_unused]] void p25w3_hc_wn_down_test(const HcWeights& hw, const p25_w3_test::PoolData& pool) {
    namespace pt = p25_w3_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;

    const auto run_wr = [&](uint32_t row0, uint32_t T, bool y_bf16, int mode, uint64_t* out_cnt) {
        // mode: 0 = baseline launch_hc_write_read (P25 off), 1 = launch_hc_write_read (P25 on), 2 = direct launch_hc_write_norm_down_p25
        pt::pin_mhc_simt_baseline(1);
        set_mhc_cu_p25_override(0);
        set_hc_wn_down_p25_override(mode == 0 ? 0 : 1);
        reset_hc_wn_down_p25_launches();

        const uint64_t wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
        auto           dh       = dalloc(uint64_t(T) * kN * 2u, false);
        auto           dy       = dalloc(uint64_t(T) * kH * (y_bf16 ? 2u : 4u), false);
        auto           di       = dalloc(uint64_t(T) * kHC * 4u, false);
        auto           dx       = dalloc(uint64_t(T) * kH * 2u, false);
        auto           ws       = dalloc(wsb, false);
        upload_bytes(dh.view(), pool.h.data() + size_t(row0) * kN, uint64_t(T) * kN * 2u);
        if (y_bf16) upload_bytes(dy.view(), pool.yb.data() + size_t(row0) * kH, uint64_t(T) * kH * 2u);
        else        upload_bytes(dy.view(), pool.yf.data() + size_t(row0) * kH, uint64_t(T) * kH * 4u);
        upload_bytes(di.view(), pool.inj.data() + size_t(row0) * kHC, uint64_t(T) * kHC * 4u);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));

        const Q4DType dt = y_bf16 ? Q4DType::BF16 : Q4DType::F32;
        if (mode == 2) {
            CHECK(hc_write_norm_down_p25_supported(hw, dh.view(), dy.view(), dt, di.view(), dx.view(), ws.view(), T));
            CHECK_OK(launch_hc_write_norm_down_p25(*gpu.st, hw, dh.view(), dy.view(), dt, di.view(), dx.view(), ws.view(), T,
                                                   kQ4RmsEps));
        } else {
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), dy.view(), dt, di.view(), dx.view(), ws.view(), T, kQ4RmsEps));
        }
        sync();
        if (out_cnt != nullptr) *out_cnt = get_hc_wn_down_p25_launches();

        pt::WrOut o;
        o.h   = dl<uint16_t>(dh.view(), size_t(T) * kN);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.inj = dl<float>(di.view(), size_t(T) * kHC);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        return o;
    };

    bool all_ok = true;

    pt::pin_mhc_simt_baseline(1);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(1);

    // Support predicate boundary checks (T = 0, T = 17, undersized workspace).
    {
        auto dh = dalloc(uint64_t(17u) * kN * 2u);
        auto dy = dalloc(uint64_t(17u) * kH * 4u);
        auto di = dalloc(uint64_t(17u) * kHC * 4u);
        auto dx = dalloc(uint64_t(17u) * kH * 2u);
        auto ws_big   = dalloc(hc_write_read_workspace_bytes(16u));
        auto ws_small = dalloc(hc_workspace_bytes(8u));
        const bool ok =
            !hc_write_norm_down_p25_supported(hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws_big.view(), 0u) &&
            !hc_write_norm_down_p25_supported(hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws_big.view(), 17u) &&
            !hc_write_norm_down_p25_supported(hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws_small.view(), 8u) &&
            hc_write_norm_down_p25_supported(hw, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws_big.view(), 16u);
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // 0-bit-diff & rows_exact across T = 1, 4, 8, 12, 16, BF16 & F32 y.
    for (const bool y_bf16 : {false, true}) {
        std::vector<pt::WrOut> ref1(16u);
        for (uint32_t r = 0u; r < 16u; ++r) ref1[r] = run_wr(r, 1u, y_bf16, 0, nullptr);
        for (const uint32_t T : {1u, 4u, 8u, 12u, 16u}) {
            uint64_t c0 = 0, c1 = 0, c2 = 0;
            const pt::WrOut base = run_wr(0u, T, y_bf16, 0, &c0);
            const pt::WrOut via  = run_wr(0u, T, y_bf16, 1, &c1);
            const pt::WrOut dir  = run_wr(0u, T, y_bf16, 2, &c2);
            bool rex = true;
            for (uint32_t r = 0u; r < T; ++r) rex = rex && pt::same_wr_row(dir, r, ref1[r], 0u);
            const bool ok = pt::same_wr(via, base) && pt::same_wr(dir, base) && rex && c0 == 0u && c1 == 1u && c2 == 1u;
            if (!ok) {
                std::fprintf(stderr,
                             "  FAIL p25w3 HC_WN_DOWN y_bf16=%d T=%u: via=%d dir=%d rex=%d cnt=(%llu,%llu,%llu)\n",
                             int(y_bf16), T, int(pt::same_wr(via, base)), int(pt::same_wr(dir, base)), int(rex),
                             static_cast<unsigned long long>(c0), static_cast<unsigned long long>(c1),
                             static_cast<unsigned long long>(c2));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // 4-step alternating F32/BF16 chain on the SAME h / inj / workspace (verifies staged HcCommit feeds next half-layer).
    for (const uint32_t T : {1u, 8u, 16u}) {
        const uint64_t wsb = hc_write_read_workspace_bytes(T);
        auto run_chain = [&](int p25) {
            pt::pin_mhc_simt_baseline(1);
            set_mhc_cu_p25_override(0);
            set_hc_wn_down_p25_override(p25);
            auto dh  = dup(std::vector<uint16_t>(pool.h.begin(), pool.h.begin() + size_t(T) * kN));
            auto di  = dup(std::vector<float>(pool.inj.begin(), pool.inj.begin() + size_t(T) * kHC));
            auto dyf = dup(std::vector<float>(pool.yf.begin(), pool.yf.begin() + size_t(T) * kH));
            auto dyb = dup(std::vector<uint16_t>(pool.yb.begin(), pool.yb.begin() + size_t(T) * kH));
            auto dx  = dalloc(uint64_t(T) * kH * 2u);
            auto ws  = dalloc(wsb);
            for (int step = 0; step < 4; ++step) {
                const bool bf = (step & 1) != 0;
                CHECK_OK(launch_hc_write_read(*gpu.st, hw, dh.view(), bf ? dyb.view() : dyf.view(),
                                              bf ? Q4DType::BF16 : Q4DType::F32, di.view(), dx.view(), ws.view(), T, kQ4RmsEps));
            }
            sync();
            pt::WrOut o;
            o.h   = dl<uint16_t>(dh.view(), size_t(T) * kN);
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
            o.inj = dl<float>(di.view(), size_t(T) * kHC);
            o.hn  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
            o.dws = dl<float>(ws.view(q4_align256(uint64_t(T) * kN * 4u), uint64_t(T) * kLR * 4u), size_t(T) * kLR);
            return o;
        };
        const bool ok = pt::same_wr(run_chain(1), run_chain(0));
        if (!ok) std::fprintf(stderr, "  FAIL p25w3 HC_WN_DOWN 4-step chain T=%u\n", T);
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // HipGraph capture + 3 replays at T = 1, 8, 16 (F32 & BF16 y) == eager baseline, replays never count.
    for (const uint32_t T : {1u, 8u, 16u}) {
        const bool     y_bf16 = (T == 8u);
        const Q4DType  dt     = y_bf16 ? Q4DType::BF16 : Q4DType::F32;
        const uint64_t wsb    = hc_write_read_workspace_bytes(T);
        auto           dh     = dalloc(uint64_t(T) * kN * 2u, false);
        auto           dy     = dalloc(uint64_t(T) * kH * (y_bf16 ? 2u : 4u), false);
        auto           di     = dalloc(uint64_t(T) * kHC * 4u, false);
        auto           dx     = dalloc(uint64_t(T) * kH * 2u, false);
        auto           ws     = dalloc(wsb, false);

        pt::pin_mhc_simt_baseline(1);
        set_mhc_cu_p25_override(0);
        set_hc_wn_down_p25_override(1);
        reset_hc_wn_down_p25_launches();

        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_write_norm_down_p25(*gpu.st, hw, dh.view(), dy.view(), dt, di.view(), dx.view(), ws.view(), T,
                                               kQ4RmsEps));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(get_hc_wn_down_p25_launches() == 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const uint32_t r0 = rep * 2u;
                upload_bytes(dh.view(), pool.h.data() + size_t(r0) * kN, uint64_t(T) * kN * 2u);
                if (y_bf16) upload_bytes(dy.view(), pool.yb.data() + size_t(r0) * kH, uint64_t(T) * kH * 2u);
                else        upload_bytes(dy.view(), pool.yf.data() + size_t(r0) * kH, uint64_t(T) * kH * 4u);
                upload_bytes(di.view(), pool.inj.data() + size_t(r0) * kHC, uint64_t(T) * kHC * 4u);
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                pt::WrOut got;
                got.h   = dl<uint16_t>(dh.view(), size_t(T) * kN);
                got.x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
                got.inj = dl<float>(di.view(), size_t(T) * kHC);
                got.hn  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
                got.dws = dl<float>(ws.view(q4_align256(uint64_t(T) * kN * 4u), uint64_t(T) * kLR * 4u), size_t(T) * kLR);
                // Check replay did not count before run_wr resets counters.
                if (rep == 0u) CHECK(get_hc_wn_down_p25_launches() == 1u);
                const pt::WrOut ref = run_wr(r0, T, y_bf16, 0, nullptr);
                const bool      ok  = pt::same_wr(got, ref);
                if (!ok) std::fprintf(stderr, "  FAIL p25w3 HC_WN_DOWN graph T=%u rep=%u != eager\n", T, rep);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }

    std::printf("  [p25-w3] HC_WN_DOWN (T = 1/4/8/12/16, BF16/F32 y, 4-step chain, rows_exact, HipGraph): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== 4. P2P_HC_NORM
[[maybe_unused]] void p25w3_p2p_hc_norm_test(const HcWeights& hw, const p25_w3_test::PoolData& pool) {
    namespace pt = p25_w3_test;
    namespace kp = ::magneto::k_p2p;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;

    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(32) * kH * 4u, 1u, &st));
    st.spin_limit = 4000000u;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));

    struct P2pOut {
        std::vector<uint16_t> h, x;
        std::vector<float>    hn, inj, dws;
        std::vector<uint32_t> done;
        std::vector<uint64_t> seq;
        uint64_t              cnt = 0;
        uint32_t              err = 0;
    };

    const auto run_one = [&](uint32_t row0, uint32_t T, bool wire_bf16, bool round_bf16, int p25) {
        P2pOut r;
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
        pt::pin_mhc_simt_baseline(1);
        set_mhc_cu_p25_override(0);
        set_hc_wn_down_p25_override(0);
        kp::p2p_set_1wg_override_for_test(2);
        kp::p2p_set_1wg_shard_override_for_test(0);
        kp::p2p_set_1wg_wide_p20_override_for_test(0);
        kp::p2p_set_1wg_prefetch_override_for_test(0);
        kp::p2p_set_dec_mhc_p2p_p23_override_for_test(0);
        kp::p2p_set_hc_norm_p25_override_for_test(p25);
        kp::p2p_reset_hc_norm_p25_launches_for_test();

        const uint64_t wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
        auto           dx_in    = dalloc(uint64_t(T) * kH * 4u, false);
        auto           dh       = dalloc(uint64_t(T) * kN * 2u, false);
        auto           di       = dalloc(uint64_t(T) * kHC * 4u, false);
        auto           dxo      = dalloc(uint64_t(T) * kH * 2u, false);
        auto           ws       = dalloc(wsb, false);
        auto           ddone    = dalloc(kp::kP2PDoneBytes, false);
        upload_bytes(dx_in.view(), pool.yf.data() + size_t(row0) * kH, uint64_t(T) * kH * 4u);
        upload_bytes(dh.view(), pool.h.data() + size_t(row0) * kN, uint64_t(T) * kN * 2u);
        upload_bytes(di.view(), pool.inj.data() + size_t(row0) * kHC, uint64_t(T) * kHC * 4u);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dxo.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(gpu.st->memset_async(ddone.view(), 0x5Au, kp::kP2PDoneBytes));

        kp::P2PHcWriteNormArgs a;
        a.input      = dx_in.view();
        a.h          = dh.view();
        a.inj        = di.view();
        a.norm_w     = hw.norm_w;
        a.hn         = ws.view(0, uint64_t(T) * kN * 4u);
        a.num_tokens = T;
        a.eps        = kQ4RmsEps;
        a.round_bf16 = round_bf16;
        a.wire_bf16  = wire_bf16;
        a.done_buf   = ddone.dev_ptr();

        CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dxo.view(), di.view(), ws.view(), T));
        sync();

        r.cnt  = kp::p2p_hc_norm_p25_launches_for_test();
        r.h    = dl<uint16_t>(dh.view(), size_t(T) * kN);
        r.hn   = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        r.x    = dl<uint16_t>(dxo.view(), size_t(T) * kH);
        r.inj  = dl<float>(di.view(), size_t(T) * kHC);
        r.dws  = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        r.done = dl<uint32_t>(ddone.view(), 64u);
        r.seq  = dl<uint64_t>(st.ctrl.view(kp::kP2PCtrlSeq1wgShardOffset, kp::kP2P1wgMaxIndices * 8u), kp::kP2P1wgMaxIndices);
        CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &r.err));
        return r;
    };

    bool all_ok = true;
    for (const bool wire_bf16 : {false, true}) {
        for (const bool round_bf16 : {false, true}) {
            std::vector<P2pOut> ref1(16u);
            for (uint32_t r = 0u; r < 16u; ++r) ref1[r] = run_one(r, 1u, wire_bf16, round_bf16, 0);
            for (const uint32_t T : {1u, 4u, 8u, 12u, 16u}) {
                const P2pOut off = run_one(0u, T, wire_bf16, round_bf16, 0);
                const P2pOut on  = run_one(0u, T, wire_bf16, round_bf16, 1);
                bool done_zero = true;
                for (const uint32_t v : on.done) done_zero = done_zero && (v == 0u);
                bool seq_ok = true;
                for (uint32_t i = 0u; i < kp::kP2P1wgMaxIndices; ++i) {
                    const uint64_t want = (i < 2u * T) ? 1u : 0u;
                    seq_ok              = seq_ok && (on.seq[i] == want);
                }
                bool rex = true;
                for (uint32_t r = 0u; r < T; ++r) {
                    rex = rex && pt::same_row(on.h, r, ref1[r].h, 0u, kN) && pt::same_row(on.hn, r, ref1[r].hn, 0u, kN) &&
                          pt::same_row(on.x, r, ref1[r].x, 0u, kH);
                }
                const bool bits_ok = pt::same_bytes(on.h, off.h) && pt::same_bytes(on.hn, off.hn) &&
                                     pt::same_bytes(on.x, off.x) && pt::same_bytes(on.inj, off.inj) &&
                                     pt::same_bytes(on.dws, off.dws);
                const bool ok = bits_ok && rex && done_zero && seq_ok && on.err == 0u && off.err == 0u && on.cnt == 1u &&
                                off.cnt == 0u;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  FAIL p25w3 P2P_HC_NORM wire=%d round=%d T=%u: bits=%d rex=%d done=%d seq=%d err=%u/%u cnt=%llu/%llu\n",
                                 int(wire_bf16), int(round_bf16), T, int(bits_ok), int(rex), int(done_zero), int(seq_ok), on.err,
                                 off.err, static_cast<unsigned long long>(on.cnt), static_cast<unsigned long long>(off.cnt));
                }
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }

    // HipGraph capture + 3 replays at T = 8 and T = 16 (F32 & BF16 wire) == eager baseline.
    for (const uint32_t T : {8u, 16u}) {
        const bool wire_bf16  = (T == 16u);
        const bool round_bf16 = (T == 16u);
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
        const uint64_t wsb = hc_write_read_workspace_bytes(T);
        auto           dxi = dalloc(uint64_t(T) * kH * 4u, false);
        auto           dh  = dalloc(uint64_t(T) * kN * 2u, false);
        auto           di  = dalloc(uint64_t(T) * kHC * 4u, false);
        auto           dxo = dalloc(uint64_t(T) * kH * 2u, false);
        auto           ws  = dalloc(wsb, false);

        pt::pin_mhc_simt_baseline(1);
        set_mhc_cu_p25_override(0);
        set_hc_wn_down_p25_override(0);
        kp::p2p_set_1wg_override_for_test(2);
        kp::p2p_set_1wg_shard_override_for_test(0);
        kp::p2p_set_1wg_wide_p20_override_for_test(0);
        kp::p2p_set_dec_mhc_p2p_p23_override_for_test(0);
        kp::p2p_set_hc_norm_p25_override_for_test(1);
        kp::p2p_reset_hc_norm_p25_launches_for_test();

        kp::P2PHcWriteNormArgs a;
        a.input      = dxi.view();
        a.h          = dh.view();
        a.inj        = di.view();
        a.norm_w     = hw.norm_w;
        a.hn         = ws.view(0, uint64_t(T) * kN * 4u);
        a.num_tokens = T;
        a.eps        = kQ4RmsEps;
        a.round_bf16 = round_bf16;
        a.wire_bf16  = wire_bf16;

        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dxo.view(), di.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(kp::p2p_hc_norm_p25_launches_for_test() == 1u);
        CHECK(exec != nullptr && exec->valid());

        if (exec != nullptr && exec->valid()) {
            // Execute 3 back-to-back replays (exercises parity 1 -> 0 -> 1 on shard sub-channel without reset).
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const uint32_t r0 = rep * 2u;
                upload_bytes(dxi.view(), pool.yf.data() + size_t(r0) * kH, uint64_t(T) * kH * 4u);
                upload_bytes(dh.view(), pool.h.data() + size_t(r0) * kN, uint64_t(T) * kN * 2u);
                upload_bytes(di.view(), pool.inj.data() + size_t(r0) * kHC, uint64_t(T) * kHC * 4u);
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                CHECK_OK(gpu.st->memset_async(dxo.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                uint32_t err = 99u;
                CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &err));
                const auto gh  = dl<uint16_t>(dh.view(), size_t(T) * kN);
                const auto ghn = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
                const auto gx  = dl<uint16_t>(dxo.view(), size_t(T) * kH);
                // Keep graph state alive across reps: compare against a separate fresh state for eager ref.
                kp::P2PAllReduceState stref;
                CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(32) * kH * 4u, 1u, &stref));
                stref.spin_limit = 4000000u;
                CHECK_OK(kp::p2p_allreduce_connect_loopback(stref));
                CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, stref, *gpu.st, stref));
                auto rxi = dalloc(uint64_t(T) * kH * 4u, false);
                auto rh  = dalloc(uint64_t(T) * kN * 2u, false);
                auto ri  = dalloc(uint64_t(T) * kHC * 4u, false);
                auto rxo = dalloc(uint64_t(T) * kH * 2u, false);
                auto rws = dalloc(wsb, false);
                upload_bytes(rxi.view(), pool.yf.data() + size_t(r0) * kH, uint64_t(T) * kH * 4u);
                upload_bytes(rh.view(), pool.h.data() + size_t(r0) * kN, uint64_t(T) * kN * 2u);
                upload_bytes(ri.view(), pool.inj.data() + size_t(r0) * kHC, uint64_t(T) * kHC * 4u);
                kp::P2PHcWriteNormArgs ar = a;
                ar.input = rxi.view();
                ar.h     = rh.view();
                ar.inj   = ri.view();
                ar.hn    = rws.view(0, uint64_t(T) * kN * 4u);
                kp::p2p_set_hc_norm_p25_override_for_test(0);
                CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, stref, ar));
                CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, rxo.view(), ri.view(), rws.view(), T));
                sync();
                kp::p2p_set_hc_norm_p25_override_for_test(1);
                const auto eh  = dl<uint16_t>(rh.view(), size_t(T) * kN);
                const auto ehn = dl<float>(rws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
                const auto ex  = dl<uint16_t>(rxo.view(), size_t(T) * kH);
                const bool ok  = (err == 0u) && pt::same_bytes(gh, eh) && pt::same_bytes(ghn, ehn) && pt::same_bytes(gx, ex);
                if (!ok) std::fprintf(stderr, "  FAIL p25w3 P2P_HC_NORM graph T=%u rep=%u (err=%u)\n", T, rep, err);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
            CHECK(kp::p2p_hc_norm_p25_launches_for_test() == 1u);
        }
    }

    std::printf("  [p25-w3] P2P_HC_NORM (loopback, T = 1/4/8/12/16, F32/BF16 wire, round 0/1, rows_exact, HipGraph): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== 5. DF_KERN
[[maybe_unused]] void p25w3_dflash_kern_test(Rng& rg) {
    namespace pt  = p25_w3_test;
    namespace dq8 = ::magneto::qwen4::k_dflash_q8;
    namespace dp21 = ::magneto::qwen4::k_dflash_p21;
    namespace dp22 = ::magneto::qwen4::k_dflash_p22;

    void* const hs = gpu.st->native_handle();
    constexpr uint32_t kDim     = 2048u;
    constexpr uint32_t kG       = 128u;
    constexpr uint32_t kKc      = 2u;
    constexpr uint32_t kNq      = 16u;
    constexpr uint32_t kNkv     = 2u;
    constexpr uint32_t kHd      = 128u;
    constexpr uint32_t kRingCap = 2112u;
    constexpr uint32_t kWindow  = 2048u;
    constexpr float    kEps     = 1e-6f;
    constexpr float    kTheta   = 1.0e7f;

    // Pin legacy DFlash overrides so baseline (DF_KERN_P25 = 0) matches production pre-P25.
    qwen4_dflash_set_w13_override_for_test(0);
    qwen4_dflash_set_fuse_actq8_w15_override_for_test(1);
    qwen4_dflash_set_fuse_w16_override_for_test(1);
    qwen4_dflash_set_fuse_p21_override_for_test(1);
    qwen4_dflash_set_fuse_p22_override_for_test(1);

    // Build shared weights once.
    const pt::DfQWeight w_lin_w8  = pt::make_df_qweight(rg, 2048u, kDim, 4u);            // kW = 8
    const pt::DfQWeight w_lin_w4  = pt::make_df_qweight(rg, 4096u, kDim, 4u);            // kW = 4 ((4096/16)*4=1024)
    const pt::DfQWeight w_gu_w8   = pt::make_df_qweight(rg, 2u * 2048u, kDim, 4u);       // I=2048 -> kW = 8
    const pt::DfQWeight w_gu_w4   = pt::make_df_qweight(rg, 2u * 4096u, kDim, 4u);       // I=4096 -> kW = 4
    const pt::DfQWeight w_kp_q4   = pt::make_df_qweight(rg, 2u * kKc * kG, kDim, 4u);    // 512 x 2048 Q4_0
    const pt::DfQWeight w_kp_q8   = pt::make_df_qweight(rg, 2u * kKc * kG, kDim, 8u);    // 512 x 2048 Q8_0
    const uint32_t      kQkvN     = (kNq + 2u * kNkv) * kHd;                              // 2560
    const pt::DfQWeight w_qkv_q4  = pt::make_df_qweight(rg, kQkvN, kDim, 4u);            // 2560 x 2048 Q4_0
    const pt::DfQWeight w_qkv_q8  = pt::make_df_qweight(rg, kQkvN, kDim, 8u);            // 2560 x 2048 Q8_0

    DeviceBuffer d_nw    = dup(uni_bf16(rg, kDim, 0.5, 1.5));
    DeviceBuffer d_qn    = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    DeviceBuffer d_kn    = dup(uni_bf16(rg, kHd, 0.5, 1.5));
    DeviceBuffer d_basek = dup(rand_bf16(rg, size_t(2u) * kKc * kDim, 0.25));
    DeviceBuffer d_kvk0  = dup(rand_bf16(rg, size_t(kRingCap) * kNkv * kHd, 0.5));
    DeviceBuffer d_kvv0  = dup(rand_bf16(rg, size_t(kRingCap) * kNkv * kHd, 0.5));
    sync();

    bool all_ok = true;

    for (const uint32_t T : {1u, 4u, 8u, 12u, 16u}) {
        const uint32_t Mpad = pt::pad16(T);
        // Input pool with row 0 all-zero (exercises sc == 0 guard).
        std::vector<uint16_t> x_host = rand_bf16(rg, size_t(T) * kDim, 1.0);
        for (uint32_t c = 0u; c < kDim; ++c) x_host[c] = uint16_t(0u);
        DeviceBuffer d_x    = dup(x_host);
        DeviceBuffer d_res  = dup(rand_bf16(rg, size_t(T) * kDim, 1.0));
        DeviceBuffer d_dyn  = dup(rand_bf16(rg, size_t(T) * 2u * kKc * kG, 0.25));
        DeviceBuffer d_qrot = dup(rand_bf16(rg, size_t(T) * kNq * kHd, 0.5));
        DeviceBuffer d_a8   = dalloc(uint64_t(Mpad) * kDim);
        DeviceBuffer d_as   = dalloc(uint64_t(Mpad) * (kDim / 32u) * 4u);
        CHECK(dq8::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a8.dev_ptr(), d_as.dev_ptr(), T, kDim) == 0);
        sync();

        // 5a. launch_linear_q4_0 (kW = 8 and kW = 4)
        for (const pt::DfQWeight* pw : {&w_lin_w8, &w_lin_w4}) {
            const uint64_t ob = uint64_t(T) * pw->N * 2u;
            std::vector<uint8_t> out[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_o = dalloc(ob, false);
                CHECK_OK(gpu.st->memset_async(d_o.view(), 0xA5u, ob));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dq8::launch_linear_q4_0(hs, d_a8.dev_ptr(), d_as.dev_ptr(), pw->w.dev_ptr(), pw->s.dev_ptr(),
                                              d_o.dev_ptr(), T, pw->N, pw->K) == 0);
                sync();
                cnt[p25] = q4_dflash_kern_p25_launches_for_test();
                out[p25] = dl<uint8_t>(d_o.view(), size_t(ob));
            }
            const bool ok = pt::same_bytes(out[1], out[0]) && cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF linear_q4_0 N=%u T=%u\n", pw->N, T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // 5b. launch_swiglu_gu_q4_0_to_q8 (kW = 8 and kW = 4)
        for (const pt::DfQWeight* pw : {&w_gu_w8, &w_gu_w4}) {
            const uint32_t I   = pw->N / 2u;
            const uint64_t ab  = uint64_t(Mpad) * I;
            const uint64_t asb = uint64_t(Mpad) * (I / 32u) * 4u;
            std::vector<uint8_t> qa[2], qs[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_oa = dalloc(ab, false);
                DeviceBuffer d_os = dalloc(asb, false);
                CHECK_OK(gpu.st->memset_async(d_oa.view(), 0xA5u, ab));
                CHECK_OK(gpu.st->memset_async(d_os.view(), 0xA5u, asb));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dq8::launch_swiglu_gu_q4_0_to_q8(hs, d_a8.dev_ptr(), d_as.dev_ptr(), pw->w.dev_ptr(), pw->s.dev_ptr(),
                                                      d_oa.dev_ptr(), d_os.dev_ptr(), T, I, pw->K) == 0);
                sync();
                cnt[p25] = q4_dflash_kern_p25_launches_for_test();
                qa[p25]  = dl<uint8_t>(d_oa.view(), size_t(ab));
                qs[p25]  = dl<uint8_t>(d_os.view(), size_t(asb));
            }
            const bool ok = pt::same_bytes(qa[1], qa[0]) && pt::same_bytes(qs[1], qs[0]) && cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF swiglu_gu_q4_0_to_q8 I=%u T=%u\n", I, T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // 5c. launch_dflash_rmsnorm_q8
        {
            const uint64_t xb  = uint64_t(T) * kDim * 2u;
            const uint64_t ab  = uint64_t(Mpad) * kDim;
            const uint64_t asb = uint64_t(Mpad) * (kDim / 32u) * 4u;
            std::vector<uint8_t> ob[2], qa[2], qs[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_o  = dalloc(xb, false);
                DeviceBuffer d_oa = dalloc(ab, false);
                DeviceBuffer d_os = dalloc(asb, false);
                CHECK_OK(gpu.st->memset_async(d_o.view(), 0xA5u, xb));
                CHECK_OK(gpu.st->memset_async(d_oa.view(), 0xA5u, ab));
                CHECK_OK(gpu.st->memset_async(d_os.view(), 0xA5u, asb));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dq8::launch_dflash_rmsnorm_q8(hs, d_x.dev_ptr(), d_nw.dev_ptr(), d_o.dev_ptr(), d_oa.dev_ptr(),
                                                    d_os.dev_ptr(), T, kDim, kEps) == 0);
                sync();
                cnt[p25] = q4_dflash_kern_p25_launches_for_test();
                ob[p25]  = dl<uint8_t>(d_o.view(), size_t(xb));
                qa[p25]  = dl<uint8_t>(d_oa.view(), size_t(ab));
                qs[p25]  = dl<uint8_t>(d_os.view(), size_t(asb));
            }
            const bool ok = pt::same_bytes(ob[1], ob[0]) && pt::same_bytes(qa[1], qa[0]) && pt::same_bytes(qs[1], qs[0]) &&
                            cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF rmsnorm_q8 T=%u\n", T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // 5d. launch_dflash_dyn_conv_res_norm_q8
        {
            const uint64_t xb  = uint64_t(T) * kDim * 2u;
            const uint64_t ab  = uint64_t(Mpad) * kDim;
            const uint64_t asb = uint64_t(Mpad) * (kDim / 32u) * 4u;
            std::vector<uint8_t> or0[2], on0[2], qa[2], qs[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_or = dalloc(xb, false);
                DeviceBuffer d_on = dalloc(xb, false);
                DeviceBuffer d_oa = dalloc(ab, false);
                DeviceBuffer d_os = dalloc(asb, false);
                CHECK_OK(gpu.st->memset_async(d_or.view(), 0xA5u, xb));
                CHECK_OK(gpu.st->memset_async(d_on.view(), 0xA5u, xb));
                CHECK_OK(gpu.st->memset_async(d_oa.view(), 0xA5u, ab));
                CHECK_OK(gpu.st->memset_async(d_os.view(), 0xA5u, asb));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dq8::launch_dflash_dyn_conv_res_norm_q8(hs, d_x.dev_ptr(), d_dyn.dev_ptr(), d_basek.dev_ptr(),
                                                              d_res.dev_ptr(), d_nw.dev_ptr(), d_or.dev_ptr(), d_on.dev_ptr(),
                                                              d_oa.dev_ptr(), d_os.dev_ptr(), T, kDim, kG, kKc, 1u, T, kEps) == 0);
                sync();
                cnt[p25] = q4_dflash_kern_p25_launches_for_test();
                or0[p25] = dl<uint8_t>(d_or.view(), size_t(xb));
                on0[p25] = dl<uint8_t>(d_on.view(), size_t(xb));
                qa[p25]  = dl<uint8_t>(d_oa.view(), size_t(ab));
                qs[p25]  = dl<uint8_t>(d_os.view(), size_t(asb));
            }
            const bool ok = pt::same_bytes(or0[1], or0[0]) && pt::same_bytes(on0[1], on0[0]) &&
                            pt::same_bytes(qa[1], qa[0]) && pt::same_bytes(qs[1], qs[0]) && cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF dyn_conv_res_norm_q8 T=%u\n", T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // 5e. launch_dflash_block_attn_q8 (splits = 1 short ctx & splits = 8 wrapping ctx; d_step_params pins eff_splits verbatim)
        for (const uint32_t splits : {1u, 8u}) {
            const uint32_t pos0   = (splits == 1u) ? 48u : 2096u;
            const uint32_t lo_pos = (splits == 1u) ? 0u : 1456u;
            const std::vector<uint32_t> sp_host = {pos0, lo_pos, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            DeviceBuffer                d_sp    = dup(sp_host);
            const uint64_t qdim   = uint64_t(kNq) * kHd;
            const uint64_t ob     = uint64_t(T) * qdim * 2u;
            const uint64_t ab     = uint64_t(Mpad) * qdim;
            const uint64_t asb    = uint64_t(Mpad) * (qdim / 32u) * 4u;
            const uint64_t mlb    = uint64_t(kNq) * splits * T * 2u * 4u;
            const uint64_t accb   = uint64_t(kNq) * splits * T * kHd * 4u;
            std::vector<uint8_t> out_bf[2], qa[2], qs[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_ml  = dalloc(mlb, false);
                DeviceBuffer d_acc = dalloc(accb, false);
                DeviceBuffer d_o   = dalloc(ob, false);
                DeviceBuffer d_oa  = dalloc(ab, false);
                DeviceBuffer d_os  = dalloc(asb, false);
                CHECK_OK(gpu.st->memset_async(d_o.view(), 0xA5u, ob));
                CHECK_OK(gpu.st->memset_async(d_oa.view(), 0xA5u, ab));
                CHECK_OK(gpu.st->memset_async(d_os.view(), 0xA5u, asb));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dq8::launch_dflash_block_attn_q8(hs, d_qrot.dev_ptr(), d_kvk0.dev_ptr(), d_kvv0.dev_ptr(), d_ml.dev_ptr(),
                                                       d_acc.dev_ptr(), d_o.dev_ptr(), d_oa.dev_ptr(), d_os.dev_ptr(), T, pos0,
                                                       lo_pos, kNq, kNkv, kHd, kRingCap, kWindow, splits, d_sp.dev_ptr(), true) == 0);
                sync();
                cnt[p25]    = q4_dflash_kern_p25_launches_for_test();
                out_bf[p25] = dl<uint8_t>(d_o.view(), size_t(ob));
                qa[p25]     = dl<uint8_t>(d_oa.view(), size_t(ab));
                qs[p25]     = dl<uint8_t>(d_os.view(), size_t(asb));
            }
            const bool ok = pt::same_bytes(out_bf[1], out_bf[0]) && pt::same_bytes(qa[1], qa[0]) &&
                            pt::same_bytes(qs[1], qs[0]) && cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF block_attn_q8 splits=%u T=%u\n", splits, T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // 5f. launch_dflash_kp_dyn_conv_q8_p21 (Q4_0 and Q8_0)
        for (const pt::DfQWeight* pw : {&w_kp_q4, &w_kp_q8}) {
            const uint64_t db  = uint64_t(T) * pw->N * 2u;
            const uint64_t cb  = uint64_t(T) * kDim * 2u;
            const uint64_t ab  = uint64_t(Mpad) * kDim;
            const uint64_t asb = uint64_t(Mpad) * (kDim / 32u) * 4u;
            std::vector<uint8_t> od[2], oc[2], qa[2], qs[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_od = dalloc(db, false);
                DeviceBuffer d_oc = dalloc(cb, false);
                DeviceBuffer d_oa = dalloc(ab, false);
                DeviceBuffer d_os = dalloc(asb, false);
                CHECK_OK(gpu.st->memset_async(d_od.view(), 0xA5u, db));
                CHECK_OK(gpu.st->memset_async(d_oc.view(), 0xA5u, cb));
                CHECK_OK(gpu.st->memset_async(d_oa.view(), 0xA5u, ab));
                CHECK_OK(gpu.st->memset_async(d_os.view(), 0xA5u, asb));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dp21::launch_dflash_kp_dyn_conv_q8_p21(hs, d_a8.dev_ptr(), d_as.dev_ptr(), pw->w.dev_ptr(),
                                                             pw->s.dev_ptr(), pw->bits, d_x.dev_ptr(), d_basek.dev_ptr(),
                                                             d_od.dev_ptr(), d_oc.dev_ptr(), d_oa.dev_ptr(), d_os.dev_ptr(), T,
                                                             kDim, kG, kKc, T) == 0);
                sync();
                cnt[p25] = q4_dflash_kern_p25_launches_for_test();
                od[p25]  = dl<uint8_t>(d_od.view(), size_t(db));
                oc[p25]  = dl<uint8_t>(d_oc.view(), size_t(cb));
                qa[p25]  = dl<uint8_t>(d_oa.view(), size_t(ab));
                qs[p25]  = dl<uint8_t>(d_os.view(), size_t(asb));
            }
            const bool ok = pt::same_bytes(od[1], od[0]) && pt::same_bytes(oc[1], oc[0]) && pt::same_bytes(qa[1], qa[0]) &&
                            pt::same_bytes(qs[1], qs[0]) && cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF kp_dyn_conv_p21 bits=%u T=%u\n", pw->bits, T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // 5g. launch_dflash_qkv_rope_ring_q8_p22 (Q4_0 and Q8_0, wrapping ring)
        for (const pt::DfQWeight* pw : {&w_qkv_q4, &w_qkv_q8}) {
            const uint32_t pos0   = kRingCap - 6u;
            const uint64_t qkvb   = uint64_t(T) * kQkvN * 2u;
            const uint64_t qb     = uint64_t(T) * kNq * kHd * 2u;
            const uint64_t ring_b = uint64_t(kRingCap) * kNkv * kHd * 2u;
            std::vector<uint8_t> oqkv[2], oq[2], ork[2], orv[2];
            uint64_t             cnt[2] = {0, 0};
            for (const int p25 : {0, 1}) {
                DeviceBuffer d_oqkv = dalloc(qkvb, false);
                DeviceBuffer d_oq   = dalloc(qb, false);
                DeviceBuffer d_rk   = dalloc(ring_b, false);
                DeviceBuffer d_rv   = dalloc(ring_b, false);
                CHECK_OK(gpu.st->memset_async(d_oqkv.view(), 0xCDu, qkvb));
                CHECK_OK(gpu.st->memset_async(d_oq.view(), 0xCDu, qb));
                CHECK_OK(gpu.st->memset_async(d_rk.view(), 0x55u, ring_b));
                CHECK_OK(gpu.st->memset_async(d_rv.view(), 0x55u, ring_b));
                qwen4_dflash_set_kern_p25_override_for_test(p25);
                q4_dflash_reset_kern_p25_launches_for_test();
                CHECK(dp22::launch_dflash_qkv_rope_ring_q8_p22(hs, d_a8.dev_ptr(), d_as.dev_ptr(), pw->w.dev_ptr(),
                                                               pw->s.dev_ptr(), pw->bits, d_qn.dev_ptr(), d_kn.dev_ptr(),
                                                               d_oqkv.dev_ptr(), d_oq.dev_ptr(), d_rk.dev_ptr(), d_rv.dev_ptr(),
                                                               T, kDim, kNq, kNkv, kHd, kRingCap, pos0, kEps, kTheta,
                                                               nullptr) == 0);
                sync();
                cnt[p25]  = q4_dflash_kern_p25_launches_for_test();
                oqkv[p25] = dl<uint8_t>(d_oqkv.view(), size_t(qkvb));
                oq[p25]   = dl<uint8_t>(d_oq.view(), size_t(qb));
                ork[p25]  = dl<uint8_t>(d_rk.view(), size_t(ring_b));
                orv[p25]  = dl<uint8_t>(d_rv.view(), size_t(ring_b));
            }
            const bool ok = pt::same_bytes(oqkv[1], oqkv[0]) && pt::same_bytes(oq[1], oq[0]) &&
                            pt::same_bytes(ork[1], ork[0]) && pt::same_bytes(orv[1], orv[0]) && cnt[0] == 0u && cnt[1] == 1u;
            if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF qkv_rope_ring_p22 bits=%u T=%u\n", pw->bits, T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // 5h. HipGraph capture + 3 replays of a full mini-layer chain (T = 8) == eager DF_KERN_P25 = 0.
    {
        constexpr uint32_t T      = 8u;
        constexpr uint32_t Mpad   = 16u;
        constexpr uint32_t splits = 8u;
        constexpr uint32_t pos0   = 640u;
        const uint64_t     xb     = uint64_t(T) * kDim * 2u;
        const uint64_t     ab     = uint64_t(Mpad) * kDim;
        const uint64_t     asb    = uint64_t(Mpad) * (kDim / 32u) * 4u;
        const uint64_t     db     = uint64_t(T) * 2u * kKc * kG * 2u;
        const uint64_t     ring_b = uint64_t(kRingCap) * kNkv * kHd * 2u;
        const uint64_t     mlb    = uint64_t(kNq) * splits * T * 2u * 4u;
        const uint64_t     accb   = uint64_t(kNq) * splits * T * kHd * 4u;
        const uint32_t     I_gu   = 2048u;
        const uint64_t     gu_ab  = uint64_t(Mpad) * I_gu;
        const uint64_t     gu_asb = uint64_t(Mpad) * (I_gu / 32u) * 4u;

        const std::vector<uint32_t> g_sp_host = {pos0, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        auto d_gsp = dup(g_sp_host);
        auto d_x   = dalloc(xb, false);
        auto d_n   = dalloc(xb, false);
        auto d_a0  = dalloc(ab, false);
        auto d_as0 = dalloc(asb, false);
        auto d_dyn = dalloc(db, false);
        auto d_c   = dalloc(xb, false);
        auto d_a1  = dalloc(ab, false);
        auto d_as1 = dalloc(asb, false);
        auto d_q   = dalloc(xb, false);
        auto d_rk  = dalloc(ring_b, false);
        auto d_rv  = dalloc(ring_b, false);
        auto d_ml  = dalloc(mlb, false);
        auto d_acc = dalloc(accb, false);
        auto d_ao  = dalloc(xb, false);
        auto d_a2  = dalloc(ab, false);
        auto d_as2 = dalloc(asb, false);
        auto d_oo  = dalloc(xb, false);
        auto d_or  = dalloc(xb, false);
        auto d_on  = dalloc(xb, false);
        auto d_a3  = dalloc(ab, false);
        auto d_as3 = dalloc(asb, false);
        auto d_ma  = dalloc(gu_ab, false);
        auto d_ms  = dalloc(gu_asb, false);

        const auto enqueue_layer = [&]() {
            CHECK(dq8::launch_dflash_rmsnorm_q8(hs, d_x.dev_ptr(), d_nw.dev_ptr(), d_n.dev_ptr(), d_a0.dev_ptr(),
                                                d_as0.dev_ptr(), T, kDim, kEps) == 0);
            CHECK(dp21::launch_dflash_kp_dyn_conv_q8_p21(hs, d_a0.dev_ptr(), d_as0.dev_ptr(), w_kp_q4.w.dev_ptr(),
                                                         w_kp_q4.s.dev_ptr(), 4u, d_n.dev_ptr(), d_basek.dev_ptr(),
                                                         d_dyn.dev_ptr(), d_c.dev_ptr(), d_a1.dev_ptr(), d_as1.dev_ptr(), T,
                                                         kDim, kG, kKc, T) == 0);
            CHECK(dp22::launch_dflash_qkv_rope_ring_q8_p22(hs, d_a1.dev_ptr(), d_as1.dev_ptr(), w_qkv_q4.w.dev_ptr(),
                                                           w_qkv_q4.s.dev_ptr(), 4u, d_qn.dev_ptr(), d_kn.dev_ptr(), nullptr,
                                                           d_q.dev_ptr(), d_rk.dev_ptr(), d_rv.dev_ptr(), T, kDim, kNq, kNkv,
                                                           kHd, kRingCap, pos0, kEps, kTheta, nullptr) == 0);
            CHECK(dq8::launch_dflash_block_attn_q8(hs, d_q.dev_ptr(), d_rk.dev_ptr(), d_rv.dev_ptr(), d_ml.dev_ptr(),
                                                   d_acc.dev_ptr(), d_ao.dev_ptr(), d_a2.dev_ptr(), d_as2.dev_ptr(), T, pos0, 0u,
                                                   kNq, kNkv, kHd, kRingCap, kWindow, splits, d_gsp.dev_ptr(), true) == 0);
            CHECK(dq8::launch_linear_q4_0(hs, d_a2.dev_ptr(), d_as2.dev_ptr(), w_lin_w8.w.dev_ptr(), w_lin_w8.s.dev_ptr(),
                                          d_oo.dev_ptr(), T, kDim, kDim) == 0);
            CHECK(dq8::launch_dflash_dyn_conv_res_norm_q8(hs, d_oo.dev_ptr(), d_dyn.dev_ptr(), d_basek.dev_ptr(), d_x.dev_ptr(),
                                                          d_nw.dev_ptr(), d_or.dev_ptr(), d_on.dev_ptr(), d_a3.dev_ptr(),
                                                          d_as3.dev_ptr(), T, kDim, kG, kKc, 1u, T, kEps) == 0);
            CHECK(dq8::launch_swiglu_gu_q4_0_to_q8(hs, d_a3.dev_ptr(), d_as3.dev_ptr(), w_gu_w8.w.dev_ptr(), w_gu_w8.s.dev_ptr(),
                                                   d_ma.dev_ptr(), d_ms.dev_ptr(), T, I_gu, kDim) == 0);
        };

        qwen4_dflash_set_kern_p25_override_for_test(1);
        q4_dflash_reset_kern_p25_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue_layer();
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(q4_dflash_kern_p25_launches_for_test() == 7u);
        CHECK(exec != nullptr && exec->valid());

        if (exec != nullptr && exec->valid()) {
            const auto kv_k_init = dl<uint8_t>(d_kvk0.view(), size_t(ring_b));
            const auto kv_v_init = dl<uint8_t>(d_kvv0.view(), size_t(ring_b));
            for (int rep = 0; rep < 3; ++rep) {
                const auto x_in = rand_bf16(rg, size_t(T) * kDim, 1.0);
                // Replay graph (P25 ON)
                upload_bytes(d_x.view(), x_in.data(), xb);
                upload_bytes(d_rk.view(), kv_k_init.data(), ring_b);
                upload_bytes(d_rv.view(), kv_v_init.data(), ring_b);
                CHECK_OK(gpu.st->memset_async(d_ma.view(), 0xA5u, gu_ab));
                CHECK_OK(gpu.st->memset_async(d_ms.view(), 0xA5u, gu_asb));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto g_ma = dl<uint8_t>(d_ma.view(), size_t(gu_ab));
                const auto g_ms = dl<uint8_t>(d_ms.view(), size_t(gu_asb));
                const auto g_or = dl<uint8_t>(d_or.view(), size_t(xb));

                // Eager baseline (P25 OFF)
                upload_bytes(d_x.view(), x_in.data(), xb);
                upload_bytes(d_rk.view(), kv_k_init.data(), ring_b);
                upload_bytes(d_rv.view(), kv_v_init.data(), ring_b);
                CHECK_OK(gpu.st->memset_async(d_ma.view(), 0xA5u, gu_ab));
                CHECK_OK(gpu.st->memset_async(d_ms.view(), 0xA5u, gu_asb));
                qwen4_dflash_set_kern_p25_override_for_test(0);
                enqueue_layer();
                sync();
                qwen4_dflash_set_kern_p25_override_for_test(1);
                const auto e_ma = dl<uint8_t>(d_ma.view(), size_t(gu_ab));
                const auto e_ms = dl<uint8_t>(d_ms.view(), size_t(gu_asb));
                const auto e_or = dl<uint8_t>(d_or.view(), size_t(xb));

                const bool ok = pt::same_bytes(g_ma, e_ma) && pt::same_bytes(g_ms, e_ms) && pt::same_bytes(g_or, e_or);
                if (!ok) std::fprintf(stderr, "  FAIL p25w3 DF graph chain rep=%d != eager\n", rep);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
            CHECK(q4_dflash_kern_p25_launches_for_test() == 7u);
        }
    }

    std::printf("  [p25-w3] DF_KERN (T = 1/4/8/12/16, linear/swiglu/norm/attn/p21/p22, 0-bit-diff, HipGraph): %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== ENTRY
[[maybe_unused]] void run_p25_w3_mhc_p2p_tests() {
    namespace pt = p25_w3_test;
    pt::Guard guard;
    std::printf("[p25-w3] mHC CU-scale + fused 1x write_norm_down + P2P 1wg hc_write_norm + DFlash2 block kernels\n");
    Rng rg(0x25A3C0DEULL);
    pt::HcBufs hb;
    pt::make_weights(rg, hb);
    const pt::PoolData pool = pt::make_pool(rg);

    p25w3_knobs_test();
    p25w3_mhc_cu_test(hb.hw, pool);
    p25w3_hc_wn_down_test(hb.hw, pool);
    p25w3_p2p_hc_norm_test(hb.hw, pool);
    p25w3_dflash_kern_test(rg);
}
