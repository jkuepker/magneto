// models/qwen4/tests/test_p29w3_mhc_fast.inc -- [P29-W3] MAGNETO_Q4_HC_DOWN_P29W3 (2-row, double-buffered k_hc_down_x_i8_wide_p29w3 in
// the k_hc_down_x_i8_wide_p18 slot) and MAGNETO_Q4_HC_ROUTER_P29W3 (k_hc_up_mix_router_p29w3: LDS-staged dws + early W_router loads in
// the fused P28 up + mix + router slot) property tests (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `Rng`, `rand_bf16`, `uni_bf16`, `CHECK`, `CHECK_OK`,
// `g_failures`). It closes / reopens that anonymous namespace to include headers and forward-declare device-library hooks (verbatim
// signatures), so it is order-independent w.r.t. the other .inc files. Wire it up (coordinator), 2 lines in
// `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29w3_mhc_fast.inc"        // after #include "test_p29w2_hs_p2p_seed.inc", before the closing `} // namespace`
//     CHECK(qwen4_p29w3_mhc_fast_gpu_test());   // at the end of main(), after CHECK(qwen4_p29w2_p2p_mhc_gpu_test());
//
// Both knobs default ON and are 0-bit-diff; every pre-existing counter keeps counting its slot (the P18 down counter counts the P18 slot
// whichever kernel runs in it; get_hc_router_fuse_p28_fused_launches counts the fused P28 slot whichever kernel runs in it), and an
// explicit MAGNETO_Q4_HC_DOWN_P29W2=1 / MAGNETO_Q4_MHC_DEC_OCC_P21=1 keeps its kernel, so the earlier suites need no new pins in main().
//
// Every override this file touches is pinned per run and reset to -1 by an RAII Guard. Asserts:
//   KNOBS.   both knobs: override 0 / 1 / 7 (-> 1) / -5 (-> -1) round trips + getters, env default ON unless exactly "0", counter resets;
//            the constexpr P29W3 down geometry predicate (production 132 WGs, odd lowrank, the 192-WG cap, hc != 4).
//   DOWN.    production Class X SIMT decode pins (P18 slot = T = 5..8), lowrank 256, two weight sets (random; adversarial: spiked W_down /
//            W_inj rows) x an h pool with edge rows (zero, BF16 subnormals, |h| ~ 1e4, all-negative, +-3e4 outliers):
//            (a) P29W3 1 vs 0 for T = 1..8 through launch_hc_norm_w32_x + launch_hc_read_from_hn (inj), launch_hc_read (inj non-null)
//                and launch_hc_mixer (inj null): x, inj, dws 0-bit-diff; P29W3 counter == 3 at T = 5..8 (== the P18 slot counter,
//                unchanged vs knob 0), 0 at T = 1..4;
//            (b) rows_exact: every row of a T = 8 P29W3 call == the T = 1 call of that row, and rows [0, 5) of T = 8 == the T = 5 call;
//            (c) precedence: P29W2 = 1 -> P29W2 runs (P29W3 0, same bits), OCC_P21 = 1 -> P21 runs (P29W3 0, same bits), P18 knob 0 ->
//                wide_vec16<4u> (P29W3 0, P18 0, same bits), P24 forced on -> P29W3 0;
//            (d) HipGraph: norm + read_from_hn captured with P29W3 = 1 at T = 8 (counter +1 at capture), 3 replays on new rows == eager
//                P29W3 = 0, counter unchanged by replays.
//   ROUTER.  fused P28 slot (launch_q4_hc_norm_down_router_shared_p28, legacy SIMT pins, MAGNETO_Q4_HC_ROUTER_FUSE_P28 = 1):
//            (a) P29W3 1 vs 0 for T = 1..16 x topk {1, 4, 8} x renorm {0, 1} x sg {null, non-null} x dedup {off, on (tile 4 / 8 / 16)},
//                router weights alternating {random, 8 identical rows (exact logit ties)}, an all-zero h row (all-tie logits) inside
//                every window: x, inj, logits, ids, weights, sg, dedup flag, the WHOLE MoE workspace image 0-bit-diff; both fused, P29W3
//                counter 1 / 0, P28 fused counter 1 both ways, tickets 0 after every launch;
//            (b) the other two routes (Scope + launch_hc_write_read, launch_hc_norm_w32_x + Scope + launch_hc_read_from_hn) at
//                T = 1, 5, 8, 16, and P29W3 down + router both on vs both off (h, inj, x and every router output);
//            (c) rows_exact: P29W3 T = 16 row t == P29W3 T = 1 on row t (x, inj, logits, ids, weights, sg);
//            (d) not fused (P28 knob 0, P24 forced on): P29W3 counter 0;
//            (e) HipGraph: T = 8 dedup + sg captured once with P29W3 = 1 (counter +1), 3 replays with fresh h / restored inj + MoE image
//                == eager P29W3 = 0, tickets 0, counters unchanged by replays.
// Not covered here (needs tatooine): rocprofv3 timings and the ISA PRIV / VSP / SSP / VGPR / LDS audit of the two new kernels.

} // namespace

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"

namespace magneto::qwen4 {
// Legacy mHC decode hooks (defined in qwen4_mhc.hip; forward-declared verbatim, like test_p29w2_p2p_mhc.inc).
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_dec_w12_override_for_test(int mode);
void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {
namespace p29w3_test {

namespace mq = ::magneto::qwen4;

constexpr size_t   kMN    = size_t(kQ4HcCount) * kQ4Hidden;  // 8192
constexpr size_t   kMH    = kQ4Hidden;                       // 2048
constexpr size_t   kMHC   = kQ4HcCount;                      // 4
constexpr size_t   kMLR   = kQ4HcLowrank;                    // 256
constexpr uint32_t kPool  = 24u;                             // h pool rows
constexpr uint32_t kRtE   = 256u;                            // router experts
constexpr uint32_t kRtK   = 2048u;                           // router K (hidden)
constexpr uint32_t kRtMaxT = 16u;

// Geometry predicate of the P29W3 down dispatch (pure constexpr).
static_assert(mq::kQ4HcDownP29w3Rows == 2u && mq::kQ4HcDownP29w3MaxWgs == 192u, "P29W3 down: 2 rows / WG, <= 192 WGs");
static_assert(mq::q4_hc_down_p29w3_geometry_ok(4u, 256u, true) && mq::q4_hc_down_p29w3_geometry_ok(4u, 256u, false),
              "production lowrank 256: 128 + 4 = 132 WGs (with inj) / 128 WGs (without)");
static_assert(!mq::q4_hc_down_p29w3_geometry_ok(4u, 255u, true) && !mq::q4_hc_down_p29w3_geometry_ok(4u, 0u, false) &&
                  mq::q4_hc_down_p29w3_geometry_ok(4u, 2u, false),
              "odd lowrank / lowrank < 2 -> fallback");
static_assert(mq::q4_hc_down_p29w3_geometry_ok(4u, 376u, true) && !mq::q4_hc_down_p29w3_geometry_ok(4u, 378u, true) &&
                  mq::q4_hc_down_p29w3_geometry_ok(4u, 384u, false) && !mq::q4_hc_down_p29w3_geometry_ok(4u, 386u, false),
              "the 192-WG cap: lowrank / 2 + (inj ? hc : 0) <= 192");
static_assert(!mq::q4_hc_down_p29w3_geometry_ok(3u, 256u, true) && !mq::q4_hc_down_p29w3_geometry_ok(8u, 256u, false),
              "hc == 4 only");

void reset_all() {
    mq::qwen4_hc_set_down_p29w3_override_for_test(-1);
    mq::qwen4_hc_set_router_p29w3_override_for_test(-1);
    mq::set_hc_down_p29w2_override(-1);
    mq::set_hc_router_fuse_p28_override(-1);
    mq::qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
    mq::set_mhc_dec_i8_p24_override(-1);
    mq::set_dec_mhc_p2p_p23_override(-1);
    mq::set_mhc_dec_fast_p22_override(-1);
    mq::set_mhc_dec_occ_p21_override(-1);
    mq::set_mhc_cu_p25_override(-1);
    mq::set_hc_wn_down_p25_override(-1);
    mq::qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
    mq::qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
    mq::q4_set_hc_dec_wmma_p17_override_for_test(-1);
    mq::qwen4_hc_set_du_64wg_p17_override_for_test(-1);
    mq::hc_set_wmma_exact_override_for_test(-1);
    mq::hc_set_int8_direct_override_for_test(-1);
    mq::hc_set_mt_wmma_override_for_test(-1);
    mq::hc_set_t1_vec16_override_for_test(-1);
    mq::hc_set_x_mtile_override_for_test(-1);
    mq::hc_set_mt_opt_override_for_test(-1);
    mq::hc_set_mt8_override_for_test(-1);
    mq::hc_set_mt_wide_override_for_test(-1);
    mq::hc_set_fuse_write_norm_override_for_test(-1);
    mq::hc_set_norm_x_override_for_test(-1);
    mq::qwen4_hc_set_dec_w10_override_for_test(-1);
    mq::qwen4_hc_set_dec_w12_override_for_test(-1);
    mq::qwen4_hc_set_dec_w15_override_for_test(-1);
    mq::q4_set_hc_down_p18_override_for_test(-1);
    mq::q4_set_hc_up_p18_override_for_test(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

bool env_is_1(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::string_view(e) == "1";
}

template <class T>
bool same_vec(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Row r (len elements) of a == row s of b.
template <class T>
bool same_rows(const std::vector<T>& a, size_t r, const std::vector<T>& b, size_t s, size_t len) {
    if ((r + 1u) * len > a.size() || (s + 1u) * len > b.size()) return false;
    return len == 0u || std::memcmp(a.data() + r * len, b.data() + s * len, len * sizeof(T)) == 0;
}

// Pin the production Class X SIMT decode dispatch (every opt-in experimental path off; W10 on, W12 / W15 off; MT8 = 0 so hc_collapse
// at T >= 2 runs the standalone norm + launch_down_x_i8 and T = 5..8 reaches the P18 slot) plus the P18-slot knobs.
void pin_decode(int p29w3, int p29w2, int occ_p21, int p18) {
    mq::set_mhc_dec_i8_p24_override(0);
    mq::set_dec_mhc_p2p_p23_override(0);
    mq::set_mhc_dec_fast_p22_override(0);
    mq::set_mhc_dec_occ_p21_override(occ_p21);
    mq::set_mhc_cu_p25_override(0);
    mq::set_hc_wn_down_p25_override(0);
    mq::qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    mq::qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    mq::q4_set_hc_dec_wmma_p17_override_for_test(0);
    mq::qwen4_hc_set_du_64wg_p17_override_for_test(0);
    mq::hc_set_wmma_exact_override_for_test(0);
    mq::hc_set_int8_direct_override_for_test(0);
    mq::hc_set_mt_wmma_override_for_test(0);
    mq::hc_set_t1_vec16_override_for_test(1);
    mq::hc_set_x_mtile_override_for_test(1);
    mq::hc_set_mt_opt_override_for_test(1);
    mq::hc_set_mt8_override_for_test(0);
    mq::hc_set_mt_wide_override_for_test(1);
    mq::hc_set_fuse_write_norm_override_for_test(1);
    mq::hc_set_norm_x_override_for_test(-1);
    mq::qwen4_hc_set_dec_w10_override_for_test(1);
    mq::qwen4_hc_set_dec_w12_override_for_test(0);
    mq::qwen4_hc_set_dec_w15_override_for_test(0);
    mq::q4_set_hc_down_p18_override_for_test(p18);
    mq::q4_set_hc_up_p18_override_for_test(0);
    mq::set_hc_down_p29w2_override(p29w2);
    mq::qwen4_hc_set_down_p29w3_override_for_test(p29w3);
}

// ================================================================================================================ weights / pool
struct MhcBufs {
    DeviceBuffer nw, wd, wu, wi, wd_i8, wd_s, wu_i8, wu_s;
    HcWeights    hw;
};

// adversarial: every 7th W_down row and W_inj row 1 carry a 64x spike (the INT8 row scale is set by one element, the rest quantize
// coarsely), every 5th W_down row is sign-alternating constant magnitude.
void make_weights(Rng& rg, bool adversarial, MhcBufs& b) {
    const auto nw_b = uni_bf16(rg, kMN, -0.5, 1.0);
    auto       wd_b = rand_bf16(rg, kMLR * kMN, 1.0 / std::sqrt(static_cast<double>(kMN)));
    const auto wu_b = rand_bf16(rg, kMN * kMLR, 3.0 / std::sqrt(static_cast<double>(kMLR)));
    auto       wi_b = rand_bf16(rg, kMHC * kMN, 3.0 / std::sqrt(static_cast<double>(kMN)));
    if (adversarial) {
        const float base = 1.0f / std::sqrt(static_cast<float>(kMN));
        for (size_t r = 0; r < kMLR; ++r) {
            if (r % 7u == 0u) wd_b[r * kMN + (r * 131u) % kMN] = f2b(64.0f * base * ((r & 1u) ? -1.0f : 1.0f));
            if (r % 5u == 0u) {
                for (size_t i = 0; i < kMN; ++i) wd_b[r * kMN + i] = f2b((i & 1u) ? -base : base);
            }
        }
        wi_b[1u * kMN + 4097u] = f2b(-64.0f * base);
    }
    b.nw    = dup(nw_b);
    b.wd    = dup(wd_b);
    b.wu    = dup(wu_b);
    b.wi    = dup(wi_b);
    b.wd_i8 = dalloc(kMLR * kMN);
    b.wd_s  = dalloc(kMLR * 4u);
    b.wu_i8 = dalloc(kMN * kMLR);
    b.wu_s  = dalloc(kMN * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wd.view(), b.wd_i8.view(), b.wd_s.view(), uint32_t(kMLR), uint32_t(kMN)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, b.wu.view(), b.wu_i8.view(), b.wu_s.view(), uint32_t(kMN), uint32_t(kMLR)));
    sync();
    b.hw = HcWeights{b.nw.view(),    b.wd.view(),   b.wu.view(),    b.wi.view(),   b.wd_i8.view(), b.wd_s.view(),
                     b.wu_i8.view(), b.wu_s.view(), uint32_t(kMH),  uint32_t(kMHC), uint32_t(kMLR)};
}

// h pool [kPool, 4, 2048] BF16 with edge rows: 0 / 13 = zero, 3 = BF16 subnormals, 5 = large, 7 = all-negative, 11 = outliers.
std::vector<uint16_t> make_pool(Rng& rg) {
    std::vector<uint16_t> h = rand_bf16(rg, size_t(kPool) * kMN, 1.5);
    for (size_t i = 0; i < kMN; ++i) h[size_t(0u) * kMN + i] = uint16_t(0u);
    for (size_t i = 0; i < kMN; ++i) h[size_t(13u) * kMN + i] = uint16_t(0u);
    for (size_t i = 0; i < kMN; ++i) h[size_t(3u) * kMN + i] = static_cast<uint16_t>((i & 1u) ? 0x8001u : 0x0001u);
    for (size_t i = 0; i < kMN; ++i) h[size_t(5u) * kMN + i] = f2b(static_cast<float>(rg.gauss() * 1.0e4));
    for (size_t i = 0; i < kMN; ++i) h[size_t(7u) * kMN + i] = f2b(-std::fabs(static_cast<float>(rg.gauss() * 2.0) + 0.05f));
    for (size_t s = 0; s < kMHC; ++s) h[size_t(11u) * kMN + s * kMH + (s * 37u + 13u)] = f2b((s & 1u) ? -3.0e4f : 3.0e4f);
    return h;
}

// ================================================================================================================ 1. KNOBS
bool knobs_test() {
    bool ok = true;
    mq::qwen4_hc_set_down_p29w3_override_for_test(0);
    ok = ok && !mq::qwen4_hc_down_p29w3_enabled() && mq::qwen4_hc_get_down_p29w3_override_for_test() == 0;
    mq::qwen4_hc_set_down_p29w3_override_for_test(1);
    ok = ok && mq::qwen4_hc_down_p29w3_enabled() && mq::qwen4_hc_get_down_p29w3_override_for_test() == 1;
    mq::qwen4_hc_set_down_p29w3_override_for_test(7);
    ok = ok && mq::qwen4_hc_down_p29w3_enabled() && mq::qwen4_hc_get_down_p29w3_override_for_test() == 1;
    mq::qwen4_hc_set_down_p29w3_override_for_test(-5);
    ok = ok && mq::qwen4_hc_get_down_p29w3_override_for_test() == -1 &&
         mq::qwen4_hc_down_p29w3_enabled() == env_is_1("MAGNETO_Q4_HC_DOWN_P29W3");
    mq::qwen4_hc_reset_down_p29w3_launches_for_test();
    ok = ok && mq::qwen4_hc_down_p29w3_launches_for_test() == 0u;

    mq::qwen4_hc_set_router_p29w3_override_for_test(0);
    ok = ok && !mq::qwen4_hc_router_p29w3_enabled() && mq::qwen4_hc_get_router_p29w3_override_for_test() == 0;
    mq::qwen4_hc_set_router_p29w3_override_for_test(1);
    ok = ok && mq::qwen4_hc_router_p29w3_enabled() && mq::qwen4_hc_get_router_p29w3_override_for_test() == 1;
    mq::qwen4_hc_set_router_p29w3_override_for_test(7);
    ok = ok && mq::qwen4_hc_router_p29w3_enabled() && mq::qwen4_hc_get_router_p29w3_override_for_test() == 1;
    mq::qwen4_hc_set_router_p29w3_override_for_test(-5);
    ok = ok && mq::qwen4_hc_get_router_p29w3_override_for_test() == -1 &&
         mq::qwen4_hc_router_p29w3_enabled() == env_is_1("MAGNETO_Q4_HC_ROUTER_P29W3");
    mq::qwen4_hc_reset_router_p29w3_launches_for_test();
    ok = ok && mq::qwen4_hc_router_p29w3_launches_for_test() == 0u;
    CHECK(ok);
    std::printf("  [p29w3] KNOBS (DOWN / ROUTER: override 0/1/7/-5, getters, env opt-in default 0, counter reset, down "
                "geometry constexpr): %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================================ 2. DOWN
struct DownOut {
    std::vector<uint16_t> xh, xr, xm;  // x of read_from_hn / read / mixer
    std::vector<float>    injh, injr;  // inj of read_from_hn / read
    std::vector<float>    dwsh, dwsr, dwsm;
    uint64_t              p29w3 = 0, p29w2 = 0, p18 = 0, p21 = 0;
};

bool same_down(const DownOut& a, const DownOut& b) {
    return same_vec(a.xh, b.xh) && same_vec(a.xr, b.xr) && same_vec(a.xm, b.xm) && same_vec(a.injh, b.injh) &&
           same_vec(a.injr, b.injr) && same_vec(a.dwsh, b.dwsh) && same_vec(a.dwsr, b.dwsr) && same_vec(a.dwsm, b.dwsm);
}

struct DownPins {
    int p29w3 = 1, p29w2 = 0, occ_p21 = 0, p18 = 1, p24 = 0;
};

// Rows [row0, row0 + T) of the pool through (1) launch_hc_norm_w32_x + launch_hc_read_from_hn (inj), (2) launch_hc_read (inj),
// (3) launch_hc_mixer (inj null). Outputs are 0xFF-poisoned before every route. Counters are the totals of the 3 calls.
DownOut run_down(const HcWeights& hw, const std::vector<uint16_t>& pool, uint32_t row0, uint32_t T, const DownPins& p) {
    pin_decode(p.p29w3, p.p29w2, p.occ_p21, p.p18);
    mq::set_mhc_dec_i8_p24_override(p.p24);
    mq::qwen4_hc_reset_down_p29w3_launches_for_test();
    mq::reset_hc_down_p29w2_launches();
    mq::q4_hc_p18_reset_launches_for_test();
    mq::reset_mhc_dec_occ_p21_launches();
    const uint64_t        wsb      = hc_write_read_workspace_bytes(T);
    const uint64_t        hn_bytes = q4_align256(uint64_t(T) * kMN * 4u);
    std::vector<uint16_t> h0(pool.begin() + static_cast<std::ptrdiff_t>(size_t(row0) * kMN),
                             pool.begin() + static_cast<std::ptrdiff_t>(size_t(row0 + T) * kMN));
    DeviceBuffer dh   = dup(h0);
    DeviceBuffer ws   = dalloc(wsb, false);
    DeviceBuffer dx   = dalloc(uint64_t(T) * kMH * 2u, false);
    DeviceBuffer dinj = dalloc(uint64_t(T) * kMHC * 4u, false);
    DownOut      o;
    const auto   poison = [&]() {
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
        CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kMHC * 4u));
    };
    // 1. TP = 2 route: norm -> read_from_hn
    poison();
    CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, dh.view(), ws.view(), T, kQ4RmsEps));
    CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
    sync();
    o.xh   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.injh = dl<float>(dinj.view(), size_t(T) * kMHC);
    o.dwsh = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    // 2. launch_hc_read (inj non-null)
    poison();
    CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
    sync();
    o.xr   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.injr = dl<float>(dinj.view(), size_t(T) * kMHC);
    o.dwsr = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    // 3. launch_hc_mixer (inj null)
    poison();
    CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dx.view(), ws.view(), T, kQ4RmsEps));
    sync();
    o.xm    = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.dwsm  = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    o.p29w3 = mq::qwen4_hc_down_p29w3_launches_for_test();
    o.p29w2 = mq::get_hc_down_p29w2_launches();
    o.p18   = mq::q4_hc_down_p18_launches_for_test();
    o.p21   = mq::get_mhc_dec_occ_p21_down_launches();
    return o;
}

const char* yn(bool b) { return b ? "1" : "0"; }

bool down_test(Rng& rg) {
    const std::vector<uint16_t> pool   = make_pool(rg);
    bool                        all_ok = true;
    for (const bool adversarial : {false, true}) {
        MhcBufs mb;
        make_weights(rg, adversarial, mb);
        const char* tag = adversarial ? "adversarial" : "random";

        // (a) P29W3 1 vs 0, T = 1..8; the window starts at the subnormal row (covers rows 3, 5, 7 and 0 / 11 / 13 for some T)
        for (uint32_t T = 1u; T <= 8u; ++T) {
            const bool     slot = T >= 5u;
            const uint32_t row0 = (T % 2u == 0u) ? 3u : 0u;
            DownPins       p0;
            p0.p29w3 = 0;
            DownPins p1;
            const DownOut  off  = run_down(mb.hw, pool, row0, T, p0);
            const DownOut  on   = run_down(mb.hw, pool, row0, T, p1);
            const uint64_t want = slot ? 3u : 0u;
            const bool     bits = same_down(on, off);
            const bool ok = bits && off.p29w3 == 0u && on.p29w3 == want && on.p18 == want && off.p18 == want && on.p29w2 == 0u &&
                            on.p21 == 0u;
            if (!ok) {
                std::fprintf(stderr, "  FAIL p29w3 down %s T=%u: bits=%s p29w3=%llu/%llu p18=%llu/%llu (want %llu)\n", tag, T,
                             yn(bits), static_cast<unsigned long long>(off.p29w3), static_cast<unsigned long long>(on.p29w3),
                             static_cast<unsigned long long>(off.p18), static_cast<unsigned long long>(on.p18),
                             static_cast<unsigned long long>(want));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // (b) rows_exact: rows of T = 8 == T = 1 of that row, rows [0, 5) of T = 8 == the T = 5 call (same row0)
        {
            constexpr uint32_t kRow0 = 4u;  // rows 4..11: incl. the large (5), all-negative (7) and outlier (11) rows
            const DownPins     p1{};
            const DownOut      full = run_down(mb.hw, pool, kRow0, 8u, p1);
            const DownOut      five = run_down(mb.hw, pool, kRow0, 5u, p1);
            bool               ok   = full.p29w3 == 3u && five.p29w3 == 3u;
            for (uint32_t r = 0u; r < 8u; ++r) {
                const DownOut one = run_down(mb.hw, pool, kRow0 + r, 1u, p1);
                ok = ok && same_rows(one.xh, 0u, full.xh, r, kMH) && same_rows(one.xr, 0u, full.xr, r, kMH) &&
                     same_rows(one.xm, 0u, full.xm, r, kMH) && same_rows(one.injh, 0u, full.injh, r, kMHC) &&
                     same_rows(one.injr, 0u, full.injr, r, kMHC) && same_rows(one.dwsh, 0u, full.dwsh, r, kMLR) &&
                     same_rows(one.dwsr, 0u, full.dwsr, r, kMLR) && same_rows(one.dwsm, 0u, full.dwsm, r, kMLR);
                if (r < 5u) {
                    ok = ok && same_rows(five.xh, r, full.xh, r, kMH) && same_rows(five.xm, r, full.xm, r, kMH) &&
                         same_rows(five.injr, r, full.injr, r, kMHC) && same_rows(five.dwsh, r, full.dwsh, r, kMLR) &&
                         same_rows(five.dwsm, r, full.dwsm, r, kMLR);
                }
            }
            if (!ok) std::fprintf(stderr, "  FAIL p29w3 down %s rows_exact (T = 8 rows vs T = 1 / T = 5)\n", tag);
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // (c) precedence inside / around the P18 slot (T = 8)
        {
            DownPins p0;
            p0.p29w3        = 0;
            const DownOut ref = run_down(mb.hw, pool, 0u, 8u, p0);
            DownPins      pw2;
            pw2.p29w2         = 1;
            const DownOut w2  = run_down(mb.hw, pool, 0u, 8u, pw2);
            DownPins      p21;
            p21.occ_p21       = 1;
            const DownOut o21 = run_down(mb.hw, pool, 0u, 8u, p21);
            DownPins      pn18;
            pn18.p18          = 0;
            const DownOut n18 = run_down(mb.hw, pool, 0u, 8u, pn18);
            DownPins      p24;
            p24.p24           = 1;
            const DownOut o24 = run_down(mb.hw, pool, 0u, 8u, p24);
            const bool ok_w2  = same_down(w2, ref) && w2.p29w2 == 3u && w2.p29w3 == 0u && w2.p18 == 3u;
            const bool ok_21  = same_down(o21, ref) && o21.p21 == 3u && o21.p29w3 == 0u && o21.p18 == 3u;
            const bool ok_18  = same_down(n18, ref) && n18.p29w3 == 0u && n18.p18 == 0u;
            const bool ok_24  = o24.p29w3 == 0u && o24.p18 == 0u;
            const bool ok     = ok_w2 && ok_21 && ok_18 && ok_24;
            if (!ok) {
                std::fprintf(stderr, "  FAIL p29w3 down %s precedence: P29W2=%s P21=%s P18-off=%s P24=%s\n", tag, yn(ok_w2), yn(ok_21),
                             yn(ok_18), yn(ok_24));
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // (d) HipGraph: norm + read_from_hn captured with P29W3 = 1 at T = 8, 3 replays on new rows == eager P29W3 = 0
    {
        MhcBufs mb;
        make_weights(rg, false, mb);
        constexpr uint32_t T        = 8u;
        const uint64_t     wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t     hn_bytes = q4_align256(uint64_t(T) * kMN * 4u);
        DeviceBuffer       dh       = dalloc(uint64_t(T) * kMN * 2u, false);
        DeviceBuffer       ws       = dalloc(wsb, false);
        DeviceBuffer       dx       = dalloc(uint64_t(T) * kMH * 2u, false);
        DeviceBuffer       dinj     = dalloc(uint64_t(T) * kMHC * 4u, false);
        pin_decode(1, 0, 0, 1);
        mq::qwen4_hc_reset_down_p29w3_launches_for_test();
        upload_bytes(dh.view(), pool.data(), uint64_t(T) * kMN * 2u);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, mb.hw, dh.view(), ws.view(), T, kQ4RmsEps));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, mb.hw, dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = exec != nullptr && exec->valid() && mq::qwen4_hc_down_p29w3_launches_for_test() == 1u;
        for (uint32_t rep = 0u; rep < 3u && exec != nullptr && exec->valid(); ++rep) {
            const uint32_t row0 = 2u + 5u * rep;  // row0 + T <= kPool
            upload_bytes(dh.view(), pool.data() + size_t(row0) * kMN, uint64_t(T) * kMN * 2u);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
            CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kMHC * 4u));
            mq::qwen4_hc_reset_down_p29w3_launches_for_test();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            const bool no_count = mq::qwen4_hc_down_p29w3_launches_for_test() == 0u;  // replays never count
            const auto gx       = dl<uint16_t>(dx.view(), size_t(T) * kMH);
            const auto ginj     = dl<float>(dinj.view(), size_t(T) * kMHC);
            const auto gdws     = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
            DownPins   p0;
            p0.p29w3        = 0;
            const DownOut e = run_down(mb.hw, pool, row0, T, p0);  // eager P29W3 = 0 (re-pins; the graph keeps its capture choice)
            const bool same = no_count && same_vec(gx, e.xh) && same_vec(ginj, e.injh) && same_vec(gdws, e.dwsh) && e.p29w3 == 0u;
            if (!same) std::fprintf(stderr, "  FAIL p29w3 down graph replay %u != eager P29W3 = 0\n", rep);
            ok = ok && same;
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29w3] DOWN (read_from_hn / read / mixer: T = 1..8 P29W3 == P18 [slot T = 5..8], random + adversarial weights, "
                "rows_exact, P29W2 / P21 / P18-off / P24 precedence, HipGraph capture + 3 replays): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 3. ROUTER
// OR of every ticket word of a P28 workspace ([0, kQ4HcRouterP28ZeroBytes)): 0 iff every ticket self-reset.
uint32_t tickets_or(const DeviceBuffer& ws) {
    const auto w = dl<uint32_t>(ws.view(0u, kQ4HcRouterP28ZeroBytes), size_t(kQ4HcRouterP28ZeroBytes / 4u));
    uint32_t   r = 0u;
    for (const uint32_t v : w) r |= v;
    return r;
}

// W4A8 MoE workspace pre-image: done[256] zero + a byte pattern elsewhere (every byte the dedup tail must not touch is compared).
std::vector<uint8_t> moe_image(uint64_t bytes) {
    std::vector<uint8_t> img(bytes);
    for (size_t i = 0; i < img.size(); ++i) img[i] = (i < 1024u) ? uint8_t(0u) : uint8_t((i * 131u + 7u) & 0xFFu);
    return img;
}

struct RtCfg {
    uint32_t T      = 8u;
    uint32_t topk   = 8u;
    bool     renorm = true;
    bool     sg     = true;
    uint32_t tile   = 0u;  // 0 = no dedup, else 4 / 8 / 16
    bool     ties   = false;
    int      kind   = 0;   // 0 = launch_q4_hc_norm_down_router_shared_p28 (read), 1 = Scope + write_read, 2 = norm + Scope + read_from_hn
    uint32_t row0   = 0u;  // pool window start
};

struct RtOut {
    bool                  fused = false, done = false;
    uint32_t              ticket = 0xFFFFFFFFu;
    uint64_t              p29w3 = 0, fused_cnt = 0, standalone_cnt = 0, down_p29w3 = 0;
    std::vector<uint16_t> x, h;
    std::vector<float>    inj, lg, wts, sg;
    std::vector<int32_t>  ids;
    std::vector<uint8_t>  moe;
};

struct RtEnv {
    MhcBufs              mb;
    DeviceBuffer         wr, wr_ties, gi, p28ws, moe;
    DeviceBuffer         h, x, inj, y, ws, lg, ids, wts, sg;
    std::vector<uint16_t> ypool;
    std::vector<float>    injpool;
    std::vector<uint8_t>  img0;
    uint64_t              moe_bytes = 0;
};

void make_rt_env(Rng& rg, RtEnv& e) {
    make_weights(rg, false, e.mb);
    e.wr = dup(rand_bf16(rg, size_t(kRtE) * kRtK, 0.02));
    std::vector<uint16_t> wsk = rand_bf16(rg, size_t(kRtE) * kRtK, 0.02);
    for (const uint32_t ex : {3u, 40u, 77u, 128u, 129u, 200u, 201u, 255u}) {  // 8 identical rows: exact logit ties for ANY x
        for (size_t i = 0; i < kRtK; ++i) wsk[size_t(ex) * kRtK + i] = wsk[size_t(3u) * kRtK + i];
    }
    e.wr_ties = dup(wsk);
    e.gi      = dup(rand_bf16(rg, kRtK, 0.05));
    e.p28ws   = dalloc(q4_hc_router_p28_ws_bytes());  // tickets zeroed ONCE
    const Q4RouterDedupP22Layout L = q4_router_dedup_p22_layout(kRtE, kRtK, kQ4RouterDedupP22MaxP);
    e.moe_bytes                    = q4_align256(L.end) + 4096u;
    e.img0                         = moe_image(e.moe_bytes);
    e.moe                          = dalloc(e.moe_bytes, false);
    e.h   = dalloc(uint64_t(kRtMaxT) * kMN * 2u, false);
    e.x   = dalloc(uint64_t(kRtMaxT) * kRtK * 2u, false);
    e.inj = dalloc(uint64_t(kRtMaxT) * kMHC * 4u, false);
    e.y   = dalloc(uint64_t(kRtMaxT) * kMH * 2u, false);
    e.ws  = dalloc(hc_write_read_workspace_bytes(kRtMaxT), false);
    e.lg  = dalloc(uint64_t(kRtMaxT) * kRtE * 4u, false);
    e.ids = dalloc(uint64_t(kRtMaxT) * 8u * 4u, false);
    e.wts = dalloc(uint64_t(kRtMaxT) * 8u * 4u, false);
    e.sg  = dalloc(uint64_t(kRtMaxT) * 4u, false);
    e.injpool.resize(size_t(kPool) * kMHC);
    for (float& v : e.injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    e.ypool = rand_bf16(rg, size_t(kPool) * kMH, 0.75);
    sync();
}

// Pins of the fused-slot runs: production legacy SIMT Class X pins, P28 fuse on, the P29W3 router knob, the P29W3 down knob.
void pin_router(int r_p29w3, int d_p29w3) {
    pin_decode(d_p29w3, 0, 0, 1);
    mq::set_hc_router_fuse_p28_override(1);
    mq::qwen4_hc_set_router_p29w3_override_for_test(r_p29w3);
}

Q4HcRouterP28Args rt_args(RtEnv& e, const RtCfg& c) {
    const uint32_t    T = c.T;
    Q4HcRouterP28Args a;
    a.x        = e.x.view(0u, uint64_t(T) * kRtK * 2u);
    a.w_router = c.ties ? e.wr_ties.view() : e.wr.view();
    a.gate_inp = e.gi.view();
    a.logits   = e.lg.view(0u, uint64_t(T) * kRtE * 4u);
    a.ids      = e.ids.view(0u, uint64_t(T) * c.topk * 4u);
    a.wts      = e.wts.view(0u, uint64_t(T) * c.topk * 4u);
    if (c.sg) a.sg = e.sg.view(0u, uint64_t(T) * 4u);
    a.ws         = e.p28ws.view();
    a.num_tokens = T;
    a.topk       = c.topk;
    a.renorm     = c.renorm;
    if (c.tile != 0u) {
        a.moe.ws   = e.moe.view();
        a.moe.n    = kRtK;
        a.moe.tile = c.tile;
    }
    return a;
}

// Upload the window (h, inj, y), poison every output, run the enqueue sequence (pins must be set by the caller), download.
void rt_prepare(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool) {
    const uint32_t T = c.T;
    upload_bytes(e.h.view(), pool.data() + size_t(c.row0) * kMN, uint64_t(T) * kMN * 2u);
    upload_bytes(e.inj.view(), e.injpool.data() + size_t(c.row0) * kMHC, uint64_t(T) * kMHC * 4u);
    upload_bytes(e.y.view(), e.ypool.data() + size_t(c.row0) * kMH, uint64_t(T) * kMH * 2u);
    upload_bytes(e.moe.view(), e.img0.data(), e.img0.size());
    CHECK_OK(gpu.st->memset_async(e.x.view(), 0xFF, e.x.size()));
    CHECK_OK(gpu.st->memset_async(e.ws.view(), 0xFF, e.ws.size()));
    CHECK_OK(gpu.st->memset_async(e.lg.view(), 0xA5, e.lg.size()));
    CHECK_OK(gpu.st->memset_async(e.ids.view(), 0xA5, e.ids.size()));
    CHECK_OK(gpu.st->memset_async(e.wts.view(), 0xA5, e.wts.size()));
    CHECK_OK(gpu.st->memset_async(e.sg.view(), 0xA5, e.sg.size()));
    sync();
}

void rt_enqueue(RtEnv& e, const RtCfg& c, bool* fused, bool* done) {
    const uint32_t          T   = c.T;
    const Q4HcRouterP28Args a   = rt_args(e, c);
    const DeviceView        hv  = e.h.view(0u, uint64_t(T) * kMN * 2u);
    const DeviceView        xv  = a.x;
    const DeviceView        iv  = e.inj.view(0u, uint64_t(T) * kMHC * 4u);
    const DeviceView        wsv = e.ws.view(0u, hc_write_read_workspace_bytes(T));
    if (c.kind == 0) {
        CHECK_OK(launch_q4_hc_norm_down_router_shared_p28(*gpu.st, e.mb.hw, hv, xv, &iv, wsv, T, kQ4RmsEps, a, done, fused));
        return;
    }
    if (c.kind == 2) CHECK_OK(launch_hc_norm_w32_x(*gpu.st, e.mb.hw, hv, wsv, T, kQ4RmsEps));
    Q4HcRouterP28Tail tail;
    tail.args       = a;
    tail.want_dedup = true;
    {
        const Q4HcRouterP28Scope scope(tail);
        if (c.kind == 1) {
            CHECK_OK(launch_hc_write_read(*gpu.st, e.mb.hw, hv, e.y.view(0u, uint64_t(T) * kMH * 2u), Q4DType::BF16, iv, xv, wsv, T,
                                          kQ4RmsEps));
        } else {
            CHECK_OK(launch_hc_read_from_hn(*gpu.st, e.mb.hw, xv, iv, wsv, T));
        }
    }
    *fused = tail.fused;
    *done  = tail.dedup_done;
    if (!tail.fused) CHECK_OK(launch_q4_hc_router_shared_p28(*gpu.st, a, done));
}

RtOut rt_collect(RtEnv& e, const RtCfg& c) {
    const uint32_t T = c.T;
    RtOut          o;
    o.ticket = tickets_or(e.p28ws);
    o.x      = dl<uint16_t>(e.x.view(), size_t(T) * kRtK);
    o.inj    = dl<float>(e.inj.view(), size_t(T) * kMHC);
    if (c.kind == 1) o.h = dl<uint16_t>(e.h.view(), size_t(T) * kMN);
    o.lg  = dl<float>(e.lg.view(), size_t(T) * kRtE);
    o.ids = dl<int32_t>(e.ids.view(), size_t(T) * c.topk);
    o.wts = dl<float>(e.wts.view(), size_t(T) * c.topk);
    o.sg  = dl<float>(e.sg.view(), size_t(T));  // sg null: the 0xA5 poison must survive both ways
    o.moe = dl<uint8_t>(e.moe.view(), size_t(e.moe_bytes));
    return o;
}

RtOut run_rt(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool, int r_p29w3, int d_p29w3) {
    pin_router(r_p29w3, d_p29w3);
    rt_prepare(e, c, pool);
    mq::qwen4_hc_reset_router_p29w3_launches_for_test();
    mq::qwen4_hc_reset_down_p29w3_launches_for_test();
    mq::reset_hc_router_fuse_p28_launches();
    bool fused = false, done = false;
    rt_enqueue(e, c, &fused, &done);
    sync();
    RtOut o          = rt_collect(e, c);
    o.down_p29w3     = mq::qwen4_hc_down_p29w3_launches_for_test();
    o.fused          = fused;
    o.done           = done;
    o.p29w3          = mq::qwen4_hc_router_p29w3_launches_for_test();
    o.fused_cnt      = mq::get_hc_router_fuse_p28_fused_launches();
    o.standalone_cnt = mq::get_hc_router_fuse_p28_launches();
    return o;
}

// Every output byte equal (x, inj, h, logits, ids, weights, sg, MoE image, dedup flag, fused flag).
bool same_rt(const RtOut& a, const RtOut& b) {
    return a.fused == b.fused && a.done == b.done && same_vec(a.x, b.x) && same_vec(a.inj, b.inj) && same_vec(a.h, b.h) &&
           same_vec(a.lg, b.lg) && same_vec(a.ids, b.ids) && same_vec(a.wts, b.wts) && same_vec(a.sg, b.sg) && same_vec(a.moe, b.moe);
}

std::string rt_tag(const RtCfg& c) {
    return "kind=" + std::to_string(c.kind) + " T=" + std::to_string(c.T) + " topk=" + std::to_string(c.topk) +
           " renorm=" + std::to_string(int(c.renorm)) + " sg=" + std::to_string(int(c.sg)) + " tile=" + std::to_string(c.tile) +
           (c.ties ? " ties" : "") + " row0=" + std::to_string(c.row0);
}

// One P29W3 1 vs 0 comparison (router knob; down knob d_p29w3 both ways unless both_down).
bool rt_compare(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool, bool both_down) {
    const RtOut off = run_rt(e, c, pool, 0, 0);
    const RtOut on  = run_rt(e, c, pool, 1, both_down ? 1 : 0);
    const bool  dedup_expect = c.tile != 0u && c.T >= 2u;
    const bool  bits         = same_rt(on, off);
    const bool  cnt  = on.fused && off.fused && on.p29w3 == 1u && off.p29w3 == 0u && on.fused_cnt == 1u && off.fused_cnt == 1u &&
                      on.standalone_cnt == 0u && off.standalone_cnt == 0u && on.done == dedup_expect;
    const bool  tick = on.ticket == 0u && off.ticket == 0u;
    // +down: every route runs ONE launch_down_x_i8, which reaches the P18 slot (P29W3 down) exactly at T = 5..8
    const uint64_t down_want = (both_down && c.T >= 5u && c.T <= 8u) ? 1u : 0u;
    const bool     down      = on.down_p29w3 == down_want && off.down_p29w3 == 0u;
    const bool     ok        = bits && cnt && tick && down;
    if (!ok) {
        std::fprintf(stderr, "  FAIL p29w3 router %s%s: bits=%s counters=%s tickets=%s down=%s (fused %d/%d done %d/%d)\n",
                     rt_tag(c).c_str(), both_down ? " +down" : "", yn(bits), yn(cnt), yn(tick), yn(down), int(on.fused),
                     int(off.fused), int(on.done), int(off.done));
    }
    CHECK(ok);
    return ok;
}

bool router_test(Rng& rg) {
    const std::vector<uint16_t> pool = make_pool(rg);
    RtEnv                       e;
    make_rt_env(rg, e);
    bool     all_ok = true;
    uint32_t ci     = 0u;

    // (a) kind 0: T = 1..16 x topk {1, 4, 8} x renorm x sg x dedup; ties alternate; the window always contains a zero row (0 or 13)
    size_t n_cases = 0;
    for (uint32_t T = 1u; T <= kRtMaxT; ++T) {
        for (const uint32_t topk : {1u, 4u, 8u}) {
            for (const bool renorm : {false, true}) {
                for (const bool sg : {false, true}) {
                    for (const bool dedup : {false, true}) {
                        RtCfg c;
                        c.kind   = 0;
                        c.T      = T;
                        c.topk   = topk;
                        c.renorm = renorm;
                        c.sg     = sg;
                        c.tile   = dedup ? (4u << (ci % 3u)) : 0u;  // 4 / 8 / 16
                        c.ties   = (ci % 2u) == 1u;
                        c.row0   = (T <= 13u && (ci % 3u) == 0u) ? (13u - (T - 1u) / 2u) : 0u;  // zero row 13 or 0 inside
                        ++ci;
                        all_ok = rt_compare(e, c, pool, false) && all_ok;
                        ++n_cases;
                    }
                }
            }
        }
    }
    std::printf("  [p29w3] ROUTER (a) fused P29W3 == P28 (read route): %zu cases: %s\n", n_cases, all_ok ? "PASS" : "FAIL");

    // (b) the other two Class X routes, and the P29W3 down + router both on vs both off
    {
        bool ok = true;
        for (const int kind : {1, 2}) {
            for (const uint32_t T : {1u, 5u, 8u, 16u}) {
                RtCfg c;
                c.kind = kind;
                c.T    = T;
                c.tile = (T >= 2u) ? 8u : 0u;
                c.ties = (T % 2u) == 0u;
                c.row0 = 2u;
                ok     = rt_compare(e, c, pool, false) && ok;
                ok     = rt_compare(e, c, pool, true) && ok;
            }
        }
        std::printf("  [p29w3] ROUTER (b) write_read / read_from_hn routes (+ P29W3 down on): %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (c) rows_exact: P29W3 T = 16 row t == P29W3 T = 1 on row t
    {
        RtCfg c;
        c.kind              = 0;
        c.T                 = kRtMaxT;
        c.ties              = true;
        c.row0              = 0u;
        const RtOut full    = run_rt(e, c, pool, 1, 1);
        bool        ok      = full.fused && full.p29w3 == 1u;
        for (uint32_t t = 0u; t < kRtMaxT; ++t) {
            RtCfg c1 = c;
            c1.T     = 1u;
            c1.row0  = t;
            const RtOut one = run_rt(e, c1, pool, 1, 1);
            ok = ok && one.fused && same_rows(one.x, 0u, full.x, t, kRtK) && same_rows(one.inj, 0u, full.inj, t, kMHC) &&
                 same_rows(one.lg, 0u, full.lg, t, kRtE) && same_rows(one.ids, 0u, full.ids, t, c.topk) &&
                 same_rows(one.wts, 0u, full.wts, t, c.topk) && same_rows(one.sg, 0u, full.sg, t, 1u);
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29w3 router rows_exact (T = 16 rows vs T = 1)\n");
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (d) not fused: P28 knob 0 / P24 forced on -> the standalone router runs, P29W3 counter 0
    {
        RtCfg c;
        c.kind = 0;
        c.T    = 8u;
        c.tile = 8u;
        pin_router(1, 0);
        mq::set_hc_router_fuse_p28_override(0);
        rt_prepare(e, c, pool);
        mq::qwen4_hc_reset_router_p29w3_launches_for_test();
        mq::reset_hc_router_fuse_p28_launches();
        bool fu = true, dd = false;
        rt_enqueue(e, c, &fu, &dd);
        sync();
        const bool ok0 = !fu && mq::qwen4_hc_router_p29w3_launches_for_test() == 0u && mq::get_hc_router_fuse_p28_launches() == 1u &&
                         tickets_or(e.p28ws) == 0u;
        pin_router(1, 0);
        mq::set_mhc_dec_i8_p24_override(1);
        rt_prepare(e, c, pool);
        mq::qwen4_hc_reset_router_p29w3_launches_for_test();
        mq::reset_hc_router_fuse_p28_launches();
        fu = true;
        rt_enqueue(e, c, &fu, &dd);
        sync();
        const bool ok24 = !fu && mq::qwen4_hc_router_p29w3_launches_for_test() == 0u && mq::get_hc_router_fuse_p28_launches() == 1u &&
                          tickets_or(e.p28ws) == 0u;
        mq::set_mhc_dec_i8_p24_override(0);
        if (!(ok0 && ok24)) std::fprintf(stderr, "  FAIL p29w3 router not-fused: P28-off=%s P24=%s\n", yn(ok0), yn(ok24));
        CHECK(ok0 && ok24);
        all_ok = all_ok && ok0 && ok24;
    }

    // (e) HipGraph: T = 8, dedup tile 8 + sg, captured once with P29W3 = 1; 3 replays with fresh h / restored inj + MoE image
    {
        RtCfg c;
        c.kind = 0;
        c.T    = 8u;
        c.tile = 8u;
        c.ties = true;
        c.row0 = 0u;
        pin_router(1, 1);
        rt_prepare(e, c, pool);
        mq::qwen4_hc_reset_router_p29w3_launches_for_test();
        mq::reset_hc_router_fuse_p28_launches();
        std::unique_ptr<HipGraphExec> exec;
        bool                          fu = false, dd = false;
        CHECK_OK(gpu.st->begin_capture());
        rt_enqueue(e, c, &fu, &dd);
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = fu && dd && exec != nullptr && exec->valid() && mq::qwen4_hc_router_p29w3_launches_for_test() == 1u &&
                  mq::get_hc_router_fuse_p28_fused_launches() == 1u;
        for (uint32_t rep = 0u; rep < 3u && exec != nullptr && exec->valid(); ++rep) {
            RtCfg cr = c;
            cr.row0  = 3u + 4u * rep;  // the graph reads e.h etc. at fixed addresses: re-prepare the window there
            pin_router(1, 1);
            rt_prepare(e, cr, pool);
            mq::qwen4_hc_reset_router_p29w3_launches_for_test();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            RtOut g          = rt_collect(e, cr);
            g.fused          = true;
            g.done           = true;
            const bool nocnt = mq::qwen4_hc_router_p29w3_launches_for_test() == 0u;  // replays never count
            const RtOut ref  = run_rt(e, cr, pool, 0, 0);                            // eager P28 (P29W3 router + down off)
            const bool  same = nocnt && g.ticket == 0u && same_rt(g, ref);
            if (!same) std::fprintf(stderr, "  FAIL p29w3 router graph replay %u != eager P29W3 = 0\n", rep);
            ok = ok && same;
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29w3] ROUTER (fused P29W3 == P28: T = 1..16 x topk 1/4/8 x renorm x sg x dedup x ties, 3 routes, rows_exact, "
                "not-fused fallbacks, HipGraph capture + 3 replays): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

} // namespace p29w3_test

// ==================================================================================================================== ENTRY
[[maybe_unused]] inline bool qwen4_p29w3_mhc_fast_gpu_test() {
    namespace pt = p29w3_test;
    const pt::Guard guard;
    pt::reset_all();
    std::printf("[p29w3] MAGNETO_Q4_HC_DOWN_P29W3 (2-row double-buffered wide down) + MAGNETO_Q4_HC_ROUTER_P29W3 (LDS-staged fused "
                "up + mix + router), 0-bit-diff vs legacy\n");
    const int f0 = g_failures;
    Rng       rg(0x29A3F00DULL);
    bool      ok = pt::knobs_test();
    ok           = pt::down_test(rg) && ok;
    ok           = pt::router_test(rg) && ok;
    ok           = ok && g_failures == f0;
    std::printf("[p29w3] %s\n", ok ? "ALL PASS" : "FAILURES (see above)");
    return ok;
}

// Alias entry point (same run).
[[maybe_unused]] inline bool run_p29w3_mhc_fast_tests() { return qwen4_p29w3_mhc_fast_gpu_test(); }
