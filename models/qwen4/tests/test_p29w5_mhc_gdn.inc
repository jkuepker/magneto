// models/qwen4/tests/test_p29w5_mhc_gdn.inc -- Phase 29 Wave 5: low-VGPR / <= 16 KiB LDS twins of the three profiled occupancy cliffs
//   [P29-W5] MAGNETO_Q4_HC_ROUTER_P29W5 : k_hc_up_mix_router_p29w5   (fused P28 up + mix + router slot)
//   [P29-W5] MAGNETO_Q4_HC_DOWN_P29W5   : k_hc_down_x_i8_wide_p29w5 (Class X down, T = 5..16; modes 1 / 2)
//   [P29W5]  MAGNETO_Q4_GDN_MT_P29W5    : k_q4_gdn_ab_mt_step_p29w5 (launch_gdn_ab_mt_step_p18)
// property tests (gfx1201): knob / override round trips and 0-bit-diff + rows_exact parity vs the kernels they replace.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `Rng`, `rand_bf16`, `uni_bf16`, `BatchDev`,
// `make_batch`, `check_bits`, `CHECK`, `CHECK_OK`, `g_failures`, `HipGraphExec`). It closes / reopens that anonymous namespace to include
// headers and forward-declare device-library hooks (verbatim signatures), and keeps every helper in its own namespace `p29w5_test`, so
// it is order-independent w.r.t. the other .inc files. Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29w5_mhc_gdn.inc"        // after the last test_p29w*.inc include, before the closing `} // namespace`
//     CHECK(qwen4_p29w5_mhc_gdn_gpu_test());   // at the end of main(), after the last p29w* suite
//
// All three knobs default ON and are 0-bit-diff. With their override at -1 they yield to an explicitly pinned legacy override of their
// slot (P29W3 router / P21, P29W2, P29W3, P22 down / P29W3 GDN), so the earlier suites keep their exact routes and need no new pins.
// Every override this file touches is pinned per run and reset to -1 by an RAII Guard. Asserts:
//   KNOBS.  router / gdn: override 0 / 1 / 7 (-> 1) / -5 (-> -1) + getters, env default ON unless exactly "0"; down: 0 / 1 / 2 / 7 (-> 1)
//           / -5 (-> -1), env mode (unset -> 1, "0" -> 0, "2" -> 2, else 1); counter resets; the constexpr down geometry and the LDS
//           budget constants (router 16,384 B, GDN 12,416 B at kMaxT = 8).
//   DOWN.   production Class X SIMT decode pins (P22 / P21 / P29W2 / P29W3 / P24 pinned 0, P18 on, W10 on, W12 / W15 off, MT8 off), two
//           weight sets (random; adversarial spiked rows) x an h pool with edge rows (zero, BF16 subnormals, |h| ~ 1e4, all-negative,
//           +-3e4 outliers):
//           (a) mode 1 / mode 2 vs mode 0 for T = 5, 6, 7, 8, 9, 12, 16 through launch_hc_norm_w32_x + launch_hc_read_from_hn (inj),
//               launch_hc_read (inj non-null) and launch_hc_mixer (inj null): x, inj, dws 0-bit-diff; P29W5 counter == 3 (0 at mode 0);
//               the P18 slot counter == 3 at T = 5..8 for every mode, 0 at T = 9..16;
//           (b) rows_exact: every row of a T = 16 call (mode 1) and of a T = 12 call (mode 2) == the T = 1 call of that row;
//           (c) precedence: override -1 with the legacy pins -> yield (counter 0, same bits); override -1 with the four legacy overrides
//               at -1 -> the env mode; P29W3 = 1 + P29W5 = 1 at T = 8 -> P29W3 runs (P29W5 0); T = 1..4 never reach P29W5;
//           (d) HipGraph: norm + read_from_hn captured at T = 12 with mode 1 (counter +1 at capture), 3 replays on new rows == eager
//               mode 0, counter unchanged by replays.
//   ROUTER. fused P28 slot (launch_q4_hc_norm_down_router_shared_p28, legacy SIMT pins, MAGNETO_Q4_HC_ROUTER_FUSE_P28 = 1, P29W3 router
//           pinned 0): (a) P29W5 1 vs 0 for T = 1, 2, 4, 8, 12, 16 x topk {1, 4, 8} x sg {null, non-null} x dedup {off (d_counts ==
//           nullptr), tile 4 / 8 / 16} x renorm, router weights alternating {random, 8 identical rows (exact logit ties)}, a zero h
//           row (all-tie logits: the hand-off flag word of s_lg is overwritten by +0.0f) inside most windows: x, inj, logits, ids,
//           weights, sg, dedup flag and the WHOLE MoE workspace image (counts / off / toff / sorted + untouched bytes) 0-bit-diff,
//           tickets 0, counters (P29W5 1 / 0, P28 fused 1 both);
//           (b) the write_read / read_from_hn routes at T = 1, 5, 8, 16, and P29W5 down (mode 1) + router both on vs both off;
//           (c) rows_exact: P29W5 T = 16 row t == P29W5 T = 1 on row t;
//           (d) precedence: P29W3 = 1 keeps P29W3; P29W5 at -1 with P29W3 pinned -> P28; P29W5 at -1, P29W3 at -1 -> env default;
//           (e) HipGraph: T = 8 dedup + sg captured once with P29W5 = 1, 3 replays == eager P28, counters unchanged by replays.
//   GDN.    launch_gdn_ab_mt_step_p18 (P18 knob on, fuse_conv_mt on, STEP_W12 on, P29W3 pinned 0, P29 preq off unless stated):
//           (a) P29W5 1 vs 0 for (nk, nv) in {(8, 16), (16, 32), (16, 16)}, one sequence of T = 1, 2, 4, 8, 12, 16 x record modes
//               (cold, out-of-place, in-place last token, verify, in-place token 0, no writes): o (poisoned), the WHOLE conv record
//               buffer and the WHOLE S record buffer bitwise (exact FP32 parity == 0-bit-diff); B = 2 / 4 batched cu_seqlens with mixed
//               lengths / modes; non-vec8 (qkv_raw 8 B misaligned); a valid Q4GdnPreqOut with P29 off (P29W5 + unfused w14: dense ws
//               bitwise) and with P29 on + ticket (the fused P29 kernel keeps the slot: P29W5 counter 0);
//           (b) rows_exact: a T = L verify-layout call (token t writes record t + 1) == L chained T = 1 calls (record t -> t + 1): o rows,
//               conv records, S records, for L = 2, 8, 12, 16;
//           (c) precedence: P29W5 at -1 with P29W3 pinned 0 -> P18 (counter 0); P29W3 = 1 at T = 4 (fits) -> P29W3 (P29W5 0);
//           (d) HipGraph: a P29W5 launch over B = 2 (in-place + verify) captured once, records re-uploaded, 3 replays == eager knob 0.
// Not covered here (needs tatooine): rocprofv3 timings and the ISA VGPR / LDS / PRIV / VSP / SSP / global_inv audit of the three kernels.

} // namespace

#include <algorithm>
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

#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"

namespace magneto::qwen4 {
// Legacy mHC decode hooks (defined in qwen4_mhc.hip; forward-declared verbatim, like test_p29w3_mhc_fast.inc).
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_dec_w12_override_for_test(int mode);
void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {
namespace p29w5_test {

namespace mq = ::magneto::qwen4;

constexpr size_t   kMN     = size_t(kQ4HcCount) * kQ4Hidden;  // 8192
constexpr size_t   kMH     = kQ4Hidden;                       // 2048
constexpr size_t   kMHC    = kQ4HcCount;                      // 4
constexpr size_t   kMLR    = kQ4HcLowrank;                    // 256
constexpr uint32_t kPool   = 24u;                             // h pool rows
constexpr uint32_t kRtE    = 256u;                            // router experts
constexpr uint32_t kRtK    = 2048u;                           // router K (hidden)
constexpr uint32_t kRtMaxT = 16u;
constexpr uint32_t kTicketWords = 64u;                        // GDN P29 preq tickets

static_assert(mq::kQ4HcRouterP29w5LdsBytes == 16384u, "P29W5 router: exactly 16 KiB of LDS");
static_assert(mq::q4_gdn_mt_p29w5_lds_bytes(8u) == 12416u && mq::q4_gdn_mt_p29w5_lds_bytes(8u) <= mq::kQ4GdnMtP29w5LdsBudget,
              "P29W5 GDN: kMaxT = 8 within 16 KiB");
static_assert(mq::kQ4HcDownP29w5Rows == 4u && mq::kQ4HcDownP29w5Mode1Tg == 16u && mq::kQ4HcDownP29w5Mode2Tg == 8u,
              "P29W5 down: 4 rows / WG, 16 / 8-token groups");
static_assert(mq::q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 16u, 1u) && mq::q4_hc_down_p29w5_geometry_ok(4u, 256u, false, 9u, 2u) &&
                  mq::q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 5u, 2u),
              "production geometry fits both modes");
static_assert(!mq::q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 4u, 1u) && !mq::q4_hc_down_p29w5_geometry_ok(4u, 256u, true, 17u, 1u) &&
                  !mq::q4_hc_down_p29w5_geometry_ok(4u, 254u, false, 8u, 1u) && !mq::q4_hc_down_p29w5_geometry_ok(4u, 252u, true, 16u, 1u),
              "T outside 5..16, lowrank % 4 != 0 and too few W_down WGs for the folded W_inj units fall back");

void reset_all() {
    mq::qwen4_hc_set_router_p29w5_override_for_test(-1);
    mq::qwen4_hc_set_down_p29w5_override_for_test(-1);
    mq::qwen4_gdn_set_mt_p29w5_override_for_test(-1);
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
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(-1);
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(-1);
    mq::gdn_set_ab_mt_p18_override_for_test(-1);
    mq::gdn_set_fuse_conv_mt_override_for_test(-1);
    mq::gdn_set_step_w12_override_for_test(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

bool env_is(const char* name, const char* value) {
    const char* e = std::getenv(name);
    return e != nullptr && std::string_view(e) == value;
}

bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

bool env_opt_in(const char* name) {
    return env_set(name) && !env_is(name, "0");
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

const char* yn(bool b) { return b ? "1" : "0"; }

// Production Class X SIMT decode pins (every opt-in experimental path off; W10 on, W12 / W15 off; MT8 = 0 so hc_collapse at T >= 2 runs
// the standalone norm + launch_down_x_i8: T = 5..8 reach the P18 slot, T = 9..16 the P22 / wide_vec16<4u> slot). legacy_pinned: the
// four slot overrides P21 / P29W2 / P29W3 / P22 are pinned to 0 (the P29W5 yield rule then needs an explicit P29W5 override); else -1.
void pin_decode(int p29w5, bool legacy_pinned, int p29w3_down = 0) {
    const int lp = legacy_pinned ? 0 : -1;
    mq::set_mhc_dec_i8_p24_override(0);
    mq::set_dec_mhc_p2p_p23_override(0);
    mq::set_mhc_dec_fast_p22_override(lp);
    mq::set_mhc_dec_occ_p21_override(lp);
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
    mq::q4_set_hc_down_p18_override_for_test(1);
    mq::q4_set_hc_up_p18_override_for_test(0);
    mq::set_hc_down_p29w2_override(lp);
    mq::qwen4_hc_set_down_p29w3_override_for_test(legacy_pinned ? p29w3_down : -1);
    mq::qwen4_hc_set_down_p29w5_override_for_test(p29w5);
}

// ================================================================================================================ weights / pool
struct MhcBufs {
    DeviceBuffer nw, wd, wu, wi, wd_i8, wd_s, wu_i8, wu_s;
    HcWeights    hw;
};

// adversarial: every 7th W_down row and W_inj row 1 carry a 64x spike, every 5th W_down row is sign-alternating constant magnitude.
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
    // router
    mq::qwen4_hc_set_router_p29w5_override_for_test(0);
    ok = ok && !mq::qwen4_hc_router_p29w5_enabled() && mq::qwen4_hc_get_router_p29w5_override_for_test() == 0;
    mq::qwen4_hc_set_router_p29w5_override_for_test(1);
    ok = ok && mq::qwen4_hc_router_p29w5_enabled() && mq::qwen4_hc_get_router_p29w5_override_for_test() == 1;
    mq::qwen4_hc_set_router_p29w5_override_for_test(7);
    ok = ok && mq::qwen4_hc_router_p29w5_enabled() && mq::qwen4_hc_get_router_p29w5_override_for_test() == 1;
    mq::qwen4_hc_set_router_p29w5_override_for_test(-5);
    ok = ok && mq::qwen4_hc_get_router_p29w5_override_for_test() == -1 &&
         mq::qwen4_hc_router_p29w5_enabled() == env_opt_in("MAGNETO_Q4_HC_ROUTER_P29W5");
    mq::qwen4_hc_reset_router_p29w5_launches_for_test();
    ok = ok && mq::qwen4_hc_router_p29w5_launches_for_test() == 0u;
    const bool ok_router = ok;

    // down (modes 0 / 1 / 2)
    mq::qwen4_hc_set_down_p29w5_override_for_test(0);
    ok = ok && mq::qwen4_hc_down_p29w5_mode() == 0u && !mq::qwen4_hc_down_p29w5_enabled() &&
         mq::qwen4_hc_get_down_p29w5_override_for_test() == 0;
    mq::qwen4_hc_set_down_p29w5_override_for_test(1);
    ok = ok && mq::qwen4_hc_down_p29w5_mode() == 1u && mq::qwen4_hc_down_p29w5_enabled() &&
         mq::qwen4_hc_get_down_p29w5_override_for_test() == 1;
    mq::qwen4_hc_set_down_p29w5_override_for_test(2);
    ok = ok && mq::qwen4_hc_down_p29w5_mode() == 2u && mq::qwen4_hc_down_p29w5_enabled() &&
         mq::qwen4_hc_get_down_p29w5_override_for_test() == 2;
    mq::qwen4_hc_set_down_p29w5_override_for_test(7);
    ok = ok && mq::qwen4_hc_down_p29w5_mode() == 1u && mq::qwen4_hc_get_down_p29w5_override_for_test() == 1;
    mq::qwen4_hc_set_down_p29w5_override_for_test(-5);
    {
        const uint32_t want = !env_opt_in("MAGNETO_Q4_HC_DOWN_P29W5")
                                  ? 0u
                                  : (env_is("MAGNETO_Q4_HC_DOWN_P29W5", "2") ? 2u : 1u);
        ok = ok && mq::qwen4_hc_get_down_p29w5_override_for_test() == -1 && mq::qwen4_hc_down_p29w5_mode() == want &&
             mq::qwen4_hc_down_p29w5_enabled() == (want != 0u);
    }
    mq::qwen4_hc_reset_down_p29w5_launches_for_test();
    ok = ok && mq::qwen4_hc_down_p29w5_launches_for_test() == 0u;
    const bool ok_down = ok;

    // gdn
    mq::qwen4_gdn_set_mt_p29w5_override_for_test(0);
    ok = ok && !mq::qwen4_gdn_mt_p29w5_enabled() && mq::qwen4_gdn_get_mt_p29w5_override_for_test() == 0;
    mq::qwen4_gdn_set_mt_p29w5_override_for_test(1);
    ok = ok && mq::qwen4_gdn_mt_p29w5_enabled() && mq::qwen4_gdn_get_mt_p29w5_override_for_test() == 1;
    mq::qwen4_gdn_set_mt_p29w5_override_for_test(7);
    ok = ok && mq::qwen4_gdn_mt_p29w5_enabled() && mq::qwen4_gdn_get_mt_p29w5_override_for_test() == 1;
    mq::qwen4_gdn_set_mt_p29w5_override_for_test(-5);
    ok = ok && mq::qwen4_gdn_get_mt_p29w5_override_for_test() == -1 &&
         mq::qwen4_gdn_mt_p29w5_enabled() == env_opt_in("MAGNETO_Q4_GDN_MT_P29W5");
    mq::qwen4_gdn_reset_mt_p29w5_launches_for_test();
    ok = ok && mq::qwen4_gdn_mt_p29w5_launches_for_test() == 0u;
    CHECK(ok);
    std::printf("  [p29w5] KNOBS (ROUTER %s / DOWN 0-1-2 %s / GDN %s: override round trips, getters, env defaults, counter resets, "
                "constexpr geometry + LDS budgets): %s\n",
                yn(ok_router), yn(ok_down), yn(ok), ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================================ 2. DOWN
struct DownOut {
    std::vector<uint16_t> xh, xr, xm;  // x of read_from_hn / read / mixer
    std::vector<float>    injh, injr;  // inj of read_from_hn / read
    std::vector<float>    dwsh, dwsr, dwsm;
    uint64_t              p29w5 = 0, p29w3 = 0, p18 = 0;
};

bool same_down(const DownOut& a, const DownOut& b) {
    return same_vec(a.xh, b.xh) && same_vec(a.xr, b.xr) && same_vec(a.xm, b.xm) && same_vec(a.injh, b.injh) &&
           same_vec(a.injr, b.injr) && same_vec(a.dwsh, b.dwsh) && same_vec(a.dwsr, b.dwsr) && same_vec(a.dwsm, b.dwsm);
}

// Rows [row0, row0 + T) of the pool through (1) launch_hc_norm_w32_x + launch_hc_read_from_hn (inj), (2) launch_hc_read (inj),
// (3) launch_hc_mixer (inj null). Outputs are 0xFF-poisoned before every route. Counters are the totals of the 3 calls. The pins
// (pin_decode) must be set by the caller.
DownOut run_down_pinned(const HcWeights& hw, const std::vector<uint16_t>& pool, uint32_t row0, uint32_t T) {
    mq::qwen4_hc_reset_down_p29w5_launches_for_test();
    mq::qwen4_hc_reset_down_p29w3_launches_for_test();
    mq::q4_hc_p18_reset_launches_for_test();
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
    poison();
    CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, dh.view(), ws.view(), T, kQ4RmsEps));
    CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), T));
    sync();
    o.xh   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.injh = dl<float>(dinj.view(), size_t(T) * kMHC);
    o.dwsh = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    poison();
    CHECK_OK(launch_hc_read(*gpu.st, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
    sync();
    o.xr   = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.injr = dl<float>(dinj.view(), size_t(T) * kMHC);
    o.dwsr = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    poison();
    CHECK_OK(launch_hc_mixer(*gpu.st, hw, dh.view(), dx.view(), ws.view(), T, kQ4RmsEps));
    sync();
    o.xm    = dl<uint16_t>(dx.view(), size_t(T) * kMH);
    o.dwsm  = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
    o.p29w5 = mq::qwen4_hc_down_p29w5_launches_for_test();
    o.p29w3 = mq::qwen4_hc_down_p29w3_launches_for_test();
    o.p18   = mq::q4_hc_down_p18_launches_for_test();
    return o;
}

DownOut run_down(const HcWeights& hw, const std::vector<uint16_t>& pool, uint32_t row0, uint32_t T, int p29w5) {
    pin_decode(p29w5, /*legacy_pinned=*/true);
    return run_down_pinned(hw, pool, row0, T);
}

bool rows_match_down(const DownOut& one, size_t r1, const DownOut& full, size_t r) {
    return same_rows(one.xh, r1, full.xh, r, kMH) && same_rows(one.xr, r1, full.xr, r, kMH) && same_rows(one.xm, r1, full.xm, r, kMH) &&
           same_rows(one.injh, r1, full.injh, r, kMHC) && same_rows(one.injr, r1, full.injr, r, kMHC) &&
           same_rows(one.dwsh, r1, full.dwsh, r, kMLR) && same_rows(one.dwsr, r1, full.dwsr, r, kMLR) &&
           same_rows(one.dwsm, r1, full.dwsm, r, kMLR);
}

bool down_test(Rng& rg) {
    const std::vector<uint16_t> pool   = make_pool(rg);
    bool                        all_ok = true;
    for (const bool adversarial : {false, true}) {
        MhcBufs mb;
        make_weights(rg, adversarial, mb);
        const char* tag = adversarial ? "adversarial" : "random";

        // (a) modes 1 / 2 vs mode 0 (row0 alternates so the windows cover the zero / subnormal / large / negative / outlier rows)
        for (const uint32_t T : {5u, 6u, 7u, 8u, 9u, 12u, 16u}) {
            const uint32_t row0   = (T % 2u == 0u) ? 3u : 0u;
            const DownOut  ref    = run_down(mb.hw, pool, row0, T, 0);
            const uint64_t slot18 = (T <= 8u) ? 3u : 0u;
            bool           ok     = ref.p29w5 == 0u && ref.p18 == slot18;
            for (const int mode : {1, 2}) {
                const DownOut got  = run_down(mb.hw, pool, row0, T, mode);
                const bool    bits = same_down(got, ref);
                const bool    cnt  = got.p29w5 == 3u && got.p18 == slot18 && got.p29w3 == 0u;
                if (!bits || !cnt) {
                    std::fprintf(stderr, "  FAIL p29w5 down %s T=%u mode %d: bits=%s p29w5=%llu p18=%llu (want 3 / %llu)\n", tag, T,
                                 mode, yn(bits), static_cast<unsigned long long>(got.p29w5),
                                 static_cast<unsigned long long>(got.p18), static_cast<unsigned long long>(slot18));
                }
                ok = ok && bits && cnt;
            }
            CHECK(ok);
            all_ok = all_ok && ok;
        }

        // (b) rows_exact: mode 1 T = 16 rows / mode 2 T = 12 rows == the T = 1 call of that row
        for (const int mode : {1, 2}) {
            const uint32_t T     = (mode == 1) ? 16u : 12u;
            const uint32_t row0  = (mode == 1) ? 0u : 4u;
            const DownOut  full  = run_down(mb.hw, pool, row0, T, mode);
            bool           ok    = full.p29w5 == 3u;
            for (uint32_t r = 0u; r < T; ++r) {
                const DownOut one = run_down(mb.hw, pool, row0 + r, 1u, mode);
                ok                = ok && one.p29w5 == 0u && rows_match_down(one, 0u, full, r);
            }
            if (!ok) std::fprintf(stderr, "  FAIL p29w5 down %s rows_exact mode %d (T = %u rows vs T = 1)\n", tag, mode, T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }
    }

    // (c) precedence (random weights)
    {
        MhcBufs mb;
        make_weights(rg, false, mb);
        const DownOut ref8  = run_down(mb.hw, pool, 2u, 8u, 0);
        const DownOut ref12 = run_down(mb.hw, pool, 2u, 12u, 0);
        // override -1 + pinned legacy overrides -> yield
        pin_decode(-1, true);
        const DownOut y8  = run_down_pinned(mb.hw, pool, 2u, 8u);
        pin_decode(-1, true);
        const DownOut y12 = run_down_pinned(mb.hw, pool, 2u, 12u);
        const bool    ok_yield = y8.p29w5 == 0u && y12.p29w5 == 0u && same_down(y8, ref8) && same_down(y12, ref12);
        // override -1, the four legacy slot overrides at -1 -> the env mode (only asserted when no legacy slot env is set)
        bool ok_env = true;
        if (!env_set("MAGNETO_Q4_MHC_DEC_OCC_P21") && !env_set("MAGNETO_Q4_HC_DOWN_P29W2") && !env_set("MAGNETO_Q4_HC_DOWN_P29W3") &&
            !env_set("MAGNETO_Q4_MHC_DEC_FAST_P22")) {
            mq::qwen4_hc_set_down_p29w5_override_for_test(-1);
            const uint64_t want = mq::qwen4_hc_down_p29w5_mode() != 0u ? 3u : 0u;
            pin_decode(-1, false);
            const DownOut e8  = run_down_pinned(mb.hw, pool, 2u, 8u);
            pin_decode(-1, false);
            const DownOut e12 = run_down_pinned(mb.hw, pool, 2u, 12u);
            ok_env = e8.p29w5 == want && e12.p29w5 == want && same_down(e8, ref8) && same_down(e12, ref12);
        }
        // an enabled P29W3 down keeps the T = 5..8 slot even with P29W5 forced on
        pin_decode(1, true, /*p29w3_down=*/1);
        const DownOut w3 = run_down_pinned(mb.hw, pool, 2u, 8u);
        const bool    ok_w3 = w3.p29w5 == 0u && w3.p29w3 == 3u && same_down(w3, ref8);
        // T = 1..4 never reach P29W5
        bool ok_small = true;
        for (uint32_t T = 1u; T <= 4u; ++T) {
            const DownOut s0 = run_down(mb.hw, pool, 1u, T, 0);
            const DownOut s1 = run_down(mb.hw, pool, 1u, T, 1);
            ok_small         = ok_small && s1.p29w5 == 0u && same_down(s0, s1);
        }
        const bool ok = ok_yield && ok_env && ok_w3 && ok_small;
        if (!ok) {
            std::fprintf(stderr, "  FAIL p29w5 down precedence: yield=%s env=%s p29w3=%s T<=4=%s\n", yn(ok_yield), yn(ok_env),
                         yn(ok_w3), yn(ok_small));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (d) HipGraph: norm + read_from_hn captured with mode 1 at T = 12, 3 replays on new rows == eager mode 0
    {
        MhcBufs mb;
        make_weights(rg, false, mb);
        constexpr uint32_t T        = 12u;
        const uint64_t     wsb      = hc_write_read_workspace_bytes(T);
        const uint64_t     hn_bytes = q4_align256(uint64_t(T) * kMN * 4u);
        DeviceBuffer       dh       = dalloc(uint64_t(T) * kMN * 2u, false);
        DeviceBuffer       ws       = dalloc(wsb, false);
        DeviceBuffer       dx       = dalloc(uint64_t(T) * kMH * 2u, false);
        DeviceBuffer       dinj     = dalloc(uint64_t(T) * kMHC * 4u, false);
        pin_decode(1, true);
        mq::qwen4_hc_reset_down_p29w5_launches_for_test();
        upload_bytes(dh.view(), pool.data(), uint64_t(T) * kMN * 2u);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, mb.hw, dh.view(), ws.view(), T, kQ4RmsEps));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, mb.hw, dx.view(), dinj.view(), ws.view(), T));
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = exec != nullptr && exec->valid() && mq::qwen4_hc_down_p29w5_launches_for_test() == 1u;
        for (uint32_t rep = 0u; rep < 3u && exec != nullptr && exec->valid(); ++rep) {
            const uint32_t row0 = 1u + 5u * rep;  // row0 + T <= kPool
            upload_bytes(dh.view(), pool.data() + size_t(row0) * kMN, uint64_t(T) * kMN * 2u);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kMH * 2u));
            CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kMHC * 4u));
            mq::qwen4_hc_reset_down_p29w5_launches_for_test();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            const bool no_count = mq::qwen4_hc_down_p29w5_launches_for_test() == 0u;  // replays never count
            const auto gx       = dl<uint16_t>(dx.view(), size_t(T) * kMH);
            const auto ginj     = dl<float>(dinj.view(), size_t(T) * kMHC);
            const auto gdws     = dl<float>(ws.view(hn_bytes, uint64_t(T) * kMLR * 4u), size_t(T) * kMLR);
            const DownOut e     = run_down(mb.hw, pool, row0, T, 0);  // eager mode 0 (the graph keeps its capture choice)
            const bool same = no_count && same_vec(gx, e.xh) && same_vec(ginj, e.injh) && same_vec(gdws, e.dwsh) && e.p29w5 == 0u;
            if (!same) std::fprintf(stderr, "  FAIL p29w5 down graph replay %u != eager mode 0\n", rep);
            ok = ok && same;
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29w5] DOWN (read_from_hn / read / mixer: T = 5..16 modes 1 / 2 == mode 0, random + adversarial weights, rows_exact, "
                "yield / env / P29W3 precedence, T <= 4 untouched, HipGraph capture + 3 replays): %s\n",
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
    uint32_t tile   = 0u;  // 0 = no dedup (d_counts == nullptr), else 4 / 8 / 16
    bool     ties   = false;
    int      kind   = 0;   // 0 = launch_q4_hc_norm_down_router_shared_p28 (read), 1 = Scope + write_read, 2 = norm + Scope + read_from_hn
    uint32_t row0   = 0u;  // pool window start
};

struct RtOut {
    bool                  fused = false, done = false;
    uint32_t              ticket = 0xFFFFFFFFu;
    uint64_t              p29w5 = 0, p29w3 = 0, fused_cnt = 0, standalone_cnt = 0, down_p29w5 = 0;
    std::vector<uint16_t> x, h;
    std::vector<float>    inj, lg, wts, sg;
    std::vector<int32_t>  ids;
    std::vector<uint8_t>  moe;
};

struct RtEnv {
    MhcBufs               mb;
    DeviceBuffer          wr, wr_ties, gi, p28ws, moe;
    DeviceBuffer          h, x, inj, y, ws, lg, ids, wts, sg;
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

// Pins of the fused-slot runs: production legacy SIMT Class X pins (+ the P29W5 down mode d_mode), P28 fuse on, P29W3 router r_p29w3,
// P29W5 router r_p29w5.
void pin_router(int r_p29w5, int d_mode, int r_p29w3 = 0) {
    pin_decode(d_mode, true);
    mq::set_hc_router_fuse_p28_override(1);
    mq::qwen4_hc_set_router_p29w3_override_for_test(r_p29w3);
    mq::qwen4_hc_set_router_p29w5_override_for_test(r_p29w5);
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

// Upload the window (h, inj, y), poison every output.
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

// One eager run with the pins already set by the caller.
RtOut run_rt_pinned(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool) {
    rt_prepare(e, c, pool);
    mq::qwen4_hc_reset_router_p29w5_launches_for_test();
    mq::qwen4_hc_reset_router_p29w3_launches_for_test();
    mq::qwen4_hc_reset_down_p29w5_launches_for_test();
    mq::reset_hc_router_fuse_p28_launches();
    bool fused = false, done = false;
    rt_enqueue(e, c, &fused, &done);
    sync();
    RtOut o          = rt_collect(e, c);
    o.down_p29w5     = mq::qwen4_hc_down_p29w5_launches_for_test();
    o.fused          = fused;
    o.done           = done;
    o.p29w5          = mq::qwen4_hc_router_p29w5_launches_for_test();
    o.p29w3          = mq::qwen4_hc_router_p29w3_launches_for_test();
    o.fused_cnt      = mq::get_hc_router_fuse_p28_fused_launches();
    o.standalone_cnt = mq::get_hc_router_fuse_p28_launches();
    return o;
}

RtOut run_rt(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool, int r_p29w5, int d_mode) {
    pin_router(r_p29w5, d_mode);
    return run_rt_pinned(e, c, pool);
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

// One P29W5 1 vs 0 comparison of the router (down mode d_mode on the P29W5 side when both_down, 0 on the reference side).
bool rt_compare(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool, bool both_down) {
    const RtOut off          = run_rt(e, c, pool, 0, 0);
    const RtOut on           = run_rt(e, c, pool, 1, both_down ? 1 : 0);
    const bool  dedup_expect = c.tile != 0u && c.T >= 2u;
    const bool  bits         = same_rt(on, off);
    const bool  cnt = on.fused && off.fused && on.p29w5 == 1u && off.p29w5 == 0u && on.p29w3 == 0u && off.p29w3 == 0u &&
                     on.fused_cnt == 1u && off.fused_cnt == 1u && on.standalone_cnt == 0u && off.standalone_cnt == 0u &&
                     on.done == dedup_expect;
    const bool     tick      = on.ticket == 0u && off.ticket == 0u;
    // +down: every route runs ONE launch_down_x_i8, which reaches a P29W5 slot exactly at T = 5..16
    const uint64_t down_want = (both_down && c.T >= 5u) ? 1u : 0u;
    const bool     down      = on.down_p29w5 == down_want && off.down_p29w5 == 0u;
    const bool     ok        = bits && cnt && tick && down;
    if (!ok) {
        std::fprintf(stderr, "  FAIL p29w5 router %s%s: bits=%s counters=%s tickets=%s down=%s (fused %d/%d done %d/%d)\n",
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

    // (a) kind 0: T x topk x sg x dedup x renorm; ties alternate; most windows contain a zero row (0 or 13)
    size_t n_cases = 0;
    bool   ok_a    = true;
    for (const uint32_t T : {1u, 2u, 4u, 8u, 12u, 16u}) {
        for (const uint32_t topk : {1u, 4u, 8u}) {
            for (const bool sg : {false, true}) {
                for (const bool dedup : {false, true}) {
                    RtCfg c;
                    c.kind   = 0;
                    c.T      = T;
                    c.topk   = topk;
                    c.renorm = (ci % 2u) == 0u;
                    c.sg     = sg;
                    c.tile   = dedup ? (4u << (ci % 3u)) : 0u;  // 4 / 8 / 16
                    c.ties   = (ci % 2u) == 1u;
                    c.row0   = (T <= 13u && (ci % 3u) != 2u) ? (13u - (T - 1u) / 2u) : 0u;  // zero row 13 or 0 inside
                    ++ci;
                    ok_a = rt_compare(e, c, pool, false) && ok_a;
                    ++n_cases;
                }
            }
        }
    }
    std::printf("  [p29w5] ROUTER (a) fused P29W5 == P28 (read route): %zu cases: %s\n", n_cases, ok_a ? "PASS" : "FAIL");
    all_ok = all_ok && ok_a;

    // (b) the other two Class X routes, and the P29W5 down (mode 1) + router both on vs both off
    {
        bool ok = true;
        for (const int kind : {1, 2}) {
            for (const uint32_t T : {1u, 5u, 8u, 16u}) {
                RtCfg c;
                c.kind = kind;
                c.T    = T;
                c.tile = (T >= 2u) ? 8u : 0u;
                c.ties = (T % 2u) == 0u;
                c.row0 = 0u;
                ok     = rt_compare(e, c, pool, false) && ok;
                ok     = rt_compare(e, c, pool, true) && ok;
            }
        }
        for (const uint32_t T : {5u, 12u, 16u}) {
            RtCfg c;
            c.kind = 0;
            c.T    = T;
            c.tile = 16u;
            c.row0 = 1u;
            ok     = rt_compare(e, c, pool, true) && ok;
        }
        std::printf("  [p29w5] ROUTER (b) write_read / read_from_hn routes (+ P29W5 down mode 1): %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (c) rows_exact: P29W5 T = 16 row t == P29W5 T = 1 on row t
    {
        RtCfg c;
        c.kind           = 0;
        c.T              = kRtMaxT;
        c.ties           = true;
        c.row0           = 0u;
        const RtOut full = run_rt(e, c, pool, 1, 1);
        bool        ok   = full.fused && full.p29w5 == 1u;
        for (uint32_t t = 0u; t < kRtMaxT; ++t) {
            RtCfg c1        = c;
            c1.T            = 1u;
            c1.row0         = t;
            const RtOut one = run_rt(e, c1, pool, 1, 1);
            ok = ok && one.fused && one.p29w5 == 1u && same_rows(one.x, 0u, full.x, t, kRtK) &&
                 same_rows(one.inj, 0u, full.inj, t, kMHC) && same_rows(one.lg, 0u, full.lg, t, kRtE) &&
                 same_rows(one.ids, 0u, full.ids, t, c.topk) && same_rows(one.wts, 0u, full.wts, t, c.topk) &&
                 same_rows(one.sg, 0u, full.sg, t, 1u);
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29w5 router rows_exact (T = 16 rows vs T = 1)\n");
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (d) precedence
    {
        RtCfg c;
        c.kind = 0;
        c.T    = 8u;
        c.tile = 8u;
        c.row0 = 2u;
        const RtOut ref = run_rt(e, c, pool, 0, 0);
        // P29W3 = 1 keeps its kernel even with P29W5 forced on
        pin_router(1, 0, /*r_p29w3=*/1);
        const RtOut w3    = run_rt_pinned(e, c, pool);
        const bool  ok_w3 = w3.p29w3 == 1u && w3.p29w5 == 0u && w3.fused_cnt == 1u && same_rt(w3, ref) && w3.ticket == 0u;
        // P29W5 at -1 with the P29W3 router override pinned (0) -> yield to P28
        pin_router(-1, 0, 0);
        const RtOut y    = run_rt_pinned(e, c, pool);
        const bool  ok_y = y.p29w5 == 0u && y.p29w3 == 0u && same_rt(y, ref) && y.ticket == 0u;
        // P29W5 at -1, P29W3 at -1 -> the env default (asserted only when the P29W3 env does not enable P29W3)
        bool ok_env = true;
        if (!env_is("MAGNETO_Q4_HC_ROUTER_P29W3", "1")) {
            pin_router(-1, 0, -1);
            const RtOut   d    = run_rt_pinned(e, c, pool);
            const uint64_t want = env_opt_in("MAGNETO_Q4_HC_ROUTER_P29W5") ? 1u : 0u;
            ok_env = d.p29w5 == want && same_rt(d, ref) && d.ticket == 0u;
        }
        // not fused (P28 knob 0): the standalone router runs, P29W5 counter 0
        pin_router(1, 0);
        mq::set_hc_router_fuse_p28_override(0);
        const RtOut nf    = run_rt_pinned(e, c, pool);
        const bool  ok_nf = !nf.fused && nf.p29w5 == 0u && nf.standalone_cnt == 1u && nf.ticket == 0u;
        const bool  ok    = ok_w3 && ok_y && ok_env && ok_nf;
        if (!ok) {
            std::fprintf(stderr, "  FAIL p29w5 router precedence: P29W3=%s yield=%s env=%s not-fused=%s\n", yn(ok_w3), yn(ok_y),
                         yn(ok_env), yn(ok_nf));
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (e) HipGraph: T = 8, dedup tile 8 + sg, captured once with P29W5 = 1; 3 replays with fresh h / restored inj + MoE image
    {
        RtCfg c;
        c.kind = 0;
        c.T    = 8u;
        c.tile = 8u;
        c.ties = true;
        c.row0 = 0u;
        pin_router(1, 1);
        rt_prepare(e, c, pool);
        mq::qwen4_hc_reset_router_p29w5_launches_for_test();
        mq::reset_hc_router_fuse_p28_launches();
        std::unique_ptr<HipGraphExec> exec;
        bool                          fu = false, dd = false;
        CHECK_OK(gpu.st->begin_capture());
        rt_enqueue(e, c, &fu, &dd);
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = fu && dd && exec != nullptr && exec->valid() && mq::qwen4_hc_router_p29w5_launches_for_test() == 1u &&
                  mq::get_hc_router_fuse_p28_fused_launches() == 1u;
        for (uint32_t rep = 0u; rep < 3u && exec != nullptr && exec->valid(); ++rep) {
            RtCfg cr = c;
            cr.row0  = 3u + 4u * rep;  // the graph reads e.h etc. at fixed addresses: re-prepare the window there
            pin_router(1, 1);
            rt_prepare(e, cr, pool);
            mq::qwen4_hc_reset_router_p29w5_launches_for_test();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            RtOut g          = rt_collect(e, cr);
            g.fused          = true;
            g.done           = true;
            const bool nocnt = mq::qwen4_hc_router_p29w5_launches_for_test() == 0u;  // replays never count
            const RtOut ref  = run_rt(e, cr, pool, 0, 0);                            // eager P28 (P29W5 router + down off)
            const bool  same = nocnt && g.ticket == 0u && same_rt(g, ref);
            if (!same) std::fprintf(stderr, "  FAIL p29w5 router graph replay %u != eager P28\n", rep);
            ok = ok && same;
        }
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  [p29w5] ROUTER (fused P29W5 == P28: T = 1..16 x topk x sg x dedup x renorm x ties, 3 routes, rows_exact, P29W3 / "
                "yield / env / not-fused precedence, HipGraph capture + 3 replays): %s\n",
                all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ================================================================================================================ 4. GDN
// FP16 RNE encoder for test data (|v| within the normal range).
uint16_t f2h_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    const uint32_t m   = (u & 0x7FFFFFu) >> 13;
    const uint32_t rem = u & 0x1FFFu;
    uint32_t       h   = (static_cast<uint32_t>(e) << 10) | m;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(s | h);
}

// Record modes of one sequence (fresh record ids are allocated per case, so sequences never share records).
enum GMode : int {
    kCold       = 0,  // rin = -1, every token writes a fresh record
    kOutOfPlace = 1,  // rin = fresh, only the last token writes (another fresh record)
    kInPlace    = 2,  // rin = fresh, even intermediate tokens write fresh records, odd ones -1, the LAST token writes rin
    kVerify     = 3,  // rin = fresh, every token writes a fresh record (token t: rin + 1 + t when it is the first sequence)
    kInPlace0   = 4,  // rin = fresh, token 0 writes rin, the others fresh records / -1 alternating
    kNoWrite    = 5,  // rin = fresh, every token -1
};
constexpr int kNumGModes = 6;

struct SeqSpec {
    uint32_t len  = 1u;
    int      mode = kCold;
};

struct GCase {
    GdnDims               d{};
    uint32_t              T = 0u, nk = 0u, nv = 0u;
    size_t                C = 0u, HD = 0u, num_recs = 0u, conv_elems = 0u, gdn_elems = 0u, o_elems = 0u;
    uint64_t              conv_stride = 0u, gdn_stride = 0u;
    std::vector<uint16_t> init_conv;
    std::vector<float>    init_gdn;
    DeviceBuffer          cw, Alog, dtb, qkv, xab, wa, wb;
    BatchDev              bd;
    std::string           tag;
    DeviceBuffer          z, nw, suh;  // Q4GdnPreqOut rig (dense_ws = 1 KiB done | a_scale [T] | a_i8 [T, nv * 128] | 512 B guard)
    uint64_t              a_scale_off = 0u, a_i8_off = 0u, ws_bytes = 0u;
};

void build_gcase(GCase& c, Rng& r, uint32_t nk, uint32_t nv, const std::vector<SeqSpec>& seqs) {
    c.d             = GdnDims{};
    c.d.num_k_heads = nk;
    c.d.num_v_heads = nv;
    c.nk            = nk;
    c.nv            = nv;
    std::vector<int32_t> cu{0}, sin, sout, pos, slot;
    int32_t              next = 0;
    c.tag                     = "nk=" + std::to_string(nk) + " nv=" + std::to_string(nv) + " seqs={";
    for (size_t s = 0; s < seqs.size(); ++s) {
        const SeqSpec& q = seqs[s];
        c.tag += (s ? "," : "") + std::to_string(q.len) + ":m" + std::to_string(q.mode);
        const int32_t rin = (q.mode == kCold) ? -1 : next++;
        sin.push_back(rin);
        for (uint32_t t = 0; t < q.len; ++t) {
            const bool last = t + 1u == q.len;
            int32_t    o    = -1;
            switch (q.mode) {
            case kCold: o = next++; break;
            case kOutOfPlace: o = last ? next++ : -1; break;
            case kInPlace: o = last ? rin : ((t & 1u) == 0u ? next++ : -1); break;
            case kVerify: o = next++; break;
            case kInPlace0: o = (t == 0u) ? rin : ((t & 1u) == 1u ? next++ : -1); break;
            default: o = -1; break;
            }
            sout.push_back(o);
            pos.push_back(int32_t(t));
            slot.push_back(int32_t(s));
        }
        cu.push_back(cu.back() + int32_t(q.len));
    }
    c.tag += "}";
    c.T           = static_cast<uint32_t>(cu.back());
    c.C           = c.d.conv_channels();
    c.HD          = c.d.head_dim;
    c.num_recs    = size_t(std::max(next, 1));
    c.conv_stride = uint64_t(kQ4GdnConvHistory) * c.C * 2u;
    c.gdn_stride  = uint64_t(nv) * c.HD * c.HD * 4u;
    c.conv_elems  = c.num_recs * kQ4GdnConvHistory * c.C;
    c.gdn_elems   = c.num_recs * nv * c.HD * c.HD;
    c.o_elems     = size_t(c.T) * nv * c.HD;

    c.cw        = dup(uni_bf16(r, c.C * 4u, -0.5, 0.5));
    c.Alog      = dup(uni_bf16(r, nv, -1.0, 1.0));
    c.dtb       = dup(uni_bf16(r, nv, -1.0, 1.0));
    c.qkv       = dup(rand_bf16(r, size_t(c.T) * c.C + 8u, 0.8));  // +8 elements: room for the misaligned (non-vec8) view
    c.xab       = dup(rand_bf16(r, size_t(c.T) * 2048u, 1.0));
    c.wa        = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    c.wb        = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    c.init_conv = rand_bf16(r, c.conv_elems, 0.5);
    c.init_gdn.assign(c.gdn_elems, 0.0f);
    for (auto& v : c.init_gdn) v = static_cast<float>(r.gauss() * 0.2);
    c.bd = make_batch(cu, sin, sout, pos, slot);

    const uint64_t K = uint64_t(nv) * 128u;
    c.a_scale_off    = 1024u;
    c.a_i8_off       = 1024u + ((uint64_t(c.T) * 4u + 255u) & ~255ULL);
    c.ws_bytes       = c.a_i8_off + uint64_t(c.T) * K + 512u;
    c.z              = dup(rand_bf16(r, size_t(c.T) * K, 1.0));
    c.nw             = dup(uni_bf16(r, 128u, 0.5, 1.5));
    std::vector<uint16_t> sv(K);
    for (auto& v : sv) {
        const double mag = 0.5 + r.uni();
        v                = f2h_rne(static_cast<float>((r.u64() & 1u) ? mag : -mag));
    }
    c.suh = dup(sv);
}

struct GBufs {
    DeviceBuffer conv, gdn, o, ws;
};

struct GRes {
    std::vector<uint16_t> o, conv;
    std::vector<uint32_t> st;
    std::vector<uint8_t>  ws;
};

void gprep(const GCase& c, GBufs& b) {
    b.conv = dup(c.init_conv);
    b.gdn  = dup(c.init_gdn);
    b.o    = dalloc(c.o_elems * 2u, false);
    CHECK_OK(gpu.st->memset_async(b.o.view(), 0x5A, c.o_elems * 2u));
    b.ws = dalloc(c.ws_bytes, false);
    CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xA5, c.ws_bytes));
}

GRes gcollect(const GCase& c, const GBufs& b, bool with_ws) {
    GRes res;
    res.o    = dl<uint16_t>(b.o.view(), c.o_elems);
    res.conv = dl<uint16_t>(b.conv.view(), c.conv_elems);
    res.st   = dl<uint32_t>(b.gdn.view(), c.gdn_elems);
    if (with_ws) res.ws = dl<uint8_t>(b.ws.view(), c.ws_bytes);
    return res;
}

// Bitwise o / conv records / S records (+ dense ws when both carry it); CHECKs through check_bits.
void gcompare(const std::string& tag, const GCase& c, const GRes& got, const GRes& ref) {
    check_bits((tag + " o").c_str(), got.o.data(), ref.o.data(), c.o_elems * 2u);
    check_bits((tag + " conv").c_str(), got.conv.data(), ref.conv.data(), c.conv_elems * 2u);
    check_bits((tag + " state").c_str(), got.st.data(), ref.st.data(), c.gdn_elems * 4u);
    if (!got.ws.empty() && !ref.ws.empty()) check_bits((tag + " dense_ws").c_str(), got.ws.data(), ref.ws.data(), c.ws_bytes);
}

bool gsame(const GRes& a, const GRes& b) {
    return same_vec(a.o, b.o) && same_vec(a.conv, b.conv) && same_vec(a.st, b.st) && same_vec(a.ws, b.ws);
}

enum GLaunch : int { kPlain = 0, kMisaligned = 1, kPreqNoP29 = 2, kPreqP29 = 3 };

// Common GDN pins (the ab launcher needs the P18 knob; fused conv mt; STEP_W12 token capacities).
void pin_gdn(int p29w5, int p29w3 = 0, int launch = kPlain) {
    mq::gdn_set_ab_mt_p18_override_for_test(1);
    mq::gdn_set_fuse_conv_mt_override_for_test(1);
    mq::gdn_set_step_w12_override_for_test(1);
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(p29w3);
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(launch == kPreqP29 ? 1 : 0);
    mq::qwen4_gdn_set_mt_p29w5_override_for_test(p29w5);
}

// Enqueue one launch_gdn_ab_mt_step_p18 (no sync; pins set by the caller).
void genqueue(const GCase& c, GBufs& b, int launch, const DeviceBuffer* ticket) {
    const SlotStateView cs{b.conv.view(), c.conv_stride}, gs{b.gdn.view(), c.gdn_stride};
    const uint64_t      qkv_bytes = uint64_t(c.T) * c.C * 2u;
    const DeviceView    qkv       = launch == kMisaligned ? c.qkv.view().slice(8u, qkv_bytes) : c.qkv.view().slice(0u, qkv_bytes);
    if (launch == kPreqNoP29 || launch == kPreqP29) {
        mq::Q4GdnPreqOut p{};
        p.z           = c.z.view();
        p.norm_w      = c.nw.view();
        p.suh_f16     = c.suh.view();
        p.dense_ws    = b.ws.view();
        p.a_i8_off    = c.a_i8_off;
        p.a_scale_off = c.a_scale_off;
        p.done_off    = 0u;
        p.done_bytes  = 1024u;
        p.eps         = 1e-6f;
        if (launch == kPreqP29 && ticket != nullptr) p.ticket = ticket->view(0, uint64_t(c.T) * 4u);
        CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, c.bd.b, c.d, c.xab.view(), c.wa.view(), c.wb.view(), 2048u, qkv,
                                               c.cw.view(), c.Alog.view(), c.dtb.view(), cs, gs, b.o.view(), p));
    } else {
        CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, c.bd.b, c.d, c.xab.view(), c.wa.view(), c.wb.view(), 2048u, qkv,
                                               c.cw.view(), c.Alog.view(), c.dtb.view(), cs, gs, b.o.view()));
    }
}

struct GCount {
    uint64_t p29w5 = 0, p29w3 = 0, p18 = 0, preq = 0;
};

// Run eagerly with the P29W5 knob p29w5 (P29W3 pinned p29w3); returns the outputs and the counter deltas.
GRes grun(const GCase& c, int p29w5, int launch, GCount* cnt, const DeviceBuffer* ticket = nullptr, int p29w3 = 0) {
    pin_gdn(p29w5, p29w3, launch);
    GBufs b;
    gprep(c, b);
    const uint64_t w5 = mq::qwen4_gdn_mt_p29w5_launches_for_test();
    const uint64_t w3 = mq::qwen4_gdn_mt_p29w3_launches_for_test();
    const uint64_t a0 = mq::q4_gdn_ab_mt_p18_launches_for_test();
    const uint64_t p0 = mq::qwen4_gdn_mt_preq_p29_launches_for_test();
    genqueue(c, b, launch, ticket);
    sync();
    cnt->p29w5 = mq::qwen4_gdn_mt_p29w5_launches_for_test() - w5;
    cnt->p29w3 = mq::qwen4_gdn_mt_p29w3_launches_for_test() - w3;
    cnt->p18   = mq::q4_gdn_ab_mt_p18_launches_for_test() - a0;
    cnt->preq  = mq::qwen4_gdn_mt_preq_p29_launches_for_test() - p0;
    return gcollect(c, b, launch == kPreqNoP29 || launch == kPreqP29);
}

// knob 0 (P18) reference vs knob 1 (P29W5): bitwise + counters.
bool gparity(const GCase& c, int launch, bool expect_p29w5, const char* extra, const DeviceBuffer* ticket = nullptr) {
    GCount     c0, c1;
    const GRes ref  = grun(c, 0, launch, &c0, ticket);
    const GRes got  = grun(c, 1, launch, &c1, ticket);
    const bool bits = gsame(got, ref);
    gcompare(std::string("p29w5 gdn ") + c.tag + " " + extra, c, got, ref);
    const uint64_t want_preq = (launch == kPreqP29) ? 1u : 0u;
    const bool     cnt       = c0.p29w5 == 0u && c1.p29w5 == (expect_p29w5 ? 1u : 0u) && c0.p18 == 1u && c1.p18 == 1u &&
                     c0.p29w3 == 0u && c1.p29w3 == 0u && c0.preq == want_preq && c1.preq == want_preq;
    if (!cnt) {
        std::fprintf(stderr, "  FAIL p29w5 gdn %s %s counters: p29w5 %llu/%llu p18 %llu/%llu preq %llu/%llu\n", c.tag.c_str(), extra,
                     static_cast<unsigned long long>(c0.p29w5), static_cast<unsigned long long>(c1.p29w5),
                     static_cast<unsigned long long>(c0.p18), static_cast<unsigned long long>(c1.p18),
                     static_cast<unsigned long long>(c0.preq), static_cast<unsigned long long>(c1.preq));
    }
    CHECK(cnt);
    return bits && cnt;
}

struct GDims {
    uint32_t nk, nv;
};

bool gdn_test(Rng& r, const DeviceBuffer& ticket) {
    bool all_ok = true;

    // (a) parity sweep
    {
        bool ok = true;
        for (const GDims dd : {GDims{8u, 16u}, GDims{16u, 32u}, GDims{16u, 16u}}) {
            for (const uint32_t nt : {1u, 2u, 4u, 8u, 12u, 16u}) {
                for (int m = 0; m < kNumGModes; ++m) {
                    GCase c;
                    build_gcase(c, r, dd.nk, dd.nv, {SeqSpec{nt, m}});
                    ok = gparity(c, kPlain, true, "B=1") && ok;
                }
            }
            const std::vector<std::vector<SeqSpec>> b2 = {
                {{3u, kOutOfPlace}, {5u, kInPlace}},
                {{1u, kInPlace}, {11u, kVerify}},
                {{9u, kCold}, {7u, kOutOfPlace}},
                {{2u, kInPlace0}, {2u, kNoWrite}},
            };
            for (const auto& sq : b2) {
                GCase c;
                build_gcase(c, r, dd.nk, dd.nv, sq);
                ok = gparity(c, kPlain, true, "B=2") && ok;
            }
            const std::vector<std::vector<SeqSpec>> b4 = {
                {{1u, kCold}, {2u, kOutOfPlace}, {3u, kInPlace}, {2u, kVerify}},
                {{4u, kInPlace0}, {1u, kNoWrite}, {6u, kInPlace}, {5u, kVerify}},
            };
            for (const auto& sq : b4) {
                GCase c;
                build_gcase(c, r, dd.nk, dd.nv, sq);
                ok = gparity(c, kPlain, true, "B=4") && ok;
            }
            for (const uint32_t T : {4u, 12u}) {  // non-vec8 (qkv_raw 8 B misaligned): P29W5<false, .>
                GCase c;
                build_gcase(c, r, dd.nk, dd.nv, {SeqSpec{T, T == 4u ? int(kInPlace) : int(kVerify)}});
                ok = gparity(c, kMisaligned, true, "non-vec8") && ok;
            }
            for (const uint32_t T : {4u, 8u}) {  // valid Q4GdnPreqOut: P29 off (P29W5 + unfused w14) / P29 on + ticket (fused P29)
                GCase c;
                build_gcase(c, r, dd.nk, dd.nv, {SeqSpec{T, T == 4u ? int(kInPlace) : int(kOutOfPlace)}});
                ok = gparity(c, kPreqNoP29, true, "preq/P29-off") && ok;
                if (dd.nv == 2u * dd.nk) {  // the P29W3 suite's fused-P29 shapes (TP = 2 / TP = 1)
                    ok = gparity(c, kPreqP29, false, "preq/P29-fused", &ticket) && ok;
                    const auto tk = dl<uint32_t>(ticket.view(), kTicketWords);
                    bool       tz = true;
                    for (const uint32_t v : tk) tz = tz && v == 0u;
                    CHECK(tz);
                    ok = ok && tz;
                }
            }
        }
        std::printf("  [p29w5] GDN (a) P29W5 == P18 (o / conv records / S records bitwise; B = 1 / 2 / 4, ratio 1 / 2, non-vec8, preq): "
                    "%s\n",
                    ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (b) rows_exact: one T = L verify-layout call (rin = record 0, token t writes record t + 1) == L chained T = 1 calls
    {
        bool ok = true;
        for (const GDims dd : {GDims{8u, 16u}, GDims{16u, 32u}}) {
            for (const uint32_t L : {2u, 8u, 12u, 16u}) {
                GCase c;
                build_gcase(c, r, dd.nk, dd.nv, {SeqSpec{L, kVerify}});
                GCount     cf;
                const GRes full = grun(c, 1, kPlain, &cf);
                ok              = ok && cf.p29w5 == 1u;
                pin_gdn(1);
                GBufs b;
                gprep(c, b);
                const SlotStateView cs{b.conv.view(), c.conv_stride}, gs{b.gdn.view(), c.gdn_stride};
                const uint64_t      row_qkv = uint64_t(c.C) * 2u;
                const uint64_t      row_o   = uint64_t(c.nv) * c.HD * 2u;
                for (uint32_t t = 0u; t < L; ++t) {
                    const BatchDev bt = make_batch({0, 1}, {int32_t(t)}, {int32_t(t + 1u)}, {int32_t(t)}, {0});
                    CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, bt.b, c.d, c.xab.view().slice(uint64_t(t) * 4096u, 4096u),
                                                           c.wa.view(), c.wb.view(), 2048u,
                                                           c.qkv.view().slice(uint64_t(t) * row_qkv, row_qkv), c.cw.view(),
                                                           c.Alog.view(), c.dtb.view(), cs, gs,
                                                           b.o.view().slice(uint64_t(t) * row_o, row_o)));
                    sync();  // bt's device descriptor is freed at the end of this iteration
                }
                const GRes seq = gcollect(c, b, false);
                const bool same = gsame(seq, full);
                if (!same) std::fprintf(stderr, "  FAIL p29w5 gdn rows_exact %s (T = %u vs %u chained T = 1 calls)\n", c.tag.c_str(), L, L);
                ok = ok && same;
            }
        }
        CHECK(ok);
        std::printf("  [p29w5] GDN (b) rows_exact (T = L call == L chained T = 1 calls, L = 2 / 8 / 12 / 16): %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (c) precedence: P29W5 at -1 with P29W3 pinned 0 -> P18; P29W3 = 1 (fits) keeps P29W3 even with P29W5 forced on
    {
        GCase c;
        build_gcase(c, r, 8u, 16u, {SeqSpec{4u, kOutOfPlace}});
        GCount     c0, cy, cw3;
        const GRes ref  = grun(c, 0, kPlain, &c0);
        const GRes y    = grun(c, -1, kPlain, &cy, nullptr, 0);
        const GRes w3   = grun(c, 1, kPlain, &cw3, nullptr, 1);
        const bool ok_y = cy.p29w5 == 0u && cy.p29w3 == 0u && cy.p18 == 1u && gsame(y, ref);
        const bool ok_3 = cw3.p29w5 == 0u && cw3.p29w3 == 1u && cw3.p18 == 1u && gsame(w3, ref);
        bool       ok_e = true;
        if (!env_is("MAGNETO_Q4_GDN_MT_P29W3", "1")) {  // P29W5 at -1, P29W3 at -1 -> the env default
            GCount     ce;
            const GRes d    = grun(c, -1, kPlain, &ce, nullptr, -1);
            const uint64_t want = env_opt_in("MAGNETO_Q4_GDN_MT_P29W5") ? 1u : 0u;
            ok_e            = ce.p29w5 == want && gsame(d, ref);
        }
        const bool ok = ok_y && ok_3 && ok_e;
        if (!ok) std::fprintf(stderr, "  FAIL p29w5 gdn precedence: yield=%s p29w3=%s env=%s\n", yn(ok_y), yn(ok_3), yn(ok_e));
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // (d) HipGraph: P29W5 over B = 2 (in-place + verify) captured once, 3 replays (records re-uploaded) == eager knob 0
    {
        bool ok = true;
        for (const GDims dd : {GDims{8u, 16u}, GDims{16u, 32u}}) {
            GCase c;
            build_gcase(c, r, dd.nk, dd.nv, {SeqSpec{3u, kInPlace}, SeqSpec{9u, kVerify}});
            GCount     c0;
            const GRes ref = grun(c, 0, kPlain, &c0);
            pin_gdn(1);
            GBufs b;
            gprep(c, b);
            sync();
            const uint64_t                w0 = mq::qwen4_gdn_mt_p29w5_launches_for_test();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            genqueue(c, b, kPlain, nullptr);
            CHECK_OK(gpu.st->end_capture(&exec));
            ok = ok && exec != nullptr && mq::qwen4_gdn_mt_p29w5_launches_for_test() - w0 == 1u;
            if (!exec) continue;
            for (int rep = 0; rep < 3; ++rep) {
                upload_bytes(b.conv.view(), c.init_conv.data(), c.conv_elems * 2u);
                upload_bytes(b.gdn.view(), c.init_gdn.data(), c.gdn_elems * 4u);
                CHECK_OK(gpu.st->memset_async(b.o.view(), 0x5A, c.o_elems * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const GRes g = gcollect(c, b, false);
                gcompare("p29w5 gdn " + c.tag + " graph replay " + std::to_string(rep), c, g, ref);
                ok = ok && gsame(g, ref);
            }
            ok = ok && mq::qwen4_gdn_mt_p29w5_launches_for_test() - w0 == 1u;  // replays never touch the host counter
        }
        CHECK(ok);
        std::printf("  [p29w5] GDN (d) HipGraph capture + 3 replays: %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    return all_ok;
}

} // namespace p29w5_test

// ==================================================================================================================== ENTRY
[[maybe_unused]] inline bool qwen4_p29w5_mhc_gdn_gpu_test() {
    namespace pt = p29w5_test;
    const pt::Guard guard;
    pt::reset_all();
    std::printf("[p29w5] MAGNETO_Q4_HC_ROUTER_P29W5 + MAGNETO_Q4_HC_DOWN_P29W5 (modes 1 / 2) + MAGNETO_Q4_GDN_MT_P29W5: low-VGPR / "
                "<= 16 KiB LDS twins, 0-bit-diff vs legacy\n");
    const int          f0     = g_failures;
    const DeviceBuffer ticket = dalloc(uint64_t(pt::kTicketWords) * 4u);  // zero-filled ONCE (P29 tickets self-reset)
    Rng                rg(0x29A5F00DULL);
    bool               ok = pt::knobs_test();
    ok                    = pt::down_test(rg) && ok;
    ok                    = pt::router_test(rg) && ok;
    ok                    = pt::gdn_test(rg, ticket) && ok;
    ok                    = ok && g_failures == f0;
    std::printf("[p29w5] %s\n", ok ? "ALL PASS" : "FAILURES (see above)");
    return ok;
}

// Alias entry point (same run).
[[maybe_unused]] inline bool run_p29w5_mhc_gdn_tests() { return qwen4_p29w5_mhc_gdn_gpu_test(); }
