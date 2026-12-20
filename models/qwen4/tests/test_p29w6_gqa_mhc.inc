// models/qwen4/tests/test_p29w6_gqa_mhc.inc -- Phase 29 Wave 6: GQA QSA T = 16 single-launch score + select, and the true low-VGPR fused
// mHC up + mix + router:
//   [P29-W6] MAGNETO_Q4_GQA_QSA_T16_P29W6 : T == 16 QSA tails run k_qsa_score_select_fused_p22 instead of k_qsa_score_w12 + select_opt
//   [P29-W6] MAGNETO_Q4_HC_ROUTER_P29W6   : k_hc_up_mix_router_p29w6 (fused P28 up + mix + router slot; streamed phase 2 / phase 3a)
// property tests (gfx1201): knob / override round trips and 0-bit-diff + rows_exact parity vs the kernels they replace.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `Rng`, `rand_bf16`, `uni_bf16`, `BatchDev`,
// `make_batch`, `kSelStride`, `CHECK`, `CHECK_OK`, `g_failures`, `HipGraphExec`). It closes / reopens that anonymous namespace to include
// headers and forward-declare device-library hooks (verbatim signatures), and keeps every helper in its own namespace `p29w6_test`, so
// it is order-independent w.r.t. the other .inc files. Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29w6_gqa_mhc.inc"        // after `#include "test_p29w5_mhc_gdn.inc"`, before the closing `} // namespace`
//     CHECK(qwen4_p29w6_gqa_mhc_gpu_test());   // at the end of main(), after `CHECK(qwen4_p29w5_mhc_gdn_gpu_test());`
//
// Both knobs are 0-bit-diff and opt-in (default 0: on iff the env is non-empty and != "0"; pruned after A/B #19894: QSA_T16 and the
// 156 VGPR router regressed tok/s). With their override at -1 they yield to an explicitly pinned legacy override of their slot
// (QSA: the W12 override; router: the P29W3 / P29W5 router overrides). Effect on the existing suites (no new pins needed):
//   * router: with the default env no unpinned suite runs P29W6 (every suite keeps its pre-P29W6 route: k_hc_up_mix_router_p28, or
//     P29W3 / P29W5 where those suites pin or opt in). When MAGNETO_Q4_HC_ROUTER_P29W6 opts in, suites after main()'s P29W3 reset that
//     reach the fused slot unpinned (P29W3 gdn / exl3, P29W4 *, P29W5 dflash_tp2) run P29W6; they assert bits and the fused-slot
//     counter only. Env-only conflict (opt-in env only): test_p29w5_mhc_gdn.inc ROUTER (d) "env default" leaves all router overrides
//     at -1 and expects P29W5 when MAGNETO_Q4_HC_ROUTER_P29W5 opts in -- that fails if MAGNETO_Q4_HC_ROUTER_P29W6 is ALSO opted in
//     (P29W6 takes the slot first); the default env passes.
//   * QSA: T16 requires the fused P22 tail, which main() pins off until just before test_p22_w2_router_qsa.inc; that suite pins W12
//     (yield) and is the only reader of the P22 QSA counter. With the default env later suites keep the pre-P29W6 T = 16 route; when
//     MAGNETO_Q4_GQA_QSA_T16_P29W6 opts in, T = 16 QSA with W12 at -1 takes the fused kernel (same bits).
// The explicit-override cases below (QSA (a) / (c) / (d), ROUTER (a) / (b) / (c) / (e)) pin the knob to 1, so they test the P29W6 path
// regardless of the env default. Every override this file touches is pinned per run and reset to -1 by an RAII Guard. Asserts:
//   KNOBS.  both: override 0 / 1 / 7 (-> 1) / -5 (-> -1) + getters, env default OFF (opt-in: non-empty and != "0"), counter resets;
//           the router LDS budget constant (16,384 B).
//   QSA.    launch_qsa_score_select_p18 (QSA_7B_OPT pinned on), keys with duplicated groups (score ties) on slot 0 and an all-zero key
//           slot 1 (all ties), positions 0 .. 20479 (L <= 2051 exact-dense rows and L > 2051 scored rows, n_c > 4096), a slot -1 row,
//           host bounds 20480 / 4096 / 2100 (gx = 240 / 64 / 33) / 2000 (no score launch), 3 row mixes each:
//           (a) T = 16: T16 = 1 (W12 at -1, and W12 pinned 1: the override is final) == score_opt + select_opt (fused P22 off, W12
//               pinned 0) 0-bit-diff on scores (NaN-prefilled), sel_idx (garbage-prefilled), sel_count; P22 / P29W6 counters (+1 / +1
//               iff scored). Routes that dispatch k_qsa_score_w12 (BF16 WMMA, vs SIMT FMA in score_opt / fused P22) -- T16 at -1 with
//               W12 pinned -> yield; T16 = 0, T16 = 1 with the fused P22 pinned off (not taken) and T16 at -1 with W12 at -1 (env
//               default, when the T16 env is not opted in) whenever the W12 env applies -- == the pinned W12 route (T16 = 0, fused P22 off, W12 pinned 1) 0-bit-diff,
//               and that W12 route == score_opt + select_opt within rel_l2 <= 1e-5 on the scored rows' scores (exact-dense / dummy
//               rows' sel_idx / sel_count 0-bit-diff); every other route 0-bit-diff vs score_opt + select_opt; W12 routes: counters 0;
//           (b) T = 15 (fused P22 anyway, P29W6 counter 0): 0-bit-diff vs score_opt + select_opt; T = 17 (beyond the P22 geometry,
//               counters 0): W12 route when the W12 env applies (0-bit-diff vs the pinned W12 route, rel_l2 <= 1e-5 vs score_opt +
//               select_opt as in (a)), else 0-bit-diff vs score_opt + select_opt;
//           (c) rows_exact: T = 16 (T16 = 1) row t == the T = 1 call of row t;
//           (d) HipGraph: T = 16 captured once with T16 = 1 (counters +1 at capture), 6 replays with new tok_pos / tok_slot / iq ==
//               eager score_opt + select_opt, counters unchanged by replays.
//   ROUTER. fused P28 slot (launch_q4_hc_norm_down_router_shared_p28, legacy SIMT pins, MAGNETO_Q4_HC_ROUTER_FUSE_P28 = 1, P29W3 / P29W5
//           routers pinned 0): (a) P29W6 1 vs k_hc_up_mix_router_p28 (P29W6 0) for T = 1, 2, 4, 8, 12, 16 x topk {1, 4, 8} x sg {null,
//           non-null} x dedup {off (d_counts == nullptr), tile 4 / 8 / 16} x renorm, router weights alternating {random, 8 identical rows
//           (exact logit ties)}, a zero h row inside most windows and at t = 0 in the others (all-tie logits: phase 3a overwrites the
//           hand-off flag word s_lg[0][0] with +0.0f): x, inj, logits, ids, weights, sg, dedup flag and the WHOLE MoE workspace image
//           (counts / off / toff / sorted + untouched bytes) 0-bit-diff, tickets 0, counters (P29W6 1 / 0, P29W3 / P29W5 0, P28 fused 1);
//           (b) the write_read / read_from_hn routes at T = 1, 5, 8, 16;
//           (c) rows_exact: P29W6 T = 16 row t == P29W6 T = 1 on row t;
//           (d) precedence: P29W6 at -1 with P29W3 or P29W5 pinned -> yield; all three at -1 -> env default (P29W6 opt-in, default
//               off); P29W6 = 1 over P29W3 = 1 and
//               P29W5 = 1; P29W6 = 0 + P29W3 = 1 -> P29W3; P28 fuse off -> standalone router, P29W6 counter 0;
//           (e) HipGraph: T = 8 dedup + sg captured once with P29W6 = 1, 3 replays == eager P28, counters unchanged by replays.
// Not covered here (needs tatooine): rocprofv3 timings and the ISA VGPR (<= 104) / LDS (16,384 B) / PRIV / VSP / SSP / global_inv audit.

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
#include "../kernels/qwen4_gqa_qsa.hpp"
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"

namespace magneto::qwen4 {
// Legacy mHC decode hooks (defined in qwen4_mhc.hip; forward-declared verbatim, like test_p29w5_mhc_gdn.inc).
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_dec_w12_override_for_test(int mode);
void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
// GQA / QSA hooks (qwen4_gqa_qsa.hip; forward-declared verbatim, like test_p22_w2_router_qsa.inc).
void     qwen4_gqa_set_decode_fuse_p22_override_for_test(int mode);
uint64_t qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() noexcept;
void     qsa_set_7b_opt_override_for_test(int mode);
void     qsa_set_w12_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {
namespace p29w6_gm_test {

namespace mq = ::magneto::qwen4;

constexpr size_t   kMN     = size_t(kQ4HcCount) * kQ4Hidden;  // 8192
constexpr size_t   kMH     = kQ4Hidden;                       // 2048
constexpr size_t   kMHC    = kQ4HcCount;                      // 4
constexpr size_t   kMLR    = kQ4HcLowrank;                    // 256
constexpr uint32_t kPool   = 24u;                             // h pool rows
constexpr uint32_t kRtE    = 256u;                            // router experts
constexpr uint32_t kRtK    = 2048u;                           // router K (hidden)
constexpr uint32_t kRtMaxT = 16u;

constexpr uint32_t kQMaxCtx = 20480u;
constexpr uint32_t kQMaxG   = kQMaxCtx / 4u;  // 5120 groups
constexpr uint32_t kQSlots  = 2u;
constexpr uint32_t kQMaxT   = 17u;            // T = 17 probes the P22 geometry edge
constexpr uint32_t kQRow    = 4u * 128u;      // iq elements per token (4 indexer heads x 128)

static_assert(mq::kQ4HcRouterP29w6LdsBytes == 16384u, "P29W6 router: exactly 16 KiB of LDS");
static_assert(mq::kQ4HcRouterP29w6LdsBytes == mq::kQ4HcRouterP29w5LdsBytes, "P29W6 keeps P29W5's LDS layout");

void reset_all() {
    mq::qwen4_gqa_set_qsa_t16_p29w6_override_for_test(-1);
    mq::qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
    mq::qsa_set_7b_opt_override_for_test(-1);
    mq::qsa_set_w12_override_for_test(-1);
    mq::qwen4_hc_set_router_p29w6_override_for_test(-1);
    mq::qwen4_hc_set_router_p29w5_override_for_test(-1);
    mq::qwen4_hc_set_router_p29w3_override_for_test(-1);
    mq::qwen4_hc_set_down_p29w5_override_for_test(-1);
    mq::qwen4_hc_set_down_p29w3_override_for_test(-1);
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

bool env_is(const char* name, const char* value) {
    const char* e = std::getenv(name);
    return e != nullptr && std::string_view(e) == value;
}

// Default-ON knobs (MAGNETO_Q4_GQA_W12): on unless the env is exactly "0".
bool env_default_on(const char* name) { return !env_is(name, "0"); }

// Opt-in knobs (MAGNETO_Q4_GQA_QSA_T16_P29W6 / MAGNETO_Q4_HC_ROUTER_P29W6, default 0): on iff the env is non-empty and != "0".
bool env_opt_in(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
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

// ================================================================================================================ 1. KNOBS
bool knobs_test() {
    bool ok = true;
    // GQA QSA T16
    mq::qwen4_gqa_set_qsa_t16_p29w6_override_for_test(0);
    ok = ok && !mq::qwen4_gqa_qsa_t16_p29w6_enabled() && mq::qwen4_gqa_get_qsa_t16_p29w6_override_for_test() == 0;
    mq::qwen4_gqa_set_qsa_t16_p29w6_override_for_test(1);
    ok = ok && mq::qwen4_gqa_qsa_t16_p29w6_enabled() && mq::qwen4_gqa_get_qsa_t16_p29w6_override_for_test() == 1;
    mq::qwen4_gqa_set_qsa_t16_p29w6_override_for_test(7);
    ok = ok && mq::qwen4_gqa_qsa_t16_p29w6_enabled() && mq::qwen4_gqa_get_qsa_t16_p29w6_override_for_test() == 1;
    mq::qwen4_gqa_set_qsa_t16_p29w6_override_for_test(-5);
    ok = ok && mq::qwen4_gqa_get_qsa_t16_p29w6_override_for_test() == -1 &&
         mq::qwen4_gqa_qsa_t16_p29w6_enabled() == env_opt_in("MAGNETO_Q4_GQA_QSA_T16_P29W6");
    // enabled() is the knob without the yield rule: a pinned W12 override does not change it
    mq::qsa_set_w12_override_for_test(1);
    ok = ok && mq::qwen4_gqa_qsa_t16_p29w6_enabled() == env_opt_in("MAGNETO_Q4_GQA_QSA_T16_P29W6");
    mq::qsa_set_w12_override_for_test(-1);
    mq::qwen4_gqa_reset_qsa_t16_p29w6_launches_for_test();
    ok = ok && mq::qwen4_gqa_qsa_t16_p29w6_launches_for_test() == 0u;
    const bool ok_q = ok;

    // HC router P29W6
    mq::qwen4_hc_set_router_p29w6_override_for_test(0);
    ok = ok && !mq::qwen4_hc_router_p29w6_enabled() && mq::qwen4_hc_get_router_p29w6_override_for_test() == 0;
    mq::qwen4_hc_set_router_p29w6_override_for_test(1);
    ok = ok && mq::qwen4_hc_router_p29w6_enabled() && mq::qwen4_hc_get_router_p29w6_override_for_test() == 1;
    mq::qwen4_hc_set_router_p29w6_override_for_test(7);
    ok = ok && mq::qwen4_hc_router_p29w6_enabled() && mq::qwen4_hc_get_router_p29w6_override_for_test() == 1;
    mq::qwen4_hc_set_router_p29w6_override_for_test(-5);
    ok = ok && mq::qwen4_hc_get_router_p29w6_override_for_test() == -1 &&
         mq::qwen4_hc_router_p29w6_enabled() == env_opt_in("MAGNETO_Q4_HC_ROUTER_P29W6");
    mq::qwen4_hc_set_router_p29w5_override_for_test(0);
    mq::qwen4_hc_set_router_p29w3_override_for_test(0);
    ok = ok && mq::qwen4_hc_router_p29w6_enabled() == env_opt_in("MAGNETO_Q4_HC_ROUTER_P29W6");  // knob: no yield rule
    mq::qwen4_hc_set_router_p29w5_override_for_test(-1);
    mq::qwen4_hc_set_router_p29w3_override_for_test(-1);
    mq::qwen4_hc_reset_router_p29w6_launches_for_test();
    ok = ok && mq::qwen4_hc_router_p29w6_launches_for_test() == 0u;
    CHECK(ok);
    std::printf("  [p29w6] KNOBS (QSA_T16 %s / HC_ROUTER %s: override round trips, getters, opt-in env defaults, counter resets): %s\n",
                yn(env_opt_in("MAGNETO_Q4_GQA_QSA_T16_P29W6")), yn(env_opt_in("MAGNETO_Q4_HC_ROUTER_P29W6")),
                (ok_q && ok) ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================================ 2. QSA T = 16
struct QsaEnv {
    DeviceBuffer          grp, pend, iq;
    QsaBuffers            bufs;
    std::vector<uint16_t> iq_h;
};

// ik_groups: slot 0 random with duplicated groups (groups 12..15 of every 16 copy their predecessor: score ties), slot 1 all zero.
void make_qsa_env(Rng& rg, QsaEnv& e) {
    std::vector<uint16_t> grp(size_t(kQSlots) * kQMaxG * 128u, uint16_t(0u));
    const auto            rnd = rand_bf16(rg, size_t(kQMaxG) * 128u, 1.0);
    for (size_t g = 0; g < kQMaxG; ++g) {
        const size_t src = (g % 16u >= 12u) ? (g - 1u) : g;
        for (size_t d = 0; d < 128u; ++d) grp[g * 128u + d] = (src == g) ? rnd[g * 128u + d] : grp[src * 128u + d];
    }
    e.grp             = dup(grp);
    e.pend            = dalloc(size_t(kQSlots) * 16u * 256u);
    e.bufs.ik_pending = SlotStateView{e.pend.view(), 16u * 256u};
    e.bufs.ik_groups  = SlotStateView{e.grp.view(), uint64_t(kQMaxG) * 256u};
    e.bufs.max_groups = kQMaxG;
    e.iq_h            = rand_bf16(rg, size_t(kQMaxT) * kQRow, 1.0);
    e.iq              = dup(e.iq_h);
    sync();
}

struct QsaPins {
    int t16  = -1;  // MAGNETO_Q4_GQA_QSA_T16_P29W6 override
    int fuse = -1;  // MAGNETO_Q4_GQA_DECODE_FUSE_P22 override
    int w12  = -1;  // MAGNETO_Q4_GQA_W12 override
};

// score_opt + select_opt: fused P22 off, W12 pinned off, T16 pinned off.
constexpr QsaPins kQsaRef{0, 0, 0};

void pin_qsa(const QsaPins& p) {
    mq::qsa_set_7b_opt_override_for_test(1);
    mq::qwen4_gqa_set_decode_fuse_p22_override_for_test(p.fuse);
    mq::qsa_set_w12_override_for_test(p.w12);
    mq::qwen4_gqa_set_qsa_t16_p29w6_override_for_test(p.t16);
}

struct QsaOut {
    std::vector<float>   scores;
    std::vector<int32_t> sel, cnt;
    uint64_t             p22 = 0, t16 = 0;  // counter deltas of the enqueue
};

bool same_qsa(const QsaOut& a, const QsaOut& b) {
    return same_vec(a.scores, b.scores) && same_vec(a.sel, b.sel) && same_vec(a.cnt, b.cnt);
}

// k_qsa_score_w12 (BF16 WMMA) vs k_qsa_score_opt (SIMT FMA) route, as test_p16_w12_gqa.inc: dummy / exact-dense rows (L <= 2051)
// sel_idx / sel_count 0-bit-diff; scored rows' finite scores [0, min(L / 4, kQMaxG)) within rel_l2 <= 1e-5 (accumulated over all).
bool w12_close_to_ref(const QsaOut& w12, const QsaOut& ref, const std::vector<int32_t>& pos, const std::vector<int32_t>& slot) {
    const size_t T = pos.size();
    if (slot.size() != T || w12.cnt.size() != T || ref.cnt.size() != T || w12.sel.size() != T * kSelStride ||
        ref.sel.size() != T * kSelStride || w12.scores.size() != T * kQMaxG || ref.scores.size() != T * kQMaxG) {
        return false;
    }
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t t = 0; t < T; ++t) {
        if (slot[t] < 0 || pos[t] < 0 || uint32_t(pos[t]) + 1u <= kQ4QsaMaxSelected) {
            if (!(same_rows(w12.cnt, t, ref.cnt, t, 1u) && same_rows(w12.sel, t, ref.sel, t, kSelStride))) return false;
            continue;
        }
        const uint32_t L = uint32_t(pos[t]) + 1u;
        for (uint32_t g = 0; g < std::min<uint32_t>(L / 4u, kQMaxG); ++g) {
            const float wv = w12.scores[size_t(t) * kQMaxG + g];
            if (!std::isfinite(wv)) return false;
            const double rv = double(ref.scores[size_t(t) * kQMaxG + g]);
            const double d  = double(wv) - rv;
            diff_sq += d * d;
            ref_sq += rv * rv;
        }
    }
    return std::sqrt(diff_sq / std::max(ref_sq, 1e-30)) <= 1e-5;
}

// One eager launch_qsa_score_select_p18 with fresh NaN-prefilled scores and garbage-prefilled sel_idx / sel_count.
QsaOut run_qsa(QsaEnv& e, const std::vector<int32_t>& pos, const std::vector<int32_t>& slot, const DeviceView& iqv, uint32_t max_ctx,
               const QsaPins& p) {
    QsaOut         o;
    const uint32_t T    = static_cast<uint32_t>(pos.size());
    auto           b    = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), pos, slot);
    auto           dsc  = dalloc(size_t(T) * kQMaxG * 4u, false);
    auto           dsel = dalloc(size_t(T) * kSelStride * 4u, false);
    auto           dcnt = dalloc(size_t(T) * 4u, false);
    CHECK_OK(gpu.st->memset_async(dsc.view(), 0xFF, dsc.size()));  // NaN scores: must never be read
    CHECK_OK(gpu.st->memset_async(dsel.view(), 0x5A, dsel.size()));
    CHECK_OK(gpu.st->memset_async(dcnt.view(), 0x5A, dcnt.size()));
    pin_qsa(p);
    const uint64_t c22 = mq::qwen4_gqa_decode_fuse_p22_qsa_launches_for_test();
    const uint64_t c16 = mq::qwen4_gqa_qsa_t16_p29w6_launches_for_test();
    CHECK_OK(launch_qsa_score_select_p18(*gpu.st, b.b, e.bufs, iqv, dsc.view(), dsel.view(), dcnt.view(), max_ctx, false));
    o.p22 = mq::qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() - c22;
    o.t16 = mq::qwen4_gqa_qsa_t16_p29w6_launches_for_test() - c16;
    sync();
    o.scores = dl<float>(dsc.view(), size_t(T) * kQMaxG);
    o.sel    = dl<int32_t>(dsel.view(), size_t(T) * kSelStride);
    o.cnt    = dl<int32_t>(dcnt.view(), size_t(T));
    return o;
}

// T rows from the position pool (< max_ctx), alternating slots, row 2 a dummy (slot -1) when T >= 4.
void rows_for(uint32_t T, uint32_t max_ctx, uint32_t seed, std::vector<int32_t>& pos, std::vector<int32_t>& slot) {
    static const std::vector<int32_t> kPosPool = {0,    1,    63,   64,   2049, 2050,  2051,  2052,
                                                  3000, 4095, 4096, 8192, 16383, 16387, 20000, 20479};
    std::vector<int32_t>              ok;
    for (const int32_t p : kPosPool) {
        if (uint32_t(p) < max_ctx) ok.push_back(p);
    }
    pos.assign(T, 0);
    slot.assign(T, 0);
    for (uint32_t t = 0u; t < T; ++t) {
        pos[t]  = ok[(t * 5u + seed) % ok.size()];
        slot[t] = static_cast<int32_t>(((t + seed) / 2u) % kQSlots);
    }
    if (T >= 4u) slot[2] = -1;
}

std::string qtag(uint32_t T, uint32_t max_ctx, uint32_t seed) {
    return "T=" + std::to_string(T) + " ctx=" + std::to_string(max_ctx) + " seed=" + std::to_string(seed);
}

bool qsa_test(Rng& rg) {
    QsaEnv e;
    make_qsa_env(rg, e);
    const bool w12_env = env_default_on("MAGNETO_Q4_GQA_W12");
    const bool t16_env = env_opt_in("MAGNETO_Q4_GQA_QSA_T16_P29W6");
    bool       all_ok  = true;

    // (a) T = 16 across host bounds and row mixes; (b) T = 15 / 17 edges
    {
        bool   ok_a = true, ok_b = true;
        size_t n    = 0;
        for (const uint32_t max_ctx : {20480u, 4096u, 2100u, 2000u}) {
            const bool     scored = max_ctx > kQ4QsaMaxSelected;
            const uint64_t want   = scored ? 1u : 0u;
            for (const uint32_t seed : {0u, 3u, 7u}) {
                std::vector<int32_t> pos, slot;
                rows_for(16u, max_ctx, seed + max_ctx / 1000u, pos, slot);
                const DeviceView iqv  = e.iq.view(0u, uint64_t(16u) * kQRow * 2u);
                const QsaOut     ref  = run_qsa(e, pos, slot, iqv, max_ctx, kQsaRef);
                const QsaOut     on   = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{1, 1, -1});
                const QsaOut     pinw = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{1, 1, 1});   // override final over W12 = 1
                const QsaOut     off  = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{0, 1, -1});  // pre-P29W6 route (W12 env)
                const QsaOut     yld  = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{-1, 1, 1});  // yield to the pinned W12
                const QsaOut     nof  = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{1, 0, -1});  // fused P22 off: not taken
                const QsaOut     dflt = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{-1, 1, -1}); // env default
                const QsaOut     ref_w12 = run_qsa(e, pos, slot, iqv, max_ctx, QsaPins{0, 0, 1}); // pinned W12 route (BF16 WMMA)
                // Routes reaching k_qsa_score_w12 match the pinned W12 route bit-for-bit; that route is rel_l2 <= 1e-5 vs SIMT ref.
                const bool off_w12  = w12_env;
                const bool nof_w12  = w12_env;
                const bool dflt_w12 = !t16_env && w12_env;
                const bool w12_tol  = w12_close_to_ref(ref_w12, ref, pos, slot);
                const bool bits     = same_qsa(on, ref) && same_qsa(pinw, ref) && same_qsa(yld, ref_w12) && w12_tol &&
                                  same_qsa(off, off_w12 ? ref_w12 : ref) && same_qsa(nof, nof_w12 ? ref_w12 : ref) &&
                                  same_qsa(dflt, dflt_w12 ? ref_w12 : ref);
                const uint64_t off_p22  = (scored && !w12_env) ? 1u : 0u;  // W12 disabled by env: the P22 branch fuses anyway
                const uint64_t dflt_t16 = (scored && t16_env) ? 1u : 0u;
                const uint64_t dflt_p22 = (scored && (t16_env || !w12_env)) ? 1u : 0u;
                const bool     cnt = ref.p22 == 0u && ref.t16 == 0u && ref_w12.p22 == 0u && ref_w12.t16 == 0u && on.p22 == want &&
                                 on.t16 == want && pinw.p22 == want && pinw.t16 == want && off.p22 == off_p22 && off.t16 == 0u &&
                                 yld.p22 == 0u && yld.t16 == 0u && nof.p22 == 0u && nof.t16 == 0u && dflt.p22 == dflt_p22 &&
                                 dflt.t16 == dflt_t16;
                if (!(bits && cnt)) {
                    using ull = unsigned long long;
                    std::fprintf(stderr,
                                 "  FAIL p29w6 qsa %s: bits=%s w12_tol=%s counters=%s (on %llu/%llu pinw %llu/%llu off %llu yld %llu "
                                 "nof %llu dflt %llu/%llu ref_w12 %llu/%llu)\n",
                                 qtag(16u, max_ctx, seed).c_str(), yn(bits), yn(w12_tol), yn(cnt), static_cast<ull>(on.p22),
                                 static_cast<ull>(on.t16), static_cast<ull>(pinw.p22), static_cast<ull>(pinw.t16),
                                 static_cast<ull>(off.p22), static_cast<ull>(yld.p22), static_cast<ull>(nof.p22),
                                 static_cast<ull>(dflt.p22), static_cast<ull>(dflt.t16), static_cast<ull>(ref_w12.p22),
                                 static_cast<ull>(ref_w12.t16));
                }
                CHECK(bits && cnt);
                ok_a = ok_a && bits && cnt;
                ++n;

                // (b) T = 15: fused P22 with or without the knob (P29W6 counter 0); T = 17: beyond the P22 geometry (W12 / unfused)
                for (const uint32_t T : {15u, 17u}) {
                    std::vector<int32_t> p2, s2;
                    rows_for(T, max_ctx, seed + 11u, p2, s2);
                    const DeviceView iq2  = e.iq.view(0u, uint64_t(T) * kQRow * 2u);
                    const QsaOut     r2   = run_qsa(e, p2, s2, iq2, max_ctx, kQsaRef);
                    const QsaOut     o2   = run_qsa(e, p2, s2, iq2, max_ctx, QsaPins{1, 1, -1});
                    const uint64_t   w2   = (T == 15u) ? want : 0u;  // T = 17: W12 (env on) or unfused score_opt + select_opt
                    // T = 17 with the W12 env: k_qsa_score_w12 (BF16 WMMA) -> bits vs the pinned W12 route, rel_l2 <= 1e-5 vs ref.
                    bool eq2 = false;
                    if (T == 17u && w12_env) {
                        const QsaOut r2_w12 = run_qsa(e, p2, s2, iq2, max_ctx, QsaPins{0, 0, 1});
                        eq2 = same_qsa(o2, r2_w12) && w12_close_to_ref(r2_w12, r2, p2, s2) && r2_w12.p22 == 0u && r2_w12.t16 == 0u;
                    } else {
                        eq2 = same_qsa(o2, r2);
                    }
                    const bool ok2 = eq2 && o2.t16 == 0u && o2.p22 == w2 && r2.p22 == 0u;
                    if (!ok2) {
                        std::fprintf(stderr, "  FAIL p29w6 qsa edge %s: %s=%s t16=%llu p22=%llu\n", qtag(T, max_ctx, seed).c_str(),
                                     (T == 17u && w12_env) ? "w12_bits+tol" : "bits", yn(eq2), static_cast<unsigned long long>(o2.t16),
                                     static_cast<unsigned long long>(o2.p22));
                    }
                    CHECK(ok2);
                    ok_b = ok_b && ok2;
                }
            }
        }
        std::printf("  [p29w6] QSA (a) T = 16: T16 1 / 0 / yield / fuse-off / default == score_opt + select_opt / W12 (rel_l2 <= 1e-5): "
                    "%zu mixes: %s\n",
                    n, ok_a ? "PASS" : "FAIL");
        std::printf("  [p29w6] QSA (b) T = 15 (fused anyway) / T = 17 (beyond P22 geometry; W12 rel_l2 <= 1e-5): %s\n",
                    ok_b ? "PASS" : "FAIL");
        all_ok = all_ok && ok_a && ok_b;
    }

    // (c) rows_exact: T = 16 (T16 = 1) rows == each row alone
    {
        std::vector<int32_t> pos, slot;
        rows_for(16u, kQMaxCtx, 5u, pos, slot);
        const QsaOut full = run_qsa(e, pos, slot, e.iq.view(0u, uint64_t(16u) * kQRow * 2u), kQMaxCtx, QsaPins{1, 1, -1});
        bool         ok   = full.t16 == 1u;
        for (uint32_t t = 0u; t < 16u; ++t) {
            const QsaOut solo = run_qsa(e, {pos[t]}, {slot[t]}, e.iq.view(uint64_t(t) * kQRow * 2u, uint64_t(kQRow) * 2u), kQMaxCtx,
                                        QsaPins{1, 1, -1});
            ok = ok && same_rows(full.sel, t, solo.sel, 0u, kSelStride) && same_rows(full.cnt, t, solo.cnt, 0u, 1u) &&
                 same_rows(full.scores, t, solo.scores, 0u, kQMaxG);
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29w6 qsa rows_exact (T = 16 rows vs T = 1)\n");
        CHECK(ok);
        std::printf("  [p29w6] QSA (c) rows_exact T = 16 rows == T = 1: %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (d) HipGraph: T = 16 captured once with T16 = 1; replays with new tok_pos / tok_slot / iq == eager score_opt + select_opt
    {
        constexpr uint32_t   T = 16u;
        std::vector<int32_t> pos0, slot0;
        rows_for(T, kQMaxCtx, 1u, pos0, slot0);
        auto  bg   = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos0, slot0);
        auto  giq  = dup(std::vector<uint16_t>(e.iq_h.begin(), e.iq_h.begin() + std::ptrdiff_t(size_t(T) * kQRow)));
        auto  gsc  = dalloc(size_t(T) * kQMaxG * 4u, false);
        auto  gsel = dalloc(size_t(T) * kSelStride * 4u, false);
        auto  gcnt = dalloc(size_t(T) * 4u, false);
        sync();
        std::unique_ptr<HipGraphExec> exec;
        pin_qsa(QsaPins{1, 1, -1});
        const uint64_t c22 = mq::qwen4_gqa_decode_fuse_p22_qsa_launches_for_test();
        const uint64_t c16 = mq::qwen4_gqa_qsa_t16_p29w6_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_qsa_score_select_p18(*gpu.st, bg.b, e.bufs, giq.view(), gsc.view(), gsel.view(), gcnt.view(), kQMaxCtx, false));
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = exec != nullptr && exec->valid() && mq::qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() == c22 + 1u &&
                  mq::qwen4_gqa_qsa_t16_p29w6_launches_for_test() == c16 + 1u;
        for (uint32_t rep = 0u; rep < 6u && exec != nullptr && exec->valid(); ++rep) {
            std::vector<int32_t> pos, slot;
            rows_for(T, kQMaxCtx, 2u + 3u * rep, pos, slot);
            if (rep == 4u) {
                for (int32_t& p : pos) p = 2051;  // every row at the L = 2052 boundary
            }
            const auto niq = rand_bf16(rg, size_t(T) * kQRow, 1.0);
            upload_bytes(bg.pos.view(), pos.data(), pos.size() * 4u);
            upload_bytes(bg.slot.view(), slot.data(), slot.size() * 4u);
            upload_bytes(giq.view(), niq.data(), niq.size() * 2u);
            CHECK_OK(gpu.st->memset_async(gsc.view(), 0xFF, gsc.size()));
            CHECK_OK(gpu.st->memset_async(gsel.view(), 0x5A, gsel.size()));
            CHECK_OK(gpu.st->memset_async(gcnt.view(), 0x5A, gcnt.size()));
            sync();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            QsaOut g;
            g.scores        = dl<float>(gsc.view(), size_t(T) * kQMaxG);
            g.sel           = dl<int32_t>(gsel.view(), size_t(T) * kSelStride);
            g.cnt           = dl<int32_t>(gcnt.view(), size_t(T));
            const QsaOut r  = run_qsa(e, pos, slot, giq.view(), kQMaxCtx, kQsaRef);
            const bool   eq = same_qsa(g, r);
            if (!eq) std::fprintf(stderr, "  FAIL p29w6 qsa graph replay %u != eager score_opt + select_opt\n", rep);
            ok = ok && eq;
        }
        ok = ok && mq::qwen4_gqa_qsa_t16_p29w6_launches_for_test() == c16 + 1u;  // replays never count
        CHECK(ok);
        std::printf("  [p29w6] QSA (d) HipGraph T = 16 capture + 6 replays: %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    reset_all();
    return all_ok;
}

// ================================================================================================================ 3. ROUTER
// Production Class X SIMT decode pins (every opt-in experimental path off; W10 on, W12 / W15 off; MT8 = 0), the legacy down slot
// overrides (P21 / P29W2 / P29W3 / P22 / P29W5 down) pinned 0 -- test_p29w5_mhc_gdn.inc's pin_decode(0, true).
void pin_decode() {
    mq::set_mhc_dec_i8_p24_override(0);
    mq::set_dec_mhc_p2p_p23_override(0);
    mq::set_mhc_dec_fast_p22_override(0);
    mq::set_mhc_dec_occ_p21_override(0);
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
    mq::set_hc_down_p29w2_override(0);
    mq::qwen4_hc_set_down_p29w3_override_for_test(0);
    mq::qwen4_hc_set_down_p29w5_override_for_test(0);
}

// Pins of the fused-slot runs: production pins, P28 fuse on, router overrides P29W6 / P29W3 / P29W5.
void pin_router(int r_p29w6, int r_p29w3 = 0, int r_p29w5 = 0) {
    pin_decode();
    mq::set_hc_router_fuse_p28_override(1);
    mq::qwen4_hc_set_router_p29w3_override_for_test(r_p29w3);
    mq::qwen4_hc_set_router_p29w5_override_for_test(r_p29w5);
    mq::qwen4_hc_set_router_p29w6_override_for_test(r_p29w6);
}

struct MhcBufs {
    DeviceBuffer nw, wd, wu, wi, wd_i8, wd_s, wu_i8, wu_s;
    HcWeights    hw;
};

void make_weights(Rng& rg, MhcBufs& b) {
    const auto nw_b = uni_bf16(rg, kMN, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, kMLR * kMN, 1.0 / std::sqrt(static_cast<double>(kMN)));
    const auto wu_b = rand_bf16(rg, kMN * kMLR, 3.0 / std::sqrt(static_cast<double>(kMLR)));
    const auto wi_b = rand_bf16(rg, kMHC * kMN, 3.0 / std::sqrt(static_cast<double>(kMN)));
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
    uint64_t              p29w6 = 0, p29w5 = 0, p29w3 = 0, fused_cnt = 0, standalone_cnt = 0;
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
    make_weights(rg, e.mb);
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

void reset_rt_counters() {
    mq::qwen4_hc_reset_router_p29w6_launches_for_test();
    mq::qwen4_hc_reset_router_p29w5_launches_for_test();
    mq::qwen4_hc_reset_router_p29w3_launches_for_test();
    mq::reset_hc_router_fuse_p28_launches();
}

// One eager run with the pins already set by the caller.
RtOut run_rt_pinned(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool) {
    rt_prepare(e, c, pool);
    reset_rt_counters();
    bool fused = false, done = false;
    rt_enqueue(e, c, &fused, &done);
    sync();
    RtOut o          = rt_collect(e, c);
    o.fused          = fused;
    o.done           = done;
    o.p29w6          = mq::qwen4_hc_router_p29w6_launches_for_test();
    o.p29w5          = mq::qwen4_hc_router_p29w5_launches_for_test();
    o.p29w3          = mq::qwen4_hc_router_p29w3_launches_for_test();
    o.fused_cnt      = mq::get_hc_router_fuse_p28_fused_launches();
    o.standalone_cnt = mq::get_hc_router_fuse_p28_launches();
    return o;
}

// P29W6 on / off with P29W3 / P29W5 pinned 0: off == k_hc_up_mix_router_p28.
RtOut run_rt(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool, int r_p29w6) {
    pin_router(r_p29w6, 0, 0);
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

// One P29W6 1 vs P28 comparison of the fused slot.
bool rt_compare(RtEnv& e, const RtCfg& c, const std::vector<uint16_t>& pool) {
    const RtOut off          = run_rt(e, c, pool, 0);
    const RtOut on           = run_rt(e, c, pool, 1);
    const bool  dedup_expect = c.tile != 0u && c.T >= 2u;
    const bool  bits         = same_rt(on, off);
    const bool  cnt = on.fused && off.fused && on.p29w6 == 1u && off.p29w6 == 0u && on.p29w5 == 0u && off.p29w5 == 0u &&
                     on.p29w3 == 0u && off.p29w3 == 0u && on.fused_cnt == 1u && off.fused_cnt == 1u && on.standalone_cnt == 0u &&
                     off.standalone_cnt == 0u && on.done == dedup_expect;
    const bool tick = on.ticket == 0u && off.ticket == 0u;
    const bool ok   = bits && cnt && tick;
    if (!ok) {
        std::fprintf(stderr, "  FAIL p29w6 router %s: bits=%s counters=%s tickets=%s (fused %d/%d done %d/%d)\n", rt_tag(c).c_str(),
                     yn(bits), yn(cnt), yn(tick), int(on.fused), int(off.fused), int(on.done), int(off.done));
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

    // (a) kind 0: T x topk x sg x dedup {off, 4, 8, 16} x renorm; ties alternate; zero row 13 inside or zero row 0 at t = 0
    {
        size_t n_cases = 0;
        bool   ok      = true;
        for (const uint32_t T : {1u, 2u, 4u, 8u, 12u, 16u}) {
            for (const uint32_t topk : {1u, 4u, 8u}) {
                for (const bool sg : {false, true}) {
                    for (const uint32_t tile : {0u, 4u, 8u, 16u}) {
                        RtCfg c;
                        c.kind   = 0;
                        c.T      = T;
                        c.topk   = topk;
                        c.renorm = (ci % 2u) == 0u;
                        c.sg     = sg;
                        c.tile   = tile;
                        c.ties   = (ci % 2u) == 1u;
                        c.row0   = (T <= 13u && (ci % 3u) != 2u) ? (13u - (T - 1u) / 2u) : 0u;  // zero row 13 inside, or row 0 at t = 0
                        ++ci;
                        ok = rt_compare(e, c, pool) && ok;
                        ++n_cases;
                    }
                }
            }
        }
        std::printf("  [p29w6] ROUTER (a) fused P29W6 == P28 (read route): %zu cases: %s\n", n_cases, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (b) the other two Class X routes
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
                ok     = rt_compare(e, c, pool) && ok;
            }
        }
        std::printf("  [p29w6] ROUTER (b) write_read / read_from_hn routes: %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (c) rows_exact: P29W6 T = 16 row t == P29W6 T = 1 on row t
    {
        RtCfg c;
        c.kind           = 0;
        c.T              = kRtMaxT;
        c.ties           = true;
        c.row0           = 0u;
        const RtOut full = run_rt(e, c, pool, 1);
        bool        ok   = full.fused && full.p29w6 == 1u;
        for (uint32_t t = 0u; t < kRtMaxT; ++t) {
            RtCfg c1        = c;
            c1.T            = 1u;
            c1.row0         = t;
            const RtOut one = run_rt(e, c1, pool, 1);
            ok = ok && one.fused && one.p29w6 == 1u && same_rows(one.x, 0u, full.x, t, kRtK) &&
                 same_rows(one.inj, 0u, full.inj, t, kMHC) && same_rows(one.lg, 0u, full.lg, t, kRtE) &&
                 same_rows(one.ids, 0u, full.ids, t, c.topk) && same_rows(one.wts, 0u, full.wts, t, c.topk) &&
                 same_rows(one.sg, 0u, full.sg, t, 1u);
        }
        if (!ok) std::fprintf(stderr, "  FAIL p29w6 router rows_exact (T = 16 rows vs T = 1)\n");
        CHECK(ok);
        std::printf("  [p29w6] ROUTER (c) rows_exact T = 16 rows == T = 1: %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (d) precedence
    {
        RtCfg c;
        c.kind = 0;
        c.T    = 8u;
        c.tile = 8u;
        c.row0 = 2u;
        const RtOut ref = run_rt(e, c, pool, 0);  // P28
        // P29W6 at -1 with the P29W3 router override pinned (0), P29W5 at -1 -> both yield to the pinned P29W3 -> P28
        pin_router(-1, 0, -1);
        const RtOut y3    = run_rt_pinned(e, c, pool);
        const bool  ok_y3 = y3.p29w6 == 0u && y3.p29w3 == 0u && y3.p29w5 == 0u && same_rt(y3, ref) && y3.ticket == 0u;
        // P29W6 at -1 with the P29W5 router override pinned (0), P29W3 at -1 -> yield; P29W3 runs only if its env opts in ("1")
        pin_router(-1, -1, 0);
        const RtOut y5    = run_rt_pinned(e, c, pool);
        const bool  ok_y5 = y5.p29w6 == 0u && y5.p29w5 == 0u &&
                           y5.p29w3 == (env_is("MAGNETO_Q4_HC_ROUTER_P29W3", "1") ? 1u : 0u) && same_rt(y5, ref) &&
                           y5.ticket == 0u;
        // all three at -1 -> the P29W6 env default (opt-in, default 0; P29W6 takes the slot first when opted in)
        pin_router(-1, -1, -1);
        const RtOut d      = run_rt_pinned(e, c, pool);
        const bool  w6_env = env_opt_in("MAGNETO_Q4_HC_ROUTER_P29W6");
        const bool  ok_env = d.p29w6 == (w6_env ? 1u : 0u) && (!w6_env || (d.p29w3 == 0u && d.p29w5 == 0u)) && same_rt(d, ref) &&
                            d.ticket == 0u;
        // P29W6 = 1 is final over P29W3 = 1 and P29W5 = 1
        pin_router(1, 1, 1);
        const RtOut f     = run_rt_pinned(e, c, pool);
        const bool  ok_f  = f.p29w6 == 1u && f.p29w3 == 0u && f.p29w5 == 0u && f.fused_cnt == 1u && same_rt(f, ref) && f.ticket == 0u;
        // P29W6 = 0 + P29W3 = 1 -> P29W3
        pin_router(0, 1, 0);
        const RtOut w3    = run_rt_pinned(e, c, pool);
        const bool  ok_w3 = w3.p29w6 == 0u && w3.p29w3 == 1u && w3.p29w5 == 0u && same_rt(w3, ref) && w3.ticket == 0u;
        // not fused (P28 knob 0): the standalone router runs, P29W6 counter 0
        pin_router(1, 0, 0);
        mq::set_hc_router_fuse_p28_override(0);
        const RtOut nf    = run_rt_pinned(e, c, pool);
        const bool  ok_nf = !nf.fused && nf.p29w6 == 0u && nf.standalone_cnt == 1u && nf.ticket == 0u;
        const bool  ok    = ok_y3 && ok_y5 && ok_env && ok_f && ok_w3 && ok_nf;
        if (!ok) {
            std::fprintf(stderr, "  FAIL p29w6 router precedence: yield-w3=%s yield-w5=%s env=%s forced=%s w3=%s not-fused=%s\n",
                         yn(ok_y3), yn(ok_y5), yn(ok_env), yn(ok_f), yn(ok_w3), yn(ok_nf));
        }
        CHECK(ok);
        std::printf("  [p29w6] ROUTER (d) precedence (yield / env / forced / P29W3 / not fused): %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // (e) HipGraph: T = 8, dedup tile 8 + sg, captured once with P29W6 = 1; 3 replays with fresh h / restored inj + MoE image
    {
        RtCfg c;
        c.kind = 0;
        c.T    = 8u;
        c.tile = 8u;
        c.ties = true;
        c.row0 = 0u;
        pin_router(1);
        rt_prepare(e, c, pool);
        reset_rt_counters();
        std::unique_ptr<HipGraphExec> exec;
        bool                          fu = false, dd = false;
        CHECK_OK(gpu.st->begin_capture());
        rt_enqueue(e, c, &fu, &dd);
        CHECK_OK(gpu.st->end_capture(&exec));
        bool ok = fu && dd && exec != nullptr && exec->valid() && mq::qwen4_hc_router_p29w6_launches_for_test() == 1u &&
                  mq::get_hc_router_fuse_p28_fused_launches() == 1u;
        for (uint32_t rep = 0u; rep < 3u && exec != nullptr && exec->valid(); ++rep) {
            RtCfg cr = c;
            cr.row0  = 3u + 4u * rep;  // the graph reads e.h etc. at fixed addresses: re-prepare the window there
            pin_router(1);
            rt_prepare(e, cr, pool);
            mq::qwen4_hc_reset_router_p29w6_launches_for_test();
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            RtOut g          = rt_collect(e, cr);
            g.fused          = true;
            g.done           = true;
            const bool nocnt = mq::qwen4_hc_router_p29w6_launches_for_test() == 0u;  // replays never count
            const RtOut ref  = run_rt(e, cr, pool, 0);                               // eager P28
            const bool  same = nocnt && g.ticket == 0u && same_rt(g, ref);
            if (!same) std::fprintf(stderr, "  FAIL p29w6 router graph replay %u != eager P28\n", rep);
            ok = ok && same;
        }
        CHECK(ok);
        std::printf("  [p29w6] ROUTER (e) HipGraph T = 8 capture + 3 replays == eager P28: %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    reset_all();
    return all_ok;
}

} // namespace p29w6_gm_test

// ==================================================================================================================== ENTRY
[[maybe_unused]] inline bool qwen4_p29w6_gqa_mhc_gpu_test() {
    namespace pt = p29w6_gm_test;
    const pt::Guard guard;
    pt::reset_all();
    std::printf("[p29w6] MAGNETO_Q4_GQA_QSA_T16_P29W6 + MAGNETO_Q4_HC_ROUTER_P29W6: T = 16 fused QSA score + select, low-VGPR fused "
                "up + mix + router, 0-bit-diff vs legacy\n");
    const int f0 = g_failures;
    Rng       rg(0x29A6F00DULL);
    bool      ok = pt::knobs_test();
    ok           = pt::qsa_test(rg) && ok;
    ok           = pt::router_test(rg) && ok;
    ok           = ok && g_failures == f0;
    std::printf("[p29w6] %s\n", ok ? "ALL PASS" : "FAILURES (see above)");
    return ok;
}

// Alias entry point (same run).
[[maybe_unused]] inline bool run_p29w6_gqa_mhc_tests() { return qwen4_p29w6_gqa_mhc_gpu_test(); }
