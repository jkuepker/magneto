// models/qwen4/tests/test_p31w1_dflash_mhc.inc -- [P31W1] slice `p31w1-dflash-mhc` property tests (gfx1201):
//   * MAGNETO_Q4_HC_QUANT_P31 (default 1): the P31 twins of the P30W2 fused up + mix (+ router) + FITQ A8 quantizer kernels
//     (wave-owned barrier-free final stage, W_router prefetch over the block stage, optional x staging = write_y false),
//   * MAGNETO_Q4_FITQ_DF_ARGMAX_P31 (default 1): the FITQ exact argmax DFlash2 head + the scope-enabled TP = 2 seed exchange,
//   * MAGNETO_Q4_DF_TP2_BODY_FITQ_P31 (opt-in, default 0): the kept FITQ Q4_0 gate + the root-cause regression checks
//     (which sharded linears are 0-bit-diff and which only agree to the documented BF16 double rounding).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` AFTER `test_p30w2_dflash_mhc.inc` (reuses
// p30w2_test::reset_all, p30_test::same_vec, p24_w1_test::make_weights / pin_decode / Guard / HcBufs) and AFTER
// `test_p30_fitq_dflash_ple.inc` (reuses the p30fdp FITQ Plain8 two-shard model, run_rank / merge / SeedBufs / stage / wire helpers).
// It briefly closes the anonymous namespace to include headers and redeclare hooks verbatim, then reopens it. RAII guards restore every
// override this suite touches to -1.
//
// WIRING (coordinator, 2 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p30w2_prefill_attn.inc"` (the last include, before the closing `} // namespace`):
//          #include "test_p31w1_dflash_mhc.inc"
//   2. at the end of main(), after `CHECK(qwen4_p30w2_dflash_mhc_gpu_test());` (and after `test_p30_fitq_dflash_ple();`):
//          CHECK(qwen4_p31w1_dflash_mhc_gpu_test());
//   No startup pin is needed: HC_QUANT_P31 only fires where P30W2 already fused (an armed tail / scope with ws_p30w2), the FITQ argmax
//   P31 exchange only inside a FitqDfArgmaxP31Scope, and DF_TP2_BODY_FITQ_P31 is opt-in.
//
// Asserts (entry point `bool qwen4_p31w1_dflash_mhc_gpu_test()`, true iff no CHECK of this suite failed):
//   K.  Knobs: HC_QUANT_P31 / FITQ_DF_ARGMAX_P31 / DF_TP2_BODY_FITQ_P31 override -1 / 0 / 5 / -7 -> -1 / 0 / 1 / -1, env defaults
//       (ON / ON / OFF), parse rules, counter resets, ws bytes, q4_hc_quant_p31_supported / _skips_y (knob, misaligned a_i8, small ws,
//       write_x_p31), the FitqDfArgmaxP31Scope truth table (nesting restores), the qwen4_df_tp2_body_allowed_p31 truth table (== P30W2
//       rule with either opt-in).
//   H.  HC_QUANT_P31 0-bit-diff: router {on, off} x write_y {true, false} x rot_in {1, 2048} x T {1, 4, 8, 16} (+ the large-norm
//       variant at T = 8): x / inj / logits / ids / weights / a_i8 / amax / suma == the separate reference sequence; write_y false:
//       the caller's x_out keeps its 0xA5 poison and the workspace slab holds the reference x; P31 counters +1 (noy +1 iff write_y
//       false), the P30W2 counters +1 too; knob 0 -> P30W2 kernel (P31 counters +0), same outputs; a 4-byte-misaligned a_i8 -> P30W2
//       kernel, same outputs; tickets 0 after every call.
//   G.  HipGraph: router + quant and read + quant at T = 8, rot_in 2048, write_y false: captured once (P31 counters +1), 3 replays with
//       fresh h == the eager reference, replays never count, tickets 0.
//   A.  FITQ_DF_ARGMAX_P31 on the p30fdp two-shard model (P30 seed knob forced 0): k = 1 / 4 / 8 / 15, staged two-rank exchange inside
//       a scope: exactly 2 P31 seed launches (and 2 P30-counted exchange launches), merged result == non-exchanged merge == the exact
//       argmax of the FULL F32 lm_head, the winner rank's local output unchanged, candidate counts never grow; no-op cases (knob 0,
//       scope(false), no scope, P30 knob already on -> P31 counter +0); single-GPU loopback captured once under the scope, 5 replays ==
//       the eager non-exchanged outputs, device seq == 5.
//   T.  DF_TP2_BODY root cause (Q4_0 P29 linear, M = 8, the drafter's o_proj / q|k|v shapes): a ROW shard (q|k|v-like, N 2560 -> 2 x
//       1280, kW 8 both) is 0-bit-diff vs the matching rows of the full launch; a COLUMN shard (o_proj-like, K 2048 -> 2 x 1024, cut with
//       launch_dflash_tp2_copy_rows_p29w5 + p29w5_col_slice_*) summed as bf16(bf16(p0) + bf16(p1)) agrees with the full launch only to
//       a BF16 double-rounding bound (the number of differing elements is printed: that drift is the accept-length "regression").
// Not covered here (needs tatooine): rocprofv3 timings, the ROCm ISA PRIV / VSP / SSP / VGPR / LDS / global_inv audit of
// k_hc_up_mix_quant_p31 / k_hc_up_mix_router_quant_p31, a real TP == 2 DFlash2 create, end-to-end T = 0 parity / KL.

} // namespace
#include "../kernels/qwen4_dflash_q8.hpp"
#include "../kernels/qwen4_mhc.hpp"
#include "../src/qwen4_dflash.hpp"
#include "fitq_head_screen.hpp"
#include "fitq_launchers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// Verbatim redeclaration (definition: qwen4_router.hip; duplicates of earlier .inc declarations are legal).
Status launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                 const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t topk, bool renorm);
} // namespace magneto::qwen4

namespace {
namespace p31w1_dm_test {

namespace mq = ::magneto::qwen4;
namespace fk = ::magneto::kernels;

constexpr size_t   kH       = kQ4Hidden;   // 2048
constexpr size_t   kHC      = kQ4HcCount;  // 4
constexpr size_t   kN       = kHC * kH;    // 8192
constexpr uint32_t kE       = 256u;
constexpr uint32_t kTopk    = 8u;
constexpr uint32_t kZeroRow = 1u;          // all-zero h row of the pool (=> x row exactly 0)
int                g_msgs   = 0;

// Root cause (qwen4_dflash.hpp [P31W1] notes): the split-K wave counts of the drafter's sharded vs rank-0 Q4_0 linears.
namespace k29 = ::magneto::qwen4::k_dflash_p29;
static_assert(k29::p29_q4_waves(2560u, 2048u) == 8u && k29::p29_q4_waves(1280u, 2048u) == 8u,
              "q|k|v (nq 16, nkv 2, hd 128): kW 8 on rank 0 and on a shard => the row shard is 0-bit-diff");
static_assert(k29::p29_q4_waves(6144u, 2048u) == 4u && k29::p29_q4_waves(3072u, 2048u) == 8u,
              "gate|up: kW 4 on rank 0 (I 6144) but 8 on a shard (I / 2 3072) => NOT 0-bit-diff");
static_assert(k29::p29_q4_waves(2048u, 2048u) == 8u && k29::p29_q4_waves(2048u, 1024u) == 8u &&
                  k29::p29_q4_waves(2048u, 6144u) == 8u && k29::p29_q4_waves(2048u, 3072u) == 8u,
              "o_proj / down: kW 8 over K and over K / 2 => different per-wave group slices + a second BF16 rounding");
static_assert(!mq::qwen4_df_tp2_body_allowed_p31(true, true, 4u, false, false, false),
              "P31W1: the FITQ Q4_0 / non-EXL3 gate is kept by default");

void expect(bool ok, const std::string& what) {
    CHECK(ok);
    if (!ok && g_msgs++ < 48) std::fprintf(stderr, "[p31w1] FAIL %s\n", what.c_str());
}

void reset_all() {
    p30w2_test::reset_all();
    qwen4_set_hc_quant_p31_override_for_test(-1);
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w15_override_for_test(-1);
    qwen4_set_hc_down_dec_p31w2_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
    fk::fitq_set_df_argmax_p31_override_for_test(-1);
    fk::fitq_hs_set_p2p_seed_p30_override_for_test(-1);
    mq::qwen4_set_df_tp2_body_fitq_p31_override_for_test(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

// ==================================================================================================================== K
bool knobs_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    const auto env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    };
    const auto env_opt_in = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    };
    const int ovs[][2] = {{0, 0}, {5, 1}, {-7, -1}, {1, 1}, {-1, -1}};

    // ---- HC_QUANT_P31 ----
    for (const auto& p : ovs) {
        qwen4_set_hc_quant_p31_override_for_test(p[0]);
        CHECK(qwen4_get_hc_quant_p31_override_for_test() == p[1]);
        if (p[1] >= 0) CHECK(qwen4_hc_quant_p31_enabled() == (p[1] != 0));
    }
    CHECK(qwen4_hc_quant_p31_enabled() == env_on("MAGNETO_Q4_HC_QUANT_P31"));
    if (std::getenv("MAGNETO_Q4_HC_QUANT_P31") == nullptr) CHECK(qwen4_hc_quant_p31_enabled());
    CHECK(qwen4_hc_quant_p31_parse(nullptr) && qwen4_hc_quant_p31_parse("") && qwen4_hc_quant_p31_parse("1") &&
          !qwen4_hc_quant_p31_parse("0"));
    qwen4_reset_hc_quant_p31_launches_for_test();
    CHECK(qwen4_hc_quant_p31_router_launches_for_test() == 0u && qwen4_hc_quant_p31_read_launches_for_test() == 0u &&
          qwen4_hc_quant_p31_noy_launches_for_test() == 0u);
    CHECK(q4_hc_quant_p31_ws_bytes() == kQ4HcQuantP31WsBytes && kQ4HcQuantP31WsBytes == 196864u &&
          kQ4HcQuantP31XStageOff == q4_hc_quant1_p30w2_ws_bytes());
    {
        auto dx = dalloc(uint64_t(16) * kH * 2u), da8 = dalloc(uint64_t(16) * kH + 16u), dam = dalloc(64u), dsu = dalloc(64u);
        auto dsg = dalloc(kH / 8u), dws30 = dalloc(q4_hc_quant1_p30w2_ws_bytes()), dws31 = dalloc(q4_hc_quant_p31_ws_bytes());
        Q4FitqRotQuantP30 rq;
        rq.enabled  = true;
        rq.sign_in  = dsg.view();
        rq.a_i8     = da8.view(0u, uint64_t(16) * kH);
        rq.amax     = dam.view();
        rq.suma     = dsu.view();
        rq.rot_in   = 2048u;
        rq.ws_p30w2 = dws31.view();
        qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);
        qwen4_set_hc_quant_p31_override_for_test(1);
        CHECK(q4_hc_quant_p31_supported(rq, dx.view(), 8u) && !q4_hc_quant_p31_skips_y(rq, dx.view(), 8u));
        Q4FitqRotQuantP30 r = rq;
        r.write_x_p31       = false;
        CHECK(q4_hc_quant_p31_supported(r, dx.view(), 8u) && q4_hc_quant_p31_skips_y(r, dx.view(), 8u));
        r.ws_p30w2 = dws30.view();  // P30W2-sized workspace: P31 runs but must write x_out
        CHECK(q4_hc_quant_p31_supported(r, dx.view(), 8u) && !q4_hc_quant_p31_skips_y(r, dx.view(), 8u));
        r        = rq;
        r.a_i8   = da8.view(4u, uint64_t(16) * kH);  // 4-byte misaligned: P30W2 kernel
        CHECK(q4_hc_quant1_p30w2_supported(r, dx.view(), 8u) && !q4_hc_quant_p31_supported(r, dx.view(), 8u));
        r        = rq;
        r.rot_in = 128u;  // not fusable at all
        CHECK(!q4_hc_quant_p31_supported(r, dx.view(), 8u));
        qwen4_set_hc_quant_p31_override_for_test(0);
        CHECK(!q4_hc_quant_p31_supported(rq, dx.view(), 8u) && q4_hc_quant1_p30w2_supported(rq, dx.view(), 8u));
        qwen4_set_hc_quant_p31_override_for_test(1);
        qwen4_set_hc_quant1_fuse_p30w2_override_for_test(0);  // P31 rides on the P30W2 knob
        CHECK(!q4_hc_quant_p31_supported(rq, dx.view(), 8u));
        reset_all();
    }

    // ---- HC_DOWN_DEC_P31W2 ----
    for (const auto& p : ovs) {
        qwen4_set_hc_down_dec_p31w2_override_for_test(p[0]);
        CHECK(qwen4_get_hc_down_dec_p31w2_override_for_test() == p[1]);
        if (p[1] >= 0) CHECK(qwen4_hc_down_dec_p31w2_enabled() == (p[1] != 0));
    }
    {
        const char* ev = std::getenv("MAGNETO_Q4_HC_DOWN_DEC_P31W2");
        CHECK(qwen4_hc_down_dec_p31w2_enabled() == (ev != nullptr && ev[0] == '1' && ev[1] == '\0'));
    }
    CHECK(!qwen4_hc_down_dec_p31w2_parse(nullptr) && !qwen4_hc_down_dec_p31w2_parse("") && qwen4_hc_down_dec_p31w2_parse("1") &&
          !qwen4_hc_down_dec_p31w2_parse("0"));
    qwen4_reset_hc_down_dec_p31w2_launches_for_test();
    CHECK(qwen4_hc_down_dec_p31w2_launches_for_test() == 0u);
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w15_override_for_test(-1);
    qwen4_set_hc_down_dec_p31w2_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);

    // ---- FITQ_DF_ARGMAX_P31 ----
    for (const auto& p : ovs) {
        fk::fitq_set_df_argmax_p31_override_for_test(p[0]);
        CHECK(fk::fitq_get_df_argmax_p31_override_for_test() == p[1]);
        if (p[1] >= 0) CHECK(fk::fitq_df_argmax_p31_enabled() == (p[1] != 0));
    }
    CHECK(fk::fitq_df_argmax_p31_enabled() == env_on("MAGNETO_Q4_FITQ_DF_ARGMAX_P31"));
    if (std::getenv("MAGNETO_Q4_FITQ_DF_ARGMAX_P31") == nullptr) CHECK(fk::fitq_df_argmax_p31_enabled());
    CHECK(fk::fitq_df_argmax_p31_parse(nullptr) && !fk::fitq_df_argmax_p31_parse("0") && fk::fitq_df_argmax_p31_parse("1"));
    fk::fitq_reset_df_argmax_p31_seed_launches_for_test();
    CHECK(fk::fitq_df_argmax_p31_seed_launches_for_test() == 0u);
    fk::fitq_set_df_argmax_p31_override_for_test(1);
    CHECK(!fk::fitq_df_argmax_p31_scope_active());
    {
        const fk::FitqDfArgmaxP31Scope s1(true);
        CHECK(fk::fitq_df_argmax_p31_scope_active());
        {
            const fk::FitqDfArgmaxP31Scope s2(false);
            CHECK(!fk::fitq_df_argmax_p31_scope_active());
        }
        CHECK(fk::fitq_df_argmax_p31_scope_active());  // nesting restores
        fk::fitq_set_df_argmax_p31_override_for_test(0);
        CHECK(!fk::fitq_df_argmax_p31_scope_active());  // knob off => never active
        fk::fitq_set_df_argmax_p31_override_for_test(1);
    }
    CHECK(!fk::fitq_df_argmax_p31_scope_active());

    // ---- DF_TP2_BODY_FITQ_P31 ----
    for (const auto& p : ovs) {
        mq::qwen4_set_df_tp2_body_fitq_p31_override_for_test(p[0]);
        CHECK(mq::qwen4_get_df_tp2_body_fitq_p31_override_for_test() == p[1]);
        if (p[1] >= 0) CHECK(mq::qwen4_df_tp2_body_fitq_p31_enabled() == (p[1] != 0));
    }
    CHECK(mq::qwen4_df_tp2_body_fitq_p31_enabled() == env_opt_in("MAGNETO_Q4_DF_TP2_BODY_FITQ_P31"));
    if (std::getenv("MAGNETO_Q4_DF_TP2_BODY_FITQ_P31") == nullptr) CHECK(!mq::qwen4_df_tp2_body_fitq_p31_enabled());
    CHECK(!mq::qwen4_df_tp2_body_fitq_p31_parse(nullptr) && !mq::qwen4_df_tp2_body_fitq_p31_parse("") &&
          !mq::qwen4_df_tp2_body_fitq_p31_parse("0") && mq::qwen4_df_tp2_body_fitq_p31_parse("1"));
    mq::qwen4_reset_df_tp2_body_fitq_p31_optins_for_test();
    CHECK(mq::qwen4_df_tp2_body_fitq_p31_optins_for_test() == 0u);
    for (const bool tp2 : {false, true}) {
        for (const bool fitq : {false, true}) {
            for (const uint32_t lb : {4u, 8u}) {
                for (const bool exl3 : {false, true}) {
                    for (const bool o30 : {false, true}) {
                        for (const bool o31 : {false, true}) {
                            const bool want = tp2 && !(fitq && lb == 4u && !exl3 && !o30 && !o31);
                            CHECK(mq::qwen4_df_tp2_body_allowed_p31(tp2, fitq, lb, exl3, o30, o31) == want);
                            CHECK(mq::qwen4_df_tp2_body_allowed_p31(tp2, fitq, lb, exl3, o30, false) ==
                                  mq::qwen4_df_tp2_body_allowed_p30w2(tp2, fitq, lb, exl3, o30));  // P31 off == P30W2 exactly
                        }
                    }
                }
            }
        }
    }
    return g_failures == f0;
}

// ==================================================================================================================== H / G
struct Out {
    std::vector<uint16_t> x, xstage;
    std::vector<float>    inj, lg, wt, amax;
    std::vector<int32_t>  ids, suma;
    std::vector<int8_t>   a8;
};

bool hc_quant_test() {
    namespace pt = p24_w1_test;
    namespace p3 = p30_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();  // the production legacy SIMT Class X dispatch (the P28 fused slot)
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_hc_router_fuse_p28_override(1);
    qwen4_hc_set_router_p29w3_override_for_test(0);  // the fused quantizer rides on the P28 slot only
    qwen4_hc_set_router_p29w5_override_for_test(0);
    qwen4_hc_set_router_p29w6_override_for_test(0);
    qwen4_set_fitq_hc_router_p30_override_for_test(1);
    qwen4_set_hc_quant1_fuse_p30w2_override_for_test(1);

    Rng        rg(0x31E1D3F1ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    std::vector<uint16_t> big_nw(kN);
    for (auto& v : big_nw) v = f2b(static_cast<float>(1000.0 + 2000.0 * rg.uni()));
    auto      dbig_nw = dup(big_nw);
    HcWeights big     = wb.hw;
    big.norm_w        = dbig_nw.view();

    auto dw    = dup(rand_bf16(rg, size_t(kE) * kH, 0.02));
    auto p28ws = dalloc(q4_hc_router_p28_ws_bytes());          // zeroed ONCE
    auto qws   = dalloc(q4_hc_quant_p31_ws_bytes());           // zeroed ONCE (tickets); P31-sized => x staging available
    auto rws   = dalloc(q4_router_wmma_fused_w15_ws_bytes());  // zeroed ONCE
    std::vector<uint32_t> sgn(kH / 32u);
    for (auto& v : sgn) v = static_cast<uint32_t>(rg.u64() >> 32);
    auto                  dsgn  = dup(sgn);
    std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16 + 24) * kN, 1.5);  // rows 16.. feed the graph replays
    for (size_t i = 0; i < kN; ++i) hpool[size_t(kZeroRow) * kN + i] = 0u;     // all-zero row
    sync();

    // mode 0 = the separate reference (read / mixer + [P20 router] + quantizer); 1 = the fused entry (knobs as currently set).
    // misalign: a_i8 4 bytes into its buffer (=> the P31 predicate rejects it, the P30W2 kernel runs).
    const auto run = [&](const HcWeights& w, uint32_t T, uint32_t rot_in, bool router, bool with_inj, int mode, bool write_y,
                         bool misalign, uint32_t t0) {
        Out  o;
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH + 16u, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data() + size_t(t0) * kN, uint64_t(T) * kN * 2u);
        for (DeviceBuffer* b : {&dx, &di, &dlg, &dids, &dwt, &da8, &dam, &dsu}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
        CHECK_OK(gpu.st->memset_async(qws.view(kQ4HcQuantP31XStageOff, uint64_t(16) * kH * 2u), 0x5A, uint64_t(16) * kH * 2u));
        sync();
        const DeviceView  a8v = da8.view(misalign ? 4u : 0u, uint64_t(T) * kH);
        const DeviceView  iv  = di.view();
        const DeviceView* ivp = with_inj ? &iv : nullptr;
        Q4FitqRotQuantP30 rq;
        rq.enabled     = true;
        rq.sign_in     = dsgn.view();
        rq.a_i8        = a8v;
        rq.amax        = dam.view();
        rq.suma        = dsu.view();
        rq.rot_in      = rot_in;
        rq.ws_p30w2    = qws.view();
        rq.write_x_p31 = write_y;
        if (mode == 0) {
            if (with_inj) {
                CHECK_OK(launch_hc_read(*gpu.st, w, dh.view(), dx.view(), iv, dws.view(), T, kQ4RmsEps));
            } else {
                CHECK_OK(launch_hc_mixer(*gpu.st, w, dh.view(), dx.view(), dws.view(), T, kQ4RmsEps));
            }
            if (router) {
                CHECK_OK(mq::launch_q4_router_topk_p20(*gpu.st, dx.view(), dw.view(), dlg.view(), dids.view(), dwt.view(), rws.view(), T,
                                                       kE, uint32_t(kH), kTopk, true));
            }
            fk::launch_fitq_rotate_quant_a8(gpu.st->native_handle(), dx.view().dev_ptr, rot_in > 1u ? dsgn.view().dev_ptr : nullptr,
                                            a8v.dev_ptr, dam.view().dev_ptr, dsu.view().dev_ptr, T, uint32_t(kH), rot_in);
        } else if (router) {
            Q4HcRouterP28Args a;
            a.x          = dx.view();
            a.w_router   = dw.view();
            a.logits     = dlg.view();
            a.ids        = dids.view();
            a.wts        = dwt.view();
            a.ws         = p28ws.view();
            a.num_tokens = T;
            a.topk       = kTopk;
            a.renorm     = true;
            bool fu      = false;
            CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, w, dh.view(), dx.view(), ivp, dws.view(), T, kQ4RmsEps, a, &rq, &fu));
            CHECK(fu);
        } else {
            bool fu = false;
            CHECK_OK(launch_hc_read_quant1_p30w2(*gpu.st, w, dh.view(), dx.view(), ivp, dws.view(), T, kQ4RmsEps, rq, &fu));
            CHECK(fu);
        }
        sync();
        o.x      = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.xstage = dl<uint16_t>(qws.view(kQ4HcQuantP31XStageOff, uint64_t(T) * kH * 2u), size_t(T) * kH);
        if (with_inj) o.inj = dl<float>(di.view(), size_t(T) * kHC);
        if (router) {
            o.lg  = dl<float>(dlg.view(), size_t(T) * kE);
            o.ids = dl<int32_t>(dids.view(), size_t(T) * kTopk);
            o.wt  = dl<float>(dwt.view(), size_t(T) * kTopk);
        }
        o.a8   = dl<int8_t>(a8v, size_t(T) * kH);
        o.amax = dl<float>(dam.view(), size_t(T));
        o.suma = dl<int32_t>(dsu.view(), size_t(T));
        return o;
    };
    // write_y == false: x_out keeps the 0xA5 poison, the staging slab holds the reference x.
    const auto same_out = [&](const std::string& tg, const Out& a, const Out& ref, bool write_y) {
        if (write_y) {
            p3::same_vec(tg + " x", a.x, ref.x);
        } else {
            bool poison = true;
            for (const uint16_t v : a.x) poison = poison && v == 0xA5A5u;
            expect(poison, tg + " x_out untouched (write_y false)");
            p3::same_vec(tg + " staged x", a.xstage, ref.x);
        }
        p3::same_vec(tg + " inj", a.inj, ref.inj);
        p3::same_vec(tg + " logits", a.lg, ref.lg);
        p3::same_vec(tg + " ids", a.ids, ref.ids);
        p3::same_vec(tg + " weights", a.wt, ref.wt);
        p3::same_vec(tg + " a_i8", a.a8, ref.a8);
        p3::same_vec(tg + " amax", a.amax, ref.amax);
        p3::same_vec(tg + " suma", a.suma, ref.suma);
    };
    const auto tickets = [&]() {
        uint32_t r = 0u;
        for (const uint32_t v : dl<uint32_t>(p28ws.view(0u, kQ4HcRouterP28ZeroBytes), size_t(kQ4HcRouterP28ZeroBytes / 4u))) r |= v;
        for (const uint32_t v : dl<uint32_t>(qws.view(0u, kQ4HcQuantP30W2ZeroBytes), size_t(kQ4HcQuantP30W2ZeroBytes / 4u))) r |= v;
        return r;
    };
    struct Cnt {
        uint64_t r31, q31, noy, r30, q30;
    };
    const auto cnt = [&]() {
        return Cnt{qwen4_hc_quant_p31_router_launches_for_test(), qwen4_hc_quant_p31_read_launches_for_test(),
                   qwen4_hc_quant_p31_noy_launches_for_test(), qwen4_hc_quant1_fuse_p30w2_router_launches_for_test(),
                   qwen4_hc_quant1_fuse_p30w2_read_launches_for_test()};
    };
    const auto reset_cnt = [&]() {
        qwen4_reset_hc_quant_p31_launches_for_test();
        qwen4_reset_hc_quant1_fuse_p30w2_launches_for_test();
    };

    uint32_t cases = 0u;
    for (const bool router : {true, false}) {
        for (const uint32_t rot_in : {1u, 2048u}) {
            for (const uint32_t T : {1u, 4u, 8u, 16u}) {
                for (const bool large : {false, true}) {
                    if (large && T != 8u) continue;
                    const HcWeights& w   = large ? big : wb.hw;
                    const Out        ref = run(w, T, rot_in, router, true, 0, true, false, 0u);
                    for (const bool write_y : {true, false}) {
                        const std::string tg = std::string("p31w1 H ") + (router ? "router" : "read") + " T=" + std::to_string(T) +
                                               " rot_in=" + std::to_string(rot_in) + (large ? " big" : "") +
                                               (write_y ? " write_y" : " no_y");
                        // knob 1: the P31 kernel
                        qwen4_set_hc_quant_p31_override_for_test(1);
                        reset_cnt();
                        const Out on = run(w, T, rot_in, router, true, 1, write_y, false, 0u);
                        const Cnt c1 = cnt();
                        expect(c1.r31 == (router ? 1u : 0u) && c1.q31 == (router ? 0u : 1u) && c1.noy == (write_y ? 0u : 1u) &&
                                   c1.r30 == (router ? 1u : 0u) && c1.q30 == (router ? 0u : 1u),
                               tg + " counters (knob 1)");
                        same_out(tg + " knob1", on, ref, write_y);
                        expect(tickets() == 0u, tg + " tickets (knob 1)");
                        // knob 0: the P30W2 kernel (always writes x_out)
                        qwen4_set_hc_quant_p31_override_for_test(0);
                        reset_cnt();
                        const Out off = run(w, T, rot_in, router, true, 1, write_y, false, 0u);
                        const Cnt c0  = cnt();
                        expect(c0.r31 == 0u && c0.q31 == 0u && c0.noy == 0u && c0.r30 == (router ? 1u : 0u) &&
                                   c0.q30 == (router ? 0u : 1u),
                               tg + " counters (knob 0)");
                        same_out(tg + " knob0", off, ref, true);
                        expect(tickets() == 0u, tg + " tickets (knob 0)");
                        ++cases;
                    }
                    // 4-byte-misaligned a_i8 -> the P30W2 kernel (byte stores), same bits as the aligned reference (the reference
                    // quantizer itself never sees the misaligned buffer)
                    if (T == 8u && !large) {
                        qwen4_set_hc_quant_p31_override_for_test(1);
                        reset_cnt();
                        const Out mis = run(w, T, rot_in, router, true, 1, true, true, 0u);
                        const Cnt cm  = cnt();
                        expect(cm.r31 == 0u && cm.q31 == 0u && (cm.r30 + cm.q30) == 1u, "p31w1 H misaligned a_i8 -> P30W2");
                        same_out("p31w1 H misaligned", mis, ref, true);
                    }
                }
                // the attention entry as a mixer (no inj), write_y false
                if (!router && T == 8u) {
                    const Out refx = run(wb.hw, T, rot_in, false, false, 0, true, false, 0u);
                    qwen4_set_hc_quant_p31_override_for_test(1);
                    const Out mx = run(wb.hw, T, rot_in, false, false, 1, false, false, 0u);
                    same_out("p31w1 H mixer no_y rot_in=" + std::to_string(rot_in), mx, refx, false);
                }
            }
        }
    }
    // the graph's MoE route with write_y == false and a finisher rq with OTHER a_i8 / amax / suma buffers: the separate quantizer must
    // read the staged slab (x_out was never written) => its outputs == the reference too
    {
        constexpr uint32_t T  = 8u;
        const Out          rf = run(wb.hw, T, 2048u, true, true, 0, true, false, 0u);
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        auto db8 = dalloc(uint64_t(T) * kH, false), dbm = dalloc(uint64_t(T) * 4u, false), dbs = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        for (DeviceBuffer* b : {&dx, &db8, &dbm, &dbs}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
        sync();
        Q4FitqRotQuantP30 rq;
        rq.enabled         = true;
        rq.sign_in         = dsgn.view();
        rq.a_i8            = da8.view();
        rq.amax            = dam.view();
        rq.suma            = dsu.view();
        rq.rot_in          = 2048u;
        rq.ws_p30w2        = qws.view();
        rq.write_x_p31     = false;
        Q4FitqRotQuantP30 rq_fin = rq;
        rq_fin.a_i8              = db8.view();
        rq_fin.amax              = dbm.view();
        rq_fin.suma              = dbs.view();
        Q4HcRouterP28Tail  tail;
        Q4HcRouterP28Args& a = tail.args;
        a.x                  = dx.view();
        a.w_router           = dw.view();
        a.logits             = dlg.view();
        a.ids                = dids.view();
        a.wts                = dwt.view();
        a.ws                 = p28ws.view();
        a.num_tokens         = T;
        a.topk               = kTopk;
        a.renorm             = true;
        tail.want_dedup      = false;
        tail.quant_p30w2     = &rq;
        qwen4_set_hc_quant_p31_override_for_test(1);
        {
            const Q4HcRouterP28Scope scope(tail);
            CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
        }
        expect(tail.fused && tail.quant_done_p30w2 && tail.x_staged_p31, "p31w1 H other-rq: fused + staged");
        CHECK_OK(launch_q4_fitq_router_finish_p30(*gpu.st, tail, &rq_fin));
        sync();
        p3::same_vec("p31w1 H other-rq fused a_i8", dl<int8_t>(da8.view(), size_t(T) * kH), rf.a8);
        p3::same_vec("p31w1 H other-rq fin a_i8", dl<int8_t>(db8.view(), size_t(T) * kH), rf.a8);
        p3::same_vec("p31w1 H other-rq fin amax", dl<float>(dbm.view(), size_t(T)), rf.amax);
        p3::same_vec("p31w1 H other-rq fin suma", dl<int32_t>(dbs.view(), size_t(T)), rf.suma);
        p3::same_vec("p31w1 H other-rq ids", dl<int32_t>(dids.view(), size_t(T) * kTopk), rf.ids);
        bool poison = true;
        for (const uint16_t v : dl<uint16_t>(dx.view(), size_t(T) * kH)) poison = poison && v == 0xA5A5u;
        expect(poison, "p31w1 H other-rq: x_out untouched");
        expect(tickets() == 0u, "p31w1 H other-rq tickets");
    }
    // the all-zero h row: a_i8 0, amax 1e-8f (the quantizer floor), suma 0 (P31 final stage keeps the floor)
    {
        qwen4_set_hc_quant_p31_override_for_test(1);
        const Out z = run(wb.hw, 4u, 2048u, false, true, 1, true, false, 0u);
        bool      za = true;
        for (size_t c = 0; c < kH; ++c) za = za && z.a8[size_t(kZeroRow) * kH + c] == 0;
        expect(za && z.amax[kZeroRow] == 1e-8f && z.suma[kZeroRow] == 0, "p31w1 H zero row");
    }
    std::printf("  %s  p31w1 HC_QUANT_P31 0-bit-diff: %u (router, rot_in, T, write_y) cases\n", g_failures == f0 ? "ok  " : "FAIL",
                cases);

    // ---- G: HipGraph capture once, replay x 3 with fresh h (write_y false), T = 8, rot_in = 2048 ----
    for (const bool router : {true, false}) {
        constexpr uint32_t T = 8u;
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        sync();
        const DeviceView  iv = di.view();
        Q4FitqRotQuantP30 rq;
        rq.enabled     = true;
        rq.sign_in     = dsgn.view();
        rq.a_i8        = da8.view();
        rq.amax        = dam.view();
        rq.suma        = dsu.view();
        rq.rot_in      = 2048u;
        rq.ws_p30w2    = qws.view();
        rq.write_x_p31 = false;
        Q4HcRouterP28Args a;
        a.x          = dx.view();
        a.w_router   = dw.view();
        a.logits     = dlg.view();
        a.ids        = dids.view();
        a.wts        = dwt.view();
        a.ws         = p28ws.view();
        a.num_tokens = T;
        a.topk       = kTopk;
        a.renorm     = true;
        qwen4_set_hc_quant_p31_override_for_test(1);
        reset_cnt();
        std::unique_ptr<HipGraphExec> exec;
        bool                          fu = false;
        CHECK_OK(gpu.st->begin_capture());
        if (router) {
            CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, a, &rq, &fu));
        } else {
            CHECK_OK(launch_hc_read_quant1_p30w2(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, rq, &fu));
        }
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(fu);
        const Cnt cap = cnt();
        expect(cap.r31 == (router ? 1u : 0u) && cap.q31 == (router ? 0u : 1u) && cap.noy == 1u, "p31w1 G capture counters");
        if (exec != nullptr) {
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const uint32_t t0 = 16u + rep * T;
                upload_bytes(dh.view(), hpool.data() + size_t(t0) * kN, uint64_t(T) * kN * 2u);
                for (DeviceBuffer* b : {&dx, &da8, &dam, &dsu}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                Out g;
                g.x      = dl<uint16_t>(dx.view(), size_t(T) * kH);
                g.xstage = dl<uint16_t>(qws.view(kQ4HcQuantP31XStageOff, uint64_t(T) * kH * 2u), size_t(T) * kH);
                g.inj    = dl<float>(di.view(), size_t(T) * kHC);
                if (router) {
                    g.lg  = dl<float>(dlg.view(), size_t(T) * kE);
                    g.ids = dl<int32_t>(dids.view(), size_t(T) * kTopk);
                    g.wt  = dl<float>(dwt.view(), size_t(T) * kTopk);
                }
                g.a8          = dl<int8_t>(da8.view(), size_t(T) * kH);
                g.amax        = dl<float>(dam.view(), size_t(T));
                g.suma        = dl<int32_t>(dsu.view(), size_t(T));
                const Cnt now = cnt();
                expect(now.r31 == cap.r31 && now.q31 == cap.q31 && now.noy == cap.noy, "p31w1 G replays never count");
                const Out         ref = run(wb.hw, T, 2048u, router, true, 0, true, false, t0);
                const std::string tg  = std::string("p31w1 G ") + (router ? "router" : "read") + " rep=" + std::to_string(rep);
                same_out(tg, g, ref, false);
                expect(tickets() == 0u, tg + " tickets");
            }
        }
    }
    return g_failures == f0;
}

// ==================================================================================================================== D
// MAGNETO_Q4_HC_DOWN_DEC_P31W2 0-bit-diff: the production legacy SIMT Class X decode / verify down slots (T = 5..8 = the P18 slot,
// T = 9..16 = the wide_vec16<4u> slot; the P22 override pinned 0 also zeroes the P29-W5 dispatch), knob 1 vs knob 0, with and without
// the W_inj head (launch_hc_read / launch_hc_mixer). x (consumes dws) and inj must be bit-identical; counter +1 / +0.
bool hc_down_dec_test() {
    namespace pt = p24_w1_test;
    namespace p3 = p30_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();
    hc_set_mt8_override_for_test(0);  // otherwise use_fused_mt bypasses launch_down_x_i8() completely
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_mhc_dec_fast_p22_override(0);  // also forces the P29-W5 dispatch off (older twins keep precedence otherwise)
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);

    Rng        rg(0x31D0D0ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16) * kN, 1.5);
    uint32_t                    cases = 0u;
    for (const uint32_t T : {5u, 8u, 9u, 13u, 16u}) {
        for (const bool with_inj : {true, false}) {
            Out  o[2];
            uint64_t launches[2] = {0u, 0u};
            for (int knob = 0; knob < 2; ++knob) {
                auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
                auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
                upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
                for (DeviceBuffer* b : {&dx, &di}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
                sync();
                qwen4_set_hc_down_dec_p31w2_override_for_test(knob);
                qwen4_reset_hc_down_dec_p31w2_launches_for_test();
                if (with_inj) {
                    CHECK_OK(launch_hc_read(*gpu.st, wb.hw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
                } else {
                    CHECK_OK(launch_hc_mixer(*gpu.st, wb.hw, dh.view(), dx.view(), dws.view(), T, kQ4RmsEps));
                }
                sync();
                launches[knob] = qwen4_hc_down_dec_p31w2_launches_for_test();
                o[knob].x      = dl<uint16_t>(dx.view(), size_t(T) * kH);
                if (with_inj) o[knob].inj = dl<float>(di.view(), size_t(T) * kHC);
            }
            const std::string tg = "p31w2 D T=" + std::to_string(T) + (with_inj ? " inj" : " no_inj");
            expect(launches[0] == 0u && launches[1] == 1u, tg + " counters (off 0 / on 1)");
            p3::same_vec(tg + " x", o[1].x, o[0].x);
            p3::same_vec(tg + " inj", o[1].inj, o[0].inj);
            ++cases;
        }
    }
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w15_override_for_test(-1);
    qwen4_set_hc_down_dec_p31w2_override_for_test(-1);
    hc_set_mt8_override_for_test(-1);
    std::printf("  %s  p31w2 HC_DOWN_DEC_P31W2 0-bit-diff: %u (T, inj) cases\n", g_failures == f0 ? "ok  " : "FAIL", cases);
    return g_failures == f0;
}

// ==================================================================================================================== A
bool fitq_argmax_test() {
    namespace pf = p30fdp;
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    Rng       r(0x31A6ULL);
    pf::Model md;
    pf::build_model(r, md);
    pf::Act act;
    act.x    = dalloc(size_t(pf::kMmax) * pf::kK * 2u);
    act.a    = dalloc(size_t(pf::kMmax) * pf::kK);
    act.amax = dalloc(pf::kMmax * 4u);
    act.suma = dalloc(pf::kMmax * 4u);
    {
        std::vector<uint32_t> sgn(pf::kK / 32u);
        for (auto& w : sgn) w = rand_u32(r);
        act.sgn = dup(sgn);
    }
    void*      st = gpu.st->native_handle();
    const auto x  = pf::make_hidden(r, md, pf::kMmax);
    upload_bytes(act.x.view(), x.data(), x.size() * 2u);
    fk::launch_fitq_rotate_quant_a8(st, act.x.dev_ptr(), nullptr, act.a.dev_ptr(), act.amax.dev_ptr(), act.suma.dev_ptr(), pf::kMmax,
                                    pf::kK, 1u);
    sync();
    const auto logits = pf::exact_logits(md, act, pf::kMmax);
    fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);  // only the P31 scope may enable the exchange below
    fk::fitq_set_df_argmax_p31_override_for_test(1);
    pf::SeedBufs L0 = pf::make_sb(), L1 = pf::make_sb(), X = pf::make_sb();

    // (1) staged two-rank exchange inside the scope (each rank sees the peer's real local seed as the live exchange posts it)
    uint32_t bad_rows = 0u;
    for (const uint32_t k : {1u, 4u, 8u, 15u}) {
        const pf::Out    b0 = pf::run_rank(md.rk[0], act, k, nullptr), b1 = pf::run_rank(md.rk[1], act, k, nullptr);
        const pf::Merged mb = pf::merge(b0, b1);
        fk::fitq_reset_df_argmax_p31_seed_launches_for_test();
        fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
        pf::stage(L0, &b1.seed, 1ull);
        pf::stage(X, nullptr, 0ull);
        const fk::FitqHsP2PSeed s0 = pf::wire(L0, X, 0u);
        pf::Out                 p0;
        {
            const fk::FitqDfArgmaxP31Scope scope(true);
            p0 = pf::run_rank(md.rk[0], act, k, &s0);
        }
        pf::stage(L1, &b0.seed, 1ull);
        pf::stage(X, nullptr, 0ull);
        const fk::FitqHsP2PSeed s1 = pf::wire(L1, X, 1u);
        pf::Out                 p1;
        {
            const fk::FitqDfArgmaxP31Scope scope(true);
            p1 = pf::run_rank(md.rk[1], act, k, &s1);
        }
        const pf::Merged  mp = pf::merge(p0, p1);
        const std::string tg = "p31w1 A k=" + std::to_string(k);
        expect(fk::fitq_df_argmax_p31_seed_launches_for_test() == 2u && fk::fitq_hs_p2p_seed_p30_launches_for_test() == 2u,
               tg + " exchange launches (P31 scope)");
        expect(pf::seq_of(L0) == 1ull && pf::seq_of(L1) == 1ull, tg + " seq");
        expect(mp == mb, tg + " merged p31 vs base");
        for (uint32_t m = 0; m < k; ++m) {
            const auto ef  = pf::argmax_of(logits.data() + size_t(m) * pf::kVt, pf::kVt);
            const bool okf = mp[m].first == int64_t(ef.first) && mp[m].second == ef.second;
            expect(okf, tg + " merged vs full exact lm_head row " + std::to_string(m));
            const bool win1 = mb[m].first >= int64_t(pf::kVs);
            if (win1) expect(p1.id[m] == b1.id[m] && p1.vb[m] == b1.vb[m], tg + " winner1 local row " + std::to_string(m));
            if (!win1) expect(p0.id[m] == b0.id[m] && p0.vb[m] == b0.vb[m], tg + " winner0 local row " + std::to_string(m));
            expect(p0.cand[m] <= b0.cand[m] && p1.cand[m] <= b1.cand[m], tg + " cand never grows row " + std::to_string(m));
            bad_rows += okf ? 0u : 1u;
        }
    }
    std::printf("  %s  p31w1 FITQ_DF_ARGMAX_P31 staged exchange k=1/4/8/15 merged rows bad %u\n", bad_rows == 0u ? "ok  " : "FAIL",
                bad_rows);

    // (2) no-op cases: knob 0 in a scope, scope(false), no scope (no exchange, identical outputs, seq untouched); P30 knob on => the
    //     exchange is P30's (P31 counter +0)
    {
        constexpr uint32_t M    = 8u;
        const pf::Out      base = pf::run_rank(md.rk[0], act, M, nullptr);
        const fk::FitqHsP2PSeed good = pf::wire(L0, X, 0u);
        for (int c = 0; c < 3; ++c) {
            pf::stage(L0, nullptr, 0ull);
            pf::stage(X, nullptr, 0ull);
            fk::fitq_set_df_argmax_p31_override_for_test(c == 0 ? 0 : 1);
            fk::fitq_reset_df_argmax_p31_seed_launches_for_test();
            fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
            pf::Out o;
            if (c == 2) {
                o = pf::run_rank(md.rk[0], act, M, &good);  // no scope
            } else {
                const fk::FitqDfArgmaxP31Scope scope(c == 0);  // c == 0: tp2 scope but knob 0; c == 1: scope(false)
                o = pf::run_rank(md.rk[0], act, M, &good);
            }
            const std::string tg = "p31w1 A noop case " + std::to_string(c);
            expect(fk::fitq_df_argmax_p31_seed_launches_for_test() == 0u && fk::fitq_hs_p2p_seed_p30_launches_for_test() == 0u,
                   tg + " launches");
            expect(pf::same_local(o, base) && o.cand == base.cand, tg + " output");
            expect(pf::seq_of(L0) == 0ull, tg + " seq");
        }
        fk::fitq_set_df_argmax_p31_override_for_test(1);
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(1);
        fk::fitq_reset_df_argmax_p31_seed_launches_for_test();
        fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
        pf::SeedBufs LB = pf::make_sb();
        pf::stage(LB, nullptr, 0ull);
        const fk::FitqHsP2PSeed lb = pf::wire(LB, LB, 0u);  // loopback: thr == local seed => same outputs
        pf::Out                 o;
        {
            const fk::FitqDfArgmaxP31Scope scope(true);
            o = pf::run_rank(md.rk[0], act, M, &lb);
        }
        expect(fk::fitq_df_argmax_p31_seed_launches_for_test() == 0u && fk::fitq_hs_p2p_seed_p30_launches_for_test() == 1u,
               "p31w1 A P30 knob on: the exchange is P30's");
        expect(pf::same_local(o, base), "p31w1 A P30 knob on: output");
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);
    }

    // (3) single-GPU loopback captured once under the scope, replayed 5x with alternating inputs
    {
        constexpr uint32_t M     = 8u;
        const auto         xa    = pf::make_hidden(r, md, M), xb = pf::make_hidden(r, md, M);
        const auto         quant = [&](const std::vector<uint16_t>& xi) {
            upload_bytes(act.x.view(), xi.data(), xi.size() * 2u);
            fk::launch_fitq_rotate_quant_a8(st, act.x.dev_ptr(), nullptr, act.a.dev_ptr(), act.amax.dev_ptr(), act.suma.dev_ptr(), M,
                                            pf::kK, 1u);
        };
        quant(xa);
        const pf::Out ea = pf::run_rank(md.rk[0], act, M, nullptr);
        quant(xb);
        const pf::Out eb = pf::run_rank(md.rk[0], act, M, nullptr);
        pf::SeedBufs  LB = pf::make_sb();
        pf::stage(LB, nullptr, 0ull);
        const fk::FitqHsP2PSeed sl = pf::wire(LB, LB, 0u);
        fk::fitq_set_df_argmax_p31_override_for_test(1);
        fk::fitq_reset_df_argmax_p31_seed_launches_for_test();
        std::unique_ptr<HipGraphExec> g;
        CHECK_OK(gpu.st->begin_capture());
        {
            const fk::FitqDfArgmaxP31Scope scope(true);
            pf::launch_rank(md.rk[0], act, M, &sl);
        }
        CHECK_OK(gpu.st->end_capture(&g));
        expect(fk::fitq_df_argmax_p31_seed_launches_for_test() == 1u, "p31w1 A loopback capture launches");
        CHECK(g != nullptr && g->valid());
        if (g != nullptr && g->valid()) {
            int bad_rep = 0;
            for (int i = 0; i < 5; ++i) {
                quant((i & 1) ? xb : xa);
                CHECK_OK(gpu.st->launch_graph(*g));
                if (!pf::same_local(pf::collect(md.rk[0], M), (i & 1) ? eb : ea)) ++bad_rep;
            }
            expect(bad_rep == 0, "p31w1 A loopback graph output");
            expect(fk::fitq_df_argmax_p31_seed_launches_for_test() == 1u, "p31w1 A loopback replays never count");
            expect(pf::seq_of(LB) == 5ull, "p31w1 A loopback seq");
        }
    }
    return g_failures == f0;
}

// ==================================================================================================================== T
// The drafter's Q4_0 g32 linear (k_dflash_p29::launch_linear_q4_0_p29 == the P29 kernel the sharded body and block_body both use)
// on M = 8 rows: row shards are exact, column shards drift by the BF16 double rounding the P31W1 root cause names.
bool tp2_root_cause_test() {
    namespace kq = ::magneto::qwen4::k_dflash_q8;
    namespace k5 = ::magneto::qwen4::k_dflash_p29w5;
    const int          f0 = g_failures;
    Guard              guard;
    Rng                r(0x31B0D7ULL);
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t M  = 8u;
    // Random Q4_0 weights (every byte is two valid nibbles) + positive FP16 scales in the tiled [N / 16][K / 32][16] layout.
    const auto make_w = [&](uint32_t N, uint32_t K, DeviceBuffer* w, DeviceBuffer* s) {
        std::vector<uint8_t> wb(size_t(N) * K / 2u);
        for (auto& b : wb) b = static_cast<uint8_t>(r.u64() >> 40);
        std::vector<uint16_t> sb(size_t(N) * (K / 32u));
        for (auto& h : sb) h = f2h_pos(0.002f + 0.01f * static_cast<float>(r.uni()));
        *w = dup(wb);
        *s = dup(sb);
    };
    // Q8_0 activation of an [M, K] BF16 block (padded rows zeroed by the quantizer).
    const auto make_a = [&](const std::vector<uint16_t>& x, uint32_t K, DeviceBuffer* a8, DeviceBuffer* as) {
        auto dx = dup(x);
        *a8     = dalloc(kq::q8_act_bytes(M, K));
        *as     = dalloc(kq::q8_act_scale_bytes(M, K));
        CHECK(kq::launch_quantize_act_q8_0(st, dx.dev_ptr(), a8->dev_ptr(), as->dev_ptr(), M, K) == 0);
        sync();
    };
    const auto lin = [&](const DeviceBuffer& a8, const DeviceBuffer& as, const void* w, const void* s, uint32_t N, uint32_t K) {
        auto o = dalloc(uint64_t(M) * N * 2u);
        CHECK(k29::launch_linear_q4_0_p29(st, a8.dev_ptr(), as.dev_ptr(), w, s, o.dev_ptr(), M, N, K) == 0);
        sync();
        return dl<uint16_t>(o.view(), size_t(M) * N);
    };

    // ---- row shard (q|k|v-like: N 2560 -> rows [0, 1280) / [1280, 2560), K 2048): 0-bit-diff ----
    {
        constexpr uint32_t N = 2560u, K = 2048u, Nh = N / 2u;
        DeviceBuffer       w, s, a8, as;
        make_w(N, K, &w, &s);
        std::vector<uint16_t> x(size_t(M) * K);
        for (auto& v : x) v = f2b(static_cast<float>(r.gauss()));
        make_a(x, K, &a8, &as);
        const auto full = lin(a8, as, w.dev_ptr(), s.dev_ptr(), N, K);
        uint32_t   bad  = 0u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t ow  = uint64_t(h) * Nh * k5::p29w5_row_bytes_w(4u, K);
            const uint64_t os  = uint64_t(h) * Nh * k5::p29w5_row_bytes_s(K);
            const auto     sh  = lin(a8, as, static_cast<const uint8_t*>(w.dev_ptr()) + ow, static_cast<const uint8_t*>(s.dev_ptr()) + os,
                                     Nh, K);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < Nh; ++n) bad += sh[size_t(m) * Nh + n] != full[size_t(m) * N + h * Nh + n] ? 1u : 0u;
            }
        }
        expect(bad == 0u, "p31w1 T row shard 0-bit-diff (" + std::to_string(bad) + " differing)");
        std::printf("  %s  p31w1 TP2 root cause: q|k|v-like ROW shard (kW 8 / 8) 0-bit-diff: %u differing of %u\n",
                    bad == 0u ? "ok  " : "FAIL", bad, M * N);
    }

    // ---- column shard (o_proj-like: N 2048, K 2048 -> two K 1024 halves) + bf16(bf16(p0) + bf16(p1)) ----
    {
        constexpr uint32_t N = 2048u, K = 2048u, Kh = K / 2u;
        DeviceBuffer       w, s, a8, as;
        make_w(N, K, &w, &s);
        std::vector<uint16_t> x(size_t(M) * K);
        for (auto& v : x) v = f2b(static_cast<float>(r.gauss()));
        make_a(x, K, &a8, &as);
        const auto         full = lin(a8, as, w.dev_ptr(), s.dev_ptr(), N, K);
        std::vector<float> part[2];
        for (uint32_t h = 0u; h < 2u; ++h) {
            CHECK(k5::p29w5_col_slice_ok(4u, N, K, h * Kh, Kh));
            DeviceBuffer  ws = dalloc(uint64_t(N) * Kh / 2u), ss = dalloc(uint64_t(N) * (Kh / 32u) * 2u);
            const auto    cut = [&](const DeviceBuffer& src, DeviceBuffer& dst, const k5::Tp2SliceP29W5& sl) {
                k5::Tp2CopyRowsP29W5 a;
                a.src           = static_cast<const uint8_t*>(src.dev_ptr()) + sl.src_off;
                a.dst           = dst.dev_ptr();
                a.src_row_pitch = sl.src_pitch;
                a.dst_row_pitch = sl.dst_pitch;
                a.row_bytes     = sl.row_bytes;
                a.rows          = sl.rows;
                a.planes        = 1u;
                CHECK(k5::launch_dflash_tp2_copy_rows_p29w5(st, a) == 0);
            };
            cut(w, ws, k5::p29w5_col_slice_w(4u, N, K, h * Kh, Kh));
            cut(s, ss, k5::p29w5_col_slice_s(4u, N, K, h * Kh, Kh));
            std::vector<uint16_t> xh(size_t(M) * Kh);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t c = 0u; c < Kh; ++c) xh[size_t(m) * Kh + c] = x[size_t(m) * K + h * Kh + c];
            }
            DeviceBuffer ah, ahs;
            make_a(xh, Kh, &ah, &ahs);  // == the full activation's groups of these columns (per-32-column Q8_0 groups)
            const auto ph = lin(ah, ahs, ws.dev_ptr(), ss.dev_ptr(), N, Kh);
            part[h].resize(ph.size());
            for (size_t i = 0; i < ph.size(); ++i) part[h][i] = b2f(ph[i]);
        }
        uint32_t diff = 0u, over = 0u;
        for (size_t i = 0; i < full.size(); ++i) {
            const float sum  = b2f(f2b(part[0][i] + part[1][i]));  // the AllReduce: F32 x0 + x1, one RNE to BF16
            const float ref  = b2f(full[i]);
            const float tol  = (std::fabs(part[0][i]) + std::fabs(part[1][i]) + std::fabs(ref)) * 0.0234375f + 1e-30f;  // 3 * 2^-7
            diff += f2b(sum) != full[i] ? 1u : 0u;
            over += std::fabs(sum - ref) > tol ? 1u : 0u;
        }
        expect(over == 0u, "p31w1 T column shard within the BF16 double-rounding bound (" + std::to_string(over) + " over)");
        std::printf("  %s  p31w1 TP2 root cause: o_proj-like COLUMN shard + BF16 AllReduce: %u of %zu outputs differ from the rank-0 "
                    "linear by BF16 rounding (0 beyond the bound) => the sharded body is NOT 0-bit-diff\n",
                    over == 0u ? "ok  " : "FAIL", diff, full.size());
    }
    return g_failures == f0;
}

} // namespace p31w1_dm_test

bool qwen4_p31w1_dflash_mhc_gpu_test() {
    std::printf("[p31w1] HC_QUANT_P31 / FITQ_DF_ARGMAX_P31 / DF_TP2_BODY_FITQ_P31\n");
    const int              f0 = g_failures;
    p31w1_dm_test::Guard   guard;
    CHECK(p31w1_dm_test::knobs_test());
    CHECK(p31w1_dm_test::hc_quant_test());
    CHECK(p31w1_dm_test::hc_down_dec_test());
    CHECK(p31w1_dm_test::fitq_argmax_test());
    CHECK(p31w1_dm_test::tp2_root_cause_test());
    std::printf("[p31w1] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
