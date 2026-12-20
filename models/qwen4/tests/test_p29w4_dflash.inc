// models/qwen4/tests/test_p29w4_dflash.inc -- [P29W4] DFlash2 draft-step fast paths (gfx1201) property tests:
//   (1A) MAGNETO_Q4_DF_ATTN_1PASS_P29W4  k_dflash_q8::launch_dflash_block_attn_q8_p29w4 (s1 + in-kernel last-split combine)
//   (1B) MAGNETO_Q4_DF_SEL_FAST_P29W4    k_dflash_p29w4::launch_dflash_p2p_wait_merge_select_p29w4 (wait + merge_top16 + cand_select)
//   (1C) MAGNETO_Q4_DF_SWIGLU_W8_P29W4   k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29 -> k_p29w4_swiglu_gu_q8_w8 (8 waves, 4 KiB LDS)
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `CHECK`, `CHECK_OK`,
// `g_failures`) and `#include "../src/qwen4_dflash.hpp"` + `#include "dflash_launchers.hpp"`. Like test_p29_dflash_p2p.inc it closes /
// reopens that anonymous namespace to include headers and forward-declare device-library hooks. Wire it up (coordinator), 2 lines:
//
//     #include "test_p29w4_dflash.inc"              // after the last test_p29w3_*.inc include, before the closing `} // namespace`
//     CHECK(qwen4_p29w4_dflash_gpu_test());         // in main(), after the P29W3 suites
//
// Pinned per run (RAII Guard, everything restored to -1 at exit): MAGNETO_Q4_DFLASH_W13 = 0, MAGNETO_Q4_DF_KERN_P25 = 0 (except the
// explicit P25 fallback check), FUSE_Q8_W14 = 1, DF_FUSE_P27 = 1 (all), DF_Q4_OPT_P29 = 1. Asserts:
//   KNOBS.   qwen4_p29w4_knob_parse table (static_assert), override round trips {0, 1, 7, -5} for all three knobs, env default ON
//            (unless the variable starts with '0'), counter resets, the constexpr counter / group / select predicates.
//   ATTN.    launch_dflash_block_attn_q8_p29w4 == launch_dflash_block_attn_q8, 0-bit-diff on a8 + scales (ALL Mpad rows, poisoned
//            0x5A before) and the optional BF16 out (null / non-null alternating), scratch ml / acc poisoned 0x3C: (nq, nkv) = (16, 2)
//            gqa 8 and (16, 4) gqa 4 (T <= 4: the k_split_2 path), ring 2112 / window 2048 (fast ring, wrap at pos0 2500) and ring 12
//            / window 8 (slow ring, wrap), T in {1, 4, 8, 12, 16}, splits {1, 4, 8, 12} via d_step_params + auto, causal 0 / 1 (the
//            core WMMA configuration returns hipErrorInvalidValue from both). One-pass counter == (eff_splits > 1), W16 counter +1
//            per launcher call, the counter buffer all zero after EVERY launch; >= 12 back-to-back reps without reset; a 15-replay
//            HipGraph (counter +1 at capture only); fallbacks (knob 0, MAGNETO_Q4_DF_KERN_P25 = 1, counters null, cap too small)
//            == legacy with no one-pass count; invalid shapes rc != 0 with no launch.
//   SELECT.  single-GPU loopback: push_top16 -> {legacy wait_flag + merge_top16 + hip_launch_dflash_cand_select} vs {fused}: merged
//            candidate table (poison tail), packed selector output (out_k, ids, probs incl. the 0x5A tail), ctrl words, counters
//            (select + P29W2 wait/merge); k in {1, 2, 5, 8} x n_remote {0, 16} x 5 scenarios (random, cross-rank ties, NaN / Inf,
//            invalid ids, all-equal logits) x rank {0 (null codebooks), 64, 256} x cycled softcap / step_tau / cum_cut /
//            min_draft_k / multiplier / EOS / ignore_eos / anchor / relax; bounded-spin timeout (ctrl[2] & 1) parity; a 20-replay
//            HipGraph (push + fused) == eager legacy; invalid arguments (k 0 / 9, sampled, rank % 4, top_k 8, d_step_params,
//            out_cand_probs, rank > 0 with a null codebook) rc != 0 with no launch.
//   SWIGLU.  launch_swiglu_gu_q4_0_to_q8_p29 with the W8 knob 1 == knob 0 == the legacy launch_swiglu_gu_q4_0_to_q8 (int8 + scales,
//            all 16 padded rows, 0xA5 poison) for (I, K) in {(6144, 2048), (4096, 2048), (96, 512), (160, 1536)} (kW 4: W8 applies
//            for M <= 8) and (2048, 2048) (kW 8: never), M in {1, 2, 3, 4, 5, 7, 8, 9, 12, 16}; W8 counter == applies, P29 / P27
//            counters unchanged by the knob.

} // namespace

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_dflash_q8.hpp"

namespace magneto::qwen4 {
// Legacy DFlash knob hooks (defined in qwen4_dflash.hip; forward-declared verbatim, like test_p29_dflash_p2p.inc).
void qwen4_dflash_set_w13_override_for_test(int mode);
void qwen4_dflash_set_kern_p25_override_for_test(int mode);
void qwen4_dflash_set_fuse_q8_w14_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {
namespace p29w4_dflash_test {

namespace mq  = ::magneto::qwen4;
namespace dq8 = ::magneto::qwen4::k_dflash_q8;
namespace d29 = ::magneto::qwen4::k_dflash_p29;
namespace w4  = ::magneto::qwen4::k_dflash_p29w4;
namespace p2  = ::magneto::qwen4::k_dflash_p2p;
namespace kd  = ::magneto::k_dflash;

static_assert(mq::qwen4_p29w4_knob_parse(nullptr) == 1 && mq::qwen4_p29w4_knob_parse("") == 1 &&
                  mq::qwen4_p29w4_knob_parse("1") == 1 && mq::qwen4_p29w4_knob_parse("on") == 1 &&
                  mq::qwen4_p29w4_knob_parse("0") == 0 && mq::qwen4_p29w4_knob_parse("00") == 0 &&
                  mq::qwen4_p29w4_knob_parse("0x1") == 0,
              "P29W4 knobs: default on, a leading '0' disables");
static_assert(w4::p29w4_attn_counters_needed(16u) == 64u && w4::p29w4_attn_counters_needed(40u) == 128u &&
                  w4::p29w4_attn_counters_needed(1u) == 64u,
              "P29W4 attention counters: 2 per Q head, rounded up to 64");
static_assert(w4::p29w4_attn_groups(16u, 2u, 16u) == 8u && w4::p29w4_attn_groups(16u, 4u, 4u) == 4u &&
                  w4::p29w4_attn_groups(16u, 4u, 9u) == 8u && w4::p29w4_attn_groups(16u, 0u, 4u) == 0u,
              "P29W4 attention groups = nkv * ceil(gqa / 4) * ceil(T / 8)");
static_assert(w4::kSelMaxRowsP29W4 == 8u && w4::kSelTopKP29W4 == 16u && w4::kSelMaxRankP29W4 == 256u, "P29W4 select limits");

constexpr uint64_t kSpin    = 40000000ull;
constexpr int32_t  kOff1    = 2000;   // rank-1 shard base (global id offset)
constexpr uint32_t kVocabCb = 4096u;  // selector codebook rows

struct Guard {
    Guard() { pin(); }
    ~Guard() {
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(-1);
        mq::qwen4_set_df_sel_fast_p29w4_override_for_test(-1);
        mq::qwen4_set_df_swiglu_w8_p29w4_override_for_test(-1);
        mq::qwen4_dflash_set_q4_opt_p29_override_for_test(-1);
        mq::qwen4_dflash_set_fuse_p27_override_for_test(-1);
        mq::qwen4_dflash_set_kern_p25_override_for_test(-1);
        mq::qwen4_dflash_set_w13_override_for_test(-1);
        mq::qwen4_dflash_set_fuse_q8_w14_override_for_test(-1);
        mq::qwen4_reset_df_attn_1pass_p29w4_launches_for_test();
        mq::qwen4_reset_df_sel_fast_p29w4_launches_for_test();
        mq::qwen4_reset_df_swiglu_w8_p29w4_launches_for_test();
    }
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    static void pin() {
        mq::qwen4_dflash_set_w13_override_for_test(0);
        mq::qwen4_dflash_set_kern_p25_override_for_test(0);
        mq::qwen4_dflash_set_fuse_q8_w14_override_for_test(1);
        mq::qwen4_dflash_set_fuse_p27_override_for_test(1);
        mq::qwen4_dflash_set_q4_opt_p29_override_for_test(1);
    }
};

// ------------------------------------------------------------------------------------------------------------------ helpers
DeviceBuffer filled(uint64_t bytes, uint8_t v) {
    if (bytes == 0u) bytes = 256u;
    DeviceBuffer b = dalloc(bytes, false);
    if (b.valid()) CHECK_OK(gpu.st->memset_async(b.view(), v, bytes));
    return b;
}

void refill(const DeviceBuffer& b, uint8_t v) { CHECK_OK(gpu.st->memset_async(b.view(), v, b.size())); }

std::vector<uint8_t> bytes_of(const DeviceBuffer& b) { return dl<uint8_t>(b.view(), size_t(b.size())); }

bool all_zero_u32(const DeviceBuffer& b) {
    const std::vector<uint32_t> v = dl<uint32_t>(b.view(), size_t(b.size() / 4u));
    for (const uint32_t x : v) {
        if (x != 0u) return false;
    }
    return true;
}

constexpr uint32_t pad16(uint32_t M) noexcept { return (M + 15u) / 16u * 16u; }

std::vector<float> rand_f32(Rng& rg, size_t n, double scale) {
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(rg.sym(scale));
    return v;
}

// ------------------------------------------------------------------------------------------------------------------ KNOBS
bool knob_test() {
    const int f0 = g_failures;
    struct Knob {
        const char* env;
        void (*set)(int) noexcept;
        bool (*on)() noexcept;
        uint64_t (*cnt)() noexcept;
        void (*reset)() noexcept;
        bool def_on;
    };
    const Knob knobs[] = {
        {"MAGNETO_Q4_DF_ATTN_1PASS_P29W4", &mq::qwen4_set_df_attn_1pass_p29w4_override_for_test, &mq::qwen4_df_attn_1pass_p29w4_enabled,
         &mq::qwen4_df_attn_1pass_p29w4_launches_for_test, &mq::qwen4_reset_df_attn_1pass_p29w4_launches_for_test, false},
        {"MAGNETO_Q4_DF_SEL_FAST_P29W4", &mq::qwen4_set_df_sel_fast_p29w4_override_for_test, &mq::qwen4_df_sel_fast_p29w4_enabled,
         &mq::qwen4_df_sel_fast_p29w4_launches_for_test, &mq::qwen4_reset_df_sel_fast_p29w4_launches_for_test, true},
        {"MAGNETO_Q4_DF_SWIGLU_W8_P29W4", &mq::qwen4_set_df_swiglu_w8_p29w4_override_for_test, &mq::qwen4_df_swiglu_w8_p29w4_enabled,
         &mq::qwen4_df_swiglu_w8_p29w4_launches_for_test, &mq::qwen4_reset_df_swiglu_w8_p29w4_launches_for_test, false},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.on());
        k.set(1);
        CHECK(k.on());
        k.set(7);
        CHECK(k.on());
        k.set(-5);  // == -1: env / default
        const char* e = std::getenv(k.env);
        if (k.def_on) {
            CHECK(k.on() == (mq::qwen4_p29w4_knob_parse(e) != 0));
            if (e == nullptr) CHECK(k.on());
        } else {
            const bool env_opt_in = (e != nullptr && e[0] != '\0' && e[0] != '0');
            CHECK(k.on() == env_opt_in);
            if (e == nullptr) CHECK(!k.on());
        }
        k.set(-1);
        k.reset();
        CHECK(k.cnt() == 0u);
    }
    // select contract predicate
    w4::DfSelArgsP29W4 a;
    a.K_draft   = 8u;
    a.top_k     = 16u;
    a.rank      = 0u;
    a.out_ids   = reinterpret_cast<void*>(uintptr_t(256));
    a.out_probs = reinterpret_cast<void*>(uintptr_t(512));
    a.out_k     = reinterpret_cast<void*>(uintptr_t(768));
    CHECK(w4::p29w4_sel_fast_supported(a, 8u, 16u) && w4::p29w4_sel_fast_supported(a, 8u, 0u));
    CHECK(!w4::p29w4_sel_fast_supported(a, 7u, 16u));  // K_draft != k
    CHECK(!w4::p29w4_sel_fast_supported(a, 8u, 8u));   // n_remote
    w4::DfSelArgsP29W4 b = a;
    b.temperature        = 0.5f;
    CHECK(!w4::p29w4_sel_fast_supported(b, 8u, 16u));
    b             = a;
    b.temperature = std::numeric_limits<float>::quiet_NaN();  // cand_select: sampled == (temp > 0) => NaN is greedy
    CHECK(w4::p29w4_sel_fast_supported(b, 8u, 16u));
    b      = a;
    b.rank = 64u;  // null codebooks with rank > 0
    CHECK(!w4::p29w4_sel_fast_supported(b, 8u, 16u));
    std::printf("  [p29w4] knobs (parse, overrides, env default, counters, select predicate): %s\n", g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ ATTN (1A)
// == w16_choose_splits (qwen4_dflash.hip; the launcher's eager choice when d_step_params == nullptr).
uint32_t ref_choose_splits(uint32_t tot_k, uint32_t T, uint32_t kv_groups) {
    if (T == 0u || kv_groups == 0u) return 1u;
    uint32_t       s       = (tot_k <= 256u) ? 8u : ((tot_k <= 1024u) ? 12u : 16u);
    const uint32_t r_tiles = (T + 7u) / 8u;
    const auto     stall   = [](uint32_t waves) {
        if (waves < 1984u) return false;
        const uint32_t rem = waves & 2047u;
        return (rem <= 64u) || (rem >= 1984u);
    };
    while (s > 1u && stall(kv_groups * s * r_tiles * 8u)) --s;
    return s;
}

struct AttnRig {
    uint32_t     nq = 0, nkv = 0, ring = 0, win = 0;
    uint64_t     q_dim = 0, kv_dim = 0;
    uint32_t     cap = 0;
    DeviceBuffer gk, gv, ml, acc, sp, cnt;
};

AttnRig make_attn_rig(Rng& rg, uint32_t nq, uint32_t nkv, uint32_t ring, uint32_t win) {
    AttnRig r;
    r.nq     = nq;
    r.nkv    = nkv;
    r.ring   = ring;
    r.win    = win;
    r.q_dim  = uint64_t(nq) * 128u;
    r.kv_dim = uint64_t(nkv) * 128u;
    r.cap    = w4::p29w4_attn_counters_needed(nq);
    r.gk     = dup(rand_bf16(rg, size_t(ring) * r.kv_dim, 1.0));
    r.gv     = dup(rand_bf16(rg, size_t(ring) * r.kv_dim, 1.0));
    r.ml     = dalloc(uint64_t(nq) * 16u * 16u * 8u, false);
    r.acc    = dalloc(uint64_t(nq) * 16u * 16u * 128u * 4u, false);
    r.sp     = dalloc(64u);
    r.cnt    = dalloc(uint64_t(r.cap) * 4u);  // zeroed
    return r;
}

void upload_sp(const AttnRig& r, uint32_t pos0, uint32_t vlo) {
    kd::DFlashStepParamsDev sp{};
    sp.anchor_pos   = pos0;
    sp.valid_pos_lo = vlo;
    upload_bytes(r.sp.view(), &sp, sizeof(sp));
}

struct AttnOut {
    std::vector<uint8_t> a8, as, out;
    int32_t              rc = 0;
    bool operator==(const AttnOut& o) const { return rc == o.rc && a8 == o.a8 && as == o.as && out == o.out; }
};

struct AttnCall {
    uint32_t T = 1, pos0 = 0, vlo = 0, splits = 1;
    bool     use_dsp = false, causal = true, with_out = false;
};

// mode 0: legacy launcher; 1: P29W4 launcher with the rig counters (cap = cap_override or the rig cap); 2: P29W4, counters null.
AttnOut run_attn(const AttnRig& r, const DeviceBuffer& gq, const AttnCall& c, int mode, uint32_t cap_override = 0u) {
    void* const    hs  = gpu.st->native_handle();
    const uint64_t a8b = dq8::q8_act_bytes(c.T, r.q_dim), asb = dq8::q8_act_scale_bytes(c.T, r.q_dim);
    const uint64_t ob  = uint64_t(c.T) * r.q_dim * 2u;
    DeviceBuffer   a8 = filled(a8b, 0x5A), as = filled(asb, 0x5A), out = filled(ob, 0x5A);
    refill(r.ml, 0x3C);
    refill(r.acc, 0x3C);
    const void* dsp = c.use_dsp ? r.sp.dev_ptr() : nullptr;
    void*       op  = c.with_out ? out.dev_ptr() : nullptr;
    AttnOut     o;
    if (mode == 0) {
        o.rc = dq8::launch_dflash_block_attn_q8(hs, gq.dev_ptr(), r.gk.dev_ptr(), r.gv.dev_ptr(), r.ml.dev_ptr(), r.acc.dev_ptr(), op,
                                                a8.dev_ptr(), as.dev_ptr(), c.T, c.pos0, c.vlo, r.nq, r.nkv, 128u, r.ring, r.win,
                                                c.splits, dsp, c.causal);
    } else {
        o.rc = dq8::launch_dflash_block_attn_q8_p29w4(hs, gq.dev_ptr(), r.gk.dev_ptr(), r.gv.dev_ptr(), r.ml.dev_ptr(),
                                                      r.acc.dev_ptr(), op, a8.dev_ptr(), as.dev_ptr(), c.T, c.pos0, c.vlo, r.nq, r.nkv,
                                                      128u, r.ring, r.win, c.splits, dsp, c.causal,
                                                      mode == 2 ? nullptr : r.cnt.dev_ptr(), cap_override != 0u ? cap_override : r.cap);
    }
    sync();
    o.a8  = bytes_of(a8);
    o.as  = bytes_of(as);
    o.out = bytes_of(out);
    return o;
}

uint32_t eff_splits_of(const AttnRig& r, const AttnCall& c) {
    if (c.use_dsp) return c.splits;
    const uint32_t win_lo = (c.pos0 > (r.win - 1u)) ? (c.pos0 - (r.win - 1u)) : 0u;
    const uint32_t ctx_lo = std::max(win_lo, c.vlo);
    const uint32_t tot_k  = (c.pos0 + c.T > ctx_lo) ? (c.pos0 + c.T - ctx_lo) : 0u;
    const uint32_t gqa    = r.nq / r.nkv;
    return ref_choose_splits(tot_k, c.T, r.nkv * ((gqa + 3u) / 4u));
}

std::string attn_tag(const char* cfg, const AttnCall& c) {
    return std::string(cfg) + " T=" + std::to_string(c.T) + " pos0=" + std::to_string(c.pos0) + " vlo=" + std::to_string(c.vlo) +
           " splits=" + (c.use_dsp ? std::to_string(c.splits) : std::string("auto")) + " causal=" + (c.causal ? "1" : "0") +
           " out=" + (c.with_out ? "1" : "0");
}

bool attn_test() {
    const int f0 = g_failures;
    Rng       rg(0x29A4A77Eull);
    struct Cfg {
        uint32_t    nq, nkv, ring, win;
        const char* name;
    };
    struct Ctx {
        uint32_t pos0, vlo;
    };
    const Cfg cfgs[] = {{16u, 2u, 2112u, 2048u, "gqa8 ring2112"}, {16u, 4u, 2112u, 2048u, "gqa4 ring2112"},
                        {16u, 4u, 12u, 8u, "gqa4 ring12(slow)"}};
    const Ctx big[]  = {{16u, 0u}, {300u, 40u}, {1500u, 0u}, {2500u, 0u}};  // 2500 > ring: wrap
    const Ctx small[] = {{5u, 0u}, {30u, 3u}};                              // 30 > ring 12: wrap
    mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(1);
    uint64_t ncase = 0, nbad = 0, n1pass = 0;
    for (const Cfg& cf : cfgs) {
        const AttnRig r     = make_attn_rig(rg, cf.nq, cf.nkv, cf.ring, cf.win);
        const bool    sring = cf.ring < 16u;
        const uint32_t gqa  = cf.nq / cf.nkv;
        for (const bool causal : {true, false}) {
            for (const uint32_t T : {1u, 4u, 8u, 12u, 16u}) {
                const DeviceBuffer gq = dup(rand_bf16(rg, size_t(T) * r.q_dim, 1.0));
                const size_t       nctx = sring ? 2u : 4u;
                for (size_t ci = 0; ci < nctx; ++ci) {
                    const Ctx ctx = sring ? small[ci] : big[ci];
                    upload_sp(r, ctx.pos0, ctx.vlo);
                    for (const uint32_t ns : {1u, 4u, 8u, 12u, 0u}) {
                        AttnCall c;
                        c.T        = T;
                        c.pos0     = ctx.pos0;
                        c.vlo      = ctx.vlo;
                        c.use_dsp  = ns != 0u;
                        c.splits   = c.use_dsp ? ns : 1u;
                        c.causal   = causal;
                        c.with_out = ((T + ns + uint32_t(ci)) & 1u) == 0u;
                        const bool     wmma    = !causal && gqa <= 4u && gqa * T == 32u;  // core WMMA config: both reject
                        const uint32_t eff     = eff_splits_of(r, c);
                        const uint64_t exp1    = (!wmma && eff > 1u) ? 1u : 0u;
                        const uint64_t c1      = mq::qwen4_df_attn_1pass_p29w4_launches_for_test();
                        const uint64_t cw      = mq::q4_dflash_fuse_w16_launches_for_test();
                        const AttnOut  ref     = run_attn(r, gq, c, 0);
                        const AttnOut  fus     = run_attn(r, gq, c, 1);
                        const uint64_t d1      = mq::qwen4_df_attn_1pass_p29w4_launches_for_test() - c1;
                        const uint64_t dw      = mq::q4_dflash_fuse_w16_launches_for_test() - cw;
                        const bool     rc_ok   = wmma ? (ref.rc != 0 && fus.rc != 0) : (ref.rc == 0 && fus.rc == 0);
                        const bool     ok      = rc_ok && ref == fus && d1 == exp1 && dw == (wmma ? 0u : 2u) && all_zero_u32(r.cnt);
                        ++ncase;
                        n1pass += d1;
                        if (!ok) {
                            ++nbad;
                            std::fprintf(stderr, "  FAIL p29w4 ATTN %s: rc %d/%d a8 %d as %d out %d 1pass %llu (exp %llu) w16 +%llu\n",
                                         attn_tag(cf.name, c).c_str(), int(ref.rc), int(fus.rc), int(ref.a8 == fus.a8),
                                         int(ref.as == fus.as), int(ref.out == fus.out), static_cast<unsigned long long>(d1),
                                         static_cast<unsigned long long>(exp1), static_cast<unsigned long long>(dw));
                        }
                        CHECK(ok);
                    }
                }
            }
        }

        // >= 12 back-to-back one-pass launches WITHOUT touching the counters: the self-reset must hold every time.
        for (const uint32_t T : {4u, 16u}) {
            const DeviceBuffer gq  = dup(rand_bf16(rg, size_t(T) * r.q_dim, 1.0));
            const Ctx          ctx = sring ? small[1] : big[3];
            upload_sp(r, ctx.pos0, ctx.vlo);
            for (const uint32_t ns : {8u, 12u}) {
                AttnCall c;
                c.T        = T;
                c.pos0     = ctx.pos0;
                c.vlo      = ctx.vlo;
                c.use_dsp  = true;
                c.splits   = ns;
                c.with_out = true;
                const AttnOut  ref = run_attn(r, gq, c, 0);
                const uint64_t c1  = mq::qwen4_df_attn_1pass_p29w4_launches_for_test();
                bool           ok  = ref.rc == 0;
                for (uint32_t rep = 0; rep < 12u && ok; ++rep) {
                    const AttnOut fus = run_attn(r, gq, c, 1);
                    ok                = ok && fus == ref && all_zero_u32(r.cnt);
                }
                ok = ok && mq::qwen4_df_attn_1pass_p29w4_launches_for_test() == c1 + 12u;
                if (!ok) std::fprintf(stderr, "  FAIL p29w4 ATTN reps %s\n", attn_tag(cf.name, c).c_str());
                CHECK(ok);
            }
        }
    }

    // ---- HipGraph: one capture, 15 replays, == eager legacy; counters zero; the launch counter moves at capture only
    {
        const AttnRig      r  = make_attn_rig(rg, 16u, 2u, 2112u, 2048u);
        const uint32_t     T  = 16u;
        const DeviceBuffer gq = dup(rand_bf16(rg, size_t(T) * r.q_dim, 1.0));
        upload_sp(r, 2500u, 0u);
        AttnCall c;
        c.T        = T;
        c.pos0     = 2500u;
        c.use_dsp  = true;
        c.splits   = 12u;
        c.with_out = true;
        const AttnOut  ref = run_attn(r, gq, c, 0);
        void* const    hs  = gpu.st->native_handle();
        const uint64_t a8b = dq8::q8_act_bytes(T, r.q_dim), asb = dq8::q8_act_scale_bytes(T, r.q_dim);
        DeviceBuffer   a8 = filled(a8b, 0x5A), as = filled(asb, 0x5A), out = filled(uint64_t(T) * r.q_dim * 2u, 0x5A);
        sync();
        const uint64_t                c1 = mq::qwen4_df_attn_1pass_p29w4_launches_for_test();
        std::unique_ptr<HipGraphExec> gx;
        CHECK_OK(gpu.st->begin_capture());
        const int32_t rc = dq8::launch_dflash_block_attn_q8_p29w4(hs, gq.dev_ptr(), r.gk.dev_ptr(), r.gv.dev_ptr(), r.ml.dev_ptr(),
                                                                  r.acc.dev_ptr(), out.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), T, 0u, 0u,
                                                                  r.nq, r.nkv, 128u, r.ring, r.win, c.splits, r.sp.dev_ptr(), true,
                                                                  r.cnt.dev_ptr(), r.cap);
        CHECK_OK(gpu.st->end_capture(&gx));
        bool ok = rc == 0 && gx != nullptr && gx->valid() && mq::qwen4_df_attn_1pass_p29w4_launches_for_test() == c1 + 1u;
        for (uint32_t it = 0; it < 15u && ok; ++it) CHECK_OK(gpu.st->launch_graph(*gx));
        sync();
        AttnOut g;
        g.a8  = bytes_of(a8);
        g.as  = bytes_of(as);
        g.out = bytes_of(out);
        ok    = ok && g == ref && all_zero_u32(r.cnt) && mq::qwen4_df_attn_1pass_p29w4_launches_for_test() == c1 + 1u;
        if (!ok) std::fprintf(stderr, "  FAIL p29w4 ATTN 15-replay HipGraph\n");
        CHECK(ok);
        gx.reset();
    }

    // ---- fallbacks (== legacy, no one-pass launch) and invalid arguments
    {
        const AttnRig      r  = make_attn_rig(rg, 16u, 2u, 2112u, 2048u);
        const uint32_t     T  = 8u;
        const DeviceBuffer gq = dup(rand_bf16(rg, size_t(T) * r.q_dim, 1.0));
        upload_sp(r, 1500u, 0u);
        AttnCall c;
        c.T        = T;
        c.pos0     = 1500u;
        c.use_dsp  = true;
        c.splits   = 8u;
        c.with_out = true;
        const AttnOut  ref    = run_attn(r, gq, c, 0);
        const uint32_t groups = w4::p29w4_attn_groups(r.nq, r.nkv, T);
        const auto     no1    = [&](const char* what, const AttnOut& o, uint64_t c1) {
            const bool ok = o == ref && mq::qwen4_df_attn_1pass_p29w4_launches_for_test() == c1 && all_zero_u32(r.cnt);
            if (!ok) std::fprintf(stderr, "  FAIL p29w4 ATTN fallback %s\n", what);
            CHECK(ok);
        };
        uint64_t c1 = mq::qwen4_df_attn_1pass_p29w4_launches_for_test();
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(0);
        no1("knob 0", run_attn(r, gq, c, 1), c1);
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(1);
        no1("counters null", run_attn(r, gq, c, 2), c1);
        no1("cap < groups", run_attn(r, gq, c, 1, groups - 1u), c1);
        // MAGNETO_Q4_DF_KERN_P25 = 1: the P29W4 entry must run the P25 pair exactly like the legacy entry does
        mq::qwen4_dflash_set_kern_p25_override_for_test(1);
        const AttnOut ref25 = run_attn(r, gq, c, 0);
        c1                  = mq::qwen4_df_attn_1pass_p29w4_launches_for_test();
        const AttnOut fus25 = run_attn(r, gq, c, 1);
        mq::qwen4_dflash_set_kern_p25_override_for_test(0);
        const bool ok25 = ref25.rc == 0 && fus25 == ref25 && mq::qwen4_df_attn_1pass_p29w4_launches_for_test() == c1;
        if (!ok25) std::fprintf(stderr, "  FAIL p29w4 ATTN fallback P25\n");
        CHECK(ok25);
        // invalid shapes: rc != 0 from both entries, no launch
        void* const    hs = gpu.st->native_handle();
        DeviceBuffer   a8 = filled(dq8::q8_act_bytes(T, r.q_dim), 0), as = filled(dq8::q8_act_scale_bytes(T, r.q_dim), 0);
        const uint64_t cw = mq::q4_dflash_fuse_w16_launches_for_test();
        c1                = mq::qwen4_df_attn_1pass_p29w4_launches_for_test();
        const auto bad    = [&](uint32_t t, uint32_t hd, void* a8p) {
            return dq8::launch_dflash_block_attn_q8_p29w4(hs, gq.dev_ptr(), r.gk.dev_ptr(), r.gv.dev_ptr(), r.ml.dev_ptr(), r.acc.dev_ptr(),
                                                          nullptr, a8p, as.dev_ptr(), t, 100u, 0u, r.nq, r.nkv, hd, r.ring, r.win, 8u,
                                                          r.sp.dev_ptr(), true, r.cnt.dev_ptr(), r.cap) != 0;
        };
        CHECK(bad(T, 64u, a8.dev_ptr()));                                       // head_dim != 128
        CHECK(bad(17u, 128u, a8.dev_ptr()));                                    // T > 16
        CHECK(bad(T, 128u, static_cast<uint8_t*>(a8.dev_ptr()) + 4));           // a8 misaligned
        CHECK(dq8::launch_dflash_block_attn_q8_p29w4(hs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u,
                                                     0u, r.nq, r.nkv, 128u, r.ring, r.win, 8u, nullptr, true, r.cnt.dev_ptr(),
                                                     r.cap) == 0);  // T == 0: no-op
        sync();
        CHECK(mq::q4_dflash_fuse_w16_launches_for_test() == cw && mq::qwen4_df_attn_1pass_p29w4_launches_for_test() == c1);
        CHECK(all_zero_u32(r.cnt));
    }
    mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(-1);
    std::printf("  [p29w4] ATTN 1-pass == s1 + comb (%llu cases, %llu one-pass, reps, 15-replay HipGraph, fallbacks): %s\n",
                static_cast<unsigned long long>(ncase), static_cast<unsigned long long>(n1pass),
                nbad == 0 && g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ SWIGLU (1C)
struct QW4 {
    DeviceBuffer w, s;
    uint32_t     N = 0, K = 0;
};

QW4 make_qw4(Rng& rg, uint32_t N, uint32_t K) {
    QW4 q;
    q.N                    = N;
    q.K                    = K;
    const DeviceBuffer wbf = dup(rand_bf16(rg, size_t(N) * K, 0.05));
    q.w                    = dalloc(uint64_t(N) * K / 2u);
    q.s                    = dalloc(uint64_t(N) * (K / 32u) * 2u);
    CHECK(dq8::launch_quantize_weight_q4_0(gpu.st->native_handle(), wbf.dev_ptr(), q.w.dev_ptr(), q.s.dev_ptr(), N, K) == 0);
    sync();
    return q;
}

struct ActQ {
    DeviceBuffer a8, as;
    uint32_t     M = 0, K = 0;
};

// BF16 rows: random, row 1 zero (d == 0 guard), last row x 4096 -> Q8_0 activation (padded rows zero).
ActQ make_actq(Rng& rg, uint32_t M, uint32_t K) {
    std::vector<uint16_t> x = rand_bf16(rg, size_t(M) * K, 1.0);
    if (M >= 2u) std::fill(x.begin() + std::ptrdiff_t(K), x.begin() + std::ptrdiff_t(2u * K), uint16_t(0));
    if (M >= 3u) {
        for (uint32_t c = 0u; c < K; ++c) x[size_t(M - 1u) * K + c] = f2b(b2f(x[size_t(M - 1u) * K + c]) * 4096.0f);
    }
    ActQ a;
    a.M                  = M;
    a.K                  = K;
    const DeviceBuffer d = dup(x);
    a.a8                 = dalloc(uint64_t(pad16(M)) * K);
    a.as                 = dalloc(uint64_t(pad16(M)) * (K / 32u) * 4u);
    CHECK(dq8::launch_quantize_act_q8_0(gpu.st->native_handle(), d.dev_ptr(), a.a8.dev_ptr(), a.as.dev_ptr(), M, K) == 0);
    sync();
    return a;
}

struct GuOut {
    std::vector<uint8_t> q, s;
    uint64_t             p29 = 0, p27 = 0, w8 = 0;
    int32_t              rc  = 0;
};

// via_p29: k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29 with the W8 knob `w8`; else the legacy launcher.
GuOut run_gu(const QW4& w, const ActQ& a, int w8, bool via_p29) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t I   = w.N / 2u;
    const uint64_t qb  = uint64_t(pad16(a.M)) * I;
    const uint64_t sb  = uint64_t(pad16(a.M)) * (I / 32u) * 4u;
    mq::qwen4_set_df_swiglu_w8_p29w4_override_for_test(w8);
    mq::q4_dflash_reset_q4_opt_p29_launches_for_test();
    mq::q4_dflash_reset_fuse_p27_launches_for_test();
    mq::qwen4_reset_df_swiglu_w8_p29w4_launches_for_test();
    DeviceBuffer oq = filled(qb, 0xA5), os = filled(sb, 0xA5);
    GuOut        o;
    o.rc = via_p29 ? d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), oq.dev_ptr(),
                                                          os.dev_ptr(), a.M, I, w.K)
                   : dq8::launch_swiglu_gu_q4_0_to_q8(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), oq.dev_ptr(),
                                                      os.dev_ptr(), a.M, I, w.K);
    sync();
    o.p29 = mq::q4_dflash_q4_opt_p29_launches_for_test();
    o.p27 = mq::q4_dflash_fuse_p27_launches_for_test();
    o.w8  = mq::qwen4_df_swiglu_w8_p29w4_launches_for_test();
    o.q   = bytes_of(oq);
    o.s   = bytes_of(os);
    return o;
}

bool swiglu_test() {
    const int f0 = g_failures;
    Rng       rg(0x5A1E8B4Cull);
    struct Shape {
        uint32_t I, K;
    };
    const Shape shapes[] = {{6144u, 2048u}, {4096u, 2048u}, {96u, 512u}, {160u, 1536u}, {2048u, 2048u}};
    uint64_t    ncase = 0, nbad = 0, nw8 = 0;
    for (const Shape& sh : shapes) {
        const QW4 w = make_qw4(rg, 2u * sh.I, sh.K);
        for (const uint32_t M : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 12u, 16u}) {
            const ActQ     a       = make_actq(rg, M, sh.K);
            const uint64_t applies = d29::p29_swiglu_applies(M, sh.I, sh.K) ? 1u : 0u;
            const GuOut    ref     = run_gu(w, a, 0, false);
            const GuOut    off     = run_gu(w, a, 0, true);
            const GuOut    on      = run_gu(w, a, 1, true);
            const bool     eq      = ref.rc == 0 && off.rc == 0 && on.rc == 0 && off.q == ref.q && off.s == ref.s && on.q == ref.q &&
                            on.s == ref.s;
            const bool cnt = off.w8 == 0u && on.w8 == applies && on.p29 == off.p29 && on.p27 == off.p27 && ref.w8 == 0u;
            ++ncase;
            nw8 += on.w8;
            if (!(eq && cnt)) {
                ++nbad;
                std::fprintf(stderr, "  FAIL p29w4 SWIGLU I=%u K=%u M=%u: off=%d on=%d cnt=%d (w8 %llu, applies %llu)\n", sh.I, sh.K, M,
                             int(off.q == ref.q && off.s == ref.s), int(on.q == ref.q && on.s == ref.s), int(cnt),
                             static_cast<unsigned long long>(on.w8), static_cast<unsigned long long>(applies));
            }
            CHECK(eq && cnt);
        }
    }
    mq::qwen4_set_df_swiglu_w8_p29w4_override_for_test(-1);
    std::printf("  [p29w4] SWIGLU W8 == P29 16-wave == legacy (%llu cases, %llu W8 launches, padded rows, counters): %s\n",
                static_cast<unsigned long long>(ncase), static_cast<unsigned long long>(nw8),
                nbad == 0 && g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ SELECT (1B)
constexpr uint32_t kRowsCap  = 8u;
constexpr uint64_t kTabBytes = uint64_t(kRowsCap) * 16u * 4u;  // [8, 16] I32 / F32

struct SelBufs {
    DeviceBuffer flag, lid, lval, sid, sval, rid, rval, cp, cr, cf;
    DeviceBuffer m_ids, m_vals, f_ids, f_vals;      // merged tables (legacy / fused)
    DeviceBuffer r_k, r_ids, r_pr, f_k, f_ids_o, f_pr;  // packed selector outputs (legacy / fused)
    DeviceBuffer hproj, pred, succ, anchor;
    bool         init() {
        const auto fine = [](uint64_t bytes, DeviceBuffer* out) {
            Status s = gpu.dev->alloc_finegrained(bytes, out);
            if (!s.ok()) s = gpu.dev->alloc_device(bytes, out);
            CHECK_OK(s);
            return out->valid();
        };
        bool ok = fine(p2::kFlagBytes, &flag) && fine(kTabBytes, &rid) && fine(kTabBytes, &rval);
        lid     = dalloc(kTabBytes);
        lval    = dalloc(kTabBytes);
        sid     = dalloc(kTabBytes);
        sval    = dalloc(kTabBytes);
        cp      = dalloc(256u);
        cr      = dalloc(256u);
        cf      = dalloc(256u);
        m_ids   = dalloc(kTabBytes);
        m_vals  = dalloc(kTabBytes);
        f_ids   = dalloc(kTabBytes);
        f_vals  = dalloc(kTabBytes);
        r_k     = dalloc(256u);
        r_ids   = dalloc(256u);
        r_pr    = dalloc(256u);
        f_k     = dalloc(256u);
        f_ids_o = dalloc(256u);
        f_pr    = dalloc(256u);
        hproj   = dalloc(uint64_t(kRowsCap) * 256u * 4u);
        pred    = dalloc(uint64_t(kVocabCb) * 256u * 2u);
        succ    = dalloc(uint64_t(kVocabCb) * 256u * 2u);
        anchor  = dalloc(256u);
        ok      = ok && lid.valid() && pred.valid() && succ.valid() && anchor.valid();
        return ok;
    }
    void reset() {
        for (DeviceBuffer* b : {&flag, &cp, &cr, &cf, &rid, &rval}) refill(*b, 0);
        for (DeviceBuffer* b : {&m_ids, &m_vals, &f_ids, &f_vals, &r_k, &r_ids, &r_pr, &f_k, &f_ids_o, &f_pr}) refill(*b, 0x5A);
    }
};

struct SelCase {
    uint32_t k = 1, nr = 16, rank = 0, relax = 0, ign = 0, min_dk = 1;
    int      scn = 0;
    float    mult = 1.0f, softcap = 0.0f, tau = 0.0f, cut = 0.0f;
    int32_t  eos = -1, anchor = 100;
    bool     null_cb = false;
};

// Per-rank top-16 tables (rank-local ids, descending raw logits) for one scenario.
void make_tables(Rng& rg, const SelCase& c, std::vector<int32_t>& lid, std::vector<float>& lval, std::vector<int32_t>& rid,
                 std::vector<float>& rval) {
    const size_t n = size_t(kRowsCap) * 16u;
    lid.assign(n, 0);
    rid.assign(n, 0);
    lval.assign(n, 0.0f);
    rval.assign(n, 0.0f);
    for (uint32_t row = 0; row < kRowsCap; ++row) {
        float a = 6.0f + 0.1f * float(row), b = 6.0f + 0.1f * float(row);
        for (uint32_t i = 0; i < 16u; ++i) {
            const size_t o = size_t(row) * 16u + i;
            a -= static_cast<float>(0.05 + 0.6 * rg.uni());
            b -= static_cast<float>(0.05 + 0.6 * rg.uni());
            lval[o] = a;
            rval[o] = c.scn == 1 ? a : b;                         // cross-rank exact ties
            lid[o]  = int32_t(i * 97u + uint32_t(rg.u64() % 89u));  // < kOff1
            rid[o]  = int32_t(i * 101u + uint32_t(rg.u64() % 97u));
            if (c.scn == 4) {  // all-equal logits: the selector's (logit, id) tie-break decides (rank 0: pure id order)
                lval[o] = 1.0f;
                rval[o] = 1.0f;
            }
        }
        const size_t b0 = size_t(row) * 16u;
        if (c.scn == 2) {
            lval[b0 + 0]  = std::numeric_limits<float>::infinity();
            lval[b0 + 3]  = std::numeric_limits<float>::quiet_NaN();
            rval[b0 + 1]  = -std::numeric_limits<float>::infinity();
            rval[b0 + 2]  = std::numeric_limits<float>::quiet_NaN();
            rval[b0 + 15] = std::numeric_limits<float>::infinity();
        }
        if (c.scn == 3) {
            lid[b0 + 0] = -5000;                 // global id < 0: invalid for the selector
            rid[b0 + 0] = int32_t(kVocabCb);     // global id kVocabCb + kOff1 >= vocab_cb: invalid
            rid[b0 + 1] = int32_t(kVocabCb) - kOff1 - 1;  // == vocab_cb - 1: the last valid id
        }
    }
}

kd::DFlashSelectorLaunchArgs sel_args(const SelBufs& b, const SelCase& c, bool fused) {
    kd::DFlashSelectorLaunchArgs a{};
    a.cand_ids        = fused ? b.f_ids.dev_ptr() : b.m_ids.dev_ptr();
    a.cand_base       = fused ? b.f_vals.dev_ptr() : b.m_vals.dev_ptr();
    a.hidden_proj     = b.hproj.dev_ptr();
    a.pred_cb         = c.null_cb ? nullptr : b.pred.dev_ptr();
    a.succ_cb         = c.null_cb ? nullptr : b.succ.dev_ptr();
    a.anchor_ids      = b.anchor.dev_ptr();
    a.out_ids         = fused ? b.f_ids_o.dev_ptr() : b.r_ids.dev_ptr();
    a.out_probs       = fused ? b.f_pr.dev_ptr() : b.r_pr.dev_ptr();
    a.out_k           = fused ? b.f_k.dev_ptr() : b.r_k.dev_ptr();
    a.out_cand_probs  = nullptr;
    a.K_draft         = c.k;
    a.top_k           = 16u;
    a.rank            = c.rank;
    a.batch_count     = 1u;
    a.out_stride      = c.k;
    a.eos_token_id    = c.eos;
    a.ignore_eos_mask = c.ign;
    a.min_draft_k     = c.min_dk;
    a.vocab_cb        = kVocabCb;
    a.softcap         = c.softcap;
    a.step_tau        = c.tau;
    a.cum_cut         = c.cut;
    a.anchor_pos[0]   = 777u;
    a.stream_temp[0]  = 0.0f;
    a.d_step_params   = nullptr;
    return a;
}

struct SelOut {
    std::vector<uint8_t> ids, vals, k, oids, pr, ctrl;
    bool operator==(const SelOut& o) const {
        return ids == o.ids && vals == o.vals && k == o.k && oids == o.oids && pr == o.pr && ctrl == o.ctrl;
    }
};

SelOut read_sel(const SelBufs& b, bool fused) {
    SelOut o;
    o.ids  = bytes_of(fused ? b.f_ids : b.m_ids);
    o.vals = bytes_of(fused ? b.f_vals : b.m_vals);
    o.k    = bytes_of(fused ? b.f_k : b.r_k);
    o.oids = bytes_of(fused ? b.f_ids_o : b.r_ids);
    o.pr   = bytes_of(fused ? b.f_pr : b.r_pr);
    o.ctrl = dl<uint8_t>((fused ? b.cf : b.cr).view(), 24u);
    return o;
}

int32_t fused_select(void* hs, const SelBufs& b, const SelCase& c, uint64_t spin) {
    return w4::launch_dflash_p2p_wait_merge_select_p29w4(hs, b.flag.dev_ptr(), b.cf.dev_ptr(), spin, c.relax, b.lid.dev_ptr(),
                                                         b.lval.dev_ptr(), 0, b.rid.dev_ptr(), b.rval.dev_ptr(), kOff1, c.nr, c.mult,
                                                         b.f_ids.dev_ptr(), b.f_vals.dev_ptr(), c.k,
                                                         w4::p29w4_sel_args_from(sel_args(b, c, true)));
}

// Uploads the case data (and resets flags / ctrl words / poisons every output).
void load_case(Rng& rg, SelBufs& b, const SelCase& c) {
    std::vector<int32_t> lid, rid;
    std::vector<float>   lval, rval;
    make_tables(rg, c, lid, lval, rid, rval);
    b.reset();
    upload_bytes(b.lid.view(), lid.data(), kTabBytes);
    upload_bytes(b.lval.view(), lval.data(), kTabBytes);
    upload_bytes(b.sid.view(), rid.data(), kTabBytes);
    upload_bytes(b.sval.view(), rval.data(), kTabBytes);
    const int32_t anc = c.anchor;
    upload_bytes(b.anchor.view(), &anc, 4u);
    if (c.rank != 0u) {
        const std::vector<float> h = rand_f32(rg, size_t(kRowsCap) * c.rank, 1.0);
        upload_bytes(b.hproj.view(), h.data(), h.size() * 4u);
        const std::vector<uint16_t> pc = rand_bf16(rg, size_t(kVocabCb) * c.rank, 0.5);
        const std::vector<uint16_t> sc = rand_bf16(rg, size_t(kVocabCb) * c.rank, 0.5);
        upload_bytes(b.pred.view(), pc.data(), pc.size() * 2u);
        upload_bytes(b.succ.view(), sc.data(), sc.size() * 2u);
    }
}

// legacy: push -> wait_flag -> merge_top16 -> cand_select; fused: (the same landed data) -> fused select.
bool run_sel_case(Rng& rg, SelBufs& b, const SelCase& c, const char* tag) {
    void* const hs = gpu.st->native_handle();
    load_case(rg, b, c);
    const uint64_t s0 = mq::qwen4_df_sel_fast_p29w4_launches_for_test();
    const uint64_t m0 = mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test();
    bool ok = p2::launch_dflash_p2p_push_top16(hs, b.sid.dev_ptr(), b.sval.dev_ptr(), b.rid.dev_ptr(), b.rval.dev_ptr(), c.k,
                                               b.flag.dev_ptr(), b.cp.dev_ptr()) == 0;
    ok = ok && p2::launch_dflash_p2p_wait_flag(hs, b.flag.dev_ptr(), b.cr.dev_ptr(), kSpin, 0u) == 0;
    ok = ok && p2::launch_dflash_p2p_merge_top16(hs, b.lid.dev_ptr(), b.lval.dev_ptr(), 0, b.rid.dev_ptr(), b.rval.dev_ptr(), kOff1, c.nr,
                                                 c.mult, b.m_ids.dev_ptr(), b.m_vals.dev_ptr(), c.k) == 0;
    if (ok) kd::hip_launch_dflash_cand_select(hs, sel_args(b, c, false));
    ok = ok && fused_select(hs, b, c, kSpin) == 0;
    sync();
    const SelOut ro = read_sel(b, false), fo = read_sel(b, true);
    ok = ok && ro == fo && mq::qwen4_df_sel_fast_p29w4_launches_for_test() == s0 + 1u &&
         mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test() == m0 + 1u;
    uint32_t nk = 0;
    std::memcpy(&nk, fo.k.data(), 4u);
    ok = ok && nk <= c.k && (c.min_dk == 0u || nk >= 1u);  // min_draft_k == 1: step 0 is always emitted
    if (!ok) {
        std::fprintf(stderr,
                     "  FAIL p29w4 SELECT %s k=%u nr=%u scn=%d rank=%u null_cb=%d softcap=%g tau=%g cut=%g min_dk=%u mult=%g eos=%d ign=%u "
                     "anchor=%d relax=%u: merged %d/%d packed k %d ids %d probs %d ctrl %d nk=%u\n",
                     tag, c.k, c.nr, c.scn, c.rank, int(c.null_cb), double(c.softcap), double(c.tau), double(c.cut), c.min_dk,
                     double(c.mult), c.eos, c.ign, c.anchor, c.relax, int(ro.ids == fo.ids), int(ro.vals == fo.vals),
                     int(ro.k == fo.k), int(ro.oids == fo.oids), int(ro.pr == fo.pr), int(ro.ctrl == fo.ctrl), nk);
    }
    CHECK(ok);
    return ok;
}

bool select_test() {
    const int f0 = g_failures;
    Rng       rg(0x5E1EC7F4ull);
    SelBufs   b;
    if (!b.init()) {
        CHECK(false);
        return false;
    }
    void* const hs    = gpu.st->native_handle();
    uint64_t    ncase = 0, nbad = 0, cyc = 0;
    for (const uint32_t k : {1u, 2u, 5u, 8u}) {
        for (const uint32_t nr : {0u, 16u}) {
            for (int scn = 0; scn < 5; ++scn) {
                for (const uint32_t rank : {0u, 64u, 256u}) {
                    SelCase c;
                    c.k       = k;
                    c.nr      = nr;
                    c.scn     = scn;
                    c.rank    = rank;
                    c.null_cb = rank == 0u;  // rank 0: null codebooks (never dereferenced)
                    c.relax   = uint32_t(cyc & 1u);
                    c.mult    = (cyc % 3u == 2u) ? 0.5f : 1.0f;
                    c.softcap = (cyc % 4u == 1u) ? 20.0f : 0.0f;
                    switch (cyc % 5u) {  // (step_tau, cum_cut, min_draft_k)
                        case 1: c.tau = 0.5f; break;
                        case 2: c.cut = 0.3f; c.min_dk = 0u; break;
                        case 3: c.tau = 0.35f; c.cut = 0.2f; c.min_dk = 0u; break;
                        case 4: c.tau = 0.9f; c.cut = 0.9f; break;
                        default: break;
                    }
                    c.ign    = uint32_t((cyc / 2u) & 1u);
                    c.anchor = (cyc % 7u == 3u) ? -1 : int32_t(100u + cyc);
                    // EOS = a likely winner (row 1's local head id) for every third case, else none
                    c.eos = -1;
                    if (cyc % 3u == 0u) c.eos = int32_t(1u * 97u);  // a plausible local id; harmless when it never wins
                    if (c.min_dk == 0u && c.tau == 0.0f && c.cut == 0.0f) c.min_dk = 1u;
                    ++cyc;
                    ++ncase;
                    if (!run_sel_case(rg, b, c, "sweep")) ++nbad;
                }
            }
        }
    }
    // EOS hit for sure: rank 0, scn 4 (all-equal logits) => row 0's winner is the lowest global id of the merged table
    {
        SelCase c;
        c.k       = 8u;
        c.nr      = 16u;
        c.scn     = 4;
        c.null_cb = true;
        for (const uint32_t ign : {0u, 1u}) {
            c.ign = ign;
            // find the smallest id of row 0 from a dry legacy run, then rerun with that eos
            c.eos = -1;
            ++ncase;
            if (!run_sel_case(rg, b, c, "eos-probe")) ++nbad;
            std::vector<int32_t> ids = dl<int32_t>(b.r_ids.view(), 1u);
            c.eos                    = ids[0];
            ++ncase;
            if (!run_sel_case(rg, b, c, "eos-hit")) ++nbad;
        }
    }

    // ---- bounded-spin timeout: no push; the fused wait must set ctrl[2] bit 0 and advance ctrl[1] exactly like wait_flag
    {
        SelCase c;
        c.k       = 4u;
        c.nr      = 16u;
        c.null_cb = true;
        load_case(rg, b, c);
        bool ok = p2::launch_dflash_p2p_wait_flag(hs, b.flag.dev_ptr(), b.cr.dev_ptr(), 64u, 0u) == 0;
        ok      = ok && p2::launch_dflash_p2p_merge_top16(hs, b.lid.dev_ptr(), b.lval.dev_ptr(), 0, b.rid.dev_ptr(), b.rval.dev_ptr(), kOff1,
                                                          c.nr, c.mult, b.m_ids.dev_ptr(), b.m_vals.dev_ptr(), c.k) == 0;
        if (ok) kd::hip_launch_dflash_cand_select(hs, sel_args(b, c, false));
        ok = ok && fused_select(hs, b, c, 64u) == 0;
        sync();
        const SelOut ro = read_sel(b, false), fo = read_sel(b, true);
        uint64_t     cw[3] = {};
        std::memcpy(cw, fo.ctrl.data(), 24u);
        ok = ok && ro == fo && (cw[2] & 1u) == 1u && cw[1] == 1u;
        if (!ok) std::fprintf(stderr, "  FAIL p29w4 SELECT bounded-spin timeout parity\n");
        CHECK(ok);
        ++ncase;
        if (!ok) ++nbad;
    }

    // ---- 20-replay HipGraph (push + fused) on a fresh state == the eager legacy outputs; ctrl words advance once per replay
    {
        SelCase c;
        c.k    = 8u;
        c.nr   = 16u;
        c.rank = 64u;
        c.tau  = 0.35f;
        c.cut  = 0.2f;
        Rng rg2(0x6A9Full), rg3(0x6A9Full);
        if (!run_sel_case(rg2, b, c, "graph-ref")) ++nbad;
        const SelOut ref = read_sel(b, false);
        load_case(rg3, b, c);  // same seed => same data
        sync();
        const uint64_t                s0 = mq::qwen4_df_sel_fast_p29w4_launches_for_test();
        std::unique_ptr<HipGraphExec> gx;
        CHECK_OK(gpu.st->begin_capture());
        bool ok = p2::launch_dflash_p2p_push_top16(hs, b.sid.dev_ptr(), b.sval.dev_ptr(), b.rid.dev_ptr(), b.rval.dev_ptr(), c.k,
                                                   b.flag.dev_ptr(), b.cp.dev_ptr()) == 0;
        ok      = ok && fused_select(hs, b, c, kSpin) == 0;
        CHECK_OK(gpu.st->end_capture(&gx));
        ok = ok && gx != nullptr && gx->valid() && mq::qwen4_df_sel_fast_p29w4_launches_for_test() == s0 + 1u;
        for (uint32_t it = 0; it < 20u && ok; ++it) CHECK_OK(gpu.st->launch_graph(*gx));
        sync();
        const SelOut g = read_sel(b, true);
        uint64_t     cp[3] = {}, cw[3] = {};
        download_bytes(b.cp.view(), cp, 24u);
        std::memcpy(cw, g.ctrl.data(), 24u);
        ok = ok && g.ids == ref.ids && g.vals == ref.vals && g.k == ref.k && g.oids == ref.oids && g.pr == ref.pr && cp[0] == 20u &&
             cw[1] == 20u && cw[2] == 0u && mq::qwen4_df_sel_fast_p29w4_launches_for_test() == s0 + 1u;
        if (!ok) std::fprintf(stderr, "  FAIL p29w4 SELECT 20-replay HipGraph\n");
        CHECK(ok);
        gx.reset();
        ++ncase;
        if (!ok) ++nbad;
    }

    // ---- invalid arguments: rc != 0, nothing launched (counters unchanged, outputs untouched)
    {
        SelCase c;
        c.k       = 4u;
        c.nr      = 16u;
        c.null_cb = true;
        load_case(rg, b, c);
        sync();
        const uint64_t s0  = mq::qwen4_df_sel_fast_p29w4_launches_for_test();
        const auto     bad = [&](const kd::DFlashSelectorLaunchArgs& a, uint32_t k, uint32_t nr) {
            return w4::launch_dflash_p2p_wait_merge_select_p29w4(hs, b.flag.dev_ptr(), b.cf.dev_ptr(), 64u, 0u, b.lid.dev_ptr(),
                                                                 b.lval.dev_ptr(), 0, b.rid.dev_ptr(), b.rval.dev_ptr(), kOff1, nr, 1.0f,
                                                                 b.f_ids.dev_ptr(), b.f_vals.dev_ptr(), k, w4::p29w4_sel_args_from(a)) != 0;
        };
        kd::DFlashSelectorLaunchArgs a = sel_args(b, c, true);
        CHECK(bad(a, 4u, 8u));  // n_remote
        a.K_draft = 0u;
        CHECK(bad(a, 0u, 16u));  // k == 0
        a.K_draft = 9u;
        CHECK(bad(a, 9u, 16u));  // k > 8
        a                = sel_args(b, c, true);
        a.stream_temp[0] = 0.7f;
        CHECK(bad(a, 4u, 16u));  // sampled
        a      = sel_args(b, c, true);
        a.rank = 6u;
        c.null_cb = false;
        a.pred_cb = b.pred.dev_ptr();
        a.succ_cb = b.succ.dev_ptr();
        CHECK(bad(a, 4u, 16u));  // rank % 4
        a       = sel_args(b, c, true);
        a.top_k = 8u;
        CHECK(bad(a, 4u, 16u));  // top_k < 16
        a               = sel_args(b, c, true);
        a.d_step_params = b.anchor.dev_ptr();
        CHECK(bad(a, 4u, 16u));  // device step params
        a                = sel_args(b, c, true);
        a.out_cand_probs = b.f_pr.dev_ptr();
        CHECK(bad(a, 4u, 16u));  // per-candidate probs
        a         = sel_args(b, c, true);
        a.rank    = 64u;
        a.pred_cb = nullptr;
        CHECK(bad(a, 4u, 16u));  // rank > 0 with a null codebook
        sync();
        const SelOut fo  = read_sel(b, true);
        bool         unt = mq::qwen4_df_sel_fast_p29w4_launches_for_test() == s0;
        for (const uint8_t x : fo.k) unt = unt && x == 0x5Au;
        for (const uint8_t x : fo.ids) unt = unt && x == 0x5Au;
        uint64_t cw[3] = {};
        std::memcpy(cw, fo.ctrl.data(), 24u);
        unt = unt && cw[0] == 0u && cw[1] == 0u && cw[2] == 0u;
        CHECK(unt);
    }
    std::printf("  [p29w4] SELECT fused wait+merge+cand_select == legacy triple (%llu cases, timeout, 20-replay HipGraph, invalid): %s\n",
                static_cast<unsigned long long>(ncase), nbad == 0 && g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ entry
bool run_all() {
    Guard     guard;
    const int f0 = g_failures;
    std::printf("[p29w4] DFlash2 fast paths (1A one-pass attention, 1B fused wait+merge+select, 1C 8-wave swiglu)\n");
    knob_test();
    Guard::pin();
    attn_test();
    Guard::pin();
    swiglu_test();
    Guard::pin();
    select_test();
    sync();
    return g_failures == f0;
}

} // namespace p29w4_dflash_test

[[maybe_unused]] inline bool qwen4_p29w4_dflash_gpu_test() { return p29w4_dflash_test::run_all(); }
[[maybe_unused]] inline bool run_p29w4_dflash_tests() { return qwen4_p29w4_dflash_gpu_test(); }
