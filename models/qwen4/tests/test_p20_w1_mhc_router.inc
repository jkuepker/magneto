// models/qwen4/tests/test_p20_w1_mhc_router.inc -- [P20-W1] mHC INT8 WMMA decode (MAGNETO_Q4_HC_DOWN_WMMA_P20 /
// MAGNETO_Q4_HC_UP_WMMA_P20) + no-split fused router (MAGNETO_Q4_ROUTER_NO_SPLIT_P20) tests (gfx1201).
//
// Included inside the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after the other test_p1x_*.inc files; it uses the harness
// helpers `gpu`, `dalloc`, `dup`, `dl`, `upload_bytes`, `sync`, `CHECK`, `CHECK_OK`, `check_bits`, `Rng`, `rand_bf16`, `uni_bf16`,
// `b2f`, `f2b`). Entry point: `void test_p20_w1_mhc_router_gpu();` (call it from main). Every override is restored to -1 on exit.
//
// mHC (production geometry, per-row INT8 shadows; pins: DU_64WG / DEC_WMMA_P17 / WMMA_EXACT / MT_WMMA / INT8_DIRECT off, the legacy
// T1_VEC16 / X_MTILE / MT_OPT / MT_WIDE knobs on, DEC_W10 / W12 / W15 / DOWN_P18 / UP_P18 overrides at -1, MT8 = 1 = the default, so
// the fused SIMT norm + down kernels MUST be bypassed; skipped when an opt-in legacy decode env knob -- MAGNETO_Q4_HC_DEC_W15 / _W12 /
// _UP_P18 -- is set, because P20 then yields by design):
//   A. knobs (-1 / 0 / 1, default on), the dispatch predicate (T = 1..16 only, precedence of the opt-in paths, yield to ANY explicit
//      DEC_W10 / W12 / W15 / DOWN_P18 / UP_P18 override value, geometry, workspace).
//   B. rows_exact 0-bit-diff (x, mixer x, inj, dws, hn): T = 1..16 launches == the rows of the T = 16 launch; every T = 1 row == its
//      row of T = 16 and of an offset T = 13 launch; launch_hc_read == launch_hc_norm_w32_x + launch_hc_read_from_hn; launch_hc_write_read
//      (BF16 / F32 y) T = 1 / 2 / 8 / 13 == rows of T = 16, and == launch_hc_read of the post-write residual; MT8 = 0 == MT8 = 1;
//      exact host launch counters (P20 ran for EVERY T, incl. T = 1).
//   C. accuracy vs legacy (both overrides 0): hn / inj / post-write h bit-exact (inj keeps the legacy SIMT arithmetic), the all-zero
//      row bit-exact, dws / x / mixer x within 2e-2 (x: beyond one bf16 ulp) on the regular + all-negative rows, the outlier row
//      finite (error printed); down-only (1, 0) / up-only (0, 1) modes: the untouched half bit-exact, rows_exact.
//   D. randomized property test: 24 trials, random T in 1..16 with random (repeated) pool rows: row r == the pool row launched alone.
//   E. HipGraph: launch_hc_write_read + launch_hc_mixer + launch_hc_read_from_hn captured at T = 1 / 13, 8 / 32 replays with fresh
//      inputs and 0xFF-poisoned workspaces == eager, bit for bit; counters advance at capture only.
// Router (E = 256, K = 2048, w15 workspace):
//   F. knob; P20 (via the w15 launcher AND launch_q4_router_topk_p20) == w15 bit for bit (logits, ids, weights) for m = 1..16,
//      renorm on / off, topk = 1..8; rows_exact (m = 1..16, every token alone, offset m = 13); tail == launch_q4_topk_softmax_fast
//      on the same logits; exact tie order (10 identical expert rows -> the 8 lowest ids; all-zero x row -> ids 0..7, weight 1/8 or
//      1/256 exactly); done[0..16] == 0 after EVERY launch / replay (self-reset, no memset); HipGraph capture + 40 / 8 replays with
//      fresh x == eager w15; argument validation (no launch, no counter bump).

} // namespace
namespace magneto::qwen4 {
void     qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void     qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
bool     q4_hc_down_wmma_p20_enabled() noexcept;
bool     q4_hc_up_wmma_p20_enabled() noexcept;
bool     hc_down_wmma_p20_supported(const HcWeights& w, const DeviceView& workspace, uint32_t num_tokens, bool with_inj) noexcept;
bool     hc_up_wmma_p20_supported(const HcWeights& w, uint32_t num_tokens) noexcept;
uint64_t qwen4_hc_down_wmma_p20_launches_for_test() noexcept;
uint64_t qwen4_hc_up_wmma_p20_launches_for_test() noexcept;
void     qwen4_hc_reset_p20_launches_for_test() noexcept;
void     qwen4_hc_set_dec_w10_override_for_test(int mode);  // defined in qwen4_mhc.hip (also declared by older .inc files)
void     qwen4_hc_set_dec_w12_override_for_test(int mode);  // defined in qwen4_mhc.hip (also declared by older .inc files)
void     qwen4_router_set_no_split_p20_override_for_test(int mode);
bool     q4_router_no_split_p20_enabled() noexcept;
uint64_t q4_router_no_split_p20_launches_for_test() noexcept;
Status   launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t topk, bool renorm);
} // namespace magneto::qwen4
namespace {

constexpr uint32_t p20_w1_kNoRow = 0xFFFFFFFFu;

struct P20W1HcOut {
    std::vector<uint16_t> x;     // launch_hc_read / launch_hc_write_read / launch_hc_read_from_hn x  [T, H]
    std::vector<uint16_t> xm;    // launch_hc_mixer x                                                 [T, H]
    std::vector<uint16_t> hres;  // launch_hc_write_read post-write residual h                        [T, N]
    std::vector<float>    inj;   // [T, HC]
    std::vector<float>    dws;   // [T, LR]
    std::vector<float>    hn;    // [T, N]
};

struct P20W1RouterOut {
    std::vector<float>   lg;
    std::vector<int32_t> ids;
    std::vector<float>   wts;
};

// Restores every override this file touches (RAII: also on early exits).
struct P20W1Reset {
    ~P20W1Reset() {
        qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
        qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
        qwen4_router_set_no_split_p20_override_for_test(-1);
        q4_router_set_p18_override_for_test(-1);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        qwen4_hc_set_du_64wg_p17_override_for_test(-1);
        qwen4_hc_set_dec_w15_override_for_test(-1);
        qwen4_hc_set_dec_w12_override_for_test(-1);
        qwen4_hc_set_dec_w10_override_for_test(-1);
        q4_set_hc_down_p18_override_for_test(-1);
        q4_set_hc_up_p18_override_for_test(-1);
        hc_set_mt8_override_for_test(-1);
        hc_set_mt_opt_override_for_test(-1);
        hc_set_mt_wide_override_for_test(-1);
        hc_set_mt_wmma_override_for_test(-1);
        hc_set_fuse_write_norm_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(-1);
        hc_set_int8_direct_override_for_test(-1);
        hc_set_t1_vec16_override_for_test(-1);
        hc_set_x_mtile_override_for_test(-1);
        hc_set_norm_x_override_for_test(-1);
    }
};

[[maybe_unused]] void p20_w1_set_hc(int down, int up) {
    qwen4_mhc_set_down_wmma_p20_override_for_test(down);
    qwen4_mhc_set_up_wmma_p20_override_for_test(up);
}

[[maybe_unused]] void p20_w1_expect_launches(const std::string& tag, uint64_t want_down, uint64_t want_up) {
    const uint64_t got_down = qwen4_hc_down_wmma_p20_launches_for_test();
    const uint64_t got_up   = qwen4_hc_up_wmma_p20_launches_for_test();
    if (got_down != want_down || got_up != want_up) {
        std::fprintf(stderr, "  FAIL p20w1 launch counters%s: down %llu (want %llu), up %llu (want %llu)\n", tag.c_str(),
                     static_cast<unsigned long long>(got_down), static_cast<unsigned long long>(want_down),
                     static_cast<unsigned long long>(got_up), static_cast<unsigned long long>(want_up));
    }
    CHECK(got_down == want_down && got_up == want_up);
}

[[maybe_unused]] size_t p20_w1_nonfinite_bf16(const std::vector<uint16_t>& v) {
    size_t n = 0;
    for (const uint16_t u : v) n += std::isfinite(b2f(u)) ? 0u : 1u;
    return n;
}

[[maybe_unused]] size_t p20_w1_nonfinite_f32(const std::vector<float>& v) {
    size_t n = 0;
    for (const float f : v) n += std::isfinite(f) ? 0u : 1u;
    return n;
}

[[maybe_unused]] bool p20_w1_finite(const P20W1HcOut& o) {
    return p20_w1_nonfinite_bf16(o.x) == 0u && p20_w1_nonfinite_bf16(o.xm) == 0u && p20_w1_nonfinite_bf16(o.hres) == 0u &&
           p20_w1_nonfinite_f32(o.inj) == 0u && p20_w1_nonfinite_f32(o.dws) == 0u && p20_w1_nonfinite_f32(o.hn) == 0u;
}

// max |a - b| over rows [0, rows) of [rows, per] F32 vectors, skipping row `skip` (p20_w1_kNoRow: none).
[[maybe_unused]] double p20_w1_max_abs_rows(const std::vector<float>& a, const std::vector<float>& b, size_t per, uint32_t rows,
                                            uint32_t skip) {
    double m = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (r == skip) continue;
        for (size_t i = size_t(r) * per; i < size_t(r + 1u) * per && i < a.size() && i < b.size(); ++i) {
            m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
        }
    }
    return m;
}

// bf16: max |a - b| beyond one bf16 ulp (2^-7 relative) of the larger magnitude, rows [0, rows) except `skip`.
[[maybe_unused]] double p20_w1_max_excess_bf16_rows(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t per,
                                                    uint32_t rows, uint32_t skip) {
    double m = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (r == skip) continue;
        for (size_t i = size_t(r) * per; i < size_t(r + 1u) * per && i < a.size() && i < b.size(); ++i) {
            const double fa = b2f(a[i]), fb = b2f(b[i]);
            m = std::max(m, std::fabs(fa - fb) - 0.0078125 * std::max(std::fabs(fa), std::fabs(fb)));
        }
    }
    return m;
}

// =====================================================================================================================
// mHC
// =====================================================================================================================
[[maybe_unused]] void p20_w1_test_mhc() {
    std::printf("[p20-w1] mHC HC_DOWN_WMMA_P20 / HC_UP_WMMA_P20 (INT8 WMMA, T = 1..16): rows_exact / parity / graph\n");
    P20W1Reset reset_guard;

    // ======================================================================== A. knobs + dispatch predicate
    qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    CHECK(!q4_hc_down_wmma_p20_enabled());
    qwen4_mhc_set_down_wmma_p20_override_for_test(1);
    CHECK(q4_hc_down_wmma_p20_enabled());
    qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_DOWN_WMMA_P20") == nullptr) CHECK(!q4_hc_down_wmma_p20_enabled());
    qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    CHECK(!q4_hc_up_wmma_p20_enabled());
    qwen4_mhc_set_up_wmma_p20_override_for_test(1);
    CHECK(q4_hc_up_wmma_p20_enabled());
    qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_HC_UP_WMMA_P20") == nullptr) CHECK(!q4_hc_up_wmma_p20_enabled());

    // Opt-in legacy decode knobs enabled through the environment make P20 yield by design (precedence): nothing below would run P20.
    for (const char* opt_in : {"MAGNETO_Q4_HC_DEC_W15", "MAGNETO_Q4_HC_DEC_W12", "MAGNETO_Q4_HC_UP_P18"}) {
        const char* ev = std::getenv(opt_in);
        if (ev != nullptr && *ev != '\0' && std::strcmp(ev, "0") != 0) {
            std::printf("  p20w1 mHC: %s=%s set (opt-in legacy decode wins over P20) -> mHC part skipped\n", opt_in, ev);
            return;
        }
    }

    Rng          rg(0x20A1C0DEULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;

    // Down weights scaled 1 / sqrt(N) (pre-activation std ~ 0.3) as in the P17 decode test: the activation-INT8 error stays far
    // inside the 2e-2 parity bound.
    const auto nw_b = uni_bf16(rg, N, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, LR * N, 1.0 / std::sqrt(static_cast<double>(N)));
    const auto wu_b = rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR)));
    const auto wi_b = rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N)));
    auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto       dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights hw{dnw.view(),    dwd.view(),   dwu.view(),    dwi.view(),  dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(), uint32_t(H),   uint32_t(HC), uint32_t(LR)};

    // Pins: the default mode-0 SIMT dispatch around P20 (MT8 = 1 is the default and fuses norm + down: P20 must bypass it). The
    // legacy decode-dispatch overrides (DEC_W10 / W12 / W15, DOWN_P18 / UP_P18) stay at -1: ANY explicit value makes P20 yield.
    qwen4_hc_set_dec_w15_override_for_test(-1);
    qwen4_hc_set_dec_w12_override_for_test(-1);
    qwen4_hc_set_dec_w10_override_for_test(-1);
    q4_set_hc_down_p18_override_for_test(-1);
    q4_set_hc_up_p18_override_for_test(-1);
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_mt_wmma_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(1);
    hc_set_mt_wide_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);

    {  // dispatch predicate
        auto ws16 = dalloc(hc_workspace_bytes(16u));
        p20_w1_set_hc(1, 1);
        for (uint32_t T = 1u; T <= 16u; ++T) {
            CHECK(hc_down_wmma_p20_supported(hw, ws16.view(), T, true) && hc_down_wmma_p20_supported(hw, ws16.view(), T, false));
            CHECK(hc_up_wmma_p20_supported(hw, T));
        }
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 0u, true) && !hc_up_wmma_p20_supported(hw, 0u));
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 17u, true) && !hc_up_wmma_p20_supported(hw, 17u));
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(0, 4096u), 16u, true));  // partial region does not fit
        // Explicit opt-in experimental paths win; any legacy default knob off keeps the legacy kernels.
        q4_set_hc_dec_wmma_p17_override_for_test(1);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 8u, true) && !hc_up_wmma_p20_supported(hw, 8u));
        q4_set_hc_dec_wmma_p17_override_for_test(0);
        qwen4_hc_set_du_64wg_p17_override_for_test(1);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 1u, true) && !hc_up_wmma_p20_supported(hw, 1u));
        qwen4_hc_set_du_64wg_p17_override_for_test(0);
        hc_set_wmma_exact_override_for_test(1);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 4u, true) && !hc_up_wmma_p20_supported(hw, 4u));
        hc_set_wmma_exact_override_for_test(0);
        hc_set_mt_wmma_override_for_test(1);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 12u, true) && !hc_up_wmma_p20_supported(hw, 12u));
        hc_set_mt_wmma_override_for_test(0);
        hc_set_t1_vec16_override_for_test(0);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 1u, true) && !hc_up_wmma_p20_supported(hw, 1u));
        hc_set_t1_vec16_override_for_test(1);
        hc_set_x_mtile_override_for_test(0);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 2u, true) && !hc_up_wmma_p20_supported(hw, 2u));
        hc_set_x_mtile_override_for_test(1);
        hc_set_mt_opt_override_for_test(0);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 2u, true) && !hc_up_wmma_p20_supported(hw, 2u));
        hc_set_mt_opt_override_for_test(1);
        // Explicitly requested legacy decode dispatch: any override value (0 or 1) of DEC_W10 / W12 / W15 / DOWN_P18 / UP_P18 makes
        // P20 yield (older tests that pin / count those kernels keep them); -1 restores P20.
        const auto pinned_yields = [&](void (*set_fn)(int), const char* name) {
            for (const int v : {0, 1}) {
                set_fn(v);
                const bool dn_on = hc_down_wmma_p20_supported(hw, ws16.view(), 8u, true);
                const bool up_on = hc_up_wmma_p20_supported(hw, 8u);
                if (dn_on || up_on) std::fprintf(stderr, "  FAIL p20w1 P20 did not yield to %s override %d\n", name, v);
                CHECK(!dn_on && !up_on);
            }
            set_fn(-1);
            CHECK(hc_down_wmma_p20_supported(hw, ws16.view(), 8u, true) && hc_up_wmma_p20_supported(hw, 8u));
        };
        pinned_yields(&qwen4_hc_set_dec_w15_override_for_test, "DEC_W15");
        pinned_yields(&qwen4_hc_set_dec_w12_override_for_test, "DEC_W12");
        pinned_yields(&qwen4_hc_set_dec_w10_override_for_test, "DEC_W10");
        pinned_yields(&q4_set_hc_down_p18_override_for_test, "DOWN_P18");
        pinned_yields(&q4_set_hc_up_p18_override_for_test, "UP_P18");
        HcWeights no_dn = hw;
        no_dn.w_down_i8 = DeviceView{};
        CHECK(!hc_down_wmma_p20_supported(no_dn, ws16.view(), 8u, false) && hc_up_wmma_p20_supported(no_dn, 8u));
        HcWeights no_up = hw;
        no_up.w_up_s = DeviceView{};
        CHECK(!hc_up_wmma_p20_supported(no_up, 8u) && hc_down_wmma_p20_supported(no_up, ws16.view(), 8u, true));
        HcWeights no_inj = hw;
        no_inj.w_inj = DeviceView{};
        CHECK(!hc_down_wmma_p20_supported(no_inj, ws16.view(), 8u, true) && hc_down_wmma_p20_supported(no_inj, ws16.view(), 8u, false));
        p20_w1_set_hc(0, 0);
        CHECK(!hc_down_wmma_p20_supported(hw, ws16.view(), 8u, true) && !hc_up_wmma_p20_supported(hw, 8u));
        p20_w1_set_hc(-1, -1);
    }

    // ---- inputs: a 24-row pool (rows 5 / 9 / 12 = all-zero / all-negative / outliers) ----
    constexpr uint32_t kP20Pool    = 24u;
    constexpr uint32_t kP20ZeroRow = 5u, kP20NegRow = 9u, kP20OutRow = 12u;
    std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kP20Pool) * N, 1.5);
    for (size_t i = 0; i < N; ++i) {
        hpool[size_t(kP20ZeroRow) * N + i] = 0u;
        hpool[size_t(kP20NegRow) * N + i]  = f2b(-std::fabs(b2f(hpool[size_t(kP20NegRow) * N + i])));
    }
    hpool[size_t(kP20OutRow) * N + 1u * H + 77u]  = f2b(300.0f);   // stream 1 outlier
    hpool[size_t(kP20OutRow) * N + 3u * H + 5u]   = f2b(-250.0f);  // stream 3 outlier
    hpool[size_t(kP20OutRow) * N + 0u * H + 999u] = f2b(1.0e-6f);  // tiny value next to normal ones
    auto       dpool  = dup(hpool);
    const auto hv     = [&](uint32_t t0, uint32_t nt) { return dpool.view(uint64_t(t0) * N * 2u, uint64_t(nt) * N * 2u); };
    const auto yb_all = rand_bf16(rg, size_t(kP20Pool) * H, 0.5);
    std::vector<float> yf_all(size_t(kP20Pool) * H), inj_all(size_t(kP20Pool) * HC);
    for (auto& v : yf_all) v = static_cast<float>(rg.gauss() * 0.5);
    for (auto& g : inj_all) g = static_cast<float>(rg.uni() * 2.0);

    // launch_hc_read (inj) + launch_hc_mixer (no inj) on `hview` (read-only), 0xFF-poisoned workspace / outputs. Counters: the P20
    // down / up ran once per collapse (2 + 2) when on, never when off.
    const auto run_read = [&](const DeviceView& hview, uint32_t nt, int dn, int up) {
        P20W1HcOut     o;
        auto           dx = dalloc(size_t(nt) * H * 2u), dxm = dalloc(size_t(nt) * H * 2u), dinj = dalloc(size_t(nt) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(nt);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(nt) * H * 2u));
        CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(nt) * H * 2u));
        CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFF, uint64_t(nt) * HC * 4u));
        p20_w1_set_hc(dn, up);
        qwen4_hc_reset_p20_launches_for_test();
        CHECK_OK(launch_hc_read(*gpu.st, hw, hview, dx.view(), dinj.view(), ws.view(), nt));
        sync();
        const uint64_t hn_bytes = q4_align256(uint64_t(nt) * N * 4u);
        o.hn                    = dl<float>(ws.view(0, uint64_t(nt) * N * 4u), size_t(nt) * N);
        o.dws                   = dl<float>(ws.view(hn_bytes, uint64_t(nt) * LR * 4u), size_t(nt) * LR);
        CHECK_OK(launch_hc_mixer(*gpu.st, hw, hview, dxm.view(), ws.view(), nt));
        sync();
        p20_w1_expect_launches(" read+mixer T=" + std::to_string(nt) + " dn=" + std::to_string(dn) + " up=" + std::to_string(up),
                               dn != 0 ? 2u : 0u, up != 0 ? 2u : 0u);
        p20_w1_set_hc(-1, -1);
        o.x   = dl<uint16_t>(dx.view(), size_t(nt) * H);
        o.xm  = dl<uint16_t>(dxm.view(), size_t(nt) * H);
        o.inj = dl<float>(dinj.view(), size_t(nt) * HC);
        return o;
    };
    // launch_hc_norm_w32_x + launch_hc_read_from_hn (the TP = 2 decode pair; inj always on). Counters 1 + 1.
    const auto run_rfh = [&](const DeviceView& hview, uint32_t nt, int dn, int up) {
        P20W1HcOut     o;
        auto           dx = dalloc(size_t(nt) * H * 2u), dinj = dalloc(size_t(nt) * HC * 4u);
        const uint64_t wsb = hc_workspace_bytes(nt);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(nt) * H * 2u));
        p20_w1_set_hc(dn, up);
        qwen4_hc_reset_p20_launches_for_test();
        CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, hview, ws.view(), nt));
        CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dx.view(), dinj.view(), ws.view(), nt));
        sync();
        p20_w1_expect_launches(" read_from_hn T=" + std::to_string(nt), dn != 0 ? 1u : 0u, up != 0 ? 1u : 0u);
        p20_w1_set_hc(-1, -1);
        const uint64_t hn_bytes = q4_align256(uint64_t(nt) * N * 4u);
        o.x                     = dl<uint16_t>(dx.view(), size_t(nt) * H);
        o.inj                   = dl<float>(dinj.view(), size_t(nt) * HC);
        o.hn                    = dl<float>(ws.view(0, uint64_t(nt) * N * 4u), size_t(nt) * N);
        o.dws                   = dl<float>(ws.view(hn_bytes, uint64_t(nt) * LR * 4u), size_t(nt) * LR);
        return o;
    };
    // launch_hc_write_read on pool rows [t0, t0 + nt) (fresh uploads: in-place launch). hres = post-write residual h. Counters 1 + 1.
    const auto run_wr = [&](uint32_t t0, uint32_t nt, bool ybf, int dn, int up) {
        P20W1HcOut                  o;
        const std::vector<uint16_t> h0(hpool.begin() + ptrdiff_t(size_t(t0) * N), hpool.begin() + ptrdiff_t(size_t(t0 + nt) * N));
        const std::vector<uint16_t> ybs(yb_all.begin() + ptrdiff_t(size_t(t0) * H), yb_all.begin() + ptrdiff_t(size_t(t0 + nt) * H));
        const std::vector<float>    yfs(yf_all.begin() + ptrdiff_t(size_t(t0) * H), yf_all.begin() + ptrdiff_t(size_t(t0 + nt) * H));
        const std::vector<float>    ijs(inj_all.begin() + ptrdiff_t(size_t(t0) * HC),
                                        inj_all.begin() + ptrdiff_t(size_t(t0 + nt) * HC));
        auto dhh = dup(h0), dinj = dup(ijs), dyb = dup(ybs), dyf = dup(yfs), dx = dalloc(size_t(nt) * H * 2u);
        const uint64_t wsb = hc_write_read_workspace_bytes(nt);
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(nt) * H * 2u));
        const DeviceView yv = ybf ? dyb.view() : dyf.view();
        const Q4DType    yt = ybf ? Q4DType::BF16 : Q4DType::F32;
        CHECK(hc_write_read_supported(hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), nt));
        p20_w1_set_hc(dn, up);
        qwen4_hc_reset_p20_launches_for_test();
        CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), yv, yt, dinj.view(), dx.view(), ws.view(), nt));
        sync();
        p20_w1_expect_launches(" write_read T=" + std::to_string(nt), dn != 0 ? 1u : 0u, up != 0 ? 1u : 0u);
        p20_w1_set_hc(-1, -1);
        const uint64_t hn_bytes = q4_align256(uint64_t(nt) * N * 4u);
        o.hres                  = dl<uint16_t>(dhh.view(), size_t(nt) * N);
        o.x                     = dl<uint16_t>(dx.view(), size_t(nt) * H);
        o.inj                   = dl<float>(dinj.view(), size_t(nt) * HC);
        o.hn                    = dl<float>(ws.view(0, uint64_t(nt) * N * 4u), size_t(nt) * N);
        o.dws                   = dl<float>(ws.view(hn_bytes, uint64_t(nt) * LR * 4u), size_t(nt) * LR);
        return o;
    };

    // rows [a0, a0 + rows) of `a` == rows [b0, b0 + rows) of `b`, bit for bit, for every field present in both.
    const auto same_rows = [&](const std::string& tag, const P20W1HcOut& a, size_t a0, const P20W1HcOut& b, size_t b0,
                               size_t rows) {
        if (!a.x.empty() && !b.x.empty()) {
            check_bits(("p20w1 hc x" + tag).c_str(), &a.x[a0 * H], &b.x[b0 * H], rows * H * 2u);
        }
        if (!a.xm.empty() && !b.xm.empty()) {
            check_bits(("p20w1 hc mixer x" + tag).c_str(), &a.xm[a0 * H], &b.xm[b0 * H], rows * H * 2u);
        }
        if (!a.hres.empty() && !b.hres.empty()) {
            check_bits(("p20w1 hc write h" + tag).c_str(), &a.hres[a0 * N], &b.hres[b0 * N], rows * N * 2u);
        }
        if (!a.inj.empty() && !b.inj.empty()) {
            check_bits(("p20w1 hc inj" + tag).c_str(), &a.inj[a0 * HC], &b.inj[b0 * HC], rows * HC * 4u);
        }
        if (!a.dws.empty() && !b.dws.empty()) {
            check_bits(("p20w1 hc dws" + tag).c_str(), &a.dws[a0 * LR], &b.dws[b0 * LR], rows * LR * 4u);
        }
        if (!a.hn.empty() && !b.hn.empty()) {
            check_bits(("p20w1 hc hn" + tag).c_str(), &a.hn[a0 * N], &b.hn[b0 * N], rows * N * 4u);
        }
    };

    // ======================================================================== B. rows_exact (P20 down + up)
    const P20W1HcOut base_rd = run_read(hv(0u, 16u), 16u, 1, 1);
    const P20W1HcOut base_fh = run_rfh(hv(0u, 16u), 16u, 1, 1);
    CHECK(p20_w1_finite(base_rd) && p20_w1_finite(base_fh));
    same_rows(" read_from_hn vs read T=16", base_fh, 0u, base_rd, 0u, 16u);
    for (uint32_t T = 1u; T <= 16u; ++T) {
        const std::string tg = " T=" + std::to_string(T);
        const P20W1HcOut  rd = run_read(hv(0u, T), T, 1, 1);
        same_rows(" read rows_exact" + tg + " vs T=16", rd, 0u, base_rd, 0u, T);
        if (T == 1u || T == 3u || T == 8u || T == 13u || T == 16u) {
            const P20W1HcOut fh = run_rfh(hv(0u, T), T, 1, 1);
            same_rows(" read_from_hn rows_exact" + tg + " vs T=16", fh, 0u, base_fh, 0u, T);
        }
    }
    {  // every row alone (T = 1) == its row of T = 16 and of the offset T = 13 launch (rows 3..15)
        const P20W1HcOut b13 = run_read(hv(3u, 13u), 13u, 1, 1);
        for (uint32_t t = 0u; t < 16u; ++t) {
            const P20W1HcOut solo = run_read(hv(t, 1u), 1u, 1, 1);
            same_rows(" T=1 row " + std::to_string(t) + " vs T=16", solo, 0u, base_rd, t, 1u);
            if (t >= 3u) same_rows(" T=1 row " + std::to_string(t) + " vs T=13@3", solo, 0u, b13, t - 3u, 1u);
        }
    }
    {  // MT8 = 0 (the pre-fusion dispatch) == MT8 = 1 under P20 (the fused SIMT norm + down is bypassed in both)
        hc_set_mt8_override_for_test(0);
        const P20W1HcOut m0 = run_read(hv(0u, 16u), 16u, 1, 1);
        const P20W1HcOut m1 = run_read(hv(0u, 1u), 1u, 1, 1);
        hc_set_mt8_override_for_test(1);
        same_rows(" MT8=0 vs MT8=1 T=16", m0, 0u, base_rd, 0u, 16u);
        same_rows(" MT8=0 vs MT8=1 T=1", m1, 0u, base_rd, 0u, 1u);
    }
    // fused write + read (BF16 and F32 y): rows_exact vs T = 16, T = 1 rows, and == launch_hc_read of the post-write residual.
    for (const bool ybf : {true, false}) {
        const std::string yt   = ybf ? " y=BF16" : " y=F32";
        const P20W1HcOut  wr16 = run_wr(0u, 16u, ybf, 1, 1);
        CHECK(p20_w1_finite(wr16));
        for (const uint32_t T : {1u, 2u, 8u, 13u}) {
            const P20W1HcOut wr = run_wr(0u, T, ybf, 1, 1);
            same_rows(" write_read rows_exact T=" + std::to_string(T) + yt + " vs T=16", wr, 0u, wr16, 0u, T);
        }
        for (const uint32_t t : {0u, 5u, 9u, 12u, 15u}) {
            const P20W1HcOut wr1 = run_wr(t, 1u, ybf, 1, 1);
            same_rows(" write_read T=1 row " + std::to_string(t) + yt + " vs T=16", wr1, 0u, wr16, t, 1u);
        }
        auto       dres = dup(wr16.hres);
        P20W1HcOut rd   = run_read(dres.view(), 16u, 1, 1);
        rd.xm.clear();  // the mixer of the post-write h has no write_read counterpart
        same_rows(" write_read vs read(post-write h)" + yt, rd, 0u, wr16, 0u, 16u);
    }

    // ======================================================================== C. accuracy vs legacy + half modes
    {
        const P20W1HcOut leg_rd = run_read(hv(0u, 16u), 16u, 0, 0);
        const P20W1HcOut leg_fh = run_rfh(hv(0u, 16u), 16u, 0, 0);
        CHECK(p20_w1_finite(leg_rd));
        // hn (norm) and inj (legacy SIMT arithmetic) never depend on P20.
        check_bits("p20w1 parity hn P20 vs legacy", base_rd.hn.data(), leg_rd.hn.data(), base_rd.hn.size() * 4u);
        check_bits("p20w1 parity inj P20 vs legacy", base_rd.inj.data(), leg_rd.inj.data(), base_rd.inj.size() * 4u);
        check_bits("p20w1 parity read_from_hn inj P20 vs legacy", base_fh.inj.data(), leg_fh.inj.data(), base_fh.inj.size() * 4u);
        // all-zero row: hn = 0 -> dws = silu(0) = 0, x = bf16(mean(sigmoid(0) * 0)) = 0 in both paths.
        same_rows(" zero row P20 vs legacy", base_rd, kP20ZeroRow, leg_rd, kP20ZeroRow, 1u);
        const double d_dws = p20_w1_max_abs_rows(base_rd.dws, leg_rd.dws, LR, 16u, kP20OutRow);
        const double d_x   = p20_w1_max_excess_bf16_rows(base_rd.x, leg_rd.x, H, 16u, kP20OutRow);
        const double d_xm  = p20_w1_max_excess_bf16_rows(base_rd.xm, leg_rd.xm, H, 16u, kP20OutRow);
        const double d_fx  = p20_w1_max_excess_bf16_rows(base_fh.x, leg_fh.x, H, 16u, kP20OutRow);
        std::printf("  p20w1 parity vs legacy (15 rows, outlier row excluded): max_abs dws=%.3e, x / mixer x / read_from_hn x "
                    "(excess over 1 bf16 ulp)=%.3e / %.3e / %.3e\n",
                    d_dws, d_x, d_xm, d_fx);
        CHECK(d_dws < 2e-2 && d_x < 2e-2 && d_xm < 2e-2 && d_fx < 2e-2);
        std::vector<float> dws_o(base_rd.dws.begin() + ptrdiff_t(kP20OutRow * LR), base_rd.dws.begin() + ptrdiff_t((kP20OutRow + 1u) * LR));
        std::vector<float> dws_l(leg_rd.dws.begin() + ptrdiff_t(kP20OutRow * LR), leg_rd.dws.begin() + ptrdiff_t((kP20OutRow + 1u) * LR));
        std::printf("  p20w1 outlier row (|h| = 300 next to N(0, 1.5)): max_abs dws=%.3e (informational: per-128-chunk INT8)\n",
                    p20_w1_max_abs_rows(dws_o, dws_l, LR, 1u, p20_w1_kNoRow));
        // (the all-negative row kP20NegRow is one of the 15 parity rows above)

        // write_read: post-write residual bit-exact, inj bit-exact, x within tolerance.
        for (const bool ybf : {true, false}) {
            const P20W1HcOut a = run_wr(0u, 16u, ybf, 1, 1);
            const P20W1HcOut b = run_wr(0u, 16u, ybf, 0, 0);
            const std::string yt = ybf ? " y=BF16" : " y=F32";
            check_bits(("p20w1 write_read h P20 vs legacy" + yt).c_str(), a.hres.data(), b.hres.data(), a.hres.size() * 2u);
            check_bits(("p20w1 write_read inj P20 vs legacy" + yt).c_str(), a.inj.data(), b.inj.data(), a.inj.size() * 4u);
            const double dx_wr = p20_w1_max_excess_bf16_rows(a.x, b.x, H, 16u, kP20OutRow);
            std::printf("  p20w1 write_read parity%s: x (excess over 1 bf16 ulp)=%.3e\n", yt.c_str(), dx_wr);
            CHECK(dx_wr < 2e-2 && p20_w1_finite(a));
        }

        // Down-only (1, 0) / up-only (0, 1): the untouched half is the legacy / P20 result bit for bit; both stay rows_exact.
        const P20W1HcOut d10 = run_read(hv(0u, 16u), 16u, 1, 0);
        const P20W1HcOut d01 = run_read(hv(0u, 16u), 16u, 0, 1);
        check_bits("p20w1 down-only dws == P20 dws", d10.dws.data(), base_rd.dws.data(), d10.dws.size() * 4u);
        check_bits("p20w1 up-only dws == legacy dws", d01.dws.data(), leg_rd.dws.data(), d01.dws.size() * 4u);
        check_bits("p20w1 down-only inj == legacy inj", d10.inj.data(), leg_rd.inj.data(), d10.inj.size() * 4u);
        const double e10 = p20_w1_max_excess_bf16_rows(d10.x, leg_rd.x, H, 16u, kP20OutRow);
        const double e01 = p20_w1_max_excess_bf16_rows(d01.x, leg_rd.x, H, 16u, kP20OutRow);
        std::printf("  p20w1 half modes vs legacy: down-only x=%.3e up-only x=%.3e (excess over 1 bf16 ulp)\n", e10, e01);
        CHECK(e10 < 2e-2 && e01 < 2e-2 && p20_w1_finite(d10) && p20_w1_finite(d01));
        for (const uint32_t t : {0u, 7u, 15u}) {
            const P20W1HcOut s10 = run_read(hv(t, 1u), 1u, 1, 0);
            const P20W1HcOut s01 = run_read(hv(t, 1u), 1u, 0, 1);
            same_rows(" down-only T=1 row " + std::to_string(t) + " vs T=16", s10, 0u, d10, t, 1u);
            same_rows(" up-only T=1 row " + std::to_string(t) + " vs T=16", s01, 0u, d01, t, 1u);
        }
        const P20W1HcOut h10 = run_read(hv(0u, 8u), 8u, 1, 0);
        const P20W1HcOut h01 = run_read(hv(0u, 8u), 8u, 0, 1);
        same_rows(" down-only T=8 vs T=16", h10, 0u, d10, 0u, 8u);
        same_rows(" up-only T=8 vs T=16", h01, 0u, d01, 0u, 8u);
    }

    // ======================================================================== D. randomized property test
    {
        std::vector<P20W1HcOut> solo(kP20Pool);
        for (uint32_t i = 0u; i < kP20Pool; ++i) solo[i] = run_read(hv(i, 1u), 1u, 1, 1);
        for (uint32_t trial = 0u; trial < 24u; ++trial) {
            const uint32_t        nt = 1u + rg.below(16u);
            std::vector<uint32_t> idx(nt);
            std::vector<uint16_t> hb(size_t(nt) * N);
            for (uint32_t r = 0u; r < nt; ++r) {
                idx[r] = rg.below(kP20Pool);
                std::memcpy(&hb[size_t(r) * N], &hpool[size_t(idx[r]) * N], N * 2u);
            }
            auto             dhb = dup(hb);
            const P20W1HcOut got = run_read(dhb.view(), nt, 1, 1);
            CHECK(p20_w1_finite(got));
            for (uint32_t r = 0u; r < nt; ++r) {
                same_rows(" random trial " + std::to_string(trial) + " T=" + std::to_string(nt) + " row " + std::to_string(r) +
                              "<-pool " + std::to_string(idx[r]),
                          got, r, solo[idx[r]], 0u, 1u);
            }
        }
    }

    // ======================================================================== E. HipGraph capture + replay
    for (const uint32_t T : {1u, 13u}) {
        const int      reps = (T == 1u) ? 8 : 32;
        auto           dhh = dalloc(size_t(T) * N * 2u), dinj = dalloc(size_t(T) * HC * 4u), dyb = dalloc(size_t(T) * H * 2u);
        auto           dhm = dalloc(size_t(T) * N * 2u);
        auto           dx = dalloc(size_t(T) * H * 2u), dxm = dalloc(size_t(T) * H * 2u), dxf = dalloc(size_t(T) * H * 2u);
        auto           dinjf = dalloc(size_t(T) * HC * 4u);
        const uint64_t wswb = hc_write_read_workspace_bytes(T), wsb = hc_workspace_bytes(T);
        auto           wsw = dalloc(wswb), wsm = dalloc(wsb), wsf = dalloc(wsb);
        const auto     enqueue = [&]() {
            CHECK_OK(launch_hc_write_read(*gpu.st, hw, dhh.view(), dyb.view(), Q4DType::BF16, dinj.view(), dx.view(), wsw.view(),
                                          T));
            CHECK_OK(launch_hc_mixer(*gpu.st, hw, dhm.view(), dxm.view(), wsm.view(), T));
            CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, dhm.view(), wsf.view(), T));
            CHECK_OK(launch_hc_read_from_hn(*gpu.st, hw, dxf.view(), dinjf.view(), wsf.view(), T));
        };
        // Upload one input set and poison every output / workspace (replays must not depend on their previous contents).
        const auto load = [&](const std::vector<uint16_t>& h0, const std::vector<uint16_t>& y0, const std::vector<float>& g0,
                              const std::vector<uint16_t>& hm0) {
            upload_bytes(dhh.view(), h0.data(), h0.size() * 2u);
            upload_bytes(dyb.view(), y0.data(), y0.size() * 2u);
            upload_bytes(dinj.view(), g0.data(), g0.size() * 4u);
            upload_bytes(dhm.view(), hm0.data(), hm0.size() * 2u);
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dxf.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(dinjf.view(), 0xFF, uint64_t(T) * HC * 4u));
            CHECK_OK(gpu.st->memset_async(wsw.view(), 0xFF, wswb));
            CHECK_OK(gpu.st->memset_async(wsm.view(), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(wsf.view(), 0xFF, wsb));
            sync();
        };
        const auto grab = [&]() {
            P20W1HcOut o;  // x = write_read x, xm = mixer x, hres = post-write h, inj = write_read gains, dws = read_from_hn dws
            o.x    = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.xm   = dl<uint16_t>(dxm.view(), size_t(T) * H);
            o.hres = dl<uint16_t>(dhh.view(), size_t(T) * N);
            o.inj  = dl<float>(dinj.view(), size_t(T) * HC);
            o.dws  = dl<float>(wsf.view(q4_align256(uint64_t(T) * N * 4u), uint64_t(T) * LR * 4u), size_t(T) * LR);
            P20W1HcOut f;  // read_from_hn x / gains
            f.x   = dl<uint16_t>(dxf.view(), size_t(T) * H);
            f.inj = dl<float>(dinjf.view(), size_t(T) * HC);
            return std::make_pair(o, f);
        };
        const auto fresh = [&](std::vector<uint16_t>& h0, std::vector<uint16_t>& y0, std::vector<float>& g0,
                               std::vector<uint16_t>& hm0) {
            h0  = rand_bf16(rg, size_t(T) * N, 1.5);
            y0  = rand_bf16(rg, size_t(T) * H, 0.5);
            hm0 = rand_bf16(rg, size_t(T) * N, 1.5);
            g0.assign(size_t(T) * HC, 0.0f);
            for (auto& gv : g0) gv = static_cast<float>(rg.uni() * 2.0);
        };

        std::vector<uint16_t> h_in, y_in, hm_in;
        std::vector<float>    g_in;
        fresh(h_in, y_in, g_in, hm_in);
        p20_w1_set_hc(1, 1);
        load(h_in, y_in, g_in, hm_in);
        std::unique_ptr<HipGraphExec> exec;
        qwen4_hc_reset_p20_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        enqueue();
        CHECK_OK(gpu.st->end_capture(&exec));
        p20_w1_expect_launches(" graph capture T=" + std::to_string(T), 3u, 3u);  // write_read + mixer + read_from_hn
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < reps; ++rep) {
                fresh(h_in, y_in, g_in, hm_in);
                load(h_in, y_in, g_in, hm_in);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto g = grab();
                load(h_in, y_in, g_in, hm_in);
                enqueue();  // eager, same inputs
                sync();
                const auto        e  = grab();
                const std::string rt = " T=" + std::to_string(T) + " replay " + std::to_string(rep) + " vs eager";
                same_rows(" graph" + rt, g.first, 0u, e.first, 0u, T);
                same_rows(" graph read_from_hn" + rt, g.second, 0u, e.second, 0u, T);
                CHECK(p20_w1_finite(g.first) && p20_w1_finite(g.second));
            }
            // Replays never count; the eager runs count 3 + 3 each.
            p20_w1_expect_launches(" after replays T=" + std::to_string(T), 3u * (1u + uint64_t(reps)), 3u * (1u + uint64_t(reps)));
        }
        p20_w1_set_hc(-1, -1);
    }
}

// =====================================================================================================================
// Router
// =====================================================================================================================
[[maybe_unused]] void p20_w1_test_router() {
    std::printf("[p20-w1] ROUTER_NO_SPLIT_P20 (k_q4_router_topk_p20, 16 WGs x 8 waves): == w15 bit for bit, rows_exact, ties, graph\n");
    P20W1Reset reset_guard;

    qwen4_router_set_no_split_p20_override_for_test(0);
    CHECK(!q4_router_no_split_p20_enabled());
    qwen4_router_set_no_split_p20_override_for_test(1);
    CHECK(q4_router_no_split_p20_enabled());
    qwen4_router_set_no_split_p20_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_ROUTER_NO_SPLIT_P20") == nullptr) CHECK(q4_router_no_split_p20_enabled());

    constexpr uint32_t E = 256u, K = 2048u, kMax = 16u, kTopk = 8u;
    const uint64_t     ws_bytes = q4_router_wmma_fused_w15_ws_bytes();
    const uint64_t     done_off = 65536u;
    CHECK(ws_bytes == done_off + 17u * 4u);

    Rng  rg(0x20B1A55EULL);
    auto dw = dup(rand_bf16(rg, size_t(E) * K, 0.02));
    auto xb = rand_bf16(rg, size_t(kMax) * K, 1.0);
    // edge rows: 6 = all zero, 10 = all negative, 14 = outliers
    for (size_t i = 0; i < K; ++i) {
        xb[6u * K + i]  = 0u;
        xb[10u * K + i] = f2b(-std::fabs(b2f(xb[10u * K + i])));
    }
    xb[14u * K + 100u]  = f2b(64.0f);
    xb[14u * K + 1900u] = f2b(-48.0f);
    auto dx = dup(xb);
    auto ws = dalloc(ws_bytes);  // zeroed ONCE: every launch below relies on the self-reset contract
    sync();

    const auto done_all_zero = [&](const std::string& what) {
        const auto d = dl<uint32_t>(ws.view(done_off, 17u * 4u), 17u);
        bool       z = true;
        for (const uint32_t v : d) z = z && (v == 0u);
        if (!z) std::fprintf(stderr, "  p20w1 router: done[] not self-reset after %s\n", what.c_str());
        CHECK(z);
    };

    // kind 0 = w15 (P18 = 0, P20 = 0), 1 = P20 through the w15 launcher (P18 = 0, P20 = 1), 2 = launch_q4_router_topk_p20 (knob 0).
    const auto run = [&](const DeviceView& wv, const DeviceView& xv, uint32_t m, int kind, bool renorm, uint32_t topk) {
        auto dlg = dalloc(size_t(kMax) * E * 4u), di = dalloc(size_t(kMax) * kTopk * 4u), dwt = dalloc(size_t(kMax) * kTopk * 4u);
        CHECK_OK(gpu.st->memset_async(dlg.view(), 0xA5, dlg.size()));
        CHECK_OK(gpu.st->memset_async(di.view(), 0xA5, di.size()));
        CHECK_OK(gpu.st->memset_async(dwt.view(), 0xA5, dwt.size()));
        q4_router_set_p18_override_for_test(0);
        qwen4_router_set_no_split_p20_override_for_test(kind == 1 ? 1 : 0);
        const uint64_t c0 = q4_router_no_split_p20_launches_for_test();
        if (kind == 2) {
            CHECK_OK(launch_q4_router_topk_p20(*gpu.st, xv, wv, dlg.view(), di.view(), dwt.view(), ws.view(), m, E, K, topk,
                                               renorm));
        } else {
            CHECK_OK(launch_q4_router_topk_bf16_wmma_w15(*gpu.st, xv, wv, dlg.view(), di.view(), dwt.view(), ws.view(), m, E, K,
                                                         topk, renorm));
        }
        CHECK(q4_router_no_split_p20_launches_for_test() == c0 + (kind != 0 ? 1u : 0u));
        qwen4_router_set_no_split_p20_override_for_test(-1);
        q4_router_set_p18_override_for_test(-1);
        sync();
        done_all_zero(kind == 0 ? "w15" : "p20");
        P20W1RouterOut o;
        o.lg  = dl<float>(dlg.view(), size_t(m) * E);
        o.ids = dl<int32_t>(di.view(), size_t(m) * topk);
        o.wts = dl<float>(dwt.view(), size_t(m) * topk);
        return o;
    };
    const auto same = [&](const std::string& tag, const P20W1RouterOut& a, size_t a0, const P20W1RouterOut& b, size_t b0,
                          size_t rows, uint32_t topk) {
        check_bits(("p20w1 router logits" + tag).c_str(), &a.lg[a0 * E], &b.lg[b0 * E], rows * E * 4u);
        check_bits(("p20w1 router ids" + tag).c_str(), &a.ids[a0 * topk], &b.ids[b0 * topk], rows * topk * 4u);
        check_bits(("p20w1 router weights" + tag).c_str(), &a.wts[a0 * topk], &b.wts[b0 * topk], rows * topk * 4u);
    };
    const auto xrows = [&](uint32_t t0, uint32_t m) { return dx.view(uint64_t(t0) * K * 2u, uint64_t(m) * K * 2u); };

    // ---- P20 == w15 (logits, ids, weights) for m = 1..16, renorm on / off; the explicit launcher too ----
    for (const bool renorm : {true, false}) {
        const std::string rn = renorm ? " renorm" : " no-renorm";
        for (uint32_t m = 1u; m <= kMax; ++m) {
            const std::string    tg  = " m=" + std::to_string(m) + rn;
            const P20W1RouterOut ref = run(dw.view(), xrows(0u, m), m, 0, renorm, kTopk);
            const P20W1RouterOut p20 = run(dw.view(), xrows(0u, m), m, 1, renorm, kTopk);
            same(" P20 vs w15" + tg, p20, 0u, ref, 0u, m, kTopk);
            double max_err = 0.0;
            for (size_t i = 0; i < ref.lg.size(); ++i) max_err = std::max(max_err, std::fabs(double(p20.lg[i]) - double(ref.lg[i])));
            CHECK(max_err <= 1e-5);
            if (m == 1u || m == 8u || m == 9u || m == 16u) {
                const P20W1RouterOut dir = run(dw.view(), xrows(0u, m), m, 2, renorm, kTopk);
                same(" explicit P20 vs w15" + tg, dir, 0u, ref, 0u, m, kTopk);
            }
        }
    }
    // ---- topk = 1..8 (m = 16 and m = 3) ----
    for (uint32_t tk = 1u; tk <= 8u; ++tk) {
        for (const uint32_t m : {3u, 16u}) {
            for (const bool renorm : {true, false}) {
                const std::string    tg  = " topk=" + std::to_string(tk) + " m=" + std::to_string(m) + (renorm ? " renorm" : "");
                const P20W1RouterOut ref = run(dw.view(), xrows(0u, m), m, 0, renorm, tk);
                const P20W1RouterOut p20 = run(dw.view(), xrows(0u, m), m, 1, renorm, tk);
                same(" P20 vs w15" + tg, p20, 0u, ref, 0u, m, tk);
            }
        }
    }

    // ---- rows_exact: m = 1..16 == rows of m = 16; every token alone == its row of m = 16 and of the offset m = 13 launch ----
    {
        const P20W1RouterOut ref16 = run(dw.view(), xrows(0u, kMax), kMax, 1, true, kTopk);
        const P20W1RouterOut ref13 = run(dw.view(), xrows(3u, 13u), 13u, 1, true, kTopk);
        for (uint32_t m = 1u; m <= kMax; ++m) {
            const P20W1RouterOut got = run(dw.view(), xrows(0u, m), m, 1, true, kTopk);
            same(" rows_exact m=" + std::to_string(m) + " vs m=16", got, 0u, ref16, 0u, m, kTopk);
        }
        for (uint32_t t = 0u; t < kMax; ++t) {
            const P20W1RouterOut solo = run(dw.view(), xrows(t, 1u), 1u, 1, true, kTopk);
            same(" token " + std::to_string(t) + " alone vs m=16", solo, 0u, ref16, t, 1u, kTopk);
            if (t >= 3u) same(" token " + std::to_string(t) + " alone vs m=13@3", solo, 0u, ref13, t - 3u, 1u, kTopk);
        }
        // in-kernel tail == launch_q4_topk_softmax_fast on the SAME logits (ids + weights), renorm on / off
        for (const bool renorm : {true, false}) {
            const P20W1RouterOut o   = run(dw.view(), xrows(0u, kMax), kMax, 1, renorm, kTopk);
            auto                 dlg = dup(o.lg);
            auto                 si = dalloc(size_t(kMax) * kTopk * 4u), sw = dalloc(size_t(kMax) * kTopk * 4u);
            CHECK_OK(launch_q4_topk_softmax_fast(*gpu.st, dlg.view(), si.view(), sw.view(), kMax, E, kTopk, renorm));
            sync();
            const auto        sid = dl<int32_t>(si.view(), size_t(kMax) * kTopk);
            const auto        swt = dl<float>(sw.view(), size_t(kMax) * kTopk);
            const std::string rn  = renorm ? " renorm" : " no-renorm";
            check_bits(("p20w1 router tail ids vs topk_fast" + rn).c_str(), o.ids.data(), sid.data(), sid.size() * 4u);
            check_bits(("p20w1 router tail weights vs topk_fast" + rn).c_str(), o.wts.data(), swt.data(), swt.size() * 4u);
        }
        // edge rows: the all-zero token -> uniform softmax -> ids 0..7 (lowest-id tie order), weight 1/8 (renorm) exactly
        for (uint32_t j = 0u; j < kTopk; ++j) {
            CHECK(ref16.ids[6u * kTopk + j] == int32_t(j));
            CHECK(ref16.wts[6u * kTopk + j] == 0.125f);
        }
        const P20W1RouterOut nr = run(dw.view(), xrows(0u, kMax), kMax, 1, false, kTopk);
        for (uint32_t j = 0u; j < kTopk; ++j) CHECK(nr.wts[6u * kTopk + j] == 1.0f / 256.0f);
        size_t nonfinite = 0;
        for (const float f : ref16.lg) nonfinite += std::isfinite(f) ? 0u : 1u;
        for (const float f : ref16.wts) nonfinite += std::isfinite(f) ? 0u : 1u;
        CHECK(nonfinite == 0u);
    }

    // ---- exact top-8 tie order: 10 identical expert rows (identical logits) -> the 8 lowest of them, ascending ----
    {
        std::vector<uint16_t> wt = rand_bf16(rg, size_t(E) * K, 0.02);
        const uint32_t        hot[10] = {3u, 9u, 17u, 64u, 65u, 100u, 128u, 200u, 254u, 255u};
        for (const uint32_t e : hot) {
            for (size_t i = 0; i < K; ++i) wt[size_t(e) * K + i] = f2b(0.01f);
        }
        auto                  dwt_tie = dup(wt);
        std::vector<uint16_t> xt(size_t(4u) * K);
        for (size_t i = 0; i < K; ++i) {
            xt[i]           = f2b(1.0f);  // hot logit 20.5 >> every random logit (std ~0.9)
            xt[K + i]       = 0u;         // all-zero token: every logit 0
            xt[2u * K + i]  = f2b(0.5f);
            xt[3u * K + i]  = f2b(static_cast<float>(rg.gauss()));
        }
        auto dxt = dup(xt);
        for (const bool renorm : {true, false}) {
            const P20W1RouterOut ref = run(dwt_tie.view(), dxt.view(), 4u, 0, renorm, kTopk);
            const P20W1RouterOut p20 = run(dwt_tie.view(), dxt.view(), 4u, 1, renorm, kTopk);
            same(std::string(" tie rows P20 vs w15") + (renorm ? " renorm" : ""), p20, 0u, ref, 0u, 4u, kTopk);
            for (const uint32_t t : {0u, 2u}) {
                for (uint32_t j = 0u; j < kTopk; ++j) {
                    CHECK(p20.ids[t * kTopk + j] == int32_t(hot[j]));
                    CHECK(p20.lg[size_t(t) * E + hot[j]] == p20.lg[size_t(t) * E + hot[0]]);  // identical logits
                    CHECK(p20.wts[t * kTopk + j] == p20.wts[t * kTopk]);                       // identical weights
                }
                if (renorm) CHECK(std::fabs(p20.wts[t * kTopk] - 0.125f) < 1e-6f);
            }
            for (uint32_t j = 0u; j < kTopk; ++j) {
                CHECK(p20.ids[1u * kTopk + j] == int32_t(j));
                CHECK(p20.wts[1u * kTopk + j] == (renorm ? 0.125f : 1.0f / 256.0f));
            }
        }
    }

    // ---- HipGraph: capture ONCE (P20 via the w15 launcher; counter +1), replay with fresh x == eager w15, done[] == 0 ----
    for (const uint32_t M : {4u, 16u}) {
        const int  reps = (M == 16u) ? 40 : 8;
        auto       gx   = dup(rand_bf16(rg, size_t(M) * K, 1.0));
        auto       gl = dalloc(size_t(M) * E * 4u), gi = dalloc(size_t(M) * kTopk * 4u), gwt = dalloc(size_t(M) * kTopk * 4u);
        std::unique_ptr<HipGraphExec> exec;
        q4_router_set_p18_override_for_test(0);
        qwen4_router_set_no_split_p20_override_for_test(1);
        const uint64_t c0 = q4_router_no_split_p20_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_router_topk_bf16_wmma_w15(*gpu.st, gx.view(), dw.view(), gl.view(), gi.view(), gwt.view(), ws.view(), M,
                                                     E, K, kTopk, true));
        CHECK_OK(gpu.st->end_capture(&exec));
        qwen4_router_set_no_split_p20_override_for_test(-1);
        q4_router_set_p18_override_for_test(-1);
        CHECK(q4_router_no_split_p20_launches_for_test() == c0 + 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < reps; ++rep) {
                const auto nx = rand_bf16(rg, size_t(M) * K, 1.0);
                upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                CHECK_OK(gpu.st->memset_async(gl.view(), 0xA5, gl.size()));
                CHECK_OK(gpu.st->memset_async(gi.view(), 0xA5, gi.size()));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                done_all_zero("graph replay");
                P20W1RouterOut g;
                g.lg             = dl<float>(gl.view(), size_t(M) * E);
                g.ids            = dl<int32_t>(gi.view(), size_t(M) * kTopk);
                g.wts            = dl<float>(gwt.view(), size_t(M) * kTopk);
                auto                 ex = dup(nx);
                const P20W1RouterOut e  = run(dw.view(), ex.view(), M, 0, true, kTopk);  // eager w15, same workspace
                same(" graph M=" + std::to_string(M) + " replay " + std::to_string(rep) + " vs eager w15", g, 0u, e, 0u, M, kTopk);
            }
        }
        CHECK(q4_router_no_split_p20_launches_for_test() == c0 + 1u);  // replays never count
    }

    // ---- argument validation (no launch, no counter bump) ----
    {
        auto           dy = dalloc(size_t(kMax) * E * 4u), di = dalloc(size_t(kMax) * kTopk * 4u), dwt2 = dalloc(size_t(kMax) * kTopk * 4u);
        const uint64_t c0  = q4_router_no_split_p20_launches_for_test();
        const auto     bad = [&](const DeviceView& xv, const DeviceView& lgv, const DeviceView& wsv, uint32_t m, uint32_t n,
                             uint32_t k, uint32_t topk) {
            return !launch_q4_router_topk_p20(*gpu.st, xv, dw.view(), lgv, di.view(), dwt2.view(), wsv, m, n, k, topk, true).ok();
        };
        CHECK(bad(dx.view(), dy.view(), ws.view(), 0u, E, K, kTopk));
        CHECK(bad(dx.view(), dy.view(), ws.view(), 17u, E, K, kTopk));
        CHECK(bad(dx.view(), dy.view(), ws.view(), 4u, 128u, K, kTopk));
        CHECK(bad(dx.view(), dy.view(), ws.view(), 4u, E, 1024u, kTopk));
        CHECK(bad(dx.view(), dy.view(), ws.view(), 4u, E, K, 0u));
        CHECK(bad(dx.view(), dy.view(), ws.view(), 4u, E, K, 9u));
        CHECK(bad(dx.view(), dy.view(0, 16u), ws.view(), 4u, E, K, kTopk));                     // logits too small
        CHECK(bad(dx.view(), dy.view(), ws.view(0, ws_bytes - 4u), 4u, E, K, kTopk));            // workspace too small
        CHECK(bad(dx.view(2u, uint64_t(4u) * K * 2u), dy.view(), ws.view(), 4u, E, K, kTopk));  // x misaligned
        CHECK(q4_router_no_split_p20_launches_for_test() == c0);
        sync();
        done_all_zero("argument validation");
    }
}

[[maybe_unused]] void test_p20_w1_mhc_router_gpu() {
    p20_w1_test_mhc();
    p20_w1_test_router();
}
