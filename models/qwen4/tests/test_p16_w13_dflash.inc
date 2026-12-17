// [P16-W13] DFlash2 Wave 13 tests (included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp).
//   A. MAGNETO_EXL3_HS_TOP16_W13 (k_exl3_hs_top16_rescore_dedup_w13 vs k_exl3_hs_top16_rescore_dedup):
//      knob / override (-1/0/1) / default-on; out_ids and out_vals 0-bit-diff across M in {2, 4, 8} (plus M=12
//      NR=16 coverage), KB in {6, 8}, kMul24 in {false, true}, 4-bit & 2-bit top16 screens, V=65536 (512 blocks,
//      exercising the 503-block kHsDdGridMax launch vs 480-block kHsDdGridDef); HipGraph capture + replay.
//   B. MAGNETO_Q4_DFLASH_W13 (k_q4_linear_w13 & k_q4_swiglu_gu_w13 vs legacy k_q4_linear & k_q4_swiglu_gu):
//      knob / override (-1/0/1) / default-on; 0-bit-diff across M in {1, 2, 4, 8, 12, 16, 17}, K in {512, 1536, 2048},
//      N in {512, 2048, 6144}, padding-row sentinel preservation, determinism, HipGraph capture + replay.

} // namespace
#include "exl3_head_screen.hpp"

namespace magneto::kernels {
void exl3_hs_set_top16_w13_override_for_test(int v) noexcept;
bool exl3_hs_top16_w13_enabled() noexcept;
} // namespace magneto::kernels

namespace magneto::qwen4 {
void qwen4_dflash_set_w13_override_for_test(int mode);
bool q4_dflash_w13_enabled() noexcept;
} // namespace magneto::qwen4

namespace {

inline uint16_t p16w13_f32_to_f16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs  = u & 0x7FFFFFFFu;
    if (abs > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
    if (abs >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs < 0x38800000u) {
        if (abs < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t mant = (u & 0x007FFFFFu) | 0x00800000u;
        const int      sh   = 113 - static_cast<int>(abs >> 23);
        const uint32_t rnd  = (sh >= 24) ? 0u : ((mant >> (sh - 1)) & 1u);
        const uint32_t low  = (sh <= 1) ? 0u : (mant & ((1u << (sh - 1)) - 1u));
        uint32_t       sub  = (sh >= 24) ? 0u : (mant >> sh);
        if (rnd != 0u && (low != 0u || (sub & 1u) != 0u)) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t exp  = (abs >> 23) - 112u;
    const uint32_t mant = u & 0x007FFFFFu;
    uint32_t       h    = sign | (exp << 10) | (mant >> 13);
    const uint32_t rem  = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(h);
}

inline std::vector<int16_t> p16w13_rand_trellis(Rng& r, uint32_t K, uint32_t N, uint32_t k_bits) {
    const size_t n_i16 = static_cast<size_t>(K / 16u) * (N / 16u) * (16u * k_bits);
    std::vector<int16_t> v(n_i16);
    for (size_t i = 0; i < n_i16; ++i) v[i] = static_cast<int16_t>(r.u64() & 0xFFFFu);
    return v;
}

inline std::vector<uint16_t> p16w13_rand_f16_signs(Rng& r, size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = (r.u64() & 1u) ? 0x3C00u : 0xBC00u;
    return v;
}

inline std::vector<uint16_t> p16w13_rand_f16_scales(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        const double val = (r.u64() & 1u) ? mag : -mag;
        x = p16w13_f32_to_f16_rne(static_cast<float>(val));
    }
    return v;
}

template <class V>
bool p16w13_df_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

[[maybe_unused]] void p16w13_test_exl3_top16() {
    namespace mk = magneto::kernels;
    std::printf("[p16-w13] EXL3 HS_TOP16_W13=1 vs =0 (dedup top-16 rescore): 0-bit-diff\n");

    mk::exl3_hs_set_top16_w13_override_for_test(0);
    CHECK(!mk::exl3_hs_top16_w13_enabled());
    mk::exl3_hs_set_top16_w13_override_for_test(1);
    CHECK(mk::exl3_hs_top16_w13_enabled());
    mk::exl3_hs_set_top16_w13_override_for_test(-1);
    const bool env_unset = std::getenv("MAGNETO_EXL3_HS_TOP16_W13") == nullptr;
    if (env_unset) CHECK(!mk::exl3_hs_top16_w13_enabled());

    // Ensure dedup path is exercised even if env overrides it.
    mk::exl3_hs_set_top16_dedup_override_for_test(1);
    CHECK(mk::exl3_hs_top16_dedup_active());

    Rng                r(0x16DF13A1ULL);
    constexpr uint32_t V       = 32768u;  // 256 128-col blocks <= kHsTop16DdBlks
    constexpr uint32_t K       = 2048u;
    constexpr uint32_t kMaxM   = 12u;
    constexpr uint32_t chunk_n = 2048u;

    const auto sz4 = mk::exl3_hs_table_sizes(V, K);
    const auto sz2 = mk::exl3_hs2_table_sizes(V, K);
    DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
    DeviceBuffer d_q4    = dalloc(sz4.q4_bytes);
    DeviceBuffer d_gs    = dalloc(sz4.gscale_bytes);
    DeviceBuffer d_beta  = dalloc(sz4.beta_bytes);
    DeviceBuffer d_srow  = dalloc(sz4.srow_bytes);
    DeviceBuffer d_wl2   = dalloc(sz4.wl2_bytes);
    DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
    DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
    DeviceBuffer d_ws    = dalloc(mk::exl3_hs_workspace_bytes(kMaxM, V));
    DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(kMaxM) * K * 2u);
    DeviceBuffer d_x     = dup(rand_bf16(r, static_cast<size_t>(kMaxM) * K, 1.0));
    DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(kMaxM) * 16u * 4u);
    DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(kMaxM) * 16u * 4u);

    for (const uint32_t kb : {6u, 8u}) {
        for (const bool mul24 : {false, true}) {
            const uint8_t cb  = mul24 ? 3u : 2u;
            const auto    tr  = p16w13_rand_trellis(r, K, V, kb);
            const auto    suh = p16w13_rand_f16_signs(r, K);
            const auto    svh = p16w13_rand_f16_scales(r, V, 0.04, 0.08);
            DeviceBuffer  d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh);
            mk::Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, kb, cb};
            CHECK(mk::exl3_hs_view_supported(wv));
            CHECK(mk::exl3_hs_top16_supported(kMaxM, V, K));

            mk::launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(),
                                     d_gs.dev_ptr(), d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(),
                                     d_q2.dev_ptr(), d_beta2.dev_ptr());
            sync();

            struct Out {
                std::vector<int32_t>  ids;
                std::vector<uint32_t> vals;
            };
            auto run = [&](int w13, int use_2bit, uint32_t M) {
                mk::exl3_hs_set_mode_override_for_test(use_2bit, -1);
                mk::exl3_hs_set_top16_w13_override_for_test(w13);
                CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 16u * 4u));
                CHECK_OK(gpu.st->memset_async(d_vals.view(), 0xFF, static_cast<uint64_t>(M) * 16u * 4u));
                mk::launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(),
                                              d_gs.dev_ptr(), d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(),
                                              d_ids.dev_ptr(), d_vals.dev_ptr(), M,
                                              use_2bit != 0 ? d_q2.dev_ptr() : nullptr);
                sync();
                mk::exl3_hs_set_top16_w13_override_for_test(-1);
                mk::exl3_hs_set_mode_override_for_test(-1, -1);
                Out o;
                o.ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
                o.vals = dl<uint32_t>(d_vals.view(), static_cast<size_t>(M) * 16u);
                return o;
            };

            // M in {2, 4, 8} (NR=8) plus M=12 (NR=16) across 4-bit (64 rescore) and 2-bit (240 rescore -> more row overlap).
            for (const uint32_t M : {2u, 4u, 8u, 12u}) {
                for (const int use_2bit : {0, 1}) {
                    if (use_2bit != 0 && M == 12u) continue;
                    const Out off = run(0, use_2bit, M);
                    const Out on  = run(1, use_2bit, M);
                    const Out on2 = run(1, use_2bit, M);
                    const bool eq_id  = p16w13_df_same(on.ids, off.ids);
                    const bool eq_val = p16w13_df_same(on.vals, off.vals);
                    const bool det    = p16w13_df_same(on.ids, on2.ids) && p16w13_df_same(on.vals, on2.vals);
                    bool       valid  = true;
                    for (size_t i = 0; i < on.ids.size(); ++i) {
                        float fv = 0.0f;
                        std::memcpy(&fv, &on.vals[i], 4u);
                        valid = valid && on.ids[i] >= 0 && static_cast<uint32_t>(on.ids[i]) < V && std::isfinite(fv);
                    }
                    CHECK(eq_id);
                    CHECK(eq_val);
                    CHECK(det);
                    CHECK(valid);
                    std::printf("  %s kb=%u mul24=%u M=%-2u screen=%dbit ids=%s vals=%s det=%s\n",
                                (eq_id && eq_val && det && valid) ? "ok  " : "FAIL", kb, mul24 ? 1u : 0u, M,
                                use_2bit != 0 ? 2 : 4, eq_id ? "bit-eq" : "DIFF", eq_val ? "bit-eq" : "DIFF",
                                det ? "eq" : "DIFF");
                }
            }

            // HipGraph capture + 2 replays for M=4 (KB=6, mul24=true).
            if (kb == 6u && mul24) {
                constexpr uint32_t kM = 4u;
                std::unique_ptr<HipGraphExec> exec;
                mk::exl3_hs_set_mode_override_for_test(0, -1);
                mk::exl3_hs_set_top16_w13_override_for_test(1);
                CHECK_OK(gpu.st->begin_capture());
                mk::launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(),
                                              d_gs.dev_ptr(), d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(),
                                              d_ids.dev_ptr(), d_vals.dev_ptr(), kM, nullptr);
                CHECK_OK(gpu.st->end_capture(&exec));
                mk::exl3_hs_set_top16_w13_override_for_test(-1);
                mk::exl3_hs_set_mode_override_for_test(-1, -1);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        const auto nx = rand_bf16(r, static_cast<size_t>(kM) * K, 1.0);
                        upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto g_ids  = dl<int32_t>(d_ids.view(), kM * 16u);
                        const auto g_vals = dl<uint32_t>(d_vals.view(), kM * 16u);
                        const Out  ref    = run(0, 0, kM);
                        const bool ok     = p16w13_df_same(g_ids, ref.ids) && p16w13_df_same(g_vals, ref.vals);
                        CHECK(ok);
                        std::printf("  %s kb=%u mul24=%u M=%u HipGraph replay %d vs eager W13=0: %s\n",
                                    ok ? "ok  " : "FAIL", kb, 1u, kM, rep, ok ? "bit-eq" : "DIFF");
                    }
                }
            }
        }
    }

    // Exercise kHsDdGridMax (503 blocks) vs kHsDdGridDef (480 blocks): V = 65536 has 512 128-col blocks,
    // M = 8 with 2-bit screen (n_resc = 240) gives max_tasks = 512 > 503.
    {
        constexpr uint32_t kV512 = 65536u;
        constexpr uint32_t kM8   = 8u;
        const auto sz4_big = mk::exl3_hs_table_sizes(kV512, K);
        const auto sz2_big = mk::exl3_hs2_table_sizes(kV512, K);
        DeviceBuffer d_q4b    = dalloc(sz4_big.q4_bytes);
        DeviceBuffer d_gsb    = dalloc(sz4_big.gscale_bytes);
        DeviceBuffer d_betab  = dalloc(sz4_big.beta_bytes);
        DeviceBuffer d_srowb  = dalloc(sz4_big.srow_bytes);
        DeviceBuffer d_wl2b   = dalloc(sz4_big.wl2_bytes);
        DeviceBuffer d_q2b    = dalloc(sz2_big.q2_bytes);
        DeviceBuffer d_beta2b = dalloc(sz2_big.beta_bytes);
        DeviceBuffer d_wsb    = dalloc(mk::exl3_hs_workspace_bytes(kM8, kV512));
        for (const bool mul24 : {false, true}) {
            const uint8_t cb  = mul24 ? 3u : 2u;
            const auto    tr  = p16w13_rand_trellis(r, K, kV512, 6u);
            const auto    suh = p16w13_rand_f16_signs(r, K);
            const auto    svh = p16w13_rand_f16_scales(r, kV512, 0.04, 0.08);
            DeviceBuffer  d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh);
            mk::Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, kV512, 6u, cb};
            CHECK(mk::exl3_hs_view_supported(wv));
            CHECK(mk::exl3_hs_top16_supported(kM8, kV512, K));
            mk::launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4b.dev_ptr(),
                                     d_gsb.dev_ptr(), d_betab.dev_ptr(), d_srowb.dev_ptr(), d_wl2b.dev_ptr(),
                                     d_q2b.dev_ptr(), d_beta2b.dev_ptr());
            sync();

            auto run_big = [&](int w13) {
                mk::exl3_hs_set_mode_override_for_test(1, -1);
                mk::exl3_hs_set_top16_w13_override_for_test(w13);
                CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(kM8) * 16u * 4u));
                CHECK_OK(gpu.st->memset_async(d_vals.view(), 0xFF, static_cast<uint64_t>(kM8) * 16u * 4u));
                mk::launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4b.dev_ptr(),
                                              d_gsb.dev_ptr(), d_srowb.dev_ptr(), d_wsb.dev_ptr(), d_xrot.dev_ptr(),
                                              d_ids.dev_ptr(), d_vals.dev_ptr(), kM8, d_q2b.dev_ptr());
                sync();
                mk::exl3_hs_set_top16_w13_override_for_test(-1);
                mk::exl3_hs_set_mode_override_for_test(-1, -1);
                return std::make_pair(dl<int32_t>(d_ids.view(), static_cast<size_t>(kM8) * 16u),
                                      dl<uint32_t>(d_vals.view(), static_cast<size_t>(kM8) * 16u));
            };
            const auto off = run_big(0);
            const auto on  = run_big(1);
            const bool eq_id  = p16w13_df_same(on.first, off.first);
            const bool eq_val = p16w13_df_same(on.second, off.second);
            CHECK(eq_id);
            CHECK(eq_val);
            std::printf("  %s V=%u kb=6 mul24=%u M=%u 2bit (503-blk grid): ids=%s vals=%s\n",
                        (eq_id && eq_val) ? "ok  " : "FAIL", kV512, mul24 ? 1u : 0u, kM8,
                        eq_id ? "bit-eq" : "DIFF", eq_val ? "bit-eq" : "DIFF");
        }
    }
}

[[maybe_unused]] void p16w13_test_dflash_q4() {
    namespace kq = magneto::qwen4::k_dflash_q8;
    std::printf("[p16-w13] Q4_DFLASH_W13=1 vs =0 (k_q4_linear & k_q4_swiglu_gu): 0-bit-diff\n");

    qwen4_dflash_set_w13_override_for_test(0);
    CHECK(!q4_dflash_w13_enabled());
    qwen4_dflash_set_w13_override_for_test(1);
    CHECK(q4_dflash_w13_enabled());
    qwen4_dflash_set_w13_override_for_test(-1);
    const bool env_unset = std::getenv("MAGNETO_Q4_DFLASH_W13") == nullptr;
    if (env_unset) CHECK(!q4_dflash_w13_enabled());

    Rng                r(0x16DF13B2ULL);
    void* const        hs = gpu.st->native_handle();

    struct ShapeCfg {
        uint32_t             N, K;
        std::vector<uint32_t> Ms;
        bool                 test_graph;
    };
    const std::vector<ShapeCfg> cfgs = {
        {512u, 2048u, {1u, 2u, 4u, 8u}, false},
        {2048u, 2048u, {1u, 2u, 4u, 8u, 12u, 16u, 17u}, true},
        {6144u, 2048u, {1u, 2u, 4u, 8u, 17u}, true},
        {512u, 512u, {1u, 4u, 8u}, false},
        {512u, 1536u, {1u, 4u, 8u}, false},
    };

    for (const auto& cfg : cfgs) {
        const uint32_t N = cfg.N, K = cfg.K, G = K / 32u;
        for (const bool gu : {false, true}) {
            const uint32_t rows = gu ? 2u * N : N;
            const auto     wb   = rand_bf16(r, static_cast<size_t>(rows) * K, 0.05);
            DeviceBuffer   d_w  = dup(wb);
            DeviceBuffer   d_q  = dalloc(kq::q4_weight_bytes(rows, K));
            DeviceBuffer   d_s  = dalloc(static_cast<uint64_t>(rows) * G * 2u);
            CHECK(kq::launch_quantize_weight_q4_0(hs, d_w.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(), rows, K) == 0);
            sync();

            for (const uint32_t M : cfg.Ms) {
                const auto     xb   = rand_bf16(r, static_cast<size_t>(M) * K, 1.0);
                DeviceBuffer   d_x  = dup(xb);
                DeviceBuffer   d_a  = dalloc(kq::q8_act_bytes(M, K));
                DeviceBuffer   d_as = dalloc(kq::q8_act_scale_bytes(M, K));
                CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
                sync();

                const uint64_t yb   = static_cast<uint64_t>(kq::q8_pad_rows(M)) * N * 2u;
                DeviceBuffer   d_y  = dalloc(yb, false);

                auto run = [&](int w13) {
                    qwen4_dflash_set_w13_override_for_test(w13);
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0xEE, yb));
                    if (gu) {
                        CHECK(kq::launch_swiglu_gu_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                        d_y.dev_ptr(), M, N, K) == 0);
                    } else {
                        CHECK(kq::launch_linear_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                     d_y.dev_ptr(), M, N, K) == 0);
                    }
                    sync();
                    qwen4_dflash_set_w13_override_for_test(-1);
                    return dl<uint16_t>(d_y.view(), static_cast<size_t>(kq::q8_pad_rows(M)) * N);
                };

                const auto off = run(0);
                const auto on  = run(1);
                const auto on2 = run(1);
                const size_t n_act = static_cast<size_t>(M) * N;
                bool eq   = (on.size() == off.size());
                bool det  = (on.size() == on2.size());
                bool pad  = true;
                bool fin  = true;
                for (size_t i = 0; i < n_act && eq && det; ++i) {
                    eq  = eq && (on[i] == off[i]);
                    det = det && (on[i] == on2[i]);
                    fin = fin && std::isfinite(b2f(on[i]));
                }
                for (size_t i = n_act; i < on.size(); ++i) pad = pad && (on[i] == 0xEEEEu);

                CHECK(eq);
                CHECK(det);
                CHECK(pad);
                CHECK(fin);
                std::printf("  %s %-10s N=%-4u K=%-4u M=%-2u kw=%u W13=1 vs =0: %s | det=%s pad=%s\n",
                            (eq && det && pad && fin) ? "ok  " : "FAIL", gu ? "swiglu_gu" : "linear", N, K, M,
                            kq::q4_split_waves(N, K), eq ? "bit-eq" : "DIFF", det ? "eq" : "DIFF",
                            pad ? "ok" : "CORRUPT");

                // HipGraph capture + 2 replays for N=2048 (kw=8) and N=6144 (kw=4) at M=4.
                if (cfg.test_graph && M == 4u) {
                    std::unique_ptr<HipGraphExec> exec;
                    qwen4_dflash_set_w13_override_for_test(1);
                    CHECK_OK(gpu.st->begin_capture());
                    CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
                    if (gu) {
                        CHECK(kq::launch_swiglu_gu_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                        d_y.dev_ptr(), M, N, K) == 0);
                    } else {
                        CHECK(kq::launch_linear_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                     d_y.dev_ptr(), M, N, K) == 0);
                    }
                    CHECK_OK(gpu.st->end_capture(&exec));
                    qwen4_dflash_set_w13_override_for_test(-1);
                    CHECK(exec != nullptr && exec->valid());
                    if (exec != nullptr && exec->valid()) {
                        for (int rep = 0; rep < 2; ++rep) {
                            const auto nx = rand_bf16(r, static_cast<size_t>(M) * K, 1.0);
                            upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
                            CHECK_OK(gpu.st->launch_graph(*exec));
                            sync();
                            const auto gy = dl<uint16_t>(d_y.view(), n_act);

                            qwen4_dflash_set_w13_override_for_test(0);
                            CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
                            if (gu) {
                                CHECK(kq::launch_swiglu_gu_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(),
                                                                d_s.dev_ptr(), d_y.dev_ptr(), M, N, K) == 0);
                            } else {
                                CHECK(kq::launch_linear_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(),
                                                             d_s.dev_ptr(), d_y.dev_ptr(), M, N, K) == 0);
                            }
                            sync();
                            qwen4_dflash_set_w13_override_for_test(-1);
                            const auto ry = dl<uint16_t>(d_y.view(), n_act);
                            const bool gok = p16w13_df_same(gy, ry);
                            CHECK(gok);
                            std::printf("  %s %-10s N=%-4u M=%u HipGraph replay %d vs eager W13=0: %s\n",
                                        gok ? "ok  " : "FAIL", gu ? "swiglu_gu" : "linear", N, M, rep,
                                        gok ? "bit-eq" : "DIFF");
                        }
                    }
                }
            }
        }
    }
}

[[maybe_unused]] void p16w13_dflash_test() {
    struct OverrideGuard {
        ~OverrideGuard() {
            magneto::kernels::exl3_hs_set_top16_w13_override_for_test(-1);
            magneto::kernels::exl3_hs_set_top16_dedup_override_for_test(-1);
            magneto::kernels::exl3_hs_set_mode_override_for_test(-1, -1);
            qwen4_dflash_set_w13_override_for_test(-1);
        }
    } guard;
    p16w13_test_exl3_top16();
    p16w13_test_dflash_q4();
}
