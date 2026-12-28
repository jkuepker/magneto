// core/kernels/tests/test_fitq2_p31_dense_gpu.inc — Self-contained GPU Property Test for `fitq2_p31_dense`
//
// Integration in `core/kernels/tests/test_fitq2_kernels_gpu.cpp`:
//   1. Add `#include "fitq2_p31_dense.hpp"` at top of `test_fitq2_kernels_gpu.cpp`.
//   2. Add `#include "test_fitq2_p31_dense_gpu.inc"` inside the anonymous namespace (before `} // namespace`).
//   3. Call `if (g_failures == 0) test_fitq2_p31_dense(*dev);` in `main()`.
//
// Coverage:
//   1. Strict 0-bit-diff `rows_exact` across `M = 1` sequential (SIMT M1) == `M = 2, 3` (SIMT small-M) ==
//      `M = 4, 5, 6, 7, 8` (WMMA 1-pass) == `M = 9, 12, 16` (WMMA 2-half pass), PLUS forced SIMT == forced WMMA
//      at the same M, AND tight numerical parity vs `launch_fitq2_dense_a8_simt` reference!
//   2. Packed (`fq4, fq5, fq5p5, fq6`, plus code-family sweep `fq0p5, fq1, fq2, fq3, fq3p5, fq4p5`) AND `Plain8`.
//   3. Single Qwen4 shapes (`N=2048, 4096`, `K=2048, 4096`) + small `K=512` (`num_blks < kKW`), `rot_out=1, 128`,
//      `out_is_f32 = false, true`.
//   4. Fused 1-launch multi-projection (`launch_fitq2_p31_dense_multi_dec`): `4096+2048`, `4096+256+256+640`,
//      `256+256 F32`, proving BOTH 0-bit-diff `M=1..12` `rows_exact` AND 0-bit-diff `multi == single`!
//   5. Edge cases: `y_out2 / split_n`, `out_stride`, whole-token `a8_block_size = 0` (0-bit-diff vs `dense_a8_simt`),
//      gate & `max_m` override toggles, and clean rejection of ineligible shapes.

void test_fitq2_p31_dense(HipDevice& dev) {
    struct OverrideGuard {
        OverrideGuard() {
            fitq2_p31_dense_set_dec_override_for_test(1);
            fitq2_p31_dense_set_wmma_min_m_override_for_test(0);
            fitq2_p31_dense_set_max_m_override_for_test(0);
            fitq2_p31_dense_reset_counters_for_test();
        }
        ~OverrideGuard() {
            fitq2_p31_dense_set_dec_override_for_test(-1);
            fitq2_p31_dense_set_wmma_min_m_override_for_test(0);
            fitq2_p31_dense_set_max_m_override_for_test(0);
        }
    };
    OverrideGuard guard;

    HipStream& st = dev.compute_stream();
    uint32_t   rng = 0xF1723101u;

    auto check_parity_vs_ref = [&](const std::vector<uint8_t>& got,
                                   const std::vector<uint8_t>& ref,
                                   uint32_t rows,
                                   uint32_t N,
                                   bool out_is_f32,
                                   const char* tag) {
        float max_abs = 0.0f;
        float max_ref = 1e-6f;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < N; ++c) {
                const size_t idx = static_cast<size_t>(r) * N + c;
                float gv = 0.0f, rv = 0.0f;
                if (out_is_f32) {
                    std::memcpy(&gv, got.data() + idx * 4u, 4u);
                    std::memcpy(&rv, ref.data() + idx * 4u, 4u);
                } else {
                    uint16_t gb = 0u, rb = 0u;
                    std::memcpy(&gb, got.data() + idx * 2u, 2u);
                    std::memcpy(&rb, ref.data() + idx * 2u, 2u);
                    gv = host_bf16_to_f32(gb);
                    rv = host_bf16_to_f32(rb);
                }
                CHECK(std::isfinite(gv), "fitq2_p31 non-finite output (%s) at (%u,%u)", tag, r, c);
                max_abs = std::max(max_abs, std::fabs(gv - rv));
                max_ref = std::max(max_ref, std::fabs(rv));
            }
        }
        const float tol = out_is_f32 ? (5e-5f * max_ref + 1e-5f) : (2e-2f * max_ref + 1e-3f);
        CHECK(max_abs <= tol, "fitq2_p31 parity FAIL (%s): max_abs=%.6g tol=%.6g max_ref=%.6g",
              tag, max_abs, tol, max_ref);
    };

    // ------------------------------------------------------------------------
    // 1. Single-Target: 0-Bit-Diff `rows_exact` (M=1..16, SIMT == WMMA) + Ref Parity
    // ------------------------------------------------------------------------
    struct SingleCase {
        uint32_t        N;
        uint32_t        K;
        uint32_t        rot_out;
        FitqStorageKind kind;
        Fitq2CodeType   code;
        bool            out_is_f32;
        const char*     tag;
    };
    const SingleCase single_cases[] = {
        {2048u, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ4,   false, "N2048_K2048_fq4_r128_bf16"},
        {2048u, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ5,   false, "N2048_K2048_fq5_r128_bf16"},
        {2048u, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ5P5, false, "N2048_K2048_fq5p5_r128_bf16"},
        {2048u, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ6,   false, "N2048_K2048_fq6_r128_bf16"},
        {2048u, 2048u, 128u, FitqStorageKind::Plain8, Fitq2CodeType::FQ4,   false, "N2048_K2048_p8_r128_bf16"},
        {4096u, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ6,   false, "N4096_K2048_fq6_r128_bf16"},
        {4096u, 2048u,   1u, FitqStorageKind::Packed, Fitq2CodeType::FQ5,   true,  "N4096_K2048_fq5_r1_f32"},
        {2048u, 4096u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ4,   true,  "N2048_K4096_fq4_r128_f32"},
        {2048u, 4096u,   1u, FitqStorageKind::Plain8, Fitq2CodeType::FQ4,   false, "N2048_K4096_p8_r1_bf16"},
        // Extra code-family coverage (V=16, V=8, V=4, L=24, f=0/1/2) & num_blks=4 < kKW=8 (rot_out=1)
        {256u,   512u,   1u, FitqStorageKind::Packed, Fitq2CodeType::FQ0P5, true,  "N256_K512_fq0p5_r1_f32"},
        {256u,   512u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ1,   false, "N256_K512_fq1_r128_bf16"},
        {256u,   512u,   1u, FitqStorageKind::Packed, Fitq2CodeType::FQ3,   false, "N256_K512_fq3_r1_bf16"},
        {256u,   512u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ3P5, true,  "N256_K512_fq3p5_r128_f32"},
        {256u,   512u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ4P5, false, "N256_K512_fq4p5_r128_bf16"},
    };

    const uint32_t M_max = 16u;
    const uint32_t test_ms[] = {2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 16u};

    for (const auto& sc : single_cases) {
        const uint32_t num_blks = sc.K / 128u;
        const auto     h_x      = make_random_bf16(static_cast<size_t>(M_max) * sc.K, 1.0f, rng);
        const auto     h_sin    = make_random_signs(sc.K, rng);
        const auto     h_sout   = make_random_signs(sc.N, rng);
        const auto     h_sr     = make_random_srow(sc.N, rng);
        const bool     is_p8    = (sc.kind == FitqStorageKind::Plain8);
        const float    unit     = is_p8 ? 1.0f : fitq2_code_spec(sc.code)->default_unit;
        const size_t   elem_sz  = sc.out_is_f32 ? sizeof(float) : sizeof(uint16_t);

        DeviceBuffer d_x, d_sin, d_sout, d_sr, d_a8, d_sc, d_ws, d_w, d_y_m1, d_y_bat, d_y_ref;
        CHECK_OK(dev.alloc_device(h_x.size() * sizeof(uint16_t), &d_x));
        CHECK_OK(dev.alloc_device(h_sin.size() * sizeof(uint32_t), &d_sin));
        CHECK_OK(dev.alloc_device(h_sout.size() * sizeof(uint32_t), &d_sout));
        CHECK_OK(dev.alloc_device(h_sr.size() * sizeof(float), &d_sr));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * sc.K, &d_a8));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * num_blks * sizeof(float), &d_sc));
        CHECK_OK(dev.alloc_device(M_max * sizeof(float), &d_ws));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * sc.N * elem_sz, &d_y_m1));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * sc.N * elem_sz, &d_y_bat));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * sc.N * elem_sz, &d_y_ref));

        if (is_p8) {
            std::vector<uint8_t> h_p8(static_cast<size_t>(sc.N) * sc.K);
            for (size_t i = 0; i < h_p8.size(); ++i) h_p8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            CHECK_OK(dev.alloc_device(h_p8.size(), &d_w));
            CHECK_OK(st.upload_sync(h_p8.data(), d_w.view(), d_w.size()));
        } else {
            const auto h_st = make_packed_matrix_input_major(sc.code, sc.N, sc.K, rng);
            CHECK_OK(dev.alloc_device(h_st.size() * sizeof(uint32_t), &d_w));
            CHECK_OK(st.upload_sync(h_st.data(), d_w.view(), d_w.size()));
        }
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_sout.data(), d_sout.view(), d_sout.size()));
        CHECK_OK(st.upload_sync(h_sr.data(), d_sr.view(), d_sr.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                          M_max, sc.K, 128u, 128u);

        Fitq2DenseParams p{};
        p.N             = sc.N;
        p.K             = sc.K;
        p.rot_in        = 128u;
        p.rot_out       = sc.rot_out;
        p.a8_block_size = 128u;
        p.unit          = unit;
        p.kind          = sc.kind;
        p.code          = sc.code;
        p.out_is_f32    = sc.out_is_f32;
        const void* os  = (sc.rot_out > 1u) ? d_sout.dev_ptr() : nullptr;

        // Reference via existing `launch_fitq2_dense_a8_simt` (single-pass, M=16)
        p.M = M_max;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_sr.dev_ptr(), os, d_y_ref.dev_ptr(), p);

        // Sequential M=1 baseline (`SimtM1`) for all 16 rows
        p.M = 1u;
        for (uint32_t r = 0u; r < M_max; ++r) {
            CHECK(launch_fitq2_p31_dense_dec(
                      st.native_handle(),
                      static_cast<const int8_t*>(d_a8.dev_ptr()) + static_cast<size_t>(r) * sc.K,
                      static_cast<const float*>(d_sc.dev_ptr()) + static_cast<size_t>(r) * num_blks,
                      static_cast<const float*>(d_ws.dev_ptr()) + r,
                      d_w.dev_ptr(), d_sr.dev_ptr(), os,
                      static_cast<uint8_t*>(d_y_m1.dev_ptr()) + static_cast<size_t>(r) * sc.N * elem_sz, p),
                  "launch_fitq2_p31_dense_dec M=1 failed (%s)", sc.tag);
        }
        CHECK_OK(st.synchronize());

        const size_t full_bytes = static_cast<size_t>(M_max) * sc.N * elem_sz;
        std::vector<uint8_t> h_m1(full_bytes), h_ref(full_bytes);
        CHECK_OK(st.download_sync(d_y_m1.view(), h_m1.data(), full_bytes));
        CHECK_OK(st.download_sync(d_y_ref.view(), h_ref.data(), full_bytes));

        check_parity_vs_ref(h_m1, h_ref, M_max, sc.N, sc.out_is_f32, sc.tag);

        // Verify 0-bit-diff `rows_exact`: M=1 (SimtM1) == M=2,3 (SimtSmallM) == M=4..8 (Wmma 1-pass) == M=9,12,16 (Wmma 2-pass)!
        for (uint32_t m_bat : test_ms) {
            p.M = m_bat;
            const size_t bat_bytes = static_cast<size_t>(m_bat) * sc.N * elem_sz;
            CHECK_OK(st.memset_async(d_y_bat.view(0, bat_bytes), 0xA5, bat_bytes));
            CHECK(launch_fitq2_p31_dense_dec(
                      st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                      d_w.dev_ptr(), d_sr.dev_ptr(), os, d_y_bat.dev_ptr(), p),
                  "launch_fitq2_p31_dense_dec M=%u failed (%s)", m_bat, sc.tag);
            CHECK_OK(st.synchronize());
            std::vector<uint8_t> h_bat(bat_bytes);
            CHECK_OK(st.download_sync(d_y_bat.view(0, bat_bytes), h_bat.data(), bat_bytes));
            CHECK(std::memcmp(h_m1.data(), h_bat.data(), bat_bytes) == 0,
                  "rows_exact 0-bit-diff FAIL (%s): M=1 SIMT != M=%u (%s)",
                  sc.tag, m_bat, (m_bat < 4u) ? "SIMT" : "WMMA");
        }

        // Cross-check forced WMMA at M=1 and forced SIMT at M=8 on first 2 cases (Packed + Plain8)
        if (sc.N == 2048u && sc.K == 2048u && (sc.code == Fitq2CodeType::FQ6 || is_p8)) {
            fitq2_p31_dense_set_wmma_min_m_override_for_test(1);
            p.M = 1u;
            const size_t b1 = static_cast<size_t>(sc.N) * elem_sz;
            CHECK(launch_fitq2_p31_dense_dec(
                      st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                      d_w.dev_ptr(), d_sr.dev_ptr(), os, d_y_bat.dev_ptr(), p),
                  "forced WMMA M=1 failed (%s)", sc.tag);
            CHECK_OK(st.synchronize());
            std::vector<uint8_t> h_w1(b1);
            CHECK_OK(st.download_sync(d_y_bat.view(0, b1), h_w1.data(), b1));
            CHECK(std::memcmp(h_m1.data(), h_w1.data(), b1) == 0,
                  "forced WMMA M=1 != SIMT M=1 (%s)", sc.tag);

            fitq2_p31_dense_set_wmma_min_m_override_for_test(17);
            p.M = 8u;
            const size_t b8 = static_cast<size_t>(8u) * sc.N * elem_sz;
            CHECK(launch_fitq2_p31_dense_dec(
                      st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                      d_w.dev_ptr(), d_sr.dev_ptr(), os, d_y_bat.dev_ptr(), p),
                  "forced SIMT M=8 failed (%s)", sc.tag);
            CHECK_OK(st.synchronize());
            std::vector<uint8_t> h_s8(b8);
            CHECK_OK(st.download_sync(d_y_bat.view(0, b8), h_s8.data(), b8));
            CHECK(std::memcmp(h_m1.data(), h_s8.data(), b8) == 0,
                  "forced SIMT M=8 != SIMT M=1 (%s)", sc.tag);

            fitq2_p31_dense_set_wmma_min_m_override_for_test(0);
        }
    }

    const Fitq2P31DenseCounters c_single = fitq2_p31_dense_counters();
    CHECK(c_single.dec_simt_m1 > 0u && c_single.dec_simt_sm > 0u && c_single.dec_wmma > 0u,
          "expected SimtM1/SimtSmallM/Wmma counters > 0 (got %llu/%llu/%llu)",
          static_cast<unsigned long long>(c_single.dec_simt_m1),
          static_cast<unsigned long long>(c_single.dec_simt_sm),
          static_cast<unsigned long long>(c_single.dec_wmma));

    // ------------------------------------------------------------------------
    // 2. Multi-Projection (`launch_fitq2_p31_dense_multi_dec`):
    //    `4096+2048`, `4096+256+256+640`, `256+256 F32`, 0-bit-diff `M=1..12` & `multi == single`
    // ------------------------------------------------------------------------
    struct MultiCase {
        uint32_t        num_targets;
        uint32_t        Ns[4];
        uint32_t        K;
        uint32_t        rot_out;
        FitqStorageKind kind;
        Fitq2CodeType   code;
        bool            out_is_f32;
        const char*     tag;
    };
    const MultiCase multi_cases[] = {
        {2u, {4096u, 2048u, 0u,   0u},   2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ5,   false, "multi_4096_2048_fq5_r128"},
        {2u, {4096u, 2048u, 0u,   0u},   2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ6,   false, "multi_4096_2048_fq6_r128"},
        {2u, {4096u, 2048u, 0u,   0u},   2048u, 128u, FitqStorageKind::Plain8, Fitq2CodeType::FQ4,   false, "multi_4096_2048_p8_r128"},
        {4u, {4096u, 256u,  256u, 640u}, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ4,   false, "multi_4096_256_256_640_fq4_r128"},
        {4u, {4096u, 256u,  256u, 640u}, 2048u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ5P5, false, "multi_4096_256_256_640_fq5p5_r128"},
        {2u, {256u,  256u,  0u,   0u},   2048u,   1u, FitqStorageKind::Packed, Fitq2CodeType::FQ6,   true,  "multi_256_256_fq6_r1_f32"},
        {2u, {256u,  256u,  0u,   0u},   2048u, 128u, FitqStorageKind::Plain8, Fitq2CodeType::FQ4,   true,  "multi_256_256_p8_r128_f32"},
    };

    const uint32_t multi_ms[] = {1u, 2u, 3u, 4u, 7u, 8u, 12u};

    for (const auto& mc : multi_cases) {
        const uint32_t M_cap    = 12u;
        const uint32_t num_blks = mc.K / 128u;
        const bool     is_p8    = (mc.kind == FitqStorageKind::Plain8);
        const float    base_u   = is_p8 ? 1.0f : fitq2_code_spec(mc.code)->default_unit;
        const size_t   elem_sz  = mc.out_is_f32 ? sizeof(float) : sizeof(uint16_t);

        const auto h_x   = make_random_bf16(static_cast<size_t>(M_cap) * mc.K, 1.0f, rng);
        const auto h_sin = make_random_signs(mc.K, rng);

        DeviceBuffer d_x, d_sin, d_a8, d_sc, d_ws;
        CHECK_OK(dev.alloc_device(h_x.size() * sizeof(uint16_t), &d_x));
        CHECK_OK(dev.alloc_device(h_sin.size() * sizeof(uint32_t), &d_sin));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_cap) * mc.K, &d_a8));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M_cap) * num_blks * sizeof(float), &d_sc));
        CHECK_OK(dev.alloc_device(M_cap * sizeof(float), &d_ws));
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                          M_cap, mc.K, 128u, 128u);

        DeviceBuffer d_w[4], d_sr[4], d_os[4], d_y_single[4], d_y_multi[4], d_y_ref[4];
        float units[4] = {};
        std::vector<uint8_t> h_single[4], h_ref[4];

        for (uint32_t ti = 0u; ti < mc.num_targets; ++ti) {
            const uint32_t Nt = mc.Ns[ti];
            units[ti]         = is_p8 ? 1.0f : (base_u * (0.85f + 0.10f * static_cast<float>(ti)));
            const auto h_sr   = make_random_srow(Nt, rng);
            const auto h_os   = make_random_signs(Nt, rng);

            CHECK_OK(dev.alloc_device(h_sr.size() * sizeof(float), &d_sr[ti]));
            CHECK_OK(dev.alloc_device(h_os.size() * sizeof(uint32_t), &d_os[ti]));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(M_cap) * Nt * elem_sz, &d_y_single[ti]));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(M_cap) * Nt * elem_sz, &d_y_multi[ti]));
            CHECK_OK(dev.alloc_device(static_cast<size_t>(M_cap) * Nt * elem_sz, &d_y_ref[ti]));

            if (is_p8) {
                std::vector<uint8_t> h_p8(static_cast<size_t>(Nt) * mc.K);
                for (size_t i = 0; i < h_p8.size(); ++i) h_p8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                CHECK_OK(dev.alloc_device(h_p8.size(), &d_w[ti]));
                CHECK_OK(st.upload_sync(h_p8.data(), d_w[ti].view(), d_w[ti].size()));
            } else {
                const auto h_st = make_packed_matrix_input_major(mc.code, Nt, mc.K, rng);
                CHECK_OK(dev.alloc_device(h_st.size() * sizeof(uint32_t), &d_w[ti]));
                CHECK_OK(st.upload_sync(h_st.data(), d_w[ti].view(), d_w[ti].size()));
            }
            CHECK_OK(st.upload_sync(h_sr.data(), d_sr[ti].view(), d_sr[ti].size()));
            CHECK_OK(st.upload_sync(h_os.data(), d_os[ti].view(), d_os[ti].size()));

            Fitq2DenseParams ps{};
            ps.M             = M_cap;
            ps.N             = Nt;
            ps.K             = mc.K;
            ps.rot_in        = 128u;
            ps.rot_out       = mc.rot_out;
            ps.a8_block_size = 128u;
            ps.unit          = units[ti];
            ps.kind          = mc.kind;
            ps.code          = mc.code;
            ps.out_is_f32    = mc.out_is_f32;
            const void* os_p = (mc.rot_out > 1u) ? d_os[ti].dev_ptr() : nullptr;

            // Single-target P31 at M=M_cap (baseline for 0-bit-diff `multi == single`)
            CHECK(launch_fitq2_p31_dense_dec(
                      st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                      d_w[ti].dev_ptr(), d_sr[ti].dev_ptr(), os_p, d_y_single[ti].dev_ptr(), ps),
                  "single P31 failed for multi ref (%s t=%u)", mc.tag, ti);

            // Reference `launch_fitq2_dense_a8_simt`
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w[ti].dev_ptr(), d_sr[ti].dev_ptr(), os_p, d_y_ref[ti].dev_ptr(), ps);
        }
        CHECK_OK(st.synchronize());

        for (uint32_t ti = 0u; ti < mc.num_targets; ++ti) {
            const size_t bytes = static_cast<size_t>(M_cap) * mc.Ns[ti] * elem_sz;
            h_single[ti].resize(bytes);
            h_ref[ti].resize(bytes);
            CHECK_OK(st.download_sync(d_y_single[ti].view(), h_single[ti].data(), bytes));
            CHECK_OK(st.download_sync(d_y_ref[ti].view(), h_ref[ti].data(), bytes));
            check_parity_vs_ref(h_single[ti], h_ref[ti], M_cap, mc.Ns[ti], mc.out_is_f32, mc.tag);
        }

        // Test multi at M = 1, 2, 3, 4, 7, 8, 12 -> EVERY target must be 0-bit-diff vs single!
        for (uint32_t m_cur : multi_ms) {
            Fitq2DenseMultiTarget tg[4]{};
            for (uint32_t ti = 0u; ti < mc.num_targets; ++ti) {
                const size_t bytes = static_cast<size_t>(m_cur) * mc.Ns[ti] * elem_sz;
                CHECK_OK(st.memset_async(d_y_multi[ti].view(0, bytes), 0x5A, bytes));
                tg[ti].w_payload     = d_w[ti].dev_ptr();
                tg[ti].s_row_f32     = d_sr[ti].dev_ptr();
                tg[ti].out_signs_u32 = (mc.rot_out > 1u) ? d_os[ti].dev_ptr() : nullptr;
                tg[ti].y_out         = d_y_multi[ti].dev_ptr();
                tg[ti].N             = mc.Ns[ti];
                tg[ti].unit          = units[ti];
                tg[ti].out_is_f32    = mc.out_is_f32;
            }
            CHECK(launch_fitq2_p31_dense_multi_dec(
                      st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                      tg, mc.num_targets, m_cur, mc.K, mc.rot_out, 128u, mc.kind, mc.code),
                  "launch_fitq2_p31_dense_multi_dec M=%u failed (%s)", m_cur, mc.tag);
            CHECK_OK(st.synchronize());

            for (uint32_t ti = 0u; ti < mc.num_targets; ++ti) {
                const size_t bytes = static_cast<size_t>(m_cur) * mc.Ns[ti] * elem_sz;
                std::vector<uint8_t> h_mul(bytes);
                CHECK_OK(st.download_sync(d_y_multi[ti].view(0, bytes), h_mul.data(), bytes));
                CHECK(std::memcmp(h_single[ti].data(), h_mul.data(), bytes) == 0,
                      "multi != single 0-bit-diff FAIL (%s, target=%u, M=%u)", mc.tag, ti, m_cur);
            }
        }
    }

    const Fitq2P31DenseCounters c_multi = fitq2_p31_dense_counters();
    CHECK(c_multi.multi_simt_m1 > 0u && c_multi.multi_simt_sm > 0u && c_multi.multi_wmma > 0u,
          "expected multi SimtM1/SimtSmallM/Wmma counters > 0 (got %llu/%llu/%llu)",
          static_cast<unsigned long long>(c_multi.multi_simt_m1),
          static_cast<unsigned long long>(c_multi.multi_simt_sm),
          static_cast<unsigned long long>(c_multi.multi_wmma));

    // ------------------------------------------------------------------------
    // 3. Edge Cases: `split_n`, `out_stride`, Whole-Token `a8_block_size = 0`, Gates & Rejections
    // ------------------------------------------------------------------------
    {
        const uint32_t N = 256u, K = 512u, M = 7u, split_n = 128u, stride = N + 64u;
        const Fitq2CodeType code = Fitq2CodeType::FQ4;
        const float         unit = fitq2_code_spec(code)->default_unit;

        const auto h_x    = make_random_bf16(static_cast<size_t>(M) * K, 1.0f, rng);
        const auto h_sin  = make_random_signs(K, rng);
        const auto h_sout = make_random_signs(N, rng);
        const auto h_sr   = make_random_srow(N, rng);
        const auto h_st   = make_packed_matrix_input_major(code, N, K, rng);

        DeviceBuffer d_x, d_sin, d_sout, d_sr, d_w, d_a8, d_sc, d_ws;
        DeviceBuffer d_yfull, d_y0, d_y1, d_ystr, d_ywt_p31, d_ywt_ref;
        CHECK_OK(dev.alloc_device(h_x.size() * sizeof(uint16_t), &d_x));
        CHECK_OK(dev.alloc_device(h_sin.size() * sizeof(uint32_t), &d_sin));
        CHECK_OK(dev.alloc_device(h_sout.size() * sizeof(uint32_t), &d_sout));
        CHECK_OK(dev.alloc_device(h_sr.size() * sizeof(float), &d_sr));
        CHECK_OK(dev.alloc_device(h_st.size() * sizeof(uint32_t), &d_w));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M) * K, &d_a8));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(M) * (K / 128u) * sizeof(float), &d_sc));
        CHECK_OK(dev.alloc_device(M * sizeof(float), &d_ws));
        CHECK_OK(dev.alloc_device(M * N * sizeof(uint16_t), &d_yfull));
        CHECK_OK(dev.alloc_device(M * split_n * sizeof(uint16_t), &d_y0));
        CHECK_OK(dev.alloc_device(M * (N - split_n) * sizeof(uint16_t), &d_y1));
        CHECK_OK(dev.alloc_device(M * stride * sizeof(uint16_t), &d_ystr));
        CHECK_OK(dev.alloc_device(M * N * sizeof(float), &d_ywt_p31));
        CHECK_OK(dev.alloc_device(M * N * sizeof(float), &d_ywt_ref));
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_sout.data(), d_sout.view(), d_sout.size()));
        CHECK_OK(st.upload_sync(h_sr.data(), d_sr.view(), d_sr.size()));
        CHECK_OK(st.upload_sync(h_st.data(), d_w.view(), d_w.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                          M, K, 128u, 128u);

        Fitq2DenseParams pf{};
        pf.M = M; pf.N = N; pf.K = K; pf.rot_in = 128u; pf.rot_out = 128u; pf.a8_block_size = 128u;
        pf.unit = unit; pf.kind = FitqStorageKind::Packed; pf.code = code; pf.out_is_f32 = false;

        Fitq2DenseParams ps = pf; ps.y_out2 = d_y1.dev_ptr(); ps.split_n = split_n;
        Fitq2DenseParams pd = pf; pd.out_stride = stride;

        CHECK(launch_fitq2_p31_dense_dec(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                         d_w.dev_ptr(), d_sr.dev_ptr(), d_sout.dev_ptr(), d_yfull.dev_ptr(), pf),
              "P31 full failed");
        CHECK(launch_fitq2_p31_dense_dec(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                         d_w.dev_ptr(), d_sr.dev_ptr(), d_sout.dev_ptr(), d_y0.dev_ptr(), ps),
              "P31 split_n failed");
        CHECK(launch_fitq2_p31_dense_dec(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                         d_w.dev_ptr(), d_sr.dev_ptr(), d_sout.dev_ptr(), d_ystr.dev_ptr(), pd),
              "P31 out_stride failed");
        CHECK_OK(st.synchronize());

        std::vector<uint16_t> hf(M * N), h0(M * split_n), h1(M * (N - split_n)), hst(M * stride);
        CHECK_OK(st.download_sync(d_yfull.view(), hf.data(), d_yfull.size()));
        CHECK_OK(st.download_sync(d_y0.view(), h0.data(), d_y0.size()));
        CHECK_OK(st.download_sync(d_y1.view(), h1.data(), d_y1.size()));
        CHECK_OK(st.download_sync(d_ystr.view(), hst.data(), d_ystr.size()));
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t c = 0u; c < split_n; ++c)
                CHECK(h0[m * split_n + c] == hf[m * N + c], "P31 split_n y0 diff");
            for (uint32_t c = split_n; c < N; ++c)
                CHECK(h1[m * (N - split_n) + (c - split_n)] == hf[m * N + c], "P31 split_n y1 diff");
            for (uint32_t c = 0u; c < N; ++c)
                CHECK(hst[m * stride + c] == hf[m * N + c], "P31 out_stride diff");
        }

        // Whole-token A8 (`a8_block_size = 0`, `num_blks = 1`): exact 0-bit-diff vs `launch_fitq2_dense_a8_simt`!
        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                          M, K, 128u, 0u);
        Fitq2DenseParams pwt = pf; pwt.a8_block_size = 0u; pwt.out_is_f32 = true;
        CHECK(launch_fitq2_p31_dense_dec(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                         d_w.dev_ptr(), d_sr.dev_ptr(), d_sout.dev_ptr(), d_ywt_p31.dev_ptr(), pwt),
              "P31 whole-token failed");
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_sr.dev_ptr(), d_sout.dev_ptr(), d_ywt_ref.dev_ptr(), pwt);
        CHECK_OK(st.synchronize());
        std::vector<float> hwt_p31(M * N), hwt_ref(M * N);
        CHECK_OK(st.download_sync(d_ywt_p31.view(), hwt_p31.data(), d_ywt_p31.size()));
        CHECK_OK(st.download_sync(d_ywt_ref.view(), hwt_ref.data(), d_ywt_ref.size()));
        for (size_t i = 0; i < hwt_p31.size(); ++i) {
            CHECK(f32_bits(hwt_p31[i]) == f32_bits(hwt_ref[i]),
                  "P31 whole-token (num_blks=1) != dense_a8_simt at %zu", i);
        }

        // Gate toggle & ineligible-shape checks
        fitq2_p31_dense_set_dec_override_for_test(0);
        CHECK(!launch_fitq2_p31_dense_dec(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                          d_w.dev_ptr(), d_sr.dev_ptr(), d_sout.dev_ptr(), d_yfull.dev_ptr(), pf),
              "gate=0 must return false");
        fitq2_p31_dense_set_dec_override_for_test(1);

        fitq2_p31_dense_set_max_m_override_for_test(8);
        Fitq2DenseParams p9 = pf; p9.M = 9u;
        CHECK(!fitq2_p31_dense_dec_eligible(p9), "max_m=8 must reject M=9");
        Fitq2DenseParams p8 = pf; p8.M = 8u;
        CHECK(fitq2_p31_dense_dec_eligible(p8), "max_m=8 must accept M=8");
        fitq2_p31_dense_set_max_m_override_for_test(0);

        Fitq2DenseParams pbad = pf;
        pbad.M = 17u; CHECK(!fitq2_p31_dense_dec_eligible(pbad), "M=17 must be rejected");
        pbad.M = 4u; pbad.K = 48u; CHECK(!fitq2_p31_dense_dec_eligible(pbad), "K=48 must be rejected");
        pbad.K = K; pbad.N = 0u; CHECK(!fitq2_p31_dense_dec_eligible(pbad), "N=0 must be rejected");
    }

    std::printf("  [PASS] FITQ 2.0 P31 Zero-Atomic Dense Decode (M=1..16 SIMT==WMMA 0-bit-diff, single+multi, Packed+Plain8)\n");
}
