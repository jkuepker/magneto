// models/qwen4/tests/test_p26_calib.inc -- [p26-calib] GPU property test for offline Hessian accumulation kernels.

void test_p26_calib_property() {
    std::printf("[p26-calib] launch_q4_calib_{gram,moe_down_gram}_bf16 vs FP64 reference\n");
    const uint32_t dims[2] = {256u, 512u};
    const uint32_t rows_list[2] = {73u, 137u};

    // Simple deterministic LCG + BF16 rounding
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_bf16 = [&]() -> uint16_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t u = static_cast<int32_t>((rng >> 33) & 0xFFFFu) - 32768;
        const float   v = static_cast<float>(u) * (1.0f / 16384.0f);
        uint32_t      b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
    };
    auto bf_to_f32 = [](uint16_t h) -> float {
        const uint32_t b = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    };

    // 1. launch_q4_calib_gram_bf16 across 2 accumulated calls (rows1 + rows2)
    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t dim  = dims[ci];
        const uint32_t r1   = rows_list[0];
        const uint32_t r2   = rows_list[1];
        std::vector<uint16_t> x1(size_t(r1) * dim), x2(size_t(r2) * dim);
        for (auto& v : x1) v = next_bf16();
        for (auto& v : x2) v = next_bf16();

        std::vector<double> ref(size_t(dim) * dim, 0.0);
        auto accum_ref = [&](const std::vector<uint16_t>& x, uint32_t r) {
            for (uint32_t k = 0; k < r; ++k) {
                for (uint32_t i = 0; i < dim; ++i) {
                    const double a = bf_to_f32(x[size_t(k) * dim + i]);
                    for (uint32_t j = 0; j < dim; ++j) {
                        ref[size_t(i) * dim + j] += a * bf_to_f32(x[size_t(k) * dim + j]);
                    }
                }
            }
        };
        accum_ref(x1, r1);
        accum_ref(x2, r2);

        DeviceBuffer dx1 = dalloc(uint64_t(r1) * dim * 2u, false);
        DeviceBuffer dx2 = dalloc(uint64_t(r2) * dim * 2u, false);
        DeviceBuffer dh  = dalloc(uint64_t(dim) * dim * 4u, true);
        upload_bytes(dx1.view(), x1.data(), x1.size() * 2u);
        upload_bytes(dx2.view(), x2.data(), x2.size() * 2u);

        CHECK_OK(launch_q4_calib_gram_bf16(*gpu.st, dx1.view(), dh.view(), r1, dim));
        CHECK_OK(launch_q4_calib_gram_bf16(*gpu.st, dx2.view(), dh.view(), r2, dim));
        sync();

        std::vector<float> got(size_t(dim) * dim, 0.0f);
        download_bytes(dh.view(), got.data(), got.size() * 4u);
        double sq_diff = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            CHECK(std::isfinite(got[i]));
            const double d = double(got[i]) - ref[i];
            sq_diff += d * d;
            sq_ref  += ref[i] * ref[i];
        }
        for (uint32_t i = 0; i < dim; ++i) {
            for (uint32_t j = i + 1u; j < dim; ++j) {
                CHECK(got[size_t(i) * dim + j] == got[size_t(j) * dim + i]);
            }
        }
        const double rel = std::sqrt(sq_diff / std::max(sq_ref, 1e-30));
        std::printf("  gram dim=%u rows=%u+%u rel_l2=%.3e\n", dim, r1, r2, rel);
        CHECK(rel < 1e-4);
    }

    // 2. launch_q4_calib_moe_down_gram_bf16 (both TP=1 single mid and TP=2 split mid0|mid1, ragged counts)
    for (int split_tp2 = 0; split_tp2 <= 1; ++split_tp2) {
        const uint32_t E          = 16u;
        const uint32_t full_dim   = 128u;
        const uint32_t half_dim   = split_tp2 ? (full_dim / 2u) : full_dim;
        const uint32_t cnts_step1[16] = {0u, 1u, 2u, 17u, 65u, 0u, 32u, 33u, 5u, 16u, 0u, 9u, 64u, 3u, 19u, 48u};
        const uint32_t cnts_step2[16] = {4u, 0u, 31u, 16u, 0u, 12u, 0u, 18u, 27u, 1u, 8u, 0u, 35u, 44u, 2u, 15u};

        std::vector<double>   ref_h(size_t(E) * full_dim * full_dim, 0.0);
        std::vector<uint64_t> ref_cnt(E, 0u);

        DeviceBuffer dh   = dalloc(uint64_t(E) * full_dim * full_dim * 4u, true);
        DeviceBuffer dcnt = dalloc(uint64_t(E) * 8u, true);

        auto run_step = [&](const uint32_t step_cnts[16]) {
            std::vector<uint32_t> offs(E + 1u, 0u);
            for (uint32_t e = 0; e < E; ++e) offs[e + 1u] = offs[e] + step_cnts[e];
            const uint32_t pairs = offs[E];
            std::vector<uint32_t> sorted(pairs);
            for (uint32_t i = 0; i < pairs; ++i) sorted[i] = i;
            for (uint32_t i = pairs; i > 1u; --i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                const uint32_t j = static_cast<uint32_t>((rng >> 32) % i);
                std::swap(sorted[i - 1u], sorted[j]);
            }
            std::vector<uint16_t> m0(size_t(pairs) * half_dim);
            std::vector<uint16_t> m1(split_tp2 ? size_t(pairs) * half_dim : 0u);
            for (auto& v : m0) v = next_bf16();
            for (auto& v : m1) v = next_bf16();

            for (uint32_t e = 0; e < E; ++e) {
                ref_cnt[e] += step_cnts[e];
                for (uint32_t r = offs[e]; r < offs[e + 1u]; ++r) {
                    const uint32_t p = sorted[r];
                    for (uint32_t i = 0; i < full_dim; ++i) {
                        const double a = (split_tp2 && i >= half_dim)
                                             ? bf_to_f32(m1[size_t(p) * half_dim + (i - half_dim)])
                                             : bf_to_f32(m0[size_t(p) * half_dim + i]);
                        for (uint32_t j = 0; j < full_dim; ++j) {
                            const double b = (split_tp2 && j >= half_dim)
                                                 ? bf_to_f32(m1[size_t(p) * half_dim + (j - half_dim)])
                                                 : bf_to_f32(m0[size_t(p) * half_dim + j]);
                            ref_h[(size_t(e) * full_dim + i) * full_dim + j] += a * b;
                        }
                    }
                }
            }

            DeviceBuffer doffs   = dalloc(offs.size() * 4u, false);
            DeviceBuffer dsorted = dalloc(sorted.size() * 4u, false);
            DeviceBuffer dm0     = dalloc(m0.size() * 2u, false);
            DeviceBuffer dm1     = split_tp2 ? dalloc(m1.size() * 2u, false) : DeviceBuffer{};
            upload_bytes(doffs.view(), offs.data(), offs.size() * 4u);
            upload_bytes(dsorted.view(), sorted.data(), sorted.size() * 4u);
            upload_bytes(dm0.view(), m0.data(), m0.size() * 2u);
            if (split_tp2) upload_bytes(dm1.view(), m1.data(), m1.size() * 2u);

            CHECK_OK(launch_q4_calib_moe_down_gram_bf16(
                *gpu.st, dm0.view(), split_tp2 ? dm1.view() : DeviceView{},
                doffs.view(), dsorted.view(), dh.view(), dcnt.view(), E, half_dim));
            sync();
        };

        run_step(cnts_step1);
        run_step(cnts_step2);

        std::vector<float>    got_h(size_t(E) * full_dim * full_dim, 0.0f);
        std::vector<uint64_t> got_cnt(E, 0u);
        download_bytes(dh.view(), got_h.data(), got_h.size() * 4u);
        download_bytes(dcnt.view(), got_cnt.data(), got_cnt.size() * 8u);

        double sq_diff = 0.0, sq_ref = 0.0;
        for (uint32_t e = 0; e < E; ++e) CHECK(got_cnt[e] == ref_cnt[e]);
        for (size_t i = 0; i < got_h.size(); ++i) {
            CHECK(std::isfinite(got_h[i]));
            const double d = double(got_h[i]) - ref_h[i];
            sq_diff += d * d;
            sq_ref  += ref_h[i] * ref_h[i];
        }
        const double rel = std::sqrt(sq_diff / std::max(sq_ref, 1e-30));
        std::printf("  moe_down_gram split_tp2=%d E=%u full_dim=%u rel_l2=%.3e\n", split_tp2, E, full_dim, rel);
        CHECK(rel < 1e-4);
    }
}
