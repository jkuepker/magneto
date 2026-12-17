// models/qwen4/tests/test_p13_w4.inc — [13-w4] DFlash2 Q8_0 (symmetric, group 32) property tests, GPU.
//
// NOT a standalone TU: `#include` it from `test_qwen4_kernels_gpu.cpp` INSIDE the anonymous namespace, AFTER the harness
// helpers it uses (`gpu`, `dalloc`, `dup`, `dl`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `check_bits`, `CHECK`, `CHECK_OK`,
// `g_checks`, `g_failures`, `sync`) and after `#include "qwen4_dflash.hpp"` (prototypes of
// `magneto::qwen4::k_dflash_q8::launch_*`, implemented in `models/qwen4/kernels/qwen4_dflash.hip`). Then call
// `test_p13_w4_dflash_q8();` from `main`.
//
// What is checked, for B = 8 and B = 16 (plus B = 1 and B = 24, i.e. a partial and a second 16-row tile):
//   1. weight quantizer layout / values: int8 |q| <= 127, fp16 scale ~ amax / 127, |q * s - w| <= 0.6 s per element;
//   2. `launch_linear_q8_0` vs the BF16 reference y = x @ W^T (double accumulate): rel_l2 < 1.5e-2, cosine > 0.999;
//   3. `launch_swiglu_gu_q8_0` vs the BF16 reference silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T): same bounds;
//   4. bitwise determinism (two launches) and row independence (rows 0..7 of the B = 16 result == the B = 8 result),
//      and that rows >= M of the output buffer are never written.
// Shapes are the real DFlash2 ones: qkv (2560 x 2048), down (2048 x 6144), conv kp (512 x 2048), gate|up (6144 x 2048).

void test_p13_w4_dflash_q8() {
    namespace kq = magneto::qwen4::k_dflash_q8;
    std::printf("[p13-w4] DFlash2 Q8_0 g32 linear + fused gate/up/SwiGLU vs BF16 reference\n");

    constexpr double kRelL2Max = 1.5e-2;
    constexpr double kCosMin   = 0.999;

    const auto h2d = [](uint16_t h) -> double {  // IEEE binary16 bits -> double
        const int    e = (h >> 10) & 31, m = h & 1023;
        const double s = (h & 0x8000u) ? -1.0 : 1.0;
        if (e == 0) return s * std::ldexp(static_cast<double>(m), -24);
        if (e == 31) return std::numeric_limits<double>::quiet_NaN();
        return s * std::ldexp(static_cast<double>(1024 + m), e - 25);
    };
    const auto cosine = [](const std::vector<double>& a, const std::vector<double>& b) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            ab += a[i] * b[i];
            aa += a[i] * a[i];
            bb += b[i] * b[i];
        }
        return ab / std::max(std::sqrt(aa) * std::sqrt(bb), 1e-300);
    };
    // x with unit-variance channels and a sparse outlier channel (every 512th column x 5), like a transformer residual.
    const auto make_x = [](Rng& r, uint32_t M, uint32_t K) {
        std::vector<uint16_t> x(size_t(M) * K);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                double v = r.gauss();
                if ((k & 511u) == 17u) v *= 5.0;
                x[size_t(m) * K + k] = f2b(static_cast<float>(v));
            }
        }
        return x;
    };
    void* const hs = gpu.st->native_handle();

    // ---- quantize a BF16 [rows, K] matrix on the device; verify the layout / values; return the device buffers ----
    struct QW {
        DeviceBuffer q, s;
    };
    const auto quantize_check = [&](const char* name, const std::vector<uint16_t>& w, uint32_t rows, uint32_t K, QW* out) {
        const uint32_t G = K / kq::kQ8Group;
        DeviceBuffer   dw = dup(w);
        out->q            = dalloc(uint64_t(rows) * K);
        out->s            = dalloc(uint64_t(rows) * G * 2u);
        kq::launch_quantize_weight_q8_0(hs, dw.dev_ptr(), out->q.dev_ptr(), out->s.dev_ptr(), rows, K);
        sync();
        const std::vector<int8_t>   q  = dl<int8_t>(out->q.view(), size_t(rows) * K);
        const std::vector<uint16_t> sc = dl<uint16_t>(out->s.view(), size_t(rows) * G);
        size_t bad = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t g = 0; g < G; ++g) {
                double amax = 0;
                for (uint32_t i = 0; i < kq::kQ8Group; ++i) {
                    amax = std::max(amax, std::fabs(static_cast<double>(b2f(w[size_t(r) * K + g * 32u + i]))));
                }
                const double s = h2d(sc[size_t(r) * G + g]);
                if (!(std::fabs(s - amax / 127.0) <= amax / 127.0 * 1.0e-3 + 1e-30)) ++bad;
                for (uint32_t i = 0; i < kq::kQ8Group; ++i) {
                    const size_t   idx = size_t(r) * K + g * 32u + i;
                    const double   wv  = static_cast<double>(b2f(w[idx]));
                    const int      qi  = q[idx];
                    if (qi < -127 || qi > 127 || std::fabs(qi * s - wv) > 0.6 * s + 1e-30) ++bad;
                }
            }
        }
        ++g_checks;
        if (bad != 0) {
            ++g_failures;
            std::fprintf(stderr, "FAIL [%s] weight quantizer: %zu bad elements / scales\n", name, bad);
        } else {
            std::printf("  ok   %-52s %u x %u\n", name, rows, K);
        }
    };

    const auto report = [&](const char* name, const std::vector<double>& ref, const std::vector<double>& got) {
        double num = 0, den = 0;
        bool   finite = true;
        for (size_t i = 0; i < ref.size(); ++i) {
            finite = finite && std::isfinite(got[i]);
            num += (got[i] - ref[i]) * (got[i] - ref[i]);
            den += ref[i] * ref[i];
        }
        const double rl2 = std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
        const double cs  = cosine(got, ref);
        ++g_checks;
        if (!finite || !(rl2 < kRelL2Max) || !(cs > kCosMin)) {
            ++g_failures;
            std::fprintf(stderr, "FAIL [%s]: rel_l2=%.4g (< %.3g) cosine=%.6f (> %.3f) finite=%d\n", name, rl2, kRelL2Max, cs,
                         kCosMin, finite ? 1 : 0);
        } else {
            std::printf("  ok   %-52s rel_l2=%.4g cosine=%.6f\n", name, rl2, cs);
        }
    };

    const auto bf_vec = [](const std::vector<uint16_t>& v) {
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) f[i] = b2f(v[i]);
        return f;
    };

    // ---- plain linear: y[M, N] = x @ W^T ----
    const auto linear_case = [&](uint32_t N, uint32_t K, uint64_t seed) {
        Rng r(seed);
        const std::vector<uint16_t> w = rand_bf16(r, size_t(N) * K, 0.02);
        const std::vector<float>    wf = bf_vec(w);
        QW                          qw;
        char                        nm[96];
        std::snprintf(nm, sizeof(nm), "q8 weights N=%u K=%u", N, K);
        quantize_check(nm, w, N, K, &qw);

        for (const uint32_t M : {16u, 8u, 1u, 24u}) {
            const std::vector<uint16_t> x  = make_x(r, M, K);
            const std::vector<float>    xf = bf_vec(x);
            DeviceBuffer                dx = dup(x);
            DeviceBuffer                a8 = dalloc(kq::q8_act_bytes(M, K));
            DeviceBuffer                as = dalloc(kq::q8_act_scale_bytes(M, K));
            const uint64_t              guard_rows = 16;  // rows past M must stay untouched
            DeviceBuffer                dy = dalloc((uint64_t(M) + guard_rows) * N * 2u);
            kq::launch_quantize_act_q8_0(hs, dx.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), M, K);
            kq::launch_linear_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), qw.q.dev_ptr(), qw.s.dev_ptr(), dy.dev_ptr(), M, N, K);
            sync();
            const std::vector<uint16_t> y = dl<uint16_t>(dy.view(), (size_t(M) + guard_rows) * N);

            std::vector<double> ref(size_t(M) * N), got(size_t(M) * N);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(xf[size_t(m) * K + k]) * double(wf[size_t(n) * K + k]);
                    ref[size_t(m) * N + n] = acc;
                    got[size_t(m) * N + n] = static_cast<double>(b2f(y[size_t(m) * N + n]));
                }
            }
            std::snprintf(nm, sizeof(nm), "q8 linear B=%u N=%u K=%u vs BF16", M, N, K);
            report(nm, ref, got);
            bool guard_clean = true;
            for (size_t i = size_t(M) * N; i < y.size(); ++i) guard_clean = guard_clean && (y[i] == 0u);
            CHECK(guard_clean);

            // determinism: a second launch of the same inputs is bit-identical
            DeviceBuffer dy2 = dalloc((uint64_t(M) + guard_rows) * N * 2u);
            kq::launch_linear_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), qw.q.dev_ptr(), qw.s.dev_ptr(), dy2.dev_ptr(), M, N, K);
            sync();
            const std::vector<uint16_t> y2 = dl<uint16_t>(dy2.view(), (size_t(M) + guard_rows) * N);
            check_bits("q8 linear determinism", y.data(), y2.data(), size_t(M) * N * 2u);

            if (M == 8u) {
                // rows are independent of the batch they travel in: the first 8 rows of a B = 16 batch must give the
                // same bits as the same 8 rows launched as B = 8
                const std::vector<uint16_t> x16 = make_x(r, 16u, K);
                DeviceBuffer                d16 = dup(x16);
                DeviceBuffer                a16 = dalloc(kq::q8_act_bytes(16u, K));
                DeviceBuffer                s16 = dalloc(kq::q8_act_scale_bytes(16u, K));
                DeviceBuffer                y16 = dalloc(16ull * N * 2u);
                kq::launch_quantize_act_q8_0(hs, d16.dev_ptr(), a16.dev_ptr(), s16.dev_ptr(), 16u, K);
                kq::launch_linear_q8_0(hs, a16.dev_ptr(), s16.dev_ptr(), qw.q.dev_ptr(), qw.s.dev_ptr(), y16.dev_ptr(), 16u, N, K);
                DeviceBuffer d8 = dup(std::vector<uint16_t>(x16.begin(), x16.begin() + size_t(8) * K));
                DeviceBuffer a8b = dalloc(kq::q8_act_bytes(8u, K));
                DeviceBuffer s8b = dalloc(kq::q8_act_scale_bytes(8u, K));
                DeviceBuffer y8b = dalloc(8ull * N * 2u);
                kq::launch_quantize_act_q8_0(hs, d8.dev_ptr(), a8b.dev_ptr(), s8b.dev_ptr(), 8u, K);
                kq::launch_linear_q8_0(hs, a8b.dev_ptr(), s8b.dev_ptr(), qw.q.dev_ptr(), qw.s.dev_ptr(), y8b.dev_ptr(), 8u, N, K);
                sync();
                const std::vector<uint16_t> r16 = dl<uint16_t>(y16.view(), size_t(16) * N);
                const std::vector<uint16_t> r8  = dl<uint16_t>(y8b.view(), size_t(8) * N);
                check_bits("q8 linear rows 0..7: B=8 == B=16", r8.data(), r16.data(), size_t(8) * N * 2u);
            }
        }
    };

    // ---- fused gate + up + SwiGLU: mid[M, I] = silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T) ----
    const auto swiglu_case = [&](uint32_t I, uint32_t K, uint64_t seed) {
        Rng r(seed);
        const std::vector<uint16_t> wg = rand_bf16(r, size_t(I) * K, 0.02);
        const std::vector<uint16_t> wu = rand_bf16(r, size_t(I) * K, 0.02);
        std::vector<uint16_t>       wgu;  // [2I, K]: gate rows then up rows
        wgu.reserve(size_t(2) * I * K);
        wgu.insert(wgu.end(), wg.begin(), wg.end());
        wgu.insert(wgu.end(), wu.begin(), wu.end());
        const std::vector<float> gf = bf_vec(wg), uf = bf_vec(wu);
        QW                       qw;
        char                     nm[96];
        std::snprintf(nm, sizeof(nm), "q8 gate|up weights 2I=%u K=%u", 2u * I, K);
        quantize_check(nm, wgu, 2u * I, K, &qw);

        for (const uint32_t M : {16u, 8u, 1u, 24u}) {
            const std::vector<uint16_t> x  = make_x(r, M, K);
            const std::vector<float>    xf = bf_vec(x);
            DeviceBuffer                dx = dup(x);
            DeviceBuffer                a8 = dalloc(kq::q8_act_bytes(M, K));
            DeviceBuffer                as = dalloc(kq::q8_act_scale_bytes(M, K));
            const uint64_t              guard_rows = 16;
            DeviceBuffer                dm = dalloc((uint64_t(M) + guard_rows) * I * 2u);
            kq::launch_quantize_act_q8_0(hs, dx.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), M, K);
            kq::launch_swiglu_gu_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), qw.q.dev_ptr(), qw.s.dev_ptr(), dm.dev_ptr(), M, I, K);
            sync();
            const std::vector<uint16_t> y = dl<uint16_t>(dm.view(), (size_t(M) + guard_rows) * I);

            std::vector<double> ref(size_t(M) * I), got(size_t(M) * I);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < I; ++n) {
                    double ag = 0, au = 0;
                    for (uint32_t k = 0; k < K; ++k) {
                        const double xv = double(xf[size_t(m) * K + k]);
                        ag += xv * double(gf[size_t(n) * K + k]);
                        au += xv * double(uf[size_t(n) * K + k]);
                    }
                    const double g = static_cast<double>(b2f(f2b(static_cast<float>(ag))));  // BF16 linear outputs
                    const double u = static_cast<double>(b2f(f2b(static_cast<float>(au))));
                    ref[size_t(m) * I + n] = g * sigm(g) * u;
                    got[size_t(m) * I + n] = static_cast<double>(b2f(y[size_t(m) * I + n]));
                }
            }
            std::snprintf(nm, sizeof(nm), "q8 gate|up|SwiGLU B=%u I=%u K=%u vs BF16", M, I, K);
            report(nm, ref, got);
            bool guard_clean = true;
            for (size_t i = size_t(M) * I; i < y.size(); ++i) guard_clean = guard_clean && (y[i] == 0u);
            CHECK(guard_clean);

            DeviceBuffer dm2 = dalloc((uint64_t(M) + guard_rows) * I * 2u);
            kq::launch_swiglu_gu_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), qw.q.dev_ptr(), qw.s.dev_ptr(), dm2.dev_ptr(), M, I, K);
            sync();
            const std::vector<uint16_t> y2 = dl<uint16_t>(dm2.view(), (size_t(M) + guard_rows) * I);
            check_bits("q8 gate|up|SwiGLU determinism", y.data(), y2.data(), size_t(M) * I * 2u);
        }
    };

    linear_case(2560u, 2048u, 0x13A1u);  // qkv (q 2048 | k 256 | v 256) x hidden
    linear_case(2048u, 6144u, 0x13A2u);  // down_proj
    linear_case(512u, 2048u, 0x13A3u);   // conv kernel projection (2 * Kc * G = 512)
    swiglu_case(6144u, 2048u, 0x13A4u);  // gate | up (I = 6144)
    swiglu_case(512u, 2048u, 0x13A5u);   // a short I: the 2048-wave padding / tail logic
}
