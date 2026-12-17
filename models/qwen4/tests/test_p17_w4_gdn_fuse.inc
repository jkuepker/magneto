// models/qwen4/tests/test_p17_w4_gdn_fuse.inc — [p17w4] fused GDN Gated RMSNorm + FITQ R_in(2048) + A8 quantize (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after the p17w3 .inc
// files). The owner of that file must add:
//     #include "test_p17_w4_gdn_fuse.inc"
//     test_p17_w4_gdn_fuse();                     (in `main`, after the p17w3 tests)
//
//   [p17w4-1] `launch_q4_gdn_gated_rmsnorm_fitq_quant_p17` is 0-bit-diff (a8 / amax / suma) vs `launch_gated_rmsnorm_bf16`
//             -> `launch_fitq_rotate_quant_a8(K = nv * 128, rot_in = 2048)`, T in {1, 4, 8, 16, 67}, nv in {16, 32},
//             eps = kQ4RmsEps (T > 1 includes an all-zero row: amax == 1e-8 floor).
//   [p17w4-2] T == 0 is a no-op; undersized / misaligned / bad-nv / bad-eps arguments are rejected.
//   [p17w4-3] `q4_set_gdn_rms_fitq_p17_override_for_test` / `q4_gdn_rms_fitq_p17_enabled` toggle semantics.

void p17w4_case(uint32_t T, uint32_t nv) {
    namespace fk = magneto::kernels;
    const uint32_t K = nv * 128u;
    Rng            r(0x17A40000ULL + uint64_t(T) * 64u + nv);
    void*          st = gpu.st->native_handle();

    auto o = rand_bf16(r, size_t(T) * K, 1.5);
    auto z = rand_bf16(r, size_t(T) * K, 2.0);
    if (T > 1u) {
        for (uint32_t i = 0; i < K; ++i) o[size_t(K) + i] = 0u;  // all-zero row
    }
    const auto            w = uni_bf16(r, 128, 0.5, 1.5);
    std::vector<uint32_t> sin(K / 32u);
    for (auto& wd : sin) wd = rand_u32(r);

    auto d_o = dup(o), d_z = dup(z), d_w = dup(w), d_sin = dup(sin);
    auto d_y = dalloc(size_t(T) * K * 2u);
    auto d_a_ref = dalloc(size_t(T) * K), d_amax_ref = dalloc(T * 4u), d_suma_ref = dalloc(T * 4u);
    auto d_a = dalloc(size_t(T) * K), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);

    CHECK_OK(launch_gated_rmsnorm_bf16(*gpu.st, d_o.view(), d_z.view(), d_w.view(), d_y.view(), T * nv, 128u, kQ4RmsEps));
    fk::launch_fitq_rotate_quant_a8(st, d_y.dev_ptr(), d_sin.dev_ptr(), d_a_ref.dev_ptr(), d_amax_ref.dev_ptr(),
                                    d_suma_ref.dev_ptr(), T, K, 2048u);
    CHECK_OK(launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(*gpu.st, d_o.view(), d_z.view(), d_w.view(), d_sin.view(),
                                                        d_a.view(), d_amax.view(), d_suma.view(), T, nv, kQ4RmsEps));
    sync();

    const std::string tag = "p17w4 gdn_rms_fitq T=" + std::to_string(T) + " nv=" + std::to_string(nv);
    check_bits((tag + " a8").c_str(), dl<int8_t>(d_a.view(), size_t(T) * K).data(),
               dl<int8_t>(d_a_ref.view(), size_t(T) * K).data(), size_t(T) * K);
    check_bits((tag + " amax").c_str(), dl<float>(d_amax.view(), T).data(), dl<float>(d_amax_ref.view(), T).data(),
               size_t(T) * 4u);
    check_bits((tag + " suma").c_str(), dl<int32_t>(d_suma.view(), T).data(),
               dl<int32_t>(d_suma_ref.view(), T).data(), size_t(T) * 4u);
    // o / z are read-only for the fused launcher.
    check_bits((tag + " o untouched").c_str(), dl<uint16_t>(d_o.view(), size_t(T) * K).data(), o.data(),
               size_t(T) * K * 2u);
    check_bits((tag + " z untouched").c_str(), dl<uint16_t>(d_z.view(), size_t(T) * K).data(), z.data(),
               size_t(T) * K * 2u);
}

void p17w4_validation() {
    constexpr uint32_t T = 2u, nv = 16u, K = nv * 128u;
    // Over-allocated by 64 B so shifted (misaligned) views still hold the full payload.
    auto d_o = dalloc(size_t(T) * K * 2u + 64u), d_z = dalloc(size_t(T) * K * 2u + 64u), d_w = dalloc(256u + 64u);
    auto d_s = dalloc(size_t(K / 32u) * 4u + 64u), d_a = dalloc(size_t(T) * K + 64u);
    auto d_m = dalloc(T * 4u + 64u), d_u = dalloc(T * 4u + 64u);
    const uint64_t bo = uint64_t(T) * K * 2u, bs = uint64_t(K / 32u) * 4u, ba = uint64_t(T) * K;
    auto run = [&](const DeviceView& o, const DeviceView& z, const DeviceView& w, const DeviceView& s,
                   const DeviceView& a, const DeviceView& m, const DeviceView& u, uint32_t t, uint32_t n, float eps) {
        return launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(*gpu.st, o, z, w, s, a, m, u, t, n, eps);
    };
    const DeviceView O = d_o.view().slice(0, bo), Z = d_z.view().slice(0, bo), W = d_w.view().slice(0, 256u),
                     S = d_s.view().slice(0, bs), A = d_a.view().slice(0, ba), M = d_m.view().slice(0, T * 4u),
                     U = d_u.view().slice(0, T * 4u);
    CHECK(run(O, Z, W, S, A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(run(O, Z, W, S, A, M, U, 0u, nv, kQ4RmsEps).ok());                 // T == 0: no-op
    CHECK(run(DeviceView{}, Z, W, S, A, M, U, 0u, nv, kQ4RmsEps).ok());      // T == 0 precedes validation
    CHECK(!run(O, Z, W, S, A, M, U, T, 8u, kQ4RmsEps).ok());                  // bad nv
    CHECK(!run(O, Z, W, S, A, M, U, T, 24u, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, A, M, U, T, nv, 0.0f).ok());                       // bad eps
    CHECK(!run(O, Z, W, S, A, M, U, T, nv, -1e-6f).ok());
    CHECK(!run(O, Z, W, S, A, M, U, T, nv, std::numeric_limits<float>::quiet_NaN()).ok());
    CHECK(!run(d_o.view().slice(0, bo - 1u), Z, W, S, A, M, U, T, nv, kQ4RmsEps).ok());  // undersized
    CHECK(!run(O, d_z.view().slice(0, bo - 1u), W, S, A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, d_w.view().slice(0, 255u), S, A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, d_s.view().slice(0, bs - 1u), A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, d_a.view().slice(0, ba - 1u), M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, A, d_m.view().slice(0, T * 4u - 1u), U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, A, M, d_u.view().slice(0, T * 4u - 1u), T, nv, kQ4RmsEps).ok());
    CHECK(!run(DeviceView{}, Z, W, S, A, M, U, T, nv, kQ4RmsEps).ok());       // null
    // Misaligned: 16 B for o / z / norm_w / a_i8_out, 4 B for sign_in / amax / suma (device allocations are >= 256 B aligned).
    CHECK(!run(d_o.view().slice(2, bo), Z, W, S, A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, d_z.view().slice(8, bo), W, S, A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, d_w.view().slice(4, 256u), S, A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, d_a.view().slice(4, ba), M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, d_s.view().slice(2, bs), A, M, U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, A, d_m.view().slice(2, T * 4u), U, T, nv, kQ4RmsEps).ok());
    CHECK(!run(O, Z, W, S, A, M, d_u.view().slice(2, T * 4u), T, nv, kQ4RmsEps).ok());
    // 4-byte aligned sign_in / amax / suma are accepted.
    CHECK(run(O, Z, W, d_s.view().slice(4, bs), A, d_m.view().slice(4, T * 4u), d_u.view().slice(4, T * 4u), T, nv,
              kQ4RmsEps).ok());
    sync();
}

void p17w4_toggle() {
    q4_set_gdn_rms_fitq_p17_override_for_test(0);
    CHECK(!q4_gdn_rms_fitq_p17_enabled());
    q4_set_gdn_rms_fitq_p17_override_for_test(1);
    CHECK(q4_gdn_rms_fitq_p17_enabled());
    q4_set_gdn_rms_fitq_p17_override_for_test(7);
    CHECK(q4_gdn_rms_fitq_p17_enabled());
    q4_set_gdn_rms_fitq_p17_override_for_test(-1);  // env / default (ON unless MAGNETO_Q4_GDN_RMS_FITQ_P17=0)
    const char* e = std::getenv("MAGNETO_Q4_GDN_RMS_FITQ_P17");
    const bool  env_on = !(e != nullptr && e[0] == '0' && e[1] == '\0');
    CHECK(q4_gdn_rms_fitq_p17_enabled() == env_on);
}

[[maybe_unused]] void test_p17_w4_gdn_fuse() {
    std::printf("[p17w4] fused GDN gated RMSNorm + R_in(2048) + A8 quantize (0-bit-diff vs gated_rmsnorm + rotate_quant)\n");
    struct Reset {
        ~Reset() { q4_set_gdn_rms_fitq_p17_override_for_test(-1); }
    } reset_guard;
    for (const uint32_t nv : {16u, 32u}) {
        for (const uint32_t T : {1u, 4u, 8u, 16u, 67u}) p17w4_case(T, nv);
    }
    p17w4_validation();
    p17w4_toggle();
}
