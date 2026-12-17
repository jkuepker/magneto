// [P16-W14] Track 4 (Decode & GDN Kernel-Count Slash) unit tests (included inside the anonymous namespace of
// test_qwen4_kernels_gpu.cpp).
//   A. MAGNETO_Q4_GATED_RMS_HADQ_W14 (`k_gated_rmsnorm_had_quant_w14`):
//      knob / override (-1/0/1) / default-on / launch counter / negative done_off & done_bytes guards;
//      0-bit-diff `a_i8` & `a_scale` vs `launch_gated_rmsnorm_bf16` + `launch_exl3_w4a8_preq` (including `T == 1`
//      pre-packed `k_exl3_w4a8_had_quant_m1` AND `T >= 2` plain `k_exl3_w4a8_had_quant_nosum_reg`) across
//      nv in {16, 32} (K in {2048, 4096}), T in {1, 2, 3, 4, 8, 16}; `done` buffer zeroed from 0xA5 poison;
//      tail guard untouched; sanitization (all-zero, NaN/Inf, amax > 1e20); `rows_exact`; end-to-end
//      `launch_exl3_w4a8_dense_preq` (both M == 1 and M > 1) 0-bit-diff; HipGraph capture + 2 replays (T=1 & T>1).
//   B. MAGNETO_Q4_GDN_AB_HADQ_W14 (`k_q4_gdn_ab_had_quant_w14`):
//      knob / override (-1/0/1) / default-on / launch counter / negative done_off & done_bytes guards;
//      0-bit-diff `y_a`, `y_b`, `a_i8`, `a_scale` vs `launch_q4_gdn_ab_bf16` + `launch_exl3_w4a8_preq` (`T == 1`
//      pre-packed + `T >= 2` plain) across N in {16, 32}, K = 2048, T in {1, 2, 4, 8, 9, 16}; aligned & +2B unaligned
//      `x`/`w_a`/`w_b`; `done` zeroed from 0xA5 poison; sanitization (all-zero, NaN/Inf, amax > 1e20); `rows_exact`;
//      end-to-end `launch_exl3_w4a8_dense_preq` (M=1 & M>1) 0-bit-diff; HipGraph capture + 2 replays (T=1 & T>1).
//   C. MAGNETO_Q4_DFLASH_FUSE_Q8_W14 (`k_q4_swiglu_gu_q8_w14` via `launch_swiglu_gu_q4_0_to_q8`):
//      knob / override (-1/0/1) / default-on / launch counter; 0-bit-diff `out_mid_q8` & `out_mid_q8_scales` (including
//      padded rows M .. Mpad - 1) vs `launch_swiglu_gu_q4_0` + `launch_quantize_act_q8_0` under BOTH `W13=0` and `W13=1`
//      across M in {1, 2, 4, 8, 12, 16, 17}, I in {512, 2048, 6144}, K in {512, 1536, 2048}; end-to-end downstream
//      `launch_linear_q4_0` 0-bit-diff; determinism; HipGraph capture + 2 replays.

} // namespace
#include "exl3_w4a8_launchers.hpp"

namespace magneto::qwen4 {

void     q4_gated_rms_hadq_set_w14_override_for_test(int mode);
bool     q4_gated_rms_hadq_w14_enabled() noexcept;
uint64_t q4_gated_rms_hadq_w14_launches_for_test() noexcept;
Status   launch_gated_rmsnorm_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                            const DeviceView& w, const DeviceView& suh_f16, const DeviceView& dense_ws,
                                            uint32_t T, uint32_t nv, float eps, uint64_t a_i8_off,
                                            uint64_t a_scale_off, uint64_t done_off, uint64_t done_bytes);

void     q4_gdn_ab_hadq_set_w14_override_for_test(int mode);
bool     q4_gdn_ab_hadq_w14_enabled() noexcept;
uint64_t q4_gdn_ab_hadq_w14_launches_for_test() noexcept;
Status   launch_q4_gdn_ab_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& w_a,
                                        const DeviceView& w_b, const DeviceView& suh_f16, const DeviceView& y_a,
                                        const DeviceView& y_b, const DeviceView& dense_ws, uint32_t T, uint32_t N,
                                        uint32_t K, uint64_t a_i8_off, uint64_t a_scale_off, uint64_t done_off,
                                        uint64_t done_bytes);

void     qwen4_dflash_set_w13_override_for_test(int mode);
void     qwen4_dflash_set_fuse_q8_w14_override_for_test(int mode);
bool     q4_dflash_fuse_q8_w14_enabled() noexcept;
uint64_t q4_dflash_fuse_q8_w14_launches_for_test() noexcept;

namespace k_dflash_q8 {
int32_t launch_swiglu_gu_q4_0_to_q8(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                     const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales, uint32_t M,
                                     uint32_t I, uint32_t K);
} // namespace k_dflash_q8

} // namespace magneto::qwen4

namespace {

inline constexpr uint64_t p16w14_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

struct P16W14DenseOffsets {
    uint64_t done_off    = 0u;
    uint64_t done_bytes  = 1024u;
    uint64_t a_i8_off    = 1024u;
    uint64_t a_scale_off = 0u;
};

inline P16W14DenseOffsets p16w14_dense_offsets(uint32_t T, uint32_t K) noexcept {
    P16W14DenseOffsets o{};
    o.done_off    = 0u;
    o.done_bytes  = 1024u;
    o.a_i8_off    = 1024u;
    o.a_scale_off = 1024u + p16w14_align256(uint64_t(T) * K);
    return o;
}

inline uint16_t p16w14_f32_to_f16_rne(float f) {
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

inline std::vector<int16_t> p16w14_rand_trellis(Rng& r, uint32_t K, uint32_t N, uint32_t k_bits) {
    const size_t         n_i16 = static_cast<size_t>(K / 16u) * (N / 16u) * (16u * k_bits);
    std::vector<int16_t> v(n_i16);
    for (size_t i = 0; i < n_i16; ++i) v[i] = static_cast<int16_t>(r.u64() & 0xFFFFu);
    return v;
}

inline std::vector<uint16_t> p16w14_rand_f16_scales(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        const double val = (r.u64() & 1u) ? mag : -mag;
        x                = p16w14_f32_to_f16_rne(static_cast<float>(val));
    }
    return v;
}

template <class V>
bool p16w14_same(const V& a, const V& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

bool p16w14_all_zero(const std::vector<uint8_t>& v) {
    for (const uint8_t b : v) {
        if (b != 0u) return false;
    }
    return true;
}

bool p16w14_all_eq(const std::vector<uint8_t>& v, uint8_t val) {
    for (const uint8_t b : v) {
        if (b != val) return false;
    }
    return true;
}

[[maybe_unused]] void p16w14_test_gated_rms_hadq() {
    namespace mk = magneto::kernels;
    std::printf("[p16-w14] GATED_RMS_HADQ_W14 (k_gated_rmsnorm_had_quant_w14) vs gated_rmsnorm + preq: 0-bit-diff\n");

    q4_gated_rms_hadq_set_w14_override_for_test(0);
    CHECK(!q4_gated_rms_hadq_w14_enabled());
    q4_gated_rms_hadq_set_w14_override_for_test(1);
    CHECK(q4_gated_rms_hadq_w14_enabled());
    q4_gated_rms_hadq_set_w14_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GATED_RMS_HADQ_W14") == nullptr) CHECK(q4_gated_rms_hadq_w14_enabled());

    Rng   r(0x1614A001ULL);
    void* hs = gpu.st->native_handle();

    constexpr uint32_t kMaxT  = 16u;
    constexpr uint32_t kGuard = 512u;

    for (const uint32_t nv : {16u, 32u}) {
        const uint32_t K        = nv * kQ4GdnHeadDim;
        const auto     x_all    = rand_bf16(r, size_t(kMaxT) * K, 1.4);
        const auto     z_all    = rand_bf16(r, size_t(kMaxT) * K, 1.8);
        const auto     w_b      = uni_bf16(r, kQ4GdnHeadDim, -0.7, 1.7);
        const auto     suh_f16  = p16w14_rand_f16_scales(r, K, 0.5, 1.5);
        DeviceBuffer   d_x_all  = dup(x_all);
        DeviceBuffer   d_z_all  = dup(z_all);
        DeviceBuffer   d_w      = dup(w_b);
        DeviceBuffer   d_suh    = dup(suh_f16);
        DeviceBuffer   d_on     = dalloc(size_t(kMaxT) * K * 2u);
        const uint64_t ws_cap   = mk::exl3_w4a8_dense_ws_bytes(kMaxT, K, 2048u);
        DeviceBuffer   d_ws_ref = dalloc(ws_cap);
        DeviceBuffer   d_ws_fus = dalloc(ws_cap + kGuard);

        // T == 0 no-op + negative done_off / done_bytes guards (M2).
        {
            const uint64_t c0 = q4_gated_rms_hadq_w14_launches_for_test();
            const auto     o0 = p16w14_dense_offsets(1u, K);
            CHECK_OK(launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(),
                                                        d_suh.view(), d_ws_fus.view(), 0u, nv, kQ4RmsEps,
                                                        o0.a_i8_off, o0.a_scale_off, o0.done_off, o0.done_bytes));
            CHECK(!launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(), d_suh.view(),
                                                      d_ws_fus.view(), 1u, nv, kQ4RmsEps, o0.a_i8_off, o0.a_scale_off,
                                                      256u, 1024u)
                       .ok());
            CHECK(!launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(), d_suh.view(),
                                                      d_ws_fus.view(), 1u, nv, kQ4RmsEps, o0.a_i8_off, o0.a_scale_off,
                                                      0u, 0u)
                       .ok());
            CHECK(!launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(), d_suh.view(),
                                                      d_ws_fus.view(), 1u, nv, kQ4RmsEps, o0.a_i8_off, o0.a_scale_off,
                                                      0u, 512u)
                       .ok());
            // L-A: a_i8 / a_scale offsets < 1024 or overlapping must be rejected.
            CHECK(!launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(), d_suh.view(),
                                                      d_ws_fus.view(), 1u, nv, kQ4RmsEps, 512u, o0.a_scale_off, 0u,
                                                      1024u)
                       .ok());
            CHECK(!launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(), d_suh.view(),
                                                      d_ws_fus.view(), 1u, nv, kQ4RmsEps, o0.a_i8_off, 512u, 0u, 1024u)
                       .ok());
            CHECK(!launch_gated_rmsnorm_had_quant_w14(*gpu.st, d_x_all.view(), d_z_all.view(), d_w.view(), d_suh.view(),
                                                      d_ws_fus.view(), 1u, nv, kQ4RmsEps, o0.a_i8_off, o0.a_i8_off, 0u,
                                                      1024u)
                       .ok());
            sync();
            CHECK(q4_gated_rms_hadq_w14_launches_for_test() == c0);
        }

        // Collect T = 2..16 rows_exact baseline from T = 2 [row t, row t] and T = 1 a_scale per row.
        std::vector<int8_t> a2_plain(size_t(kMaxT) * K);
        std::vector<float>  s1_all(kMaxT);

        for (const uint32_t T : {1u, 2u, 3u, 4u, 8u, 16u}) {
            const P16W14DenseOffsets off    = p16w14_dense_offsets(T, K);
            const uint64_t           sc_end = off.a_scale_off + p16w14_align256(uint64_t(T) * 4u);

            // Reference: gated_rmsnorm -> on; then launch_exl3_w4a8_preq directly (T==1 uses had_quant_m1<false>,
            // T>=2 uses had_quant_nosum_reg).
            CHECK_OK(gpu.st->memset_async(d_on.view(), 0, size_t(T) * K * 2u));
            CHECK_OK(launch_gated_rmsnorm_bf16(*gpu.st, d_x_all.view(0, size_t(T) * K * 2u),
                                               d_z_all.view(0, size_t(T) * K * 2u), d_w.view(),
                                               d_on.view(0, size_t(T) * K * 2u), T * nv, kQ4GdnHeadDim, kQ4RmsEps));
            CHECK_OK(gpu.st->memset_async(d_ws_ref.view(), 0x5A, ws_cap));
            mk::exl3_w4a8_set_hadq_reg_override_for_test(1);
            mk::launch_exl3_w4a8_preq(hs, d_on.dev_ptr(), d_suh.dev_ptr(), d_ws_ref.dev_ptr(), T, K, false);
            sync();
            mk::exl3_w4a8_set_hadq_reg_override_for_test(-1);

            const auto ref_i8 = dl<int8_t>(d_ws_ref.view(off.a_i8_off, size_t(T) * K), size_t(T) * K);
            const auto ref_sc = dl<float>(d_ws_ref.view(off.a_scale_off, size_t(T) * 4u), T);

            // Fused: poison entire workspace + guard with 0xA5 first.
            CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap + kGuard));
            const uint64_t lc0 = q4_gated_rms_hadq_w14_launches_for_test();
            CHECK_OK(launch_gated_rmsnorm_had_quant_w14(
                *gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_z_all.view(0, size_t(T) * K * 2u), d_w.view(),
                d_suh.view(), d_ws_fus.view(0, ws_cap), T, nv, kQ4RmsEps, off.a_i8_off, off.a_scale_off,
                off.done_off, off.done_bytes));
            sync();
            CHECK(q4_gated_rms_hadq_w14_launches_for_test() == lc0 + 1u);

            const auto fus_i8   = dl<int8_t>(d_ws_fus.view(off.a_i8_off, size_t(T) * K), size_t(T) * K);
            const auto fus_sc   = dl<float>(d_ws_fus.view(off.a_scale_off, size_t(T) * 4u), T);
            const auto fus_done = dl<uint8_t>(d_ws_fus.view(off.done_off, off.done_bytes), off.done_bytes);
            const auto guard    = dl<uint8_t>(d_ws_fus.view(sc_end, kGuard), kGuard);

            const bool eq_i8 = p16w14_same(fus_i8, ref_i8);
            const bool eq_sc = p16w14_same(fus_sc, ref_sc);
            const bool dn_ok = p16w14_all_zero(fus_done);
            const bool gd_ok = p16w14_all_eq(guard, 0xA5u);
            bool       fin   = true;
            for (const float v : fus_sc) fin = fin && std::isfinite(v) && v >= 0.0f;

            CHECK(eq_i8 && eq_sc && dn_ok && gd_ok && fin);
            std::printf("  %s nv=%-2u K=%-4u T=%-2u (%s) a_i8=%s a_scale=%s done=%s guard=%s\n",
                        (eq_i8 && eq_sc && dn_ok && gd_ok && fin) ? "ok  " : "FAIL", nv, K, T,
                        (T == 1u) ? "packed" : "plain ", eq_i8 ? "bit-eq" : "DIFF", eq_sc ? "bit-eq" : "DIFF",
                        dn_ok ? "zero" : "DIRTY", gd_ok ? "ok" : "OVERRUN");

            if (T == 1u) {
                s1_all[0] = fus_sc[0];
                for (uint32_t t = 1u; t < kMaxT; ++t) {
                    const size_t xoff = size_t(t) * K * 2u;
                    CHECK_OK(launch_gated_rmsnorm_had_quant_w14(
                        *gpu.st, d_x_all.view(xoff, size_t(K) * 2u), d_z_all.view(xoff, size_t(K) * 2u), d_w.view(),
                        d_suh.view(), d_ws_fus.view(0, ws_cap), 1u, nv, kQ4RmsEps, off.a_i8_off, off.a_scale_off,
                        off.done_off, off.done_bytes));
                    sync();
                    s1_all[t] = dl<float>(d_ws_fus.view(off.a_scale_off, 4u), 1u)[0];
                }
            } else if (T == 2u) {
                std::memcpy(a2_plain.data(), fus_i8.data(), size_t(2u) * K);
                // Populate remaining rows [2..15] via T=2 launches of [row t, row t] for plain rows_exact check.
                const auto off2 = p16w14_dense_offsets(2u, K);
                for (uint32_t t = 2u; t < kMaxT; t += 2u) {
                    const size_t xoff = size_t(t) * K * 2u;
                    CHECK_OK(launch_gated_rmsnorm_had_quant_w14(
                        *gpu.st, d_x_all.view(xoff, size_t(2u) * K * 2u), d_z_all.view(xoff, size_t(2u) * K * 2u),
                        d_w.view(), d_suh.view(), d_ws_fus.view(0, ws_cap), 2u, nv, kQ4RmsEps, off2.a_i8_off,
                        off2.a_scale_off, off2.done_off, off2.done_bytes));
                    sync();
                    const auto p2 = dl<int8_t>(d_ws_fus.view(off2.a_i8_off, size_t(2u) * K), size_t(2u) * K);
                    std::memcpy(&a2_plain[size_t(t) * K], p2.data(), size_t(2u) * K);
                }
            } else {
                const bool re_i8 = std::memcmp(fus_i8.data(), a2_plain.data(), size_t(T) * K) == 0;
                const bool re_sc = std::memcmp(fus_sc.data(), s1_all.data(), size_t(T) * 4u) == 0;
                CHECK(re_i8 && re_sc);
                std::printf("  %s nv=%-2u K=%-4u T=%-2u rows_exact (a_i8 vs T=2, a_scale vs T=1): %s\n",
                            (re_i8 && re_sc) ? "ok  " : "FAIL", nv, K, T, (re_i8 && re_sc) ? "bit-eq" : "DIFF");
            }
        }

        // L2: Sanitization tests (all-zero row, NaN/Inf row, amax > 1e20 row) at T = 1 (packed) and T = 3 (plain).
        {
            const uint32_t     T_san = 3u;
            std::vector<uint16_t> xs(size_t(T_san) * K, 0u);
            std::vector<uint16_t> zs(size_t(T_san) * K, 0u);
            // Row 0: all zero; Row 1: NaN + +Inf; Row 2: x = 1.0 (finite sum-sq), w = 1e25 (finite output > 1e20)
            xs[size_t(1u) * K + 0u]  = 0x7FC0u; // qNaN
            xs[size_t(1u) * K + 17u] = 0x7F80u; // +Inf
            for (uint32_t k = 0u; k < K; ++k) {
                xs[size_t(2u) * K + k] = f2b(1.0f);
                zs[size_t(2u) * K + k] = f2b(10.0f);
            }
            const auto   w_large = std::vector<uint16_t>(kQ4GdnHeadDim, f2b(1.0e25f));
            DeviceBuffer d_xs    = dup(xs);
            DeviceBuffer d_zs    = dup(zs);
            DeviceBuffer d_w1    = dup(w_large);
            for (const uint32_t Ts : {1u, 3u}) {
                const auto off = p16w14_dense_offsets(Ts, K);
                CHECK_OK(launch_gated_rmsnorm_bf16(*gpu.st, d_xs.view(0, size_t(Ts) * K * 2u),
                                                   d_zs.view(0, size_t(Ts) * K * 2u), d_w1.view(),
                                                   d_on.view(0, size_t(Ts) * K * 2u), Ts * nv, kQ4GdnHeadDim,
                                                   kQ4RmsEps));
                CHECK_OK(gpu.st->memset_async(d_ws_ref.view(), 0x5A, ws_cap));
                mk::exl3_w4a8_set_hadq_reg_override_for_test(1);
                mk::launch_exl3_w4a8_preq(hs, d_on.dev_ptr(), d_suh.dev_ptr(), d_ws_ref.dev_ptr(), Ts, K, false);
                sync();
                mk::exl3_w4a8_set_hadq_reg_override_for_test(-1);

                CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap));
                CHECK_OK(launch_gated_rmsnorm_had_quant_w14(
                    *gpu.st, d_xs.view(0, size_t(Ts) * K * 2u), d_zs.view(0, size_t(Ts) * K * 2u), d_w1.view(),
                    d_suh.view(), d_ws_fus.view(0, ws_cap), Ts, nv, kQ4RmsEps, off.a_i8_off, off.a_scale_off,
                    off.done_off, off.done_bytes));
                sync();

                const auto ri8 = dl<int8_t>(d_ws_ref.view(off.a_i8_off, size_t(Ts) * K), size_t(Ts) * K);
                const auto rsc = dl<float>(d_ws_ref.view(off.a_scale_off, size_t(Ts) * 4u), Ts);
                const auto fi8 = dl<int8_t>(d_ws_fus.view(off.a_i8_off, size_t(Ts) * K), size_t(Ts) * K);
                const auto fsc = dl<float>(d_ws_fus.view(off.a_scale_off, size_t(Ts) * 4u), Ts);
                const bool sok = p16w14_same(fi8, ri8) && p16w14_same(fsc, rsc) && fsc[0] == 0.0f &&
                                 (Ts == 1u || (fsc[1] == 0.0f && fsc[2] == 0.0f));
                CHECK(sok);
                std::printf("  %s nv=%-2u T=%u sanitization (zero/NaN/Inf/amax>1e20): %s\n", sok ? "ok  " : "FAIL", nv,
                            Ts, sok ? "bit-eq" : "DIFF");
            }
        }

        // End-to-end EXL3 mul24 projection (`launch_exl3_w4a8_dense_preq` vs `gated_rmsnorm` + `launch_exl3_w4a8_dense`)
        // plus HipGraph capture + 2 replays at BOTH T = 1 (packed M=1 path) and T > 1 (T=4 for nv=16, T=8 for nv=32).
        {
            const uint32_t     N_out = 2048u;
            const auto         tr    = p16w14_rand_trellis(r, K, N_out, 4u);
            const auto         svh   = p16w14_rand_f16_scales(r, N_out, 0.04, 0.08);
            DeviceBuffer       d_tr  = dup(tr);
            DeviceBuffer       d_svh = dup(svh);
            mk::Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N_out, 4u, mk::kExl3CodebookMul24};

            for (const uint32_t T : {1u, (nv == 16u) ? 4u : 8u}) {
                DeviceBuffer d_y_ref = dalloc(size_t(T) * N_out * 2u);
                DeviceBuffer d_y_fus = dalloc(size_t(T) * N_out * 2u);
                const auto   off     = p16w14_dense_offsets(T, K);

                auto run_ref_e2e = [&]() {
                    CHECK_OK(gpu.st->memset_async(d_ws_ref.view(), 0, ws_cap));
                    CHECK_OK(launch_gated_rmsnorm_bf16(*gpu.st, d_x_all.view(0, size_t(T) * K * 2u),
                                                       d_z_all.view(0, size_t(T) * K * 2u), d_w.view(),
                                                       d_on.view(0, size_t(T) * K * 2u), T * nv, kQ4GdnHeadDim,
                                                       kQ4RmsEps));
                    mk::launch_exl3_w4a8_dense(hs, d_on.dev_ptr(), wv, d_y_ref.dev_ptr(), d_ws_ref.dev_ptr(), T, false,
                                               4u, false);
                    sync();
                    return dl<uint16_t>(d_y_ref.view(), size_t(T) * N_out);
                };
                const auto ref_y = run_ref_e2e();

                CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap));
                CHECK_OK(launch_gated_rmsnorm_had_quant_w14(
                    *gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_z_all.view(0, size_t(T) * K * 2u), d_w.view(),
                    d_suh.view(), d_ws_fus.view(0, ws_cap), T, nv, kQ4RmsEps, off.a_i8_off, off.a_scale_off,
                    off.done_off, off.done_bytes));
                mk::launch_exl3_w4a8_dense_preq(hs, wv, d_y_fus.dev_ptr(), d_ws_fus.dev_ptr(), T, false, 4u, false);
                sync();
                const auto fus_y  = dl<uint16_t>(d_y_fus.view(), size_t(T) * N_out);
                const bool e2e_ok = p16w14_same(fus_y, ref_y);
                CHECK(e2e_ok);
                std::printf("  %s nv=%-2u T=%u end-to-end dense_preq y_out: %s\n", e2e_ok ? "ok  " : "FAIL", nv, T,
                            e2e_ok ? "bit-eq" : "DIFF");

                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_gated_rmsnorm_had_quant_w14(
                    *gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_z_all.view(0, size_t(T) * K * 2u), d_w.view(),
                    d_suh.view(), d_ws_fus.view(0, ws_cap), T, nv, kQ4RmsEps, off.a_i8_off, off.a_scale_off,
                    off.done_off, off.done_bytes));
                mk::launch_exl3_w4a8_dense_preq(hs, wv, d_y_fus.dev_ptr(), d_ws_fus.dev_ptr(), T, false, 4u, false);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        const auto nx = rand_bf16(r, size_t(T) * K, 1.4);
                        const auto nz = rand_bf16(r, size_t(T) * K, 1.8);
                        upload_bytes(d_x_all.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                        upload_bytes(d_z_all.view(0, nz.size() * 2u), nz.data(), nz.size() * 2u);
                        CHECK_OK(
                            gpu.st->memset_async(d_ws_fus.view(off.done_off, off.done_bytes), 0xA5, off.done_bytes));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto gy  = dl<uint16_t>(d_y_fus.view(), size_t(T) * N_out);
                        const auto ry  = run_ref_e2e();
                        const bool gok = p16w14_same(gy, ry);
                        CHECK(gok);
                        std::printf("  %s nv=%-2u T=%u HipGraph replay %d vs eager ref: %s\n", gok ? "ok  " : "FAIL",
                                    nv, T, rep, gok ? "bit-eq" : "DIFF");
                    }
                }
            }
        }
    }
}

[[maybe_unused]] void p16w14_test_gdn_ab_hadq() {
    namespace mk = magneto::kernels;
    std::printf("[p16-w14] GDN_AB_HADQ_W14 (k_q4_gdn_ab_had_quant_w14) vs gdn_ab + preq: 0-bit-diff\n");

    q4_gdn_ab_hadq_set_w14_override_for_test(0);
    CHECK(!q4_gdn_ab_hadq_w14_enabled());
    q4_gdn_ab_hadq_set_w14_override_for_test(1);
    CHECK(q4_gdn_ab_hadq_w14_enabled());
    q4_gdn_ab_hadq_set_w14_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GDN_AB_HADQ_W14") == nullptr) CHECK(q4_gdn_ab_hadq_w14_enabled());

    Rng                r(0x1614B002ULL);
    void*              hs     = gpu.st->native_handle();
    constexpr uint32_t K      = 2048u;
    constexpr uint32_t kMaxT  = 16u;
    constexpr uint32_t kGuard = 512u;

    for (const uint32_t N : {16u, 32u}) {
        const auto     wa_b     = rand_bf16(r, size_t(N) * K, 0.35);
        const auto     wb_b     = rand_bf16(r, size_t(N) * K, 0.35);
        const auto     suh_f16  = p16w14_rand_f16_scales(r, K, 0.5, 1.5);
        const auto     x_all    = rand_bf16(r, size_t(kMaxT) * K, 1.2);
        DeviceBuffer   d_wa     = dup(wa_b);
        DeviceBuffer   d_wb     = dup(wb_b);
        DeviceBuffer   d_suh    = dup(suh_f16);
        DeviceBuffer   d_x_all  = dup(x_all);
        DeviceBuffer   d_ya_ref = dalloc(size_t(kMaxT) * N * 2u);
        DeviceBuffer   d_yb_ref = dalloc(size_t(kMaxT) * N * 2u);
        DeviceBuffer   d_ya_fus = dalloc(size_t(kMaxT) * N * 2u);
        DeviceBuffer   d_yb_fus = dalloc(size_t(kMaxT) * N * 2u);
        const uint64_t ws_cap   = mk::exl3_w4a8_dense_ws_bytes(kMaxT, K, 2048u);
        DeviceBuffer   d_ws_ref = dalloc(ws_cap);
        DeviceBuffer   d_ws_fus = dalloc(ws_cap + kGuard);

        // T == 0 no-op + negative done_off / done_bytes guards (M2).
        {
            const uint64_t c0 = q4_gdn_ab_hadq_w14_launches_for_test();
            const auto     o0 = p16w14_dense_offsets(1u, K);
            CHECK_OK(launch_q4_gdn_ab_had_quant_w14(*gpu.st, d_x_all.view(), d_wa.view(), d_wb.view(), d_suh.view(),
                                                    d_ya_fus.view(), d_yb_fus.view(), d_ws_fus.view(), 0u, N, K,
                                                    o0.a_i8_off, o0.a_scale_off, o0.done_off, o0.done_bytes));
            CHECK(!launch_q4_gdn_ab_had_quant_w14(*gpu.st, d_x_all.view(), d_wa.view(), d_wb.view(), d_suh.view(),
                                                  d_ya_fus.view(), d_yb_fus.view(), d_ws_fus.view(), 1u, N, K,
                                                  o0.a_i8_off, o0.a_scale_off, 256u, 1024u)
                       .ok());
            CHECK(!launch_q4_gdn_ab_had_quant_w14(*gpu.st, d_x_all.view(), d_wa.view(), d_wb.view(), d_suh.view(),
                                                  d_ya_fus.view(), d_yb_fus.view(), d_ws_fus.view(), 1u, N, K,
                                                  o0.a_i8_off, o0.a_scale_off, 0u, 0u)
                       .ok());
            // L-A: a_i8 / a_scale offsets < 1024 or overlapping must be rejected.
            CHECK(!launch_q4_gdn_ab_had_quant_w14(*gpu.st, d_x_all.view(), d_wa.view(), d_wb.view(), d_suh.view(),
                                                  d_ya_fus.view(), d_yb_fus.view(), d_ws_fus.view(), 1u, N, K, 512u,
                                                  o0.a_scale_off, 0u, 1024u)
                       .ok());
            CHECK(!launch_q4_gdn_ab_had_quant_w14(*gpu.st, d_x_all.view(), d_wa.view(), d_wb.view(), d_suh.view(),
                                                  d_ya_fus.view(), d_yb_fus.view(), d_ws_fus.view(), 1u, N, K,
                                                  o0.a_i8_off, 512u, 0u, 1024u)
                       .ok());
            CHECK(!launch_q4_gdn_ab_had_quant_w14(*gpu.st, d_x_all.view(), d_wa.view(), d_wb.view(), d_suh.view(),
                                                  d_ya_fus.view(), d_yb_fus.view(), d_ws_fus.view(), 1u, N, K,
                                                  o0.a_i8_off, o0.a_i8_off, 0u, 1024u)
                       .ok());
            sync();
            CHECK(q4_gdn_ab_hadq_w14_launches_for_test() == c0);
        }

        std::vector<uint16_t> ya1(size_t(kMaxT) * N), yb1(size_t(kMaxT) * N);
        std::vector<int8_t>   a2_plain(size_t(kMaxT) * K);
        std::vector<float>    s1(kMaxT);

        for (const uint32_t T : {1u, 2u, 4u, 8u, 9u, 16u}) {
            const P16W14DenseOffsets off    = p16w14_dense_offsets(T, K);
            const uint64_t           sc_end = off.a_scale_off + p16w14_align256(uint64_t(T) * 4u);

            CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_wa.view(), d_wb.view(),
                                           d_ya_ref.view(0, size_t(T) * N * 2u), d_yb_ref.view(0, size_t(T) * N * 2u),
                                           T, N, K));
            CHECK_OK(gpu.st->memset_async(d_ws_ref.view(), 0x5A, ws_cap));
            mk::exl3_w4a8_set_hadq_reg_override_for_test(1);
            mk::launch_exl3_w4a8_preq(hs, d_x_all.dev_ptr(), d_suh.dev_ptr(), d_ws_ref.dev_ptr(), T, K, false);
            sync();
            mk::exl3_w4a8_set_hadq_reg_override_for_test(-1);

            const auto ref_ya = dl<uint16_t>(d_ya_ref.view(), size_t(T) * N);
            const auto ref_yb = dl<uint16_t>(d_yb_ref.view(), size_t(T) * N);
            const auto ref_i8 = dl<int8_t>(d_ws_ref.view(off.a_i8_off, size_t(T) * K), size_t(T) * K);
            const auto ref_sc = dl<float>(d_ws_ref.view(off.a_scale_off, size_t(T) * 4u), T);

            CHECK_OK(gpu.st->memset_async(d_ya_fus.view(), 0xA5, size_t(kMaxT) * N * 2u));
            CHECK_OK(gpu.st->memset_async(d_yb_fus.view(), 0xA5, size_t(kMaxT) * N * 2u));
            CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap + kGuard));
            const uint64_t lc0 = q4_gdn_ab_hadq_w14_launches_for_test();
            CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                *gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_wa.view(), d_wb.view(), d_suh.view(),
                d_ya_fus.view(0, size_t(T) * N * 2u), d_yb_fus.view(0, size_t(T) * N * 2u), d_ws_fus.view(0, ws_cap),
                T, N, K, off.a_i8_off, off.a_scale_off, off.done_off, off.done_bytes));
            sync();
            CHECK(q4_gdn_ab_hadq_w14_launches_for_test() == lc0 + 1u);

            const auto fus_ya   = dl<uint16_t>(d_ya_fus.view(), size_t(T) * N);
            const auto fus_yb   = dl<uint16_t>(d_yb_fus.view(), size_t(T) * N);
            const auto fus_i8   = dl<int8_t>(d_ws_fus.view(off.a_i8_off, size_t(T) * K), size_t(T) * K);
            const auto fus_sc   = dl<float>(d_ws_fus.view(off.a_scale_off, size_t(T) * 4u), T);
            const auto fus_done = dl<uint8_t>(d_ws_fus.view(off.done_off, off.done_bytes), off.done_bytes);
            const auto guard    = dl<uint8_t>(d_ws_fus.view(sc_end, kGuard), kGuard);

            const bool eq_a  = p16w14_same(fus_ya, ref_ya);
            const bool eq_b  = p16w14_same(fus_yb, ref_yb);
            const bool eq_i8 = p16w14_same(fus_i8, ref_i8);
            const bool eq_sc = p16w14_same(fus_sc, ref_sc);
            const bool dn_ok = p16w14_all_zero(fus_done);
            const bool gd_ok = p16w14_all_eq(guard, 0xA5u);
            CHECK(eq_a && eq_b && eq_i8 && eq_sc && dn_ok && gd_ok);
            std::printf("  %s N=%-2u T=%-2u (%s) y_a=%s y_b=%s a_i8=%s a_scale=%s done=%s guard=%s\n",
                        (eq_a && eq_b && eq_i8 && eq_sc && dn_ok && gd_ok) ? "ok  " : "FAIL", N, T,
                        (T == 1u) ? "packed" : "plain ", eq_a ? "bit-eq" : "DIFF", eq_b ? "bit-eq" : "DIFF",
                        eq_i8 ? "bit-eq" : "DIFF", eq_sc ? "bit-eq" : "DIFF", dn_ok ? "zero" : "DIRTY",
                        gd_ok ? "ok" : "OVERRUN");

            if (T == 1u) {
                std::memcpy(ya1.data(), fus_ya.data(), size_t(N) * 2u);
                std::memcpy(yb1.data(), fus_yb.data(), size_t(N) * 2u);
                s1[0] = fus_sc[0];
                for (uint32_t t = 1u; t < kMaxT; ++t) {
                    CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                        *gpu.st, d_x_all.view(size_t(t) * K * 2u, size_t(K) * 2u), d_wa.view(), d_wb.view(),
                        d_suh.view(), d_ya_fus.view(0, size_t(N) * 2u), d_yb_fus.view(0, size_t(N) * 2u),
                        d_ws_fus.view(0, ws_cap), 1u, N, K, off.a_i8_off, off.a_scale_off, off.done_off,
                        off.done_bytes));
                    sync();
                    const auto rya = dl<uint16_t>(d_ya_fus.view(), N);
                    const auto ryb = dl<uint16_t>(d_yb_fus.view(), N);
                    const auto rsc = dl<float>(d_ws_fus.view(off.a_scale_off, 4u), 1u);
                    std::memcpy(&ya1[size_t(t) * N], rya.data(), size_t(N) * 2u);
                    std::memcpy(&yb1[size_t(t) * N], ryb.data(), size_t(N) * 2u);
                    s1[t] = rsc[0];
                }
            } else if (T == 2u) {
                std::memcpy(a2_plain.data(), fus_i8.data(), size_t(2u) * K);
                const auto off2 = p16w14_dense_offsets(2u, K);
                for (uint32_t t = 2u; t < kMaxT; t += 2u) {
                    CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                        *gpu.st, d_x_all.view(size_t(t) * K * 2u, size_t(2u) * K * 2u), d_wa.view(), d_wb.view(),
                        d_suh.view(), d_ya_fus.view(0, size_t(2u) * N * 2u), d_yb_fus.view(0, size_t(2u) * N * 2u),
                        d_ws_fus.view(0, ws_cap), 2u, N, K, off2.a_i8_off, off2.a_scale_off, off2.done_off,
                        off2.done_bytes));
                    sync();
                    const auto p2 = dl<int8_t>(d_ws_fus.view(off2.a_i8_off, size_t(2u) * K), size_t(2u) * K);
                    std::memcpy(&a2_plain[size_t(t) * K], p2.data(), size_t(2u) * K);
                }
            } else {
                const bool re = (std::memcmp(fus_ya.data(), ya1.data(), size_t(T) * N * 2u) == 0) &&
                                (std::memcmp(fus_yb.data(), yb1.data(), size_t(T) * N * 2u) == 0) &&
                                (std::memcmp(fus_i8.data(), a2_plain.data(), size_t(T) * K) == 0) &&
                                (std::memcmp(fus_sc.data(), s1.data(), size_t(T) * 4u) == 0);
                CHECK(re);
                std::printf("  %s N=%-2u T=%-2u rows_exact (ya/yb/sc vs T=1, a_i8 vs T=2): %s\n", re ? "ok  " : "FAIL",
                            N, T, re ? "bit-eq" : "DIFF");
            }
        }

        // L2: Sanitization tests (all-zero, NaN/Inf, amax > 1e20) at T = 1 and T = 3.
        {
            std::vector<uint16_t> xs(size_t(3u) * K, 0u);
            xs[size_t(1u) * K + 0u]  = 0x7FC0u; // qNaN
            xs[size_t(1u) * K + 31u] = 0xFF80u; // -Inf
            xs[size_t(2u) * K + 0u]  = f2b(1.0e25f);
            DeviceBuffer d_xs        = dup(xs);
            for (const uint32_t Ts : {1u, 3u}) {
                const auto off = p16w14_dense_offsets(Ts, K);
                CHECK_OK(gpu.st->memset_async(d_ws_ref.view(), 0x5A, ws_cap));
                mk::exl3_w4a8_set_hadq_reg_override_for_test(1);
                mk::launch_exl3_w4a8_preq(hs, d_xs.dev_ptr(), d_suh.dev_ptr(), d_ws_ref.dev_ptr(), Ts, K, false);
                sync();
                mk::exl3_w4a8_set_hadq_reg_override_for_test(-1);

                CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap));
                CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                    *gpu.st, d_xs.view(0, size_t(Ts) * K * 2u), d_wa.view(), d_wb.view(), d_suh.view(),
                    d_ya_fus.view(0, size_t(Ts) * N * 2u), d_yb_fus.view(0, size_t(Ts) * N * 2u),
                    d_ws_fus.view(0, ws_cap), Ts, N, K, off.a_i8_off, off.a_scale_off, off.done_off,
                    off.done_bytes));
                sync();

                const auto ri8 = dl<int8_t>(d_ws_ref.view(off.a_i8_off, size_t(Ts) * K), size_t(Ts) * K);
                const auto rsc = dl<float>(d_ws_ref.view(off.a_scale_off, size_t(Ts) * 4u), Ts);
                const auto fi8 = dl<int8_t>(d_ws_fus.view(off.a_i8_off, size_t(Ts) * K), size_t(Ts) * K);
                const auto fsc = dl<float>(d_ws_fus.view(off.a_scale_off, size_t(Ts) * 4u), Ts);
                const bool sok = p16w14_same(fi8, ri8) && p16w14_same(fsc, rsc) && fsc[0] == 0.0f &&
                                 (Ts == 1u || (fsc[1] == 0.0f && fsc[2] == 0.0f));
                CHECK(sok);
                std::printf("  %s N=%-2u T=%u sanitization (zero/NaN/Inf/amax>1e20): %s\n", sok ? "ok  " : "FAIL", N,
                            Ts, sok ? "bit-eq" : "DIFF");
            }
        }

        // Unaligned x / w_a / w_b (+2 B offset) branch coverage at T = 4.
        {
            constexpr uint32_t T_u    = 4u;
            const auto         off    = p16w14_dense_offsets(T_u, K);
            DeviceBuffer       d_x_u  = dalloc(size_t(T_u) * K * 2u + 16u);
            DeviceBuffer       d_wa_u = dalloc(size_t(N) * K * 2u + 16u);
            DeviceBuffer       d_wb_u = dalloc(size_t(N) * K * 2u + 16u);
            upload_bytes(d_x_u.view(2u, size_t(T_u) * K * 2u), x_all.data(), size_t(T_u) * K * 2u);
            upload_bytes(d_wa_u.view(2u, size_t(N) * K * 2u), wa_b.data(), size_t(N) * K * 2u);
            upload_bytes(d_wb_u.view(2u, size_t(N) * K * 2u), wb_b.data(), size_t(N) * K * 2u);

            const DeviceView vx = d_x_u.view(2u, size_t(T_u) * K * 2u);
            const DeviceView va = d_wa_u.view(2u, size_t(N) * K * 2u);
            const DeviceView vb = d_wb_u.view(2u, size_t(N) * K * 2u);

            CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, vx, va, vb, d_ya_ref.view(0, size_t(T_u) * N * 2u),
                                           d_yb_ref.view(0, size_t(T_u) * N * 2u), T_u, N, K));
            mk::exl3_w4a8_set_hadq_reg_override_for_test(1);
            mk::launch_exl3_w4a8_preq(hs, vx.dev_ptr, d_suh.dev_ptr(), d_ws_ref.dev_ptr(), T_u, K, false);
            sync();
            mk::exl3_w4a8_set_hadq_reg_override_for_test(-1);

            CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap));
            CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                *gpu.st, vx, va, vb, d_suh.view(), d_ya_fus.view(0, size_t(T_u) * N * 2u),
                d_yb_fus.view(0, size_t(T_u) * N * 2u), d_ws_fus.view(0, ws_cap), T_u, N, K, off.a_i8_off,
                off.a_scale_off, off.done_off, off.done_bytes));
            sync();

            const bool uok = p16w14_same(dl<uint16_t>(d_ya_fus.view(), size_t(T_u) * N),
                                         dl<uint16_t>(d_ya_ref.view(), size_t(T_u) * N)) &&
                             p16w14_same(dl<uint16_t>(d_yb_fus.view(), size_t(T_u) * N),
                                         dl<uint16_t>(d_yb_ref.view(), size_t(T_u) * N)) &&
                             p16w14_same(dl<int8_t>(d_ws_fus.view(off.a_i8_off, size_t(T_u) * K), size_t(T_u) * K),
                                         dl<int8_t>(d_ws_ref.view(off.a_i8_off, size_t(T_u) * K), size_t(T_u) * K)) &&
                             p16w14_same(dl<float>(d_ws_fus.view(off.a_scale_off, size_t(T_u) * 4u), T_u),
                                         dl<float>(d_ws_ref.view(off.a_scale_off, size_t(T_u) * 4u), T_u));
            CHECK(uok);
            std::printf("  %s N=%-2u T=%u unaligned (+2B) path: %s\n", uok ? "ok  " : "FAIL", N, T_u,
                        uok ? "bit-eq" : "DIFF");
        }

        // End-to-end `dense_preq` + HipGraph capture + 2 replays at BOTH T = 1 (packed M=1) and T > 1.
        {
            const uint32_t     N_out = 2048u;
            const auto         tr    = p16w14_rand_trellis(r, K, N_out, 6u);
            const auto         svh   = p16w14_rand_f16_scales(r, N_out, 0.04, 0.08);
            DeviceBuffer       d_tr  = dup(tr);
            DeviceBuffer       d_svh = dup(svh);
            mk::Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N_out, 6u, mk::kExl3CodebookMul24};

            for (const uint32_t T : {1u, (N == 16u) ? 4u : 8u}) {
                DeviceBuffer d_y_ref = dalloc(size_t(T) * N_out * 2u);
                DeviceBuffer d_y_fus = dalloc(size_t(T) * N_out * 2u);
                const auto   off     = p16w14_dense_offsets(T, K);

                struct RefOut {
                    std::vector<uint16_t> a, b, y;
                };
                auto run_ref = [&]() {
                    CHECK_OK(gpu.st->memset_async(d_ws_ref.view(), 0, ws_cap));
                    CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_wa.view(),
                                                   d_wb.view(), d_ya_ref.view(0, size_t(T) * N * 2u),
                                                   d_yb_ref.view(0, size_t(T) * N * 2u), T, N, K));
                    mk::launch_exl3_w4a8_dense(hs, d_x_all.dev_ptr(), wv, d_y_ref.dev_ptr(), d_ws_ref.dev_ptr(), T,
                                               false, 4u, false);
                    sync();
                    return RefOut{dl<uint16_t>(d_ya_ref.view(), size_t(T) * N),
                                  dl<uint16_t>(d_yb_ref.view(), size_t(T) * N),
                                  dl<uint16_t>(d_y_ref.view(), size_t(T) * N_out)};
                };

                // Eager end-to-end check first.
                {
                    CHECK_OK(gpu.st->memset_async(d_ws_fus.view(), 0xA5, ws_cap));
                    CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                        *gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_wa.view(), d_wb.view(), d_suh.view(),
                        d_ya_fus.view(0, size_t(T) * N * 2u), d_yb_fus.view(0, size_t(T) * N * 2u),
                        d_ws_fus.view(0, ws_cap), T, N, K, off.a_i8_off, off.a_scale_off, off.done_off,
                        off.done_bytes));
                    mk::launch_exl3_w4a8_dense_preq(hs, wv, d_y_fus.dev_ptr(), d_ws_fus.dev_ptr(), T, false, 4u, false);
                    sync();
                    const auto   ea  = dl<uint16_t>(d_ya_fus.view(), size_t(T) * N);
                    const auto   eb  = dl<uint16_t>(d_yb_fus.view(), size_t(T) * N);
                    const auto   ey  = dl<uint16_t>(d_y_fus.view(), size_t(T) * N_out);
                    const RefOut ref = run_ref();
                    const bool   eok = p16w14_same(ea, ref.a) && p16w14_same(eb, ref.b) && p16w14_same(ey, ref.y);
                    CHECK(eok);
                    std::printf("  %s N=%-2u T=%u end-to-end dense_preq: %s\n", eok ? "ok  " : "FAIL", N, T,
                                eok ? "bit-eq" : "DIFF");
                }

                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                CHECK_OK(launch_q4_gdn_ab_had_quant_w14(
                    *gpu.st, d_x_all.view(0, size_t(T) * K * 2u), d_wa.view(), d_wb.view(), d_suh.view(),
                    d_ya_fus.view(0, size_t(T) * N * 2u), d_yb_fus.view(0, size_t(T) * N * 2u),
                    d_ws_fus.view(0, ws_cap), T, N, K, off.a_i8_off, off.a_scale_off, off.done_off, off.done_bytes));
                mk::launch_exl3_w4a8_dense_preq(hs, wv, d_y_fus.dev_ptr(), d_ws_fus.dev_ptr(), T, false, 4u, false);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        const auto nx = rand_bf16(r, size_t(T) * K, 1.2);
                        upload_bytes(d_x_all.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
                        CHECK_OK(
                            gpu.st->memset_async(d_ws_fus.view(off.done_off, off.done_bytes), 0xA5, off.done_bytes));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto   ga  = dl<uint16_t>(d_ya_fus.view(), size_t(T) * N);
                        const auto   gb  = dl<uint16_t>(d_yb_fus.view(), size_t(T) * N);
                        const auto   gy  = dl<uint16_t>(d_y_fus.view(), size_t(T) * N_out);
                        const RefOut ref = run_ref();
                        const bool   gok = p16w14_same(ga, ref.a) && p16w14_same(gb, ref.b) && p16w14_same(gy, ref.y);
                        CHECK(gok);
                        std::printf("  %s N=%-2u T=%u HipGraph replay %d (gdn_ab + dense_preq): %s\n",
                                    gok ? "ok  " : "FAIL", N, T, rep, gok ? "bit-eq" : "DIFF");
                    }
                }
            }
        }
    }
}

[[maybe_unused]] void p16w14_test_dflash_swiglu_q8() {
    namespace kq = magneto::qwen4::k_dflash_q8;
    std::printf("[p16-w14] DFLASH_FUSE_Q8_W14 (k_q4_swiglu_gu_q8_w14) vs swiglu_gu + quantize_act_q8_0: 0-bit-diff\n");

    qwen4_dflash_set_fuse_q8_w14_override_for_test(0);
    CHECK(!q4_dflash_fuse_q8_w14_enabled());
    qwen4_dflash_set_fuse_q8_w14_override_for_test(1);
    CHECK(q4_dflash_fuse_q8_w14_enabled());
    qwen4_dflash_set_fuse_q8_w14_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_DFLASH_FUSE_Q8_W14") == nullptr) CHECK(q4_dflash_fuse_q8_w14_enabled());

    Rng         r(0x1614C003ULL);
    void* const hs = gpu.st->native_handle();

    struct ShapeCfg {
        uint32_t              I, K;
        std::vector<uint32_t> Ms;
        bool                  test_graph;
    };
    const std::vector<ShapeCfg> cfgs = {
        {512u, 512u, {1u, 4u, 8u}, false},
        {512u, 1536u, {1u, 4u, 8u}, false},
        {512u, 2048u, {1u, 2u, 4u, 8u}, false},
        {2048u, 2048u, {1u, 2u, 4u, 8u, 12u, 16u, 17u}, true},
        {6144u, 2048u, {1u, 2u, 4u, 8u, 12u, 16u, 17u}, true},
    };

    // M == 0 must be a no-op and must not bump the launch counter.
    {
        const uint64_t c0 = q4_dflash_fuse_q8_w14_launches_for_test();
        CHECK(kq::launch_swiglu_gu_q4_0_to_q8(hs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 2048u,
                                              2048u) == 0);
        CHECK(q4_dflash_fuse_q8_w14_launches_for_test() == c0);
    }

    for (const auto& cfg : cfgs) {
        const uint32_t I = cfg.I, K = cfg.K, G = K / kq::kQ8Group;
        const uint32_t rows = 2u * I;
        const auto     wb   = rand_bf16(r, size_t(rows) * K, 0.05);
        DeviceBuffer   d_w  = dup(wb);
        DeviceBuffer   d_q  = dalloc(kq::q4_weight_bytes(rows, K));
        DeviceBuffer   d_s  = dalloc(size_t(rows) * G * 2u);
        CHECK(kq::launch_quantize_weight_q4_0(hs, d_w.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(), rows, K) == 0);

        // Downstream down_proj [H=2048, I] for end-to-end linear_q4_0 verification.
        constexpr uint32_t H_out = 2048u;
        const auto         wd_b  = rand_bf16(r, size_t(H_out) * I, 0.05);
        DeviceBuffer       d_wd  = dup(wd_b);
        DeviceBuffer       d_qd  = dalloc(kq::q4_weight_bytes(H_out, I));
        DeviceBuffer       d_sd  = dalloc(size_t(H_out) * (I / kq::kQ8Group) * 2u);
        CHECK(kq::launch_quantize_weight_q4_0(hs, d_wd.dev_ptr(), d_qd.dev_ptr(), d_sd.dev_ptr(), H_out, I) == 0);
        sync();

        for (const uint32_t M : cfg.Ms) {
            const auto     xb   = rand_bf16(r, size_t(M) * K, 1.0);
            DeviceBuffer   d_x  = dup(xb);
            DeviceBuffer   d_a  = dalloc(kq::q8_act_bytes(M, K));
            DeviceBuffer   d_as = dalloc(kq::q8_act_scale_bytes(M, K));
            CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
            sync();

            const uint64_t mid_bf16_bytes = uint64_t(kq::q8_pad_rows(M)) * I * 2u;
            const uint64_t mid_q8_bytes   = kq::q8_act_bytes(M, I);
            const uint64_t mid_as_bytes   = kq::q8_act_scale_bytes(M, I);
            DeviceBuffer   d_mid          = dalloc(mid_bf16_bytes);
            DeviceBuffer   d_q8_ref       = dalloc(mid_q8_bytes);
            DeviceBuffer   d_as_ref       = dalloc(mid_as_bytes);
            DeviceBuffer   d_q8_fus       = dalloc(mid_q8_bytes);
            DeviceBuffer   d_as_fus       = dalloc(mid_as_bytes);
            DeviceBuffer   d_out_ref      = dalloc(uint64_t(M) * H_out * 2u);
            DeviceBuffer   d_out_fus      = dalloc(uint64_t(M) * H_out * 2u);

            auto run_fused = [&]() {
                CHECK_OK(gpu.st->memset_async(d_q8_fus.view(), 0xA5, mid_q8_bytes));
                CHECK_OK(gpu.st->memset_async(d_as_fus.view(), 0xA5, mid_as_bytes));
                const uint64_t c0 = q4_dflash_fuse_q8_w14_launches_for_test();
                CHECK(kq::launch_swiglu_gu_q4_0_to_q8(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                      d_q8_fus.dev_ptr(), d_as_fus.dev_ptr(), M, I, K) == 0);
                CHECK(q4_dflash_fuse_q8_w14_launches_for_test() == c0 + 1u);
                CHECK(kq::launch_linear_q4_0(hs, d_q8_fus.dev_ptr(), d_as_fus.dev_ptr(), d_qd.dev_ptr(),
                                             d_sd.dev_ptr(), d_out_fus.dev_ptr(), M, H_out, I) == 0);
                sync();
            };

            run_fused();
            const auto fus_q8  = dl<int8_t>(d_q8_fus.view(), mid_q8_bytes);
            const auto fus_as  = dl<float>(d_as_fus.view(), mid_as_bytes / 4u);
            const auto fus_out = dl<uint16_t>(d_out_fus.view(), size_t(M) * H_out);

            run_fused();
            const auto fus_q8_2 = dl<int8_t>(d_q8_fus.view(), mid_q8_bytes);
            const auto fus_as_2 = dl<float>(d_as_fus.view(), mid_as_bytes / 4u);

            bool eq_w13_both = true;
            for (const int w13_mode : {0, 1}) {
                qwen4_dflash_set_w13_override_for_test(w13_mode);
                CHECK(kq::launch_swiglu_gu_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                d_mid.dev_ptr(), M, I, K) == 0);
                CHECK(kq::launch_quantize_act_q8_0(hs, d_mid.dev_ptr(), d_q8_ref.dev_ptr(), d_as_ref.dev_ptr(), M, I) ==
                      0);
                CHECK(kq::launch_linear_q4_0(hs, d_q8_ref.dev_ptr(), d_as_ref.dev_ptr(), d_qd.dev_ptr(), d_sd.dev_ptr(),
                                             d_out_ref.dev_ptr(), M, H_out, I) == 0);
                sync();
                qwen4_dflash_set_w13_override_for_test(-1);

                const auto ref_q8  = dl<int8_t>(d_q8_ref.view(), mid_q8_bytes);
                const auto ref_as  = dl<float>(d_as_ref.view(), mid_as_bytes / 4u);
                const auto ref_out = dl<uint16_t>(d_out_ref.view(), size_t(M) * H_out);
                const bool m_ok    = p16w14_same(fus_q8, ref_q8) && p16w14_same(fus_as, ref_as) &&
                                     p16w14_same(fus_out, ref_out);
                CHECK(m_ok);
                eq_w13_both = eq_w13_both && m_ok;
            }

            const bool det = p16w14_same(fus_q8, fus_q8_2) && p16w14_same(fus_as, fus_as_2);
            bool       fin = true;
            for (const float v : fus_as) fin = fin && std::isfinite(v);
            for (const uint16_t v : fus_out) fin = fin && std::isfinite(b2f(v));

            CHECK(det && fin);
            std::printf("  %s I=%-4u K=%-4u M=%-2u kw=%u vs W13={0,1}: %s det=%s\n",
                        (eq_w13_both && det && fin) ? "ok  " : "FAIL", I, K, M, kq::q4_split_waves(I, K),
                        eq_w13_both ? "bit-eq" : "DIFF", det ? "eq" : "DIFF");

            // HipGraph capture + 2 replays for I = 2048 (M=4) and I = 6144 (M=8).
            if (cfg.test_graph && ((I == 2048u && M == 4u) || (I == 6144u && M == 8u))) {
                std::unique_ptr<HipGraphExec> exec;
                CHECK_OK(gpu.st->begin_capture());
                CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
                CHECK(kq::launch_swiglu_gu_q4_0_to_q8(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                      d_q8_fus.dev_ptr(), d_as_fus.dev_ptr(), M, I, K) == 0);
                CHECK(kq::launch_linear_q4_0(hs, d_q8_fus.dev_ptr(), d_as_fus.dev_ptr(), d_qd.dev_ptr(),
                                             d_sd.dev_ptr(), d_out_fus.dev_ptr(), M, H_out, I) == 0);
                CHECK_OK(gpu.st->end_capture(&exec));
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 2; ++rep) {
                        const auto nx = rand_bf16(r, size_t(M) * K, 1.0);
                        upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        const auto gy = dl<uint16_t>(d_out_fus.view(), size_t(M) * H_out);

                        qwen4_dflash_set_w13_override_for_test(1);
                        CHECK(kq::launch_quantize_act_q8_0(hs, d_x.dev_ptr(), d_a.dev_ptr(), d_as.dev_ptr(), M, K) == 0);
                        CHECK(kq::launch_swiglu_gu_q4_0(hs, d_a.dev_ptr(), d_as.dev_ptr(), d_q.dev_ptr(), d_s.dev_ptr(),
                                                        d_mid.dev_ptr(), M, I, K) == 0);
                        CHECK(kq::launch_quantize_act_q8_0(hs, d_mid.dev_ptr(), d_q8_ref.dev_ptr(), d_as_ref.dev_ptr(),
                                                           M, I) == 0);
                        CHECK(kq::launch_linear_q4_0(hs, d_q8_ref.dev_ptr(), d_as_ref.dev_ptr(), d_qd.dev_ptr(),
                                                     d_sd.dev_ptr(), d_out_ref.dev_ptr(), M, H_out, I) == 0);
                        sync();
                        qwen4_dflash_set_w13_override_for_test(-1);
                        const auto ry  = dl<uint16_t>(d_out_ref.view(), size_t(M) * H_out);
                        const bool gok = p16w14_same(gy, ry);
                        CHECK(gok);
                        std::printf("  %s I=%-4u M=%u HipGraph replay %d vs eager ref: %s\n", gok ? "ok  " : "FAIL", I,
                                    M, rep, gok ? "bit-eq" : "DIFF");
                    }
                }
            }
        }
    }
}

[[maybe_unused]] void p16w14_dec_q4_test() {
    struct OverrideGuard {
        ~OverrideGuard() {
            q4_gated_rms_hadq_set_w14_override_for_test(-1);
            q4_gdn_ab_hadq_set_w14_override_for_test(-1);
            qwen4_dflash_set_w13_override_for_test(-1);
            qwen4_dflash_set_fuse_q8_w14_override_for_test(-1);
            magneto::kernels::exl3_w4a8_set_hadq_reg_override_for_test(-1);
        }
    } guard;
    p16w14_test_gated_rms_hadq();
    p16w14_test_gdn_ab_hadq();
    p16w14_test_dflash_swiglu_q8();
}
