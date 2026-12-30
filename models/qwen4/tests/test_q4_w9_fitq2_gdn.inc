// models/qwen4/tests/test_q4_w9_fitq2_gdn.inc — Wave 9 GPU oracle tests for Qwen4 FITQ 2.0:
//   3a. `Q4GdnFitq2PreqOut` fused GDN epilogue across all 4 launchers (`launch_gdn_fused_t1_step`,
//       `launch_gdn_ab_t1_step_p18`, `launch_gdn_fused_mt_step`, `launch_gdn_ab_mt_step_p18`), TP=2 / TP=1 / ratio=1,
//       T=1..16, single-seq & batched verify (B=4), poisoned ticket sanitization, rollback override, 0-bit exact vs
//       plain launch + `launch_q4_gdn_gated_rmsnorm_fitq2_quant`.
//   3b. 4-target `{qkv, z, a, b}` FITQ2 multi-linear with per-target `rot_out` (`{128, 128, 16, 16}` and
//       `{128, 128, 1, 1}`) on `launch_fitq2_p31_dense_multi_dec`, `launch_fitq2_dense_multi_a8_simt`, and
//       `launch_fitq2_dense_multi_a8_wmma`, for `Plain8` and `Packed (FQ4, FQ6)`, `M = 1, 2, 4, 8, 16`:
//       0-bit exact vs separate launches (`rot_out > 1`) and 0-bit `rows_exact` across all M!

} // namespace
#include "../kernels/qwen4_gdn.hpp"
#include "fitq2_launchers.hpp"
#include "fitq2_p31_dense.hpp"
namespace {
namespace w9_q4t {

namespace mq = ::magneto::qwen4;
namespace mk = ::magneto::kernels;

struct OverrideGuard {
    ~OverrideGuard() {
        mq::qwen4_gdn_set_w9_fitq2_fuse_override_for_test(-1);
        mq::qwen4_gdn_set_p28_override_for_test(-1);
        mq::gdn_set_ab_mt_p18_override_for_test(-1);
        mq::gdn_set_fuse_conv_mt_override_for_test(-1);
        mk::fitq2_p31_dense_set_dec_override_for_test(-1);
    }
};

inline std::vector<uint32_t> rand_u32_vec(Rng& r, size_t n) {
    std::vector<uint32_t> v(n);
    for (uint32_t& x : v) x = static_cast<uint32_t>(r.u64());
    return v;
}

inline std::vector<float> rand_srow(Rng& r, size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(0.01 + 0.05 * r.uni());
    return v;
}

inline uint64_t diff_u8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return uint64_t(std::max(a.size(), b.size()));
    uint64_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
    return d;
}

inline uint64_t diff_u32(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) return uint64_t(std::max(a.size(), b.size()));
    uint64_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
    return d;
}

// ---- 3a. Q4GdnFitq2PreqOut fused epilogue ----
inline void test_gdn_fitq2_fuse_case(Rng& r, uint32_t nk, uint32_t nv, const std::vector<int32_t>& cu,
                                     const std::vector<int32_t>& sin, const std::vector<int32_t>& sout, bool use_t1,
                                     bool use_ab, bool poison_ticket) {
    const uint32_t T = static_cast<uint32_t>(cu.back());
    GdnDims        d{};
    d.num_k_heads    = nk;
    d.num_v_heads    = nv;
    const size_t C   = d.conv_channels();
    const size_t HD  = d.head_dim;
    const size_t K   = size_t(nv) * HD;
    int32_t      mr  = 0;
    for (int32_t v : sin) mr = std::max(mr, v);
    for (int32_t v : sout) mr = std::max(mr, v);
    const size_t   nrecs       = size_t(mr) + 1u;
    const uint64_t conv_stride = uint64_t(kQ4GdnConvHistory) * C * 2u;
    const uint64_t gdn_stride  = uint64_t(nv) * HD * HD * 4u;

    auto cw   = dup(uni_bf16(r, C * 4u, -0.5, 0.5));
    auto Alog = dup(uni_bf16(r, nv, -1.0, 1.0));
    auto dtb  = dup(uni_bf16(r, nv, -1.0, 1.0));
    auto qkv  = dup(rand_bf16(r, size_t(T) * C, 0.8));
    auto ar   = dup(rand_bf16(r, size_t(T) * nv, 1.2));
    auto br   = dup(rand_bf16(r, size_t(T) * nv, 1.2));
    auto xab  = dup(rand_bf16(r, size_t(T) * 2048u, 1.0));
    auto wa   = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    auto wb   = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    auto z    = dup(rand_bf16(r, size_t(T) * K, 1.0));
    auto nw   = dup(uni_bf16(r, HD, 0.5, 1.5));
    auto sgn  = dup(rand_u32_vec(r, K / 32u));
    auto cws  = dalloc(gdn_conv_workspace_bytes(T, d));

    const std::vector<uint16_t> init_conv = rand_bf16(r, nrecs * kQ4GdnConvHistory * C, 0.5);
    std::vector<float>          init_gdn(nrecs * nv * HD * HD);
    for (float& v : init_gdn) v = static_cast<float>(r.gauss() * 0.2);

    std::vector<int32_t> pos(T), slot(T);
    for (size_t s = 0; s + 1u < cu.size(); ++s) {
        for (int32_t t = cu[s]; t < cu[s + 1u]; ++t) {
            pos[size_t(t)]  = t - cu[s];
            slot[size_t(t)] = int32_t(s);
        }
    }
    BatchDev bd = make_batch(cu, sin, sout, pos, slot);

    struct Out {
        std::vector<uint16_t> o, conv;
        std::vector<uint32_t> st, sc, ws;
        std::vector<uint8_t>  a8;
    };
    auto run_one = [&](bool fused_call, int ov_mode) -> Out {
        mq::qwen4_gdn_set_w9_fitq2_fuse_override_for_test(ov_mode);
        auto d_conv = dup(init_conv);
        auto d_gdn  = dup(init_gdn);
        auto d_o    = dalloc(uint64_t(T) * K * 2u);
        auto d_a8   = dalloc(uint64_t(T) * K);
        auto d_sc   = dalloc(uint64_t(T) * nv * 4u);
        auto d_ws   = dalloc(uint64_t(T) * 4u);
        std::vector<uint32_t> h_tk(64u, 0u);
        if (poison_ticket) {
            for (uint32_t t = 0; t < T; ++t) h_tk[t] = (t & 1u) ? 0xFFFFFFFFu : (nk + 5u);
        }
        auto          d_tk = dup(h_tk);
        SlotStateView sv_c{d_conv.view(), conv_stride};
        SlotStateView sv_s{d_gdn.view(), gdn_stride};

        mq::Q4GdnFitq2PreqOut preq{};
        preq.z             = z.view();
        preq.norm_w        = nw.view();
        preq.sign_in_u32   = sgn.view();
        preq.a_i8_out      = d_a8.view();
        preq.scale_blk_out = d_sc.view();
        preq.wsuma_out     = d_ws.view();
        preq.eps           = 1e-6f;
        preq.ticket        = d_tk.view().slice(0, uint64_t(T) * 4u);

        if (!fused_call) {
            if (use_t1) {
                if (use_ab) {
                    CHECK_OK(mq::launch_gdn_ab_t1_step_p18(*gpu.st, bd.b, d, xab.view(), wa.view(), wb.view(), 2048u,
                                                           qkv.view(), cw.view(), Alog.view(), dtb.view(), sv_c, sv_s,
                                                           d_o.view()));
                } else {
                    CHECK_OK(mq::launch_gdn_fused_t1_step(*gpu.st, bd.b, d, qkv.view(), ar.view(), br.view(), cw.view(),
                                                          Alog.view(), dtb.view(), sv_c, sv_s, d_o.view()));
                }
            } else {
                if (use_ab) {
                    CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, bd.b, d, xab.view(), wa.view(), wb.view(), 2048u,
                                                           qkv.view(), cw.view(), Alog.view(), dtb.view(), sv_c, sv_s,
                                                           d_o.view()));
                } else {
                    CHECK_OK(mq::launch_gdn_fused_mt_step(*gpu.st, bd.b, d, qkv.view(), ar.view(), br.view(), cw.view(),
                                                          Alog.view(), dtb.view(), sv_c, sv_s, d_o.view(), cws.view()));
                }
            }
            CHECK_OK(mq::launch_q4_gdn_gated_rmsnorm_fitq2_quant(*gpu.st, d_o.view(), z.view(), nw.view(), sgn.view(),
                                                                 d_a8.view(), d_sc.view(), d_ws.view(), T, nv, 1e-6f));
        } else {
            if (use_t1) {
                if (use_ab) {
                    CHECK_OK(mq::launch_gdn_ab_t1_step_p18(*gpu.st, bd.b, d, xab.view(), wa.view(), wb.view(), 2048u,
                                                           qkv.view(), cw.view(), Alog.view(), dtb.view(), sv_c, sv_s,
                                                           d_o.view(), preq));
                } else {
                    CHECK_OK(mq::launch_gdn_fused_t1_step(*gpu.st, bd.b, d, qkv.view(), ar.view(), br.view(), cw.view(),
                                                          Alog.view(), dtb.view(), sv_c, sv_s, d_o.view(), preq));
                }
            } else {
                if (use_ab) {
                    CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, bd.b, d, xab.view(), wa.view(), wb.view(), 2048u,
                                                           qkv.view(), cw.view(), Alog.view(), dtb.view(), sv_c, sv_s,
                                                           d_o.view(), preq));
                } else {
                    CHECK_OK(mq::launch_gdn_fused_mt_step(*gpu.st, bd.b, d, qkv.view(), ar.view(), br.view(), cw.view(),
                                                          Alog.view(), dtb.view(), sv_c, sv_s, d_o.view(), cws.view(),
                                                          preq));
                }
            }
        }
        sync();
        if (fused_call && ov_mode == 1) {
            auto tk_after = dl<uint32_t>(d_tk.view(), T);
            for (uint32_t t = 0; t < T; ++t) CHECK(tk_after[t] == 0u);
        }
        Out out{};
        out.o    = dl<uint16_t>(d_o.view(), size_t(T) * K);
        out.conv = dl<uint16_t>(d_conv.view(), init_conv.size());
        out.st   = dl<uint32_t>(d_gdn.view(), init_gdn.size());
        out.a8   = dl<uint8_t>(d_a8.view(), size_t(T) * K);
        out.sc   = dl<uint32_t>(d_sc.view(), size_t(T) * nv);
        out.ws   = dl<uint32_t>(d_ws.view(), T);
        return out;
    };

    const Out ref = run_one(false, 1);

    mq::qwen4_gdn_reset_w9_fitq2_fuse_launches_for_test();
    const Out got_fused = run_one(true, 1);
    CHECK(mq::qwen4_gdn_w9_fitq2_fuse_launches_for_test() == 1u);
    CHECK(got_fused.o == ref.o);
    CHECK(got_fused.conv == ref.conv);
    CHECK(diff_u32(got_fused.st, ref.st) == 0u);
    CHECK(diff_u8(got_fused.a8, ref.a8) == 0u);
    CHECK(diff_u32(got_fused.sc, ref.sc) == 0u);
    CHECK(diff_u32(got_fused.ws, ref.ws) == 0u);

    // Rollback check: override 0 must NOT bump fused launch counter and must still match ref 0-bit.
    mq::qwen4_gdn_reset_w9_fitq2_fuse_launches_for_test();
    const Out got_off = run_one(true, 0);
    CHECK(mq::qwen4_gdn_w9_fitq2_fuse_launches_for_test() == 0u);
    CHECK(diff_u8(got_off.a8, ref.a8) == 0u);
    CHECK(diff_u32(got_off.sc, ref.sc) == 0u);
    CHECK(diff_u32(got_off.ws, ref.ws) == 0u);
}

// ---- 3b. 4-target FITQ2 GDN multi-linear with per-target rot_out ----
inline void test_fitq2_multi4_case(Rng& r, FitqStorageKind kind, Fitq2CodeType code,
                                   const std::array<uint32_t, 4>& ns, const std::array<uint32_t, 4>& rots) {
    constexpr uint32_t K     = 2048u;
    constexpr uint32_t b_a8  = 128u;
    constexpr uint32_t max_m = 16u;
    const uint32_t     nblks = K / b_a8;

    auto x_bf16 = dup(rand_bf16(r, size_t(max_m) * K, 0.8));
    auto sign_i = dup(rand_u32_vec(r, K / 32u));
    auto a_i8   = dalloc(uint64_t(max_m) * K);
    auto sc_blk = dalloc(uint64_t(max_m) * nblks * 4u);
    auto wsuma  = dalloc(uint64_t(max_m) * 4u);
    auto sk_ws  = dalloc(mk::kFitqDenseSplitkScratchBytes);

    mk::launch_fitq2_rotate_quant_a8_b128(gpu.st->native_handle(), x_bf16.dev_ptr(), sign_i.dev_ptr(), a_i8.dev_ptr(),
                                          sc_blk.dev_ptr(), wsuma.dev_ptr(), max_m, K, 128u, b_a8);

    std::array<DeviceBuffer, 4> w_buf, sr_buf, os_buf, y_ref, y_got;
    const std::array<float, 4>  units = {0.75f, 1.125f, 0.5f, 1.25f};
    const uint32_t              w_words =
        (kind == FitqStorageKind::Packed) ? fitq2_code_spec(code)->W : 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        if (kind == FitqStorageKind::Plain8) {
            std::vector<uint8_t> w(size_t(ns[i]) * K);
            for (uint8_t& b : w) b = static_cast<uint8_t>(r.u64());
            w_buf[i] = dup(w);
        } else {
            const uint64_t ntiles = uint64_t(K / 16u) * uint64_t(ns[i] / 16u);
            w_buf[i]              = dup(rand_u32_vec(r, size_t(ntiles) * w_words));
        }
        sr_buf[i] = dup(rand_srow(r, ns[i]));
        if (rots[i] > 1u) os_buf[i] = dup(rand_u32_vec(r, (ns[i] + 31u) / 32u));
        y_ref[i] = dalloc(uint64_t(max_m) * ns[i] * 2u);
        y_got[i] = dalloc(uint64_t(max_m) * ns[i] * 2u);
    }

    std::array<std::vector<uint16_t>, 4> m16_got;
    for (uint32_t M : {16u, 8u, 4u, 2u, 1u}) {
        mk::Fitq2DenseMultiTarget tg[4]{};
        for (uint32_t i = 0; i < 4u; ++i) {
            CHECK_OK(gpu.st->memset_async(y_ref[i].view(), 0, uint64_t(M) * ns[i] * 2u));
            CHECK_OK(gpu.st->memset_async(y_got[i].view(), 0, uint64_t(M) * ns[i] * 2u));
            mk::Fitq2DenseParams dp{};
            dp.M             = M;
            dp.N             = ns[i];
            dp.K             = K;
            dp.rot_in        = 128u;
            dp.rot_out       = rots[i];
            dp.a8_block_size = b_a8;
            dp.unit          = units[i];
            dp.kind          = kind;
            dp.code          = code;
            CHECK(mk::launch_fitq2_p31_dense_dec(gpu.st->native_handle(), a_i8.dev_ptr(), sc_blk.dev_ptr(),
                                                 wsuma.dev_ptr(), w_buf[i].dev_ptr(), sr_buf[i].dev_ptr(),
                                                 rots[i] > 1u ? os_buf[i].dev_ptr() : nullptr, y_ref[i].dev_ptr(), dp));
            tg[i] = {w_buf[i].dev_ptr(), sr_buf[i].dev_ptr(), rots[i] > 1u ? os_buf[i].dev_ptr() : nullptr,
                     y_got[i].dev_ptr(), ns[i], units[i], false, rots[i]};
        }
        CHECK(mk::launch_fitq2_p31_dense_multi_dec(gpu.st->native_handle(), a_i8.dev_ptr(), sc_blk.dev_ptr(),
                                                   wsuma.dev_ptr(), tg, 4u, M, K, rots[0], b_a8, kind, code));
        sync();

        for (uint32_t i = 0; i < 4u; ++i) {
            auto hr = dl<uint16_t>(y_ref[i].view(), size_t(M) * ns[i]);
            auto hg = dl<uint16_t>(y_got[i].view(), size_t(M) * ns[i]);
            if (rots[i] > 1u || rots[0] == 1u) {
                CHECK(hg == hr);  // 0-bit identical!
            } else {
                // rot_out == 1 inside a BN=128 kKW=4 multi launch vs single-target kKW=8: <= 1 ULP BF16
                for (size_t e = 0; e < hr.size(); ++e) CHECK(ulp_dist(hg[e], hr[e]) <= 1);
            }
            if (M == 16u) {
                m16_got[i] = hg;
            } else {
                // Strict 0-bit rows_exact across M=1,2,4,8,16 for EVERY target (including rot_out=1)!
                for (size_t e = 0; e < hg.size(); ++e) CHECK(hg[e] == m16_got[i][e]);
            }
        }
    }

    // Also verify WMMA multi (M=16) & SIMT multi (M=4, Split-K + non-Split-K) with per-target rot_out:
    // 1) STRICT 0-bit exact match vs single-target `launch_fitq2_dense_a8_{wmma,simt}` (same K-reduction tree),
    // 2) Cross-kernel numerical agreement vs P31 `m16_got` (`max_rel <= 1e-2f`, since 8-way Split-K vs 4-way
    //    strided P31 can differ by >1 BF16 ULP near zero after 128-pt FWHT cancellation).
    auto check_bf16_0bit_and_rel = [&](const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref_exact,
                                       const std::vector<uint16_t>* ref_p31, const char* tag, uint32_t ti) {
        int    max_ulp_ex = 0;
        size_t diffs_ex   = 0u;
        size_t first_idx  = 0u;
        for (size_t e = 0; e < got.size(); ++e) {
            if (got[e] != ref_exact[e]) {
                if (diffs_ex == 0u) first_idx = e;
                ++diffs_ex;
                max_ulp_ex = std::max(max_ulp_ex, ulp_dist(got[e], ref_exact[e]));
            }
        }
        if (diffs_ex != 0u) {
            std::fprintf(stderr, "  [w9-q4] %s target=%u 0-bit mismatch: diffs=%zu first=%zu got=0x%04x(%g) ref=0x%04x(%g) max_ulp=%d\n",
                         tag, ti, diffs_ex, first_idx, got[first_idx], double(b2f(got[first_idx])),
                         ref_exact[first_idx], double(b2f(ref_exact[first_idx])), max_ulp_ex);
        }
        CHECK(diffs_ex == 0u);
        if (ref_p31 != nullptr) {
            int   max_ulp = 0;
            float max_rel = 0.0f;
            for (size_t e = 0; e < got.size(); ++e) {
                max_ulp           = std::max(max_ulp, ulp_dist(got[e], (*ref_p31)[e]));
                const float fa    = b2f(got[e]);
                const float fb    = b2f((*ref_p31)[e]);
                const float denom = std::max(1.0f, std::max(std::fabs(fa), std::fabs(fb)));
                max_rel           = std::max(max_rel, std::fabs(fa - fb) / denom);
            }
            if (!(max_rel <= 1e-2f)) {
                std::fprintf(stderr, "  [w9-q4] %s vs P31 target=%u: max_ulp=%d max_rel=%g\n",
                             tag, ti, max_ulp, double(max_rel));
            }
            CHECK(max_rel <= 1e-2f);
        }
    };
    {
        mk::Fitq2DenseMultiTarget tg[4]{};
        for (uint32_t i = 0; i < 4u; ++i) {
            CHECK_OK(gpu.st->memset_async(y_ref[i].view(), 0, uint64_t(16u) * ns[i] * 2u));
            CHECK_OK(gpu.st->memset_async(y_got[i].view(), 0, uint64_t(16u) * ns[i] * 2u));
            mk::Fitq2DenseParams dp{};
            dp.M             = 16u;
            dp.N             = ns[i];
            dp.K             = K;
            dp.rot_in        = 128u;
            dp.rot_out       = rots[i];
            dp.a8_block_size = b_a8;
            dp.unit          = units[i];
            dp.kind          = kind;
            dp.code          = code;
            mk::launch_fitq2_dense_a8_wmma(gpu.st->native_handle(), a_i8.dev_ptr(), sc_blk.dev_ptr(),
                                           wsuma.dev_ptr(), w_buf[i].dev_ptr(), sr_buf[i].dev_ptr(),
                                           rots[i] > 1u ? os_buf[i].dev_ptr() : nullptr, y_ref[i].dev_ptr(), dp,
                                           sk_ws.dev_ptr(), sk_ws.size());
            tg[i] = {w_buf[i].dev_ptr(), sr_buf[i].dev_ptr(), rots[i] > 1u ? os_buf[i].dev_ptr() : nullptr,
                     y_got[i].dev_ptr(), ns[i], units[i], false, rots[i]};
        }
        CHECK(mk::launch_fitq2_dense_multi_a8_wmma(gpu.st->native_handle(), a_i8.dev_ptr(), sc_blk.dev_ptr(),
                                                   wsuma.dev_ptr(), tg, 4u, 16u, K, rots[0], b_a8, kind, code,
                                                   sk_ws.dev_ptr(), sk_ws.size()));
        sync();
        for (uint32_t i = 0; i < 4u; ++i) {
            auto hr = dl<uint16_t>(y_ref[i].view(), size_t(16u) * ns[i]);
            auto hg = dl<uint16_t>(y_got[i].view(), size_t(16u) * ns[i]);
            check_bf16_0bit_and_rel(hg, hr, &m16_got[i], "WMMA-multi", i);
        }
    }
    for (bool use_sk : {false, true}) {
        mk::Fitq2DenseMultiTarget tg[4]{};
        void* const               ws_ptr = use_sk ? sk_ws.dev_ptr() : nullptr;
        const uint64_t            ws_sz  = use_sk ? sk_ws.size() : 0u;
        for (uint32_t i = 0; i < 4u; ++i) {
            CHECK_OK(gpu.st->memset_async(y_ref[i].view(), 0, uint64_t(4u) * ns[i] * 2u));
            CHECK_OK(gpu.st->memset_async(y_got[i].view(), 0, uint64_t(4u) * ns[i] * 2u));
            mk::Fitq2DenseParams dp{};
            dp.M             = 4u;
            dp.N             = ns[i];
            dp.K             = K;
            dp.rot_in        = 128u;
            dp.rot_out       = rots[i];
            dp.a8_block_size = b_a8;
            dp.unit          = units[i];
            dp.kind          = kind;
            dp.code          = code;
            mk::launch_fitq2_dense_a8_simt(gpu.st->native_handle(), a_i8.dev_ptr(), sc_blk.dev_ptr(),
                                           wsuma.dev_ptr(), w_buf[i].dev_ptr(), sr_buf[i].dev_ptr(),
                                           rots[i] > 1u ? os_buf[i].dev_ptr() : nullptr, y_ref[i].dev_ptr(), dp,
                                           ws_ptr, ws_sz);
            tg[i] = {w_buf[i].dev_ptr(), sr_buf[i].dev_ptr(), rots[i] > 1u ? os_buf[i].dev_ptr() : nullptr,
                     y_got[i].dev_ptr(), ns[i], units[i], false, rots[i]};
        }
        CHECK(mk::launch_fitq2_dense_multi_a8_simt(gpu.st->native_handle(), a_i8.dev_ptr(), sc_blk.dev_ptr(),
                                                   wsuma.dev_ptr(), tg, 4u, 4u, K, rots[0], b_a8, kind, code,
                                                   ws_ptr, ws_sz));
        sync();
        for (uint32_t i = 0; i < 4u; ++i) {
            auto hr = dl<uint16_t>(y_ref[i].view(), size_t(4u) * ns[i]);
            auto hg = dl<uint16_t>(y_got[i].view(), size_t(4u) * ns[i]);
            check_bf16_0bit_and_rel(hg, hr, nullptr, use_sk ? "SIMT-multi-SK" : "SIMT-multi", i);
        }
    }
}

} // namespace w9_q4t

bool qwen4_w9_fitq2_gdn_gpu_test() {
    std::printf("[w9-q4] FITQ2 fused GDN epilogue + 4-target GDN multi-linear GPU tests\n");
    const int           before = g_failures;
    w9_q4t::OverrideGuard guard;
    Rng                 r(0x20261230ULL);

    // 3a. T1 decode (fused & ab_p18): TP=2 (8,16), TP=1 (16,32), ratio=1 (16,16)
    for (uint32_t T : {1u, 4u, 16u}) {
        std::vector<int32_t> cu(T + 1u), sin(T), sout(T);
        for (uint32_t s = 0; s <= T; ++s) cu[s] = int32_t(s);
        for (uint32_t s = 0; s < T; ++s) {
            sin[s]  = (s == 0u) ? -1 : int32_t(s);
            sout[s] = int32_t(s);
        }
        w9_q4t::test_gdn_fitq2_fuse_case(r, 8u, 16u, cu, sin, sout, true, false, T == 4u);
        w9_q4t::test_gdn_fitq2_fuse_case(r, 8u, 16u, cu, sin, sout, true, true, T == 16u);
        if (T <= 4u) {
            w9_q4t::test_gdn_fitq2_fuse_case(r, 16u, 32u, cu, sin, sout, true, true, false);
            w9_q4t::test_gdn_fitq2_fuse_case(r, 16u, 16u, cu, sin, sout, true, false, true);
        }
    }

    // 3a. MT verify: single-seq (T=2,4,8,16) + batched verify (B=4, 4x4=16 tokens)
    for (uint32_t T : {2u, 4u, 8u, 16u}) {
        std::vector<int32_t> sout(T);
        for (uint32_t t = 0; t < T; ++t) sout[t] = int32_t(t);
        w9_q4t::test_gdn_fitq2_fuse_case(r, 8u, 16u, {0, int32_t(T)}, {0}, sout, false, false, T == 8u);
        w9_q4t::test_gdn_fitq2_fuse_case(r, 8u, 16u, {0, int32_t(T)}, {0}, sout, false, true, T == 4u);
    }
    w9_q4t::test_gdn_fitq2_fuse_case(r, 16u, 32u, {0, 4}, {-1}, {0, 1, 2, 3}, false, true, false);
    w9_q4t::test_gdn_fitq2_fuse_case(r, 16u, 16u, {0, 4}, {0}, {0, 1, 2, 3}, false, false, true);
    // Batched B=4 x 4 tokens = 16 tokens total
    w9_q4t::test_gdn_fitq2_fuse_case(r, 8u, 16u, {0, 4, 8, 12, 16}, {0, 1, 2, 3},
                                     {0, 4, 5, 6, 1, 7, 8, 9, 2, 10, 11, 12, 3, 13, 14, 15}, false, true, true);

    // 3b. 4-target GDN multi-linear with per-target rot_out (Plain8 & Packed FQ4/FQ6)
    const std::array<uint32_t, 4> n_q4  = {512u, 256u, 16u, 16u};
    const std::array<uint32_t, 4> r_16  = {128u, 128u, 16u, 16u};
    const std::array<uint32_t, 4> r_1   = {128u, 128u, 1u, 1u};
    w9_q4t::test_fitq2_multi4_case(r, FitqStorageKind::Plain8, Fitq2CodeType::FQ4, n_q4, r_16);
    w9_q4t::test_fitq2_multi4_case(r, FitqStorageKind::Plain8, Fitq2CodeType::FQ4, n_q4, r_1);
    w9_q4t::test_fitq2_multi4_case(r, FitqStorageKind::Packed, Fitq2CodeType::FQ4, n_q4, r_16);
    w9_q4t::test_fitq2_multi4_case(r, FitqStorageKind::Packed, Fitq2CodeType::FQ4, n_q4, r_1);
    w9_q4t::test_fitq2_multi4_case(r, FitqStorageKind::Packed, Fitq2CodeType::FQ6, n_q4, r_16);
    w9_q4t::test_fitq2_multi4_case(r, FitqStorageKind::Packed, Fitq2CodeType::FQ6, n_q4, r_1);

    std::printf("  %s  [w9-q4] FITQ2 fused GDN epilogue + 4-target multi-linear\n",
                g_failures == before ? "ok" : "FAIL");
    return g_failures == before;
}
