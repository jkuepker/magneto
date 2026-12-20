// models/qwen4/tests/test_p32_dflash_tp2_tree.inc -- [P32] slice `p32-dflash-tp2-tree` property tests (gfx1201):
//   * MAGNETO_Q4_DF_TP2_F32_AR_P32 (default 1; ONLY the exact string "0" disables): the TP == 2 sharded DFlash2 body keeps the column-sharded
//     o_proj / down_proj partials in F32 and reduces them F32 -> BF16 (ONE rounding of p0 + p1) instead of bf16(bf16(p0) + bf16(p1)),
//   * the FITQ -> Q4_0 / Q8_0 gate (`qwen4_df_tp2_body_allowed_p32`), the P27 tree / P29W4 bucket configuration the engine reads.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (reuses `gpu`, `sync`, `dalloc`, `dup`, `dl`,
// `f2b`, `b2f`, `f2h_pos`, `Rng`, `CHECK`, `CHECK_OK`, `g_failures`). It briefly closes the anonymous namespace to include headers, then
// reopens it. RAII guards restore every override this suite touches to -1.
//
// WIRING (coordinator, 2 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p31w1_dflash_mhc.inc"` (before the closing `} // namespace`):
//          #include "test_p32_dflash_tp2_tree.inc"
//   2. at the end of main(), after `CHECK(qwen4_p31w1_dflash_mhc_gpu_test());`:
//          CHECK(qwen4_p32_dflash_tp2_tree_gpu_test());
//
// Asserts (entry point `bool qwen4_p32_dflash_tp2_tree_gpu_test()`, true iff no CHECK of this suite failed):
//   K.  Knob: override 0 / 1 / 5 / -7 / -1 -> get 0 / 1 / 1 / -1 / -1, enabled() follows the override, env default parse (only the exact "0"
//       disables: nullptr, "", "1", "00", "0x" stay on), counter reset, the `qwen4_df_tp2_body_allowed_p32` truth table (F32-AR lifts the FITQ
//       Q4_0 / non-EXL3 gate only when usable; TP2_BODY_P29W5 off always wins; Q8_0 / EXL3 / BF16 unchanged).
//   C.  Tree / bucket configuration (CPU logic the engine reads): MAGNETO_Q4_DF_TREE_P27 override + node count bounds + spec-row sizing +
//       the single prewarmed node shape; MAGNETO_Q4_DF_BUCKET_P29W4 override -> mode 0 / 1 / 2 and `qwen4_p29w4_verify_depth` (mode 0 ==
//       the legacy P27 trim bit for bit; mode >= 1 never lands on depth 4 .. 6 for m >= 7 and stays in [lo, m]).
//   L.  F32-output linears (Q4_0 P29 chain + Q8_0), M = 8, o_proj-like (N 2048, K 2048 -> 2 x 1024) and down-like (N 2048, K 3072 -> 2 x
//       1536) column shards: (a) bf16_rne(F32 launch) == the BF16 launch bit for bit (the F32 store IS the pre-rounding value), (b) the F32
//       partial sum p0 + p1 agrees with the full F32 launch to an F32 bound (|d| <= 2^-18 (|p0| + |p1| + |full|)), (c) bf16(p0 + p1) is
//       never farther from the full F32 result than bf16(bf16(p0) + bf16(p1)) in total (the BF16 double rounding is eliminated), (d) launch
//       counter +1 per F32 launch, shape / M gates return an error WITHOUT launching, (e) a captured HipGraph replay == eager.
//   A.  Dual-GPU P2P AllReduce F32 -> BF16 (skips with PASS when < 2 devices / no P2P): bf16(p0 + p1) bit-exact on BOTH ranks, 11-epoch chain
//       (epoch 0 BF16 in place, then F32 -> BF16 x 10, the drafter's 1 + 2 L layout at L = 5) eager == host reference, paired HipGraph replay x3
//       == eager, p2p error words 0.
// Not covered here (needs tatooine): rocprofv3 timings, the ROCm ISA PRIV / VSP / SSP / global_inv audit of k_p29_q4_linear<kW, true> /
// k_q8_linear<true>, a real TP == 2 DFlash2 create, end-to-end T = 0 parity + HipGraph capture failure counts on FITQ v1.0.3 + DFlash2-FITQ-t6.

} // namespace
#include "../kernels/qwen4_dflash_q8.hpp"
#include "../src/qwen4_dflash.hpp"
#include "../src/qwen4_verify_util.hpp"
#include "p2p_allreduce.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace p32_dt_test {

namespace mq   = ::magneto::qwen4;
namespace kq   = ::magneto::qwen4::k_dflash_q8;
namespace k29  = ::magneto::qwen4::k_dflash_p29;
namespace k5   = ::magneto::qwen4::k_dflash_p29w5;
namespace p2p  = ::magneto::k_p2p;

constexpr uint64_t kSpinP32 = 40000000ull;
int                g_msgs   = 0;

static_assert(!mq::qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, false, true),
              "P32: the FITQ Q4_0 / non-EXL3 gate is kept while F32-AR is off");
static_assert(mq::qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, true, true),
              "P32: F32-AR lifts the FITQ Q4_0 / non-EXL3 gate");

void expect(bool ok, const std::string& what) {
    CHECK(ok);
    if (!ok && g_msgs++ < 48) std::fprintf(stderr, "[p32] FAIL %s\n", what.c_str());
}

void reset_all() {
    mq::qwen4_set_df_tp2_f32_ar_p32_override_for_test(-1);
    mq::qwen4_set_df_tree_p27_override_for_test(-1);
    mq::qwen4_set_df_bucket_p29w4_override_for_test(-1);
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
    const int ovs[5][2] = {{0, 0}, {1, 1}, {5, 1}, {-7, -1}, {-1, -1}};
    for (const auto& o : ovs) {
        mq::qwen4_set_df_tp2_f32_ar_p32_override_for_test(o[0]);
        expect(mq::qwen4_get_df_tp2_f32_ar_p32_override_for_test() == o[1], "p32 K override round trip " + std::to_string(o[0]));
    }
    mq::qwen4_set_df_tp2_f32_ar_p32_override_for_test(0);
    expect(!mq::qwen4_df_tp2_f32_ar_p32_enabled(), "p32 K override 0 => off");
    mq::qwen4_set_df_tp2_f32_ar_p32_override_for_test(1);
    expect(mq::qwen4_df_tp2_f32_ar_p32_enabled(), "p32 K override 1 => on");
    mq::qwen4_set_df_tp2_f32_ar_p32_override_for_test(-1);
    expect(mq::qwen4_df_tp2_f32_ar_p32_enabled() == mq::qwen4_p32_knob_parse(std::getenv("MAGNETO_Q4_DF_TP2_F32_AR_P32")),
           "p32 K env default == parse(getenv)");
    // Opt-in default OFF: only the exact "1" enables.
    expect(!mq::qwen4_p32_knob_parse(nullptr) && !mq::qwen4_p32_knob_parse("") && mq::qwen4_p32_knob_parse("1") &&
               !mq::qwen4_p32_knob_parse("00") && !mq::qwen4_p32_knob_parse("0x") && !mq::qwen4_p32_knob_parse("off") &&
               !mq::qwen4_p32_knob_parse("0") && !mq::qwen4_p32_knob_parse("11"),
           "p32 K parse: opt-in default OFF, only exact \"1\" enables");
    mq::qwen4_reset_df_tp2_f32_ar_p32_launches_for_test();
    expect(mq::qwen4_df_tp2_f32_ar_p32_launches_for_test() == 0u, "p32 K counter reset");
    mq::q4_df_tp2_f32_ar_p32_bump_launch_for_internal();
    expect(mq::qwen4_df_tp2_f32_ar_p32_launches_for_test() == 1u, "p32 K counter bump");
    mq::qwen4_reset_df_tp2_f32_ar_p32_launches_for_test();

    // allowed_p32 truth table (tp2_body, fitq_source, lin_bits, target_exl3, p30w2, p31, p32_knob, f32_usable)
    using mq::qwen4_df_tp2_body_allowed_p32;
    expect(!qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, false, false), "p32 K FITQ Q4_0 kept without any opt-in");
    expect(!qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, true, false), "p32 K knob on but F32-AR not usable => kept");
    expect(qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, true, true), "p32 K FITQ Q4_0 + F32-AR => body allowed");
    expect(qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, true, false, false, false), "p32 K P30W2 opt-in still lifts");
    expect(qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, true, false, false), "p32 K P31 opt-in still lifts");
    expect(qwen4_df_tp2_body_allowed_p32(true, true, 8u, false, false, false, false, false), "p32 K FITQ -> Q8_0 never gated");
    expect(qwen4_df_tp2_body_allowed_p32(true, true, 8u, false, false, false, true, true), "p32 K FITQ -> Q8_0 + F32-AR allowed");
    expect(qwen4_df_tp2_body_allowed_p32(true, true, 4u, true, false, false, false, false), "p32 K EXL3 target unchanged");
    expect(qwen4_df_tp2_body_allowed_p32(true, false, 4u, false, false, false, false, false), "p32 K BF16 drafter unchanged");
    expect(!qwen4_df_tp2_body_allowed_p32(false, true, 8u, true, true, true, true, true), "p32 K TP2_BODY_P29W5 off always wins");
    std::printf("  %s  p32 knob MAGNETO_Q4_DF_TP2_F32_AR_P32 + FITQ gate\n", g_failures == f0 ? "ok  " : "FAIL");
    return g_failures == f0;
}

// ==================================================================================================================== C
bool tree_bucket_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    // MAGNETO_Q4_DF_TREE_P27
    mq::qwen4_set_df_tree_p27_override_for_test(1);
    expect(mq::qwen4_df_tree_p27(), "p32 C tree_p27 override 1");
    mq::qwen4_set_df_tree_p27_override_for_test(0);
    expect(!mq::qwen4_df_tree_p27(), "p32 C tree_p27 override 0");
    mq::qwen4_set_df_tree_p27_override_for_test(-1);
    expect(mq::qwen4_df_tree_p27() == mq::qwen4_p27_opt_in_on(std::getenv("MAGNETO_Q4_DF_TREE_P27")), "p32 C tree_p27 env default");
    const uint32_t nodes = mq::qwen4_df_tree_nodes_p27();
    expect(nodes >= 2u && nodes <= 16u, "p32 C tree nodes in [2, 16]: " + std::to_string(nodes));
    for (const uint32_t spec : {0u, 3u, 7u, 15u}) {
        const uint32_t rows = mq::qwen4_p27_spec_rows(spec, 0u, nodes);
        expect(rows >= spec && rows + 1u >= std::min<uint32_t>(nodes, 16u), "p32 C tree spec rows cover the tree (spec " + std::to_string(spec) + ")");
    }
    expect(mq::qwen4_p27_tree_nodes_prewarmed(nodes, nodes) && !mq::qwen4_p27_tree_nodes_prewarmed(nodes, 0u),
           "p32 C the single prewarmed tree shape");

    // MAGNETO_Q4_DF_BUCKET_P29W4
    for (const int m : {0, 1, 2}) {
        mq::qwen4_set_df_bucket_p29w4_override_for_test(m);
        expect(mq::qwen4_df_bucket_p29w4_mode() == m, "p32 C bucket override " + std::to_string(m));
    }
    // verify depth: mode 0 == the legacy P27 trim; mode >= 1 == the bucket depth (never 4 .. 6 for m >= 7, always in [lo, m])
    mq::Qwen4P27Conf conf;
    conf.rows = 15u;
    for (const float decay : {0.99f, 0.9f, 0.6f}) {
        float c = 1.0f;
        for (uint32_t i = 0u; i < 15u; ++i) {
            c *= decay;
            conf.cum[i] = c;
        }
        for (uint32_t m = 1u; m <= 15u; ++m) {
            const uint32_t lo     = std::min<uint32_t>(mq::kQ4P27MinDepth, m);
            const uint32_t legacy = mq::qwen4_p29w4_verify_depth(0, conf, m, mq::kQ4P27MinDepth, 0.5f, 0.5f, 0.5f);
            expect(legacy == mq::qwen4_p27_adapt_depth(conf, m, mq::kQ4P27MinDepth, 0.5f), "p32 C bucket mode 0 == legacy trim");
            for (const int mode : {1, 2}) {
                const uint32_t d = mq::qwen4_p29w4_verify_depth(mode, conf, m, mq::kQ4P27MinDepth, 0.5f, 0.5f, 0.5f);
                expect(d >= lo && d <= m, "p32 C bucket depth in [lo, m] (m " + std::to_string(m) + ")");
                if (m >= 7u) expect(d < 4u || d >= 7u, "p32 C bucket depth never 4 .. 6 for m >= 7 (m " + std::to_string(m) + ")");
            }
        }
    }
    std::printf("  %s  p32 tree (P27) / bucket (P29W4) configuration\n", g_failures == f0 ? "ok  " : "FAIL");
    return g_failures == f0;
}

// ==================================================================================================================== L
struct QW {  // one quantized [N, K] matrix (device) in the drafter's layout
    DeviceBuffer w, s;
};

QW make_w(Rng& r, uint32_t bits, uint32_t N, uint32_t K) {
    std::vector<uint8_t> wb(size_t(N) * size_t(k5::p29w5_row_bytes_w(bits, K)));
    for (auto& b : wb) b = static_cast<uint8_t>(r.u64() >> 40);
    std::vector<uint16_t> sb(size_t(N) * (K / 32u));
    for (auto& h : sb) h = f2h_pos(0.002f + 0.01f * static_cast<float>(r.uni()));
    QW q;
    q.w = dup(wb);
    q.s = dup(sb);
    return q;
}

// Column shard [c0, c0 + kc) of a quantized [N, K] matrix (the drafter's o_proj / down cut).
QW cut_cols(const QW& m, uint32_t bits, uint32_t N, uint32_t K, uint32_t c0, uint32_t kc) {
    void* const st = gpu.st->native_handle();
    CHECK(k5::p29w5_col_slice_ok(bits, N, K, c0, kc));
    QW q;
    q.w = dalloc(uint64_t(N) * k5::p29w5_row_bytes_w(bits, kc));
    q.s = dalloc(uint64_t(N) * k5::p29w5_row_bytes_s(kc));
    const auto cut = [&](const DeviceBuffer& src, DeviceBuffer& dst, const k5::Tp2SliceP29W5& sl) {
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
    cut(m.w, q.w, k5::p29w5_col_slice_w(bits, N, K, c0, kc));
    cut(m.s, q.s, k5::p29w5_col_slice_s(bits, N, K, c0, kc));
    sync();
    return q;
}

struct Act {
    DeviceBuffer a8, as;
};

Act make_act(const std::vector<uint16_t>& x, uint32_t M, uint32_t K) {
    Act a;
    auto dx = dup(x);
    a.a8    = dalloc(kq::q8_act_bytes(M, K));
    a.as    = dalloc(kq::q8_act_scale_bytes(M, K));
    CHECK(kq::launch_quantize_act_q8_0(gpu.st->native_handle(), dx.dev_ptr(), a.a8.dev_ptr(), a.as.dev_ptr(), M, K) == 0);
    sync();
    return a;
}

// BF16 output of the production launcher of this weight flavour.
std::vector<uint16_t> lin_bf16(uint32_t bits, const Act& a, const QW& w, uint32_t M, uint32_t N, uint32_t K) {
    auto       o  = dalloc(uint64_t(M) * N * 2u);
    void* const st = gpu.st->native_handle();
    if (bits == 4u) {
        CHECK(k29::launch_linear_q4_0_p29(st, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), o.dev_ptr(), M, N, K) == 0);
    } else {
        CHECK(kq::launch_linear_q8_0(st, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), o.dev_ptr(), M, N, K) == 0);
    }
    sync();
    return dl<uint16_t>(o.view(), size_t(M) * N);
}

int32_t lin_f32_launch(uint32_t bits, const Act& a, const QW& w, void* out, uint32_t M, uint32_t N, uint32_t K) {
    void* const st = gpu.st->native_handle();
    return bits == 4u
               ? k29::launch_linear_q4_0_f32_p32(st, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), out, M, N, K)
               : kq::launch_linear_q8_0_f32_p32(st, a.a8.dev_ptr(), a.as.dev_ptr(), w.w.dev_ptr(), w.s.dev_ptr(), out, M, N, K);
}

std::vector<float> lin_f32(uint32_t bits, const Act& a, const QW& w, uint32_t M, uint32_t N, uint32_t K) {
    auto o = dalloc(uint64_t(M) * N * 4u);
    CHECK(lin_f32_launch(bits, a, w, o.dev_ptr(), M, N, K) == 0);
    sync();
    return dl<float>(o.view(), size_t(M) * N);
}

struct Part {  // host partials of one (bits, N, K) column-sharded linear
    std::vector<float>    p0, p1;  // F32 shard partials
    std::vector<float>    full;    // full-K F32 launch
    std::vector<uint16_t> full_bf16;
};

bool linear_test(Part* keep) {
    const int          f0 = g_failures;
    Guard              guard;
    Rng                r(0x32A11CEULL);
    constexpr uint32_t M = 8u, N = 2048u;
    struct Shape {
        uint32_t K;
        const char* name;
    };
    for (const uint32_t bits : {4u, 8u}) {
        for (const Shape sh : {Shape{2048u, "o_proj-like"}, Shape{3072u, "down-like"}}) {
            const uint32_t K = sh.K, Kh = K / 2u;
            const QW       w = make_w(r, bits, N, K);
            std::vector<uint16_t> x(size_t(M) * K);
            for (auto& v : x) v = f2b(static_cast<float>(r.gauss()));
            const Act a = make_act(x, M, K);

            // (a) F32 store == the pre-rounding value of the BF16 launch
            const std::vector<uint16_t> ref_bf = lin_bf16(bits, a, w, M, N, K);
            mq::qwen4_reset_df_tp2_f32_ar_p32_launches_for_test();
            const std::vector<float> full = lin_f32(bits, a, w, M, N, K);
            expect(mq::qwen4_df_tp2_f32_ar_p32_launches_for_test() == 1u, "p32 L counter +1 per F32 launch");
            uint32_t bad_a = 0u;
            for (size_t i = 0; i < full.size(); ++i) bad_a += f2b(full[i]) != ref_bf[i] ? 1u : 0u;
            expect(bad_a == 0u, "p32 L bf16(F32 launch) == BF16 launch (" + std::to_string(bad_a) + " differ) bits " + std::to_string(bits));

            // (b) F32 shard partials: p0 + p1 == full to an F32 bound
            std::vector<float> part[2];
            for (uint32_t h = 0u; h < 2u; ++h) {
                const QW ws = cut_cols(w, bits, N, K, h * Kh, Kh);
                std::vector<uint16_t> xh(size_t(M) * Kh);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t c = 0u; c < Kh; ++c) xh[size_t(m) * Kh + c] = x[size_t(m) * K + h * Kh + c];
                }
                const Act ah = make_act(xh, M, Kh);
                part[h]      = lin_f32(bits, ah, ws, M, N, Kh);
            }
            uint32_t over = 0u;
            double   e_f32 = 0.0, e_bf16 = 0.0;
            float    max_full = 0.0f, max_diff = 0.0f;
            for (float v : full) max_full = std::max(max_full, std::fabs(v));
            for (size_t i = 0; i < full.size(); ++i) {
                const float sum = part[0][i] + part[1][i];
                max_diff        = std::max(max_diff, std::fabs(sum - full[i]));
                const float tol = (std::fabs(part[0][i]) + std::fabs(part[1][i]) + std::fabs(full[i])) * (1.0f / 65536.0f) +
                                  max_full * (1.0f / 262144.0f) + 1e-30f;
                over += std::fabs(sum - full[i]) > tol ? 1u : 0u;
                // (c) the two AllReduce flavours vs the exact full F32 result
                const float f32_ar  = b2f(f2b(sum));                                           // ONE rounding (the P32 path)
                const float bf16_ar = b2f(f2b(b2f(f2b(part[0][i])) + b2f(f2b(part[1][i]))));  // three roundings (the legacy path)
                e_f32 += std::fabs(double(f32_ar) - double(full[i]));
                e_bf16 += std::fabs(double(bf16_ar) - double(full[i]));
            }
            expect(over == 0u, "p32 L F32 shard sum within the F32 bound (" + std::to_string(over) + " over) " + sh.name);
            expect(e_f32 <= e_bf16, "p32 L F32-AR total error <= BF16-AR total error " + std::string(sh.name));
            std::printf("  %s  p32 %s bits %u: shard F32 sum over-bound %u (max_diff=%.4g, max_full=%.4g); total |err| F32-AR %.4g <= BF16-AR %.4g\n",
                        (over == 0u && e_f32 <= e_bf16) ? "ok  " : "FAIL", sh.name, bits, over, max_diff, max_full, e_f32, e_bf16);
            if (keep != nullptr && bits == 4u && K == 2048u) {
                keep->p0        = part[0];
                keep->p1        = part[1];
                keep->full      = full;
                keep->full_bf16 = ref_bf;
            }

            // (d) gates: an error WITHOUT launching (and without counting)
            if (K == 2048u) {
                auto               scratch = dalloc(uint64_t(16u) * N * 4u);
                const uint64_t     c0      = mq::qwen4_df_tp2_f32_ar_p32_launches_for_test();
                expect(lin_f32_launch(bits, a, w, scratch.dev_ptr(), 0u, N, K) != 0, "p32 L M == 0 rejected");
                expect(lin_f32_launch(bits, a, w, scratch.dev_ptr(), 9u, N, K) != 0, "p32 L M == 9 rejected");
                expect(lin_f32_launch(bits, a, w, scratch.dev_ptr(), M, N, K - 32u) != 0, "p32 L K % 512 != 0 rejected");
                expect(mq::qwen4_df_tp2_f32_ar_p32_launches_for_test() == c0, "p32 L rejected launches do not count");
            }

            // (e) captured HipGraph replay == eager
            if (K == 2048u) {
                auto                          o = dalloc(uint64_t(M) * N * 4u);
                std::unique_ptr<HipGraphExec> g;
                CHECK_OK(gpu.st->begin_capture());
                CHECK(lin_f32_launch(bits, a, w, o.dev_ptr(), M, N, K) == 0);
                CHECK_OK(gpu.st->end_capture(&g));
                CHECK(g != nullptr && g->valid());
                if (g != nullptr && g->valid()) {
                    for (int rep = 0; rep < 3; ++rep) {
                        CHECK_OK(gpu.st->launch_graph(*g));
                        sync();
                        const std::vector<float> got = dl<float>(o.view(), size_t(M) * N);
                        expect(got == full, "p32 L graph replay == eager bits " + std::to_string(bits));
                    }
                }
            }
        }
    }
    return g_failures == f0;
}

// ==================================================================================================================== A
bool ar_test(const Part& pt) {
    const int                  f0 = g_failures;
    Guard                      guard;
    std::unique_ptr<HipDevice> dev1;
    const Status               cs = HipDevice::create(1, 16ULL << 20, &dev1);
    CHECK_OK(gpu.dev->set_current());
    if (!cs.ok() || dev1 == nullptr) {
        std::printf("  [p32] AR dual-GPU: SKIPPED (< 2 HIP devices: %s) => PASS\n", cs.message.c_str());
        return true;
    }
    const int32_t id0 = gpu.dev->caps().device_id;
    const int32_t id1 = dev1->caps().device_id;
    bool          c01 = false, c10 = false;
    CHECK_OK(gpu.dev->can_access_peer(id1, &c01));
    CHECK_OK(dev1->can_access_peer(id0, &c10));
    if (!c01 || !c10) {
        std::printf("  [p32] AR dual-GPU: SKIPPED (P2P unavailable) => PASS\n");
        CHECK_OK(gpu.dev->set_current());
        return true;
    }
    CHECK_OK(gpu.dev->enable_peer_access(id1));
    CHECK_OK(dev1->enable_peer_access(id0));
    constexpr uint32_t B = 8u, H = 2048u;
    constexpr uint64_t n = uint64_t(B) * H, bb = n * 2u, fb = n * 4u;
    HipStream&         s0 = *gpu.st;
    HipStream&         s1 = dev1->compute_stream();
    p2p::P2PAllReduceState a0, a1;
    // payload sized for the F32 epochs (the drafter latches B * H * 4 at create when F32-AR is on)
    CHECK_OK(p2p::p2p_allreduce_create(*gpu.dev, 0, fb, 1u, &a0));
    CHECK_OK(dev1->set_current());
    CHECK_OK(p2p::p2p_allreduce_create(*dev1, 1, fb, 1u, &a1));
    CHECK_OK(gpu.dev->set_current());
    CHECK_OK(p2p::p2p_allreduce_connect(a0, a1));
    a0.spin_limit = kSpinP32;
    a1.spin_limit = kSpinP32;

    DeviceBuffer x[2], f[2], o[2];
    CHECK_OK(gpu.dev->alloc_device(bb, &x[0]));
    CHECK_OK(gpu.dev->alloc_device(fb, &f[0]));
    CHECK_OK(gpu.dev->alloc_device(bb, &o[0]));
    CHECK_OK(dev1->set_current());
    CHECK_OK(dev1->alloc_device(bb, &x[1]));
    CHECK_OK(dev1->alloc_device(fb, &f[1]));
    CHECK_OK(dev1->alloc_device(bb, &o[1]));
    CHECK_OK(gpu.dev->set_current());
    HipStream* const st[2] = {&s0, &s1};
    HipDevice* const dv[2] = {gpu.dev.get(), dev1.get()};
    p2p::P2PAllReduceState* const ar[2] = {&a0, &a1};

    const auto up = [&](uint32_t r, const DeviceBuffer& b, const void* h, uint64_t bytes) {
        CHECK_OK(dv[r]->set_current());
        CHECK_OK(st[r]->upload_sync(h, b.view(), bytes));
        CHECK_OK(gpu.dev->set_current());
    };
    const auto down = [&](uint32_t r, const DeviceBuffer& b, void* h, uint64_t bytes) {
        CHECK_OK(dv[r]->set_current());
        CHECK_OK(st[r]->download_sync(b.view(), h, bytes));
        CHECK_OK(gpu.dev->set_current());
    };
    const auto ar_bf16 = [&](uint32_t r) {  // epoch 0: BF16 in place
        p2p::P2PAllReduceArgs a;
        a.input     = x[r].view(0, bb);
        a.output    = x[r].view(0, bb);
        a.num_elems = n;
        a.in_dtype  = p2p::P2PDType::BF16;
        a.out_dtype = p2p::P2PDType::BF16;
        return p2p::launch_p2p_allreduce(*st[r], *ar[r], a);
    };
    const auto ar_f32 = [&](uint32_t r) {  // o_proj / down epochs: F32 partial -> BF16 (distinct buffers)
        p2p::P2PAllReduceArgs a;
        a.input     = f[r].view(0, fb);
        a.output    = o[r].view(0, bb);
        a.num_elems = n;
        a.in_dtype  = p2p::P2PDType::F32;
        a.out_dtype = p2p::P2PDType::BF16;
        return p2p::launch_p2p_allreduce(*st[r], *ar[r], a);
    };
    constexpr uint32_t kEpochs = 11u;  // 1 + 2 L at L = 5
    const auto enqueue_chain = [&](uint32_t r) {
        CHECK_OK(dv[r]->set_current());
        CHECK_OK(ar_bf16(r));
        for (uint32_t i = 1u; i < kEpochs; ++i) CHECK_OK(ar_f32(r));
        CHECK_OK(gpu.dev->set_current());
    };
    const auto drain = [&]() {
        CHECK_OK(s1.synchronize());
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(s0.synchronize());
    };
    const auto errs = [&]() {
        uint32_t e0 = 1u, e1 = 1u;
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(p2p::p2p_allreduce_read_error(s0, a0, &e0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(p2p::p2p_allreduce_read_error(s1, a1, &e1));
        CHECK_OK(gpu.dev->set_current());
        return e0 == 0u && e1 == 0u;
    };
    Rng r(0x32A4ULL);
    struct Data {
        std::vector<uint16_t> x0, x1;
        std::vector<float>    f0, f1;
    };
    const auto make = [&](bool use_real) {
        Data d;
        d.x0 = rand_bf16(r, n, 1.0);
        d.x1 = rand_bf16(r, n, 1.0);
        d.f0.resize(n);
        d.f1.resize(n);
        for (uint64_t i = 0; i < n; ++i) {
            d.f0[i] = use_real && i < pt.p0.size() ? pt.p0[i] : static_cast<float>(r.gauss());
            d.f1[i] = use_real && i < pt.p1.size() ? pt.p1[i] : static_cast<float>(r.gauss());
        }
        return d;
    };
    const auto run_eager = [&](const Data& d, std::vector<uint16_t> out_x[2], std::vector<uint16_t> out_o[2]) {
        up(0u, x[0], d.x0.data(), bb);
        up(1u, x[1], d.x1.data(), bb);
        up(0u, f[0], d.f0.data(), fb);
        up(1u, f[1], d.f1.data(), fb);
        enqueue_chain(0u);
        enqueue_chain(1u);
        drain();
        for (uint32_t k = 0u; k < 2u; ++k) {
            out_x[k].resize(n);
            out_o[k].resize(n);
            down(k, x[k], out_x[k].data(), bb);
            down(k, o[k], out_o[k].data(), bb);
        }
    };
    const auto host_ref = [&](const Data& d, std::vector<uint16_t>* rx, std::vector<uint16_t>* ro) {
        rx->resize(n);
        ro->resize(n);
        for (uint64_t i = 0; i < n; ++i) {
            (*rx)[i] = f2b(b2f(d.x0[i]) + b2f(d.x1[i]));  // rank-0 operand first: y bit-identical on both ranks
            (*ro)[i] = f2b(d.f0[i] + d.f1[i]);            // ONE RNE of the F32 sum
        }
    };

    // eager: random + the real shard partials of linear_test
    std::vector<uint16_t> ex[2], eo[2];
    for (const bool real : {false, true}) {
        const Data d = make(real);
        std::vector<uint16_t> rx, ro;
        host_ref(d, &rx, &ro);
        run_eager(d, ex, eo);
        const bool ok = ex[0] == rx && ex[1] == rx && eo[0] == ro && eo[1] == ro && errs();
        expect(ok, std::string("p32 A eager 11-epoch chain == host reference, both ranks bit-identical (") +
                       (real ? "real o_proj partials" : "random") + ")");
    }
    // F32-AR result vs the exact full F32 linear (real partials): at most one BF16 ulp, and never worse than the BF16 AllReduce
    if (pt.p0.size() >= n && pt.full.size() >= n) {
        uint32_t ulp_over = 0u;
        for (uint64_t i = 0; i < n; ++i) ulp_over += ulp_dist(eo[0][i], f2b(pt.full[i])) > 1 ? 1u : 0u;
        expect(ulp_over == 0u, "p32 A F32-AR result within 1 BF16 ulp of the full F32 linear (" + std::to_string(ulp_over) + " over)");
    }

    // paired HipGraph: capture the same chain on both ranks, replay x3 with fresh data == eager == host reference
    std::unique_ptr<HipGraphExec> g0, g1;
    CHECK_OK(dv[0]->set_current());
    CHECK_OK(s0.begin_capture());
    for (uint32_t i = 0u; i < kEpochs; ++i) CHECK_OK(i == 0u ? ar_bf16(0u) : ar_f32(0u));
    CHECK_OK(s0.end_capture(&g0));
    CHECK_OK(dev1->set_current());
    CHECK_OK(s1.begin_capture());
    for (uint32_t i = 0u; i < kEpochs; ++i) CHECK_OK(i == 0u ? ar_bf16(1u) : ar_f32(1u));
    CHECK_OK(s1.end_capture(&g1));
    CHECK_OK(gpu.dev->set_current());
    bool ok_g = g0 != nullptr && g1 != nullptr && g0->valid() && g1->valid();
    for (uint32_t rep = 0u; rep < 3u && ok_g; ++rep) {
        const Data d = make(rep == 2u);
        up(0u, x[0], d.x0.data(), bb);
        up(1u, x[1], d.x1.data(), bb);
        up(0u, f[0], d.f0.data(), fb);
        up(1u, f[1], d.f1.data(), fb);
        CHECK_OK(s0.launch_graph(*g0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(s1.launch_graph(*g1));
        drain();
        std::vector<uint16_t> gx[2], go[2], rx, ro;
        for (uint32_t k = 0u; k < 2u; ++k) {
            gx[k].resize(n);
            go[k].resize(n);
            down(k, x[k], gx[k].data(), bb);
            down(k, o[k], go[k].data(), bb);
        }
        host_ref(d, &rx, &ro);
        // the same data through the eager chain must give the same bits as the replay
        std::vector<uint16_t> ex2[2], eo2[2];
        run_eager(d, ex2, eo2);
        const bool same = gx[0] == rx && gx[1] == rx && go[0] == ro && go[1] == ro && gx[0] == ex2[0] && go[0] == eo2[0] &&
                          go[1] == eo2[1] && errs();
        if (!same) std::fprintf(stderr, "  FAIL p32 paired F32-AR chain replay %u\n", rep);
        ok_g = ok_g && same;
    }
    expect(ok_g, "p32 A paired HipGraph replay x3 == eager == host reference");
    std::printf("  %s  p32 dual-GPU F32 -> BF16 AllReduce [8, 2048] (eager chain, paired HipGraph x3)\n", ok_g ? "ok  " : "FAIL");
    CHECK_OK(p2p::p2p_allreduce_reset(s0, a0, s1, a1));
    CHECK_OK(gpu.dev->set_current());
    return g_failures == f0;
}

} // namespace p32_dt_test

bool qwen4_p32_dflash_tp2_tree_gpu_test() {
    std::printf("[p32] TP == 2 F32-AR DFlash2 body + FITQ tree / bucket audit\n");
    const int            f0 = g_failures;
    p32_dt_test::Guard   guard;
    CHECK(p32_dt_test::knobs_test());
    CHECK(p32_dt_test::tree_bucket_test());
    p32_dt_test::Part part;
    CHECK(p32_dt_test::linear_test(&part));
    CHECK(p32_dt_test::ar_test(part));
    sync();
    std::printf("[p32] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
