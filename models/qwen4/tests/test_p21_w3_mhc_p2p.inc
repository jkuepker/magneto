// models/qwen4/tests/test_p21_w3_mhc_p2p.inc -- [P21-W3] mHC occupancy kernels + token-sliced Class F + 4-chunk pipelined P2P (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (gpu, sync, dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, uni_bf16, CHECK, CHECK_OK, check_bits) and
// `#include "p2p_allreduce.hpp"`. It briefly CLOSES that anonymous namespace to include `../kernels/qwen4_mhc.hpp` (the P21 hooks /
// sliced entry points) and to forward-declare the qwen4 test hooks that no header declares, then reopens it. Wire it up (coordinator):
//
//     #include "test_p21_w3_mhc_p2p.inc"
//     ...
//     test_p21_w3_mhc_p2p_gpu();   // in main(), after the other mHC / P2P tests
//
// Every helper lives in the inner namespace `p21_w3_test`; every override this file touches is reset to -1 by an RAII guard (also on
// early exit / failed CHECKs).
//
// Asserts:
//   KNOBS.  MAGNETO_Q4_MHC_DOWN_OCC_P21 / MAGNETO_Q4_MHC_DEC_OCC_P21 / MAGNETO_Q4_P2P_PIPE_MHC_P21: override -1 / 0 / 1, getter, default
//           on (unless the env says "0").
//   DOWN.   Class F W16 prefill (pins of test_p16_w16_mhc.inc): launch_hc_read_f (inj, kWriteMode 0), launch_hc_mixer_f (no inj),
//           launch_hc_write_read_f with BF16 y (kWriteMode 1) and F32 y (kWriteMode 2 = the TP=2 bulk_i8_out consumer) at T in
//           {65, 256, 2048, 2049, 2111}: DOWN_OCC_P21 = 1 vs 0 bit-identical x / h / inj / r_inv / d; counters: W16 pair +1 per call,
//           P21 down +1 exactly when T >= 2048 and the knob is on. HipGraph capture (+1 at capture only) + 2 replays with fresh h ==
//           eager, bit for bit.
//   SLICE.  launch_hc_write_read_f_tokens_p21 (BF16 / F32 y) and launch_hc_read_f_tokens_p21 (inj / mixer) on guarded full-T buffers
//           at T in {1028 (slices of 257: not tile aligned), 2048, 2112}: 4 slices of T / 4 (in order AND reversed) and an uneven
//           3-slice split == ONE unsliced call, bit for bit (x / h / inj / r_inv / d), guard rows before / after every buffer
//           untouched, counters (+1 per slice); a captured 4-slice sequence replays == eager; predicate negatives (empty / out of
//           range slice, W16 knob off, too small workspace) are rejected with nothing enqueued.
//   DEC.    Class X decode / verify (P20 / P17 / DU64 / WMMA-exact / native w32 off, MT8 = 0 so read / mixer reach the standalone
//           down / up dispatch, DEC_W10 = 1, DEC_W12 / W15 = 0, DOWN_P18 = 1, UP_P18 = 0): launch_hc_read / launch_hc_mixer /
//           launch_hc_write_read (BF16 and F32 y) at T = 1..16: DEC_OCC_P21 = 1 vs 0 bit-identical x / inj / hn / d / h; counters
//           (P21 down +4 for T = 5..8, P21 up +4 for T = 5..16, else 0; the P18 slot counter unchanged by the knob); rows_exact: every
//           row of a T = 5 / 8 / 13 read == the same row launched alone (T = 1); HipGraph write_read T = 8 replays == eager.
//   PIPE.   Loopback P2PAllReduceState (ranks 0 / 1; prefill mode 3, bulk channel + pipe): predicate table (T = 1024 / 2048 / 1028
//           yes; 1020 / 1026 / 512, knob off, captured stream, launch stream == copy stream, hidden % 64 != 0 no); for T in {1024, 2048}
//           x {F32, BF16} y: launch_p2p_bulk_i8_out_pipe(body = sliced write_read_f) == launch_p2p_allreduce_bulk_i8_out +
//           launch_hc_write_read_f bit for bit (y_out, h, x, inj), guard bytes around y_out untouched, F32 in-place (y_out == input)
//           identical; the step API (prepare + reduce of chunk 0 only + finish) and NaN / zero / subnormal groups (y only) identical,
//           an out-of-order chunk_reduce is rejected; T = 1020 / 1026 fall back (body once over [0, T), no pipe launch) with identical
//           values; a mixed sequence pipe -> bulk_i8_out -> mode-4 hc_write -> pipe -> mode-3 hc_write -> pipe on ONE live state (no
//           reset) reproduces every reference bit for bit with error word 0 (no deadlock, seq / ack invariants intact).
//           2-GPU: not available in this single-device harness (printed skip); the protocol is rank-symmetric and the loopback runs
//           both rank orders.

} // namespace
#include "../kernels/qwen4_mhc.hpp"
namespace magneto::qwen4 {
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;
void     qwen4_hc_set_prefill_w8_override_for_test(int mode);
void     qwen4_hc_set_prefill_w10_override_for_test(int mode);
void     qwen4_hc_set_down_w12_override_for_test(int mode);
void     qwen4_hc_set_up_w13_override_for_test(int mode);
void     qwen4_hc_set_down_w13_override_for_test(int mode);
void     qwen4_hc_set_write_down_w14_override_for_test(int mode);
void     qwen4_hc_set_dec_w10_override_for_test(int mode);
void     qwen4_hc_set_dec_w12_override_for_test(int mode);
void     qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void     qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
} // namespace magneto::qwen4
namespace {
namespace p21_w3_test {

namespace kp = ::magneto::k_p2p;
constexpr size_t kH  = kQ4Hidden;     // 2048
constexpr size_t kHC = kQ4HcCount;    // 4
constexpr size_t kLR = kQ4HcLowrank;  // 256
constexpr size_t kN  = kHC * kH;      // 8192

struct Guard {
    ~Guard() {
        set_mhc_down_occ_p21_override(-1);
        set_mhc_dec_occ_p21_override(-1);
        kp::set_p2p_pipe_mhc_p21_override(-1);
        kp::p2p_set_prefill_mode_override_for_test(-1);
        kp::p2p_set_defer_prefill_w15_override_for_test(-1);
        kp::p2p_set_bulk_opt_override_for_test(-1);
        kp::p2p_set_sdma_bulk_p17_override_for_test(-1);
        kp::p2p_set_pipe_chunks_override_for_test(-1);
        // prefill pins
        qwen4_hc_set_prefill_i8_w16_override_for_test(-1);
        qwen4_hc_set_write_down_w14_override_for_test(-1);
        qwen4_hc_set_down_w13_override_for_test(-1);
        qwen4_hc_set_up_w13_override_for_test(-1);
        qwen4_hc_set_down_w12_override_for_test(-1);
        qwen4_hc_set_prefill_w10_override_for_test(-1);
        qwen4_hc_set_prefill_w8_override_for_test(-1);
        hc_set_prefill_w7_override_for_test(-1);
        hc_set_prefill_1pass_override_for_test(-1);
        hc_set_up_bm64_override_for_test(-1);
        hc_set_f16_wmma_override_for_test(-1);
        // decode pins
        qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
        qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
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

// The W16 Class F prefill pins of test_p16_w16_mhc.inc (T >= 64 reaches the fused WMMA dispatch; W13 down for T < 2048).
[[maybe_unused]] void pin_prefill(int w16) {
    hc_set_prefill_1pass_override_for_test(0);
    hc_set_up_bm64_override_for_test(1);
    hc_set_f16_wmma_override_for_test(1);
    hc_set_prefill_w7_override_for_test(1);
    qwen4_hc_set_prefill_w8_override_for_test(1);
    qwen4_hc_set_prefill_w10_override_for_test(1);
    qwen4_hc_set_up_w13_override_for_test(0);
    qwen4_hc_set_down_w12_override_for_test(0);
    qwen4_hc_set_down_w13_override_for_test(1);
    qwen4_hc_set_write_down_w14_override_for_test(1);
    qwen4_hc_set_prefill_i8_w16_override_for_test(w16);
}

// Class X decode pins: the legacy SIMT vec16 dispatch whose T = 5..8 down slot is P18 and T = 5..16 up slot is W10.
[[maybe_unused]] void pin_decode() {
    qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_mt_wmma_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_mt_opt_override_for_test(1);
    hc_set_mt8_override_for_test(0);  // read / mixer: standalone norm -> launch_down_x_i8 (not the fused norm + down)
    hc_set_mt_wide_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    qwen4_hc_set_dec_w10_override_for_test(1);
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);
    q4_set_hc_down_p18_override_for_test(1);
    q4_set_hc_up_p18_override_for_test(0);
}

template <class T>
[[maybe_unused]] bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

[[maybe_unused]] void expect_same(const std::string& name, const void* a, const void* b, size_t bytes) {
    check_bits(name.c_str(), a, b, bytes);
}

// Every byte of `v` equals `pat`.
[[maybe_unused]] bool all_bytes(const std::vector<uint8_t>& v, uint8_t pat) {
    for (const uint8_t b : v) {
        if (b != pat) return false;
    }
    return true;
}

enum class PfKind : uint32_t { ReadInj = 0, Mixer = 1, WriteBf16 = 2, WriteF32 = 3 };

[[maybe_unused]] const char* pf_name(PfKind k) {
    switch (k) {
        case PfKind::ReadInj: return "read_f(inj)";
        case PfKind::Mixer: return "mixer_f";
        case PfKind::WriteBf16: return "write_read_f(bf16 y)";
        default: return "write_read_f(f32 y)";
    }
}

// Outputs of one Class F collapse over T token rows.
struct PfOut {
    std::vector<uint16_t> h;     // residual after the call (write modes: post-write h; read modes: untouched input)
    std::vector<uint16_t> x;     // [T, H]
    std::vector<float>    inj;   // [T, HC] (read + write modes)
    std::vector<float>    rinv;  // [T, 4]
    std::vector<float>    dws;   // [T, LR]
};

[[maybe_unused]] void expect_same_pf(const std::string& tag, const PfOut& a, const PfOut& b, PfKind k) {
    expect_same("p21w3 " + tag + " x", a.x.data(), b.x.data(), std::min(a.x.size(), b.x.size()) * 2u);
    CHECK(a.x.size() == b.x.size());
    expect_same("p21w3 " + tag + " h", a.h.data(), b.h.data(), std::min(a.h.size(), b.h.size()) * 2u);
    expect_same("p21w3 " + tag + " r_inv", a.rinv.data(), b.rinv.data(), std::min(a.rinv.size(), b.rinv.size()) * 4u);
    expect_same("p21w3 " + tag + " d", a.dws.data(), b.dws.data(), std::min(a.dws.size(), b.dws.size()) * 4u);
    if (k != PfKind::Mixer) {
        expect_same("p21w3 " + tag + " inj", a.inj.data(), b.inj.data(), std::min(a.inj.size(), b.inj.size()) * 4u);
        CHECK(a.inj.size() == b.inj.size());
    }
}

} // namespace p21_w3_test

[[maybe_unused]] void test_p21_w3_mhc_p2p_gpu() {
    namespace pt = p21_w3_test;
    namespace kp = ::magneto::k_p2p;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    using pt::PfKind;
    using pt::PfOut;
    std::printf("[p21-w3] mHC DOWN_OCC_P21 / DEC_OCC_P21 + token-sliced Class F + P2P_PIPE_MHC_P21 (4-chunk SDMA pipe)\n");
    pt::Guard guard;
    Rng       rg(0x21A3C0DEULL);

    // ================================================================================================ KNOBS
    {
        const auto env_off = [](const char* name) {
            const char* e = std::getenv(name);
            return e != nullptr && std::strcmp(e, "0") == 0;
        };
        const auto env_on = [](const char* name) {
            const char* e = std::getenv(name);
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        };
        bool ok = true;
        set_mhc_down_occ_p21_override(0);
        ok = ok && !q4_mhc_down_occ_p21_enabled() && get_mhc_down_occ_p21_override() == 0;
        set_mhc_down_occ_p21_override(7);
        ok = ok && q4_mhc_down_occ_p21_enabled() && get_mhc_down_occ_p21_override() == 1;
        set_mhc_down_occ_p21_override(-1);
        ok = ok && get_mhc_down_occ_p21_override() == -1 &&
             q4_mhc_down_occ_p21_enabled() == !env_off("MAGNETO_Q4_MHC_DOWN_OCC_P21");
        set_mhc_dec_occ_p21_override(0);
        ok = ok && !q4_mhc_dec_occ_p21_enabled() && get_mhc_dec_occ_p21_override() == 0;
        set_mhc_dec_occ_p21_override(1);
        ok = ok && q4_mhc_dec_occ_p21_enabled() && get_mhc_dec_occ_p21_override() == 1;
        set_mhc_dec_occ_p21_override(-1);
        ok = ok && get_mhc_dec_occ_p21_override() == -1 &&
             q4_mhc_dec_occ_p21_enabled() == env_on("MAGNETO_Q4_MHC_DEC_OCC_P21");
        kp::set_p2p_pipe_mhc_p21_override(0);
        ok = ok && !kp::p2p_pipe_mhc_p21_enabled() && kp::get_p2p_pipe_mhc_p21_override() == 0;
        kp::set_p2p_pipe_mhc_p21_override(1);
        ok = ok && kp::p2p_pipe_mhc_p21_enabled() && kp::get_p2p_pipe_mhc_p21_override() == 1;
        kp::set_p2p_pipe_mhc_p21_override(-1);
        ok = ok && kp::get_p2p_pipe_mhc_p21_override() == -1 &&
             kp::p2p_pipe_mhc_p21_enabled() == !env_off("MAGNETO_Q4_P2P_PIPE_MHC_P21");
        CHECK(ok);
        std::printf("  knobs DOWN_OCC_P21 / DEC_OCC_P21 / PIPE_MHC_P21 (override -1 / 0 / 1, getters, default on): %s\n",
                    ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ shared mHC weights
    const auto nw_b = uni_bf16(rg, kN, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, kLR * kN, 3.0 / std::sqrt(static_cast<double>(kN)));
    const auto wu_b = rand_bf16(rg, kN * kLR, 3.0 / std::sqrt(static_cast<double>(kLR)));
    const auto wi_b = rand_bf16(rg, kHC * kN, 3.0 / std::sqrt(static_cast<double>(kN)));
    auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto       dwd_i8 = dalloc(kLR * kN), dwd_s = dalloc(kLR * 4u), dwu_i8 = dalloc(kN * kLR), dwu_s = dalloc(kN * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(kLR), uint32_t(kN)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(kN), uint32_t(kLR)));
    sync();
    const HcWeights hw{dnw.view(),    dwd.view(),    dwu.view(),   dwi.view(),   dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(),  uint32_t(kH), uint32_t(kHC), uint32_t(kLR)};
    HipBlasLtContext& bl = gpu.dev->blaslt();

    // Host input pools (the largest T of every part below): residual h, gains, BF16 / F32 y.
    constexpr uint32_t kPool = 8196u;
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    std::vector<float>          injpool(size_t(kPool) * kHC), yfpool(size_t(kPool) * kH);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);
    const auto rows_u16 = [](const std::vector<uint16_t>& p, size_t per, uint32_t T) {
        return std::vector<uint16_t>(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(size_t(T) * per));
    };
    const auto rows_f32 = [](const std::vector<float>& p, size_t per, uint32_t T) {
        return std::vector<float>(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(size_t(T) * per));
    };

    // Collects the Class F outputs (workspace layout of the unsliced call: r_inv at + 0, d at + align256(T * 16)).
    const auto collect_pf = [&](const DeviceView& hv, const DeviceView& xv, const DeviceView& injv, const DeviceView& wsv,
                                uint32_t T, PfKind k) {
        PfOut          o;
        const uint64_t rb = q4_align256(uint64_t(T) * 4u * sizeof(float));
        o.h               = dl<uint16_t>(hv, size_t(T) * kN);
        o.x               = dl<uint16_t>(xv, size_t(T) * kH);
        if (k != PfKind::Mixer) o.inj = dl<float>(injv, size_t(T) * kHC);
        o.rinv = dl<float>(wsv.slice(0, uint64_t(T) * 16u), size_t(T) * 4u);
        o.dws  = dl<float>(wsv.slice(rb, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        return o;
    };

    // Device buffers of one Class F call over T rows with `guard` extra rows before AND after every per-token buffer (guard rows
    // and poisoned outputs are memset to a pattern first; the inputs are uploaded into the middle).
    struct PfBufs {
        DeviceBuffer h, x, inj, y, ws;
        uint32_t     T = 0, g = 0;
        uint64_t     yeb = 4u;
        DeviceView hv() const { return h.view(uint64_t(g) * kN * 2u, uint64_t(T) * kN * 2u); }
        DeviceView xv() const { return x.view(uint64_t(g) * kH * 2u, uint64_t(T) * kH * 2u); }
        DeviceView injv() const { return inj.view(uint64_t(g) * kHC * 4u, uint64_t(T) * kHC * 4u); }
        DeviceView yv() const { return y.view(uint64_t(g) * kH * yeb, uint64_t(T) * kH * yeb); }
        DeviceView wsv() const { return ws.view(); }
    };
    constexpr uint8_t kGuardPat = 0x5Au;
    const auto make_bufs = [&](uint32_t T, uint32_t g, PfKind k) {
        PfBufs b;
        b.T   = T;
        b.g   = g;
        b.yeb = (k == PfKind::WriteBf16) ? 2u : 4u;
        const uint32_t rows = T + 2u * g;
        b.h   = dalloc(uint64_t(rows) * kN * 2u, false);
        b.x   = dalloc(uint64_t(rows) * kH * 2u, false);
        b.inj = dalloc(uint64_t(rows) * kHC * 4u, false);
        b.y   = dalloc(uint64_t(rows) * kH * b.yeb, false);
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        b.ws               = dalloc(wsb, false);
        CHECK_OK(gpu.st->memset_async(b.h.view(), kGuardPat, uint64_t(rows) * kN * 2u));
        CHECK_OK(gpu.st->memset_async(b.x.view(), 0xFFu, uint64_t(rows) * kH * 2u));
        CHECK_OK(gpu.st->memset_async(b.inj.view(), kGuardPat, uint64_t(rows) * kHC * 4u));
        CHECK_OK(gpu.st->memset_async(b.y.view(), kGuardPat, uint64_t(rows) * kH * b.yeb));
        CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xFFu, wsb));
        sync();
        upload_bytes(b.hv(), hpool.data(), uint64_t(T) * kN * 2u);
        upload_bytes(b.injv(), injpool.data(), uint64_t(T) * kHC * 4u);
        if (k == PfKind::WriteBf16) upload_bytes(b.yv(), ybpool.data(), uint64_t(T) * kH * 2u);
        if (k == PfKind::WriteF32) upload_bytes(b.yv(), yfpool.data(), uint64_t(T) * kH * 4u);
        return b;
    };
    // Guard rows (g before and g after) of h / x / inj untouched.
    const auto guards_ok = [&](const PfBufs& b) {
        if (b.g == 0u) return true;
        const uint64_t gh = uint64_t(b.g) * kN * 2u, gx = uint64_t(b.g) * kH * 2u, gi = uint64_t(b.g) * kHC * 4u;
        const uint64_t th = uint64_t(b.T) * kN * 2u, tx = uint64_t(b.T) * kH * 2u, ti = uint64_t(b.T) * kHC * 4u;
        bool ok = pt::all_bytes(dl<uint8_t>(b.h.view(0, gh), gh), kGuardPat) &&
                  pt::all_bytes(dl<uint8_t>(b.h.view(gh + th, gh), gh), kGuardPat);
        ok = ok && pt::all_bytes(dl<uint8_t>(b.x.view(0, gx), gx), 0xFFu) &&
             pt::all_bytes(dl<uint8_t>(b.x.view(gx + tx, gx), gx), 0xFFu);
        ok = ok && pt::all_bytes(dl<uint8_t>(b.inj.view(0, gi), gi), kGuardPat) &&
             pt::all_bytes(dl<uint8_t>(b.inj.view(gi + ti, gi), gi), kGuardPat);
        return ok;
    };
    // One unsliced Class F call of kind k on `b` (enqueue only).
    const auto enqueue_full = [&](const PfBufs& b, PfKind k) {
        switch (k) {
            case PfKind::ReadInj:
                CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, b.hv(), b.xv(), b.injv(), b.wsv(), b.T, kQ4RmsEps));
                break;
            case PfKind::Mixer: CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, b.hv(), b.xv(), b.wsv(), b.T, kQ4RmsEps)); break;
            case PfKind::WriteBf16:
                CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, b.hv(), b.yv(), Q4DType::BF16, b.injv(), b.xv(), b.wsv(), b.T,
                                                kQ4RmsEps));
                break;
            default:
                CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), b.T,
                                                kQ4RmsEps));
                break;
        }
    };
    // One token slice [off, off + cnt) of kind k on the full-T buffers `b` (enqueue only).
    const auto slice_call = [&](const PfBufs& b, PfKind k, uint32_t off, uint32_t cnt) -> Status {
        switch (k) {
            case PfKind::ReadInj: {
                const DeviceView inj = b.injv();
                return launch_hc_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.xv(), &inj, b.wsv(), b.T, off, cnt, kQ4RmsEps);
            }
            case PfKind::Mixer:
                return launch_hc_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.xv(), nullptr, b.wsv(), b.T, off, cnt, kQ4RmsEps);
            case PfKind::WriteBf16:
                return launch_hc_write_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.yv(), Q4DType::BF16, b.injv(), b.xv(), b.wsv(), b.T,
                                                         off, cnt, kQ4RmsEps);
            default:
                return launch_hc_write_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), b.T,
                                                         off, cnt, kQ4RmsEps);
        }
    };

    // ================================================================================================ DOWN: DOWN_OCC_P21 parity
    {
        pt::pin_prefill(1);
        for (const uint32_t T : {65u, 256u, 2048u, 2049u, 2111u}) {
            for (const PfKind k : {PfKind::ReadInj, PfKind::Mixer, PfKind::WriteBf16, PfKind::WriteF32}) {
                if (k == PfKind::WriteBf16 && T != 65u && T != 2049u) continue;  // BF16 y: one small + one tail BM = 64 shape
                PfOut out[2];
                for (const int p21 : {0, 1}) {
                    set_mhc_down_occ_p21_override(p21);
                    PfBufs b = make_bufs(T, 0u, k);
                    qwen4_hc_reset_w16_launches_for_test();
                    reset_mhc_down_occ_p21_launches();
                    enqueue_full(b, k);
                    sync();
                    const uint64_t want_p21 = (p21 != 0 && T >= 2048u) ? 1u : 0u;
                    const uint64_t got_w16  = qwen4_hc_prefill_i8_w16_launches_for_test();
                    const uint64_t got_p21  = get_mhc_down_occ_p21_launches();
                    if (got_w16 != 1u || got_p21 != want_p21) {
                        std::fprintf(stderr, "  FAIL p21w3 down counters %s T=%u p21=%d: w16 %llu (want 1) p21 %llu (want %llu)\n",
                                     pt::pf_name(k), T, p21, static_cast<unsigned long long>(got_w16),
                                     static_cast<unsigned long long>(got_p21), static_cast<unsigned long long>(want_p21));
                    }
                    CHECK(got_w16 == 1u && got_p21 == want_p21);
                    out[p21] = collect_pf(b.hv(), b.xv(), b.injv(), b.wsv(), T, k);
                }
                pt::expect_same_pf(std::string("DOWN_OCC_P21=1 vs 0 ") + pt::pf_name(k) + " T=" + std::to_string(T), out[1], out[0],
                                   k);
            }
        }
        // HipGraph: write_read_f (F32 y, the TP=2 consumer) at T = 2048 with the knob on, captured once, replayed twice with fresh h.
        {
            const uint32_t T = 2048u;
            set_mhc_down_occ_p21_override(1);
            PfBufs eb = make_bufs(T, 0u, PfKind::WriteF32);
            enqueue_full(eb, PfKind::WriteF32);
            sync();
            const PfOut eager = collect_pf(eb.hv(), eb.xv(), eb.injv(), eb.wsv(), T, PfKind::WriteF32);
            PfBufs      gb    = make_bufs(T, 0u, PfKind::WriteF32);
            reset_mhc_down_occ_p21_launches();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            enqueue_full(gb, PfKind::WriteF32);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(get_mhc_down_occ_p21_launches() == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    upload_bytes(gb.hv(), hpool.data(), uint64_t(T) * kN * 2u);
                    upload_bytes(gb.injv(), injpool.data(), uint64_t(T) * kHC * 4u);
                    CHECK_OK(gpu.st->memset_async(gb.xv(), 0xFFu, uint64_t(T) * kH * 2u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const PfOut g = collect_pf(gb.hv(), gb.xv(), gb.injv(), gb.wsv(), T, PfKind::WriteF32);
                    pt::expect_same_pf("DOWN_OCC_P21 graph replay " + std::to_string(rep) + " vs eager T=2048", g, eager,
                                       PfKind::WriteF32);
                }
            }
            CHECK(get_mhc_down_occ_p21_launches() == 1u);  // replays never count
        }
        set_mhc_down_occ_p21_override(-1);
    }

    // ================================================================================================ SLICE: token-sliced Class F
    {
        pt::pin_prefill(1);
        constexpr uint32_t kG = 2u;  // guard rows before / after
        for (const uint32_t T : {1028u, 2048u, 2112u}) {
            for (const PfKind k : {PfKind::WriteF32, PfKind::WriteBf16, PfKind::ReadInj, PfKind::Mixer}) {
                if (k == PfKind::WriteBf16 && T != 1028u) continue;
                if (k == PfKind::Mixer && T == 2112u) continue;
                const std::string tg = std::string(pt::pf_name(k)) + " T=" + std::to_string(T);
                // reference: ONE unsliced call
                PfBufs rb = make_bufs(T, kG, k);
                enqueue_full(rb, k);
                sync();
                const PfOut ref = collect_pf(rb.hv(), rb.xv(), rb.injv(), rb.wsv(), T, k);
                CHECK(guards_ok(rb));
                const uint32_t q4 = T / 4u;
                const std::vector<std::vector<std::pair<uint32_t, uint32_t>>> splits = {
                    {{0u, q4}, {q4, q4}, {2u * q4, q4}, {3u * q4, T - 3u * q4}},       // in order
                    {{3u * q4, T - 3u * q4}, {2u * q4, q4}, {q4, q4}, {0u, q4}},       // reversed
                    {{0u, 1u}, {1u, T / 2u - 1u}, {T / 2u, T - T / 2u}},               // uneven (1-token slice + tails)
                };
                for (size_t si = 0; si < splits.size(); ++si) {
                    PfBufs sb = make_bufs(T, kG, k);
                    reset_mhc_tokens_p21_launches();
                    for (const auto& s : splits[si]) {
                        const bool wr = (k == PfKind::WriteF32) || (k == PfKind::WriteBf16);
                        if (wr) {
                            const Q4DType yt = (k == PfKind::WriteBf16) ? Q4DType::BF16 : Q4DType::F32;
                            CHECK(hc_write_read_f_tokens_p21_supported(hw, sb.hv(), sb.yv(), yt, sb.injv(), sb.xv(), sb.wsv(), T,
                                                                       s.first, s.second));
                        } else {
                            const DeviceView inj = sb.injv();
                            CHECK(hc_read_f_tokens_p21_supported(hw, sb.hv(), sb.xv(), k == PfKind::ReadInj ? &inj : nullptr,
                                                                 sb.wsv(), T, s.first, s.second));
                        }
                        CHECK_OK(slice_call(sb, k, s.first, s.second));
                    }
                    sync();
                    CHECK(get_mhc_tokens_p21_launches() == splits[si].size());
                    const PfOut got = collect_pf(sb.hv(), sb.xv(), sb.injv(), sb.wsv(), T, k);
                    pt::expect_same_pf("SLICE split " + std::to_string(si) + " vs unsliced " + tg, got, ref, k);
                    const bool g_ok = guards_ok(sb);
                    if (!g_ok) std::fprintf(stderr, "  FAIL p21w3 slice guard rows touched (%s split %zu)\n", tg.c_str(), si);
                    CHECK(g_ok);
                }
            }
        }
        // HipGraph: the 4-slice write_read_f (F32 y) sequence at T = 2048, captured once, replayed with fresh inputs == eager.
        {
            const uint32_t T  = 2048u;
            const uint32_t q4 = T / 4u;
            PfBufs         eb = make_bufs(T, kG, PfKind::WriteF32);
            enqueue_full(eb, PfKind::WriteF32);
            sync();
            const PfOut eager = collect_pf(eb.hv(), eb.xv(), eb.injv(), eb.wsv(), T, PfKind::WriteF32);
            PfBufs      gb    = make_bufs(T, kG, PfKind::WriteF32);
            reset_mhc_tokens_p21_launches();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            for (uint32_t q = 0u; q < 4u; ++q) CHECK_OK(slice_call(gb, PfKind::WriteF32, q * q4, q4));
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(get_mhc_tokens_p21_launches() == 4u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    upload_bytes(gb.hv(), hpool.data(), uint64_t(T) * kN * 2u);
                    upload_bytes(gb.injv(), injpool.data(), uint64_t(T) * kHC * 4u);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const PfOut g = collect_pf(gb.hv(), gb.xv(), gb.injv(), gb.wsv(), T, PfKind::WriteF32);
                    pt::expect_same_pf("SLICE graph replay " + std::to_string(rep) + " vs unsliced eager T=2048", g, eager,
                                       PfKind::WriteF32);
                    CHECK(guards_ok(gb));
                }
            }
            CHECK(get_mhc_tokens_p21_launches() == 4u);
        }
        // Predicate negatives: nothing is enqueued, the call returns an error.
        {
            const uint32_t T = 1028u;
            PfBufs         b = make_bufs(T, 0u, PfKind::WriteF32);
            reset_mhc_tokens_p21_launches();
            bool ok = true;
            ok      = ok && hc_write_read_f_tokens_p21_supported(hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), T, 0u, T);
            ok = ok && !hc_write_read_f_tokens_p21_supported(hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), T, 0u, 0u);
            ok = ok && !hc_write_read_f_tokens_p21_supported(hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), T, T - 1u,
                                                             2u);
            ok = ok && !hc_write_read_f_tokens_p21_supported(hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), T, T, 1u);
            ok = ok && !hc_write_read_f_tokens_p21_supported(hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(),
                                                             b.wsv().slice(0, 4096u), T, 0u, 4u);
            const DeviceView inj = b.injv();
            ok = ok && hc_read_f_tokens_p21_supported(hw, b.hv(), b.xv(), &inj, b.wsv(), T, 4u, 8u);
            ok = ok && !hc_read_f_tokens_p21_supported(hw, b.hv(), b.xv(), &inj, b.wsv(), T, 1020u, 9u);
            qwen4_hc_set_prefill_i8_w16_override_for_test(0);  // the unsliced call would take the FP16 kernels: not slice-exact
            ok = ok && !hc_write_read_f_tokens_p21_supported(hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), T, 0u, 4u);
            ok = ok && !hc_read_f_tokens_p21_supported(hw, b.hv(), b.xv(), &inj, b.wsv(), T, 0u, 4u);
            ok = ok && !launch_hc_write_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.yv(), Q4DType::F32, b.injv(), b.xv(), b.wsv(), T,
                                                          0u, 4u, kQ4RmsEps)
                            .ok();
            qwen4_hc_set_prefill_i8_w16_override_for_test(1);
            ok = ok && !launch_hc_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.xv(), &inj, b.wsv(), T, T - 2u, 4u, kQ4RmsEps).ok();
            ok = ok && launch_hc_read_f_tokens_p21(*gpu.st, hw, b.hv(), b.xv(), &inj, b.wsv(), T, 5u, 0u, kQ4RmsEps).ok();  // no-op
            sync();
            ok = ok && get_mhc_tokens_p21_launches() == 0u;
            CHECK(ok);
            std::printf("  slice predicate / rejection table: %s\n", ok ? "PASS" : "FAIL");
        }
    }

    // ================================================================================================ DEC: DEC_OCC_P21 parity
    {
        pt::pin_decode();
        // Down weights scaled 1 / sqrt(N) (pre-activation std ~ 0.3) as in the P17 / P20 decode tests.
        const auto wd2_b = rand_bf16(rg, kLR * kN, 1.0 / std::sqrt(static_cast<double>(kN)));
        auto       dwd2 = dup(wd2_b), dwd2_i8 = dalloc(kLR * kN), dwd2_s = dalloc(kLR * 4u);
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd2.view(), dwd2_i8.view(), dwd2_s.view(), uint32_t(kLR), uint32_t(kN)));
        sync();
        const HcWeights hx{dnw.view(),    dwd2.view(),   dwu.view(),   dwi.view(),   dwd2_i8.view(), dwd2_s.view(),
                           dwu_i8.view(), dwu_s.view(),  uint32_t(kH), uint32_t(kHC), uint32_t(kLR)};

        struct DecOut {
            std::vector<uint16_t> x, xm, hw_b, xw_b, hw_f, xw_f;
            std::vector<float>    inj, hn, dws, injw_b, injw_f;
        };
        // read + mixer + write_read (BF16 y) + write_read (F32 y) over pool rows [r0, r0 + T) with DEC_OCC_P21 = p21.
        const auto run_dec = [&](uint32_t r0, uint32_t T, int p21) {
            DecOut         o;
            const auto     hrows = std::vector<uint16_t>(hpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kN),
                                                         hpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kN));
            const auto     irows = std::vector<float>(injpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kHC),
                                                      injpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kHC));
            auto           dh = dup(hrows), dx = dalloc(size_t(T) * kH * 2u), dxm = dalloc(size_t(T) * kH * 2u);
            auto           dinj = dalloc(size_t(T) * kHC * 4u);
            const uint64_t wsb  = hc_write_read_workspace_bytes(T);
            auto           ws   = dalloc(wsb);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
            CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFFu, uint64_t(T) * kH * 2u));
            CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kHC * 4u));
            set_mhc_dec_occ_p21_override(p21);
            CHECK_OK(launch_hc_read(*gpu.st, hx, dh.view(), dx.view(), dinj.view(), ws.view(), T));
            sync();
            const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
            o.hn                    = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
            o.dws                   = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
            o.x                     = dl<uint16_t>(dx.view(), size_t(T) * kH);
            o.inj                   = dl<float>(dinj.view(), size_t(T) * kHC);
            CHECK_OK(launch_hc_mixer(*gpu.st, hx, dh.view(), dxm.view(), ws.view(), T));
            sync();
            o.xm = dl<uint16_t>(dxm.view(), size_t(T) * kH);
            for (const bool bf : {true, false}) {
                auto dh2 = dup(hrows), di2 = dup(irows), dx2 = dalloc(size_t(T) * kH * 2u);
                auto dyb = dup(std::vector<uint16_t>(ybpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kH),
                                                     ybpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kH)));
                auto dyf = dup(std::vector<float>(yfpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kH),
                                                  yfpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kH)));
                CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh2.view(), bf ? dyb.view() : dyf.view(),
                                              bf ? Q4DType::BF16 : Q4DType::F32, di2.view(), dx2.view(), ws.view(), T));
                sync();
                (bf ? o.hw_b : o.hw_f)     = dl<uint16_t>(dh2.view(), size_t(T) * kN);
                (bf ? o.xw_b : o.xw_f)     = dl<uint16_t>(dx2.view(), size_t(T) * kH);
                (bf ? o.injw_b : o.injw_f) = dl<float>(di2.view(), size_t(T) * kHC);
            }
            return o;
        };
        const auto same_dec = [&](const std::string& tag, const DecOut& a, const DecOut& b) {
            const bool ok = pt::same_bytes(a.x, b.x) && pt::same_bytes(a.xm, b.xm) && pt::same_bytes(a.inj, b.inj) &&
                            pt::same_bytes(a.hn, b.hn) && pt::same_bytes(a.dws, b.dws) && pt::same_bytes(a.hw_b, b.hw_b) &&
                            pt::same_bytes(a.xw_b, b.xw_b) && pt::same_bytes(a.injw_b, b.injw_b) &&
                            pt::same_bytes(a.hw_f, b.hw_f) && pt::same_bytes(a.xw_f, b.xw_f) &&
                            pt::same_bytes(a.injw_f, b.injw_f);
            if (!ok) std::fprintf(stderr, "  FAIL p21w3 %s: decode outputs differ\n", tag.c_str());
            CHECK(ok);
            return ok;
        };
        bool all_ok = true;
        for (uint32_t T = 1u; T <= 16u; ++T) {
            reset_mhc_dec_occ_p21_launches();
            q4_hc_p18_reset_launches_for_test();
            const DecOut off = run_dec(0u, T, 0);
            const uint64_t p18_off = q4_hc_down_p18_launches_for_test();
            CHECK(get_mhc_dec_occ_p21_down_launches() == 0u && get_mhc_dec_occ_p21_up_launches() == 0u);
            reset_mhc_dec_occ_p21_launches();
            q4_hc_p18_reset_launches_for_test();
            const DecOut on = run_dec(0u, T, 1);
            const uint64_t want_dn = (T >= 5u && T <= 8u) ? 4u : 0u;
            const uint64_t want_up = (T >= 5u) ? 4u : 0u;
            const uint64_t got_dn  = get_mhc_dec_occ_p21_down_launches();
            const uint64_t got_up  = get_mhc_dec_occ_p21_up_launches();
            if (got_dn != want_dn || got_up != want_up || q4_hc_down_p18_launches_for_test() != p18_off) {
                std::fprintf(stderr, "  FAIL p21w3 dec counters T=%u: p21 down %llu (want %llu) up %llu (want %llu) p18 %llu (off %llu)\n",
                             T, static_cast<unsigned long long>(got_dn), static_cast<unsigned long long>(want_dn),
                             static_cast<unsigned long long>(got_up), static_cast<unsigned long long>(want_up),
                             static_cast<unsigned long long>(q4_hc_down_p18_launches_for_test()),
                             static_cast<unsigned long long>(p18_off));
                all_ok = false;
            }
            CHECK(got_dn == want_dn && got_up == want_up && q4_hc_down_p18_launches_for_test() == p18_off);
            all_ok = same_dec("DEC_OCC_P21=1 vs 0 T=" + std::to_string(T), on, off) && all_ok;
        }
        // rows_exact with the knob on: every row of a T = 5 / 8 / 13 read == that row launched alone.
        for (const uint32_t T : {5u, 8u, 13u}) {
            const DecOut full = run_dec(3u, T, 1);
            for (uint32_t r = 0u; r < T; ++r) {
                const DecOut one = run_dec(3u + r, 1u, 1);
                const bool   ok  = std::memcmp(one.x.data(), full.x.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.xm.data(), full.xm.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.inj.data(), full.inj.data() + size_t(r) * kHC, kHC * 4u) == 0 &&
                                std::memcmp(one.dws.data(), full.dws.data() + size_t(r) * kLR, kLR * 4u) == 0 &&
                                std::memcmp(one.xw_f.data(), full.xw_f.data() + size_t(r) * kH, kH * 2u) == 0;
                if (!ok) std::fprintf(stderr, "  FAIL p21w3 rows_exact T=%u row %u != T=1 launch\n", T, r);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        // HipGraph: write_read (F32 y) T = 8 with the knob on, captured once, 2 replays with fresh h / inj == eager.
        {
            const uint32_t T     = 8u;
            const auto     hrows = rows_u16(hpool, kN, T);
            const auto     irows = rows_f32(injpool, kHC, T);
            const auto     yrows = rows_f32(yfpool, kH, T);
            const DecOut   eager = run_dec(0u, T, 1);
            set_mhc_dec_occ_p21_override(1);
            auto           dh = dup(hrows), di = dup(irows), dy = dup(yrows), dx = dalloc(size_t(T) * kH * 2u);
            const uint64_t wsb = hc_write_read_workspace_bytes(T);
            auto           ws  = dalloc(wsb);
            reset_mhc_dec_occ_p21_launches();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(get_mhc_dec_occ_p21_down_launches() == 1u && get_mhc_dec_occ_p21_up_launches() == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    upload_bytes(dh.view(), hrows.data(), hrows.size() * 2u);
                    upload_bytes(di.view(), irows.data(), irows.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
                    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto hg = dl<uint16_t>(dh.view(), size_t(T) * kN);
                    const auto xg = dl<uint16_t>(dx.view(), size_t(T) * kH);
                    const auto ig = dl<float>(di.view(), size_t(T) * kHC);
                    const std::string rt = " replay " + std::to_string(rep);
                    pt::expect_same("p21w3 DEC graph write_read h" + rt, hg.data(), eager.hw_f.data(), hg.size() * 2u);
                    pt::expect_same("p21w3 DEC graph write_read x" + rt, xg.data(), eager.xw_f.data(), xg.size() * 2u);
                    pt::expect_same("p21w3 DEC graph write_read inj" + rt, ig.data(), eager.injw_f.data(), ig.size() * 4u);
                }
            }
            CHECK(get_mhc_dec_occ_p21_down_launches() == 1u && get_mhc_dec_occ_p21_up_launches() == 1u);
        }
        set_mhc_dec_occ_p21_override(-1);
        std::printf("  DEC_OCC_P21 parity T = 1..16 + rows_exact + counters: %s\n", all_ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ PIPE: P2P_PIPE_MHC_P21
    {
        pt::pin_prefill(1);
        // The bulk buffers + pipe events are allocated by p2p_allreduce_create only while the requested prefill mode is >= 2.
        kp::p2p_set_prefill_mode_override_for_test(3);
        kp::p2p_set_defer_prefill_w15_override_for_test(1);
        kp::set_p2p_pipe_mhc_p21_override(1);
        constexpr uint32_t PTmax = 8196u;
        const uint32_t     PH    = uint32_t(kH);
        std::printf("  pipe: 2-GPU pipelined P2P not available in this single-device harness -> loopback ranks 0 / 1 only (SKIP 2-GPU)\n");
        for (const int rank : {0, 1}) {
            kp::P2PAllReduceState st;
            CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, rank, uint64_t(PTmax) * PH * 4u, 8u, &st));
            st.spin_limit = 4000000u;
            CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            CHECK(st.bulk_connected);
            if (!st.pipe_connected) {
                std::printf("  pipe rank %d: state has no symmetric pipe (copy stream / events) -> SKIP\n", rank);
                continue;
            }
            const auto err_word = [&]() {
                uint32_t e = 0u;
                CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &e));
                return e;
            };
            const std::string rk = " rank=" + std::to_string(rank);

            // ---- predicate table ----
            {
                bool ok = kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8192u, PH, true) &&
                          kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8196u, PH, true);
                ok = ok && !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8188u, PH, true) &&  // T < kP2PPipeMhcMinTokens
                     !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8194u, PH, true) &&        // T % 4 != 0
                     !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 4096u, PH, true) &&
                     !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 2048u, PH, true) &&
                     !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 512u, PH, true) &&
                     !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8192u, PH + 32u, true) &&  // hidden % 64 != 0
                     !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8192u, PH, false);         // F32 wire
                if (st.copy_stream != nullptr) ok = ok && !kp::p2p_bulk_i8_pipe_supported(*st.copy_stream, st, 8192u, PH, true);
                kp::set_p2p_pipe_mhc_p21_override(0);
                ok = ok && !kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8192u, PH, true);
                kp::set_p2p_pipe_mhc_p21_override(1);
                {
                    auto                          scratch = dalloc(256u);
                    std::unique_ptr<HipGraphExec> gexec;
                    CHECK_OK(gpu.st->begin_capture());
                    const bool cap_ok = kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, 8192u, PH, true);
                    CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
                    CHECK_OK(gpu.st->end_capture(&gexec));
                    ok = ok && !cap_ok;
                }
                CHECK(ok);
                std::printf("  pipe predicate table%s: %s\n", rk.c_str(), ok ? "PASS" : "FAIL");
            }

            // Input partial of T tokens (special 64-element groups: all-zero, subnormal; `with_nan` adds a NaN group: y only).
            const auto make_in = [&](uint32_t T, bool with_nan) {
                std::vector<float> v(size_t(T) * PH);
                for (float& f : v) f = static_cast<float>(rg.gauss() * 1.5);
                v[0] = -0.0f;
                for (size_t i = 64; i < 128; ++i) v[i] = 0.0f;
                v[v.size() - 1u] = 1e-40f;
                if (with_nan) v[v.size() / 2u] = std::numeric_limits<float>::quiet_NaN();
                return v;
            };
            // y_out buffer with 256 B guards before / after.
            constexpr uint64_t kYG = 256u;
            const auto y_alloc = [&](uint64_t bytes) {
                auto b = dalloc(bytes + 2u * kYG, false);
                CHECK_OK(gpu.st->memset_async(b.view(), 0xA5u, bytes + 2u * kYG));
                return b;
            };
            const auto y_guards_ok = [&](const DeviceBuffer& b, uint64_t bytes) {
                return pt::all_bytes(dl<uint8_t>(b.view(0, kYG), kYG), 0xA5u) &&
                       pt::all_bytes(dl<uint8_t>(b.view(kYG + bytes, kYG), kYG), 0xA5u);
            };

            // ---- pipe + sliced mHC == bulk_i8_out + unsliced mHC ----
            for (const uint32_t T : {8192u}) {
                for (const bool rnd : {false, true}) {
                    const std::string  tg  = rk + " T=" + std::to_string(T) + (rnd ? " bf16 y" : " f32 y");
                    const PfKind       k   = rnd ? PfKind::WriteBf16 : PfKind::WriteF32;
                    const Q4DType      yt  = rnd ? Q4DType::BF16 : Q4DType::F32;
                    const uint64_t     yb  = uint64_t(T) * PH * (rnd ? 2u : 4u);
                    const auto         xin = make_in(T, false);
                    auto               din = dup(xin);
                    // reference
                    PfBufs rb = make_bufs(T, 0u, k);
                    auto   dyr = y_alloc(yb);
                    kp::P2PAllReduceBulkOutArgs oa;
                    oa.input      = din.view();
                    oa.y_out      = dyr.view(kYG, yb);
                    oa.num_tokens = T;
                    oa.hidden     = PH;
                    oa.round_bf16 = rnd;
                    CHECK_OK(kp::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
                    CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, rb.hv(), oa.y_out, yt, rb.injv(), rb.xv(), rb.wsv(), T,
                                                    kQ4RmsEps));
                    sync();
                    CHECK(err_word() == 0u);
                    const auto  y_ref = dl<uint8_t>(oa.y_out, yb);
                    const PfOut ref   = collect_pf(rb.hv(), rb.xv(), rb.injv(), rb.wsv(), T, k);
                    // pipelined
                    PfBufs pb  = make_bufs(T, 0u, k);
                    auto   dyp = y_alloc(yb);
                    kp::P2PAllReduceBulkOutArgs pa = oa;
                    pa.y_out                       = dyp.view(kYG, yb);
                    kp::reset_p2p_pipe_mhc_p21_launches();
                    reset_mhc_tokens_p21_launches();
                    uint32_t   bodies = 0u, covered = 0u;
                    const auto body   = [&](uint32_t q, uint32_t off, uint32_t cnt) -> Status {
                        CHECK(q == bodies && off == covered);
                        ++bodies;
                        covered += cnt;
                        return launch_hc_write_read_f_tokens_p21(*gpu.st, hw, pb.hv(), pa.y_out, yt, pb.injv(), pb.xv(), pb.wsv(),
                                                                 T, off, cnt, kQ4RmsEps);
                    };
                    CHECK_OK(kp::launch_p2p_bulk_i8_out_pipe(*gpu.st, st, pa, body));
                    sync();
                    CHECK(err_word() == 0u);
                    CHECK(bodies == kp::kP2PPipeMhcChunks && covered == T);
                    CHECK(kp::get_p2p_pipe_mhc_p21_launches() == 1u && get_mhc_tokens_p21_launches() == kp::kP2PPipeMhcChunks);
                    const auto y_pip = dl<uint8_t>(pa.y_out, yb);
                    pt::expect_same("p21w3 PIPE y_out vs bulk_i8_out" + tg, y_pip.data(), y_ref.data(), yb);
                    const PfOut got = collect_pf(pb.hv(), pb.xv(), pb.injv(), pb.wsv(), T, k);
                    pt::expect_same_pf("PIPE + sliced mHC vs bulk_i8_out + mHC" + tg, got, ref, k);
                    CHECK(y_guards_ok(dyp, yb));
                    // F32 in place (y_out == input, the graph's yp aliasing): y only.
                    if (!rnd) {
                        auto                        dio = dup(xin);
                        kp::P2PAllReduceBulkOutArgs ia  = oa;
                        ia.input                        = dio.view();
                        ia.y_out                        = dio.view();
                        CHECK_OK(kp::launch_p2p_bulk_i8_out_pipe(*gpu.st, st, ia,
                                                                 [](uint32_t, uint32_t, uint32_t) { return Status::Ok(); }));
                        sync();
                        CHECK(err_word() == 0u);
                        const auto yi = dl<uint8_t>(dio.view(), yb);
                        pt::expect_same("p21w3 PIPE in-place y vs bulk_i8_out" + tg, yi.data(), y_ref.data(), yb);
                    }
                }
            }

            // ---- step API + NaN / zero / subnormal groups (y only), T = 8196 (chunks of 2049 tokens) ----
            {
                const uint32_t T   = 8196u;
                const uint64_t yb  = uint64_t(T) * PH * 4u;
                const auto     xin = make_in(T, true);
                auto           din = dup(xin);
                auto           dyr = y_alloc(yb), dyp = y_alloc(yb);
                kp::P2PAllReduceBulkOutArgs oa;
                oa.input      = din.view();
                oa.y_out      = dyr.view(kYG, yb);
                oa.num_tokens = T;
                oa.hidden     = PH;
                oa.round_bf16 = false;
                CHECK_OK(kp::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
                sync();
                const auto y_ref = dl<uint8_t>(oa.y_out, yb);
                kp::P2PAllReduceBulkOutArgs pa = oa;
                pa.y_out                       = dyp.view(kYG, yb);
                kp::P2PBulkPipeHandle h;
                CHECK_OK(kp::launch_p2p_bulk_i8_pipe_prepare(*gpu.st, st, pa, &h));
                CHECK(h.active && h.chunks == kp::kP2PPipeMhcChunks && h.tok_cnt[0] == T / 4u && h.tok_off[3] == 3u * (T / 4u));
                CHECK(!kp::launch_p2p_bulk_i8_pipe_chunk_reduce(*gpu.st, st, h, 1u).ok());  // out of order: rejected, nothing enqueued
                CHECK_OK(kp::launch_p2p_bulk_i8_pipe_chunk_reduce(*gpu.st, st, h, 0u));
                CHECK_OK(kp::launch_p2p_bulk_i8_pipe_finish(*gpu.st, st, h));               // reduces chunks 1..3
                CHECK(!h.active && h.next == h.chunks);
                CHECK_OK(kp::launch_p2p_bulk_i8_pipe_finish(*gpu.st, st, h));               // inactive: no-op
                sync();
                CHECK(err_word() == 0u);
                const auto y_pip = dl<uint8_t>(pa.y_out, yb);
                pt::expect_same("p21w3 PIPE step API y (NaN / zero / subnormal groups) T=8196" + rk, y_pip.data(), y_ref.data(), yb);
                CHECK(y_guards_ok(dyp, yb));
                // A rejected prepare (T = 8194) enqueues nothing and leaves the handle inactive.
                kp::P2PAllReduceBulkOutArgs bad_a = pa;
                bad_a.num_tokens                  = 8194u;
                kp::P2PBulkPipeHandle hb;
                CHECK(!kp::launch_p2p_bulk_i8_pipe_prepare(*gpu.st, st, bad_a, &hb).ok());
                CHECK(!hb.active);
            }

            // ---- fallback: T = 2048 / 4096 / 8188 / 8194 run bulk_i8_out + ONE body over [0, T) (same values, no pipe launch) ----
            for (const uint32_t T : {2048u, 4096u, 8188u, 8194u}) {
                const uint64_t yb  = uint64_t(T) * PH * 4u;
                const auto     xin = make_in(T, false);
                auto           din = dup(xin);
                PfBufs         rb  = make_bufs(T, 0u, PfKind::WriteF32);
                auto           dyr = y_alloc(yb);
                kp::P2PAllReduceBulkOutArgs oa;
                oa.input      = din.view();
                oa.y_out      = dyr.view(kYG, yb);
                oa.num_tokens = T;
                oa.hidden     = PH;
                oa.round_bf16 = false;
                CHECK_OK(kp::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
                CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, rb.hv(), oa.y_out, Q4DType::F32, rb.injv(), rb.xv(), rb.wsv(), T,
                                                kQ4RmsEps));
                sync();
                const auto  y_ref = dl<uint8_t>(oa.y_out, yb);
                const PfOut ref   = collect_pf(rb.hv(), rb.xv(), rb.injv(), rb.wsv(), T, PfKind::WriteF32);
                PfBufs      pb    = make_bufs(T, 0u, PfKind::WriteF32);
                auto        dyp   = y_alloc(yb);
                kp::P2PAllReduceBulkOutArgs pa = oa;
                pa.y_out                       = dyp.view(kYG, yb);
                kp::reset_p2p_pipe_mhc_p21_launches();
                uint32_t bodies = 0u;
                CHECK_OK(kp::launch_p2p_bulk_i8_out_pipe(*gpu.st, st, pa, [&](uint32_t q, uint32_t off, uint32_t cnt) -> Status {
                    CHECK(q == 0u && off == 0u && cnt == T);
                    ++bodies;
                    return launch_hc_write_read_f(*gpu.st, bl, hw, pb.hv(), pa.y_out, Q4DType::F32, pb.injv(), pb.xv(), pb.wsv(), T,
                                                  kQ4RmsEps);
                }));
                sync();
                CHECK(err_word() == 0u);
                CHECK(bodies == 1u && kp::get_p2p_pipe_mhc_p21_launches() == 0u);
                const auto y_pip = dl<uint8_t>(pa.y_out, yb);
                pt::expect_same("p21w3 PIPE fallback y T=" + std::to_string(T) + rk, y_pip.data(), y_ref.data(), yb);
                const PfOut got = collect_pf(pb.hv(), pb.xv(), pb.injv(), pb.wsv(), T, PfKind::WriteF32);
                pt::expect_same_pf("PIPE fallback mHC T=" + std::to_string(T) + rk, got, ref, PfKind::WriteF32);
            }

            // ---- mixed sequence on ONE live state (no reset): pipe -> bulk_i8_out -> mode-4 hc_write -> pipe -> mode-3 hc_write
            //      -> pipe; every result == its reference, error word 0 (no deadlock, seq / ack invariants intact) ----
            {
                const uint32_t T   = 8192u;
                const uint64_t yb  = uint64_t(T) * PH * 4u;
                const auto     xin = make_in(T, false);
                auto           din = dup(xin);
                auto           dy0 = y_alloc(yb);
                kp::P2PAllReduceBulkOutArgs oa;
                oa.input      = din.view();
                oa.y_out      = dy0.view(kYG, yb);
                oa.num_tokens = T;
                oa.hidden     = PH;
                oa.round_bf16 = false;
                CHECK_OK(kp::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, oa));
                sync();
                const auto y_ref = dl<uint8_t>(oa.y_out, yb);
                // hc_write references: mode 3 and mode 4 produce bit-identical h (the header contract)
                const auto h_init = rand_bf16(rg, size_t(T) * kHC * PH, 1.0);
                std::vector<float> injv(size_t(T) * kHC);
                for (float& v : injv) v = static_cast<float>(0.1 + 1.8 * rg.uni());
                auto dinj = dup(injv);
                const auto hc_write_call = [&](int mode) {
                    kp::p2p_set_prefill_mode_override_for_test(mode);
                    auto                           dh = dup(h_init);
                    kp::P2PAllReduceHcWriteArgs fa;
                    fa.input      = din.view();
                    fa.h          = dh.view();
                    fa.inj        = dinj.view();
                    fa.num_tokens = T;
                    fa.hidden     = PH;
                    fa.hc         = uint32_t(kHC);
                    fa.round_bf16 = false;
                    fa.wire_bf16  = true;
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write(*gpu.st, st, fa));
                    sync();
                    kp::p2p_set_prefill_mode_override_for_test(3);
                    return dl<uint16_t>(dh.view(), size_t(T) * kHC * PH);
                };
                const auto pipe_y = [&]() {
                    auto                        dyp = y_alloc(yb);
                    kp::P2PAllReduceBulkOutArgs pa  = oa;
                    pa.y_out                        = dyp.view(kYG, yb);
                    CHECK_OK(kp::launch_p2p_bulk_i8_out_pipe(*gpu.st, st, pa,
                                                             [](uint32_t, uint32_t, uint32_t) { return Status::Ok(); }));
                    sync();
                    return dl<uint8_t>(pa.y_out, yb);
                };
                const auto plain_y = [&]() {
                    auto                        dyp = y_alloc(yb);
                    kp::P2PAllReduceBulkOutArgs pa  = oa;
                    pa.y_out                        = dyp.view(kYG, yb);
                    CHECK_OK(kp::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, pa));
                    sync();
                    return dl<uint8_t>(pa.y_out, yb);
                };
                const auto h_m3a = hc_write_call(3);
                bool       ok    = pt::same_bytes(pipe_y(), y_ref);
                ok               = pt::same_bytes(plain_y(), y_ref) && ok;
                const auto h_m4  = hc_write_call(4);
                ok               = pt::same_bytes(h_m4, h_m3a) && ok;
                ok               = pt::same_bytes(pipe_y(), y_ref) && ok;
                const auto h_m3b = hc_write_call(3);
                ok               = pt::same_bytes(h_m3b, h_m3a) && ok;
                ok               = pt::same_bytes(pipe_y(), y_ref) && ok;
                ok               = pt::same_bytes(pipe_y(), y_ref) && ok;  // back-to-back pipelined calls
                ok               = (err_word() == 0u) && ok;
                if (!ok) std::fprintf(stderr, "  FAIL p21w3 PIPE mixed sequence%s\n", rk.c_str());
                CHECK(ok);
                std::printf("  pipe mixed sequence (pipe / bulk_i8_out / mode-4 / mode-3 / pipe x3)%s: %s\n", rk.c_str(),
                            ok ? "PASS" : "FAIL");
            }
            CHECK(err_word() == 0u);
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
        }
    }
}
