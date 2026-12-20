// models/qwen4/tests/test_p30_fitq_decode.inc — [p30fd] FITQ P30 Slice B decode property tests (gfx1201).
//
// NOT a standalone TU and #includes nothing: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`
// (after the last `test_p29*.inc`, before `main`). Reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`, `sync`,
// `upload_bytes`, `Rng`, `rand_u32`, `rand_bf16`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`) and headers
// (`fitq_launchers.hpp`, `qwen4_kernels.hpp`). `fitq_p30_decode.hpp` MUST be included at the TOP of
// `test_qwen4_kernels_gpu.cpp` (next to `#include "fitq_launchers.hpp"`), never from here: this file is expanded inside an
// anonymous namespace, so its `magneto::kernels` declarations would nest there and fail to link.
//
// Integration in `test_qwen4_kernels_gpu.cpp`:
//     #include "fitq_p30_decode.hpp"           (top, after `#include "fitq_launchers.hpp"`)
//     #include "test_p30_fitq_decode.inc"      (after `#include "test_p29w6_gqa_mhc.inc"`)
//     test_p30_fitq_decode();                  (in `main`, after the P29 suites)
//
// Coverage (ALL bitwise, every override restored to -1 on exit by `OverrideGuard`):
//   [p30fd-1] `MAGNETO_FITQ_SHARED_P8_FUSE_P30`: fused 2-launch Plain8 shared expert vs the graph's sequential chain
//             (`rotate_quant` -> `dense_a8_simt` gate / up (reused quant) -> `launch_moe_shared_act` -> `rotate_quant(mid)`
//             -> `dense_a8_simt` down -> `launch_moe_shared_scale_add`), `H = 2048`, `Is in {256, 512}`, `T in {1, 4, 8, 16}`,
//             TP=2 (F32, in place over `rt`) and TP=1 (BF16 `y`), in-kernel quant AND pre-quantized `a_i8`; `mid` / `sg` / out;
//             `rows_exact` (per-token `T = 1` == rows of `T = 4, 8, 16`); INT8-WMMA reference (production `T >= 8`) == SIMT;
//             gate OFF => no launch; HipGraph capture + 2 replays == eager.
//   [p30fd-2] `MAGNETO_FITQ_T46_DEC_OPT_P30` MoE: `launch_fitq_moe_w13_t46_p30` / `launch_fitq_moe_w2_t46_combine_p30` vs the
//             legacy `launch_fitq_moe_w13_het_a8_simt` / `launch_fitq_moe_w2_het_a8_simt_combine` (`mid_a8`, `mid_amax`,
//             `mid_suma`, F32 + BF16 combine out), `T in {1, 4, 5, 8}`, `I in {256, 512}`, masks t4+t6 / t4 / t6, with the
//             graph's 640 KiB split-K scratch; mixed all-7 mask => legacy fallback (no P30 launch); HipGraph replays.
//   [p30fd-3] `MAGNETO_FITQ_T46_DEC_OPT_P30` dense: `launch_fitq_dense_p8_r128_dec_p30` vs `rotate_quant + dense_a8_simt`
//             (`y` + the A8 scratch it publishes), `M in {1, 4, 5, 8}`, several `N x K`, F32 + BF16; HipGraph replays.

namespace p30fd {

namespace fk = magneto::kernels;

constexpr uint32_t kH            = 2048u;
constexpr uint64_t kMoeWsBytes   = 5ULL * 8u * 2048u * 4u * 2u; // == qwen4_graph.cpp `kFitqMoeSplitkBytes` (640 KiB)
constexpr uint64_t kDenseSkBytes = 2ULL << 20;                  // == `kFitqDenseSplitkScratchBytes`

constexpr float kUnits[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kCodes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                    FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                    FitqCodeType::T6};

struct OverrideGuard {
    OverrideGuard() = default;
    OverrideGuard(const OverrideGuard&) = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
    ~OverrideGuard() {
        fk::fitq_set_shared_p8_fuse_p30_override_for_test(-1);
        fk::fitq_set_t46_dec_opt_p30_override_for_test(-1);
        fk::fitq_dec_reset_p30_counters_for_test();
    }
};

inline std::vector<uint8_t> rand_u8(Rng& r, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
    return v;
}

inline std::vector<uint32_t> rand_words(Rng& r, size_t n) {
    std::vector<uint32_t> v(n);
    for (auto& w : v) w = rand_u32(r);
    return v;
}

inline std::vector<uint16_t> rand_srow(Rng& r, size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& s : v) s = f2h_pos(lo + (hi - lo) * static_cast<float>(r.uni()));
    return v;
}

inline std::vector<float> rand_f32(Rng& r, size_t n, double scale) {
    std::vector<float> v(n);
    for (auto& f : v) f = static_cast<float>(r.gauss() * scale);
    return v;
}

template <class T>
inline std::vector<T> rows(const std::vector<T>& v, size_t row_elems, uint32_t r0, uint32_t nr) {
    return std::vector<T>(v.begin() + ptrdiff_t(size_t(r0) * row_elems), v.begin() + ptrdiff_t(size_t(r0 + nr) * row_elems));
}

// ==================================================================================================================
// [p30fd-1] Fused Plain8 shared expert
// ==================================================================================================================
struct ShFixture {
    uint32_t     H = 0u, Is = 0u;
    DeviceBuffer gw, uw, gsr, usr, sin_gu, dw, dsr, sin_dn, ginp;
};

inline ShFixture make_sh_fixture(Rng& r, uint32_t H, uint32_t Is) {
    ShFixture F;
    F.H      = H;
    F.Is     = Is;
    F.gw     = dup(rand_u8(r, size_t(Is) * H));
    F.uw     = dup(rand_u8(r, size_t(Is) * H));
    F.gsr    = dup(rand_srow(r, Is, 0.0010f, 0.0040f));
    F.usr    = dup(rand_srow(r, Is, 0.0010f, 0.0040f));
    F.sin_gu = dup(rand_words(r, H / 32u));
    F.dw     = dup(rand_u8(r, size_t(H) * Is));
    F.dsr    = dup(rand_srow(r, H, 0.0010f, 0.0040f));
    F.sin_dn = dup(rand_words(r, Is / 32u));
    F.ginp   = dup(rand_bf16(r, H, 0.05));
    return F;
}

struct ShWs {
    DeviceBuffer a8, amax, suma, a8m, amaxm, sumam, gate, up, dn, mid, sg, rt, out, splitk;
};

inline ShWs alloc_sh_ws(uint32_t T, uint32_t H, uint32_t Is) {
    ShWs w;
    w.a8     = dalloc(size_t(T) * H);
    w.amax   = dalloc(size_t(T) * 4u);
    w.suma   = dalloc(size_t(T) * 4u);
    w.a8m    = dalloc(size_t(T) * Is);
    w.amaxm  = dalloc(size_t(T) * 4u);
    w.sumam  = dalloc(size_t(T) * 4u);
    w.gate   = dalloc(size_t(T) * Is * 4u);
    w.up     = dalloc(size_t(T) * Is * 4u);
    w.dn     = dalloc(size_t(T) * H * 4u);
    w.mid    = dalloc(size_t(T) * Is * 2u);
    w.sg     = dalloc(size_t(T) * 4u);
    w.rt     = dalloc(size_t(T) * H * 4u);
    w.out    = dalloc(size_t(T) * H * 2u);
    w.splitk = dalloc(kDenseSkBytes); // zeroed => valid `splitk_has_counters` tail
    return w;
}

// TP=2 (`out_f32`): the graph writes `sh_out == rt` in place; TP=1: BF16 `y` (`w.out`).
inline DeviceView sh_out_view(ShWs& w, bool out_f32) { return out_f32 ? w.rt.view() : w.out.view(); }

// The exact qwen4_graph.cpp `fitq_moe_compute` Launch80 shared-expert chain (rows_exact: one SIMT chunk, or the
// production INT8-WMMA dense path at `m >= fitq_wmma_min_m()` when `use_wmma`).
inline void run_sh_ref(const ShFixture& F, const DeviceView& x, ShWs& w, uint32_t T, bool out_f32, bool use_wmma) {
    void* st = gpu.st->native_handle();
    auto dense = [&](const DeviceBuffer& a8, const DeviceBuffer& amax, const DeviceBuffer& suma, const DeviceBuffer& wt,
                     const DeviceBuffer& sr, const DeviceBuffer& y, uint32_t N, uint32_t K) {
        fk::FitqDenseParams fp{};
        fp.M                   = T;
        fp.N                   = N;
        fp.K                   = K;
        fp.rot_in              = 128u;
        fp.rot_out             = 1u;
        fp.unit                = 1.0f;
        fp.kind                = FitqStorageKind::Plain8;
        fp.out_is_f32          = true;
        fp.splitk_has_counters = true;
        if (use_wmma) {
            const uint32_t sk = (N <= 4096u) ? 4u : 2u;
            void* sk_ws = (T <= 16u && N <= 8192u && uint64_t(sk) * T * N * 4u <= kDenseSkBytes) ? w.splitk.dev_ptr() : nullptr;
            fk::launch_fitq_dense_a8_wmma(st, a8.dev_ptr(), amax.dev_ptr(), suma.dev_ptr(), wt.dev_ptr(), sr.dev_ptr(),
                                          nullptr, y.dev_ptr(), fp, sk_ws);
        } else {
            fk::launch_fitq_dense_a8_simt(st, a8.dev_ptr(), amax.dev_ptr(), suma.dev_ptr(), wt.dev_ptr(), sr.dev_ptr(),
                                          nullptr, y.dev_ptr(), fp, w.splitk.dev_ptr());
        }
    };
    fk::launch_fitq_rotate_quant_a8(st, x.dev_ptr, F.sin_gu.dev_ptr(), w.a8.dev_ptr(), w.amax.dev_ptr(),
                                    w.suma.dev_ptr(), T, F.H, 128u);
    dense(w.a8, w.amax, w.suma, F.gw, F.gsr, w.gate, F.Is, F.H);
    dense(w.a8, w.amax, w.suma, F.uw, F.usr, w.up, F.Is, F.H); // reuse_su
    CHECK_OK(launch_moe_shared_act(*gpu.st, w.gate.view(), w.up.view(), x, F.ginp.view(), w.mid.view(), w.sg.view(),
                                   T, F.H, F.Is));
    fk::launch_fitq_rotate_quant_a8(st, w.mid.dev_ptr(), F.sin_dn.dev_ptr(), w.a8m.dev_ptr(), w.amaxm.dev_ptr(),
                                    w.sumam.dev_ptr(), T, F.Is, 128u);
    dense(w.a8m, w.amaxm, w.sumam, F.dw, F.dsr, w.dn, F.H, F.Is);
    CHECK_OK(launch_moe_shared_scale_add(*gpu.st, w.rt.view(), w.dn.view(), w.sg.view(), sh_out_view(w, out_f32),
                                         out_f32 ? Q4DType::F32 : Q4DType::BF16, T, F.H));
}

inline fk::FitqP8SharedP30Args make_sh_args(const ShFixture& F, const DeviceView& x, ShWs& w, bool out_f32, bool preq) {
    fk::FitqP8SharedP30Args a{};
    a.x_bf16 = x.dev_ptr;
    if (preq) {
        a.a_i8     = w.a8.dev_ptr();
        a.amax_f32 = w.amax.dev_ptr();
        a.suma_i32 = w.suma.dev_ptr();
    }
    a.gate_u8       = F.gw.dev_ptr();
    a.gate_srow_f16 = F.gsr.dev_ptr();
    a.gate_sign_in  = F.sin_gu.dev_ptr();
    a.up_u8         = F.uw.dev_ptr();
    a.up_srow_f16   = F.usr.dev_ptr();
    a.up_sign_in    = F.sin_gu.dev_ptr();
    a.down_u8       = F.dw.dev_ptr();
    a.down_srow_f16 = F.dsr.dev_ptr();
    a.down_sign_in  = F.sin_dn.dev_ptr();
    a.gate_inp_bf16 = F.ginp.dev_ptr();
    a.mid_bf16      = w.mid.dev_ptr();
    a.sg_f32        = w.sg.dev_ptr();
    a.rt_f32        = w.rt.dev_ptr();
    a.out           = sh_out_view(w, out_f32).dev_ptr;
    a.Is            = F.Is;
    a.out_is_f32    = out_f32;
    return a;
}

// `preq`: the routed-MoE A8 of x is reused (quantized here exactly as the graph's `fitq_a_i8`).
inline bool run_sh_fused(const ShFixture& F, const DeviceView& x, ShWs& w, uint32_t T, bool out_f32, bool preq) {
    void* st = gpu.st->native_handle();
    if (preq) {
        fk::launch_fitq_rotate_quant_a8(st, x.dev_ptr, F.sin_gu.dev_ptr(), w.a8.dev_ptr(), w.amax.dev_ptr(),
                                        w.suma.dev_ptr(), T, F.H, 128u);
    }
    return fk::launch_fitq_shared_plain8_mlp_add_p30(st, make_sh_args(F, x, w, out_f32, preq), T, F.H);
}

inline void shared_case(uint32_t Is) {
    constexpr uint32_t H = kH, Tmax = 16u;
    Rng r(0x30A10000ULL + Is);
    const ShFixture F = make_sh_fixture(r, H, Is);
    const std::vector<uint16_t> h_x  = rand_bf16(r, size_t(Tmax) * H, 0.35);
    const std::vector<float>    h_rt = rand_f32(r, size_t(Tmax) * H, 0.5);

    // Per-token `T = 1` fused outputs (rows_exact baseline), F32 (in place over rt) and BF16.
    std::vector<uint8_t> t1_f32(size_t(Tmax) * H * 4u), t1_bf16(size_t(Tmax) * H * 2u);
    fk::fitq_set_shared_p8_fuse_p30_override_for_test(1);
    for (const bool out_f32 : {true, false}) {
        const size_t rb = size_t(H) * (out_f32 ? 4u : 2u);
        for (uint32_t t = 0u; t < Tmax; ++t) {
            ShWs w = alloc_sh_ws(1u, H, Is);
            auto d_x = dup(rows(h_x, H, t, 1u));
            const auto rt1 = rows(h_rt, H, t, 1u);
            upload_bytes(w.rt.view(), rt1.data(), rt1.size() * 4u);
            CHECK(run_sh_fused(F, d_x.view(), w, 1u, out_f32, /*preq=*/false));
            sync();
            const auto row = dl<uint8_t>(sh_out_view(w, out_f32), rb);
            std::memcpy((out_f32 ? t1_f32 : t1_bf16).data() + size_t(t) * rb, row.data(), rb);
        }
    }

    for (const uint32_t T : {1u, 4u, 8u, 16u}) {
        auto d_x = dup(rows(h_x, H, 0u, T));
        const auto rtT = rows(h_rt, H, 0u, T);
        for (const bool out_f32 : {true, false}) {
            const size_t out_bytes = size_t(T) * H * (out_f32 ? 4u : 2u);
            const std::string base = "p30fd sh_p8 Is=" + std::to_string(Is) + " T=" + std::to_string(T) +
                                     (out_f32 ? " tp2-f32" : " tp1-bf16");

            // Sequential reference (rows_exact SIMT chain).
            ShWs wr = alloc_sh_ws(T, H, Is);
            upload_bytes(wr.rt.view(), rtT.data(), rtT.size() * 4u);
            run_sh_ref(F, d_x.view(), wr, T, out_f32, /*use_wmma=*/false);
            sync();
            const auto ref_out = dl<uint8_t>(sh_out_view(wr, out_f32), out_bytes);
            const auto ref_mid = dl<uint8_t>(wr.mid.view(), size_t(T) * Is * 2u);
            const auto ref_sg  = dl<uint8_t>(wr.sg.view(), size_t(T) * 4u);

            // Production rows_exact INT8-WMMA dense path (graph `linear_fitq` at m >= fitq_wmma_min_m()) == SIMT chain.
            if (T >= 8u) {
                ShWs ww = alloc_sh_ws(T, H, Is);
                upload_bytes(ww.rt.view(), rtT.data(), rtT.size() * 4u);
                run_sh_ref(F, d_x.view(), ww, T, out_f32, /*use_wmma=*/true);
                sync();
                check_bits((base + " ref wmma==simt").c_str(), dl<uint8_t>(sh_out_view(ww, out_f32), out_bytes).data(),
                           ref_out.data(), out_bytes);
            }

            for (const bool preq : {false, true}) {
                fk::fitq_dec_reset_p30_counters_for_test();
                fk::fitq_set_shared_p8_fuse_p30_override_for_test(1);
                ShWs wf = alloc_sh_ws(T, H, Is);
                upload_bytes(wf.rt.view(), rtT.data(), rtT.size() * 4u);
                const bool ran = run_sh_fused(F, d_x.view(), wf, T, out_f32, preq);
                sync();
                CHECK(ran);
                CHECK(fk::fitq_p30_shared_fused_launches() == 1u);
                const std::string tag = base + (preq ? " preq" : " inq");
                check_bits((tag + " mid").c_str(), dl<uint8_t>(wf.mid.view(), size_t(T) * Is * 2u).data(),
                           ref_mid.data(), size_t(T) * Is * 2u);
                check_bits((tag + " sg").c_str(), dl<uint8_t>(wf.sg.view(), size_t(T) * 4u).data(), ref_sg.data(),
                           size_t(T) * 4u);
                const auto got = dl<uint8_t>(sh_out_view(wf, out_f32), out_bytes);
                check_bits((tag + " out vs seq").c_str(), got.data(), ref_out.data(), out_bytes);
                check_bits((tag + " out vs T=1 rows").c_str(), got.data(), (out_f32 ? t1_f32 : t1_bf16).data(),
                           out_bytes);
            }

            // Gate OFF => the launcher declines (caller keeps its sequential chain).
            fk::fitq_dec_reset_p30_counters_for_test();
            fk::fitq_set_shared_p8_fuse_p30_override_for_test(0);
            {
                ShWs wo = alloc_sh_ws(T, H, Is);
                CHECK(!run_sh_fused(F, d_x.view(), wo, T, out_f32, /*preq=*/false));
                CHECK(fk::fitq_p30_shared_fused_launches() == 0u);
            }
            fk::fitq_set_shared_p8_fuse_p30_override_for_test(1);
        }
    }
    std::printf("  ok   shared_p8_fuse_p30 H=%u Is=%u (T=1/4/8/16, F32 in-place + BF16, inq + preq, T=1 rows)\n", H, Is);
}

inline void shared_eligibility_case() {
    Rng r(0x30A20000ULL);
    const ShFixture F = make_sh_fixture(r, kH, 256u);
    auto d_x = dup(rand_bf16(r, size_t(4) * kH, 0.35));
    ShWs w = alloc_sh_ws(4u, kH, 256u);
    fk::fitq_set_shared_p8_fuse_p30_override_for_test(1);
    const fk::FitqP8SharedP30Args ok = make_sh_args(F, d_x.view(), w, true, false);
    CHECK(fk::fitq_shared_p8_fuse_p30_eligible(ok, 4u, kH));
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(ok, 0u, kH));
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(ok, 17u, kH));
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(ok, 4u, 4096u));
    auto bad = ok;
    bad.up_sign_in = F.sin_dn.dev_ptr(); // gate / up quantization differs
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(bad, 4u, kH));
    bad = ok;
    bad.down_kind = FitqStorageKind::Packed;
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(bad, 4u, kH));
    bad = ok;
    bad.down_rot_out = 128u;
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(bad, 4u, kH));
    bad = ok;
    bad.Is = 384u;
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(bad, 4u, kH));
    bad = ok;
    bad.gate_rot_in = 256u;
    bad.up_rot_in   = 256u; // in-kernel quant is rot128 only (a pre-quantized a_i8 would lift this)
    CHECK(!fk::fitq_shared_p8_fuse_p30_eligible(bad, 4u, kH));
    std::printf("  ok   shared_p8_fuse_p30 eligibility (T, H, sign_in, kind, rot_out, Is, rot_in)\n");
}

inline void shared_graph_case(uint32_t T, uint32_t Is, bool out_f32) {
    constexpr uint32_t H = kH;
    Rng r(0x30A30000ULL + uint64_t(T) * 64u + Is + (out_f32 ? 1u : 0u));
    const ShFixture F = make_sh_fixture(r, H, Is);
    auto d_x = dup(rand_bf16(r, size_t(T) * H, 0.35));
    ShWs wg = alloc_sh_ws(T, H, Is);
    ShWs we = alloc_sh_ws(T, H, Is);
    fk::fitq_set_shared_p8_fuse_p30_override_for_test(1);
    sync();

    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    const bool captured = run_sh_fused(F, d_x.view(), wg, T, out_f32, /*preq=*/false);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(captured);
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;

    const size_t out_bytes = size_t(T) * H * (out_f32 ? 4u : 2u);
    for (int rep = 0; rep < 2; ++rep) {
        const auto nx  = rand_bf16(r, size_t(T) * H, 0.35);
        const auto nrt = rand_f32(r, size_t(T) * H, 0.5);
        upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
        upload_bytes(wg.rt.view(), nrt.data(), nrt.size() * 4u); // F32 output is in place over rt: refresh per replay
        upload_bytes(we.rt.view(), nrt.data(), nrt.size() * 4u);
        CHECK_OK(gpu.st->launch_graph(*exec));
        CHECK(run_sh_fused(F, d_x.view(), we, T, out_f32, /*preq=*/false));
        sync();
        const std::string tag = "p30fd graph sh_p8 T=" + std::to_string(T) + " Is=" + std::to_string(Is) +
                                (out_f32 ? " f32" : " bf16") + " rep=" + std::to_string(rep);
        check_bits(tag.c_str(), dl<uint8_t>(sh_out_view(wg, out_f32), out_bytes).data(),
                   dl<uint8_t>(sh_out_view(we, out_f32), out_bytes).data(), out_bytes);
    }
}

// ==================================================================================================================
// [p30fd-2] t4/t6 het-MoE decode (w13 + w2 combine)
// ==================================================================================================================
enum class CodeMix : uint32_t { T46 = 0u, AllT4 = 1u, AllT6 = 2u, All7 = 3u };

struct MoeFx {
    uint32_t     E = 0u, H = 0u, I = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer s13, s2, d13, d2, sr13, sr2, os13, os2, sin2, sin13;
};

inline uint32_t pick_code(CodeMix mix, uint32_t e, bool w2) {
    switch (mix) {
        case CodeMix::AllT4: return 4u;
        case CodeMix::AllT6: return 6u;
        case CodeMix::All7:  return w2 ? ((e + 1u) % 7u) : (e % 7u);
        default:             return ((e & 1u) != 0u) != w2 ? 6u : 4u;
    }
}

inline MoeFx make_moe(Rng& r, uint32_t E, uint32_t H, uint32_t I, CodeMix mix) {
    MoeFx F;
    F.E = E; F.H = H; F.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = pick_code(mix, e, false);
        const uint32_t c2  = pick_code(mix, e, true);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kUnits[c13], c13};
        d2[e]  = {slab2.size(), kUnits[c2], c2};
        F.mask13 |= 1u << c13;
        F.mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kCodes[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(kCodes[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    F.s13   = dup(slab13);
    F.s2    = dup(slab2);
    F.d13   = dup(d13);
    F.d2    = dup(d2);
    F.sr13  = dup(rand_srow(r, size_t(E) * 2u * I, 0.05f, 0.25f));
    F.sr2   = dup(rand_srow(r, size_t(E) * H, 0.05f, 0.25f));
    F.os13  = dup(rand_words(r, size_t(E) * (2u * I / 32u)));
    F.os2   = dup(rand_words(r, size_t(E) * (H / 32u)));
    F.sin2  = dup(rand_words(r, size_t(E) * (I / 32u)));
    F.sin13 = dup(rand_words(r, H / 32u));
    return F;
}

inline std::vector<int32_t> rand_routing(Rng& r, uint32_t T, uint32_t E, uint32_t K) {
    std::vector<int32_t> ids(size_t(T) * K);
    std::vector<int32_t> perm(E);
    for (uint32_t t = 0; t < T; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t j = k + r.below(E - k);
            std::swap(perm[k], perm[j]);
            ids[size_t(t) * K + k] = perm[k];
        }
    }
    return ids;
}

struct MoeWs {
    DeviceBuffer a8, amax, suma, mid_bf16, mid_a8, mid_amax, mid_suma, splitk, out;
};

inline MoeWs alloc_moe_ws(uint32_t T, uint32_t K, uint32_t H, uint32_t I) {
    MoeWs w;
    const uint32_t P = T * K;
    w.a8       = dalloc(size_t(T) * H);
    w.amax     = dalloc(size_t(T) * 4u);
    w.suma     = dalloc(size_t(T) * 4u);
    w.mid_bf16 = dalloc(size_t(P) * I * 2u);
    w.mid_a8   = dalloc(size_t(P) * I);
    w.mid_amax = dalloc(size_t(P) * 4u);
    w.mid_suma = dalloc(size_t(P) * 4u);
    w.splitk   = dalloc(kMoeWsBytes);
    w.out      = dalloc(size_t(T) * H * 4u);
    return w;
}

inline void moe_params(const MoeFx& F, uint32_t T, uint32_t K, fk::FitqMoeParams& mp13, fk::FitqMoeParams& mp2) {
    mp13 = fk::FitqMoeParams{};
    mp13.num_rows = T; mp13.num_experts = F.E; mp13.topk = K; mp13.hidden_size = F.H; mp13.inter_size = F.I;
    mp13.rot_in = 128u; mp13.rot_out = 128u; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
    mp13.code_mask = F.mask13;
    mp2 = mp13;
    mp2.rot_in = 256u; mp2.rot_out = 128u; mp2.code_mask = F.mask2;
}

// `p30`: P30 launchers (which fall back to legacy themselves when ineligible) vs the legacy launchers. `w2_mid`
// (optional) feeds `w2` from another workspace's `mid_*` so `w2` is compared on identical inputs.
inline void run_moe(const MoeFx& F, const DeviceView& x, const DeviceView& ids, const DeviceView& wts, MoeWs& w,
                    uint32_t T, bool out_f32, bool p30, const MoeWs* w2_mid = nullptr) {
    constexpr uint32_t K = 8u;
    void* st = gpu.st->native_handle();
    fk::launch_fitq_rotate_quant_a8(st, x.dev_ptr, F.sin13.dev_ptr(), w.a8.dev_ptr(), w.amax.dev_ptr(),
                                    w.suma.dev_ptr(), T, F.H, 128u);
    fk::FitqMoeParams mp13{}, mp2{};
    moe_params(F, T, K, mp13, mp2);
    const auto* d13 = static_cast<const fk::FitqExpertDesc*>(F.d13.dev_ptr());
    const auto* d2  = static_cast<const fk::FitqExpertDesc*>(F.d2.dev_ptr());
    if (p30) {
        fk::launch_fitq_moe_w13_t46_p30(st, w.a8.dev_ptr(), w.amax.dev_ptr(), w.suma.dev_ptr(), ids.dev_ptr,
                                        wts.dev_ptr, F.s13.dev_ptr(), d13, F.mask13, F.sr13.dev_ptr(),
                                        F.os13.dev_ptr(), F.sin2.dev_ptr(), 256u, w.mid_bf16.dev_ptr(),
                                        w.mid_a8.dev_ptr(), w.mid_amax.dev_ptr(), w.mid_suma.dev_ptr(), mp13,
                                        w.splitk.dev_ptr(), kMoeWsBytes, nullptr);
    } else {
        fk::launch_fitq_moe_w13_het_a8_simt(st, w.a8.dev_ptr(), w.amax.dev_ptr(), w.suma.dev_ptr(), ids.dev_ptr,
                                            wts.dev_ptr, F.s13.dev_ptr(), d13, F.mask13, F.sr13.dev_ptr(),
                                            F.os13.dev_ptr(), F.sin2.dev_ptr(), 256u, w.mid_bf16.dev_ptr(),
                                            w.mid_a8.dev_ptr(), w.mid_amax.dev_ptr(), w.mid_suma.dev_ptr(), mp13,
                                            w.splitk.dev_ptr(), nullptr);
    }
    const MoeWs& m = (w2_mid != nullptr) ? *w2_mid : w;
    if (p30) {
        fk::launch_fitq_moe_w2_t46_combine_p30(st, m.mid_a8.dev_ptr(), m.mid_amax.dev_ptr(), m.mid_suma.dev_ptr(),
                                               ids.dev_ptr, F.s2.dev_ptr(), d2, F.mask2, F.sr2.dev_ptr(),
                                               F.os2.dev_ptr(), w.splitk.dev_ptr(), kMoeWsBytes, w.out.dev_ptr(), mp2,
                                               out_f32, nullptr);
    } else {
        fk::launch_fitq_moe_w2_het_a8_simt_combine(st, m.mid_a8.dev_ptr(), m.mid_amax.dev_ptr(), m.mid_suma.dev_ptr(),
                                                   ids.dev_ptr, F.s2.dev_ptr(), d2, F.mask2, F.sr2.dev_ptr(),
                                                   F.os2.dev_ptr(), w.splitk.dev_ptr(), w.out.dev_ptr(), mp2, out_f32,
                                                   nullptr);
    }
}

inline void moe_case(uint32_t I, CodeMix mix) {
    constexpr uint32_t E = 16u, K = 8u, H = kH;
    Rng r(0x30B10000ULL + uint64_t(I) * 8u + static_cast<uint32_t>(mix));
    const MoeFx F = make_moe(r, E, H, I, mix);
    const bool expect_p30 = (mix != CodeMix::All7);
    for (const uint32_t T : {1u, 4u, 5u, 8u}) {
        auto d_x   = dup(rand_bf16(r, size_t(T) * H, 0.35));
        auto d_ids = dup(rand_routing(r, T, E, K));
        std::vector<float> h_wts(size_t(T) * K);
        for (auto& wt : h_wts) wt = 0.05f + 0.15f * static_cast<float>(r.uni());
        auto d_wts = dup(h_wts);
        const uint32_t P = T * K;
        for (const bool out_f32 : {true, false}) {
            const size_t out_bytes = size_t(T) * H * (out_f32 ? 4u : 2u);
            const std::string tag = "p30fd t46 I=" + std::to_string(I) + " mix=" +
                                    std::to_string(static_cast<uint32_t>(mix)) + " T=" + std::to_string(T) +
                                    (out_f32 ? " f32" : " bf16");
            MoeWs wl = alloc_moe_ws(T, K, H, I);
            run_moe(F, d_x.view(), d_ids.view(), d_wts.view(), wl, T, out_f32, /*p30=*/false);
            sync();

            fk::fitq_dec_reset_p30_counters_for_test();
            fk::fitq_set_t46_dec_opt_p30_override_for_test(1);
            MoeWs wp = alloc_moe_ws(T, K, H, I);
            run_moe(F, d_x.view(), d_ids.view(), d_wts.view(), wp, T, out_f32, /*p30=*/true);
            sync();
            CHECK(fk::fitq_p30_t46_w13_launches() == (expect_p30 ? 1u : 0u));
            CHECK(fk::fitq_p30_t46_w2_launches() == (expect_p30 ? 1u : 0u));
            check_bits((tag + " mid_a8").c_str(), dl<uint8_t>(wp.mid_a8.view(), size_t(P) * I).data(),
                       dl<uint8_t>(wl.mid_a8.view(), size_t(P) * I).data(), size_t(P) * I);
            check_bits((tag + " mid_amax").c_str(), dl<uint8_t>(wp.mid_amax.view(), size_t(P) * 4u).data(),
                       dl<uint8_t>(wl.mid_amax.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
            check_bits((tag + " mid_suma").c_str(), dl<uint8_t>(wp.mid_suma.view(), size_t(P) * 4u).data(),
                       dl<uint8_t>(wl.mid_suma.view(), size_t(P) * 4u).data(), size_t(P) * 4u);
            check_bits((tag + " out").c_str(), dl<uint8_t>(wp.out.view(), out_bytes).data(),
                       dl<uint8_t>(wl.out.view(), out_bytes).data(), out_bytes);

            // w2 on the legacy `mid_*` (isolates the w2 kernel even if w13 regressed).
            MoeWs wq = alloc_moe_ws(T, K, H, I);
            run_moe(F, d_x.view(), d_ids.view(), d_wts.view(), wq, T, out_f32, /*p30=*/true, &wl);
            sync();
            check_bits((tag + " w2(legacy mid)").c_str(), dl<uint8_t>(wq.out.view(), out_bytes).data(),
                       dl<uint8_t>(wl.out.view(), out_bytes).data(), out_bytes);

            // Gate OFF => P30 launchers ARE the legacy launchers.
            fk::fitq_dec_reset_p30_counters_for_test();
            fk::fitq_set_t46_dec_opt_p30_override_for_test(0);
            MoeWs wo = alloc_moe_ws(T, K, H, I);
            run_moe(F, d_x.view(), d_ids.view(), d_wts.view(), wo, T, out_f32, /*p30=*/true);
            sync();
            CHECK(fk::fitq_p30_t46_w13_launches() == 0u);
            CHECK(fk::fitq_p30_t46_w2_launches() == 0u);
            check_bits((tag + " gate-off out").c_str(), dl<uint8_t>(wo.out.view(), out_bytes).data(),
                       dl<uint8_t>(wl.out.view(), out_bytes).data(), out_bytes);
            fk::fitq_set_t46_dec_opt_p30_override_for_test(1);
        }
    }
    std::printf("  ok   t46_dec_opt_p30 moe I=%u mix=%u (T=1/4/5/8, F32+BF16, mid + out, gate-off)\n", I,
                static_cast<uint32_t>(mix));
}

inline void moe_graph_case(uint32_t T, uint32_t I, bool out_f32) {
    constexpr uint32_t E = 16u, K = 8u, H = kH;
    Rng r(0x30B20000ULL + uint64_t(T) * 64u + I + (out_f32 ? 1u : 0u));
    const MoeFx F = make_moe(r, E, H, I, CodeMix::T46);
    auto d_x   = dup(rand_bf16(r, size_t(T) * H, 0.35));
    auto d_ids = dup(rand_routing(r, T, E, K));
    std::vector<float> h_wts(size_t(T) * K);
    for (auto& wt : h_wts) wt = 0.05f + 0.15f * static_cast<float>(r.uni());
    auto d_wts = dup(h_wts);
    MoeWs wg = alloc_moe_ws(T, K, H, I);
    MoeWs we = alloc_moe_ws(T, K, H, I);
    fk::fitq_set_t46_dec_opt_p30_override_for_test(1);
    sync();

    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    run_moe(F, d_x.view(), d_ids.view(), d_wts.view(), wg, T, out_f32, /*p30=*/true);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;

    const size_t out_bytes = size_t(T) * H * (out_f32 ? 4u : 2u);
    for (int rep = 0; rep < 2; ++rep) {
        const auto nx   = rand_bf16(r, size_t(T) * H, 0.35);
        const auto nids = rand_routing(r, T, E, K);
        upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
        upload_bytes(d_ids.view(), nids.data(), nids.size() * 4u);
        CHECK_OK(gpu.st->launch_graph(*exec));
        run_moe(F, d_x.view(), d_ids.view(), d_wts.view(), we, T, out_f32, /*p30=*/true);
        sync();
        const std::string tag = "p30fd graph t46 T=" + std::to_string(T) + " I=" + std::to_string(I) +
                                (out_f32 ? " f32" : " bf16") + " rep=" + std::to_string(rep);
        check_bits(tag.c_str(), dl<uint8_t>(wg.out.view(), out_bytes).data(), dl<uint8_t>(we.out.view(), out_bytes).data(),
                   out_bytes);
    }
}

// ==================================================================================================================
// [p30fd-3] Fused Plain8 rot_in = 128 dense decode squeeze
// ==================================================================================================================
struct DenseFx {
    DeviceBuffer w, sr, sin;
};

inline DenseFx make_dense(Rng& r, uint32_t N, uint32_t K) {
    DenseFx F;
    F.w   = dup(rand_u8(r, size_t(N) * K));
    F.sr  = dup(rand_srow(r, N, 0.0010f, 0.0040f));
    F.sin = dup(rand_words(r, K / 32u));
    return F;
}

inline fk::FitqDenseParams dense_params(uint32_t M, uint32_t N, uint32_t K, bool out_f32) {
    fk::FitqDenseParams p{};
    p.M                   = M;
    p.N                   = N;
    p.K                   = K;
    p.rot_in              = 128u;
    p.rot_out             = 1u;
    p.unit                = 1.0f;
    p.kind                = FitqStorageKind::Plain8;
    p.out_is_f32          = out_f32;
    p.splitk_has_counters = true;
    return p;
}

inline void dense_case(uint32_t M, uint32_t N, uint32_t K, bool out_f32) {
    Rng r(0x30C10000ULL + uint64_t(M) * 1000003u + uint64_t(N) * 131u + K + (out_f32 ? 7u : 0u));
    void* st = gpu.st->native_handle();
    const DenseFx F = make_dense(r, N, K);
    auto d_x = dup(rand_bf16(r, size_t(M) * K, 0.35));
    const fk::FitqDenseParams p = dense_params(M, N, K, out_f32);
    const size_t yb = size_t(M) * N * (out_f32 ? 4u : 2u);

    auto a8r = dalloc(size_t(M) * K), amr = dalloc(size_t(M) * 4u), smr = dalloc(size_t(M) * 4u);
    auto yr = dalloc(yb), skr = dalloc(kDenseSkBytes);
    fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), F.sin.dev_ptr(), a8r.dev_ptr(), amr.dev_ptr(), smr.dev_ptr(),
                                    M, K, 128u);
    fk::launch_fitq_dense_a8_simt(st, a8r.dev_ptr(), amr.dev_ptr(), smr.dev_ptr(), F.w.dev_ptr(), F.sr.dev_ptr(),
                                  nullptr, yr.dev_ptr(), p, skr.dev_ptr());

    fk::fitq_dec_reset_p30_counters_for_test();
    fk::fitq_set_t46_dec_opt_p30_override_for_test(1);
    auto a8g = dalloc(size_t(M) * K), amg = dalloc(size_t(M) * 4u), smg = dalloc(size_t(M) * 4u);
    auto yg = dalloc(yb), skg = dalloc(kDenseSkBytes);
    fk::launch_fitq_dense_p8_r128_dec_p30(st, d_x.dev_ptr(), F.sin.dev_ptr(), a8g.dev_ptr(), amg.dev_ptr(),
                                          smg.dev_ptr(), F.w.dev_ptr(), F.sr.dev_ptr(), nullptr, yg.dev_ptr(), p,
                                          skg.dev_ptr());
    sync();
    CHECK(fk::fitq_p30_dense_fused_launches() == 1u);
    const std::string tag = "p30fd p8r128 M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" +
                            std::to_string(K) + (out_f32 ? " f32" : " bf16");
    check_bits((tag + " y").c_str(), dl<uint8_t>(yg.view(), yb).data(), dl<uint8_t>(yr.view(), yb).data(), yb);
    check_bits((tag + " a8").c_str(), dl<uint8_t>(a8g.view(), size_t(M) * K).data(),
               dl<uint8_t>(a8r.view(), size_t(M) * K).data(), size_t(M) * K);
    check_bits((tag + " amax").c_str(), dl<uint8_t>(amg.view(), size_t(M) * 4u).data(),
               dl<uint8_t>(amr.view(), size_t(M) * 4u).data(), size_t(M) * 4u);
    check_bits((tag + " suma").c_str(), dl<uint8_t>(smg.view(), size_t(M) * 4u).data(),
               dl<uint8_t>(smr.view(), size_t(M) * 4u).data(), size_t(M) * 4u);
}

inline void dense_graph_case(uint32_t M, uint32_t N, uint32_t K, bool out_f32) {
    Rng r(0x30C20000ULL + uint64_t(M) * 64u + N + (out_f32 ? 1u : 0u));
    void* st = gpu.st->native_handle();
    const DenseFx F = make_dense(r, N, K);
    auto d_x = dup(rand_bf16(r, size_t(M) * K, 0.35));
    const fk::FitqDenseParams p = dense_params(M, N, K, out_f32);
    const size_t yb = size_t(M) * N * (out_f32 ? 4u : 2u);
    auto a8g = dalloc(size_t(M) * K), amg = dalloc(size_t(M) * 4u), smg = dalloc(size_t(M) * 4u);
    auto a8e = dalloc(size_t(M) * K), ame = dalloc(size_t(M) * 4u), sme = dalloc(size_t(M) * 4u);
    auto yg = dalloc(yb), ye = dalloc(yb), sk = dalloc(kDenseSkBytes);
    fk::fitq_set_t46_dec_opt_p30_override_for_test(1);
    sync();

    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    fk::launch_fitq_dense_p8_r128_dec_p30(st, d_x.dev_ptr(), F.sin.dev_ptr(), a8g.dev_ptr(), amg.dev_ptr(),
                                          smg.dev_ptr(), F.w.dev_ptr(), F.sr.dev_ptr(), nullptr, yg.dev_ptr(), p,
                                          sk.dev_ptr());
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        const auto nx = rand_bf16(r, size_t(M) * K, 0.35);
        upload_bytes(d_x.view(), nx.data(), nx.size() * 2u);
        CHECK_OK(gpu.st->launch_graph(*exec));
        fk::launch_fitq_dense_p8_r128_dec_p30(st, d_x.dev_ptr(), F.sin.dev_ptr(), a8e.dev_ptr(), ame.dev_ptr(),
                                              sme.dev_ptr(), F.w.dev_ptr(), F.sr.dev_ptr(), nullptr, ye.dev_ptr(), p,
                                              sk.dev_ptr());
        sync();
        const std::string tag = "p30fd graph p8r128 M=" + std::to_string(M) + " N=" + std::to_string(N) +
                                (out_f32 ? " f32" : " bf16") + " rep=" + std::to_string(rep);
        check_bits(tag.c_str(), dl<uint8_t>(yg.view(), yb).data(), dl<uint8_t>(ye.view(), yb).data(), yb);
    }
}

} // namespace p30fd

[[maybe_unused]] void run_p30_fitq_decode_tests() {
    std::printf("[p30fd] FITQ P30 Slice B: SHARED_P8_FUSE_P30 (2-launch Plain8 shared expert) + T46_DEC_OPT_P30\n");
    const p30fd::OverrideGuard guard;

    // [p30fd-1] Fused Plain8 shared expert (Launch80 v1.0.3: H = 2048, Is = 256 TP=2 / 512 TP=1).
    p30fd::shared_eligibility_case();
    p30fd::shared_case(256u);
    p30fd::shared_case(512u);
    for (const uint32_t T : {1u, 8u}) {
        p30fd::shared_graph_case(T, 256u, /*out_f32=*/true);
        p30fd::shared_graph_case(T, 512u, /*out_f32=*/false);
    }
    std::printf("  ok   graph shared_p8_fuse_p30 (T=1/8, Is=256 f32 + Is=512 bf16, 2 replays == eager)\n");

    // [p30fd-2] t4/t6 het-MoE decode (w13 + w2 combine).
    for (const uint32_t I : {256u, 512u}) {
        p30fd::moe_case(I, p30fd::CodeMix::T46);
        p30fd::moe_case(I, p30fd::CodeMix::AllT4);
        p30fd::moe_case(I, p30fd::CodeMix::AllT6);
    }
    p30fd::moe_case(256u, p30fd::CodeMix::All7); // not a t4/t6 subset => legacy fallback, still bit-identical
    for (const uint32_t T : {1u, 8u}) {
        p30fd::moe_graph_case(T, 256u, /*out_f32=*/true);
        p30fd::moe_graph_case(T, 512u, /*out_f32=*/false);
    }
    std::printf("  ok   graph t46_dec_opt_p30 moe (T=1/8, I=256 f32 + I=512 bf16, 2 replays == eager)\n");

    // [p30fd-3] Plain8 rot128 dense decode squeeze (wpr = 2 at N <= 504, K chunks 1/2/4, F32 + BF16 incl. legacy Split-K).
    for (const uint32_t M : {1u, 4u, 5u, 8u}) {
        for (const bool out_f32 : {true, false}) {
            p30fd::dense_case(M, 256u, 2048u, out_f32);
            p30fd::dense_case(M, 512u, 2048u, out_f32);
            p30fd::dense_case(M, 2048u, 256u, out_f32);
            p30fd::dense_case(M, 2048u, 512u, out_f32);
            p30fd::dense_case(M, 1000u, 1024u, out_f32);
            p30fd::dense_case(M, 2048u, 4096u, out_f32);
            p30fd::dense_case(M, 4096u, 2048u, out_f32);
        }
    }
    p30fd::dense_graph_case(1u, 2048u, 2048u, /*out_f32=*/false);
    p30fd::dense_graph_case(8u, 256u, 2048u, /*out_f32=*/true);
    std::printf("  ok   t46_dec_opt_p30 dense p8 rot128 (M=1/4/5/8, 7 shapes, F32+BF16, A8 scratch, graph replays)\n");
}

[[maybe_unused]] void test_p30_fitq_decode() {
    run_p30_fitq_decode_tests();
}
