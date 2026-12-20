// models/qwen4/tests/test_p30_mhc_p2p.inc -- [P30] Slice D property tests (gfx1201):
//   * MAGNETO_Q4_HC_BF16_FUSED_P30  : k_hc_bf16_fused_p30 (ONE 64-WG launch) vs the split BF16 Class X collapse (norm -> k_hc_down_x ->
//                                     k_hc_up_mix_x), launch_hc_read / launch_hc_mixer / launch_hc_bf16_fused_p30
//   * MAGNETO_Q4_FITQ_HC_ROUTER_P30 : launch_q4_fitq_hc_router_p30 vs launch_hc_read + launch_q4_router_topk_p20 + launch_fitq_rotate_quant_a8
//   * MAGNETO_Q4_P2P_SDMA_PULL_P30  : launch_p2p_allreduce_pull_sdma_bf16_p30 (loopback + dual-rank on one GPU, 32-iteration interleaved
//                                     stress) vs the exact host sum
//   * MAGNETO_Q4_PF_HC_SP_P30       : launch_hc_{read,write_read}_f_sp_p30 rank slices vs the unsliced Class F launches
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness helpers (gpu, sync,
// dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, CHECK, CHECK_OK) and AFTER `test_p24_w1_mhc.inc` (reuses
// p24_w1_test::make_weights / pin_decode / pin_prefill_w16 / Guard) -- i.e. after the last `#include "test_p29*.inc"`. It briefly closes
// the anonymous namespace to include the kernel headers and redeclare hooks verbatim, then reopens it. Every helper lives in `p30_test`;
// RAII guards restore every override this suite touches to -1 (also on early exit / failed CHECKs).
//
// WIRING (coordinator, 3 places in `test_qwen4_kernels_gpu.cpp`):
//   1. after `#include "test_p29w6_gqa_mhc.inc"` (before the closing `} // namespace`):
//          #include "test_p30_mhc_p2p.inc"
//   2. in main(), next to the other startup pins (both P30 mHC knobs default ON: pin them OFF so every legacy BF16 / FITQ suite keeps
//      its exact route and a P30 defect can only surface in this suite):
//          qwen4_hc_set_bf16_fused_p30_override_for_test(0);
//          qwen4_set_pf_hc_sp_p30_override_for_test(0);
//   3. at the end of main(), after `CHECK(qwen4_p29w6_gqa_mhc_gpu_test());`:
//          qwen4_hc_set_bf16_fused_p30_override_for_test(-1);
//          qwen4_set_pf_hc_sp_p30_override_for_test(-1);
//          CHECK(qwen4_p30_mhc_p2p_gpu_test());
//
// Asserts (entry point `bool qwen4_p30_mhc_p2p_gpu_test()`, true iff no CHECK of this suite failed):
//   K.  The four knobs: override -1 / 0 / 5 / -7 -> -1 / 0 / 1 / -1, env default ON unless exactly "0", counter resets.
//   A1. BF16 fused (shadow-free weights) vs split BF16 (knob 0), T = 1, 2, 4, 8, 10, 16, 24 x {read (inj), mixer}: x / inj / dws
//       bit-identical, fused counter +1 (+0 with the knob off), the arrival word (workspace + 0, poisoned 0x5A before the call) == 0
//       after every launch, x nonfinite == 0; the pool holds an all-zero row and a |h| ~ 1e4 row.
//   A2. rows_exact: rows t = 0, 5, 23 of the T = 24 call == the T = 1 call of that row (x, inj, dws).
//   A3. HipGraph: read at T = 8 captured once (+1), 3 replays with fresh h and poisoned x == eager split BF16, word 0, counter unchanged.
//   A4. 6 back-to-back launches (T = 1..6, distinct buffers, no sync) == the split references.
//   A5. Not taken: T = 25, INT8-shadow weights, knob 0 -> supported false, launch_hc_bf16_fused_p30 returns an error, counter +0.
//   B.  FITQ HC + router (shadow weights + the production legacy SIMT decode pins), T = 1, 4, 8, 16 x rot_in {1, 128} x knob {1, 0}:
//       x / inj / logits / ids / weights / a_i8 / amax / suma bit-identical to the separate sequence; knob 1 -> fused (one launch);
//       BF16 weights (no shadows) -> the P30 BF16 HC + the standalone router, also bit-identical; P28 tickets 0 after every call.
//   C1. Pull SDMA loopback: T = 1, 7, 256, 513 x in {BF16, F32} x out {BF16, F32} x landing {separate, in place}: y_out == host
//       f32(x) + f32(x) (+ RNE) bit for bit, error word 0, counter == calls; rejections (overlap, capture, knob 0, copy stream as
//       launch stream) enqueue nothing.
//   C2. Dual rank on ONE GPU (rank 0: compute stream, rank 1: transfer stream): 32 interleaved iterations (pull with cycling T /
//       dtypes, plus main-channel AllReduces and row exchanges on the same states, no sync in between): every y_out == the host sum
//       on both ranks, rank0 == rank1, error words 0, pull counters == 32, no hang (spin_limit set).
//   D.  PF_HC_SP_P30 (W16 pins): T = 512, 513, 1024, 2048: read_f / mixer_f / write_read_f (BF16 y) of the two rank slices
//       (q4_hc_sp_split_p30) into the full-T buffers == the unsliced launches (x / inj / h bit-identical), counter +2 per op; knob 0 /
//       T = 511 -> unsupported, nothing enqueued.
// Not covered here (needs tatooine): rocprofv3 timings, the ISA PRIV / VSP / SSP / VGPR / LDS audit of k_hc_bf16_fused_p30 /
// k_p2p_pull_*_p30, end-to-end KL / T = 0 parity of the wired engine, a real 2-GPU P2P pull.

} // namespace
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"
#include "fitq_launchers.hpp"
#include "p2p_allreduce.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// Verbatim redeclaration (definition: qwen4_router.hip; duplicates of earlier .inc declarations are legal).
Status launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                 const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t topk, bool renorm);
} // namespace magneto::qwen4

namespace {
namespace p30_test {

constexpr size_t   kH     = kQ4Hidden;     // 2048
constexpr size_t   kHC    = kQ4HcCount;    // 4
constexpr size_t   kLR    = kQ4HcLowrank;  // 256
constexpr size_t   kN     = kHC * kH;      // 8192
constexpr uint32_t kE     = 256u;
constexpr uint32_t kTopk  = 8u;
constexpr uint32_t kPoolT = 25u;           // A5 needs 25 rows

void reset_all() {
    qwen4_hc_set_bf16_fused_p30_override_for_test(-1);
    qwen4_set_fitq_hc_router_p30_override_for_test(-1);
    qwen4_set_pf_hc_sp_p30_override_for_test(-1);
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(-1);
    k_p2p::p2p_set_prefill_mode_override_for_test(-1);
    set_hc_router_fuse_p28_override(-1);
    set_mhc_dec_i8_p24_override(-1);
    set_mhc_cu_p25_override(-1);
    set_hc_wn_down_p25_override(-1);
    set_dec_mhc_p2p_p23_override(-1);
}

struct Guard {
    Guard()                        = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() { reset_all(); }
};

// One CHECK; prints the first differing byte on failure only.
bool same(const std::string& what, const void* a, const void* b, size_t bytes) {
    const bool ok = (bytes == 0u) || std::memcmp(a, b, bytes) == 0;
    CHECK(ok);
    if (!ok) {
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        size_t      i  = 0;
        while (i < bytes && pa[i] == pb[i]) ++i;
        std::fprintf(stderr, "  p30 MISMATCH [%s]: first diff at byte %zu of %zu (0x%02x vs 0x%02x)\n", what.c_str(), i, bytes,
                     static_cast<unsigned>(pa[i]), static_cast<unsigned>(pb[i]));
    }
    return ok;
}

template <class V>
bool same_vec(const std::string& what, const V& a, const V& b) {
    if (a.size() != b.size()) {
        CHECK(a.size() == b.size());
        std::fprintf(stderr, "  p30 SIZE MISMATCH [%s]: %zu vs %zu\n", what.c_str(), a.size(), b.size());
        return false;
    }
    return same(what, a.data(), b.data(), a.size() * sizeof(a[0]));
}

// Row r of a (row length len) == row s of b.
template <class T>
bool same_row(const std::string& what, const std::vector<T>& a, size_t r, const std::vector<T>& b, size_t s, size_t len) {
    const bool in = (r + 1u) * len <= a.size() && (s + 1u) * len <= b.size();
    CHECK(in);
    return in && same(what, a.data() + r * len, b.data() + s * len, len * sizeof(T));
}

size_t nonfinite_bf16(const std::vector<uint16_t>& v) {
    size_t n = 0;
    for (const uint16_t b : v) n += ((b & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    return n;
}

// The shadow-free (split BF16 slot) view of a production HcWeights.
HcWeights bf16_view(const HcWeights& w) {
    return HcWeights{w.norm_w, w.w_down, w.w_up, w.w_inj, DeviceView{}, DeviceView{}, DeviceView{}, DeviceView{},
                     w.hidden, w.hc,     w.lowrank};
}

uint64_t dws_off(uint32_t T) { return q4_align256(uint64_t(T) * kN * 4u); }

// ==================================================================================================================== KNOBS
bool knobs_test() {
    const auto env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    };
    const auto env_opt_in = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    };
    bool ok = true;
    qwen4_hc_set_bf16_fused_p30_override_for_test(0);
    ok = ok && !qwen4_hc_bf16_fused_p30_enabled() && qwen4_hc_get_bf16_fused_p30_override_for_test() == 0;
    qwen4_hc_set_bf16_fused_p30_override_for_test(5);
    ok = ok && qwen4_hc_bf16_fused_p30_enabled() && qwen4_hc_get_bf16_fused_p30_override_for_test() == 1;
    qwen4_hc_set_bf16_fused_p30_override_for_test(-7);
    ok = ok && qwen4_hc_get_bf16_fused_p30_override_for_test() == -1 &&
         qwen4_hc_bf16_fused_p30_enabled() == env_opt_in("MAGNETO_Q4_HC_BF16_FUSED_P30");
    qwen4_hc_reset_bf16_fused_p30_launches_for_test();
    ok = ok && qwen4_hc_bf16_fused_p30_launches_for_test() == 0u;

    qwen4_set_fitq_hc_router_p30_override_for_test(0);
    ok = ok && !qwen4_fitq_hc_router_p30_enabled() && qwen4_get_fitq_hc_router_p30_override_for_test() == 0;
    qwen4_set_fitq_hc_router_p30_override_for_test(5);
    ok = ok && qwen4_fitq_hc_router_p30_enabled() && qwen4_get_fitq_hc_router_p30_override_for_test() == 1;
    qwen4_set_fitq_hc_router_p30_override_for_test(-7);
    ok = ok && qwen4_get_fitq_hc_router_p30_override_for_test() == -1 &&
         qwen4_fitq_hc_router_p30_enabled() == env_on("MAGNETO_Q4_FITQ_HC_ROUTER_P30");
    qwen4_reset_fitq_hc_router_p30_launches_for_test();
    ok = ok && qwen4_fitq_hc_router_p30_launches_for_test() == 0u && qwen4_fitq_hc_router_p30_fused_launches_for_test() == 0u;

    qwen4_set_pf_hc_sp_p30_override_for_test(0);
    ok = ok && !q4_pf_hc_sp_p30_enabled() && qwen4_get_pf_hc_sp_p30_override_for_test() == 0;
    qwen4_set_pf_hc_sp_p30_override_for_test(5);
    ok = ok && q4_pf_hc_sp_p30_enabled() && qwen4_get_pf_hc_sp_p30_override_for_test() == 1;
    qwen4_set_pf_hc_sp_p30_override_for_test(-7);
    ok = ok && qwen4_get_pf_hc_sp_p30_override_for_test() == -1 &&
         q4_pf_hc_sp_p30_enabled() == env_opt_in("MAGNETO_Q4_PF_HC_SP_P30");
    qwen4_reset_pf_hc_sp_p30_launches_for_test();
    ok = ok && qwen4_pf_hc_sp_p30_launches_for_test() == 0u;

    k_p2p::p2p_set_sdma_pull_p30_override_for_test(0);
    ok = ok && !k_p2p::p2p_sdma_pull_p30_enabled() && k_p2p::p2p_get_sdma_pull_p30_override_for_test() == 0;
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(5);
    ok = ok && k_p2p::p2p_sdma_pull_p30_enabled() && k_p2p::p2p_get_sdma_pull_p30_override_for_test() == 1;
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(-7);
    ok = ok && k_p2p::p2p_get_sdma_pull_p30_override_for_test() == -1 &&
         k_p2p::p2p_sdma_pull_p30_enabled() == env_opt_in("MAGNETO_Q4_P2P_SDMA_PULL_P30");
    k_p2p::p2p_reset_sdma_pull_p30_launches_for_test();
    ok = ok && k_p2p::p2p_sdma_pull_p30_launches_for_test() == 0u;

    // The SP split (pure host): T = 520 (rejected by the P17 rounded-UP split) splits cleanly.
    uint32_t o0 = 0u, c0 = 0u, o1 = 0u, c1 = 0u;
    ok = ok && q4_hc_sp_split_p30(520u, 0u, &o0, &c0) && q4_hc_sp_split_p30(520u, 1u, &o1, &c1) && o0 == 0u && c0 == 256u &&
         o1 == 256u && c1 == 264u;
    ok = ok && !q4_hc_sp_split_p30(511u, 0u, &o0, &c0);
    CHECK(ok);
    reset_all();
    return ok;
}

// ==================================================================================================================== A. BF16 FUSED
struct HcOut {
    std::vector<uint16_t> x;
    std::vector<float>    inj, dws;
    uint64_t              bar      = ~0ull;
    uint64_t              launches = 0u;
    bool                  ok       = false;
};

bool bf16_fused_test() {
    namespace pt = p24_w1_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();

    Rng        rg(0x30B16F05EDULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const HcWeights bw = bf16_view(wb.hw);

    std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPoolT) * kN, 1.5);
    for (size_t i = 0; i < kN; ++i) hpool[size_t(2) * kN + i] = 0u;                                   // all-zero row
    for (size_t i = 0; i < kN; ++i) hpool[size_t(7) * kN + i] = f2b(static_cast<float>(rg.gauss() * 1e4));  // |h| ~ 1e4 row
    sync();

    // One collapse of pool rows [t0, t0 + T) through launch_hc_read (with_inj) / launch_hc_mixer with the P30 knob = p30.
    const auto run = [&](const HcWeights& w, uint32_t T, bool with_inj, int p30, uint32_t t0) {
        HcOut          o;
        const uint64_t wsb = hc_workspace_bytes(T);
        auto           dh  = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto           di  = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(wsb, false);
        upload_bytes(dh.view(), hpool.data() + size_t(t0) * kN, uint64_t(T) * kN * 2u);
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, dx.size()));
        CHECK_OK(gpu.st->memset_async(di.view(), 0xFF, di.size()));
        CHECK_OK(gpu.st->memset_async(dws.view(), 0x5A, wsb));  // stale non-magic arrival word + poisoned dws
        sync();
        qwen4_hc_set_bf16_fused_p30_override_for_test(p30);
        qwen4_hc_reset_bf16_fused_p30_launches_for_test();
        const Status st = with_inj ? launch_hc_read(*gpu.st, w, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps)
                                   : launch_hc_mixer(*gpu.st, w, dh.view(), dx.view(), dws.view(), T, kQ4RmsEps);
        CHECK_OK(st);
        sync();
        o.ok       = st.ok();
        o.launches = qwen4_hc_bf16_fused_p30_launches_for_test();
        o.x        = dl<uint16_t>(dx.view(), size_t(T) * kH);
        if (with_inj) o.inj = dl<float>(di.view(), size_t(T) * kHC);
        o.dws = dl<float>(dws.view(dws_off(T), uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        o.bar = dl<uint64_t>(dws.view(0u, 8u), 1u)[0];
        return o;
    };

    // ---- A1: fused == split, every T, read + mixer ----
    for (const uint32_t T : {1u, 2u, 4u, 8u, 10u, 16u, 24u}) {
        for (const bool with_inj : {true, false}) {
            const std::string tg = std::string("p30 A1 T=") + std::to_string(T) + (with_inj ? " read" : " mixer");
            {
                auto dh = dalloc(uint64_t(T) * kN * 2u), dx = dalloc(uint64_t(T) * kH * 2u), di = dalloc(uint64_t(T) * kHC * 4u);
                auto dws = dalloc(hc_workspace_bytes(T));
                qwen4_hc_set_bf16_fused_p30_override_for_test(1);
                const DeviceView iv = di.view();
                CHECK(hc_bf16_fused_p30_supported(bw, dh.view(), dx.view(), with_inj ? &iv : nullptr, dws.view(), T));
            }
            const HcOut on  = run(bw, T, with_inj, 1, 0u);
            const HcOut off = run(bw, T, with_inj, 0, 0u);
            CHECK(on.ok && off.ok);
            CHECK(on.launches == 1u);
            CHECK(off.launches == 0u);
            CHECK(on.bar == 0u);
            CHECK(nonfinite_bf16(on.x) == 0u);
            same_vec(tg + " x", on.x, off.x);
            same_vec(tg + " dws", on.dws, off.dws);
            if (with_inj) same_vec(tg + " inj", on.inj, off.inj);
        }
    }

    // ---- A2: rows_exact (T = 24 row t == T = 1 on row t) ----
    {
        const HcOut big = run(bw, 24u, true, 1, 0u);
        for (const uint32_t t : {0u, 5u, 23u}) {
            const HcOut       one = run(bw, 1u, true, 1, t);
            const std::string tg  = "p30 A2 rows_exact t=" + std::to_string(t);
            same_row(tg + " x", big.x, t, one.x, 0u, kH);
            same_row(tg + " inj", big.inj, t, one.inj, 0u, kHC);
            same_row(tg + " dws", big.dws, t, one.dws, 0u, kLR);
        }
    }

    // ---- A3: HipGraph capture once, replay with fresh h ----
    {
        constexpr uint32_t T   = 8u;
        const uint64_t     wsb = hc_workspace_bytes(T);
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(wsb);
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        sync();
        qwen4_hc_set_bf16_fused_p30_override_for_test(1);
        qwen4_hc_reset_bf16_fused_p30_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_hc_read(*gpu.st, bw, dh.view(), dx.view(), di.view(), dws.view(), T, kQ4RmsEps));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(qwen4_hc_bf16_fused_p30_launches_for_test() == 1u);
        if (exec != nullptr) {
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                upload_bytes(dh.view(), hpool.data() + size_t(rep) * T * kN, uint64_t(T) * kN * 2u);
                CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, dx.size()));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto        x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
                const auto        inj = dl<float>(di.view(), size_t(T) * kHC);
                const uint64_t    bar = dl<uint64_t>(dws.view(0u, 8u), 1u)[0];
                const HcOut       ref = run(bw, T, true, 0, rep * T);
                const std::string tg  = "p30 A3 graph rep=" + std::to_string(rep);
                same_vec(tg + " x", x, ref.x);
                same_vec(tg + " inj", inj, ref.inj);
                CHECK(bar == 0u);
            }
        }
        qwen4_hc_set_bf16_fused_p30_override_for_test(1);
        CHECK(qwen4_hc_bf16_fused_p30_launches_for_test() == 0u);  // run() reset it; replays never count
    }

    // ---- A4: back-to-back launches without a sync ----
    {
        qwen4_hc_set_bf16_fused_p30_override_for_test(1);
        std::vector<DeviceBuffer> hs, xs, is, wss;
        for (uint32_t T = 1u; T <= 6u; ++T) {
            hs.push_back(dalloc(uint64_t(T) * kN * 2u, false));
            xs.push_back(dalloc(uint64_t(T) * kH * 2u));
            is.push_back(dalloc(uint64_t(T) * kHC * 4u));
            wss.push_back(dalloc(hc_workspace_bytes(T)));
            upload_bytes(hs.back().view(), hpool.data(), uint64_t(T) * kN * 2u);
        }
        sync();
        qwen4_hc_set_bf16_fused_p30_override_for_test(1);
        for (uint32_t T = 1u; T <= 6u; ++T) {
            CHECK_OK(launch_hc_read(*gpu.st, bw, hs[T - 1u].view(), xs[T - 1u].view(), is[T - 1u].view(), wss[T - 1u].view(), T,
                                    kQ4RmsEps));
        }
        sync();
        for (uint32_t T = 1u; T <= 6u; ++T) {
            const HcOut       ref = run(bw, T, true, 0, 0u);
            const std::string tg  = "p30 A4 back-to-back T=" + std::to_string(T);
            same_vec(tg + " x", dl<uint16_t>(xs[T - 1u].view(), size_t(T) * kH), ref.x);
            same_vec(tg + " inj", dl<float>(is[T - 1u].view(), size_t(T) * kHC), ref.inj);
            CHECK(dl<uint64_t>(wss[T - 1u].view(0u, 8u), 1u)[0] == 0u);
        }
    }

    // ---- A5: not taken ----
    {
        constexpr uint32_t T = 25u;
        auto dh = dalloc(uint64_t(T) * kN * 2u), dx = dalloc(uint64_t(T) * kH * 2u), di = dalloc(uint64_t(T) * kHC * 4u);
        auto dws = dalloc(hc_workspace_bytes(T));
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        const DeviceView iv = di.view();
        qwen4_hc_set_bf16_fused_p30_override_for_test(1);
        CHECK(!hc_bf16_fused_p30_supported(bw, dh.view(), dx.view(), &iv, dws.view(), T));
        CHECK(!launch_hc_bf16_fused_p30(*gpu.st, bw, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps).ok());
        CHECK(!hc_bf16_fused_p30_supported(wb.hw, dh.view(), dx.view(), &iv, dws.view(), 8u));  // INT8 shadows: not the BF16 slot
        qwen4_hc_set_bf16_fused_p30_override_for_test(0);
        CHECK(!hc_bf16_fused_p30_supported(bw, dh.view(), dx.view(), &iv, dws.view(), 8u));
        qwen4_hc_set_bf16_fused_p30_override_for_test(1);
        qwen4_hc_reset_bf16_fused_p30_launches_for_test();
        CHECK_OK(launch_hc_read(*gpu.st, bw, dh.view(), dx.view(), iv, dws.view(), T, kQ4RmsEps));  // split path at T = 25
        sync();
        CHECK(qwen4_hc_bf16_fused_p30_launches_for_test() == 0u);
        const HcOut ref = run(bw, T, true, 0, 0u);
        same_vec("p30 A5 T=25 split x", dl<uint16_t>(dx.view(), size_t(T) * kH), ref.x);
    }
    return g_failures == f0;
}

// ==================================================================================================================== B. FITQ HC + ROUTER
bool fitq_router_test() {
    namespace pt = p24_w1_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_decode();  // the production legacy SIMT Class X dispatch (the P28 fused slot)
    set_mhc_dec_i8_p24_override(0);
    set_mhc_cu_p25_override(0);
    set_hc_wn_down_p25_override(0);
    set_dec_mhc_p2p_p23_override(0);
    set_hc_router_fuse_p28_override(1);

    Rng        rg(0x30F17C0ULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const HcWeights bw = bf16_view(wb.hw);

    auto dw    = dup(rand_bf16(rg, size_t(kE) * kH, 0.02));
    auto p28ws = dalloc(q4_hc_router_p28_ws_bytes());          // zeroed ONCE
    auto rws   = dalloc(q4_router_wmma_fused_w15_ws_bytes());  // zeroed ONCE
    std::vector<uint32_t> sgn(kH / 32u);
    for (auto& v : sgn) v = static_cast<uint32_t>(rg.u64() >> 32);
    auto                        dsgn  = dup(sgn);
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(16) * kN, 1.5);
    sync();

    struct Out {
        std::vector<uint16_t> x;
        std::vector<float>    inj, lg, wt, amax;
        std::vector<int32_t>  ids, suma;
        std::vector<int8_t>   a8;
        bool                  fused = false;
    };
    // mode 0 = separate reference sequence, 1 = launch_q4_fitq_hc_router_p30 with the P30 knob = p30.
    const auto run = [&](const HcWeights& w, uint32_t T, uint32_t rot_in, int mode, int p30) {
        Out  o;
        auto dh = dalloc(uint64_t(T) * kN * 2u, false), dx = dalloc(uint64_t(T) * kH * 2u, false);
        auto di = dalloc(uint64_t(T) * kHC * 4u, false), dws = dalloc(hc_workspace_bytes(T));
        auto dlg = dalloc(uint64_t(T) * kE * 4u, false), dids = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto dwt = dalloc(uint64_t(T) * kTopk * 4u, false);
        auto da8 = dalloc(uint64_t(T) * kH, false), dam = dalloc(uint64_t(T) * 4u, false), dsu = dalloc(uint64_t(T) * 4u, false);
        upload_bytes(dh.view(), hpool.data(), uint64_t(T) * kN * 2u);
        for (DeviceBuffer* b : {&dx, &di, &dlg, &dids, &dwt, &da8, &dam, &dsu}) CHECK_OK(gpu.st->memset_async(b->view(), 0xA5, b->size()));
        sync();
        const DeviceView iv = di.view();
        if (mode == 0) {
            CHECK_OK(launch_hc_read(*gpu.st, w, dh.view(), dx.view(), iv, dws.view(), T, kQ4RmsEps));
            CHECK_OK(launch_q4_router_topk_p20(*gpu.st, dx.view(), dw.view(), dlg.view(), dids.view(), dwt.view(), rws.view(), T, kE,
                                               uint32_t(kH), kTopk, true));
            kernels::launch_fitq_rotate_quant_a8(gpu.st->native_handle(), dx.view().dev_ptr, rot_in > 1u ? dsgn.view().dev_ptr : nullptr,
                                                 da8.view().dev_ptr, dam.view().dev_ptr, dsu.view().dev_ptr, T, uint32_t(kH), rot_in);
        } else {
            qwen4_set_fitq_hc_router_p30_override_for_test(p30);
            Q4HcRouterP28Args a;
            a.x          = dx.view();
            a.w_router   = dw.view();
            a.logits     = dlg.view();
            a.ids        = dids.view();
            a.wts        = dwt.view();
            a.ws         = p28ws.view();
            a.num_tokens = T;
            a.topk       = kTopk;
            a.renorm     = true;
            Q4FitqRotQuantP30 rq;
            rq.enabled = true;
            rq.sign_in = dsgn.view();
            rq.a_i8    = da8.view();
            rq.amax    = dam.view();
            rq.suma    = dsu.view();
            rq.rot_in  = rot_in;
            bool fu    = false;
            CHECK_OK(launch_q4_fitq_hc_router_p30(*gpu.st, w, dh.view(), dx.view(), &iv, dws.view(), T, kQ4RmsEps, a, &rq, &fu));
            o.fused = fu;
        }
        sync();
        o.x    = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.inj  = dl<float>(di.view(), size_t(T) * kHC);
        o.lg   = dl<float>(dlg.view(), size_t(T) * kE);
        o.ids  = dl<int32_t>(dids.view(), size_t(T) * kTopk);
        o.wt   = dl<float>(dwt.view(), size_t(T) * kTopk);
        o.a8   = dl<int8_t>(da8.view(), size_t(T) * kH);
        o.amax = dl<float>(dam.view(), size_t(T));
        o.suma = dl<int32_t>(dsu.view(), size_t(T));
        return o;
    };
    const auto same_out = [&](const std::string& tg, const Out& a, const Out& b) {
        same_vec(tg + " x", a.x, b.x);
        same_vec(tg + " inj", a.inj, b.inj);
        same_vec(tg + " logits", a.lg, b.lg);
        same_vec(tg + " ids", a.ids, b.ids);
        same_vec(tg + " weights", a.wt, b.wt);
        same_vec(tg + " a_i8", a.a8, b.a8);
        same_vec(tg + " amax", a.amax, b.amax);
        same_vec(tg + " suma", a.suma, b.suma);
    };
    const auto tickets = [&]() {
        const auto w = dl<uint32_t>(p28ws.view(0u, kQ4HcRouterP28ZeroBytes), size_t(kQ4HcRouterP28ZeroBytes / 4u));
        uint32_t   r = 0u;
        for (const uint32_t v : w) r |= v;
        return r;
    };

    for (const uint32_t rot_in : {1u, 128u}) {
        for (const uint32_t T : {1u, 4u, 8u, 16u}) {
            const std::string tg  = "p30 B T=" + std::to_string(T) + " rot_in=" + std::to_string(rot_in);
            const Out         ref = run(wb.hw, T, rot_in, 0, -1);
            qwen4_reset_fitq_hc_router_p30_launches_for_test();
            const Out on = run(wb.hw, T, rot_in, 1, 1);
            CHECK(on.fused);
            CHECK(qwen4_fitq_hc_router_p30_launches_for_test() == 1u && qwen4_fitq_hc_router_p30_fused_launches_for_test() == 1u);
            same_out(tg + " knob1", on, ref);
            const Out off = run(wb.hw, T, rot_in, 1, 0);
            CHECK(!off.fused);
            same_out(tg + " knob0", off, ref);
            CHECK(tickets() == 0u);
            // BF16 weights (no shadows): P30 BF16 fused HC (or the split path at the default knob) + the standalone router.
            qwen4_hc_set_bf16_fused_p30_override_for_test(0);
            const Out bref = run(bw, T, rot_in, 0, -1);
            qwen4_hc_set_bf16_fused_p30_override_for_test(1);
            const Out bon = run(bw, T, rot_in, 1, 1);
            CHECK(!bon.fused);
            same_out(tg + " bf16", bon, bref);
            qwen4_hc_set_bf16_fused_p30_override_for_test(-1);
            CHECK(tickets() == 0u);
        }
    }
    // Rejections: router.x != x_out, T = 17 (nothing enqueued).
    {
        auto dh = dalloc(uint64_t(17) * kN * 2u), dx = dalloc(uint64_t(17) * kH * 2u), di = dalloc(uint64_t(17) * kHC * 4u);
        auto dws = dalloc(hc_workspace_bytes(17u)), dlg = dalloc(uint64_t(17) * kE * 4u), dids = dalloc(uint64_t(17) * kTopk * 4u);
        auto dwt = dalloc(uint64_t(17) * kTopk * 4u);
        const DeviceView iv = di.view();
        Q4HcRouterP28Args a;
        a.x          = dlg.view();  // != x_out
        a.w_router   = dw.view();
        a.logits     = dlg.view();
        a.ids        = dids.view();
        a.wts        = dwt.view();
        a.ws         = p28ws.view();
        a.num_tokens = 4u;
        CHECK(!launch_q4_fitq_hc_router_p30(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), 4u, kQ4RmsEps, a).ok());
        a.x          = dx.view();
        a.num_tokens = 17u;
        CHECK(!launch_q4_fitq_hc_router_p30(*gpu.st, wb.hw, dh.view(), dx.view(), &iv, dws.view(), 17u, kQ4RmsEps, a).ok());
        sync();
    }
    return g_failures == f0;
}

// ==================================================================================================================== C. PULL SDMA
// Host reference: y = f32(x_rank0) + f32(x_rank1) (one F32 add), + RNE when bf16_out. Inputs are raw element bytes.
std::vector<uint8_t> host_sum(const std::vector<uint8_t>& x0, const std::vector<uint8_t>& x1, size_t ne, bool in_bf16, bool out_bf16) {
    std::vector<uint8_t> y(ne * (out_bf16 ? 2u : 4u));
    for (size_t i = 0; i < ne; ++i) {
        float a, b;
        if (in_bf16) {
            uint16_t ua, ub;
            std::memcpy(&ua, x0.data() + i * 2u, 2u);
            std::memcpy(&ub, x1.data() + i * 2u, 2u);
            a = b2f(ua);
            b = b2f(ub);
        } else {
            std::memcpy(&a, x0.data() + i * 4u, 4u);
            std::memcpy(&b, x1.data() + i * 4u, 4u);
        }
        const float s = a + b;
        if (out_bf16) {
            const uint16_t u = f2b(s);
            std::memcpy(y.data() + i * 2u, &u, 2u);
        } else {
            std::memcpy(y.data() + i * 4u, &s, 4u);
        }
    }
    return y;
}

std::vector<uint8_t> rand_elems(Rng& rg, size_t ne, bool bf16) {
    std::vector<uint8_t> v(ne * (bf16 ? 2u : 4u));
    for (size_t i = 0; i < ne; ++i) {
        float f = static_cast<float>(rg.gauss() * 2.0);
        if (i % 97u == 3u) f *= 3000.0f;
        if (i % 211u == 5u) f = 0.0f;
        if (bf16) {
            const uint16_t u = f2b(f);
            std::memcpy(v.data() + i * 2u, &u, 2u);
        } else {
            std::memcpy(v.data() + i * 4u, &f, 4u);
        }
    }
    return v;
}

uint64_t pull_counter(const k_p2p::P2PAllReduceState& s) {
    return dl<uint64_t>(s.ctrl.view(k_p2p::kP2PCtrlPullP30Offset, 8u), 1u)[0];
}

uint32_t err_word(const k_p2p::P2PAllReduceState& s) {
    uint32_t e = 0u;
    CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, s, &e));
    return e;
}

bool pull_loopback_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    k_p2p::p2p_set_prefill_mode_override_for_test(3);  // the bulk buffers + PRIVATE copy stream exist only while the mode >= 2
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(1);
    Rng            rg(0x30B011ULL);
    constexpr uint32_t PH = 2048u, PTmax = 513u;
    k_p2p::P2PAllReduceState st;
    CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 0, uint64_t(1024u) * PH * 4u, 8u, &st));
    st.spin_limit = 4000000u;
    CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
    CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    CHECK(st.pipe_connected);

    CHECK(k_p2p::p2p_pull_sdma_p30_supported(*gpu.st, st, 1u, PH));
    CHECK(k_p2p::p2p_pull_sdma_p30_supported(*gpu.st, st, PTmax, PH));
    CHECK(!k_p2p::p2p_pull_sdma_p30_supported(*gpu.st, st, 0u, PH));
    CHECK(!k_p2p::p2p_pull_sdma_p30_supported(*gpu.st, st, 4u, 12u));
    if (st.copy_stream != nullptr) CHECK(!k_p2p::p2p_pull_sdma_p30_supported(*st.copy_stream, st, 4u, PH));
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(0);
    CHECK(!k_p2p::p2p_pull_sdma_p30_supported(*gpu.st, st, 4u, PH));
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(1);
    {
        auto                          scratch = dalloc(256u);
        std::unique_ptr<HipGraphExec> gexec;
        CHECK_OK(gpu.st->begin_capture());
        const bool cap_ok = k_p2p::p2p_pull_sdma_p30_supported(*gpu.st, st, 256u, PH);
        CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
        CHECK_OK(gpu.st->end_capture(&gexec));
        CHECK(!cap_ok);  // never under capture
    }

    uint64_t calls = 0u;
    for (const uint32_t T : {1u, 7u, 256u, PTmax}) {
        const size_t ne = size_t(T) * PH;
        for (const bool in_bf16 : {true, false}) {
            const std::vector<uint8_t> x  = rand_elems(rg, ne, in_bf16);
            auto                       dx = dup(x);
            for (const bool out_bf16 : {true, false}) {
                const std::vector<uint8_t> ref = host_sum(x, x, ne, in_bf16, out_bf16);
                for (const bool inplace : {false, true}) {
                    if (inplace && in_bf16 != out_bf16) continue;
                    const std::string tg = "p30 C1 loopback T=" + std::to_string(T) + (in_bf16 ? " in=bf16" : " in=f32") +
                                           (out_bf16 ? " out=bf16" : " out=f32") + (inplace ? " inplace" : " landing");
                    auto dy   = dalloc(ref.size(), false);
                    auto dlan = dalloc(x.size(), false);
                    CHECK_OK(gpu.st->memset_async(dy.view(), 0xFF, ref.size()));
                    CHECK_OK(gpu.st->memset_async(dlan.view(), 0xEE, x.size()));
                    k_p2p::P2PPullSdmaArgs a;
                    a.input      = dx.view();
                    a.peer_input = dx.view();
                    a.landing    = inplace ? DeviceView{} : dlan.view();
                    a.y_out      = dy.view();
                    a.num_tokens = T;
                    a.hidden     = PH;
                    a.in_dtype   = in_bf16 ? k_p2p::P2PDType::BF16 : k_p2p::P2PDType::F32;
                    a.out_bf16   = out_bf16;
                    CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(*gpu.st, st, a));
                    ++calls;
                    sync();
                    CHECK(err_word(st) == 0u);
                    same_vec(tg, dl<uint8_t>(dy.view(), ref.size()), ref);
                }
            }
        }
    }
    CHECK(pull_counter(st) == calls);
    // Rejections enqueue nothing (the counter stays put).
    {
        const size_t ne = size_t(4u) * PH;
        auto         dx = dup(rand_elems(rg, ne, true)), dy = dalloc(ne * 2u);
        k_p2p::P2PPullSdmaArgs a;
        a.input      = dx.view();
        a.peer_input = dx.view();
        a.y_out      = dx.view();  // overlaps input
        a.num_tokens = 4u;
        a.hidden     = PH;
        CHECK(!k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(*gpu.st, st, a).ok());
        a.y_out    = dy.view();
        a.out_bf16 = false;  // null landing with different element sizes
        CHECK(!k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(*gpu.st, st, a).ok());
        a.out_bf16 = true;
        k_p2p::p2p_set_sdma_pull_p30_override_for_test(0);
        CHECK(!k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(*gpu.st, st, a).ok());
        k_p2p::p2p_set_sdma_pull_p30_override_for_test(1);
        a.num_tokens = 0u;  // symmetric no-op
        CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(*gpu.st, st, a));
        sync();
        CHECK(pull_counter(st) == calls);
        CHECK(err_word(st) == 0u);
    }
    // Pipe form: body(slice) runs after each slice's reduce (2 slices, T = 9 -> 5 + 4 tokens).
    {
        const size_t ne = size_t(9u) * PH;
        const auto   x  = rand_elems(rg, ne, true);
        auto         dx = dup(x), dy = dalloc(ne * 2u);
        k_p2p::P2PPullSdmaArgs a;
        a.input      = dx.view();
        a.peer_input = dx.view();
        a.y_out      = dy.view();
        a.num_tokens = 9u;
        a.hidden     = PH;
        std::vector<uint32_t> seen;
        CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_p30_pipe(*gpu.st, st, a, [&](uint32_t q, uint32_t off, uint32_t cnt) {
            seen.push_back(q);
            seen.push_back(off);
            seen.push_back(cnt);
            return Status::Ok();
        }));
        sync();
        CHECK(seen == (std::vector<uint32_t>{0u, 0u, 5u, 1u, 5u, 4u}));
        same_vec("p30 C1 pipe", dl<uint8_t>(dy.view(), ne * 2u), host_sum(x, x, ne, true, true));
        CHECK(err_word(st) == 0u);
    }
    sync();
    return g_failures == f0;
}

bool pull_dual_rank_test() {
    const int f0 = g_failures;
    Guard     guard;
    reset_all();
    k_p2p::p2p_set_prefill_mode_override_for_test(3);
    k_p2p::p2p_set_sdma_pull_p30_override_for_test(1);
    Rng                rg(0x30D0A1ULL);
    constexpr uint32_t PH = 512u;
    HipStream&         s0 = *gpu.st;
    HipStream&         s1 = gpu.dev->transfer_stream();
    k_p2p::P2PAllReduceState a0, a1;
    CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 0, 2ULL << 20, 8u, &a0));
    CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 1, 2ULL << 20, 8u, &a1));
    a0.spin_limit = a1.spin_limit = 4000000u;
    CHECK_OK(k_p2p::p2p_allreduce_connect(a0, a1));
    CHECK_OK(k_p2p::p2p_allreduce_reset(s0, a0, s1, a1));
    const bool ok0 = k_p2p::p2p_pull_sdma_p30_supported(s0, a0, 64u, PH);
    const bool ok1 = k_p2p::p2p_pull_sdma_p30_supported(s1, a1, 64u, PH);
    CHECK(ok0 && ok1);
    if (!(ok0 && ok1)) return false;

    constexpr uint32_t kIters = 32u;
    struct It {
        uint32_t             T = 0u;
        bool                 in_bf16 = true, out_bf16 = true;
        std::vector<uint8_t> x0, x1, ref;
        DeviceBuffer         dx0, dx1, dy0, dy1, dl0, dl1;
    };
    std::vector<It> its(kIters);
    // Interleaved main-channel AllReduce (BF16, 4096 elems) and row-exchange operands.
    const std::vector<uint16_t> m0 = rand_bf16(rg, 4096u, 1.0), m1 = rand_bf16(rg, 4096u, 1.0);
    auto dm0 = dup(m0), dm1 = dup(m1), dmo0 = dalloc(4096u * 2u), dmo1 = dalloc(4096u * 2u);
    const std::vector<uint16_t> r0 = rand_bf16(rg, 64u * PH, 1.0), r1 = rand_bf16(rg, 64u * PH, 1.0);
    auto dr0 = dup(r0), dr1 = dup(r1), drd0 = dalloc(64u * PH * 2u), drd1 = dalloc(64u * PH * 2u);
    const uint32_t Ts[4] = {1u, 3u, 64u, 300u};
    for (uint32_t i = 0u; i < kIters; ++i) {
        It& it      = its[i];
        it.T        = Ts[i % 4u];
        it.in_bf16  = (i / 4u) % 2u == 0u;
        it.out_bf16 = (i / 8u) % 2u == 0u;
        const size_t ne = size_t(it.T) * PH;
        it.x0  = rand_elems(rg, ne, it.in_bf16);
        it.x1  = rand_elems(rg, ne, it.in_bf16);
        it.ref = host_sum(it.x0, it.x1, ne, it.in_bf16, it.out_bf16);
        it.dx0 = dup(it.x0);
        it.dx1 = dup(it.x1);
        it.dy0 = dalloc(it.ref.size());
        it.dy1 = dalloc(it.ref.size());
        it.dl0 = dalloc(it.x0.size());
        it.dl1 = dalloc(it.x1.size());
    }
    sync();
    uint32_t main_calls = 0u, xchg_calls = 0u;
    for (uint32_t i = 0u; i < kIters; ++i) {
        It&                    it = its[i];
        k_p2p::P2PPullSdmaArgs p0, p1;
        p0.input      = it.dx0.view();
        p0.peer_input = it.dx1.view();
        p0.landing    = (i % 3u == 0u && it.in_bf16 == it.out_bf16) ? DeviceView{} : it.dl0.view();
        p0.y_out      = it.dy0.view();
        p0.num_tokens = it.T;
        p0.hidden     = PH;
        p0.in_dtype   = it.in_bf16 ? k_p2p::P2PDType::BF16 : k_p2p::P2PDType::F32;
        p0.out_bf16   = it.out_bf16;
        p1            = p0;
        p1.input      = it.dx1.view();
        p1.peer_input = it.dx0.view();
        p1.landing    = (i % 3u == 0u && it.in_bf16 == it.out_bf16) ? DeviceView{} : it.dl1.view();
        p1.y_out      = it.dy1.view();
        // Alternate the host enqueue order of the two ranks (the protocol is deadlock-free for either order).
        if (i % 2u == 0u) {
            CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(s0, a0, p0));
            CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(s1, a1, p1));
        } else {
            CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(s1, a1, p1));
            CHECK_OK(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(s0, a0, p0));
        }
        if (i % 4u == 1u) {  // main channel (fixed grid, parity protocol) on the same states
            k_p2p::P2PAllReduceArgs m;
            m.num_elems = 4096u;
            m.input     = dm0.view();
            m.output    = dmo0.view();
            CHECK_OK(k_p2p::launch_p2p_allreduce(s0, a0, m));
            m.input  = dm1.view();
            m.output = dmo1.view();
            CHECK_OK(k_p2p::launch_p2p_allreduce(s1, a1, m));
            ++main_calls;
        }
        if (i % 5u == 2u && k_p2p::p2p_rows_exchange_supported(s0, a0, 64u * PH * 2u, 64u * PH * 2u)) {  // bulk channel
            k_p2p::P2PRowExchangeArgs e0, e1;
            e0.send = dr0.view();
            e0.recv_dst = drd0.view();
            e0.send_bytes = e0.recv_bytes = 64u * PH * 2u;
            e1.send = dr1.view();
            e1.recv_dst = drd1.view();
            e1.send_bytes = e1.recv_bytes = 64u * PH * 2u;
            CHECK_OK(k_p2p::launch_p2p_exchange_rows_bf16(s0, a0, e0));
            CHECK_OK(k_p2p::launch_p2p_exchange_rows_bf16(s1, a1, e1));
            ++xchg_calls;
        }
    }
    CHECK_OK(s0.synchronize());
    CHECK_OK(s1.synchronize());
    CHECK(err_word(a0) == 0u);
    CHECK(err_word(a1) == 0u);
    CHECK(pull_counter(a0) == kIters && pull_counter(a1) == kIters);
    for (uint32_t i = 0u; i < kIters; ++i) {
        const It&         it = its[i];
        const std::string tg = "p30 C2 dual iter=" + std::to_string(i) + " T=" + std::to_string(it.T);
        const auto        y0 = dl<uint8_t>(it.dy0.view(), it.ref.size());
        const auto        y1 = dl<uint8_t>(it.dy1.view(), it.ref.size());
        same_vec(tg + " rank0 == host", y0, it.ref);
        same_vec(tg + " rank1 == host", y1, it.ref);
    }
    if (main_calls != 0u) {
        same_vec("p30 C2 main-channel rank0 == rank1", dl<uint16_t>(dmo0.view(), 4096u), dl<uint16_t>(dmo1.view(), 4096u));
    }
    if (xchg_calls != 0u) {
        same_vec("p30 C2 row exchange rank0 <- rank1", dl<uint16_t>(drd0.view(), 64u * PH), r1);
        same_vec("p30 C2 row exchange rank1 <- rank0", dl<uint16_t>(drd1.view(), 64u * PH), r0);
    }
    CHECK_OK(k_p2p::p2p_allreduce_reset(s0, a0, s1, a1));
    return g_failures == f0;
}

// ==================================================================================================================== D. PF_HC_SP_P30
bool sp_test() {
    namespace pt = p24_w1_test;
    const int f0 = g_failures;
    Guard     guard;
    pt::Guard pguard;
    reset_all();
    pt::pin_prefill_w16();
    qwen4_set_pf_hc_sp_p30_override_for_test(1);

    Rng        rg(0x305BULL);
    pt::HcBufs wb;
    pt::make_weights(rg, /*unit_gain=*/false, wb);
    const HcWeights&  hw = wb.hw;
    HipBlasLtContext& bl = gpu.dev->blaslt();

    for (const uint32_t T : {512u, 513u, 1024u, 2048u}) {
        uint32_t off[2] = {0u, 0u}, cnt[2] = {0u, 0u};
        CHECK(q4_hc_sp_split_p30(T, 0u, &off[0], &cnt[0]) && q4_hc_sp_split_p30(T, 1u, &off[1], &cnt[1]));
        const auto         h0 = rand_bf16(rg, size_t(T) * kN, 1.5);
        const auto         yb = rand_bf16(rg, size_t(T) * kH, 0.5);
        std::vector<float> inj0(size_t(T) * kHC);
        for (auto& g : inj0) g = static_cast<float>(0.1 + 1.8 * rg.uni());
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        auto           ws  = dalloc(wsb);
        auto           dyb = dup(yb);

        // ---- unsliced references ----
        auto dh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * kH * 2u), dxm = dalloc(size_t(T) * kH * 2u);
        CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, dh.view(), dx.view(), dinj.view(), ws.view(), T, kQ4RmsEps));
        CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, dh.view(), dxm.view(), ws.view(), T, kQ4RmsEps));
        auto dhw = dup(h0), dinjw = dup(inj0), dxw = dalloc(size_t(T) * kH * 2u);
        CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, dhw.view(), dyb.view(), Q4DType::BF16, dinjw.view(), dxw.view(), ws.view(), T,
                                        kQ4RmsEps));
        sync();
        const auto x_ref  = dl<uint16_t>(dx.view(), size_t(T) * kH);
        const auto xm_ref = dl<uint16_t>(dxm.view(), size_t(T) * kH);
        const auto i_ref  = dl<float>(dinj.view(), size_t(T) * kHC);
        const auto hw_ref = dl<uint16_t>(dhw.view(), size_t(T) * kN);
        const auto xw_ref = dl<uint16_t>(dxw.view(), size_t(T) * kH);
        const auto iw_ref = dl<float>(dinjw.view(), size_t(T) * kHC);

        // ---- the two rank slices into the full-T buffers (one GPU plays both ranks) ----
        auto sh = dup(h0), sinj = dup(inj0), sx = dalloc(size_t(T) * kH * 2u, false), sxm = dalloc(size_t(T) * kH * 2u, false);
        auto shw = dup(h0), sinjw = dup(inj0), sxw = dalloc(size_t(T) * kH * 2u, false);
        CHECK_OK(gpu.st->memset_async(sx.view(), 0xFF, sx.size()));
        CHECK_OK(gpu.st->memset_async(sxm.view(), 0xFF, sxm.size()));
        CHECK_OK(gpu.st->memset_async(sxw.view(), 0xFF, sxw.size()));
        sync();
        qwen4_reset_pf_hc_sp_p30_launches_for_test();
        for (uint32_t r = 0u; r < 2u; ++r) {
            const DeviceView iv  = sinj.view();
            const DeviceView ivw = sinjw.view();
            CHECK(hc_read_f_sp_p30_supported(hw, sh.view(), sx.view(), &iv, ws.view(), T, off[r], cnt[r]));
            CHECK_OK(launch_hc_read_f_sp_p30(*gpu.st, hw, sh.view(), sx.view(), &iv, ws.view(), T, off[r], cnt[r], kQ4RmsEps));
            CHECK_OK(launch_hc_read_f_sp_p30(*gpu.st, hw, sh.view(), sxm.view(), nullptr, ws.view(), T, off[r], cnt[r], kQ4RmsEps));
            CHECK(hc_write_read_f_sp_p30_supported(hw, shw.view(), dyb.view(), Q4DType::BF16, ivw, sxw.view(), ws.view(), T, off[r],
                                                   cnt[r]));
            CHECK_OK(launch_hc_write_read_f_sp_p30(*gpu.st, hw, shw.view(), dyb.view(), Q4DType::BF16, ivw, sxw.view(), ws.view(), T,
                                                   off[r], cnt[r], kQ4RmsEps));
        }
        sync();
        CHECK(qwen4_pf_hc_sp_p30_launches_for_test() == 6u);
        const std::string tg = "p30 D sp T=" + std::to_string(T);
        same_vec(tg + " read_f x", dl<uint16_t>(sx.view(), size_t(T) * kH), x_ref);
        same_vec(tg + " read_f inj", dl<float>(sinj.view(), size_t(T) * kHC), i_ref);
        same_vec(tg + " mixer_f x", dl<uint16_t>(sxm.view(), size_t(T) * kH), xm_ref);
        same_vec(tg + " write_read_f h", dl<uint16_t>(shw.view(), size_t(T) * kN), hw_ref);
        same_vec(tg + " write_read_f x", dl<uint16_t>(sxw.view(), size_t(T) * kH), xw_ref);
        same_vec(tg + " write_read_f inj", dl<float>(sinjw.view(), size_t(T) * kHC), iw_ref);
        CHECK(nonfinite_bf16(x_ref) == 0u);

        // ---- not taken: knob off / T < 512 ----
        const DeviceView iv = sinj.view();
        qwen4_set_pf_hc_sp_p30_override_for_test(0);
        CHECK(!hc_read_f_sp_p30_supported(hw, sh.view(), sx.view(), &iv, ws.view(), T, off[0], cnt[0]));
        CHECK(!launch_hc_read_f_sp_p30(*gpu.st, hw, sh.view(), sx.view(), &iv, ws.view(), T, off[0], cnt[0], kQ4RmsEps).ok());
        qwen4_set_pf_hc_sp_p30_override_for_test(1);
        CHECK(!hc_read_f_sp_p30_supported(hw, sh.view(), sx.view(), &iv, ws.view(), 511u, 0u, 255u));
        CHECK(qwen4_pf_hc_sp_p30_launches_for_test() == 6u);
    }
    return g_failures == f0;
}

} // namespace p30_test

bool qwen4_p30_mhc_p2p_gpu_test() {
    std::printf("[p30] fused BF16 HC (64-WG) / FITQ HC + router / lossless pull-SDMA AllReduce / PF_HC_SP_P30 property tests\n");
    const int f0 = g_failures;
    p30_test::Guard guard;
    CHECK(p30_test::knobs_test());
    CHECK(p30_test::bf16_fused_test());
    CHECK(p30_test::fitq_router_test());
    CHECK(p30_test::pull_loopback_test());
    CHECK(p30_test::pull_dual_rank_test());
    CHECK(p30_test::sp_test());
    std::printf("[p30] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
