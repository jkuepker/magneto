// models/qwen4/tests/test_p23_w2_nonmoe.inc -- [P23-W2] non-MoE decode: 1x T = 1 fused mHC write + RMSNorm + down
// (MAGNETO_Q4_DEC_MHC_P2P_P23) (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (gpu, sync, dalloc, dup, dl, upload_bytes, f2b, Rng, rand_bf16, uni_bf16, CHECK, CHECK_OK, check_bits) and AFTER
// test_p22_w3_mhc_dflash.inc (it uses the same unqualified qwen4 test hooks). It briefly CLOSES that anonymous namespace to (a)
// #include the standard headers it needs at FILE scope, (b) #include `../kernels/qwen4_mhc.hpp` and (c) forward-declare the qwen4 test
// hooks no header declares (verbatim copies of the definitions' signatures; repeating test_p22_w3's declarations is harmless), then
// reopens it. Wire it up (coordinator), after test_p22_w4_gdn_prefill.inc:
//
//     #include "test_p23_w2_nonmoe.inc"
//     ...
//     test_p23_w2_nonmoe_gpu();   // in main(), after test_p22_w3_mhc_dflash_gpu() (and any later P22 / P23 test)
//
// Every helper lives in the inner namespace `p23_w2_test`; every override this file touches is reset to -1 by an RAII guard (also on
// early exit / failed CHECKs).
//
// Asserts:
//   KNOBS.  MAGNETO_Q4_DEC_MHC_P2P_P23: override 0 / 1 / 7 / -1, getter, env default (on unless the env is exactly "0"), counter reset.
//   PARITY. launch_hc_write_read (production 1x Class X decode pins: P20 / P17 / DU64 / WMMA-exact / native w32 / MT_WMMA off,
//           T1_VEC16 / X_MTILE / FUSE_WRITE_NORM = 1; MT_OPT = 1 (rd4 commit twin) and MT_OPT = 0 (t1_vec16<4, true> commit))
//           at T = 1 on EVERY pool row (zero / subnormal / large-magnitude / all-negative residual rows, a 3e4 and an F32-subnormal
//           y element) with BF16 and F32 y: P23 = 1 vs 0 bit-identical h (in place), inj (new gains), x_out, hn (workspace + 0) and
//           dws (workspace + hn_bytes); T = 2, 3, 4, 5, 8, 9, 16 unchanged (P23 never engages). Counter: +1 per T = 1 call with the
//           knob on, 0 otherwise.
//   CHAIN.  4 consecutive write_reads on the SAME h / inj / workspace (each consuming the previous call's committed h' and gains),
//           P23 on == off, bit for bit after every call (proves the staged commit feeds the next half-layer correctly).
//   ROWS.   rows_exact: every row of a T = 4 / 8 call (P23 off: the unchanged T >= 2 path) == that row launched alone at T = 1
//           (P23 on: the fused pair).
//   GRAPH.  T = 1 write_read (BF16 and F32 y) captured once with P23 on (+1 at capture), 3 replays with fresh h / inj and a dirtied
//           workspace == the eager P23 = 0 result, bit for bit; replays never count.
//   FALLBK. A workspace without the staging region (hc_workspace_bytes(1) < hc_write_read_workspace_bytes(1)) takes the unfused
//           path: +0 counter and the same bits.
//   TP=2.   launch_hc_norm_w32_x + launch_hc_read_from_hn (the post-norm half of the TP = 2 decode) is untouched by the knob: on == off,
//           +0 counter.
//   P2P.    [TP = 2 L2 warm-up] single-GPU loopback P2P state, 1wg dispatch pinned (mode 2, legacy and shard, wide off),
//           T = 1 / 2 / 4 / 8 / 16, F32 and BF16 wire: launch_p2p_allreduce_hc_write_norm WITH P2PHcWriteNormArgs::l2_warm0 / 1 =
//           W_down / W_up INT8 shadows, knob on vs off (and knob on WITHOUT ranges): h' / hn and the following launch_hc_read_from_hn
//           x / inj / d are bit-identical, error word 0, the 1wg seq line advanced exactly for indices [0, T * G) (warm-up blocks
//           never touch the protocol), warm-up counter +1 only with knob on AND ranges set.
//   PF_MHC. MAGNETO_Q4_PF_MHC_P23: Class F W16 INT8 prefill (P21 slot) read_f / mixer_f / write_read_f (BF16 + F32 y) at T = 2048 /
//           2049 / 2111: kWPf = 1 vs 0 bit-identical x / h / inj / r_inv / d; P21 counter unchanged; P23 counter +1 per call with the
//           knob on; HipGraph capture + 2 replays == eager.
//   QSA.    MAGNETO_Q4_PF_QSA_P23: grouped sparse QSA prefill in the W15 / W17 slot, P23 = 1 vs 0 (pinned W15 dispatch) BIT-IDENTICAL
//           (dense ramp, exact-dense <= 2051 groups, 2048..2052 straddles, S = 2100 / 4096 sparse tails, ragged multi-seq, empty /
//           3-key / foreign-slot / padding rows, page_tokens 16), TP = 1 (16 / 2) and TP = 2 (8 / 1), BF16 KV, plus FP8 / INT8 KV
//           through Qwen4StatePool (the raw-code K prefetch path); kW17 heaviest-first == ascending; counters (W15 / W17 slot
//           counters still +1, P23 +1 / 0); QSA exact-dense gate: P23 vs launch_gqa_dense_attn_gate within max(5e-4, W15's own
//           rel_l2); vs the serial reference 5e-3; production default dispatch == P23 == pinned W15; HipGraph capture + replays.
//   GDN.    MAGNETO_Q4_PF_GDN_P23: launch_gdn_chunk64_prefill (P19 1024-token slicing forced on), qk pair-repeated q / k
//           (GdnDims::qk_repeated_by_ratio), TP = 2 (8 / 16) and TP = 1 (16 / 32), T = 1100 / 2048 / 4096: P23 = 1 vs 0 BIT-IDENTICAL o
//           and final recurrent FP32 S; P23 pair-prep counter == expected slices; non-repeated q / k with the flag set: P23 really
//           engages (workspace differs) and flag false keeps it off (bit-identical, counter 0).
// Cross-file dependency: test_p21_w1_gqa.inc / test_p22_w4_gdn_prefill.inc helpers are NOT used (self-contained); the hooks declared
// below duplicate their declarations (legal).
// Not covered here (needs tatooine): rocprofv3 launch count / gap time of the wired 1x decode, ISA PRIV / VSP / SSP audit of
// k_hc_write_norm_down_x_i8_t1_p23 / k_hc_up_mix_x_i8_rd4_vec16_cm_p23 / k_gqa_sparse_wmma_grouped_p23 /
// k_hc_norm_down_wmma_i8_p21<.., true>, end-to-end T = 0 parity (spec off vs mtp / dflash), a real 2-GPU P2P run of the warm-up.

} // namespace
// Standard headers (FILE scope, idempotent if already included).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_mhc.hpp"
#include "p2p_allreduce.hpp"
namespace magneto::qwen4 {
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_dec_w12_override_for_test(int mode);
void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
// Class F prefill pins (test_p21_w3_mhc_p2p.inc declares the same).
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;
void     qwen4_hc_set_prefill_w8_override_for_test(int mode);
void     qwen4_hc_set_prefill_w10_override_for_test(int mode);
void     qwen4_hc_set_down_w12_override_for_test(int mode);
void     qwen4_hc_set_up_w13_override_for_test(int mode);
void     qwen4_hc_set_down_w13_override_for_test(int mode);
void     qwen4_hc_set_write_down_w14_override_for_test(int mode);
// GQA hooks (qwen4_gqa_wmma.hip; test_p21_w1_gqa.inc declares the pre-P23 ones).
void     qwen4_gqa_set_pf_qsa_p23_override_for_test(int mode);
int      qwen4_gqa_get_pf_qsa_p23_override_for_test();
bool     qwen4_gqa_pf_qsa_p23_enabled_for_test();
uint64_t qwen4_gqa_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_set_splitd_p21_override_for_test(int mode);
void     qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode);
void     gqa_wmma_set_7b_opt_override_for_test(int mode);
void     gqa_wmma_set_w5_opt_override_for_test(int mode);
void     gqa_wmma_set_9c_sq_lds_override_for_test(int mode);
void     gqa_wmma_set_9d_qcache_override_for_test(int mode);
void     gqa_wmma_set_w12_override_for_test(int mode);
void     qwen4_gqa_set_w10_override_for_test(int mode);
void     gqa_wmma_set_qpack_w14_override_for_test(int mode);
void     qwen4_gqa_set_w15_override_for_test(int mode);
uint64_t qwen4_gqa_w15_launches_for_test();
void     qwen4_gqa_reset_w15_launches_for_test();
void     qwen4_gqa_set_w16_override_for_test(int mode);
void     qwen4_gqa_set_w17_override_for_test(int mode);
uint64_t qwen4_gqa_w17_launches_for_test();
void     qwen4_gqa_reset_w17_launches_for_test();
// GDN (qwen4_gdn_wmma.hip).
void qwen4_gdn_set_subchunk_p19_override_for_test(int mode);
} // namespace magneto::qwen4
namespace {
namespace p23_w2_test {

constexpr size_t kH  = kQ4Hidden;     // 2048
constexpr size_t kHC = kQ4HcCount;    // 4
constexpr size_t kLR = kQ4HcLowrank;  // 256
constexpr size_t kN  = kHC * kH;      // 8192

struct Guard {
    ~Guard() {
        set_dec_mhc_p2p_p23_override(-1);
        set_pf_mhc_p23_override(-1);
        set_mhc_down_occ_p21_override(-1);
        qwen4_gqa_set_pf_qsa_p23_override_for_test(-1);
        qwen4_gdn_set_pf_p23_override_for_test(-1);
        qwen4_gdn_set_subchunk_p19_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_dec_mhc_p2p_p23_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_shard_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_wide_p20_override_for_test(-1);
        ::magneto::k_p2p::p2p_set_1wg_prefetch_override_for_test(-1);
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
        qwen4_gqa_set_splitd_p21_override_for_test(-1);
        qwen4_gqa_set_sparse_bq32_p20_override_for_test(-1);
        qwen4_gqa_set_w17_override_for_test(-1);
        gqa_wmma_set_7b_opt_override_for_test(-1);
        gqa_wmma_set_w5_opt_override_for_test(-1);
        qwen4_gqa_set_w10_override_for_test(-1);
        gqa_wmma_set_9c_sq_lds_override_for_test(-1);
        gqa_wmma_set_9d_qcache_override_for_test(-1);
        gqa_wmma_set_w12_override_for_test(-1);
        gqa_wmma_set_qpack_w14_override_for_test(-1);
        qwen4_gqa_set_w16_override_for_test(-1);
        qwen4_gqa_set_w15_override_for_test(-1);
        qwen4_mhc_set_down_wmma_p20_override_for_test(-1);
        qwen4_mhc_set_up_wmma_p20_override_for_test(-1);
        q4_set_hc_dec_wmma_p17_override_for_test(-1);
        qwen4_hc_set_du_64wg_p17_override_for_test(-1);
        hc_set_mt_opt_override_for_test(-1);
        hc_set_mt_wmma_override_for_test(-1);
        hc_set_fuse_write_norm_override_for_test(-1);
        hc_set_wmma_exact_override_for_test(-1);
        hc_set_int8_direct_override_for_test(-1);
        hc_set_t1_vec16_override_for_test(-1);
        hc_set_x_mtile_override_for_test(-1);
    }
};

// Production 1x Class X decode pins (everything that could route T = 1 away from the vec16 SIMT pair is off); the T >= 2 down / up
// slots (W12 / W15 / P18 / P21 / P22 knobs) stay at their env / defaults. mt_opt = 1: rd4 up + mix (P23: its commit twin); 0:
// k_hc_up_mix_x_i8_t1_vec16<4> (P23: <4, true>).
void pin_decode(int mt_opt) {
    qwen4_mhc_set_down_wmma_p20_override_for_test(0);
    qwen4_mhc_set_up_wmma_p20_override_for_test(0);
    q4_set_hc_dec_wmma_p17_override_for_test(0);
    qwen4_hc_set_du_64wg_p17_override_for_test(0);
    hc_set_wmma_exact_override_for_test(0);
    hc_set_int8_direct_override_for_test(0);
    hc_set_mt_wmma_override_for_test(0);
    hc_set_t1_vec16_override_for_test(1);
    hc_set_x_mtile_override_for_test(1);
    hc_set_mt_opt_override_for_test(mt_opt);
    hc_set_fuse_write_norm_override_for_test(1);
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Every output of one launch_hc_write_read over T token rows.
struct WrOut {
    std::vector<uint16_t> h, x;
    std::vector<float>    inj, hn, dws;
};

bool same_wr(const WrOut& a, const WrOut& b) {
    return same_bytes(a.h, b.h) && same_bytes(a.x, b.x) && same_bytes(a.inj, b.inj) && same_bytes(a.hn, b.hn) &&
           same_bytes(a.dws, b.dws);
}

bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

// rel_l2 (+ nonfinite count) of BF16 `got` vs `ref`.
struct Diff {
    double rel       = 0.0;
    size_t nonfinite = 0;
};
Diff diff_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    Diff         d;
    double       num = 0.0, den = 0.0;
    const size_t n   = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const double x = double(b2f(got[i])), y = double(b2f(ref[i]));
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++d.nonfinite;
            continue;
        }
        num += (x - y) * (x - y);
        den += y * y;
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    return d;
}

uint64_t fnv_bytes(const std::vector<uint8_t>& v) {
    uint64_t h = 1469598103934665603ULL;
    for (const uint8_t b : v) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
}

// Class F W16 prefill pins (== test_p21_w3_mhc_p2p.inc pin_prefill(1)): T >= 2048 reaches the P21 down slot.
void pin_prefill_w16() {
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
    qwen4_hc_set_prefill_i8_w16_override_for_test(1);
}

} // namespace p23_w2_test

// ==================================================================================================================== P2P: TP=2 warm-up
[[maybe_unused]] void p23w2_p2p_test(const HcWeights& hx, Rng& rg) {
    namespace pt = p23_w2_test;
    namespace kp = ::magneto::k_p2p;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(32) * kH * 4u, 1u, &st));
    st.spin_limit = 4000000u;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));

    struct R {
        std::vector<uint16_t> h, x;
        std::vector<float>    hn, inj, d;
        std::vector<uint64_t> seq;
        uint64_t              warm = 0;
        uint32_t              err  = 0;
    };
    bool all_ok = true;
    for (const int shard : {0, 1}) {
        for (const uint32_t T : {1u, 2u, 4u, 8u, 16u}) {
            for (const bool wire : {false, true}) {
                std::vector<float> xs(size_t(T) * kH), injs(size_t(T) * kHC);
                for (float& v : xs) v = static_cast<float>(rg.gauss() * 0.5);
                for (float& v : injs) v = static_cast<float>(0.1 + 1.8 * rg.uni());
                const std::vector<uint16_t> hs = rand_bf16(rg, size_t(T) * kN, 1.5);
                const uint64_t              wsb = hc_write_read_workspace_bytes(T);
                const uint64_t              hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
                const auto run = [&](int knob, bool ranges) {
                    R r;
                    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
                    kp::p2p_set_1wg_override_for_test(2);
                    kp::p2p_set_1wg_shard_override_for_test(shard);
                    kp::p2p_set_1wg_wide_p20_override_for_test(0);
                    kp::p2p_set_dec_mhc_p2p_p23_override_for_test(knob);
                    kp::p2p_reset_dec_mhc_p2p_p23_warm_launches_for_test();
                    auto dx = dup(xs), dh = dup(hs), dinj = dup(injs), ws = dalloc(wsb), dxo = dalloc(size_t(T) * kH * 2u);
                    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                    CHECK_OK(gpu.st->memset_async(dxo.view(), 0xFFu, uint64_t(T) * kH * 2u));
                    kp::P2PHcWriteNormArgs a;
                    a.input      = dx.view();
                    a.h          = dh.view();
                    a.inj        = dinj.view();
                    a.norm_w     = hx.norm_w;
                    a.hn         = ws.view(0, uint64_t(T) * kN * 4u);
                    a.num_tokens = T;
                    a.eps        = 1e-6f;
                    a.wire_bf16  = wire;
                    if (ranges) {
                        a.l2_warm0       = hx.w_down_i8.dev_ptr;
                        a.l2_warm0_bytes = hx.w_down_i8.size;
                        a.l2_warm1       = hx.w_up_i8.dev_ptr;
                        a.l2_warm1_bytes = hx.w_up_i8.size;
                    }
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a));
                    CHECK_OK(launch_hc_read_from_hn(*gpu.st, hx, dxo.view(), dinj.view(), ws.view(), T));
                    sync();
                    r.warm = kp::p2p_dec_mhc_p2p_p23_warm_launches_for_test();
                    r.h    = dl<uint16_t>(dh.view(), size_t(T) * kN);
                    r.hn   = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
                    r.x    = dl<uint16_t>(dxo.view(), size_t(T) * kH);
                    r.inj  = dl<float>(dinj.view(), size_t(T) * kHC);
                    r.d    = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
                    const uint64_t off = shard != 0 ? kp::kP2PCtrlSeq1wgShardOffset : kp::kP2PCtrlSeq1wgOffset;
                    r.seq = dl<uint64_t>(st.ctrl.view(off, kp::kP2P1wgMaxIndices * 8u), kp::kP2P1wgMaxIndices);
                    CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &r.err));
                    return r;
                };
                const R      off  = run(0, true);
                const R      on   = run(1, true);
                const R      bare = run(1, false);
                const uint32_t g  = kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T);  // overrides still applied
                bool seq_ok = true;
                for (uint32_t i = 0; i < kp::kP2P1wgMaxIndices; ++i) {
                    const uint64_t want = i < T * g ? 1u : 0u;
                    seq_ok = seq_ok && on.seq[i] == want && off.seq[i] == want && bare.seq[i] == want;
                }
                const auto same_r = [](const R& a, const R& b) {
                    return pt::same_bytes(a.h, b.h) && pt::same_bytes(a.hn, b.hn) && pt::same_bytes(a.x, b.x) &&
                           pt::same_bytes(a.inj, b.inj) && pt::same_bytes(a.d, b.d);
                };
                const bool ok = same_r(on, off) && same_r(bare, off) && on.err == 0u && off.err == 0u && bare.err == 0u &&
                                seq_ok && on.warm == 1u && off.warm == 0u && bare.warm == 0u;
                if (!ok) {
                    std::fprintf(stderr,
                                 "  FAIL p23w2 p2p warm shard=%d T=%u wire=%d: bits %d/%d err %u/%u/%u seq %d warm %llu/%llu/%llu\n",
                                 shard, T, int(wire), int(same_r(on, off)), int(same_r(bare, off)), on.err, off.err, bare.err,
                                 int(seq_ok), static_cast<unsigned long long>(on.warm), static_cast<unsigned long long>(off.warm),
                                 static_cast<unsigned long long>(bare.warm));
                }
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }
    kp::p2p_set_1wg_override_for_test(-1);
    kp::p2p_set_1wg_shard_override_for_test(-1);
    kp::p2p_set_1wg_wide_p20_override_for_test(-1);
    kp::p2p_set_dec_mhc_p2p_p23_override_for_test(-1);
    std::printf("  P2P 1wg hc_write_norm + L2 warm-up (loopback, legacy / shard, T = 1..16, F32 / BF16 wire): bits / seq / err "
                "unchanged, warm counter: %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== PF_MHC
[[maybe_unused]] void p23w2_pf_mhc_test(const HcWeights& hw, Rng& rg) {
    namespace pt = p23_w2_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    HipBlasLtContext& bl = gpu.dev->blaslt();
    constexpr uint32_t          kPool = 2111u;
    const std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    std::vector<float>          injpool(size_t(kPool) * kHC), yfpool(size_t(kPool) * kH);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);

    struct Out {
        std::vector<uint16_t> h, x;
        std::vector<float>    inj, rinv, d;
    };
    struct Bufs {
        DeviceBuffer h, x, inj, y, ws;
    };
    // kind: 0 read_f (inj), 1 mixer_f, 2 write_read_f BF16 y, 3 write_read_f F32 y.
    const auto make = [&](uint32_t T, int kind) {
        Bufs           b;
        const uint64_t wsb = hc_class_f_workspace_bytes(T);
        b.h   = dalloc(uint64_t(T) * kN * 2u, false);
        b.x   = dalloc(uint64_t(T) * kH * 2u, false);
        b.inj = dalloc(uint64_t(T) * kHC * 4u, false);
        b.y   = dalloc(uint64_t(T) * kH * 4u, false);
        b.ws  = dalloc(wsb, false);
        CHECK_OK(gpu.st->memset_async(b.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xFFu, wsb));
        sync();
        upload_bytes(b.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
        upload_bytes(b.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
        if (kind == 2) upload_bytes(b.y.view(), ybpool.data(), uint64_t(T) * kH * 2u);
        if (kind == 3) upload_bytes(b.y.view(), yfpool.data(), uint64_t(T) * kH * 4u);
        return b;
    };
    const auto enqueue = [&](const Bufs& b, uint32_t T, int kind) {
        const DeviceView hv = b.h.view(0, uint64_t(T) * kN * 2u), xv = b.x.view(0, uint64_t(T) * kH * 2u);
        const DeviceView iv = b.inj.view(0, uint64_t(T) * kHC * 4u);
        if (kind == 0) {
            CHECK_OK(launch_hc_read_f(*gpu.st, bl, hw, hv, xv, iv, b.ws.view(), T, kQ4RmsEps));
        } else if (kind == 1) {
            CHECK_OK(launch_hc_mixer_f(*gpu.st, bl, hw, hv, xv, b.ws.view(), T, kQ4RmsEps));
        } else {
            const bool bf = kind == 2;
            CHECK_OK(launch_hc_write_read_f(*gpu.st, bl, hw, hv, b.y.view(0, uint64_t(T) * kH * (bf ? 2u : 4u)),
                                            bf ? Q4DType::BF16 : Q4DType::F32, iv, xv, b.ws.view(), T, kQ4RmsEps));
        }
    };
    const auto collect = [&](const Bufs& b, uint32_t T, int kind) {
        Out            o;
        const uint64_t rb = q4_align256(uint64_t(T) * 16u);
        o.h               = dl<uint16_t>(b.h.view(0, uint64_t(T) * kN * 2u), size_t(T) * kN);
        o.x               = dl<uint16_t>(b.x.view(0, uint64_t(T) * kH * 2u), size_t(T) * kH);
        if (kind != 1) o.inj = dl<float>(b.inj.view(0, uint64_t(T) * kHC * 4u), size_t(T) * kHC);
        o.rinv = dl<float>(b.ws.view(0, uint64_t(T) * 16u), size_t(T) * 4u);
        o.d    = dl<float>(b.ws.view(rb, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        return o;
    };
    const auto same_out = [](const Out& a, const Out& b) {
        return pt::same_bytes(a.h, b.h) && pt::same_bytes(a.x, b.x) && pt::same_bytes(a.inj, b.inj) &&
               pt::same_bytes(a.rinv, b.rinv) && pt::same_bytes(a.d, b.d);
    };

    bool all_ok = true;
    pt::pin_prefill_w16();
    set_mhc_down_occ_p21_override(1);
    for (const uint32_t T : {2048u, 2049u, 2111u}) {
        for (const int kind : {0, 1, 2, 3}) {
            if (kind == 2 && T != 2049u) continue;  // BF16 y: one tail shape
            Out out[2];
            for (const int p23 : {0, 1}) {
                set_pf_mhc_p23_override(p23);
                Bufs b = make(T, kind);
                reset_mhc_down_occ_p21_launches();
                reset_pf_mhc_p23_launches();
                enqueue(b, T, kind);
                sync();
                const bool cnt_ok = get_mhc_down_occ_p21_launches() == 1u && get_pf_mhc_p23_launches() == uint64_t(p23);
                if (!cnt_ok) std::fprintf(stderr, "  FAIL p23w2 pf_mhc counters T=%u kind=%d p23=%d\n", T, kind, p23);
                CHECK(cnt_ok);
                all_ok = all_ok && cnt_ok;
                out[p23] = collect(b, T, kind);
            }
            const bool same = same_out(out[1], out[0]);
            if (!same) std::fprintf(stderr, "  FAIL p23w2 PF_MHC_P23=1 vs 0 T=%u kind=%d: outputs differ\n", T, kind);
            CHECK(same);
            all_ok = all_ok && same;
        }
    }
    // HipGraph: write_read_f (F32 y) at T = 2048 with the knob on, captured once, 2 replays with fresh h / inj == eager knob off.
    {
        const uint32_t T = 2048u;
        set_pf_mhc_p23_override(0);
        Bufs eb = make(T, 3);
        enqueue(eb, T, 3);
        sync();
        const Out eager = collect(eb, T, 3);
        set_pf_mhc_p23_override(1);
        Bufs gb = make(T, 3);
        reset_pf_mhc_p23_launches();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(gb, T, 3);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(get_pf_mhc_p23_launches() == 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 2; ++rep) {
                upload_bytes(gb.h.view(), hpool.data(), uint64_t(T) * kN * 2u);
                upload_bytes(gb.inj.view(), injpool.data(), uint64_t(T) * kHC * 4u);
                CHECK_OK(gpu.st->memset_async(gb.x.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const bool ok = same_out(collect(gb, T, 3), eager);
                if (!ok) std::fprintf(stderr, "  FAIL p23w2 pf_mhc graph replay %d != eager\n", rep);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        CHECK(get_pf_mhc_p23_launches() == 1u);  // replays never count
    }
    set_pf_mhc_p23_override(-1);
    set_mhc_down_occ_p21_override(-1);
    std::printf("  PF_MHC_P23 (P21 down W prefetch) == P21 (read_f / mixer_f / write_read_f, T = 2048 / 2049 / 2111) + graph: %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== QSA
[[maybe_unused]] void p23w2_qsa_test() {
    namespace pt = p23_w2_test;
    std::printf("[p23-w2] QSA k_gqa_sparse_wmma_grouped_p23 (pipelined W15 / W17) vs W15 / W17: 0-bit, exact-dense, KV 0 / 1 / 2\n");
    Rng                rng(0x23A5A1ULL);
    const size_t       HD     = 256;
    const size_t       stride = kSelStride;
    CHECK(stride >= 2051u);

    const char* const kEnvG[] = {"MAGNETO_Q4_PF_QSA_P23",   "MAGNETO_Q4_GQA_SPLITD_P21", "MAGNETO_Q4_GQA_SPARSE_BQ32_P20",
                                 "MAGNETO_Q4_GQA_W15",      "MAGNETO_Q4_GQA_W16",        "MAGNETO_Q4_GQA_W17",
                                 "MAGNETO_Q4_GQA_QPACK_W14", "MAGNETO_Q4_GQA_W12",       "MAGNETO_Q4_GQA_W10",
                                 "MAGNETO_Q4_GQA_W5_OPT",   "MAGNETO_Q4_QSA_7B_OPT",     "MAGNETO_Q4_QSA_SQ_LDS",
                                 "MAGNETO_Q4_QSA_Q_CACHE",  "MAGNETO_Q4_GQA_SPARSE_OPT"};
    bool env_unset = true;
    for (const char* e : kEnvG) env_unset = env_unset && !pt::env_set(e);

    // knobs
    {
        bool ok = true;
        qwen4_gqa_set_pf_qsa_p23_override_for_test(0);
        ok = ok && !qwen4_gqa_pf_qsa_p23_enabled_for_test() && qwen4_gqa_get_pf_qsa_p23_override_for_test() == 0;
        qwen4_gqa_set_pf_qsa_p23_override_for_test(5);
        ok = ok && qwen4_gqa_pf_qsa_p23_enabled_for_test() && qwen4_gqa_get_pf_qsa_p23_override_for_test() == 1;
        qwen4_gqa_set_pf_qsa_p23_override_for_test(-1);
        const char* e = std::getenv("MAGNETO_Q4_PF_QSA_P23");
        ok = ok && qwen4_gqa_get_pf_qsa_p23_override_for_test() == -1 &&
             qwen4_gqa_pf_qsa_p23_enabled_for_test() == !(e != nullptr && std::strcmp(e, "0") == 0);
        qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
        ok = ok && qwen4_gqa_pf_qsa_p23_launches_for_test() == 0u;
        CHECK(ok);
        std::printf("  knob PF_QSA_P23 (override -1 / 0 / 1, default on, counter reset): %s\n", ok ? "PASS" : "FAIL");
    }

    // p23: P23 override; pin: the pinned W15 slot (else every legacy override -1 = production default); w17: W17 override.
    const auto set_gqa = [](int p23, bool pin, int w17) {
        gqa_wmma_set_7b_opt_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_w5_opt_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w10_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9c_sq_lds_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_9d_qcache_override_for_test(pin ? 0 : -1);
        gqa_wmma_set_w12_override_for_test(pin ? 1 : -1);
        gqa_wmma_set_qpack_w14_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w16_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w15_override_for_test(pin ? 1 : -1);
        qwen4_gqa_set_sparse_bq32_p20_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_splitd_p21_override_for_test(pin ? 0 : -1);
        qwen4_gqa_set_w17_override_for_test(w17);
        qwen4_gqa_set_pf_qsa_p23_override_for_test(p23);
    };
    const auto reset_gqa = [&]() { set_gqa(-1, false, -1); };

    struct Seq {
        int32_t len, pos0, slot;
    };
    struct GCase {
        std::vector<int32_t> cu, pos, slot, cnt, sel;
        size_t               T = 0;
    };
    struct GOut {
        std::vector<uint16_t> out;
        uint64_t              p23 = 0, w15 = 0, w17 = 0;
    };
    const auto sparse_list = [](int32_t p, int32_t shift) {
        std::vector<int32_t> lst;
        for (int32_t base = shift; base + 128 <= p - 8; base += 128) {
            for (int32_t dd = 0; dd < 32; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 40; dd < 48; ++dd) lst.push_back(base + dd);
            for (int32_t dd = 56; dd < 60; ++dd) lst.push_back(base + dd);
            lst.push_back(base + 70);
            lst.push_back(base + 93);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };
    const auto rand_list = [&rng](int32_t p) {
        std::vector<int32_t> lst;
        const double         dens = std::min(0.3, 1000.0 / double(std::max(1, p)));
        for (int32_t j = 0; j < p - 8; ++j) {
            if (rng.uni() < dens) lst.push_back(j);
        }
        for (int32_t kq = std::max(0, p - 7); kq <= p; ++kq) lst.push_back(kq);
        return lst;
    };
    // pos <= 2050 -> exact dense list [0 .. p]; else structured / random sparse lists. special: empty list (i = 4), 3-key list
    // (i = 7), foreign-slot row (i = 9), padding token (i = 3) in sequences of >= 20 tokens.
    const auto build = [&](const std::vector<Seq>& seqs, bool special) {
        GCase c;
        c.cu.push_back(0);
        for (const auto& s : seqs) c.cu.push_back(c.cu.back() + s.len);
        c.T = size_t(c.cu.back());
        c.pos.resize(c.T);
        c.slot.resize(c.T);
        c.cnt.assign(c.T, 0);
        c.sel.assign(c.T * stride, 0x7FFFFFFF);
        size_t t = 0;
        for (const auto& s : seqs) {
            for (int32_t i = 0; i < s.len; ++i, ++t) {
                c.pos[t]  = s.pos0 + i;
                c.slot[t] = s.slot;
                if (special && s.len >= 20 && i == 9) c.slot[t] = 1 - s.slot;
                if (special && s.len >= 20 && i == 3) {
                    c.pos[t]  = -1;
                    c.slot[t] = -1;
                    continue;
                }
                const int32_t        p = c.pos[t];
                std::vector<int32_t> lst;
                if (p <= 2050) {
                    lst.resize(size_t(p) + 1u);
                    std::iota(lst.begin(), lst.end(), 0);
                } else if (special && i == 4) {
                    // empty list
                } else if (special && i == 7) {
                    lst = {p - 2, p - 1, p};
                } else if ((t % 5u) == 3u) {
                    lst = rand_list(p);
                } else {
                    lst = sparse_list(p, ((t / 2u) % 2u) ? int32_t(t % 4u) * 32 : 0);
                }
                CHECK(lst.size() <= stride);
                std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                c.cnt[t] = int32_t(lst.size());
            }
        }
        return c;
    };
    const auto run_gqa = [&](int p23, bool pin, int w17, const GqaDims& gd, size_t T, const Q4Batch& b, const PagedKvView& kv,
                             const DeviceView& q, const DeviceView& g, const DeviceView& sel, const DeviceView& cnt) {
        const uint64_t ob  = uint64_t(T) * gd.num_q_heads * HD * 2u;
        auto           out = dalloc(ob, false);
        auto           ws  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
        CHECK_OK(gpu.st->memset_async(out.view(), 0xFF, ob));
        set_gqa(p23, pin, w17);
        qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
        qwen4_gqa_reset_w15_launches_for_test();
        qwen4_gqa_reset_w17_launches_for_test();
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out.view(), ws.view(), false));
        sync();
        GOut o;
        o.p23 = qwen4_gqa_pf_qsa_p23_launches_for_test();
        o.w15 = qwen4_gqa_w15_launches_for_test();
        o.w17 = qwen4_gqa_w17_launches_for_test();
        reset_gqa();
        o.out = dl<uint16_t>(out.view(), size_t(ob / 2u));
        return o;
    };

    bool all_ok = true;
    // One case: P23 (1) vs W15 (0) on the pinned slot, ascending order, default dispatch, serial ref, exact-dense gate, graph.
    const auto verify = [&](const std::string& tag, const GqaDims& gd, const GCase& c, const Q4Batch& b, const PagedKvView& kv,
                            const DeviceView& q, const DeviceView& g, const DeviceView& sel, const DeviceView& cnt, bool dense_only,
                            bool graph) {
        const size_t T    = c.T;
        const GOut   w15  = run_gqa(0, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const GOut   p23  = run_gqa(1, true, -1, gd, T, b, kv, q, g, sel, cnt);
        const GOut   asc  = run_gqa(1, true, 0, gd, T, b, kv, q, g, sel, cnt);
        const bool   cnt_ok = w15.p23 == 0u && w15.w15 == 1u && p23.p23 == 1u && p23.w15 == 1u && asc.p23 == 1u && asc.w15 == 1u &&
                            asc.w17 == 0u && p23.w17 == w15.w17;
        if (!cnt_ok) std::fprintf(stderr, "  FAIL p23w2 qsa counters (%s)\n", tag.c_str());
        CHECK(cnt_ok);
        check_bits(("p23w2 qsa P23 == W15 (" + tag + ")").c_str(), p23.out.data(), w15.out.data(), w15.out.size() * 2u);
        check_bits(("p23w2 qsa P23 ascending == W15 (" + tag + ")").c_str(), asc.out.data(), w15.out.data(), w15.out.size() * 2u);
        bool ok = cnt_ok && pt::same_bytes(p23.out, w15.out) && pt::same_bytes(asc.out, w15.out);
        if (env_unset) {  // production default dispatch: every override -1 -> P23 in the W15 slot
            const GOut df = run_gqa(-1, false, -1, gd, T, b, kv, q, g, sel, cnt);
            check_bits(("p23w2 qsa default dispatch == W15 (" + tag + ")").c_str(), df.out.data(), w15.out.data(),
                       w15.out.size() * 2u);
            CHECK(df.p23 == 1u && df.w15 == 1u);
            ok = ok && df.p23 == 1u && pt::same_bytes(df.out, w15.out);
        }
        const size_t nq = gd.num_q_heads;
        auto         dref = dalloc(T * nq * HD * 2u);
        // W15 / P23 filter foreign-slot tokens inside each 16-token sequence group (`tok_slot[r] == slot`), while
        // `launch_gqa_paged_attn_gate_ref` reads `tok_slot[t]` unconditionally per row. Normalize foreign-slot rows to `-1`
        // for the serial ref check while keeping `b` unmodified for `P23 == W15`.
        std::vector<int32_t> ref_slot = c.slot;
        bool                 ref_mod  = false;
        for (size_t s = 0; s + 1u < c.cu.size(); ++s) {
            for (int32_t g0 = c.cu[s]; g0 < c.cu[s + 1u]; g0 += 16) {
                const int32_t g1 = std::min(c.cu[s + 1u], g0 + 16);
                int32_t       gslot = -1;
                for (int32_t r = g0; r < g1; ++r) {
                    if (gslot < 0 && c.slot[size_t(r)] >= 0 && c.pos[size_t(r)] >= 0) gslot = c.slot[size_t(r)];
                }
                for (int32_t r = g0; r < g1; ++r) {
                    if (gslot >= 0 && c.slot[size_t(r)] != gslot && c.slot[size_t(r)] >= 0) {
                        ref_slot[size_t(r)] = -1;
                        ref_mod             = true;
                    }
                }
            }
        }
        if (ref_mod) {
            auto bt_ref = make_batch(c.cu, std::vector<int32_t>(c.cu.size() - 1u, -1), std::vector<int32_t>(T, -1), c.pos,
                                     ref_slot);
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, bt_ref.b, gd, q, g, kv, sel, cnt, uint32_t(stride),
                                                    dref.view()));
        } else {
            CHECK_OK(launch_gqa_paged_attn_gate_ref(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), dref.view()));
        }
        sync();
        check_close("p23w2 qsa P23 vs serial ref (" + tag + ")", p23.out, dl<uint16_t>(dref.view(), T * nq * HD), 5e-3, -1);
        if (dense_only) {  // QSA exact-dense gate (contexts <= 2051, full lists): sparse path == dense attention
            auto ddense = dalloc(T * nq * HD * 2u), dws = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b, gd, q, g, kv, ddense.view(), dws.view(), false));
            sync();
            const auto     dr  = dl<uint16_t>(ddense.view(), T * nq * HD);
            const pt::Diff dp  = pt::diff_bf16(p23.out, dr);
            const pt::Diff dw  = pt::diff_bf16(w15.out, dr);
            const bool     okd = dp.nonfinite == 0u && dp.rel <= std::max(5e-4, dw.rel);
            std::printf("  %s p23w2 qsa exact-dense %s: P23 vs dense rel_l2=%.3e (W15 %.3e)\n", okd ? "ok  " : "FAIL", tag.c_str(),
                        dp.rel, dw.rel);
            CHECK(okd);
            ok = ok && okd;
        }
        if (graph) {
            const uint64_t                ob    = uint64_t(T) * nq * HD * 2u;
            auto                          out_g = dalloc(ob, false);
            auto                          ws_g  = dalloc(gqa_attn_workspace_bytes(uint32_t(T), gd));
            std::unique_ptr<HipGraphExec> exec;
            set_gqa(1, true, -1);
            qwen4_gqa_reset_pf_qsa_p23_launches_for_test();
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b, gd, q, g, kv, sel, cnt, uint32_t(stride), out_g.view(), ws_g.view(),
                                                false));
            CHECK_OK(gpu.st->end_capture(&exec));
            reset_gqa();
            CHECK(qwen4_gqa_pf_qsa_p23_launches_for_test() == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    CHECK_OK(gpu.st->memset_async(out_g.view(), 0xFF, ob));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto gr = dl<uint16_t>(out_g.view(), size_t(ob / 2u));
                    check_bits(("p23w2 qsa graph replay == W15 (" + tag + ")").c_str(), gr.data(), w15.out.data(),
                               w15.out.size() * 2u);
                    ok = ok && pt::same_bytes(gr, w15.out);
                }
            }
            CHECK(qwen4_gqa_pf_qsa_p23_launches_for_test() == 1u);  // replays never count
        }
        all_ok = all_ok && ok;
    };

    // ---- BF16 paged KV, TP=1 (16 / 2) and TP=2 (8 / 1) ----
    for (const bool tp1 : {true, false}) {
        GqaDims gd{};
        gd.num_q_heads  = tp1 ? 16u : 8u;
        gd.num_kv_heads = tp1 ? 2u : 1u;
        const size_t      nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        const std::string tp = tp1 ? "TP=1 (16/2)" : "TP=2 (8/1)";
        const uint32_t    max_pages = 17u;  // 17 * 256 = 4352 > 4096
        const size_t      kn        = size_t(2) * max_pages * 256u * nkv * 256u;
        const auto        kinit = rand_bf16(rng, kn, 1.0), vinit = rand_bf16(rng, kn, 1.0);
        KvDev             kvd = make_kv(2, max_pages, &kinit, &vinit, uint32_t(nkv));
        struct Named {
            std::string      name;
            std::vector<Seq> seqs;
            bool             special, dense_only, graph;
        };
        const std::vector<Named> cases = {
            {"T=16 dense @0", {{16, 0, 0}}, false, true, false},
            {"T=33 dense @0", {{33, 0, 0}}, false, true, false},
            {"T=255 dense @0", {{255, 0, 0}}, false, true, false},
            {"T=2051 dense @0 (ctx 2051)", {{2051, 0, 0}}, false, true, false},
            {"T=48 dense pos 2003..2050", {{48, 2003, 0}}, false, true, tp1},
            {"T=2100 @0 (dense ramp + sparse tail)", {{2100, 0, 0}}, false, false, !tp1},
            {"T=17 pos 2035..2051 (1 sparse row)", {{17, 2035, 0}}, false, false, false},
            {"T=40 pos 2016..2055", {{40, 2016, 0}}, false, false, false},
            {"T=47 S=2100", {{47, 2100 - 47, 0}}, false, false, false},
            {"T=70 S=4096", {{70, 4096 - 70, 0}}, false, false, tp1},
            {"ragged {65,127,320}", {{65, 0, 0}, {127, 1900, 1}, {320, 2500, 0}}, false, false, false},
            {"mixed special rows", {{22, 2990, 0}, {21, 4000, 1}, {17, 2045, 0}}, true, false, false},
        };
        for (const auto& nc : cases) {
            const GCase  c  = build(nc.seqs, nc.special);
            const size_t T  = c.T;
            const auto   qh = rand_bf16(rng, T * nq * HD, 1.0), gh = rand_bf16(rng, T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(nc.seqs.size(), -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify(nc.name + " " + tp, gd, c, bt.b, kvd.view, dq.view(), dg.view(), dsel.view(), dcnt.view(),
                   nc.dense_only && !nc.special, nc.graph);
        }
        // page_tokens = 16 (non-pow2-aligned page crossings in the merged tiles).
        {
            const uint32_t pgt = 16u, mp = 4096u / pgt + 1u;
            const size_t   kn16 = size_t(2) * mp * pgt * nkv * 256u;
            const auto     k16 = rand_bf16(rng, kn16, 1.0), v16 = rand_bf16(rng, kn16, 1.0);
            KvDev          kv16 = make_kv(2, mp, &k16, &v16, uint32_t(nkv), pgt);
            const GCase    c    = build({{37, 2464, 0}, {40, 2016, 1}, {18, 100, 1}}, false);
            const size_t   T    = c.T;
            const auto     qh = rand_bf16(rng, T * nq * HD, 1.0), gh = rand_bf16(rng, T * nq * HD, 1.5);
            auto bt = make_batch(c.cu, std::vector<int32_t>(3, -1), std::vector<int32_t>(T, -1), c.pos, c.slot);
            auto dq = dup(qh), dg = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            verify("page_tokens=16 mixed " + tp, gd, c, bt.b, kv16.view, dq.view(), dg.view(), dsel.view(), dcnt.view(), false,
                   false);
        }
    }

    // ---- FP8 / INT8 KV through Qwen4StatePool (the raw-code K register prefetch path), TP=2 (8 / 1) ----
    for (int mode = 1; mode < 3; ++mode) {
        constexpr uint32_t S = 2560u;
        GqaDims            gd{};
        gd.num_q_heads  = 8u;
        gd.num_kv_heads = 1u;
        const size_t     nq = gd.num_q_heads, nkv = gd.num_kv_heads;
        Qwen4StateConfig sc;
        sc.tp = 1; sc.num_slots = 2; sc.max_model_len = S; sc.page_tokens = 16; sc.num_pages = 2u * (S / 16u);
        sc.spec_rows = 0; sc.enable_snapshots = true;
        sc.num_linear_layers = 1; sc.gdn_nk_local = 1; sc.gdn_nv_local = 1;
        sc.num_ple_layers = 1; sc.ple_channels = 8; sc.num_full_layers = 1; sc.num_mtp_layers = 0;
        sc.nkv_local = uint32_t(nkv); sc.qsa_enabled = true;
        sc.kv_fp8 = mode == 1; sc.kv_q8 = mode == 2;
        HipDevice* devs[1] = {gpu.dev.get()};
        std::unique_ptr<Qwen4StatePool> pool;
        CHECK_OK(Qwen4StatePool::create(sc, std::span<HipDevice* const>(devs, 1), &pool));
        if (!pool) continue;
        CHECK_OK(pool->allocate_slot(0));
        CHECK_OK(pool->ensure_capacity(0, S));
        const PagedKvView kvp = pool->kv(0, 0);
        const auto qg = rand_bf16(rng, size_t(S) * nq * 2u * HD, 1.2);
        const auto kr = rand_bf16(rng, size_t(S) * nkv * HD, 1.3), vr = rand_bf16(rng, size_t(S) * nkv * HD, 1.1);
        const auto qw = uni_bf16(rng, HD, -0.4, 0.4), kw = uni_bf16(rng, HD, -0.4, 0.4);
        auto dqg = dup(qg), dkk = dup(kr), dvv = dup(vr), dqw = dup(qw), dkw = dup(kw);
        const uint64_t qrow_b = uint64_t(nq) * HD * 2u;
        auto dqa = dalloc(S * qrow_b), dga = dalloc(S * qrow_b);
        auto bfill = make_batch({0, int32_t(S)}, {-1}, std::vector<int32_t>(S, -1), iota_i(S), std::vector<int32_t>(S, 0));
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, bfill.b, gd, dqg.view(), dkk.view(), dvv.view(), dqw.view(), dkw.view(), kvp,
                                              dqa.view(), dga.view()));
        sync();
        const auto qall = dl<uint16_t>(dqa.view(), size_t(S) * nq * HD);
        const auto gall = dl<uint16_t>(dga.view(), size_t(S) * nq * HD);
        struct Sub {
            const char* name;
            uint32_t    p0, n;
            bool        dense, graph;
        };
        const Sub subs[] = {{"sparse T=20 @2540", S - 20u, 20u, false, mode == 2},
                            {"dense T=20 @2031..2050", 2031u, 20u, true, false},
                            {"straddle T=40 @2016..2055", 2016u, 40u, false, mode == 1}};
        for (const Sub& sb : subs) {
            GCase c;
            c.cu = {0, int32_t(sb.n)};
            c.T  = sb.n;
            c.pos.resize(c.T);
            c.slot.assign(c.T, 0);
            c.cnt.assign(c.T, 0);
            c.sel.assign(c.T * stride, 0x7FFFFFFF);
            for (size_t t = 0; t < c.T; ++t) {
                c.pos[t]                = int32_t(sb.p0 + t);
                const int32_t        ps = c.pos[t];
                std::vector<int32_t> lst;
                if (ps <= 2050) {
                    lst.resize(size_t(ps) + 1u);
                    std::iota(lst.begin(), lst.end(), 0);
                } else {
                    lst = (t % 5u) == 3u ? rand_list(ps) : sparse_list(ps, int32_t(t % 4u) * 32);
                }
                std::copy(lst.begin(), lst.end(), c.sel.begin() + static_cast<std::ptrdiff_t>(t * stride));
                c.cnt[t] = int32_t(lst.size());
            }
            std::vector<uint16_t> qh(c.T * nq * HD), gh(c.T * nq * HD);
            for (size_t t = 0; t < c.T; ++t) {
                std::memcpy(&qh[t * nq * HD], &qall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
                std::memcpy(&gh[t * nq * HD], &gall[size_t(c.pos[t]) * nq * HD], nq * HD * 2u);
            }
            auto dqt = dup(qh), dgt = dup(gh), dsel = dup(c.sel), dcnt = dup(c.cnt);
            auto bt  = make_batch(c.cu, std::vector<int32_t>(1, -1), std::vector<int32_t>(c.T, -1), c.pos, c.slot);
            verify(std::string(mode == 1 ? "kv_fp8 " : "kv_q8 ") + sb.name, gd, c, bt.b, kvp, dqt.view(), dgt.view(), dsel.view(),
                   dcnt.view(), sb.dense, sb.graph);
        }
    }
    reset_gqa();
    std::printf("  PF_QSA_P23 == W15 / W17 bit for bit (BF16 / FP8 / INT8 KV, TP=1 / TP=2, dense / sparse / special rows) + "
                "exact-dense + serial ref + graph: %s\n",
                all_ok ? "PASS" : "FAIL");
}

// ==================================================================================================================== GDN
[[maybe_unused]] void p23w2_gdn_test() {
    namespace pt = p23_w2_test;
    std::printf("[p23-w2] GDN PF_GDN_P23 (pair prep alone, P19 slicing, W17 scan): 0-bit o / S, counters, engagement probe\n");
    const char* const kEnv[] = {"MAGNETO_Q4_GDN_PREFILL_SUBCHUNK", "MAGNETO_Q4_GDN_FAST_PREFILL", "MAGNETO_Q4_GDN_FP16_WMMA",
                                "MAGNETO_Q4_GDN_FP16_RC",          "MAGNETO_Q4_GDN_PREP_OPT",     "MAGNETO_Q4_GDN_PREP_WMMA_LP",
                                "MAGNETO_Q4_GDN_PREP_WMMA_P",      "MAGNETO_Q4_GDN_PREP_WMMA3_P", "MAGNETO_Q4_GDN_W7_OPT",
                                "MAGNETO_Q4_GDN_W8_OPT",           "MAGNETO_Q4_GDN_W9_PREP",      "MAGNETO_Q4_GDN_W10_PREP",
                                "MAGNETO_Q4_GDN_PREP_W13",         "MAGNETO_Q4_GDN_SCAN_W12",     "MAGNETO_Q4_GDN_W15",
                                "MAGNETO_Q4_GDN_W16",              "MAGNETO_Q4_GDN_W17",          "MAGNETO_Q4_GDN_PREP_WMMA_P20",
                                "MAGNETO_Q4_GDN_SCAN_OPT_P20",     "MAGNETO_Q4_GDN_SCAN_P22",     "MAGNETO_Q4_GDN_SUBCHUNK_P19"};
    bool counts_ok = true;
    for (const char* e : kEnv) counts_ok = counts_ok && !pt::env_set(e);
    if (!counts_ok) std::printf("  note p23-w2: a GDN dispatch env var is set: launch-count / engagement checks skipped\n");

    // knobs
    {
        bool ok = true;
        qwen4_gdn_set_pf_p23_override_for_test(0);
        ok = ok && qwen4_gdn_get_pf_p23_override_for_test() == 0;
        qwen4_gdn_set_pf_p23_override_for_test(9);
        ok = ok && qwen4_gdn_get_pf_p23_override_for_test() == 1;
        qwen4_gdn_set_pf_p23_override_for_test(-1);
        const char* e = std::getenv("MAGNETO_Q4_PF_GDN_P23");
        ok = ok && qwen4_gdn_get_pf_p23_override_for_test() == -1 &&
             qwen4_gdn_pf_p23_env_enabled_for_test() == (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
        qwen4_gdn_reset_pf_p23_launches_for_test();
        ok = ok && qwen4_gdn_pf_p23_prep_launches_for_test() == 0u;
        CHECK(ok);
        std::printf("  knob PF_GDN_P23 (override -1 / 0 / 1, default off, counter reset): %s\n", ok ? "PASS" : "FAIL");
    }

    // Expected pair-prep launches: P19 1024-token slices (T >= 1076 here), a slice takes the pair kernel iff ceil(len / 64) * nk >= 128.
    const auto expected_pairs = [](size_t T, size_t nk) {
        uint64_t cnt = 0u;
        for (size_t b = 0; b < T; b += 1024u) {
            const size_t len = std::min<size_t>(1024u, T - b);
            if (((len + 63u) / 64u) * nk >= 128u) ++cnt;
        }
        return cnt;
    };
    const auto repeat_qk = [](GdnIn& in, size_t T, const GdnDims& d) {
        const size_t nv = d.num_v_heads, nk = d.num_k_heads, HD = d.head_dim, ratio = nv / nk;
        for (size_t t = 0; t < T; ++t) {
            for (size_t h = 0; h < nv; ++h) {
                const size_t src = h - h % ratio;
                if (src == h) continue;
                std::memcpy(&in.q[(t * nv + h) * HD], &in.q[(t * nv + src) * HD], HD * sizeof(float));
                std::memcpy(&in.k[(t * nv + h) * HD], &in.k[(t * nv + src) * HD], HD * sizeof(float));
            }
        }
    };

    struct C {
        const char* tag;
        uint32_t    nk, nv, T;
        int32_t     in_rec;
        bool        rep, flag;  // q / k pair-repeated data; GdnDims::qk_repeated_by_ratio
    };
    const C cases[] = {
        {"TP=2 T=1100", 8u, 16u, 1100u, 0, true, true},
        {"TP=2 T=2048 fresh", 8u, 16u, 2048u, -1, true, true},
        {"TP=2 T=4096", 8u, 16u, 4096u, 0, true, true},
        {"TP=1 T=1100 fresh", 16u, 32u, 1100u, -1, true, true},
        {"TP=1 T=2048", 16u, 32u, 2048u, 0, true, true},
        {"TP=1 T=4096", 16u, 32u, 4096u, 0, true, true},
        {"probe TP=2 T=2048 non-repeated, flag 1", 8u, 16u, 2048u, -1, false, true},
        {"probe TP=2 T=2048 non-repeated, flag 0", 8u, 16u, 2048u, -1, false, false},
    };
    Rng  rng(0x23D6A1ULL);
    bool all_ok = true;
    for (const C& tc : cases) {
        GdnDims d;
        d.num_k_heads          = tc.nk;
        d.num_v_heads          = tc.nv;
        d.qk_repeated_by_ratio = tc.flag;
        const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD, T = tc.T;
        const uint64_t rec = uint64_t(SZ) * 4u;
        auto           dstate = dalloc(2u * rec, false);
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);
        const SlotStateView sv{dstate.view(), rec};
        GdnIn in = gdn_gen(rng, T, d);
        if (tc.rep) repeat_qk(in, T, d);
        GdnDev               dvi = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        so[T - 1u] = 1;
        auto           bt   = make_batch({0, int32_t(T)}, {tc.in_rec}, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
        auto           ws   = dalloc(wsb, false);
        auto           o    = dalloc(T * orow, false);
        struct Res {
            std::vector<uint16_t> o;
            std::vector<float>    s;
            uint64_t              ws_hash = 0, pairs = 0;
        };
        const auto run = [&](int p23) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            CHECK_OK(gpu.st->memset_async(o.view(), 0xFF, T * orow));
            CHECK_OK(gpu.st->memset_async(dstate.view(rec, rec), 0xFF, rec));
            qwen4_gdn_set_pf_p23_override_for_test(p23);
            qwen4_gdn_set_subchunk_p19_override_for_test(1);
            qwen4_gdn_reset_pf_p23_launches_for_test();
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dvi.q.view(0, T * qrow), dvi.k.view(0, T * qrow),
                                                dvi.v.view(0, T * qrow), dvi.beta.view(0, T * brow), dvi.g.view(0, T * brow), sv,
                                                o.view(), ws.view()));
            sync();
            Res r;
            r.pairs = qwen4_gdn_pf_p23_prep_launches_for_test();
            qwen4_gdn_set_pf_p23_override_for_test(-1);
            qwen4_gdn_set_subchunk_p19_override_for_test(-1);
            r.o       = dl<uint16_t>(o.view(), T * ROW);
            r.s       = dl<float>(dstate.view(rec, rec), SZ);
            r.ws_hash = pt::fnv_bytes(dl<uint8_t>(ws.view(), wsb));
            return r;
        };
        const Res off = run(0);
        const Res on  = run(1);
        bool      ok  = off.pairs == 0u;
        if (tc.rep) {
            // Contract-respecting data: o / S / W / U / P bit-identical.
            ok = ok && pt::same_bytes(on.o, off.o) && pt::same_bytes(on.s, off.s) && on.ws_hash == off.ws_hash;
            if (counts_ok) ok = ok && on.pairs == expected_pairs(T, tc.nk);
        } else if (counts_ok) {
            // Engagement probe: flag set on NON-repeated q / k -> the pair kernel really runs (W / U differ); flag off -> W17 kept.
            ok = ok && (tc.flag ? (on.ws_hash != off.ws_hash && on.pairs == expected_pairs(T, tc.nk))
                                : (on.ws_hash == off.ws_hash && pt::same_bytes(on.o, off.o) && on.pairs == 0u));
        }
        std::printf("  %s p23w2 gdn %s: o %s, S %s, workspace %s, pair preps %llu\n", ok ? "ok  " : "FAIL", tc.tag,
                    pt::same_bytes(on.o, off.o) ? "==" : "!=", pt::same_bytes(on.s, off.s) ? "==" : "!=",
                    on.ws_hash == off.ws_hash ? "==" : "!=", static_cast<unsigned long long>(on.pairs));
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    std::printf("  PF_GDN_P23 0-bit o / final S + counters + probe: %s\n", all_ok ? "PASS" : "FAIL");
}

[[maybe_unused]] void test_p23_w2_nonmoe_gpu() {
    namespace pt = p23_w2_test;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    std::printf("[p23-w2] 1x T = 1 fused mHC write + RMSNorm + down + commit up + mix (MAGNETO_Q4_DEC_MHC_P2P_P23)\n");
    pt::Guard guard;
    Rng       rg(0x23B2D00DULL);

    // ================================================================================================ KNOBS
    {
        bool ok = true;
        set_dec_mhc_p2p_p23_override(0);
        ok = ok && !q4_dec_mhc_p2p_p23_enabled() && get_dec_mhc_p2p_p23_override() == 0;
        set_dec_mhc_p2p_p23_override(7);
        ok = ok && q4_dec_mhc_p2p_p23_enabled() && get_dec_mhc_p2p_p23_override() == 1;
        set_dec_mhc_p2p_p23_override(1);
        ok = ok && q4_dec_mhc_p2p_p23_enabled() && get_dec_mhc_p2p_p23_override() == 1;
        set_dec_mhc_p2p_p23_override(-1);
        const char* e = std::getenv("MAGNETO_Q4_DEC_MHC_P2P_P23");
        ok = ok && get_dec_mhc_p2p_p23_override() == -1 &&
             q4_dec_mhc_p2p_p23_enabled() == (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
        reset_dec_mhc_p2p_p23_launches();
        ok = ok && get_dec_mhc_p2p_p23_launches() == 0u;
        CHECK(ok);
        std::printf("  knob DEC_MHC_P2P_P23 (override -1 / 0 / 1, getter, default off, counter reset): %s\n", ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ MHC
    const auto nw_b = uni_bf16(rg, kN, -0.5, 1.0);
    const auto wd_b = rand_bf16(rg, kLR * kN, 1.0 / std::sqrt(static_cast<double>(kN)));
    const auto wu_b = rand_bf16(rg, kN * kLR, 3.0 / std::sqrt(static_cast<double>(kLR)));
    const auto wi_b = rand_bf16(rg, kHC * kN, 3.0 / std::sqrt(static_cast<double>(kN)));
    auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
    auto       dwd_i8 = dalloc(kLR * kN), dwd_s = dalloc(kLR * 4u), dwu_i8 = dalloc(kN * kLR), dwu_s = dalloc(kN * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(kLR), uint32_t(kN)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(kN), uint32_t(kLR)));
    sync();
    const HcWeights hx{dnw.view(),    dwd.view(),   dwu.view(),   dwi.view(),   dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(), uint32_t(kH), uint32_t(kHC), uint32_t(kLR)};

    // Input pools (rows 0..31) with edge rows: zero, subnormal, large-magnitude and all-negative residual rows.
    constexpr uint32_t    kPool = 32u;
    std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
    for (size_t i = 0; i < kN; ++i) {
        hpool[size_t(2) * kN + i] = 0u;                                                                     // zero row
        hpool[size_t(5) * kN + i] = static_cast<uint16_t>(((i & 1u) ? 0x8000u : 0u) | (1u + (i % 127u)));  // subnormals
        hpool[size_t(7) * kN + i] =
            f2b(static_cast<float>((i & 1u) ? -1.0 : 1.0) * (1.0e4f + static_cast<float>(i % 97u) * 211.0f));
        hpool[size_t(11) * kN + i] = static_cast<uint16_t>(hpool[size_t(11) * kN + i] | 0x8000u);  // all negative
    }
    std::vector<float> injpool(size_t(kPool) * kHC), yfpool(size_t(kPool) * kH);
    for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
    for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
    yfpool[size_t(13) * kH + 3] = 3.0e4f;
    yfpool[size_t(13) * kH + 4] = -2.5e-39f;  // F32 subnormal y
    const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);

    const auto rows_h = [&](uint32_t r0, uint32_t T) {
        return std::vector<uint16_t>(hpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kN),
                                     hpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kN));
    };
    const auto rows_i = [&](uint32_t r0, uint32_t T) {
        return std::vector<float>(injpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kHC),
                                  injpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kHC));
    };
    const auto rows_yb = [&](uint32_t r0, uint32_t T) {
        return std::vector<uint16_t>(ybpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kH),
                                     ybpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kH));
    };
    const auto rows_yf = [&](uint32_t r0, uint32_t T) {
        return std::vector<float>(yfpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kH),
                                  yfpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kH));
    };

    // One launch_hc_write_read of pool rows [r0, r0 + T) on fresh buffers (workspace / x_out pre-dirtied with 0xFF).
    // full_ws = false: a workspace WITHOUT the staging region (hc_workspace_bytes only).
    const auto run_wr = [&](uint32_t r0, uint32_t T, bool bf, bool full_ws) {
        pt::WrOut      o;
        const uint64_t wsb      = full_ws ? hc_write_read_workspace_bytes(T) : hc_workspace_bytes(T);
        const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
        auto           dh = dup(rows_h(r0, T)), di = dup(rows_i(r0, T)), dx = dalloc(size_t(T) * kH * 2u);
        auto           dyb = dup(rows_yb(r0, T));
        auto           dyf = dup(rows_yf(r0, T));
        auto           ws  = dalloc(wsb);
        CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
        CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
        CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh.view(), bf ? dyb.view() : dyf.view(), bf ? Q4DType::BF16 : Q4DType::F32,
                                      di.view(), dx.view(), ws.view(), T));
        sync();
        o.h   = dl<uint16_t>(dh.view(), size_t(T) * kN);
        o.x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
        o.inj = dl<float>(di.view(), size_t(T) * kHC);
        o.hn  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
        o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
        return o;
    };

    // ------------------------------------------------------------------------------------------------ PARITY + counters
    {
        bool all_ok = true;
        for (const int mt_opt : {1, 0}) {
            pt::pin_decode(mt_opt);
            for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u}) {
                std::vector<uint32_t> starts;
                if (T == 1u) {
                    for (uint32_t r = 0u; r < kPool; ++r) starts.push_back(r);
                } else {
                    starts = {0u, kPool - T};
                }
                for (const uint32_t r0 : starts) {
                    for (const bool bf : {true, false}) {
                        set_dec_mhc_p2p_p23_override(0);
                        reset_dec_mhc_p2p_p23_launches();
                        const pt::WrOut off     = run_wr(r0, T, bf, true);
                        const uint64_t  got_off = get_dec_mhc_p2p_p23_launches();
                        set_dec_mhc_p2p_p23_override(1);
                        reset_dec_mhc_p2p_p23_launches();
                        const pt::WrOut on     = run_wr(r0, T, bf, true);
                        const uint64_t  got_on = get_dec_mhc_p2p_p23_launches();
                        const uint64_t  want   = (T == 1u) ? 1u : 0u;
                        const bool      cnt_ok = got_off == 0u && got_on == want;
                        if (!cnt_ok) {
                            std::fprintf(stderr, "  FAIL p23w2 counters mt_opt=%d T=%u r0=%u bf=%d: off %llu (want 0) on %llu (want %llu)\n",
                                         mt_opt, T, r0, int(bf), static_cast<unsigned long long>(got_off),
                                         static_cast<unsigned long long>(got_on), static_cast<unsigned long long>(want));
                        }
                        const bool same = pt::same_wr(on, off);
                        if (!same) {
                            std::fprintf(stderr, "  FAIL p23w2 P23=1 vs 0 mt_opt=%d T=%u r0=%u bf=%d: h %d x %d inj %d hn %d dws %d\n",
                                         mt_opt, T, r0, int(bf), int(pt::same_bytes(on.h, off.h)), int(pt::same_bytes(on.x, off.x)),
                                         int(pt::same_bytes(on.inj, off.inj)), int(pt::same_bytes(on.hn, off.hn)),
                                         int(pt::same_bytes(on.dws, off.dws)));
                        }
                        CHECK(cnt_ok);
                        CHECK(same);
                        all_ok = all_ok && cnt_ok && same;
                    }
                }
            }
        }
        std::printf("  P23 == split (T = 1 every pool row x BF16 / F32 y x MT_OPT 1 / 0; T = 2..16 untouched) + counters: %s\n",
                    all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ CHAIN: 4 consecutive half-layers
    {
        bool all_ok = true;
        pt::pin_decode(1);
        const uint64_t wsb = hc_write_read_workspace_bytes(1u);
        for (const bool bf : {true, false}) {
            std::vector<std::vector<uint16_t>> hs[2], xs[2];
            std::vector<std::vector<float>>    is[2];
            for (const int knob : {0, 1}) {
                set_dec_mhc_p2p_p23_override(knob);
                auto dh = dup(rows_h(9u, 1u)), di = dup(rows_i(9u, 1u)), dx = dalloc(kH * 2u), ws = dalloc(wsb);
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                for (uint32_t step = 0u; step < 4u; ++step) {
                    auto dyb = dup(rows_yb(17u + step, 1u));
                    auto dyf = dup(rows_yf(17u + step, 1u));
                    CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh.view(), bf ? dyb.view() : dyf.view(),
                                                  bf ? Q4DType::BF16 : Q4DType::F32, di.view(), dx.view(), ws.view(), 1u));
                    sync();
                    hs[knob].push_back(dl<uint16_t>(dh.view(), kN));
                    xs[knob].push_back(dl<uint16_t>(dx.view(), kH));
                    is[knob].push_back(dl<float>(di.view(), kHC));
                }
            }
            for (uint32_t step = 0u; step < 4u; ++step) {
                const bool ok = pt::same_bytes(hs[0][step], hs[1][step]) && pt::same_bytes(xs[0][step], xs[1][step]) &&
                                pt::same_bytes(is[0][step], is[1][step]);
                if (!ok) std::fprintf(stderr, "  FAIL p23w2 chain bf=%d step %u: P23 on != off\n", int(bf), step);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        set_dec_mhc_p2p_p23_override(-1);
        std::printf("  P23 chained write_read x4 (committed h' / gains feed the next call) == split: %s\n", all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ ROWS: rows_exact
    {
        bool all_ok = true;
        pt::pin_decode(1);
        for (const bool bf : {true, false}) {
            for (const uint32_t T : {4u, 8u}) {
                const uint32_t r0 = 3u;
                set_dec_mhc_p2p_p23_override(1);
                const pt::WrOut full = run_wr(r0, T, bf, true);  // T >= 2: the unchanged path
                for (uint32_t r = 0u; r < T; ++r) {
                    const pt::WrOut one = run_wr(r0 + r, 1u, bf, true);  // T == 1: the P23 pair
                    const bool ok = std::memcmp(one.x.data(), full.x.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                    std::memcmp(one.h.data(), full.h.data() + size_t(r) * kN, kN * 2u) == 0 &&
                                    std::memcmp(one.inj.data(), full.inj.data() + size_t(r) * kHC, kHC * 4u) == 0 &&
                                    std::memcmp(one.dws.data(), full.dws.data() + size_t(r) * kLR, kLR * 4u) == 0 &&
                                    std::memcmp(one.hn.data(), full.hn.data() + size_t(r) * kN, kN * 4u) == 0;
                    if (!ok) std::fprintf(stderr, "  FAIL p23w2 rows_exact bf=%d T=%u row %u != P23 T=1 launch\n", int(bf), T, r);
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
        }
        set_dec_mhc_p2p_p23_override(-1);
        std::printf("  rows_exact: rows of T = 4 / 8 write_read == P23 T = 1 launches (BF16 / F32 y): %s\n", all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ GRAPH
    {
        bool all_ok = true;
        pt::pin_decode(1);
        for (const bool bf : {true, false}) {
            set_dec_mhc_p2p_p23_override(0);
            const pt::WrOut eager = run_wr(21u, 1u, bf, true);
            set_dec_mhc_p2p_p23_override(1);
            const auto     hrows = rows_h(21u, 1u);
            const auto     irows = rows_i(21u, 1u);
            auto           dh = dup(hrows), di = dup(irows), dx = dalloc(kH * 2u);
            auto           dyb = dup(rows_yb(21u, 1u));
            auto           dyf = dup(rows_yf(21u, 1u));
            const uint64_t wsb = hc_write_read_workspace_bytes(1u);
            auto           ws  = dalloc(wsb);
            reset_dec_mhc_p2p_p23_launches();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh.view(), bf ? dyb.view() : dyf.view(), bf ? Q4DType::BF16 : Q4DType::F32,
                                          di.view(), dx.view(), ws.view(), 1u));
            CHECK_OK(gpu.st->end_capture(&exec));
            const bool cap_ok = get_dec_mhc_p2p_p23_launches() == 1u && exec != nullptr && exec->valid();
            CHECK(cap_ok);
            all_ok = all_ok && cap_ok;
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 3; ++rep) {
                    upload_bytes(dh.view(), hrows.data(), hrows.size() * 2u);
                    upload_bytes(di.view(), irows.data(), irows.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(kH) * 2u));
                    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const std::string rt = std::string(bf ? " bf16" : " f32") + " replay " + std::to_string(rep);
                    const auto        hg = dl<uint16_t>(dh.view(), kN);
                    const auto        xg = dl<uint16_t>(dx.view(), kH);
                    const auto        ig = dl<float>(di.view(), kHC);
                    check_bits(("p23w2 graph write_read h" + rt).c_str(), hg.data(), eager.h.data(), hg.size() * 2u);
                    check_bits(("p23w2 graph write_read x" + rt).c_str(), xg.data(), eager.x.data(), xg.size() * 2u);
                    check_bits(("p23w2 graph write_read inj" + rt).c_str(), ig.data(), eager.inj.data(), ig.size() * 4u);
                    all_ok = all_ok && pt::same_bytes(hg, eager.h) && pt::same_bytes(xg, eager.x) && pt::same_bytes(ig, eager.inj);
                }
            }
            const bool rep_ok = get_dec_mhc_p2p_p23_launches() == 1u;  // replays never count
            CHECK(rep_ok);
            all_ok = all_ok && rep_ok;
        }
        set_dec_mhc_p2p_p23_override(-1);
        std::printf("  HipGraph T = 1 write_read (BF16 / F32 y) captured once, 3 replays == eager split: %s\n", all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ FALLBACK: no staging region
    {
        bool all_ok = true;
        pt::pin_decode(1);
        for (const bool bf : {true, false}) {
            set_dec_mhc_p2p_p23_override(0);
            const pt::WrOut ref = run_wr(6u, 1u, bf, true);
            set_dec_mhc_p2p_p23_override(1);
            reset_dec_mhc_p2p_p23_launches();
            const pt::WrOut small = run_wr(6u, 1u, bf, false);
            const bool ok = get_dec_mhc_p2p_p23_launches() == 0u && pt::same_bytes(small.h, ref.h) &&
                            pt::same_bytes(small.x, ref.x) && pt::same_bytes(small.inj, ref.inj);
            if (!ok) std::fprintf(stderr, "  FAIL p23w2 fallback bf=%d (small workspace)\n", int(bf));
            CHECK(ok);
            all_ok = all_ok && ok;
        }
        set_dec_mhc_p2p_p23_override(-1);
        std::printf("  workspace without staging -> unfused path (+0 counter, same bits): %s\n", all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ TP=2 post-norm half untouched
    {
        bool all_ok = true;
        pt::pin_decode(1);
        for (const uint32_t T : {1u, 8u}) {
            std::vector<uint16_t> xs[2];
            std::vector<float>    is[2];
            for (const int knob : {0, 1}) {
                set_dec_mhc_p2p_p23_override(knob);
                reset_dec_mhc_p2p_p23_launches();
                const uint64_t wsb = hc_write_read_workspace_bytes(T);
                auto           dh = dup(rows_h(0u, T)), dxh = dalloc(size_t(T) * kH * 2u), dih = dalloc(size_t(T) * kHC * 4u);
                auto           ws2 = dalloc(wsb);
                CHECK_OK(gpu.st->memset_async(ws2.view(), 0xFFu, wsb));
                CHECK_OK(gpu.st->memset_async(dxh.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hx, dh.view(), ws2.view(), T));
                CHECK_OK(launch_hc_read_from_hn(*gpu.st, hx, dxh.view(), dih.view(), ws2.view(), T));
                sync();
                xs[knob] = dl<uint16_t>(dxh.view(), size_t(T) * kH);
                is[knob] = dl<float>(dih.view(), size_t(T) * kHC);
                all_ok   = all_ok && get_dec_mhc_p2p_p23_launches() == 0u;
            }
            const bool ok = pt::same_bytes(xs[0], xs[1]) && pt::same_bytes(is[0], is[1]);
            if (!ok) std::fprintf(stderr, "  FAIL p23w2 read_from_hn T=%u: knob on != off\n", T);
            CHECK(ok);
            all_ok = all_ok && ok;
        }
        set_dec_mhc_p2p_p23_override(-1);
        std::printf("  TP = 2 post-norm half (norm_w32_x + read_from_hn) unchanged by the knob: %s\n", all_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------------------------------ TP=2 P2P L2 warm-up
    {
        const char* e = std::getenv("MAGNETO_Q4_DEC_MHC_P2P_P23");
        const bool  ok =
            ::magneto::k_p2p::p2p_dec_mhc_p2p_p23_enabled() == (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
        CHECK(ok);
        pt::pin_decode(1);
        p23w2_p2p_test(hx, rg);
    }
    // ------------------------------------------------------------------------------------------------ prefill mHC (P21 slot)
    {
        bool ok = true;
        set_pf_mhc_p23_override(0);
        ok = ok && !q4_pf_mhc_p23_enabled() && get_pf_mhc_p23_override() == 0;
        set_pf_mhc_p23_override(3);
        ok = ok && q4_pf_mhc_p23_enabled() && get_pf_mhc_p23_override() == 1;
        set_pf_mhc_p23_override(-1);
        const char* e = std::getenv("MAGNETO_Q4_PF_MHC_P23");
        ok = ok && get_pf_mhc_p23_override() == -1 &&
             q4_pf_mhc_p23_enabled() == (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
        CHECK(ok);
        std::printf("  knob PF_MHC_P23 (override -1 / 0 / 1, default off): %s\n", ok ? "PASS" : "FAIL");
        p23w2_pf_mhc_test(hx, rg);
    }
    // ------------------------------------------------------------------------------------------------ QSA / GDN prefill
    p23w2_qsa_test();
    p23w2_gdn_test();
}
