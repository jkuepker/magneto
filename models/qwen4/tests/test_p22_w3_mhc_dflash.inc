// models/qwen4/tests/test_p22_w3_mhc_dflash.inc -- [P22-W3] mHC T = 9..16 decode / verify down (MAGNETO_Q4_MHC_DEC_FAST_P22) + fused DFlash2
// q|k|v projection + q/k RMSNorm + NeoX RoPE + ring KV write (MAGNETO_Q4_DFLASH_FUSE_P22) (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (gpu, sync, dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, uni_bf16, CHECK, CHECK_OK, check_bits),
// `#include "../src/qwen4_dflash.hpp"` (k_dflash_q8 launchers) and `#include "dflash_launchers.hpp"` (core k_dflash rope launcher).
// It briefly CLOSES that anonymous namespace to (a) #include the standard headers it needs at FILE scope, (b) #include the P22 headers
// by explicit relative path (`../kernels/qwen4_dflash.hpp` -- NOT the same-named src/ drafter header -- and `../kernels/qwen4_mhc.hpp`)
// and (c) forward-declare the qwen4 test hooks no header declares (verbatim copies of the definitions' signatures), then reopens it.
// Wire it up (coordinator), after test_p21_w4_runtime.inc:
//
//     #include "test_p22_w3_mhc_dflash.inc"
//     ...
//     test_p22_w3_mhc_dflash_gpu();   // in main(), after test_p21_w4_runtime_gpu()
//
// Every helper lives in the inner namespace `p22_w3_test`; every override this file touches is reset to -1 by an RAII guard (also on
// early exit / failed CHECKs).
//
// Asserts:
//   KNOBS.  MAGNETO_Q4_MHC_DEC_FAST_P22 / MAGNETO_Q4_DFLASH_FUSE_P22: override 0 / 1 / 7 / -1, getters, env default (on unless the env
//           disables it: exactly "0" for the mHC knob, a leading '0' for the DFlash knob).
//   MHC.    Class X decode / verify (P20 / P17 / DU64 / WMMA-exact / native w32 / MT_WMMA off, DEC_W10 = 1, DEC_W12 / W15 = 0,
//           DOWN_P18 = 1, UP_P18 = 0, DEC_OCC_P21 = 0) with MT8 = 0 (read / mixer reach launch_down_x_i8) and MT8 = 1 (production):
//           launch_hc_read / launch_hc_mixer / launch_hc_write_read (BF16 and F32 y) / launch_hc_norm_w32_x + launch_hc_read_from_hn at
//           T = 1..16 on rows including zero / subnormal / large-magnitude / all-negative residual rows: DEC_FAST_P22 = 1 vs 0
//           bit-identical x / inj / hn / d / h (every output buffer); counters (+1 per launch_down_x_i8 call at T = 2..4 and 9..16
//           with the knob on, 0 otherwise, 0 with the knob off). rows_exact: every row of a T = 2 / 3 / 4 / 8 / 9 / 12 / 16 call ==
//           the same row launched alone (T = 1). HipGraph: write_read (F32 y) and read_from_hn at T = 3 and 16 captured once (+1 each
//           at capture), 3 replays with fresh h / inj == the eager DEC_FAST_P22 = 0 result, bit for bit (no dirty state).
//   INGEST. launch_dflash_ingest_kv_rope_ring_layers_q8_p22 == the per-layer linear_q8(row0 = q_dim, rows = 2 kvd) +
//           qk_rope_write_ring(has_q = false) loop of ingest_body, bitwise on every layer's K / V ring (whole) and k | v output, for
//           5-layer Qwen4 (Q4_0 kW 8, Q8_0), 3-layer small (Q4_0 kW 4) and 8-layer small Q8_0, W13 0 / 1, chunk 1..20, a wrapping
//           ring; kv_out == nullptr leaves the rings identical and the k | v buffers untouched; rows_exact per row / layer; HipGraph
//           (device pos0) x3 replays == eager unfused; contract negatives launch nothing.
//   DFLASH. launch_dflash_qkv_rope_ring_q8_p22 == launch_linear_q{4,8}_0 + k_dflash::hip_launch_dflash_qk_rope_write_ring, bitwise on
//           qkv_out, q_out and BOTH whole rings (untouched slots included), for the Qwen4 DFlash2 shape (K 2048, 16 q / 2 kv heads ->
//           N 2560, Q4_0 kW 8) and a small shape (K 512, 4 / 1 heads -> Q4_0 kW 4), Q4_0 (DFLASH_W13 reference 0 and 1) and Q8_0,
//           M in {1, 2, 4, 8, 9, 12, 16, 20} (20 = two M tiles), a wrapping ring position; qkv_out == nullptr leaves outputs identical;
//           one counted launch each. Caller-site emulation: knob 1 -> fused (+1), knob 0 -> unfused pair (+0), same bytes.
//           rows_exact: every row of an M = 12 launch == that row launched alone at pos0 + r. HipGraph: the fused launch (anchor from
//           the device step block) captured once, replayed x3 with new activations / anchors == the eager unfused pair (same step
//           block), +1 at capture only. Contract negatives (head_dim 64, K % 512, w_bits 5, misaligned activation, q_out aliasing the
//           activation) launch nothing.
// Not covered here (needs tatooine): end-to-end T = 0 parity / rocprofv3 of the wired drafter, ISA PRIV / VSP / SSP audit.

} // namespace
// Standard headers (FILE scope, idempotent if already included).
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_mhc.hpp"
namespace magneto::qwen4 {
void qwen4_hc_set_dec_w10_override_for_test(int mode);
void qwen4_hc_set_dec_w12_override_for_test(int mode);
void qwen4_mhc_set_down_wmma_p20_override_for_test(int mode);
void qwen4_mhc_set_up_wmma_p20_override_for_test(int mode);
void qwen4_dflash_set_w13_override_for_test(int mode);
} // namespace magneto::qwen4
namespace {
namespace p22_w3_test {

constexpr size_t kH  = kQ4Hidden;     // 2048
constexpr size_t kHC = kQ4HcCount;    // 4
constexpr size_t kLR = kQ4HcLowrank;  // 256
constexpr size_t kN  = kHC * kH;      // 8192

struct Guard {
    ~Guard() {
        set_mhc_dec_fast_p22_override(-1);
        ::magneto::qwen4::qwen4_dflash_set_fuse_p22_override_for_test(-1);
        ::magneto::qwen4::qwen4_dflash_set_w13_override_for_test(-1);
        set_mhc_dec_occ_p21_override(-1);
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

// Class X decode pins: the legacy SIMT vec16 dispatch (T = 5..8 down = P18, T = 9..16 down = the wide_vec16<4u> / P22 slot,
// T = 5..16 up = W10). mt8 = 0: read / mixer take the standalone norm -> launch_down_x_i8 (mt8 = 1: the fused norm + down).
void pin_decode(int mt8) {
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
    hc_set_mt8_override_for_test(mt8);
    hc_set_mt_wide_override_for_test(1);
    hc_set_fuse_write_norm_override_for_test(1);
    hc_set_norm_x_override_for_test(-1);
    qwen4_hc_set_dec_w10_override_for_test(1);
    qwen4_hc_set_dec_w12_override_for_test(0);
    qwen4_hc_set_dec_w15_override_for_test(0);
    q4_set_hc_down_p18_override_for_test(1);
    q4_set_hc_up_p18_override_for_test(0);
    set_mhc_dec_occ_p21_override(0);
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Every output buffer of the Class X decode entry points over T token rows.
struct DecOut {
    std::vector<uint16_t> x, xm, hw_b, xw_b, hw_f, xw_f, xh;
    std::vector<float>    inj, hn, dws, injw_b, injw_f, injh, dwsh;
};

bool same_dec(const DecOut& a, const DecOut& b) {
    return same_bytes(a.x, b.x) && same_bytes(a.xm, b.xm) && same_bytes(a.inj, b.inj) && same_bytes(a.hn, b.hn) &&
           same_bytes(a.dws, b.dws) && same_bytes(a.hw_b, b.hw_b) && same_bytes(a.xw_b, b.xw_b) &&
           same_bytes(a.injw_b, b.injw_b) && same_bytes(a.hw_f, b.hw_f) && same_bytes(a.xw_f, b.xw_f) &&
           same_bytes(a.injw_f, b.injw_f) && same_bytes(a.xh, b.xh) && same_bytes(a.injh, b.injh) &&
           same_bytes(a.dwsh, b.dwsh);
}

// ---- DFlash2 fused q|k|v + rope ----
constexpr uint32_t kHd  = 128u;
constexpr float    kEps = 1e-6f;
constexpr float    kTheta = 1.0e7f;

constexpr uint32_t pad16(uint32_t M) { return (M + 15u) / 16u * 16u; }

struct DfShape {
    uint32_t K = 0, nq = 0, nkv = 0, bits = 0, cap = 0;
    uint32_t N() const { return (nq + 2u * nkv) * kHd; }
    uint32_t kvd() const { return nkv * kHd; }
};

// Weights of one shape (quantized once) + the q / k norm weights.
struct DfWeights {
    DfShape      sh;
    DeviceBuffer wq, ws, qn, kn;
};

DfWeights make_df_weights(Rng& rng, const DfShape& sh) {
    DfWeights   w;
    void* const hs = gpu.st->native_handle();
    w.sh           = sh;
    const std::vector<uint16_t> wbf = rand_bf16(rng, size_t(sh.N()) * sh.K, 0.05);
    DeviceBuffer                dwbf = dup(wbf);
    w.wq = dalloc(sh.bits == 4u ? uint64_t(sh.N()) * sh.K / 2u : uint64_t(sh.N()) * sh.K);
    w.ws = dalloc(uint64_t(sh.N()) * (sh.K / 32u) * 2u);
    const int32_t rc =
        sh.bits == 4u
            ? ::magneto::qwen4::k_dflash_q8::launch_quantize_weight_q4_0(hs, dwbf.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), sh.N(), sh.K)
            : ::magneto::qwen4::k_dflash_q8::launch_quantize_weight_q8_0(hs, dwbf.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), sh.N(), sh.K);
    CHECK(rc == 0);
    w.qn = dup(uni_bf16(rng, kHd, 0.5, 1.5));
    w.kn = dup(uni_bf16(rng, kHd, 0.5, 1.5));
    sync();
    return w;
}

// One set of outputs (q, both rings, qkv) prefilled with a garbage pattern.
struct DfOut {
    DeviceBuffer q, rk, rv, qkv;
};

DfOut make_df_out(const DfShape& sh, uint32_t M) {
    DfOut o;
    o.q   = dalloc(uint64_t(M) * sh.nq * kHd * 2u, false);
    o.rk  = dalloc(uint64_t(sh.cap) * sh.kvd() * 2u, false);
    o.rv  = dalloc(uint64_t(sh.cap) * sh.kvd() * 2u, false);
    o.qkv = dalloc(uint64_t(M) * sh.N() * 2u, false);
    CHECK_OK(gpu.st->memset_async(o.q.view(), 0xCDu, uint64_t(M) * sh.nq * kHd * 2u));
    CHECK_OK(gpu.st->memset_async(o.rk.view(), 0xCDu, uint64_t(sh.cap) * sh.kvd() * 2u));
    CHECK_OK(gpu.st->memset_async(o.rv.view(), 0xCDu, uint64_t(sh.cap) * sh.kvd() * 2u));
    CHECK_OK(gpu.st->memset_async(o.qkv.view(), 0xCDu, uint64_t(M) * sh.N() * 2u));
    return o;
}

struct DfHost {
    std::vector<uint8_t> q, rk, rv, qkv;
};

DfHost df_download(const DfShape& sh, const DfOut& o, uint32_t M) {
    sync();
    DfHost h;
    h.q   = dl<uint8_t>(o.q.view(), size_t(M) * sh.nq * kHd * 2u);
    h.rk  = dl<uint8_t>(o.rk.view(), size_t(sh.cap) * sh.kvd() * 2u);
    h.rv  = dl<uint8_t>(o.rv.view(), size_t(sh.cap) * sh.kvd() * 2u);
    h.qkv = dl<uint8_t>(o.qkv.view(), size_t(M) * sh.N() * 2u);
    return h;
}

// Quantized activation [Mpad, K] of x [M, K].
struct DfAct {
    DeviceBuffer x, a8, as;
};

DfAct make_act(Rng& rng, const DfShape& sh, uint32_t M) {
    DfAct a;
    a.x  = dup(rand_bf16(rng, size_t(M) * sh.K, 1.0));
    a.a8 = dalloc(uint64_t(pad16(M)) * sh.K, false);
    a.as = dalloc(uint64_t(pad16(M)) * (sh.K / 32u) * 4u, false);
    CHECK(::magneto::qwen4::k_dflash_q8::launch_quantize_act_q8_0(gpu.st->native_handle(), a.x.dev_ptr(), a.a8.dev_ptr(),
                                                                   a.as.dev_ptr(), M, sh.K) == 0);
    return a;
}

// The unfused pair, exactly as Qwen4DFlashDrafter::block_body issues it (linear -> qkv, then the core rope + ring write).
void df_ref(const DfWeights& w, const DfAct& a, const DfOut& o, uint32_t M, uint32_t pos0, const void* d_step) {
    void* const    hs = gpu.st->native_handle();
    const DfShape& sh = w.sh;
    const int32_t  rl =
        sh.bits == 4u ? ::magneto::qwen4::k_dflash_q8::launch_linear_q4_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(),
                                                                          w.ws.dev_ptr(), o.qkv.dev_ptr(), M, sh.N(), sh.K)
                      : ::magneto::qwen4::k_dflash_q8::launch_linear_q8_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(),
                                                                          w.ws.dev_ptr(), o.qkv.dev_ptr(), M, sh.N(), sh.K);
    CHECK(rl == 0);
    ::magneto::k_dflash::hip_launch_dflash_qk_rope_write_ring(hs, o.qkv.dev_ptr(), w.qn.dev_ptr(), w.kn.dev_ptr(), o.q.dev_ptr(),
                                                              o.rk.dev_ptr(), o.rv.dev_ptr(), M, pos0, sh.nq, sh.nkv, kHd, sh.cap,
                                                              /*has_q=*/true, kEps, kTheta, d_step);
}

int32_t df_fused(const DfWeights& w, const DfAct& a, const DfOut& o, uint32_t M, uint32_t pos0, const void* d_step,
                 bool with_qkv = true) {
    const DfShape& sh = w.sh;
    return ::magneto::qwen4::k_dflash_p22::launch_dflash_qkv_rope_ring_q8_p22(
        gpu.st->native_handle(), a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), sh.bits, w.qn.dev_ptr(),
        w.kn.dev_ptr(), with_qkv ? o.qkv.dev_ptr() : nullptr, o.q.dev_ptr(), o.rk.dev_ptr(), o.rv.dev_ptr(), M, sh.K, sh.nq, sh.nkv,
        kHd, sh.cap, pos0, kEps, kTheta, d_step);
}

bool same_df(const DfHost& a, const DfHost& b, bool cmp_qkv) {
    return same_bytes(a.q, b.q) && same_bytes(a.rk, b.rk) && same_bytes(a.rv, b.rv) && (!cmp_qkv || same_bytes(a.qkv, b.qkv));
}

// ---- DFlash2 multi-layer ingest (k | v + K-norm + RoPE + ring for every layer) ----
struct IngSet {
    DfShape                sh;
    std::vector<DfWeights> w;  // one full stacked q|k|v matrix (+ norms) per layer
};

IngSet make_ing(Rng& rng, const DfShape& sh, uint32_t layers) {
    IngSet s;
    s.sh = sh;
    for (uint32_t l = 0u; l < layers; ++l) s.w.push_back(make_df_weights(rng, sh));
    return s;
}

struct IngOut {
    std::vector<DeviceBuffer> rk, rv, kv;  // per layer: K / V rings [cap, kvd], k | v projection [M, 2 kvd]
};

IngOut make_ing_out(const IngSet& s, uint32_t M) {
    IngOut         o;
    const uint64_t rb = uint64_t(s.sh.cap) * s.sh.kvd() * 2u, kb = uint64_t(M) * 2u * s.sh.kvd() * 2u;
    for (size_t l = 0; l < s.w.size(); ++l) {
        o.rk.push_back(dalloc(rb, false));
        o.rv.push_back(dalloc(rb, false));
        o.kv.push_back(dalloc(kb, false));
        CHECK_OK(gpu.st->memset_async(o.rk.back().view(), 0xCDu, rb));
        CHECK_OK(gpu.st->memset_async(o.rv.back().view(), 0xCDu, rb));
        CHECK_OK(gpu.st->memset_async(o.kv.back().view(), 0xCDu, kb));
    }
    return o;
}

// Every layer's rings and k | v buffer, concatenated.
std::vector<uint8_t> ing_download(const IngSet& s, const IngOut& o, uint32_t M, bool with_kv) {
    sync();
    std::vector<uint8_t> all;
    const size_t         rb = size_t(s.sh.cap) * s.sh.kvd() * 2u, kb = size_t(M) * 2u * s.sh.kvd() * 2u;
    for (size_t l = 0; l < s.w.size(); ++l) {
        const auto a = dl<uint8_t>(o.rk[l].view(), rb);
        const auto b = dl<uint8_t>(o.rv[l].view(), rb);
        all.insert(all.end(), a.begin(), a.end());
        all.insert(all.end(), b.begin(), b.end());
        if (with_kv) {
            const auto c = dl<uint8_t>(o.kv[l].view(), kb);
            all.insert(all.end(), c.begin(), c.end());
        }
    }
    return all;
}

// The unfused per-layer pair, exactly as Qwen4DFlashDrafter::ingest_body issues it (MAGNETO_Q4_DF_FUSE_P19 off):
// linear_q8(L.qkv8, row0 = q_dim, rows = 2 kvd) -> kv, then qk_rope_write_ring(kv, .., has_q = false).
void ing_ref(const IngSet& s, const DfAct& a, const IngOut& o, uint32_t M, uint32_t pos0, const void* d_step) {
    void* const    hs        = gpu.st->native_handle();
    const DfShape& sh        = s.sh;
    const uint64_t row0      = uint64_t(sh.nq) * kHd;
    const uint64_t row_bytes = sh.bits == 4u ? uint64_t(sh.K) / 2u : uint64_t(sh.K);
    const uint64_t s_bytes   = uint64_t(sh.K / 32u) * 2u;
    for (size_t l = 0; l < s.w.size(); ++l) {
        const DfWeights& w  = s.w[l];
        const void*      wq = static_cast<const uint8_t*>(w.wq.dev_ptr()) + row0 * row_bytes;
        const void*      ws = static_cast<const uint8_t*>(w.ws.dev_ptr()) + row0 * s_bytes;
        const int32_t    rl =
            sh.bits == 4u
                ? ::magneto::qwen4::k_dflash_q8::launch_linear_q4_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wq, ws, o.kv[l].dev_ptr(), M,
                                                                    2u * sh.kvd(), sh.K)
                : ::magneto::qwen4::k_dflash_q8::launch_linear_q8_0(hs, a.a8.dev_ptr(), a.as.dev_ptr(), wq, ws, o.kv[l].dev_ptr(), M,
                                                                    2u * sh.kvd(), sh.K);
        CHECK(rl == 0);
        ::magneto::k_dflash::hip_launch_dflash_qk_rope_write_ring(hs, o.kv[l].dev_ptr(), w.qn.dev_ptr(), w.kn.dev_ptr(), nullptr,
                                                                  o.rk[l].dev_ptr(), o.rv[l].dev_ptr(), M, pos0, sh.nq, sh.nkv, kHd,
                                                                  sh.cap, /*has_q=*/false, kEps, kTheta, d_step);
    }
}

::magneto::qwen4::k_dflash_p22::IngestKvLayersP22 ing_layers(const IngSet& s, const IngOut& o, bool with_kv) {
    ::magneto::qwen4::k_dflash_p22::IngestKvLayersP22 il{};
    for (size_t l = 0; l < s.w.size(); ++l) {
        il.w_qkv[l]            = s.w[l].wq.dev_ptr();
        il.w_qkv_scales_f16[l] = s.w[l].ws.dev_ptr();
        il.k_norm_w_bf16[l]    = s.w[l].kn.dev_ptr();
        il.kv_k_ring[l]        = o.rk[l].dev_ptr();
        il.kv_v_ring[l]        = o.rv[l].dev_ptr();
        il.kv_out_bf16[l]      = with_kv ? o.kv[l].dev_ptr() : nullptr;
    }
    return il;
}

int32_t ing_fused(const IngSet& s, const DfAct& a, const IngOut& o, uint32_t M, uint32_t pos0, const void* d_step, bool with_kv) {
    const auto il = ing_layers(s, o, with_kv);
    return ::magneto::qwen4::k_dflash_p22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(
        gpu.st->native_handle(), a.a8.dev_ptr(), a.as.dev_ptr(), s.sh.bits, il, static_cast<uint32_t>(s.w.size()), M, s.sh.K,
        s.sh.nq, s.sh.nkv, kHd, s.sh.cap, pos0, kEps, kTheta, d_step);
}

} // namespace p22_w3_test

[[maybe_unused]] void test_p22_w3_mhc_dflash_gpu() {
    namespace pt = p22_w3_test;
    namespace q4 = ::magneto::qwen4;
    using pt::kH;
    using pt::kHC;
    using pt::kLR;
    using pt::kN;
    std::printf("[p22-w3] mHC DEC_FAST_P22 (T = 9..16 down) + fused DFlash2 q|k|v + qk-norm + RoPE + ring (DFLASH_FUSE_P22)\n");
    pt::Guard guard;
    Rng       rg(0x22A3D00DULL);

    // ================================================================================================ KNOBS
    {
        const auto env_is = [](const char* name, const char* v) {
            const char* e = std::getenv(name);
            return e != nullptr && std::strcmp(e, v) == 0;
        };
        const auto env_lead0 = [](const char* name) {
            const char* e = std::getenv(name);
            return e != nullptr && e[0] == '0';
        };
        bool ok = true;
        set_mhc_dec_fast_p22_override(0);
        ok = ok && !q4_mhc_dec_fast_p22_enabled() && get_mhc_dec_fast_p22_override() == 0;
        set_mhc_dec_fast_p22_override(7);
        ok = ok && q4_mhc_dec_fast_p22_enabled() && get_mhc_dec_fast_p22_override() == 1;
        set_mhc_dec_fast_p22_override(1);
        ok = ok && q4_mhc_dec_fast_p22_enabled() && get_mhc_dec_fast_p22_override() == 1;
        set_mhc_dec_fast_p22_override(-1);
        ok = ok && get_mhc_dec_fast_p22_override() == -1 &&
             q4_mhc_dec_fast_p22_enabled() ==
                 (std::getenv("MAGNETO_Q4_MHC_DEC_FAST_P22") != nullptr &&
                  std::getenv("MAGNETO_Q4_MHC_DEC_FAST_P22")[0] != '\0' &&
                  !env_is("MAGNETO_Q4_MHC_DEC_FAST_P22", "0"));
        q4::qwen4_dflash_set_fuse_p22_override_for_test(0);
        ok = ok && !q4::q4_dflash_fuse_p22_enabled() && q4::qwen4_dflash_get_fuse_p22_override_for_test() == 0;
        q4::qwen4_dflash_set_fuse_p22_override_for_test(7);
        ok = ok && q4::q4_dflash_fuse_p22_enabled() && q4::qwen4_dflash_get_fuse_p22_override_for_test() == 1;
        q4::qwen4_dflash_set_fuse_p22_override_for_test(-1);
        ok = ok && q4::qwen4_dflash_get_fuse_p22_override_for_test() == -1 &&
             q4::q4_dflash_fuse_p22_enabled() == !env_lead0("MAGNETO_Q4_DFLASH_FUSE_P22");
        reset_mhc_dec_fast_p22_launches();
        q4::q4_dflash_reset_fuse_p22_launches_for_test();
        ok = ok && get_mhc_dec_fast_p22_launches() == 0u && q4::q4_dflash_fuse_p22_launches_for_test() == 0u;
        CHECK(ok);
        std::printf("  knobs DEC_FAST_P22 / DFLASH_FUSE_P22 (override -1 / 0 / 1, getters, default on, counter reset): %s\n",
                    ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ MHC: DEC_FAST_P22 parity
    {
        const auto nw_b  = uni_bf16(rg, kN, -0.5, 1.0);
        const auto wd_b  = rand_bf16(rg, kLR * kN, 1.0 / std::sqrt(static_cast<double>(kN)));
        const auto wu_b  = rand_bf16(rg, kN * kLR, 3.0 / std::sqrt(static_cast<double>(kLR)));
        const auto wi_b  = rand_bf16(rg, kHC * kN, 3.0 / std::sqrt(static_cast<double>(kN)));
        auto       dnw = dup(nw_b), dwd = dup(wd_b), dwu = dup(wu_b), dwi = dup(wi_b);
        auto       dwd_i8 = dalloc(kLR * kN), dwd_s = dalloc(kLR * 4u), dwu_i8 = dalloc(kN * kLR), dwu_s = dalloc(kN * 4u);
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(kLR), uint32_t(kN)));
        CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(kN), uint32_t(kLR)));
        sync();
        const HcWeights hx{dnw.view(),    dwd.view(),   dwu.view(),   dwi.view(),   dwd_i8.view(), dwd_s.view(),
                           dwu_i8.view(), dwu_s.view(), uint32_t(kH), uint32_t(kHC), uint32_t(kLR)};

        // Input pools (pool rows 0..31) with edge rows: zero, subnormal, large-magnitude and all-negative residual rows.
        constexpr uint32_t kPool = 32u;
        std::vector<uint16_t> hpool = rand_bf16(rg, size_t(kPool) * kN, 1.5);
        for (size_t i = 0; i < kN; ++i) {
            hpool[size_t(2) * kN + i]  = 0u;                                                           // zero row
            hpool[size_t(5) * kN + i]  = static_cast<uint16_t>(((i & 1u) ? 0x8000u : 0u) | (1u + (i % 127u)));  // subnormals
            hpool[size_t(7) * kN + i]  = f2b(static_cast<float>((i & 1u) ? -1.0 : 1.0) * (1.0e4f + static_cast<float>(i % 97u) * 211.0f));
            hpool[size_t(11) * kN + i] = static_cast<uint16_t>(hpool[size_t(11) * kN + i] | 0x8000u);  // all negative
        }
        std::vector<float> injpool(size_t(kPool) * kHC), yfpool(size_t(kPool) * kH);
        for (float& v : injpool) v = static_cast<float>(0.1 + 1.8 * rg.uni());
        for (float& v : yfpool) v = static_cast<float>(rg.gauss() * 0.75);
        yfpool[size_t(13) * kH + 3] = 3.0e4f;
        yfpool[size_t(13) * kH + 4] = -2.5e-39f;  // F32 subnormal y
        const std::vector<uint16_t> ybpool = rand_bf16(rg, size_t(kPool) * kH, 0.75);

        const auto run_dec = [&](uint32_t r0, uint32_t T) {
            pt::DecOut     o;
            const auto     hrows = std::vector<uint16_t>(hpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kN),
                                                         hpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kN));
            const auto     irows = std::vector<float>(injpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0) * kHC),
                                                      injpool.begin() + static_cast<std::ptrdiff_t>(size_t(r0 + T) * kHC));
            const uint64_t wsb      = hc_write_read_workspace_bytes(T);
            const uint64_t hn_bytes = q4_align256(uint64_t(T) * kN * 4u);
            auto           dh = dup(hrows), dx = dalloc(size_t(T) * kH * 2u), dxm = dalloc(size_t(T) * kH * 2u);
            auto           dinj = dalloc(size_t(T) * kHC * 4u);
            auto           ws   = dalloc(wsb);
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
            CHECK_OK(gpu.st->memset_async(dxm.view(), 0xFFu, uint64_t(T) * kH * 2u));
            CHECK_OK(gpu.st->memset_async(dinj.view(), 0xFFu, uint64_t(T) * kHC * 4u));
            CHECK_OK(launch_hc_read(*gpu.st, hx, dh.view(), dx.view(), dinj.view(), ws.view(), T));
            sync();
            o.hn  = dl<float>(ws.view(0, uint64_t(T) * kN * 4u), size_t(T) * kN);
            o.dws = dl<float>(ws.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
            o.x   = dl<uint16_t>(dx.view(), size_t(T) * kH);
            o.inj = dl<float>(dinj.view(), size_t(T) * kHC);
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
            // TP = 2 shape: hn produced by the reference norm, then the post-norm half (launch_down_x_i8 + up + mix).
            {
                auto dxh = dalloc(size_t(T) * kH * 2u), dih = dalloc(size_t(T) * kHC * 4u), ws2 = dalloc(wsb);
                CHECK_OK(gpu.st->memset_async(ws2.view(), 0xFFu, wsb));
                CHECK_OK(gpu.st->memset_async(dxh.view(), 0xFFu, uint64_t(T) * kH * 2u));
                CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hx, dh.view(), ws2.view(), T));
                CHECK_OK(launch_hc_read_from_hn(*gpu.st, hx, dxh.view(), dih.view(), ws2.view(), T));
                sync();
                o.xh   = dl<uint16_t>(dxh.view(), size_t(T) * kH);
                o.injh = dl<float>(dih.view(), size_t(T) * kHC);
                o.dwsh = dl<float>(ws2.view(hn_bytes, uint64_t(T) * kLR * 4u), size_t(T) * kLR);
            }
            return o;
        };

        bool all_ok = true;
        for (const int mt8 : {0, 1}) {
            pt::pin_decode(mt8);
            // launch_down_x_i8 calls per run_dec: read + mixer (mt8 = 0 only), 2 write_reads, read_from_hn.
            const uint64_t calls = (mt8 == 0) ? 5u : 3u;
            for (uint32_t T = 1u; T <= 16u; ++T) {
                set_mhc_dec_fast_p22_override(0);
                reset_mhc_dec_fast_p22_launches();
                const pt::DecOut off = run_dec(0u, T);
                const uint64_t   got_off = get_mhc_dec_fast_p22_launches();
                set_mhc_dec_fast_p22_override(1);
                reset_mhc_dec_fast_p22_launches();
                const pt::DecOut on     = run_dec(0u, T);
                const uint64_t   got_on = get_mhc_dec_fast_p22_launches();
                const bool       p22t   = (T >= 2u && T <= 4u) || T >= 9u;  // P22 slots: T = 2..4 (opt_vec16) and 9..16
                const uint64_t   want   = p22t ? calls : 0u;
                if (got_off != 0u || got_on != want) {
                    std::fprintf(stderr, "  FAIL p22w3 mhc counters mt8=%d T=%u: off %llu (want 0) on %llu (want %llu)\n", mt8, T,
                                 static_cast<unsigned long long>(got_off), static_cast<unsigned long long>(got_on),
                                 static_cast<unsigned long long>(want));
                    all_ok = false;
                }
                CHECK(got_off == 0u && got_on == want);
                const bool same = pt::same_dec(on, off);
                if (!same) std::fprintf(stderr, "  FAIL p22w3 DEC_FAST_P22=1 vs 0 mt8=%d T=%u: outputs differ\n", mt8, T);
                CHECK(same);
                all_ok = all_ok && same;
            }
        }
        // rows_exact with the knob on (mt8 = 0: every entry point reaches the P22 slot): every row of a T-row call == that row alone.
        pt::pin_decode(0);
        set_mhc_dec_fast_p22_override(1);
        for (const uint32_t T : {2u, 3u, 4u, 8u, 9u, 12u, 16u}) {
            const uint32_t   r0   = (T == 16u) ? 0u : 3u;
            const pt::DecOut full = run_dec(r0, T);
            for (uint32_t r = 0u; r < T; ++r) {
                const pt::DecOut one = run_dec(r0 + r, 1u);
                const bool ok = std::memcmp(one.x.data(), full.x.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.xm.data(), full.xm.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.inj.data(), full.inj.data() + size_t(r) * kHC, kHC * 4u) == 0 &&
                                std::memcmp(one.dws.data(), full.dws.data() + size_t(r) * kLR, kLR * 4u) == 0 &&
                                std::memcmp(one.xw_b.data(), full.xw_b.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.hw_b.data(), full.hw_b.data() + size_t(r) * kN, kN * 2u) == 0 &&
                                std::memcmp(one.injw_b.data(), full.injw_b.data() + size_t(r) * kHC, kHC * 4u) == 0 &&
                                std::memcmp(one.xw_f.data(), full.xw_f.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.injw_f.data(), full.injw_f.data() + size_t(r) * kHC, kHC * 4u) == 0 &&
                                std::memcmp(one.xh.data(), full.xh.data() + size_t(r) * kH, kH * 2u) == 0 &&
                                std::memcmp(one.injh.data(), full.injh.data() + size_t(r) * kHC, kHC * 4u) == 0;
                if (!ok) std::fprintf(stderr, "  FAIL p22w3 mhc rows_exact T=%u row %u != T=1 launch\n", T, r);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        // HipGraph: write_read (F32 y) and norm + read_from_hn at T = 3 (opt_vec16 slot) and T = 16 (wide_vec16 slot) with the knob
        // on, captured once, 3 replays with fresh h / inj == the eager knob-off result.
        for (const uint32_t T : {3u, 16u}) {
            set_mhc_dec_fast_p22_override(0);
            const pt::DecOut eager = run_dec(0u, T);
            set_mhc_dec_fast_p22_override(1);
            const auto hrows = std::vector<uint16_t>(hpool.begin(), hpool.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kN));
            const auto irows = std::vector<float>(injpool.begin(), injpool.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kHC));
            const auto yrows = std::vector<float>(yfpool.begin(), yfpool.begin() + static_cast<std::ptrdiff_t>(size_t(T) * kH));
            auto       dh = dup(hrows), di = dup(irows), dy = dup(yrows), dx = dalloc(size_t(T) * kH * 2u);
            auto       dhh = dup(hrows), dxh = dalloc(size_t(T) * kH * 2u), dih = dalloc(size_t(T) * kHC * 4u);
            const uint64_t wsb = hc_write_read_workspace_bytes(T);
            auto           ws = dalloc(wsb), ws2 = dalloc(wsb);
            reset_mhc_dec_fast_p22_launches();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(launch_hc_write_read(*gpu.st, hx, dh.view(), dy.view(), Q4DType::F32, di.view(), dx.view(), ws.view(), T));
            CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hx, dhh.view(), ws2.view(), T));
            CHECK_OK(launch_hc_read_from_hn(*gpu.st, hx, dxh.view(), dih.view(), ws2.view(), T));
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(get_mhc_dec_fast_p22_launches() == 2u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 3; ++rep) {
                    upload_bytes(dh.view(), hrows.data(), hrows.size() * 2u);
                    upload_bytes(di.view(), irows.data(), irows.size() * 4u);
                    CHECK_OK(gpu.st->memset_async(dx.view(), 0xFFu, uint64_t(T) * kH * 2u));
                    CHECK_OK(gpu.st->memset_async(dxh.view(), 0xFFu, uint64_t(T) * kH * 2u));
                    CHECK_OK(gpu.st->memset_async(dih.view(), 0xFFu, uint64_t(T) * kHC * 4u));
                    CHECK_OK(gpu.st->memset_async(ws.view(), 0xFFu, wsb));
                    CHECK_OK(gpu.st->memset_async(ws2.view(), 0xFFu, wsb));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const std::string rt = " replay " + std::to_string(rep);
                    const auto        hg = dl<uint16_t>(dh.view(), size_t(T) * kN);
                    const auto        xg = dl<uint16_t>(dx.view(), size_t(T) * kH);
                    const auto        ig = dl<float>(di.view(), size_t(T) * kHC);
                    const auto        xh = dl<uint16_t>(dxh.view(), size_t(T) * kH);
                    const auto        ih = dl<float>(dih.view(), size_t(T) * kHC);
                    check_bits(("p22w3 mhc graph write_read h" + rt).c_str(), hg.data(), eager.hw_f.data(), hg.size() * 2u);
                    check_bits(("p22w3 mhc graph write_read x" + rt).c_str(), xg.data(), eager.xw_f.data(), xg.size() * 2u);
                    check_bits(("p22w3 mhc graph write_read inj" + rt).c_str(), ig.data(), eager.injw_f.data(), ig.size() * 4u);
                    check_bits(("p22w3 mhc graph read_from_hn x" + rt).c_str(), xh.data(), eager.xh.data(), xh.size() * 2u);
                    check_bits(("p22w3 mhc graph read_from_hn inj" + rt).c_str(), ih.data(), eager.injh.data(), ih.size() * 4u);
                }
            }
            CHECK(get_mhc_dec_fast_p22_launches() == 2u);  // replays never count
        }
        set_mhc_dec_fast_p22_override(-1);
        std::printf("  DEC_FAST_P22 parity T = 1..16 (mt8 0 / 1; P22 at T = 2..4 / 9..16) + rows_exact + counters + graph: %s\n",
                    all_ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ DFLASH: DFLASH_FUSE_P22
    {
        bool all_ok = true;
        const pt::DfShape shapes[] = {
            {2048u, 16u, 2u, 4u, 32u},  // Qwen4 DFlash2: N 2560, Q4_0 kW 8
            {2048u, 16u, 2u, 8u, 32u},  // Q8_0 (kW 4)
            {512u, 4u, 1u, 4u, 32u},    // small: Q4_0 kW 4
            {512u, 4u, 1u, 8u, 32u},
        };
        for (const pt::DfShape& sh : shapes) {
            const pt::DfWeights w = pt::make_df_weights(rg, sh);
            for (const uint32_t M : {1u, 2u, 4u, 8u, 9u, 12u, 16u, 20u}) {
                const uint32_t pos0 = 27u;  // wraps the 32-slot ring for M > 5
                const pt::DfAct a   = pt::make_act(rg, sh, M);
                for (const int w13 : {0, 1}) {
                    if (sh.bits == 8u && w13 == 1) continue;
                    q4::qwen4_dflash_set_w13_override_for_test(w13);
                    const pt::DfOut ro = pt::make_df_out(sh, M);
                    pt::df_ref(w, a, ro, M, pos0, nullptr);
                    const pt::DfHost ref = pt::df_download(sh, ro, M);
                    const pt::DfOut  fo  = pt::make_df_out(sh, M);
                    q4::q4_dflash_reset_fuse_p22_launches_for_test();
                    const int32_t rc = pt::df_fused(w, a, fo, M, pos0, nullptr);
                    const pt::DfHost got = pt::df_download(sh, fo, M);
                    const bool ok = rc == 0 && q4::q4_dflash_fuse_p22_launches_for_test() == 1u && pt::same_df(got, ref, true);
                    // qkv_out == nullptr: the rope outputs are unchanged (qkv stays untouched garbage)
                    const pt::DfOut fn = pt::make_df_out(sh, M);
                    const int32_t   rn = pt::df_fused(w, a, fn, M, pos0, nullptr, /*with_qkv=*/false);
                    const pt::DfHost gn = pt::df_download(sh, fn, M);
                    const std::vector<uint8_t> garbage(size_t(M) * sh.N() * 2u, 0xCDu);
                    const bool ok_n = rn == 0 && pt::same_df(gn, ref, false) && pt::same_bytes(gn.qkv, garbage);
                    if (!ok || !ok_n) {
                        std::fprintf(stderr, "  FAIL p22w3 dflash fused != unfused K=%u nq=%u bits=%u M=%u w13=%d (rc %d / %d)\n", sh.K,
                                     sh.nq, sh.bits, M, w13, rc, rn);
                    }
                    CHECK(ok && ok_n);
                    all_ok = all_ok && ok && ok_n;
                }
            }
        }
        q4::qwen4_dflash_set_w13_override_for_test(-1);

        const pt::DfShape   sh = shapes[0];
        const pt::DfWeights w  = pt::make_df_weights(rg, sh);
        // Caller-site emulation (block_body gates on the knob): knob 1 -> fused (+1), knob 0 -> unfused pair (+0); same bytes.
        {
            const uint32_t  M = 9u, pos0 = 3u;
            const pt::DfAct a = pt::make_act(rg, sh, M);
            pt::DfHost      res[2];
            for (const int knob : {0, 1}) {
                q4::qwen4_dflash_set_fuse_p22_override_for_test(knob);
                q4::q4_dflash_reset_fuse_p22_launches_for_test();
                const pt::DfOut o = pt::make_df_out(sh, M);
                if (q4::q4_dflash_fuse_p22_enabled()) {
                    CHECK(pt::df_fused(w, a, o, M, pos0, nullptr) == 0);
                } else {
                    pt::df_ref(w, a, o, M, pos0, nullptr);
                }
                res[knob] = pt::df_download(sh, o, M);
                const uint64_t want = knob != 0 ? 1u : 0u;
                CHECK(q4::q4_dflash_fuse_p22_launches_for_test() == want);
                all_ok = all_ok && q4::q4_dflash_fuse_p22_launches_for_test() == want;
            }
            const bool ok = pt::same_df(res[1], res[0], true);
            CHECK(ok);
            all_ok = all_ok && ok;
            q4::qwen4_dflash_set_fuse_p22_override_for_test(-1);
        }
        // rows_exact: every row of an M = 12 launch == that row launched alone (M = 1) at pos0 + r.
        {
            const uint32_t  M = 12u, pos0 = 25u;
            const pt::DfAct a = pt::make_act(rg, sh, M);
            const pt::DfOut fo = pt::make_df_out(sh, M);
            CHECK(pt::df_fused(w, a, fo, M, pos0, nullptr) == 0);
            const pt::DfHost full = pt::df_download(sh, fo, M);
            const size_t     qrow = size_t(sh.nq) * pt::kHd * 2u, kvrow = size_t(sh.kvd()) * 2u, nrow = size_t(sh.N()) * 2u;
            for (uint32_t r = 0u; r < M; ++r) {
                pt::DfAct one;
                one.x  = dalloc(uint64_t(sh.K) * 2u, false);
                one.a8 = dalloc(uint64_t(16u) * sh.K, false);
                one.as = dalloc(uint64_t(16u) * (sh.K / 32u) * 4u, false);
                CHECK_OK(gpu.st->copy_d2d_async(a.x.view(uint64_t(r) * sh.K * 2u, uint64_t(sh.K) * 2u), one.x.view(),
                                                uint64_t(sh.K) * 2u));
                CHECK(q4::k_dflash_q8::launch_quantize_act_q8_0(gpu.st->native_handle(), one.x.dev_ptr(), one.a8.dev_ptr(),
                                                                one.as.dev_ptr(), 1u, sh.K) == 0);
                const pt::DfOut oo = pt::make_df_out(sh, 1u);
                CHECK(pt::df_fused(w, one, oo, 1u, pos0 + r, nullptr) == 0);
                const pt::DfHost g    = pt::df_download(sh, oo, 1u);
                const size_t     slot = size_t((pos0 + r) % sh.cap);
                const bool ok = std::memcmp(g.q.data(), full.q.data() + size_t(r) * qrow, qrow) == 0 &&
                                std::memcmp(g.qkv.data(), full.qkv.data() + size_t(r) * nrow, nrow) == 0 &&
                                std::memcmp(g.rk.data() + slot * kvrow, full.rk.data() + slot * kvrow, kvrow) == 0 &&
                                std::memcmp(g.rv.data() + slot * kvrow, full.rv.data() + slot * kvrow, kvrow) == 0;
                if (!ok) std::fprintf(stderr, "  FAIL p22w3 dflash rows_exact M=%u row %u != M=1 launch\n", M, r);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        // HipGraph: the fused launch reading the anchor from a device step block, captured once, replayed x3 (new activation +
        // anchor each time) == the eager unfused pair on the same step block, bit for bit; +1 at capture only.
        {
            const uint32_t M    = 8u;
            auto           step = dalloc(64u);
            pt::DfAct      a    = pt::make_act(rg, sh, M);
            const pt::DfOut go = pt::make_df_out(sh, M), ro = pt::make_df_out(sh, M);
            uint32_t        anchor = 0u;
            upload_bytes(step.view(0, 4u), &anchor, 4u);
            q4::q4_dflash_reset_fuse_p22_launches_for_test();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            const int32_t rc = pt::df_fused(w, a, go, M, 0u, step.dev_ptr());
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(rc == 0);
            CHECK(q4::q4_dflash_fuse_p22_launches_for_test() == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    anchor = 5u + 13u * rep;  // 5, 18, 31 (wraps the 32-slot ring)
                    upload_bytes(step.view(0, 4u), &anchor, 4u);
                    const std::vector<uint16_t> x = rand_bf16(rg, size_t(M) * sh.K, 1.0 + 0.25 * rep);
                    upload_bytes(a.x.view(), x.data(), x.size() * 2u);
                    CHECK(q4::k_dflash_q8::launch_quantize_act_q8_0(gpu.st->native_handle(), a.x.dev_ptr(), a.a8.dev_ptr(),
                                                                    a.as.dev_ptr(), M, sh.K) == 0);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    pt::df_ref(w, a, ro, M, 0u, step.dev_ptr());
                    const pt::DfHost g = pt::df_download(sh, go, M);
                    const pt::DfHost r = pt::df_download(sh, ro, M);
                    const bool       ok = pt::same_df(g, r, true);
                    if (!ok) std::fprintf(stderr, "  FAIL p22w3 dflash graph replay %u != eager unfused\n", rep);
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
            CHECK(q4::q4_dflash_fuse_p22_launches_for_test() == 1u);  // replays never count
        }
        // Contract negatives: nothing launched.
        {
            const uint32_t  M = 4u;
            const pt::DfAct a = pt::make_act(rg, sh, M);
            const pt::DfOut o = pt::make_df_out(sh, M);
            sync();
            q4::q4_dflash_reset_fuse_p22_launches_for_test();
            void* const hs = gpu.st->native_handle();
            namespace kp22 = ::magneto::qwen4::k_dflash_p22;
            bool ok = !kp22::p22_qkv_rope_supported(M, sh.K, sh.nq, sh.nkv, 64u, sh.cap, 4u) &&
                      !kp22::p22_qkv_rope_supported(M, 500u, sh.nq, sh.nkv, pt::kHd, sh.cap, 4u) &&
                      !kp22::p22_qkv_rope_supported(M, sh.K, sh.nq, sh.nkv, pt::kHd, sh.cap, 5u) &&
                      !kp22::p22_qkv_rope_supported(M, sh.K, 0u, sh.nkv, pt::kHd, sh.cap, 4u) &&
                      kp22::p22_qkv_rope_supported(M, sh.K, sh.nq, sh.nkv, pt::kHd, sh.cap, 4u);
            ok = ok && kp22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), 4u,
                                                                w.qn.dev_ptr(), w.kn.dev_ptr(), nullptr, o.q.dev_ptr(), o.rk.dev_ptr(),
                                                                o.rv.dev_ptr(), M, sh.K, sh.nq, sh.nkv, 64u, sh.cap, 0u, pt::kEps,
                                                                pt::kTheta, nullptr) != 0;
            ok = ok && kp22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), 5u,
                                                                w.qn.dev_ptr(), w.kn.dev_ptr(), nullptr, o.q.dev_ptr(), o.rk.dev_ptr(),
                                                                o.rv.dev_ptr(), M, sh.K, sh.nq, sh.nkv, pt::kHd, sh.cap, 0u, pt::kEps,
                                                                pt::kTheta, nullptr) != 0;
            ok = ok && kp22::launch_dflash_qkv_rope_ring_q8_p22(
                           hs, static_cast<const uint8_t*>(a.a8.dev_ptr()) + 1, a.as.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), 4u,
                           w.qn.dev_ptr(), w.kn.dev_ptr(), nullptr, o.q.dev_ptr(), o.rk.dev_ptr(), o.rv.dev_ptr(), M, sh.K, sh.nq,
                           sh.nkv, pt::kHd, sh.cap, 0u, pt::kEps, pt::kTheta, nullptr) != 0;
            ok = ok && kp22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), 4u,
                                                                w.qn.dev_ptr(), w.kn.dev_ptr(), nullptr, a.a8.dev_ptr(), o.rk.dev_ptr(),
                                                                o.rv.dev_ptr(), M, sh.K, sh.nq, sh.nkv, pt::kHd, sh.cap, 0u, pt::kEps,
                                                                pt::kTheta, nullptr) != 0;  // q_out aliases the activation
            ok = ok && kp22::launch_dflash_qkv_rope_ring_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), w.wq.dev_ptr(), w.ws.dev_ptr(), 4u,
                                                                w.qn.dev_ptr(), w.kn.dev_ptr(), nullptr, o.q.dev_ptr(), o.rk.dev_ptr(),
                                                                o.rv.dev_ptr(), 0u, sh.K, sh.nq, sh.nkv, pt::kHd, sh.cap, 0u, pt::kEps,
                                                                pt::kTheta, nullptr) == 0;  // M == 0: no-op success
            sync();
            ok = ok && q4::q4_dflash_fuse_p22_launches_for_test() == 0u;
            CHECK(ok);
            all_ok = all_ok && ok;
            std::printf("  dflash contract / rejection table: %s\n", ok ? "PASS" : "FAIL");
        }
        std::printf("  DFLASH_FUSE_P22 fused == unfused (Q4_0 kW 8 / 4, Q8_0, W13 0 / 1, M = 1..20) + rows_exact + graph: %s\n",
                    all_ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ DFLASH: multi-layer ingest
    {
        bool all_ok = true;
        struct IngCase {
            pt::DfShape sh;
            uint32_t    layers;
        };
        const IngCase cases[] = {
            {{2048u, 16u, 2u, 4u, 32u}, 5u},  // Qwen4 DFlash2: N = 2 kvd = 512, Q4_0 kW 8, 5 layers -> 50 WGs
            {{2048u, 16u, 2u, 8u, 32u}, 5u},  // Q8_0
            {{512u, 4u, 1u, 4u, 32u}, 3u},    // small: N = 256, K = 512 -> Q4_0 kW 4
            {{512u, 4u, 1u, 8u, 32u}, 8u},    // kP22MaxLayers
        };
        for (const IngCase& c : cases) {
            const pt::IngSet s = pt::make_ing(rg, c.sh, c.layers);
            for (const uint32_t M : {1u, 2u, 5u, 8u, 9u, 16u, 20u}) {
                const uint32_t  pos0 = 29u;  // wraps the 32-slot ring for M > 3
                const pt::DfAct a    = pt::make_act(rg, c.sh, M);
                for (const int w13 : {0, 1}) {
                    if (c.sh.bits == 8u && w13 == 1) continue;
                    q4::qwen4_dflash_set_w13_override_for_test(w13);
                    const pt::IngOut ro = pt::make_ing_out(s, M);
                    pt::ing_ref(s, a, ro, M, pos0, nullptr);
                    const auto       ref = pt::ing_download(s, ro, M, true);
                    const pt::IngOut fo  = pt::make_ing_out(s, M);
                    q4::q4_dflash_reset_fuse_p22_launches_for_test();
                    const int32_t rc  = pt::ing_fused(s, a, fo, M, pos0, nullptr, /*with_kv=*/true);
                    const auto    got = pt::ing_download(s, fo, M, true);
                    // kv_out == nullptr (production): rings identical, kv buffers untouched
                    const pt::IngOut no = pt::make_ing_out(s, M);
                    const int32_t    rn = pt::ing_fused(s, a, no, M, pos0, nullptr, /*with_kv=*/false);
                    const auto       gn = pt::ing_download(s, no, M, false);
                    const auto       rr = pt::ing_download(s, ro, M, false);
                    bool kv_untouched = true;
                    for (size_t l = 0; l < s.w.size(); ++l) {
                        const auto kv = dl<uint8_t>(no.kv[l].view(), size_t(M) * 2u * c.sh.kvd() * 2u);
                        kv_untouched  = kv_untouched && pt::same_bytes(kv, std::vector<uint8_t>(kv.size(), 0xCDu));
                    }
                    const bool ok = rc == 0 && rn == 0 && q4::q4_dflash_fuse_p22_launches_for_test() == 2u &&
                                    pt::same_bytes(got, ref) && pt::same_bytes(gn, rr) && kv_untouched;
                    if (!ok) {
                        std::fprintf(stderr, "  FAIL p22w3 ingest fused != unfused K=%u bits=%u L=%u M=%u w13=%d (rc %d / %d)\n",
                                     c.sh.K, c.sh.bits, c.layers, M, w13, rc, rn);
                    }
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
        }
        q4::qwen4_dflash_set_w13_override_for_test(-1);

        const pt::IngSet s = pt::make_ing(rg, cases[0].sh, cases[0].layers);
        const pt::DfShape& sh = s.sh;
        // rows_exact: every row of a chunk = 9 ingest == that row ingested alone at pos0 + r (every layer's ring slot).
        {
            const uint32_t   M = 9u, pos0 = 26u;
            const pt::DfAct  a = pt::make_act(rg, sh, M);
            const pt::IngOut fo = pt::make_ing_out(s, M);
            CHECK(pt::ing_fused(s, a, fo, M, pos0, nullptr, true) == 0);
            sync();
            const size_t kvrow = size_t(sh.kvd()) * 2u;
            for (uint32_t r = 0u; r < M; ++r) {
                pt::DfAct one;
                one.x  = dalloc(uint64_t(sh.K) * 2u, false);
                one.a8 = dalloc(uint64_t(16u) * sh.K, false);
                one.as = dalloc(uint64_t(16u) * (sh.K / 32u) * 4u, false);
                CHECK_OK(gpu.st->copy_d2d_async(a.x.view(uint64_t(r) * sh.K * 2u, uint64_t(sh.K) * 2u), one.x.view(),
                                                uint64_t(sh.K) * 2u));
                CHECK(q4::k_dflash_q8::launch_quantize_act_q8_0(gpu.st->native_handle(), one.x.dev_ptr(), one.a8.dev_ptr(),
                                                                one.as.dev_ptr(), 1u, sh.K) == 0);
                const pt::IngOut oo = pt::make_ing_out(s, 1u);
                CHECK(pt::ing_fused(s, one, oo, 1u, pos0 + r, nullptr, true) == 0);
                sync();
                const size_t slot = size_t((pos0 + r) % sh.cap);
                bool         ok   = true;
                for (size_t l = 0; l < s.w.size(); ++l) {
                    const auto fk = dl<uint8_t>(fo.rk[l].view(slot * kvrow, kvrow), kvrow);
                    const auto fv = dl<uint8_t>(fo.rv[l].view(slot * kvrow, kvrow), kvrow);
                    const auto fkv = dl<uint8_t>(fo.kv[l].view(size_t(r) * 2u * kvrow, 2u * kvrow), 2u * kvrow);
                    const auto ok_ = dl<uint8_t>(oo.rk[l].view(slot * kvrow, kvrow), kvrow);
                    const auto ov  = dl<uint8_t>(oo.rv[l].view(slot * kvrow, kvrow), kvrow);
                    const auto okv = dl<uint8_t>(oo.kv[l].view(), 2u * kvrow);
                    ok = ok && pt::same_bytes(fk, ok_) && pt::same_bytes(fv, ov) && pt::same_bytes(fkv, okv);
                }
                if (!ok) std::fprintf(stderr, "  FAIL p22w3 ingest rows_exact chunk=%u row %u != chunk=1 ingest\n", M, r);
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
        // HipGraph: the fused ingest reading pos0 from a device step block, captured once, replayed x3 (new activation + position)
        // == the eager unfused per-layer loop on the same step block; +1 at capture only.
        {
            const uint32_t   M    = 9u;
            auto             step = dalloc(64u);
            pt::DfAct        a    = pt::make_act(rg, sh, M);
            const pt::IngOut go = pt::make_ing_out(s, M), ro = pt::make_ing_out(s, M);
            uint32_t         anchor = 0u;
            upload_bytes(step.view(0, 4u), &anchor, 4u);
            q4::q4_dflash_reset_fuse_p22_launches_for_test();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            const int32_t rc = pt::ing_fused(s, a, go, M, 0u, step.dev_ptr(), true);
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(rc == 0);
            CHECK(q4::q4_dflash_fuse_p22_launches_for_test() == 1u);
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                for (uint32_t rep = 0u; rep < 3u; ++rep) {
                    anchor = 3u + 11u * rep;  // 3, 14, 25 (wraps the 32-slot ring)
                    upload_bytes(step.view(0, 4u), &anchor, 4u);
                    const std::vector<uint16_t> x = rand_bf16(rg, size_t(M) * sh.K, 1.0 + 0.5 * rep);
                    upload_bytes(a.x.view(), x.data(), x.size() * 2u);
                    CHECK(q4::k_dflash_q8::launch_quantize_act_q8_0(gpu.st->native_handle(), a.x.dev_ptr(), a.a8.dev_ptr(),
                                                                    a.as.dev_ptr(), M, sh.K) == 0);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    pt::ing_ref(s, a, ro, M, 0u, step.dev_ptr());
                    const bool ok = pt::same_bytes(pt::ing_download(s, go, M, true), pt::ing_download(s, ro, M, true));
                    if (!ok) std::fprintf(stderr, "  FAIL p22w3 ingest graph replay %u != eager unfused\n", rep);
                    CHECK(ok);
                    all_ok = all_ok && ok;
                }
            }
            CHECK(q4::q4_dflash_fuse_p22_launches_for_test() == 1u);  // replays never count
        }
        // Contract negatives: nothing launched.
        {
            namespace kp22 = ::magneto::qwen4::k_dflash_p22;
            const uint32_t   M  = 4u;
            const pt::DfAct  a  = pt::make_act(rg, sh, M);
            const pt::IngOut o  = pt::make_ing_out(s, M);
            void* const      hs = gpu.st->native_handle();
            sync();
            q4::q4_dflash_reset_fuse_p22_launches_for_test();
            const auto call = [&](const kp22::IngestKvLayersP22& il, uint32_t layers, const void* a8p) {
                return kp22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(hs, a8p, a.as.dev_ptr(), sh.bits, il, layers, M, sh.K,
                                                                             sh.nq, sh.nkv, pt::kHd, sh.cap, 0u, pt::kEps,
                                                                             pt::kTheta, nullptr);
            };
            const auto base = pt::ing_layers(s, o, false);
            bool       ok   = call(base, 0u, a.a8.dev_ptr()) != 0 &&                  // no layer
                      call(base, kp22::kP22MaxLayers + 1u, a.a8.dev_ptr()) != 0 &&    // > kP22MaxLayers
                      call(base, uint32_t(s.w.size()), static_cast<const uint8_t*>(a.a8.dev_ptr()) + 1) != 0;  // misaligned
            auto bad = base;
            bad.kv_v_ring[1] = nullptr;  // missing ring
            ok = ok && call(bad, uint32_t(s.w.size()), a.a8.dev_ptr()) != 0;
            bad = base;
            bad.w_qkv_scales_f16[2] = static_cast<const uint8_t*>(base.w_qkv_scales_f16[2]) + 2;  // misaligned scales
            ok = ok && call(bad, uint32_t(s.w.size()), a.a8.dev_ptr()) != 0;
            bad = base;
            bad.kv_out_bf16[0] = a.a8.dev_ptr();  // output aliasing the activation
            ok = ok && call(bad, uint32_t(s.w.size()), a.a8.dev_ptr()) != 0;
            ok = ok && kp22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22(hs, a.a8.dev_ptr(), a.as.dev_ptr(), sh.bits, base,
                                                                             uint32_t(s.w.size()), M, sh.K, sh.nq, sh.nkv, 64u,
                                                                             sh.cap, 0u, pt::kEps, pt::kTheta, nullptr) != 0;
            sync();
            ok = ok && q4::q4_dflash_fuse_p22_launches_for_test() == 0u;
            CHECK(ok);
            all_ok = all_ok && ok;
            std::printf("  ingest contract / rejection table: %s\n", ok ? "PASS" : "FAIL");
        }
        std::printf("  DFLASH_FUSE_P22 ingest (5 / 3 / 8 layers, Q4_0 kW 8 / 4, Q8_0, W13 0 / 1, chunk 1..20) + rows_exact + graph: %s\n",
                    all_ok ? "PASS" : "FAIL");
    }
}
