// models/qwen4/tests/test_p29w3_exl3_w4a8.inc -- Phase 29 Wave 3 [P29-W3] (GPU): ordered-ticket producer / consumer W4A8 launches.
//   1A `MAGNETO_EXL3_W4A8_GDN_OUT_FUSE_P29W3`: `launch_exl3_w4a8_gdn_out_fused_p29w3` (gated RMSNorm + suh + WHT-128 + per-row INT8 quant
//      fused into the `dense_bm16` o_proj) vs the 2-launch chain `launch_gated_rmsnorm_had_quant_w14` + `launch_exl3_w4a8_dense_preq`.
//   1B `MAGNETO_EXL3_W4A8_MULTI_FQ_P29W3`: `launch_exl3_w4a8_dense_multi` (2..4 `mul24` targets, deduplicated `suh` slots, uniform / mixed
//      `k_bits`) vs `launch_exl3_w4a8_dense` per target.
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own):
//   models/qwen4/tests/test_qwen4_kernels_gpu.cpp (it already includes "../kernels/qwen4_kernels.hpp" for the w14 reference)
//     (1) #include "test_p29w3_exl3_w4a8.inc"   // INSIDE the anonymous namespace, after the last test_p29w2_*.inc include. Like
//                                               // test_p28_hs_gdn.inc it closes / reopens that namespace around its own include
//                                               // ("exl3_w4a8_launchers.hpp", #pragma once).
//     (2) CHECK(qwen4_p29w3_exl3_w4a8_gpu_test()); // main(), last (after CHECK(qwen4_p29w2_hs_p2p_seed_gpu_test())); counts its own CHECKs
//   models/qwen4/tests/test_qwen4_exl3_gpu.cpp (1B defaults ON and intercepts the default M = 2..16 multi route, so the pre-P29W3 suites
//   that assert `kMultiFused` / `kMultiMixedP21` / `kDenseBm16P24` / `kHadqReg` / multi-launch deltas of `launch_exl3_w4a8_dense_multi`
//   must keep the pre-P29W3 route): with the other pre-phase pins at the top of main():
//         magneto::kernels::exl3_w4a8_set_multi_fq_p29w3_override_for_test(0);
//         magneto::kernels::exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(0);   // (no pre-P29W3 caller; harmless)
//   and, if a later suite there should see the defaults again, reset both to -1 before it.
// Harness used: CHECK, CHECK_OK, gpu, sync, dalloc, dup, dl, upload_bytes, Rng (u64 / uni / gauss), rand_bf16, uni_bf16, HipGraphExec,
// launch_gated_rmsnorm_had_quant_w14 (magneto::qwen4). Every helper lives in `p29w3t`; every override this file touches is restored to
// -1 at the end (also on a failing CHECK: RAII guard).
//
// (P29W3-0) Knobs: override / getter round trips (0 / 1 / 7 -> clamp 1, negative -> -1), env default 1 when unset, `*_active`, counter
//           slots < kExl3W4A8P15KernelCount, `exl3_w4a8_reset_p29w3_launch_counts_for_test`.
// (P29W3-1) 1A parity, nv in {16, 32} x k_bits in {3, 4, 5, 6} x N in {2048, 4096} x out F32 / BF16 x M in {2, 4, 8, 15, 16}
//           (wmma_min_m 2): on a FULLY 0xA5-poisoned workspace (the `done` header included -> entry sanitize every call), `y` and the
//           workspace prefix (`done` header, `a_i8[M][K]`, `a_scale[M]`) BITWISE == the chain's; the header is all-zero afterwards;
//           `kGdnOutFuseP29W3` +1 per call; 0 NaN / Inf. rows_exact: every fused row BITWISE == the M = 1 chain of that row
//           (`w14` T = 1 packed words + `gemv_m1_preq`).
// (P29W3-2) 1A non-finite / huge inputs (+-inf / NaN / 3e38 o elements, an all-zero head, |z| = 1e30 -> sigmoid 0 / 1): BITWISE == chain.
// (P29W3-3) 1A poisoned `done` headers (all 0xFF, all 0x5A, mixed poison-bit / huge words) + 2 back-to-back launches without host sync:
//           BITWISE == chain, header all-zero after every launch.
// (P29W3-4) 1A HipGraph: captured once (counter +1 at capture only), 3 replays with mutated o / z == the eager chain, header zero.
// (P29W3-5) 1A fallbacks return false and launch NOTHING (poisoned `y` untouched, counter +0): knob 0, ATOMIC_SK 1, M = 1 / 17,
//           M < wmma_min_m, force_simt, null ws / o / z / norm_w / y / trellis, codebook 2, k_bits 2 / 8, nv 8 / 24, K != nv * 128,
//           N % 128 != 0.
// (P29W3-6) 1B parity, count in {2, 3, 4} x M in {2, 5, 8, 16} x K in {2048, 4096} x k_bits {3, 4, 5, 6, 8} and mixed 4 / 6 / 6 / 4 x
//           suh distinct / all shared / pairwise shared, target N = 1024 / 512 / 2048 / 256, per-target F32 / BF16: every output BITWISE
//           == `launch_exl3_w4a8_dense` on that target alone (0xA5-poisoned multi workspace), `kMultiFqP29W3` +1 (+ `kMultiFqMixedP29W3`
//           iff mixed), multi-launch count +1, header zero after. rows_exact (K = 2048, KB 4 and mixed, count 4, M = 16): rows == the
//           per-target M = 1 `launch_exl3_w4a8_dense` rows.
// (P29W3-7) 1B poisoned headers + back-to-back, HipGraph (count 3 mixed, M = 8: captured once, 3 replays with mutated x == eager).
// (P29W3-8) 1B fallbacks (P29W3 counters +0, outputs still BITWISE == per-target dense): knob 0, MULTI 0, ATOMIC_SK 1, M = 1 / 17,
//           force_simt, M < wmma_min_m, K = 8192, a `mul1` target, and the U = 4 slots of M = 16 / K = 4096 / N = 128 not fitting the
//           caller's `exl3_w4a8_dense_ws_bytes(M, K, max N)` (while the shared-suh U = 1 twin of the same shapes fits and runs).

} // namespace
#include "exl3_w4a8_launchers.hpp"
namespace {
namespace p29w3t {

namespace mk = ::magneto::kernels;
namespace mq = ::magneto::qwen4;
using K15    = mk::Exl3W4A8P15Kernel;

constexpr float    kEps  = 1e-6f;
constexpr uint32_t kMaxM = 16u;
constexpr uint32_t kMinM = 2u; // wmma_min_m of every launcher call here (M = 2 is a bm16 shape)

inline void reset_hooks() {
    mk::exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(-1);
    mk::exl3_w4a8_set_multi_fq_p29w3_override_for_test(-1);
    mk::exl3_w4a8_set_atomic_sk_override_for_test(-1);
    mk::exl3_w4a8_set_multi_override_for_test(-1);
    mk::exl3_w4a8_set_bm16_pf_override_for_test(-1);
}

struct HookGuard {
    ~HookGuard() { reset_hooks(); }
};

// Both P29W3 knobs + the contracts they need (ATOMIC_SK 2, MULTI 1, BM16_PF 4): independent of the environment.
inline void pin(int gdn, int multi) {
    reset_hooks();
    mk::exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(gdn);
    mk::exl3_w4a8_set_multi_fq_p29w3_override_for_test(multi);
    mk::exl3_w4a8_set_atomic_sk_override_for_test(2);
    mk::exl3_w4a8_set_multi_override_for_test(1);
    mk::exl3_w4a8_set_bm16_pf_override_for_test(4);
}

inline bool     env_unset(const char* n) {
    const char* e = std::getenv(n);
    return e == nullptr || e[0] == '\0';
}
inline uint64_t cnt(K15 k) { return mk::exl3_w4a8_p15_launch_count_for_test(k); }
inline void*    st() { return gpu.st->native_handle(); }
inline uint8_t* ptr(const DeviceBuffer& b, uint64_t off = 0u) { return static_cast<uint8_t*>(b.dev_ptr()) + off; }
inline void     poison(const DeviceBuffer& b) { CHECK_OK(gpu.st->memset_async(b.view(), 0xA5, b.size())); }

inline std::vector<uint8_t> bytes(const DeviceBuffer& b, uint64_t off, uint64_t n) { return dl<uint8_t>(b.view(off, n), n); }

inline size_t ndiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t off_b = 0u) {
    if (off_b + a.size() > b.size()) return a.size() + 1u;
    size_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i) d += (a[i] != b[off_b + i]) ? 1u : 0u;
    return d;
}

inline size_t nonfinite(const std::vector<uint8_t>& v, bool f32) {
    size_t n = 0u;
    if (f32) {
        for (size_t i = 0u; i + 4u <= v.size(); i += 4u) {
            uint32_t w;
            std::memcpy(&w, v.data() + i, 4u);
            n += ((w & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
        }
    } else {
        for (size_t i = 0u; i + 2u <= v.size(); i += 2u) {
            uint16_t h;
            std::memcpy(&h, v.data() + i, 2u);
            n += ((h & 0x7F80u) == 0x7F80u) ? 1u : 0u;
        }
    }
    return n;
}

inline size_t nonzero(const std::vector<uint8_t>& v, size_t n) {
    size_t c = 0u;
    for (size_t i = 0u; i < n && i < v.size(); ++i) c += (v[i] != 0u) ? 1u : 0u;
    return c;
}

inline size_t count_not(const std::vector<uint8_t>& v, uint8_t pat) {
    size_t c = 0u;
    for (const uint8_t b : v) c += (b != pat) ? 1u : 0u;
    return c;
}

// FP16 RNE encoder for test data (|v| within the normal range).
inline uint16_t f2h(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    const uint32_t m   = (u & 0x7FFFFFu) >> 13;
    const uint32_t rem = u & 0x1FFFu;
    uint32_t       h   = (static_cast<uint32_t>(e) << 10) | m;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(s | h);
}

// Random-sign FP16 magnitudes in [lo, hi] (`suh` / `svh`).
inline std::vector<uint16_t> f16_scales(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        x                = f2h(static_cast<float>((r.u64() & 1u) ? mag : -mag));
    }
    return v;
}

// `[K / 16, N / 16, 16 * k_bits]` int16 trellis words: every 16-bit pattern is a valid trellis state.
inline std::vector<uint16_t> trellis(Rng& r, uint32_t K, uint32_t N, uint32_t kb) {
    std::vector<uint16_t> v(static_cast<size_t>(K / 16u) * (N / 16u) * 16u * kb);
    for (auto& w : v) w = static_cast<uint16_t>(r.u64() >> 48);
    return v;
}

struct Lin {
    DeviceBuffer       tr, su, sv;
    mk::Exl3LinearView w{};
};

inline void make_lin(Rng& r, Lin& l, uint32_t K, uint32_t N, uint32_t kb, uint8_t cb = 3u) {
    l.tr          = dup(trellis(r, K, N, kb));
    l.su          = dup(f16_scales(r, K, 0.5, 1.5));
    l.sv          = dup(f16_scales(r, N, 0.05, 0.18));
    l.w           = mk::Exl3LinearView{};
    l.w.trellis_i16 = l.tr.dev_ptr();
    l.w.suh_f16     = l.su.dev_ptr();
    l.w.svh_f16     = l.sv.dev_ptr();
    l.w.K           = K;
    l.w.N           = N;
    l.w.k_bits      = kb;
    l.w.codebook    = cb;
}

// 1KiB `done` header patterns: every handshake word >= its limit (values below a limit are undetectable by contract).
inline std::vector<uint32_t> header_pattern(uint32_t pat) {
    std::vector<uint32_t> h(256u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        if (pat == 0u)      h[i] = 0xFFFFFFFFu;
        else if (pat == 1u) h[i] = 0x5A5A5A5Au;
        else                h[i] = 0x40000000u + i * 977u;
    }
    if (pat >= 2u) {
        h[248] = 0x7FFFFFFFu; // ticket
        h[249] = 0x80000003u; // ready with the poison bit of a timed-out launch
        h[250] = 0xFFFFFFF0u; // depart
    }
    return h;
}

struct Tally {
    size_t d_y = 0u, d_ws = 0u, d_rows = 0u, cnt_bad = 0u, hdr_bad = 0u, d_graph = 0u, nonfin = 0u, fb_bad = 0u, cases = 0u;
};

// =============================================================================================================================
// 1A: gdn_out fused o_proj
// =============================================================================================================================
struct Gdn {
    uint32_t     nv = 0u, K = 0u, N = 0u, kb = 0u;
    Lin          lin;
    DeviceBuffer nw;
};

inline void make_gdn(Rng& r, Gdn& g, uint32_t nv, uint32_t kb, uint32_t N) {
    g.nv = nv;
    g.K  = nv * 128u;
    g.N  = N;
    g.kb = kb;
    make_lin(r, g.lin, g.K, N, kb);
    g.nw = dup(uni_bf16(r, 128u, 0.5, 1.5));
}

struct WsOff {
    uint64_t done = 0u, a_i8 = 0u, a_sc = 0u, done_b = 0u;
    uint64_t prefix(uint32_t M) const { return a_sc + uint64_t(M) * 4u; }
};

inline WsOff ws_off(uint32_t M, uint32_t K) {
    WsOff o;
    mk::exl3_w4a8_dense_ws_a_offsets(M, K, &o.done, &o.a_i8, &o.a_sc, &o.done_b);
    return o;
}

// Reference: `launch_gated_rmsnorm_had_quant_w14` + `launch_exl3_w4a8_dense_preq` (rows `[row0, row0 + M)` of o / z).
inline void chain_1a(const Gdn& g, const DeviceBuffer& o, const DeviceBuffer& z, uint32_t row0, uint32_t M, bool f32,
                     const DeviceBuffer& ws, void* y) {
    const WsOff    wo  = ws_off(M, g.K);
    const uint64_t off = uint64_t(row0) * g.K * 2u, nb = uint64_t(M) * g.K * 2u;
    CHECK_OK(mq::launch_gated_rmsnorm_had_quant_w14(*gpu.st, o.view(off, nb), z.view(off, nb), g.nw.view(), g.lin.su.view(), ws.view(), M,
                                                    g.nv, kEps, wo.a_i8, wo.a_sc, wo.done, wo.done_b));
    mk::launch_exl3_w4a8_dense_preq(st(), g.lin.w, y, ws.dev_ptr(), M, f32, kMinM, false);
}

inline bool fused_1a(const Gdn& g, const void* o, const void* z, uint32_t M, bool f32, void* ws, void* y, uint32_t wmma_min_m = kMinM,
                     bool force_simt = false) {
    return mk::launch_exl3_w4a8_gdn_out_fused_p29w3(st(), g.lin.w, o, z, g.nw.dev_ptr(), y, ws, M, g.nv, kEps, f32, wmma_min_m,
                                                    force_simt);
}

// One fused-vs-chain comparison on the CURRENT o / z contents (both workspaces / outputs 0xA5-poisoned first unless `keep_ws`).
struct Cmp1a {
    size_t dy = 0u, dws = 0u, hdr = 0u, nonfin = 0u;
    bool   launched = false;
    std::vector<uint8_t> y;
};

inline Cmp1a cmp_1a(const Gdn& g, const DeviceBuffer& o, const DeviceBuffer& z, uint32_t M, bool f32, const DeviceBuffer& ws_r,
                    const DeviceBuffer& ws_p, const DeviceBuffer& y_r, const DeviceBuffer& y_p, bool keep_ws = false) {
    const uint64_t yb = uint64_t(M) * g.N * (f32 ? 4u : 2u);
    const WsOff    wo = ws_off(M, g.K);
    poison(ws_r);
    poison(y_r);
    chain_1a(g, o, z, 0u, M, f32, ws_r, y_r.dev_ptr());
    if (!keep_ws) poison(ws_p);
    poison(y_p);
    Cmp1a c;
    c.launched = fused_1a(g, o.dev_ptr(), z.dev_ptr(), M, f32, ws_p.dev_ptr(), y_p.dev_ptr());
    const auto ry = bytes(y_r, 0u, yb), rw = bytes(ws_r, 0u, wo.prefix(M));
    c.y           = bytes(y_p, 0u, yb);
    const auto gw = bytes(ws_p, 0u, wo.prefix(M));
    c.dy          = ndiff(c.y, ry);
    c.dws         = ndiff(gw, rw);
    c.hdr         = nonzero(gw, 1024u);
    c.nonfin      = nonfinite(c.y, f32);
    return c;
}

// (P29W3-1) parity + rows_exact sweep for one weight configuration.
inline void gdn_sweep(Rng& r, uint32_t nv, uint32_t kb, uint32_t N, Tally& t) {
    Gdn g;
    make_gdn(r, g, nv, kb, N);
    const uint32_t K    = g.K;
    DeviceBuffer   o    = dup(rand_bf16(r, size_t(kMaxM) * K, 1.0));
    DeviceBuffer   z    = dup(rand_bf16(r, size_t(kMaxM) * K, 1.5));
    const uint64_t ws_b = mk::exl3_w4a8_dense_ws_bytes(kMaxM, K, N), y_b = uint64_t(kMaxM) * N * 4u;
    DeviceBuffer   ws_r = dalloc(ws_b), ws_p = dalloc(ws_b), ws_1 = dalloc(mk::exl3_w4a8_dense_ws_bytes(1u, K, N));
    DeviceBuffer   y_r = dalloc(y_b), y_p = dalloc(y_b), y_rows = dalloc(y_b);
    for (const bool f32 : {true, false}) {
        const uint64_t esz = f32 ? 4u : 2u;
        // rows_exact reference: the M = 1 chain of every row (w14 T = 1 packed words + `gemv_m1_preq`).
        poison(y_rows);
        for (uint32_t m = 0u; m < kMaxM; ++m) {
            poison(ws_1);
            chain_1a(g, o, z, m, 1u, f32, ws_1, ptr(y_rows, uint64_t(m) * N * esz));
        }
        const auto rows = bytes(y_rows, 0u, uint64_t(kMaxM) * N * esz);
        for (const uint32_t M : {2u, 4u, 8u, 15u, 16u}) {
            pin(1, 1);
            const uint64_t c0 = cnt(K15::kGdnOutFuseP29W3);
            const Cmp1a    c  = cmp_1a(g, o, z, M, f32, ws_r, ws_p, y_r, y_p);
            const bool     cb = !c.launched || cnt(K15::kGdnOutFuseP29W3) != c0 + 1u;
            const size_t   dr = ndiff(c.y, rows);
            if (c.dy != 0u || c.dws != 0u || dr != 0u || c.hdr != 0u || cb || c.nonfin != 0u) {
                std::fprintf(stderr,
                             "  FAIL p29w3 1A nv=%u kb=%u N=%u M=%u f32=%d: diff y=%zu ws=%zu rows=%zu hdr_nonzero=%zu launched=%d cnt_bad=%d "
                             "nonfinite=%zu\n",
                             nv, kb, N, M, f32 ? 1 : 0, c.dy, c.dws, dr, c.hdr, c.launched ? 1 : 0, cb ? 1 : 0, c.nonfin);
            }
            t.d_y += c.dy;
            t.d_ws += c.dws;
            t.d_rows += dr;
            t.hdr_bad += c.hdr;
            t.cnt_bad += cb ? 1u : 0u;
            t.nonfin += c.nonfin;
            ++t.cases;
        }
    }
}

// (P29W3-2) non-finite / huge inputs.
inline void gdn_nonfinite(Rng& r, Tally& t) {
    constexpr uint32_t M = 8u;
    Gdn                g;
    make_gdn(r, g, 16u, 4u, 2048u);
    const uint32_t        K  = g.K;
    std::vector<uint16_t> ov = rand_bf16(r, size_t(kMaxM) * K, 1.0), zv = rand_bf16(r, size_t(kMaxM) * K, 1.5);
    ov[size_t(1) * K + 5u]   = 0x7F80u;                                       // +inf (row 1 -> amax inf -> scale 0)
    ov[size_t(2) * K + 300u] = 0xFFC1u;                                       // NaN (row 2)
    ov[size_t(3) * K + 7u]   = f2b(3.0e38f);                                  // huge (row 3: ss overflows to inf)
    for (uint32_t c = 0u; c < 128u; ++c) ov[size_t(4) * K + 256u + c] = 0u;  // an all-zero head (row 4: r = 1 / sqrt(eps))
    for (uint32_t c = 0u; c < 64u; ++c) zv[size_t(5) * K + c] = f2b((c & 1u) ? 1.0e30f : -1.0e30f); // sigmoid -> 0 / 1 (row 5)
    ov[size_t(6) * K + 9u] = 0xFF80u;                                         // -inf (row 6)
    DeviceBuffer   o = dup(ov), z = dup(zv);
    const uint64_t ws_b = mk::exl3_w4a8_dense_ws_bytes(kMaxM, K, g.N), y_b = uint64_t(kMaxM) * g.N * 4u;
    DeviceBuffer   ws_r = dalloc(ws_b), ws_p = dalloc(ws_b), y_r = dalloc(y_b), y_p = dalloc(y_b);
    for (const bool f32 : {true, false}) {
        pin(1, 1);
        const Cmp1a c = cmp_1a(g, o, z, M, f32, ws_r, ws_p, y_r, y_p);
        if (c.dy != 0u || c.dws != 0u || c.hdr != 0u || !c.launched) {
            std::fprintf(stderr, "  FAIL p29w3 1A non-finite f32=%d: diff y=%zu ws=%zu hdr=%zu launched=%d\n", f32 ? 1 : 0, c.dy, c.dws,
                         c.hdr, c.launched ? 1 : 0);
        }
        t.d_y += c.dy;
        t.d_ws += c.dws;
        t.hdr_bad += c.hdr;
        t.cnt_bad += c.launched ? 0u : 1u;
        ++t.cases;
    }
}

// (P29W3-3) poisoned `done` headers + back-to-back launches.
inline void gdn_poison(Rng& r, Tally& t) {
    constexpr uint32_t M = 8u;
    Gdn                g;
    make_gdn(r, g, 32u, 5u, 4096u);
    const uint32_t K = g.K;
    DeviceBuffer   o = dup(rand_bf16(r, size_t(kMaxM) * K, 1.0)), z = dup(rand_bf16(r, size_t(kMaxM) * K, 1.5));
    const uint64_t ws_b = mk::exl3_w4a8_dense_ws_bytes(kMaxM, K, g.N), y_b = uint64_t(kMaxM) * g.N * 4u;
    DeviceBuffer   ws_r = dalloc(ws_b), ws_p = dalloc(ws_b), y_r = dalloc(y_b), y_p = dalloc(y_b);
    for (uint32_t pat = 0u; pat < 3u; ++pat) {
        pin(1, 1);
        poison(ws_p);
        const auto h = header_pattern(pat);
        upload_bytes(ws_p.view(0u, 1024u), h.data(), 1024u);
        for (uint32_t rep = 0u; rep < 3u; ++rep) { // rep 1 / 2: back-to-back on the self-reset header (no host sync in between)
            const Cmp1a c = cmp_1a(g, o, z, M, (rep & 1u) == 0u, ws_r, ws_p, y_r, y_p, /*keep_ws=*/true);
            if (c.dy != 0u || c.dws != 0u || c.hdr != 0u || !c.launched) {
                std::fprintf(stderr, "  FAIL p29w3 1A poisoned header pat=%u rep=%u: diff y=%zu ws=%zu hdr=%zu launched=%d\n", pat, rep,
                             c.dy, c.dws, c.hdr, c.launched ? 1 : 0);
            }
            t.d_y += c.dy;
            t.d_ws += c.dws;
            t.hdr_bad += c.hdr;
            t.cnt_bad += c.launched ? 0u : 1u;
            ++t.cases;
        }
    }
    // Two fused launches enqueued without any host interaction in between (different M / dtype), then the checks.
    pin(1, 1);
    poison(ws_p);
    poison(y_p);
    poison(y_r);
    DeviceBuffer y_p2 = dalloc(y_b), y_r2 = dalloc(y_b);
    poison(y_p2);
    poison(y_r2);
    const bool l0 = fused_1a(g, o.dev_ptr(), z.dev_ptr(), 16u, true, ws_p.dev_ptr(), y_p.dev_ptr());
    const bool l1 = fused_1a(g, o.dev_ptr(), z.dev_ptr(), 3u, false, ws_p.dev_ptr(), y_p2.dev_ptr());
    const auto gw = bytes(ws_p, 0u, 1024u);
    poison(ws_r);
    chain_1a(g, o, z, 0u, 16u, true, ws_r, y_r.dev_ptr());
    poison(ws_r);
    chain_1a(g, o, z, 0u, 3u, false, ws_r, y_r2.dev_ptr());
    const size_t d = ndiff(bytes(y_p, 0u, uint64_t(16u) * g.N * 4u), bytes(y_r, 0u, uint64_t(16u) * g.N * 4u)) +
                     ndiff(bytes(y_p2, 0u, uint64_t(3u) * g.N * 2u), bytes(y_r2, 0u, uint64_t(3u) * g.N * 2u));
    const size_t hz = nonzero(gw, 1024u);
    if (d != 0u || hz != 0u || !l0 || !l1) {
        std::fprintf(stderr, "  FAIL p29w3 1A back-to-back M=16/3: diff=%zu hdr=%zu launched=%d/%d\n", d, hz, l0 ? 1 : 0, l1 ? 1 : 0);
    }
    t.d_y += d;
    t.hdr_bad += hz;
    t.cnt_bad += (l0 && l1) ? 0u : 1u;
    t.cases += 2u;
}

// (P29W3-4) HipGraph capture + 3 replays with mutated inputs.
inline void gdn_graph(Rng& r, Tally& t) {
    constexpr uint32_t M = 8u;
    Gdn                g;
    make_gdn(r, g, 16u, 4u, 2048u);
    const uint32_t K = g.K;
    DeviceBuffer   o = dup(rand_bf16(r, size_t(kMaxM) * K, 1.0)), z = dup(rand_bf16(r, size_t(kMaxM) * K, 1.5));
    const uint64_t ws_b = mk::exl3_w4a8_dense_ws_bytes(kMaxM, K, g.N), y_b = uint64_t(kMaxM) * g.N * 2u;
    DeviceBuffer   ws_r = dalloc(ws_b), ws_p = dalloc(ws_b), y_r = dalloc(y_b), y_p = dalloc(y_b);
    pin(1, 1);
    poison(ws_p);
    sync();
    const uint64_t                c0 = cnt(K15::kGdnOutFuseP29W3);
    std::unique_ptr<HipGraphExec> exec;
    bool                          launched = false;
    CHECK_OK(gpu.st->begin_capture());
    launched = fused_1a(g, o.dev_ptr(), z.dev_ptr(), M, false, ws_p.dev_ptr(), y_p.dev_ptr());
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    const uint64_t c1 = cnt(K15::kGdnOutFuseP29W3);
    if (!launched || c1 != c0 + 1u) {
        std::fprintf(stderr, "  FAIL p29w3 1A graph capture: launched=%d counter delta=%llu\n", launched ? 1 : 0,
                     static_cast<unsigned long long>(c1 - c0));
        ++t.cnt_bad;
    }
    if (exec == nullptr || !exec->valid()) return;
    const uint64_t yb = uint64_t(M) * g.N * 2u;
    for (uint32_t rep = 0u; rep < 3u; ++rep) {
        const auto ov = rand_bf16(r, size_t(kMaxM) * K, 0.5 + rep), zv = rand_bf16(r, size_t(kMaxM) * K, 1.0 + rep);
        upload_bytes(o.view(), ov.data(), ov.size() * 2u);
        upload_bytes(z.view(), zv.data(), zv.size() * 2u);
        poison(y_p);
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        const auto gy = bytes(y_p, 0u, yb), gw = bytes(ws_p, 0u, ws_off(M, K).prefix(M));
        poison(ws_r);
        poison(y_r);
        chain_1a(g, o, z, 0u, M, false, ws_r, y_r.dev_ptr());
        const size_t dd = ndiff(gy, bytes(y_r, 0u, yb)) + ndiff(gw, bytes(ws_r, 0u, ws_off(M, K).prefix(M)));
        const size_t hz = nonzero(gw, 1024u);
        if (dd != 0u || hz != 0u) std::fprintf(stderr, "  FAIL p29w3 1A graph replay %u: diff=%zu hdr=%zu\n", rep, dd, hz);
        t.d_graph += dd;
        t.hdr_bad += hz;
        t.nonfin += nonfinite(gy, false);
    }
    if (cnt(K15::kGdnOutFuseP29W3) != c1) ++t.cnt_bad; // replays never touch the host counter
}

// (P29W3-5) fallbacks: false, nothing launched.
inline void gdn_fallbacks(Rng& r, Tally& t) {
    Gdn g16, g32, g8;
    make_gdn(r, g16, 16u, 4u, 2048u);
    make_gdn(r, g32, 32u, 4u, 2048u);
    make_gdn(r, g8, 16u, 8u, 2048u); // k_bits 8: outside 3..6
    const uint32_t K = 4096u;
    DeviceBuffer   o = dup(rand_bf16(r, size_t(17u) * K, 1.0)), z = dup(rand_bf16(r, size_t(17u) * K, 1.5));
    DeviceBuffer   ws = dalloc(mk::exl3_w4a8_dense_ws_bytes(17u, K, 2048u)), y = dalloc(uint64_t(17u) * 2048u * 4u);
    auto           expect_none = [&](const char* what, const Gdn& g, const mk::Exl3LinearView& w, const void* op, const void* zp,
                           const void* nwp, void* yp, void* wsp, uint32_t M, uint32_t nv, uint32_t mmin, bool simt) {
        poison(y);
        sync();
        const uint64_t c0 = cnt(K15::kGdnOutFuseP29W3);
        const bool     l  = mk::launch_exl3_w4a8_gdn_out_fused_p29w3(st(), w, op, zp, nwp, yp, wsp, M, nv, kEps, true, mmin, simt);
        sync();
        const size_t touched = count_not(bytes(y, 0u, y.size()), 0xA5u);
        const bool   bad     = l || cnt(K15::kGdnOutFuseP29W3) != c0 || touched != 0u;
        if (bad) std::fprintf(stderr, "  FAIL p29w3 1A fallback %s: returned %d, touched %zu bytes\n", what, l ? 1 : 0, touched);
        t.fb_bad += bad ? 1u : 0u;
        ++t.cases;
        (void)g;
    };
    void* const    o_p = o.dev_ptr();
    void* const    z_p = z.dev_ptr();
    void* const    y_p = y.dev_ptr();
    void* const    w_p = ws.dev_ptr();
    const void*    n16 = g16.nw.dev_ptr();
    pin(1, 1);
    expect_none("M=1", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 1u, 16u, 1u, false);
    expect_none("M=17", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 17u, 16u, kMinM, false);
    expect_none("M<wmma_min_m", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 4u, 16u, 8u, false);
    expect_none("force_simt", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, true);
    expect_none("ws=null", g16, g16.lin.w, o_p, z_p, n16, y_p, nullptr, 8u, 16u, kMinM, false);
    expect_none("o=null", g16, g16.lin.w, nullptr, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
    expect_none("z=null", g16, g16.lin.w, o_p, nullptr, n16, y_p, w_p, 8u, 16u, kMinM, false);
    expect_none("norm_w=null", g16, g16.lin.w, o_p, z_p, nullptr, y_p, w_p, 8u, 16u, kMinM, false);
    expect_none("y=null", g16, g16.lin.w, o_p, z_p, n16, nullptr, w_p, 8u, 16u, kMinM, false);
    {
        mk::Exl3LinearView w = g16.lin.w;
        w.trellis_i16        = nullptr;
        expect_none("trellis=null", g16, w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
        w             = g16.lin.w;
        w.codebook    = 2u;
        expect_none("codebook 2", g16, w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
        w             = g16.lin.w;
        w.k_bits      = 2u;
        expect_none("k_bits 2", g16, w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
        w             = g16.lin.w;
        w.N           = 2000u;
        expect_none("N%128", g16, w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
    }
    expect_none("k_bits 8", g8, g8.lin.w, o_p, z_p, g8.nw.dev_ptr(), y_p, w_p, 8u, 16u, kMinM, false);
    expect_none("nv 8", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 8u, 8u, kMinM, false);
    expect_none("nv 24", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 8u, 24u, kMinM, false);
    expect_none("K != nv*128", g32, g32.lin.w, o_p, z_p, g32.nw.dev_ptr(), y_p, w_p, 8u, 16u, kMinM, false); // K 4096, nv 16
    pin(0, 1);
    expect_none("knob 0", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
    pin(1, 1);
    mk::exl3_w4a8_set_atomic_sk_override_for_test(1);
    expect_none("ATOMIC_SK 1", g16, g16.lin.w, o_p, z_p, n16, y_p, w_p, 8u, 16u, kMinM, false);
    reset_hooks();
}

// =============================================================================================================================
// 1B: dense_multi ordered-ticket launch
// =============================================================================================================================
constexpr uint32_t kTgtN[4] = {1024u, 512u, 2048u, 256u};

struct Multi {
    uint32_t K = 0u;
    Lin      lin[4];
};

inline void make_multi(Rng& r, Multi& mu, uint32_t K, const uint32_t (&kb)[4]) {
    mu.K = K;
    for (uint32_t t = 0u; t < 4u; ++t) make_lin(r, mu.lin[t], K, kTgtN[t], kb[t]);
}

// suh mode: 0 = distinct, 1 = all shared (target 0's), 2 = pairwise (target t % 2's).
inline mk::Exl3LinearView tview(const Multi& mu, uint32_t t, uint32_t suh_mode) {
    mk::Exl3LinearView w = mu.lin[t].w;
    const uint32_t     s = (suh_mode == 0u) ? t : ((suh_mode == 1u) ? 0u : (t & 1u));
    w.suh_f16            = mu.lin[s].su.dev_ptr();
    return w;
}

inline uint32_t n_slots(uint32_t count, uint32_t suh_mode) { return (suh_mode == 0u) ? count : ((suh_mode == 1u) ? 1u : std::min(count, 2u)); }

struct MultiBufs {
    DeviceBuffer y_r[4], y_p[4], ws_r[4], ws_p;
};

inline void make_multi_bufs(MultiBufs& b, uint32_t Mmax, uint32_t K) {
    uint32_t max_n = 0u;
    for (uint32_t t = 0u; t < 4u; ++t) {
        b.y_r[t]  = dalloc(uint64_t(Mmax) * kTgtN[t] * 4u);
        b.y_p[t]  = dalloc(uint64_t(Mmax) * kTgtN[t] * 4u);
        b.ws_r[t] = dalloc(mk::exl3_w4a8_dense_ws_bytes(Mmax, K, kTgtN[t]));
        max_n     = std::max(max_n, kTgtN[t]);
    }
    b.ws_p = dalloc(mk::exl3_w4a8_dense_ws_bytes(Mmax, K, max_n));
}

// Per-target reference outputs (`launch_exl3_w4a8_dense` alone), byte vectors.
inline std::vector<std::vector<uint8_t>> multi_ref(const Multi& mu, const DeviceBuffer& x, uint32_t count, uint32_t M, uint32_t suh_mode,
                                                   uint32_t f32_mask, MultiBufs& b) {
    std::vector<std::vector<uint8_t>> out(count);
    for (uint32_t t = 0u; t < count; ++t) {
        const bool f32 = ((f32_mask >> t) & 1u) != 0u;
        poison(b.y_r[t]);
        mk::launch_exl3_w4a8_dense(st(), x.dev_ptr(), tview(mu, t, suh_mode), b.y_r[t].dev_ptr(), b.ws_r[t].dev_ptr(), M, f32, kMinM, false);
        out[t] = bytes(b.y_r[t], 0u, uint64_t(M) * kTgtN[t] * (f32 ? 4u : 2u));
    }
    return out;
}

inline void multi_issue(const Multi& mu, const void* x, uint32_t count, uint32_t M, uint32_t suh_mode, uint32_t f32_mask, MultiBufs& b,
                        void* ws, uint32_t wmma_min_m = kMinM, bool force_simt = false) {
    mk::Exl3W4A8MultiTarget tg[4];
    for (uint32_t t = 0u; t < count; ++t) {
        tg[t].w          = tview(mu, t, suh_mode);
        tg[t].y_out      = b.y_p[t].dev_ptr();
        tg[t].out_is_f32 = ((f32_mask >> t) & 1u) != 0u;
    }
    mk::launch_exl3_w4a8_dense_multi(st(), x, tg, count, ws, M, wmma_min_m, force_simt);
}

inline size_t multi_diff(const std::vector<std::vector<uint8_t>>& ref, uint32_t count, uint32_t M, uint32_t f32_mask, MultiBufs& b,
                         size_t* nonfin) {
    size_t d = 0u;
    for (uint32_t t = 0u; t < count; ++t) {
        const bool f32 = ((f32_mask >> t) & 1u) != 0u;
        const auto g   = bytes(b.y_p[t], 0u, uint64_t(M) * kTgtN[t] * (f32 ? 4u : 2u));
        d += ndiff(g, ref[t]);
        if (nonfin != nullptr) *nonfin += nonfinite(g, f32);
    }
    return d;
}

struct MCnt {
    uint64_t fq = 0u, mixed = 0u, multi = 0u;
};
inline MCnt mcnt() { return {cnt(K15::kMultiFqP29W3), cnt(K15::kMultiFqMixedP29W3), mk::exl3_w4a8_multi_launch_count_for_test()}; }

// (P29W3-6) parity sweep for one weight set (`kb` per target; mixed iff they differ inside the first `count`).
inline void multi_sweep(Rng& r, uint32_t K, const uint32_t (&kb)[4], const char* tag, Tally& t) {
    Multi mu;
    make_multi(r, mu, K, kb);
    DeviceBuffer x = dup(rand_bf16(r, size_t(kMaxM) * K, 0.85));
    MultiBufs    b;
    make_multi_bufs(b, kMaxM, K);
    uint32_t case_id = 0u;
    for (const uint32_t count : {2u, 3u, 4u}) {
        bool mixed = false;
        for (uint32_t i = 1u; i < count; ++i) mixed = mixed || (kb[i] != kb[0]);
        for (const uint32_t M : {2u, 5u, 8u, 16u}) {
            for (uint32_t sm = 0u; sm < 3u; ++sm) {
                const uint32_t f32_mask = (case_id++ & 1u) ? 0x5u : 0xAu;
                const auto     ref      = multi_ref(mu, x, count, M, sm, f32_mask, b);
                pin(1, 1);
                poison(b.ws_p);
                for (uint32_t i = 0u; i < count; ++i) poison(b.y_p[i]);
                const MCnt c0 = mcnt();
                multi_issue(mu, x.dev_ptr(), count, M, sm, f32_mask, b, b.ws_p.dev_ptr());
                const MCnt   c1 = mcnt();
                size_t       nf = 0u;
                const size_t d  = multi_diff(ref, count, M, f32_mask, b, &nf);
                const size_t hz = nonzero(bytes(b.ws_p, 0u, 1024u), 1024u);
                const bool   cb = c1.fq != c0.fq + 1u || c1.mixed != c0.mixed + (mixed ? 1u : 0u) || c1.multi != c0.multi + 1u;
                if (d != 0u || hz != 0u || cb || nf != 0u) {
                    std::fprintf(stderr, "  FAIL p29w3 1B %s K=%u count=%u M=%u suh=%u (U=%u): diff=%zu hdr=%zu cnt_bad=%d nonfinite=%zu\n",
                                 tag, K, count, M, sm, n_slots(count, sm), d, hz, cb ? 1 : 0, nf);
                }
                t.d_y += d;
                t.hdr_bad += hz;
                t.cnt_bad += cb ? 1u : 0u;
                t.nonfin += nf;
                ++t.cases;
            }
        }
    }
    // rows_exact (K = 2048 only): count 4, pairwise suh, M = 16 rows == the per-target M = 1 dense rows.
    if (K == 2048u) {
        constexpr uint32_t count = 4u, M = 16u, sm = 2u, f32_mask = 0x6u;
        std::vector<std::vector<uint8_t>> rows(count);
        for (uint32_t tt = 0u; tt < count; ++tt) {
            const bool     f32 = ((f32_mask >> tt) & 1u) != 0u;
            const uint64_t esz = f32 ? 4u : 2u;
            poison(b.y_r[tt]);
            for (uint32_t m = 0u; m < M; ++m) {
                mk::launch_exl3_w4a8_dense(st(), ptr(x, uint64_t(m) * K * 2u), tview(mu, tt, sm), ptr(b.y_r[tt], uint64_t(m) * kTgtN[tt] * esz),
                                           b.ws_r[tt].dev_ptr(), 1u, f32, kMinM, false);
            }
            rows[tt] = bytes(b.y_r[tt], 0u, uint64_t(M) * kTgtN[tt] * esz);
        }
        pin(1, 1);
        poison(b.ws_p);
        for (uint32_t i = 0u; i < count; ++i) poison(b.y_p[i]);
        const MCnt c0 = mcnt();
        multi_issue(mu, x.dev_ptr(), count, M, sm, f32_mask, b, b.ws_p.dev_ptr());
        const size_t d  = multi_diff(rows, count, M, f32_mask, b, nullptr);
        const bool   cb = mcnt().fq != c0.fq + 1u;
        if (d != 0u || cb) std::fprintf(stderr, "  FAIL p29w3 1B %s rows_exact: diff=%zu cnt_bad=%d\n", tag, d, cb ? 1 : 0);
        t.d_rows += d;
        t.cnt_bad += cb ? 1u : 0u;
        ++t.cases;
    }
}

// (P29W3-7) poisoned headers, back-to-back, HipGraph.
inline void multi_poison_graph(Rng& r, Tally& t) {
    constexpr uint32_t K = 2048u, M = 8u, count = 3u, sm = 2u, f32_mask = 0x5u;
    const uint32_t     kb[4] = {4u, 6u, 6u, 4u};
    Multi              mu;
    make_multi(r, mu, K, kb);
    DeviceBuffer x = dup(rand_bf16(r, size_t(kMaxM) * K, 0.85));
    MultiBufs    b;
    make_multi_bufs(b, kMaxM, K);
    const auto ref = multi_ref(mu, x, count, M, sm, f32_mask, b);
    for (uint32_t pat = 0u; pat < 3u; ++pat) {
        pin(1, 1);
        poison(b.ws_p);
        const auto h = header_pattern(pat);
        upload_bytes(b.ws_p.view(0u, 1024u), h.data(), 1024u);
        for (uint32_t rep = 0u; rep < 3u; ++rep) { // no host sync / reset between the reps
            for (uint32_t i = 0u; i < count; ++i) poison(b.y_p[i]);
            const MCnt c0 = mcnt();
            multi_issue(mu, x.dev_ptr(), count, M, sm, f32_mask, b, b.ws_p.dev_ptr());
            const size_t d  = multi_diff(ref, count, M, f32_mask, b, nullptr);
            const size_t hz = nonzero(bytes(b.ws_p, 0u, 1024u), 1024u);
            const bool   cb = mcnt().fq != c0.fq + 1u;
            if (d != 0u || hz != 0u || cb) {
                std::fprintf(stderr, "  FAIL p29w3 1B poisoned header pat=%u rep=%u: diff=%zu hdr=%zu cnt_bad=%d\n", pat, rep, d, hz, cb ? 1 : 0);
            }
            t.d_y += d;
            t.hdr_bad += hz;
            t.cnt_bad += cb ? 1u : 0u;
            ++t.cases;
        }
    }
    // HipGraph: captured once, 3 replays with mutated x == the eager per-target references.
    pin(1, 1);
    poison(b.ws_p);
    sync();
    const MCnt                    c0 = mcnt();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    multi_issue(mu, x.dev_ptr(), count, M, sm, f32_mask, b, b.ws_p.dev_ptr());
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    const MCnt c1 = mcnt();
    if (c1.fq != c0.fq + 1u || c1.mixed != c0.mixed + 1u) {
        std::fprintf(stderr, "  FAIL p29w3 1B graph capture: fq delta %llu mixed delta %llu\n", static_cast<unsigned long long>(c1.fq - c0.fq),
                     static_cast<unsigned long long>(c1.mixed - c0.mixed));
        ++t.cnt_bad;
    }
    if (exec == nullptr || !exec->valid()) return;
    for (uint32_t rep = 0u; rep < 3u; ++rep) {
        const auto xv = rand_bf16(r, size_t(kMaxM) * K, 0.4 + 0.5 * rep);
        upload_bytes(x.view(), xv.data(), xv.size() * 2u);
        for (uint32_t i = 0u; i < count; ++i) poison(b.y_p[i]);
        CHECK_OK(gpu.st->launch_graph(*exec));
        sync();
        std::vector<std::vector<uint8_t>> got(count);
        for (uint32_t i = 0u; i < count; ++i) {
            got[i] = bytes(b.y_p[i], 0u, uint64_t(M) * kTgtN[i] * (((f32_mask >> i) & 1u) ? 4u : 2u));
        }
        const size_t hz   = nonzero(bytes(b.ws_p, 0u, 1024u), 1024u);
        const auto   refr = multi_ref(mu, x, count, M, sm, f32_mask, b);
        size_t       dd   = 0u;
        for (uint32_t i = 0u; i < count; ++i) dd += ndiff(got[i], refr[i]);
        if (dd != 0u || hz != 0u) std::fprintf(stderr, "  FAIL p29w3 1B graph replay %u: diff=%zu hdr=%zu\n", rep, dd, hz);
        t.d_graph += dd;
        t.hdr_bad += hz;
    }
    if (mcnt().fq != c1.fq) ++t.cnt_bad;
}

// (P29W3-8) fallbacks: the pre-P29W3 routes run (outputs still bitwise == per-target dense), P29W3 counters +0.
inline void multi_fallbacks(Rng& r, Tally& t) {
    auto check = [&](const char* what, const Multi& mu, const DeviceBuffer& x, uint32_t count, uint32_t M, uint32_t sm, MultiBufs& b,
                     uint32_t mmin, bool simt, bool expect_fq) {
        const uint32_t f32_mask = 0x9u;
        std::vector<std::vector<uint8_t>> ref(count);
        for (uint32_t i = 0u; i < count; ++i) {
            const bool f32 = ((f32_mask >> i) & 1u) != 0u;
            poison(b.y_r[i]);
            mk::launch_exl3_w4a8_dense(st(), x.dev_ptr(), tview(mu, i, sm), b.y_r[i].dev_ptr(), b.ws_r[i].dev_ptr(), M, f32, mmin, simt);
            ref[i] = bytes(b.y_r[i], 0u, uint64_t(M) * mu.lin[i].w.N * (f32 ? 4u : 2u));
        }
        poison(b.ws_p);
        for (uint32_t i = 0u; i < count; ++i) poison(b.y_p[i]);
        const MCnt c0 = mcnt();
        mk::Exl3W4A8MultiTarget tg[4];
        for (uint32_t i = 0u; i < count; ++i) {
            tg[i].w          = tview(mu, i, sm);
            tg[i].y_out      = b.y_p[i].dev_ptr();
            tg[i].out_is_f32 = ((f32_mask >> i) & 1u) != 0u;
        }
        mk::launch_exl3_w4a8_dense_multi(st(), x.dev_ptr(), tg, count, b.ws_p.dev_ptr(), M, mmin, simt);
        size_t d = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const bool f32 = ((f32_mask >> i) & 1u) != 0u;
            d += ndiff(bytes(b.y_p[i], 0u, uint64_t(M) * mu.lin[i].w.N * (f32 ? 4u : 2u)), ref[i]);
        }
        const MCnt c1  = mcnt();
        const bool ran = c1.fq != c0.fq;
        const bool bad = d != 0u || ran != expect_fq || c1.mixed != c0.mixed;
        if (bad) std::fprintf(stderr, "  FAIL p29w3 1B fallback %s: diff=%zu p29w3 ran=%d (want %d)\n", what, d, ran ? 1 : 0, expect_fq ? 1 : 0);
        t.fb_bad += bad ? 1u : 0u;
        ++t.cases;
    };

    {   // K = 2048 uniform KB 4 (+ a `mul1` twin of target 1)
        constexpr uint32_t K     = 2048u;
        const uint32_t     kb[4] = {4u, 4u, 4u, 4u};
        Multi              mu;
        make_multi(r, mu, K, kb);
        DeviceBuffer x = dup(rand_bf16(r, size_t(17u) * K, 0.85));
        MultiBufs    b;
        make_multi_bufs(b, 17u, K);
        pin(0, 0);
        check("knob 0", mu, x, 3u, 8u, 0u, b, kMinM, false, false);
        pin(1, 1);
        mk::exl3_w4a8_set_multi_override_for_test(0);
        check("MULTI 0", mu, x, 3u, 8u, 0u, b, kMinM, false, false);
        pin(1, 1);
        mk::exl3_w4a8_set_atomic_sk_override_for_test(1);
        check("ATOMIC_SK 1", mu, x, 3u, 8u, 0u, b, kMinM, false, false);
        pin(1, 1);
        check("M=1", mu, x, 3u, 1u, 0u, b, kMinM, false, false);
        check("M=17", mu, x, 3u, 17u, 0u, b, kMinM, false, false);
        check("force_simt", mu, x, 3u, 8u, 0u, b, kMinM, true, false);
        check("M<wmma_min_m", mu, x, 3u, 5u, 0u, b, 8u, false, false);
        check("eligible control", mu, x, 3u, 8u, 0u, b, kMinM, false, true);
        Multi mu1; // target 1 `mul1` (codebook 2)
        make_multi(r, mu1, K, kb);
        make_lin(r, mu1.lin[1], K, kTgtN[1], 4u, 2u);
        check("mul1 target", mu1, x, 3u, 8u, 0u, b, kMinM, false, false);
    }
    {   // K = 8192 (> 4096: register quantizer limit)
        constexpr uint32_t K     = 8192u;
        const uint32_t     kb[4] = {4u, 4u, 4u, 4u};
        Multi              mu;
        make_multi(r, mu, K, kb);
        DeviceBuffer x = dup(rand_bf16(r, size_t(4u) * K, 0.85));
        MultiBufs    b;
        make_multi_bufs(b, 4u, K);
        pin(1, 1);
        check("K=8192", mu, x, 2u, 4u, 0u, b, kMinM, false, false);
    }
    {   // U = 4 slots of M = 16 / K = 4096 do not fit exl3_w4a8_dense_ws_bytes(16, 4096, 128); the U = 1 twin does.
        constexpr uint32_t K = 4096u, M = 16u;
        Multi              mu;
        mu.K = K;
        for (uint32_t i = 0u; i < 4u; ++i) make_lin(r, mu.lin[i], K, 128u, 4u);
        DeviceBuffer x = dup(rand_bf16(r, size_t(M) * K, 0.85));
        MultiBufs    b;
        for (uint32_t i = 0u; i < 4u; ++i) {
            b.y_r[i]  = dalloc(uint64_t(M) * 128u * 4u);
            b.y_p[i]  = dalloc(uint64_t(M) * 128u * 4u);
            b.ws_r[i] = dalloc(mk::exl3_w4a8_dense_ws_bytes(M, K, 128u));
        }
        b.ws_p = dalloc(mk::exl3_w4a8_dense_ws_bytes(M, K, 128u)); // exactly the caller contract
        pin(1, 1);
        check("U=4 slots do not fit ws", mu, x, 4u, M, 0u, b, kMinM, false, false);
        check("U=1 fits ws", mu, x, 4u, M, 1u, b, kMinM, false, true);
    }
    reset_hooks();
}

// (P29W3-0) knobs / hooks / counters.
inline void knob_tests() {
    size_t bad = 0u;
    for (const int v : {0, 1, 7}) {
        mk::exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(v);
        mk::exl3_w4a8_set_multi_fq_p29w3_override_for_test(v);
        bad += (mk::exl3_w4a8_get_gdn_out_fuse_p29w3_override_for_test() == v) ? 0u : 1u;
        bad += (mk::exl3_w4a8_get_multi_fq_p29w3_override_for_test() == v) ? 0u : 1u;
        bad += (mk::exl3_w4a8_gdn_out_fuse_p29w3_active() == (v != 0)) ? 0u : 1u;
        bad += (mk::exl3_w4a8_multi_fq_p29w3_active() == (v != 0)) ? 0u : 1u;
    }
    mk::exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(-5); // any negative = unset
    mk::exl3_w4a8_set_multi_fq_p29w3_override_for_test(-2);
    bad += (mk::exl3_w4a8_get_gdn_out_fuse_p29w3_override_for_test() == -1) ? 0u : 1u;
    bad += (mk::exl3_w4a8_get_multi_fq_p29w3_override_for_test() == -1) ? 0u : 1u;
    if (env_unset("MAGNETO_EXL3_W4A8_GDN_OUT_FUSE_P29W3")) bad += mk::exl3_w4a8_gdn_out_fuse_p29w3_active() ? 0u : 1u;
    if (env_unset("MAGNETO_EXL3_W4A8_MULTI_FQ_P29W3")) bad += mk::exl3_w4a8_multi_fq_p29w3_active() ? 0u : 1u;
    for (const K15 k : {K15::kGdnOutFuseP29W3, K15::kMultiFqP29W3, K15::kMultiFqMixedP29W3}) {
        bad += (static_cast<uint32_t>(k) < mk::kExl3W4A8P15KernelCount) ? 0u : 1u;
    }
    mk::exl3_w4a8_reset_p29w3_launch_counts_for_test();
    for (const K15 k : {K15::kGdnOutFuseP29W3, K15::kMultiFqP29W3, K15::kMultiFqMixedP29W3}) bad += (cnt(k) == 0u) ? 0u : 1u;
    reset_hooks();
    CHECK(bad == 0u);
    std::printf("  ok   p29w3 knobs: override round trips / clamp / env default 1 / counter slots / reset (bad=%zu)\n", bad);
}

inline bool run() {
    std::printf("[P29-W3] gdn_out fused o_proj (1A) + ordered-ticket dense_multi (1B): knobs, parity, rows_exact, poison, graph, fallbacks...\n");
    const int  f0 = g_failures;
    HookGuard  guard;
    Rng        r(2903u);
    knob_tests();

    Tally a;
    for (const uint32_t nv : {16u, 32u}) {
        for (const uint32_t kb : {3u, 4u, 5u, 6u}) {
            for (const uint32_t N : {2048u, 4096u}) gdn_sweep(r, nv, kb, N, a);
        }
    }
    gdn_nonfinite(r, a);
    gdn_poison(r, a);
    gdn_graph(r, a);
    CHECK(a.d_y == 0u);
    CHECK(a.d_ws == 0u);
    CHECK(a.d_rows == 0u);
    CHECK(a.hdr_bad == 0u);
    CHECK(a.cnt_bad == 0u);
    CHECK(a.d_graph == 0u);
    CHECK(a.nonfin == 0u);
    std::printf("  ok   p29w3 1A gdn_out fused vs w14 + dense_preq (nv 16/32 x kb 3..6 x N 2048/4096 x M 2..16 x F32/BF16, non-finite, "
                "poisoned header, back-to-back, graph): diff y=%zu ws=%zu rows=%zu hdr=%zu cnt_bad=%zu graph=%zu nonfinite=%zu (%zu cases)\n",
                a.d_y, a.d_ws, a.d_rows, a.hdr_bad, a.cnt_bad, a.d_graph, a.nonfin, a.cases);

    Tally af;
    gdn_fallbacks(r, af);
    CHECK(af.fb_bad == 0u);
    std::printf("  ok   p29w3 1A fallbacks return false / launch nothing: bad=%zu (%zu cases)\n", af.fb_bad, af.cases);

    Tally b;
    const uint32_t uni[5][4] = {{3u, 3u, 3u, 3u}, {4u, 4u, 4u, 4u}, {5u, 5u, 5u, 5u}, {6u, 6u, 6u, 6u}, {8u, 8u, 8u, 8u}};
    const char*    tags[5]   = {"kb3", "kb4", "kb5", "kb6", "kb8"};
    const uint32_t mixed[4]  = {4u, 6u, 6u, 4u};
    for (const uint32_t K : {2048u, 4096u}) {
        for (uint32_t i = 0u; i < 5u; ++i) multi_sweep(r, K, uni[i], tags[i], b);
        multi_sweep(r, K, mixed, "mixed 4/6/6/4", b);
    }
    multi_poison_graph(r, b);
    CHECK(b.d_y == 0u);
    CHECK(b.d_rows == 0u);
    CHECK(b.hdr_bad == 0u);
    CHECK(b.cnt_bad == 0u);
    CHECK(b.d_graph == 0u);
    CHECK(b.nonfin == 0u);
    std::printf("  ok   p29w3 1B multi_fq vs per-target dense (count 2..4 x M 2..16 x K 2048/4096 x kb 3/4/5/6/8 + mixed x suh "
                "distinct/shared/pairs, poisoned header, graph): diff=%zu rows=%zu hdr=%zu cnt_bad=%zu graph=%zu nonfinite=%zu (%zu cases)\n",
                b.d_y, b.d_rows, b.hdr_bad, b.cnt_bad, b.d_graph, b.nonfin, b.cases);

    Tally bf;
    multi_fallbacks(r, bf);
    CHECK(bf.fb_bad == 0u);
    std::printf("  ok   p29w3 1B fallbacks keep the pre-P29W3 routes (bitwise): bad=%zu (%zu cases)\n", bf.fb_bad, bf.cases);
    return g_failures == f0;
}

} // namespace p29w3t

[[maybe_unused]] bool qwen4_p29w3_exl3_w4a8_gpu_test() { return p29w3t::run(); }
