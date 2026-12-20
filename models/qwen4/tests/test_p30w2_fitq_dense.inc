// models/qwen4/tests/test_p30w2_fitq_dense.inc — [p30w2] Phase 30 Wave 2 Plain8 dense FITQ property tests (gfx1201).
//
// NOT a standalone TU. `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (next to the other
// `test_p*.inc` lines, before `main`), AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`,
// `Rng`, `rand_u32`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`). It closes / reopens that anonymous
// namespace ONCE to include the pure C++20 header `fitq_p30w2_dense.hpp` at namespace scope, and keeps every helper in
// namespace `p30w2fd` (order-independent w.r.t. the other `.inc` files).
// Wire-up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p30w2_fitq_dense.inc"   // after `#include "test_p30_mhc_p2p.inc"`, before the closing `} // namespace`
//     test_p30w2_fitq_dense();               // in main(), after `test_p30_fitq_prefill();`
//
// Every check runs the P30W2 launcher and the launcher(s) it replaces in ONE process on identical inputs and compares RAW
// BITS (0-bit-diff by construction: exact int32 dot products + verbatim FP32 epilogue). Launch counters prove the P30W2
// kernels actually ran (a silent fallback would otherwise compare the reference with itself). Overrides are pinned per run
// and restored by an RAII guard.
//   [p30w2-1] knobs: override round trips (0 / 1 / -1 -> env default ON, only "0" disables), eligibility predicates.
//   [p30w2-2] decode no-Split-K (`MAGNETO_FITQ_P8_DEC_NOSK_P30W2`): M in {1, 2, 4, 7, 8, 16} x N in {2048, 3072, 4096, 6144}
//             x K in {2048, 3072} x rot_out in {1, 128} x {BF16, F32}; both drop-ins (`launch_fitq_dense_p8_p30w2`,
//             `launch_fitq_dense_a8_simt_p30w2`) vs THREE references: `launch_fitq_dense_a8_wmma` without scratch (bm16),
//             with a zeroed 2 MiB scratch + counters (fused Split-K) and `launch_fitq_dense_a8_simt`. `rows_exact`: every
//             row of the M-row launch == the M = 1 launch of that row. Plus split2, out_stride, rot_out 32, ragged N and
//             fallbacks (rot 128 with < 16 column groups, gate OFF) with zero P30W2 launches.
//   [p30w2-3] prefill GEMM (`MAGNETO_FITQ_P8_PF_GEMM_P30W2`) vs `launch_fitq_dense_a8_wmma` (1x8_p24): M in {65, 256,
//             1024, 4096}, N in {2048, 3072, 4096, 6144}, K in {2048, 3072}, rot_out {1, 128, 32}, BF16 / F32, forced
//             BM 64 / 128 and auto, split2, out_stride, ragged N; fallbacks (M = 64, gate OFF). `nonfinite == 0`.
//   [p30w2-4] HipGraph capture / replay == eager for both kernels; counters advance at capture only.

} // namespace
#include "fitq_p30w2_dense.hpp"
namespace {

namespace p30w2fd {

namespace fk = magneto::kernels;

struct Guard {
    Guard() = default;
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(-1);
        fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(-1);
        fk::fitq_set_p8_pf_gemm_p30w2_bm_override_for_test(0);
        fk::fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(0);
        fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(-1);
    }
};

// Default ON; only the exact string "0" disables (mirrors `p30w2_env_on`).
inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}
inline bool env_default_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline std::vector<int8_t> rand_i8(Rng& r, size_t n) {
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; i += 4u) {
        const uint32_t w = rand_u32(r);
        for (size_t b = 0; b < 4u && i + b < n; ++b) v[i + b] = static_cast<int8_t>(static_cast<uint8_t>(w >> (8u * b)));
    }
    return v;
}

inline std::vector<uint8_t> rand_u8(Rng& r, size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; i += 4u) {
        const uint32_t w = rand_u32(r);
        for (size_t b = 0; b < 4u && i + b < n; ++b) v[i + b] = static_cast<uint8_t>(w >> (8u * b));
    }
    return v;
}

// ------------------------------------------------------------------------------------------------------------------
// Fixtures.
// ------------------------------------------------------------------------------------------------------------------
struct Wt {
    uint32_t N = 0u, K = 0u;
    DeviceBuffer d_w, d_sr, d_os;
};

inline Wt make_w(Rng& r, uint32_t N, uint32_t K) {
    Wt W;
    W.N = N; W.K = K;
    std::vector<uint16_t> sr(N);
    for (auto& s : sr) s = f2h_pos(0.002f + 0.01f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& w : os) w = rand_u32(r);
    W.d_w = dup(rand_u8(r, size_t(N) * K)); W.d_sr = dup(sr); W.d_os = dup(os);
    return W;
}

struct Act {
    uint32_t M = 0u, K = 0u;
    DeviceBuffer d_a, d_amax, d_suma;
};

inline Act make_a(Rng& r, uint32_t M, uint32_t K) {
    Act A;
    A.M = M; A.K = K;
    std::vector<float>   amax(M);
    std::vector<int32_t> suma(M);
    for (uint32_t m = 0; m < M; ++m) {
        amax[m] = 0.5f + 1.5f * static_cast<float>(r.uni());
        suma[m] = static_cast<int32_t>(rand_u32(r) % 16001u) - 8000;
    }
    A.d_a = dup(rand_i8(r, size_t(M) * K)); A.d_amax = dup(amax); A.d_suma = dup(suma);
    return A;
}

struct Cfg {
    bool     f32     = false;
    uint32_t rot_out = 1u;
    uint32_t ld      = 0u; // out_stride (0 => N)
    uint32_t split_n = 0u; // > 0 => split2 (BF16 only)
};

inline std::string cfg_tag(uint32_t M, uint32_t N, uint32_t K, const Cfg& c) {
    std::string t = "M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                    (c.f32 ? " f32" : " bf16") + " rot=" + std::to_string(c.rot_out);
    if (c.ld > 0u) t += " ld=" + std::to_string(c.ld);
    if (c.split_n > 0u) t += " split=" + std::to_string(c.split_n);
    return t;
}

// Output buffers (zero-initialized: `out_stride` padding columns compare equal).
struct Out {
    uint32_t M = 0u, N = 0u;
    Cfg      c{};
    size_t   row1 = 0u, row2 = 0u; // bytes per output row of y / y2
    DeviceBuffer y, y2;
};

inline Out alloc_out(uint32_t M, uint32_t N, const Cfg& c) {
    Out o;
    o.M = M; o.N = N; o.c = c;
    const size_t eb = c.f32 ? 4u : 2u;
    if (c.split_n > 0u) {
        o.row1 = size_t(c.split_n) * 2u;
        o.row2 = size_t(N - c.split_n) * 2u;
    } else {
        o.row1 = size_t((c.ld > 0u) ? c.ld : N) * eb;
    }
    o.y = dalloc(o.row1 * M);
    if (o.row2 > 0u) o.y2 = dalloc(o.row2 * M);
    return o;
}

enum class Path : uint32_t { Wmma, WmmaSk, Simt, SimtSk, P30w2, SimtP30w2 };

inline const char* path_name(Path p) {
    switch (p) {
        case Path::Wmma:      return "a8_wmma(bm16)";
        case Path::WmmaSk:    return "a8_wmma(fused-sk)";
        case Path::Simt:      return "a8_simt";
        case Path::SimtSk:    return "a8_simt(sk)";
        case Path::P30w2:     return "p30w2";
        case Path::SimtP30w2: return "simt_p30w2";
    }
    return "?";
}

// Launches rows `[m_off, m_off + m_cnt)` (m_cnt == 0 => all rows) of `A` through `path` into the same rows of `o`.
inline void launch(Path path, const Wt& W, const Act& A, Out& o, DeviceBuffer* sk, uint32_t m_off = 0u,
                   uint32_t m_cnt = 0u) {
    void* st = gpu.st->native_handle();
    const Cfg&     c  = o.c;
    const uint32_t Mr = (m_cnt == 0u) ? A.M : m_cnt;
    fk::FitqDenseParams p{};
    p.M = Mr; p.N = W.N; p.K = W.K; p.rot_in = 128u; p.rot_out = c.rot_out; p.unit = 1.0f;
    p.kind = FitqStorageKind::Plain8; p.code = FitqCodeType::T3; p.out_is_f32 = c.f32; p.out_stride = c.ld;
    if (c.split_n > 0u) {
        p.y_out2  = static_cast<uint8_t*>(o.y2.dev_ptr()) + size_t(m_off) * o.row2;
        p.split_n = c.split_n;
    }
    const bool use_sk = (sk != nullptr) && (path == Path::WmmaSk || path == Path::SimtSk);
    p.splitk_has_counters = use_sk;
    const void* a    = static_cast<const uint8_t*>(A.d_a.dev_ptr()) + size_t(m_off) * W.K;
    const void* amax = static_cast<const uint8_t*>(A.d_amax.dev_ptr()) + size_t(m_off) * 4u;
    const void* suma = static_cast<const uint8_t*>(A.d_suma.dev_ptr()) + size_t(m_off) * 4u;
    const void* os   = (c.rot_out > 1u) ? W.d_os.dev_ptr() : nullptr;
    void*       y    = static_cast<uint8_t*>(o.y.dev_ptr()) + size_t(m_off) * o.row1;
    void*       ws   = use_sk ? sk->dev_ptr() : nullptr;
    switch (path) {
        case Path::Wmma:
        case Path::WmmaSk:
            fk::launch_fitq_dense_a8_wmma(st, a, amax, suma, W.d_w.dev_ptr(), W.d_sr.dev_ptr(), os, y, p, ws);
            break;
        case Path::Simt:
        case Path::SimtSk:
            fk::launch_fitq_dense_a8_simt(st, a, amax, suma, W.d_w.dev_ptr(), W.d_sr.dev_ptr(), os, y, p, ws);
            break;
        case Path::P30w2:
            fk::launch_fitq_dense_p8_p30w2(st, a, amax, suma, W.d_w.dev_ptr(), W.d_sr.dev_ptr(), os, y, p, nullptr);
            break;
        case Path::SimtP30w2:
            fk::launch_fitq_dense_a8_simt_p30w2(st, a, amax, suma, W.d_w.dev_ptr(), W.d_sr.dev_ptr(), os, y, p, nullptr);
            break;
    }
}

struct Host {
    std::vector<uint8_t> y, y2;
};

inline Host fetch(const Out& o) {
    Host h;
    h.y = dl<uint8_t>(o.y.view(), o.row1 * o.M);
    if (o.row2 > 0u) h.y2 = dl<uint8_t>(o.y2.view(), o.row2 * o.M);
    return h;
}

inline void compare(const std::string& tag, const Host& got, const Host& ref) {
    check_bits(tag.c_str(), got.y.data(), ref.y.data(), got.y.size());
    if (!got.y2.empty()) check_bits((tag + " [y2]").c_str(), got.y2.data(), ref.y2.data(), got.y2.size());
}

inline size_t nonfinite(const Host& h, bool f32) {
    size_t n = 0u;
    for (const std::vector<uint8_t>* v : {&h.y, &h.y2}) {
        if (f32) {
            for (size_t i = 0; i + 4u <= v->size(); i += 4u) {
                float x;
                std::memcpy(&x, v->data() + i, 4u);
                n += std::isfinite(x) ? 0u : 1u;
            }
        } else {
            for (size_t i = 0; i + 2u <= v->size(); i += 2u) {
                uint16_t b;
                std::memcpy(&b, v->data() + i, 2u);
                n += ((b & 0x7F80u) == 0x7F80u) ? 1u : 0u;
            }
        }
    }
    return n;
}

inline fk::FitqDenseParams shape(uint32_t M, uint32_t N, uint32_t K, uint32_t rot_out = 1u) {
    fk::FitqDenseParams p{};
    p.M = M; p.N = N; p.K = K; p.rot_in = 128u; p.rot_out = rot_out; p.unit = 1.0f;
    p.kind = FitqStorageKind::Plain8; p.code = FitqCodeType::T3;
    return p;
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-2] decode.
// ------------------------------------------------------------------------------------------------------------------
// `expect`: the P30W2 decode kernel must run (else both drop-ins must fall back with zero P30W2 launches).
inline void dec_case(const Wt& W, const Act& A, const Cfg& c, DeviceBuffer& sk, bool expect = true,
                     bool rows_exact = true) {
    const uint32_t M = A.M, N = W.N, K = W.K;
    const std::string base = "p30w2 dec " + cfg_tag(M, N, K, c) + (expect ? "" : " (fallback)");
    CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(M, N, K, c.rot_out)) == expect);

    // References. The fused Split-K reference needs the zeroed counter tail of `sk` (self-resetting => reusable).
    Out r_bm16 = alloc_out(M, N, c), r_sk = alloc_out(M, N, c), r_simt = alloc_out(M, N, c);
    launch(Path::Wmma, W, A, r_bm16, nullptr);
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
    launch(Path::WmmaSk, W, A, r_sk, &sk);
    // SIMT reference only where production uses SIMT: dense row stride, split2 only with rot_out > 1.
    const bool simt_ref = (c.ld == 0u) && (c.split_n == 0u || c.rot_out > 1u);
    if (simt_ref) launch(Path::Simt, W, A, r_simt, nullptr);

    Out g_w = alloc_out(M, N, c), g_s = alloc_out(M, N, c);
    const fk::FitqP30w2Counters c0 = fk::fitq_p30w2_dense_counters();
    launch(Path::P30w2, W, A, g_w, nullptr);
    launch(Path::SimtP30w2, W, A, g_s, nullptr);
    const fk::FitqP30w2Counters c1 = fk::fitq_p30w2_dense_counters();
    sync();
    CHECK(c1.dec == c0.dec + (expect ? 2u : 0u));
    CHECK(c1.dec_rot == c0.dec_rot + ((expect && c.rot_out > 1u) ? 2u : 0u));
    CHECK(c1.pf == c0.pf);

    const Host hb = fetch(r_bm16), hk = fetch(r_sk), hw = fetch(g_w), hs = fetch(g_s);
    compare(base + " p30w2 == " + path_name(Path::Wmma), hw, hb);
    compare(base + " p30w2 == " + path_name(Path::WmmaSk), hw, hk);
    if (expect || simt_ref) compare(base + " simt_p30w2 == " + path_name(Path::Wmma), hs, hb);
    if (simt_ref) compare(base + " p30w2 == " + path_name(Path::Simt), hw, fetch(r_simt));
    const size_t nf = nonfinite(hw, c.f32);
    CHECK(nf == 0u);
    if (nf != 0u) std::fprintf(stderr, "FAIL [%s]: %zu non-finite outputs\n", base.c_str(), nf);

    // rows_exact: row m of the M-row launch == the M = 1 launch of row m (both drop-ins).
    if (rows_exact && expect && M > 1u) {
        Out g1 = alloc_out(M, N, c), g1s = alloc_out(M, N, c);
        for (uint32_t m = 0; m < M; ++m) {
            launch(Path::P30w2, W, A, g1, nullptr, m, 1u);
            launch(Path::SimtP30w2, W, A, g1s, nullptr, m, 1u);
        }
        sync();
        compare(base + " rows_exact (M x [M=1])", fetch(g1), hw);
        compare(base + " rows_exact simt (M x [M=1])", fetch(g1s), hw);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-3] prefill.
// ------------------------------------------------------------------------------------------------------------------
// `bm`: 0 = automatic, 64 / 128 forced. `expect`: the P30W2 prefill kernel must run (else: fallback, zero launches).
inline void pf_case(const Wt& W, const Act& A, const Cfg& c, int bm = 0, bool expect = true) {
    const uint32_t M = A.M, N = W.N, K = W.K;
    const std::string base = "p30w2 pf " + cfg_tag(M, N, K, c) + " bm=" + std::to_string(bm) + (expect ? "" : " (fallback)");
    CHECK(fk::fitq_p8_pf_gemm_p30w2_eligible(shape(M, N, K, c.rot_out)) == expect);
    Out ref = alloc_out(M, N, c), got = alloc_out(M, N, c);
    launch(Path::Wmma, W, A, ref, nullptr);
    fk::fitq_set_p8_pf_gemm_p30w2_bm_override_for_test(bm);
    const fk::FitqP30w2Counters c0 = fk::fitq_p30w2_dense_counters();
    launch(Path::P30w2, W, A, got, nullptr);
    const fk::FitqP30w2Counters c1 = fk::fitq_p30w2_dense_counters();
    fk::fitq_set_p8_pf_gemm_p30w2_bm_override_for_test(0);
    sync();
    CHECK(c1.pf == c0.pf + (expect ? 1u : 0u));
    CHECK(c1.dec == c0.dec);
    if (expect && bm == 64) CHECK(c1.pf_bm64 == c0.pf_bm64 + 1u);
    if (expect && bm == 128) CHECK(c1.pf_bm64 == c0.pf_bm64);
    const Host hg = fetch(got);
    compare(base + " == " + path_name(Path::Wmma), hg, fetch(ref));
    const size_t nf = nonfinite(hg, c.f32);
    CHECK(nf == 0u);
    if (nf != 0u) std::fprintf(stderr, "FAIL [%s]: %zu non-finite outputs\n", base.c_str(), nf);
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-1] knobs + eligibility.
// ------------------------------------------------------------------------------------------------------------------
inline void knob_cases() {
    struct Knob {
        const char* env;
        void (*set)(int);
        bool (*get)() noexcept;
        bool def_on;
    };
    const Knob knobs[] = {
        {"MAGNETO_FITQ_P8_DEC_NOSK_P30W2", fk::fitq_set_p8_dec_nosk_p30w2_override_for_test,
         fk::fitq_p8_dec_nosk_p30w2_enabled, false},
        {"MAGNETO_FITQ_P8_PF_GEMM_P30W2", fk::fitq_set_p8_pf_gemm_p30w2_override_for_test,
         fk::fitq_p8_pf_gemm_p30w2_enabled, true},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.get());
        k.set(1);
        CHECK(k.get());
        k.set(-1);
        CHECK(k.get() == (k.def_on ? env_default_on(k.env) : env_default_off(k.env)));
    }

    // rot_out > 1 column-group threshold knob: override round trip, default when no env.
    fk::fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(7);
    CHECK(fk::fitq_p8_dec_nosk_p30w2_rot_min_groups() == 7u);
    fk::fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(0);
    if (std::getenv("MAGNETO_FITQ_P8_DEC_NOSK_P30W2_ROT_MIN_GROUPS") == nullptr) {
        CHECK(fk::fitq_p8_dec_nosk_p30w2_rot_min_groups() == fk::kFitqP30w2DecRotMinGroupsDefault);
    }
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(1);
    fk::fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(32);
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 2048u, 2048u, 128u)));  // 16 < 32 groups
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 3072u, 2048u, 128u)));  // 24 < 32 groups
    CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 4096u, 2048u, 128u)));   // 32 groups
    CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 2048u, 2048u, 1u)));     // rot 1 has no group threshold
    // The rest of this file pins the threshold at 16 so every N in {2048 .. 6144} exercises the BN = 128 kernel.
    fk::fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(16);
    for (const uint32_t M : {1u, 2u, 7u, 8u, 16u}) {
        CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(M, 4096u, 2048u, 1u)));
        CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(M, 4096u, 2048u, 128u)));
    }
    CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(4u, 2000u, 3072u, 1u)));     // ragged N, rot 1
    CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(4u, 2048u, 64u, 128u)));     // K = 64, 16 column groups
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(17u, 4096u, 2048u)));       // M > 16
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(0u, 4096u, 2048u)));        // M == 0
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 4096u, 2000u)));        // K % 64 != 0
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 4096u, 2048u, 256u)));  // rot_out > 128
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 4096u, 2048u, 96u)));   // rot_out not a power of two
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 1920u, 2048u, 128u)));  // rot 128: 15 < 16 column groups
    CHECK(fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 1920u, 2048u, 1u)));     // ... rot 1 has no group threshold
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(1u, 65536u, 2048u, 1u)));   // lm_head-sized N keeps its GEMV
    {
        fk::FitqDenseParams pk = shape(8u, 4096u, 2048u);
        pk.kind = FitqStorageKind::Packed;
        CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(pk));
    }
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(0);
    CHECK(!fk::fitq_p8_dec_nosk_p30w2_eligible(shape(8u, 4096u, 2048u)));
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(1);

    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);
    for (const uint32_t r : {1u, 2u, 32u, 128u}) CHECK(fk::fitq_p8_pf_gemm_p30w2_eligible(shape(65u, 2048u, 2048u, r)));
    CHECK(fk::fitq_p8_pf_gemm_p30w2_eligible(shape(4096u, 2000u, 3072u)));      // ragged N
    CHECK(!fk::fitq_p8_pf_gemm_p30w2_eligible(shape(64u, 2048u, 2048u)));       // M < 65 (BM64 path)
    CHECK(!fk::fitq_p8_pf_gemm_p30w2_eligible(shape(256u, 2048u, 2000u)));      // K % 64 != 0
    CHECK(!fk::fitq_p8_pf_gemm_p30w2_eligible(shape(256u, 2048u, 2048u, 48u))); // rot_out not a power of two
    {
        fk::FitqDenseParams pk = shape(256u, 2048u, 2048u);
        pk.kind = FitqStorageKind::Packed;
        CHECK(!fk::fitq_p8_pf_gemm_p30w2_eligible(pk));
    }
    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(0);
    CHECK(!fk::fitq_p8_pf_gemm_p30w2_eligible(shape(256u, 2048u, 2048u)));
    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);

    // Counter reset.
    fk::fitq_reset_p30w2_dense_counters_for_test();
    const fk::FitqP30w2Counters z = fk::fitq_p30w2_dense_counters();
    CHECK(z.dec == 0u && z.dec_rot == 0u && z.pf == 0u && z.pf_bm64 == 0u);
    std::printf("  ok   p30w2 knobs + eligibility predicates\n");
}

// ------------------------------------------------------------------------------------------------------------------
// [p30w2-4] HipGraph capture / replay == eager.
// ------------------------------------------------------------------------------------------------------------------
inline void graph_case(uint32_t M, uint32_t N, uint32_t K, const Cfg& c, bool is_dec) {
    Rng r(0x30F70000ULL + M * 7919ULL + N + K + c.rot_out);
    const Wt  W = make_w(r, N, K);
    const Act A = make_a(r, M, K);
    Out g = alloc_out(M, N, c), e = alloc_out(M, N, c);
    sync();
    const fk::FitqP30w2Counters c0 = fk::fitq_p30w2_dense_counters();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    launch(Path::P30w2, W, A, g, nullptr);
    CHECK_OK(gpu.st->end_capture(&exec));
    const fk::FitqP30w2Counters c1 = fk::fitq_p30w2_dense_counters();
    CHECK((is_dec ? c1.dec : c1.pf) == (is_dec ? c0.dec : c0.pf) + 1u); // counted once, at capture
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    const std::string base = std::string("p30w2 graph ") + (is_dec ? "dec " : "pf ") + cfg_tag(M, N, K, c);
    for (int rep = 0; rep < 2; ++rep) {
        const auto a = rand_i8(r, size_t(M) * K);
        upload_bytes(A.d_a.view(), a.data(), a.size());
        const fk::FitqP30w2Counters c_pre = fk::fitq_p30w2_dense_counters();
        CHECK_OK(gpu.st->launch_graph(*exec));
        const fk::FitqP30w2Counters c2 = fk::fitq_p30w2_dense_counters();
        CHECK((is_dec ? c2.dec : c2.pf) == (is_dec ? c_pre.dec : c_pre.pf)); // replay launches nothing on the host side
        launch(Path::P30w2, W, A, e, nullptr);
        sync();
        compare(base + " replay " + std::to_string(rep) + " == eager", fetch(g), fetch(e));
    }
    std::printf("  ok   %s (2 replays == eager)\n", base.c_str());
}

} // namespace p30w2fd

[[maybe_unused]] void test_p30w2_fitq_dense() {
    std::printf("[p30w2] FITQ P30 wave 2: Plain8 decode no-Split-K + prefill GEMM (A/B 0-bit-diff, rows_exact, launch "
                "accounting, HipGraph)\n");
    namespace fk = magneto::kernels;
    using p30w2fd::Cfg;
    const p30w2fd::Guard guard;
    fk::fitq_reset_p30w2_dense_counters_for_test();

    // [p30w2-1]
    p30w2fd::knob_cases();
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(1);
    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);

    // Zeroed 2 MiB Split-K scratch (partials + self-resetting counter tail) for the fused Split-K / SIMT-sk references.
    DeviceBuffer sk = dalloc(fk::kFitqDenseSplitkScratchBytes);

    // [p30w2-2] decode: full cross product.
    {
        Rng r(0x30F10000ULL);
        for (const uint32_t K : {2048u, 3072u}) {
            for (const uint32_t N : {2048u, 3072u, 4096u, 6144u}) {
                const p30w2fd::Wt W = p30w2fd::make_w(r, N, K);
                for (const uint32_t M : {1u, 2u, 4u, 7u, 8u, 16u}) {
                    const p30w2fd::Act A = p30w2fd::make_a(r, M, K);
                    for (const uint32_t rot : {1u, 128u}) {
                        for (const bool f32 : {false, true}) {
                            Cfg c{};
                            c.f32     = f32;
                            c.rot_out = rot;
                            p30w2fd::dec_case(W, A, c, sk);
                        }
                    }
                }
            }
        }
        // split2 (BF16, rot 128: the only production split2 configuration), out_stride, rot 32, ragged N.
        for (const uint32_t N : {4096u, 6144u}) {
            const p30w2fd::Wt W = p30w2fd::make_w(r, N, 2048u);
            for (const uint32_t M : {1u, 8u, 16u}) {
                const p30w2fd::Act A = p30w2fd::make_a(r, M, 2048u);
                Cfg c{};
                c.rot_out = 128u;
                c.split_n = (N == 4096u) ? 2048u : 4096u;
                p30w2fd::dec_case(W, A, c, sk);
                Cfg c1{};
                c1.split_n = 1024u; // rot 1 split2 (BN = 32 variant)
                p30w2fd::dec_case(W, A, c1, sk);
            }
        }
        {
            const p30w2fd::Wt  W = p30w2fd::make_w(r, 2048u, 2048u);
            const p30w2fd::Act A = p30w2fd::make_a(r, 8u, 2048u);
            for (const uint32_t rot : {1u, 128u}) {
                for (const bool f32 : {false, true}) {
                    Cfg c{};
                    c.f32 = f32; c.rot_out = rot; c.ld = 2176u;
                    p30w2fd::dec_case(W, A, c, sk);
                }
            }
            Cfg c32{};
            c32.rot_out = 32u;
            p30w2fd::dec_case(W, A, c32, sk);
        }
        {
            const p30w2fd::Wt  W = p30w2fd::make_w(r, 2000u, 2048u); // ragged N (partial last 32-column group)
            const p30w2fd::Act A = p30w2fd::make_a(r, 7u, 2048u);
            for (const bool f32 : {false, true}) {
                Cfg c{};
                c.f32 = f32;
                p30w2fd::dec_case(W, A, c, sk);
            }
        }
        // Fallbacks (zero P30W2 launches, still bit-identical): rot 128 with 15 column groups, gate OFF.
        {
            const p30w2fd::Wt  W = p30w2fd::make_w(r, 1920u, 2048u);
            const p30w2fd::Act A = p30w2fd::make_a(r, 8u, 2048u);
            Cfg c{};
            c.rot_out = 128u;
            p30w2fd::dec_case(W, A, c, sk, /*expect=*/false);
            const p30w2fd::Wt W2 = p30w2fd::make_w(r, 2048u, 2048u);
            fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(0);
            p30w2fd::dec_case(W2, A, Cfg{}, sk, /*expect=*/false);
            fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(1);
        }
    }

    // [p30w2-3] prefill (sparse: large M x N buffers are expensive).
    {
        Rng r(0x30F20000ULL);
        for (const uint32_t N : {2048u, 3072u, 4096u, 6144u}) {
            const p30w2fd::Wt W = p30w2fd::make_w(r, N, 2048u);
            for (const uint32_t M : {65u, 256u, 1024u}) {
                const p30w2fd::Act A = p30w2fd::make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    p30w2fd::pf_case(W, A, c);
                }
                if (M == 256u) {
                    Cfg cf{};
                    cf.f32 = true;
                    p30w2fd::pf_case(W, A, cf);
                    cf.rot_out = 128u;
                    p30w2fd::pf_case(W, A, cf);
                }
            }
        }
        for (const uint32_t N : {2048u, 4096u}) {
            const p30w2fd::Wt W = p30w2fd::make_w(r, N, 3072u);
            for (const uint32_t M : {65u, 1024u}) {
                const p30w2fd::Act A = p30w2fd::make_a(r, M, 3072u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    p30w2fd::pf_case(W, A, c);
                }
                Cfg cf{};
                cf.f32 = true;
                p30w2fd::pf_case(W, A, cf);
            }
        }
        {
            const p30w2fd::Wt  W = p30w2fd::make_w(r, 3072u, 2048u);
            const p30w2fd::Act A = p30w2fd::make_a(r, 256u, 2048u);
            for (const int bm : {64, 128}) {
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    p30w2fd::pf_case(W, A, c, bm);
                    c.f32 = true;
                    p30w2fd::pf_case(W, A, c, bm);
                }
            }
            Cfg c32{};
            c32.rot_out = 32u;
            p30w2fd::pf_case(W, A, c32);
        }
        {
            // M = 4096 (8K TP = 2 class): BF16 only (F32 [4096, 6144] = 96 MiB per buffer).
            const p30w2fd::Wt  W4 = p30w2fd::make_w(r, 4096u, 2048u);
            const p30w2fd::Act A  = p30w2fd::make_a(r, 4096u, 2048u);
            for (const uint32_t rot : {1u, 128u}) {
                Cfg c{};
                c.rot_out = rot;
                p30w2fd::pf_case(W4, A, c);
            }
            const p30w2fd::Wt W6 = p30w2fd::make_w(r, 6144u, 2048u);
            p30w2fd::pf_case(W6, A, Cfg{});
        }
        {
            // split2 (rot 128), out_stride, ragged N.
            for (const uint32_t N : {4096u, 6144u}) {
                const p30w2fd::Wt W = p30w2fd::make_w(r, N, 2048u);
                for (const uint32_t M : {256u, 1024u}) {
                    const p30w2fd::Act A = p30w2fd::make_a(r, M, 2048u);
                    Cfg c{};
                    c.rot_out = 128u;
                    c.split_n = (N == 4096u) ? 2048u : 4096u;
                    p30w2fd::pf_case(W, A, c);
                }
            }
            const p30w2fd::Wt  W = p30w2fd::make_w(r, 2048u, 2048u);
            const p30w2fd::Act A = p30w2fd::make_a(r, 256u, 2048u);
            for (const bool f32 : {false, true}) {
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.f32 = f32; c.rot_out = rot; c.ld = 2176u;
                    p30w2fd::pf_case(W, A, c);
                }
            }
            const p30w2fd::Wt  Wr = p30w2fd::make_w(r, 2000u, 2048u);
            const p30w2fd::Act Ar = p30w2fd::make_a(r, 100u, 2048u);
            for (const bool f32 : {false, true}) {
                Cfg c{};
                c.f32 = f32;
                p30w2fd::pf_case(Wr, Ar, c);
            }
            // Fallbacks: M = 64 (BM64 path), gate OFF.
            const p30w2fd::Act A64 = p30w2fd::make_a(r, 64u, 2048u);
            p30w2fd::pf_case(W, A64, Cfg{}, 0, /*expect=*/false);
            fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(0);
            p30w2fd::pf_case(W, A, Cfg{}, 0, /*expect=*/false);
            fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);
        }
    }

    // [p30w2-4] HipGraph.
    {
        Cfg dr{};
        dr.rot_out = 128u;
        p30w2fd::graph_case(8u, 4096u, 2048u, dr, /*is_dec=*/true);
        p30w2fd::graph_case(1u, 2048u, 3072u, Cfg{}, /*is_dec=*/true);
        p30w2fd::graph_case(1024u, 2048u, 2048u, Cfg{}, /*is_dec=*/false);
        Cfg pr{};
        pr.rot_out = 128u;
        pr.split_n = 2048u;
        p30w2fd::graph_case(512u, 4096u, 2048u, pr, /*is_dec=*/false);
    }
    fk::fitq_reset_p30w2_dense_counters_for_test();
}
