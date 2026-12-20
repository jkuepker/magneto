// models/qwen4/tests/test_p31w1_fitq_dense.inc — [p31w1] Phase 31 Wave 1 dense FITQ property tests (gfx1201).
//
// NOT a standalone TU. `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (next to the other
// `test_p*.inc` lines, before `main`), AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`,
// `Rng`, `rand_u32`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`). It closes / reopens that anonymous
// namespace ONCE to include the pure C++20 headers `fitq_p30w2_dense.hpp` / `fitq_p31_dense.hpp` at namespace scope, and
// keeps every helper in namespace `p31w1_dense_test` (order-independent w.r.t. the other `.inc` files).
// Wire-up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p31w1_fitq_dense.inc"   // after `#include "test_p30w2_prefill_attn.inc"`, before `} // namespace`
//     p31w1_dense_test::run();                // in main(), after `test_p30w2_fitq_dense();`
//
// Every check runs the P31 drop-in and the launcher(s) it replaces in ONE process on identical inputs and compares RAW
// BITS (0-bit-diff by construction). Launch counters prove the P31 kernels actually ran (a silent fallback would otherwise
// compare the reference with itself). Overrides are pinned per run and restored by an RAII guard.
//   [p31-1] knobs: override round trips (0 / 1 / -1 -> env default), eligibility predicates, WMMA min-M helper.
//   [p31-2] decode LDS-reduction kernel (`MAGNETO_FITQ_DENSE_DEC_P31`): Plain8 M = 1..16 x N {4096, 6144} x rot {1, 128}
//           x {BF16, F32}; Packed t2..t6; K {2048, 3136 (uneven K-wave split)}; BN 16 / 32 / 128 variants (min-N
//           override), ragged N, out_stride, split2, rot_out 32. Both drop-ins vs `launch_fitq_dense_a8_wmma` (bm16 and
//           fused Split-K) and `launch_fitq_dense_a8_simt`. `rows_exact`: every row of the M-row launch == the M = 1 launch.
//           WMMA threshold 8 -> 4 (`lowered` counter), lm_head-sized N not lowered, opt-in small-M, gate OFF fallback.
//   [p31-3] hipBLASLt prefill (`MAGNETO_FITQ_P8_BLASLT_PF_P31`): signed weight copy bits, M {256, 512, 1024} x N {2048,
//           4096} x rot {1, 128} x {BF16, F32}, split2, out_stride, ragged N, K 3072, multi-chunk + remainder rows, RANDOM
//           `sum_a` (the epilogue never trusts it for the int32 reconstruction) vs `launch_fitq_dense_p8_p30w2` and
//           `launch_fitq_dense_a8_wmma`. Fallbacks: no args, null ws, null w_s8, tiny ws, misaligned ws, gate OFF.
//           If hipBLASLt int8 is unsupported on the device, the hipBLASLt counter asserts are SKIPPED (printed) but every
//           fallback is still bit-checked.
//   [p31-4] HipGraph capture / replay == eager (decode, lowered decode, hipBLASLt prefill, capture-time cache miss);
//           counters advance at capture only. ([p31-1..4] pin both W2 gates OFF: they assert the Wave 1 routing.)
//   [p31w2-1] W2 knobs (`MAGNETO_FITQ_P8_PF_GEMM_W2_P31`, `MAGNETO_FITQ_DENSE_DEC_P31_W2` + min-blocks / min-N tunables),
//             eligibility predicates.
//   [p31w2-2] W2 decode (`kKC = 128`): Plain8 M = 1..16 x N {2048, 4096, 6144, 8192} (BN 16 / 32 / 128), K {2048, 3072,
//             4096, 128}, ragged N 4100, out_stride, split2, rot 32, rot 128 at N = 2048 (opt-in), BF16 / F32 vs bm16,
//             fused Split-K, SIMT and the W1 P31 kernel; rows_exact; lowered / small-M SIMT drop-in; gate OFF.
//   [p31w2-3] W2 prefill GEMM (BM 128 x BN 256): M {65, 128, 300, 777, 1024, 2048, 4096} x N {2000, 2048, 3072, 4096,
//             6144} x K {64, 192, 2048, 3072}, rot {1, 32, 128}, BF16 / F32, split2, out_stride vs P30W2 + a8_wmma;
//             default tile policy, gate OFF, hipBLASLt tail rows on W2.
//   [p31w2-4] HipGraph capture / replay == eager for both W2 kernels (incl. the lowered SIMT drop-in).

} // namespace
#include "fitq_p30w2_dense.hpp"
#include "fitq_p31_dense.hpp"
namespace {

namespace p31w1_dense_test {

namespace fk = magneto::kernels;

struct Guard {
    Guard() = default;
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        fk::fitq_p31_dense_set_blaslt_pf_override_for_test(-1);
        fk::fitq_p31_dense_set_dec_override_for_test(-1);
        fk::fitq_p31_dense_set_dec_small_m_override_for_test(-1);
        fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
        fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(0);
        fk::fitq_p31_dense_set_pf_w2_override_for_test(-1);
        fk::fitq_p31_dense_set_dec_w2_override_for_test(-1);
        fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(0);
        fk::fitq_p31_dense_set_dec_w2_min_n_override_for_test(0);
        fk::fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(0);
        fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(-1);
        fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(-1);
        fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(-1);
    }
};

// Default ON; only the exact string "0" disables.
inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}
// Default OFF; any non-empty value not starting with '0' enables.
inline bool env_default_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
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
    FitqStorageKind kind = FitqStorageKind::Plain8;
    FitqCodeType    code = FitqCodeType::T3;
    float           unit = 1.0f;
    uint32_t        N = 0u, K = 0u;
    DeviceBuffer    d_w, d_sr, d_os, d_ws8; // d_ws8: signed copy (Plain8, built on demand by `make_s8`)
};

inline Wt make_w(Rng& r, FitqStorageKind kind, FitqCodeType code, uint32_t N, uint32_t K) {
    Wt W;
    W.kind = kind; W.code = code; W.N = N; W.K = K;
    W.unit = (kind == FitqStorageKind::Plain8) ? 1.0f : 0.0431f;
    if (kind == FitqStorageKind::Plain8) {
        W.d_w = dup(rand_u8(r, size_t(N) * K));
    } else {
        std::vector<uint32_t> w(size_t(N / 16u) * (K / 16u) * fitq_code_spec(code)->W);
        for (auto& v : w) v = rand_u32(r);
        W.d_w = dup(w);
    }
    std::vector<uint16_t> sr(N);
    for (auto& s : sr) s = f2h_pos(0.002f + 0.01f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& w : os) w = rand_u32(r);
    W.d_sr = dup(sr); W.d_os = dup(os);
    return W;
}

inline Wt make_p8(Rng& r, uint32_t N, uint32_t K) { return make_w(r, FitqStorageKind::Plain8, FitqCodeType::T3, N, K); }

struct Act {
    uint32_t     M = 0u, K = 0u;
    DeviceBuffer d_a, d_amax, d_suma;
};

// `true_suma`: suma = exact row sum of `a` (production contract); else random (the P31 paths must not depend on it
// beyond the verbatim FP32 bias, exactly like every reference kernel).
inline Act make_a(Rng& r, uint32_t M, uint32_t K, bool true_suma = true) {
    Act A;
    A.M = M; A.K = K;
    std::vector<int8_t>  a(size_t(M) * K);
    std::vector<float>   amax(M);
    std::vector<int32_t> suma(M, 0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            const int v = static_cast<int>(rand_u32(r) % 255u) - 127;
            a[size_t(m) * K + k] = static_cast<int8_t>(v);
            suma[m] += v;
        }
        amax[m] = 0.5f + 1.5f * static_cast<float>(r.uni());
        if (!true_suma) suma[m] = static_cast<int32_t>(rand_u32(r) % 16001u) - 8000;
    }
    A.d_a = dup(a); A.d_amax = dup(amax); A.d_suma = dup(suma);
    return A;
}

struct Cfg {
    bool     f32     = false;
    uint32_t rot_out = 1u;
    uint32_t ld      = 0u; // out_stride (0 => N)
    uint32_t split_n = 0u; // > 0 => split2 (BF16 only)
};

inline std::string kind_tag(const Wt& W) {
    if (W.kind == FitqStorageKind::Plain8) return "p8";
    return std::string("packed-") + fitq_code_spec(W.code)->name;
}

inline std::string cfg_tag(const Wt& W, uint32_t M, const Cfg& c) {
    std::string t = kind_tag(W) + " M=" + std::to_string(M) + " N=" + std::to_string(W.N) + " K=" +
                    std::to_string(W.K) + (c.f32 ? " f32" : " bf16") + " rot=" + std::to_string(c.rot_out);
    if (c.ld > 0u) t += " ld=" + std::to_string(c.ld);
    if (c.split_n > 0u) t += " split=" + std::to_string(c.split_n);
    return t;
}

// Output buffers (zero-initialized: `out_stride` padding columns compare equal).
struct Out {
    uint32_t     M = 0u, N = 0u;
    Cfg          c{};
    size_t       row1 = 0u, row2 = 0u; // bytes per output row of y / y2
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

inline fk::FitqDenseParams params(const Wt& W, uint32_t M, const Cfg& c) {
    fk::FitqDenseParams p{};
    p.M = M; p.N = W.N; p.K = W.K; p.rot_in = 128u; p.rot_out = c.rot_out; p.unit = W.unit;
    p.kind = W.kind; p.code = W.code; p.out_is_f32 = c.f32; p.out_stride = c.ld;
    p.split_n = c.split_n;
    return p;
}

enum class Path : uint32_t { Wmma, WmmaSk, Simt, P30w2, P31Wmma, P31Simt };

inline const char* path_name(Path p) {
    switch (p) {
        case Path::Wmma:    return "a8_wmma(bm16)";
        case Path::WmmaSk:  return "a8_wmma(sk)";
        case Path::Simt:    return "a8_simt";
        case Path::P30w2:   return "p30w2";
        case Path::P31Wmma: return "p31_wmma";
        case Path::P31Simt: return "p31_simt";
    }
    return "?";
}

// Launches rows `[m_off, m_off + m_cnt)` (m_cnt == 0 => all rows) of `A` through `path` into the same rows of `o`.
// `sk` (zeroed 2 MiB Split-K scratch with counter tail) is used by WmmaSk and forwarded by the P31 drop-ins.
inline void launch(Path path, const Wt& W, const Act& A, Out& o, DeviceBuffer* sk,
                   const fk::FitqP31DenseBlasltArgs* bl = nullptr, uint32_t m_off = 0u, uint32_t m_cnt = 0u) {
    void*          st = gpu.st->native_handle();
    const Cfg&     c  = o.c;
    const uint32_t Mr = (m_cnt == 0u) ? A.M : m_cnt;
    fk::FitqDenseParams p = params(W, Mr, c);
    if (c.split_n > 0u) p.y_out2 = static_cast<uint8_t*>(o.y2.dev_ptr()) + size_t(m_off) * o.row2;
    const bool use_sk = (sk != nullptr) && (path == Path::WmmaSk || path == Path::P31Wmma || path == Path::P31Simt);
    p.splitk_has_counters = use_sk;
    const void* a    = static_cast<const uint8_t*>(A.d_a.dev_ptr()) + size_t(m_off) * W.K;
    const void* amax = static_cast<const uint8_t*>(A.d_amax.dev_ptr()) + size_t(m_off) * 4u;
    const void* suma = static_cast<const uint8_t*>(A.d_suma.dev_ptr()) + size_t(m_off) * 4u;
    const void* os   = (c.rot_out > 1u) ? W.d_os.dev_ptr() : nullptr;
    void*       y    = static_cast<uint8_t*>(o.y.dev_ptr()) + size_t(m_off) * o.row1;
    void*       ws   = use_sk ? sk->dev_ptr() : nullptr;
    const void* w    = W.d_w.dev_ptr();
    const void* sr   = W.d_sr.dev_ptr();
    switch (path) {
        case Path::Wmma:    fk::launch_fitq_dense_a8_wmma(st, a, amax, suma, w, sr, os, y, p, nullptr); break;
        case Path::WmmaSk:  fk::launch_fitq_dense_a8_wmma(st, a, amax, suma, w, sr, os, y, p, ws); break;
        case Path::Simt:    fk::launch_fitq_dense_a8_simt(st, a, amax, suma, w, sr, os, y, p, nullptr); break;
        case Path::P30w2:   fk::launch_fitq_dense_p8_p30w2(st, a, amax, suma, w, sr, os, y, p, nullptr); break;
        case Path::P31Wmma: fk::launch_fitq_p31_dense_wmma(st, a, amax, suma, w, sr, os, y, p, ws, bl); break;
        case Path::P31Simt: fk::launch_fitq_p31_dense_simt(st, a, amax, suma, w, sr, os, y, p, ws); break;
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

inline void check_finite(const std::string& base, const Host& h, bool f32) {
    const size_t nf = nonfinite(h, f32);
    CHECK(nf == 0u);
    if (nf != 0u) std::fprintf(stderr, "FAIL [%s]: %zu non-finite outputs\n", base.c_str(), nf);
}

// Counter deltas.
inline fk::FitqP31DenseCounters delta(const fk::FitqP31DenseCounters& a, const fk::FitqP31DenseCounters& b) {
    fk::FitqP31DenseCounters d{};
    d.bl_pf       = b.bl_pf - a.bl_pf;
    d.bl_gemm     = b.bl_gemm - a.bl_gemm;
    d.bl_epi      = b.bl_epi - a.bl_epi;
    d.bl_rem      = b.bl_rem - a.bl_rem;
    d.bl_fallback = b.bl_fallback - a.bl_fallback;
    d.dec         = b.dec - a.dec;
    d.dec_rot     = b.dec_rot - a.dec_rot;
    d.dec_bn16    = b.dec_bn16 - a.dec_bn16;
    d.dec_packed  = b.dec_packed - a.dec_packed;
    d.dec_small_m = b.dec_small_m - a.dec_small_m;
    d.lowered     = b.lowered - a.lowered;
    d.pf_w2       = b.pf_w2 - a.pf_w2;
    d.dec_w2      = b.dec_w2 - a.dec_w2;
    d.dec_w2_bn16 = b.dec_w2_bn16 - a.dec_w2_bn16;
    return d;
}

// ------------------------------------------------------------------------------------------------------------------
// [p31-2] decode.
// ------------------------------------------------------------------------------------------------------------------
inline void dec_case(const Wt& W, const Act& A, const Cfg& c, DeviceBuffer& sk, bool rows_exact = true) {
    const uint32_t            M  = A.M, N = W.N;
    const fk::FitqDenseParams p  = params(W, M, c);
    const bool                el = fk::fitq_p31_dense_dec_eligible(p);
    const bool                rot = c.rot_out > 1u;
    const bool                pk  = W.kind == FitqStorageKind::Packed;
    const std::string base = "p31 dec " + cfg_tag(W, M, c) + (el ? "" : " (fallback)");

    // Expected routing of the SIMT drop-in.
    const bool lower   = fk::fitq_p31_dense_dec_enabled() && M >= fk::kFitqP31WmmaMinM && M < 8u &&
                         N <= fk::kFitqP31DecMaxN;
    const bool small_m = !lower && M < fk::kFitqP31WmmaMinM && fk::fitq_p31_dense_dec_small_m_enabled() && el;
    // SIMT reference only where production uses SIMT: dense row stride, split2 only with rot_out > 1. The SIMT drop-in is
    // launched only where its output contract holds: the SIMT contract, or a re-route to the WMMA / P31 kernels.
    const bool     simt_ref = (c.ld == 0u) && (c.split_n == 0u || rot);
    const bool     run_simt = simt_ref || lower || small_m;
    const uint64_t simt_dec = ((lower && el) || small_m) ? 1u : 0u;
    const uint64_t n_dec    = (el ? 1u : 0u) + simt_dec;

    // References. The Split-K reference needs the zeroed counter tail of `sk` (self-resetting => reusable).
    Out r_bm16 = alloc_out(M, N, c), r_sk = alloc_out(M, N, c), r_simt = alloc_out(M, N, c);
    launch(Path::Wmma, W, A, r_bm16, nullptr);
    launch(Path::WmmaSk, W, A, r_sk, &sk);
    if (simt_ref) launch(Path::Simt, W, A, r_simt, nullptr);

    Out g_w = alloc_out(M, N, c), g_s = alloc_out(M, N, c);
    const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
    launch(Path::P31Wmma, W, A, g_w, &sk);
    if (run_simt) launch(Path::P31Simt, W, A, g_s, &sk);
    const fk::FitqP31DenseCounters d = delta(c0, fk::fitq_p31_dense_counters());
    sync();
    CHECK(d.dec == n_dec);
    CHECK(d.dec_rot == (rot ? n_dec : 0u));
    CHECK(d.dec_packed == (pk ? n_dec : 0u));
    CHECK(d.dec_bn16 == ((!rot && N < fk::kFitqP31DecMinNDefault) ? n_dec : 0u));
    CHECK(d.lowered == (lower ? 1u : 0u));
    CHECK(d.dec_small_m == (small_m ? 1u : 0u));
    CHECK(d.bl_pf == 0u && d.bl_fallback == 0u); // M <= 16 is never a hipBLASLt shape
    if (d.dec != n_dec || d.lowered != (lower ? 1u : 0u)) {
        std::fprintf(stderr, "FAIL [%s]: dec %llu (exp %llu) lowered %llu (exp %d)\n", base.c_str(),
                     static_cast<unsigned long long>(d.dec), static_cast<unsigned long long>(n_dec),
                     static_cast<unsigned long long>(d.lowered), lower ? 1 : 0);
    }

    const Host hb = fetch(r_bm16), hk = fetch(r_sk), hw = fetch(g_w);
    compare(base + " p31_wmma == " + path_name(Path::Wmma), hw, hb);
    compare(base + " p31_wmma == " + path_name(Path::WmmaSk), hw, hk);
    if (run_simt) compare(base + " p31_simt == " + path_name(Path::Wmma), fetch(g_s), hb);
    if (simt_ref) compare(base + " p31_wmma == " + path_name(Path::Simt), hw, fetch(r_simt));
    check_finite(base, hw, c.f32);

    // rows_exact: row m of the M-row launch == the M = 1 launch of row m (WMMA drop-in; M = 1 is a P31 decode shape).
    if (rows_exact && M > 1u) {
        Out g1 = alloc_out(M, N, c);
        const fk::FitqP31DenseCounters r0 = fk::fitq_p31_dense_counters();
        for (uint32_t m = 0; m < M; ++m) launch(Path::P31Wmma, W, A, g1, &sk, nullptr, m, 1u);
        const fk::FitqP31DenseCounters rd = delta(r0, fk::fitq_p31_dense_counters());
        sync();
        CHECK(rd.dec == (el ? M : 0u));
        compare(base + " rows_exact (M x [M=1])", fetch(g1), hw);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// [p31-3] hipBLASLt prefill.
// ------------------------------------------------------------------------------------------------------------------
struct BlCtx {
    DeviceBuffer ws;
    uint64_t     ws_bytes = 0u;
};

inline void make_s8(Wt& W) {
    if (W.kind != FitqStorageKind::Plain8 || W.d_ws8.valid()) return;
    const uint64_t bytes = uint64_t(W.N) * W.K;
    W.d_ws8 = dalloc(bytes, false);
    fk::launch_fitq_p31_dense_p8_to_s8(gpu.st->native_handle(), W.d_w.dev_ptr(), W.d_ws8.dev_ptr(), bytes);
    sync();
}

// `exp_chunks` / `exp_rem`: expected hipBLASLt chunk count and remainder (0/1) when hipBLASLt is usable.
// Returns whether hipBLASLt ran.
inline bool pf_case(Wt& W, const Act& A, const Cfg& c, BlCtx& bx, uint32_t exp_chunks = 1u, uint32_t exp_rem = 0u,
                    bool require = false) {
    const uint32_t M = A.M, N = W.N, K = W.K;
    make_s8(W);
    const fk::FitqDenseParams p  = params(W, M, c);
    const bool                el = fk::fitq_p31_dense_blaslt_pf_eligible(p);
    void* st = gpu.st->native_handle();
    const bool supported = el && fk::fitq_p31_dense_blaslt_prepare(st, M, N, K, bx.ws_bytes);
    const std::string base = "p31 pf " + cfg_tag(W, M, c) + (supported ? " [hipBLASLt]" : " [fallback]");
    if (require) CHECK(supported);

    Out r_p30 = alloc_out(M, N, c), r_w = alloc_out(M, N, c), got = alloc_out(M, N, c);
    launch(Path::P30w2, W, A, r_p30, nullptr);
    launch(Path::Wmma, W, A, r_w, nullptr);
    fk::FitqP31DenseBlasltArgs bl{};
    bl.w_s8 = W.d_ws8.dev_ptr(); bl.ws = bx.ws.dev_ptr(); bl.ws_bytes = bx.ws_bytes;
    const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
    launch(Path::P31Wmma, W, A, got, nullptr, &bl);
    const fk::FitqP31DenseCounters d = delta(c0, fk::fitq_p31_dense_counters());
    sync();
    if (supported) {
        CHECK(d.bl_pf == 1u && d.bl_fallback == 0u);
        CHECK(d.bl_gemm == exp_chunks && d.bl_epi == exp_chunks);
        CHECK(d.bl_rem == exp_rem);
        if (d.bl_gemm != exp_chunks || d.bl_rem != exp_rem) {
            std::fprintf(stderr, "FAIL [%s]: chunks %llu (exp %u) rem %llu (exp %u)\n", base.c_str(),
                         static_cast<unsigned long long>(d.bl_gemm), exp_chunks,
                         static_cast<unsigned long long>(d.bl_rem), exp_rem);
        }
    } else {
        CHECK(d.bl_pf == 0u && d.bl_gemm == 0u && d.bl_epi == 0u);
        CHECK(d.bl_fallback == (el ? 1u : 0u));
    }
    CHECK(d.dec == 0u);
    const Host hg = fetch(got);
    compare(base + " == " + path_name(Path::P30w2), hg, fetch(r_p30));
    compare(base + " == " + path_name(Path::Wmma), hg, fetch(r_w));
    check_finite(base, hg, c.f32);
    return supported;
}

// Fallback probes: `mut` edits the blaslt args; expect zero hipBLASLt work, one fallback, bits == p30w2.
inline void pf_fallback_case(Wt& W, const Act& A, const BlCtx& bx, const char* what,
                             void (*mut)(fk::FitqP31DenseBlasltArgs&, const BlCtx&), bool null_args = false) {
    make_s8(W);
    const Cfg c{};
    const std::string base = std::string("p31 pf fallback (") + what + ") " + cfg_tag(W, A.M, c);
    Out ref = alloc_out(A.M, W.N, c), got = alloc_out(A.M, W.N, c);
    launch(Path::P30w2, W, A, ref, nullptr);
    fk::FitqP31DenseBlasltArgs bl{};
    bl.w_s8 = W.d_ws8.dev_ptr(); bl.ws = bx.ws.dev_ptr(); bl.ws_bytes = bx.ws_bytes;
    if (mut != nullptr) mut(bl, bx);
    const fk::FitqP31DenseCounters c0  = fk::fitq_p31_dense_counters();
    const fk::FitqP30w2Counters    p0  = fk::fitq_p30w2_dense_counters();
    launch(Path::P31Wmma, W, A, got, nullptr, null_args ? nullptr : &bl);
    const fk::FitqP31DenseCounters d   = delta(c0, fk::fitq_p31_dense_counters());
    const fk::FitqP30w2Counters    p1  = fk::fitq_p30w2_dense_counters();
    const bool                     el  = fk::fitq_p31_dense_blaslt_pf_eligible(params(W, A.M, c));
    sync();
    CHECK(d.bl_pf == 0u && d.bl_gemm == 0u && d.bl_epi == 0u);
    CHECK(d.bl_fallback == (el ? 1u : 0u));
    CHECK(p1.pf == p0.pf + 1u); // the P30W2 prefill GEMM produced the output
    compare(base + " == " + path_name(Path::P30w2), fetch(got), fetch(ref));
}

// ------------------------------------------------------------------------------------------------------------------
// [p31-1] knobs + eligibility.
// ------------------------------------------------------------------------------------------------------------------
inline fk::FitqDenseParams shape(uint32_t M, uint32_t N, uint32_t K, uint32_t rot_out = 1u,
                                 FitqStorageKind kind = FitqStorageKind::Plain8, FitqCodeType code = FitqCodeType::T3) {
    fk::FitqDenseParams p{};
    p.M = M; p.N = N; p.K = K; p.rot_in = 128u; p.rot_out = rot_out; p.unit = 1.0f; p.kind = kind; p.code = code;
    return p;
}

inline void knob_cases() {
    struct Knob {
        const char* env;
        void (*set)(int);
        bool (*get)() noexcept;
        bool def_on;
    };
    const Knob knobs[] = {
        {"MAGNETO_FITQ_P8_BLASLT_PF_P31", fk::fitq_p31_dense_set_blaslt_pf_override_for_test,
         fk::fitq_p31_dense_blaslt_pf_enabled, false},  // [P31W3 pruned] opt-in default 0
        {"MAGNETO_FITQ_DENSE_DEC_P31", fk::fitq_p31_dense_set_dec_override_for_test, fk::fitq_p31_dense_dec_enabled,
         true},
        {"MAGNETO_FITQ_DENSE_DEC_P31_SMALL_M", fk::fitq_p31_dense_set_dec_small_m_override_for_test,
         fk::fitq_p31_dense_dec_small_m_enabled, false},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.get());
        k.set(1);
        CHECK(k.get());
        k.set(-1);
        CHECK(k.get() == (k.def_on ? env_default_on(k.env) : env_default_off(k.env)));
    }

    // min-N knob round trip.
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(1234);
    CHECK(fk::fitq_p31_dense_dec_min_n() == 1234u);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
    if (std::getenv("MAGNETO_FITQ_DENSE_DEC_P31_MIN_N") == nullptr) {
        CHECK(fk::fitq_p31_dense_dec_min_n() == fk::kFitqP31DecMinNDefault);
    }
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(static_cast<int>(fk::kFitqP31DecMinNDefault));

    // WMMA threshold helper.
    fk::fitq_p31_dense_set_dec_override_for_test(1);
    CHECK(fk::fitq_p31_dense_wmma_min_m(8u) == 4u);
    CHECK(fk::fitq_p31_dense_wmma_min_m(2u) == 2u);
    fk::fitq_p31_dense_set_dec_override_for_test(0);
    CHECK(fk::fitq_p31_dense_wmma_min_m(8u) == 8u);
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 4096u, 2048u)));
    fk::fitq_p31_dense_set_dec_override_for_test(1);

    // Decode eligibility.
    for (const uint32_t M : {1u, 2u, 4u, 7u, 8u, 16u}) {
        CHECK(fk::fitq_p31_dense_dec_eligible(shape(M, 4096u, 2048u, 1u)));
        CHECK(fk::fitq_p31_dense_dec_eligible(shape(M, 4096u, 2048u, 128u)));
        CHECK(fk::fitq_p31_dense_dec_eligible(shape(M, 4096u, 2048u, 128u, FitqStorageKind::Packed, FitqCodeType::T4)));
    }
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 2048u, 2048u)));          // N < 4096 (default min N)
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 2048u, 2048u, 128u)));    // 16 < 32 column groups
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(17u, 4096u, 2048u)));         // M > 16
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(0u, 4096u, 2048u)));          // M == 0
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 4096u, 2000u)));          // K % 64 != 0
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 4096u, 2048u, 256u)));    // rot_out > 128
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 4096u, 2048u, 96u)));     // rot_out not a power of two
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(1u, 65536u, 2048u)));         // lm_head-sized N keeps its GEMV
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 4104u, 2048u, 1u, FitqStorageKind::Packed, FitqCodeType::T4)));
    CHECK(fk::fitq_p31_dense_dec_eligible(shape(8u, 4104u, 2048u)));           // Plain8 ragged N is fine
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 4096u, 2048u, 1u, FitqStorageKind::Exact)));
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(1024);
    CHECK(fk::fitq_p31_dense_dec_eligible(shape(8u, 2048u, 2048u)));
    CHECK(fk::fitq_p31_dense_dec_eligible(shape(8u, 1024u, 2048u, 128u)));
    CHECK(!fk::fitq_p31_dense_dec_eligible(shape(8u, 1008u, 2048u)));
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);

    // hipBLASLt prefill eligibility.
    fk::fitq_p31_dense_set_blaslt_pf_override_for_test(1);
    for (const uint32_t r : {1u, 2u, 32u, 128u}) CHECK(fk::fitq_p31_dense_blaslt_pf_eligible(shape(256u, 2048u, 2048u, r)));
    CHECK(fk::fitq_p31_dense_blaslt_pf_eligible(shape(4096u, 2000u, 3072u)));       // ragged N (N % 4 == 0)
    CHECK(!fk::fitq_p31_dense_blaslt_pf_eligible(shape(255u, 2048u, 2048u)));       // M < 256
    CHECK(!fk::fitq_p31_dense_blaslt_pf_eligible(shape(256u, 2050u, 2048u)));       // N % 4 != 0
    CHECK(!fk::fitq_p31_dense_blaslt_pf_eligible(shape(256u, 2048u, 2000u)));       // K % 64 != 0
    CHECK(!fk::fitq_p31_dense_blaslt_pf_eligible(shape(256u, 2048u, 2048u, 48u)));  // rot_out not a power of two
    CHECK(!fk::fitq_p31_dense_blaslt_pf_eligible(shape(256u, 2048u, 2048u, 1u, FitqStorageKind::Packed,
                                                       FitqCodeType::T4)));
    fk::fitq_p31_dense_set_blaslt_pf_override_for_test(0);
    CHECK(!fk::fitq_p31_dense_blaslt_pf_eligible(shape(256u, 2048u, 2048u)));
    CHECK(!fk::fitq_p31_dense_blaslt_prepare(gpu.st->native_handle(), 256u, 2048u, 2048u, 64ULL << 20));
    fk::fitq_p31_dense_set_blaslt_pf_override_for_test(1);
    CHECK(!fk::fitq_p31_dense_blaslt_prepare(gpu.st->native_handle(), 256u, 4096u, 2048u, 1ULL << 20)); // ws too small

    fk::fitq_p31_dense_reset_counters_for_test();
    const fk::FitqP31DenseCounters z = fk::fitq_p31_dense_counters();
    CHECK(z.bl_pf == 0u && z.bl_gemm == 0u && z.bl_epi == 0u && z.bl_rem == 0u && z.bl_fallback == 0u && z.dec == 0u &&
          z.dec_rot == 0u && z.dec_bn16 == 0u && z.dec_packed == 0u && z.dec_small_m == 0u && z.lowered == 0u);
    std::printf("  ok   p31 knobs + eligibility predicates\n");
}

// ------------------------------------------------------------------------------------------------------------------
// [p31-4] HipGraph capture / replay == eager.
// ------------------------------------------------------------------------------------------------------------------
// `path` P31Wmma / P31Simt; `bl` optional (prefill). `want`: counter field selector that must advance by exactly 1 at
// capture (and never on replay).
enum class Want : uint32_t { Dec, Lowered, BlPf, BlFallback, DecW2, PfW2 };

inline uint64_t pick(const fk::FitqP31DenseCounters& c, Want w) {
    switch (w) {
        case Want::Dec:        return c.dec;
        case Want::Lowered:    return c.lowered;
        case Want::BlPf:       return c.bl_pf;
        case Want::BlFallback: return c.bl_fallback;
        case Want::DecW2:      return c.dec_w2;
        case Want::PfW2:       return c.pf_w2;
    }
    return 0u;
}

inline void graph_case(const Wt& W, uint32_t M, const Cfg& c, Path path, Want want, DeviceBuffer& sk,
                       const fk::FitqP31DenseBlasltArgs* bl = nullptr, const char* note = "") {
    Rng r(0x31F70000ULL + M * 7919ULL + W.N + W.K + c.rot_out + static_cast<uint32_t>(want));
    const Act A = make_a(r, M, W.K);
    Out g = alloc_out(M, W.N, c), e = alloc_out(M, W.N, c);
    sync();
    const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    launch(path, W, A, g, &sk, bl);
    CHECK_OK(gpu.st->end_capture(&exec));
    const fk::FitqP31DenseCounters c1 = fk::fitq_p31_dense_counters();
    CHECK(pick(c1, want) == pick(c0, want) + 1u); // counted once, at capture
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    const std::string base = std::string("p31 graph ") + path_name(path) + " " + cfg_tag(W, M, c) + note;
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<int8_t> a(size_t(M) * W.K);
        for (auto& v : a) v = static_cast<int8_t>(static_cast<int>(rand_u32(r) % 255u) - 127);
        upload_bytes(A.d_a.view(), a.data(), a.size());
        const fk::FitqP31DenseCounters c_pre = fk::fitq_p31_dense_counters();
        CHECK_OK(gpu.st->launch_graph(*exec));
        const fk::FitqP31DenseCounters c2 = fk::fitq_p31_dense_counters();
        CHECK(pick(c2, want) == pick(c_pre, want)); // replay launches nothing on the host side
        launch(path, W, A, e, &sk, bl);
        sync();
        compare(base + " replay " + std::to_string(rep) + " == eager", fetch(g), fetch(e));
    }
    std::printf("  ok   %s (2 replays == eager)\n", base.c_str());
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w2-1] Wave 2 knobs + eligibility.
// ------------------------------------------------------------------------------------------------------------------
inline void knob_w2_cases() {
    struct Knob {
        const char* env;
        void (*set)(int);
        bool (*get)() noexcept;
        bool def_on;
    };
    const Knob knobs[] = {
        {"MAGNETO_FITQ_P8_PF_GEMM_W2_P31", fk::fitq_p31_dense_set_pf_w2_override_for_test,
         fk::fitq_p31_dense_pf_w2_enabled, false},  // [P31W2 pruned] opt-in default 0
        {"MAGNETO_FITQ_DENSE_DEC_P31_W2", fk::fitq_p31_dense_set_dec_w2_override_for_test,
         fk::fitq_p31_dense_dec_w2_enabled, true},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.get());
        k.set(1);
        CHECK(k.get());
        k.set(-1);
        const char* ev = std::getenv(k.env);
        CHECK(k.get() == (k.def_on ? env_default_on(k.env) : (ev != nullptr && ev[0] != '\0' && ev[0] != '0')));
        k.set(1);
    }
    // Tunables: override round trips, defaults when no env.
    fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(7);
    CHECK(fk::fitq_p31_dense_pf_w2_min_blocks() == 7u);
    fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(0);
    if (std::getenv("MAGNETO_FITQ_P8_PF_GEMM_W2_P31_MIN_BLOCKS") == nullptr) {
        CHECK(fk::fitq_p31_dense_pf_w2_min_blocks() == fk::kFitqP31PfW2MinBlocksDefault);
    }
    fk::fitq_p31_dense_set_dec_w2_min_n_override_for_test(3000);
    CHECK(fk::fitq_p31_dense_dec_w2_min_n() == 3000u);
    fk::fitq_p31_dense_set_dec_w2_min_n_override_for_test(0);
    if (std::getenv("MAGNETO_FITQ_DENSE_DEC_P31_W2_MIN_N") == nullptr) {
        CHECK(fk::fitq_p31_dense_dec_w2_min_n() == fk::kFitqP31DecW2MinNDefault);
    }
    fk::fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(5000);
    CHECK(fk::fitq_p31_dense_dec_w2_rot_min_n() == 5000u);
    fk::fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(0);
    if (std::getenv("MAGNETO_FITQ_DENSE_DEC_P31_W2_ROT_MIN_N") == nullptr) {
        CHECK(fk::fitq_p31_dense_dec_w2_rot_min_n() == fk::kFitqP31DecW2RotMinNDefault);
    }
    // Pin the documented defaults for the rest of the file (independent of the environment).
    fk::fitq_p31_dense_set_dec_w2_min_n_override_for_test(static_cast<int>(fk::kFitqP31DecW2MinNDefault));
    fk::fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(static_cast<int>(fk::kFitqP31DecW2RotMinNDefault));
    fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(static_cast<int>(fk::kFitqP31PfW2MinBlocksDefault));

    // Decode W2 eligibility.
    CHECK(fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 2048u, 2048u, 1u)));    // N = 2048 (was bm16_splitk_fused)
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 2048u, 2048u, 128u))); // rot > 1 needs N >= 4096
    CHECK(fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 4096u, 2048u, 128u)));
    CHECK(fk::fitq_p31_dense_dec_w2_eligible(shape(1u, 2048u, 3072u, 1u)));
    CHECK(fk::fitq_p31_dense_dec_w2_eligible(shape(16u, 8192u, 4096u, 1u)));
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 4096u, 3136u, 1u)));   // K % 128 != 0 (W1 keeps it)
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 1024u, 2048u, 1u)));   // N < 2048
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(17u, 4096u, 2048u, 1u)));  // M > 16
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(1u, 20000u, 2048u, 1u)));  // lm_head-sized N
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 4096u, 2048u, 1u, FitqStorageKind::Packed, FitqCodeType::T4)));
    fk::fitq_p31_dense_set_dec_override_for_test(0); // W2 requires the W1 decode gate
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 4096u, 2048u, 1u)));
    fk::fitq_p31_dense_set_dec_override_for_test(1);
    fk::fitq_p31_dense_set_dec_w2_override_for_test(0);
    CHECK(!fk::fitq_p31_dense_dec_w2_eligible(shape(8u, 4096u, 2048u, 1u)));
    fk::fitq_p31_dense_set_dec_w2_override_for_test(1);

    // Prefill W2 eligibility (default 128 tiles of 128 x 256).
    CHECK(fk::fitq_p31_dense_pf_w2_eligible(shape(4096u, 2048u, 2048u)));      // 32 x 8 = 256
    CHECK(fk::fitq_p31_dense_pf_w2_eligible(shape(2048u, 2048u, 2048u, 128u))); // 16 x 8 = 128
    CHECK(!fk::fitq_p31_dense_pf_w2_eligible(shape(1024u, 2048u, 2048u)));     // 8 x 8 = 64 < 128 (P30W2 keeps it)
    fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(1);
    CHECK(fk::fitq_p31_dense_pf_w2_eligible(shape(65u, 2048u, 2048u)));
    CHECK(fk::fitq_p31_dense_pf_w2_eligible(shape(300u, 2000u, 64u, 32u)));
    CHECK(!fk::fitq_p31_dense_pf_w2_eligible(shape(64u, 2048u, 2048u)));       // M < 65
    CHECK(!fk::fitq_p31_dense_pf_w2_eligible(shape(256u, 2048u, 2000u)));      // K % 64 != 0
    CHECK(!fk::fitq_p31_dense_pf_w2_eligible(shape(256u, 2048u, 2048u, 48u))); // rot_out not a power of two
    CHECK(!fk::fitq_p31_dense_pf_w2_eligible(shape(256u, 2048u, 2048u, 1u, FitqStorageKind::Packed, FitqCodeType::T4)));
    fk::fitq_p31_dense_set_pf_w2_override_for_test(0);
    CHECK(!fk::fitq_p31_dense_pf_w2_eligible(shape(4096u, 2048u, 2048u)));
    fk::fitq_p31_dense_set_pf_w2_override_for_test(1);
    fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(static_cast<int>(fk::kFitqP31PfW2MinBlocksDefault));
    std::printf("  ok   p31w2 knobs + eligibility predicates\n");
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w2-2] W2 decode (`kKC = 128`) vs bm16 / fused Split-K / SIMT / the W1 P31 kernel; rows_exact; lowered SIMT drop-in.
// ------------------------------------------------------------------------------------------------------------------
inline void dec_w2_case(const Wt& W, const Act& A, const Cfg& c, DeviceBuffer& sk, bool rows_exact = true) {
    const uint32_t            M   = A.M, N = W.N;
    const bool                rot = c.rot_out > 1u;
    const fk::FitqDenseParams p   = params(W, M, c);
    const std::string         base = "p31w2 dec " + cfg_tag(W, M, c);
    CHECK(fk::fitq_p31_dense_dec_w2_eligible(p));

    Out r_bm16 = alloc_out(M, N, c), r_sk = alloc_out(M, N, c), r_simt = alloc_out(M, N, c), r_w1 = alloc_out(M, N, c);
    launch(Path::Wmma, W, A, r_bm16, nullptr);
    launch(Path::WmmaSk, W, A, r_sk, &sk);
    const bool simt_ref = (c.ld == 0u) && (c.split_n == 0u || rot);
    if (simt_ref) launch(Path::Simt, W, A, r_simt, nullptr);
    // W1 P31 kernel reference (W2 OFF, W1 min N lowered so it accepts every N here).
    fk::fitq_p31_dense_set_dec_w2_override_for_test(0);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(1024);
    const bool w1_ref = fk::fitq_p31_dense_dec_eligible(p);
    if (w1_ref) launch(Path::P31Wmma, W, A, r_w1, &sk);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
    fk::fitq_p31_dense_set_dec_w2_override_for_test(1);

    Out g = alloc_out(M, N, c);
    const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
    launch(Path::P31Wmma, W, A, g, &sk);
    const fk::FitqP31DenseCounters d = delta(c0, fk::fitq_p31_dense_counters());
    const bool bn16 = !rot && N < fk::kFitqP31DecW2Bn32MinN;
    CHECK(d.dec_w2 == 1u && d.dec == 1u);
    CHECK(d.dec_rot == (rot ? 1u : 0u));
    CHECK(d.dec_w2_bn16 == (bn16 ? 1u : 0u));
    CHECK(d.dec_bn16 == 0u && d.dec_packed == 0u && d.pf_w2 == 0u && d.lowered == 0u);

    // Lowered SIMT drop-in (M in [4, 7]) also lands on W2.
    const bool lower = M >= fk::kFitqP31WmmaMinM && M < 8u;
    Out gs = alloc_out(M, N, c);
    if (lower) {
        const fk::FitqP31DenseCounters s0 = fk::fitq_p31_dense_counters();
        launch(Path::P31Simt, W, A, gs, &sk);
        const fk::FitqP31DenseCounters sd = delta(s0, fk::fitq_p31_dense_counters());
        CHECK(sd.lowered == 1u && sd.dec_w2 == 1u);
    }
    sync();

    const Host hg = fetch(g), hb = fetch(r_bm16);
    compare(base + " == " + path_name(Path::Wmma), hg, hb);
    compare(base + " == " + path_name(Path::WmmaSk), hg, fetch(r_sk));
    if (simt_ref) compare(base + " == " + path_name(Path::Simt), hg, fetch(r_simt));
    if (w1_ref) compare(base + " == p31 W1 kernel", hg, fetch(r_w1));
    if (lower) compare(base + " lowered p31_simt == " + path_name(Path::Wmma), fetch(gs), hb);
    check_finite(base, hg, c.f32);

    if (rows_exact && M > 1u) {
        Out g1 = alloc_out(M, N, c);
        const fk::FitqP31DenseCounters r0 = fk::fitq_p31_dense_counters();
        for (uint32_t m = 0; m < M; ++m) launch(Path::P31Wmma, W, A, g1, &sk, nullptr, m, 1u);
        const fk::FitqP31DenseCounters rd = delta(r0, fk::fitq_p31_dense_counters());
        sync();
        CHECK(rd.dec_w2 == M);
        compare(base + " rows_exact (M x [M=1])", fetch(g1), hg);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// [p31w2-3] W2 prefill GEMM vs `launch_fitq_dense_p8_p30w2` and `launch_fitq_dense_a8_wmma`.
// ------------------------------------------------------------------------------------------------------------------
inline void pf_w2_case(const Wt& W, const Act& A, const Cfg& c, bool expect = true) {
    const uint32_t            M = A.M, N = W.N;
    const fk::FitqDenseParams p = params(W, M, c);
    const std::string base = "p31w2 pf " + cfg_tag(W, M, c) + (expect ? "" : " (fallback)");
    CHECK(fk::fitq_p31_dense_pf_w2_eligible(p) == expect);
    Out r_p30 = alloc_out(M, N, c), r_w = alloc_out(M, N, c), got = alloc_out(M, N, c);
    launch(Path::P30w2, W, A, r_p30, nullptr);
    launch(Path::Wmma, W, A, r_w, nullptr);
    const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
    const fk::FitqP30w2Counters    p0 = fk::fitq_p30w2_dense_counters();
    launch(Path::P31Wmma, W, A, got, nullptr); // no hipBLASLt args => hipBLASLt (if eligible) falls back exactly
    const fk::FitqP31DenseCounters d  = delta(c0, fk::fitq_p31_dense_counters());
    const fk::FitqP30w2Counters    p1 = fk::fitq_p30w2_dense_counters();
    sync();
    CHECK(d.pf_w2 == (expect ? 1u : 0u));
    CHECK(d.dec == 0u && d.bl_pf == 0u);
    if (expect) CHECK(p1.pf == p0.pf); // the P30W2 GEMM did not run
    const Host hg = fetch(got);
    compare(base + " == " + path_name(Path::P30w2), hg, fetch(r_p30));
    compare(base + " == " + path_name(Path::Wmma), hg, fetch(r_w));
    check_finite(base, hg, c.f32);
}

// ------------------------------------------------------------------------------------------------------------------
// Entry point.
// ------------------------------------------------------------------------------------------------------------------
[[maybe_unused]] inline void run() {
    std::printf("[p31w1] FITQ P31 wave 1: LDS-reduction decode (Plain8 + Packed, WMMA threshold 4) + hipBLASLt I8 "
                "prefill (A/B 0-bit-diff, rows_exact, launch accounting, HipGraph)\n");
    const Guard guard;
    fk::fitq_p31_dense_reset_counters_for_test();

    // [p31-1]
    knob_cases();
    fk::fitq_p31_dense_set_dec_override_for_test(1);
    fk::fitq_p31_dense_set_blaslt_pf_override_for_test(1);
    fk::fitq_p31_dense_set_dec_small_m_override_for_test(0);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
    // References / fallbacks: P30W2 decode pinned OFF (its pruned default), P30W2 prefill GEMM pinned ON (its default).
    fk::fitq_set_p8_dec_nosk_p30w2_override_for_test(0);
    fk::fitq_set_p8_pf_gemm_p30w2_override_for_test(1);
    fk::fitq_set_dense_bm16_fused_sk_p17_override_for_test(1);
    // [p31-1..4] assert the Wave 1 routing (W1 decode kernel, P30W2 GEMM fallback): W2 gates pinned OFF until [p31w2-*].
    fk::fitq_p31_dense_set_dec_w2_override_for_test(0);
    fk::fitq_p31_dense_set_pf_w2_override_for_test(0);

    // Zeroed 2 MiB Split-K scratch (partials + self-resetting counter tail) for the Split-K references / fallbacks.
    DeviceBuffer sk = dalloc(fk::kFitqDenseSplitkScratchBytes);

    // [p31-2] decode.
    {
        Rng r(0x31D10000ULL);
        // Plain8: full M sweep (rows_exact on BF16).
        for (const uint32_t N : {4096u, 6144u}) {
            const Wt W = make_p8(r, N, 2048u);
            for (uint32_t M = 1u; M <= 16u; ++M) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    for (const bool f32 : {false, true}) {
                        Cfg c{};
                        c.f32     = f32;
                        c.rot_out = rot;
                        dec_case(W, A, c, sk, /*rows_exact=*/!f32);
                    }
                }
            }
        }
        // Packed: every code type, M in {1, 4, 7, 8, 16}, rot {1, 128} (BF16) + F32 for t4 / t6.
        for (uint32_t ct = 0u; ct <= static_cast<uint32_t>(FitqCodeType::T6); ++ct) {
            const FitqCodeType code = static_cast<FitqCodeType>(ct);
            const Wt W = make_w(r, FitqStorageKind::Packed, code, 4096u, 2048u);
            for (const uint32_t M : {1u, 4u, 7u, 8u, 16u}) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    dec_case(W, A, c, sk);
                    if (code == FitqCodeType::T4 || code == FitqCodeType::T6) {
                        c.f32 = true;
                        dec_case(W, A, c, sk, /*rows_exact=*/false);
                    }
                }
            }
        }
        // Uneven K-wave split (K = 3136 = 49 chunks of 64), Plain8 + Packed t4.
        {
            const Wt Wp = make_p8(r, 4096u, 3136u);
            const Wt Wk = make_w(r, FitqStorageKind::Packed, FitqCodeType::T4, 4096u, 3136u);
            for (const uint32_t M : {3u, 9u, 16u}) {
                const Act A = make_a(r, M, 3136u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    dec_case(Wp, A, c, sk);
                    dec_case(Wk, A, c, sk);
                }
            }
        }
        // Ragged N (partial last 32-column group / partial last 128-column group), rot 32, out_stride, split2.
        {
            const Wt Wr = make_p8(r, 4112u, 2048u);
            const Wt Wk = make_w(r, FitqStorageKind::Packed, FitqCodeType::T6, 4112u, 2048u);
            const Act A = make_a(r, 11u, 2048u);
            for (const bool f32 : {false, true}) {
                Cfg c{};
                c.f32 = f32;
                dec_case(Wr, A, c, sk);
                dec_case(Wk, A, c, sk);
            }
            const Wt W = make_p8(r, 4096u, 2048u);
            for (const uint32_t M : {5u, 12u}) {
                const Act Am = make_a(r, M, 2048u);
                Cfg c32{};
                c32.rot_out = 32u;
                dec_case(W, Am, c32, sk);
                for (const uint32_t rot : {1u, 128u}) {
                    for (const bool f32 : {false, true}) {
                        Cfg c{};
                        c.f32 = f32; c.rot_out = rot; c.ld = 4224u;
                        dec_case(W, Am, c, sk);
                    }
                }
                Cfg cs{};
                cs.rot_out = 128u; cs.split_n = 2048u;
                dec_case(W, Am, cs, sk);
                Cfg cs1{};
                cs1.split_n = 1024u; // rot 1 split2 (BN = 32 variant)
                dec_case(W, Am, cs1, sk);
            }
            const Wt W6 = make_p8(r, 6144u, 2048u);
            const Act A16 = make_a(r, 16u, 2048u);
            Cfg cs{};
            cs.rot_out = 128u; cs.split_n = 4096u;
            dec_case(W6, A16, cs, sk);
        }
        // BN = 16 / small-N BN = 128 variants via the min-N override (1024).
        {
            fk::fitq_p31_dense_set_dec_min_n_override_for_test(1024);
            const Wt W2  = make_p8(r, 2048u, 2048u);
            const Wt W1  = make_p8(r, 1040u, 1024u); // 65 BN = 16 groups, ragged vs 128
            const Wt Wk2 = make_w(r, FitqStorageKind::Packed, FitqCodeType::T3P5, 2048u, 2048u);
            for (const uint32_t M : {1u, 6u, 16u}) {
                const Act A  = make_a(r, M, 2048u);
                const Act A1 = make_a(r, M, 1024u);
                for (const uint32_t rot : {1u, 128u}) {
                    for (const bool f32 : {false, true}) {
                        Cfg c{};
                        c.f32 = f32; c.rot_out = rot;
                        dec_case(W2, A, c, sk, !f32);
                        dec_case(Wk2, A, c, sk, false);
                    }
                }
                dec_case(W1, A1, Cfg{}, sk);
            }
            fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
        }
        // WMMA threshold 8 -> 4 below min N (lowered into the bm16 / Split-K WMMA chain, no P31 decode kernel), Plain8 +
        // Packed; lm_head-sized N (> 16384) is never lowered.
        {
            const Wt W  = make_p8(r, 2048u, 2048u);
            const Wt Wk = make_w(r, FitqStorageKind::Packed, FitqCodeType::T4, 2048u, 2048u);
            for (const uint32_t M : {3u, 4u, 5u, 6u, 7u, 8u}) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    dec_case(W, A, c, sk, false);
                    dec_case(Wk, A, c, sk, false);
                }
            }
            const Wt  Wl = make_p8(r, 20000u, 512u);
            const Act Al = make_a(r, 5u, 512u);
            Cfg cl{};
            cl.f32 = true;
            dec_case(Wl, Al, cl, sk, false);
        }
        // Opt-in small M (M in [1, 3] on the P31 decode kernel via the SIMT drop-in).
        {
            fk::fitq_p31_dense_set_dec_small_m_override_for_test(1);
            const Wt W  = make_p8(r, 4096u, 2048u);
            const Wt Wk = make_w(r, FitqStorageKind::Packed, FitqCodeType::T6, 4096u, 2048u);
            for (const uint32_t M : {1u, 2u, 3u}) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    dec_case(W, A, c, sk);
                    dec_case(Wk, A, c, sk);
                }
            }
            fk::fitq_p31_dense_set_dec_small_m_override_for_test(0);
        }
        // Gate OFF: zero P31 launches, zero lowering, still bit-identical.
        {
            fk::fitq_p31_dense_set_dec_override_for_test(0);
            const Wt W = make_p8(r, 4096u, 2048u);
            for (const uint32_t M : {1u, 5u, 16u}) {
                const Act A = make_a(r, M, 2048u);
                Cfg c{};
                c.rot_out = 128u;
                dec_case(W, A, c, sk);
            }
            fk::fitq_p31_dense_set_dec_override_for_test(1);
        }
        std::printf("  ok   p31 decode (LDS reduction, Plain8 + Packed, rows_exact, lowering)\n");
    }

    // [p31-3] hipBLASLt prefill.
    BlCtx bx;
    bx.ws_bytes = 64ULL << 20; // 16 MiB hipBLASLt workspace + 48 MiB I32 accumulator
    bx.ws       = dalloc(bx.ws_bytes, false);
    bool any_supported = false;
    {
        Rng r(0x31B20000ULL);
        // Signed weight copy: bit-exact `w ^ 0x80` (vector body + byte tail, aligned and misaligned).
        {
            const std::vector<uint8_t> src = rand_u8(r, 4099u);
            DeviceBuffer d_src = dup(src);
            DeviceBuffer d_dst = dalloc(4099u + 64u);
            void* st = gpu.st->native_handle();
            fk::launch_fitq_p31_dense_p8_to_s8(st, d_src.dev_ptr(), d_dst.dev_ptr(), 4099u);
            fk::launch_fitq_p31_dense_p8_to_s8(st, static_cast<const uint8_t*>(d_src.dev_ptr()) + 1,
                                               static_cast<uint8_t*>(d_dst.dev_ptr()) + 4099u + 3u, 37u);
            sync();
            const std::vector<uint8_t> got = dl<uint8_t>(d_dst.view(), 4099u + 64u);
            std::vector<uint8_t> exp(4099u + 64u, 0u);
            for (size_t i = 0; i < 4099u; ++i) exp[i] = static_cast<uint8_t>(src[i] ^ 0x80u);
            for (size_t i = 0; i < 37u; ++i) exp[4099u + 3u + i] = static_cast<uint8_t>(src[1u + i] ^ 0x80u);
            check_bits("p31 p8_to_s8 (w ^ 0x80)", got.data(), exp.data(), got.size());
        }
        for (const uint32_t N : {2048u, 4096u}) {
            Wt W = make_p8(r, N, 2048u);
            for (const uint32_t M : {256u, 512u, 1024u}) {
                const Act A = make_a(r, M, 2048u, /*true_suma=*/false);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    any_supported = pf_case(W, A, c, bx) || any_supported;
                }
                if (M == 256u) {
                    Cfg cf{};
                    cf.f32 = true;
                    pf_case(W, A, cf, bx);
                    cf.rot_out = 128u;
                    pf_case(W, A, cf, bx);
                }
            }
        }
        {
            // split2 (rot 128), out_stride, ragged N, K = 3072, true row sums.
            Wt W4 = make_p8(r, 4096u, 2048u);
            const Act A512 = make_a(r, 512u, 2048u);
            Cfg cs{};
            cs.rot_out = 128u; cs.split_n = 2048u;
            pf_case(W4, A512, cs, bx);
            Wt W2 = make_p8(r, 2048u, 2048u);
            const Act A256 = make_a(r, 256u, 2048u);
            for (const bool f32 : {false, true}) {
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.f32 = f32; c.rot_out = rot; c.ld = 2176u;
                    pf_case(W2, A256, c, bx);
                }
            }
            Wt Wr = make_p8(r, 2000u, 2048u);
            const Act Ar = make_a(r, 300u, 2048u, false);
            for (const bool f32 : {false, true}) {
                Cfg c{};
                c.f32 = f32;
                pf_case(Wr, Ar, c, bx, 1u, 1u); // W2 bounded heights: 256-row chunk + 44-row exact tail
            }
            Wt Wk = make_p8(r, 4096u, 3072u);
            const Act Ak = make_a(r, 512u, 3072u, false);
            Cfg ck{};
            ck.rot_out = 128u;
            pf_case(Wk, Ak, ck, bx);
        }
        {
            // Multi-chunk + remainder (chunk-rows override): 1024 = 4 x 256; 600 = 2 x 256 + 88 (P30W2 GEMM);
            // 520 = 2 x 256 + 8 (bm16 WMMA); 900 @ 512 = 512 + 256 (partial last chunk, second algo entry) + 132 tail.
            Wt W = make_p8(r, 4096u, 2048u);
            fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(256);
            for (const uint32_t rot : {1u, 128u}) {
                Cfg c{};
                c.rot_out = rot;
                pf_case(W, make_a(r, 1024u, 2048u, false), c, bx, 4u, 0u);
                pf_case(W, make_a(r, 600u, 2048u, false), c, bx, 2u, 1u);
                pf_case(W, make_a(r, 520u, 2048u, false), c, bx, 2u, 1u);
            }
            Cfg cs{};
            cs.rot_out = 128u; cs.split_n = 2048u;
            pf_case(W, make_a(r, 600u, 2048u), cs, bx, 2u, 1u);
            fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(512);
            pf_case(W, make_a(r, 900u, 2048u, false), Cfg{}, bx, 2u, 1u);
            fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(0);
        }
        {
            // Fallbacks: zero hipBLASLt work, bits == P30W2.
            Wt W = make_p8(r, 4096u, 2048u);
            const Act A = make_a(r, 512u, 2048u, false);
            pf_fallback_case(W, A, bx, "no args", nullptr, /*null_args=*/true);
            pf_fallback_case(W, A, bx, "null ws", [](fk::FitqP31DenseBlasltArgs& b, const BlCtx&) { b.ws = nullptr; });
            pf_fallback_case(W, A, bx, "null w_s8",
                             [](fk::FitqP31DenseBlasltArgs& b, const BlCtx&) { b.w_s8 = nullptr; });
            pf_fallback_case(W, A, bx, "tiny ws",
                             [](fk::FitqP31DenseBlasltArgs& b, const BlCtx&) { b.ws_bytes = 1ULL << 20; });
            pf_fallback_case(W, A, bx, "misaligned ws", [](fk::FitqP31DenseBlasltArgs& b, const BlCtx& x) {
                b.ws       = static_cast<uint8_t*>(x.ws.dev_ptr()) + 16;
                b.ws_bytes = x.ws_bytes - 256u;
            });
            fk::fitq_p31_dense_set_blaslt_pf_override_for_test(0);
            pf_fallback_case(W, A, bx, "gate OFF", nullptr);
            fk::fitq_p31_dense_set_blaslt_pf_override_for_test(1);
        }
        if (any_supported) {
            CHECK(fk::fitq_p31_dense_blaslt_cached_algos() >= 1u);
            std::printf("  ok   p31 hipBLASLt I8 prefill (%llu pinned algo entries)\n",
                        static_cast<unsigned long long>(fk::fitq_p31_dense_blaslt_cached_algos()));
        } else {
            std::printf("  SKIP p31 hipBLASLt I8 x I8 -> I32 unsupported on this device / build: hipBLASLt counter "
                        "asserts skipped, every fallback bit-checked\n");
        }
    }

    // [p31-4] HipGraph.
    {
        Rng r(0x31C30000ULL);
        const Wt W  = make_p8(r, 4096u, 2048u);
        const Wt Wk = make_w(r, FitqStorageKind::Packed, FitqCodeType::T4, 4096u, 2048u);
        Cfg dr{};
        dr.rot_out = 128u;
        graph_case(W, 8u, dr, Path::P31Wmma, Want::Dec, sk);
        graph_case(W, 1u, Cfg{}, Path::P31Wmma, Want::Dec, sk);
        graph_case(Wk, 16u, dr, Path::P31Wmma, Want::Dec, sk);
        graph_case(Wk, 5u, dr, Path::P31Simt, Want::Lowered, sk);

        Wt Wp = make_p8(r, 4096u, 2048u);
        make_s8(Wp);
        fk::FitqP31DenseBlasltArgs bl{};
        bl.w_s8 = Wp.d_ws8.dev_ptr(); bl.ws = bx.ws.dev_ptr(); bl.ws_bytes = bx.ws_bytes;
        void* st = gpu.st->native_handle();
        // Prepared (eager) shapes => hipBLASLt nodes in the graph; unsupported => the exact fallback is captured.
        const bool sup512 = fk::fitq_p31_dense_blaslt_prepare(st, 512u, 4096u, 2048u, bx.ws_bytes);
        Cfg ps{};
        ps.rot_out = 128u; ps.split_n = 2048u;
        graph_case(Wp, 512u, ps, Path::P31Wmma, sup512 ? Want::BlPf : Want::BlFallback, sk, &bl);
        const bool sup256 = fk::fitq_p31_dense_blaslt_prepare(st, 256u, 4096u, 2048u, bx.ws_bytes);
        Cfg pf{};
        pf.f32 = true;
        graph_case(Wp, 256u, pf, Path::P31Wmma, sup256 ? Want::BlPf : Want::BlFallback, sk, &bl);
        // Capture-time cache miss (shape never prepared nor run eagerly) => exact fallback captured, counted at capture.
        Wt Wm = make_p8(r, 3072u, 2048u);
        make_s8(Wm);
        fk::FitqP31DenseBlasltArgs blm = bl;
        blm.w_s8 = Wm.d_ws8.dev_ptr();
        graph_case(Wm, 768u, Cfg{}, Path::P31Wmma, Want::BlFallback, sk, &blm, " (capture miss)");
    }

    // ================================ Wave 2 ================================
    std::printf("[p31w2] FITQ P31 wave 2: kKC = 128 decode + BM 128 x BN 256 prefill GEMM (A/B 0-bit-diff, rows_exact, "
                "launch accounting, HipGraph)\n");
    fk::fitq_p31_dense_set_dec_w2_override_for_test(1);
    fk::fitq_p31_dense_set_pf_w2_override_for_test(1);
    fk::fitq_p31_dense_set_dec_small_m_override_for_test(0);
    fk::fitq_p31_dense_set_dec_min_n_override_for_test(0);
    fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(0);

    // [p31w2-1]
    knob_w2_cases();

    // [p31w2-2] decode.
    {
        Rng r(0x31E10000ULL);
        for (const uint32_t N : {2048u, 4096u, 6144u, 8192u}) { // BN 16 (N < 8192) / BN 32 / BN 128 (rot)
            const Wt W = make_p8(r, N, 2048u);
            for (uint32_t M = 1u; M <= 16u; ++M) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    if (rot > 1u && N < fk::kFitqP31DecW2RotMinNDefault) continue;
                    Cfg c{};
                    c.rot_out = rot;
                    dec_w2_case(W, A, c, sk, /*rows_exact=*/true);
                    if (M == 1u || M == 4u || M == 16u) {
                        c.f32 = true;
                        dec_w2_case(W, A, c, sk, /*rows_exact=*/false);
                    }
                }
            }
        }
        // K = 3072 / 4096 / 128 (single chunk), ragged N, out_stride, split2, rot 32.
        for (const uint32_t K : {3072u, 4096u, 128u}) {
            const Wt W = make_p8(r, 4096u, K);
            for (const uint32_t M : {1u, 5u, 9u, 16u}) {
                const Act A = make_a(r, M, K);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    dec_w2_case(W, A, c, sk);
                }
            }
        }
        {
            const Wt Wr = make_p8(r, 4100u, 2048u); // partial 4-column quad / 16-column tile / 128-column group
            const Wt W  = make_p8(r, 4096u, 2048u);
            const Wt W6 = make_p8(r, 6144u, 2048u);
            for (const uint32_t M : {3u, 7u, 12u}) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    for (const bool f32 : {false, true}) {
                        Cfg c{};
                        c.f32 = f32; c.rot_out = rot;
                        dec_w2_case(Wr, A, c, sk, !f32);
                        c.ld = 4224u;
                        dec_w2_case(W, A, c, sk, false);
                    }
                }
                Cfg c32{};
                c32.rot_out = 32u;
                dec_w2_case(W, A, c32, sk);
                Cfg cs{};
                cs.rot_out = 128u; cs.split_n = 2048u;
                dec_w2_case(W, A, cs, sk);
                Cfg cs1{};
                cs1.split_n = 1024u; // rot 1 split2 (BN 16)
                dec_w2_case(W, A, cs1, sk);
                Cfg cs6{};
                cs6.rot_out = 128u; cs6.split_n = 4096u;
                dec_w2_case(W6, A, cs6, sk);
            }
        }
        // rot > 1 at N = 2048 (16 WGs, opt-in via the rot min-N knob): still exact.
        {
            fk::fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(2048);
            const Wt W = make_p8(r, 2048u, 2048u);
            for (const uint32_t M : {1u, 8u, 16u}) {
                Cfg c{};
                c.rot_out = 128u;
                dec_w2_case(W, make_a(r, M, 2048u), c, sk);
            }
            fk::fitq_p31_dense_set_dec_w2_rot_min_n_override_for_test(
                static_cast<int>(fk::kFitqP31DecW2RotMinNDefault));
        }
        // Opt-in small M through the SIMT drop-in lands on W2.
        {
            fk::fitq_p31_dense_set_dec_small_m_override_for_test(1);
            const Wt W = make_p8(r, 2048u, 2048u);
            const Act A = make_a(r, 2u, 2048u);
            Out ref = alloc_out(2u, 2048u, Cfg{}), got = alloc_out(2u, 2048u, Cfg{});
            launch(Path::Wmma, W, A, ref, nullptr);
            const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
            launch(Path::P31Simt, W, A, got, &sk);
            const fk::FitqP31DenseCounters d = delta(c0, fk::fitq_p31_dense_counters());
            sync();
            CHECK(d.dec_small_m == 1u && d.dec_w2 == 1u);
            compare("p31w2 dec small-M simt drop-in M=2 N=2048", fetch(got), fetch(ref));
            fk::fitq_p31_dense_set_dec_small_m_override_for_test(0);
        }
        // W2 OFF: the same N = 2048 decode shape leaves the P31 kernels entirely (W1 min N 4096), still exact.
        {
            fk::fitq_p31_dense_set_dec_w2_override_for_test(0);
            const Wt  W = make_p8(r, 2048u, 2048u);
            const Act A = make_a(r, 8u, 2048u);
            Out ref = alloc_out(8u, 2048u, Cfg{}), got = alloc_out(8u, 2048u, Cfg{});
            launch(Path::WmmaSk, W, A, ref, &sk);
            const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
            launch(Path::P31Wmma, W, A, got, &sk);
            const fk::FitqP31DenseCounters d = delta(c0, fk::fitq_p31_dense_counters());
            sync();
            CHECK(d.dec == 0u && d.dec_w2 == 0u);
            compare("p31w2 dec gate OFF M=8 N=2048 == a8_wmma(sk)", fetch(got), fetch(ref));
            fk::fitq_p31_dense_set_dec_w2_override_for_test(1);
        }
        std::printf("  ok   p31w2 decode (kKC 128, BN 16 / 32 / 128, rows_exact, lowering)\n");
    }

    // [p31w2-3] prefill GEMM (min-blocks forced to 1 for shape coverage, then the default policy).
    {
        Rng r(0x31E20000ULL);
        fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(1);
        for (const uint32_t N : {2048u, 2000u, 3072u, 6144u}) {
            const Wt W = make_p8(r, N, 2048u);
            for (const uint32_t M : {65u, 128u, 300u, 1024u}) {
                const Act A = make_a(r, M, 2048u);
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    pf_w2_case(W, A, c);
                }
                if (M == 300u) {
                    Cfg cf{};
                    cf.f32 = true;
                    pf_w2_case(W, A, cf);
                    cf.rot_out = 128u;
                    pf_w2_case(W, A, cf);
                }
            }
        }
        {
            // K = 3072 / 64 (single chunk) / 192 (odd chunk count), rot 32, split2, out_stride.
            for (const uint32_t K : {3072u, 64u, 192u}) {
                const Wt  W = make_p8(r, 4096u, K);
                const Act A = make_a(r, 200u, K);
                for (const uint32_t rot : {1u, 32u, 128u}) {
                    Cfg c{};
                    c.rot_out = rot;
                    pf_w2_case(W, A, c);
                }
            }
            for (const uint32_t N : {4096u, 6144u}) {
                const Wt W = make_p8(r, N, 2048u);
                for (const uint32_t M : {256u, 777u}) {
                    Cfg c{};
                    c.rot_out = 128u;
                    c.split_n = (N == 4096u) ? 2048u : 4096u;
                    pf_w2_case(W, make_a(r, M, 2048u), c);
                }
            }
            const Wt  W = make_p8(r, 2048u, 2048u);
            const Act A = make_a(r, 256u, 2048u);
            for (const bool f32 : {false, true}) {
                for (const uint32_t rot : {1u, 128u}) {
                    Cfg c{};
                    c.f32 = f32; c.rot_out = rot; c.ld = 2176u;
                    pf_w2_case(W, A, c);
                }
            }
        }
        // Default tile policy: large shapes take W2, small-grid shapes stay on P30W2; gate OFF.
        fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(static_cast<int>(fk::kFitqP31PfW2MinBlocksDefault));
        {
            const Wt  W6 = make_p8(r, 6144u, 2048u);
            const Act A4 = make_a(r, 4096u, 2048u);
            for (const uint32_t rot : {1u, 128u}) {
                Cfg c{};
                c.rot_out = rot;
                pf_w2_case(W6, A4, c);
            }
            const Wt W2 = make_p8(r, 2048u, 2048u);
            pf_w2_case(W2, make_a(r, 2048u, 2048u), Cfg{});                 // 16 x 8 = 128 tiles
            pf_w2_case(W2, make_a(r, 256u, 2048u), Cfg{}, /*expect=*/false); // 2 x 8 = 16 tiles -> P30W2
            fk::fitq_p31_dense_set_pf_w2_override_for_test(0);
            pf_w2_case(W2, make_a(r, 4096u, 2048u), Cfg{}, /*expect=*/false);
            fk::fitq_p31_dense_set_pf_w2_override_for_test(1);
        }
        // hipBLASLt `M % 256` tail rows through the W2 GEMM (600 @ 256: 2 chunks + 88-row W2 tail).
        {
            fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(1);
            fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(256);
            Wt W = make_p8(r, 4096u, 2048u);
            for (const uint32_t rot : {1u, 128u}) {
                Cfg c{};
                c.rot_out = rot;
                const fk::FitqP31DenseCounters c0 = fk::fitq_p31_dense_counters();
                (void)pf_case(W, make_a(r, 600u, 2048u, false), c, bx, 2u, 1u);
                const fk::FitqP31DenseCounters d = delta(c0, fk::fitq_p31_dense_counters());
                CHECK(d.pf_w2 == 1u); // the 88-row tail (hipBLASLt) or the whole matrix (fallback) ran on the W2 GEMM
            }
            fk::fitq_p31_dense_set_blaslt_chunk_rows_override_for_test(0);
            fk::fitq_p31_dense_set_pf_w2_min_blocks_override_for_test(
                static_cast<int>(fk::kFitqP31PfW2MinBlocksDefault));
        }
        std::printf("  ok   p31w2 prefill GEMM (BM 128 x BN 256)\n");
    }

    // [p31w2-4] HipGraph.
    {
        Rng r(0x31E30000ULL);
        const Wt W2 = make_p8(r, 2048u, 2048u);
        const Wt W4 = make_p8(r, 4096u, 2048u);
        Cfg dr{};
        dr.rot_out = 128u;
        graph_case(W2, 8u, Cfg{}, Path::P31Wmma, Want::DecW2, sk, nullptr, " (w2)");
        graph_case(W4, 16u, dr, Path::P31Wmma, Want::DecW2, sk, nullptr, " (w2)");
        graph_case(W2, 5u, Cfg{}, Path::P31Simt, Want::DecW2, sk, nullptr, " (w2 lowered)");
        Cfg ps{};
        ps.rot_out = 128u; ps.split_n = 2048u;
        graph_case(W4, 2048u, ps, Path::P31Wmma, Want::PfW2, sk, nullptr, " (w2)");
        Cfg pf{};
        pf.f32 = true;
        graph_case(W4, 4096u, pf, Path::P31Wmma, Want::PfW2, sk, nullptr, " (w2)");
    }
    fk::fitq_p31_dense_reset_counters_for_test();
}

} // namespace p31w1_dense_test
