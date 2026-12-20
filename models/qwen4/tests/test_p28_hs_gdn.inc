// models/qwen4/tests/test_p28_hs_gdn.inc -- Phase 28: [P28] EXL3 HeadScreen MALL (FP16 round-up `u_buf` + single-pass exact rescore,
// MAGNETO_EXL3_HS_MALL_P28) and the GDN decode zero-LDS reductions + fused o_proj quantizer (Q4GdnPreqOut, MAGNETO_Q4_GDN_P28).
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own):
//   models/qwen4/tests/test_qwen4_kernels_gpu.cpp
//     #include "test_p28_hs_gdn.inc"     // INSIDE the anonymous namespace, after the last test_p2*.inc include. Like
//                                        // test_p22_w4_gdn_prefill.inc it closes / reopens that namespace around its own includes
//                                        // ("../kernels/qwen4_gdn.hpp", "exl3_head_screen.hpp" -- core/kernels is already on this TU's
//                                        // include path for "dense_gemv.hpp" / "fitq_head_screen.hpp"; exl3_head_screen.hip must be
//                                        // linked into the test, as for test_qwen4_exl3_gpu.cpp).
//     CHECK(qwen4_p28_hs_gdn_gpu_test()); // in main(), last (after p27b_nonmoe_pf_gpu_test()); also counts its own CHECKs
// Harness used: CHECK, CHECK_OK, g_failures, gpu, sync, dalloc, dup, dl, upload_bytes, Rng (u64 / uni / gauss), rand_bf16, uni_bf16,
// f2b, BatchDev / make_batch, GdnIn / gdn_gen / GdnDev / gdn_upload, check_bits. Every override this file touches is restored to -1
// (also on a failing CHECK: RAII guard).
//
// (1) Converter `exl3_hs_f16_ceil_bits` (IEEE binary32 -> binary16, round toward +inf), host AND device instance:
//     * host: every finite binary16 value v (all 63,488 finite patterns) and its float neighbours (v, nextafter(v, +-inf) x 1 / 2 / 3
//       ulps, the exact midpoints to both binary16 neighbours, +-tiny offsets), every f32 subnormal class, +-0, +-inf, NaN, |x| in
//       (65504, 65520], [65520, inf) and -70000 / -1e30 / -FLT_MAX, plus 2^24 stride-sampled bit patterns over all exponents. For every
//       finite x: half(r) >= x (SOUNDNESS) and the next binary16 value strictly below half(r) is < x (TIGHTNESS: an always-+inf
//       converter fails it); x < -65504 -> 0xFBFF (-65504, NOT -inf 0xFC00); x > 65504 -> 0x7C00; NaN -> 0x7C00; -inf -> 0xFC00.
//     * device: the same 2^24 + specials uploaded and converted by `exl3_hs_f16_ceil_for_test` (the device instance the screens use):
//       BITWISE == the host function.
// (2) HeadScreen (`launch_exl3_hs_pipeline`, q2 = null -> 4-bit SIMT / WMMA screens), cases V x K x k_bits x codebook =
//     66,560 x 1024 x 4 x mul1 PEAKED (32 distinct svh columns at |8.0| vs base 0.03 .. 0.20: the seed is a boosted exact logit and
//     every base column's rigorous bound stays ~10x below it, so EVERY row is an easy step, cand_cnt <= 32 -- CHECKed per row in both
//     modes) and FLAT (svh 0.050 .. 0.051 -> hard steps), 32,768 x 2048 x 6 x mul24 PEAKED, 16,384 x 4096 x 5 x mul1 FLAT (K = 4096 ->
//     the 4-row SIMT screen with 4 row groups at M = 16: exercises the FP16 row offset of the multi-row SIMT launch), M in {1, 2, 8, 16}:
//     * P28 = 1 (default dedup + xrow), P28 = 1 + legacy rescore (dedup 0), P28 = 1 + xrow 0 and P28 = 0: ids and value bits all
//       IDENTICAL and == the dense `launch_exl3_gemv_mr` argmax (lowest id on ties);
//     * the P28 FP16 `u_buf` equals `exl3_hs_f16_ceil_bits(u_buf F32 of P28 = 0)` for every (row, token) BITWISE (same screens, same
//       FP32 bound; only the store differs), so in particular half(u16) >= u everywhere;
//     * cand_cnt(P28) >= cand_cnt(P28 = 0) and uniq_blks(P28) >= uniq_blks(P28 = 0) per row (superset), need_fb == late_fb == 0;
//     * `k_exl3_hs_rescore_p28` launch count +1 per pipeline call exactly in the P28 dedup runs;
//     * both regimes really occurred: some row had cand_cnt <= 256 and some row cand_cnt > 256 (> 8192 included);
//     * whole-workspace poison right before the pipeline (`memset(ws_dev, 0x5A)` and `memset(ws_dev, 0x01)`, P28 = 1 and 0, plus a
//       crafted dd_cur slot with the P28 ticket = 3 < grid -- invisible to the in-kernel `v >= limit` sanitize -- and every row counter
//       = 7): ids, value bits AND Exl3HsRowStats (cand_cnt, uniq_blks = dd_cnt, need_fb, late_fb) == the unpoisoned call; the P28 dd_cur
//       slot afterwards is exactly {ticket 0, counters of rows < M 0, every other word untouched} (also validates the white-box slot
//       offset `kP28DdCurOff`);
//     * top-16 (`launch_exl3_hs_top16_wmma`, every case with K <= 2048, M in {1, 2, 8, 16}) on the SAME workspace: (ids, value bits)
//       BITWISE identical with P28 = 0, P28 = 1, right after a P28 pipeline (FP16 `u_buf` left behind) and after P28 pipeline -> top-16
//       -> P28 pipeline -> top-16 with P28 = 0; the P28 pipelines before / after the top-16 give the same (id, bits) as P28 = 0 and the
//       same FP16 `u_buf` bytes (no collision of the P28 ticket / scratch words or the FP16 layout with the top-16 worklists); every
//       top-16 value == the dense exact logit of its id (bits), ids in range and distinct per row, values finite and non-increasing;
//       the top-16 path never launches `k_exl3_hs_rescore_p28`.
//     HipGraph: the P28 pipeline (M = 8, peaked case) captured ONCE, replayed with an easy input, then (same input buffer) with an
//     all-zero input (every logit +-0: all V tokens are candidates and tie -> lowest-id tie break) and back: BITWISE == eager P28 and
//     eager P28 = 0 for each input; the P28 ticket / counters are self-reset (a second replay of the same input is identical).
// (3) GDN (nk, nv) in {(8, 16), (16, 32), (16, 16)} (ratio 2, 2, 1; hpw 2, 4, 2), B = T in {1 (packed T = 1 layout), 4 (row-major)},
//     conv / S records cold, out-of-place, in-place + dummy (ro = -1):
//     * reference = P28 off: k_gdn_fused_t1_step + launch_gated_rmsnorm_had_quant_w14;
//     * P28 on, Q4GdnPreqOut with a ticket (FUSED epilogue, fused counter +1), P28 on without ticket (P28 kernel + w14), P28 off with
//       Q4GdnPreqOut (pre-P28 kernel + w14), P28 on without Q4GdnPreqOut (plain signature): o, conv records, S records and the WHOLE
//       poisoned (0xA5) dense workspace incl. the 1 KiB `done` header, a_scale, a_i8 BITWISE == the reference; the ticket is all 0
//       after every launch;
//     * the fused a / b variant (`launch_gdn_ab_t1_step_p18`, hidden 2048, P18 forced on) the same way;
//     * prefill (`launch_gdn_chunk64_prefill` + Q4GdnPreqOut, T = 96) == launch_gdn_chunk64_prefill + w14 (o, S, workspace).

} // namespace
#include "../kernels/qwen4_gdn.hpp"
#include "exl3_head_screen.hpp"
namespace {
namespace p28t {

namespace mk = ::magneto::kernels;

struct OverrideGuard {
    ~OverrideGuard() {
        mk::exl3_hs_set_mall_p28_override_for_test(-1);
        mk::exl3_hs_set_dedup_override_for_test(-1, 0);
        mk::exl3_hs_set_w2_override_for_test(-1, -1);
        ::magneto::qwen4::qwen4_gdn_set_p28_override_for_test(-1);
        ::magneto::qwen4::gdn_set_ab_mt_p18_override_for_test(-1);
    }
};

// ---- host binary16 helpers ----
[[maybe_unused]] inline double h2d(uint16_t h) {
    const int    s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    double       v = 0.0;
    if (e == 31) {
        v = (m != 0) ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    } else if (e == 0) {
        v = std::ldexp(static_cast<double>(m), -24);
    } else {
        v = std::ldexp(1.0 + static_cast<double>(m) / 1024.0, e - 15);
    }
    return s != 0 ? -v : v;
}
[[maybe_unused]] inline float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
[[maybe_unused]] inline uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
// Largest binary16 value strictly below half(r) (r not NaN, not -inf): -inf for r = 0xFBFF.
[[maybe_unused]] inline double h_pred(uint16_t r) {
    if (r == 0x7C00u) return 65504.0;
    if (r == 0x0000u || r == 0x8000u) return -std::ldexp(1.0, -24);
    if ((r & 0x8000u) == 0u) return h2d(static_cast<uint16_t>(r - 1u));
    return h2d(static_cast<uint16_t>(r + 1u));  // 0x8001 .. 0xFBFF: one step more negative (0xFBFF + 1 = 0xFC00 = -inf)
}
// FP16 RNE encoder for test data (|v| within the normal range).
[[maybe_unused]] inline uint16_t f2h_rne(float v) {
    const uint32_t u = f2u(v);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    uint32_t m = (u & 0x7FFFFFu) >> 13;
    const uint32_t rem = u & 0x1FFFu;
    uint32_t h = (static_cast<uint32_t>(e) << 10) | m;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(s | h);
}

// ================================================================================================================================
// (1) converter
// ================================================================================================================================
inline void test_converter() {
    std::printf("[p28-1] exl3_hs_f16_ceil_bits: round-toward-+inf binary32 -> binary16 (host exhaustive-ish + device bitwise)\n");
    std::vector<uint32_t> xs;
    xs.reserve((size_t(1) << 24) + 600000u);
    // every finite binary16 value and its float neighbourhood
    for (uint32_t h = 0u; h < 0x10000u; ++h) {
        if ((h & 0x7C00u) == 0x7C00u) continue;  // inf / NaN patterns
        const double v  = h2d(static_cast<uint16_t>(h));
        const float  fv = static_cast<float>(v);  // exact (binary16 subset of binary32)
        xs.push_back(f2u(fv));
        float up = fv, dn = fv;
        for (int k = 0; k < 3; ++k) {
            up = std::nextafter(up, std::numeric_limits<float>::infinity());
            dn = std::nextafter(dn, -std::numeric_limits<float>::infinity());
            xs.push_back(f2u(up));
            xs.push_back(f2u(dn));
        }
        // midpoints to both binary16 neighbours (exact in binary32) and just around them
        if ((h & 0x7FFFu) != 0x7BFFu) {
            const double nb  = h2d(static_cast<uint16_t>(h + 1u));
            const float  mid = static_cast<float>(0.5 * (v + nb));
            xs.push_back(f2u(mid));
            xs.push_back(f2u(std::nextafter(mid, std::numeric_limits<float>::infinity())));
            xs.push_back(f2u(std::nextafter(mid, -std::numeric_limits<float>::infinity())));
        }
    }
    // specials
    const float specials[] = {0.0f, -0.0f, 65504.0f, -65504.0f, 65505.0f, -65505.0f, 65519.996f, -65519.996f, 65520.0f, -65520.0f,
                              70000.0f, -70000.0f, 1e30f, -1e30f, std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                              std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(), 0x1.0p-25f, -0x1.0p-25f,
                              0x1.0p-24f, -0x1.0p-24f, 0x1.8p-25f, 0x1.ff8p-15f, 0x1.0p-14f, 3.0e-8f, -3.0e-8f};
    for (const float f : specials) xs.push_back(f2u(f));
    xs.push_back(0x7FC00000u);
    xs.push_back(0xFFC00001u);
    xs.push_back(0x7F800001u);
    // 2^24 stride samples over the whole bit space (odd stride: every exponent / sign class)
    for (uint32_t i = 0u; i < (1u << 24); ++i) xs.push_back(i * 0x9E3779B1u);

    size_t n_sound = 0u, n_tight = 0u, n_special = 0u;
    for (const uint32_t u : xs) {
        const uint16_t r16 = mk::exl3_hs_f16_ceil_bits(u);
        const uint32_t r   = r16;  // widened once: every comparison below is unsigned vs unsigned
        const float    x   = u2f(u);
        if (std::isnan(x)) {
            n_special += (r != 0x7C00u) ? 1u : 0u;
            continue;
        }
        if (std::isinf(x)) {
            n_special += (r != (x > 0.0f ? 0x7C00u : 0xFC00u)) ? 1u : 0u;
            continue;
        }
        const double hv = h2d(r16);
        if (std::isnan(hv) || !(hv >= static_cast<double>(x))) ++n_sound;
        if (r != 0xFC00u && !(h_pred(r16) < static_cast<double>(x))) ++n_tight;
        if (x < -65504.0f && r != 0xFBFFu) ++n_special;  // negative overflow clamps to -65504, never -inf
        if (x > 65504.0f && r != 0x7C00u) ++n_special;
    }
    CHECK(n_sound == 0u);
    CHECK(n_tight == 0u);
    CHECK(n_special == 0u);
    auto ceil32 = [](float f) { return static_cast<uint32_t>(mk::exl3_hs_f16_ceil_bits(f2u(f))); };
    CHECK(ceil32(-70000.0f) == 0xFBFFu);  // negative overflow -> -65504, NOT -inf (0xFC00)
    CHECK(ceil32(70000.0f) == 0x7C00u);
    CHECK(ceil32(-0.0f) == 0x8000u && ceil32(0.0f) == 0x0000u);
    CHECK(ceil32(0x1.0p-25f) == 0x0001u && ceil32(-0x1.0p-25f) == 0x8000u);
    std::printf("  %s  host: %zu inputs, unsound=%zu, not-tight=%zu, special-mismatch=%zu\n",
                (n_sound | n_tight | n_special) == 0u ? "ok  " : "FAIL", xs.size(), n_sound, n_tight, n_special);

    // device instance, bitwise
    const uint32_t n     = static_cast<uint32_t>(xs.size());
    DeviceBuffer   d_in  = dup(xs);
    DeviceBuffer   d_out = dalloc(uint64_t(n) * 2u);
    CHECK_OK(gpu.st->memset_async(d_out.view(), 0x5A, uint64_t(n) * 2u));
    mk::exl3_hs_f16_ceil_for_test(gpu.st->native_handle(), d_in.dev_ptr(), d_out.dev_ptr(), n);
    sync();
    const auto dev = dl<uint16_t>(d_out.view(), n);
    size_t     bad = 0u;
    for (uint32_t i = 0u; i < n; ++i) bad += (dev[i] != mk::exl3_hs_f16_ceil_bits(xs[i])) ? 1u : 0u;
    CHECK(bad == 0u);
    std::printf("  %s  device == host bitwise over %u inputs (%zu diff)\n", bad == 0u ? "ok  " : "FAIL", n, bad);
}

// ================================================================================================================================
// (2) HeadScreen
// ================================================================================================================================
inline std::vector<int16_t> rand_trellis(Rng& r, uint32_t K, uint32_t N, uint32_t k_bits) {
    std::vector<int16_t> v(static_cast<size_t>(K / 16u) * (N / 16u) * (16u * k_bits));
    for (auto& x : v) x = static_cast<int16_t>(static_cast<uint32_t>(r.u64() >> 32) & 0xFFFFu);
    return v;
}
inline std::vector<uint16_t> rand_scales(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        x                = f2h_rne(static_cast<float>((r.u64() & 1u) ? mag : -mag));
    }
    return v;
}

struct HsOut {
    std::vector<int32_t>            ids;
    std::vector<uint32_t>           bits;
    std::vector<mk::Exl3HsRowStats> st;
    std::vector<uint8_t>            ubuf;  // raw `u_buf` region bytes (F32 or FP16 view)
    uint64_t                        p28_launches = 0u;
};

struct T16Out {
    std::vector<int32_t>  ids;   // [M][16]
    std::vector<uint32_t> bits;  // [M][16] F32 value bits
    uint64_t              p28_launches = 0u;
};

struct HsCase {
    uint32_t    V, K, k_bits;
    uint8_t     cb;
    bool        peaked;
    const char* tag;
};

// Byte offset of the 256 B `dd_cur` slot inside the HeadScreen workspace (white-box; `hs_layout` in exl3_head_screen.hip, every region
// 256 B aligned and independent of V / rows up to here): a_i8 16 x 8192 | a_gsum 16 x 256 x 4 | a_seg 16 x 8 x 4 | m_scal 4 x 16 x 4 |
// seed_ids 16 x 512 x 4 | seed_approx 16 x 512 x 4 | eval_bits 16 x 8 x 4 | eval_ids 16 x 8 x 4 | seed_bits, seed_uid, cand_cnt, need_fb,
// late_fb 5 x 256 | cand_ids 16 x 8192 x 4 | fb_bits 16 x 96 x 4 | fb_uid 16 x 96 x 4 | dd_cnt 256 -> dd_cur. The poison test VALIDATES
// this offset at run time (the slot's exact post-run word pattern), so a layout change fails loudly instead of testing nothing.
constexpr uint64_t kP28DdCurOff  = 131072u + 16384u + 512u + 256u + 32768u + 32768u + 512u + 512u + 5u * 256u + 524288u + 6144u +
                                   6144u + 256u;  // 752,896
constexpr uint32_t kP28TicketW   = 32u;          // == kHsP28TicketWord
constexpr uint32_t kP28CntW      = 48u;          // == kHsP28CntWord
static_assert(kP28DdCurOff == 752896u, "dd_cur slot offset");

struct HsRig {
    uint32_t           V = 0u, K = 0u;
    uint64_t           ws_bytes = 0u;
    DeviceBuffer       d_tr, d_suh, d_svh, d_chunk, d_q4, d_gs, d_beta, d_srow, d_wl2, d_ws, d_xrot, d_x, d_ids, d_vals, d_ref;
    mk::Exl3LinearView wv{};

    void build(Rng& r, const HsCase& c, uint32_t rows) {
        V = c.V;
        K = c.K;
        const auto tr  = rand_trellis(r, K, V, c.k_bits);
        const auto suh = rand_scales(r, K, 1.0, 1.0);  // signs
        auto       svh = c.peaked ? rand_scales(r, V, 0.03, 0.20) : rand_scales(r, V, 0.050, 0.051);
        if (c.peaked) {
            // kBoost DISTINCT dominant columns with |svh| = 8.0 (40x the largest base scale 0.2). For a random activation row the best
            // boosted logit is ~8 * 2 sigma_dot (the max of 32 dots; P(all 32 < 0.5 sigma) ~ 7e-6 per row) while every base column's
            // RIGOROUS bound is <= 0.2 * (4.5 sigma_dot + 4-bit / int8 slack of a few sigma_dot): the seed (a boosted exact logit)
            // excludes every base column with a ~10x margin, so cand_cnt <= kBoost = 32 <= 256 on EVERY row (easy steps guaranteed).
            constexpr uint32_t kBoost = 32u;
            std::vector<uint8_t> used(static_cast<size_t>(V), uint8_t{0});
            for (uint32_t j = 0u; j < kBoost;) {
                const size_t col = static_cast<size_t>(r.u64() % V);
                if (used[col] != 0u) continue;
                used[col] = 1u;
                svh[col]  = f2h_rne((r.u64() & 1u) ? 8.0f : -8.0f);
                ++j;
            }
        }
        d_tr  = dup(tr);
        d_suh = dup(suh);
        d_svh = dup(svh);
        wv    = mk::Exl3LinearView{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, c.k_bits, c.cb};
        CHECK(mk::exl3_hs_view_supported(wv));
        const uint32_t chunk_n = std::min<uint32_t>(V, 2048u);
        const auto     sz      = mk::exl3_hs_table_sizes(V, K);
        d_chunk = dalloc(uint64_t(K) * chunk_n * 2u);
        d_q4    = dalloc(sz.q4_bytes);
        d_gs    = dalloc(sz.gscale_bytes);
        d_beta  = dalloc(sz.beta_bytes);
        d_srow  = dalloc(sz.srow_bytes);
        d_wl2   = dalloc(sz.wl2_bytes);
        ws_bytes = mk::exl3_hs_workspace_bytes(mk::kExl3HsMaxRows, V);
        d_ws     = dalloc(ws_bytes);  // zero-filled once
        d_xrot  = dalloc(uint64_t(rows) * K * 2u);
        d_x     = dalloc(uint64_t(rows) * K * 2u);
        d_ids   = dalloc(uint64_t(rows) * 16u * 4u);  // [rows] pipeline argmax or [rows][16] top-16
        d_vals  = dalloc(uint64_t(rows) * 16u * 4u);
        d_ref   = dalloc(uint64_t(rows) * V * 4u);
        mk::launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                 d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), nullptr, nullptr);
        sync();
    }

    void launch(uint32_t M) {
        mk::launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                    d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                    d_vals.dev_ptr(), M, nullptr, nullptr, nullptr);
    }

    // p28 / dedup: -1 env/default, 0 off, 1 on; xrow: -1 default, 0 off.
    HsOut run(uint32_t M, int p28, int dedup, int xrow) {
        mk::exl3_hs_set_mall_p28_override_for_test(p28);
        mk::exl3_hs_set_dedup_override_for_test(dedup, 0);
        mk::exl3_hs_set_w2_override_for_test(-1, xrow);
        const uint64_t Vp    = (uint64_t(V) + 3u) & ~3ULL;
        const uint64_t u_len = (uint64_t(M) * Vp * 4u + 255u) & ~255ULL;
        const uint64_t u_off = mk::exl3_hs_workspace_bytes(M, V) - u_len;  // `u_buf` is the LAST region (both widths start there)
        CHECK_OK(gpu.st->memset_async(d_ws.view(u_off, u_len), 0xA5, u_len));
        CHECK_OK(gpu.st->memset_async(d_ids.view(0, uint64_t(M) * 4u), 0xFF, uint64_t(M) * 4u));
        CHECK_OK(gpu.st->memset_async(d_vals.view(0, uint64_t(M) * 4u), 0x00, uint64_t(M) * 4u));
        const uint64_t l0 = mk::exl3_hs_p28_rescore_launch_count_for_test();
        launch(M);
        sync();
        HsOut o;
        o.p28_launches = mk::exl3_hs_p28_rescore_launch_count_for_test() - l0;
        o.ids          = dl<int32_t>(d_ids.view(), M);
        o.bits         = dl<uint32_t>(d_vals.view(), M);
        o.ubuf         = dl<uint8_t>(d_ws.view(u_off, u_len), u_len);
        o.st.resize(M);
        for (uint32_t m = 0u; m < M; ++m) mk::exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &o.st[m]);
        return o;
    }

    // Pipeline call on a WHOLE-workspace poison (`memset(ws_dev, pat)`, every region incl. the dd_cur slot), optionally with a crafted
    // 64-word dd_cur slot uploaded on top (e.g. a P28 ticket 0 < 3 < grid that the in-kernel `v >= limit` sanitize cannot catch).
    // Returns ids / value bits / row stats; `slot_after` receives the dd_cur slot after the call.
    HsOut run_poisoned(uint32_t M, int p28, uint8_t pat, const std::vector<uint32_t>* slot, std::vector<uint32_t>* slot_after) {
        mk::exl3_hs_set_mall_p28_override_for_test(p28);
        mk::exl3_hs_set_dedup_override_for_test(-1, 0);
        mk::exl3_hs_set_w2_override_for_test(-1, -1);
        CHECK_OK(gpu.st->memset_async(d_ws.view(0, ws_bytes), pat, ws_bytes));
        if (slot != nullptr) upload_bytes(d_ws.view(kP28DdCurOff, 256u), slot->data(), 256u);
        CHECK_OK(gpu.st->memset_async(d_ids.view(0, uint64_t(M) * 4u), 0xFF, uint64_t(M) * 4u));
        CHECK_OK(gpu.st->memset_async(d_vals.view(0, uint64_t(M) * 4u), 0x00, uint64_t(M) * 4u));
        const uint64_t l0 = mk::exl3_hs_p28_rescore_launch_count_for_test();
        launch(M);
        sync();
        HsOut o;
        o.p28_launches = mk::exl3_hs_p28_rescore_launch_count_for_test() - l0;
        o.ids          = dl<int32_t>(d_ids.view(), M);
        o.bits         = dl<uint32_t>(d_vals.view(), M);
        o.st.resize(M);
        for (uint32_t m = 0u; m < M; ++m) mk::exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &o.st[m]);
        if (slot_after != nullptr) *slot_after = dl<uint32_t>(d_ws.view(kP28DdCurOff, 256u), 64u);
        return o;
    }

    // `launch_exl3_hs_top16_wmma` ([M][16] ids + value bits) on the SAME workspace as the pipeline. The P28 override is set only to
    // prove the top-16 path does not depend on it (its approximate scores stay F32 in `u_buf`).
    T16Out run_top16(uint32_t M, int p28) {
        mk::exl3_hs_set_mall_p28_override_for_test(p28);
        mk::exl3_hs_set_dedup_override_for_test(-1, 0);
        mk::exl3_hs_set_w2_override_for_test(-1, -1);
        const uint64_t n = uint64_t(M) * 16u;
        CHECK_OK(gpu.st->memset_async(d_ids.view(0, n * 4u), 0xFF, n * 4u));
        CHECK_OK(gpu.st->memset_async(d_vals.view(0, n * 4u), 0x00, n * 4u));
        const uint64_t l0 = mk::exl3_hs_p28_rescore_launch_count_for_test();
        mk::launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(), d_srow.dev_ptr(),
                                      d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, nullptr);
        sync();
        T16Out o;
        o.p28_launches = mk::exl3_hs_p28_rescore_launch_count_for_test() - l0;
        o.ids          = dl<int32_t>(d_ids.view(), static_cast<size_t>(n));
        o.bits         = dl<uint32_t>(d_vals.view(), static_cast<size_t>(n));
        return o;
    }

    std::vector<float> ref_vals;  // [M][V] dense exact logits of the last `dense_ref` call

    // Dense exact argmax of rows [0, M) (lowest id among equal finite maxima).
    void dense_ref(uint32_t M, std::vector<int32_t>* ids, std::vector<uint32_t>* bits) {
        mk::launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M, true, d_xrot.dev_ptr(), nullptr);
        sync();
        ref_vals        = dl<float>(d_ref.view(), size_t(M) * V);
        const auto& ref = ref_vals;
        ids->assign(M, -1);
        bits->assign(M, 0u);
        for (uint32_t m = 0u; m < M; ++m) {
            float best = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref[size_t(m) * V + v];
                if (std::isfinite(lv) && ((*ids)[m] < 0 || lv > best)) {
                    (*ids)[m] = static_cast<int32_t>(v);
                    best      = lv;
                }
            }
            (*bits)[m] = f2u(best);
        }
    }
};

inline void test_headscreen() {
    std::printf("[p28-2] EXL3 HeadScreen MALL P28: FP16 round-up u_buf + single-pass rescore (0-bit argmax vs P28=0 and dense)\n");
    Rng r(0x28A2ULL);
    const HsCase cases[] = {{66560u, 1024u, 4u, 2u, true, "peaked"},
                            {66560u, 1024u, 4u, 2u, false, "flat"},
                            {32768u, 2048u, 6u, 3u, true, "peaked-mul24"},
                            {16384u, 4096u, 5u, 2u, false, "flat-K4096"}};
    const uint32_t Ms[] = {1u, 2u, 8u, 16u};
    constexpr uint32_t kRows = mk::kExl3HsMaxRows;
    uint32_t n_easy = 0u, n_hard = 0u;

    for (const HsCase& c : cases) {
        HsRig rig;
        rig.build(r, c, kRows);
        upload_bytes(rig.d_x.view(), rand_bf16(r, size_t(kRows) * c.K, 1.0).data(), uint64_t(kRows) * c.K * 2u);
        for (const uint32_t M : Ms) {
            std::vector<int32_t>  ref_id;
            std::vector<uint32_t> ref_bits;
            rig.dense_ref(M, &ref_id, &ref_bits);
            const HsOut o0 = rig.run(M, 0, -1, -1);   // pre-P28 (F32 bounds, dedup chain)
            const HsOut o1 = rig.run(M, 1, -1, -1);   // P28 (FP16 bounds, single-pass rescore)
            const HsOut oL = rig.run(M, 1, 0, -1);    // P28 FP16 bounds + legacy per-candidate rescore
            const HsOut oX = rig.run(M, 1, -1, 0);    // P28 with per-row dedup requested (single pass is cross-row anyway)

            const bool eq_ref = o0.ids == ref_id && o0.bits == ref_bits;
            const bool eq_p28 = o1.ids == o0.ids && o1.bits == o0.bits && oL.ids == o0.ids && oL.bits == o0.bits &&
                                oX.ids == o0.ids && oX.bits == o0.bits;
            // FP16 u_buf == round-up(F32 u_buf) for every (row, token < V)
            size_t u_bad = 0u;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t v = 0u; v < c.V; ++v) {
                    const size_t e = size_t(m) * c.V + v;  // Vp == V (V % 128 == 0)
                    uint32_t     f32;
                    uint16_t     f16;
                    std::memcpy(&f32, o0.ubuf.data() + e * 4u, 4u);
                    std::memcpy(&f16, o1.ubuf.data() + e * 2u, 2u);
                    u_bad += (f16 != mk::exl3_hs_f16_ceil_bits(f32)) ? 1u : 0u;
                }
            }
            bool sup = true, nofb = true, easy_ok = true;
            for (uint32_t m = 0u; m < M; ++m) {
                sup  = sup && o1.st[m].cand_cnt >= o0.st[m].cand_cnt && o1.st[m].uniq_blks >= o0.st[m].uniq_blks;
                nofb = nofb && (o0.st[m].need_fb | o0.st[m].late_fb | o1.st[m].need_fb | o1.st[m].late_fb) == 0u;
                n_easy += (o1.st[m].cand_cnt <= 256u) ? 1u : 0u;
                n_hard += (o1.st[m].cand_cnt > 256u) ? 1u : 0u;
                // PEAKED weights: every row of every M is an easy step (see HsRig::build), in both modes.
                if (c.peaked) easy_ok = easy_ok && o1.st[m].cand_cnt <= 256u && o0.st[m].cand_cnt <= 256u;
            }
            CHECK(easy_ok);
            const bool cnt_ok = o0.p28_launches == 0u && o1.p28_launches == 1u && oL.p28_launches == 0u && oX.p28_launches == 1u;
            CHECK(eq_ref);
            CHECK(eq_p28);
            CHECK(u_bad == 0u);
            CHECK(sup);
            CHECK(nofb);
            CHECK(cnt_ok);
            uint32_t cmin = 0xFFFFFFFFu, cmax = 0u;
            for (uint32_t m = 0u; m < M; ++m) {
                cmin = std::min(cmin, o1.st[m].cand_cnt);
                cmax = std::max(cmax, o1.st[m].cand_cnt);
            }
            std::printf("  %s  %-12s V=%-6u K=%-4u M=%-2u ref=%s p28/legacy/xrow0=%s u16=ceil(u32)=%s (%zu diff) superset=%s "
                        "cand[min %u, max %u] p28_launch=%s\n",
                        (eq_ref && eq_p28 && u_bad == 0u && sup && nofb && cnt_ok) ? "ok  " : "FAIL", c.tag, c.V, c.K, M,
                        eq_ref ? "eq" : "DIFF", eq_p28 ? "eq" : "DIFF", u_bad == 0u ? "eq" : "DIFF", u_bad, sup ? "ok" : "BAD", cmin,
                        cmax, cnt_ok ? "ok" : "BAD");

            // ---- whole-workspace poison (0x5A, 0x01) + crafted dd_cur slot (ticket 3 < grid, counters 7): == unpoisoned ----
            {
                auto same = [](const HsOut& a, const HsOut& b) {
                    if (a.ids != b.ids || a.bits != b.bits || a.st.size() != b.st.size()) return false;
                    for (size_t m = 0u; m < a.st.size(); ++m) {
                        if (a.st[m].cand_cnt != b.st[m].cand_cnt || a.st[m].uniq_blks != b.st[m].uniq_blks ||
                            a.st[m].need_fb != b.st[m].need_fb || a.st[m].late_fb != b.st[m].late_fb) {
                            return false;
                        }
                    }
                    return true;
                };
                // Post-call dd_cur slot of a P28 run: ticket word and the counters of rows < M are 0 (cleared by pick_top8 AND
                // self-reset by the rescore), every other word keeps its pre-call value (`fill`, or `cnt_fill` for counters >= M).
                auto slot_ok = [M](const std::vector<uint32_t>& s, uint32_t fill, uint32_t cnt_fill) {
                    if (s.size() != 64u) return false;
                    for (uint32_t w = 0u; w < 64u; ++w) {
                        const uint32_t want = (w == kP28TicketW || (w >= kP28CntW && w < kP28CntW + M)) ? 0u
                                              : (w >= kP28CntW)                                       ? cnt_fill
                                                                                                      : fill;
                        if (s[w] != want) return false;
                    }
                    return true;
                };
                bool poison_ok = true, slot_good = true;
                for (const uint8_t pat : {uint8_t{0x5A}, uint8_t{0x01}}) {
                    const uint32_t        fill = 0x01010101u * pat;
                    std::vector<uint32_t> after;
                    const HsOut           q1 = rig.run_poisoned(M, 1, pat, nullptr, &after);
                    const HsOut           q0 = rig.run_poisoned(M, 0, pat, nullptr, nullptr);
                    poison_ok = poison_ok && same(q1, o1) && same(q0, o0) && q1.p28_launches == 1u && q0.p28_launches == 0u;
                    slot_good = slot_good && slot_ok(after, fill, fill);
                }
                {   // crafted: ticket 3 (< grid: NOT caught by the in-kernel `v >= limit` sanitize), every row counter 7
                    std::vector<uint32_t> slot(64u, 0x5A5A5A5Au), after;
                    slot[kP28TicketW] = 3u;
                    for (uint32_t w = kP28CntW; w < 64u; ++w) slot[w] = 7u;
                    const HsOut q1 = rig.run_poisoned(M, 1, 0x5A, &slot, &after);
                    poison_ok      = poison_ok && same(q1, o1) && q1.p28_launches == 1u;
                    slot_good      = slot_good && slot_ok(after, 0x5A5A5A5Au, 7u);
                }
                CHECK(poison_ok);
                CHECK(slot_good);
                std::printf("  %s  %-12s V=%-6u K=%-4u M=%-2u whole-ws poison 0x5A / 0x01 / crafted ticket=3: ids+vals+stats=%s "
                            "dd_cur slot=%s\n",
                            (poison_ok && slot_good) ? "ok  " : "FAIL", c.tag, c.V, c.K, M, poison_ok ? "eq" : "DIFF",
                            slot_good ? "ok" : "BAD");
            }

            // ---- top-16 (`launch_exl3_hs_top16_wmma`, K <= 2048 only) sharing `ws_dev` with the pipeline ----
            const bool t16_sup = mk::exl3_hs_top16_supported(M, c.V, c.K);
            CHECK(t16_sup == (c.K <= 2048u));
            if (t16_sup) {
                const T16Out t0 = rig.run_top16(M, 0);    // P28 = 0
                const T16Out t1 = rig.run_top16(M, 1);    // P28 = 1 (top-16 must not depend on it)
                // back-to-back on ONE workspace: P28 pipeline -> top-16 -> P28 pipeline. The top-16 rewrites `u_buf` with F32 scores and
                // reuses seed_ids / seed_approx / dd_bits / dd_cur[0..1]; the P28 ticket / scratch words (dd_cur[32..63]) must survive.
                const HsOut  pa = rig.run(M, 1, -1, -1);
                const T16Out tb = rig.run_top16(M, 1);
                const HsOut  pb = rig.run(M, 1, -1, -1);
                const T16Out tc = rig.run_top16(M, 0);
                const bool t16_eq = t1.ids == t0.ids && t1.bits == t0.bits && tb.ids == t0.ids && tb.bits == t0.bits &&
                                    tc.ids == t0.ids && tc.bits == t0.bits;
                const bool pipe_eq = pa.ids == o0.ids && pa.bits == o0.bits && pb.ids == o0.ids && pb.bits == o0.bits &&
                                     pb.ubuf == pa.ubuf && pa.ubuf == o1.ubuf;
                const bool t16_cnt = t0.p28_launches == 0u && t1.p28_launches == 0u && tb.p28_launches == 0u &&
                                     pa.p28_launches == 1u && pb.p28_launches == 1u;
                // independent exactness: every returned value is the dense exact logit of its id (bits), ids in range and distinct
                // per row, values finite and non-increasing.
                bool t16_exact = true;
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const size_t  e  = size_t(m) * 16u + k;
                        const int32_t id = t0.ids[e];
                        if (id < 0 || static_cast<uint32_t>(id) >= c.V) {
                            t16_exact = false;
                            continue;
                        }
                        const float rv = rig.ref_vals[size_t(m) * c.V + static_cast<uint32_t>(id)];
                        const float gv = u2f(t0.bits[e]);
                        t16_exact      = t16_exact && std::isfinite(gv) && f2u(rv) == t0.bits[e];
                        if (k > 0u) {
                            t16_exact = t16_exact && t0.ids[e - 1u] != id && !(u2f(t0.bits[e - 1u]) < gv);
                            for (uint32_t j = 0u; j + 1u < k; ++j) t16_exact = t16_exact && t0.ids[size_t(m) * 16u + j] != id;
                        }
                    }
                }
                CHECK(t16_eq);
                CHECK(pipe_eq);
                CHECK(t16_cnt);
                CHECK(t16_exact);
                std::printf("  %s  %-12s V=%-6u K=%-4u M=%-2u top16 p28 0/1/after-pipeline=%s pipeline after top16=%s exact=%s "
                            "counters=%s\n",
                            (t16_eq && pipe_eq && t16_cnt && t16_exact) ? "ok  " : "FAIL", c.tag, c.V, c.K, M,
                            t16_eq ? "eq" : "DIFF", pipe_eq ? "eq" : "DIFF", t16_exact ? "ok" : "BAD", t16_cnt ? "ok" : "BAD");
            }
        }
    }
    CHECK(n_easy > 0u);
    CHECK(n_hard > 0u);
    std::printf("  %s  regimes covered: %u rows with cand_cnt <= 256, %u rows with cand_cnt > 256\n",
                (n_easy > 0u && n_hard > 0u) ? "ok  " : "FAIL", n_easy, n_hard);

    // ---- HipGraph: capture once, replay easy / all-zero (every token a candidate, +-0 ties) / easy ----
    {
        const HsCase   c = cases[0];
        constexpr uint32_t M = 8u;
        HsRig rig;
        rig.build(r, c, kRows);
        const auto x_easy = rand_bf16(r, size_t(kRows) * c.K, 1.0);
        const std::vector<uint16_t> x_zero(size_t(kRows) * c.K, 0u);
        struct Ref {
            std::vector<int32_t>  ids;
            std::vector<uint32_t> bits;
        };
        Ref e_easy0, e_easy1, e_zero0, e_zero1;
        upload_bytes(rig.d_x.view(), x_easy.data(), x_easy.size() * 2u);
        {
            const HsOut a = rig.run(M, 0, -1, -1), b = rig.run(M, 1, -1, -1);
            e_easy0 = {a.ids, a.bits};
            e_easy1 = {b.ids, b.bits};
        }
        upload_bytes(rig.d_x.view(), x_zero.data(), x_zero.size() * 2u);
        {
            const HsOut a = rig.run(M, 0, -1, -1), b = rig.run(M, 1, -1, -1);
            e_zero0 = {a.ids, a.bits};
            e_zero1 = {b.ids, b.bits};
            bool all_cand = true;
            for (uint32_t m = 0u; m < M; ++m) all_cand = all_cand && b.st[m].cand_cnt == c.V;
            CHECK(all_cand);
        }
        CHECK(e_easy1.ids == e_easy0.ids && e_easy1.bits == e_easy0.bits);
        CHECK(e_zero1.ids == e_zero0.ids && e_zero1.bits == e_zero0.bits);

        mk::exl3_hs_set_mall_p28_override_for_test(1);
        mk::exl3_hs_set_dedup_override_for_test(-1, 0);
        mk::exl3_hs_set_w2_override_for_test(-1, -1);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        rig.launch(M);
        CHECK_OK(gpu.st->end_capture(&exec));
        bool graph_ok = exec != nullptr;
        if (exec) {
            const std::vector<uint16_t>* seq[]  = {&x_easy, &x_zero, &x_zero, &x_easy, &x_easy};
            const Ref*                   want[] = {&e_easy1, &e_zero1, &e_zero1, &e_easy1, &e_easy1};
            for (size_t i = 0u; i < 5u; ++i) {
                upload_bytes(rig.d_x.view(), seq[i]->data(), seq[i]->size() * 2u);
                CHECK_OK(gpu.st->memset_async(rig.d_ids.view(0, M * 4u), 0xFF, M * 4u));
                CHECK_OK(gpu.st->memset_async(rig.d_vals.view(0, M * 4u), 0x00, M * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto ids  = dl<int32_t>(rig.d_ids.view(), M);
                const auto bits = dl<uint32_t>(rig.d_vals.view(), M);
                const bool ok   = ids == want[i]->ids && bits == want[i]->bits;
                graph_ok        = graph_ok && ok;
                CHECK(ok);
            }
        }
        std::printf("  %s  HipGraph P28 pipeline (M=8): replays easy / all-zero (V candidates, ties) / easy == eager P28 == P28=0\n",
                    graph_ok ? "ok  " : "FAIL");
    }
}

// ================================================================================================================================
// (3) GDN decode (+ prefill contract)
// ================================================================================================================================
struct PreqRig {
    uint32_t     T = 0u, nv = 0u, K = 0u;
    uint64_t     a_scale_off = 0u, a_i8_off = 0u, ws_bytes = 0u;
    DeviceBuffer z, w, suh, ws, ticket;

    void build(Rng& r, uint32_t T_, uint32_t nv_) {
        T           = T_;
        nv          = nv_;
        K           = nv * 128u;
        a_scale_off = 1024u;
        a_i8_off    = 1024u + ((uint64_t(T) * 4u + 255u) & ~255ULL);
        ws_bytes    = a_i8_off + uint64_t(T) * K + 512u;  // + tail guard
        z           = dup(rand_bf16(r, size_t(T) * K, 1.0));
        w           = dup(uni_bf16(r, 128u, 0.5, 1.5));
        suh         = dup(rand_scales(r, K, 0.5, 1.5));
        ws          = dalloc(ws_bytes);
        ticket      = dalloc(uint64_t(T) * 4u);  // zero-filled
    }
    ::magneto::qwen4::Q4GdnPreqOut desc(DeviceBuffer* ws_buf, bool with_ticket) const {
        ::magneto::qwen4::Q4GdnPreqOut p{};
        p.z           = z.view();
        p.norm_w      = w.view();
        p.suh_f16     = suh.view();
        p.dense_ws    = ws_buf->view();
        p.a_i8_off    = a_i8_off;
        p.a_scale_off = a_scale_off;
        p.done_off    = 0u;
        p.done_bytes  = 1024u;
        p.eps         = 1e-6f;
        if (with_ticket) p.ticket = ticket.view();
        return p;
    }
};

inline void test_gdn() {
    namespace mq = ::magneto::qwen4;
    std::printf("[p28-3] GDN T=1 P28 (zero-LDS ascending-__shfl reductions) + fused gated RMSNorm/WHT-128/INT8 (Q4GdnPreqOut)\n");
    Rng r(0x28A3ULL);
    mq::gdn_set_ab_mt_p18_override_for_test(1);

    struct Dims {
        uint32_t nk, nv;
    };
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}, Dims{16u, 16u}}) {
        for (const uint32_t B : {1u, 4u}) {
            GdnDims d{};
            d.num_k_heads = dd.nk;
            d.num_v_heads = dd.nv;
            const size_t   C           = d.conv_channels(), nv = d.num_v_heads, HD = d.head_dim;
            const size_t   num_recs    = size_t(B) * 2u + 2u;
            const uint64_t conv_stride = uint64_t(kQ4GdnConvHistory) * C * 2u;
            const uint64_t gdn_stride  = uint64_t(nv) * HD * HD * 4u;
            const size_t   conv_elems  = num_recs * kQ4GdnConvHistory * C;
            const size_t   gdn_elems   = num_recs * nv * HD * HD;
            const size_t   o_elems     = size_t(B) * nv * HD;

            const auto cw = uni_bf16(r, C * 4u, -0.5, 0.5), Alog = uni_bf16(r, nv, -1.0, 1.0), dtb = uni_bf16(r, nv, -1.0, 1.0);
            const auto qkv = rand_bf16(r, size_t(B) * C, 0.8), ar = rand_bf16(r, size_t(B) * nv, 1.2),
                       br  = rand_bf16(r, size_t(B) * nv, 1.2);
            const auto xab = rand_bf16(r, size_t(B) * 2048u, 1.0), wa = rand_bf16(r, nv * 2048u, 0.02),
                       wb  = rand_bf16(r, nv * 2048u, 0.02);
            const auto init_conv = rand_bf16(r, conv_elems, 0.5);
            std::vector<float> init_gdn(gdn_elems);
            for (auto& v : init_gdn) v = static_cast<float>(r.gauss() * 0.2);
            auto dcw = dup(cw), dAlog = dup(Alog), ddtb = dup(dtb), dqkv = dup(qkv), dar = dup(ar), dbr = dup(br);
            auto dxab = dup(xab), dwa = dup(wa), dwb = dup(wb);
            PreqRig pr;
            pr.build(r, B, dd.nv);

            for (const int mode : {0, 1, 2}) {  // 0: cold (rin = -1), 1: out-of-place, 2: in-place rin == ro + dummy ro = -1
                std::vector<int32_t> cu(B + 1u), sin(B), sout(B), pos(B, 0), slot(B);
                for (uint32_t s = 0; s < B; ++s) {
                    cu[s]   = int32_t(s);
                    slot[s] = int32_t(s);
                    if (mode == 0) {
                        sin[s]  = -1;
                        sout[s] = int32_t(s);
                    } else if (mode == 1) {
                        sin[s]  = int32_t(s);
                        sout[s] = int32_t(B + s);
                    } else {
                        sin[s]  = int32_t(s);
                        sout[s] = (s + 1u == B && B > 1u) ? -1 : int32_t(s);
                    }
                }
                cu[B]   = int32_t(B);
                auto bd = make_batch(cu, sin, sout, pos, slot);

                struct Res {
                    std::vector<uint16_t> o, conv;
                    std::vector<uint32_t> st, tk;
                    std::vector<uint8_t>  ws;
                };
                // variant: 0 ref (P28 off, plain + w14), 1 P28 fused, 2 P28 no ticket (+ w14), 3 P28 off + preq, 4 P28 plain + w14
                auto run = [&](bool ab, int variant) -> Res {
                    auto conv = dup(init_conv), gdn = dup(init_gdn);
                    auto o    = dalloc(o_elems * 2u);
                    auto ws   = dalloc(pr.ws_bytes, false);
                    CHECK_OK(gpu.st->memset_async(ws.view(), 0xA5, pr.ws_bytes));
                    mq::qwen4_gdn_set_p28_override_for_test((variant == 0 || variant == 3) ? 0 : 1);
                    const SlotStateView cs{conv.view(), conv_stride}, gs{gdn.view(), gdn_stride};
                    const uint64_t      f0 = mq::qwen4_gdn_p28_preq_fused_launches_for_test();
                    const uint64_t      l0 = mq::qwen4_gdn_p28_t1_launches_for_test();
                    const bool          with_preq = variant == 1 || variant == 2 || variant == 3;
                    const auto          pq        = pr.desc(&ws, variant == 1);
                    if (ab) {
                        if (with_preq) {
                            CHECK_OK(mq::launch_gdn_ab_t1_step_p18(*gpu.st, bd.b, d, dxab.view(), dwa.view(), dwb.view(), 2048u,
                                                                   dqkv.view(), dcw.view(), dAlog.view(), ddtb.view(), cs, gs,
                                                                   o.view(), pq));
                        } else {
                            CHECK_OK(mq::launch_gdn_ab_t1_step_p18(*gpu.st, bd.b, d, dxab.view(), dwa.view(), dwb.view(), 2048u,
                                                                   dqkv.view(), dcw.view(), dAlog.view(), ddtb.view(), cs, gs,
                                                                   o.view()));
                        }
                    } else if (with_preq) {
                        CHECK_OK(mq::launch_gdn_fused_t1_step(*gpu.st, bd.b, d, dqkv.view(), dar.view(), dbr.view(), dcw.view(),
                                                              dAlog.view(), ddtb.view(), cs, gs, o.view(), pq));
                    } else {
                        CHECK_OK(mq::launch_gdn_fused_t1_step(*gpu.st, bd.b, d, dqkv.view(), dar.view(), dbr.view(), dcw.view(),
                                                              dAlog.view(), ddtb.view(), cs, gs, o.view()));
                    }
                    if (!with_preq) {
                        CHECK_OK(launch_gated_rmsnorm_had_quant_w14(*gpu.st, o.view(), pr.z.view(), pr.w.view(), pr.suh.view(),
                                                                    ws.view(), B, dd.nv, 1e-6f, pr.a_i8_off, pr.a_scale_off, 0u,
                                                                    1024u));
                    }
                    sync();
                    const uint64_t fused = mq::qwen4_gdn_p28_preq_fused_launches_for_test() - f0;
                    const uint64_t p28l  = mq::qwen4_gdn_p28_t1_launches_for_test() - l0;
                    const bool     p28_on = variant == 1 || variant == 2 || variant == 4;
                    CHECK(fused == (variant == 1 ? 1u : 0u));
                    CHECK(p28l == (p28_on ? 1u : 0u));
                    Res res;
                    res.o    = dl<uint16_t>(o.view(), o_elems);
                    res.conv = dl<uint16_t>(conv.view(), conv_elems);
                    res.st   = dl<uint32_t>(gdn.view(), gdn_elems);
                    res.ws   = dl<uint8_t>(ws.view(), pr.ws_bytes);
                    res.tk   = dl<uint32_t>(pr.ticket.view(), B);
                    return res;
                };

                for (const bool ab : {false, true}) {
                    const Res ref = run(ab, 0);
                    for (const int variant : {1, 2, 3, 4}) {
                        const Res   got = run(ab, variant);
                        const char* vn  = variant == 1 ? "p28-fused" : variant == 2 ? "p28-noticket" : variant == 3 ? "off+preq" : "p28-plain";
                        const std::string tag = std::string(ab ? "ab_t1" : "t1") + " nk=" + std::to_string(dd.nk) +
                                                " nv=" + std::to_string(dd.nv) + " B=" + std::to_string(B) +
                                                " m=" + std::to_string(mode) + " " + vn;
                        check_bits((tag + " o").c_str(), got.o.data(), ref.o.data(), o_elems * 2u);
                        check_bits((tag + " conv").c_str(), got.conv.data(), ref.conv.data(), conv_elems * 2u);
                        check_bits((tag + " state").c_str(), got.st.data(), ref.st.data(), gdn_elems * 4u);
                        check_bits((tag + " dense_ws(done|a_scale|a_i8|guards)").c_str(), got.ws.data(), ref.ws.data(),
                                   pr.ws_bytes);
                        bool tk0 = true;
                        for (const uint32_t t : got.tk) tk0 = tk0 && t == 0u;
                        CHECK(tk0);
                    }
                }
            }
        }
    }

    // ---- prefill: launch_gdn_chunk64_prefill + Q4GdnPreqOut == launch_gdn_chunk64_prefill + w14 (any P28 mode) ----
    {
        GdnDims d{};
        d.num_k_heads = 8u;
        d.num_v_heads = 16u;
        constexpr uint32_t T  = 96u;
        const size_t       nv = d.num_v_heads, HD = d.head_dim;
        const uint64_t     rec = uint64_t(nv) * HD * HD * 4u;
        const GdnIn        in  = gdn_gen(r, T, d);
        const GdnDev       dv  = gdn_upload(in);
        PreqRig            pr;
        pr.build(r, T, d.num_v_heads);
        std::vector<int32_t> so(T, -1);
        so.back() = 0;  // final S record -> slot 0 (cold start: rin = -1)
        auto b = make_batch({0, int32_t(T)}, {-1}, so, iota_i(T), std::vector<int32_t>(T, 0));
        for (const int p28 : {0, 1}) {
            mq::qwen4_gdn_set_p28_override_for_test(p28);
            std::vector<uint8_t>  ws_ref, ws_got;
            std::vector<uint16_t> o_ref, o_got;
            std::vector<uint32_t> s_ref, s_got;
            for (const bool fused_api : {false, true}) {
                auto st  = dalloc(2u * rec);
                auto o   = dalloc(uint64_t(T) * nv * HD * 2u);
                auto cws = dalloc(gdn_chunk64_workspace_bytes(T, d));
                auto ws  = dalloc(pr.ws_bytes, false);
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xA5, pr.ws_bytes));
                const SlotStateView sv{st.view(), rec};
                if (fused_api) {
                    CHECK_OK(mq::launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(), dv.k.view(), dv.v.view(), dv.beta.view(),
                                                            dv.g.view(), sv, o.view(), cws.view(), pr.desc(&ws, true)));
                } else {
                    CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(), dv.k.view(), dv.v.view(), dv.beta.view(),
                                                        dv.g.view(), sv, o.view(), cws.view()));
                    CHECK_OK(launch_gated_rmsnorm_had_quant_w14(*gpu.st, o.view(), pr.z.view(), pr.w.view(), pr.suh.view(),
                                                                ws.view(), T, d.num_v_heads, 1e-6f, pr.a_i8_off, pr.a_scale_off,
                                                                0u, 1024u));
                }
                sync();
                (fused_api ? ws_got : ws_ref) = dl<uint8_t>(ws.view(), pr.ws_bytes);
                (fused_api ? o_got : o_ref)   = dl<uint16_t>(o.view(), size_t(T) * nv * HD);
                (fused_api ? s_got : s_ref)   = dl<uint32_t>(st.view(), 2u * rec / 4u);
            }
            const std::string tag = std::string("prefill T=96 preq p28=") + std::to_string(p28);
            check_bits((tag + " o").c_str(), o_got.data(), o_ref.data(), o_ref.size() * 2u);
            check_bits((tag + " state").c_str(), s_got.data(), s_ref.data(), s_ref.size() * 4u);
            check_bits((tag + " dense_ws").c_str(), ws_got.data(), ws_ref.data(), ws_ref.size());
        }
    }
}

} // namespace p28t

[[maybe_unused]] bool qwen4_p28_hs_gdn_gpu_test() {
    const int            f0 = g_failures;
    p28t::OverrideGuard  guard;
    p28t::test_converter();
    p28t::test_headscreen();
    p28t::test_gdn();
    return g_failures == f0;
}
