// models/qwen4/tests/test_p30_fitq_prefill.inc — [p30] Phase 30 Slice C FITQ prefill property tests (gfx1201).
//
// NOT a standalone TU. `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (next to the other
// `test_p*.inc` lines, before `main`), AFTER the harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`,
// `Rng`, `rand_u32`, `f2h_pos`, `check_bits`, `CHECK`, `CHECK_OK`, `HipGraphExec`). It closes / reopens that anonymous
// namespace ONCE to include the pure C++20 header `fitq_wmma_p30.hpp` at namespace scope (same trick as
// `test_p29w6_gqa_mhc.inc`), and keeps every helper in namespace `p30fp` (order-independent w.r.t. the other `.inc` files).
// Wire-up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//     #include "test_p30_fitq_prefill.inc"   // after `#include "test_p29w6_gqa_mhc.inc"`, before the closing `} // namespace`
//     test_p30_fitq_prefill();               // in main(), after the P29 tests
//
// Every check runs the P30 launcher and the launcher it replaces in ONE process on identical inputs and compares RAW BITS
// (the P30 kernels are 0-bit-diff by construction: same int32 accumulators, verbatim float epilogues). P30 launch counters
// prove the P30 kernels actually ran (a silent fallback would otherwise compare the reference with itself). Overrides are
// pinned per run and restored by an RAII guard.
//   [p30-1] knobs: override round trips (0 / 1 / -1 -> env default ON), eligibility predicates (code_mask subsets, shapes).
//   [p30-2] MoE (`MAGNETO_FITQ_MOE_PF_P30`): `launch_fitq_moe_w13_t46_pf_p30` + `launch_fitq_moe_w2_t46_pf_p30` vs
//           `launch_fitq_moe_w13_het_a8_wmma_tiled_gather` + `launch_fitq_moe_w2_het_a8_wmma_tiled` (+ the graph's F32 / BF16
//           scatter-combine), real `group_prep` routing (top-8 of 16 experts), H = 2048, I in {256 (TP = 2), 512 (TP = 1)},
//           T in {64, 256, 1024, 2048}, code_mask layouts {0x10 t4-only, 0x40 t6-only, 0x50 mixed}, fused-Q256 epilogue ON
//           and OFF at I = 256, rot_out {128, 32}, SiLU-SwiGLU and SiTU activations, a skewed routing (empty experts + a
//           1-row expert), mixed gate_up / down layouts (P30 `w13` + fallback `w2` and vice versa, `reuse_tiles` both ways),
//           and the 0x7F fallback (zero P30 launches). Compares mid_bf16 (non-fused path), mid_a8 / amax / suma, y_pair and
//           both combine outputs bit-for-bit; `nonfinite == 0` on the combined F32 output.
//   [p30-3] Plain8 trunk (`MAGNETO_FITQ_P8_PF_P30`): `launch_fitq_dense_p8_r128_pf_p30` vs `launch_fitq_dense_a8_wmma`,
//           rot_out == 1, M in {64, 100, 256, 1000, 1024, 2048}, K = 2048, N in {2048, 4096, 6144}, F32 / BF16 out, forced
//           BM 64 / 128 and auto; K in {1024, 3072, 4096}; ragged N = 2000; `out_stride`; fallbacks (rot_out 128, M < 64,
//           gate OFF) with zero P30 launches. `nonfinite == 0`.
//   [p30-4] HipGraph capture / replay == eager for the P30 MoE prefill (routing + activations changed on the DEVICE between
//           replays) and the P30 dense GEMM.

} // namespace
#include "fitq_wmma_p30.hpp"
namespace {

namespace p30fp {

namespace fk = magneto::kernels;

constexpr float kUnits[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kCodes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                    FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                    FitqCodeType::T6};

// RAII: every override this file touches goes back to its default, even on an early return.
struct Guard {
    Guard() = default;
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
        fk::fitq_set_moe_pf_p30_override_for_test(-1);
        fk::fitq_set_moe_pf_p30_q256_override_for_test(-1);
        fk::fitq_set_p8_pf_p30_override_for_test(-1);
        fk::fitq_set_p8_pf_p30_bm_override_for_test(0);
        fk::fitq_set_moe_bm128_pf_p17_override_for_test(-1);
    }
};

inline bool env_default_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline std::string hex2(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "0x%02X", v);
    return std::string(b);
}

inline bool t46_subset(uint32_t mask) {
    const uint32_t m = mask & 0x7Fu;
    return m != 0u && (m & ~0x50u) == 0u;
}

inline size_t count_nonfinite_f32(const std::vector<float>& v) {
    size_t n = 0u;
    for (const float x : v) n += std::isfinite(x) ? 0u : 1u;
    return n;
}

inline size_t count_nonfinite_bf16(const std::vector<uint16_t>& v) {
    size_t n = 0u;
    for (const uint16_t b : v) n += ((b & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    return n;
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
// MoE fixtures (separate gate_up / down code-type layouts).
// ------------------------------------------------------------------------------------------------------------------
// Code type of expert `e`: 0x10 = all t4, 0x40 = all t6, 0x50 = t4 / t6 interleaved, else all 7 (`e % 7`).
inline uint32_t ct_for(uint32_t layout, uint32_t e) {
    switch (layout) {
        case 0x10u: return 4u;
        case 0x40u: return 6u;
        case 0x50u: return (e & 1u) != 0u ? 6u : 4u;
        default:    return e % 7u;
    }
}

struct Experts {
    uint32_t E = 0u, H = 0u, I = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_os13, d_os2, d_sin2;
};

inline Experts make_experts(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t layout13, uint32_t layout2) {
    Experts X;
    X.E = E; X.H = H; X.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = ct_for(layout13, e), c2 = ct_for(layout2, e + 1u);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kUnits[c13], c13};
        d2[e]  = {slab2.size(), kUnits[c2], c2};
        X.mask13 |= 1u << c13;
        X.mask2  |= 1u << c2;
        const size_t n13 = size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kCodes[c13])->W;
        const size_t n2  = size_t(H / 16u) * (I / 16u) * fitq_code_spec(kCodes[c2])->W;
        for (size_t i = 0; i < n13; ++i) slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < n2; ++i) slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)), os2(size_t(E) * (H / 32u));
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);
    X.d_s13 = dup(slab13); X.d_s2 = dup(slab2); X.d_d13 = dup(d13); X.d_d2 = dup(d2);
    X.d_sr13 = dup(sr13); X.d_sr2 = dup(sr2); X.d_os13 = dup(os13); X.d_os2 = dup(os2); X.d_sin2 = dup(sin2);
    return X;
}

struct MoeCfg {
    uint32_t rot_out = 128u;
    fk::FitqMoeActivation act = fk::FitqMoeActivation::SiluSwiglu;
};

inline fk::FitqMoeParams moe_params(uint32_t T, uint32_t E, uint32_t K, uint32_t H, uint32_t I, uint32_t code_mask,
                                    const MoeCfg& cfg) {
    fk::FitqMoeParams mp{};
    mp.num_rows = T; mp.num_experts = E; mp.topk = K; mp.hidden_size = H; mp.inter_size = I;
    mp.rot_in = 256u; mp.rot_out = cfg.rot_out; mp.activation = cfg.act;
    if (cfg.act == fk::FitqMoeActivation::SituCapped) {
        mp.gate_cap = 4.0f;
        mp.up_cap   = 25.0f;
    }
    mp.code_mask = code_mask;
    return mp;
}

// Top-K distinct experts per token. `skewed`: experts E-3 and E-2 get NO pair, expert E-1 exactly one (token 0), the
// rest share all other pairs (tail tiles, 1-row tiles and empty experts in one routing).
inline std::vector<int32_t> rand_routing(Rng& r, uint32_t T, uint32_t E, uint32_t K, bool skewed) {
    std::vector<int32_t> ids(size_t(T) * K);
    const uint32_t pool = skewed ? (E - 3u) : E;
    std::vector<int32_t> perm(pool);
    for (uint32_t t = 0; t < T; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t k = 0; k < K; ++k) {  // partial Fisher-Yates
            const uint32_t j = k + r.below(pool - k);
            std::swap(perm[k], perm[j]);
            ids[size_t(t) * K + k] = perm[k];
        }
        if (skewed && t == 0u) ids[K - 1u] = static_cast<int32_t>(E - 1u);
    }
    return ids;
}

struct MoeIn {
    uint32_t T = 0u, E = 0u, K = 0u, H = 0u, P = 0u;
    DeviceBuffer d_ids, d_a, d_amax, d_suma, d_wts;
};

inline MoeIn make_moe_in(Rng& r, uint32_t T, uint32_t E, uint32_t K, uint32_t H, bool skewed) {
    MoeIn in;
    in.T = T; in.E = E; in.K = K; in.H = H; in.P = T * K;
    std::vector<float>   amax(T), wts(size_t(T) * K);
    std::vector<int32_t> suma(T);
    for (uint32_t t = 0; t < T; ++t) {
        amax[t] = 0.5f + 1.5f * static_cast<float>(r.uni());
        suma[t] = static_cast<int32_t>(rand_u32(r) % 8001u) - 4000;
    }
    for (auto& w : wts) w = 0.02f + 0.2f * static_cast<float>(r.uni());
    in.d_ids = dup(rand_routing(r, T, E, K, skewed));
    in.d_a = dup(rand_i8(r, size_t(T) * H)); in.d_amax = dup(amax); in.d_suma = dup(suma); in.d_wts = dup(wts);
    return in;
}

struct MoeWs {
    DeviceBuffer d_cnt, d_off, d_pos, d_src, d_asort, d_amaxs, d_sumas, d_wtss, d_tile;
    DeviceBuffer d_mid, d_m8, d_mmax, d_msum, d_y, d_out_f32, d_out_bf16;
};

inline MoeWs alloc_moe_ws(const MoeIn& in, uint32_t I) {
    MoeWs w;
    const uint32_t P = in.P;
    w.d_cnt = dalloc(in.E * 4u); w.d_off = dalloc((in.E + 1u) * 4u);
    w.d_pos = dalloc(P * 4u); w.d_src = dalloc(P * 4u);
    w.d_asort = dalloc(size_t(P) * in.H); w.d_amaxs = dalloc(P * 4u); w.d_sumas = dalloc(P * 4u); w.d_wtss = dalloc(P * 4u);
    w.d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, in.E));
    w.d_mid = dalloc(size_t(P) * I * 2u); w.d_m8 = dalloc(size_t(P) * I);
    w.d_mmax = dalloc(P * 4u); w.d_msum = dalloc(P * 4u);
    w.d_y = dalloc(size_t(P) * in.H * 2u);
    w.d_out_f32 = dalloc(size_t(in.T) * in.H * 4u); w.d_out_bf16 = dalloc(size_t(in.T) * in.H * 2u);
    return w;
}

// The graph's tiled prefill MoE sequence (`qwen4_graph.cpp` `fitq_moe_compute`, non-atomic tiled branch, `mp2.reuse_tiles`).
// `p30` = the P30 drop-in launchers, else the launchers they replace. `prep_src` shares ONE `group_prep` result between runs
// (multi-block `group_prep` orders pairs within an expert by atomic arrival => sorted buffers only compare on shared prep).
inline void run_moe(const Experts& X, const MoeIn& in, MoeWs& w, const MoeCfg& cfg, bool p30, bool do_prep = true,
                    const MoeWs* prep_src = nullptr) {
    void* st = gpu.st->native_handle();
    const uint32_t T = in.T, E = in.E, K = in.K, P = in.P, H = in.H, I = X.I;
    fk::FitqMoeParams mp13 = moe_params(T, E, K, H, I, X.mask13, cfg);
    fk::FitqMoeParams mp2  = moe_params(T, E, K, H, I, X.mask2, cfg);
    mp2.reuse_tiles = true;
    const MoeWs& prep = (prep_src != nullptr) ? *prep_src : w;
    if (do_prep) {
        fk::launch_fitq_moe_group_prep(st, in.d_ids.dev_ptr(), w.d_cnt.dev_ptr(), w.d_off.dev_ptr(), w.d_pos.dev_ptr(),
                                       w.d_src.dev_ptr(), T, E, K);
    }
    const void* d_off = prep.d_off.dev_ptr();
    const void* d_pos = prep.d_pos.dev_ptr();
    const void* d_src = prep.d_src.dev_ptr();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());
    if (p30) {
        fk::launch_fitq_moe_w13_t46_pf_p30(
            st, in.d_a.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(), d_src,
            w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), d_off,
            X.d_s13.dev_ptr(), p13, X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(), 256u, w.d_tile.dev_ptr(),
            w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), P, T, mp13);
        fk::launch_fitq_moe_w2_t46_pf_p30(st, w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), d_off,
                                          X.d_s2.dev_ptr(), p2, X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), w.d_tile.dev_ptr(),
                                          w.d_y.dev_ptr(), P, T, mp2);
    } else {
        fk::launch_fitq_moe_w13_het_a8_wmma_tiled_gather(
            st, in.d_a.dev_ptr(), in.d_amax.dev_ptr(), in.d_suma.dev_ptr(), in.d_wts.dev_ptr(), d_src,
            w.d_asort.dev_ptr(), w.d_amaxs.dev_ptr(), w.d_sumas.dev_ptr(), w.d_wtss.dev_ptr(), d_off,
            X.d_s13.dev_ptr(), p13, X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(), 256u, w.d_tile.dev_ptr(),
            w.d_mid.dev_ptr(), w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), P, T, mp13);
        fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, w.d_m8.dev_ptr(), w.d_mmax.dev_ptr(), w.d_msum.dev_ptr(), d_off,
                                                 X.d_s2.dev_ptr(), p2, X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(),
                                                 w.d_tile.dev_ptr(), w.d_y.dev_ptr(), P, T, mp2);
    }
    fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_y.dev_ptr(), d_pos, w.d_out_f32.dev_ptr(), T, K, H,
                                             /*out_is_f32=*/true);
    fk::launch_fitq_moe_scatter_combine_bf16(st, w.d_y.dev_ptr(), d_pos, w.d_out_bf16.dev_ptr(), T, K, H,
                                             /*out_is_f32=*/false);
}

inline void compare_moe(const std::string& tag, const MoeWs& g, const MoeWs& f, uint32_t P, uint32_t T, uint32_t H,
                        uint32_t I, bool check_mid_bf16, bool check_sorted) {
    if (check_sorted) {
        if (check_mid_bf16) {
            check_bits((tag + " w13 mid_bf16").c_str(), dl<uint16_t>(g.d_mid.view(), size_t(P) * I).data(),
                       dl<uint16_t>(f.d_mid.view(), size_t(P) * I).data(), size_t(P) * I * 2u);
        }
        check_bits((tag + " w13 mid_a8").c_str(), dl<int8_t>(g.d_m8.view(), size_t(P) * I).data(),
                   dl<int8_t>(f.d_m8.view(), size_t(P) * I).data(), size_t(P) * I);
        check_bits((tag + " w13 mid_amax").c_str(), dl<float>(g.d_mmax.view(), P).data(), dl<float>(f.d_mmax.view(), P).data(),
                   size_t(P) * 4u);
        check_bits((tag + " w13 mid_suma").c_str(), dl<int32_t>(g.d_msum.view(), P).data(),
                   dl<int32_t>(f.d_msum.view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " w2 y_pair").c_str(), dl<uint16_t>(g.d_y.view(), size_t(P) * H).data(),
                   dl<uint16_t>(f.d_y.view(), size_t(P) * H).data(), size_t(P) * H * 2u);
    }
    const auto gf = dl<float>(g.d_out_f32.view(), size_t(T) * H);
    check_bits((tag + " combine f32").c_str(), gf.data(), dl<float>(f.d_out_f32.view(), size_t(T) * H).data(),
               size_t(T) * H * 4u);
    check_bits((tag + " combine bf16").c_str(), dl<uint16_t>(g.d_out_bf16.view(), size_t(T) * H).data(),
               dl<uint16_t>(f.d_out_bf16.view(), size_t(T) * H).data(), size_t(T) * H * 2u);
    const size_t nf = count_nonfinite_f32(gf);
    CHECK(nf == 0u);
    if (nf != 0u) std::fprintf(stderr, "FAIL [%s]: %zu non-finite combine f32 values\n", tag.c_str(), nf);
}

// One (expert set, T, routing, cfg) case: [0] reference launchers, [1] P30 (fused Q256 ON), [2] P30 fused Q256 OFF (I == 256).
inline void moe_case(const Experts& X, uint32_t T, bool skewed, const MoeCfg& cfg, uint64_t seed) {
    constexpr uint32_t K = 8u;
    Rng r(seed);
    MoeIn in = make_moe_in(r, T, X.E, K, X.H, skewed);
    const bool q256_shape = (X.I == 256u);
    const int  n_var      = q256_shape ? 3 : 2;
    std::vector<MoeWs> ws;
    ws.reserve(size_t(n_var));
    for (int v = 0; v < n_var; ++v) ws.push_back(alloc_moe_ws(in, X.I));

    const bool exp13 = t46_subset(X.mask13), exp2 = t46_subset(X.mask2);
    fk::fitq_set_moe_pf_p30_override_for_test(1);
    const fk::FitqP30Counters c0 = fk::fitq_p30_counters();
    run_moe(X, in, ws[0], cfg, /*p30=*/false);
    const fk::FitqP30Counters c1 = fk::fitq_p30_counters();
    fk::fitq_set_moe_pf_p30_q256_override_for_test(1);
    run_moe(X, in, ws[1], cfg, /*p30=*/true, /*do_prep=*/false, &ws[0]);
    const fk::FitqP30Counters c2 = fk::fitq_p30_counters();
    fk::FitqP30Counters c3 = c2;
    if (q256_shape) {
        fk::fitq_set_moe_pf_p30_q256_override_for_test(0);
        run_moe(X, in, ws[2], cfg, /*p30=*/true, /*do_prep=*/false, &ws[0]);
        c3 = fk::fitq_p30_counters();
        fk::fitq_set_moe_pf_p30_q256_override_for_test(-1);
    }
    sync();

    // Launch accounting: the reference launchers never touch the P30 counters; each P30 run launches exactly one `w13`
    // (iff gate_up is a t4/t6 subset; fused Q256 iff additionally I == 256 and Q256 ON) and one `w2` (iff down is).
    CHECK(c1.w13 == c0.w13 && c1.w2 == c0.w2 && c1.w13_q256 == c0.w13_q256);
    CHECK(c2.w13 == c1.w13 + (exp13 ? 1u : 0u));
    CHECK(c2.w13_q256 == c1.w13_q256 + ((exp13 && q256_shape) ? 1u : 0u));
    CHECK(c2.w2 == c1.w2 + (exp2 ? 1u : 0u));
    if (q256_shape) {
        CHECK(c3.w13 == c2.w13 + (exp13 ? 1u : 0u));
        CHECK(c3.w13_q256 == c2.w13_q256);
        CHECK(c3.w2 == c2.w2 + (exp2 ? 1u : 0u));
    }

    const std::string base = "p30 moe m13=" + hex2(X.mask13) + " m2=" + hex2(X.mask2) +
                             " I=" + std::to_string(X.I) + " T=" + std::to_string(T) + (skewed ? " skewed" : "") +
                             " rot_out=" + std::to_string(cfg.rot_out) +
                             (cfg.act == fk::FitqMoeActivation::SituCapped ? " situ" : " swiglu");
    // Fused Q256 path does not write `mid_bf16` (nothing downstream reads it): compare it only on the non-fused runs.
    const bool fused1 = exp13 && q256_shape;
    compare_moe(base + (q256_shape ? " q256=1" : ""), ws[1], ws[0], in.P, T, X.H, X.I, /*check_mid_bf16=*/!fused1,
                /*check_sorted=*/true);
    if (q256_shape) {
        compare_moe(base + " q256=0", ws[2], ws[0], in.P, T, X.H, X.I, /*check_mid_bf16=*/true, /*check_sorted=*/true);
    }
    std::printf("  ok   %s (P30 w13 %s, w2 %s)\n", base.c_str(), exp13 ? "ran" : "fallback", exp2 ? "ran" : "fallback");
}

// ------------------------------------------------------------------------------------------------------------------
// Dense Plain8 fixtures.
// ------------------------------------------------------------------------------------------------------------------
struct DenseW {
    uint32_t N = 0u, K = 0u;
    DeviceBuffer d_w, d_sr, d_os;
};

inline DenseW make_dense_w(Rng& r, uint32_t N, uint32_t K) {
    DenseW W;
    W.N = N; W.K = K;
    std::vector<uint16_t> sr(N);
    for (auto& s : sr) s = f2h_pos(0.002f + 0.01f * static_cast<float>(r.uni()));
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& w : os) w = rand_u32(r);
    W.d_w = dup(rand_u8(r, size_t(N) * K)); W.d_sr = dup(sr); W.d_os = dup(os);
    return W;
}

struct DenseA {
    uint32_t M = 0u, K = 0u;
    DeviceBuffer d_a, d_amax, d_suma;
};

inline DenseA make_dense_a(Rng& r, uint32_t M, uint32_t K) {
    DenseA A;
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

inline fk::FitqDenseParams dense_params(uint32_t M, uint32_t N, uint32_t K, bool f32, uint32_t rot_out = 1u,
                                        uint32_t out_stride = 0u) {
    fk::FitqDenseParams p{};
    p.M = M; p.N = N; p.K = K; p.rot_in = 128u; p.rot_out = rot_out; p.unit = 1.0f;
    p.kind = FitqStorageKind::Plain8; p.code = FitqCodeType::T3; p.out_is_f32 = f32; p.out_stride = out_stride;
    return p;
}

// `bm`: 0 = automatic, 64 / 128 forced. `expect_p30`: the P30 kernel must run (else: the launcher must fall back).
inline void dense_case(const DenseW& W, const DenseA& A, bool f32, int bm, uint32_t out_stride = 0u,
                       uint32_t rot_out = 1u, bool expect_p30 = true) {
    void* st = gpu.st->native_handle();
    const uint32_t M = A.M, N = W.N, K = W.K;
    const fk::FitqDenseParams p = dense_params(M, N, K, f32, rot_out, out_stride);
    const uint32_t ld    = (out_stride > 0u) ? out_stride : N;
    const size_t   eb    = f32 ? 4u : 2u;
    const size_t   bytes = size_t(M) * ld * eb;
    const void*    os    = (rot_out > 1u) ? W.d_os.dev_ptr() : nullptr;
    auto d_ref = dalloc(bytes), d_got = dalloc(bytes);  // zeroed: `out_stride` padding columns compare equal
    fk::launch_fitq_dense_a8_wmma(st, A.d_a.dev_ptr(), A.d_amax.dev_ptr(), A.d_suma.dev_ptr(), W.d_w.dev_ptr(),
                                  W.d_sr.dev_ptr(), os, d_ref.dev_ptr(), p, nullptr);
    fk::fitq_set_p8_pf_p30_bm_override_for_test(bm);
    const fk::FitqP30Counters c0 = fk::fitq_p30_counters();
    fk::launch_fitq_dense_p8_r128_pf_p30(st, A.d_a.dev_ptr(), A.d_amax.dev_ptr(), A.d_suma.dev_ptr(), W.d_w.dev_ptr(),
                                         W.d_sr.dev_ptr(), os, d_got.dev_ptr(), p, nullptr);
    const fk::FitqP30Counters c1 = fk::fitq_p30_counters();
    fk::fitq_set_p8_pf_p30_bm_override_for_test(0);
    sync();

    const std::string tag = "p30 p8 M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                            (f32 ? " f32" : " bf16") + " bm=" + std::to_string(bm) +
                            (out_stride > 0u ? " ld=" + std::to_string(out_stride) : std::string()) +
                            (rot_out > 1u ? " rot_out=" + std::to_string(rot_out) : std::string()) +
                            (expect_p30 ? "" : " (fallback)");
    CHECK(fk::fitq_p8_pf_p30_eligible(p) == expect_p30);
    CHECK(c1.p8 == c0.p8 + (expect_p30 ? 1u : 0u));
    if (expect_p30 && bm == 64) CHECK(c1.p8_bm64 == c0.p8_bm64 + 1u);
    if (expect_p30 && bm == 128) CHECK(c1.p8_bm64 == c0.p8_bm64);
    const auto got = dl<uint8_t>(d_got.view(), bytes);
    check_bits(tag.c_str(), got.data(), dl<uint8_t>(d_ref.view(), bytes).data(), bytes);
    size_t nf = 0u;
    if (f32) {
        std::vector<float> v(bytes / 4u);
        std::memcpy(v.data(), got.data(), bytes);
        nf = count_nonfinite_f32(v);
    } else {
        std::vector<uint16_t> v(bytes / 2u);
        std::memcpy(v.data(), got.data(), bytes);
        nf = count_nonfinite_bf16(v);
    }
    CHECK(nf == 0u);
    if (nf != 0u) std::fprintf(stderr, "FAIL [%s]: %zu non-finite outputs\n", tag.c_str(), nf);
}

// ------------------------------------------------------------------------------------------------------------------
// [p30-1] knobs + eligibility.
// ------------------------------------------------------------------------------------------------------------------
inline void knob_cases() {
    struct Knob {
        const char* env;
        void (*set)(int);
        bool (*get)() noexcept;
    };
    const Knob knobs[] = {
        {"MAGNETO_FITQ_MOE_PF_P30", fk::fitq_set_moe_pf_p30_override_for_test, fk::fitq_moe_pf_p30_enabled},
        {"MAGNETO_FITQ_MOE_PF_P30_Q256", fk::fitq_set_moe_pf_p30_q256_override_for_test, fk::fitq_moe_pf_p30_q256_enabled},
        {"MAGNETO_FITQ_P8_PF_P30", fk::fitq_set_p8_pf_p30_override_for_test, fk::fitq_p8_pf_p30_enabled},
    };
    for (const Knob& k : knobs) {
        k.set(0);
        CHECK(!k.get());
        k.set(1);
        CHECK(k.get());
        k.set(-1);
        CHECK(k.get() == env_default_off(k.env));
    }

    // MoE eligibility (gate pinned ON, BM128 pinned OFF): t4/t6 subsets only, aligned shapes, BM = 64 prefill branch.
    fk::fitq_set_moe_pf_p30_override_for_test(1);
    const MoeCfg cfg{};
    const uint32_t E = 256u, K = 8u, T = 4096u, P = T * K;
    for (const uint32_t m : {0x10u, 0x40u, 0x50u}) CHECK(fk::fitq_moe_pf_p30_eligible(moe_params(T, E, K, 2048u, 512u, m, cfg), P, T));
    for (const uint32_t m : {0x00u, 0x7Fu, 0x20u, 0x30u, 0x51u, 0x70u}) {
        CHECK(!fk::fitq_moe_pf_p30_eligible(moe_params(T, E, K, 2048u, 512u, m, cfg), P, T));
    }
    CHECK(fk::fitq_moe_pf_p30_eligible(moe_params(T, E, K, 2048u, 256u, 0x50u, cfg), P, T));    // TP = 2
    CHECK(!fk::fitq_moe_pf_p30_eligible(moe_params(T, E, K, 2048u, 192u, 0x50u, cfg), P, T));   // I % 128 != 0
    CHECK(!fk::fitq_moe_pf_p30_eligible(moe_params(T, E, K, 2112u, 512u, 0x50u, cfg), P, T));   // H % 128 != 0
    CHECK(!fk::fitq_moe_pf_p30_eligible(moe_params(16u, E, K, 2048u, 512u, 0x50u, cfg), 128u, 16u)); // decode (BM16)
    fk::fitq_set_moe_pf_p30_override_for_test(0);
    CHECK(!fk::fitq_moe_pf_p30_eligible(moe_params(T, E, K, 2048u, 512u, 0x50u, cfg), P, T));
    fk::fitq_set_moe_pf_p30_override_for_test(1);

    // Dense eligibility.
    fk::fitq_set_p8_pf_p30_override_for_test(1);
    CHECK(fk::fitq_p8_pf_p30_eligible(dense_params(64u, 2048u, 2048u, false)));
    CHECK(fk::fitq_p8_pf_p30_eligible(dense_params(1000u, 2000u, 4096u, true)));
    CHECK(!fk::fitq_p8_pf_p30_eligible(dense_params(63u, 2048u, 2048u, false)));              // M < 64
    CHECK(!fk::fitq_p8_pf_p30_eligible(dense_params(256u, 64u, 2048u, false)));               // N < 128
    CHECK(!fk::fitq_p8_pf_p30_eligible(dense_params(256u, 2048u, 2000u, false)));             // K % 64 != 0
    CHECK(!fk::fitq_p8_pf_p30_eligible(dense_params(256u, 2048u, 2048u, false, 128u)));       // rot_out != 1
    {
        fk::FitqDenseParams pk = dense_params(256u, 2048u, 2048u, false);
        pk.kind = FitqStorageKind::Packed;
        CHECK(!fk::fitq_p8_pf_p30_eligible(pk));
        fk::FitqDenseParams ps = dense_params(256u, 2048u, 2048u, false);
        uint16_t dummy = 0u;
        ps.y_out2  = &dummy;  // never dereferenced by the predicate
        ps.split_n = 1024u;
        CHECK(!fk::fitq_p8_pf_p30_eligible(ps));
    }
    fk::fitq_set_p8_pf_p30_override_for_test(0);
    CHECK(!fk::fitq_p8_pf_p30_eligible(dense_params(256u, 2048u, 2048u, false)));
    fk::fitq_set_p8_pf_p30_override_for_test(1);
    std::printf("  ok   p30 knobs + eligibility predicates\n");
}

// ------------------------------------------------------------------------------------------------------------------
// [p30-4] HipGraph capture / replay == eager.
// ------------------------------------------------------------------------------------------------------------------
inline void graph_moe_case(const Experts& X, uint32_t T) {
    constexpr uint32_t K = 8u;
    Rng r(0x30E40000ULL + T + X.I);
    const MoeCfg cfg{};
    MoeIn in = make_moe_in(r, T, X.E, K, X.H, /*skewed=*/false);
    MoeWs wg = alloc_moe_ws(in, X.I), we = alloc_moe_ws(in, X.I);
    fk::fitq_set_moe_pf_p30_override_for_test(1);
    sync();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    run_moe(X, in, wg, cfg, /*p30=*/true);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        const auto ids = rand_routing(r, T, X.E, K, rep == 1);
        const auto a   = rand_i8(r, size_t(T) * X.H);
        upload_bytes(in.d_ids.view(), ids.data(), ids.size() * 4u);
        upload_bytes(in.d_a.view(), a.data(), a.size());
        CHECK_OK(gpu.st->launch_graph(*exec));
        run_moe(X, in, we, cfg, /*p30=*/true);
        sync();
        check_bits(("p30 graph moe T=" + std::to_string(T) + " off").c_str(), dl<int32_t>(wg.d_off.view(), X.E + 1u).data(),
                   dl<int32_t>(we.d_off.view(), X.E + 1u).data(), size_t(X.E + 1u) * 4u);
        compare_moe("p30 graph moe I=" + std::to_string(X.I) + " T=" + std::to_string(T) + " replay " +
                        std::to_string(rep) + " == eager",
                    wg, we, in.P, T, X.H, X.I, /*check_mid_bf16=*/false, /*check_sorted=*/in.P <= 256u);
    }
    std::printf("  ok   p30 graph moe I=%u T=%u (2 replays == eager)\n", X.I, T);
}

inline void graph_dense_case() {
    constexpr uint32_t M = 1024u, N = 2048u, K = 2048u;
    Rng r(0x30D40000ULL);
    void* st = gpu.st->native_handle();
    DenseW W = make_dense_w(r, N, K);
    DenseA A = make_dense_a(r, M, K);
    const fk::FitqDenseParams p = dense_params(M, N, K, false);
    auto d_g = dalloc(size_t(M) * N * 2u), d_e = dalloc(size_t(M) * N * 2u);
    fk::fitq_set_p8_pf_p30_override_for_test(1);
    sync();
    const fk::FitqP30Counters c0 = fk::fitq_p30_counters();
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    fk::launch_fitq_dense_p8_r128_pf_p30(st, A.d_a.dev_ptr(), A.d_amax.dev_ptr(), A.d_suma.dev_ptr(), W.d_w.dev_ptr(),
                                         W.d_sr.dev_ptr(), nullptr, d_g.dev_ptr(), p, nullptr);
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(fk::fitq_p30_counters().p8 == c0.p8 + 1u);
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    for (int rep = 0; rep < 2; ++rep) {
        const auto a = rand_i8(r, size_t(M) * K);
        upload_bytes(A.d_a.view(), a.data(), a.size());
        CHECK_OK(gpu.st->launch_graph(*exec));
        fk::launch_fitq_dense_p8_r128_pf_p30(st, A.d_a.dev_ptr(), A.d_amax.dev_ptr(), A.d_suma.dev_ptr(),
                                             W.d_w.dev_ptr(), W.d_sr.dev_ptr(), nullptr, d_e.dev_ptr(), p, nullptr);
        sync();
        check_bits(("p30 graph p8 replay " + std::to_string(rep) + " == eager").c_str(),
                   dl<uint16_t>(d_g.view(), size_t(M) * N).data(), dl<uint16_t>(d_e.view(), size_t(M) * N).data(),
                   size_t(M) * N * 2u);
    }
    std::printf("  ok   p30 graph p8 M=%u N=%u K=%u (2 replays == eager)\n", M, N, K);
}

} // namespace p30fp

[[maybe_unused]] void test_p30_fitq_prefill() {
    std::printf("[p30] FITQ P30 slice C: t4/t6 MoE prefill (w13 + w2) and Plain8 rot_out=1 trunk prefill "
                "(A/B 0-bit-diff, launch accounting, HipGraph)\n");
    namespace fk = magneto::kernels;
    const p30fp::Guard guard;
    // The P30 MoE path requires the existing BM = 64 prefill branch: pin the (opt-in) BM128 experiment OFF.
    fk::fitq_set_moe_bm128_pf_p17_override_for_test(0);
    fk::fitq_reset_p30_counters_for_test();

    // [p30-1]
    p30fp::knob_cases();

    // [p30-2] MoE: H = 2048, 16 experts, top-8.
    {
        constexpr uint32_t E = 16u, H = 2048u;
        uint64_t seed = 0x30A40000ULL;
        for (const uint32_t I : {512u, 256u}) {
            for (const uint32_t layout : {0x10u, 0x40u, 0x50u}) {
                Rng r(0x30B40000ULL + uint64_t(layout) * 4096u + I);
                const p30fp::Experts X = p30fp::make_experts(r, E, H, I, layout, layout);
                for (const uint32_t T : {64u, 256u, 1024u, 2048u}) {
                    p30fp::moe_case(X, T, /*skewed=*/false, p30fp::MoeCfg{}, ++seed);
                }
                if (layout == 0x50u) {
                    p30fp::moe_case(X, 256u, /*skewed=*/true, p30fp::MoeCfg{}, ++seed);
                    p30fp::MoeCfg c32{};
                    c32.rot_out = 32u;
                    p30fp::moe_case(X, 256u, /*skewed=*/false, c32, ++seed);
                    p30fp::MoeCfg situ{};
                    situ.act = fk::FitqMoeActivation::SituCapped;
                    p30fp::moe_case(X, 1024u, /*skewed=*/true, situ, ++seed);
                }
            }
            // Mixed gate_up / down layouts (`reuse_tiles` across P30 and non-P30 launchers) and the full fallback.
            for (const auto& lay : {std::pair<uint32_t, uint32_t>{0x50u, 0x7Fu}, std::pair<uint32_t, uint32_t>{0x7Fu, 0x50u},
                                    std::pair<uint32_t, uint32_t>{0x7Fu, 0x7Fu}}) {
                Rng r(0x30C40000ULL + uint64_t(lay.first) * 256u + lay.second + I);
                const p30fp::Experts X = p30fp::make_experts(r, E, H, I, lay.first, lay.second);
                p30fp::moe_case(X, 1024u, /*skewed=*/false, p30fp::MoeCfg{}, ++seed);
            }
        }
    }

    // [p30-3] Plain8 trunk prefill.
    {
        fk::fitq_set_p8_pf_p30_override_for_test(1);
        Rng r(0x30F40000ULL);
        for (const uint32_t N : {2048u, 4096u, 6144u}) {
            const p30fp::DenseW W = p30fp::make_dense_w(r, N, 2048u);
            for (const uint32_t M : {64u, 100u, 256u, 1000u, 1024u, 2048u}) {
                const p30fp::DenseA A = p30fp::make_dense_a(r, M, 2048u);
                for (const int bm : {0, 64, 128}) p30fp::dense_case(W, A, /*f32=*/false, bm);
                for (const int bm : {64, 128}) p30fp::dense_case(W, A, /*f32=*/true, bm);
            }
        }
        for (const uint32_t K : {1024u, 3072u, 4096u}) {
            const p30fp::DenseW W = p30fp::make_dense_w(r, 2048u, K);
            for (const uint32_t M : {256u, 1000u}) {
                const p30fp::DenseA A = p30fp::make_dense_a(r, M, K);
                for (const int bm : {64, 128}) p30fp::dense_case(W, A, /*f32=*/false, bm);
                p30fp::dense_case(W, A, /*f32=*/true, 128);
            }
        }
        {
            const p30fp::DenseW W = p30fp::make_dense_w(r, 2000u, 2048u);  // ragged N (partial last column block)
            const p30fp::DenseA A = p30fp::make_dense_a(r, 1000u, 2048u);
            for (const int bm : {64, 128}) {
                p30fp::dense_case(W, A, /*f32=*/false, bm);
                p30fp::dense_case(W, A, /*f32=*/true, bm);
            }
        }
        {
            const p30fp::DenseW W = p30fp::make_dense_w(r, 2048u, 2048u);
            const p30fp::DenseA A = p30fp::make_dense_a(r, 256u, 2048u);
            for (const int bm : {64, 128}) {
                p30fp::dense_case(W, A, /*f32=*/false, bm, /*out_stride=*/2176u);
                p30fp::dense_case(W, A, /*f32=*/true, bm, /*out_stride=*/2176u);
            }
            // Fallbacks: rot_out != 1 and M < 64 must route to `launch_fitq_dense_a8_wmma` (zero P30 launches).
            p30fp::dense_case(W, A, /*f32=*/false, 0, 0u, /*rot_out=*/128u, /*expect_p30=*/false);
            const p30fp::DenseA A32 = p30fp::make_dense_a(r, 32u, 2048u);
            p30fp::dense_case(W, A32, /*f32=*/false, 0, 0u, 1u, /*expect_p30=*/false);
            fk::fitq_set_p8_pf_p30_override_for_test(0);
            p30fp::dense_case(W, A, /*f32=*/false, 0, 0u, 1u, /*expect_p30=*/false);
            fk::fitq_set_p8_pf_p30_override_for_test(1);
        }
    }

    // [p30-4] HipGraph.
    {
        Rng r(0x30E50000ULL);
        const p30fp::Experts X512 = p30fp::make_experts(r, 16u, 2048u, 512u, 0x50u, 0x50u);
        p30fp::graph_moe_case(X512, 1024u);
        const p30fp::Experts X256 = p30fp::make_experts(r, 16u, 2048u, 256u, 0x50u, 0x50u);
        p30fp::graph_moe_case(X256, 1024u);
        p30fp::graph_dense_case();
    }
    fk::fitq_reset_p30_counters_for_test();
}
