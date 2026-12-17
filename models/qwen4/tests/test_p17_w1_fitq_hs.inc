// models/qwen4/tests/test_p17_w1_fitq_hs.inc -- [p17-w1] FITQ Plain8 HeadScreen: per-rank + combined TP=2 top-16 parity
// (rot_in = 128 and 2048) and exact-fallback pruning on candidate-list overflow.
//
// NOT a standalone TU and it #includes nothing. Include it INSIDE the anonymous namespace of
// `test_qwen4_kernels_gpu.cpp` (after the harness helpers, `f2h_pos`, `rand_u32` and the last existing test), i.e. next
// to the other `#include "test_p*_w*.inc"` lines, and call from main():
//
//     test_p17_w1_fitq_hs_top16();
//     test_p17_w1_fitq_hs_fallback_prune();
//
// Helpers used (all defined earlier in that TU): CHECK, CHECK_OK, gpu (`st`), sync, dalloc, dup, dl, Rng (`uni`, `gauss`,
// `u64`, `below`), rand_u32, f2b, f2h_pos, upload_bytes. Headers used (already included by that TU): "fitq_head_screen.hpp",
// "fitq_launchers.hpp", "../src/qwen4_dflash.hpp" (namespace `magneto::qwen4::k_dflash_p2p`).
//
// Asserts:
//   T16. TP=2 emulation on one GPU: a [2 * 6144, 2048] Plain8 lm_head is split into two 6144-row shards, each with its own
//        HeadScreen table + workspace (exactly what `Qwen4Graph` builds per rank). Hidden rows (M in {1, 4, 7, 8}) carry
//        outlier channels so the input rotation matters; they go through `launch_fitq_rotate_quant_a8` with a random
//        `sign_in` at rot_in in {128, 2048}. The reference is a host replica of the exact Plain8 formula
//        (`k_fitq_plain8_coalesced<true>`) on the DOWNLOADED a8 / amax / suma (bit-exact: only power-of-two rescalings
//        and one rounded subtraction). For every rot_in / M / row:
//          (a) per-rank `launch_fitq_plain8_hs_top16_wmma`: the 16 rank-local ids and the 16 logit BITS equal the exact
//              per-shard top-16 (value desc, ties -> lowest id);
//          (b) combined: `launch_dflash_p2p_merge_top16` (n_remote = 16, base1 = 6144, mult 1) of the two rank outputs
//              equals the exact top-16 of the full 12,288-row lm_head (global ids, value bits).
//        NOTE: `top16_wmma` is a recall screen (240 screened candidates, top-64 rescored exactly), not a certified exact
//        top-16. The values it returns are always exact; a failing ID comparison with matching value bits would therefore
//        mean a recall miss, not a wrong logit. (At 6144 rows of iid data the margin is several sigma.)
//   FBP. `launch_fitq_plain8_hs_pipeline` vs `launch_fitq_plain8_coalesced_argmax` (id AND value bits) when the 2048-entry
//        candidate list overflows and the PRUNED device-side fallback runs:
//          * planted: 4100 identical rows (all tie at the global maximum) -> cand_cnt > 2048, late_fb == 1, need_fb == 0 on
//            every row, and the answer is the lowest id of the tie cluster (the pruned fallback must skip every row whose
//            upper bound is below the exact seed, never the cluster);
//          * flat bulk: iid weights on the real TP=2 shard size (V = 124,160), rot_in in {1, 128, 2048} (random sign_in):
//            whatever the candidate counts are (reported, not asserted), the result is bit-identical to the exact argmax
//            (M = 1 and 4).

// (<array>, <cmath>, <cstring>, <numeric>, <algorithm>, <vector> come from the host TU.)
namespace p17w1 {

// Exact FP16 -> FP32 for the positive normal halves produced by `f2h_pos`.
inline float h2f_pos(uint16_t h) {
    const int e = (h >> 10) & 0x1F;
    const int m = (h & 0x3FF) | 0x400;
    return std::ldexp(static_cast<float>(m), e - 25);
}

// `k_fitq_plain8_coalesced<true>` formula (left to right).
inline float exact_logit(int32_t tot, int32_t suma, float tok_s, float sr) {
    const float centered = 256.0f * static_cast<float>(tot) - static_cast<float>(128 * 256) * static_cast<float>(suma);
    return centered * tok_s * sr;
}

inline uint32_t bits_of(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Exact logits [M, V] of the Plain8 matrix `p8` [V, K] (scales `sr` as FP16 bits) for the quantized activations.
inline std::vector<float> exact_logits(const std::vector<uint8_t>& p8, const std::vector<uint16_t>& sr,
                                       const std::vector<int8_t>& a8, const std::vector<float>& amax,
                                       const std::vector<int32_t>& suma, uint32_t M, uint32_t V, uint32_t K) {
    std::vector<float> out(static_cast<size_t>(M) * V);
    for (uint32_t m = 0; m < M; ++m) {
        const float   tok_s = (amax[m] / 127.0f) * (1.0f / 256.0f);
        const int8_t* a     = a8.data() + static_cast<size_t>(m) * K;
        for (uint32_t v = 0; v < V; ++v) {
            const uint8_t* w   = p8.data() + static_cast<size_t>(v) * K;
            int32_t        tot = 0;
            for (uint32_t k = 0; k < K; ++k) tot += static_cast<int32_t>(a[k]) * static_cast<int32_t>(w[k]);
            out[static_cast<size_t>(m) * V + v] = exact_logit(tot, suma[m], tok_s, h2f_pos(sr[v]));
        }
    }
    return out;
}

// Top-16 (value desc, ties -> lowest id) of `n` finite logits.
inline std::vector<uint32_t> top16_of(const float* row, uint32_t n) {
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](uint32_t a, uint32_t b) {
        if (row[a] != row[b]) return row[a] > row[b];
        return a < b;
    });
    order.resize(16);
    return order;
}

struct Rank {
    DeviceBuffer p8, sr, q4, gs, beta, ws;
};

} // namespace p17w1

[[maybe_unused]] void test_p17_w1_fitq_hs_top16() {
    namespace fk = magneto::kernels;
    namespace kp = magneto::qwen4::k_dflash_p2p;
    std::printf("[p17-w1] FITQ HeadScreen top-16: per-rank + combined TP=2 parity vs exact lm_head (rot_in 128 / 2048)\n");
    Rng   r(0x17A1ULL);
    void* st = gpu.st->native_handle();

    constexpr uint32_t K = 2048u, Vs = 6144u, Vt = 2u * Vs, Mmax = 8u;

    std::vector<uint8_t>  p8(static_cast<size_t>(Vt) * K);
    std::vector<uint16_t> sr(Vt);
    for (size_t i = 0; i < p8.size(); ++i) p8[i] = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
    for (uint32_t i = 0; i < Vt; ++i) sr[i] = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));

    // One HeadScreen table + workspace per rank shard (rank-local rows [rank * Vs, (rank + 1) * Vs)).
    std::array<p17w1::Rank, 2> rk;
    CHECK(fk::fitq_plain8_hs_top16_supported(Mmax, Vs, K));
    const auto tsz = fk::fitq_plain8_hs_table_sizes(Vs, K);
    for (uint32_t q = 0; q < 2u; ++q) {
        const std::vector<uint8_t>  sub(p8.begin() + static_cast<std::ptrdiff_t>(q) * Vs * K,
                                        p8.begin() + static_cast<std::ptrdiff_t>(q + 1u) * Vs * K);
        const std::vector<uint16_t> ssr(sr.begin() + static_cast<std::ptrdiff_t>(q) * Vs,
                                        sr.begin() + static_cast<std::ptrdiff_t>(q + 1u) * Vs);
        rk[q].p8   = dup(sub);
        rk[q].sr   = dup(ssr);
        rk[q].q4   = dalloc(tsz.q4_bytes);
        rk[q].gs   = dalloc(tsz.gscale_bytes);
        rk[q].beta = dalloc(tsz.beta_bytes);
        rk[q].ws   = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, Vs));
        fk::launch_fitq_plain8_hs_build(st, rk[q].p8.dev_ptr(), rk[q].sr.dev_ptr(), rk[q].q4.dev_ptr(),
                                        rk[q].gs.dev_ptr(), rk[q].beta.dev_ptr(), Vs, K);
    }
    sync();

    for (const uint32_t rot_in : {128u, 2048u}) {
        // Hidden rows with a few huge outlier channels (what the input rotation spreads) + a random sign_in.
        std::vector<uint16_t> x(static_cast<size_t>(Mmax) * K);
        for (uint32_t m = 0; m < Mmax; ++m) {
            for (uint32_t c = 0; c < K; ++c) {
                float v = static_cast<float>(r.gauss());
                if (c % 97u == 3u) v *= 25.0f;
                x[static_cast<size_t>(m) * K + c] = f2b(v);
            }
        }
        std::vector<uint32_t> sgn(K / 32u);
        for (auto& w : sgn) w = rand_u32(r);
        auto d_x = dup(x), d_sgn = dup(sgn);
        auto d_a = dalloc(static_cast<size_t>(Mmax) * K), d_amax = dalloc(Mmax * 4u), d_suma = dalloc(Mmax * 4u);
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sgn.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), Mmax, K, rot_in);
        sync();
        const auto a8   = dl<int8_t>(d_a.view(), static_cast<size_t>(Mmax) * K);
        const auto amax = dl<float>(d_amax.view(), Mmax);
        const auto suma = dl<int32_t>(d_suma.view(), Mmax);
        const auto logits = p17w1::exact_logits(p8, sr, a8, amax, suma, Mmax, Vt, K);

        for (const uint32_t M : {1u, 4u, 7u, 8u}) {
            std::array<DeviceBuffer, 2> d_ids, d_vals;
            for (uint32_t q = 0; q < 2u; ++q) {
                d_ids[q]  = dalloc(static_cast<size_t>(M) * 16u * 4u);
                d_vals[q] = dalloc(static_cast<size_t>(M) * 16u * 4u);
                fk::launch_fitq_plain8_hs_top16_wmma(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                                     rk[q].p8.dev_ptr(), rk[q].sr.dev_ptr(), rk[q].q4.dev_ptr(),
                                                     rk[q].gs.dev_ptr(), rk[q].ws.dev_ptr(), d_ids[q].dev_ptr(),
                                                     d_vals[q].dev_ptr(), M, Vs, K);
            }
            // Combined: the very kernel `Qwen4DFlashDrafter::head_and_top16_p2p` runs on rank 0.
            auto d_oi = dalloc(static_cast<size_t>(M) * 16u * 4u), d_ov = dalloc(static_cast<size_t>(M) * 16u * 4u);
            CHECK(kp::launch_dflash_p2p_merge_top16(st, d_ids[0].dev_ptr(), d_vals[0].dev_ptr(), 0,
                                                    d_ids[1].dev_ptr(), d_vals[1].dev_ptr(), static_cast<int32_t>(Vs),
                                                    16u, 1.0f, d_oi.dev_ptr(), d_ov.dev_ptr(), M) == 0);
            sync();
            const auto oi = dl<int32_t>(d_oi.view(), static_cast<size_t>(M) * 16u);
            const auto ov = dl<float>(d_ov.view(), static_cast<size_t>(M) * 16u);

            size_t bad_rank = 0u, bad_comb = 0u;
            for (uint32_t m = 0; m < M; ++m) {
                const float* row = logits.data() + static_cast<size_t>(m) * Vt;
                // (a) per-rank
                for (uint32_t q = 0; q < 2u; ++q) {
                    const auto gi  = dl<int32_t>(d_ids[q].view(static_cast<uint64_t>(m) * 64u, 64u), 16u);
                    const auto gv  = dl<float>(d_vals[q].view(static_cast<uint64_t>(m) * 64u, 64u), 16u);
                    const auto ref = p17w1::top16_of(row + static_cast<size_t>(q) * Vs, Vs);
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const bool same = gi[j] == static_cast<int32_t>(ref[j]) &&
                                          p17w1::bits_of(gv[j]) == p17w1::bits_of(row[static_cast<size_t>(q) * Vs + ref[j]]);
                        if (!same) ++bad_rank;
                    }
                }
                // (b) combined (global ids)
                const auto ref = p17w1::top16_of(row, Vt);
                for (uint32_t j = 0; j < 16u; ++j) {
                    const size_t t    = static_cast<size_t>(m) * 16u + j;
                    const bool   same = oi[t] == static_cast<int32_t>(ref[j]) &&
                                        p17w1::bits_of(ov[t]) == p17w1::bits_of(row[ref[j]]);
                    if (!same) ++bad_comb;
                }
            }
            CHECK(bad_rank == 0u);
            CHECK(bad_comb == 0u);
            std::printf("  %s  fitq_top16 rot_in=%-4u M=%u per-rank + combined (mismatched entries: rank %zu, combined %zu)\n",
                        (bad_rank == 0u && bad_comb == 0u) ? "ok  " : "FAIL", rot_in, M, bad_rank, bad_comb);
        }
    }
}

[[maybe_unused]] void test_p17_w1_fitq_hs_fallback_prune() {
    namespace fk = magneto::kernels;
    std::printf("[p17-w1] FITQ HeadScreen: pruned exact fallback on candidate-list overflow (0-bit-diff vs exact argmax)\n");
    Rng   r(0x17B2ULL);
    void* st = gpu.st->native_handle();

    constexpr uint32_t K = 2048u;
    // Workspace offsets of `cand_cnt` / `need_fb` / `late_fb` (all BEFORE `cand_ids`, so they do not depend on the
    // candidate capacity); mirrors `test_fitq_hs_6j_property`.
    auto align256 = [](uint64_t b) constexpr -> uint64_t { return (b + 255ULL) & ~255ULL; };
    constexpr uint64_t kRows = fk::kFitqPlain8HsMaxRows;
    constexpr uint64_t kGMax = fk::kFitqPlain8HsMaxK / 32u;
    constexpr uint64_t kCandCntOff = align256(kRows * kGMax * 4ULL) + align256(kRows * 8ULL * 4ULL) +
                                     align256(3ULL * kRows * 4ULL) + align256(kRows * 512ULL * 4ULL) +
                                     align256(kRows * 64ULL * 4ULL) + align256(kRows * 64ULL * 4ULL) +
                                     align256(kRows * 4ULL) + align256(kRows * 4ULL);
    constexpr uint64_t kNeedFbOff = kCandCntOff + align256(kRows * 4ULL);
    constexpr uint64_t kLateFbOff = kNeedFbOff + align256(kRows * 4ULL);

    struct Case {
        const char* name;
        uint32_t    V;
        bool        planted;
        std::vector<uint32_t> Ms;
    };
    const std::vector<Case> cases = {
        {"planted 4100-way tie", 12288u, true, {1u, 4u, 16u}},
        {"flat bulk (TP=2 shard size)", 124160u, false, {1u, 4u}},
    };

    for (const Case& cs : cases) {
        const uint32_t V = cs.V;
        std::vector<uint8_t>  p8(static_cast<size_t>(V) * K);
        std::vector<uint16_t> sr(V);
        for (size_t i = 0; i + 8u <= p8.size(); i += 8u) {
            const uint64_t u = r.u64();
            std::memcpy(&p8[i], &u, 8);
        }
        for (uint32_t i = 0; i < V; ++i) sr[i] = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));

        std::vector<float> dir(K);  // +-1 pattern the planted rows and the hidden rows share
        for (auto& d : dir) d = (r.below(2u) == 0u) ? 1.0f : -1.0f;
        constexpr uint32_t kTieLo = 100u, kTieN = 4100u;
        if (cs.planted) {
            for (uint32_t i = 0; i < kTieN; ++i) {
                const uint32_t row = kTieLo + i;
                for (uint32_t k = 0; k < K; ++k) {
                    p8[static_cast<size_t>(row) * K + k] = static_cast<uint8_t>(128.0f + 100.0f * dir[k]);
                }
                sr[row] = f2h_pos(0.50f);  // strictly above every other row's scale (<= 0.25)
            }
        }

        auto d_w = dup(p8), d_sr = dup(sr);
        const auto tsz = fk::fitq_plain8_hs_table_sizes(V, K);
        auto d_q4 = dalloc(tsz.q4_bytes), d_gs = dalloc(tsz.gscale_bytes), d_beta = dalloc(tsz.beta_bytes);
        auto d_ws    = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
        auto d_ws_am = dalloc(fk::fitq_plain8_argmax_workspace_bytes(V));
        fk::launch_fitq_plain8_hs_build(st, d_w.dev_ptr(), d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(),
                                        d_beta.dev_ptr(), V, K);
        sync();

        std::vector<uint32_t> sgn(K / 32u);
        for (auto& w : sgn) w = rand_u32(r);
        auto d_sgn = dup(sgn);

        for (const uint32_t rot_in : {1u, 128u, 2048u})
        for (const uint32_t M : cs.Ms) {
            // The planted case keeps rot_in = 1: its hidden rows are aligned with the planted weights in the UNROTATED
            // domain (a rotated a8 would no longer correlate with them, so the tie cluster would not be the maximum).
            if (cs.planted && rot_in != 1u) continue;
            std::vector<uint16_t> x(static_cast<size_t>(M) * K);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < K; ++k) {
                    const float v = cs.planted ? 2.5f * dir[k] + 0.05f * static_cast<float>(r.gauss())
                                               : static_cast<float>(r.gauss());
                    x[static_cast<size_t>(m) * K + k] = f2b(v);
                }
            }
            auto d_x = dup(x);
            auto d_a = dalloc(static_cast<size_t>(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);
            auto d_ids = dalloc(M * 4u), d_vals = dalloc(M * 4u);
            auto d_ref_id = dalloc(4u), d_ref_val = dalloc(4u);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), rot_in > 1u ? d_sgn.dev_ptr() : nullptr, d_a.dev_ptr(),
                                            d_amax.dev_ptr(), d_suma.dev_ptr(), M, K, rot_in);
            fk::launch_fitq_plain8_hs_pipeline(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_w.dev_ptr(),
                                               d_sr.dev_ptr(), d_q4.dev_ptr(), d_gs.dev_ptr(), d_beta.dev_ptr(),
                                               d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, V, K);
            sync();
            const auto got_ids  = dl<int32_t>(d_ids.view(), M);
            const auto got_vals = dl<uint32_t>(d_vals.view(), M);
            const auto cand_cnt = dl<uint32_t>(d_ws.view(kCandCntOff, M * 4u), M);
            const auto need_fb  = dl<uint32_t>(d_ws.view(kNeedFbOff, M * 4u), M);
            const auto late_fb  = dl<uint32_t>(d_ws.view(kLateFbOff, M * 4u), M);

            uint32_t n_late = 0u, max_cnt = 0u;
            for (uint32_t m = 0; m < M; ++m) {
                fk::launch_fitq_plain8_coalesced_argmax(
                    st, d_a.view(static_cast<size_t>(m) * K, K).dev_ptr, d_amax.view(static_cast<size_t>(m) * 4u, 4u).dev_ptr,
                    d_suma.view(static_cast<size_t>(m) * 4u, 4u).dev_ptr, d_w.dev_ptr(), d_sr.dev_ptr(),
                    d_ws_am.dev_ptr(), d_ref_id.dev_ptr(), d_ref_val.dev_ptr(), V, K);
                sync();
                const auto ref_id  = dl<int32_t>(d_ref_id.view(), 1u);
                const auto ref_val = dl<uint32_t>(d_ref_val.view(), 1u);
                CHECK(got_ids[m] == ref_id[0]);
                CHECK(got_vals[m] == ref_val[0]);
                CHECK(need_fb[m] == 0u);
                n_late += (late_fb[m] != 0u) ? 1u : 0u;
                max_cnt = std::max(max_cnt, cand_cnt[m]);
                if (cs.planted) {
                    CHECK(got_ids[m] == static_cast<int32_t>(kTieLo));  // lowest id of the tie cluster
                    CHECK(cand_cnt[m] > 2048u);                         // the overflow really happened ...
                    CHECK(late_fb[m] == 1u);                            // ... and took the (pruned) device fallback
                }
            }
            std::printf("  ok   fallback_prune %-28s V=%-6u rot_in=%-4u M=%-2u overflow rows %u/%u max_cand_cnt=%u (0-bit-diff argmax)\n",
                        cs.name, V, rot_in, M, n_late, M, max_cnt);
        }
    }
}
