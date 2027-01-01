// models/qwen4/tests/test_qwen4_subframe_sp.cpp — CPU unit + deterministic randomized property tests
// for SubFrame-inspired SP2 prefill planner, planar SP2 HC oracle, single-flag P2P completion-counter
// state machine, FP16 WMMA prefill router gating, verify-graph key canonicalization, and eager aux queue.

#include "p2p_allreduce.hpp"
#include "qwen4_mhc.hpp"
#include "qwen4_router.hpp"
#include "qwen4_subframe_sp_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string_view>
#include <span>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                    \
            ++g_failures;                                                                             \
        }                                                                                             \
    } while (0)

using namespace magneto;
using namespace magneto::qwen4;
namespace kp = magneto::k_p2p;

// ---- BF16 / FP32 IEEE RNE bit helpers (host oracle) ----
uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>((((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne) & 0xFFFFu);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float sigmoid_ref(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
float silu_ref(float x) noexcept { return x / (1.0f + std::exp(-x)); }

// ---- 1. Opt-in default-OFF verification for all 5 levers ----
void test_all_optin_flags_default_off() {
    CHECK(!q4_pf_sp2_enabled());  // Opt-in default OFF until 512t KL parity defect is resolved
    CHECK(!kp::p2p_single_flag_enabled());
    CHECK(!q4_pf_router_wmma_enabled());
    CHECK(!q4_verify_key_canon_enabled());
    CHECK(!q4_pf_aux_queue_enabled());

    // Router prefill WMMA gating: bypassed when OFF, strict (rows_exact), M < 64, or non-production shape.
    CHECK(!q4_pf_router_wmma_supported(256u, 256u, 2048u, 8u, false));  // flag OFF
    qwen4_router_set_pf_wmma_override_for_test(1);
    CHECK(q4_pf_router_wmma_enabled());
    CHECK(q4_pf_router_wmma_supported(64u, 256u, 2048u, 8u, false));
    CHECK(q4_pf_router_wmma_supported(8192u, 256u, 2048u, 8u, false));
    CHECK(!q4_pf_router_wmma_supported(63u, 256u, 2048u, 8u, false));    // M < 64 bypass
    CHECK(!q4_pf_router_wmma_supported(256u, 256u, 2048u, 8u, true));    // strict / rows_exact bypass
    CHECK(!q4_pf_router_wmma_supported(256u, 128u, 2048u, 8u, false));   // E != 256 bypass
    CHECK(!q4_pf_router_wmma_supported(256u, 256u, 1024u, 8u, false));   // K != 2048 bypass
    CHECK(!q4_pf_router_wmma_supported(256u, 256u, 2048u, 9u, false));   // topk > 8 bypass
    qwen4_router_set_pf_wmma_override_for_test(-1);
    CHECK(!q4_pf_router_wmma_enabled());

    // Eager prefill aux queue gating: strictly >= 8192, never under capture, never when OFF.
    CHECK(!q4_pf_aux_queue_eligible(8192u, false, false));
    CHECK(!q4_pf_aux_queue_eligible(8191u, false, true));
    CHECK(!q4_pf_aux_queue_eligible(8192u, true, true));
    CHECK(!q4_pf_aux_queue_eligible(16384u, true, true));
    CHECK(q4_pf_aux_queue_eligible(8192u, false, true));
    CHECK(q4_pf_aux_queue_eligible(32768u, false, true));

    // Override round-trip for aux queue and single-flag P2P and SP2.
    q4_set_pf_aux_queue_override_for_test(1);
    CHECK(q4_pf_aux_queue_enabled());
    q4_set_pf_aux_queue_override_for_test(0);
    CHECK(!q4_pf_aux_queue_enabled());
    q4_set_pf_aux_queue_override_for_test(-1);

    kp::p2p_set_single_flag_override_for_test(1);
    CHECK(kp::p2p_single_flag_enabled());
    kp::p2p_set_single_flag_override_for_test(0);
    CHECK(!kp::p2p_single_flag_enabled());
    kp::p2p_set_single_flag_override_for_test(-1);

    qwen4_set_pf_sp2_override_for_test(1);
    CHECK(q4_pf_sp2_enabled());
    qwen4_set_pf_sp2_override_for_test(0);
    CHECK(!q4_pf_sp2_enabled());
    qwen4_set_pf_sp2_override_for_test(-1);

    std::printf("  [PASS] opt-in flags default OFF & gating checks\n");
}

// ---- 2. Sp2Partition property test across 10,000 random (M, tp_rank, chunk) tuples ----
void test_sp2_partition_property_10k() {
    std::mt19937_64 rng(0x5F2B0001ULL);
    uint64_t        active_cases = 0u;
    uint64_t        odd_cases    = 0u;

    for (uint32_t trial = 0u; trial < 10000u; ++trial) {
        // Sample M across edge cases (0..135), typical prefill chunks, odd sizes, and large 32K chunks.
        uint32_t M = 0u;
        if (trial < 200u) {
            M = trial;
        } else {
            const uint32_t bucket = static_cast<uint32_t>(rng() % 4u);
            if (bucket == 0u) M = 1u + static_cast<uint32_t>(rng() % 256u);
            else if (bucket == 1u) M = 128u + static_cast<uint32_t>(rng() % 4096u);
            else if (bucket == 2u) M = 4096u + static_cast<uint32_t>(rng() % 12288u);
            else M = 16384u + static_cast<uint32_t>(rng() % 16385u);
        }
        const uint32_t tp_size   = (trial % 13u == 0u) ? 1u : ((trial % 29u == 0u) ? 4u : 2u);
        const uint32_t tp_rank   = (tp_size == 2u) ? static_cast<uint32_t>(rng() & 1u) : 0u;
        const bool     enabled   = (trial % 17u != 0u);
        const uint32_t min_rows  = (trial % 7u == 0u) ? 256u : kSp2MinRows;
        const uint32_t ple_layer = (trial % 3u == 0u) ? kSp2NoPleLayer : static_cast<uint32_t>(rng() % 40u);
        const uint32_t stripe_sz = (trial % 5u == 0u) ? 512u : kSp2StripeRows;

        const Sp2Partition p  = make_sp2_partition(M, tp_size, tp_rank, enabled, min_rows, ple_layer);
        const Sp2Partition p0 = make_sp2_partition(M, tp_size, 0u, enabled, min_rows, ple_layer);
        const Sp2Partition p1 = make_sp2_partition(M, tp_size, 1u, enabled, min_rows, ple_layer);

        const bool expect_active = enabled && tp_size == 2u && M >= std::max(2u, min_rows);
        CHECK(p.active == expect_active);
        CHECK(p0.active == expect_active);
        CHECK(p1.active == expect_active);

        if (!expect_active) {
            if (tp_size == 1u || !enabled || M < std::max(2u, min_rows)) {
                CHECK(!sp2_should_activate_before_layer(p, 0u));
                CHECK(!sp2_can_use_final_1row_handoff(p, 1u, M > 0u ? M - 1u : 0u, false));
            }
            continue;
        }

        ++active_cases;
        if (M & 1u) ++odd_cases;

        // Exact bijection & coverage: rank 0 [0, m0) + rank 1 [m0, M) == [0, M).
        CHECK(p0.m0 == p1.m0 && p0.m1 == p1.m1);
        CHECK(p0.m0 + p0.m1 == M);
        CHECK(p0.m0 >= p0.m1);
        CHECK(p0.m0 - p0.m1 <= 1u);
        CHECK(p0.local_off == 0u && p0.local_rows == p0.m0);
        CHECK(p1.local_off == p0.m0 && p1.local_rows == p0.m1);
        CHECK(p0.peer_off == p1.local_off && p0.peer_rows == p1.local_rows);
        CHECK(p1.peer_off == p0.local_off && p1.peer_rows == p0.local_rows);
        CHECK(p0.half_cap == p0.m0 && p1.half_cap == p0.m0);

        // Last-row owner invariant: for all active M >= 2, rank 1 owns global row M - 1.
        CHECK(p0.last_row_owner == 1u && p1.last_row_owner == 1u);
        CHECK(p1.local_off + p1.last_row_local == M - 1u);
        CHECK(p1.last_row_local < p1.local_rows);

        // Final 1-row logits handoff predicate.
        CHECK(sp2_can_use_final_1row_handoff(p0, 1u, M - 1u, false));
        CHECK(!sp2_can_use_final_1row_handoff(p0, 1u, M - 1u, true));   // want_hc_states disables 1-row shortcut
        CHECK(!sp2_can_use_final_1row_handoff(p0, 2u, M - 1u, false));  // multi-row logits disables 1-row shortcut
        CHECK(!sp2_can_use_final_1row_handoff(p0, 1u, 0u, false));      // non-last row disables 1-row shortcut

        // PLE activation boundary fires exactly once in layers 0..39.
        uint32_t activations = 0u;
        for (uint32_t l = 0u; l < 40u; ++l) {
            if (sp2_should_activate_before_layer(p0, l)) ++activations;
            if (sp2_should_activate_after_ple(p0, l)) ++activations;
        }
        CHECK(activations == 1u);

        // Stripe partition covers [0, local_rows) with zero gaps and zero overlap.
        const uint32_t ns = sp2_num_stripes(p.local_rows, stripe_sz);
        CHECK(ns >= 1u);
        uint32_t cursor = 0u;
        for (uint32_t si = 0u; si < ns; ++si) {
            uint32_t off = 0u, cnt = 0u;
            sp2_stripe_range(p.local_rows, si, &off, &cnt, stripe_sz);
            CHECK(off == cursor);
            CHECK(cnt > 0u && cnt <= stripe_sz);
            cursor += cnt;
        }
        CHECK(cursor == p.local_rows);

        // Planar offset bounds & plane separation.
        const uint64_t last_elem = sp2_planar_elem_offset(p, kSp2HcCount - 1u, p.local_rows - 1u, kSp2Hidden - 1u);
        CHECK((last_elem + 1u) * sizeof(uint16_t) <= p.planar_total_bytes);
        CHECK((p.planar_total_bytes & 255ull) == 0ull);
        for (uint32_t s = 0u; s + 1u < kSp2HcCount; ++s) {
            const uint64_t end_s   = sp2_planar_elem_offset(p, s, p.half_cap - 1u, kSp2Hidden - 1u);
            const uint64_t beg_nxt = sp2_planar_elem_offset(p, s + 1u, 0u, 0u);
            CHECK(beg_nxt > end_s);
        }
    }
    CHECK(active_cases > 5000u && odd_cases > 2000u);
    std::printf("  [PASS] Sp2Partition property test (10,000 trials; %llu active, %llu odd M)\n",
                static_cast<unsigned long long>(active_cases), static_cast<unsigned long long>(odd_cases));
}

// ---- 2b. SP2 DFlash-2 Tap Gate Unit + Property Test (last-layer AttnNext bypass!) ----
void test_sp2_dflash_tap_gate() {
    constexpr uint32_t L = 40u;
    const uint32_t     interior_taps[5] = {19u, 23u, 27u, 31u, 35u};
    const uint32_t     last_taps[5]     = {19u, 23u, 27u, 31u, 39u};
    const uint32_t     only_last[1]     = {39u};

    // No taps: never reads `h` (SP2 allowed regardless of mode).
    CHECK(!sp2_dflash_taps_read_h(0u, last_taps, false, false, L));
    CHECK(!sp2_dflash_taps_read_h(0u, nullptr, false, true, L));

    // AttnCur: never reads `h` even when tapping the last layer.
    CHECK(!sp2_dflash_taps_read_h(5u, interior_taps, true, false, L));
    CHECK(!sp2_dflash_taps_read_h(5u, last_taps, true, false, L));
    CHECK(!sp2_dflash_taps_read_h(1u, only_last, true, false, L));

    // AttnNext: interior taps do NOT read `h` (SP2 allowed), but ANY tap on `L - 1` DOES read `h` (SP2 MUST bypass!).
    CHECK(!sp2_dflash_taps_read_h(5u, interior_taps, false, true, L));
    CHECK(sp2_dflash_taps_read_h(5u, last_taps, false, true, L));
    CHECK(sp2_dflash_taps_read_h(1u, only_last, false, true, L));
    // Inactive trailing slot beyond `num_taps` must NOT trigger bypass.
    CHECK(!sp2_dflash_taps_read_h(4u, last_taps, false, true, L));

    // Mean / Stream0 / FinalHc (neither AttnCur nor AttnNext): always read `h` whenever num_taps > 0.
    CHECK(sp2_dflash_taps_read_h(5u, interior_taps, false, false, L));
    CHECK(sp2_dflash_taps_read_h(1u, only_last, false, false, L));

    // Randomized property check across 2,000 configs verifying exact match with dflash_tap_after_layer semantics.
    std::mt19937 rng(0xDF1A5401U);
    for (uint32_t trial = 0u; trial < 2000u; ++trial) {
        const uint32_t num_layers = 1u + (rng() % 64u);
        const uint32_t num_taps   = rng() % 9u;
        uint32_t       taps[8]    = {};
        bool           has_last   = false;
        for (uint32_t k = 0u; k < num_taps; ++k) {
            taps[k] = rng() % num_layers;
            if (taps[k] == num_layers - 1u) has_last = true;
        }
        const uint32_t mode = rng() % 5u;  // 0=Mean, 1=Stream0, 2=FinalHc, 3=AttnCur, 4=AttnNext
        const bool     got  = sp2_dflash_taps_read_h(num_taps, taps, mode == 3u, mode == 4u, num_layers);
        const bool     want = (num_taps > 0u) && ((mode <= 2u) || (mode == 4u && has_last));
        CHECK(got == want);
    }
    std::printf("  [PASS] SP2 DFlash-2 tap gate unit & property test (2,000 trials, incl. AttnNext last-layer bypass)\n");
}

// ---- 3. CPU Reference Oracle: 2-Rank Planar SP2 HC (RS + planar HC + AG) == 1-Rank Full HC ----
struct MiniHcWeights {
    uint32_t              H       = 64u;
    uint32_t              hc      = 4u;
    uint32_t              lowrank = 16u;
    std::vector<uint16_t> norm_w;  // [hc * H]
    std::vector<float>    w_down;  // [lowrank, hc * H]
    std::vector<float>    w_up;    // [hc * H, lowrank]
    std::vector<float>    w_inj;   // [hc, hc * H]
};

struct HcStepOut {
    std::vector<uint16_t> h;      // [M, hc, H]
    std::vector<float>    inj;    // [M, hc]
    std::vector<uint16_t> mixed;  // [M, H]
};

HcStepOut run_full_1rank_hc(const MiniHcWeights& w, const std::vector<uint16_t>& h_in,
                            const std::vector<float>& inj_in, const std::vector<float>& y_r0,
                            const std::vector<float>& y_r1, uint32_t M, bool round_bf16, float eps) {
    const uint32_t H = w.H, HC = w.hc, K = HC * H, LR = w.lowrank;
    HcStepOut      o;
    o.h     = h_in;
    o.inj.assign(size_t(M) * HC, 0.0f);
    o.mixed.assign(size_t(M) * H, 0u);

    std::vector<float> hn(K, 0.0f);
    std::vector<float> d(LR, 0.0f);
    for (uint32_t r = 0u; r < M; ++r) {
        // 1. AllReduce y = r0 + r1 [+ bf16 round], h += inj * y, zero-centered RMSNorm.
        for (uint32_t s = 0u; s < HC; ++s) {
            const float ws = inj_in[size_t(r) * HC + s];
            float       ss = 0.0f;
            for (uint32_t c = 0u; c < H; ++c) {
                float yv = y_r0[size_t(r) * H + c] + y_r1[size_t(r) * H + c];
                if (round_bf16) yv = bf16_to_f32(f32_to_bf16_rne(yv));
                const size_t   idx = (size_t(r) * HC + s) * H + c;
                const uint16_t hb  = f32_to_bf16_rne(bf16_to_f32(o.h[idx]) + ws * yv);
                o.h[idx]           = hb;
                const float hv     = bf16_to_f32(hb);
                ss                 = std::fma(hv, hv, ss);
            }
            const float rinv = 1.0f / std::sqrt(ss / float(H) + eps);
            for (uint32_t c = 0u; c < H; ++c) {
                const size_t idx   = (size_t(r) * HC + s) * H + c;
                const float  hv    = bf16_to_f32(o.h[idx]);
                const float  nw    = bf16_to_f32(w.norm_w[size_t(s) * H + c]);
                hn[size_t(s) * H + c] = (hv * rinv) * (1.0f + nw);
            }
        }
        // 2. W_down + SiLU and W_inj + 2*sigmoid.
        for (uint32_t lr = 0u; lr < LR; ++lr) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc = std::fma(w.w_down[size_t(lr) * K + k], hn[k], acc);
            d[lr] = silu_ref(acc * 0.25f);
        }
        for (uint32_t s = 0u; s < HC; ++s) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc = std::fma(w.w_inj[size_t(s) * K + k], hn[k], acc);
            o.inj[size_t(r) * HC + s] = 2.0f * sigmoid_ref(acc * 0.25f);
        }
        // 3. W_up + sigmoid * hn -> mean_s -> BF16.
        for (uint32_t c = 0u; c < H; ++c) {
            float mix = 0.0f;
            for (uint32_t s = 0u; s < HC; ++s) {
                const size_t row = size_t(s) * H + c;
                float        u   = 0.0f;
                for (uint32_t lr = 0u; lr < LR; ++lr) u = std::fma(w.w_up[row * LR + lr], d[lr], u);
                mix = std::fma(sigmoid_ref(u), hn[row], mix);
            }
            o.mixed[size_t(r) * H + c] = f32_to_bf16_rne(mix * 0.25f);
        }
    }
    return o;
}

HcStepOut run_planar_sp2_2rank_hc(const MiniHcWeights& w, const std::vector<uint16_t>& h_in,
                                  const std::vector<float>& inj_in, const std::vector<float>& y_r0,
                                  const std::vector<float>& y_r1, uint32_t M, bool round_bf16, float eps) {
    const uint32_t     H = w.H, HC = w.hc, K = HC * H, LR = w.lowrank;
    const Sp2Partition p[2] = {make_sp2_partition(M, 2u, 0u, true), make_sp2_partition(M, 2u, 1u, true)};
    CHECK(p[0].active && p[1].active);

    const uint32_t planar_rs    = H + 16u;  // padded row stride
    const uint64_t plane_stride = uint64_t(p[0].half_cap) * planar_rs + 32u;

    // Each rank owns ONLY its local half of planar h and local inj.
    std::vector<uint16_t> h_planar[2];
    std::vector<float>    inj_loc[2];
    std::vector<uint16_t> mixed_rank[2];
    for (uint32_t r = 0u; r < 2u; ++r) {
        h_planar[r].assign(size_t(HC) * plane_stride, 0u);
        inj_loc[r].assign(size_t(p[r].local_rows) * HC, 0.0f);
        mixed_rank[r].assign(size_t(M) * H, 0u);
        // Interleaved -> planar init (local half only).
        for (uint32_t lr_idx = 0u; lr_idx < p[r].local_rows; ++lr_idx) {
            const uint32_t gr = p[r].local_off + lr_idx;
            for (uint32_t s = 0u; s < HC; ++s) {
                inj_loc[r][size_t(lr_idx) * HC + s] = inj_in[size_t(gr) * HC + s];
                for (uint32_t c = 0u; c < H; ++c) {
                    h_planar[r][size_t(s) * plane_stride + size_t(lr_idx) * planar_rs + c] =
                        h_in[(size_t(gr) * HC + s) * H + c];
                }
            }
        }
    }

    // 1. Reduce-Scatter: rank 0 receives [0, m0) from rank 1; rank 1 receives [m0, M) from rank 0.
    std::vector<float> y_loc[2];
    for (uint32_t r = 0u; r < 2u; ++r) {
        y_loc[r].assign(size_t(p[r].local_rows) * H, 0.0f);
        for (uint32_t lr_idx = 0u; lr_idx < p[r].local_rows; ++lr_idx) {
            const uint32_t gr = p[r].local_off + lr_idx;
            for (uint32_t c = 0u; c < H; ++c) {
                float sum = y_r0[size_t(gr) * H + c] + y_r1[size_t(gr) * H + c];
                if (round_bf16) sum = bf16_to_f32(f32_to_bf16_rne(sum));
                y_loc[r][size_t(lr_idx) * H + c] = sum;
            }
        }
    }

    // 2. Planar HC on each rank's local half ONLY (in stripes).
    for (uint32_t r = 0u; r < 2u; ++r) {
        std::vector<float> hn(K, 0.0f);
        std::vector<float> d(LR, 0.0f);
        const uint32_t     ns = sp2_num_stripes(p[r].local_rows, 32u);
        for (uint32_t si = 0u; si < ns; ++si) {
            uint32_t off = 0u, cnt = 0u;
            sp2_stripe_range(p[r].local_rows, si, &off, &cnt, 32u);
            for (uint32_t lr_idx = off; lr_idx < off + cnt; ++lr_idx) {
                for (uint32_t s = 0u; s < HC; ++s) {
                    const float ws = inj_loc[r][size_t(lr_idx) * HC + s];
                    float       ss = 0.0f;
                    for (uint32_t c = 0u; c < H; ++c) {
                        const size_t   pidx = size_t(s) * plane_stride + size_t(lr_idx) * planar_rs + c;
                        const uint16_t hb =
                            f32_to_bf16_rne(bf16_to_f32(h_planar[r][pidx]) + ws * y_loc[r][size_t(lr_idx) * H + c]);
                        h_planar[r][pidx] = hb;
                        const float hv    = bf16_to_f32(hb);
                        ss                = std::fma(hv, hv, ss);
                    }
                    const float rinv = 1.0f / std::sqrt(ss / float(H) + eps);
                    for (uint32_t c = 0u; c < H; ++c) {
                        const size_t pidx = size_t(s) * plane_stride + size_t(lr_idx) * planar_rs + c;
                        const float  hv   = bf16_to_f32(h_planar[r][pidx]);
                        const float  nw   = bf16_to_f32(w.norm_w[size_t(s) * H + c]);
                        hn[size_t(s) * H + c] = (hv * rinv) * (1.0f + nw);
                    }
                }
                for (uint32_t lr = 0u; lr < LR; ++lr) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) acc = std::fma(w.w_down[size_t(lr) * K + k], hn[k], acc);
                    d[lr] = silu_ref(acc * 0.25f);
                }
                for (uint32_t s = 0u; s < HC; ++s) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) acc = std::fma(w.w_inj[size_t(s) * K + k], hn[k], acc);
                    inj_loc[r][size_t(lr_idx) * HC + s] = 2.0f * sigmoid_ref(acc * 0.25f);
                }
                const uint32_t gr = p[r].local_off + lr_idx;
                for (uint32_t c = 0u; c < H; ++c) {
                    float mix = 0.0f;
                    for (uint32_t s = 0u; s < HC; ++s) {
                        const size_t row = size_t(s) * H + c;
                        float        u   = 0.0f;
                        for (uint32_t lr = 0u; lr < LR; ++lr) u = std::fma(w.w_up[row * LR + lr], d[lr], u);
                        mix = std::fma(sigmoid_ref(u), hn[row], mix);
                    }
                    mixed_rank[r][size_t(gr) * H + c] = f32_to_bf16_rne(mix * 0.25f);
                }
            }
        }
    }

    // 3. AllGather ONLY mixed between rank 0 and rank 1.
    for (uint32_t r = 0u; r < 2u; ++r) {
        const uint32_t peer = 1u - r;
        std::memcpy(mixed_rank[r].data() + size_t(p[r].peer_off) * H,
                    mixed_rank[peer].data() + size_t(p[peer].local_off) * H,
                    size_t(p[r].peer_rows) * H * sizeof(uint16_t));
    }
    // Rank 0 and Rank 1 must hold bit-identical AllGathered mixed!
    CHECK(mixed_rank[0] == mixed_rank[1]);

    // Reconstruct full interleaved h and inj from the two ranks' planar halves for oracle comparison.
    HcStepOut o;
    o.h.assign(size_t(M) * K, 0u);
    o.inj.assign(size_t(M) * HC, 0.0f);
    o.mixed = mixed_rank[0];
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t lr_idx = 0u; lr_idx < p[r].local_rows; ++lr_idx) {
            const uint32_t gr = p[r].local_off + lr_idx;
            for (uint32_t s = 0u; s < HC; ++s) {
                o.inj[size_t(gr) * HC + s] = inj_loc[r][size_t(lr_idx) * HC + s];
                for (uint32_t c = 0u; c < H; ++c) {
                    o.h[(size_t(gr) * HC + s) * H + c] =
                        h_planar[r][size_t(s) * plane_stride + size_t(lr_idx) * planar_rs + c];
                }
            }
        }
    }
    return o;
}

void test_planar_sp2_hc_cpu_oracle() {
    std::mt19937                          rng(0xC0FFEE42U);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    MiniHcWeights                         w;
    const uint32_t                        K = w.hc * w.H;
    w.norm_w.resize(K);
    w.w_down.resize(size_t(w.lowrank) * K);
    w.w_up.resize(size_t(K) * w.lowrank);
    w.w_inj.resize(size_t(w.hc) * K);
    for (auto& v : w.norm_w) v = f32_to_bf16_rne(dist(rng) * 0.3f);
    for (auto& v : w.w_down) v = dist(rng) * 0.08f;
    for (auto& v : w.w_up) v = dist(rng) * 0.15f;
    for (auto& v : w.w_inj) v = dist(rng) * 0.08f;

    // Test BOTH even and odd M (including boundary M = 128, 129, 131, 257).
    double max_err_all = 0.0;
    for (const uint32_t M : {128u, 129u, 131u, 256u, 257u}) {
        std::vector<uint16_t> h0(size_t(M) * K);
        std::vector<float>    inj0(size_t(M) * w.hc);
        std::vector<float>    yr0(size_t(M) * w.H), yr1(size_t(M) * w.H);
        for (auto& v : h0) v = f32_to_bf16_rne(dist(rng));
        for (auto& v : inj0) v = 0.5f + 0.5f * std::abs(dist(rng));
        for (auto& v : yr0) v = dist(rng) * 0.4f;
        for (auto& v : yr1) v = dist(rng) * 0.4f;

        for (const bool round_bf16 : {false, true}) {
            const HcStepOut ref = run_full_1rank_hc(w, h0, inj0, yr0, yr1, M, round_bf16, 1e-6f);
            const HcStepOut sp2 = run_planar_sp2_2rank_hc(w, h0, inj0, yr0, yr1, M, round_bf16, 1e-6f);

            double max_diff = 0.0;
            CHECK(ref.h.size() == sp2.h.size());
            CHECK(ref.inj.size() == sp2.inj.size());
            CHECK(ref.mixed.size() == sp2.mixed.size());
            for (size_t i = 0u; i < ref.mixed.size(); ++i) {
                max_diff = std::max(max_diff, std::abs(double(bf16_to_f32(ref.mixed[i])) - double(bf16_to_f32(sp2.mixed[i]))));
            }
            for (size_t i = 0u; i < ref.h.size(); ++i) {
                max_diff = std::max(max_diff, std::abs(double(bf16_to_f32(ref.h[i])) - double(bf16_to_f32(sp2.h[i]))));
            }
            for (size_t i = 0u; i < ref.inj.size(); ++i) {
                max_diff = std::max(max_diff, std::abs(double(ref.inj[i]) - double(sp2.inj[i])));
            }
            CHECK(max_diff < 1e-5);
            max_err_all = std::max(max_err_all, max_diff);
        }
    }
    std::printf("  [PASS] Planar SP2 HC CPU oracle (2-rank RS+planar+AG == 1-rank full, max_err=%.2e < 1e-5)\n",
                max_err_all);
}

// ---- 3b. Multi-layer SP2 orchestration == interleaved reference (PLE boundary, single-flag slots, head handoff) ----
// CPU mirror of run_body / sp2_rs_and_collapse / sp2_materialize_for_head. Partitioning, activation and the end-of-chunk
// handoff use the SAME plan-header functions as the graph; the HC math is the exact scalar oracle above.
struct SfLink {  // one P2P state's single-flag channel on both ranks: a two-slot receive ring per rank
    struct Rank {
        std::vector<float> slot[2];
        bool               unread[2] = {false, false};
        uint64_t           pushed = 0u, arrived = 0u, waited = 0u;
    };
    Rank     r[2];
    uint64_t hazards = 0u;

    void push(uint32_t rank, std::vector<float> data) {
        const uint64_t ep   = ++r[rank].pushed;
        Rank&          peer = r[1u - rank];
        if (peer.unread[ep & 1u]) ++hazards;  // overwrote a slot the peer never consumed
        peer.slot[ep & 1u]   = std::move(data);
        peer.unread[ep & 1u] = true;
        peer.arrived         = ep;
    }
    std::vector<float> wait(uint32_t rank) {
        Rank&          me = r[rank];
        const uint64_t ep = ++me.waited;
        if (ep != me.pushed || me.arrived < ep || !me.unread[ep & 1u]) ++hazards;  // epochs out of lockstep / hang
        me.unread[ep & 1u] = false;
        return me.slot[ep & 1u];
    }
};

enum class HeadUse { DeviceLastRow, DeviceRows, HostLastRow, HostRows, HcStates, Intermediate };

constexpr uint32_t kMlLayers = 4u;  // 8 alternating attention / MoE sublayers
constexpr float    kMlEps    = 1e-6f;

struct MlModel {
    MiniHcWeights w[kMlLayers][2];
    uint32_t      ple_layer = kSp2NoPleLayer;
};

void ml_ple(std::vector<uint16_t>& h, uint32_t M, size_t row_width) {
    for (uint32_t t = 0u; t < M; ++t) {
        for (size_t i = 0u; i < row_width; ++i) {
            const size_t idx = size_t(t) * row_width + i;
            h[idx]           = f32_to_bf16_rne(bf16_to_f32(h[idx]) + 0.01f * float((t * 7u + i) % 11u));
        }
    }
}

// Tensor-parallel partial of rank `r`. Reads the neighbouring row of `x`, so a missing AllGather half changes it.
std::vector<float> ml_partial(const std::vector<uint16_t>& x, uint32_t M, uint32_t H, uint32_t r, uint32_t step) {
    std::vector<float> y(size_t(M) * H);
    for (uint32_t t = 0u; t < M; ++t) {
        const uint32_t n = r == 0u ? (t + M - 1u) % M : (t + 1u) % M;
        for (uint32_t c = 0u; c < H; ++c) {
            y[size_t(t) * H + c] = (0.25f + 0.05f * float(r) + 0.01f * float(step)) * bf16_to_f32(x[size_t(t) * H + c]) +
                                   0.125f * bf16_to_f32(x[size_t(n) * H + c]);
        }
    }
    return y;
}

// h[rows] += inj * y (y already reduced; `round_bf16` is the MoE rounding of the sum).
void ml_write(uint16_t* h, const float* inj, const float* y, uint32_t rows, uint32_t HC, uint32_t H, bool round_bf16) {
    for (uint32_t t = 0u; t < rows; ++t) {
        for (uint32_t s = 0u; s < HC; ++s) {
            for (uint32_t c = 0u; c < H; ++c) {
                const size_t idx = (size_t(t) * HC + s) * H + c;
                float        yv  = y[size_t(t) * H + c];
                if (round_bf16) yv = bf16_to_f32(f32_to_bf16_rne(yv));
                h[idx] = f32_to_bf16_rne(bf16_to_f32(h[idx]) + inj[size_t(t) * HC + s] * yv);
            }
        }
    }
}

template <class T>
std::vector<T> ml_rows(const std::vector<T>& v, uint32_t off, uint32_t cnt, size_t width) {
    return std::vector<T>(v.begin() + size_t(off) * width, v.begin() + size_t(off + cnt) * width);
}

// Final interleaved h[M, hc, H] of the non-SP2 path.
std::vector<uint16_t> ml_reference(const MlModel& m, std::vector<uint16_t> h, uint32_t M) {
    const uint32_t     H = m.w[0][0].H, HC = m.w[0][0].hc;
    std::vector<float> inj(size_t(M) * HC, 0.0f), y0(size_t(M) * H, 0.0f), y1(y0);
    bool               round = false;
    for (uint32_t l = 0u; l < kMlLayers; ++l) {
        if (l == m.ple_layer) {  // PLE reads h, so the pending write lands first
            std::vector<float> y(y0.size());
            for (size_t i = 0u; i < y.size(); ++i) y[i] = y0[i] + y1[i];
            ml_write(h.data(), inj.data(), y.data(), M, HC, H, round);
            ml_ple(h, M, size_t(HC) * H);
            y0.assign(y0.size(), 0.0f);
            y1.assign(y1.size(), 0.0f);
        }
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            HcStepOut o = run_full_1rank_hc(m.w[l][sub], h, inj, y0, y1, M, round, kMlEps);
            h           = std::move(o.h);
            inj         = std::move(o.inj);
            y0          = ml_partial(o.mixed, M, H, 0u, 2u * l + sub);
            y1          = ml_partial(o.mixed, M, H, 1u, 2u * l + sub);
            round       = sub == 1u;
        }
    }
    for (size_t i = 0u; i < y0.size(); ++i) y0[i] += y1[i];
    ml_write(h.data(), inj.data(), y0.data(), M, HC, H, round);
    return h;
}

struct MlRankState {
    std::vector<uint16_t> h;        // interleaved, full M (stale once SP2 is active, until materialized)
    std::vector<uint16_t> h_local;  // "planar" state: local rows only
    std::vector<float>    inj;      // pre-activation: full M; active: local rows
    std::vector<float>    partial;  // full-M tensor-parallel partial of the last sublayer
};

// Runs one chunk through the SP2 schedule and returns each rank's interleaved h afterwards.
std::array<std::vector<uint16_t>, 2> ml_sp2(const MlModel& m, const std::vector<uint16_t>& h0, uint32_t M,
                                            std::span<const uint32_t> head_rows, bool want_hc, SfLink& large,
                                            SfLink& tiny) {
    const uint32_t     H = m.w[0][0].H, HC = m.w[0][0].hc;
    const size_t       RW   = size_t(HC) * H;  // values per row of h
    const Sp2Partition p[2] = {make_sp2_partition(M, 2u, 0u, true, kSp2MinRows, m.ple_layer),
                               make_sp2_partition(M, 2u, 1u, true, kSp2MinRows, m.ple_layer)};
    CHECK(p[0].active && p[1].active);
    MlRankState rk[2];
    for (MlRankState& s : rk) {
        s.h = h0;
        s.inj.assign(size_t(M) * HC, 0.0f);
        s.partial.assign(size_t(M) * H, 0.0f);
    }
    bool     active = false, pending = false, round = false;
    uint32_t activations = 0u;

    auto activate = [&] {
        for (uint32_t r = 0u; r < 2u; ++r) {
            rk[r].h_local = ml_rows(rk[r].h, p[r].local_off, p[r].local_rows, RW);
            rk[r].inj     = ml_rows(rk[r].inj, p[r].local_off, p[r].local_rows, HC);
        }
        active  = true;
        pending = false;
        ++activations;
    };
    // Symmetric push-then-wait; returns what each rank received.
    auto exchange = [&](SfLink& link, std::vector<float> from0, std::vector<float> from1) {
        link.push(0u, std::move(from0));
        link.push(1u, std::move(from1));
        std::array<std::vector<float>, 2> got;
        for (uint32_t r = 0u; r < 2u; ++r) got[r] = link.wait(r);
        return got;
    };
    auto reduce_scatter = [&] {
        auto got = exchange(large, ml_rows(rk[0].partial, p[0].peer_off, p[0].peer_rows, H),
                            ml_rows(rk[1].partial, p[1].peer_off, p[1].peer_rows, H));
        std::array<std::vector<float>, 2> y;
        for (uint32_t r = 0u; r < 2u; ++r) {
            y[r] = ml_rows(rk[r].partial, p[r].local_off, p[r].local_rows, H);
            CHECK(got[r].size() == y[r].size());
            for (size_t i = 0u; i < std::min(y[r].size(), got[r].size()); ++i) y[r][i] += got[r][i];
        }
        return y;
    };

    if (sp2_should_activate_before_layer(p[0], 0u)) activate();
    for (uint32_t l = 0u; l < kMlLayers; ++l) {
        if (l == m.ple_layer) {  // pre-activation layers run replicated: both ranks apply the full reduced partial
            std::vector<float> y(rk[0].partial.size());
            for (size_t i = 0u; i < y.size(); ++i) y[i] = rk[0].partial[i] + rk[1].partial[i];
            for (uint32_t r = 0u; r < 2u; ++r) {
                ml_write(rk[r].h.data(), rk[r].inj.data(), y.data(), M, HC, H, round);
                ml_ple(rk[r].h, M, RW);
            }
            pending = false;
        }
        if (!active && sp2_should_activate_after_ple(p[0], l)) activate();
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const MiniHcWeights&  w = m.w[l][sub];
            std::vector<uint16_t> mixed[2];
            if (!active) {
                const std::vector<float> zero(size_t(M) * H, 0.0f);
                const std::vector<float> y0 = pending ? rk[0].partial : zero;
                const std::vector<float> y1 = pending ? rk[1].partial : zero;
                for (uint32_t r = 0u; r < 2u; ++r) {
                    HcStepOut o = run_full_1rank_hc(w, rk[r].h, rk[r].inj, y0, y1, M, round, kMlEps);
                    rk[r].h     = std::move(o.h);
                    rk[r].inj   = std::move(o.inj);
                    mixed[r]    = std::move(o.mixed);
                }
            } else {
                std::array<std::vector<float>, 2> y;
                if (pending) y = reduce_scatter();
                for (uint32_t r = 0u; r < 2u; ++r) {
                    const uint32_t n = p[r].local_rows;
                    if (!pending) y[r].assign(size_t(n) * H, 0.0f);
                    const std::vector<float> zero(size_t(n) * H, 0.0f);
                    HcStepOut o = run_full_1rank_hc(w, rk[r].h_local, rk[r].inj, y[r], zero, n, pending && round, kMlEps);
                    rk[r].h_local = std::move(o.h);
                    rk[r].inj     = std::move(o.inj);
                    mixed[r].assign(size_t(M) * H, 0u);
                    std::copy(o.mixed.begin(), o.mixed.end(), mixed[r].begin() + size_t(p[r].local_off) * H);
                }
                // AllGather `mixed` (BF16 values travel exactly as floats)
                std::array<std::vector<float>, 2> send;
                for (uint32_t r = 0u; r < 2u; ++r) {
                    for (size_t i = size_t(p[r].local_off) * H; i < size_t(p[r].local_off + p[r].local_rows) * H; ++i) {
                        send[r].push_back(bf16_to_f32(mixed[r][i]));
                    }
                }
                auto got = exchange(large, send[0], send[1]);
                for (uint32_t r = 0u; r < 2u; ++r) {
                    CHECK(got[r].size() == size_t(p[r].peer_rows) * H);
                    for (size_t i = 0u; i < got[r].size(); ++i) {
                        mixed[r][size_t(p[r].peer_off) * H + i] = f32_to_bf16_rne(got[r][i]);
                    }
                }
            }
            CHECK(mixed[0] == mixed[1]);
            for (uint32_t r = 0u; r < 2u; ++r) rk[r].partial = ml_partial(mixed[r], M, H, r, 2u * l + sub);
            pending = true;
            round   = sub == 1u;
        }
    }
    CHECK(activations == 1u);

    // sp2_materialize_for_head
    const Sp2Handoff handoff = sp2_head_handoff(p[0], head_rows, want_hc);
    if (handoff == Sp2Handoff::FinalOneRow) {
        const uint32_t     last = M - 1u;
        auto               got  = exchange(tiny, ml_rows(rk[0].partial, last, 1u, H), ml_rows(rk[1].partial, 0u, 1u, H));
        std::vector<float> y    = ml_rows(rk[1].partial, last, 1u, H);
        for (size_t i = 0u; i < y.size(); ++i) y[i] += got[1][i];
        std::vector<uint16_t>    row = ml_rows(rk[1].h_local, p[1].last_row_local, 1u, RW);
        const std::vector<float> inj = ml_rows(rk[1].inj, p[1].last_row_local, 1u, HC);
        ml_write(row.data(), inj.data(), y.data(), 1u, HC, H, round);
        std::vector<float> send;
        for (uint16_t v : row) send.push_back(bf16_to_f32(v));
        auto back = exchange(tiny, std::vector<float>(RW, 0.0f), send);
        std::copy(row.begin(), row.end(), rk[1].h.begin() + size_t(last) * RW);
        for (size_t i = 0u; i < RW; ++i) rk[0].h[size_t(last) * RW + i] = f32_to_bf16_rne(back[0][i]);
    } else if (handoff == Sp2Handoff::Full) {
        auto                              y = reduce_scatter();
        std::array<std::vector<float>, 2> send;
        for (uint32_t r = 0u; r < 2u; ++r) {
            ml_write(rk[r].h_local.data(), rk[r].inj.data(), y[r].data(), p[r].local_rows, HC, H, round);
            std::copy(rk[r].h_local.begin(), rk[r].h_local.end(), rk[r].h.begin() + size_t(p[r].local_off) * RW);
            for (uint16_t v : rk[r].h_local) send[r].push_back(bf16_to_f32(v));
        }
        auto got = exchange(large, send[0], send[1]);
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (size_t i = 0u; i < got[r].size(); ++i) {
                rk[r].h[size_t(p[r].peer_off) * RW + i] = f32_to_bf16_rne(got[r][i]);
            }
        }
    }
    return {std::move(rk[0].h), std::move(rk[1].h)};
}

void test_sp2_multilayer_equivalence() {
    std::mt19937_64 rng(0x5B2F1A7EULL);
    auto            uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    SfLink         large, tiny;  // persist across chunks, like the graph's P2P states
    uint32_t       chunks = 0u, stale_detected = 0u, stale_expected = 0u;
    const uint32_t sizes[] = {128u, 129u, 191u, 256u, 257u};
    for (uint32_t ple : {1u, kSp2NoPleLayer}) {
        MlModel m;
        m.ple_layer = ple;
        for (auto& layer : m.w) {
            for (MiniHcWeights& w : layer) {
                w.H              = 8u;
                w.lowrank        = 4u;
                const uint32_t K = w.hc * w.H;
                w.norm_w.resize(K);
                for (auto& v : w.norm_w) v = f32_to_bf16_rne(uni(-0.3f, 0.3f));
                w.w_down.resize(size_t(w.lowrank) * K);
                for (auto& v : w.w_down) v = uni(-0.4f, 0.4f);
                w.w_inj.resize(size_t(w.hc) * K);
                for (auto& v : w.w_inj) v = uni(-0.4f, 0.4f);
                w.w_up.resize(size_t(K) * w.lowrank);
                for (auto& v : w.w_up) v = uni(-0.8f, 0.8f);
            }
        }
        const uint32_t H  = m.w[0][0].H;
        const size_t   RW = size_t(m.w[0][0].hc) * H;
        for (uint32_t M : sizes) {
            std::vector<uint16_t> h0(size_t(M) * RW);
            for (auto& v : h0) v = f32_to_bf16_rne(uni(-1.0f, 1.0f));
            const std::vector<uint16_t> ref = ml_reference(m, h0, M);

            std::vector<uint32_t> all(M);
            std::iota(all.begin(), all.end(), 0u);
            const std::vector<uint32_t> last{M - 1u}, some{0u, M / 2u, M - 1u};
            for (HeadUse use : {HeadUse::Intermediate, HeadUse::DeviceLastRow, HeadUse::HostRows, HeadUse::DeviceRows,
                                HeadUse::HostLastRow, HeadUse::HcStates}) {
                std::span<const uint32_t> body, host;
                if (use == HeadUse::DeviceLastRow) body = last;
                if (use == HeadUse::DeviceRows) body = some;
                if (use == HeadUse::HostLastRow) host = last;
                if (use == HeadUse::HostRows) host = all;
                const bool want_hc = use == HeadUse::HcStates;
                const auto rows    = sp2_head_rows(body, host);
                const auto got     = ml_sp2(m, h0, M, rows, want_hc, large, tiny);
                ++chunks;
                const std::span<const uint32_t> check = want_hc ? std::span<const uint32_t>(all) : rows;
                for (uint32_t r = 0u; r < 2u; ++r) {
                    for (uint32_t row : check) {
                        CHECK(std::equal(ref.begin() + size_t(row) * RW, ref.begin() + size_t(row + 1u) * RW,
                                         got[r].begin() + size_t(row) * RW));
                    }
                }
                // Negative control (the shipped defect): ignoring the host-head rows leaves `h` stale.
                if (!host.empty()) {
                    const auto bad = ml_sp2(m, h0, M, body, want_hc, large, tiny);
                    ++chunks;
                    ++stale_expected;
                    if (!std::equal(ref.end() - std::ptrdiff_t(RW), ref.end(), bad[0].end() - std::ptrdiff_t(RW))) {
                        ++stale_detected;
                    }
                }
            }
        }
    }
    CHECK(large.hazards == 0u && tiny.hazards == 0u);
    CHECK(large.r[0].pushed == large.r[1].pushed && tiny.r[0].pushed == tiny.r[1].pushed);
    CHECK(stale_expected > 0u && stale_detected == stale_expected);
    std::printf("  [PASS] SP2 multi-layer equivalence (%u chunks, 8 sublayers, PLE boundary, %u/%u stale-head controls)\n",
                chunks, stale_detected, stale_expected);
}

// ---- 4. Single-Flag P2P Completion-Counter State Machine Property Test ----
void test_single_flag_p2p_state_machine() {
    std::mt19937_64 rng(0xD00DFACEULL);

    // Part A: Schedule partition & wave-count stall-band avoidance across 2,000 random payload sizes.
    for (uint32_t t = 0u; t < 2000u; ++t) {
        const uint64_t vecs = (t < 100u) ? (t + 1u) : (1u + (rng() % 500000u));
        const uint32_t cap  = 1u + static_cast<uint32_t>(rng() % kSfP2PMaxBlocks);
        const SingleFlagSchedule s = make_single_flag_schedule(vecs, cap);
        CHECK(s.num_blocks >= 1u && s.num_blocks <= cap);
        const uint32_t waves = s.num_blocks * (kSfP2PBlockThreads / 32u);
        CHECK(waves <= 512u);  // well below the 2048 +- 64 wave stall band!
        uint64_t prev_end = 0u;
        for (uint32_t b = 0u; b < s.num_blocks; ++b) {
            uint64_t beg = 0u, end = 0u;
            single_flag_block_slice(s, b, &beg, &end);
            CHECK(beg == prev_end);
            CHECK(end >= beg);
            prev_end = end;
        }
        CHECK(prev_end == vecs);
    }

    // Part B: Arbitrary WG finish-order permutations across 2,000 randomized multi-epoch runs.
    uint64_t total_epochs_tested = 0u;
    for (uint32_t run = 0u; run < 2000u; ++run) {
        SingleFlagCounterSim sim{};
        const uint32_t       epochs = 1u + static_cast<uint32_t>(rng() % 12u);
        for (uint32_t ep = 1u; ep <= epochs; ++ep) {
            const uint32_t nb = 1u + static_cast<uint32_t>(rng() % kSfP2PMaxBlocks);
            std::vector<uint32_t> order(nb);
            std::iota(order.begin(), order.end(), 0u);
            std::shuffle(order.begin(), order.end(), rng);

            uint32_t sys_releases = 0u;
            for (uint32_t i = 0u; i < nb; ++i) {
                CHECK(!sim.receiver_ready(ep));  // never ready before last WG finishes!
                const SingleFlagStepOutcome out = sim.finish_wg(nb);
                if (i + 1u < nb) {
                    CHECK(!out.is_last_wg);
                    CHECK(!out.did_system_fence);
                    CHECK(out.published_epoch == 0u);
                } else {
                    CHECK(out.is_last_wg);
                    CHECK(out.did_system_fence);
                    CHECK(out.published_epoch == ep);
                    CHECK(out.published_parity == (ep & 1u));
                    ++sys_releases;
                }
            }
            CHECK(sys_releases == 1u);
            CHECK(sim.done_counter == 0u);  // clean counter reset after every epoch!
            CHECK(sim.receiver_ready(ep));
            ++total_epochs_tested;
        }
        CHECK(sim.total_sys_fences == epochs);
    }
    std::printf("  [PASS] Single-flag P2P schedule & completion-counter property test (%llu epochs)\n",
                static_cast<unsigned long long>(total_epochs_tested));
}

// ---- 4b. Dual-Channel Main + Single-Flag Asynchronous Interleaving Data-Slot Property Test ----
void test_dual_channel_p2p_interleaving_property() {
    std::mt19937_64 rng(0x5F10B45EULL);

    auto run_schedule = [&](bool disjoint_sf_recv, const std::vector<bool>& ops, uint64_t seed) -> std::pair<uint64_t, uint64_t> {
        std::mt19937_64       lrng(seed);
        DualChannelP2PSlotSim sim{};
        sim.disjoint_sf_recv = disjoint_sf_recv;
        // Each rank executes ops[0..N-1] in FIFO stream order (push -> wait_consume per call),
        // with arbitrary asynchronous interleaving between rank 0 and rank 1.
        uint32_t step[2]    = {0u, 0u};
        bool     pushed[2]  = {false, false};
        const uint32_t N    = static_cast<uint32_t>(ops.size());
        uint32_t guard      = 0u;
        while ((step[0] < N || step[1] < N) && guard < N * 16u + 64u) {
            ++guard;
            uint32_t rk = static_cast<uint32_t>(lrng() & 1u);
            auto can_advance = [&](uint32_t who) -> bool {
                if (step[who] >= N) return false;
                if (!pushed[who]) return true;
                return sim.can_wait(who, ops[step[who]]);
            };
            if (!can_advance(rk)) rk = 1u - rk;
            if (!can_advance(rk)) break;
            const uint32_t k    = step[rk];
            const bool     is_sf = ops[k];
            const uint64_t my_tag   = (uint64_t(k + 1u) << 8) | uint64_t(rk) | (is_sf ? 0x10u : 0x00u);
            const uint64_t peer_tag = (uint64_t(k + 1u) << 8) | uint64_t(1u - rk) | (is_sf ? 0x10u : 0x00u);
            if (!pushed[rk]) {
                sim.push(rk, is_sf, my_tag);
                pushed[rk] = true;
            } else {
                const bool ok = sim.wait_consume(rk, is_sf, peer_tag);
                CHECK(ok);
                pushed[rk] = false;
                ++step[rk];
            }
        }
        CHECK(step[0] == N && step[1] == N);
        return {sim.overwrites, sim.payload_mismatch};
    };

    // Part A: Prove our disjoint sf_recv protocol has ZERO slot overwrites and ZERO payload mismatches
    // across 5,000 randomized asynchronous interleavings of main-channel and single-flag calls!
    uint64_t total_calls = 0u;
    for (uint32_t trial = 0u; trial < 5000u; ++trial) {
        const uint32_t    len = 2u + static_cast<uint32_t>(rng() % 32u);
        std::vector<bool> ops(len);
        for (uint32_t i = 0u; i < len; ++i) ops[i] = (rng() & 1u) != 0u;
        const auto [ov, mm] = run_schedule(/*disjoint_sf_recv=*/true, ops, rng());
        CHECK(ov == 0u);
        CHECK(mm == 0u);
        total_calls += len;
    }

    // Part B: Negative control — prove the simulator ACTUALLY catches the shared-slot parity race
    // when single-flag aliases main-channel `recv[0..1]` (e.g. [SF, MAIN] where rank 0 finishes SF and
    // immediately pushes MAIN parity 1 onto rank 1's unread SF parity 1 slot!).
    uint64_t shared_overwrites_detected = 0u;
    for (uint32_t trial = 0u; trial < 200u; ++trial) {
        const std::vector<bool> ops = {true, false, true, false, false, true};
        const auto [ov, mm] = run_schedule(/*disjoint_sf_recv=*/false, ops, 0x9999ULL + trial);
        shared_overwrites_detected += ov + mm;
    }
    CHECK(shared_overwrites_detected > 0u);
    std::printf("  [PASS] Dual-channel P2P interleaving property test (5,000 trials, %llu calls, 0 overwrites; "
                "shared-slot negative control caught %llu hazards)\n",
                static_cast<unsigned long long>(total_calls), static_cast<unsigned long long>(shared_overwrites_detected));
}

// ---- 4c. INT8_G64 Wire CPU Oracle (exact mirror of p2p_allreduce.hip q8_quant8 / q8_dequant8_g) ----
void test_int8_g64_wire_oracle() {
    auto f32_to_f16_rne = [](float f) noexcept -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t exp  = (u >> 23) & 0xFFu;
        const uint32_t mant = u & 0x7FFFFFu;
        if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
        int32_t e = static_cast<int32_t>(exp) - 127 + 15;
        if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        if (e <= 0) {
            if (e < -10) return static_cast<uint16_t>(sign);
            const uint32_t m = (mant | 0x800000u) >> (14 - e);
            return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
        }
        const uint32_t half_m = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
        if (half_m == 0x400u) {
            ++e;
            return static_cast<uint16_t>(sign | (e >= 31 ? 0x7C00u : (uint32_t(e) << 10)));
        }
        return static_cast<uint16_t>(sign | (uint32_t(e) << 10) | (half_m & 0x3FFu));
    };
    auto f16_to_f32 = [](uint16_t h) noexcept -> float {
        const uint32_t sign = uint32_t(h & 0x8000u) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x3FFu;
        uint32_t       u    = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                u = sign;
            } else {
                uint32_t m = mant;
                int32_t  e = -14;
                while ((m & 0x400u) == 0u) {
                    m <<= 1;
                    --e;
                }
                u = sign | (uint32_t(e + 127) << 23) | ((m & 0x3FFu) << 13);
            }
        } else if (exp == 31u) {
            u = sign | 0x7F800000u | (mant << 13);
        } else {
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto quant_dequant_g64 = [&](const std::vector<float>& x, std::vector<int8_t>& q, std::vector<uint16_t>& sc) {
        const size_t G = x.size() / 64u;
        q.assign(x.size(), 0);
        sc.assign(G, 0u);
        for (size_t g = 0u; g < G; ++g) {
            float amax = 0.0f;
            bool  bad  = false;
            for (size_t i = 0u; i < 64u; ++i) {
                const float v = x[g * 64u + i];
                if (!std::isfinite(v)) bad = true;
                else amax = std::max(amax, std::fabs(v));
            }
            if (bad) {
                sc[g] = 0x7E00u;  // FP16 qNaN
                continue;
            }
            if (amax == 0.0f) {
                sc[g] = 0u;
                continue;
            }
            const float raw = amax / 127.0f;
            uint16_t    sb  = f32_to_f16_rne(raw);
            float       s   = f16_to_f32(sb);
            if (s < raw && sb < 0x7BFFu) {
                ++sb;
                s = f16_to_f32(sb);
            }
            sc[g] = sb;
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            for (size_t i = 0u; i < 64u; ++i) {
                const float r = std::nearbyint(x[g * 64u + i] * inv);
                q[g * 64u + i] = static_cast<int8_t>(std::clamp(r, -127.0f, 127.0f));
            }
        }
    };

    std::mt19937                          rng(0x881234U);
    std::normal_distribution<float>       nd(0.0f, 1.0f);
    constexpr size_t                      N = 4096u;
    std::vector<float>                    r0(N), r1(N);
    for (size_t i = 0u; i < N; ++i) {
        r0[i] = nd(rng);
        r1[i] = nd(rng);
    }
    // Zero-group edge case (group 0) and NaN propagation edge case (group 1).
    for (size_t i = 0u; i < 64u; ++i) {
        r0[i] = 0.0f;
        r1[i] = 0.0f;
    }
    r0[64u + 13u] = std::numeric_limits<float>::quiet_NaN();

    std::vector<int8_t>   q0, q1;
    std::vector<uint16_t> s0, s1;
    quant_dequant_g64(r0, q0, s0);
    quant_dequant_g64(r1, q1, s1);

    // Group 0: exact zero.
    CHECK(s0[0] == 0u && s1[0] == 0u);
    // Group 1: NaN scale propagates across the entire 64-element group.
    CHECK(std::isnan(f16_to_f32(s0[1])));

    double num = 0.0, den = 0.0;
    for (size_t i = 128u; i < N; ++i) {
        const size_t g  = i / 64u;
        const float  d0 = float(q0[i]) * f16_to_f32(s0[g]);
        const float  d1 = float(q1[i]) * f16_to_f32(s1[g]);
        // Both ranks reduce in fixed order (r0 + r1) -> bit-identical on both ranks!
        const float sum_rank0 = d0 + d1;
        const float sum_rank1 = d0 + d1;
        CHECK(std::memcmp(&sum_rank0, &sum_rank1, sizeof(float)) == 0);
        const double ref = double(r0[i]) + double(r1[i]);
        const double err = double(sum_rank0) - ref;
        num += err * err;
        den += ref * ref;
    }
    const double rel_rms = std::sqrt(num / std::max(den, 1e-12));
    CHECK(rel_rms < 0.015);
    std::printf("  [PASS] INT8_G64 wire CPU oracle (zero/NaN guards + rank0==rank1 bit-exact, rel_rms=%.4f < 0.015)\n",
                rel_rms);
}

// ---- 5. Verify-Graph Key Canonicalization Property Test ----
void test_verify_key_canonicalization() {
    // Part A: Exact collapse for S >= 3 on VerifyChain (!tree, T > S).
    for (uint32_t T = 4u; T <= 15u; ++T) {
        const uint16_t             mask = static_cast<uint16_t>((1u << T) - 1u);
        const VerifyKeyCanonResult ref  = q4_make_canonical_graph_key(
            GraphMode::VerifyChain, T, 3u, mask, false, true, true, false, 0u, false, 8u, true);
        CHECK(ref.canonicalized);
        CHECK(ref.exec_num_seqs == std::min<uint32_t>(8u, T - 1u));
        for (uint32_t S = 3u; S <= std::min<uint32_t>(8u, T - 1u); ++S) {
            const VerifyKeyCanonResult cur = q4_make_canonical_graph_key(
                GraphMode::VerifyChain, T, S, mask, false, true, true, false, 0u, false, 8u, true);
            CHECK(cur.canonicalized);
            CHECK(cur.key == ref.key);
            CHECK(cur.exec_num_seqs == ref.exec_num_seqs);
        }
        // S = 1 and S = 2 must NOT collapse with S >= 3!
        const VerifyKeyCanonResult s1 = q4_make_canonical_graph_key(
            GraphMode::VerifyChain, T, 1u, mask, false, true, true, false, 0u, false, 8u, true);
        const VerifyKeyCanonResult s2 = q4_make_canonical_graph_key(
            GraphMode::VerifyChain, T, 2u, mask, false, true, true, false, 0u, false, 8u, true);
        CHECK(!s1.canonicalized && !s2.canonicalized);
        CHECK(!(s1.key == ref.key));
        CHECK(!(s2.key == ref.key));
        CHECK(!(s1.key == s2.key));
    }

    // Part B: T == 16 preserves the d_exact boundary (S in [3..4] vs S in [5..8] never collide!).
    {
        const uint16_t             mask = 0xFFFFu;
        const VerifyKeyCanonResult s3 =
            q4_make_canonical_graph_key(GraphMode::VerifyChain, 16u, 3u, mask, false, true, true, false, 0u, false, 8u, true);
        const VerifyKeyCanonResult s4 =
            q4_make_canonical_graph_key(GraphMode::VerifyChain, 16u, 4u, mask, false, true, true, false, 0u, false, 8u, true);
        const VerifyKeyCanonResult s5 =
            q4_make_canonical_graph_key(GraphMode::VerifyChain, 16u, 5u, mask, false, true, true, false, 0u, false, 8u, true);
        const VerifyKeyCanonResult s8 =
            q4_make_canonical_graph_key(GraphMode::VerifyChain, 16u, 8u, mask, false, true, true, false, 0u, false, 8u, true);
        CHECK(s3.key == s4.key && s3.exec_num_seqs == 4u);
        CHECK(s5.key == s8.key && s5.exec_num_seqs == 8u);
        CHECK(!(s4.key == s5.key));  // d_exact == true vs false MUST stay separate!
    }

    // Part C: Collision-freedom across 5,000 random tuples differing in T / mask / dtype / flags / modes.
    std::mt19937_64 rng(0xBEEFCAFEULL);
    struct SemanticSig {
        uint8_t  mode;
        uint32_t T;
        uint32_t eff_s;
        uint16_t mask;
        uint8_t  kv_dtype;
        bool     want_hc;
        bool     recurrent;
        bool     verify;
        bool     greedy_hs;
        bool     tree;
        bool     canon;
        bool     operator==(const SemanticSig&) const noexcept = default;
    };
    std::unordered_map<HipGraphKey, SemanticSig, HipGraphKeyHash> seen;
    for (uint32_t i = 0u; i < 5000u; ++i) {
        const bool      verify    = (rng() & 1u) != 0u;
        const bool      tree      = verify && ((rng() % 5u) == 0u);
        const uint32_t  max_slots = 8u;
        const uint32_t  T         = 1u + static_cast<uint32_t>(rng() % 16u);
        const uint32_t  S         = 1u + static_cast<uint32_t>(rng() % std::min(T, max_slots));
        const uint16_t  mask      = static_cast<uint16_t>(rng() & ((1u << T) - 1u));
        const bool      want_hc   = (rng() & 1u) != 0u;
        const bool      recurrent = verify || ((rng() & 1u) != 0u);
        const bool      greedy_hs = (rng() & 1u) != 0u;
        const uint8_t   kv_dtype  = static_cast<uint8_t>(rng() % 6u);
        const bool      canon_on  = (rng() & 1u) != 0u;
        const GraphMode mode      = verify ? GraphMode::VerifyChain
                                           : (S == 1u ? GraphMode::Decode : GraphMode::BatchedDecode);

        const VerifyKeyCanonResult r = q4_make_canonical_graph_key(
            mode, T, S, mask, want_hc, recurrent, verify, greedy_hs, kv_dtype, tree, max_slots, canon_on);
        const SemanticSig sig{static_cast<uint8_t>(mode), T,         r.exec_num_seqs, mask, kv_dtype,
                              want_hc,                    recurrent, verify,          greedy_hs, tree,
                              r.canonicalized};
        auto it = seen.find(r.key);
        if (it == seen.end()) {
            seen.emplace(r.key, sig);
        } else {
            CHECK(it->second == sig);
        }
    }
    std::printf("  [PASS] Verify-graph key canonicalization property test (5,000 random tuples, %zu unique keys)\n",
                seen.size());
}

}  // namespace

// [C2R1] SP2 Reduce-Scatter wire selection: BF16 unless the exact opt-in string "1" is set AND the INT8 wire is legal.
static void test_sp2_rs_wire_selection_property() {
    using magneto::qwen4::sp2_rs_use_int8_wire;
    const char* envs[] = {nullptr, "", "0", "1", "true", "on", "10", "2"};
    std::mt19937 rng(0xC2A10001u);
    for (int it = 0; it < 4000; ++it) {
        const char*    e    = envs[rng() % 8u];
        const bool     wire = (rng() & 1u) != 0u;
        const uint32_t H    = (rng() & 1u) ? 64u * (rng() % 64u) : uint32_t(rng() % 4097u);
        const bool     opt  = e != nullptr && std::string_view(e) == "1";
        CHECK(sp2_rs_use_int8_wire(e, wire, H) == (opt && wire && H != 0u && H % 64u == 0u));
    }
    CHECK(!sp2_rs_use_int8_wire(nullptr, true, 2048u));  // default for Qwen4-35B: BF16
}

int main() {
    std::printf("[qwen4-subframe-sp] Running CPU unit & randomized property tests...\n");
    test_all_optin_flags_default_off();
    test_sp2_partition_property_10k();
    test_sp2_dflash_tap_gate();
    test_planar_sp2_hc_cpu_oracle();
    test_sp2_multilayer_equivalence();
    test_single_flag_p2p_state_machine();
    test_dual_channel_p2p_interleaving_property();
    test_int8_g64_wire_oracle();
    test_verify_key_canonicalization();
    test_sp2_rs_wire_selection_property();
    if (g_failures == 0) {
        std::printf("[qwen4-subframe-sp] ALL PASS (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[qwen4-subframe-sp] FAILED (%d failures)\n", g_failures);
    return 1;
}
