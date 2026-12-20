// models/nemochonk/tests/test_nc_w4_gdp_mqa.inc -- [NC-W4] fast-math BF16 WMMA prefill kernels vs their SIMT references
// (gfx1201):
//   launch_gdp_householder_prefill_wmma (nemochonk_gdp_wmma.hpp) vs launch_gdp_householder_step
//   launch_dsa_mqa_prefill_wmma         (nemochonk_mqa_wmma.hpp) vs launch_dsa_sparse_mqa
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_nemochonk_kernels_gpu.cpp`, AFTER its harness
// helpers (`Gpu`, `galloc`, `up_bf`, `up_f32`, `up_i32`, `dn_bf`, `dn_f32`, `Rng`, `randn_bf`, `randn_f32`, `bf2f`,
// `CHECK`, `ST`, `g_fail`). Like test_p27a_df_kern.inc (qwen4) it closes / reopens that anonymous namespace around its
// header includes. Wire it up (coordinator), 3 lines in `test_nemochonk_kernels_gpu.cpp`:
//
//     #include "test_nc_w4_gdp_mqa.inc"   // after test_dsa_fp8 (anywhere after the helpers), before the closing `} // namespace`
//     {"w4_gdp_prefill_wmma", [&] { nc_w4::test_gdp_prefill_wmma(g0); }},   // in main()'s `cases[]`
//     {"w4_mqa_prefill_wmma", [&] { nc_w4::test_mqa_prefill_wmma(g0); }},
//
// Gate per compared tensor (WMMA vs SIMT reference, both from IDENTICAL device inputs): max_abs_diff <= 2e-2,
// rel_l2 = ||wmma - ref||_2 / ||ref||_2 <= 2e-3, nonfinite(wmma) == 0.
//
// GDP (test_gdp_prefill_wmma): rank-H_r Householder recurrence, nh heads, dk = 128, dv = 64. Every case is a ragged
//   multi-sequence prefill (T = 17, 64, 256, 1024 total rows) with
//     * seq 0 from zero state (seq_state_in = -1), seq i >= 1 from a random FP32 record (seq_state_in valid);
//     * seq 1 IN PLACE (its last token writes back into its own input record);
//     * a MID-CHUNK tok_state_out (token 2 len / 5 of every sequence with len >= 6) besides every last token;
//     * then a CHAINED second launch (T = 24) restarting from the mid-chunk record of seq 0 and the final record of seq 0;
//   outputs AND every F32 state record compared after each launch. Strong decay (A_log = log(1 + 15 u)) and weak decay
//   (A_log = log(0.05 + 0.1 u), dt_bias ~ -4: e^{log_decay} ~ 0.998 / token, so the state error accumulates over the
//   whole sequence) cases; H_r = 3 (production) plus H_r = 1 / 2 at T = 64.
// MQA (test_mqa_prefill_wmma): kv_head_dim = 256, H_local = 8 (and 16 = two head groups), page_tokens = 16, topk = 40,
//   attn_scale = 1/16; BF16 AND FP8 E4M3FN KV (written by launch_dsa_kv_cache_write); dense (no topk_pos) AND sparse
//   (topk_pos given) for T = 17, 64, 256, 1024 query rows: 3 slots on a shuffled (non-identity) page table, chunked
//   prefill (slot 1 queries start at position 37, slot 2 at 5: the cache already holds earlier positions), slot
//   boundaries inside 16-row tiles, 2 padding rows (one mid-batch with tok_pos = -1, one at the end with tok_slot = -1),
//   tiles straddling the dense / sparse threshold (pos + 1 <= topk), topk_pos entries that are -1, beyond the causal
//   limit, or duplicates. Outputs start NaN-poisoned: every row must be written; padding rows must be exactly 0.
} // namespace

#include "nemochonk_gdp_wmma.hpp"
#include "nemochonk_mqa_wmma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {
namespace nc_w4 {

constexpr double   kGateMaxAbs = 2e-2;
constexpr double   kGateRelL2  = 2e-3;
constexpr uint32_t kDk         = 128u;
constexpr uint32_t kDv         = 64u;
constexpr float    kL2Eps      = 1e-6f;

struct Cmp {
    double   max_abs   = 0.0;
    double   rel_l2    = 0.0;
    uint64_t nonfinite = 0;
};

Cmp compare(const float* got, const float* ref, size_t n) {
    Cmp    c;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double gv = double(got[i]), rv = double(ref[i]);
        if (!std::isfinite(gv) || !std::isfinite(rv)) {
            ++c.nonfinite;
            continue;
        }
        const double d = gv - rv;
        c.max_abs      = std::max(c.max_abs, std::fabs(d));
        num += d * d;
        den += rv * rv;
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return c;
}

bool gate(const Cmp& c) { return c.nonfinite == 0u && c.max_abs <= kGateMaxAbs && c.rel_l2 <= kGateRelL2; }

void report(const char* what, const char* tag, const Cmp& c) {
    CHECK(gate(c), "%s [%s]: max_abs %.3e (<= %.1e) rel_l2 %.3e (<= %.1e) nonfinite %llu", what, tag, c.max_abs,
          kGateMaxAbs, c.rel_l2, kGateRelL2, (unsigned long long)c.nonfinite);
    std::printf("  %-28s %-26s max_abs %.3e rel_l2 %.3e nonfinite %llu\n", what, tag, c.max_abs, c.rel_l2,
                (unsigned long long)c.nonfinite);
}

uint64_t align256(uint64_t b) { return (b + 255u) & ~uint64_t(255u); }

// =====================================================================================================================
// GDP
// =====================================================================================================================
struct GdpRecs {
    DeviceView    ref_buf, w_buf;
    SlotStateView ref, w;
    uint32_t      n_recs    = 0;
    uint64_t      rec_bytes = 0;
};

// One launch of both kernels on identical inputs; compares outputs and every record of both state buffers.
void gdp_step(Gpu& g, Rng& rng, const char* tag, const std::vector<uint32_t>& lens, const std::vector<int32_t>& seq_in,
              const std::vector<int32_t>& tok_out, uint32_t nh, uint32_t hr, const DeviceView& dA, const DeviceView& ddt,
              const GdpRecs& R) {
    const uint32_t       S = uint32_t(lens.size());
    std::vector<int32_t> cu(S + 1u, 0);
    for (uint32_t i = 0; i < S; ++i) cu[i + 1u] = cu[i] + int32_t(lens[i]);
    const uint32_t T = uint32_t(cu[S]);

    const auto q    = randn_bf(rng, size_t(T) * nh * kDk, 1.0);
    const auto k    = randn_bf(rng, size_t(T) * nh * hr * kDk, 1.0);
    const auto v    = randn_bf(rng, size_t(T) * nh * hr * kDv, 1.0);
    const auto dec  = randn_bf(rng, size_t(T) * nh, 1.0);
    const auto beta = randn_bf(rng, size_t(T) * nh * hr, 1.0);
    const DeviceView dq = up_bf(g, q), dk = up_bf(g, k), dv = up_bf(g, v), ddec = up_bf(g, dec), dbt = up_bf(g, beta);
    const DeviceView dcu = up_i32(g, cu), din = up_i32(g, seq_in), dtok = up_i32(g, tok_out);
    const size_t     on  = size_t(T) * nh * kDv;
    const DeviceView o_ref = galloc(g, on * 2u), o_w = galloc(g, on * 2u);

    ST(launch_gdp_householder_step(g.st(), dq, dk, dv, ddec, dbt, dA, ddt, R.ref, dcu, din, dtok, o_ref, T, S, nh, hr,
                                   kDk, kDv, kL2Eps));
    ST(launch_gdp_householder_prefill_wmma(g.st(), dq, dk, dv, ddec, dbt, dA, ddt, R.w, dcu, din, dtok, o_w, T, S, nh,
                                           hr, kDk, kDv, kL2Eps));
    const auto gr = dn_bf(g, o_ref, on), gw = dn_bf(g, o_w, on);
    report("gdp_wmma out", tag, compare(gw.data(), gr.data(), on));

    const size_t rn = size_t(nh) * kDv * kDk;
    Cmp          worst;
    for (uint32_t r = 0; r < R.n_recs; ++r) {
        const auto sr = dn_f32(g, R.ref_buf.slice(uint64_t(r) * R.rec_bytes, rn * 4u), rn);
        const auto sw = dn_f32(g, R.w_buf.slice(uint64_t(r) * R.rec_bytes, rn * 4u), rn);
        const Cmp  c  = compare(sw.data(), sr.data(), rn);
        if (!gate(c) || c.rel_l2 > worst.rel_l2) worst = c;
        if (!gate(c)) break;
    }
    report("gdp_wmma state records", tag, worst);
}

void run_gdp_case(Gpu& g, uint64_t seed, const char* tag, const std::vector<uint32_t>& lens, uint32_t nh, uint32_t hr,
                  bool weak_decay) {
    Rng            rng(seed);
    const uint32_t S = uint32_t(lens.size());
    CHECK(S >= 2u, "gdp case %s needs >= 2 sequences", tag);
    if (S < 2u) return;
    GdpRecs R;
    R.n_recs    = 3u * S + 1u;
    R.rec_bytes = align256(uint64_t(nh) * kDv * kDk * 4u);
    R.ref_buf   = galloc(g, R.n_recs * R.rec_bytes);
    R.w_buf     = galloc(g, R.n_recs * R.rec_bytes);
    R.ref       = SlotStateView{R.ref_buf, R.rec_bytes};
    R.w         = SlotStateView{R.w_buf, R.rec_bytes};
    {   // records 1 .. S-1: random input states (identical in both buffers); everything else zero
        std::vector<float> init(R.n_recs * R.rec_bytes / 4u, 0.0f);
        for (uint32_t r = 1; r < S; ++r) {
            float* p = init.data() + r * R.rec_bytes / 4u;
            for (size_t i = 0; i < size_t(nh) * kDv * kDk; ++i) p[i] = float(0.3 * rng.normal());
        }
        (void)g.st().upload_sync(init.data(), R.ref_buf, init.size() * 4u);
        (void)g.st().upload_sync(init.data(), R.w_buf, init.size() * 4u);
    }
    std::vector<float> A_log(nh), dt_bias(nh);
    for (uint32_t h = 0; h < nh; ++h) {
        if (weak_decay) {
            A_log[h]   = float(std::log(0.05 + 0.1 * rng.uni()));
            dt_bias[h] = float(-4.0 + 0.3 * rng.normal());
        } else {
            A_log[h]   = float(std::log(1.0 + 15.0 * rng.uni()));
            dt_bias[h] = float(0.5 * rng.normal());
        }
    }
    const DeviceView dA = up_f32(g, A_log), ddt = up_f32(g, dt_bias);

    // Launch 1: seq 0 from zero, seq i >= 1 from record i; seq 1 in place; finals -> S + i (seq 1: 1); mid -> 2S + i.
    {
        std::vector<int32_t> seq_in(S), tok_out;
        uint32_t             T = 0;
        for (uint32_t l : lens) T += l;
        tok_out.assign(T, -1);
        uint32_t c0 = 0;
        for (uint32_t i = 0; i < S; ++i) {
            seq_in[i]                    = i == 0u ? -1 : int32_t(i);
            tok_out[c0 + lens[i] - 1u]   = i == 1u ? 1 : int32_t(S + i);
            const uint32_t mid           = lens[i] * 2u / 5u;
            if (lens[i] >= 6u && mid + 1u < lens[i]) tok_out[c0 + mid] = int32_t(2u * S + i);
            c0 += lens[i];
        }
        gdp_step(g, rng, tag, lens, seq_in, tok_out, nh, hr, dA, ddt, R);
    }
    // Launch 2 (chained, T = 24): seq 0 restarts from seq 0's mid-chunk record (or its final one when it had none),
    // seq 1 from seq 0's final record; finals -> records 0 and 3S, a mid-chunk record of seq 0 -> S + 1.
    {
        const std::vector<uint32_t> lens2 = {19u, 5u};
        const bool                  has_mid = lens[0] >= 6u && lens[0] * 2u / 5u + 1u < lens[0];
        const std::vector<int32_t>  seq_in  = {has_mid ? int32_t(2u * S) : int32_t(S), int32_t(S)};
        std::vector<int32_t>        tok_out(24u, -1);
        tok_out[18] = 0;
        tok_out[23] = int32_t(3u * S);
        tok_out[7]  = int32_t(S + 1u);
        char tag2[96];
        std::snprintf(tag2, sizeof(tag2), "%s chained", tag);
        gdp_step(g, rng, tag2, lens2, seq_in, tok_out, nh, hr, dA, ddt, R);
    }
}

void test_gdp_prefill_wmma(Gpu& g) {
    struct Case {
        const char*           tag;
        std::vector<uint32_t> lens;
        uint32_t              nh, hr;
        bool                  weak;
    };
    const Case cases[] = {
        {"T17 hr3 strong", {11u, 6u}, 4u, 3u, false},
        {"T64 hr3 weak", {40u, 24u}, 4u, 3u, true},
        {"T64 hr1 strong", {33u, 31u}, 2u, 1u, false},
        {"T64 hr2 weak", {50u, 14u}, 2u, 2u, true},
        {"T256 hr3 strong", {130u, 1u, 125u}, 4u, 3u, false},
        {"T256 hr3 weak", {17u, 200u, 39u}, 4u, 3u, true},
        {"T1024 hr3 weak", {700u, 300u, 24u}, 4u, 3u, true},
        {"T1024 hr3 strong", {507u, 517u}, 2u, 3u, false},
    };
    uint64_t seed = 4101;
    for (const Case& c : cases) {
        run_gdp_case(g, seed++, c.tag, c.lens, c.nh, c.hr, c.weak);
        (void)g.st().synchronize();
        g.keep.clear();
    }
    // Contract checks (no launch): unsupported geometry -> Unsupported, T = 0 -> Ok.
    CHECK(!gdp_householder_prefill_wmma_supported(4u, 128u, 64u) && gdp_householder_prefill_wmma_supported(3u, 128u, 64u),
          "gdp_householder_prefill_wmma_supported predicate");
    CHECK(gdp_householder_prefill_wmma_workspace_bytes(1024u, 32u, 3u) == 0u, "gdp wmma needs no workspace");
}

// =====================================================================================================================
// MQA
// =====================================================================================================================
void run_mqa_case(Gpu& g, uint64_t seed, uint32_t T, bool fp8, bool sparse, uint32_t Hq) {
    constexpr uint32_t hd = 256u, ihd = 8u, ptok = 16u, topk = 40u, kSlots = 3u;
    const float        scale = 1.0f / 16.0f;
    char               tag[96];
    std::snprintf(tag, sizeof(tag), "T%u %s %s Hq%u", T, fp8 ? "fp8" : "bf16", sparse ? "sparse" : "dense", Hq);
    Rng rng(seed);

    // ---- 3 slots: query counts, first query positions (chunked prefill), cache history lengths, page table ----
    const uint32_t npad = 2u;
    uint32_t       nq[kSlots];
    nq[0]                         = (T - npad) / 2u;
    nq[1]                         = (T - npad - nq[0]) * 2u / 3u;
    nq[2]                         = T - npad - nq[0] - nq[1];
    const uint32_t p0[kSlots]     = {0u, 37u, 5u};
    uint32_t       hist[kSlots], npg[kSlots], maxp = 0u, total = 0u;
    for (uint32_t s = 0; s < kSlots; ++s) {
        hist[s] = p0[s] + nq[s];
        npg[s]  = (hist[s] + ptok - 1u) / ptok;
        maxp    = std::max(maxp, npg[s]);
        total += npg[s];
    }
    const uint32_t        NP = total + 3u;
    std::vector<uint32_t> perm(NP);
    std::iota(perm.begin(), perm.end(), 0u);
    for (uint32_t i = NP - 1u; i > 0u; --i) std::swap(perm[i], perm[uint32_t(rng.next() % (i + 1u))]);
    std::vector<int32_t> pt(size_t(kSlots + 1u) * maxp, -1);   // slot 3: unused (all -1)
    for (uint32_t s = 0, n = 0; s < kSlots; ++s) {
        for (uint32_t lp = 0; lp < npg[s]; ++lp) pt[size_t(s) * maxp + lp] = int32_t(perm[n++]);
    }

    // ---- KV history (all positions of every slot) written through launch_dsa_kv_cache_write ----
    std::vector<int32_t> hs, hp;
    for (uint32_t s = 0; s < kSlots; ++s) {
        for (uint32_t p = 0; p < hist[s]; ++p) {
            hs.push_back(int32_t(s));
            hp.push_back(int32_t(p));
        }
    }
    const uint32_t   Hn   = uint32_t(hs.size());
    const uint64_t   rows = uint64_t(NP) * ptok;
    const DeviceView dk = up_bf(g, randn_bf(rng, size_t(Hn) * hd, 1.0)), dv = up_bf(g, randn_bf(rng, size_t(Hn) * hd, 1.0));
    const DeviceView dik = galloc(g, uint64_t(Hn) * ihd * 2u);
    const DeviceView dpt = up_i32(g, pt), dhs = up_i32(g, hs), dhp = up_i32(g, hp);
    const uint64_t   eb  = fp8 ? 1u : 2u;
    const DeviceView kc = galloc(g, rows * hd * eb), vc = galloc(g, rows * hd * eb), ikc = galloc(g, rows * ihd * eb);
    const DeviceView ks  = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    const DeviceView vs  = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    const DeviceView iks = fp8 ? galloc(g, rows * 4u) : DeviceView{};
    ST(launch_dsa_kv_cache_write(g.st(), dk, dv, dik, kc, vc, ikc, dpt, dhs, dhp, Hn, maxp, ptok, hd, ihd, ks, vs, iks));

    // ---- query rows: slot 0 | pad (pos -1) | slot 1 | slot 2 | pad (slot -1) ----
    std::vector<int32_t> tslot, tpos;
    auto add_slot = [&](uint32_t s) {
        for (uint32_t i = 0; i < nq[s]; ++i) {
            tslot.push_back(int32_t(s));
            tpos.push_back(int32_t(p0[s] + i));
        }
    };
    add_slot(0u);
    tslot.push_back(0);
    tpos.push_back(-1);
    add_slot(1u);
    add_slot(2u);
    tslot.push_back(-1);
    tpos.push_back(5);
    CHECK(tslot.size() == T, "mqa case %s: row bookkeeping", tag);

    const size_t     on = size_t(T) * Hq * hd;
    const DeviceView dq = up_bf(g, randn_bf(rng, on, 1.0)), dsl = up_i32(g, tslot), dps = up_i32(g, tpos);
    DeviceView       dtk{};
    if (sparse) {
        std::vector<int32_t> tk(size_t(T) * topk, -1);
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t pos = tpos[t];
            if (pos < 0 || tslot[t] < 0) continue;
            int32_t* row = tk.data() + size_t(t) * topk;
            if (uint32_t(pos) + 1u <= topk) {   // indexer convention for exact-dense tokens (ignored by both kernels)
                for (int32_t i = 0; i <= pos; ++i) row[i] = i;
                continue;
            }
            for (uint32_t i = 0; i < topk; ++i) {
                const double u = rng.uni();
                if (u < 0.05) {
                    row[i] = -1;                                               // empty slot
                } else if (u < 0.10) {
                    row[i] = pos + 1 + int32_t(rng.next() % 50u);              // beyond the causal limit: skipped
                } else if (u < 0.20 && i > 0u) {
                    row[i] = row[i - 1u];                                      // duplicate: counted twice
                } else {
                    row[i] = int32_t(rng.next() % uint64_t(pos + 1));
                }
            }
            row[topk - 1u] = pos;   // the token itself
        }
        dtk = up_i32(g, tk);
    }
    const std::vector<float> poison(on, std::numeric_limits<float>::quiet_NaN());
    const DeviceView         o_ref = up_bf(g, poison), o_w = up_bf(g, poison);
    const DeviceView         ksv = fp8 ? ks : DeviceView{}, vsv = fp8 ? vs : DeviceView{};

    ST(launch_dsa_sparse_mqa(g.st(), dq, kc, vc, dpt, dsl, dps, dtk, o_ref, T, maxp, ptok, Hq, hd, topk, scale, ksv,
                             vsv));
    ST(launch_dsa_mqa_prefill_wmma(g.st(), dq, kc, vc, dpt, dsl, dps, dtk, o_w, T, maxp, ptok, Hq, hd, topk, scale, ksv,
                                   vsv));
    const auto gr = dn_bf(g, o_ref, on), gw = dn_bf(g, o_w, on);
    report("mqa_wmma out", tag, compare(gw.data(), gr.data(), on));

    uint64_t pad_nonzero = 0;
    for (uint32_t t = 0; t < T; ++t) {
        if (tpos[t] >= 0 && tslot[t] >= 0) continue;
        for (size_t i = 0; i < size_t(Hq) * hd; ++i) pad_nonzero += gw[size_t(t) * Hq * hd + i] != 0.0f;
    }
    CHECK(pad_nonzero == 0u, "mqa_wmma [%s]: %llu non-zero elements in padding rows", tag, (unsigned long long)pad_nonzero);
}

void test_mqa_prefill_wmma(Gpu& g) {
    uint64_t seed = 4201;
    for (uint32_t T : {17u, 64u, 256u, 1024u}) {
        for (bool fp8 : {false, true}) {
            for (bool sparse : {false, true}) {
                run_mqa_case(g, seed++, T, fp8, sparse, 8u);
                (void)g.st().synchronize();
                g.keep.clear();
            }
        }
    }
    run_mqa_case(g, seed++, 64u, false, true, 16u);   // two 8-head groups
    (void)g.st().synchronize();
    g.keep.clear();
    run_mqa_case(g, seed++, 64u, true, false, 16u);
    (void)g.st().synchronize();
    g.keep.clear();
    CHECK(dsa_mqa_prefill_wmma_supported(8u, 256u) && !dsa_mqa_prefill_wmma_supported(4u, 256u) &&
              !dsa_mqa_prefill_wmma_supported(8u, 128u),
          "dsa_mqa_prefill_wmma_supported predicate");
}

} // namespace nc_w4
