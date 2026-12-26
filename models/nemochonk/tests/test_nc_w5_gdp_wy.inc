// models/nemochonk/tests/test_nc_w5_gdp_wy.inc -- [NC-W5] 2-pass chunk-parallel WY GDP prefill
// (launch_nc_gdp_prefill_wmma_w5, nemochonk_gdp_wmma.hpp) vs launch_gdp_householder_step (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_nemochonk_kernels_gpu.cpp`, after its harness
// helpers (same rules as test_nc_w4_gdp_mqa.inc: it closes / reopens that namespace around its own includes; everything
// lives in `nc_w5`, nothing depends on the W4 .inc). Wiring (coordinator), 2 lines in `test_nemochonk_kernels_gpu.cpp`:
//
//     #include "test_nc_w5_gdp_wy.inc"     // next to test_nc_w4_gdp_mqa.inc, before the closing `} // namespace`
//     {"w5_gdp_wy", [&] { nc_w5::test_nc_w5_gdp_wy(g0); }},   // in main()'s `cases[]`
//
// Gate per compared tensor (out, and every F32 state record): max_abs_diff <= 2e-2, rel_l2 <= 2e-3, nonfinite == 0.
// Every launch also checks:
//   * the workspace starts as NaN: a pass-2 read of anything pass 1 did not write shows up as a non-finite result;
//   * `out` starts as NaN: every row must be written;
//   * guard words behind exactly nc_gdp_wy_w5_workspace_bytes(T, nh, S) stay intact.
//
// Coverage: (a) nh = 12 and 24 x (b) T = 1, 15, 16, 17, 64, 256, 1024, 2048; (c) packed batches with seq_in < 0, seq_in >= 0,
// in-place records and an empty sequence; (d) snapshots mid-chunk, on the last token of a chunk, on the first token of the
// next one and on EVERY token, plus a chained launch restarting from a mid-chunk record; (e) extreme / clamped decay,
// near-zero and exactly zero k / q rows, saturated beta.
//
// The "graph" cases use the shapes of test_graph (nh = 4, hr = 3; T = 20 from zero state; T = 18 = 1 + 17 tokens from
// records), where MAGNETO_NC_GDP_WMMA_W4 failed for tp = 1. They also run the 1-pass kernel and print how many BF16 outputs
// each kernel rounds differently from the reference (informational, not gated): one BF16 ulp can move a DSA / router top-k
// selection of the tiny graph, which its 2e-2 logit bounds do not tolerate.
} // namespace

#include "nemochonk_gdp_wmma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
namespace nc_w5 {

using GpuCtx = Gpu;

constexpr double   kGateMaxAbs = 2e-2;
constexpr double   kGateRelL2  = 2e-3;
constexpr uint32_t kDk         = 128u;
constexpr uint32_t kDv         = 64u;
constexpr uint32_t kHr         = 3u;
constexpr float    kEps        = 1e-6f;
constexpr uint32_t kGuardWords = 1024u;
constexpr int32_t  kPoison     = 0x7FC00000;  // quiet NaN bits

enum class Regime { Strong, Weak, ExtremeDecay, NearZero };

struct Cmp {
    double   max_abs   = 0.0;
    double   rel_l2    = 0.0;
    uint64_t nonfinite = 0;
    uint64_t differ    = 0;  // elements that are not value-equal
};

Cmp compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Cmp    c;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double gv = double(got[i]), rv = double(ref[i]);
        if (!std::isfinite(gv) || !std::isfinite(rv)) {
            ++c.nonfinite;
            continue;
        }
        const double d = gv - rv;
        c.differ += d != 0.0;
        c.max_abs = std::max(c.max_abs, std::fabs(d));
        num += d * d;
        den += rv * rv;
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return c;
}

bool gate(const Cmp& c) { return c.nonfinite == 0u && c.max_abs <= kGateMaxAbs && c.rel_l2 <= kGateRelL2; }

void check_gate(const char* what, const char* tag, const Cmp& c) {
    CHECK(gate(c), "%s [%s]: max_abs %.3e (<= %.1e) rel_l2 %.3e (<= %.1e) nonfinite %llu", what, tag, c.max_abs, kGateMaxAbs,
          c.rel_l2, kGateRelL2, (unsigned long long)c.nonfinite);
}

// Identical state records for the reference, W5 and (graph cases) the 1-pass kernel.
struct Records {
    uint32_t      n     = 0;
    uint64_t      bytes = 0;
    DeviceView    ref, w5, w4;
    SlotStateView view(const DeviceView& b) const { return SlotStateView{b, bytes}; }
};

Records make_records(GpuCtx& g, Rng& rng, uint32_t n, uint32_t n_random, uint32_t nh) {
    Records R;
    R.n     = n;
    R.bytes = uint64_t(nh) * kDv * kDk * 4u;
    std::vector<float> init(size_t(n) * R.bytes / 4u, 0.0f);
    for (size_t i = 0; i < size_t(n_random) * R.bytes / 4u; ++i) init[i] = float(0.3 * rng.normal());
    R.ref = up_f32(g, init);
    R.w5  = up_f32(g, init);
    R.w4  = up_f32(g, init);
    return R;
}

struct Batch {
    std::vector<uint32_t> lens;
    std::vector<int32_t>  seq_in;   // [S] record or -1
    std::vector<int32_t>  tok_out;  // [T] record or -1
};

// One launch of the reference and W5 on identical inputs; compares `out` and every record.
void run_step(GpuCtx& g, Rng& rng, const char* tag, const Batch& b, uint32_t nh, Regime rg, const DeviceView& dA,
              const DeviceView& ddt, const Records& R, bool with_w4) {
    const uint32_t       S = uint32_t(b.lens.size());
    std::vector<int32_t> cu(size_t(S) + 1u, 0);
    for (uint32_t i = 0; i < S; ++i) cu[i + 1u] = cu[i] + int32_t(b.lens[i]);
    const uint32_t T = uint32_t(cu[S]);
    CHECK(b.tok_out.size() == T && b.seq_in.size() == S, "[%s] batch bookkeeping", tag);
    if (b.tok_out.size() != T || b.seq_in.size() != S) return;

    const size_t th   = size_t(T) * nh;
    auto         q    = randn_bf(rng, th * kDk, 1.0);
    auto         k    = randn_bf(rng, th * kHr * kDk, 1.0);
    const auto   v    = randn_bf(rng, th * kHr * kDv, 1.0);
    auto         dec  = randn_bf(rng, th, 1.0);
    auto         beta = randn_bf(rng, th * kHr, 1.0);
    if (rg == Regime::NearZero) {
        // Rows cycle through: exact zero, 1e-20 (squares underflow), 1e-4 (comparable to eps), normal.
        const double scale[4] = {0.0, 1e-20, 1e-4, 1.0};
        for (size_t i = 0; i < k.size(); ++i) k[i] = float(rb(double(k[i]) * scale[(i / kDk) % 4u]));
        for (size_t i = 0; i < q.size(); ++i) q[i] = float(rb(double(q[i]) * scale[(i / kDk + 1u) % 4u]));
    }
    if (rg == Regime::ExtremeDecay) {
        for (size_t i = 0; i < dec.size(); ++i) dec[i] = (i % 3u == 0u) ? 30.0f : ((i % 3u == 1u) ? -30.0f : dec[i]);
        for (size_t i = 0; i < beta.size(); ++i) beta[i] = (i % 4u == 0u) ? 40.0f : ((i % 4u == 1u) ? -40.0f : beta[i]);
    }
    const DeviceView dq = up_bf(g, q), dk = up_bf(g, k), dv = up_bf(g, v), ddec = up_bf(g, dec), dbt = up_bf(g, beta);
    const DeviceView dcu = up_i32(g, cu), din = up_i32(g, b.seq_in), dtok = up_i32(g, b.tok_out);

    const size_t             on = th * kDv;
    const std::vector<float> nan_out(on, std::numeric_limits<float>::quiet_NaN());
    const DeviceView         o_ref = up_bf(g, nan_out), o_w5 = up_bf(g, nan_out);
    const uint64_t           ws_bytes = nc_gdp_wy_w5_workspace_bytes(T, nh, S);
    const DeviceView         ws_all   = up_i32(g, std::vector<int32_t>(size_t(ws_bytes / 4u) + kGuardWords, kPoison));

    ST(launch_gdp_householder_step(g.st(), dq, dk, dv, ddec, dbt, dA, ddt, R.view(R.ref), dcu, din, dtok, o_ref, T, S, nh,
                                   kHr, kDk, kDv, kEps));
    ST(launch_nc_gdp_prefill_wmma_w5(g.st(), dq, dk, dv, ddec, dbt, dA, ddt, R.view(R.w5), dcu, din, dtok, o_w5,
                                     ws_all.slice(0, ws_bytes), T, S, nh, kHr, kDk, kDv, kEps));
    const auto ref = dn_bf(g, o_ref, on);
    const Cmp  co  = compare(dn_bf(g, o_w5, on), ref);
    check_gate("w5 gdp out", tag, co);

    const size_t rn = size_t(R.bytes / 4u);
    Cmp          worst;
    uint32_t     worst_rec = 0;
    for (uint32_t r = 0; r < R.n; ++r) {
        const Cmp c = compare(dn_f32(g, R.w5.slice(uint64_t(r) * R.bytes, R.bytes), rn),
                              dn_f32(g, R.ref.slice(uint64_t(r) * R.bytes, R.bytes), rn));
        if (!gate(c)) CHECK(false, "w5 gdp state [%s]: record %u fails the gate", tag, r);
        if (c.nonfinite > worst.nonfinite || c.rel_l2 > worst.rel_l2) {
            worst     = c;
            worst_rec = r;
        }
    }
    check_gate("w5 gdp state", tag, worst);

    const auto guard = dn_i32(g, ws_all.slice(ws_bytes, uint64_t(kGuardWords) * 4u), kGuardWords);
    const auto hit   = std::count_if(guard.begin(), guard.end(), [](int32_t x) { return x != kPoison; });
    CHECK(hit == 0, "w5 gdp [%s]: %lld workspace guard words overwritten", tag, (long long)hit);

    std::printf("  w5_gdp %-26s out: max_abs %.3e rel_l2 %.3e bf16 differ %llu/%zu | state: max_abs %.3e rel_l2 %.3e (rec %u)\n",
                tag, co.max_abs, co.rel_l2, (unsigned long long)co.differ, on, worst.max_abs, worst.rel_l2, worst_rec);

    if (with_w4) {
        const DeviceView o_w4 = up_bf(g, nan_out);
        ST(launch_gdp_householder_prefill_wmma(g.st(), dq, dk, dv, ddec, dbt, dA, ddt, R.view(R.w4), dcu, din, dtok, o_w4, T,
                                               S, nh, kHr, kDk, kDv, kEps));
        const Cmp c4 = compare(dn_bf(g, o_w4, on), ref);
        std::printf("  w4_gdp %-26s out: max_abs %.3e rel_l2 %.3e bf16 differ %llu/%zu nonfinite %llu (informational)\n", tag,
                    c4.max_abs, c4.rel_l2, (unsigned long long)c4.differ, on, (unsigned long long)c4.nonfinite);
    }
}

void make_decay(Rng& rng, uint32_t nh, Regime rg, std::vector<float>& A_log, std::vector<float>& dt_bias) {
    A_log.resize(nh);
    dt_bias.resize(nh);
    for (uint32_t h = 0; h < nh; ++h) {
        if (rg == Regime::Weak) {  // e^{log_decay} ~ 0.998 / token: errors accumulate over the whole sequence
            A_log[h]   = float(std::log(0.05 + 0.1 * rng.uni()));
            dt_bias[h] = float(-4.0 + 0.3 * rng.normal());
        } else if (rg == Regime::ExtremeDecay) {  // odd heads run past the -1e4 log-decay clamp
            A_log[h]   = (h & 1u) ? 14.0f : float(std::log(1.0 + 15.0 * rng.uni()));
            dt_bias[h] = float(0.5 * rng.normal());
        } else {
            A_log[h]   = float(std::log(1.0 + 15.0 * rng.uni()));
            dt_bias[h] = float(0.5 * rng.normal());
        }
    }
}

enum class Marks { Boundary, All };

// Launch 1: `lens` packed, sequence i reads record i when from_record[i] (else zero state). Final states go to record S + i,
// except sequence `in_place`, which overwrites its own input. Boundary snapshots (within each sequence): token 5
// (mid-chunk), 15 (chunk end), 16 (first of a chunk) and 2 len / 5; Marks::All snapshots every token.
// Launch 2 (chained, 19 + 5 tokens): restarts from the first snapshot of launch 1 and from the final record of the same
// sequence, with one more mid-chunk snapshot.
void run_case(GpuCtx& g, uint64_t seed, const char* tag, const std::vector<uint32_t>& lens, const std::vector<bool>& from_record,
              int32_t in_place, uint32_t nh, Regime rg, Marks marks, bool chain, bool with_w4) {
    Rng            rng(seed);
    const uint32_t S = uint32_t(lens.size());
    Batch          b;
    b.lens           = lens;
    int32_t next     = int32_t(2u * S);
    int32_t first    = -1;  // first snapshot record and the final record of the same sequence
    int32_t first_fn = -1;
    for (uint32_t i = 0; i < S; ++i) {
        b.seq_in.push_back(from_record[i] ? int32_t(i) : -1);
        const uint32_t len = lens[i];
        const int32_t  fin = int32_t(i) == in_place ? int32_t(i) : int32_t(S + i);
        for (uint32_t t = 0; t < len; ++t) {
            const bool snap = marks == Marks::All || t == 5u || t == 15u || t == 16u || t == len * 2u / 5u;
            int32_t    ro   = -1;
            if (t + 1u == len) {
                ro = fin;
            } else if (snap) {
                ro = next++;
                if (first < 0) {
                    first    = ro;
                    first_fn = fin;
                }
            }
            b.tok_out.push_back(ro);
        }
    }
    const int32_t c0 = next, c1 = next + 1, c2 = next + 2;  // records written by the chained launch
    const Records R  = make_records(g, rng, uint32_t(next) + 3u, S, nh);
    std::vector<float> A_log, dt_bias;
    make_decay(rng, nh, rg, A_log, dt_bias);
    const DeviceView dA = up_f32(g, A_log), ddt = up_f32(g, dt_bias);
    run_step(g, rng, tag, b, nh, rg, dA, ddt, R, with_w4);
    if (chain && first >= 0) {
        Batch c;
        c.lens    = {19u, 5u};
        c.seq_in  = {first, first_fn};
        c.tok_out.assign(24u, -1);
        c.tok_out[7]  = c0;
        c.tok_out[18] = c1;
        c.tok_out[23] = c2;
        char tag2[96];
        std::snprintf(tag2, sizeof(tag2), "%s chained", tag);
        run_step(g, rng, tag2, c, nh, rg, dA, ddt, R, false);
    }
    (void)g.st().synchronize();
    g.keep.clear();
}

void test_contract(GpuCtx& g) {
    static_assert(nc_gdp_wy_w5_workspace_bytes(2048u, 12u, 1u) <= (32ull << 20));
    static_assert(nc_gdp_wy_w5_workspace_bytes(2048u, 24u, 1u) <= (32ull << 20));
    static_assert(nc_gdp_wy_w5_chunk_slots(1u, 1u) == 1u && nc_gdp_wy_w5_chunk_slots(16u, 1u) == 1u &&
                  nc_gdp_wy_w5_chunk_slots(17u, 1u) == 2u);
    static_assert(nc_gdp_wmma_w5_supported(3u, 128u, 64u) && !nc_gdp_wmma_w5_supported(2u, 128u, 64u));

    // The slot bound must cover the exact chunk count of any split, including empty sequences.
    Rng rng(5199);
    for (uint32_t it = 0; it < 2000u; ++it) {
        const uint32_t S = 1u + uint32_t(rng.next() % 9u);
        uint32_t       T = 0, chunks = 0;
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t len = uint32_t(rng.next() % 50u);
            T += len;
            chunks += (len + 15u) / 16u;
        }
        CHECK(chunks <= nc_gdp_wy_w5_chunk_slots(T, S), "chunk slot bound: T %u S %u needs %u slots", T, S, chunks);
    }

    // Rejected before anything is enqueued: knob off -> Unsupported, short workspace -> InvalidArgument. T = 0 -> Ok.
    const uint32_t   T = 2u, nh = 1u;
    const DeviceView q = galloc(g, T * kDk * 2u), k = galloc(g, T * kHr * kDk * 2u), v = galloc(g, T * kHr * kDv * 2u);
    const DeviceView dec = galloc(g, T * 2u), beta = galloc(g, T * kHr * 2u), a = galloc(g, 4u), dt = galloc(g, 4u);
    const DeviceView st = galloc(g, kDv * kDk * 4u), cu = up_i32(g, {0, 2}), in = up_i32(g, {-1}), tok = up_i32(g, {-1, -1});
    const DeviceView out = galloc(g, T * kDv * 2u);
    const uint64_t   wb  = nc_gdp_wy_w5_workspace_bytes(T, nh, 1u);
    const DeviceView ws  = galloc(g, wb);
    auto launch = [&](uint32_t tokens, const DeviceView& w) {
        return launch_nc_gdp_prefill_wmma_w5(g.st(), q, k, v, dec, beta, a, dt, SlotStateView{st, uint64_t(kDv) * kDk * 4u}, cu,
                                             in, tok, out, w, tokens, 1u, nh, kHr, kDk, kDv, kEps);
    };
    CHECK(nc_gdp_wmma_w5_enabled(), "override 1 must enable w5");
    CHECK(launch(T, ws).ok(), "w5 must accept an exact-size workspace");
    CHECK(launch(T, ws.slice(0, wb - 16u)).code == ErrorCode::InvalidArgument, "w5 must reject a short workspace");
    CHECK(launch(0u, DeviceView{}).ok(), "w5 with num_tokens == 0 must be a no-op");
    nc_set_gdp_wmma_w5_override_for_test(0);
    CHECK(!nc_gdp_wmma_w5_enabled(), "override 0 must disable w5");
    CHECK(launch(T, ws).code == ErrorCode::Unsupported, "disabled w5 must return Unsupported");
    nc_set_gdp_wmma_w5_override_for_test(1);
    (void)g.st().synchronize();
    g.keep.clear();
}

void test_nc_w5_gdp_wy(GpuCtx& g) {
    nc_set_gdp_wmma_w5_override_for_test(1);
    test_contract(g);

    uint64_t seed = 5201;
    char     tag[96];
    // (a) x (b): single sequence, alternating decay regime, input state (record / zero) and in-place final record.
    uint32_t n = 0;
    for (uint32_t nh : {12u, 24u}) {
        for (uint32_t T : {1u, 15u, 16u, 17u, 64u, 256u, 1024u, 2048u}) {
            const Regime rg  = (n & 1u) ? Regime::Weak : Regime::Strong;
            const bool   rec = ((n >> 1) & 1u) != 0u;
            std::snprintf(tag, sizeof(tag), "nh%u T%u %s %s", nh, T, (n & 1u) ? "weak" : "strong", rec ? "rec" : "zero");
            run_case(g, seed++, tag, {T}, {rec}, rec ? 0 : -1, nh, rg, Marks::Boundary, /*chain=*/true, false);
            ++n;
        }
    }
    // (c) packed batches: zero state, in-place record, plain record, an empty sequence, 1-token and chunk-aligned lengths.
    const std::vector<uint32_t> packed = {17u, 40u, 0u, 1u, 48u, 31u};
    const std::vector<bool>     from   = {false, true, false, true, false, true};
    for (uint32_t nh : {12u, 24u}) {
        std::snprintf(tag, sizeof(tag), "nh%u packed weak", nh);
        run_case(g, seed++, tag, packed, from, 1, nh, Regime::Weak, Marks::Boundary, true, false);
        std::snprintf(tag, sizeof(tag), "nh%u packed strong", nh);
        run_case(g, seed++, tag, packed, from, 5, nh, Regime::Strong, Marks::Boundary, true, false);
    }
    // (d) a snapshot after EVERY token (full chunk, short chunk, both input kinds).
    run_case(g, seed++, "nh12 all-marked", {21u, 16u}, {false, true}, 1, 12u, Regime::Weak, Marks::All, true, false);
    // (e) extreme decay / saturated beta, near-zero and zero k / q rows.
    for (uint32_t nh : {12u, 24u}) {
        std::snprintf(tag, sizeof(tag), "nh%u extreme decay", nh);
        run_case(g, seed++, tag, {70u, 33u}, {true, false}, 0, nh, Regime::ExtremeDecay, Marks::Boundary, true, false);
        std::snprintf(tag, sizeof(tag), "nh%u near-zero k/q", nh);
        run_case(g, seed++, tag, {70u, 33u}, {true, false}, 0, nh, Regime::NearZero, Marks::Boundary, true, false);
    }
    // test_graph shapes, with the 1-pass kernel alongside.
    run_case(g, seed++, "graph T20 zero", {20u}, {false}, -1, 4u, Regime::Strong, Marks::Boundary, false, true);
    run_case(g, seed++, "graph T18 = 1 + 17", {1u, 17u}, {true, true}, 0, 4u, Regime::Strong, Marks::Boundary, false, true);

    nc_set_gdp_wmma_w5_override_for_test(-1);
}

} // namespace nc_w5
