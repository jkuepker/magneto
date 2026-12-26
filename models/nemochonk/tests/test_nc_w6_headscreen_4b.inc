// models/nemochonk/tests/test_nc_w6_headscreen_4b.inc -- [NC-W6] rigorous 4-bit FP8 HeadScreen over the per-row FP8
// lm_head (`launch_nc_fp8_hs4_build` / `launch_nc_fp8_head_screen_4b_argmax`, nemochonk_head_screen_4b.hip).
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp (2 lines):
//     #include "test_nc_w6_headscreen_4b.inc"   // FILE scope, after the closing `} // namespace` (next to the W4 gemv
//                                               // include); includes its header, then reopens the anonymous namespace
//                                               // and reuses Gpu, Rng, galloc, up_bf, dn_i32 / dn_f32 / dn_u8, CHECK, ST
//     {"nc_w6_headscreen_4b", [&] { test_nc_w6_headscreen_4b(g0); }},   // in `cases[]`
//
// The reference is ALWAYS launch_nc_gemv(FP8 lm_head, F32) + launch_nc_argmax_f32; ids and value BITS must be equal.
//   (a) M = 1..4; K = 3072 over several V (+ K = 256 / 1024 / 4096 and the production V = 131072); Gaussian /
//       clustered / near-tie / adversarial weights; random, planted, residual-aligned (the Cauchy-Schwarz worst case),
//       zero, tiny, huge, NaN and inf queries. Also: eps_row >= the FP64 residual of the stored codes, ub >= every
//       exact logit, lb <= the exact maximum (the rigor properties).
//   (b) forced fallback: 64 vs 65 vs 200 tied candidates, zero candidates (fault-injected table), knob off.
//   (c) candidate counts at V = 131072 as a function of cos(x, winning row), and the measured step time of the screen
//       vs GEMV + argmax (printed, not asserted). Asserted: at cos >= 0.20 no overflow and median <= 16.
//   (d) HipGraph capture + replays with changing x (overflow flags must follow each replay).

#include "nemochonk_head_screen_4b.hpp"

#include <chrono>

namespace {

struct NcTHs4Override {
    explicit NcTHs4Override(int mode) { nc_set_head_screen_4b_w6_override_for_test(mode); }
    ~NcTHs4Override() { nc_set_head_screen_4b_w6_override_for_test(-1); }
    NcTHs4Override(const NcTHs4Override&)            = delete;
    NcTHs4Override& operator=(const NcTHs4Override&) = delete;
};

float nc_t_hs4_dec(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 0xF && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const float v = e != 0 ? std::ldexp(float(8 + m), e - 10) : std::ldexp(float(m), -9);
    return (b & 0x80u) != 0u ? -v : v;
}

uint8_t nc_t_hs4_enc(double v) {
    const uint32_t sign = std::signbit(v) ? 0x80u : 0u;
    const double   a    = std::min(std::fabs(v), 448.0);
    if (a < 0.015625) {
        const uint32_t m = uint32_t(std::nearbyint(a * 512.0));
        return uint8_t(sign | (m >= 8u ? 8u : m));
    }
    int ex = 0;
    (void)std::frexp(a, &ex);
    int    e  = ex - 1;
    double mm = std::nearbyint(std::ldexp(a, 3 - e));
    if (mm >= 16.0) {
        ++e;
        mm = 8.0;
    }
    return uint8_t(sign | (uint32_t(e + 7) << 3) | (uint32_t(mm) - 8u));
}

// Host copy + device copies of one lm_head, its table, and every per-step buffer.
struct NcTHs4 {
    uint32_t             V = 0, K = 0;
    std::vector<uint8_t> q;
    std::vector<float>   s;
    DeviceView           dq, ds, table, scratch, dx, dlg, ref_ids, ref_vals, ids, vals;
};

// Unit-variance Gaussian samples from a table (400 M weights must stay cheap on the host).
struct NcTHs4Gauss {
    std::vector<float> t;
    explicit NcTHs4Gauss(Rng& r) : t(65536) {
        for (float& v : t) v = float(r.normal());
    }
    float operator()(Rng& r) const { return t[r.next() >> 48]; }
};

std::vector<float> nc_t_hs4_gauss_rows(Rng& r, uint32_t V, uint32_t K) {
    const NcTHs4Gauss  g(r);
    std::vector<float> w(size_t(V) * K);
    for (float& v : w) v = 0.02f * g(r);
    return w;
}

// Per-row E4M3FN quantization, as the engine does it: scale = amax / 448, q = e4m3(w * 448 / amax).
void nc_t_hs4_quantize(const std::vector<float>& w, NcTHs4& h) {
    h.q.assign(size_t(h.V) * h.K, 0u);
    h.s.assign(h.V, 0.0f);
    for (uint32_t v = 0; v < h.V; ++v) {
        float amax = 0.0f;
        for (uint32_t k = 0; k < h.K; ++k) amax = std::max(amax, std::fabs(w[size_t(v) * h.K + k]));
        if (!(amax > 0.0f)) continue;
        const float inv = 448.0f / amax;
        h.s[v]          = amax / 448.0f;
        for (uint32_t k = 0; k < h.K; ++k) h.q[size_t(v) * h.K + k] = nc_t_hs4_enc(double(w[size_t(v) * h.K + k] * inv));
    }
}

// The production-sized head, generated straight in FP8.
void nc_t_hs4_prod_head(Rng& rng, NcTHs4& h) {
    h.V = 131072u, h.K = 3072u;
    const NcTHs4Gauss    gs(rng);
    std::vector<uint8_t> lut(65536);
    for (size_t i = 0; i < lut.size(); ++i) lut[i] = nc_t_hs4_enc(double(gs.t[i]) * 100.0);
    h.q.resize(size_t(h.V) * h.K);
    for (uint8_t& b : h.q) b = lut[rng.next() >> 48];
    h.s.resize(h.V);
    for (float& s : h.s) s = float(2e-4 * (0.8 + 0.4 * rng.uni()));
}

// Uploads q / s, allocates every buffer and builds the table. false on failure (already counted).
bool nc_t_hs4_setup(Gpu& g, NcTHs4& h) {
    const int before = g_fail;
    h.dq             = galloc(g, h.q.size());
    h.ds             = galloc(g, uint64_t(h.V) * 4u);
    h.table          = galloc(g, nc_fp8_hs4_table_bytes(h.V, h.K));
    h.scratch        = galloc(g, nc_fp8_hs4_scratch_bytes(kNcHs4MaxRows, h.V));
    h.dx             = galloc(g, uint64_t(kNcHs4MaxRows) * h.K * 2u);
    h.dlg            = galloc(g, uint64_t(kNcHs4MaxRows) * h.V * 4u);
    h.ref_ids        = galloc(g, 16u);
    h.ref_vals       = galloc(g, 16u);
    h.ids            = galloc(g, 16u);
    h.vals           = galloc(g, 16u);
    const bool ok    = h.dq.valid() && h.ds.valid() && h.table.valid() && h.scratch.valid() && h.dx.valid() &&
                    h.dlg.valid() && h.vals.valid();
    CHECK(ok, "nc_w6 hs4: device allocation failed (V=%u K=%u)", h.V, h.K);
    if (!ok) return false;
    CHECK(g.st().upload_sync(h.q.data(), h.dq, h.q.size()).ok(), "nc_w6 hs4: upload q");
    CHECK(g.st().upload_sync(h.s.data(), h.ds, uint64_t(h.V) * 4u).ok(), "nc_w6 hs4: upload scale");
    const Status st = launch_nc_fp8_hs4_build(g.st(), h.dq, h.ds, h.V, h.K, h.table);
    CHECK(st.ok(), "nc_w6 hs4: build -> %s", st.message.c_str());
    return g_fail == before;
}

// w_approx[k] of row v from the downloaded table.
double nc_t_hs4_approx(const std::vector<uint8_t>& raw, const NcFp8Hs4TableLayout& t, uint32_t K, uint32_t v,
                       uint32_t k) {
    uint32_t word = 0u, p = 0u;
    std::memcpy(&word, raw.data() + t.codes + (uint64_t(v) * (K / 8u) + k / 8u) * 4u, 4u);
    std::memcpy(&p, raw.data() + t.params + (uint64_t(v) * (K / kNcHs4Group) + k / kNcHs4Group) * 4u, 4u);
    const uint32_t e    = k % 8u;
    const uint32_t code = (word >> (8u * (e % 4u) + (e < 4u ? 0u : 4u))) & 15u;
    return double(bf2f(uint16_t(p & 0xFFFFu))) + double(bf2f(uint16_t(p >> 16))) * double(code);
}

// eps_row >= ||s q - s w_approx||_2 of the STORED codes (FP64) and tight, bound >= eps_row; returns the mean
// eps / ||s q|| over finite non-zero rows.
double nc_t_hs4_check_table(Gpu& g, const NcTHs4& h, const char* name) {
    const NcFp8Hs4TableLayout  t   = nc_fp8_hs4_table_layout(h.V, h.K);
    const std::vector<uint8_t> raw = dn_u8(g, h.table, t.bytes);
    uint64_t                   low = 0, loose = 0, bound_low = 0, n = 0;
    double                     ratio = 0.0;
    for (uint32_t v = 0; v < h.V; ++v) {
        float bound = 0.0f, eps = 0.0f;
        std::memcpy(&bound, raw.data() + t.meta + uint64_t(v) * 8u, 4u);
        std::memcpy(&eps, raw.data() + t.eps + uint64_t(v) * 4u, 4u);
        double sse = 0.0, nq = 0.0;
        for (uint32_t k = 0; k < h.K; ++k) {
            const double q = double(nc_t_hs4_dec(h.q[size_t(v) * h.K + k]));
            const double d = q - nc_t_hs4_approx(raw, t, h.K, v, k);
            sse += d * d;
            nq += q * q;
        }
        if (!std::isfinite(sse) || !std::isfinite(h.s[v]) || std::fabs(double(h.s[v])) > 1.0e15) {
            low += std::isinf(eps) && std::isinf(bound) ? 0u : 1u;
            continue;
        }
        const double res = std::fabs(double(h.s[v])) * std::sqrt(sse);
        low += double(eps) >= res * (1.0 - 1e-12) ? 0u : 1u;
        loose += double(eps) <= res * (1.0 + 1e-5) + 1e-30 ? 0u : 1u;
        bound_low += bound >= eps ? 0u : 1u;
        if (nq > 0.0 && h.s[v] != 0.0f) {
            ratio += std::sqrt(sse / nq);
            ++n;
        }
    }
    CHECK(low == 0u, "nc_w6 hs4 [%s]: %llu rows with eps_row below the true residual", name, (unsigned long long)low);
    CHECK(loose == 0u, "nc_w6 hs4 [%s]: %llu rows with eps_row loose by > 1e-5", name, (unsigned long long)loose);
    CHECK(bound_low == 0u, "nc_w6 hs4 [%s]: %llu rows with bound < eps_row", name, (unsigned long long)bound_low);
    return n != 0u ? ratio / double(n) : 0.0;
}

struct NcTHs4Stats {
    std::array<int32_t, 4> overflow{};
    std::array<int32_t, 4> count{};
};

// Reference (full GEMV + argmax) for the x currently in h.dx.
void nc_t_hs4_reference(Gpu& g, const NcTHs4& h, uint32_t M) {
    NcGemvSeg s;
    s.w       = h.dq;
    s.scale   = h.ds;
    s.out     = h.dlg;
    s.n       = h.V;
    s.ldc     = h.V;
    s.fp8     = true;
    s.out_f32 = true;
    ST(launch_nc_gemv(g.st(), h.dx, M, h.K, &s, 1u));
    ST(launch_nc_argmax_f32(g.st(), h.dlg, M, h.V, h.V, h.ref_ids, h.ref_vals));
}

void nc_t_hs4_compare(Gpu& g, const NcTHs4& h, const char* name, uint32_t M) {
    const std::vector<int32_t> ri = dn_i32(g, h.ref_ids, M), hi = dn_i32(g, h.ids, M);
    const std::vector<int32_t> rv = dn_i32(g, h.ref_vals, M), hv = dn_i32(g, h.vals, M);  // value BITS
    for (uint32_t m = 0; m < M; ++m) {
        CHECK(ri[m] == hi[m] && rv[m] == hv[m],
              "nc_w6 hs4 [%s] V=%u K=%u M=%u row %u: screen (id %d, bits 0x%08x) != full (id %d, bits 0x%08x)", name,
              h.V, h.K, M, m, hi[m], uint32_t(hv[m]), ri[m], uint32_t(rv[m]));
    }
}

NcTHs4Stats nc_t_hs4_stats(Gpu& g, const NcTHs4& h, uint32_t M) {
    const NcFp8Hs4ScratchLayout l = nc_fp8_hs4_scratch_layout(M, h.V);
    const std::vector<int32_t>  o = dn_i32(g, h.scratch.slice(l.overflow, 16u), 4u);
    const std::vector<int32_t>  c = dn_i32(g, h.scratch.slice(l.count, 16u), 4u);
    NcTHs4Stats                 st;
    for (uint32_t m = 0; m < M; ++m) {
        st.overflow[m] = o[m];
        st.count[m]    = c[m];
    }
    return st;
}

Status nc_t_hs4_launch(Gpu& g, const NcTHs4& h, uint32_t M) {
    return launch_nc_fp8_head_screen_4b_argmax(g.st(), h.dx, M, h.K, h.dq, h.ds, h.V, h.table, h.scratch, h.ids, h.vals);
}

void nc_t_hs4_set_x(Gpu& g, const NcTHs4& h, const std::vector<float>& x) {
    const DeviceView up = up_bf(g, x);
    CHECK(g.st().copy_d2d_async(up, h.dx.slice(0, x.size() * 2u), x.size() * 2u).ok(), "nc_w6 hs4: copy x");
}

// One eager step on x [M, K]: screen, reference, 0-bit-diff, and (screen on) ub >= every exact logit, lb <= max.
NcTHs4Stats nc_t_hs4_step(Gpu& g, const NcTHs4& h, const char* name, const std::vector<float>& x, uint32_t M,
                          bool check_ub) {
    nc_t_hs4_set_x(g, h, x);
    (void)g.st().memset_async(h.ids, 0xABu, 16u);
    (void)g.st().memset_async(h.vals, 0xABu, 16u);
    const Status st = nc_t_hs4_launch(g, h, M);
    CHECK(st.ok(), "nc_w6 hs4 [%s]: launch -> %s", name, st.message.c_str());
    nc_t_hs4_reference(g, h, M);
    nc_t_hs4_compare(g, h, name, M);
    const NcTHs4Stats stats = nc_t_hs4_stats(g, h, M);
    if (check_ub && nc_head_screen_4b_w6_enabled()) {
        const NcFp8Hs4ScratchLayout l    = nc_fp8_hs4_scratch_layout(M, h.V);
        const std::vector<float>    ub   = dn_f32(g, h.scratch.slice(l.ub, uint64_t(M) * h.V * 4u), size_t(M) * h.V);
        const std::vector<float>    ref  = dn_f32(g, h.dlg, size_t(M) * h.V);
        const std::vector<float>    lb   = dn_f32(g, h.scratch.slice(l.lb, 16u), 4u);
        const std::vector<float>    info = dn_f32(g, h.scratch.slice(l.xinfo, 64u), 16u);
        for (uint32_t m = 0; m < M; ++m) {
            if (info[4u * m + 1u] == 0.0f) {  // rejected x: must take the full scan
                CHECK(stats.overflow[m] == 1, "nc_w6 hs4 [%s] row %u: rejected x without overflow", name, m);
                continue;
            }
            uint64_t bad = 0;
            float    mx  = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0; v < h.V; ++v) {
                const size_t i = size_t(m) * h.V + v;
                bad += ref[i] > ub[i] ? 1u : 0u;
                if (ref[i] > mx) mx = ref[i];
            }
            CHECK(bad == 0u, "nc_w6 hs4 [%s] row %u: %llu exact logits above their upper bound", name, m,
                  (unsigned long long)bad);
            CHECK(!(lb[m] > mx), "nc_w6 hs4 [%s] row %u: lb %g above the exact maximum %g", name, m, lb[m], mx);
        }
    }
    return stats;
}

// x = norm * (c * row_t / ||row_t|| + sqrt(1 - c^2) * n / ||n||): cos(x, row t) ~ c.
void nc_t_hs4_planted(Rng& r, const NcTHs4& h, uint32_t t, double c, float* out, double norm = 40.0) {
    std::vector<double> a(h.K), n(h.K);
    double              na = 0.0, nn = 0.0;
    for (uint32_t k = 0; k < h.K; ++k) {
        a[k] = double(nc_t_hs4_dec(h.q[size_t(t) * h.K + k]));
        n[k] = r.normal();
        na += a[k] * a[k];
        nn += n[k] * n[k];
    }
    const double sa = c / std::sqrt(std::max(na, 1e-30)), sn = std::sqrt(1.0 - c * c) / std::sqrt(nn);
    for (uint32_t k = 0; k < h.K; ++k) out[k] = float(norm * (sa * a[k] + sn * n[k]));
}

// Query kinds: 0 random, 1 planted (cos 0.8), 2 planted (cos 0.2), 3 residual-aligned (x along q - w_approx of row t,
// where Cauchy-Schwarz is tight), 4 zero, 5 tiny, 6 huge, 7 NaN, 8 inf.
std::vector<float> nc_t_hs4_queries(Gpu& g, Rng& r, const NcTHs4& h, const std::array<int, 4>& kind, uint32_t M,
                                    uint32_t t) {
    const NcFp8Hs4TableLayout tl = nc_fp8_hs4_table_layout(h.V, h.K);
    std::vector<uint8_t>      raw;
    std::vector<float>        x(size_t(M) * h.K, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        float* row = x.data() + size_t(m) * h.K;
        switch (kind[m]) {
            case 1: nc_t_hs4_planted(r, h, t, 0.8, row); break;
            case 2: nc_t_hs4_planted(r, h, t, 0.2, row); break;
            case 3:
                if (raw.empty()) raw = dn_u8(g, h.table, tl.bytes);
                for (uint32_t k = 0; k < h.K; ++k) {
                    row[k] = float(double(nc_t_hs4_dec(h.q[size_t(t) * h.K + k])) - nc_t_hs4_approx(raw, tl, h.K, t, k));
                }
                break;
            case 4: break;
            default: {
                const double sd = kind[m] == 5 ? 1e-30 : kind[m] == 6 ? 1e24 : 1.0;
                for (uint32_t k = 0; k < h.K; ++k) row[k] = float(sd * r.normal());
                if (kind[m] == 7) row[h.K / 2u] = std::numeric_limits<float>::quiet_NaN();
                if (kind[m] == 8) row[h.K / 3u] = std::numeric_limits<float>::infinity();
                break;
            }
        }
    }
    return x;
}

void nc_t_hs4_all_queries(Gpu& g, Rng& rng, const NcTHs4& h, const char* name, uint32_t t) {
    const std::array<std::array<int, 4>, 4> sets = {{{0, 1, 2, 3}, {1, 1, 1, 1}, {4, 1, 5, 6}, {7, 1, 8, 3}}};
    for (size_t si = 0; si < sets.size(); ++si) {
        for (uint32_t M : {1u, 2u, 3u, 4u}) {
            if (si != 0u && (M == 3u || M == 1u)) continue;
            // rotate the kinds for M = 1 so it does not always see the same one
            std::array<int, 4> kind{};
            for (uint32_t m = 0; m < 4u; ++m) kind[m] = sets[si][(m + (M == 1u ? 1u : 0u)) % 4u];
            const std::vector<float> x = nc_t_hs4_queries(g, rng, h, kind, M, t);
            (void)nc_t_hs4_step(g, h, name, x, M, true);
        }
    }
}

// ---- (a) distributions x shapes -------------------------------------------------------------------------------------
void nc_t_hs4_exactness(Gpu& g) {
    Rng rng(6601);
    struct Shape {
        uint32_t V, K;
    };
    const Shape       shapes[]  = {{1u, 3072u},    {37u, 3072u},    {64u, 3072u},   {65u, 3072u},
                                   {1023u, 3072u}, {4103u, 3072u},  {8000u, 3072u}, {20000u, 3072u},
                                   {3000u, 256u},  {3000u, 1024u},  {2000u, 4096u}};
    static const char* names[] = {"gaussian", "clustered", "near-tie", "adversarial"};
    for (const Shape& sh : shapes) {
        for (int dist = 0; dist < 4; ++dist) {
            // the large / off-nominal shapes run two distributions, K = 3072 small and mid shapes all four
            if ((sh.V == 20000u || sh.K != 3072u) && (dist == 1 || dist == 2)) continue;
            NcTHs4 h;
            h.V = sh.V, h.K = sh.K;
            const uint32_t     t = sh.V > 7u ? 7u : 0u;
            std::vector<float> w = nc_t_hs4_gauss_rows(rng, h.V, h.K);
            if (dist == 1) {  // clustered: 8 centroids + 2 % noise (many near-equal logits)
                const std::vector<float> c = nc_t_hs4_gauss_rows(rng, 8u, h.K);
                for (uint32_t v = 0; v < h.V; ++v) {
                    for (uint32_t k = 0; k < h.K; ++k) {
                        float& x = w[size_t(v) * h.K + k];
                        x        = c[size_t(v % 8u) * h.K + k] + 0.02f * x;
                    }
                }
            } else if (dist == 2) {  // near-tie: copies of row t, plus copies that differ in one element
                for (uint32_t i = 0; i < 24u && i + 40u < h.V; ++i) {
                    const uint32_t v = i < 7u ? i : 40u + i;  // some copies BELOW t: the lowest id must win
                    std::copy_n(w.begin() + size_t(t) * h.K, h.K, w.begin() + size_t(v) * h.K);
                    if (i >= 16u) w[size_t(v) * h.K + (i * 97u) % h.K] *= 1.25f;
                }
            } else if (dist == 3) {  // adversarial: outliers, sparse / constant / zero rows, wild magnitudes
                for (uint32_t v = 0; v < h.V; ++v) {
                    float* row = w.data() + size_t(v) * h.K;
                    if (v % 11u == 1u) row[v % h.K] = 3.0f;  // one outlier squeezes the whole E4M3 range
                    if (v % 13u == 2u) std::fill_n(row, h.K, 0.0f);
                    if (v % 17u == 3u) std::fill_n(row, h.K, 0.01f);
                    if (v % 19u == 4u) {
                        for (uint32_t k = 0; k < h.K; ++k) row[k] = k % 64u == 0u ? row[k] : 0.0f;
                    }
                    if (v % 23u == 5u) {
                        const float m = std::ldexp(1.0f, int(v % 31u) - 20);
                        for (uint32_t k = 0; k < h.K; ++k) row[k] *= m;
                    }
                }
            }
            nc_t_hs4_quantize(w, h);
            if (dist == 3) {
                for (uint32_t v = 0; v < h.V; ++v) {
                    if (v % 401u == 100u) h.q[size_t(v) * h.K + 5u] = 0x7Fu;  // NaN code
                    if (v % 997u == 500u) h.s[v] = 1.0e20f;                   // huge scale
                    if (v % 1999u == 1500u) h.s[v] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            if (!nc_t_hs4_setup(g, h)) return;
            const double eps_rel = nc_t_hs4_check_table(g, h, names[dist]);
            if (dist == 0 && sh.V == 4103u) {
                std::printf("  nc_w6 hs4: gaussian V=%u K=%u mean eps_row / ||w|| = %.4f\n", h.V, h.K, eps_rel);
                CHECK(eps_rel < 0.125, "nc_w6 hs4: 4-bit residual too large (%.4f)", eps_rel);
            }
            nc_t_hs4_all_queries(g, rng, h, names[dist], t);
            (void)g.st().synchronize();
            g.keep.clear();
        }
    }
}

// ---- (b) forced fallback --------------------------------------------------------------------------------------------
void nc_t_hs4_overflow(Gpu& g) {
    Rng            rng(6603);
    const uint32_t t = 900u;
    for (uint32_t copies : {64u, 65u, 200u}) {
        NcTHs4 h;
        h.V = 4096u, h.K = 3072u;
        std::vector<float> w = nc_t_hs4_gauss_rows(rng, h.V, h.K);
        for (uint32_t i = 1; i < copies; ++i) {
            std::copy_n(w.begin() + size_t(t) * h.K, h.K, w.begin() + size_t(100u + 3u * i) * h.K);
        }
        nc_t_hs4_quantize(w, h);
        if (!nc_t_hs4_setup(g, h)) return;
        for (uint32_t M : {1u, 2u, 4u}) {
            std::vector<float> x(size_t(M) * h.K);
            for (uint32_t m = 0; m < M; ++m) {  // even rows hit the tied group, odd rows a single row
                nc_t_hs4_planted(rng, h, m % 2u == 0u ? t : 2501u, 0.9, x.data() + size_t(m) * h.K);
            }
            const NcTHs4Stats st = nc_t_hs4_step(g, h, "overflow", x, M, true);
            for (uint32_t m = 0; m < M; ++m) {
                const int32_t want_n   = m % 2u == 0u ? int32_t(copies) : 1;
                const int32_t want_ovf = want_n > int32_t(kNcHs4CandCap) ? 1 : 0;
                CHECK(st.count[m] == want_n && st.overflow[m] == want_ovf,
                      "nc_w6 hs4 copies=%u M=%u row %u: count %d overflow %d (want %d / %d)", copies, M, m, st.count[m],
                      st.overflow[m], want_n, want_ovf);
            }
        }
        if (copies == 64u) {
            // Knob off: every row is full-scanned and the table is not read.
            nc_set_head_screen_4b_w6_override_for_test(0);
            std::vector<float> x(size_t(4) * h.K);
            for (uint32_t m = 0; m < 4u; ++m) nc_t_hs4_planted(rng, h, t, 0.9, x.data() + size_t(m) * h.K);
            const NcTHs4Stats st = nc_t_hs4_step(g, h, "knob off", x, 4u, false);
            for (uint32_t m = 0; m < 4u; ++m) CHECK(st.overflow[m] == 1, "nc_w6 hs4 knob off: row %u screened", m);
            nc_set_head_screen_4b_w6_override_for_test(1);
            // Zero candidates cannot happen with a valid table: inject bound = -1e30 (ub < lb for every row) and
            // require the hardened count == 0 -> full scan path.
            const NcFp8Hs4TableLayout tl = nc_fp8_hs4_table_layout(h.V, h.K);
            std::vector<float>        meta(size_t(h.V) * 2u);
            for (uint32_t v = 0; v < h.V; ++v) {
                meta[2u * v]      = -1.0e30f;
                meta[2u * v + 1u] = h.s[v];
            }
            CHECK(g.st().upload_sync(meta.data(), h.table.slice(tl.meta, uint64_t(h.V) * 8u), uint64_t(h.V) * 8u).ok(),
                  "nc_w6 hs4: upload faulted meta");
            const NcTHs4Stats z = nc_t_hs4_step(g, h, "zero candidates", x, 4u, false);
            for (uint32_t m = 0; m < 4u; ++m) {
                CHECK(z.count[m] == 0 && z.overflow[m] == 1, "nc_w6 hs4 zero-cand row %u: count %d overflow %d", m,
                      z.count[m], z.overflow[m]);
            }
        }
        (void)g.st().synchronize();
        g.keep.clear();
    }
}

// ---- (c) candidate counts + step time at the production shape -------------------------------------------------------
void nc_t_hs4_candidates(Gpu& g) {
    Rng    rng(6604);
    NcTHs4 h;
    nc_t_hs4_prod_head(rng, h);
    CHECK(nc_fp8_hs4_table_bytes(h.V, h.K) <= (216ull << 20), "nc_w6 hs4: table above 216 MiB");
    if (!nc_t_hs4_setup(g, h)) return;
    for (uint32_t M : {1u, 4u}) {  // planted near the end of the vocab: every filter block / full-scan tail is covered
        const std::vector<float> x  = nc_t_hs4_queries(g, rng, h, {1, 1, 0, 1}, M, h.V - 3u);
        const NcTHs4Stats        st = nc_t_hs4_step(g, h, "prod planted", x, M, true);
        CHECK(st.overflow[0] == 0 && st.count[0] >= 1, "nc_w6 hs4 [prod]: planted row overflowed (count %d)",
              st.count[0]);
    }
    for (double c : {0.0, 0.08, 0.12, 0.15, 0.20, 0.25, 0.30}) {
        std::vector<int32_t> counts;
        uint32_t             over = 0;
        for (uint32_t it = 0; it < 8u; ++it) {
            std::vector<float> x(size_t(4) * h.K);
            for (uint32_t m = 0; m < 4u; ++m) {
                nc_t_hs4_planted(rng, h, uint32_t(rng.next() % h.V), c, x.data() + size_t(m) * h.K);
            }
            const NcTHs4Stats st = nc_t_hs4_step(g, h, "candidates", x, 4u, false);
            for (uint32_t m = 0; m < 4u; ++m) {
                counts.push_back(st.count[m]);
                over += st.overflow[m] != 0 ? 1u : 0u;
            }
        }
        std::sort(counts.begin(), counts.end());
        const int32_t med = counts[counts.size() / 2u];
        std::printf("  nc_w6 hs4 candidates (V=%u K=%u gaussian) cos=%.2f: median %d max %d overflow %u/%zu\n", h.V, h.K,
                    c, med, counts.back(), over, counts.size());
        if (c >= 0.20) {
            CHECK(med <= 16, "nc_w6 hs4: cos %.2f median too high (%d)", c, med);
        }
        if (c >= 0.25) {
            CHECK(over == 0u, "nc_w6 hs4: cos %.2f must not overflow (overflow %u)", c, over);
        }
    }
    // Step time (host wall clock over back-to-back launches): screen that prunes, screen that overflows, GEMV + argmax.
    for (uint32_t M : {1u, 4u}) {
        double us[3] = {0.0, 0.0, 0.0};
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> x(size_t(M) * h.K);
            for (uint32_t m = 0; m < M; ++m) {
                nc_t_hs4_planted(rng, h, 1234u + m, mode == 1 ? 0.0 : 0.30, x.data() + size_t(m) * h.K);
            }
            nc_t_hs4_set_x(g, h, x);
            constexpr int kIters = 50;
            auto          run    = [&](int n) {
                for (int i = 0; i < n; ++i) {
                    if (mode == 2) {
                        nc_t_hs4_reference(g, h, M);
                    } else {
                        CHECK(nc_t_hs4_launch(g, h, M).ok(), "nc_w6 hs4: timed launch");
                    }
                }
                (void)g.st().synchronize();
            };
            run(3);
            const auto t0 = std::chrono::steady_clock::now();
            run(kIters);
            const auto t1 = std::chrono::steady_clock::now();
            us[mode]      = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        }
        std::printf("  nc_w6 hs4 step us (V=%u K=%u M=%u): screen %.1f, screen+overflow %.1f, gemv+argmax %.1f\n", h.V,
                    h.K, M, us[0], us[1], us[2]);
    }
}

// ---- (d) HipGraph capture + replay ------------------------------------------------------------------------------------
void nc_t_hs4_graph(Gpu& g) {
    Rng    rng(6605);
    NcTHs4 h;
    h.V = 4096u, h.K = 3072u;
    nc_t_hs4_quantize(nc_t_hs4_gauss_rows(rng, h.V, h.K), h);
    if (!nc_t_hs4_setup(g, h)) return;
    for (uint32_t M : {1u, 4u}) {
        std::unique_ptr<HipGraphExec> exec;
        ST(g.st().begin_capture());
        const Status st = nc_t_hs4_launch(g, h, M);
        ST(g.st().end_capture(&exec));  // always closed, also when the launcher failed
        ST(st);
        CHECK(exec != nullptr && exec->valid(), "nc_w6 hs4 graph: invalid exec");
        if (exec == nullptr) return;
        // planted (screen path) -> random (overflow) -> planted again -> mixed rows
        const std::array<std::array<int, 4>, 4> sets = {{{1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, {0, 1, 4, 1}}};
        for (size_t si = 0; si < sets.size(); ++si) {
            const uint32_t t = uint32_t(100u + 911u * si);
            nc_t_hs4_set_x(g, h, nc_t_hs4_queries(g, rng, h, sets[si], M, t));
            ST(g.st().memset_async(h.ids, 0xABu, 16u));
            ST(g.st().memset_async(h.vals, 0xABu, 16u));
            ST(g.st().launch_graph(*exec));
            nc_t_hs4_reference(g, h, M);
            nc_t_hs4_compare(g, h, "graph replay", M);
            const NcTHs4Stats got = nc_t_hs4_stats(g, h, M);
            for (uint32_t m = 0; m < M; ++m) {
                const int32_t want = sets[si][m] == 1 ? 0 : 1;
                CHECK(got.overflow[m] == want, "nc_w6 hs4 graph set %zu row %u: overflow %d (want %d)", si, m,
                      got.overflow[m], want);
            }
        }
        (void)g.st().synchronize();
    }
}

void test_nc_w6_headscreen_4b(Gpu& g) {
    const NcTHs4Override on(1);
    auto drain = [&g] {
        (void)g.st().synchronize();
        g.keep.clear();
    };
    nc_t_hs4_exactness(g);
    drain();
    nc_t_hs4_overflow(g);
    drain();
    nc_t_hs4_candidates(g);
    drain();
    nc_t_hs4_graph(g);
    drain();
}

} // namespace
