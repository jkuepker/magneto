// models/nemochonk/tests/test_nc_w5_headscreen.inc -- [NC-W5] rigorous FP8 HeadScreen over the per-row FP8 lm_head
// (`launch_nc_fp8_hs_build` / `launch_nc_fp8_head_screen_argmax`, nemochonk_linear.hip).
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp (2 lines):
//     #include "test_nc_w5_headscreen.inc"   // INSIDE the anonymous namespace, right before its closing `} // namespace`
//                                            // reuses Gpu, Rng, galloc, up_bf, dn_i32 / dn_f32 / dn_u8, CHECK, ST
//     {"nc_w5_headscreen", [&] { test_nc_w5_headscreen(g0); }},   // in `cases[]`
//
// The reference is ALWAYS launch_nc_gemv(FP8 lm_head, F32) + launch_nc_argmax_f32; ids and value BITS must be equal.
//   (a) M = 1..4; K = 3072 over several V (+ K = 256 / 1024 / 4096 for the other lane-group widths and the LDS limit, and
//       the production V = 131072 shape); Gaussian / clustered / near-tie / adversarial weights; random, planted,
//       quantization-error-aligned (the Cauchy-Schwarz worst case), zero, tiny, huge, NaN and inf queries.
//       Also: eps_row >= the FP64 residual of the stored codes, and ub >= every exact logit (the rigor properties).
//   (b) forced overflow: exactly 64 vs 65 tied candidates, overflow and non-overflow rows mixed in one step, knob off.
//   (c) candidate counts on Gaussian weights as a function of cos(x, winning row). The screen prunes only above
//       cos ~ 0.4 (2-bit residual ~0.35 ||w||, Cauchy-Schwarz); random queries keep every row. Printed, and asserted
//       only for planted winners (cos 0.75).
//   (d) HipGraph capture + replays with changing x (overflow flags must follow each replay).

using GpuCtx = Gpu;

struct NcTHsOverride {
    explicit NcTHsOverride(int mode) { nc_set_head_screen_w5_override_for_test(mode); }
    ~NcTHsOverride() { nc_set_head_screen_w5_override_for_test(-1); }
    NcTHsOverride(const NcTHsOverride&)            = delete;
    NcTHsOverride& operator=(const NcTHsOverride&) = delete;
};

float nc_t_hs_dec(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 0xF && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const float v = e != 0 ? std::ldexp(float(8 + m), e - 10) : std::ldexp(float(m), -9);
    return (b & 0x80u) != 0u ? -v : v;
}

uint8_t nc_t_hs_enc(double v) {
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
struct NcTHs {
    uint32_t             V = 0, K = 0;
    std::vector<uint8_t> q;
    std::vector<float>   s;
    DeviceView           dq, ds, table, scratch, dx, dlg, ref_ids, ref_vals, ids, vals;
};

// Unit-variance Gaussian samples from a small table (400 M weights must stay cheap on the host).
struct NcTGauss {
    std::vector<float> t;
    explicit NcTGauss(Rng& r) : t(65536) {
        for (float& v : t) v = float(r.normal());
    }
    float operator()(Rng& r) const { return t[r.next() >> 48]; }
};

std::vector<float> nc_t_hs_gauss_rows(Rng& r, uint32_t V, uint32_t K) {
    const NcTGauss     g(r);
    std::vector<float> w(size_t(V) * K);
    for (float& v : w) v = 0.02f * g(r);
    return w;
}

// Per-row E4M3FN quantization, exactly the engine's: scale = amax / 448, q = e4m3(w * 448 / amax).
void nc_t_hs_quantize(const std::vector<float>& w, NcTHs& h) {
    h.q.assign(size_t(h.V) * h.K, 0u);
    h.s.assign(h.V, 0.0f);
    for (uint32_t v = 0; v < h.V; ++v) {
        float amax = 0.0f;
        for (uint32_t k = 0; k < h.K; ++k) amax = std::max(amax, std::fabs(w[size_t(v) * h.K + k]));
        if (!(amax > 0.0f)) continue;
        const float inv = 448.0f / amax;
        h.s[v]          = amax / 448.0f;
        for (uint32_t k = 0; k < h.K; ++k) h.q[size_t(v) * h.K + k] = nc_t_hs_enc(double(w[size_t(v) * h.K + k] * inv));
    }
}

// Uploads q / s, allocates every buffer and builds the table. false on failure (already counted).
bool nc_t_hs_setup(Gpu& g, NcTHs& h) {
    const int before = g_fail;
    h.dq             = galloc(g, h.q.size());
    h.ds             = galloc(g, uint64_t(h.V) * 4u);
    h.table          = galloc(g, nc_fp8_hs_table_bytes(h.V, h.K));
    h.scratch        = galloc(g, nc_fp8_hs_scratch_bytes(kNcHsMaxRows, h.V));
    h.dx             = galloc(g, uint64_t(kNcHsMaxRows) * h.K * 2u);
    h.dlg            = galloc(g, uint64_t(kNcHsMaxRows) * h.V * 4u);
    h.ref_ids        = galloc(g, 16u);
    h.ref_vals       = galloc(g, 16u);
    h.ids            = galloc(g, 16u);
    h.vals           = galloc(g, 16u);
    const bool ok    = h.dq.valid() && h.ds.valid() && h.table.valid() && h.scratch.valid() && h.dx.valid() &&
                    h.dlg.valid() && h.vals.valid();
    CHECK(ok, "nc_w5: device allocation failed (V=%u K=%u)", h.V, h.K);
    if (!ok) return false;
    CHECK(g.st().upload_sync(h.q.data(), h.dq, h.q.size()).ok(), "nc_w5: upload q");
    CHECK(g.st().upload_sync(h.s.data(), h.ds, uint64_t(h.V) * 4u).ok(), "nc_w5: upload scale");
    const Status st = launch_nc_fp8_hs_build(g.st(), h.dq, h.ds, h.V, h.K, h.table);
    CHECK(st.ok(), "nc_w5: build -> %s", st.message.c_str());
    return g_fail == before;
}

// eps_row >= ||s q - w_approx||_2 of the STORED codes (FP64), and tight; returns the mean eps / ||s q|| over finite rows.
double nc_t_hs_check_table(Gpu& g, const NcTHs& h, const char* name) {
    const NcFp8HsTableLayout   t   = nc_fp8_hs_table_layout(h.V, h.K);
    const std::vector<uint8_t> raw = dn_u8(g, h.table, t.bytes);
    uint64_t                   low = 0, loose = 0, bound_low = 0, n = 0;
    double                     ratio = 0.0;
    for (uint32_t v = 0; v < h.V; ++v) {
        float meta[4], eps = 0.0f;
        std::memcpy(meta, raw.data() + t.meta + uint64_t(v) * 16u, 16u);
        std::memcpy(&eps, raw.data() + t.eps + uint64_t(v) * 4u, 4u);
        double sse = 0.0, nq = 0.0;
        for (uint32_t k = 0; k < h.K; ++k) {
            uint32_t word = 0u;
            std::memcpy(&word, raw.data() + t.codes + (uint64_t(v) * (h.K / 16u) + k / 16u) * 4u, 4u);
            const uint32_t j    = k % 16u;
            const uint32_t code = (word >> (8u * (j & 3u) + 2u * (j >> 2))) & 3u;
            const double   q    = double(nc_t_hs_dec(h.q[size_t(v) * h.K + k]));
            const double   d    = q - (double(meta[0]) + double(meta[1]) * double(code));
            sse += d * d;
            nq += q * q;
        }
        if (!std::isfinite(sse) || !std::isfinite(h.s[v])) {
            low += std::isinf(eps) && std::isinf(meta[2]) ? 0u : 1u;
            continue;
        }
        const double res = std::fabs(double(h.s[v])) * std::sqrt(sse);
        low += double(eps) >= res * (1.0 - 1e-12) ? 0u : 1u;
        loose += double(eps) <= res * (1.0 + 1e-5) + 1e-30 ? 0u : 1u;
        bound_low += meta[2] >= eps ? 0u : 1u;
        if (nq > 0.0 && h.s[v] != 0.0f) {
            ratio += std::sqrt(sse / nq);
            ++n;
        }
    }
    CHECK(low == 0u, "nc_w5 [%s]: %llu rows with eps_row below the true residual", name, (unsigned long long)low);
    CHECK(loose == 0u, "nc_w5 [%s]: %llu rows with eps_row loose by > 1e-5", name, (unsigned long long)loose);
    CHECK(bound_low == 0u, "nc_w5 [%s]: %llu rows with screening bound < eps_row", name, (unsigned long long)bound_low);
    return n != 0u ? ratio / double(n) : 0.0;
}

struct NcTHsStats {
    std::array<int32_t, 4> overflow{};
    std::array<int32_t, 4> count{};
};

// Reference (full GEMV + argmax) for the x currently in h.dx.
void nc_t_hs_reference(Gpu& g, const NcTHs& h, uint32_t M) {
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

void nc_t_hs_compare(Gpu& g, const NcTHs& h, const char* name, uint32_t M) {
    const std::vector<int32_t> ri = dn_i32(g, h.ref_ids, M), hi = dn_i32(g, h.ids, M);
    const std::vector<int32_t> rv = dn_i32(g, h.ref_vals, M), hv = dn_i32(g, h.vals, M);  // value BITS
    for (uint32_t m = 0; m < M; ++m) {
        CHECK(ri[m] == hi[m] && rv[m] == hv[m],
              "nc_w5 [%s] V=%u K=%u M=%u row %u: screen (id %d, bits 0x%08x) != full (id %d, bits 0x%08x)", name, h.V,
              h.K, M, m, hi[m], uint32_t(hv[m]), ri[m], uint32_t(rv[m]));
    }
}

NcTHsStats nc_t_hs_stats(Gpu& g, const NcTHs& h, uint32_t M) {
    const NcFp8HsScratchLayout l = nc_fp8_hs_scratch_layout(M, h.V);
    const std::vector<int32_t> o = dn_i32(g, h.scratch.slice(l.overflow, 16u), 4u);
    const std::vector<int32_t> c = dn_i32(g, h.scratch.slice(l.count, 16u), 4u);
    NcTHsStats                 st;
    for (uint32_t m = 0; m < M; ++m) {
        st.overflow[m] = o[m];
        st.count[m]    = c[m];
    }
    return st;
}

// One eager step on x [M, K]: screen, reference, 0-bit-diff, and (screen on, finite x) ub >= every exact logit.
NcTHsStats nc_t_hs_step(Gpu& g, const NcTHs& h, const char* name, const std::vector<float>& x, uint32_t M,
                        bool check_ub) {
    const DeviceView up = up_bf(g, x);
    CHECK(g.st().copy_d2d_async(up, h.dx.slice(0, x.size() * 2u), x.size() * 2u).ok(), "nc_w5: copy x");
    (void)g.st().memset_async(h.ids, 0xABu, 16u);
    (void)g.st().memset_async(h.vals, 0xABu, 16u);
    const Status st = launch_nc_fp8_head_screen_argmax(g.st(), h.dx, M, h.K, h.dq, h.ds, h.V, h.table, h.scratch, h.ids,
                                                       h.vals);
    CHECK(st.ok(), "nc_w5 [%s]: launch -> %s", name, st.message.c_str());
    nc_t_hs_reference(g, h, M);
    nc_t_hs_compare(g, h, name, M);
    const NcTHsStats stats = nc_t_hs_stats(g, h, M);
    if (check_ub && nc_head_screen_w5_enabled()) {
        const NcFp8HsScratchLayout l    = nc_fp8_hs_scratch_layout(M, h.V);
        const std::vector<float>   ub   = dn_f32(g, h.scratch.slice(l.ub, uint64_t(M) * h.V * 4u), size_t(M) * h.V);
        const std::vector<float>   ref  = dn_f32(g, h.dlg, size_t(M) * h.V);
        const std::vector<float>   lb   = dn_f32(g, h.scratch.slice(l.lb, 16u), 4u);
        const std::vector<float>   info = dn_f32(g, h.scratch.slice(l.xinfo, 64u), 16u);
        for (uint32_t m = 0; m < M; ++m) {
            if (info[4u * m + 2u] == 0.0f) continue;  // rejected x: full scan, bounds unused
            uint64_t bad = 0;
            float    mx  = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0; v < h.V; ++v) {
                const size_t i = size_t(m) * h.V + v;
                bad += ref[i] > ub[i] ? 1u : 0u;
                if (ref[i] > mx) mx = ref[i];
            }
            CHECK(bad == 0u, "nc_w5 [%s] row %u: %llu exact logits above their upper bound", name, m,
                  (unsigned long long)bad);
            CHECK(!(lb[m] > mx), "nc_w5 [%s] row %u: lb %g above the exact maximum %g", name, m, lb[m], mx);
        }
    }
    return stats;
}

// x = norm * (c * row_t / ||row_t|| + sqrt(1 - c^2) * n / ||n||): cos(x, row t) ~ c.
void nc_t_hs_planted(Rng& r, const NcTHs& h, uint32_t t, double c, float* out, double norm = 40.0) {
    std::vector<double> a(h.K), n(h.K);
    double              na = 0.0, nn = 0.0;
    for (uint32_t k = 0; k < h.K; ++k) {
        a[k] = double(nc_t_hs_dec(h.q[size_t(t) * h.K + k]));
        n[k] = r.normal();
        na += a[k] * a[k];
        nn += n[k] * n[k];
    }
    const double sa = c / std::sqrt(std::max(na, 1e-30)), sn = std::sqrt(1.0 - c * c) / std::sqrt(nn);
    for (uint32_t k = 0; k < h.K; ++k) out[k] = float(norm * (sa * a[k] + sn * n[k]));
}

// x along the quantization residual of row t: the direction in which Cauchy-Schwarz is tight.
void nc_t_hs_residual_query(Gpu& g, const NcTHs& h, uint32_t t, float* out) {
    const NcFp8HsTableLayout   tl  = nc_fp8_hs_table_layout(h.V, h.K);
    const std::vector<uint8_t> raw = dn_u8(g, h.table, tl.bytes);
    float                      meta[4];
    std::memcpy(meta, raw.data() + tl.meta + uint64_t(t) * 16u, 16u);
    for (uint32_t k = 0; k < h.K; ++k) {
        uint32_t word = 0u;
        std::memcpy(&word, raw.data() + tl.codes + (uint64_t(t) * (h.K / 16u) + k / 16u) * 4u, 4u);
        const uint32_t j    = k % 16u;
        const uint32_t code = (word >> (8u * (j & 3u) + 2u * (j >> 2))) & 3u;
        out[k]              = nc_t_hs_dec(h.q[size_t(t) * h.K + k]) - (meta[0] + meta[1] * float(code));
    }
}

// Query kinds: 0 random, 1 planted (cos 0.8), 2 planted (cos 0.3), 3 residual-aligned, 4 zero, 5 tiny, 6 huge, 7 NaN,
// 8 inf.
std::vector<float> nc_t_hs_queries(Gpu& g, Rng& r, const NcTHs& h, const std::array<int, 4>& kind, uint32_t M,
                                   uint32_t t) {
    std::vector<float> x(size_t(M) * h.K, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        float* row = x.data() + size_t(m) * h.K;
        switch (kind[m]) {
            case 1: nc_t_hs_planted(r, h, t, 0.8, row); break;
            case 2: nc_t_hs_planted(r, h, t, 0.3, row); break;
            case 3: nc_t_hs_residual_query(g, h, t, row); break;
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

void nc_t_hs_all_queries(Gpu& g, Rng& rng, const NcTHs& h, const char* name, uint32_t t) {
    const std::array<std::array<int, 4>, 4> sets = {{{0, 1, 2, 3}, {1, 1, 1, 1}, {4, 1, 5, 6}, {7, 1, 8, 3}}};
    for (size_t si = 0; si < sets.size(); ++si) {
        for (uint32_t M : {1u, 2u, 3u, 4u}) {
            if (si != 0u && (M == 3u || M == 1u)) continue;
            // rotate the kinds with M so that M = 1 / 2 do not always see the same ones
            std::array<int, 4> kind{};
            for (uint32_t m = 0; m < 4u; ++m) kind[m] = sets[si][(m + (M == 1u ? 1u : 0u)) % 4u];
            const std::vector<float> x = nc_t_hs_queries(g, rng, h, kind, M, t);
            (void)nc_t_hs_step(g, h, name, x, M, true);
        }
    }
}

// ---- (a) distributions x shapes -------------------------------------------------------------------------------------
void nc_t_hs_exactness(Gpu& g) {
    Rng rng(5501);
    struct Shape {
        uint32_t V, K;
    };
    const Shape shapes[] = {{1u, 3072u},    {37u, 3072u},  {64u, 3072u},   {65u, 3072u},  {1023u, 3072u},
                            {4103u, 3072u}, {20000u, 3072u}, {3000u, 256u}, {3000u, 1024u}, {2000u, 4096u}};
    for (const Shape& sh : shapes) {
        for (int dist = 0; dist < 4; ++dist) {
            // the large / off-nominal shapes run two distributions, K = 3072 small and mid shapes all four
            if ((sh.V == 20000u || sh.K != 3072u) && (dist == 1 || dist == 2)) continue;
            NcTHs h;
            h.V = sh.V, h.K = sh.K;
            const uint32_t     t = sh.V > 7u ? 7u : 0u;
            std::vector<float> w = nc_t_hs_gauss_rows(rng, h.V, h.K);
            if (dist == 1) {  // clustered: 8 centroids + 2 % noise (many near-equal logits)
                const std::vector<float> c = nc_t_hs_gauss_rows(rng, 8u, h.K);
                for (uint32_t v = 0; v < h.V; ++v) {
                    for (uint32_t k = 0; k < h.K; ++k) {
                        float& x = w[size_t(v) * h.K + k];
                        x        = c[size_t(v % 8u) * h.K + k] + 0.02f * x;
                    }
                }
            } else if (dist == 2) {  // near-tie: copies of row t, plus copies that differ in one element
                for (uint32_t i = 0; i < 24u && i + 40u < h.V; ++i) {
                    const uint32_t v = i < 8u ? i % t : 40u + i;  // some copies BELOW t: the lowest id must win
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
            nc_t_hs_quantize(w, h);
            if (dist == 3) {
                for (uint32_t v = 0; v < h.V; ++v) {
                    if (v % 29u == 6u) h.s[v] = -h.s[v];
                }
                if (h.V > 100u) h.q[size_t(50u) * h.K + 5u] = 0x7Fu;  // NaN weight: exact logit NaN -> -inf
            }
            char name[64];
            std::snprintf(name, sizeof(name), "exact dist=%d V=%u K=%u", dist, h.V, h.K);
            if (!nc_t_hs_setup(g, h)) return;
            const double ratio = nc_t_hs_check_table(g, h, name);
            if (dist == 0 && h.K == 3072u) {
                CHECK(ratio < 0.40, "nc_w5 [%s]: mean eps/||w|| = %.3f (2-bit LS fit expects ~0.35)", name, ratio);
            }
            nc_t_hs_all_queries(g, rng, h, name, t);
            (void)g.st().synchronize();
            g.keep.clear();
        }
    }
}

// Production shape (one TP = 2 vocab shard): grids, 2048-wave padding, block-list compaction at full size.
void nc_t_hs_prod_shape(Gpu& g) {
    Rng   rng(5502);
    NcTHs h;
    h.V = 131072u, h.K = 3072u;
    {
        const NcTGauss gs(rng);
        std::vector<uint8_t> lut(65536);
        for (size_t i = 0; i < lut.size(); ++i) lut[i] = nc_t_hs_enc(double(gs.t[i]) * 100.0);
        h.q.resize(size_t(h.V) * h.K);
        for (uint8_t& b : h.q) b = lut[rng.next() >> 48];
        h.s.resize(h.V);
        for (float& s : h.s) s = float(2e-4 * (0.8 + 0.4 * rng.uni()));
    }
    if (!nc_t_hs_setup(g, h)) return;
    const uint32_t t = h.V - 3u;
    for (uint32_t M : {1u, 4u}) {
        const std::vector<float> x  = nc_t_hs_queries(g, rng, h, {1, 1, 0, 1}, M, t);
        const NcTHsStats         st = nc_t_hs_step(g, h, "prod planted", x, M, true);
        CHECK(st.overflow[0] == 0 && st.count[0] >= 1, "nc_w5 [prod]: planted row overflowed (count %d)", st.count[0]);
    }
}

// ---- (b) forced overflow fallback -----------------------------------------------------------------------------------
void nc_t_hs_overflow(Gpu& g) {
    Rng            rng(5503);
    const uint32_t t = 900u, u = 2500u;
    for (uint32_t copies : {64u, 65u, 200u}) {
        NcTHs h;
        h.V = 4096u, h.K = 3072u;
        std::vector<float> w = nc_t_hs_gauss_rows(rng, h.V, h.K);
        for (uint32_t i = 1; i < copies; ++i) {
            std::copy_n(w.begin() + size_t(t) * h.K, h.K, w.begin() + size_t(100u + 3u * i) * h.K);
        }
        nc_t_hs_quantize(w, h);
        if (!nc_t_hs_setup(g, h)) return;
        for (uint32_t M : {1u, 2u, 4u}) {
            std::vector<float> x(size_t(M) * h.K);
            for (uint32_t m = 0; m < M; ++m) {
                nc_t_hs_planted(rng, h, m % 2u == 0u ? t : u, 0.9, x.data() + size_t(m) * h.K);
            }
            const NcTHsStats st = nc_t_hs_step(g, h, "overflow", x, M, true);
            for (uint32_t m = 0; m < M; ++m) {
                const int32_t want_n = m % 2u == 0u ? int32_t(copies) : 1;
                const int32_t want_o = want_n > int32_t(kNcHsCandCap) ? 1 : 0;
                CHECK(st.count[m] == want_n && st.overflow[m] == want_o,
                      "nc_w5 overflow copies=%u M=%u row %u: count %d (want %d) overflow %d (want %d)", copies, M, m,
                      st.count[m], want_n, st.overflow[m], want_o);
            }
            const std::vector<int32_t> ids = dn_i32(g, h.ids, M);
            CHECK(ids[0] == int32_t(std::min(t, 103u)), "nc_w5 overflow: tie must pick the lowest id (got %d)", ids[0]);
        }
        {  // screen off: every row takes the full scan, table not needed
            nc_set_head_screen_w5_override_for_test(0);
            NcTHs h0 = h;
            h0.table = DeviceView{};
            std::vector<float> x(size_t(4) * h.K);
            for (uint32_t m = 0; m < 4u; ++m) nc_t_hs_planted(rng, h, u, 0.9, x.data() + size_t(m) * h.K);
            const NcTHsStats st = nc_t_hs_step(g, h0, "knob off", x, 4u, false);
            for (uint32_t m = 0; m < 4u; ++m) CHECK(st.overflow[m] == 1, "nc_w5 knob off: row %u not full-scanned", m);
            nc_set_head_screen_w5_override_for_test(1);
        }
        (void)g.st().synchronize();
        g.keep.clear();
    }
}

// ---- (c) candidate counts -------------------------------------------------------------------------------------------
void nc_t_hs_candidates(Gpu& g) {
    Rng   rng(5504);
    NcTHs h;
    h.V = 16384u, h.K = 3072u;
    nc_t_hs_quantize(nc_t_hs_gauss_rows(rng, h.V, h.K), h);
    if (!nc_t_hs_setup(g, h)) return;
    for (double c : {0.0, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9}) {
        std::vector<int32_t> counts;
        uint32_t             over = 0;
        for (uint32_t it = 0; it < 8u; ++it) {
            std::vector<float> x(size_t(4) * h.K);
            for (uint32_t m = 0; m < 4u; ++m) {
                nc_t_hs_planted(rng, h, uint32_t(rng.next() % h.V), c, x.data() + size_t(m) * h.K);
            }
            const NcTHsStats st = nc_t_hs_step(g, h, "candidates", x, 4u, it == 0u);
            for (uint32_t m = 0; m < 4u; ++m) {
                counts.push_back(st.count[m]);
                over += st.overflow[m] != 0 ? 1u : 0u;
            }
        }
        std::sort(counts.begin(), counts.end());
        const int32_t med = counts[counts.size() / 2u];
        std::printf("  nc_w5 candidates (V=%u K=%u gaussian) cos=%.2f: median %d max %d overflow %u/%zu\n", h.V, h.K, c,
                    med, counts.back(), over, counts.size());
        if (c == 0.75) {
            CHECK(med <= 8 && over == 0u, "nc_w5: cos 0.75 must prune (median %d, overflow %u)", med, over);
        }
    }
}

// ---- (d) HipGraph capture + replay ------------------------------------------------------------------------------------
void nc_t_hs_graph(Gpu& g) {
    Rng   rng(5505);
    NcTHs h;
    h.V = 4096u, h.K = 3072u;
    nc_t_hs_quantize(nc_t_hs_gauss_rows(rng, h.V, h.K), h);
    if (!nc_t_hs_setup(g, h)) return;
    for (uint32_t M : {1u, 4u}) {
        std::unique_ptr<HipGraphExec> exec;
        ST(g.st().begin_capture());
        const Status st = launch_nc_fp8_head_screen_argmax(g.st(), h.dx, M, h.K, h.dq, h.ds, h.V, h.table, h.scratch,
                                                           h.ids, h.vals);
        ST(g.st().end_capture(&exec));  // always closed, also when the launcher failed
        ST(st);
        CHECK(exec != nullptr && exec->valid(), "nc_w5 graph: invalid exec");
        if (exec == nullptr) return;
        // planted (screen path) -> random (overflow) -> planted again -> mixed rows
        const std::array<std::array<int, 4>, 4> sets = {{{1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, {0, 1, 4, 1}}};
        for (size_t si = 0; si < sets.size(); ++si) {
            const uint32_t           t = uint32_t(100u + 911u * si);
            const std::vector<float> x = nc_t_hs_queries(g, rng, h, sets[si], M, t);
            const DeviceView         up = up_bf(g, x);
            ST(g.st().copy_d2d_async(up, h.dx.slice(0, x.size() * 2u), x.size() * 2u));
            ST(g.st().memset_async(h.ids, 0xABu, 16u));
            ST(g.st().memset_async(h.vals, 0xABu, 16u));
            ST(g.st().launch_graph(*exec));
            nc_t_hs_reference(g, h, M);
            nc_t_hs_compare(g, h, "graph replay", M);
            const NcTHsStats got = nc_t_hs_stats(g, h, M);
            for (uint32_t m = 0; m < M; ++m) {
                const int32_t want = sets[si][m] == 1 ? 0 : 1;
                CHECK(got.overflow[m] == want, "nc_w5 graph set %zu row %u: overflow %d (want %d)", si, m,
                      got.overflow[m], want);
            }
        }
        (void)g.st().synchronize();
    }
}

void test_nc_w5_headscreen(GpuCtx& g) {
    CHECK(nc_fp8_hs_table_bytes(131072u, 3072u) + nc_fp8_hs_scratch_bytes(4u, 131072u) <= (160ull << 20),
          "nc_w5: HeadScreen VRAM above 160 MiB per card");
    const NcTHsOverride on(1);
    auto drain = [&g] {
        (void)g.st().synchronize();
        g.keep.clear();
    };
    nc_t_hs_exactness(g);
    drain();
    nc_t_hs_prod_shape(g);
    drain();
    nc_t_hs_overflow(g);
    drain();
    nc_t_hs_candidates(g);
    drain();
    nc_t_hs_graph(g);
    drain();
}
