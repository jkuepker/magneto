// models/nemochonk/tests/test_nc_w4_fp8_moe.inc — [NC-W4] FP8-WMMA grouped MXFP4 MoE prefill
// (`launch_mxfp4_moe_forward_grouped_fp8`, nemochonk_moe_wmma.hip) vs the F32 SIMT `launch_mxfp4_moe_forward`.
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/nemochonk/tests/test_nemochonk_kernels_gpu.cpp (2 lines):
//     #include "test_nc_w4_fp8_moe.inc"   // INSIDE the anonymous namespace, right before its closing `} // namespace`
//                                         // (~line 2392, after test_mtp): reuses Gpu, Rng, Vec, rb, relu2c, randn_f32,
//                                         // mxfp4_quant / mxfp4_dequant, up_* / dn_bf / dn_f32 / galloc, mismatches,
//                                         // CHECK, ST (+ nc_moe_align256 from nemochonk_dsa_moe.hpp)
//     {"mxfp4_grouped_fp8", [&] { test_nc_w4_fp8_moe(g0); }},   // in `cases[]`, right after {"mxfp4_grouped", ...}
//
// Production geometry: k_in = 768 (stage-1 K / stage-2 N), n_inter_local = 2048 (stage-1 N / stage-2 K), E = 8,
// topk = 4, clamp 16. Cases:
//   T = 64 : unit Gaussian activations (the accuracy-critical regime: no tanh saturation), zero x rows, an all-zero
//            32-K block, invalid ids (-1 and == E), experts 5 / 6 EMPTY, expert 0 multi-tile (> 32 pairs, partial tile),
//            UE8M0 byte 0 (= 0.0f in both kernels) on some W1 / W2 blocks.
//   T = 256: the same plus HIGH DYNAMIC RANGE activations: per-row scale 2^[-4, 4], per-32-K-block scale 2^[-3, 3] and
//            +-60 * row-scale outliers (per-block FP8 scaling must keep small blocks / rows accurate).
// Gates (each T):
//   * vs SIMT (F32): nonfinite == 0; rel_l2 <= 4.5e-2 over all tokens AND, on the emulated tokens, <= 1.1 x the pure
//     E4M3 format error (FP8-emulated reference vs SIMT) + 2e-3. The format error itself is ~3.3-3.6e-2 here (two
//     3-bit-mantissa activation roundings, the stage-1 one doubled by ReLU^2), so a flat 3e-2 is not attainable by ANY
//     correct single-FP8 kernel (measured tatooine, gfx1201: emulated-vs-SIMT 3.336e-2 at T = 64, 3.595e-2 at T = 256).
//   * per-token rel_l2 vs SIMT <= 1e-1 (catches a wrong scale on small-magnitude rows that the global L2 would hide);
//   * vs an FP8-EMULATED FP64 reference of the kernel math (same per-(row, 32-K) amax / 448 E4M3FN RNE quantization,
//     exact MXFP4 weights), STAGE BY STAGE, every gate <= 5e-3:
//       S1  kernel `inter` (F32, read back from the workspace) vs emulated stage 1 (from the identical quantized x);
//       S2  kernel `part` vs stage 2 emulated FROM THE KERNEL'S OWN `inter` (re-quantization sees the same F32 values,
//           so the E4M3 bytes match the kernel's);
//       Y   kernel output vs the emulated output built from the kernel's `inter` (adds the reduce + BF16 rounding).
//     The fully CHAINED emulation (emulated stage 1 -> emulated re-quantization -> stage 2) is only PRINTED: it is
//     ill-conditioned. Any ~1e-4 FP32-vs-FP64 / fast-math difference in stage 1 moves some `inter` elements across an
//     E4M3 rounding midpoint, and each such element then differs by a whole 3-bit-mantissa ulp (6-12 %), so the chained
//     difference scales like sqrt(delta * ulp) instead of delta (tatooine: 8.8e-3 at T = 64 from a stage 1 that agrees
//     far tighter; the flips are symmetric about the true value, so kernel-vs-SIMT == emulated-vs-SIMT to 0.2 %).
//     (T = 64: every token; T = 256: every 4th token, host cost.)
//   * zero x rows (and tokens with only invalid ids) are EXACTLY 0; two launches are bit-identical.

// E4M3FN RNE quantize -> dequantize of one pre-scaled value (saturating clamp to +-448 first, like the kernel).
double ncw4_e4m3(float y) {
    const double v = std::clamp(double(y), -448.0, 448.0);
    if (v == 0.0) return 0.0;
    int ex = 0;
    (void)std::frexp(std::fabs(v), &ex);                               // |v| = m * 2^ex, m in [0.5, 1)
    const double step = std::ldexp(1.0, std::max(ex - 1, -6) - 3);     // 3 mantissa bits; subnormal step 2^-9
    return std::nearbyint(v / step) * step;                            // default rounding mode: ties to even
}

// Kernel-exact fake quantization of one activation row: per 32-element block amax (F32), scale = amax / 448 and
// inv = 448 / amax (F32, IEEE), q = e4m3(x * inv) (F32 product), dequantized q * scale (F64). amax == 0 -> zeros.
std::vector<double> ncw4_fakeq_row(const float* x, uint32_t n) {
    std::vector<double> o(n, 0.0);
    for (uint32_t b = 0; b < n / 32u; ++b) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(x[b * 32u + i]));
        if (amax == 0.0f) continue;
        const float s = amax / 448.0f, inv = 448.0f / amax;
        for (uint32_t i = 0; i < 32u; ++i) o[b * 32u + i] = ncw4_e4m3(x[b * 32u + i] * inv) * double(s);
    }
    return o;
}

// FP8-emulated reference (FP64 accumulation; W1 / W2 = exactly dequantized MXFP4), stage by stage. Tokens with
// t % t_step != 0 are left at 0 (not compared). g_inter [P, I] / g_part [P, lat] = the kernel's F32 workspace rows.
struct Ncw4Emu {
    Vec    y_chain;              // emulated stage 1 -> emulated E4M3 re-quantization -> stage 2 (print only)
    Vec    y_from_kernel_inter;  // stage 2 + reduce emulated from the kernel's own `inter` rows
    double s1_num = 0.0, s1_den = 0.0;  // ||g_inter - emulated inter||^2, ||emulated inter||^2   (valid pairs)
    double s2_num = 0.0, s2_den = 0.0;  // ||g_part - W2 . fakeq(g_inter)||^2, ||W2 . fakeq(g_inter)||^2
};

std::vector<double> ncw4_w2_rows(const std::vector<float>& W2, size_t e, uint32_t I, uint32_t lat,
                                 const std::vector<double>& aq) {
    std::vector<double> o(lat, 0.0);
    for (uint32_t c = 0; c < lat; ++c) {
        const float* w = &W2[(e * lat + c) * I];
        double       s = 0.0;
        for (uint32_t i = 0; i < I; ++i) s += double(w[i]) * aq[i];
        o[c] = s;
    }
    return o;
}

Ncw4Emu ncw4_emulate(const std::vector<float>& z, uint32_t T, const std::vector<int32_t>& ids,
                     const std::vector<float>& wts, uint32_t k, const std::vector<float>& W1,
                     const std::vector<float>& W2, uint32_t E, uint32_t I, uint32_t lat, double clamp, uint32_t t_step,
                     const std::vector<float>& g_inter, const std::vector<float>& g_part) {
    Ncw4Emu r;
    r.y_chain.assign(size_t(T) * lat, 0.0);
    r.y_from_kernel_inter.assign(size_t(T) * lat, 0.0);
    std::vector<float> a(I);
    for (uint32_t t = 0; t < T; t += t_step) {
        const std::vector<double> xq = ncw4_fakeq_row(&z[size_t(t) * lat], lat);
        Vec                       acc_c(lat, 0.0), acc_k(lat, 0.0);
        for (uint32_t j = 0; j < k; ++j) {
            const size_t  p  = size_t(t) * k + j;
            const int32_t id = ids[p];
            if (id < 0 || uint32_t(id) >= E) continue;
            const size_t e  = size_t(id);
            const float* gi = &g_inter[p * I];
            for (uint32_t i = 0; i < I; ++i) {
                const float* w = &W1[(e * I + i) * lat];
                double       h = 0.0;
                for (uint32_t c = 0; c < lat; ++c) h += double(w[c]) * xq[c];
                a[i]           = float(relu2c(h, clamp));   // the kernel stores `inter` as F32
                const double d = double(gi[i]) - double(a[i]);
                r.s1_num += d * d;
                r.s1_den += double(a[i]) * double(a[i]);
            }
            const std::vector<double> oc = ncw4_w2_rows(W2, e, I, lat, ncw4_fakeq_row(a.data(), I));
            const std::vector<double> ok = ncw4_w2_rows(W2, e, I, lat, ncw4_fakeq_row(gi, I));
            const double              wt = double(wts[p]);
            for (uint32_t c = 0; c < lat; ++c) {
                const double d = double(g_part[p * lat + c]) - ok[c];
                r.s2_num += d * d;
                r.s2_den += ok[c] * ok[c];
                acc_c[c] += wt * oc[c];
                acc_k[c] += wt * ok[c];
            }
        }
        for (uint32_t c = 0; c < lat; ++c) {
            r.y_chain[size_t(t) * lat + c]             = rb(acc_c[c]);
            r.y_from_kernel_inter[size_t(t) * lat + c] = rb(acc_k[c]);
        }
    }
    return r;
}

double ncw4_ratio(double num, double den) { return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num); }

struct Ncw4Err {
    double   rel_l2    = 0.0;  // ||got - ref|| / ||ref|| over the compared tokens
    double   worst_row = 0.0;  // max per-token rel_l2 over compared tokens with ||ref_t|| > 0
    uint64_t nonfinite = 0;    // non-finite `got` elements (compared tokens)
};

template <class A, class B>
Ncw4Err ncw4_err(const A& got, const B& ref, uint32_t T, uint32_t lat, uint32_t t_step) {
    Ncw4Err e;
    double  num = 0.0, den = 0.0;
    for (uint32_t t = 0; t < T; t += t_step) {
        double rn = 0.0, rd = 0.0;
        for (uint32_t c = 0; c < lat; ++c) {
            const double g = double(got[size_t(t) * lat + c]), r = double(ref[size_t(t) * lat + c]);
            if (!std::isfinite(g)) {
                ++e.nonfinite;
                continue;
            }
            rn += (g - r) * (g - r);
            rd += r * r;
        }
        num += rn;
        den += rd;
        if (rd > 0.0) e.worst_row = std::max(e.worst_row, std::sqrt(rn / rd));
    }
    e.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

void test_nc_w4_fp8_moe(Gpu& g) {
    Rng            rng(0x4E43573438ull);
    const uint32_t E = 8, k = 4, lat = 768, I = 2048;
    const float    clamp = 16.0f;
    CHECK(mxfp4_moe_grouped_supported(E, lat, I), "fp8 grouped MoE: production geometry unexpectedly unsupported");

    std::vector<uint8_t> w1b, w1s, w2b, w2s;
    mxfp4_quant(randn_f32(rng, size_t(E) * I * lat, 1.0 / std::sqrt(double(lat))), E * I, lat, &w1b, &w1s);
    mxfp4_quant(randn_f32(rng, size_t(E) * lat * I, 0.5 / std::sqrt(double(I))), E * lat, I, &w2b, &w2s);
    // UE8M0 byte 0 (bit_cast<float>(0 << 23) = 0.0f in BOTH kernels): a few W1 blocks of experts 0 / 1, W2 blocks of 0.
    for (uint32_t r = 0; r < 96u; r += 3u) w1s[(size_t(r % 2u) * I + r) * (lat / 32u) + (r % (lat / 32u))] = 0u;
    for (uint32_t r = 0; r < 64u; r += 5u) w2s[size_t(r) * (I / 32u) + (r * 3u) % (I / 32u)] = 0u;
    std::vector<float> W1 = mxfp4_dequant(w1b.data(), w1s.data(), E * I, lat);
    std::vector<float> W2 = mxfp4_dequant(w2b.data(), w2s.data(), E * lat, I);
    // The host ue8m0(0) is 2^-127, the kernels use 0.0f: zero those blocks so the emulated reference matches.
    for (size_t b = 0; b < w1s.size(); ++b) {
        if (w1s[b] == 0u) std::fill_n(W1.begin() + std::ptrdiff_t(b * 32u), 32, 0.0f);
    }
    for (size_t b = 0; b < w2s.size(); ++b) {
        if (w2s[b] == 0u) std::fill_n(W2.begin() + std::ptrdiff_t(b * 32u), 32, 0.0f);
    }
    const DeviceView dw1b = up_u8(g, w1b), dw1s = up_u8(g, w1s), dw2b = up_u8(g, w2b), dw2s = up_u8(g, w2s);

    const uint32_t kActive[6] = {0u, 1u, 2u, 3u, 4u, 7u};   // experts 5 and 6 are never routed (empty)
    for (const uint32_t T : {64u, 256u}) {
        const bool hdr = T == 256u;
        // ---- activations ----
        std::vector<float> z(size_t(T) * lat, 0.0f);
        std::vector<bool>  zero_tok(T, false);
        for (uint32_t t = 0; t < T; ++t) {
            zero_tok[t]     = t % 17u == 3u;
            const double rs = hdr ? std::ldexp(1.0, int(t % 9u) - 4) : 1.0;
            for (uint32_t b = 0; b < lat / 32u; ++b) {
                const double bs       = hdr ? std::ldexp(1.0, int((b * 5u + t) % 7u) - 3) : 1.0;
                const bool   zero_blk = zero_tok[t] || (t % 5u == 1u && b == 2u);
                for (uint32_t i = 0; i < 32u; ++i) {
                    const double v                       = rs * bs * rng.normal();
                    z[size_t(t) * lat + b * 32u + i] = zero_blk ? 0.0f : float(rb(v));
                }
            }
            if (hdr && !zero_tok[t] && t % 11u == 4u) {
                z[size_t(t) * lat + (t * 7u) % lat] = float(rb(((t & 1u) != 0u ? -60.0 : 60.0) * rs));
            }
        }
        // ---- routing: distinct experts per token, expert 0 hot (multi-tile), invalid ids -1 and == E ----
        std::vector<int32_t> ids(size_t(T) * k);
        std::vector<float>   wts(size_t(T) * k);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t pick[4] = {0u, 0u, 0u, 0u};
            for (uint32_t j = 0; j < k; ++j) {
                for (;;) {
                    const uint32_t c = (j == 0u && rng.uni() < 0.75) ? 0u : kActive[rng.next() % 6u];
                    bool           dup = false;
                    for (uint32_t q = 0; q < j; ++q) dup = dup || pick[q] == c;
                    if (!dup) {
                        pick[j] = c;
                        break;
                    }
                }
                const size_t p = size_t(t) * k + j;
                ids[p]         = (p % 13u == 7u) ? -1 : ((p % 29u == 11u) ? int32_t(E) : int32_t(pick[j]));
                wts[p]         = float(0.2 + rng.uni());
            }
        }
        for (uint32_t j = 0; j < k; ++j) ids[size_t(T - 1u) * k + j] = -1;   // last token: no valid pair at all
        zero_tok[T - 1u] = true;

        // ---- launches: FP8 grouped twice (determinism) + SIMT reference ----
        const DeviceView dz = up_bf(g, z), did = up_i32(g, ids), dwt = up_f32(g, wts);
        const DeviceView dwg  = galloc(g, mxfp4_moe_grouped_workspace_bytes(T, k, I, lat, E));
        const DeviceView dws  = galloc(g, mxfp4_moe_workspace_bytes(T, k, I, lat));
        const DeviceView dy8  = galloc(g, size_t(T) * lat * 2u), dy8b = galloc(g, size_t(T) * lat * 2u);
        const DeviceView dys  = galloc(g, size_t(T) * lat * 2u);
        ST(launch_mxfp4_moe_forward_grouped_fp8(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dwg, dy8, T, E, k, lat, I,
                                                clamp));
        ST(launch_mxfp4_moe_forward_grouped_fp8(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dwg, dy8b, T, E, k, lat, I,
                                                clamp));
        ST(launch_mxfp4_moe_forward(g.st(), dz, dw1b, dw1s, dw2b, dw2s, did, dwt, dws, dys, T, E, k, lat, I, clamp));
        const size_t n   = size_t(T) * lat;
        const auto   y8  = dn_bf(g, dy8, n);
        const auto   y8b = dn_bf(g, dy8b, n);
        const auto   ys  = dn_bf(g, dys, n);
        // Kernel F32 intermediates from the workspace (carve: inter [P, I] at 0 | part [P, lat] at align256(P * I * 4)),
        // identical after both launches (determinism is gated below on the outputs).
        const size_t   P        = size_t(T) * k;
        const uint64_t part_off = nc_moe_align256(uint64_t(P) * I * 4u);
        const auto     g_int    = dn_f32(g, dwg, P * I);
        const auto     g_part   = dn_f32(g, dwg.slice(part_off, uint64_t(P) * lat * 4u), P * lat);

        // ---- gates vs SIMT ----
        const Ncw4Err es = ncw4_err(ys, ys, T, lat, 1u);
        CHECK(es.nonfinite == 0u, "fp8 MoE T=%u: SIMT reference has %llu non-finite outputs", T,
              (unsigned long long)es.nonfinite);
        const Ncw4Err e = ncw4_err(y8, ys, T, lat, 1u);
        std::printf("  fp8 grouped MoE T=%u%s vs SIMT: rel_l2 %.3e, worst token %.3e, nonfinite %llu\n", T,
                    hdr ? " (HDR)" : "", e.rel_l2, e.worst_row, (unsigned long long)e.nonfinite);
        CHECK(e.nonfinite == 0u, "fp8 MoE T=%u: %llu non-finite outputs", T, (unsigned long long)e.nonfinite);
        CHECK(e.rel_l2 <= 4.5e-2, "fp8 MoE T=%u vs SIMT: rel_l2 %.3e > 4.5e-2 (E4M3 format-error cap)", T, e.rel_l2);
        CHECK(e.worst_row <= 1e-1, "fp8 MoE T=%u vs SIMT: worst per-token rel_l2 %.3e > 1e-1", T, e.worst_row);
        CHECK(mismatches(y8, y8b, n) == 0u, "fp8 MoE T=%u: two launches are not bit-identical", T);
        uint64_t zero_bad = 0;
        for (uint32_t t = 0; t < T; ++t) {
            if (!zero_tok[t]) continue;
            for (uint32_t c = 0; c < lat; ++c) zero_bad += y8[size_t(t) * lat + c] != 0.0f;
        }
        CHECK(zero_bad == 0u, "fp8 MoE T=%u: %llu non-zero outputs on zero-x / all-invalid tokens", T,
              (unsigned long long)zero_bad);

        // ---- kernel-vs-format split: FP8-emulated FP64 reference, stage by stage ----
        const uint32_t step = hdr ? 4u : 1u;
        const Ncw4Emu  em   = ncw4_emulate(z, T, ids, wts, k, W1, W2, E, I, lat, double(clamp), step, g_int, g_part);
        const double   s1   = ncw4_ratio(em.s1_num, em.s1_den);
        const double   s2   = ncw4_ratio(em.s2_num, em.s2_den);
        const Ncw4Err  ey   = ncw4_err(y8, em.y_from_kernel_inter, T, lat, step);
        const Ncw4Err  ec   = ncw4_err(y8, em.y_chain, T, lat, step);   // ill-conditioned: print only
        const Ncw4Err  ef   = ncw4_err(em.y_chain, ys, T, lat, step);   // pure E4M3 format error (emulation vs SIMT)
        const Ncw4Err  esub = ncw4_err(y8, ys, T, lat, step);           // kernel vs SIMT on the emulated tokens
        std::printf("  fp8 grouped MoE T=%u vs FP8-emulated ref: S1 inter %.3e, S2 part %.3e, Y %.3e (worst token "
                    "%.3e); chained (re-quantization flips, print only) %.3e; format error (emulated vs SIMT) %.3e, "
                    "kernel vs SIMT on the same tokens %.3e\n",
                    T, s1, s2, ey.rel_l2, ey.worst_row, ec.rel_l2, ef.rel_l2, esub.rel_l2);
        CHECK(s1 <= 5e-3, "fp8 MoE T=%u stage 1: kernel inter vs FP8-emulated rel_l2 %.3e > 5e-3 (kernel bug)", T, s1);
        CHECK(s2 <= 5e-3, "fp8 MoE T=%u stage 2: kernel part vs FP8-emulated (from kernel inter) rel_l2 %.3e > 5e-3", T,
              s2);
        CHECK(ey.rel_l2 <= 5e-3, "fp8 MoE T=%u output vs FP8-emulated (from kernel inter) rel_l2 %.3e > 5e-3", T,
              ey.rel_l2);
        CHECK(esub.rel_l2 <= 1.1 * ef.rel_l2 + 2e-3,
              "fp8 MoE T=%u vs SIMT: rel_l2 %.3e exceeds 1.1 x the E4M3 format error %.3e + 2e-3", T, esub.rel_l2,
              ef.rel_l2);
    }
}
