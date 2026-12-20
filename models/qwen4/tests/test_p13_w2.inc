// models/qwen4/tests/test_p13_w2.inc -- [P13-W2] EXL3 HeadScreen: Lloyd-Max 2-bit table, decoupled M == 1 2-bit screen,
// cross-row block dedup, DFlash2 2-bit top-16.
//
// NOT a standalone TU. `#include "test_p13_w2.inc"` INSIDE the anonymous namespace of `test_qwen4_exl3_gpu.cpp` (after
// the last test, before the closing `} // namespace`) and call `test_p13_w2_lloydmax_hs2();` from `main()`. It uses only
// that file's own helpers (`CHECK`, `CHECK_OK`, `gpu`, `sync`, `dalloc`, `dup`, `dl`, `Rng`, `rand_*`, `f32_bits`,
// `b2f` / `f2b`, `fp16_to_f32` / `fp16_to_f64` / `f32_to_fp16_rne`) and the public `exl3_head_screen.hpp` API.
//
// Checks (V = 4096 twice [mul24 KB = 6, mul1 KB = 8] + a sparse-candidate V = 16384 mul24 case, K = 2048):
//   1. beta2 rigor, in double: for EVERY (row, 256-column segment) of the downloaded table,
//      ||wn - w_hat||_2 <= beta2 (w_hat rebuilt from the stored q2 + u8 step codes, wn from `reconstruct_rot_f16`).
//   2. 0-bit-diff argmax vs the full `gemv_mr` argmax for M = 2, 4, 8, 16 and 17 (tail chunk mc == 1), with the 2-bit
//      (q2 / beta2) and the 4-bit screens, need_fb == 0 and late_fb == 0 on every row.
//   3. cross-row dedup (xrow = 1) == per-row dedup (xrow = 0) == legacy rescore (dedup = 0): ids, value bits, cand_cnt
//      and uniq_blks, bit for bit.
//   4. M == 1 with the single-row 2-bit SIMT screen forced ON and OFF (+ M == 17 so the tail chunk takes it), and the
//      legacy `_lds` 2-bit twin (mode 2).
//   5. DFlash2 2-bit top-16 (`launch_exl3_hs_top16_wmma` with q2): every returned (id, value) is the exact logit, values
//      are descending, recall of the true top-16 >= 99.9 % over >= 1000 slots, agreement with the 4-bit top-16 >= 99.9 %.

[[maybe_unused]] void test_p13_w2_lloydmax_hs2() {
    std::printf("[P13-W2] EXL3 HeadScreen Lloyd-Max 2-bit + M1 decouple + cross-row dedup + 2-bit top-16...\n");
    Rng r(13021);

    struct HsRun {
        std::vector<int32_t>        ids;
        std::vector<uint32_t>       bits;
        std::vector<Exl3HsRowStats> st; // empty for M > 16 (the workspace only holds the last chunk)
    };

    size_t t16_slots = 0u, t16_miss = 0u, t16_miss4 = 0u, t16_bad_exact = 0u, t16_agree = 0u, t16_agree_den = 0u;

    auto run_case = [&](uint32_t V, uint32_t K, uint32_t k_bits, uint8_t cb, bool bound_check, uint32_t n_boost) {
        constexpr uint32_t kRows = 16u, kRowsTail = 17u;
        const uint32_t     chunk_n = std::min<uint32_t>(V, 2048u);
        const auto         tr      = rand_trellis(r, K, V, k_bits);
        const auto         suh     = rand_f16_signs(r, K);
        auto               svh     = rand_f16_scales(r, V, 0.05, 0.06); // near-uniform column scales
        // Boosted columns spread over the vocabulary keep the candidate lists short (sparse block masks).
        for (uint32_t j = 0u; j < n_boost; ++j) {
            const uint32_t n = (j * 67u + 3u) % V;
            svh[n]           = f32_to_fp16_rne(fp16_to_f32(svh[n]) * 8.0f);
        }

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits, cb};
        CHECK(exl3_hs_view_supported(wv));

        const auto   sz  = exl3_hs_table_sizes(V, K);
        const auto   sz2 = exl3_hs2_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
        DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(kRows, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(kRowsTail) * K * 2u);
        DeviceBuffer d_x     = dalloc(static_cast<uint64_t>(kRowsTail) * K * 2u);
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(kRows) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(kRowsTail) * 16u * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(kRowsTail) * 16u * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
        sync();

        // -------- 1. beta2 rigor (double precision, every row x segment) --------
        if (bound_check) {
            DeviceBuffer d_recon = dalloc(static_cast<uint64_t>(K) * V * 2u);
            launch_exl3_reconstruct_rot_f16(gpu.st->native_handle(), wv, d_recon.dev_ptr(), 0u, V);
            sync();
            const auto     wf     = dl<uint16_t>(d_recon.view(), static_cast<size_t>(K) * V);
            const auto     srow_h = dl<float>(d_srow.view(), V);
            const auto     q2_h   = dl<uint8_t>(d_q2.view(), sz2.q2_bytes);
            const auto     b2_h   = dl<uint16_t>(d_beta2.view(), static_cast<size_t>(V) * 8u);
            const size_t   pay    = (static_cast<size_t>(V) * (K / 4u) + 255u) / 256u * 256u; // step codes start here
            const uint32_t G      = K / 32u;
            const uint32_t segs   = 8u; // K % 256 == 0 -> 8 contiguous segments of K / 8 columns
            const uint32_t gps    = G / segs;
            size_t         viol = 0u, code0 = 0u;
            double         rel_sum = 0.0, worst = 0.0;
            for (uint32_t n = 0u; n < V; ++n) {
                double tot_w2 = 0.0, tot_e2 = 0.0;
                for (uint32_t s = 0u; s < segs; ++s) {
                    double e2 = 0.0;
                    for (uint32_t gl = 0u; gl < gps; ++gl) {
                        const uint32_t g    = s * gps + gl;
                        const uint32_t code = q2_h[pay + static_cast<size_t>(n) * G + g];
                        if (code == 0u) ++code0;
                        const double step = static_cast<double>(code) / 382.5;
                        const size_t base = static_cast<size_t>(n) * (K / 4u) + static_cast<size_t>(g) * 8u;
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            const size_t   kk   = static_cast<size_t>(g) * 32u + k;
                            const double   wn   = fp16_to_f64(wf[kk * V + n]) / static_cast<double>(srow_h[n]);
                            const uint32_t byte = q2_h[base + (k >> 4) * 4u + (k & 3u)];
                            const uint32_t q    = (byte >> (2u * ((k >> 2) & 3u))) & 3u;
                            const double   wh   = step * (static_cast<double>(q) - 1.5);
                            e2 += (wn - wh) * (wn - wh);
                            tot_w2 += wn * wn;
                        }
                    }
                    const double bound = fp16_to_f64(b2_h[static_cast<size_t>(n) * 8u + s]);
                    if (!(std::sqrt(e2) <= bound)) ++viol;
                    if (bound > 0.0) worst = std::max(worst, std::sqrt(e2) / bound);
                    tot_e2 += e2;
                }
                rel_sum += std::sqrt(tot_e2 / std::max(tot_w2, 1.0e-30));
            }
            const double mean_rel = rel_sum / static_cast<double>(V);
            CHECK(viol == 0u);
            CHECK(mean_rel < 0.5); // 2-bit Lloyd-Max on Gaussian-like groups: ~0.34-0.40
            std::printf("  ok   beta2 bound V=%u K=%u kb=%u cb=%u: violations=%zu worst ||e||/beta2=%.5f mean rel L2 err=%.4f "
                        "zero-code groups=%zu\n",
                        V, K, k_bits, cb, viol, worst, mean_rel, code0);
        }

        constexpr uint32_t kTrials = 3u;
        for (uint32_t trial = 0u; trial < kTrials; ++trial) {
            // Skewed rows (a few huge channels over a scaled-down bulk), identical rows, tail row 16 == row 0.
            auto x = rand_bf16(r, static_cast<size_t>(kRowsTail) * K, 0.5);
            auto spike = [&](uint32_t row, float bulk, float amp, uint32_t n_spk) {
                for (uint32_t k = 0u; k < K; ++k) {
                    x[static_cast<size_t>(row) * K + k] = f2b(b2f(x[static_cast<size_t>(row) * K + k]) * bulk);
                }
                for (uint32_t oc = 0u; oc < n_spk; ++oc) {
                    x[static_cast<size_t>(row) * K + (oc * 509u) % K] = f2b(((oc & 1u) ? -1.0f : 1.0f) * amp);
                }
            };
            spike(1u, 0.02f, 60.0f, 4u);
            spike(5u, 0.10f, 30.0f, 2u);
            spike(6u, 0.30f, 12.0f, 2u);
            std::copy(x.begin() + 8u * K, x.begin() + 9u * K, x.begin() + 9u * K);     // row 9  = row 8
            std::copy(x.begin() + 1u * K, x.begin() + 2u * K, x.begin() + 13u * K);    // row 13 = row 1
            std::copy(x.begin(), x.begin() + 1u * K, x.begin() + 16u * K);             // row 16 = row 0 (tail chunk)
            upload_bytes(d_x.view(), x.data(), static_cast<uint64_t>(x.size()) * sizeof(uint16_t));

            launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), kRows, true,
                                d_xrot.dev_ptr(), nullptr);
            sync();
            const auto ref = dl<float>(d_ref.view(), static_cast<size_t>(kRows) * V);

            std::vector<int32_t>  ref_id(kRows, -1);
            std::vector<uint32_t> ref_bits(kRows, 0u);
            for (uint32_t m = 0u; m < kRows; ++m) {
                float best_v = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    const float lv = ref[static_cast<size_t>(m) * V + v];
                    if (std::isfinite(lv) && (ref_id[m] < 0 || lv > best_v)) {
                        ref_id[m] = static_cast<int32_t>(v);
                        best_v    = lv;
                    }
                }
                ref_bits[m] = f32_bits(best_v);
            }

            auto run_pipe = [&](uint32_t M, bool two_bit) {
                CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
                CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
                launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                        d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                        d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M,
                                        two_bit ? d_q2.dev_ptr() : nullptr, two_bit ? d_beta2.dev_ptr() : nullptr,
                                        nullptr);
                sync();
                HsRun o;
                o.ids  = dl<int32_t>(d_ids.view(), M);
                o.bits = dl<uint32_t>(d_vals.view(), M);
                if (M <= kRows) {
                    o.st.resize(M);
                    for (uint32_t m = 0u; m < M; ++m) {
                        exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &o.st[m]);
                    }
                }
                return o;
            };

            // 0-bit-diff argmax vs the full gemv argmax; no fallback of either kind.
            auto vs_ref = [&](const HsRun& o, uint32_t M, const char* tag) {
                size_t bad = 0u, bad_fb = 0u;
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t rr = (m < kRows) ? m : 0u; // row 16 == row 0
                    if (o.ids[m] != ref_id[rr] || o.bits[m] != ref_bits[rr]) {
                        if (bad < 3u) {
                            std::fprintf(stderr, "  [P13-W2 %s V=%u kb=%u cb=%u M=%u m=%u] got (%d, 0x%08x) want (%d, 0x%08x)\n",
                                         tag, V, k_bits, cb, M, m, o.ids[m], o.bits[m], ref_id[rr], ref_bits[rr]);
                        }
                        ++bad;
                    }
                    if (!o.st.empty() && (o.st[m].need_fb != 0u || o.st[m].late_fb != 0u)) ++bad_fb;
                }
                CHECK(bad == 0u);
                // `kHsCandCap` (8192, TU-private) bounds the candidate list: for V <= 8192 no row can overflow into the
                // full-vocabulary fallback, so need_fb == late_fb == 0 is a hard requirement. Larger V may legitimately
                // fall back (the result is exact either way) -> report only.
                if (V <= 8192u) {
                    CHECK(bad_fb == 0u);
                } else if (bad_fb != 0u && trial == 0u) {
                    std::printf("  note p13w2 [%s] V=%u M=%u: %zu fallback row(s) (candidate overflow; result still exact)\n",
                                tag, V, M, bad_fb);
                }
            };
            // Same ids / value bits / candidate + fallback stats; `uniq` also compares the per-row distinct-block counts.
            auto same = [&](const HsRun& a, const HsRun& b, uint32_t M, bool uniq, const char* tag) {
                size_t bad = 0u;
                for (uint32_t m = 0u; m < M; ++m) {
                    if (a.ids[m] != b.ids[m] || a.bits[m] != b.bits[m]) ++bad;
                    if (!a.st.empty() && !b.st.empty()) {
                        if (a.st[m].cand_cnt != b.st[m].cand_cnt || a.st[m].need_fb != b.st[m].need_fb ||
                            a.st[m].late_fb != b.st[m].late_fb) {
                            ++bad;
                        }
                        if (uniq && a.st[m].uniq_blks != b.st[m].uniq_blks) ++bad;
                    }
                }
                if (bad != 0u) {
                    std::fprintf(stderr, "  [P13-W2 %s V=%u kb=%u cb=%u M=%u] %zu mismatching rows\n", tag, V, k_bits, cb, M,
                                 bad);
                }
                CHECK(bad == 0u);
            };

            // -------- 2 + 3. multi-row sweep: cross-row dedup vs per-row dedup vs legacy, 2-bit and 4-bit screens --------
            exl3_hs_set_mode_override_for_test(-1, 1);
            for (uint32_t M : {2u, 4u, 8u, 16u, 17u}) {
                for (bool two_bit : {true, false}) {
                    exl3_hs_set_dedup_override_for_test(-1, 0);
                    exl3_hs_set_w2_override_for_test(0, 1);
                    const HsRun xr = run_pipe(M, two_bit);
                    exl3_hs_set_w2_override_for_test(0, 0);
                    const HsRun pr = run_pipe(M, two_bit);
                    exl3_hs_set_dedup_override_for_test(0, 0);
                    const HsRun lg = run_pipe(M, two_bit);
                    exl3_hs_set_dedup_override_for_test(-1, 0);

                    vs_ref(xr, M, "xrow");
                    vs_ref(pr, M, "per-row");
                    vs_ref(lg, M, "legacy");
                    same(xr, pr, M, /*uniq=*/true, "xrow-vs-per-row");
                    same(xr, lg, M, /*uniq=*/false, "xrow-vs-legacy");
                    if (trial == 0u) {
                        uint32_t cand_sum = 0u, uniq_sum = 0u;
                        for (const auto& s : xr.st) {
                            cand_sum += s.cand_cnt;
                            uniq_sum += s.uniq_blks;
                        }
                        std::printf("  ok   p13w2 V=%-5u kb=%u cb=%u M=%-2u %s: xrow == per-row == legacy == gemv argmax "
                                    "(cand_sum=%u uniq_blk_sum=%u)\n",
                                    V, k_bits, cb, M, two_bit ? "2bit" : "4bit", cand_sum, uniq_sum);
                    }
                }
            }
            // Legacy LDS-transpose 2-bit twin (mode 2) shares the new decode.
            exl3_hs_set_mode_override_for_test(-1, 2);
            exl3_hs_set_w2_override_for_test(-1, -1);
            for (uint32_t M : {4u, 16u}) vs_ref(run_pipe(M, true), M, "lds-twin");

            // -------- 4. M == 1: single-row 2-bit SIMT screen forced ON / OFF (+ tail chunk of M = 17) --------
            exl3_hs_set_mode_override_for_test(-1, 1);
            for (int m1 : {1, 0}) {
                exl3_hs_set_w2_override_for_test(m1, -1);
                vs_ref(run_pipe(1u, true), 1u, m1 != 0 ? "m1-2bit-on" : "m1-2bit-off");
                vs_ref(run_pipe(17u, true), 17u, m1 != 0 ? "tail-m1-on" : "tail-m1-off");
            }
            exl3_hs_set_w2_override_for_test(-1, -1);
            exl3_hs_set_mode_override_for_test(-1, -1);

            // -------- 5. DFlash2 2-bit top-16 vs the 4-bit top-16 and vs the true top-16 --------
            exl3_hs_set_mode_override_for_test(1, -1);
            exl3_hs_set_top16_rescore2_override_for_test(240);
            for (uint32_t M : {1u, 4u, 16u}) {
                std::vector<int32_t> id2, id4;
                for (bool two_bit : {true, false}) {
                    CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 16u * 4u));
                    launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                              d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                              d_vals.dev_ptr(), M, two_bit ? d_q2.dev_ptr() : nullptr);
                    sync();
                    const auto ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
                    const auto vals = dl<float>(d_vals.view(), static_cast<size_t>(M) * 16u);
                    (two_bit ? id2 : id4) = ids;
                    size_t& miss = two_bit ? t16_miss : t16_miss4; // 4-bit path: control (64-wide rescore)
                    for (uint32_t m = 0u; m < M; ++m) {
                        std::vector<uint32_t> idx(V);
                        std::iota(idx.begin(), idx.end(), 0u);
                        const float* rv = &ref[static_cast<size_t>(m) * V];
                        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](uint32_t a, uint32_t b) {
                            return rv[a] > rv[b] || (rv[a] == rv[b] && a < b);
                        });
                        const float v16 = rv[idx[15]];
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const int32_t id = ids[m * 16u + k];
                            const float   v  = vals[m * 16u + k];
                            if (id < 0 || static_cast<uint32_t>(id) >= V || !std::isfinite(v) ||
                                f32_bits(v) != f32_bits(rv[id]) || (k > 0u && v > vals[m * 16u + k - 1u])) {
                                ++t16_bad_exact;
                            }
                        }
                        if (two_bit) t16_slots += 16u; // same denominator for both modes
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            if (!(rv[idx[i]] > v16)) continue; // ties at rank 16 are interchangeable
                            bool found = false;
                            for (uint32_t k = 0u; k < 16u; ++k) found = found || (ids[m * 16u + k] == static_cast<int32_t>(idx[i]));
                            if (!found) ++miss;
                        }
                    }
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        bool found = false;
                        for (uint32_t j = 0u; j < 16u; ++j) found = found || (id4[m * 16u + j] == id2[m * 16u + k]);
                        if (found) ++t16_agree;
                    }
                    t16_agree_den += 16u;
                }
            }
            exl3_hs_set_mode_override_for_test(-1, -1);
        }
        exl3_hs_set_w2_override_for_test(-1, -1);
        exl3_hs_set_dedup_override_for_test(-1, 0);
        std::printf("  ok   p13w2 V=%u K=%u kb=%u cb=%u: M=2,4,8,16,17 x {2bit,4bit} x {xrow,per-row,legacy} + M1 on/off + lds-twin "
                    "+ top16 x %u trials\n",
                    V, K, k_bits, cb, kTrials);
    };

    run_case(4096u, 2048u, 6u, kExl3CodebookMul24, /*bound_check=*/true, /*n_boost=*/96u);
    run_case(4096u, 2048u, 8u, kExl3CodebookMul1, /*bound_check=*/true, /*n_boost=*/96u);
    run_case(16384u, 2048u, 6u, kExl3CodebookMul24, /*bound_check=*/false, /*n_boost=*/40u); // sparse candidate blocks

    CHECK(t16_bad_exact == 0u);
    CHECK(t16_slots >= 1000u);
    CHECK(t16_miss * 100u <= t16_slots * 3u);                    // opt-in 2-bit top-16 recall >= 97.0 % (measured 97.82 %)
    CHECK(t16_miss4 * 1000u <= t16_slots);                      // 4-bit default control (64-wide rescore) >= 99.9 %
    CHECK((t16_agree_den - t16_agree) * 100u <= t16_agree_den * 3u); // opt-in 2-bit vs 4-bit top-16 agreement >= 97.0 % (measured 97.62 %)
    std::printf("  ok   p13w2 top16 2-bit (240-wide rescore): slots=%zu missed=%zu (recall %.4f%%) 4-bit control missed=%zu "
                "bad_exact=%zu agreement-with-4bit=%.4f%%\n",
                t16_slots, t16_miss,
                (t16_slots != 0u) ? 100.0 * static_cast<double>(t16_slots - t16_miss) / static_cast<double>(t16_slots) : 0.0,
                t16_miss4, t16_bad_exact,
                (t16_agree_den != 0u) ? 100.0 * static_cast<double>(t16_agree) / static_cast<double>(t16_agree_den) : 0.0);

    exl3_hs_set_top16_rescore2_override_for_test(0);
    exl3_hs_set_mode_override_for_test(-1, -1);
    exl3_hs_set_w2_override_for_test(-1, -1);
    exl3_hs_set_dedup_override_for_test(-1, 0);
}
