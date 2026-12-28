// core/kernels/tests/test_fitq2_prefill_gpu.inc — GPU property tests for `fitq2_prefill_wmma.hip`.
//
// Integration (in `test_fitq2_kernels_gpu.cpp`):
//   - top of file, with the other includes:   #include "fitq2_prefill_wmma.hpp"
//   - inside the anonymous namespace, AFTER all helpers / CHECK macros:  #include "test_fitq2_prefill_gpu.inc"
//   - in `main()`:  if (g_failures == 0) test_fitq2_prefill_wmma(*dev);
//
// References are the existing `launch_fitq2_dense_a8_wmma` / `launch_fitq2_moe_*_wmma` kernels (identical integer
// accumulation; only the FP32 reduction order / fast-math differs, hence tolerances instead of memcmp).

struct PfDiff {
    float max_abs = 0.0f;
    float max_ref = 1e-6f;
    bool  finite  = true;
    void add(float got, float ref) {
        if (!std::isfinite(got)) finite = false;
        max_abs = std::max(max_abs, std::fabs(got - ref));
        max_ref = std::max(max_ref, std::fabs(ref));
    }
};

void test_fitq2_prefill_dense(HipDevice& dev) {
    HipStream& st  = dev.compute_stream();
    uint32_t   rng = 0xF1720B01u;

    const uint32_t K = 2048u, M_max = 256u, N_max = 4096u;
    const uint32_t num_blks = K / 128u;

    const std::vector<uint32_t> h_sig_in  = make_random_signs(K, rng);
    const std::vector<uint32_t> h_sig_out = make_random_signs(N_max, rng);
    const std::vector<float>    h_srow    = make_random_srow(N_max, rng);
    const std::vector<uint16_t> h_x       = make_random_bf16(size_t(M_max) * K, 1.0f, rng);

    DeviceBuffer d_x, d_si, d_so, d_sr, d_a8, d_sc, d_ws, d_ref, d_got;
    CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
    CHECK_OK(dev.alloc_device(h_sig_in.size() * 4u, &d_si));
    CHECK_OK(dev.alloc_device(h_sig_out.size() * 4u, &d_so));
    CHECK_OK(dev.alloc_device(h_srow.size() * 4u, &d_sr));
    CHECK_OK(dev.alloc_device(size_t(M_max) * K, &d_a8));
    CHECK_OK(dev.alloc_device(size_t(M_max) * num_blks * 4u, &d_sc));
    CHECK_OK(dev.alloc_device(M_max * 4u, &d_ws));
    CHECK_OK(dev.alloc_device(size_t(M_max) * N_max * 4u, &d_ref));
    CHECK_OK(dev.alloc_device(size_t(M_max) * N_max * 4u, &d_got));
    CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sig_in.data(), d_si.view(), d_si.size()));
    CHECK_OK(st.upload_sync(h_sig_out.data(), d_so.view(), d_so.size()));
    CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));
    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_si.dev_ptr(), d_a8.dev_ptr(),
                                      d_sc.dev_ptr(), d_ws.dev_ptr(), M_max, K, 128u, 128u);
    CHECK_OK(st.synchronize());

    // Exercise small grids too (production threshold is 64 workgroups).
    set_fitq2_dense_pf_w2_min_blocks(1u);

    const Fitq2CodeType codes[3] = {Fitq2CodeType::FQ4, Fitq2CodeType::FQ5, Fitq2CodeType::FQ6};
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        const bool           p8   = (ci == 3u);
        const Fitq2CodeType  code = p8 ? Fitq2CodeType::FQ4 : codes[ci];
        const Fitq2CodeSpec* sp   = fitq2_code_spec(code);
        for (uint32_t N : {256u, 2048u, 4096u}) {
            std::vector<uint32_t> h_w;
            if (p8) {
                h_w.resize(size_t(N) * K / 4u);
                for (auto& w : h_w) w = xorshift32(rng);
            } else {
                h_w = make_packed_matrix_input_major(code, N, K, rng);
            }
            DeviceBuffer d_w;
            CHECK_OK(dev.alloc_device(h_w.size() * 4u, &d_w));
            CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));

            for (uint32_t M : {128u, 192u, 256u}) {
                for (uint32_t rot_out : {1u, 128u}) {
                    for (uint32_t f32 : {0u, 1u}) {
                        Fitq2DenseParams p{};
                        p.M = M; p.N = N; p.K = K; p.rot_in = 128u; p.rot_out = rot_out; p.a8_block_size = 128u;
                        p.unit       = p8 ? 1.0f : sp->default_unit;
                        p.kind       = p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
                        p.code       = code;
                        p.out_is_f32 = (f32 != 0u);
                        const void* os = (rot_out > 1u) ? d_so.dev_ptr() : nullptr;

                        CHECK_OK(st.memset_async(d_got.view(), 0xFF, d_got.size()));
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                   d_w.dev_ptr(), d_sr.dev_ptr(), os, d_ref.dev_ptr(), p);
                        CHECK(launch_fitq2_dense_pf_w2(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(),
                                                       d_ws.dev_ptr(), d_w.dev_ptr(), d_sr.dev_ptr(), os,
                                                       d_got.dev_ptr(), p),
                              "dense_pf_w2 refused M=%u N=%u", M, N);
                        CHECK_OK(st.synchronize());

                        const size_t es = f32 ? 4u : 2u;
                        const size_t nb = size_t(M) * N * es;
                        std::vector<uint8_t> hr(nb), hg(nb);
                        CHECK_OK(st.download_sync(d_ref.view(0, nb), hr.data(), nb));
                        CHECK_OK(st.download_sync(d_got.view(0, nb), hg.data(), nb));
                        PfDiff d;
                        for (size_t i = 0; i < size_t(M) * N; ++i) {
                            float r = 0.0f, g = 0.0f;
                            if (f32) {
                                std::memcpy(&r, hr.data() + i * 4u, 4u);
                                std::memcpy(&g, hg.data() + i * 4u, 4u);
                            } else {
                                uint16_t rb = 0u, gb = 0u;
                                std::memcpy(&rb, hr.data() + i * 2u, 2u);
                                std::memcpy(&gb, hg.data() + i * 2u, 2u);
                                r = host_bf16_to_f32(rb);
                                g = host_bf16_to_f32(gb);
                            }
                            d.add(g, r);
                        }
                        const float tol = f32 ? (2e-4f * d.max_ref + 1e-5f) : (1e-2f * d.max_ref + 1e-4f);
                        CHECK(d.finite && d.max_abs <= tol,
                              "dense_pf_w2 code=%s M=%u N=%u rot=%u f32=%u: max_abs=%.6g tol=%.6g finite=%d",
                              p8 ? "plain8" : sp->name, M, N, rot_out, f32, d.max_abs, tol, int(d.finite));
                    }
                }
            }
        }
    }
    set_fitq2_dense_pf_w2_min_blocks(0u);
    std::printf("  [PASS] FITQ2 dense prefill 128x256 (fq4/fq5/fq6/plain8, M=128/192/256, N=256/2048/4096)\n");
}

// `hot == true`: codes fq3..fq5 only (compact kernel). `hot == false`: adds fq2 / fq2p5 / fq6 (all-code kernel).
void test_fitq2_prefill_moe(HipDevice& dev, uint32_t I, uint32_t T, bool hot) {
    HipStream& st  = dev.compute_stream();
    uint32_t   rng = 0xF1720B02u ^ (I + T * 7u + (hot ? 1u : 0u));

    const uint32_t H = 2048u, E = 16u, topk = 8u, P = T * topk;
    const uint32_t blks_h = H / 128u, blks_i = I / 128u;

    std::vector<uint32_t>        w13_slab, w2_slab;
    std::vector<Fitq2ExpertDesc> d13(E), d2(E);
    std::vector<uint32_t>        os13, os2, sin2;
    std::vector<float>           sr13, sr2;
    uint32_t                     mask13 = 0u, mask2 = 0u;
    auto append = [](auto& dst, const auto& src) { dst.insert(dst.end(), src.begin(), src.end()); };
    auto pick = [&](uint32_t i) -> Fitq2CodeType {
        const Fitq2CodeType hot_codes[5] = {Fitq2CodeType::FQ3, Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4,
                                            Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ5};
        const Fitq2CodeType all_codes[8] = {Fitq2CodeType::FQ3, Fitq2CodeType::FQ2,   Fitq2CodeType::FQ4,
                                            Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ5, Fitq2CodeType::FQ6,
                                            Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5};
        return hot ? hot_codes[i % 5u] : all_codes[i % 8u];
    };
    for (uint32_t e = 0u; e < E; ++e) {
        const Fitq2CodeType c13 = pick(e), c2 = pick(e + 3u);
        mask13 |= 1u << static_cast<uint32_t>(c13);
        mask2 |= 1u << static_cast<uint32_t>(c2);
        d13[e].payload_offset_u32 = w13_slab.size();
        d13[e].unit               = fitq2_code_spec(c13)->default_unit;
        d13[e].code_type          = static_cast<uint32_t>(c13);
        append(w13_slab, make_packed_matrix_input_major(c13, 2u * I, H, rng));
        d2[e].payload_offset_u32 = w2_slab.size();
        d2[e].unit               = fitq2_code_spec(c2)->default_unit;
        d2[e].code_type          = static_cast<uint32_t>(c2);
        append(w2_slab, make_packed_matrix_input_major(c2, H, I, rng));
        append(sr13, make_random_srow(2u * I, rng));
        append(sr2, make_random_srow(H, rng));
        append(os13, make_random_signs(2u * I, rng));
        append(os2, make_random_signs(H, rng));
        append(sin2, make_random_signs(I, rng));
    }
    const std::vector<uint32_t> sig_in = make_random_signs(H, rng);
    const std::vector<uint16_t> h_x    = make_random_bf16(size_t(T) * H, 1.0f, rng);
    std::vector<int32_t>        eids(P);
    std::vector<float>          ewts(P);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < topk; ++k) {
            eids[t * topk + k] = static_cast<int32_t>((t * 3u + k * 2u) % E); // 8 distinct experts per token
            ewts[t * topk + k] = 0.05f + 0.02f * static_cast<float>(k);
        }
    }

    std::vector<std::unique_ptr<DeviceBuffer>> pool;
    bool alloc_ok = true;
    auto alloc = [&](size_t bytes) -> void* {
        pool.push_back(std::make_unique<DeviceBuffer>());
        if (!dev.alloc_device(bytes, pool.back().get()).ok()) {
            alloc_ok = false;
            return nullptr;
        }
        return pool.back()->dev_ptr();
    };
    auto upload = [&](const auto& v) -> void* {
        const size_t bytes = v.size() * sizeof(v[0]);
        void*        p     = alloc(bytes);
        if (p != nullptr && !st.upload_sync(v.data(), pool.back()->view(), bytes).ok()) alloc_ok = false;
        return p;
    };

    void* x = upload(h_x);
    void* si = upload(sig_in);
    void* ids = upload(eids);
    void* wt = upload(ewts);
    void* s13 = upload(w13_slab);
    void* s2 = upload(w2_slab);
    auto* desc13 = static_cast<Fitq2ExpertDesc*>(upload(d13));
    auto* desc2 = static_cast<Fitq2ExpertDesc*>(upload(d2));
    void* srow13 = upload(sr13);
    void* srow2 = upload(sr2);
    void* osg13 = upload(os13);
    void* osg2 = upload(os2);
    void* sin_w2 = upload(sin2);
    void* a8 = alloc(size_t(T) * H);
    void* sc = alloc(size_t(T) * blks_h * 4u);
    void* ws = alloc(T * 4u);
    void* counts = alloc(E * 4u);
    void* off = alloc((E + 1u) * 4u);
    void* pos = alloc(P * 4u);
    void* src = alloc(P * 4u);
    void* tile = alloc(fitq_moe_tile_ws_bytes(P, E));
    void* mid_bf = alloc(size_t(P) * I * 2u);
    void* y_pair = alloc(size_t(P) * H * 2u);
    void* y_ref = alloc(size_t(T) * H * 4u);
    void* y_got = alloc(size_t(T) * H * 4u);
    void* y_got_na = alloc(size_t(T) * H * 4u);
    void* m_a8[2] = {alloc(size_t(P) * I), alloc(size_t(P) * I)};
    void* m_sc[2] = {alloc(size_t(P) * blks_i * 4u), alloc(size_t(P) * blks_i * 4u)};
    void* m_ws[2] = {alloc(P * 4u), alloc(P * 4u)};
    CHECK(alloc_ok, "prefill MoE alloc / upload failed");

    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), x, si, a8, sc, ws, T, H, 128u, 128u);
    launch_fitq_moe_group_prep(st.native_handle(), ids, counts, off, pos, src, T, E, topk);

    Fitq2MoeParams p13{};
    p13.num_rows = T; p13.num_experts = E; p13.topk = topk; p13.hidden_size = H; p13.inter_size = I;
    p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
    p13.activation = FitqMoeActivation::SiluSwiglu;
    p13.code_mask  = mask13;
    Fitq2MoeParams p2 = p13;
    p2.code_mask      = mask2;

    launch_fitq2_moe_w13_het_a8_wmma_gather(st.native_handle(), a8, sc, ws, wt, src, off, s13, desc13, srow13, osg13,
                                            sin_w2, 128u, tile, mid_bf, m_a8[0], m_sc[0], m_ws[0], P, T, p13);
    launch_fitq2_moe_w2_het_a8_wmma(st.native_handle(), m_a8[0], m_sc[0], m_ws[0], off, s2, desc2, srow2, osg2, tile,
                                    y_pair, P, T, p2);
    launch_fitq_moe_scatter_combine_bf16(st.native_handle(), y_pair, pos, y_ref, T, topk, H, true, nullptr);

    CHECK(launch_fitq2_moe_w13_pf_fast(st.native_handle(), a8, sc, ws, wt, src, off, s13, desc13, srow13, osg13,
                                       sin_w2, 128u, tile, mid_bf, m_a8[1], m_sc[1], m_ws[1], P, T, p13),
          "w13_pf_fast refused I=%u T=%u", I, T);
    CHECK(launch_fitq2_moe_w2_pf_fast(st.native_handle(), m_a8[1], m_sc[1], m_ws[1], off, s2, desc2, srow2,
                                      osg2, tile, y_pair, P, T, p2),
          "w2_pf_fast refused I=%u T=%u", I, T);
    launch_fitq_moe_scatter_combine_bf16(st.native_handle(), y_pair, pos, y_got_na, T, topk, H, true, nullptr);
    CHECK(launch_fitq2_moe_w2_pf_atomic_fast(st.native_handle(), m_a8[1], m_sc[1], m_ws[1], src, off, s2, desc2, srow2,
                                             osg2, tile, y_got, P, T, p2),
          "w2_pf_atomic_fast refused I=%u T=%u", I, T);
    CHECK_OK(st.synchronize());

    auto download = [&](void* dptr, auto& out) {
        for (auto& b : pool) {
            if (b->dev_ptr() == dptr) return st.download_sync(b->view(), out.data(), out.size() * sizeof(out[0])).ok();
        }
        return false;
    };
    std::vector<int8_t> a_ref(size_t(P) * I), a_got(size_t(P) * I);
    std::vector<float>  sc_ref(size_t(P) * blks_i), sc_got(size_t(P) * blks_i), ws_ref(P), ws_got(P);
    std::vector<float>  yr(size_t(T) * H), yg(size_t(T) * H), yg_na(size_t(T) * H);
    CHECK(download(m_a8[0], a_ref) && download(m_a8[1], a_got) && download(m_sc[0], sc_ref) &&
              download(m_sc[1], sc_got) && download(m_ws[0], ws_ref) && download(m_ws[1], ws_got) &&
              download(y_ref, yr) && download(y_got, yg) && download(y_got_na, yg_na),
          "prefill MoE download failed");

    // `mid` quantization contract: int8 within 1 step (rare ties), scales and weighted sums close.
    size_t off_by_one = 0u;
    for (size_t i = 0; i < a_ref.size(); ++i) {
        const int d = std::abs(int(a_ref[i]) - int(a_got[i]));
        CHECK(d <= 1, "w13_pf_fast mid_a8 diff %d at %zu (I=%u T=%u hot=%d)", d, i, I, T, int(hot));
        off_by_one += static_cast<size_t>(d);
    }
    CHECK(off_by_one <= a_ref.size() / 20u, "w13_pf_fast mid_a8: %zu of %zu differ", off_by_one, a_ref.size());
    for (size_t i = 0; i < sc_ref.size(); ++i) {
        CHECK(std::fabs(sc_ref[i] - sc_got[i]) <= 1e-2f * std::fabs(sc_ref[i]) + 1e-9f,
              "w13_pf_fast mid_scale %zu: %.8g vs %.8g", i, sc_got[i], sc_ref[i]);
    }
    for (size_t p = 0; p < ws_ref.size(); ++p) {
        float bound = 0.0f; // |wsuma| <= sum_b scale_b * 128 * 127
        for (uint32_t b = 0u; b < blks_i; ++b) bound += std::fabs(sc_ref[p * blks_i + b]) * 128.0f * 127.0f;
        CHECK(std::fabs(ws_ref[p] - ws_got[p]) <= 1e-3f * bound + 1e-6f, "w13_pf_fast mid_wsuma %zu: %.8g vs %.8g",
              p, ws_got[p], ws_ref[p]);
    }
    PfDiff d, d_na;
    for (size_t i = 0; i < yr.size(); ++i) {
        d.add(yg[i], yr[i]);
        d_na.add(yg_na[i], yr[i]);
    }
    CHECK(d_na.finite && d_na.max_abs <= 1e-2f * d_na.max_ref + 1e-3f,
          "prefill MoE non-atomic y I=%u T=%u hot=%d: max_abs=%.6g max_ref=%.6g finite=%d", I, T, int(hot),
          d_na.max_abs, d_na.max_ref, int(d_na.finite));
    CHECK(d.finite && d.max_abs <= 1e-2f * d.max_ref + 1e-3f,
          "prefill MoE atomic y I=%u T=%u hot=%d: max_abs=%.6g max_ref=%.6g finite=%d", I, T, int(hot), d.max_abs,
          d.max_ref, int(d.finite));
}

void test_fitq2_dequant_orig_bf16(HipDevice& dev) {
    HipStream& st  = dev.compute_stream();
    uint32_t   rng = 0xF1720D01u;
    const uint32_t M = 64u, N = 256u, K = 512u;
    const uint32_t num_blks = K / 128u;

    const std::vector<uint32_t> h_sig_in  = make_random_signs(K, rng);
    const std::vector<uint32_t> h_sig_out = make_random_signs(N, rng);
    const std::vector<float>    h_srow    = make_random_srow(N, rng);
    const std::vector<uint16_t> h_x       = make_random_bf16(size_t(M) * K, 1.0f, rng);

    DeviceBuffer d_x, d_si, d_so, d_sr, d_a8, d_sc, d_ws, d_tmp, d_wbf16, d_ref, d_got;
    CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
    CHECK_OK(dev.alloc_device(h_sig_in.size() * 4u, &d_si));
    CHECK_OK(dev.alloc_device(h_sig_out.size() * 4u, &d_so));
    CHECK_OK(dev.alloc_device(h_srow.size() * 4u, &d_sr));
    CHECK_OK(dev.alloc_device(size_t(M) * K, &d_a8));
    CHECK_OK(dev.alloc_device(size_t(M) * num_blks * 4u, &d_sc));
    CHECK_OK(dev.alloc_device(M * 4u, &d_ws));
    CHECK_OK(dev.alloc_device(size_t(N) * K * 4u, &d_tmp));
    CHECK_OK(dev.alloc_device(size_t(N) * K * 2u, &d_wbf16));
    CHECK_OK(dev.alloc_device(size_t(M) * N * 4u, &d_ref));
    CHECK_OK(dev.alloc_device(size_t(M) * N * 4u, &d_got));
    CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sig_in.data(), d_si.view(), d_si.size()));
    CHECK_OK(st.upload_sync(h_sig_out.data(), d_so.view(), d_so.size()));
    CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));

    const Fitq2CodeType codes[3] = {Fitq2CodeType::FQ4, Fitq2CodeType::FQ5, Fitq2CodeType::FQ6};
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        const bool           p8   = (ci == 3u);
        const Fitq2CodeType  code = p8 ? Fitq2CodeType::FQ4 : codes[ci];
        const Fitq2CodeSpec* sp   = fitq2_code_spec(code);
        std::vector<uint32_t> h_w;
        if (p8) {
            h_w.resize(size_t(N) * K / 4u);
            for (auto& w : h_w) w = xorshift32(rng);
        } else {
            h_w = make_packed_matrix_input_major(code, N, K, rng);
        }
        DeviceBuffer d_w;
        CHECK_OK(dev.alloc_device(h_w.size() * 4u, &d_w));
        CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));

        for (uint32_t rot_in : {1u, 128u}) {
            launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(),
                                              (rot_in > 1u) ? d_si.dev_ptr() : nullptr, d_a8.dev_ptr(), d_sc.dev_ptr(),
                                              d_ws.dev_ptr(), M, K, rot_in, 128u);
            for (uint32_t rot_out : {1u, 128u}) {
                Fitq2DenseParams p{};
                p.M = M; p.N = N; p.K = K; p.rot_in = rot_in; p.rot_out = rot_out; p.a8_block_size = 128u;
                p.unit       = p8 ? 1.0f : sp->default_unit;
                p.kind       = p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
                p.code       = code;
                p.out_is_f32 = true;
                const void* sin_p = (rot_in > 1u) ? d_si.dev_ptr() : nullptr;
                const void* os_p  = (rot_out > 1u) ? d_so.dev_ptr() : nullptr;

                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w.dev_ptr(), d_sr.dev_ptr(), os_p, d_ref.dev_ptr(), p);
                CHECK(launch_fitq2_dequant_orig_bf16(st.native_handle(), d_w.dev_ptr(), d_sr.dev_ptr(), sin_p, os_p,
                                                     d_tmp.dev_ptr(), d_wbf16.dev_ptr(), N, K, rot_in, rot_out, p.unit,
                                                     p.kind, code),
                      "dequant_orig_bf16 refused");
                CHECK_OK(dev.blaslt().gemm_bf16_to_f32(st, d_x.view(), d_wbf16.view(), d_got.view(), M, N, K, false,
                                                       true));
                CHECK_OK(st.synchronize());

                std::vector<float> hr(size_t(M) * N), hg(size_t(M) * N);
                CHECK_OK(st.download_sync(d_ref.view(), hr.data(), hr.size() * 4u));
                CHECK_OK(st.download_sync(d_got.view(), hg.data(), hg.size() * 4u));
                double sum_sq = 0.0, ref_sq = 0.0;
                bool   finite = true;
                for (size_t i = 0; i < hr.size(); ++i) {
                    if (!std::isfinite(hg[i])) finite = false;
                    const double diff = double(hg[i]) - double(hr[i]);
                    sum_sq += diff * diff;
                    ref_sq += double(hr[i]) * double(hr[i]);
                }
                const double rel_rms = std::sqrt(sum_sq / std::max(ref_sq, 1e-12));
                // Difference is solely the A8 block-128 activation quantization noise (~0.5% RMS).
                CHECK(finite && rel_rms < 0.02,
                      "dequant_orig_bf16 code=%s rot_in=%u rot_out=%u: rel_rms=%.6g finite=%d",
                      p8 ? "plain8" : sp->name, rot_in, rot_out, rel_rms, int(finite));
            }
        }
    }
    std::printf("  [PASS] FITQ2 GPU dequant_orig_bf16 + hipBLASLt BF16 (fq4/fq5/fq6/plain8, rot_in/out=1/128)\n");
}

void test_fitq2_dequant_orig_fp8(HipDevice& dev) {
    HipStream&     st       = dev.compute_stream();
    uint32_t       rng      = 0xF1720F08u;
    const uint32_t M = 64u, N = 256u, K = 512u;
    const uint32_t num_blks = K / 128u;

    const std::vector<uint32_t> h_sig_in  = make_random_signs(K, rng);
    const std::vector<uint32_t> h_sig_out = make_random_signs(N, rng);
    const std::vector<float>    h_srow    = make_random_srow(N, rng);
    const std::vector<uint16_t> h_x       = make_random_bf16(size_t(M) * K, 1.0f, rng);
    const float                 h_one     = 1.0f;

    DeviceBuffer d_x, d_si, d_so, d_sr, d_a8, d_sc, d_ws, d_tmp, d_wfp8, d_wsc, d_xfp8, d_xsc, d_one, d_ref, d_gf32,
        d_gbf16;
    CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
    CHECK_OK(dev.alloc_device(h_sig_in.size() * 4u, &d_si));
    CHECK_OK(dev.alloc_device(h_sig_out.size() * 4u, &d_so));
    CHECK_OK(dev.alloc_device(h_srow.size() * 4u, &d_sr));
    CHECK_OK(dev.alloc_device(size_t(M) * K, &d_a8));
    CHECK_OK(dev.alloc_device(size_t(M) * num_blks * 4u, &d_sc));
    CHECK_OK(dev.alloc_device(M * 4u, &d_ws));
    CHECK_OK(dev.alloc_device(size_t(N) * K * 4u, &d_tmp));
    CHECK_OK(dev.alloc_device(size_t(N) * K, &d_wfp8));
    CHECK_OK(dev.alloc_device(N * 4u, &d_wsc));
    CHECK_OK(dev.alloc_device(size_t(M) * K, &d_xfp8));
    CHECK_OK(dev.alloc_device(M * 4u, &d_xsc));
    CHECK_OK(dev.alloc_device(4u, &d_one));
    CHECK_OK(dev.alloc_device(size_t(M) * N * 4u, &d_ref));
    CHECK_OK(dev.alloc_device(size_t(M) * N * 4u, &d_gf32));
    CHECK_OK(dev.alloc_device(size_t(M) * N * 2u, &d_gbf16));
    CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sig_in.data(), d_si.view(), d_si.size()));
    CHECK_OK(st.upload_sync(h_sig_out.data(), d_so.view(), d_so.size()));
    CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));
    CHECK_OK(st.upload_sync(&h_one, d_one.view(), 4u));

    launch_fitq2_bf16_to_fp8_rowwise(st.native_handle(), d_x.dev_ptr(), d_xfp8.dev_ptr(), d_xsc.dev_ptr(), M, K);

    const Fitq2CodeType codes[3] = {Fitq2CodeType::FQ4, Fitq2CodeType::FQ5, Fitq2CodeType::FQ6};
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        const bool            p8   = (ci == 3u);
        const Fitq2CodeType   code = p8 ? Fitq2CodeType::FQ4 : codes[ci];
        const Fitq2CodeSpec*  sp   = fitq2_code_spec(code);
        std::vector<uint32_t> h_w;
        if (p8) {
            h_w.resize(size_t(N) * K / 4u);
            for (auto& w : h_w) w = xorshift32(rng);
        } else {
            h_w = make_packed_matrix_input_major(code, N, K, rng);
        }
        DeviceBuffer d_w;
        CHECK_OK(dev.alloc_device(h_w.size() * 4u, &d_w));
        CHECK_OK(st.upload_sync(h_w.data(), d_w.view(), d_w.size()));

        for (uint32_t rot_in : {1u, 128u}) {
            launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(),
                                              (rot_in > 1u) ? d_si.dev_ptr() : nullptr, d_a8.dev_ptr(), d_sc.dev_ptr(),
                                              d_ws.dev_ptr(), M, K, rot_in, 128u);
            for (uint32_t rot_out : {1u, 128u}) {
                Fitq2DenseParams p{};
                p.M = M; p.N = N; p.K = K; p.rot_in = rot_in; p.rot_out = rot_out; p.a8_block_size = 128u;
                p.unit       = p8 ? 1.0f : sp->default_unit;
                p.kind       = p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
                p.code       = code;
                p.out_is_f32 = true;
                const void* sin_p = (rot_in > 1u) ? d_si.dev_ptr() : nullptr;
                const void* os_p  = (rot_out > 1u) ? d_so.dev_ptr() : nullptr;

                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w.dev_ptr(), d_sr.dev_ptr(), os_p, d_ref.dev_ptr(), p);
                CHECK(launch_fitq2_dequant_orig_fp8(st.native_handle(), d_w.dev_ptr(), d_sr.dev_ptr(), sin_p, os_p,
                                                    d_tmp.dev_ptr(), d_wfp8.dev_ptr(), d_wsc.dev_ptr(), N, K, rot_in,
                                                    rot_out, p.unit, p.kind, code),
                      "dequant_orig_fp8 refused");
                CHECK_OK(dev.blaslt().gemm_fp8_to_f32(st, d_xfp8.view(), d_wfp8.view(), d_one.view(), d_one.view(),
                                                      d_gf32.view(), M, N, K, false, true, 1.0f, 0.0f));
                launch_fitq2_scale_f32_outer_inplace(st.native_handle(), d_gf32.dev_ptr(), d_xsc.dev_ptr(),
                                                     d_wsc.dev_ptr(), M, N);
                CHECK_OK(dev.blaslt().gemm_fp8_to_bf16(st, d_xfp8.view(), d_wfp8.view(), d_xsc.view(), d_wsc.view(),
                                                       d_gbf16.view(), M, N, K, false, true, 1.0f, 0.0f));
                CHECK_OK(st.synchronize());

                std::vector<float>    hr(size_t(M) * N), hg32(size_t(M) * N);
                std::vector<uint16_t> hg16(size_t(M) * N);
                CHECK_OK(st.download_sync(d_ref.view(), hr.data(), hr.size() * 4u));
                CHECK_OK(st.download_sync(d_gf32.view(), hg32.data(), hg32.size() * 4u));
                CHECK_OK(st.download_sync(d_gbf16.view(), hg16.data(), hg16.size() * 2u));
                double sq32 = 0.0, sq16 = 0.0, ref_sq = 0.0;
                bool   fin = true;
                for (size_t i = 0; i < hr.size(); ++i) {
                    const float g16 = host_bf16_to_f32(hg16[i]);
                    if (!std::isfinite(hg32[i]) || !std::isfinite(g16)) fin = false;
                    const double d32 = double(hg32[i]) - double(hr[i]);
                    const double d16 = double(g16) - double(hr[i]);
                    sq32 += d32 * d32;
                    sq16 += d16 * d16;
                    ref_sq += double(hr[i]) * double(hr[i]);
                }
                const double rms32 = std::sqrt(sq32 / std::max(ref_sq, 1e-12));
                const double rms16 = std::sqrt(sq16 / std::max(ref_sq, 1e-12));
                CHECK(fin && rms32 < 0.05 && rms16 < 0.05,
                      "dequant_orig_fp8 code=%s rot_in=%u rot_out=%u: rms32=%.6g rms16=%.6g fin=%d",
                      p8 ? "plain8" : sp->name, rot_in, rot_out, rms32, rms16, int(fin));
            }
        }
    }
    std::printf("  [PASS] FITQ2 GPU dequant_orig_fp8 + hipBLASLt FP8 (F32+BF16, fq4/fq5/fq6/plain8, rot_in/out=1/128)\n");

    // Property test: chunked FP8 prefill (2 x M) is 0-bit-diff vs single-chunk M for both BF16 & F32 outputs
    // (guards the `kFitq2BlasltChunkM = 4096` batch=4 ctx=4096 T=0 parity invariant).
    {
        const uint32_t Mc = 64u, M2 = 128u;
        const std::vector<uint16_t> hx2 = make_random_bf16(size_t(M2) * K, 1.0f, rng);
        const std::vector<uint32_t> hw  = make_packed_matrix_input_major(Fitq2CodeType::FQ6, N, K, rng);
        DeviceBuffer dx2, dw, dxf2, dxs2, dy1_bf, dy2_bf, dy1_f32, dy2_f32;
        CHECK_OK(dev.alloc_device(hx2.size() * 2u, &dx2));
        CHECK_OK(dev.alloc_device(hw.size() * 4u, &dw));
        CHECK_OK(dev.alloc_device(size_t(M2) * K, &dxf2));
        CHECK_OK(dev.alloc_device(M2 * 4u, &dxs2));
        CHECK_OK(dev.alloc_device(size_t(M2) * N * 2u, &dy1_bf));
        CHECK_OK(dev.alloc_device(size_t(M2) * N * 2u, &dy2_bf));
        CHECK_OK(dev.alloc_device(size_t(M2) * N * 4u, &dy1_f32));
        CHECK_OK(dev.alloc_device(size_t(M2) * N * 4u, &dy2_f32));
        CHECK_OK(st.upload_sync(hx2.data(), dx2.view(), dx2.size()));
        CHECK_OK(st.upload_sync(hw.data(), dw.view(), dw.size()));
        CHECK(launch_fitq2_dequant_orig_fp8(st.native_handle(), dw.dev_ptr(), d_sr.dev_ptr(), d_si.dev_ptr(),
                                            d_so.dev_ptr(), d_tmp.dev_ptr(), d_wfp8.dev_ptr(), d_wsc.dev_ptr(), N, K,
                                            128u, 128u, fitq2_code_spec(Fitq2CodeType::FQ6)->default_unit,
                                            FitqStorageKind::Packed, Fitq2CodeType::FQ6),
              "chunked fp8 dequant refused");
        // Quantize full M2 once, run 2 chunks of Mc:
        launch_fitq2_bf16_to_fp8_rowwise(st.native_handle(), dx2.dev_ptr(), dxf2.dev_ptr(), dxs2.dev_ptr(), M2, K);
        for (uint32_t c = 0u; c < 2u; ++c) {
            const DeviceView ac = dxf2.view().slice(size_t(c) * Mc * K, size_t(Mc) * K);
            const DeviceView sc = dxs2.view().slice(size_t(c) * Mc * 4u, size_t(Mc) * 4u);
            const DeviceView yb = dy2_bf.view().slice(size_t(c) * Mc * N * 2u, size_t(Mc) * N * 2u);
            const DeviceView yf = dy2_f32.view().slice(size_t(c) * Mc * N * 4u, size_t(Mc) * N * 4u);
            CHECK_OK(dev.blaslt().gemm_fp8_to_bf16(st, ac, d_wfp8.view(), sc, d_wsc.view(), yb, Mc, N, K, false, true, 1.0f, 0.0f));
            CHECK_OK(dev.blaslt().gemm_fp8_to_f32(st, ac, d_wfp8.view(), d_one.view(), d_one.view(), yf, Mc, N, K, false, true, 1.0f, 0.0f));
            launch_fitq2_scale_f32_outer_inplace(st.native_handle(), yf.dev_ptr, sc.dev_ptr, d_wsc.dev_ptr(), Mc, N);
        }
        // Quantize each Mc independently and run:
        for (uint32_t c = 0u; c < 2u; ++c) {
            const DeviceView xc = dx2.view().slice(size_t(c) * Mc * K * 2u, size_t(Mc) * K * 2u);
            launch_fitq2_bf16_to_fp8_rowwise(st.native_handle(), xc.dev_ptr, d_xfp8.dev_ptr(), d_xsc.dev_ptr(), Mc, K);
            const DeviceView yb = dy1_bf.view().slice(size_t(c) * Mc * N * 2u, size_t(Mc) * N * 2u);
            const DeviceView yf = dy1_f32.view().slice(size_t(c) * Mc * N * 4u, size_t(Mc) * N * 4u);
            CHECK_OK(dev.blaslt().gemm_fp8_to_bf16(st, d_xfp8.view(), d_wfp8.view(), d_xsc.view(), d_wsc.view(), yb, Mc, N, K, false, true, 1.0f, 0.0f));
            CHECK_OK(dev.blaslt().gemm_fp8_to_f32(st, d_xfp8.view(), d_wfp8.view(), d_one.view(), d_one.view(), yf, Mc, N, K, false, true, 1.0f, 0.0f));
            launch_fitq2_scale_f32_outer_inplace(st.native_handle(), yf.dev_ptr, d_xsc.dev_ptr(), d_wsc.dev_ptr(), Mc, N);
        }
        CHECK_OK(st.synchronize());
        std::vector<uint16_t> b1(size_t(M2) * N), b2(size_t(M2) * N);
        std::vector<uint32_t> f1(size_t(M2) * N), f2(size_t(M2) * N);
        CHECK_OK(st.download_sync(dy1_bf.view(), b1.data(), b1.size() * 2u));
        CHECK_OK(st.download_sync(dy2_bf.view(), b2.data(), b2.size() * 2u));
        CHECK_OK(st.download_sync(dy1_f32.view(), f1.data(), f1.size() * 4u));
        CHECK_OK(st.download_sync(dy2_f32.view(), f2.data(), f2.size() * 4u));
        CHECK(b1 == b2 && f1 == f2, "FP8 chunked (2xMc) vs independent Mc must be 0-bit-diff");
        std::printf("  [PASS] FITQ2 FP8 chunking 0-bit-diff property (2x64 == independent 64, BF16+F32)\n");
    }
}

void test_fitq2_prefill_wmma(HipDevice& dev) {
    const int before = g_failures;
    test_fitq2_dequant_orig_bf16(dev);
    if (g_failures != before) return;
    test_fitq2_dequant_orig_fp8(dev);
    if (g_failures != before) return;
    test_fitq2_prefill_dense(dev);
    if (g_failures != before) return;
    ::setenv("MAGNETO_FITQ2_MOE_PF_FAST", "1", 1);
    // I=256: fused A8 quant in `w13`; I=512: separate quantizer. T=96 -> BM=64, T=128/192 -> BM=128.
    for (uint32_t I : {256u, 512u}) {
        for (uint32_t T : {96u, 128u, 192u}) {
            for (bool hot : {true, false}) {
                test_fitq2_prefill_moe(dev, I, T, hot);
                if (g_failures != before) return;
            }
        }
    }
    std::printf("  [PASS] FITQ2 MoE prefill w13 + non-atomic/atomic w2 (I=256/512, T=96/128/192, hot + all-code kernels)\n");
}
