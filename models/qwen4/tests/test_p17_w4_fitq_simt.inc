// models/qwen4/tests/test_p17_w4_fitq_simt.inc — [p17w4] FITQ SIMT P17 W4 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER
// `test_p17_w3_fitq_simt.inc`. The owner of that file must add:
//     #include "test_p17_w4_fitq_simt.inc"        (after test_p17_w3_fitq_simt.inc)
//     test_p17_w4_fitq_simt();                      (in `main`, after `test_p17_w3_fitq_simt();`)
// and `fitq_launchers.hpp` must declare `launch_fitq_moe_group_prep_and_tiles_e256` and the 3 setters
// `fitq_set_{moe_prep_e256,rot256_expert,packed_fused_sk}_p17_override_for_test(int)`.
//
//   [p17w4-1] `MAGNETO_FITQ_MOE_PREP_E256_P17`: single-block atomic-free `E == 256` group-prep (+ tile build):
//             `off` bit-exact vs the classic 4-launch path (override 0); `tok_pair_pos` / `sorted_src_pair` exact vs a host
//             reference (ascending-`p` order inside an expert) and valid (permutation) for the classic path; tiles
//             (`num_tiles` / `(e << 16) | (t * bm)`) exact vs a host reference built from `off`; two runs identical;
//             R up to 64 (512 pairs), skewed / empty experts, invalid ids (-1 pos), 513 pairs / bad args => `false`.
//   [p17w4-2] `MAGNETO_FITQ_ROT256_EXPERT_P17`: per-expert `rot_in == 256` quantizer, `K in {256, 512}`, ON vs OFF, both
//             `is_grouped_off` values, `total_pairs in {13, 37}`, `total_active < total_pairs` (tail untouched), all-zero row.
//   [p17w4-3] `MAGNETO_FITQ_PACKED_FUSED_SK_P17`: Packed (T3 / T4 / T6, `unit != 1`) Split-K fused ON vs OFF (`p1 + p2`),
//             routing probe (`sentinel + kSplits` per tile), N in {512, 2048, 4096, 8192}, K in {2048 (LDS), 6144 (LDS + non-LDS)},
//             8 launches on ONE never-re-zeroed workspace, counter tail all-zero, hipGraph replays.
//   [p17w4-4] split `p.y_out2` / `p.split_n` BF16 output (Plain8 `rot_out == 128`): `k_fitq_plain8_rot128_m1_reg`,
//             `k_fitq_dense_plain8_fused_sk`, `k_fitq_dense_splitk_p2` (fused override 0), Packed fused / p2, single-pass
//             `k_fitq_dense_a8_simt`: split output is bit-identical to the unsplit output of the SAME kernel, re-split on host.

// [p17w4-1] ---------------------------------------------------------------------------------------------------------------
void p17w4_prep_case(const std::string& name, const std::vector<int32_t>& ids, uint32_t topk, uint32_t tile_bm) {
    namespace fk = magneto::kernels;
    void* st = gpu.st->native_handle();
    const uint32_t P = static_cast<uint32_t>(ids.size());
    const uint32_t R = P / topk;
    CHECK(R * topk == P);
    const uint32_t E = 256u;

    // ---- host reference ----
    std::vector<int32_t> cnt(E, 0), off_ref(E + 1u, 0), pos_ref(P, -1), sorted_ref(P, -1);
    for (uint32_t p = 0; p < P; ++p) {
        const uint32_t u = static_cast<uint32_t>(ids[p]);
        if (u < E) ++cnt[u];
    }
    for (uint32_t e = 0; e < E; ++e) off_ref[e + 1u] = off_ref[e] + cnt[e];
    const uint32_t nvalid = static_cast<uint32_t>(off_ref[E]);
    {
        std::vector<int32_t> cur(off_ref.begin(), off_ref.begin() + E);
        for (uint32_t p = 0; p < P; ++p) {
            const uint32_t u = static_cast<uint32_t>(ids[p]);
            if (u < E) {
                pos_ref[p] = cur[u]++;
                sorted_ref[static_cast<size_t>(pos_ref[p])] = static_cast<int32_t>(p);
            }
        }
    }
    std::vector<uint32_t> tiles_ref;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t nt = (static_cast<uint32_t>(cnt[e]) + tile_bm - 1u) / tile_bm;
        for (uint32_t t = 0; t < nt; ++t) tiles_ref.push_back((e << 16) | (t * tile_bm));
    }

    auto d_ids = dup(ids);
    auto d_counts = dalloc(E * 4u);
    constexpr uint64_t kWsBytes = 256u + 4u * 1024u;
    struct Out {
        DeviceBuffer off, pos, sorted, ws;
    };
    auto make_out = [&]() {
        Out o;
        o.off = dalloc((E + 1u) * 4u);
        o.pos = dalloc(P * 4u);
        o.sorted = dalloc(P * 4u);
        o.ws = dalloc(kWsBytes);
        return o;
    };

    // ---- classic (override 0): 4-launch path ----
    Out c = make_out();
    fk::fitq_set_moe_prep_e256_p17_override_for_test(0);
    fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), d_counts.dev_ptr(), c.off.dev_ptr(), c.pos.dev_ptr(),
                                   c.sorted.dev_ptr(), R, E, topk, 0u, E);
    const bool ret_off = fk::launch_fitq_moe_group_prep_and_tiles_e256(
        st, d_ids.dev_ptr(), c.off.dev_ptr(), c.pos.dev_ptr(), c.sorted.dev_ptr(), c.ws.dev_ptr(), R, E, topk, tile_bm);
    CHECK(!ret_off);  // disabled => returns false WITHOUT launching

    // ---- P17 (override 1): `<false>` through `launch_fitq_moe_group_prep`, `<true>` through the tiles launcher (x2) ----
    Out f = make_out(), t1 = make_out(), t2 = make_out();
    fk::fitq_set_moe_prep_e256_p17_override_for_test(1);
    fk::launch_fitq_moe_group_prep(st, d_ids.dev_ptr(), d_counts.dev_ptr(), f.off.dev_ptr(), f.pos.dev_ptr(),
                                   f.sorted.dev_ptr(), R, E, topk, 0u, E);
    const bool ret1 = fk::launch_fitq_moe_group_prep_and_tiles_e256(
        st, d_ids.dev_ptr(), t1.off.dev_ptr(), t1.pos.dev_ptr(), t1.sorted.dev_ptr(), t1.ws.dev_ptr(), R, E, topk, tile_bm);
    const bool ret2 = fk::launch_fitq_moe_group_prep_and_tiles_e256(
        st, d_ids.dev_ptr(), t2.off.dev_ptr(), t2.pos.dev_ptr(), t2.sorted.dev_ptr(), t2.ws.dev_ptr(), R, E, topk, tile_bm);
    fk::fitq_set_moe_prep_e256_p17_override_for_test(-1);
    sync();
    CHECK(ret1 && ret2);

    const auto off_c = dl<int32_t>(c.off.view(), E + 1u);
    const auto pos_c = dl<int32_t>(c.pos.view(), P);
    const auto srt_c = dl<int32_t>(c.sorted.view(), P);
    check_bits((name + " classic off == host").c_str(), off_c.data(), off_ref.data(), (E + 1u) * 4u);
    {  // classic order inside an expert is arrival-dependent: validate the permutation invariants only
        bool ok = true;
        std::vector<int> used(nvalid, 0);
        for (uint32_t p = 0; p < P; ++p) {
            const uint32_t u = static_cast<uint32_t>(ids[p]);
            if (u >= E) { ok = ok && (pos_c[p] == -1); continue; }
            const int32_t q = pos_c[p];
            const bool in_rng = q >= off_ref[u] && q < off_ref[u + 1u];
            ok = ok && in_rng;
            if (in_rng) {
                ok = ok && (srt_c[static_cast<size_t>(q)] == static_cast<int32_t>(p));
                ++used[static_cast<size_t>(q)];
            }
        }
        for (uint32_t i = 0; i < nvalid; ++i) ok = ok && (used[i] == 1);
        CHECK(ok);
    }

    for (int v = 0; v < 3; ++v) {
        const Out& o = (v == 0) ? f : ((v == 1) ? t1 : t2);
        const std::string tag = name + (v == 0 ? " fused<false>" : (v == 1 ? " fused<true> #1" : " fused<true> #2"));
        const auto off = dl<int32_t>(o.off.view(), E + 1u);
        const auto pos = dl<int32_t>(o.pos.view(), P);
        const auto srt = dl<int32_t>(o.sorted.view(), P);
        check_bits((tag + " off == classic").c_str(), off.data(), off_c.data(), (E + 1u) * 4u);
        check_bits((tag + " off == host").c_str(), off.data(), off_ref.data(), (E + 1u) * 4u);
        check_bits((tag + " tok_pair_pos == host").c_str(), pos.data(), pos_ref.data(), size_t(P) * 4u);
        check_bits((tag + " sorted_src_pair == host").c_str(), srt.data(), sorted_ref.data(), size_t(nvalid) * 4u);
        if (v == 0) continue;
        const uint32_t n_tiles = dl<uint32_t>(o.ws.view().slice(0, 4), 1u)[0];
        CHECK(n_tiles == tiles_ref.size());
        if (n_tiles == tiles_ref.size() && n_tiles != 0u) {
            const auto desc = dl<uint32_t>(o.ws.view().slice(256, uint64_t(n_tiles) * 4u), n_tiles);
            check_bits((tag + " tile_desc == host").c_str(), desc.data(), tiles_ref.data(), size_t(n_tiles) * 4u);
        }
    }
}

void p17w4_prep_args_case() {
    namespace fk = magneto::kernels;
    void* st = gpu.st->native_handle();
    std::vector<int32_t> ids(520, 5);
    auto d_ids = dup(ids);
    auto d_off = dalloc(257u * 4u), d_pos = dalloc(520u * 4u), d_srt = dalloc(520u * 4u), d_ws = dalloc(8192);
    fk::fitq_set_moe_prep_e256_p17_override_for_test(1);
    // 513 pairs (R = 513, topk = 1) > 512, tile_bm == 0, E != 256, null ws => false (and nothing launched / written)
    CHECK(!fk::launch_fitq_moe_group_prep_and_tiles_e256(st, d_ids.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                                         d_srt.dev_ptr(), d_ws.dev_ptr(), 513u, 256u, 1u, 16u));
    CHECK(!fk::launch_fitq_moe_group_prep_and_tiles_e256(st, d_ids.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                                         d_srt.dev_ptr(), d_ws.dev_ptr(), 8u, 256u, 8u, 0u));
    CHECK(!fk::launch_fitq_moe_group_prep_and_tiles_e256(st, d_ids.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                                         d_srt.dev_ptr(), d_ws.dev_ptr(), 8u, 128u, 8u, 16u));
    CHECK(!fk::launch_fitq_moe_group_prep_and_tiles_e256(st, d_ids.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                                         d_srt.dev_ptr(), nullptr, 8u, 256u, 8u, 16u));
    CHECK(!fk::launch_fitq_moe_group_prep_and_tiles_e256(st, d_ids.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                                         d_srt.dev_ptr(), d_ws.dev_ptr(), 0u, 256u, 8u, 16u));
    // 512 pairs is the (inclusive) upper bound => true
    std::vector<int32_t> ids512(512);
    for (uint32_t i = 0; i < 512u; ++i) ids512[i] = static_cast<int32_t>(i % 256u);
    auto d_ids512 = dup(ids512);
    CHECK(fk::launch_fitq_moe_group_prep_and_tiles_e256(st, d_ids512.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                                        d_srt.dev_ptr(), d_ws.dev_ptr(), 64u, 256u, 8u, 16u));
    fk::fitq_set_moe_prep_e256_p17_override_for_test(-1);
    sync();
}

// [p17w4-2] ---------------------------------------------------------------------------------------------------------------
void p17w4_rot256_case(uint32_t K, uint32_t P, bool grouped, uint32_t active) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 16u;
    Rng r(0x17A40000ULL + uint64_t(K) * 131u + P * 7u + (grouped ? 1ULL : 0ULL) + active * 3u);
    void* st = gpu.st->native_handle();
    auto x = rand_bf16(r, size_t(P) * K, 3.0);
    if (P > 2u) {  // all-zero row => amax == 1e-8 floor
        for (uint32_t i = 0; i < K; ++i) x[size_t(2u) * K + i] = 0u;
    }
    std::vector<uint32_t> sign(size_t(E) * (K / 32u));
    for (auto& w : sign) w = rand_u32(r);
    std::vector<int32_t> io;
    if (!grouped) {
        io.resize(P);
        for (auto& v : io) v = static_cast<int32_t>(r.below(E));
    } else {
        std::vector<int32_t> cnt(E, 0);
        for (uint32_t i = 0; i < active; ++i) ++cnt[(r.below(4u) * 3u + 1u) % E];  // experts {1, 4, 7, 10} only: rest empty
        io.assign(E + 1u, 0);
        for (uint32_t e = 0; e < E; ++e) io[e + 1u] = io[e] + cnt[e];
    }
    const uint32_t n_active = grouped ? active : P;
    auto d_x = dup(x), d_io = dup(io), d_sign = dup(sign);
    DeviceBuffer d_a[2], d_amax[2], d_suma[2];
    for (int v = 0; v < 2; ++v) {
        d_a[v] = dalloc(size_t(P) * K);
        d_amax[v] = dalloc(P * 4u);
        d_suma[v] = dalloc(P * 4u);
        CHECK_OK(gpu.st->memset_async(d_a[v].view(), 0x5A, size_t(P) * K));
        CHECK_OK(gpu.st->memset_async(d_amax[v].view(), 0xA5, P * 4u));
        CHECK_OK(gpu.st->memset_async(d_suma[v].view(), 0xA5, P * 4u));
        fk::fitq_set_rot256_expert_p17_override_for_test(v);  // 0 = generic LDS kernel, 1 = wave32 register kernel
        fk::launch_fitq_rotate_quant_a8_expert(st, d_x.dev_ptr(), d_io.dev_ptr(), grouped, E, d_sign.dev_ptr(),
                                               d_a[v].dev_ptr(), d_amax[v].dev_ptr(), d_suma[v].dev_ptr(), P, K, 256u);
    }
    fk::fitq_set_rot256_expert_p17_override_for_test(-1);
    sync();
    const std::string tag = std::string("p17w4 rot256_expert K=") + std::to_string(K) + " P=" + std::to_string(P) +
                            (grouped ? " grouped active=" + std::to_string(active) : std::string(" ids"));
    const auto a0 = dl<int8_t>(d_a[0].view(), size_t(P) * K), a1 = dl<int8_t>(d_a[1].view(), size_t(P) * K);
    const auto m0 = dl<float>(d_amax[0].view(), P), m1 = dl<float>(d_amax[1].view(), P);
    const auto s0 = dl<int32_t>(d_suma[0].view(), P), s1 = dl<int32_t>(d_suma[1].view(), P);
    check_bits((tag + " a8").c_str(), a1.data(), a0.data(), size_t(P) * K);
    check_bits((tag + " amax").c_str(), m1.data(), m0.data(), size_t(P) * 4u);
    check_bits((tag + " suma").c_str(), s1.data(), s0.data(), size_t(P) * 4u);
    // The tail (rows >= total_active) must be untouched (sentinel) by BOTH kernels.
    bool tail_ok = true;
    for (uint32_t row = n_active; row < P; ++row) {
        for (uint32_t k = 0; k < K; ++k) tail_ok = tail_ok && (static_cast<uint8_t>(a1[size_t(row) * K + k]) == 0x5Au);
        tail_ok = tail_ok && (std::memcmp(&m1[row], "\xA5\xA5\xA5\xA5", 4) == 0);
        tail_ok = tail_ok && (std::memcmp(&s1[row], "\xA5\xA5\xA5\xA5", 4) == 0);
    }
    CHECK(tail_ok);
    // Non-vacuous: the active rows really were written (sentinel replaced).
    bool head_ok = true;
    for (uint32_t row = 0; row < n_active; ++row) head_ok = head_ok && (std::memcmp(&m1[row], "\xA5\xA5\xA5\xA5", 4) != 0);
    CHECK(head_ok);
}

// [p17w4-3] / [p17w4-4] shared dense inputs -------------------------------------------------------------------------------
struct P17w4Dense {
    DeviceBuffer w, sr, os, a, amax, suma;
};

P17w4Dense p17w4_make_dense(Rng& r, FitqStorageKind kind, FitqCodeType code, uint32_t M, uint32_t N, uint32_t K) {
    P17w4Dense d;
    if (kind == FitqStorageKind::Plain8) {
        std::vector<uint8_t> w(size_t(N) * K);
        for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
        d.w = dup(w);
    } else {
        std::vector<uint32_t> w(size_t(N / 16u) * (K / 16u) * fitq_code_spec(code)->W);
        for (auto& v : w) v = rand_u32(r);
        d.w = dup(w);
    }
    std::vector<uint16_t> sr(N);
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    for (auto& v : os) v = rand_u32(r);
    d.sr = dup(sr);
    d.os = dup(os);
    std::vector<int8_t>  a(size_t(M) * K);
    std::vector<float>   amax(M);
    std::vector<int32_t> suma(M, 0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            const int v = int((r.u64() >> 24) % 255u) - 127;
            a[size_t(m) * K + k] = static_cast<int8_t>(v);
            suma[m] += v;
        }
        amax[m] = 0.5f + 3.0f * static_cast<float>(r.uni());
    }
    d.a = dup(a);
    d.amax = dup(amax);
    d.suma = dup(suma);
    return d;
}

void p17w4_launch_dense(P17w4Dense& d, const magneto::kernels::FitqDenseParams& dp, void* y, void* ws) {
    magneto::kernels::launch_fitq_dense_a8_simt(gpu.st->native_handle(), d.a.dev_ptr(), d.amax.dev_ptr(),
                                                d.suma.dev_ptr(), d.w.dev_ptr(), d.sr.dev_ptr(), d.os.dev_ptr(), y, dp, ws);
}

bool p17w4_counters_zero(DeviceBuffer& ws, uint32_t nb) {
    namespace fk = magneto::kernels;
    const auto tail = dl<uint32_t>(ws.view().slice(fk::kFitqSplitkCounterOffset, uint64_t(nb) * 4u), nb);
    for (const uint32_t c : tail) {
        if (c != 0u) return false;
    }
    return true;
}

// [p17w4-3] ---------------------------------------------------------------------------------------------------------------
void p17w4_packed_sk_case(FitqCodeType code, uint32_t N, uint32_t K, const std::vector<uint32_t>& Ms) {
    namespace fk = magneto::kernels;
    Rng r(0x17B40000ULL + uint64_t(N) * 8192u + K + uint64_t(code) * 977u);
    void* st = gpu.st->native_handle();
    auto d_ws = dalloc(fk::kFitqDenseSplitkScratchBytes);  // zeroed ONCE: the counter tail must stay all-zero across launches
    const uint32_t nb = (N + 127u) / 128u;
    for (const uint32_t M : Ms) {
        P17w4Dense d = p17w4_make_dense(r, FitqStorageKind::Packed, code, M, N, K);
        for (const uint32_t rot_out : {1u, 128u}) {
            for (const bool f32 : {false, true}) {
                const size_t ybytes = size_t(M) * N * (f32 ? 4u : 2u);
                auto launch = [&](int ov, void* y) {
                    fk::fitq_set_packed_fused_sk_p17_override_for_test(ov);
                    fk::FitqDenseParams dp{};
                    dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = rot_out; dp.unit = 0.043f;
                    dp.kind = FitqStorageKind::Packed; dp.code = code; dp.out_is_f32 = f32;
                    dp.splitk_has_counters = true;
                    p17w4_launch_dense(d, dp, y, d_ws.dev_ptr());
                };
                const std::string tag = "p17w4 packed_fused_sk ct=" + std::to_string(int(code)) + " N=" + std::to_string(N) +
                                        " K=" + std::to_string(K) + " M=" + std::to_string(M) +
                                        " rot_out=" + std::to_string(rot_out) + (f32 ? " f32" : " bf16");
                // Routing probe: poison the counter tail, run ONE fused launch; the last arrival never matches a poisoned
                // counter => every tile counter == sentinel + kSplits iff `k_fitq_dense_packed_fused_sk` really ran.
                {
                    constexpr uint32_t kSentinel = 0x40404040u;
                    const uint32_t kSp = (N <= 2048u) ? 4u : ((N <= 4096u) ? 2u : ((M <= 8u) ? 4u : 2u));
                    const uint64_t tail_bytes = uint64_t(nb) * 4u;
                    CHECK_OK(gpu.st->memset_async(d_ws.view().slice(fk::kFitqSplitkCounterOffset, tail_bytes), 0x40, tail_bytes));
                    auto d_yp = dalloc(ybytes);
                    launch(1, d_yp.dev_ptr());
                    sync();
                    const auto cnt = dl<uint32_t>(d_ws.view().slice(fk::kFitqSplitkCounterOffset, tail_bytes), nb);
                    bool probe_ok = true;
                    for (uint32_t t = 0; t < nb; ++t) probe_ok = probe_ok && (cnt[t] == kSentinel + kSp);
                    if (!probe_ok) std::fprintf(stderr, "p17w4 routing probe mismatch: %s\n", tag.c_str());
                    CHECK(probe_ok);
                    CHECK_OK(gpu.st->memset_async(d_ws.view().slice(fk::kFitqSplitkCounterOffset, tail_bytes), 0, tail_bytes));
                }
                constexpr int kIters = 4;
                DeviceBuffer d_y0[kIters], d_y1[kIters];
                // OFF (p1 + p2) / ON (fused) interleaved on the SAME workspace, never re-zeroed.
                for (int it = 0; it < kIters; ++it) {
                    d_y0[it] = dalloc(ybytes);
                    d_y1[it] = dalloc(ybytes);
                    launch(0, d_y0[it].dev_ptr());
                    launch(1, d_y1[it].dev_ptr());
                }
                fk::fitq_set_packed_fused_sk_p17_override_for_test(-1);
                sync();
                for (int it = 0; it < kIters; ++it) {
                    check_bits((tag + " launch " + std::to_string(it)).c_str(), dl<uint8_t>(d_y1[it].view(), ybytes).data(),
                               dl<uint8_t>(d_y0[it].view(), ybytes).data(), ybytes);
                }
                CHECK(p17w4_counters_zero(d_ws, nb));
                if (!(M == 4u && rot_out == 128u && !f32 && N == 2048u)) continue;
                // 4 hipGraph replays of the captured fused launch (host-side dispatch baked in at capture time).
                auto d_yg = dalloc(ybytes);
                std::unique_ptr<HipGraphExec> exec;
                fk::fitq_set_packed_fused_sk_p17_override_for_test(1);
                CHECK_OK(gpu.st->begin_capture());
                launch(1, d_yg.dev_ptr());
                CHECK_OK(gpu.st->end_capture(&exec));
                fk::fitq_set_packed_fused_sk_p17_override_for_test(-1);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 4; ++rep) {
                        CHECK_OK(gpu.st->memset_async(d_yg.view(), 0xFF, ybytes));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        check_bits((tag + " graph replay " + std::to_string(rep)).c_str(),
                                   dl<uint8_t>(d_yg.view(), ybytes).data(), dl<uint8_t>(d_y0[kIters - 1].view(), ybytes).data(),
                                   ybytes);
                    }
                    CHECK(p17w4_counters_zero(d_ws, nb));
                }
            }
        }
    }
    CHECK(p17w4_counters_zero(d_ws, nb));
    (void)st;
}

// [p17w4-4] ---------------------------------------------------------------------------------------------------------------
// Split output == unsplit output of the SAME kernel (re-split on the host). `ws_on == false` => no Split-K scratch.
void p17w4_split_case(const char* label, FitqStorageKind kind, FitqCodeType code, uint32_t M, uint32_t N, uint32_t K,
                      uint32_t split_n, bool ws_on, int ov_p8_fused, int ov_pk_fused) {
    namespace fk = magneto::kernels;
    Rng r(0x17C40000ULL + uint64_t(N) * 4099u + K + M * 31u + split_n);
    P17w4Dense d = p17w4_make_dense(r, kind, code, M, N, K);
    auto d_ws = dalloc(fk::kFitqDenseSplitkScratchBytes);
    const uint32_t n2 = N - split_n;
    auto d_ref = dalloc(size_t(M) * N * 2u);
    auto d_y1 = dalloc(size_t(M) * split_n * 2u), d_y2 = dalloc(size_t(M) * n2 * 2u);
    CHECK_OK(gpu.st->memset_async(d_y1.view(), 0xFF, size_t(M) * split_n * 2u));
    CHECK_OK(gpu.st->memset_async(d_y2.view(), 0xFF, size_t(M) * n2 * 2u));
    fk::fitq_set_p8_fused_sk_p17_override_for_test(ov_p8_fused);
    fk::fitq_set_packed_fused_sk_p17_override_for_test(ov_pk_fused);
    fk::FitqDenseParams dp{};
    dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = 128u; dp.unit = 0.043f;
    dp.kind = kind; dp.code = code; dp.out_is_f32 = false;
    dp.splitk_has_counters = ws_on;
    void* ws = ws_on ? d_ws.dev_ptr() : nullptr;
    p17w4_launch_dense(d, dp, d_ref.dev_ptr(), ws);   // unsplit reference (same kernel selection)
    dp.y_out2 = d_y2.dev_ptr();
    dp.split_n = split_n;
    p17w4_launch_dense(d, dp, d_y1.dev_ptr(), ws);    // split
    fk::fitq_set_p8_fused_sk_p17_override_for_test(-1);
    fk::fitq_set_packed_fused_sk_p17_override_for_test(-1);
    sync();
    const auto ref = dl<uint16_t>(d_ref.view(), size_t(M) * N);
    const auto y1 = dl<uint16_t>(d_y1.view(), size_t(M) * split_n);
    const auto y2 = dl<uint16_t>(d_y2.view(), size_t(M) * n2);
    size_t bad = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t c = 0; c < N; ++c) {
            const uint16_t got = (c < split_n) ? y1[size_t(m) * split_n + c] : y2[size_t(m) * n2 + (c - split_n)];
            if (got != ref[size_t(m) * N + c]) ++bad;
        }
    }
    if (bad != 0u) std::fprintf(stderr, "p17w4 split %s: %zu mismatching columns\n", label, bad);
    ++g_checks;
    if (bad != 0u) ++g_failures;
    else std::printf("  ok   p17w4 split %-40s M=%u N=%u split_n=%u bit-identical\n", label, M, N, split_n);
    // The workspace counter tail must still be all-zero (fused paths self-reset).
    if (ws_on) CHECK(p17w4_counters_zero(d_ws, (N + 127u) / 128u));
}

[[maybe_unused]] void test_p17_w4_fitq_simt() {
    namespace fk = magneto::kernels;
    std::printf("[p17w4] FITQ SIMT P17 W4: e256 fused group-prep+tiles, rot256 expert quantizer, fused Packed Split-K, split y_out2 (A/B 0-bit-diff)\n");
    struct Reset {
        ~Reset() {
            fk::fitq_set_moe_prep_e256_p17_override_for_test(-1);
            fk::fitq_set_rot256_expert_p17_override_for_test(-1);
            fk::fitq_set_packed_fused_sk_p17_override_for_test(-1);
            fk::fitq_set_p8_fused_sk_p17_override_for_test(-1);
        }
    } reset_guard;

    // ---- [p17w4-1] ----
    {
        Rng r(0x17D40000ULL);
        for (const uint32_t R : {1u, 3u, 8u, 24u, 64u}) {
            const uint32_t topk = 8u, P = R * topk;
            std::vector<int32_t> ids(P);
            for (auto& v : ids) v = static_cast<int32_t>(r.below(256u));
            p17w4_prep_case("p17w4 prep R=" + std::to_string(R) + " random", ids, topk, 16u);
            if (R == 8u || R == 64u) p17w4_prep_case("p17w4 prep R=" + std::to_string(R) + " random bm64", ids, topk, 64u);
        }
        {   // skewed: one hot expert (count spans several tiles), a few empty / boundary experts (0, 255)
            std::vector<int32_t> ids(256);
            for (uint32_t p = 0; p < 256u; ++p) ids[p] = (p % 5u == 0u) ? static_cast<int32_t>(r.below(256u)) : 7;
            ids[1] = 0; ids[2] = 255; ids[3] = 255;
            p17w4_prep_case("p17w4 prep skewed", ids, 8u, 16u);
            p17w4_prep_case("p17w4 prep skewed bm64", ids, 8u, 64u);
        }
        {   // all pairs on a single expert (512 pairs: 32 tiles at bm16)
            std::vector<int32_t> ids(512, 200);
            p17w4_prep_case("p17w4 prep single-expert 512", ids, 8u, 16u);
        }
        {   // invalid ids (>= 256 and negative) are non-local: pos == -1, excluded from off[256]
            std::vector<int32_t> ids(64);
            for (auto& v : ids) v = static_cast<int32_t>(r.below(256u));
            ids[0] = 256; ids[5] = -1; ids[17] = 1000; ids[40] = 0x7FFFFFFF;
            p17w4_prep_case("p17w4 prep invalid ids", ids, 8u, 16u);
        }
        p17w4_prep_args_case();
    }

    // ---- [p17w4-2] ----
    for (const uint32_t K : {256u, 512u}) {
        for (const uint32_t P : {13u, 37u}) {
            p17w4_rot256_case(K, P, /*grouped=*/false, P);
            p17w4_rot256_case(K, P, /*grouped=*/true, P);
            p17w4_rot256_case(K, P, /*grouped=*/true, P - 5u);  // total_active < total_pairs
            p17w4_rot256_case(K, P, /*grouped=*/true, 0u);      // nothing active: nothing written
        }
    }

    // ---- [p17w4-3] ----
    for (const FitqCodeType ct : {FitqCodeType::T3, FitqCodeType::T4, FitqCodeType::T6}) {
        const bool all_shapes = (ct == FitqCodeType::T4);
        const std::vector<uint32_t> Ms = all_shapes ? std::vector<uint32_t>{1u, 4u, 8u, 16u} : std::vector<uint32_t>{1u, 4u};
        for (const uint32_t N : {512u, 2048u, 4096u, 8192u}) {
            if (!all_shapes && N != 2048u && N != 8192u) continue;
            p17w4_packed_sk_case(ct, N, 2048u, Ms);   // LDS-staged activations (slice <= 8 KiB for every M)
            if (all_shapes || N == 8192u) p17w4_packed_sk_case(ct, N, 6144u, Ms);  // LDS (small M) and non-LDS (M >= 4..8)
        }
    }

    // ---- [p17w4-4] ----
    // m1_reg (M == 1, K == 2048, nb >= 32): tile 32 / 33 / 34 land in `y_out2`.
    p17w4_split_case("plain8 m1_reg", FitqStorageKind::Plain8, FitqCodeType::T3, 1u, 4480u, 2048u, 4096u, false, -1, -1);
    p17w4_split_case("plain8 m1_reg K=4096", FitqStorageKind::Plain8, FitqCodeType::T3, 1u, 4352u, 4096u, 128u, false, -1, -1);
    // fused Plain8 Split-K (kSplits = 2) and its p1 + p2 twin (fused override 0 => `k_fitq_dense_splitk_p2` split path)
    p17w4_split_case("plain8 fused_sk", FitqStorageKind::Plain8, FitqCodeType::T3, 4u, 3456u, 2048u, 3072u, true, 1, -1);
    p17w4_split_case("plain8 splitk_p2", FitqStorageKind::Plain8, FitqCodeType::T3, 4u, 3456u, 2048u, 3072u, true, 0, -1);
    p17w4_split_case("plain8 splitk_p2 N<=1024", FitqStorageKind::Plain8, FitqCodeType::T3, 2u, 1024u, 2048u, 384u + 128u, true, 0, -1);
    // Packed Split-K: fused and p1 + p2
    p17w4_split_case("packed fused_sk T4", FitqStorageKind::Packed, FitqCodeType::T4, 4u, 2048u, 2048u, 1024u, true, -1, 1);
    p17w4_split_case("packed splitk_p2 T4", FitqStorageKind::Packed, FitqCodeType::T4, 4u, 2048u, 2048u, 1024u, true, -1, 0);
    p17w4_split_case("packed fused_sk T6 N=4096 M=8", FitqStorageKind::Packed, FitqCodeType::T6, 8u, 4096u, 6144u, 1664u, true, -1, 1);
    // single-pass `k_fitq_dense_a8_simt` (no Split-K scratch): Plain8 and Packed
    p17w4_split_case("plain8 single-pass", FitqStorageKind::Plain8, FitqCodeType::T3, 2u, 640u, 512u, 256u, false, -1, -1);
    p17w4_split_case("packed single-pass T6", FitqStorageKind::Packed, FitqCodeType::T6, 3u, 768u, 512u, 512u, false, -1, -1);
}
