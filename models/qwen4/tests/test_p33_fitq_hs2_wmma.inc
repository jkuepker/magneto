// models/qwen4/tests/test_p33_fitq_hs2_wmma.inc -- [p33-hs2] MAGNETO_FITQ_HS_2BIT_WMMA_P33 property tests (gfx1201):
//   the 2-bit IU8 WMMA HeadScreen (tail-packed behind the 4-bit table by `launch_fitq_plain8_hs_build`) must be 0-bit-diff vs the
//   exact Plain8 reference (argmax pipeline and certified top-16), vs the P33-off 4-bit path, and HipGraph-safe.
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` AFTER `test_p17_w1_fitq_hs.inc`
// (reuses `p17w1::{exact_logits, top16_of, bits_of}`) and the harness helpers (CHECK, CHECK_OK, gpu, sync, dalloc, dup, dl, Rng,
// rand_u32, f2h_pos).
//
// WIRING (coordinator, 2 places in `test_qwen4_kernels_gpu.cpp`):
//   1. next to the other .inc includes (after test_p32_fitq_dense_mhc.inc):  #include "test_p33_fitq_hs2_wmma.inc"
//   2. at the end of main(), after `CHECK(qwen4_p32_fitq_dense_mhc_gpu_test());`:  CHECK(qwen4_p33_fitq_hs2_wmma_gpu_test());
//
//   [p33-hs2-1] knob parse / override normalization / launch counter.
//   [p33-hs2-2] argmax: M {1, 4, 8, 16}, P33 ON vs P33 OFF (4-bit) vs exact host reference; table grows when ON; counter > 0.
//   [p33-hs2-3] top-16:  M {1, 4, 8, 16}, P33 ON vs exact reference (and vs the 4-bit path); counter > 0.
//   [p33-hs2-4] edge cases: exact ties (lowest id), NaN / inf amax (no crash, finite rows exact), candidate overflow (device fallback).
//   [p33-hs2-5] HipGraph capture / replay == eager; counter advances at capture only.

namespace p33_hs2_test {

namespace fk = ::magneto::kernels;

int g_msgs = 0;
void expect(bool ok, const char* what, uint32_t M = 0u) {
    CHECK(ok);
    if (!ok && g_msgs++ < 48) std::fprintf(stderr, "[p33-hs2] FAIL %s (M=%u)\n", what, M);
}

struct Guard {
    ~Guard() {
        fk::fitq_hs_set_2bit_wmma_p33_override_for_test(-1);
        fk::fitq_hs_reset_2bit_wmma_p33_launches_for_test();
    }
};

constexpr uint32_t kK = 512u;

struct Shard {
    uint32_t              V = 0;
    std::vector<uint8_t>  p8;
    std::vector<uint16_t> sr;
    DeviceBuffer          d_p8, d_sr, d_q4, d_gs, d_beta, d_ws;
    uint64_t              q4_bytes = 0;
};

// Builds the table with the CURRENT P33 state (override must be set by the caller).
void build(Shard& s, const std::vector<uint8_t>& p8, const std::vector<uint16_t>& sr, uint32_t V) {
    s.V = V; s.p8 = p8; s.sr = sr;
    const auto tsz = fk::fitq_plain8_hs_table_sizes(V, kK);
    s.q4_bytes     = tsz.q4_bytes;
    s.d_p8   = dup(p8);
    s.d_sr   = dup(sr);
    s.d_q4   = dalloc(tsz.q4_bytes);
    s.d_gs   = dalloc(tsz.gscale_bytes);
    s.d_beta = dalloc(tsz.beta_bytes);
    s.d_ws   = dalloc(fk::fitq_plain8_hs_workspace_bytes(16u, V));
    fk::launch_fitq_plain8_hs_build(gpu.st->native_handle(), s.d_p8.dev_ptr(), s.d_sr.dev_ptr(), s.d_q4.dev_ptr(),
                                    s.d_gs.dev_ptr(), s.d_beta.dev_ptr(), V, kK);
    sync();
}

void random_shard(Rng& r, uint32_t V, std::vector<uint8_t>& p8, std::vector<uint16_t>& sr) {
    p8.resize(static_cast<size_t>(V) * kK);
    sr.resize(V);
    for (auto& b : p8) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
    for (auto& s : sr) s = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
}

struct Act {
    uint32_t M = 0;
    std::vector<int8_t>  a8;
    std::vector<float>   amax;
    std::vector<int32_t> suma;
    DeviceBuffer         d_a, d_amax, d_suma;
};

void make_act(Act& a, Rng& r, uint32_t M) {
    a.M = M;
    a.a8.resize(static_cast<size_t>(M) * kK);
    a.amax.assign(M, 0.0f);
    a.suma.assign(M, 0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < kK; ++k) {
            const int v = static_cast<int>(rand_u32(r) % 255u) - 127;
            a.a8[static_cast<size_t>(m) * kK + k] = static_cast<int8_t>(v);
            a.suma[m] += v;
        }
        a.amax[m] = 0.5f + static_cast<float>(r.uni());
    }
}

void upload_act(Act& a) {
    a.d_a    = dup(a.a8);
    a.d_amax = dup(a.amax);
    a.d_suma = dup(a.suma);
}

struct Res {
    std::vector<int32_t> ids;
    std::vector<float>   vals;
};

void run_argmax(const Shard& s, const Act& a, DeviceBuffer& d_ids, DeviceBuffer& d_vals) {
    fk::launch_fitq_plain8_hs_pipeline(gpu.st->native_handle(), a.d_a.dev_ptr(), a.d_amax.dev_ptr(), a.d_suma.dev_ptr(),
                                       s.d_p8.dev_ptr(), s.d_sr.dev_ptr(), s.d_q4.dev_ptr(), s.d_gs.dev_ptr(),
                                       s.d_beta.dev_ptr(), s.d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), a.M, s.V, kK);
}
void run_top16(const Shard& s, const Act& a, DeviceBuffer& d_ids, DeviceBuffer& d_vals) {
    fk::launch_fitq_plain8_hs_top16_wmma(gpu.st->native_handle(), a.d_a.dev_ptr(), a.d_amax.dev_ptr(), a.d_suma.dev_ptr(),
                                         s.d_p8.dev_ptr(), s.d_sr.dev_ptr(), s.d_q4.dev_ptr(), s.d_gs.dev_ptr(),
                                         s.d_ws.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), a.M, s.V, kK);
}

Res fetch(DeviceBuffer& d_ids, DeviceBuffer& d_vals, size_t n) {
    sync();
    Res r;
    r.ids  = dl<int32_t>(d_ids.view(), n);
    r.vals = dl<float>(d_vals.view(), n);
    return r;
}

bool same(const Res& x, const Res& y) {
    if (x.ids != y.ids || x.vals.size() != y.vals.size()) return false;
    for (size_t i = 0; i < x.vals.size(); ++i)
        if (p17w1::bits_of(x.vals[i]) != p17w1::bits_of(y.vals[i])) return false;
    return true;
}

// Exact argmax per row from host logits (lowest id on ties, NaN never wins).
Res ref_argmax(const Shard& s, const Act& a) {
    const auto lg = p17w1::exact_logits(s.p8, s.sr, a.a8, a.amax, a.suma, a.M, s.V, kK);
    Res r;
    for (uint32_t m = 0; m < a.M; ++m) {
        const float* row = lg.data() + static_cast<size_t>(m) * s.V;
        int32_t      best = -1;
        for (uint32_t v = 0; v < s.V; ++v)
            if (row[v] == row[v] && (best < 0 || row[v] > row[best])) best = static_cast<int32_t>(v);
        r.ids.push_back(best);
        r.vals.push_back(best >= 0 ? row[best] : 0.0f);
    }
    return r;
}

Res ref_top16(const Shard& s, const Act& a) {
    const auto lg = p17w1::exact_logits(s.p8, s.sr, a.a8, a.amax, a.suma, a.M, s.V, kK);
    Res r;
    for (uint32_t m = 0; m < a.M; ++m) {
        const float* row = lg.data() + static_cast<size_t>(m) * s.V;
        for (const uint32_t id : p17w1::top16_of(row, s.V)) {
            r.ids.push_back(static_cast<int32_t>(id));
            r.vals.push_back(row[id]);
        }
    }
    return r;
}

Res gpu_argmax(const Shard& s, const Act& a) {
    DeviceBuffer ids = dalloc(a.M * 4u), vals = dalloc(a.M * 4u);
    run_argmax(s, a, ids, vals);
    return fetch(ids, vals, a.M);
}
Res gpu_top16(const Shard& s, const Act& a) {
    DeviceBuffer ids = dalloc(a.M * 64u), vals = dalloc(a.M * 64u);
    run_top16(s, a, ids, vals);
    return fetch(ids, vals, static_cast<size_t>(a.M) * 16u);
}

constexpr uint32_t kV = 1024u;
const uint32_t     kMs[4] = {1u, 4u, 8u, 16u};

bool knobs_test() {
    const int f0 = g_failures;
    std::printf("[p33-hs2-1] knob / override / counter\n");
    Guard g;
    expect(!fk::fitq_hs_2bit_wmma_p33_parse(nullptr), "parse nullptr");
    expect(!fk::fitq_hs_2bit_wmma_p33_parse(""), "parse empty");
    expect(fk::fitq_hs_2bit_wmma_p33_parse("1"), "parse 1");
    expect(!fk::fitq_hs_2bit_wmma_p33_parse("00"), "parse 00");
    expect(!fk::fitq_hs_2bit_wmma_p33_parse("0"), "parse 0");
    expect(!fk::fitq_hs_2bit_wmma_p33_parse("11"), "parse 11");
    const int in[]  = {-1, 0, 1, 5, -7};
    const int out[] = {-1, 0, 1, 1, -1};
    for (int i = 0; i < 5; ++i) {
        fk::fitq_hs_set_2bit_wmma_p33_override_for_test(in[i]);
        expect(fk::fitq_hs_get_2bit_wmma_p33_override_for_test() == out[i], "override normalization");
    }
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
    expect(fk::fitq_hs_2bit_wmma_p33_enabled(), "enabled when forced on");
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(0);
    expect(!fk::fitq_hs_2bit_wmma_p33_enabled(), "disabled when forced off");
    fk::fitq_hs_reset_2bit_wmma_p33_launches_for_test();
    expect(fk::fitq_hs_2bit_wmma_p33_launches_for_test() == 0ull, "counter reset");
    return g_failures == f0;
}

bool argmax_test() {
    const int f0 = g_failures;
    std::printf("[p33-hs2-2] argmax 0-bit-diff (P33 on vs off vs exact)\n");
    Guard g;
    Rng   r(0x33A1ULL);
    std::vector<uint8_t> p8;
    std::vector<uint16_t> sr;
    random_shard(r, kV, p8, sr);
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(0);
    const auto off_sz = fk::fitq_plain8_hs_table_sizes(kV, kK);
    Shard s_off;
    build(s_off, p8, sr, kV);
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
    const auto on_sz = fk::fitq_plain8_hs_table_sizes(kV, kK);
    expect(on_sz.q4_bytes > off_sz.q4_bytes && on_sz.total_bytes > off_sz.total_bytes, "table grows with P33 on");
    Shard s_on;
    build(s_on, p8, sr, kV);
    for (const uint32_t M : kMs) {
        Act a;
        make_act(a, r, M);
        upload_act(a);
        const Res ref = ref_argmax(s_on, a);
        fk::fitq_hs_set_2bit_wmma_p33_override_for_test(0);
        const Res off = gpu_argmax(s_off, a);
        fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
        fk::fitq_hs_reset_2bit_wmma_p33_launches_for_test();
        const Res on = gpu_argmax(s_on, a);
        expect(same(on, ref), "P33 on == exact", M);
        expect(same(off, ref), "P33 off == exact", M);
        expect(same(on, off), "P33 on == off", M);
        expect(fk::fitq_hs_2bit_wmma_p33_launches_for_test() > 0ull, "counter > 0 (argmax)", M);
        std::printf("  %s  argmax M=%u\n", same(on, ref) && same(on, off) ? "ok  " : "FAIL", M);
    }
    return g_failures == f0;
}

bool top16_test() {
    const int f0 = g_failures;
    std::printf("[p33-hs2-3] top-16 0-bit-diff\n");
    Guard g;
    Rng   r(0x33B2ULL);
    std::vector<uint8_t> p8;
    std::vector<uint16_t> sr;
    random_shard(r, kV, p8, sr);
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(0);
    Shard s_off;
    build(s_off, p8, sr, kV);
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
    Shard s_on;
    build(s_on, p8, sr, kV);
    for (const uint32_t M : kMs) {
        Act a;
        make_act(a, r, M);
        upload_act(a);
        const Res ref = ref_top16(s_on, a);
        fk::fitq_hs_set_2bit_wmma_p33_override_for_test(0);
        const Res off = gpu_top16(s_off, a);
        fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
        fk::fitq_hs_reset_2bit_wmma_p33_launches_for_test();
        const Res on = gpu_top16(s_on, a);
        expect(same(on, ref), "top16 P33 on == exact", M);
        // The 4-bit path is a recall screen (values exact); only compare ids+bits when it matches the exact reference.
        if (same(off, ref)) expect(same(on, off), "top16 P33 on == 4-bit", M);
        expect(fk::fitq_hs_2bit_wmma_p33_launches_for_test() > 0ull, "counter > 0 (top16)", M);
        std::printf("  %s  top16 M=%u\n", same(on, ref) ? "ok  " : "FAIL", M);
    }
    return g_failures == f0;
}

bool edge_test() {
    const int f0 = g_failures;
    std::printf("[p33-hs2-4] edge cases: ties / NaN-inf amax / candidate overflow\n");
    Guard g;
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
    Rng r(0x33C3ULL);

    { // exact ties: rows 5 / 300 / 900 identical and maximally correlated with row-0 activations => lowest id (5) wins
        std::vector<uint8_t> p8;
        std::vector<uint16_t> sr;
        random_shard(r, kV, p8, sr);
        Act a;
        make_act(a, r, 1u);
        const uint16_t sr_hi = f2h_pos(0.35f);
        for (const uint32_t row : {5u, 300u, 900u}) {
            for (uint32_t k = 0; k < kK; ++k) p8[static_cast<size_t>(row) * kK + k] = a.a8[k] >= 0 ? 255u : 0u;
            sr[row] = sr_hi;
        }
        Shard s;
        build(s, p8, sr, kV);
        upload_act(a);
        const Res ref = ref_argmax(s, a);
        const Res got = gpu_argmax(s, a);
        expect(ref.ids[0] == 5, "tie reference picks lowest id");
        expect(same(got, ref), "tie argmax == exact (lowest id)", 1u);
        const Res rt = ref_top16(s, a);
        const Res gt = gpu_top16(s, a);
        expect(same(gt, rt), "tie top16 == exact", 1u);
    }
    { // NaN / inf amax: no crash, finite rows still exact, ids in range
        std::vector<uint8_t> p8;
        std::vector<uint16_t> sr;
        random_shard(r, kV, p8, sr);
        Shard s;
        build(s, p8, sr, kV);
        Act a;
        make_act(a, r, 4u);
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        a.amax[1] = nan;
        a.amax[3] = inf;
        upload_act(a);
        const Res got = gpu_argmax(s, a);
        a.amax[1] = 1.0f;
        a.amax[3] = 1.0f;
        const Res ref = ref_argmax(s, a);
        for (const uint32_t m : {0u, 2u}) {
            expect(got.ids[m] == ref.ids[m] && p17w1::bits_of(got.vals[m]) == p17w1::bits_of(ref.vals[m]),
                   "finite rows exact next to NaN/inf rows", m);
        }
        for (uint32_t m = 0; m < 4u; ++m)
            expect(got.ids[m] >= 0 && got.ids[m] < static_cast<int32_t>(kV), "id in range under NaN/inf amax", m);
        expect(got.vals[0] == got.vals[0], "finite row value is not NaN");
    }
    { // candidate overflow: all rows identical => every row ties => candidate cap exceeded => device fallback, lowest id 0
        constexpr uint32_t Vo = 8192u;
        std::vector<uint8_t> p8(static_cast<size_t>(Vo) * kK);
        std::vector<uint16_t> sr(Vo, f2h_pos(0.2f));
        std::vector<uint8_t> row(kK);
        for (auto& b : row) b = static_cast<uint8_t>(rand_u32(r) & 0xFFu);
        for (uint32_t v = 0; v < Vo; ++v) std::copy(row.begin(), row.end(), p8.begin() + static_cast<size_t>(v) * kK);
        Shard s;
        build(s, p8, sr, Vo);
        Act a;
        make_act(a, r, 4u);
        upload_act(a);
        const Res ref = ref_argmax(s, a);
        const Res got = gpu_argmax(s, a);
        expect(same(got, ref), "overflow argmax == exact", 4u);
        expect(got.ids[0] == 0, "overflow tie -> id 0", 4u);
    }
    return g_failures == f0;
}

bool graph_test() {
    const int f0 = g_failures;
    std::printf("[p33-hs2-5] HipGraph replay == eager\n");
    Guard g;
    fk::fitq_hs_set_2bit_wmma_p33_override_for_test(1);
    Rng r(0x33D4ULL);
    std::vector<uint8_t> p8;
    std::vector<uint16_t> sr;
    random_shard(r, kV, p8, sr);
    Shard s;
    build(s, p8, sr, kV);
    Act a;
    make_act(a, r, 8u);
    upload_act(a);

    for (int top = 0; top < 2; ++top) {
        const size_t n = top ? static_cast<size_t>(a.M) * 16u : a.M;
        DeviceBuffer ids = dalloc(a.M * 64u), vals = dalloc(a.M * 64u);
        auto         enqueue = [&] { top ? run_top16(s, a, ids, vals) : run_argmax(s, a, ids, vals); };
        enqueue();
        const Res eager = fetch(ids, vals, n);
        fk::fitq_hs_reset_2bit_wmma_p33_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue();
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec == nullptr || !exec->valid()) continue;
        const uint64_t at_capture = fk::fitq_hs_2bit_wmma_p33_launches_for_test();
        expect(at_capture > 0ull, "counter advances at capture");
        for (int rep = 0; rep < 2; ++rep) {
            CHECK_OK(gpu.st->memset_async(ids.view(), 0, ids.size()));
            CHECK_OK(gpu.st->launch_graph(*exec));
            expect(same(fetch(ids, vals, n), eager), top ? "top16 replay == eager" : "argmax replay == eager");
        }
        expect(fk::fitq_hs_2bit_wmma_p33_launches_for_test() == at_capture, "counter unchanged by replay");
        std::printf("  %s  graph %s\n", g_failures == f0 ? "ok  " : "FAIL", top ? "top16" : "argmax");
    }
    return g_failures == f0;
}

} // namespace p33_hs2_test

bool qwen4_p33_fitq_hs2_wmma_gpu_test() {
    std::printf("[p33-hs2] MAGNETO_FITQ_HS_2BIT_WMMA_P33\n");
    const int f0 = g_failures;
    CHECK(p33_hs2_test::knobs_test());
    CHECK(p33_hs2_test::argmax_test());
    CHECK(p33_hs2_test::top16_test());
    CHECK(p33_hs2_test::edge_test());
    CHECK(p33_hs2_test::graph_test());
    std::printf("[p33-hs2] %s\n", g_failures == f0 ? "ok" : "FAILED");
    return g_failures == f0;
}
