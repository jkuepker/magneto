// models/nemochonk/tests/test_nc_c2r1_dsa_concat.inc -- [C2R1] concatenated FP8 DSA projection GPU oracle.
// Included at FILE scope from test_nemochonk_kernels_gpu.cpp (after test_nc_w10_prefill.inc: reuses its helpers).
//
// One FP8 WMMA over [wq|wk|wv|idx_wk] (and the KV-only [wk|wv|idx_wk] suffix) followed by launch_split_cols4_bf16 must
// be 0-bit identical to the separate projections, on both the W6 and W5 trunk kernels.

#include "nemochonk_c2r1_helpers.hpp"
#include "nemochonk_linear.hpp"
#include "nemochonk_trunk_w6_wmma.hpp"
#include "nemochonk_trunk_wmma.hpp"
#include "nemochonk_wide_gdp.hpp"

namespace {

void ncc2r1_dsa_concat_case(Gpu& g, Rng& rng, uint32_t T, uint32_t K, const NcDsaConcatPlan& cp, bool w6) {
    const uint32_t   N   = cp.cols();
    const DeviceView dx  = up_bf(g, randn_bf(rng, size_t(T) * K, 1.0));
    const DeviceView dw  = up_bf(g, randn_bf(rng, size_t(N) * K, 1.0 / std::sqrt(double(K))));
    const DeviceView xq  = galloc(g, uint64_t(T) * K), xs = galloc(g, uint64_t(T) * 4u);
    const DeviceView wq  = galloc(g, uint64_t(N) * K), ws = galloc(g, uint64_t(N) * 4u);
    ST(launch_nc_fp8_quantize_rows(g.st(), dx, xq, xs, T, K));
    ST(launch_nc_fp8_quantize_rows(g.st(), dw, wq, ws, N, K));

    auto mm = [&](uint32_t off, uint32_t n, const DeviceView& out) -> Status {
        const DeviceView w = wq.slice(uint64_t(off) * K, uint64_t(n) * K);
        const DeviceView s = ws.slice(uint64_t(off) * 4u, uint64_t(n) * 4u);
        return w6 ? launch_nc_trunk_fp8_wmma_w6(g.st(), xq, xs, w, s, out, T, n, K)
                  : launch_nc_trunk_fp8_wmma(g.st(), xq, xs, w, s, out, T, n, K);
    };

    // Full trunk form (4 outputs) and KV-only suffix (3 outputs).
    for (const bool kv_only : {false, true}) {
        const uint32_t dims[4]  = {kv_only ? cp.k : cp.q, kv_only ? cp.v : cp.k, kv_only ? cp.ik : cp.v,
                                   kv_only ? 0u : cp.ik};
        const uint32_t offs[4]  = {kv_only ? cp.off_k() : cp.off_q(), kv_only ? cp.off_v() : cp.off_k(),
                                   kv_only ? cp.off_ik() : cp.off_v(), cp.off_ik()};
        const uint32_t cols     = kv_only ? cp.kv_cols() : cp.cols();
        const uint32_t first    = kv_only ? cp.off_k() : 0u;
        const DeviceView cat    = galloc(g, nc_dsa_concat_bytes(T, cols));
        DeviceView       ref[4], got[4];
        for (uint32_t i = 0; i < 4u; ++i) {
            if (dims[i] == 0u) continue;
            ref[i] = galloc(g, uint64_t(T) * dims[i] * 2u);
            got[i] = galloc(g, uint64_t(T) * dims[i] * 2u);
            ST(mm(offs[i], dims[i], ref[i]));
        }
        ST(mm(first, cols, cat));
        ST(launch_split_cols4_bf16(g.st(), cat, got[0], got[1], got[2], got[3], T, dims[0], dims[1], dims[2], dims[3]));
        for (uint32_t i = 0; i < 4u; ++i) {
            if (dims[i] == 0u) continue;
            const size_t n = size_t(T) * dims[i];
            CHECK(ncw6_dn_u16(g, got[i], n) == ncw6_dn_u16(g, ref[i], n),
                  "c2r1 dsa concat %s T=%u seg=%u kv_only=%d: not 0-bit identical", w6 ? "w6" : "w5", T, i,
                  int(kv_only));
        }
    }
    (void)g.st().synchronize();
    g.keep.clear();
}

void test_nc_c2r1_dsa_concat(Gpu& g) {
    Rng                   rng(0x4E43433252310001ull);
    const NcDsaConcatPlan prod{2048u, 256u, 256u, 128u};   // NemoChonk-95B TP=2
    const NcDsaConcatPlan small{512u, 128u, 128u, 128u};
    for (const uint32_t T : {17u, 64u, 129u, 512u}) {
        ncc2r1_dsa_concat_case(g, rng, T, 3072u, prod, true);
        ncc2r1_dsa_concat_case(g, rng, T, 256u, small, true);
        ncc2r1_dsa_concat_case(g, rng, T, 256u, small, false);
    }
}

} // namespace
