// models/muse_glimmer/tests/test_muse_glimmer_w7_plan.cpp — Wave 7 rollback flags, dispatch predicates on the 30B
// geometry, and launcher link coverage.

#include "check.hpp"
#include "mg_ops.hpp"
#include "mg_prefill_wmma.hpp"
#include "mg_w7_plan.hpp"
#include "muse_glimmer/constants.hpp"

#include <cstdlib>

using namespace magneto;
using namespace magneto::muse_glimmer;

namespace {

void test_flags() {
    CHECK(!mg_w7_rollback_set(nullptr));
    CHECK(!mg_w7_rollback_set(""));
    CHECK(!mg_w7_rollback_set("0"));
    CHECK(mg_w7_rollback_set("1"));
    CHECK(mg_w7_rollback_set("00"));

    ::unsetenv("MAGNETO_NO_MG_W7_DECODE_FUSE");
    ::unsetenv("MAGNETO_NO_MG_W7_FP8_PREFILL");
    MgW7Flags f = mg_w7_flags_from_env();
    CHECK(f.decode_fuse && f.fp8_prefill);

    ::setenv("MAGNETO_NO_MG_W7_DECODE_FUSE", "1", 1);
    const MgW7Flags latched = mg_w7_flags_from_env();
    CHECK(!latched.decode_fuse && latched.fp8_prefill);
    ::unsetenv("MAGNETO_NO_MG_W7_DECODE_FUSE");
    CHECK(!latched.decode_fuse); // a latched value does not follow the environment

    ::setenv("MAGNETO_NO_MG_W7_FP8_PREFILL", "1", 1);
    f = mg_w7_flags_from_env();
    CHECK(f.decode_fuse && !f.fp8_prefill);
    ::unsetenv("MAGNETO_NO_MG_W7_FP8_PREFILL");
}

void test_dispatch_30b() {
    const MgW7Flags on;
    const MgW7Flags off{false, false};
    const uint32_t  H = kHiddenSize;

    for (uint32_t tp : {1u, 2u}) {
        const uint32_t q = kNumHeads / tp * kHeadDim;
        const uint32_t kv = kNumKvHeads / tp * kHeadDim;
        const uint32_t ffn = kIntermediateSize / tp;
        // q / gate / k / v all use the split-K tile (one fused dispatch); gate / up fuse.
        CHECK(mg_w7_gemv_uses_splitk(q, H));
        CHECK(mg_w7_gemv_uses_splitk(kv, H));
        CHECK(!mg_w7_gemv_uses_splitk(ffn, H));
        CHECK(mg_w7_gemv_split_k(ffn, H) == (tp == 2u ? 2u : 1u)); // [C2R2] 9984 per rank: BN=32, SK=2
        for (uint32_t rows : {1u, 16u}) {
            CHECK(mg_w7_fuse_rows(on, rows));
            CHECK(mg_w7_fuse_norm(on, rows, H));
            CHECK(mg_w7_fuse_gate_up(on, rows, ffn, H));
            CHECK(!mg_w7_fuse_rows(off, rows));
            CHECK(!mg_w7_fuse_gate_up(off, rows, ffn, H));
            CHECK(!mg_w7_fp8_mlp(on, true, rows));
        }
        CHECK(!mg_w7_fuse_rows(on, 0u));
        CHECK(!mg_w7_fuse_rows(on, 17u));
        CHECK(!mg_w7_fuse_norm(on, 17u, H));
        CHECK(mg_w7_fp8_mlp(on, true, 17u));
        CHECK(!mg_w7_fp8_mlp(on, false, 17u)); // verify never takes the lossy path
        CHECK(!mg_w7_fp8_mlp(off, true, 1024u));
    }
    CHECK(!mg_w7_fuse_gate_up(on, 1u, 4096u, 512u)); // split-K shape stays unfused
    CHECK(!mg_w7_fuse_norm(on, 1u, 300u));
    CHECK(mg_w7_ar_row_stride(H) == 13312u);
    CHECK(mg_w7_ar_row_stride(8u) == 256u);
}

// Every new launcher must have a definition in both builds (HIP kernels or `mg_ops_stub.cpp`).
void test_launchers_link() {
    const volatile bool never = false;
    const void* const   fns[] = {
        reinterpret_cast<const void*>(&launch_mg_nvfp4_gemv_multi),
        reinterpret_cast<const void*>(&launch_mg_nvfp4_gate_up_swiglu),
        reinterpret_cast<const void*>(&launch_mg_ar_norm),
        reinterpret_cast<const void*>(&launch_mg_fp8_quant_rows),
        reinterpret_cast<const void*>(&launch_mg_nvfp4_prefill_fp8_wmma),
    };
    for (const void* f : fns) CHECK(never || f != nullptr);
}

} // namespace

int main() {
    test_flags();
    test_dispatch_30b();
    test_launchers_link();
    return finish("test_muse_glimmer_w7_plan");
}
