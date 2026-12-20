// core/hip/tests/test_hip_runtime.cpp — GPU & HAL contract test suite for `magneto_core_hip`.
//
// Pure C++20 consumer of `include/magneto/hip_ctx.hpp` (ZERO <hip/hip_runtime.h> inclusion!).
// Verifies:
//   1. Device capabilities (`gfx1201`, wave32, >= 64 KB LDS) and `mem_info()` engine VRAM accounting.
//   2. `DeviceBuffer` RAII/move semantics and `DeviceArena` alignment, mark/rewind/reset, OOM guard.
//   3. `PinnedPool` strict hard-cap enforcement (`OutOfMemory` on +1 B, capacity recovery on free).
//   4. Sync & async H2D / D2D / D2H / memset roundtrips across both streams + `HipEvent` cross-stream sync & timing.
//   5. `HipGraph` capture & replay with fixed-address `StepParams` H2D update + `HipGraphCache` hit/miss stats.
//   6. `HipBlasLtContext` BF16->BF16, BF16->F32, strided-batched BF16, and FP8 E4M3->BF16/F32 GEMMs vs CPU FP64 ref.
//
// Without a usable GPU the device-bound sections are skipped (exit 0); the pure CPU contract checks always run.

#include "magneto/hip_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace magneto;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE(" #cond     \
                      << ") failed\n";                                                         \
            ++g_failures;                                                                      \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_OK(status_expr)                                                                 \
    do {                                                                                       \
        Status _st = (status_expr);                                                            \
        if (!_st.ok()) {                                                                       \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_OK(" #status_expr \
                      << ") failed: code=" << static_cast<int32_t>(_st.code) << " msg=\""      \
                      << _st.message << "\"\n";                                                \
            ++g_failures;                                                                      \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_ERR(status_expr, expected_code)                                                 \
    do {                                                                                       \
        Status _st = (status_expr);                                                            \
        if (_st.code != (expected_code)) {                                                     \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                              \
                      << " EXPECT_ERR(" #status_expr ") expected code="                        \
                      << static_cast<int32_t>(expected_code)                                   \
                      << " got code=" << static_cast<int32_t>(_st.code) << " msg=\""           \
                      << _st.message << "\"\n";                                                \
            ++g_failures;                                                                      \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

// ============================================================================
// Pure C++20 BF16 & FP8 E4M3FN Software Conversion Helpers
// ============================================================================
#ifdef MAGNETO_ENABLE_HIP

uint16_t f32_to_bf16(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // qNaN
    }
    // Round to nearest even
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_f32(uint16_t h) noexcept {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// OCP float8_e4m3fn (1 sign, 4 exp bias=7, 3 mantissa; no Inf; 0x7F/0xFF = NaN; max = 448.0).
float fp8_e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return std::nanf("");
    }
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9); // mant * 2^-9
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

uint8_t f32_to_fp8_e4m3fn(float x) noexcept {
    if (std::isnan(x)) return 0x7Fu;
    uint8_t sign = (x < 0.0f || std::signbit(x)) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    // Brute-force nearest finite positive code (0..126) for 100% exactness in test helper.
    uint8_t best_code = 0;
    float best_err = ax;
    for (uint8_t c = 1; c <= 0x7Eu; ++c) {
        float v = fp8_e4m3fn_to_f32(c);
        float err = std::fabs(ax - v);
        if (err < best_err) {
            best_err = err;
            best_code = c;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

double compute_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = got[i] - ref[i];
        diff_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    if (ref_sq == 0.0) return std::sqrt(diff_sq);
    return std::sqrt(diff_sq / ref_sq);
}

void cpu_gemm_fp64(const std::vector<double>& a,
                   const std::vector<double>& b,
                   std::vector<double>& c,
                   uint32_t m, uint32_t n, uint32_t k,
                   bool trans_a, bool trans_b,
                   double alpha, double beta) {
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (uint32_t p = 0; p < k; ++p) {
                double av = trans_a ? a[static_cast<size_t>(p) * m + i]
                                    : a[static_cast<size_t>(i) * k + p];
                double bv = trans_b ? b[static_cast<size_t>(j) * k + p]
                                    : b[static_cast<size_t>(p) * n + j];
                acc += av * bv;
            }
            const size_t idx = static_cast<size_t>(i) * n + j;
            c[idx] = alpha * acc + beta * c[idx];
        }
    }
}

#endif // MAGNETO_ENABLE_HIP

// ============================================================================
// Test 0: Pure CPU ABI & GraphCache checks (runs even if HIP disabled / no GPU)
// ============================================================================
bool test_cpu_contracts() {
    std::cout << "[RUN ] test_cpu_contracts\n";

    static_assert(sizeof(StepParams) == 576);
    static_assert(sizeof(TokenFeedbackSlot) == 64);

    // View slicing bounds safety
    uint8_t dummy[64]{};
    DeviceView dv{dummy, 64};
    EXPECT_TRUE(dv.valid());
    DeviceView s1 = dv.slice(16, 32);
    EXPECT_TRUE(s1.valid() && s1.size == 32 && s1.gpu_addr() == dv.gpu_addr() + 16);
    DeviceView s2 = dv.slice(48, 100);
    EXPECT_TRUE(s2.valid() && s2.size == 16);
    DeviceView s3 = dv.slice(100, 8);
    EXPECT_TRUE(!s3.valid());

    PinnedView pv{dummy, 64};
    EXPECT_TRUE(pv.valid());
    PinnedView ps = pv.slice(8, 24);
    EXPECT_TRUE(ps.valid() && ps.size == 24);

    // Graph key extra packing round-trip
    const uint32_t extra = make_graph_key_extra(1, 1, 0x1234);
    EXPECT_TRUE(graph_key_extra_arch(extra) == 1);
    EXPECT_TRUE(graph_key_extra_ep_rank(extra) == 1);
    EXPECT_TRUE(graph_key_extra_discriminator(extra) == 0x1234);

    // HipGraphCache miss / hit / erase / clear
    auto cache = HipGraphCache::create();
    EXPECT_TRUE(cache != nullptr);
    EXPECT_TRUE(cache->size() == 0 && cache->hits() == 0 && cache->misses() == 0);

    HipGraphKey k1{};
    k1.mode = GraphMode::Decode;
    k1.num_rows = 1;
    EXPECT_TRUE(cache->find(k1) == nullptr);
    EXPECT_TRUE(cache->misses() == 1 && cache->hits() == 0);

    std::cout << "[PASS] test_cpu_contracts\n";
    return true;
}

#ifdef MAGNETO_ENABLE_HIP

// ============================================================================
// Test 1: Device Capabilities & Engine VRAM Accounting (`mem_info`)
// ============================================================================
bool test_device_caps_and_mem_info(HipDevice& dev, uint64_t expected_pinned_cap) {
    std::cout << "[RUN ] test_device_caps_and_mem_info\n";

    const HipDeviceCapabilities& c = dev.caps();
    std::cout << "       Device " << c.device_id << ": " << c.name
              << " | arch=" << c.gcn_arch_name
              << " | CUs=" << c.multi_processor_count
              << " | wave=" << c.warp_size
              << " | LDS=" << c.shared_mem_per_block
              << " | VRAM=" << (c.total_global_mem_bytes >> 20) << " MiB"
              << " | hipRT=" << c.hip_runtime_version
              << " | hipDrv=" << c.hip_driver_version << "\n";

    EXPECT_TRUE(c.is_gfx1201);
    EXPECT_TRUE(c.gcn_arch_name.rfind("gfx1201", 0) == 0);
    EXPECT_TRUE(c.warp_size == 32);
    EXPECT_TRUE(c.shared_mem_per_block >= 65536);
    EXPECT_TRUE(c.multi_processor_count > 0);
    EXPECT_TRUE(c.total_global_mem_bytes >= (16ULL << 30));
    EXPECT_TRUE(c.hip_runtime_version > 0);

    HipMemInfo info0{};
    EXPECT_OK(dev.mem_info(&info0));
    EXPECT_TRUE(info0.total_bytes > 0);
    EXPECT_TRUE(info0.free_bytes > 0 && info0.free_bytes <= info0.total_bytes);
    EXPECT_TRUE(info0.allocated_by_engine_bytes >= kDefaultBlasLtWorkspaceSize);
    EXPECT_TRUE(info0.pinned_used_bytes == 0);
    EXPECT_TRUE(info0.pinned_cap_bytes == expected_pinned_cap);

    // Verify engine VRAM tracking on alloc & release
    constexpr uint64_t kAllocBytes = 4ULL << 20;
    {
        DeviceBuffer buf;
        EXPECT_OK(dev.alloc_device(kAllocBytes, &buf));
        EXPECT_TRUE(buf.valid());
        EXPECT_TRUE(buf.size() == kAllocBytes);
        EXPECT_TRUE(buf.device_id() == c.device_id);

        HipMemInfo info1{};
        EXPECT_OK(dev.mem_info(&info1));
        EXPECT_TRUE(info1.allocated_by_engine_bytes == info0.allocated_by_engine_bytes + kAllocBytes);
    }

    HipMemInfo info2{};
    EXPECT_OK(dev.mem_info(&info2));
    EXPECT_TRUE(info2.allocated_by_engine_bytes == info0.allocated_by_engine_bytes);

    // Fine-grained VRAM (P2P AllReduce slots / SYSTEM-scope flags): same accounting, >= 256 B aligned,
    // round-trips through the stream like plain VRAM.
    {
        DeviceBuffer fg;
        EXPECT_OK(dev.alloc_finegrained(kAllocBytes, &fg));
        EXPECT_TRUE(fg.valid() && fg.size() == kAllocBytes && fg.device_id() == c.device_id);
        EXPECT_TRUE((fg.view().gpu_addr() & (kDeviceArenaAlign - 1ULL)) == 0ULL);
        HipMemInfo info3{};
        EXPECT_OK(dev.mem_info(&info3));
        EXPECT_TRUE(info3.allocated_by_engine_bytes == info0.allocated_by_engine_bytes + kAllocBytes);
        std::vector<uint32_t> src(1024), dst(1024, 0u);
        for (uint32_t i = 0; i < 1024u; ++i) src[i] = 0xA5000000u + i;
        EXPECT_OK(dev.compute_stream().upload_sync(src.data(), fg.view(), 4096));
        EXPECT_OK(dev.compute_stream().download_sync(fg.view(), dst.data(), 4096));
        EXPECT_TRUE(src == dst);
        DeviceBuffer empty;
        EXPECT_OK(dev.alloc_finegrained(0, &empty));
        EXPECT_TRUE(!empty.valid());
    }
    HipMemInfo info4{};
    EXPECT_OK(dev.mem_info(&info4));
    EXPECT_TRUE(info4.allocated_by_engine_bytes == info0.allocated_by_engine_bytes);

    // Streams report their owning device; stream-bound events are created on that device.
    EXPECT_TRUE(dev.compute_stream().device_id() == c.device_id);
    EXPECT_TRUE(dev.transfer_stream().device_id() == c.device_id);
    {
        std::unique_ptr<HipEvent> ev;
        EXPECT_OK(dev.transfer_stream().create_event(false, &ev));
        EXPECT_TRUE(ev && ev->device_id() == c.device_id);
        EXPECT_OK(dev.transfer_stream().record_event(*ev));
        EXPECT_OK(ev->synchronize());
        bool self_peer = false;
        EXPECT_OK(dev.can_access_peer(c.device_id, &self_peer));
        EXPECT_TRUE(self_peer);
    }

    EXPECT_ERR(dev.mem_info(nullptr), ErrorCode::InvalidArgument);

    // Self peer-access is a defined no-op success.
    EXPECT_OK(dev.enable_peer_access(c.device_id));

    std::cout << "[PASS] test_device_caps_and_mem_info\n";
    return true;
}

// ============================================================================
// Test 2: DeviceBuffer Move Semantics & DeviceArena Alignment / Mark / Rewind / OOM
// ============================================================================
bool test_device_buffer_and_arena(HipDevice& dev) {
    std::cout << "[RUN ] test_device_buffer_and_arena\n";

    // DeviceBuffer move-construct, move-assign, view slicing
    DeviceBuffer b1;
    EXPECT_OK(dev.alloc_device(4096, &b1));
    void* orig_ptr = b1.dev_ptr();
    DeviceBuffer b2(std::move(b1));
    EXPECT_TRUE(!b1.valid() && b1.dev_ptr() == nullptr && b1.size() == 0);
    EXPECT_TRUE(b2.valid() && b2.dev_ptr() == orig_ptr && b2.size() == 4096);

    DeviceBuffer b3;
    b3 = std::move(b2);
    EXPECT_TRUE(!b2.valid() && b3.valid() && b3.dev_ptr() == orig_ptr);
    DeviceView v = b3.view(512, 1024);
    EXPECT_TRUE(v.valid() && v.size == 1024 && v.gpu_addr() == reinterpret_cast<uintptr_t>(orig_ptr) + 512);
    b3.reset();
    EXPECT_TRUE(!b3.valid());

    // DeviceArena
    constexpr uint64_t kArenaBytes = 1ULL << 20; // 1 MiB
    std::unique_ptr<DeviceArena> arena;
    EXPECT_OK(DeviceArena::create(dev, kArenaBytes, &arena));
    EXPECT_TRUE(arena != nullptr);
    EXPECT_TRUE(arena->capacity_bytes() == kArenaBytes);
    EXPECT_TRUE(arena->used_bytes() == 0 && arena->peak_bytes() == 0);
    EXPECT_TRUE(arena->base_view().valid() && arena->base_view().size == kArenaBytes);

    // Alignment checks: default (0 -> 256), 256, 512, 4096
    DeviceView a0{}, a1{}, a2{}, a3{};
    EXPECT_OK(arena->alloc(13, 0, &a0));
    EXPECT_TRUE(a0.valid() && a0.size == 13 && (a0.gpu_addr() % kDeviceArenaAlign) == 0);

    EXPECT_OK(arena->alloc(7, 256, &a1));
    EXPECT_TRUE(a1.valid() && a1.size == 7 && (a1.gpu_addr() % 256) == 0);
    EXPECT_TRUE(a1.gpu_addr() >= a0.gpu_addr() + a0.size);

    EXPECT_OK(arena->alloc(33, 512, &a2));
    EXPECT_TRUE(a2.valid() && a2.size == 33 && (a2.gpu_addr() % 512) == 0);
    EXPECT_TRUE(a2.gpu_addr() >= a1.gpu_addr() + a1.size);

    EXPECT_OK(arena->alloc(100, 4096, &a3));
    EXPECT_TRUE(a3.valid() && a3.size == 100 && (a3.gpu_addr() % 4096) == 0);
    EXPECT_TRUE(a3.gpu_addr() >= a2.gpu_addr() + a2.size);

    // Mark & rewind
    const uint64_t saved = arena->mark();
    EXPECT_TRUE(saved == arena->used_bytes());

    DeviceView tmp{};
    EXPECT_OK(arena->alloc(256ULL << 10, 256, &tmp));
    const uint64_t peak_after_tmp = arena->peak_bytes();
    EXPECT_TRUE(arena->used_bytes() > saved);
    EXPECT_TRUE(peak_after_tmp == arena->used_bytes());

    arena->rewind(saved);
    EXPECT_TRUE(arena->used_bytes() == saved);
    EXPECT_TRUE(arena->peak_bytes() == peak_after_tmp);

    // Re-allocating after rewind should yield the exact same address
    DeviceView tmp2{};
    EXPECT_OK(arena->alloc(256ULL << 10, 256, &tmp2));
    EXPECT_TRUE(tmp2.gpu_addr() == tmp.gpu_addr());

    // OOM guard (must not alter used_bytes)
    const uint64_t used_before_oom = arena->used_bytes();
    DeviceView oom_view{};
    EXPECT_ERR(arena->alloc(kArenaBytes, 256, &oom_view), ErrorCode::OutOfMemory);
    EXPECT_TRUE(arena->used_bytes() == used_before_oom);

    // Non-power-of-two alignment rejected
    EXPECT_ERR(arena->alloc(64, 300, &oom_view), ErrorCode::InvalidArgument);

    // Reset clears offset while preserving lifetime peak
    arena->reset();
    EXPECT_TRUE(arena->used_bytes() == 0);
    EXPECT_TRUE(arena->peak_bytes() == peak_after_tmp);

    // Allocate full capacity after reset
    DeviceView full{};
    EXPECT_OK(arena->alloc(kArenaBytes, 1, &full));
    EXPECT_TRUE(full.valid() && full.size == kArenaBytes);
    EXPECT_ERR(arena->alloc(1, 1, &oom_view), ErrorCode::OutOfMemory);

    std::cout << "[PASS] test_device_buffer_and_arena\n";
    return true;
}

// ============================================================================
// Test 3: PinnedPool Hard Cap Enforcement
// ============================================================================
bool test_pinned_pool_cap() {
    std::cout << "[RUN ] test_pinned_pool_cap\n";

    constexpr uint64_t kCap = 4ULL << 20; // 4 MiB test cap
    std::unique_ptr<PinnedPool> pool;
    EXPECT_OK(PinnedPool::create(kCap, &pool));
    EXPECT_TRUE(pool != nullptr);
    EXPECT_TRUE(pool->capacity_bytes() == kCap);
    EXPECT_TRUE(pool->used_bytes() == 0 && pool->peak_bytes() == 0);

    // Fill up to exact cap
    PinnedBuffer p1, p2;
    EXPECT_OK(pool->alloc(2ULL << 20, &p1));
    EXPECT_TRUE(p1.valid() && p1.size() == (2ULL << 20));
    EXPECT_TRUE(pool->used_bytes() == (2ULL << 20));

    EXPECT_OK(pool->alloc(2ULL << 20, &p2));
    EXPECT_TRUE(p2.valid() && p2.size() == (2ULL << 20));
    EXPECT_TRUE(pool->used_bytes() == kCap);
    EXPECT_TRUE(pool->peak_bytes() == kCap);

    // +1 byte MUST fail with OutOfMemory
    PinnedBuffer p_fail;
    EXPECT_ERR(pool->alloc(1, &p_fail), ErrorCode::OutOfMemory);
    EXPECT_TRUE(!p_fail.valid());
    EXPECT_TRUE(pool->used_bytes() == kCap);

    // Move semantics must preserve accounting accurately
    PinnedBuffer p2_moved(std::move(p2));
    EXPECT_TRUE(!p2.valid() && p2_moved.valid());
    EXPECT_TRUE(pool->used_bytes() == kCap);

    // Freeing restores exact capacity
    p1.reset();
    EXPECT_TRUE(pool->used_bytes() == (2ULL << 20));
    EXPECT_TRUE(pool->peak_bytes() == kCap);

    // Can now allocate 2 MiB again, and +1 B after that still fails
    PinnedBuffer p3;
    EXPECT_OK(pool->alloc(2ULL << 20, &p3));
    EXPECT_TRUE(pool->used_bytes() == kCap);
    EXPECT_ERR(pool->alloc(1, &p_fail), ErrorCode::OutOfMemory);

    p2_moved.reset();
    p3.reset();
    EXPECT_TRUE(pool->used_bytes() == 0);
    EXPECT_TRUE(pool->peak_bytes() == kCap);

    std::cout << "[PASS] test_pinned_pool_cap\n";
    return true;
}

// ============================================================================
// Test 4: Sync/Async H2D, D2D, D2H, Memset & Cross-Stream HipEvent Sync/Timing
// ============================================================================
bool test_streams_transfers_and_events(HipDevice& dev) {
    std::cout << "[RUN ] test_streams_transfers_and_events\n";

    constexpr uint64_t kBytes = 4ULL << 20; // 4 MiB
    DeviceBuffer d_a, d_b;
    EXPECT_OK(dev.alloc_device(kBytes, &d_a));
    EXPECT_OK(dev.alloc_device(kBytes, &d_b));

    // 4a. Sync upload + memset + sync download
    std::vector<uint8_t> host_src(kBytes);
    std::vector<uint8_t> host_dst(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) {
        host_src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    EXPECT_OK(dev.compute_stream().memset_async(d_a.view(), 0xA5u, kBytes));
    EXPECT_OK(dev.compute_stream().download_sync(d_a.view(), host_dst.data(), kBytes));
    for (size_t i = 0; i < kBytes; ++i) {
        EXPECT_TRUE(host_dst[i] == 0xA5u);
    }

    EXPECT_OK(dev.transfer_stream().upload_sync(host_src.data(), d_a.view(), kBytes));
    EXPECT_OK(dev.transfer_stream().download_sync(d_a.view(), host_dst.data(), kBytes));
    EXPECT_TRUE(std::memcmp(host_src.data(), host_dst.data(), kBytes) == 0);

    // 4b. Async cross-stream pipeline:
    //     transfer_stream: H2D(pinned_in -> d_a) -> ev_h2d
    //     compute_stream:  wait(ev_h2d) -> D2D(d_a -> d_b) -> ev_d2d
    //     transfer_stream: wait(ev_d2d) -> D2H(d_b -> pinned_out) -> ev_end
    PinnedBuffer p_in, p_out;
    EXPECT_OK(dev.alloc_pinned(kBytes, &p_in));
    EXPECT_OK(dev.alloc_pinned(kBytes, &p_out));

    auto* pin_in_u8 = p_in.view().as<uint8_t>();
    auto* pin_out_u8 = p_out.view().as<uint8_t>();
    for (size_t i = 0; i < kBytes; ++i) {
        pin_in_u8[i] = static_cast<uint8_t>(((i ^ (i >> 7)) * 37u + 3u) & 0xFFu);
        pin_out_u8[i] = 0u;
    }

    std::unique_ptr<HipEvent> ev_start, ev_h2d, ev_d2d, ev_end;
    EXPECT_OK(HipEvent::create(/*enable_timing=*/true, &ev_start));
    EXPECT_OK(HipEvent::create(/*enable_timing=*/false, &ev_h2d));
    EXPECT_OK(HipEvent::create(/*enable_timing=*/false, &ev_d2d));
    EXPECT_OK(HipEvent::create(/*enable_timing=*/true, &ev_end));

    EXPECT_OK(dev.transfer_stream().memset_async(d_a.view(), 0x00u, kBytes));
    EXPECT_OK(dev.transfer_stream().memset_async(d_b.view(), 0xFFu, kBytes));
    EXPECT_OK(dev.transfer_stream().synchronize());

    EXPECT_OK(dev.transfer_stream().record_event(*ev_start));
    EXPECT_OK(dev.transfer_stream().upload_async(p_in.view(), d_a.view(), kBytes));
    EXPECT_OK(dev.transfer_stream().record_event(*ev_h2d));

    EXPECT_OK(dev.compute_stream().wait_event(*ev_h2d));
    EXPECT_OK(dev.compute_stream().copy_d2d_async(d_a.view(), d_b.view(), kBytes));
    EXPECT_OK(dev.compute_stream().record_event(*ev_d2d));

    EXPECT_OK(dev.transfer_stream().wait_event(*ev_d2d));
    EXPECT_OK(dev.transfer_stream().download_async(d_b.view(), p_out.view(), kBytes));
    EXPECT_OK(dev.transfer_stream().record_event(*ev_end));

    EXPECT_OK(ev_end->synchronize());
    EXPECT_TRUE(ev_end->query_complete());
    EXPECT_TRUE(ev_d2d->query_complete());
    EXPECT_TRUE(ev_h2d->query_complete());

    float elapsed = -1.0f;
    EXPECT_OK(HipEvent::elapsed_ms(*ev_start, *ev_end, &elapsed));
    EXPECT_TRUE(elapsed >= 0.0f);
    std::cout << "       4 MiB H2D+D2D+D2H cross-stream pipeline elapsed=" << elapsed << " ms\n";

    EXPECT_TRUE(std::memcmp(pin_in_u8, pin_out_u8, kBytes) == 0);

    // Out-of-bounds guards
    EXPECT_ERR(dev.transfer_stream().upload_async(p_in.view(), d_a.view(), kBytes + 1),
               ErrorCode::InvalidArgument);
    EXPECT_ERR(dev.compute_stream().copy_d2d_async(d_a.view(), d_b.view(), kBytes + 1),
               ErrorCode::InvalidArgument);

    std::cout << "[PASS] test_streams_transfers_and_events\n";
    return true;
}

// ============================================================================
// Test 5: HipBlasLtContext (BF16->BF16, BF16->F32, Strided-Batched, FP8->BF16/F32)
// ============================================================================
bool run_bf16_gemm_case(HipDevice& dev,
                        uint32_t m, uint32_t n, uint32_t k,
                        bool trans_a, bool trans_b,
                        bool out_f32,
                        float alpha, float beta,
                        uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint16_t> h_a_bf16(static_cast<size_t>(m) * k);
    std::vector<uint16_t> h_b_bf16(static_cast<size_t>(k) * n);
    std::vector<double>   h_a_ref(static_cast<size_t>(m) * k);
    std::vector<double>   h_b_ref(static_cast<size_t>(k) * n);
    for (size_t i = 0; i < h_a_bf16.size(); ++i) {
        h_a_bf16[i] = f32_to_bf16(dist(rng));
        h_a_ref[i] = static_cast<double>(bf16_to_f32(h_a_bf16[i]));
    }
    for (size_t i = 0; i < h_b_bf16.size(); ++i) {
        h_b_bf16[i] = f32_to_bf16(dist(rng));
        h_b_ref[i] = static_cast<double>(bf16_to_f32(h_b_bf16[i]));
    }

    const size_t c_elems = static_cast<size_t>(m) * n;
    std::vector<double> h_c_ref(c_elems, 0.0);
    std::vector<uint16_t> h_c_init_bf16(c_elems, 0);
    std::vector<float>    h_c_init_f32(c_elems, 0.0f);
    if (beta != 0.0f) {
        for (size_t i = 0; i < c_elems; ++i) {
            float v = dist(rng);
            if (out_f32) {
                h_c_init_f32[i] = v;
                h_c_ref[i] = static_cast<double>(v);
            } else {
                h_c_init_bf16[i] = f32_to_bf16(v);
                h_c_ref[i] = static_cast<double>(bf16_to_f32(h_c_init_bf16[i]));
            }
        }
    }

    cpu_gemm_fp64(h_a_ref, h_b_ref, h_c_ref, m, n, k, trans_a, trans_b,
                  static_cast<double>(alpha), static_cast<double>(beta));

    DeviceBuffer d_a, d_b, d_c;
    EXPECT_OK(dev.alloc_device(h_a_bf16.size() * sizeof(uint16_t), &d_a));
    EXPECT_OK(dev.alloc_device(h_b_bf16.size() * sizeof(uint16_t), &d_b));
    const uint64_t c_bytes = c_elems * (out_f32 ? sizeof(float) : sizeof(uint16_t));
    EXPECT_OK(dev.alloc_device(c_bytes, &d_c));

    EXPECT_OK(dev.compute_stream().upload_sync(h_a_bf16.data(), d_a.view(), d_a.size()));
    EXPECT_OK(dev.compute_stream().upload_sync(h_b_bf16.data(), d_b.view(), d_b.size()));
    if (beta != 0.0f) {
        const void* src = out_f32 ? static_cast<const void*>(h_c_init_f32.data())
                                  : static_cast<const void*>(h_c_init_bf16.data());
        EXPECT_OK(dev.compute_stream().upload_sync(src, d_c.view(), c_bytes));
    } else {
        EXPECT_OK(dev.compute_stream().memset_async(d_c.view(), 0, c_bytes));
    }

    if (out_f32) {
        EXPECT_OK(dev.blaslt().gemm_bf16_to_f32(
            dev.compute_stream(), d_a.view(), d_b.view(), d_c.view(),
            m, n, k, trans_a, trans_b, alpha, beta));
    } else {
        EXPECT_OK(dev.blaslt().gemm_bf16_to_bf16(
            dev.compute_stream(), d_a.view(), d_b.view(), d_c.view(),
            m, n, k, trans_a, trans_b, alpha, beta));
    }

    std::vector<double> h_c_got(c_elems);
    if (out_f32) {
        std::vector<float> h_out(c_elems);
        EXPECT_OK(dev.compute_stream().download_sync(d_c.view(), h_out.data(), c_bytes));
        for (size_t i = 0; i < c_elems; ++i) h_c_got[i] = static_cast<double>(h_out[i]);
    } else {
        std::vector<uint16_t> h_out(c_elems);
        EXPECT_OK(dev.compute_stream().download_sync(d_c.view(), h_out.data(), c_bytes));
        for (size_t i = 0; i < c_elems; ++i) h_c_got[i] = static_cast<double>(bf16_to_f32(h_out[i]));
    }

    const double rel_l2 = compute_rel_l2(h_c_got, h_c_ref);
    const double tol    = out_f32 ? 1e-3 : 5e-3;
    std::printf("       BF16->%s M=%u N=%u K=%u ta=%d tb=%d alpha=%.2f beta=%.2f rel_l2=%.6e\n",
                out_f32 ? "F32 " : "BF16", m, n, k, static_cast<int>(trans_a),
                static_cast<int>(trans_b), alpha, beta, rel_l2);
    std::fflush(stdout);
    EXPECT_TRUE(rel_l2 < tol);
    return true;
}

bool run_strided_batched_case(HipDevice& dev,
                              uint32_t batch_count,
                              uint32_t m, uint32_t n, uint32_t k,
                              bool trans_a, bool trans_b,
                              bool broadcast_b,
                              uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Include non-zero padding in strides to validate STRIDED_BATCH_OFFSET handling.
    const uint64_t a_mat_elems = static_cast<uint64_t>(m) * k;
    const uint64_t b_mat_elems = static_cast<uint64_t>(k) * n;
    const uint64_t c_mat_elems = static_cast<uint64_t>(m) * n;
    const uint64_t stride_a = a_mat_elems + 32;
    const uint64_t stride_b = broadcast_b ? 0 : (b_mat_elems + 16);
    const uint64_t stride_c = c_mat_elems + 64;

    const size_t total_a = static_cast<size_t>((batch_count - 1) * stride_a + a_mat_elems);
    const size_t total_b = broadcast_b ? static_cast<size_t>(b_mat_elems)
                                       : static_cast<size_t>((batch_count - 1) * stride_b + b_mat_elems);
    const size_t total_c = static_cast<size_t>((batch_count - 1) * stride_c + c_mat_elems);

    std::vector<uint16_t> h_a(total_a, 0);
    std::vector<uint16_t> h_b(total_b, 0);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));
    for (auto& v : h_b) v = f32_to_bf16(dist(rng));

    DeviceBuffer d_a, d_b, d_c;
    EXPECT_OK(dev.alloc_device(total_a * sizeof(uint16_t), &d_a));
    EXPECT_OK(dev.alloc_device(total_b * sizeof(uint16_t), &d_b));
    EXPECT_OK(dev.alloc_device(total_c * sizeof(uint16_t), &d_c));

    EXPECT_OK(dev.compute_stream().upload_sync(h_a.data(), d_a.view(), d_a.size()));
    EXPECT_OK(dev.compute_stream().upload_sync(h_b.data(), d_b.view(), d_b.size()));
    EXPECT_OK(dev.compute_stream().memset_async(d_c.view(), 0, d_c.size()));

    EXPECT_OK(dev.blaslt().gemm_bf16_to_bf16_strided_batched(
        dev.compute_stream(),
        d_a.view(), stride_a,
        d_b.view(), stride_b,
        d_c.view(), stride_c,
        m, n, k, batch_count,
        trans_a, trans_b, 1.0f, 0.0f));

    std::vector<uint16_t> h_c_out(total_c, 0);
    EXPECT_OK(dev.compute_stream().download_sync(d_c.view(), h_c_out.data(), d_c.size()));

    double max_rel_l2 = 0.0;
    for (uint32_t b = 0; b < batch_count; ++b) {
        std::vector<double> a_ref(a_mat_elems);
        std::vector<double> b_ref(b_mat_elems);
        std::vector<double> c_ref(c_mat_elems, 0.0);
        std::vector<double> c_got(c_mat_elems);

        for (size_t i = 0; i < a_mat_elems; ++i) {
            a_ref[i] = static_cast<double>(bf16_to_f32(h_a[static_cast<size_t>(b) * stride_a + i]));
        }
        for (size_t i = 0; i < b_mat_elems; ++i) {
            b_ref[i] = static_cast<double>(bf16_to_f32(h_b[static_cast<size_t>(b) * stride_b + i]));
        }
        cpu_gemm_fp64(a_ref, b_ref, c_ref, m, n, k, trans_a, trans_b, 1.0, 0.0);
        for (size_t i = 0; i < c_mat_elems; ++i) {
            c_got[i] = static_cast<double>(bf16_to_f32(h_c_out[static_cast<size_t>(b) * stride_c + i]));
        }
        max_rel_l2 = std::max(max_rel_l2, compute_rel_l2(c_got, c_ref));
    }

    std::printf("       StridedBatched BF16 B=%u M=%u N=%u K=%u ta=%d tb=%d bcast_b=%d max_rel_l2=%.6e\n",
                batch_count, m, n, k, static_cast<int>(trans_a), static_cast<int>(trans_b),
                static_cast<int>(broadcast_b), max_rel_l2);
    std::fflush(stdout);
    EXPECT_TRUE(max_rel_l2 < 5e-3);
    return true;
}

bool run_fp8_gemm_case(HipDevice& dev,
                       uint32_t m, uint32_t n, uint32_t k,
                       bool out_f32,
                       bool per_row_scales,
                       uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> scale_dist(0.25f, 2.0f);

    // Standard TN layout (`trans_a=false`, `trans_b=true`): A[M, K], B[N, K]
    std::vector<uint8_t> h_a_fp8(static_cast<size_t>(m) * k);
    std::vector<uint8_t> h_b_fp8(static_cast<size_t>(n) * k);
    std::vector<double>  h_a_ref(static_cast<size_t>(m) * k);
    std::vector<double>  h_b_ref(static_cast<size_t>(n) * k);

    for (size_t i = 0; i < h_a_fp8.size(); ++i) {
        h_a_fp8[i] = f32_to_fp8_e4m3fn(dist(rng));
        h_a_ref[i] = static_cast<double>(fp8_e4m3fn_to_f32(h_a_fp8[i]));
    }
    for (size_t i = 0; i < h_b_fp8.size(); ++i) {
        h_b_fp8[i] = f32_to_fp8_e4m3fn(dist(rng));
        h_b_ref[i] = static_cast<double>(fp8_e4m3fn_to_f32(h_b_fp8[i]));
    }

    std::vector<float> h_sa(per_row_scales ? m : 1);
    std::vector<float> h_sb(per_row_scales ? n : 1);
    for (float& s : h_sa) s = scale_dist(rng);
    for (float& s : h_sb) s = scale_dist(rng);

    const size_t c_elems = static_cast<size_t>(m) * n;
    std::vector<double> h_c_ref(c_elems, 0.0);
    cpu_gemm_fp64(h_a_ref, h_b_ref, h_c_ref, m, n, k, /*trans_a=*/false, /*trans_b=*/true, 1.0, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        double sa = static_cast<double>(per_row_scales ? h_sa[i] : h_sa[0]);
        for (uint32_t j = 0; j < n; ++j) {
            double sb = static_cast<double>(per_row_scales ? h_sb[j] : h_sb[0]);
            h_c_ref[static_cast<size_t>(i) * n + j] *= (sa * sb);
        }
    }

    DeviceBuffer d_a, d_b, d_sa, d_sb, d_c;
    EXPECT_OK(dev.alloc_device(h_a_fp8.size(), &d_a));
    EXPECT_OK(dev.alloc_device(h_b_fp8.size(), &d_b));
    EXPECT_OK(dev.alloc_device(h_sa.size() * sizeof(float), &d_sa));
    EXPECT_OK(dev.alloc_device(h_sb.size() * sizeof(float), &d_sb));
    const uint64_t c_bytes = c_elems * (out_f32 ? sizeof(float) : sizeof(uint16_t));
    EXPECT_OK(dev.alloc_device(c_bytes, &d_c));

    EXPECT_OK(dev.compute_stream().upload_sync(h_a_fp8.data(), d_a.view(), d_a.size()));
    EXPECT_OK(dev.compute_stream().upload_sync(h_b_fp8.data(), d_b.view(), d_b.size()));
    EXPECT_OK(dev.compute_stream().upload_sync(h_sa.data(), d_sa.view(), d_sa.size()));
    EXPECT_OK(dev.compute_stream().upload_sync(h_sb.data(), d_sb.view(), d_sb.size()));
    EXPECT_OK(dev.compute_stream().memset_async(d_c.view(), 0, c_bytes));

    Status st;
    if (out_f32) {
        st = dev.blaslt().gemm_fp8_to_f32(
            dev.compute_stream(), d_a.view(), d_b.view(), d_sa.view(), d_sb.view(), d_c.view(),
            m, n, k, /*trans_a=*/false, /*trans_b=*/true, 1.0f, 0.0f);
    } else {
        st = dev.blaslt().gemm_fp8_to_bf16(
            dev.compute_stream(), d_a.view(), d_b.view(), d_sa.view(), d_sb.view(), d_c.view(),
            m, n, k, /*trans_a=*/false, /*trans_b=*/true, 1.0f, 0.0f);
    }
    if (out_f32 && per_row_scales && st.code == ErrorCode::Unsupported) {
        std::printf("       FP8->F32  (outer_vec) M=%u N=%u K=%u [SKIP: unsupported by ROCm 10.2 gfx1201 hipBLASLt; use FP8->BF16 outer_vec or FP8->F32 scalar + post-epilogue]\n",
                    m, n, k);
        std::fflush(stdout);
        return true;
    }
    EXPECT_OK(st);

    std::vector<double> h_c_got(c_elems);
    if (out_f32) {
        std::vector<float> h_out(c_elems);
        EXPECT_OK(dev.compute_stream().download_sync(d_c.view(), h_out.data(), c_bytes));
        for (size_t i = 0; i < c_elems; ++i) h_c_got[i] = static_cast<double>(h_out[i]);
    } else {
        std::vector<uint16_t> h_out(c_elems);
        EXPECT_OK(dev.compute_stream().download_sync(d_c.view(), h_out.data(), c_bytes));
        for (size_t i = 0; i < c_elems; ++i) h_c_got[i] = static_cast<double>(bf16_to_f32(h_out[i]));
    }

    const double rel_l2 = compute_rel_l2(h_c_got, h_c_ref);
    std::printf("       FP8->%s (%s) M=%u N=%u K=%u rel_l2=%.6e\n",
                out_f32 ? "F32 " : "BF16", per_row_scales ? "outer_vec" : "scalar   ",
                m, n, k, rel_l2);
    std::fflush(stdout);
    EXPECT_TRUE(rel_l2 < 5e-3);
    return true;
}

bool test_blaslt_gemms(HipDevice& dev) {
    std::cout << "[RUN ] test_blaslt_gemms\n";

    // BF16 -> BF16 (trans_b=true standard [out, in], trans_b=false, trans_a=true, alpha/beta)
    EXPECT_TRUE(run_bf16_gemm_case(dev, 37, 128, 256, false, true,  false, 1.0f, 0.0f, 101));
    EXPECT_TRUE(run_bf16_gemm_case(dev, 29,  96, 192, false, false, false, 1.0f, 0.0f, 102));
    EXPECT_TRUE(run_bf16_gemm_case(dev, 32,  64, 128, false, true,  false, 1.5f, 0.25f, 103));
    EXPECT_TRUE(run_bf16_gemm_case(dev, 24,  64, 128, true,  false, false, 1.0f, 0.0f, 104));
    EXPECT_TRUE(run_bf16_gemm_case(dev, 32,  64, 128, true,  true,  false, 1.0f, 0.0f, 105));

    // BF16 -> F32 (lm_head & router contract: FP32 accumulation + F32 output)
    EXPECT_TRUE(run_bf16_gemm_case(dev, 19, 256, 512, false, true,  true,  1.0f, 0.0f, 201));
    EXPECT_TRUE(run_bf16_gemm_case(dev, 23, 128, 256, false, false, true,  1.0f, 0.0f, 202));

    // Verify deterministic algo cache hit (re-running identical shape does not grow cache)
    const size_t count_before = dev.blaslt().cached_algo_count();
    EXPECT_TRUE(count_before >= 7);
    EXPECT_TRUE(run_bf16_gemm_case(dev, 19, 256, 512, false, true, true, 1.0f, 0.0f, 203));
    EXPECT_TRUE(dev.blaslt().cached_algo_count() == count_before);

    // Strided-batched BF16 -> BF16 (trans_b=true, trans_b=false, and broadcast stride_b=0)
    EXPECT_TRUE(run_strided_batched_case(dev, 6, 24, 64, 128, false, true,  false, 301));
    EXPECT_TRUE(run_strided_batched_case(dev, 5, 16, 48,  96, false, false, false, 302));
    EXPECT_TRUE(run_strided_batched_case(dev, 4, 16, 64, 128, false, true,  true,  303));

    // FP8 E4M3FN -> BF16 & F32 (scalar scale and per-row outer-vector scale)
    EXPECT_TRUE(run_fp8_gemm_case(dev, 64, 128, 256, false, false, 401));
    EXPECT_TRUE(run_fp8_gemm_case(dev, 64, 128, 256, true,  false, 402));
    EXPECT_TRUE(run_fp8_gemm_case(dev, 64, 128, 256, false, true,  403));
    EXPECT_TRUE(run_fp8_gemm_case(dev, 64, 128, 256, true,  true,  404));

    std::cout << "       cached_algo_count=" << dev.blaslt().cached_algo_count() << "\n";
    std::cout << "[PASS] test_blaslt_gemms\n";
    return true;
}

// ============================================================================
// Test 6: HIP Graph Capture & Replay with Fixed-Address StepParams H2D Update
// ============================================================================
bool test_hip_graph_capture_and_replay(HipDevice& dev) {
    std::cout << "[RUN ] test_hip_graph_capture_and_replay\n";

    // Fixed-address device buffers (never re-allocated across replays)
    DeviceBuffer d_step_params, d_step_out;
    EXPECT_OK(dev.alloc_device(sizeof(StepParams), &d_step_params));
    EXPECT_OK(dev.alloc_device(sizeof(StepParams), &d_step_out));

    PinnedBuffer p_step_in, p_step_out;
    EXPECT_OK(dev.alloc_pinned(sizeof(StepParams), &p_step_in));
    EXPECT_OK(dev.alloc_pinned(sizeof(StepParams), &p_step_out));

    // Small GEMM also captured inside the graph (pre-warmed so algo selection is cached beforehand)
    constexpr uint32_t M = 16, N = 32, K = 64;
    DeviceBuffer d_a, d_b, d_c;
    EXPECT_OK(dev.alloc_device(static_cast<uint64_t>(M) * K * sizeof(uint16_t), &d_a));
    EXPECT_OK(dev.alloc_device(static_cast<uint64_t>(N) * K * sizeof(uint16_t), &d_b));
    EXPECT_OK(dev.alloc_device(static_cast<uint64_t>(M) * N * sizeof(float), &d_c));

    PinnedBuffer p_a, p_b, p_c;
    EXPECT_OK(dev.alloc_pinned(d_a.size(), &p_a));
    EXPECT_OK(dev.alloc_pinned(d_b.size(), &p_b));
    EXPECT_OK(dev.alloc_pinned(d_c.size(), &p_c));

    auto fill_mat = [](uint16_t* dst, size_t n_elems, float base) {
        for (size_t i = 0; i < n_elems; ++i) {
            float v = base + 0.01f * static_cast<float>(static_cast<int>(i % 19) - 9);
            dst[i] = f32_to_bf16(v);
        }
    };
    fill_mat(p_a.view().as<uint16_t>(), M * K, 0.25f);
    fill_mat(p_b.view().as<uint16_t>(), N * K, 0.50f);

    auto& stream = dev.compute_stream();
    EXPECT_OK(stream.upload_async(p_a.view(), d_a.view(), d_a.size()));
    EXPECT_OK(stream.upload_async(p_b.view(), d_b.view(), d_b.size()));

    // Pre-warm hipBLASLt heuristic before capture so graph capture sees zero host setup work.
    EXPECT_OK(dev.blaslt().gemm_bf16_to_f32(
        stream, d_a.view(), d_b.view(), d_c.view(), M, N, K, false, true, 1.0f, 0.0f));
    EXPECT_OK(stream.synchronize());

    // Capture graph into HipGraphCache
    auto cache = HipGraphCache::create();
    HipGraphKey key{};
    key.mode = GraphMode::Decode;
    key.num_rows = 1;
    key.split_k_bucket = 1;
    key.temp_zero = 1;

    EXPECT_TRUE(cache->find(key) == nullptr);
    EXPECT_TRUE(cache->misses() == 1 && cache->hits() == 0);

    EXPECT_TRUE(!stream.is_capturing());
    EXPECT_OK(stream.begin_capture());
    EXPECT_TRUE(stream.is_capturing());

    EXPECT_OK(stream.copy_d2d_async(d_step_params.view(), d_step_out.view(), sizeof(StepParams)));
    EXPECT_OK(dev.blaslt().gemm_bf16_to_f32(
        stream, d_a.view(), d_b.view(), d_c.view(), M, N, K, false, true, 1.0f, 0.0f));

    std::unique_ptr<HipGraphExec> exec;
    EXPECT_OK(stream.end_capture(&exec));
    EXPECT_TRUE(!stream.is_capturing());
    EXPECT_TRUE(exec != nullptr && exec->valid());
    EXPECT_TRUE(exec->node_count() >= 2);
    std::cout << "       Captured HipGraph node_count=" << exec->node_count() << "\n";

    const HipGraphExec* inserted = cache->insert(key, std::move(exec));
    EXPECT_TRUE(inserted != nullptr && cache->size() == 1);

    // Helper to replay with fresh StepParams + fresh A matrix without re-capturing
    auto verify_replay = [&](uint32_t pos0, uint32_t seq_len, uint64_t seed,
                             int32_t tok0, float a_base) -> bool {
        const HipGraphExec* cached = cache->find(key);
        EXPECT_TRUE(cached != nullptr && cached == inserted);

        StepParams sp{};
        std::memset(&sp, 0, sizeof(sp));
        sp.pos0 = pos0;
        sp.seq_len = seq_len;
        sp.num_rows = 1;
        sp.draft_k = 0;
        sp.rng_seed = seed;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.flags = kStepFlagExactRows;
        sp.seq_id = 7;
        sp.step_index = pos0;
        sp.token_ids[0] = tok0;
        sp.draft_ids[0] = tok0 + 1;
        std::memcpy(p_step_in.host_ptr(), &sp, sizeof(StepParams));
        std::memset(p_step_out.host_ptr(), 0, sizeof(StepParams));

        fill_mat(p_a.view().as<uint16_t>(), M * K, a_base);

        // Update fixed-address StepParams + input tensor via async H2D BEFORE graph launch!
        EXPECT_OK(stream.upload_async(p_step_in.view(), d_step_params.view(), sizeof(StepParams)));
        EXPECT_OK(stream.upload_async(p_a.view(), d_a.view(), d_a.size()));
        EXPECT_OK(stream.launch_graph(*cached));
        EXPECT_OK(stream.download_async(d_step_out.view(), p_step_out.view(), sizeof(StepParams)));
        EXPECT_OK(stream.download_async(d_c.view(), p_c.view(), d_c.size()));
        EXPECT_OK(stream.synchronize());

        // Bit-exact StepParams check
        EXPECT_TRUE(std::memcmp(p_step_in.host_ptr(), p_step_out.host_ptr(), sizeof(StepParams)) == 0);

        // Check GEMM result reflects updated A matrix
        std::vector<double> a_ref(M * K), b_ref(N * K), c_ref(M * N, 0.0), c_got(M * N);
        const auto* a_u16 = p_a.view().as<uint16_t>();
        const auto* b_u16 = p_b.view().as<uint16_t>();
        const auto* c_f32 = p_c.view().as<float>();
        for (size_t i = 0; i < a_ref.size(); ++i) a_ref[i] = bf16_to_f32(a_u16[i]);
        for (size_t i = 0; i < b_ref.size(); ++i) b_ref[i] = bf16_to_f32(b_u16[i]);
        cpu_gemm_fp64(a_ref, b_ref, c_ref, M, N, K, false, true, 1.0, 0.0);
        for (size_t i = 0; i < c_got.size(); ++i) c_got[i] = c_f32[i];
        EXPECT_TRUE(compute_rel_l2(c_got, c_ref) < 1e-4);
        return true;
    };

    EXPECT_TRUE(verify_replay(17, 18, 0x1122334455667788ULL, 42, 0.25f));
    EXPECT_TRUE(verify_replay(4096, 4097, 0xCAFEBABEDEADBEEFULL, 199999, -0.75f));

    EXPECT_TRUE(cache->hits() == 2 && cache->misses() == 1);
    EXPECT_TRUE(cache->erase(key));
    EXPECT_TRUE(!cache->erase(key));
    EXPECT_TRUE(cache->size() == 0);
    cache->clear();

    std::cout << "[PASS] test_hip_graph_capture_and_replay\n";
    return true;
}

#endif // MAGNETO_ENABLE_HIP

} // namespace

int main() {
    if (!test_cpu_contracts()) {
        return 1;
    }

    constexpr uint64_t kTestPinnedCap = 128ULL << 20; // 128 MiB
    std::unique_ptr<HipDevice> dev;
    Status st = HipDevice::create(0, kTestPinnedCap, &dev);

#ifndef MAGNETO_ENABLE_HIP
    if (st.code != ErrorCode::Unsupported) {
        std::cerr << "[FAIL] Expected ErrorCode::Unsupported when MAGNETO_ENABLE_HIP=0, got "
                  << static_cast<int32_t>(st.code) << "\n";
        return 1;
    }
    std::unique_ptr<PinnedPool> pool;
    if (PinnedPool::create(kTestPinnedCap, &pool).code != ErrorCode::Unsupported) {
        std::cerr << "[FAIL] Expected PinnedPool::create Unsupported when MAGNETO_ENABLE_HIP=0\n";
        return 1;
    }
    std::unique_ptr<HipEvent> ev;
    if (HipEvent::create(false, &ev).code != ErrorCode::Unsupported) {
        std::cerr << "[FAIL] Expected HipEvent::create Unsupported when MAGNETO_ENABLE_HIP=0\n";
        return 1;
    }
    if (HipEvent::create_on_device(0, false, &ev).code != ErrorCode::Unsupported) {
        std::cerr << "[FAIL] Expected HipEvent::create_on_device Unsupported when MAGNETO_ENABLE_HIP=0\n";
        return 1;
    }
    std::cout << "[PASS] test_hip_runtime (CPU-only fallback: Unsupported verified)\n";
    return 0;
#else
    if (!st.ok() || !dev) {
        // No usable GPU in this environment (no /dev/kfd, zero devices, driver failure): skip cleanly.
        if (st.code == ErrorCode::BackendError || st.code == ErrorCode::InvalidArgument ||
            st.code == ErrorCode::Unsupported) {
            std::cout << "[SKIP] test_hip_runtime: no usable HIP device (code="
                      << static_cast<int32_t>(st.code) << " msg=\"" << st.message << "\")\n";
            return 0;
        }
        std::cerr << "[FAIL] HipDevice::create(0) failed: code="
                  << static_cast<int32_t>(st.code) << " msg=\"" << st.message << "\"\n";
        return 1;
    }

    bool ok = true;
    ok &= test_device_caps_and_mem_info(*dev, kTestPinnedCap);
    ok &= test_device_buffer_and_arena(*dev);
    ok &= test_pinned_pool_cap();
    ok &= test_streams_transfers_and_events(*dev);
    ok &= test_blaslt_gemms(*dev);
    ok &= test_hip_graph_capture_and_replay(*dev);

    Status sync_st = dev->synchronize_device();
    if (!sync_st.ok()) {
        std::cerr << "[FAIL] synchronize_device failed: " << sync_st.message << "\n";
        ok = false;
    }

    if (!ok || g_failures > 0) {
        std::cerr << "=== test_hip_runtime FAILED (" << g_failures << " failures) ===\n";
        return 1;
    }
    std::cout << "=== test_hip_runtime PASSED ===\n";
    return 0;
#endif
}
