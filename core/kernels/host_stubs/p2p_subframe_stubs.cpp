// core/kernels/host_stubs/p2p_subframe_stubs.cpp
// HIP-off link-only stand-ins for SubFrame-inspired single-flag P2P symbols (MAGNETO_ENABLE_HIP=OFF).

#include "../p2p_allreduce.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void sf_p2p_hip_off(const char* symbol) noexcept {
    std::fprintf(stderr, "%s: built without MAGNETO_ENABLE_HIP\n", symbol);
    std::abort();
}

std::atomic<int>      g_stub_sf_override{-1};
std::atomic<uint64_t> g_stub_sf_launches{0u};
}  // namespace

namespace magneto::k_p2p {

bool p2p_single_flag_enabled() noexcept {
    const int ov = g_stub_sf_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_SINGLE_FLAG");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

void p2p_set_single_flag_override_for_test(int mode) noexcept {
    g_stub_sf_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int p2p_get_single_flag_override_for_test() noexcept {
    return g_stub_sf_override.load(std::memory_order_relaxed);
}

uint64_t p2p_single_flag_launches_for_test() noexcept {
    return g_stub_sf_launches.load(std::memory_order_relaxed);
}

void p2p_reset_single_flag_launches_for_test() noexcept {
    g_stub_sf_launches.store(0u, std::memory_order_relaxed);
}

std::unique_ptr<HipStream> p2p_create_nonblocking_stream(int32_t /*device_id*/) { return nullptr; }

Status p2p_allreduce_alloc_sf_channel(HipDevice&, P2PAllReduceState&) {
    sf_p2p_hip_off("k_p2p::p2p_allreduce_alloc_sf_channel");
}

Status launch_p2p_sf_push_signal(HipStream&, const P2PAllReduceState&, const P2PSingleFlagPushArgs&) {
    sf_p2p_hip_off("k_p2p::launch_p2p_sf_push_signal");
}

Status launch_p2p_sf_wait_reduce(HipStream&, const P2PAllReduceState&, const P2PSingleFlagReduceArgs&) {
    sf_p2p_hip_off("k_p2p::launch_p2p_sf_wait_reduce");
}

Status launch_p2p_sf_wait_unpack(HipStream&, const P2PAllReduceState&, const P2PSingleFlagUnpackArgs&) {
    sf_p2p_hip_off("k_p2p::launch_p2p_sf_wait_unpack");
}

Status launch_p2p_single_flag_allreduce(HipStream&, const P2PAllReduceState&, const P2PAllReduceArgs&) {
    sf_p2p_hip_off("k_p2p::launch_p2p_single_flag_allreduce");
}

Status launch_p2p_single_flag_allreduce_hc_write(HipStream&, const P2PAllReduceState&, const P2PAllReduceHcWriteArgs&) {
    sf_p2p_hip_off("k_p2p::launch_p2p_single_flag_allreduce_hc_write");
}

}  // namespace magneto::k_p2p
