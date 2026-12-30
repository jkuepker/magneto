// core/kernels/host_stubs/exl3_compact_stubs.cpp
// HIP-off (`MAGNETO_ENABLE_HIP=OFF`) stand-ins for the compact-verify-MoE symbols of `exl3_w4a8_wmma.hip`.
// The planner, flag latch and override in `exl3_compact_plan.hpp` are pure C++ and need no stub.

#include "../exl3_w4a8_launchers.hpp"

#include <cstdio>
#include <cstdlib>

namespace magneto::kernels {

uint64_t exl3_w4a8_moe_compact_launch_count_for_test() noexcept {
    std::fprintf(stderr, "kernels::exl3_w4a8_moe_compact_launch_count_for_test: built without MAGNETO_ENABLE_HIP\n");
    std::abort();
}

} // namespace magneto::kernels
