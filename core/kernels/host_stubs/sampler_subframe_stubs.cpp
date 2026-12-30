// core/kernels/host_stubs/sampler_subframe_stubs.cpp
// Link-only stand-ins for SubFrame keyed Gumbel-Max sampler launchers when MAGNETO_ENABLE_HIP is OFF.

#include "../attn_launchers.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void hip_off(const char* symbol) noexcept {
    std::fprintf(stderr, "%s: built without MAGNETO_ENABLE_HIP\n", symbol);
    std::abort();
}
} // namespace

namespace magneto::k_attn {

void hip_launch_sample_keyed_gumbel_max(void* hip_stream, const SamplerLaunchArgs& a);

void hip_launch_sample_keyed_gumbel_max(void* hip_stream, const SamplerLaunchArgs& a) {
    (void)hip_stream;
    (void)a;
    hip_off("k_attn::hip_launch_sample_keyed_gumbel_max");
}

} // namespace magneto::k_attn
