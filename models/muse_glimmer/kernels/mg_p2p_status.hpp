#pragma once

// models/muse_glimmer/kernels/mg_p2p_status.hpp — turns a P2P AllReduce error word into a Status. Pure C++20 (no HIP).

#include "p2p_allreduce.hpp"

#include "magneto/types.hpp"

#include <cstdint>
#include <string>

namespace magneto::muse_glimmer {

// `err` is the word returned by `k_p2p::p2p_allreduce_read_error` (0 = healthy).
inline Status mg_p2p_error_status(const char* channel, uint32_t rank, uint32_t err) {
    if (err == 0u) return Status::Ok();
    const bool timeout = (err & k_p2p::kP2PErrSpinTimeout) != 0u;
    return Status::Err(ErrorCode::BackendError, std::string("mg_graph: P2P AllReduce ") +
                                                    (timeout ? "spin timeout" : "error") + " on channel '" + channel +
                                                    "', rank " + std::to_string(rank) + " (error word " +
                                                    std::to_string(err) + ")");
}

} // namespace magneto::muse_glimmer
