#pragma once

// apps/magneto_golden_prompts.hpp — reads the prompt token IDs of a golden `.safetensors` bundle for `magneto-bench`.
// Pure C++20. The file is untrusted: `SafetensorsIndex` does the strict per-tensor JSON parsing (unsigned offsets, ordered,
// inside the file, matching shape x dtype); this header adds the dtype, size and value checks.

#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace magneto::bench {

inline constexpr uint64_t kMaxGoldenPromptBytes = 64ULL << 20; // per tensor; 8M I64 tokens

// Reads `ids_0`, `ids_1`, ... (I32 or I64), or the single `tokens` tensor of the qwen4-tiny layout.
// `*out` is only modified on success.
inline Status read_golden_prompt_ids(const std::string& path, std::vector<std::vector<int32_t>>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "read_golden_prompt_ids: null out");
    SafetensorsIndex idx;
    if (Status st = SafetensorsIndex::load_file_header(path, &idx); !st.ok()) return st;

    const auto fail = [&path](const SafetensorsTensorInfo& t, const char* what) {
        return Status::Err(ErrorCode::FormatError, "golden '" + path + "', tensor '" + t.name + "': " + what);
    };

    std::vector<std::vector<int32_t>> prompts;
    for (size_t i = 0;; ++i) {
        const SafetensorsTensorInfo* t    = idx.find("ids_" + std::to_string(i));
        const bool                   tiny = (i == 0 && t == nullptr);
        if (tiny) t = idx.find("tokens");
        if (t == nullptr) break;

        const uint64_t nbytes = t->nbytes();
        if (nbytes > kMaxGoldenPromptBytes) return fail(*t, "larger than the 64 MiB prompt limit");
        std::vector<int32_t> ids;
        if (t->dtype == SafetensorsDType::I32) {
            ids.resize(static_cast<size_t>(nbytes / sizeof(int32_t)));
            if (Status st = idx.pread_tensor(*t, ids.data(), nbytes); !st.ok()) return st;
        } else if (t->dtype == SafetensorsDType::I64) {
            std::vector<int64_t> raw(static_cast<size_t>(nbytes / sizeof(int64_t)));
            if (Status st = idx.pread_tensor(*t, raw.data(), nbytes); !st.ok()) return st;
            ids.reserve(raw.size());
            for (const int64_t v : raw) {
                if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
                    return fail(*t, "token ID does not fit in 32 bits");
                }
                ids.push_back(static_cast<int32_t>(v));
            }
        } else {
            return fail(*t, "dtype must be I32 or I64");
        }
        prompts.push_back(std::move(ids));
        if (tiny) break;
    }
    if (prompts.empty()) {
        return Status::Err(ErrorCode::FormatError, "golden '" + path + "': no ids_0.. or tokens tensor");
    }
    *out = std::move(prompts);
    return Status::Ok();
}

} // namespace magneto::bench
