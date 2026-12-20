#pragma once

// core/cache/blake3.hpp — BLAKE3 (256-bit) shim over `armature::cache::detail` (third_party/armature).
//
// The RFC/spec-exact BLAKE3 core, the SSD payload checksum (first 256 B of every 16 KiB page + tail),
// `compute_page_hash` / `compute_leaf_tail_hash` and the hex helpers all live in armature; magneto re-exports
// them under `magneto::cache` so `cache_internal.hpp`, `Qwen4PrefixCache` and `Qwen4Engine` are unchanged.

#include "magneto/kv_cache.hpp"

#include "../../third_party/armature/src/cache/blake3.hpp"

namespace magneto::cache {
using namespace armature::cache::detail;
} // namespace magneto::cache
