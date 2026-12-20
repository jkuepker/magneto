#pragma once

// core/cache/blake3.hpp — BLAKE3 (256-bit) shim over `armature::cache::detail` (third_party/armature).
//
// The RFC/spec-exact BLAKE3 core, the SSD payload checksum (first 256 B of every 16 KiB page + tail) and the
// hex helpers all live in armature; magneto re-exports them under `magneto::cache` so `cache_internal.hpp`,
// `Qwen4PrefixCache` and `Qwen4Engine` are unchanged.
//
// `compute_leaf_tail_hash` is the one deliberate exception: the prompt-boundary entry hash is the key under which
// `armature::cache::RadixPrefixTree` indexes leaves and under which `armature::cache::SsdStore` names `.idt`
// files, so every producer (`ring_snapshot.cpp`, `kv_pool.cpp`) MUST use `armature::cache::hash_leaf_entry`.
// The re-declaration below lives in `magneto::cache`, so it hides the `using`-imported detail overload for all
// unqualified and `cache::`-qualified callers while keeping their call sites byte-identical.

#include "magneto/kv_cache.hpp"

#include "../../third_party/armature/src/cache/blake3.hpp"

#include "armature/cache.hpp"

namespace magneto::cache {
using namespace armature::cache::detail;

inline Hash256 compute_leaf_tail_hash(const int32_t* token_ids,
                                      uint32_t prompt_len,
                                      const Hash256& build_fp) noexcept {
    return armature::cache::hash_leaf_entry(build_fp, token_ids, prompt_len);
}
} // namespace magneto::cache
