#pragma once

// core/cache/blake3.hpp — BLAKE3 (256-bit) & hex shim over public `armature/hash.hpp` and `armature/cache.hpp`.
//
// The RFC/spec-exact BLAKE3 core, the strided-16K SSD payload checksum (first 256 B of every 16 KiB page + tail)
// and the hex helpers all live in armature's public headers; magneto re-exports them under `magneto::cache` so
// `cache_internal.hpp`, `Qwen4PrefixCache`, `NemoChonkPrefixCache`, and `Qwen4Engine` stay clean.
//
// `compute_leaf_tail_hash` forwards to `armature::cache::hash_leaf_entry`, which is the key under which
// `armature::cache::RadixPrefixTree` indexes leaves and under which `armature::cache::SsdStore` names `.idt` files.

#include "magneto/kv_cache.hpp"

#include "armature/cache.hpp"
#include "armature/hash.hpp"

#include <span>
#include <string>
#include <string_view>

namespace magneto::cache {

using Blake3Hasher = armature::hash::Blake3Hasher;

inline Hash256 blake3_hash(const void* data, size_t len) noexcept {
    return armature::hash::blake3_256(data, len);
}

inline Hash256 blake3_ssd_payload_checksum(const void* data, uint64_t len) noexcept {
    return armature::cache::ssd_payload_checksum(data, len, armature::cache::SsdChecksumMode::Strided16K);
}

inline std::string hash_to_hex(const Hash256& h) {
    return armature::hash::to_hex_lower(h);
}

inline bool hex_to_hash(std::string_view hex, Hash256* out) noexcept {
    if (out == nullptr) return false;
    return armature::hash::from_hex(hex, std::span<uint8_t>(out->data(), out->size()));
}

inline Hash256 compute_page_prefix_hash(const Hash256& parent_hash,
                                        const int32_t* page_tokens,
                                        uint32_t count) noexcept {
    return armature::cache::hash_prefix_page(parent_hash, page_tokens, count);
}

inline Hash256 compute_leaf_tail_hash(const int32_t* token_ids,
                                      uint32_t prompt_len,
                                      const Hash256& build_fp) noexcept {
    return armature::cache::hash_leaf_entry(build_fp, token_ids, prompt_len);
}

} // namespace magneto::cache
