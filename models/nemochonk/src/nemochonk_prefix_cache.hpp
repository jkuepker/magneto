#pragma once

// models/nemochonk/src/nemochonk_prefix_cache.hpp — Hybrid GDP + DSA prefix cache for NemoChonk.
//
// PURE C++20 (zero HIP headers): exact prefix checkpoints in an L1 host-RAM LRU tier plus an optional L2
// `O_DIRECT | O_CLOEXEC` NVMe SSD tier (buffered fallback if rejected). One entry is the canonical payload of
// `NemoChonkStatePool::export_slot_prefix` for the exact token sequence `tokens[0..N)`: per-rank GDP records plus one
// copy of the replicated DSA paged KV (MTP layer included).
//
// Keying: `BLAKE3(build_fp || le32(N) || tokens[0..N))`. Lookup requires `0 < N < prompt_tokens.size()`, so at least
// one suffix token always runs through `forward()` and produces the logits.
//
// `mtp_rows` = number of leading rows of the MTP layer's KV that are safe to export (filled, or zeroed on an earlier
// restore; rows >= `mtp_rows` are stored as zeros so foreign slot data is never persisted). It only affects draft
// quality, never output tokens. An entry is replaced by a later capture of the same key with a larger `mtp_rows`.
//
// Thread-safety: none (driven by the single engine worker / GPU lock).

#include "nemochonk_state.hpp"

#include "magneto/hip_ctx.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace magneto::nemochonk {

inline constexpr char     kNcPrefixMagic[4]          = {'N', 'C', 'P', 'C'};
inline constexpr uint32_t kNcPrefixFormatVer         = 1u;
inline constexpr uint32_t kNcDefaultMinCacheTokens   = 512u;

// Reads `MAGNETO_NC_MIN_CACHE_TOKENS` (or `env_override` when non-null). Default 512; "0" disables the short-chat
// unpinned snapshot guard; invalid strings fall back to 512.
uint32_t nc_min_cache_tokens_from_env(const char* env_override = nullptr) noexcept;

#pragma pack(push, 1)
// On-disk 16 KiB header of `<ssd_dir>/<build_fp hex>/<key hex>.ncpc`; the payload follows, padded to 16 KiB.
struct NcPrefixSsdHeader {
    char     magic[4];
    uint32_t format_version;
    uint32_t token_count;
    uint32_t tp;
    uint8_t  kv_fp8;
    uint8_t  pinned;
    uint8_t  reserved[2];
    uint32_t mtp_rows;
    uint64_t payload_bytes;
    uint8_t  build_fp[32];
    uint8_t  prefix_hash[32];
    uint8_t  payload_checksum[32];  // strided 16 KiB BLAKE3 (same convention as the other SSD caches)
    uint8_t  padding[kSsdFileAlign - (4 + 4 + 4 + 4 + 1 + 3 + 4 + 8 + 32 * 3)];
};
#pragma pack(pop)
static_assert(sizeof(NcPrefixSsdHeader) == kSsdFileAlign, "NcPrefixSsdHeader must be exactly 16384 B");

struct NcPrefixCacheConfig {
    uint64_t    ram_max_bytes       = 8ULL << 30;
    std::string ssd_dir;                           // empty = RAM only
    uint64_t    ssd_max_bytes       = 64ULL << 30;
    uint64_t    stage_bytes         = 8ULL << 20;  // per-rank PinnedBuffer, allocated once in create()
    double      max_pinned_fraction = 0.50;        // max share of each tier's budget usable by pinned entries
    Hash256     build_fp{};
    uint32_t    tp                  = 1;
    bool        kv_fp8              = false;
    uint32_t    mtp_layer           = UINT32_MAX;  // DSA layer index of the MTP KV (UINT32_MAX = no MTP)
    uint32_t    min_unpinned_tokens = 0;           // > 0: skip unpinned captures shorter than this (pinned unaffected)
};

struct NcPrefixMatch {
    uint32_t matched_tokens = 0;
    uint32_t mtp_rows       = 0;
    bool     from_ram       = false;
    bool     from_ssd       = false;
    bool     pinned         = false;
    uint64_t ssd_bytes      = 0;
    double   ssd_secs       = 0.0;
};

struct NcPrefixCacheStats {
    uint64_t ram_hits         = 0;
    uint64_t ssd_hits         = 0;
    uint64_t misses           = 0;
    uint64_t ram_bytes        = 0;
    uint64_t ssd_bytes        = 0;
    uint64_t ssd_reads        = 0;   // entry reads attempted (including rejected ones)
    uint64_t ssd_writes       = 0;   // entry files written
    uint64_t ram_pinned_bytes = 0;
    uint64_t ssd_pinned_bytes = 0;
    uint64_t short_skips      = 0;   // unpinned captures skipped because token_count < min_unpinned_tokens
};

class NemoChonkPrefixCache {
public:
    NemoChonkPrefixCache(const NemoChonkPrefixCache&)            = delete;
    NemoChonkPrefixCache& operator=(const NemoChonkPrefixCache&) = delete;

    // `devices.size()` must equal `cfg.tp`; one staging PinnedBuffer is allocated on each.
    static Status create(const NcPrefixCacheConfig& cfg, std::span<HipDevice* const> devices,
                         std::unique_ptr<NemoChonkPrefixCache>* out);

    // Pure-CPU factory (no GPU devices / PinnedBuffers) for unit testing RAM/SSD LRU and pinning logic.
    static Status create_cpu_for_test(const NcPrefixCacheConfig& cfg, std::unique_ptr<NemoChonkPrefixCache>* out);

    static Hash256 compute_key(const Hash256& build_fp, std::span<const int32_t> tokens) noexcept;

    bool ssd_cache_on() const noexcept { return ssd_on_; }

    // True iff the exact sequence is cached with at least `mtp_rows` MTP rows (nothing to capture).
    bool contains(std::span<const int32_t> tokens, uint32_t mtp_rows = 0) const;
    bool in_ram(std::span<const int32_t> tokens) const;
    bool is_pinned(std::span<const int32_t> tokens) const;
    void pin(std::span<const int32_t> tokens) noexcept;

    // Captures slot state; `tokens` are exactly the pool.seq_len(slot) tokens the state was built from.
    // `pinned = true` protects the entry from normal RAM/SSD LRU eviction while any unpinned entries exist.
    Status capture(uint32_t slot, std::span<const int32_t> tokens, NemoChonkStatePool& pool, uint32_t mtp_rows = 0,
                   bool pinned = false);

    // CPU-only insert/lookup helpers (share exact RAM/SSD insertion, L2->L1 promotion, and eviction logic).
    Status put_raw_for_test(std::span<const int32_t> tokens, std::vector<uint8_t> payload, uint32_t mtp_rows = 0,
                            bool pinned = false);
    Status lookup_raw_for_test(std::span<const int32_t> prompt_tokens, NcPrefixMatch* out,
                               std::vector<uint8_t>* out_payload = nullptr);

    // Restores the longest cached strict prefix of `prompt_tokens` into the (empty) slot. A miss is Ok() with
    // matched_tokens == 0; an error leaves the slot empty.
    Status lookup_and_restore(uint32_t slot, std::span<const int32_t> prompt_tokens, NemoChonkStatePool& pool,
                              NcPrefixMatch* out);

    NcPrefixCacheStats stats() const noexcept { return stats_; }

private:
    using Payload = std::shared_ptr<const std::vector<uint8_t>>;
    struct Entry {
        uint32_t                     token_count = 0;
        uint32_t                     mtp_rows    = 0;
        bool                         ram_pinned  = false;
        bool                         ssd_pinned  = false;
        Payload                      ram;               // null = not in L1
        std::list<Hash256>::iterator ram_it{};
        uint64_t                     ssd_file_bytes = 0;  // 0 = not in L2
        std::list<Hash256>::iterator ssd_it{};
    };
    struct Hash256Hash {
        size_t operator()(const Hash256& h) const noexcept {
            uint64_t a = 0;
            std::memcpy(&a, h.data(), 8);
            return size_t(a);
        }
    };
    using Map = std::unordered_map<Hash256, Entry, Hash256Hash>;

    explicit NemoChonkPrefixCache(const NcPrefixCacheConfig& cfg) : cfg_(cfg) {}

    uint64_t    ram_pinned_cap() const noexcept;
    uint64_t    ssd_pinned_cap() const noexcept;
    bool        should_skip_short(std::span<const int32_t> tokens, bool pinned) const noexcept;
    Status      init_ssd();
    void        scan_ssd_dir();
    std::string ssd_path(const Hash256& key) const;
    int         open_file(const char* path, int flags, uint32_t mode) noexcept;
    bool        header_ok(const NcPrefixSsdHeader& h) const noexcept;
    Status      write_ssd(const Hash256& key, const std::vector<uint8_t>& data, uint32_t n, uint32_t mtp_rows,
                          bool pinned, uint64_t* file_bytes);
    Status      read_ssd(const Hash256& key, uint32_t n, Payload* out, bool* out_pinned, uint64_t* file_bytes);
    bool        persist_ssd_pin(const Hash256& key) noexcept;

    Status      insert_payload(std::span<const int32_t> tokens, Payload data, uint32_t mtp_rows, bool pinned);
    Entry&      entry(const Hash256& key, uint32_t n);
    void   put_ram(const Hash256& key, Entry& e, Payload data, bool pin_ram);
    void   put_ssd(const Hash256& key, Entry& e, uint64_t file_bytes, bool pin_ssd);
    void   drop_ram(Entry& e);
    void   drop_ssd(const Hash256& key, Entry& e, bool unlink);
    void   erase_if_orphaned(Map::iterator it);
    void   evict_ram(uint64_t need, bool pin_ram);
    void   evict_ssd(uint64_t need, bool pin_ssd);

    NcPrefixCacheConfig       cfg_;
    std::vector<PinnedBuffer> stage_;
    bool                      ssd_on_      = false;
    [[maybe_unused]] bool     buffered_io_ = false;   // O_DIRECT rejected by the filesystem (read only where it exists)
    std::string               ssd_dir_;

    Map                                                entries_;
    std::list<Hash256>                                 ram_lru_, ssd_lru_;   // front = most recent
    std::map<uint32_t, uint32_t, std::greater<uint32_t>> len_counts_;
    NcPrefixCacheStats                                 stats_;
};

// Enforces finish-sequence ordering when post-decode prefix capture is enabled:
//   1. mark_inactive (decrement active_ + clear slot visibility) BEFORE terminal SSE delivery so clients
//      polling /metrics or /slots right after [DONE] never observe a stale busy state.
//   2. deliver_terminal (0 ms capture tail latency for the client).
//   3. capture (if want_capture), while the GPU slot is still reserved.
//   4. free_slot.
template <class MarkInactive, class DeliverTerminal, class Capture, class FreeSlot>
inline void nc_finish_seq_with_post_capture(MarkInactive&& mark_inactive, DeliverTerminal&& deliver_terminal,
                                            bool want_capture, Capture&& capture, FreeSlot&& free_slot) {
    mark_inactive();
    deliver_terminal();
    if (want_capture) capture();
    free_slot();
}

} // namespace magneto::nemochonk
