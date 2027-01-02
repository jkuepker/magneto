#pragma once

// models/qwen4/src/qwen4_prefix_cache.hpp — Hybrid Recurrent-State Prefix Cache for Qwen4 (Slice 4B).
//
// PURE C++20 (ZERO <hip/...> headers): caches exact prefill boundary checkpoints in an L1 host-RAM
// LRU tier plus an optional L2 Linux `O_DIRECT | O_CLOEXEC` NVMe SSD tier (buffered fallback if rejected).
//
// Cached checkpoint at exact length `N` (equal to `pool.seq_len(slot)` at capture time) stores:
//   - Per-rank `Qwen4StatePool` state (`gdn_state`, `gdn_conv`, `ple_conv`, `pages` KV pages, QSA groups/pending)
//   - `PleContext` (`prev1`, `prev2`)
//   - Optional per-rank MTP pending hidden row (+ `valid` / `consumed` / `pending_pos`)
//   - Optional rank-0 DFlash2 KV ring rows (`[0, min(N, kKvRingCap))`)
//
// Keying invariant:
//   `prefix_hash = BLAKE3(build_fp || le32(N) || tokens[0..N))`
//   Lookup strictly requires `0 < N < prompt_tokens.size()` so >= 1 suffix token executes through `forward_tokens`
//   with `want_logits = true`. Every GPU <-> host copy streams through pre-allocated `PinnedBuffer` staging
//   via `HipDevice::alloc_pinned` (zero runtime allocations, zero `host_ptr` derefs on device buffers).

#include "magneto/hip_ctx.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"

#include "qwen4/ple_host.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace magneto::qwen4 {

class Qwen4StatePool;
class Qwen4MtpDrafter;
class Qwen4DFlashDrafter;

inline constexpr char     kQ4PrefixMagic[4]   = {'Q', '4', 'P', 'C'};
inline constexpr uint32_t kQ4PrefixFormatVer  = 1u;
inline constexpr uint8_t  kQ4PrefixFlagQsa    = 1u << 0;
inline constexpr uint8_t  kQ4PrefixFlagMtp    = 1u << 1;
inline constexpr uint8_t  kQ4PrefixFlagDFlash = 1u << 2;
inline constexpr uint32_t kQ4DefaultMinCacheTokens = 512u;

// Parses a `MAGNETO_Q4_MIN_CACHE_TOKENS` value: null / empty / invalid -> 512; "0" disables the short-chat guard.
inline uint32_t q4_parse_min_cache_tokens(const char* raw) noexcept {
    if (raw == nullptr) return kQ4DefaultMinCacheTokens;
    while (*raw == ' ' || *raw == '\t') ++raw;
    if (*raw < '0' || *raw > '9') return kQ4DefaultMinCacheTokens;
    uint64_t v = 0;
    for (; *raw >= '0' && *raw <= '9'; ++raw) {
        v = v * 10u + uint64_t(*raw - '0');
        if (v > UINT32_MAX) return kQ4DefaultMinCacheTokens;
    }
    while (*raw == ' ' || *raw == '\t') ++raw;
    return *raw == '\0' ? uint32_t(v) : kQ4DefaultMinCacheTokens;
}

// True when an unpinned snapshot of `token_count` tokens is too short to be worth storing. Pinned snapshots (and keys
// already pinned, which the caller folds into `pinned`) are never skipped.
inline bool q4_skip_short_snapshot(size_t token_count, uint32_t min_unpinned_tokens, bool pinned) noexcept {
    return !pinned && min_unpinned_tokens > 0u && token_count < min_unpinned_tokens;
}

#pragma pack(push, 1)
// On-disk 16 KiB-aligned header for persistent L2 Qwen4 prefix checkpoints (`<ssd_dir>/<build_fp>/<hex>.q4pc`).
struct Q4PrefixSsdHeader {
    char     magic[4];
    uint32_t format_version;
    uint32_t token_count;
    uint32_t tp;
    uint8_t  flags;
    uint8_t  mtp_pending_valid;
    uint8_t  mtp_consumed;
    uint8_t  pinned;
    uint32_t mtp_pending_pos;
    uint32_t dflash_rows;
    int64_t  ple_prev[2];
    uint64_t rank_state_bytes;
    uint64_t mtp_rank_bytes;
    uint64_t dflash_bytes;
    uint64_t payload_bytes;
    uint8_t  build_fp[32];
    uint8_t  prefix_hash[32];
    uint8_t  payload_checksum[32];
    uint8_t  padding[kSsdFileAlign - (4 + 4 + 4 + 4 + 1 + 1 + 1 + 1 + 4 + 4 + 16 + 8 * 4 + 32 * 3)];
};
#pragma pack(pop)
static_assert(sizeof(Q4PrefixSsdHeader) == kSsdFileAlign, "Q4PrefixSsdHeader must be exactly 16384 B");

// `n` rounded up to 16 KiB, or nullopt when the result does not fit in 64 bits.
constexpr std::optional<uint64_t> q4_align_up_16k(uint64_t n) noexcept {
    if (n > UINT64_MAX - (kSsdFileAlign - 1u)) return std::nullopt;
    return (n + kSsdFileAlign - 1u) & ~(kSsdFileAlign - 1u);
}

// Size of a `.q4pc` file (header + padded payload), or nullopt when it does not fit in 64 bits.
constexpr std::optional<uint64_t> q4_ssd_file_bytes(uint64_t payload_bytes) noexcept {
    if (payload_bytes > UINT64_MAX - kSsdFileAlign) return std::nullopt;
    return q4_align_up_16k(kSsdFileAlign + payload_bytes);
}

// Validates an untrusted on-disk header. On Ok, `payload_bytes` is backed by the file (`actual_file_bytes` from fstat) and
// the file fits `max_file_bytes`. The caller still compares `prefix_hash` with the key it wants.
inline Status q4_check_ssd_header(const Q4PrefixSsdHeader& h, const Hash256& build_fp, uint32_t tp,
                                  uint64_t actual_file_bytes, uint64_t max_file_bytes) {
    if (std::memcmp(h.magic, kQ4PrefixMagic, 4) != 0 || h.format_version != kQ4PrefixFormatVer || h.tp != tp ||
        h.token_count == 0u || std::memcmp(h.build_fp, build_fp.data(), 32) != 0) {
        return Status::Err(ErrorCode::FormatError, "qwen4_prefix_cache: header mismatch");
    }
    const std::optional<uint64_t> want = q4_ssd_file_bytes(h.payload_bytes);
    if (!want || *want != actual_file_bytes) {
        return Status::Err(ErrorCode::FormatError, "qwen4_prefix_cache: payload_bytes does not match the file size");
    }
    if (actual_file_bytes > max_file_bytes) {
        return Status::Err(ErrorCode::FormatError, "qwen4_prefix_cache: file exceeds ssd_max_bytes");
    }
    return Status::Ok();
}

struct Q4PrefixCacheConfig {
    uint64_t    ram_max_bytes       = 8ULL << 30;
    std::string ssd_dir;
    uint64_t    ssd_max_bytes       = 64ULL << 30;
    uint64_t    stage_bytes         = 8ULL << 20;   // per-rank PinnedBuffer staging (allocated once in create())
    double      max_pinned_fraction = 0.50;         // max share of each tier's budget usable by pinned entries
    Hash256     build_fp{};
    uint32_t    tp                  = 1;
    uint32_t    min_unpinned_tokens = 0;            // > 0: skip unpinned captures shorter than this (pinned unaffected)
};

struct Q4PrefixMatch {
    uint32_t matched_tokens   = 0;
    bool     from_ram         = false;
    bool     from_ssd         = false;
    bool     pinned           = false;
    bool     has_mtp_state    = false;
    bool     has_dflash_state = false;
    uint64_t ssd_bytes        = 0;
    double   ssd_secs         = 0.0;
};

// Raw serialized entry metadata + payload (used both internally and for deterministic CPU unit tests).
struct Q4PrefixPayload {
    uint32_t             token_count      = 0;
    uint32_t             tp               = 1;
    uint8_t              flags            = 0;
    PleContext           ple{};
    bool                 mtp_pending_valid = false;
    bool                 mtp_consumed      = false;
    uint32_t             mtp_pending_pos   = 0;
    uint32_t             dflash_rows       = 0;
    uint64_t             rank_state_bytes  = 0;
    uint64_t             mtp_rank_bytes    = 0;
    uint64_t             dflash_bytes      = 0;
    std::vector<uint8_t> data; // [rank_state_bytes * tp | mtp_rank_bytes * tp (if valid) | dflash_bytes]
};

// Total of the payload sections (see `Q4PrefixPayload::data`), or nullopt on overflow. The section sizes come from the
// on-disk header, which the payload checksum does not cover.
constexpr std::optional<uint64_t> q4_payload_section_bytes(const Q4PrefixPayload& p, uint32_t tp) noexcept {
    uint64_t total = p.dflash_bytes;
    for (const uint64_t per_rank : {p.rank_state_bytes, p.mtp_pending_valid ? p.mtp_rank_bytes : uint64_t{0}}) {
        if (tp != 0u && per_rank > (UINT64_MAX - total) / tp) return std::nullopt;
        total += per_rank * tp;
    }
    return total;
}

class Qwen4PrefixCache {
public:
    ~Qwen4PrefixCache();
    Qwen4PrefixCache(const Qwen4PrefixCache&) = delete;
    Qwen4PrefixCache& operator=(const Qwen4PrefixCache&) = delete;

    // `devices` may be empty for pure-CPU tests; when non-empty its size must equal `cfg.tp`, and one
    // `cfg.stage_bytes` `PinnedBuffer` is pre-allocated on each rank.
    static Status create(const Q4PrefixCacheConfig& cfg, std::span<HipDevice* const> devices,
                         std::unique_ptr<Qwen4PrefixCache>* out);

    static Hash256 compute_key(const Hash256& build_fp, std::span<const int32_t> tokens) noexcept;

    bool ssd_enabled() const noexcept { return ssd_enabled_; }
    const Hash256& build_fp() const noexcept { return cfg_.build_fp; }

    // Fast membership check (true iff exact token sequence `tokens` is indexed in RAM or SSD).
    bool contains(std::span<const int32_t> tokens) const;
    bool is_pinned(std::span<const int32_t> tokens) const;
    bool pin(std::span<const int32_t> tokens);
    // Unpinned captures / puts skipped by the short-chat guard.
    uint64_t short_skips() const noexcept { return short_skips_.load(std::memory_order_relaxed); }

    // Captures live GPU state of `slot` at exact sequence `tokens` (`tokens.size() == pool.seq_len(slot)`).
    Status capture(uint32_t slot, std::span<const int32_t> tokens, const Qwen4StatePool& pool,
                   const Qwen4MtpDrafter* mtp, const Qwen4DFlashDrafter* dflash, bool pinned = false);

    // Finds the longest strict cached prefix `0 < N < prompt_tokens.size()` and restores it into `slot`.
    Status lookup_and_restore(uint32_t slot, std::span<const int32_t> prompt_tokens, Qwen4StatePool& pool,
                              Qwen4MtpDrafter* mtp, Qwen4DFlashDrafter* dflash, Q4PrefixMatch* out);

    // Raw CPU-testable tier API (shared index / LRU / O_DIRECT SSD backend).
    Status put_raw(std::span<const int32_t> tokens, Q4PrefixPayload payload, bool pinned = false);
    Status lookup_raw(std::span<const int32_t> prompt_tokens, Q4PrefixPayload* out, Q4PrefixMatch* match);

    uint64_t ram_used_bytes() const noexcept;
    uint64_t ram_pinned_bytes() const noexcept;
    uint64_t ssd_used_bytes() const noexcept;
    uint64_t ssd_pinned_bytes() const noexcept;
    uint64_t ssd_reserved_bytes() const noexcept;
    size_t   entry_count() const noexcept;
    uint64_t ssd_direct_opens() const noexcept { return ssd_direct_opens_.load(std::memory_order_relaxed); }
    uint64_t ssd_buffered_opens() const noexcept { return ssd_buffered_opens_.load(std::memory_order_relaxed); }

private:
    struct Entry {
        Hash256                         key{};
        uint32_t                        token_count = 0;
        uint64_t                        payload_bytes = 0;
        bool                            in_ram = false;
        bool                            ram_pinned = false;
        std::list<Hash256>::iterator    ram_lru_it{};
        bool                            in_ssd = false;
        bool                            ssd_pinned = false;
        std::list<Hash256>::iterator    ssd_lru_it{};
        uint64_t                        ssd_file_bytes = 0;
        Q4PrefixPayload                 mem_payload{};
    };

    struct Hash256Hash {
        size_t operator()(const Hash256& h) const noexcept {
            uint64_t a = 0, b = 0;
            std::memcpy(&a, h.data(), 8);
            std::memcpy(&b, h.data() + 8, 8);
            return size_t(a ^ (b * 0x9E3779B97F4A7C15ULL));
        }
    };

    explicit Qwen4PrefixCache(const Q4PrefixCacheConfig& cfg) : cfg_(cfg) {}

    uint64_t ram_pinned_cap() const noexcept;
    uint64_t ssd_pinned_cap() const noexcept;

    // Applies the short-chat guard (and counts the skip).
    bool   skip_short(std::span<const int32_t> tokens, bool pinned);
    Status init_ssd();
    void   scan_existing_ssd_dir();
    Status write_ssd_entry(const Hash256& key, const Q4PrefixPayload& p, bool pinned, uint64_t* out_file_bytes);
    Status read_ssd_entry(const Hash256& key, Q4PrefixPayload* out, bool* out_pinned, uint64_t* out_file_bytes,
                          double* out_secs);
    bool   persist_ssd_pin(const Hash256& key) noexcept;
    void   unlink_ssd_file(const Hash256& key) noexcept;
    std::string ssd_file_path(const Hash256& key) const;

    bool   reserve_ssd_quota_locked(const Hash256& key, uint64_t need_bytes, bool want_pin, bool* out_pin_ssd);
    void   release_ssd_reservation_locked(const Hash256& key, uint64_t reserved_bytes, bool reserved_pin);
    void   evict_ram_pinned_for_locked(uint64_t need_pinned_bytes);
    void   evict_ssd_pinned_for_locked(uint64_t need_pinned_bytes);

    void   insert_entry_locked(const Hash256& key, Q4PrefixPayload payload, uint64_t ssd_file_bytes, bool stored_ssd,
                               bool pinned, bool pin_ssd_hint);
    void   drop_ram_locked(Entry& e);
    void   drop_ssd_locked(Entry& e, bool unlink);
    void   touch_ram_locked(Entry& e);
    void   touch_ssd_locked(Entry& e);
    void   evict_ram_for_locked(uint64_t need_bytes, bool pin_ram);
    void   evict_ssd_for_locked(uint64_t need_bytes, bool pin_ssd);
    void   erase_if_orphaned_locked(std::unordered_map<Hash256, Entry, Hash256Hash>::iterator it);

    int    open_direct_or_fallback(const char* path, int base_flags, uint32_t mode, bool* used_direct) noexcept;

    Q4PrefixCacheConfig cfg_;
    std::vector<PinnedBuffer> stage_;
    bool                      ssd_enabled_ = false;
    [[maybe_unused]] std::atomic<bool> force_buffered_io_{false}; // only read where O_DIRECT exists
    std::string               ssd_bucket_dir_;

    mutable std::mutex                                              mu_;
    std::unordered_map<Hash256, Entry, Hash256Hash>                 entries_;
    std::unordered_set<Hash256, Hash256Hash>                        ssd_inflight_keys_;
    std::list<Hash256>                                              ram_lru_;
    std::list<Hash256>                                              ssd_lru_;
    std::map<uint32_t, uint32_t, std::greater<uint32_t>>            len_counts_;
    uint64_t                                                        ram_used_bytes_            = 0;
    uint64_t                                                        ram_pinned_bytes_          = 0;
    uint64_t                                                        ssd_used_bytes_            = 0;
    uint64_t                                                        ssd_pinned_bytes_          = 0;
    uint64_t                                                        ssd_reserved_bytes_        = 0;
    uint64_t                                                        ssd_reserved_pinned_bytes_ = 0;
    std::atomic<uint64_t>                                           ssd_direct_opens_{0};
    std::atomic<uint64_t>                                           ssd_buffered_opens_{0};
    std::atomic<uint64_t>                                           tmp_seq_{0};
    std::atomic<uint64_t>                                           short_skips_{0};
};

} // namespace magneto::qwen4
