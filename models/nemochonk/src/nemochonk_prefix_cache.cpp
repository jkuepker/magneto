// models/nemochonk/src/nemochonk_prefix_cache.cpp — see nemochonk_prefix_cache.hpp. Pure C++20 (zero HIP headers).

#include "nemochonk_prefix_cache.hpp"

#include "blake3.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <system_error>
#include <utility>

namespace magneto::nemochonk {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t align_file(uint64_t n) noexcept { return (n + kSsdFileAlign - 1u) & ~(kSsdFileAlign - 1u); }

uint64_t compute_pinned_cap(uint64_t budget, double frac) noexcept {
    if (!(frac > 0.0)) return 0u;
    if (frac >= 1.0) return budget;
    return std::min<uint64_t>(budget, static_cast<uint64_t>(static_cast<double>(budget) * frac));
}

Status err(ErrorCode c, const std::string& m) { return Status::Err(c, "nemochonk_prefix_cache: " + m); }

struct FreeDeleter {
    void operator()(uint8_t* p) const noexcept { std::free(p); }
};
using AlignedPtr = std::unique_ptr<uint8_t, FreeDeleter>;

// `bytes` must be a multiple of kSsdFileAlign (O_DIRECT buffers).
AlignedPtr aligned_bytes(uint64_t bytes) noexcept {
    void* p = nullptr;
    if (::posix_memalign(&p, size_t(kSsdFileAlign), size_t(bytes)) != 0) return nullptr;
    return AlignedPtr(static_cast<uint8_t*>(p));
}

struct Fd {
    int fd;
    explicit Fd(int f) noexcept : fd(f) {}
    ~Fd() {
        if (fd >= 0) ::close(fd);
    }
    Fd(const Fd&)            = delete;
    Fd& operator=(const Fd&) = delete;
};

bool read_all(int fd, uint8_t* dst, uint64_t bytes, uint64_t off) noexcept {
    while (bytes > 0u) {
        const ssize_t n = ::pread(fd, dst, size_t(bytes), off_t(off));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        dst += n;
        off += uint64_t(n);
        bytes -= uint64_t(n);
    }
    return true;
}

bool write_all(int fd, const uint8_t* src, uint64_t bytes) noexcept {
    uint64_t off = 0;
    while (bytes > 0u) {
        const ssize_t n = ::pwrite(fd, src + off, size_t(bytes), off_t(off));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        off += uint64_t(n);
        bytes -= uint64_t(n);
    }
    return true;
}

} // namespace

uint32_t nc_min_cache_tokens_from_env(const char* env_override) noexcept {
    const char* raw = env_override != nullptr ? env_override : std::getenv("MAGNETO_NC_MIN_CACHE_TOKENS");
    if (raw == nullptr || raw[0] == '\0') return kNcDefaultMinCacheTokens;
    while (*raw == ' ' || *raw == '\t') ++raw;
    if (*raw == '\0' || *raw == '-') return kNcDefaultMinCacheTokens;
    errno        = 0;
    char*    end = nullptr;
    unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || errno == ERANGE) return kNcDefaultMinCacheTokens;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return kNcDefaultMinCacheTokens;
    return v > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(v);
}

Hash256 NemoChonkPrefixCache::compute_key(const Hash256& build_fp, std::span<const int32_t> tokens) noexcept {
    cache::Blake3Hasher h;
    h.update(build_fp.data(), build_fp.size());
    h.update_u32(uint32_t(tokens.size()));
    if (!tokens.empty()) h.update(tokens.data(), tokens.size() * sizeof(int32_t));
    return h.finalize();
}

uint64_t NemoChonkPrefixCache::ram_pinned_cap() const noexcept {
    return compute_pinned_cap(cfg_.ram_max_bytes, cfg_.max_pinned_fraction);
}

uint64_t NemoChonkPrefixCache::ssd_pinned_cap() const noexcept {
    return compute_pinned_cap(cfg_.ssd_max_bytes, cfg_.max_pinned_fraction);
}

bool NemoChonkPrefixCache::should_skip_short(std::span<const int32_t> tokens, bool pinned) const noexcept {
    if (pinned || cfg_.min_unpinned_tokens == 0u || tokens.size() >= cfg_.min_unpinned_tokens) return false;
    const auto prev = entries_.find(compute_key(cfg_.build_fp, tokens));
    if (prev != entries_.end() && (prev->second.ram_pinned || prev->second.ssd_pinned)) return false;
    return true;
}

Status NemoChonkPrefixCache::create(const NcPrefixCacheConfig& cfg, std::span<HipDevice* const> devices,
                                    std::unique_ptr<NemoChonkPrefixCache>* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    out->reset();
    if ((cfg.tp != 1u && cfg.tp != 2u) || devices.size() != cfg.tp) {
        return err(ErrorCode::InvalidArgument, "tp must be 1 or 2 with one device per rank");
    }
    if (cfg.stage_bytes == 0u) return err(ErrorCode::InvalidArgument, "stage_bytes must be > 0");
    std::unique_ptr<NemoChonkPrefixCache> pc(new NemoChonkPrefixCache(cfg));
    pc->stage_.resize(cfg.tp);
    for (uint32_t r = 0; r < cfg.tp; ++r) {
        if (devices[r] == nullptr) return err(ErrorCode::InvalidArgument, "null device");
        if (Status st = devices[r]->set_current(); !st.ok()) return st;
        if (Status st = devices[r]->alloc_pinned(cfg.stage_bytes, &pc->stage_[r]); !st.ok()) return st;
    }
    if (!cfg.ssd_dir.empty() && cfg.ssd_max_bytes >= 2u * kSsdFileAlign) {
        if (Status st = pc->init_ssd(); !st.ok()) return st;
    }
    *out = std::move(pc);
    return Status::Ok();
}

Status NemoChonkPrefixCache::create_cpu_for_test(const NcPrefixCacheConfig& cfg,
                                                 std::unique_ptr<NemoChonkPrefixCache>* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    out->reset();
    std::unique_ptr<NemoChonkPrefixCache> pc(new NemoChonkPrefixCache(cfg));
    if (!cfg.ssd_dir.empty() && cfg.ssd_max_bytes >= 2u * kSsdFileAlign) {
        if (Status st = pc->init_ssd(); !st.ok()) return st;
    }
    *out = std::move(pc);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------- L2 (SSD)
std::string NemoChonkPrefixCache::ssd_path(const Hash256& key) const {
    return ssd_dir_ + "/" + cache::hash_to_hex(key) + ".ncpc";
}

int NemoChonkPrefixCache::open_file(const char* path, int flags, uint32_t mode) noexcept {
#if defined(O_DIRECT)
    if (!buffered_io_) {
        const int fd = ::open(path, flags | O_DIRECT | O_CLOEXEC, mode_t(mode));
        if (fd >= 0) return fd;
        if (errno != EINVAL && errno != EOPNOTSUPP && errno != ENOTSUP) return -1;
        buffered_io_ = true;
    }
#endif
    return ::open(path, flags | O_CLOEXEC, mode_t(mode));
}

bool NemoChonkPrefixCache::header_ok(const NcPrefixSsdHeader& h) const noexcept {
    return std::memcmp(h.magic, kNcPrefixMagic, 4) == 0 && h.format_version == kNcPrefixFormatVer && h.tp == cfg_.tp &&
           h.kv_fp8 == (cfg_.kv_fp8 ? 1u : 0u) && h.token_count > 0u && h.payload_bytes > 0u &&
           std::memcmp(h.build_fp, cfg_.build_fp.data(), 32) == 0;
}

Status NemoChonkPrefixCache::init_ssd() {
    std::error_code ec;
    ssd_dir_ = (fs::path(cfg_.ssd_dir) / cache::hash_to_hex(cfg_.build_fp)).string();
    fs::create_directories(ssd_dir_, ec);
    if (ec) return err(ErrorCode::IoError, "create_directories failed: " + ec.message());
    ssd_on_ = true;
    scan_ssd_dir();
    return Status::Ok();
}

void NemoChonkPrefixCache::scan_ssd_dir() {
    struct Item {
        Hash256            key{};
        uint32_t           n = 0, mtp_rows = 0;
        uint64_t           file_bytes = 0;
        bool               pinned     = false;
        fs::file_time_type mtime{};
    };
    std::vector<Item> found;
    AlignedPtr        hbuf = aligned_bytes(kSsdFileAlign);
    if (!hbuf) return;
    std::error_code ec;
    for (fs::directory_iterator it(ssd_dir_, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path  p = it->path();
        std::error_code fec;
        if (p.extension() == ".tmp") {
            fs::remove(p, fec);
            continue;
        }
        if (p.extension() != ".ncpc") continue;
        const uint64_t fsz = it->file_size(fec);
        if (fec) continue;
        Fd f(open_file(p.c_str(), O_RDONLY, 0u));
        if (f.fd < 0) continue;
        NcPrefixSsdHeader h{};
        const bool        got = fsz >= kSsdFileAlign && read_all(f.fd, hbuf.get(), kSsdFileAlign, 0u);
        if (got) std::memcpy(&h, hbuf.get(), sizeof(h));
        Item i;
        std::memcpy(i.key.data(), h.prefix_hash, 32);
        if (!got || !header_ok(h) || h.payload_bytes > fsz || align_file(kSsdFileAlign + h.payload_bytes) != fsz ||
            p.stem().string() != cache::hash_to_hex(i.key)) {
            fs::remove(p, fec);
            continue;
        }
        i.n          = h.token_count;
        i.mtp_rows   = h.mtp_rows;
        i.file_bytes = fsz;
        i.pinned     = (h.pinned != 0u);
        i.mtime      = fs::last_write_time(p, fec);
        found.push_back(i);
    }
    std::sort(found.begin(), found.end(), [](const Item& a, const Item& b) { return a.mtime < b.mtime; });
    const uint64_t scap = ssd_pinned_cap();
    for (const Item& i : found) {
        if (entries_.count(i.key) != 0u) continue;
        if (i.file_bytes > cfg_.ssd_max_bytes) {
            fs::remove(ssd_path(i.key), ec);
            continue;
        }
        const bool pin_ssd = i.pinned && (i.file_bytes <= scap);
        evict_ssd(i.file_bytes, pin_ssd);
        Entry& e   = entry(i.key, i.n);
        e.mtp_rows = i.mtp_rows;
        put_ssd(i.key, e, i.file_bytes, pin_ssd);
    }
}

bool NemoChonkPrefixCache::persist_ssd_pin(const Hash256& key) noexcept {
    if (!ssd_on_) return false;
    const std::string path = ssd_path(key);
    AlignedPtr hbuf = aligned_bytes(kSsdFileAlign);
    if (!hbuf) return false;
    {
        Fd rf(open_file(path.c_str(), O_RDONLY, 0u));
        if (rf.fd < 0 || !read_all(rf.fd, hbuf.get(), kSsdFileAlign, 0u)) return false;
    }
    NcPrefixSsdHeader h{};
    std::memcpy(&h, hbuf.get(), sizeof(h));
    if (!header_ok(h) || std::memcmp(h.prefix_hash, key.data(), 32) != 0) return false;
    if (h.pinned != 0u) return true;
    h.pinned = 1u;
    std::memcpy(hbuf.get(), &h, sizeof(h));
    Fd wf(::open(path.c_str(), O_WRONLY | O_CLOEXEC));
    return wf.fd >= 0 && write_all(wf.fd, hbuf.get(), kSsdFileAlign);
}

Status NemoChonkPrefixCache::write_ssd(const Hash256& key, const std::vector<uint8_t>& data, uint32_t n,
                                       uint32_t mtp_rows, bool pinned, uint64_t* file_bytes) {
    const uint64_t total = align_file(kSsdFileAlign + data.size());
    AlignedPtr     buf   = aligned_bytes(total);
    if (!buf) return err(ErrorCode::OutOfMemory, "aligned alloc failed");
    std::memset(buf.get(), 0, size_t(total));

    NcPrefixSsdHeader h{};
    std::memcpy(h.magic, kNcPrefixMagic, 4);
    h.format_version = kNcPrefixFormatVer;
    h.token_count    = n;
    h.tp             = cfg_.tp;
    h.kv_fp8         = cfg_.kv_fp8 ? 1u : 0u;
    h.pinned         = pinned ? 1u : 0u;
    h.mtp_rows       = mtp_rows;
    h.payload_bytes  = data.size();
    std::memcpy(h.build_fp, cfg_.build_fp.data(), 32);
    std::memcpy(h.prefix_hash, key.data(), 32);
    const Hash256 sum = cache::blake3_ssd_payload_checksum(data.data(), data.size());
    std::memcpy(h.payload_checksum, sum.data(), 32);
    std::memcpy(buf.get(), &h, sizeof(h));
    std::memcpy(buf.get() + kSsdFileAlign, data.data(), data.size());

    const std::string path = ssd_path(key), tmp = path + ".tmp";
    bool              ok   = false;
    {
        Fd f(open_file(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644u));
        ok = f.fd >= 0 && write_all(f.fd, buf.get(), total);
    }
    std::error_code ec;
    if (ok) fs::rename(tmp, path, ec);
    if (!ok || ec) {
        fs::remove(tmp, ec);
        return err(ErrorCode::IoError, "write failed: " + path);
    }
    ++stats_.ssd_writes;
    *file_bytes = total;
    return Status::Ok();
}

Status NemoChonkPrefixCache::read_ssd(const Hash256& key, uint32_t n, Payload* out, bool* out_pinned,
                                      uint64_t* file_bytes) {
    ++stats_.ssd_reads;
    Fd f(open_file(ssd_path(key).c_str(), O_RDONLY, 0u));
    if (f.fd < 0) return err(ErrorCode::IoError, "open failed");
    AlignedPtr hbuf = aligned_bytes(kSsdFileAlign);
    if (!hbuf || !read_all(f.fd, hbuf.get(), kSsdFileAlign, 0u)) return err(ErrorCode::IoError, "header read failed");
    NcPrefixSsdHeader h{};
    std::memcpy(&h, hbuf.get(), sizeof(h));
    if (!header_ok(h) || h.token_count != n || std::memcmp(h.prefix_hash, key.data(), 32) != 0 ||
        h.payload_bytes > cfg_.ssd_max_bytes) {
        return err(ErrorCode::FormatError, "header mismatch");
    }
    const uint64_t body = align_file(h.payload_bytes);
    AlignedPtr     pbuf = aligned_bytes(body);
    if (!pbuf || !read_all(f.fd, pbuf.get(), body, kSsdFileAlign)) return err(ErrorCode::IoError, "payload read failed");
    const Hash256 sum = cache::blake3_ssd_payload_checksum(pbuf.get(), h.payload_bytes);
    if (std::memcmp(sum.data(), h.payload_checksum, 32) != 0) {
        return err(ErrorCode::FormatError, "payload checksum mismatch");
    }
    *out        = std::make_shared<const std::vector<uint8_t>>(pbuf.get(), pbuf.get() + h.payload_bytes);
    if (out_pinned != nullptr) *out_pinned = (h.pinned != 0u);
    *file_bytes = kSsdFileAlign + body;
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------- index / LRU
NemoChonkPrefixCache::Entry& NemoChonkPrefixCache::entry(const Hash256& key, uint32_t n) {
    auto [it, fresh] = entries_.try_emplace(key);
    if (fresh) {
        it->second.token_count = n;
        ++len_counts_[n];
    }
    return it->second;
}

void NemoChonkPrefixCache::drop_ram(Entry& e) {
    if (!e.ram) return;
    const uint64_t sz = e.ram->size();
    stats_.ram_bytes -= sz;
    if (e.ram_pinned) {
        stats_.ram_pinned_bytes -= sz;
        e.ram_pinned = false;
    }
    ram_lru_.erase(e.ram_it);
    e.ram.reset();
}

void NemoChonkPrefixCache::drop_ssd(const Hash256& key, Entry& e, bool unlink) {
    if (e.ssd_file_bytes == 0u) return;
    stats_.ssd_bytes -= e.ssd_file_bytes;
    if (e.ssd_pinned) {
        stats_.ssd_pinned_bytes -= e.ssd_file_bytes;
        e.ssd_pinned = false;
    }
    ssd_lru_.erase(e.ssd_it);
    e.ssd_file_bytes = 0;
    if (unlink) {
        std::error_code ec;
        fs::remove(ssd_path(key), ec);
    }
}

void NemoChonkPrefixCache::erase_if_orphaned(Map::iterator it) {
    if (it == entries_.end() || it->second.ram || it->second.ssd_file_bytes != 0u) return;
    const auto lc = len_counts_.find(it->second.token_count);
    if (lc != len_counts_.end() && --lc->second == 0u) len_counts_.erase(lc);
    entries_.erase(it);
}

void NemoChonkPrefixCache::evict_ram(uint64_t need, bool pin_ram) {
    const uint64_t pcap = ram_pinned_cap();
    // Pass 0: enforce max_pinned_fraction cap so pinned entries can never starve unpinned entries.
    if (pin_ram && need <= pcap) {
        auto pit = ram_lru_.end();
        while (stats_.ram_pinned_bytes + need > pcap && pit != ram_lru_.begin()) {
            --pit;
            const auto mit = entries_.find(*pit);
            if (mit == entries_.end() || !mit->second.ram_pinned) continue;
            auto next_it = pit;
            ++next_it;
            drop_ram(mit->second);
            erase_if_orphaned(mit);
            pit = next_it;
        }
    }
    // Pass 1: evict unpinned entries from LRU tail first so pinned system checkpoints stay resident.
    auto it = ram_lru_.end();
    while (stats_.ram_bytes + need > cfg_.ram_max_bytes && it != ram_lru_.begin()) {
        --it;
        const auto mit = entries_.find(*it);
        if (mit == entries_.end() || mit->second.ram_pinned) continue;
        auto next_it = it;
        ++next_it;
        drop_ram(mit->second);
        erase_if_orphaned(mit);
        it = next_it;
    }
    // Pass 2: only if no unpinned entries remain and the RAM budget still requires it, evict pinned entries.
    while (!ram_lru_.empty() && stats_.ram_bytes + need > cfg_.ram_max_bytes) {
        const auto it2 = entries_.find(ram_lru_.back());
        drop_ram(it2->second);
        erase_if_orphaned(it2);
    }
}

void NemoChonkPrefixCache::evict_ssd(uint64_t need, bool pin_ssd) {
    const uint64_t pcap = ssd_pinned_cap();
    // Pass 0: enforce max_pinned_fraction cap on SSD tier.
    if (pin_ssd && need <= pcap) {
        auto pit = ssd_lru_.end();
        while (stats_.ssd_pinned_bytes + need > pcap && pit != ssd_lru_.begin()) {
            --pit;
            const Hash256 key = *pit;
            const auto    mit = entries_.find(key);
            if (mit == entries_.end() || !mit->second.ssd_pinned) continue;
            auto next_it = pit;
            ++next_it;
            drop_ssd(key, mit->second, true);
            erase_if_orphaned(mit);
            pit = next_it;
        }
    }
    // Pass 1: evict unpinned entries from SSD LRU tail first.
    auto it = ssd_lru_.end();
    while (stats_.ssd_bytes + need > cfg_.ssd_max_bytes && it != ssd_lru_.begin()) {
        --it;
        const Hash256 key = *it;
        const auto    mit = entries_.find(key);
        if (mit == entries_.end() || mit->second.ssd_pinned) continue;
        auto next_it = it;
        ++next_it;
        drop_ssd(key, mit->second, true);
        erase_if_orphaned(mit);
        it = next_it;
    }
    // Pass 2: only if no unpinned entries remain and SSD budget requires it, evict pinned entries.
    while (!ssd_lru_.empty() && stats_.ssd_bytes + need > cfg_.ssd_max_bytes) {
        const Hash256 key = ssd_lru_.back();
        const auto    it2 = entries_.find(key);
        drop_ssd(key, it2->second, true);
        erase_if_orphaned(it2);
    }
}

// The caller has made room (evict_ram / evict_ssd run BEFORE an entry reference is taken: eviction erases entries).
void NemoChonkPrefixCache::put_ram(const Hash256& key, Entry& e, Payload data, bool pin_ram) {
    drop_ram(e);
    const uint64_t sz = data->size();
    stats_.ram_bytes += sz;
    if (pin_ram) stats_.ram_pinned_bytes += sz;
    e.ram_pinned = pin_ram;
    e.ram        = std::move(data);
    ram_lru_.push_front(key);
    e.ram_it = ram_lru_.begin();
}

void NemoChonkPrefixCache::put_ssd(const Hash256& key, Entry& e, uint64_t file_bytes, bool pin_ssd) {
    drop_ssd(key, e, false);   // the rename already replaced the file
    stats_.ssd_bytes += file_bytes;
    if (pin_ssd) stats_.ssd_pinned_bytes += file_bytes;
    e.ssd_pinned     = pin_ssd;
    e.ssd_file_bytes = file_bytes;
    ssd_lru_.push_front(key);
    e.ssd_it = ssd_lru_.begin();
}

// ---------------------------------------------------------------------------------------------- public
bool NemoChonkPrefixCache::contains(std::span<const int32_t> tokens, uint32_t mtp_rows) const {
    if (tokens.empty()) return false;
    const auto it = entries_.find(compute_key(cfg_.build_fp, tokens));
    return it != entries_.end() && it->second.mtp_rows >= mtp_rows;
}

bool NemoChonkPrefixCache::in_ram(std::span<const int32_t> tokens) const {
    if (tokens.empty()) return false;
    const auto it = entries_.find(compute_key(cfg_.build_fp, tokens));
    return it != entries_.end() && static_cast<bool>(it->second.ram);
}

bool NemoChonkPrefixCache::is_pinned(std::span<const int32_t> tokens) const {
    if (tokens.empty()) return false;
    const auto it = entries_.find(compute_key(cfg_.build_fp, tokens));
    return it != entries_.end() && (it->second.ram_pinned || it->second.ssd_pinned);
}

void NemoChonkPrefixCache::pin(std::span<const int32_t> tokens) noexcept {
    if (tokens.empty()) return;
    const Hash256 key = compute_key(cfg_.build_fp, tokens);
    auto it = entries_.find(key);
    if (it == entries_.end()) return;

    const bool     was_in_ram  = static_cast<bool>(it->second.ram);
    const bool     was_ram_pin = it->second.ram_pinned;
    const uint64_t ram_sz      = was_in_ram ? it->second.ram->size() : 0u;
    const bool     can_pin_ram = was_in_ram && (ram_sz <= ram_pinned_cap());

    const bool     was_in_ssd  = (it->second.ssd_file_bytes != 0u);
    const bool     was_ssd_pin = it->second.ssd_pinned;
    const uint64_t ssd_sz      = it->second.ssd_file_bytes;
    const bool     can_pin_ssd = was_in_ssd && (ssd_sz <= ssd_pinned_cap());

    if (!can_pin_ram && !can_pin_ssd) return;

    if (can_pin_ram && !was_ram_pin) {
        evict_ram(ram_sz, /*pin_ram=*/true);
        it = entries_.find(key);
        if (it != entries_.end() && it->second.ram) {
            it->second.ram_pinned = true;
            stats_.ram_pinned_bytes += ram_sz;
            ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.ram_it);
            it->second.ram_it = ram_lru_.begin();
        }
    } else if (can_pin_ram) {
        ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.ram_it);
        it->second.ram_it = ram_lru_.begin();
    }

    it = entries_.find(key);
    if (it != entries_.end() && can_pin_ssd && !was_ssd_pin && it->second.ssd_file_bytes != 0u) {
        evict_ssd(ssd_sz, /*pin_ssd=*/true);
        it = entries_.find(key);
        if (it != entries_.end() && it->second.ssd_file_bytes != 0u) {
            it->second.ssd_pinned = true;
            stats_.ssd_pinned_bytes += ssd_sz;
            ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, it->second.ssd_it);
            it->second.ssd_it = ssd_lru_.begin();
            (void)persist_ssd_pin(key);
        }
    } else if (it != entries_.end() && can_pin_ssd && it->second.ssd_file_bytes != 0u) {
        ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, it->second.ssd_it);
        it->second.ssd_it = ssd_lru_.begin();
    }
}

Status NemoChonkPrefixCache::insert_payload(std::span<const int32_t> tokens, Payload data, uint32_t mtp_rows,
                                            bool pinned) {
    if (tokens.empty() || !data || data->empty()) {
        return err(ErrorCode::InvalidArgument, "insert_payload: empty tokens or payload");
    }
    if (should_skip_short(tokens, pinned)) {
        ++stats_.short_skips;
        return Status::Ok();
    }
    const uint32_t n      = uint32_t(tokens.size());
    const uint64_t bytes  = data->size();
    mtp_rows              = cfg_.mtp_layer == UINT32_MAX ? 0u : std::min(mtp_rows, n);
    const uint64_t expected_fbytes = align_file(kSsdFileAlign + bytes);
    const bool to_ram     = bytes <= cfg_.ram_max_bytes;
    const bool to_ssd     = ssd_on_ && expected_fbytes <= cfg_.ssd_max_bytes;
    if (!to_ram && !to_ssd) return Status::Ok();

    const Hash256 key = compute_key(cfg_.build_fp, tokens);
    bool keep_pinned  = pinned;
    if (const auto prev = entries_.find(key); prev != entries_.end()) {
        keep_pinned = keep_pinned || prev->second.ram_pinned || prev->second.ssd_pinned;
    }

    uint64_t file_bytes = 0;
    Status   ssd_st     = Status::Ok();
    const bool pin_ssd_req = to_ssd && keep_pinned && (expected_fbytes <= ssd_pinned_cap());
    if (to_ssd) ssd_st = write_ssd(key, *data, n, mtp_rows, pin_ssd_req, &file_bytes);

    // Replace any older entry of this key (fewer MTP rows), preserving any existing pin.
    if (const auto it = entries_.find(key); it != entries_.end()) {
        drop_ram(it->second);
        drop_ssd(key, it->second, file_bytes == 0u);
        erase_if_orphaned(it);
    }
    const bool pin_ram = to_ram && keep_pinned && (bytes <= ram_pinned_cap());
    const bool pin_ssd = (file_bytes != 0u) && keep_pinned && (file_bytes <= ssd_pinned_cap());
    if (to_ram) evict_ram(bytes, pin_ram);
    if (file_bytes != 0u) evict_ssd(file_bytes, pin_ssd);
    if (to_ram || file_bytes != 0u) {
        Entry& e   = entry(key, n);
        e.mtp_rows = mtp_rows;
        if (to_ram) put_ram(key, e, std::move(data), pin_ram);
        if (file_bytes != 0u) put_ssd(key, e, file_bytes, pin_ssd);
    }
    return ssd_st;
}

Status NemoChonkPrefixCache::capture(uint32_t slot, std::span<const int32_t> tokens, NemoChonkStatePool& pool,
                                     uint32_t mtp_rows, bool pinned) {
    if (tokens.empty() || tokens.size() != pool.seq_len(slot)) {
        return err(ErrorCode::InvalidArgument, "capture length != seq_len(slot)");
    }
    if (should_skip_short(tokens, pinned)) {
        ++stats_.short_skips;
        return Status::Ok();
    }
    const uint32_t n     = uint32_t(tokens.size());
    const uint64_t bytes = pool.prefix_payload_bytes(n);
    mtp_rows             = cfg_.mtp_layer == UINT32_MAX ? 0u : std::min(mtp_rows, n);
    const bool to_ram    = bytes <= cfg_.ram_max_bytes;
    const bool to_ssd    = ssd_on_ && align_file(kSsdFileAlign + bytes) <= cfg_.ssd_max_bytes;
    if (!to_ram && !to_ssd) return Status::Ok();

    std::shared_ptr<std::vector<uint8_t>> data;
    try {
        data = std::make_shared<std::vector<uint8_t>>(size_t(bytes));
    } catch (const std::bad_alloc&) {
        return err(ErrorCode::OutOfMemory, "payload alloc failed");
    }
    if (Status st = pool.export_slot_prefix(slot, stage_, *data, cfg_.mtp_layer, mtp_rows); !st.ok()) return st;
    return insert_payload(tokens, std::move(data), mtp_rows, pinned);
}

Status NemoChonkPrefixCache::put_raw_for_test(std::span<const int32_t> tokens, std::vector<uint8_t> payload,
                                              uint32_t mtp_rows, bool pinned) {
    auto data = std::make_shared<const std::vector<uint8_t>>(std::move(payload));
    return insert_payload(tokens, std::move(data), mtp_rows, pinned);
}

Status NemoChonkPrefixCache::lookup_raw_for_test(std::span<const int32_t> prompt_tokens, NcPrefixMatch* out,
                                                 std::vector<uint8_t>* out_payload) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    *out = NcPrefixMatch{};
    if (out_payload != nullptr) out_payload->clear();

    std::vector<uint32_t> lens;
    for (const auto& [len, cnt] : len_counts_) {
        if (cnt > 0u && len > 0u && len < prompt_tokens.size()) lens.push_back(len);
    }
    for (const uint32_t n : lens) {
        const Hash256 key = compute_key(cfg_.build_fp, prompt_tokens.first(n));
        auto          it  = entries_.find(key);
        if (it == entries_.end()) continue;

        Payload       data = it->second.ram;
        bool          disk_pinned = false;
        NcPrefixMatch m;
        m.matched_tokens = n;
        m.mtp_rows       = it->second.mtp_rows;
        m.pinned         = it->second.ram_pinned || it->second.ssd_pinned;
        if (data) {
            m.from_ram = true;
            ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.ram_it);
            it->second.ram_it = ram_lru_.begin();
        } else {
            const auto t0     = std::chrono::steady_clock::now();
            uint64_t   fbytes = 0;
            if (!read_ssd(key, n, &data, &disk_pinned, &fbytes).ok()) {
                drop_ssd(key, it->second, true);
                erase_if_orphaned(it);
                continue;
            }
            m.from_ssd  = true;
            m.pinned    = m.pinned || disk_pinned;
            m.ssd_bytes = fbytes;
            m.ssd_secs  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        if (it->second.ssd_file_bytes != 0u) {
            ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, it->second.ssd_it);
            it->second.ssd_it = ssd_lru_.begin();
        }
        if (m.from_ssd) {
            ++stats_.ssd_hits;
            if (data->size() <= cfg_.ram_max_bytes) {
                const bool pin_ram = m.pinned && (data->size() <= ram_pinned_cap());
                evict_ram(data->size(), pin_ram);
                if (auto again = entries_.find(key); again != entries_.end()) {
                    put_ram(key, again->second, data, pin_ram);
                    m.pinned = again->second.ram_pinned || again->second.ssd_pinned;
                }
            }
        } else {
            ++stats_.ram_hits;
        }
        if (out_payload != nullptr) *out_payload = *data;
        *out = m;
        return Status::Ok();
    }
    ++stats_.misses;
    return Status::Ok();
}

Status NemoChonkPrefixCache::lookup_and_restore(uint32_t slot, std::span<const int32_t> prompt_tokens,
                                                NemoChonkStatePool& pool, NcPrefixMatch* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    *out = NcPrefixMatch{};

    std::vector<uint32_t> lens;   // strict prefixes only, longest first
    for (const auto& [len, cnt] : len_counts_) {
        if (cnt > 0u && len > 0u && len < prompt_tokens.size()) lens.push_back(len);
    }

    for (const uint32_t n : lens) {
        const Hash256 key = compute_key(cfg_.build_fp, prompt_tokens.first(n));
        auto          it  = entries_.find(key);
        if (it == entries_.end()) continue;

        Payload       data        = it->second.ram;
        bool          disk_pinned = false;
        NcPrefixMatch m;
        m.matched_tokens = n;
        m.mtp_rows       = it->second.mtp_rows;
        m.pinned         = it->second.ram_pinned || it->second.ssd_pinned;
        if (data) {
            m.from_ram = true;
            ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.ram_it);
            it->second.ram_it = ram_lru_.begin();
        } else {
            const auto t0     = std::chrono::steady_clock::now();
            uint64_t   fbytes = 0;
            if (!read_ssd(key, n, &data, &disk_pinned, &fbytes).ok()) {   // corrupt / vanished: forget it, try a shorter prefix
                drop_ssd(key, it->second, true);
                erase_if_orphaned(it);
                continue;
            }
            m.from_ssd  = true;
            m.pinned    = m.pinned || disk_pinned;
            m.ssd_bytes = fbytes;
            m.ssd_secs  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        if (it->second.ssd_file_bytes != 0u) {
            ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, it->second.ssd_it);
            it->second.ssd_it = ssd_lru_.begin();
        }

        if (data->size() != pool.prefix_payload_bytes(n)) {
            drop_ram(it->second);
            drop_ssd(key, it->second, true);
            erase_if_orphaned(it);
            continue;
        }
        if (Status st = pool.import_slot_prefix(slot, n, stage_, *data); !st.ok()) return st;

        if (m.from_ssd) {
            ++stats_.ssd_hits;
            if (data->size() <= cfg_.ram_max_bytes) {   // promote to L1, preserving pin within ram_pinned_cap
                const bool pin_ram = m.pinned && (data->size() <= ram_pinned_cap());
                evict_ram(data->size(), pin_ram);
                if (auto again = entries_.find(key); again != entries_.end()) {
                    put_ram(key, again->second, data, pin_ram);
                    m.pinned = again->second.ram_pinned || again->second.ssd_pinned;
                }
            }
        } else {
            ++stats_.ram_hits;
        }
        *out = m;
        return Status::Ok();
    }
    ++stats_.misses;
    return Status::Ok();
}

} // namespace magneto::nemochonk
