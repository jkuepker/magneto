// models/qwen4/src/qwen4_prefix_cache.cpp — Hybrid Recurrent-State Prefix Cache for Qwen4 (Slice 4B).
// Pure C++20 (zero <hip/...>): L1 host-RAM LRU + L2 Linux O_DIRECT NVMe SSD (with buffered fallback).

#include "qwen4_prefix_cache.hpp"

#include "blake3.hpp"
#include "qwen4_dflash.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_state.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <utility>

namespace magneto::qwen4 {

namespace {

uint64_t compute_pinned_cap(uint64_t budget, double frac) noexcept {
    if (!(frac > 0.0)) return 0u;
    if (frac >= 1.0) return budget;
    return std::min<uint64_t>(budget, static_cast<uint64_t>(static_cast<double>(budget) * frac));
}

struct AlignedBuf {
    void*    ptr  = nullptr;
    uint64_t size = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    Status alloc(uint64_t bytes) noexcept {
        std::free(ptr);
        ptr  = nullptr;
        size = 0;
        const std::optional<uint64_t> up = q4_align_up_16k(bytes);
        if (!up) return Status::Err(ErrorCode::OutOfMemory, "qwen4_prefix_cache: aligned alloc size overflow");
        const uint64_t aligned = std::max<uint64_t>(kSsdFileAlign, *up);
        void* p = nullptr;
        if (::posix_memalign(&p, size_t(kSsdFileAlign), size_t(aligned)) != 0 || p == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "qwen4_prefix_cache: aligned alloc failed");
        }
        ptr  = p;
        size = aligned;
        return Status::Ok();
    }
};

struct FdCloser {
    int fd = -1;
    explicit FdCloser(int f) noexcept : fd(f) {}
    ~FdCloser() {
        if (fd >= 0) ::close(fd);
    }
    FdCloser(const FdCloser&) = delete;
    FdCloser& operator=(const FdCloser&) = delete;
};

Status pread_all(int fd, void* dst, uint64_t bytes, uint64_t off) noexcept {
    auto*    ptr = static_cast<uint8_t*>(dst);
    uint64_t rem = bytes;
    while (rem > 0) {
        const ssize_t n = ::pread(fd, ptr, static_cast<size_t>(rem), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, std::string("pread failed: ") + std::strerror(errno));
        }
        if (n == 0) return Status::Err(ErrorCode::IoError, "pread hit unexpected EOF");
        ptr += n;
        off += static_cast<uint64_t>(n);
        rem -= static_cast<uint64_t>(n);
    }
    return Status::Ok();
}

Status pwrite_all(int fd, const void* src, uint64_t bytes, uint64_t off) noexcept {
    const auto* ptr = static_cast<const uint8_t*>(src);
    uint64_t    rem = bytes;
    while (rem > 0) {
        const ssize_t n = ::pwrite(fd, ptr, static_cast<size_t>(rem), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, std::string("pwrite failed: ") + std::strerror(errno));
        }
        ptr += n;
        off += static_cast<uint64_t>(n);
        rem -= static_cast<uint64_t>(n);
    }
    return Status::Ok();
}

bool sync_fd(int fd) noexcept {
#if defined(__linux__)
    return ::fdatasync(fd) == 0;
#else
    return ::fsync(fd) == 0;
#endif
}

} // namespace

Qwen4PrefixCache::~Qwen4PrefixCache() = default;

uint64_t Qwen4PrefixCache::ram_pinned_cap() const noexcept {
    return compute_pinned_cap(cfg_.ram_max_bytes, cfg_.max_pinned_fraction);
}

uint64_t Qwen4PrefixCache::ssd_pinned_cap() const noexcept {
    return compute_pinned_cap(cfg_.ssd_max_bytes, cfg_.max_pinned_fraction);
}

Hash256 Qwen4PrefixCache::compute_key(const Hash256& build_fp, std::span<const int32_t> tokens) noexcept {
    cache::Blake3Hasher h;
    h.update(build_fp.data(), build_fp.size());
    h.update_u32(static_cast<uint32_t>(tokens.size()));
    if (!tokens.empty()) h.update(tokens.data(), tokens.size() * sizeof(int32_t));
    return h.finalize();
}

Status Qwen4PrefixCache::create(const Q4PrefixCacheConfig& cfg, std::span<HipDevice* const> devices,
                                std::unique_ptr<Qwen4PrefixCache>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: null out");
    out->reset();
    if (cfg.tp != 1u && cfg.tp != 2u) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: tp must be 1 or 2");
    }
    if (!devices.empty() && devices.size() != cfg.tp) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: devices size mismatch");
    }

    std::unique_ptr<Qwen4PrefixCache> pc(new Qwen4PrefixCache(cfg));
    if (!devices.empty()) {
        const uint64_t sbytes = std::max<uint64_t>(cfg.stage_bytes, 1ULL << 20);
        pc->stage_.resize(devices.size());
        for (size_t r = 0; r < devices.size(); ++r) {
            if (devices[r] == nullptr) {
                return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: null HipDevice");
            }
            if (Status st = devices[r]->alloc_pinned(sbytes, &pc->stage_[r]); !st.ok()) return st;
        }
    }
    if (!cfg.ssd_dir.empty() && cfg.ssd_max_bytes >= kSsdFileAlign * 2u) {
        if (Status st = pc->init_ssd(); !st.ok()) return st;
    }
    *out = std::move(pc);
    return Status::Ok();
}

int Qwen4PrefixCache::open_direct_or_fallback(const char* path, int base_flags, uint32_t mode,
                                              bool* used_direct) noexcept {
    if (used_direct != nullptr) *used_direct = false;
#if defined(O_DIRECT)
    if (!force_buffered_io_.load(std::memory_order_relaxed)) {
        const int fd = ::open(path, base_flags | O_DIRECT | O_CLOEXEC, static_cast<mode_t>(mode));
        if (fd >= 0) {
            if (used_direct != nullptr) *used_direct = true;
            ssd_direct_opens_.fetch_add(1u, std::memory_order_relaxed);
            return fd;
        }
        if (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTSUP) {
            force_buffered_io_.store(true, std::memory_order_relaxed);
        } else {
            return -1;
        }
    }
#endif
    const int fd = ::open(path, base_flags | O_CLOEXEC, static_cast<mode_t>(mode));
    if (fd >= 0) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#elif defined(__APPLE__) && defined(F_NOCACHE)
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
        ssd_buffered_opens_.fetch_add(1u, std::memory_order_relaxed);
    }
    return fd;
}

std::string Qwen4PrefixCache::ssd_file_path(const Hash256& key) const {
    return ssd_bucket_dir_ + "/" + cache::hash_to_hex(key) + ".q4pc";
}

Status Qwen4PrefixCache::init_ssd() {
    namespace fs = std::filesystem;
    std::error_code ec;
    ssd_bucket_dir_ = (fs::path(cfg_.ssd_dir) / cache::hash_to_hex(cfg_.build_fp)).string();
    fs::create_directories(ssd_bucket_dir_, ec);
    if (ec) {
        return Status::Err(ErrorCode::IoError, "qwen4_prefix_cache: create_directories failed: " + ec.message());
    }
    ssd_enabled_ = true;
    scan_existing_ssd_dir();
    return Status::Ok();
}

void Qwen4PrefixCache::scan_existing_ssd_dir() {
    namespace fs = std::filesystem;
    std::error_code ec;
    struct DiskItem {
        Hash256                   key{};
        uint32_t                  token_count = 0;
        uint64_t                  payload_bytes = 0;
        uint64_t                  file_bytes = 0;
        bool                      pinned = false;
        fs::file_time_type        mtime{};
    };
    std::vector<DiskItem> found;

    for (fs::directory_iterator it(ssd_bucket_dir_, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const fs::path p = it->path();
        if (p.extension() == ".tmp") {
            fs::remove(p, ec);
            continue;
        }
        if (p.extension() != ".q4pc") continue;

        const uint64_t fsz = it->file_size(ec);
        if (ec || fsz < kSsdFileAlign || (fsz % kSsdFileAlign) != 0u) {
            fs::remove(p, ec);
            continue;
        }

        bool direct = false;
        FdCloser f{open_direct_or_fallback(p.c_str(), O_RDONLY, 0u, &direct)};
        if (f.fd < 0) continue;

        AlignedBuf hbuf;
        if (!hbuf.alloc(kSsdFileAlign).ok()) continue;
        if (!pread_all(f.fd, hbuf.ptr, kSsdFileAlign, 0u).ok()) {
            fs::remove(p, ec);
            continue;
        }
        Q4PrefixSsdHeader hdr{};
        std::memcpy(&hdr, hbuf.ptr, sizeof(hdr));
        Hash256 key{};
        std::memcpy(key.data(), hdr.prefix_hash, 32);
        // The file name must be the header's key: entries are later opened and unlinked by key.
        if (!q4_check_ssd_header(hdr, cfg_.build_fp, cfg_.tp, fsz, cfg_.ssd_max_bytes).ok() ||
            p.stem().string() != cache::hash_to_hex(key)) {
            fs::remove(p, ec);
            continue;
        }
        const fs::file_time_type mt = fs::last_write_time(p, ec);
        found.push_back(DiskItem{key, hdr.token_count, hdr.payload_bytes, fsz, hdr.pinned != 0u, mt});
    }

    std::sort(found.begin(), found.end(), [](const DiskItem& a, const DiskItem& b) { return a.mtime < b.mtime; });
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t scap = ssd_pinned_cap();
    for (const DiskItem& d : found) {
        if (entries_.count(d.key) != 0u) continue;
        const bool pin_ssd = d.pinned && (d.file_bytes <= scap);
        if (!pin_ssd && (ssd_pinned_bytes_ + d.file_bytes > cfg_.ssd_max_bytes)) {
            unlink_ssd_file(d.key);
            continue;
        }
        evict_ssd_for_locked(d.file_bytes, pin_ssd);
        if (ssd_used_bytes_ + d.file_bytes > cfg_.ssd_max_bytes) {
            unlink_ssd_file(d.key);
            continue;
        }
        Entry e;
        e.key            = d.key;
        e.token_count    = d.token_count;
        e.payload_bytes  = d.payload_bytes;
        e.in_ssd         = true;
        e.ssd_pinned     = pin_ssd;
        e.ssd_file_bytes = d.file_bytes;
        ssd_lru_.push_front(d.key);
        e.ssd_lru_it     = ssd_lru_.begin();
        ssd_used_bytes_ += d.file_bytes;
        if (pin_ssd) ssd_pinned_bytes_ += d.file_bytes;
        entries_.emplace(d.key, std::move(e));
        ++len_counts_[d.token_count];
    }
}

void Qwen4PrefixCache::unlink_ssd_file(const Hash256& key) noexcept {
    if (!ssd_enabled_) return;
    std::error_code ec;
    std::filesystem::remove(ssd_file_path(key), ec);
}

bool Qwen4PrefixCache::persist_ssd_pin(const Hash256& key) noexcept {
    if (!ssd_enabled_) return false;
    const std::string path = ssd_file_path(key);
    bool direct = false;
    AlignedBuf hbuf;
    if (!hbuf.alloc(kSsdFileAlign).ok()) return false;
    // Use O_DIRECT aligned R/W + fdatasync/fsync so Linux XFS/ext4 O_DIRECT readers never observe
    // stale or torn pin headers from an uncohered buffered page-cache write.
    FdCloser rw{open_direct_or_fallback(path.c_str(), O_RDWR, 0u, &direct)};
    if (rw.fd < 0 || !pread_all(rw.fd, hbuf.ptr, kSsdFileAlign, 0u).ok()) return false;
    Q4PrefixSsdHeader hdr{};
    std::memcpy(&hdr, hbuf.ptr, sizeof(hdr));
    if (std::memcmp(hdr.magic, kQ4PrefixMagic, 4) != 0 || hdr.format_version != kQ4PrefixFormatVer ||
        hdr.tp != cfg_.tp || std::memcmp(hdr.build_fp, cfg_.build_fp.data(), 32) != 0 ||
        std::memcmp(hdr.prefix_hash, key.data(), 32) != 0) {
        return false;
    }
    if (hdr.pinned != 0u) return true;
    hdr.pinned = 1u;
    std::memcpy(hbuf.ptr, &hdr, sizeof(hdr));
    return pwrite_all(rw.fd, hbuf.ptr, kSsdFileAlign, 0u).ok() && sync_fd(rw.fd);
}

Status Qwen4PrefixCache::write_ssd_entry(const Hash256& key, const Q4PrefixPayload& p, bool pinned,
                                         uint64_t* out_file_bytes) {
    const std::optional<uint64_t> file_sz = q4_ssd_file_bytes(p.data.size());
    if (!file_sz) return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: payload size overflow");
    const uint64_t total_bytes = *file_sz;
    AlignedBuf buf;
    if (Status st = buf.alloc(total_bytes); !st.ok()) return st;
    std::memset(buf.ptr, 0, total_bytes);

    Q4PrefixSsdHeader hdr{};
    std::memcpy(hdr.magic, kQ4PrefixMagic, 4);
    hdr.format_version    = kQ4PrefixFormatVer;
    hdr.token_count       = p.token_count;
    hdr.tp                = p.tp;
    hdr.flags             = p.flags;
    hdr.mtp_pending_valid = p.mtp_pending_valid ? 1u : 0u;
    hdr.mtp_consumed      = p.mtp_consumed ? 1u : 0u;
    hdr.pinned            = pinned ? 1u : 0u;
    hdr.mtp_pending_pos   = p.mtp_pending_pos;
    hdr.dflash_rows       = p.dflash_rows;
    hdr.ple_prev[0]       = p.ple.prev1;
    hdr.ple_prev[1]       = p.ple.prev2;
    hdr.rank_state_bytes  = p.rank_state_bytes;
    hdr.mtp_rank_bytes    = p.mtp_rank_bytes;
    hdr.dflash_bytes      = p.dflash_bytes;
    hdr.payload_bytes     = p.data.size();
    std::memcpy(hdr.build_fp, cfg_.build_fp.data(), 32);
    std::memcpy(hdr.prefix_hash, key.data(), 32);
    const Hash256 csum = cache::blake3_ssd_payload_checksum(p.data.data(), p.data.size());
    std::memcpy(hdr.payload_checksum, csum.data(), 32);

    std::memcpy(buf.ptr, &hdr, sizeof(hdr));
    if (!p.data.empty()) std::memcpy(static_cast<uint8_t*>(buf.ptr) + kSsdFileAlign, p.data.data(), p.data.size());

    const std::string final_p = ssd_file_path(key);
    const std::string tmp_p   = final_p + "." + std::to_string(tmp_seq_.fetch_add(1u, std::memory_order_relaxed)) + ".tmp";
    bool direct = false;
    {
        FdCloser f{open_direct_or_fallback(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644u, &direct)};
        if (f.fd < 0) {
            return Status::Err(ErrorCode::IoError, std::string("open write failed: ") + std::strerror(errno));
        }
        Status ws = pwrite_all(f.fd, buf.ptr, total_bytes, 0u);
        if (!ws.ok()) {
            std::error_code ec;
            std::filesystem::remove(tmp_p, ec);
            return ws;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp_p, final_p, ec);
    if (ec) {
        std::filesystem::remove(tmp_p, ec);
        return Status::Err(ErrorCode::IoError, "rename failed: " + ec.message());
    }
    *out_file_bytes = total_bytes;
    return Status::Ok();
}

Status Qwen4PrefixCache::read_ssd_entry(const Hash256& key, Q4PrefixPayload* out, bool* out_pinned,
                                        uint64_t* out_file_bytes, double* out_secs) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string path = ssd_file_path(key);
    bool direct = false;
    FdCloser f{open_direct_or_fallback(path.c_str(), O_RDONLY, 0u, &direct)};
    if (f.fd < 0) return Status::Err(ErrorCode::IoError, std::string("open read failed: ") + std::strerror(errno));
    struct stat sb{};
    if (::fstat(f.fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 0) {
        return Status::Err(ErrorCode::IoError, "qwen4_prefix_cache: not a readable regular file");
    }

    AlignedBuf hbuf;
    if (Status st = hbuf.alloc(kSsdFileAlign); !st.ok()) return st;
    if (Status st = pread_all(f.fd, hbuf.ptr, kSsdFileAlign, 0u); !st.ok()) return st;

    Q4PrefixSsdHeader hdr{};
    std::memcpy(&hdr, hbuf.ptr, sizeof(hdr));
    // Bounds `payload_bytes` by the real file size and the SSD budget before anything is allocated from it.
    const uint64_t file_bytes = static_cast<uint64_t>(sb.st_size);
    if (Status st = q4_check_ssd_header(hdr, cfg_.build_fp, cfg_.tp, file_bytes, cfg_.ssd_max_bytes); !st.ok()) return st;
    if (std::memcmp(hdr.prefix_hash, key.data(), 32) != 0) {
        return Status::Err(ErrorCode::FormatError, "qwen4_prefix_cache: header mismatch");
    }
    const uint64_t body_bytes = file_bytes - kSsdFileAlign;
    AlignedBuf pbuf;
    if (Status st = pbuf.alloc(std::max<uint64_t>(kSsdFileAlign, body_bytes)); !st.ok()) return st;
    if (body_bytes > 0u) {
        if (Status st = pread_all(f.fd, pbuf.ptr, body_bytes, kSsdFileAlign); !st.ok()) return st;
    }

    const Hash256 got_csum = cache::blake3_ssd_payload_checksum(pbuf.ptr, hdr.payload_bytes);
    if (std::memcmp(got_csum.data(), hdr.payload_checksum, 32) != 0) {
        return Status::Err(ErrorCode::FormatError, "qwen4_prefix_cache: payload checksum mismatch");
    }

    out->token_count       = hdr.token_count;
    out->tp                = hdr.tp;
    out->flags             = hdr.flags;
    out->ple               = PleContext{hdr.ple_prev[0], hdr.ple_prev[1]};
    out->mtp_pending_valid = hdr.mtp_pending_valid != 0u;
    out->mtp_consumed      = hdr.mtp_consumed != 0u;
    out->mtp_pending_pos   = hdr.mtp_pending_pos;
    out->dflash_rows       = hdr.dflash_rows;
    out->rank_state_bytes  = hdr.rank_state_bytes;
    out->mtp_rank_bytes    = hdr.mtp_rank_bytes;
    out->dflash_bytes      = hdr.dflash_bytes;
    out->data.resize(hdr.payload_bytes);
    if (hdr.payload_bytes > 0u) std::memcpy(out->data.data(), pbuf.ptr, hdr.payload_bytes);

    if (out_pinned != nullptr) *out_pinned = (hdr.pinned != 0u);
    *out_file_bytes = file_bytes;
    *out_secs       = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

void Qwen4PrefixCache::drop_ram_locked(Entry& e) {
    if (!e.in_ram) return;
    const uint64_t sz = e.mem_payload.data.size();
    ram_used_bytes_ -= sz;
    if (e.ram_pinned) {
        ram_pinned_bytes_ -= sz;
        e.ram_pinned = false;
    }
    ram_lru_.erase(e.ram_lru_it);
    e.mem_payload.data.clear();
    e.mem_payload.data.shrink_to_fit();
    e.in_ram = false;
}

void Qwen4PrefixCache::drop_ssd_locked(Entry& e, bool unlink) {
    if (!e.in_ssd) return;
    ssd_used_bytes_ -= e.ssd_file_bytes;
    if (e.ssd_pinned) {
        ssd_pinned_bytes_ -= e.ssd_file_bytes;
        e.ssd_pinned = false;
    }
    ssd_lru_.erase(e.ssd_lru_it);
    e.ssd_file_bytes = 0;
    e.in_ssd         = false;
    if (unlink) unlink_ssd_file(e.key);
}

void Qwen4PrefixCache::touch_ram_locked(Entry& e) {
    if (!e.in_ram) return;
    ram_lru_.splice(ram_lru_.begin(), ram_lru_, e.ram_lru_it);
    e.ram_lru_it = ram_lru_.begin();
}

void Qwen4PrefixCache::touch_ssd_locked(Entry& e) {
    if (!e.in_ssd) return;
    ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, e.ssd_lru_it);
    e.ssd_lru_it = ssd_lru_.begin();
}

void Qwen4PrefixCache::erase_if_orphaned_locked(std::unordered_map<Hash256, Entry, Hash256Hash>::iterator it) {
    if (it == entries_.end()) return;
    if (it->second.in_ram || it->second.in_ssd) return;
    const auto lc = len_counts_.find(it->second.token_count);
    if (lc != len_counts_.end()) {
        if (--lc->second == 0u) len_counts_.erase(lc);
    }
    entries_.erase(it);
}

// Makes room for `need_pinned_bytes` more pinned bytes by dropping the oldest PINNED entries only. Pinning a resident
// entry adds no RAM bytes, so `pin()` must use this and never `evict_ram_for_locked` (which would evict for the
// entry's size a second time, possibly dropping the entry being pinned).
void Qwen4PrefixCache::evict_ram_pinned_for_locked(uint64_t need_pinned_bytes) {
    const uint64_t pcap = ram_pinned_cap();
    if (need_pinned_bytes > pcap) return;
    auto it = ram_lru_.end();
    while (ram_pinned_bytes_ + need_pinned_bytes > pcap && it != ram_lru_.begin()) {
        --it;
        auto mit = entries_.find(*it);
        if (mit == entries_.end() || !mit->second.ram_pinned) continue;
        auto next_it = it;
        ++next_it;
        drop_ram_locked(mit->second);
        erase_if_orphaned_locked(mit);
        it = next_it;
    }
}

void Qwen4PrefixCache::evict_ram_for_locked(uint64_t need_bytes, bool pin_ram) {
    if (pin_ram) evict_ram_pinned_for_locked(need_bytes);
    auto it = ram_lru_.end();
    while (ram_used_bytes_ + need_bytes > cfg_.ram_max_bytes && it != ram_lru_.begin()) {
        --it;
        auto mit = entries_.find(*it);
        if (mit == entries_.end() || mit->second.ram_pinned) continue;
        auto next_it = it;
        ++next_it;
        drop_ram_locked(mit->second);
        erase_if_orphaned_locked(mit);
        it = next_it;
    }
    while (!ram_lru_.empty() && ram_used_bytes_ + need_bytes > cfg_.ram_max_bytes) {
        auto mit = entries_.find(ram_lru_.back());
        if (mit == entries_.end()) {
            ram_lru_.pop_back();
            continue;
        }
        drop_ram_locked(mit->second);
        erase_if_orphaned_locked(mit);
    }
}

void Qwen4PrefixCache::evict_ssd_pinned_for_locked(uint64_t need_pinned_bytes) {
    const uint64_t pcap = ssd_pinned_cap();
    if (need_pinned_bytes > pcap) return;
    auto it = ssd_lru_.end();
    while (ssd_pinned_bytes_ + ssd_reserved_pinned_bytes_ + need_pinned_bytes > pcap && it != ssd_lru_.begin()) {
        --it;
        auto mit = entries_.find(*it);
        if (mit == entries_.end() || !mit->second.ssd_pinned) continue;
        auto next_it = it;
        ++next_it;
        drop_ssd_locked(mit->second, true);
        erase_if_orphaned_locked(mit);
        it = next_it;
    }
}

void Qwen4PrefixCache::evict_ssd_for_locked(uint64_t need_bytes, bool pin_ssd) {
    const uint64_t pcap = ssd_pinned_cap();
    if (pin_ssd && need_bytes <= pcap) {
        evict_ssd_pinned_for_locked(need_bytes);
    }
    auto it = ssd_lru_.end();
    while (ssd_used_bytes_ + ssd_reserved_bytes_ + need_bytes > cfg_.ssd_max_bytes && it != ssd_lru_.begin()) {
        --it;
        auto mit = entries_.find(*it);
        if (mit == entries_.end() || mit->second.ssd_pinned) continue;
        auto next_it = it;
        ++next_it;
        drop_ssd_locked(mit->second, true);
        erase_if_orphaned_locked(mit);
        it = next_it;
    }
    // Only pinned entries may evict older pinned entries for overall quota; unpinned entries must
    // never evict pinned entries (they are rejected in `reserve_ssd_quota_locked` beforehand).
    if (pin_ssd) {
        while (!ssd_lru_.empty() && ssd_used_bytes_ + ssd_reserved_bytes_ + need_bytes > cfg_.ssd_max_bytes) {
            auto mit = entries_.find(ssd_lru_.back());
            if (mit == entries_.end()) {
                ssd_lru_.pop_back();
                continue;
            }
            drop_ssd_locked(mit->second, true);
            erase_if_orphaned_locked(mit);
        }
    }
}

bool Qwen4PrefixCache::reserve_ssd_quota_locked(const Hash256& key, uint64_t need_bytes, bool want_pin,
                                                bool* out_pin_ssd) {
    *out_pin_ssd = false;
    if (!ssd_enabled_ || need_bytes == 0u || need_bytes > cfg_.ssd_max_bytes) return false;
    if (ssd_inflight_keys_.count(key) != 0u) return false;

    uint64_t existing_ssd_bytes = 0u;
    uint64_t existing_ssd_pin_b = 0u;
    if (auto it = entries_.find(key); it != entries_.end()) {
        want_pin = want_pin || it->second.ram_pinned || it->second.ssd_pinned;
        if (it->second.in_ssd) {
            existing_ssd_bytes = it->second.ssd_file_bytes;
            if (it->second.ssd_pinned) existing_ssd_pin_b = it->second.ssd_file_bytes;
        }
    }

    const uint64_t pcap = ssd_pinned_cap();
    bool pin_ssd = want_pin && (need_bytes <= pcap);
    if (pin_ssd && (ssd_reserved_pinned_bytes_ + need_bytes > pcap)) {
        pin_ssd = false;
    }

    // Feasibility check BEFORE unlinking any existing file or evicting any victim.
    if (ssd_reserved_bytes_ + need_bytes > cfg_.ssd_max_bytes) return false;
    const uint64_t other_pinned_bytes = ssd_pinned_bytes_ - existing_ssd_pin_b;
    if (!pin_ssd && (other_pinned_bytes + ssd_reserved_bytes_ + need_bytes > cfg_.ssd_max_bytes)) {
        return false;
    }

    // Unlink prior on-disk file for the same key before writing the new one so disk usage never spikes.
    if (existing_ssd_bytes > 0u) {
        if (auto it = entries_.find(key); it != entries_.end() && it->second.in_ssd) {
            drop_ssd_locked(it->second, /*unlink=*/true);
            erase_if_orphaned_locked(it);
        }
    }

    evict_ssd_for_locked(need_bytes, pin_ssd);
    if (ssd_used_bytes_ + ssd_reserved_bytes_ + need_bytes > cfg_.ssd_max_bytes) return false;
    if (pin_ssd && (ssd_pinned_bytes_ + ssd_reserved_pinned_bytes_ + need_bytes > pcap)) return false;

    ssd_reserved_bytes_ += need_bytes;
    if (pin_ssd) ssd_reserved_pinned_bytes_ += need_bytes;
    ssd_inflight_keys_.insert(key);
    *out_pin_ssd = pin_ssd;
    return true;
}

void Qwen4PrefixCache::release_ssd_reservation_locked(const Hash256& key, uint64_t reserved_bytes, bool reserved_pin) {
    ssd_reserved_bytes_ = (ssd_reserved_bytes_ >= reserved_bytes) ? (ssd_reserved_bytes_ - reserved_bytes) : 0u;
    if (reserved_pin) {
        ssd_reserved_pinned_bytes_ =
            (ssd_reserved_pinned_bytes_ >= reserved_bytes) ? (ssd_reserved_pinned_bytes_ - reserved_bytes) : 0u;
    }
    ssd_inflight_keys_.erase(key);
}

void Qwen4PrefixCache::insert_entry_locked(const Hash256& key, Q4PrefixPayload payload, uint64_t ssd_file_bytes,
                                           bool stored_ssd, bool pinned, bool pin_ssd_hint) {
    const uint64_t pbytes    = payload.data.size();
    const bool     store_ram = cfg_.ram_max_bytes >= pbytes && pbytes > 0u;
    if (!store_ram && !stored_ssd) return;

    const uint32_t tok_count = payload.token_count;
    bool           want_pin  = pinned;
    if (auto prev = entries_.find(key); prev != entries_.end()) {
        want_pin = want_pin || prev->second.ram_pinned || prev->second.ssd_pinned;
        drop_ram_locked(prev->second);
        drop_ssd_locked(prev->second, !stored_ssd);
        erase_if_orphaned_locked(prev);
    }

    const bool pin_ram = store_ram && want_pin && (pbytes <= ram_pinned_cap());
    const bool pin_ssd = stored_ssd && pin_ssd_hint && (ssd_file_bytes <= ssd_pinned_cap());
    if (store_ram) evict_ram_for_locked(pbytes, pin_ram);
    if (stored_ssd) {
        evict_ssd_for_locked(ssd_file_bytes, pin_ssd);
        if (ssd_used_bytes_ + ssd_reserved_bytes_ + ssd_file_bytes > cfg_.ssd_max_bytes) {
            unlink_ssd_file(key);
            stored_ssd = false;
        }
    }
    if (!store_ram && !stored_ssd) return;

    Entry e;
    e.key           = key;
    e.token_count   = tok_count;
    e.payload_bytes = pbytes;
    if (store_ram) {
        e.in_ram      = true;
        e.ram_pinned  = pin_ram;
        e.mem_payload = std::move(payload);
        ram_lru_.push_front(key);
        e.ram_lru_it  = ram_lru_.begin();
        ram_used_bytes_ += pbytes;
        if (pin_ram) ram_pinned_bytes_ += pbytes;
    }
    if (stored_ssd) {
        e.in_ssd         = true;
        e.ssd_pinned     = pin_ssd;
        e.ssd_file_bytes = ssd_file_bytes;
        ssd_lru_.push_front(key);
        e.ssd_lru_it     = ssd_lru_.begin();
        ssd_used_bytes_ += ssd_file_bytes;
        if (pin_ssd) ssd_pinned_bytes_ += ssd_file_bytes;
    }
    ++len_counts_[e.token_count];
    entries_.emplace(key, std::move(e));
}

bool Qwen4PrefixCache::contains(std::span<const int32_t> tokens) const {
    if (tokens.empty()) return false;
    const Hash256 key = compute_key(cfg_.build_fp, tokens);
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.count(key) != 0u;
}

bool Qwen4PrefixCache::is_pinned(std::span<const int32_t> tokens) const {
    if (tokens.empty()) return false;
    const Hash256 key = compute_key(cfg_.build_fp, tokens);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    return it != entries_.end() && (it->second.ram_pinned || it->second.ssd_pinned);
}

bool Qwen4PrefixCache::pin(std::span<const int32_t> tokens) {
    if (tokens.empty()) return false;
    const Hash256 key = compute_key(cfg_.build_fp, tokens);
    bool          need_disk_persist = false;
    bool          any_pinned        = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;

        const bool     was_in_ram    = it->second.in_ram;
        const bool     was_ram_pin   = it->second.ram_pinned;
        const uint64_t ram_sz        = was_in_ram ? it->second.mem_payload.data.size() : 0u;
        const bool     can_pin_ram   = was_in_ram && (ram_sz <= ram_pinned_cap());

        const bool     was_in_ssd    = it->second.in_ssd;
        const bool     was_ssd_pin   = it->second.ssd_pinned;
        const uint64_t ssd_sz        = was_in_ssd ? it->second.ssd_file_bytes : 0u;
        const bool     can_pin_ssd   =
            was_in_ssd && (ssd_sz <= ssd_pinned_cap()) && (ssd_reserved_pinned_bytes_ + ssd_sz <= ssd_pinned_cap());

        if (!can_pin_ram && !can_pin_ssd) return false;

        if (can_pin_ram && !was_ram_pin) {
            evict_ram_pinned_for_locked(ram_sz);   // `key` itself is not pinned yet, so it is never a victim
            it = entries_.find(key);
            if (it != entries_.end() && it->second.in_ram) {
                it->second.ram_pinned = true;
                ram_pinned_bytes_ += ram_sz;
                touch_ram_locked(it->second);
            }
        } else if (can_pin_ram) {
            touch_ram_locked(it->second);
        }

        it = entries_.find(key);
        if (it != entries_.end() && can_pin_ssd && !was_ssd_pin && it->second.in_ssd) {
            evict_ssd_pinned_for_locked(ssd_sz);
            it = entries_.find(key);
            if (it != entries_.end() && it->second.in_ssd && !it->second.ssd_pinned &&
                (ssd_pinned_bytes_ + ssd_reserved_pinned_bytes_ + ssd_sz <= ssd_pinned_cap())) {
                it->second.ssd_pinned = true;
                ssd_pinned_bytes_ += ssd_sz;
                touch_ssd_locked(it->second);
                need_disk_persist = true;
            }
        } else if (it != entries_.end() && can_pin_ssd && it->second.in_ssd) {
            touch_ssd_locked(it->second);
        }

        it = entries_.find(key);
        any_pinned = (it != entries_.end()) && (it->second.ram_pinned || it->second.ssd_pinned);
    }
    if (need_disk_persist) (void)persist_ssd_pin(key);
    return any_pinned;
}

uint64_t Qwen4PrefixCache::ram_used_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ram_used_bytes_;
}

uint64_t Qwen4PrefixCache::ram_pinned_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ram_pinned_bytes_;
}

uint64_t Qwen4PrefixCache::ssd_used_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ssd_used_bytes_;
}

uint64_t Qwen4PrefixCache::ssd_pinned_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ssd_pinned_bytes_;
}

uint64_t Qwen4PrefixCache::ssd_reserved_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ssd_reserved_bytes_;
}

size_t Qwen4PrefixCache::entry_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

bool Qwen4PrefixCache::skip_short(std::span<const int32_t> tokens, bool pinned) {
    if (!q4_skip_short_snapshot(tokens.size(), cfg_.min_unpinned_tokens, pinned) || is_pinned(tokens)) return false;
    short_skips_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

Status Qwen4PrefixCache::put_raw(std::span<const int32_t> tokens, Q4PrefixPayload payload, bool pinned) {
    if (tokens.empty() || payload.token_count != tokens.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: put_raw token count mismatch");
    }
    if (payload.tp != cfg_.tp) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: put_raw tp mismatch");
    }
    if (skip_short(tokens, pinned)) return Status::Ok();
    const Hash256 key = compute_key(cfg_.build_fp, tokens);

    bool     want_pin        = pinned;
    bool     reserved_ssd    = false;
    bool     reserved_pin    = false;
    uint64_t expected_fbytes = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            want_pin = want_pin || it->second.ram_pinned || it->second.ssd_pinned;
        }
        const std::optional<uint64_t> fbytes = q4_ssd_file_bytes(payload.data.size());
        if (ssd_enabled_ && fbytes && *fbytes <= cfg_.ssd_max_bytes) {
            expected_fbytes = *fbytes;
            reserved_ssd    = reserve_ssd_quota_locked(key, expected_fbytes, want_pin, &reserved_pin);
        }
    }

    uint64_t ssd_file_bytes = 0;
    bool     stored_ssd     = false;
    if (reserved_ssd) {
        if (write_ssd_entry(key, payload, reserved_pin, &ssd_file_bytes).ok()) stored_ssd = true;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (reserved_ssd) {
        release_ssd_reservation_locked(key, expected_fbytes, reserved_pin);
    }
    insert_entry_locked(key, std::move(payload), ssd_file_bytes, stored_ssd, want_pin, reserved_pin);
    return Status::Ok();
}

Status Qwen4PrefixCache::lookup_raw(std::span<const int32_t> prompt_tokens, Q4PrefixPayload* out,
                                    Q4PrefixMatch* match) {
    if (out == nullptr || match == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: null lookup output");
    }
    *match = Q4PrefixMatch{};
    if (prompt_tokens.size() < 2u) return Status::Ok();

    // Candidate strict-prefix lengths (`0 < N < prompt_tokens.size()`), sorted descending.
    std::vector<uint32_t> cand_lens;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& [len, cnt] : len_counts_) {
            if (cnt > 0u && len > 0u && len < prompt_tokens.size()) cand_lens.push_back(len);
        }
    }

    for (uint32_t N : cand_lens) {
        const Hash256 key = compute_key(cfg_.build_fp, prompt_tokens.subspan(0, N));
        bool need_ssd = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = entries_.find(key);
            if (it == entries_.end()) continue;
            Entry& e = it->second;
            if (e.in_ram) {
                touch_ram_locked(e);
                *out                    = e.mem_payload;
                match->matched_tokens   = N;
                match->from_ram         = true;
                match->pinned           = e.ram_pinned || e.ssd_pinned;
                match->has_mtp_state    = (e.mem_payload.flags & kQ4PrefixFlagMtp) != 0u;
                match->has_dflash_state = (e.mem_payload.flags & kQ4PrefixFlagDFlash) != 0u;
                return Status::Ok();
            }
            need_ssd = e.in_ssd;
        }

        if (need_ssd && ssd_enabled_) {
            Q4PrefixPayload disk_payload;
            bool disk_pinned = false;
            uint64_t fbytes = 0;
            double secs = 0.0;
            if (read_ssd_entry(key, &disk_payload, &disk_pinned, &fbytes, &secs).ok() && disk_payload.token_count == N) {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = entries_.find(key);
                if (it != entries_.end()) touch_ssd_locked(it->second);
                const bool was_pinned = disk_pinned || (it != entries_.end() && (it->second.ssd_pinned || it->second.ram_pinned));
                match->matched_tokens   = N;
                match->from_ssd         = true;
                match->pinned           = was_pinned;
                match->ssd_bytes        = fbytes;
                match->ssd_secs         = secs;
                match->has_mtp_state    = (disk_payload.flags & kQ4PrefixFlagMtp) != 0u;
                match->has_dflash_state = (disk_payload.flags & kQ4PrefixFlagDFlash) != 0u;
                *out = disk_payload;
                const uint64_t dbytes = disk_payload.data.size();
                if (it != entries_.end() && !it->second.in_ram && cfg_.ram_max_bytes >= dbytes && dbytes > 0u) {
                    const bool pin_ram = was_pinned && (dbytes <= ram_pinned_cap());
                    evict_ram_for_locked(dbytes, pin_ram);
                    it = entries_.find(key);
                    if (it != entries_.end() && !it->second.in_ram) {
                        it->second.mem_payload = std::move(disk_payload);
                        it->second.in_ram      = true;
                        it->second.ram_pinned  = pin_ram;
                        ram_lru_.push_front(key);
                        it->second.ram_lru_it  = ram_lru_.begin();
                        ram_used_bytes_ += dbytes;
                        if (pin_ram) ram_pinned_bytes_ += dbytes;
                        match->pinned = it->second.ram_pinned || it->second.ssd_pinned;
                    }
                }
                return Status::Ok();
            } else {
                // Remove corrupt / vanished SSD entry from index cleanly.
                std::lock_guard<std::mutex> lk(mu_);
                auto it = entries_.find(key);
                if (it != entries_.end() && it->second.in_ssd) {
                    drop_ssd_locked(it->second, true);
                    erase_if_orphaned_locked(it);
                }
            }
        }
    }
    return Status::Ok();
}

Status Qwen4PrefixCache::capture(uint32_t slot, std::span<const int32_t> tokens, const Qwen4StatePool& pool,
                                 const Qwen4MtpDrafter* mtp, const Qwen4DFlashDrafter* dflash, bool pinned) {
    if (stage_.size() != cfg_.tp) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: no GPU staging buffers");
    }
    if (tokens.empty() || tokens.size() != pool.seq_len(slot)) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: capture length != pool.seq_len(slot)");
    }
    // Before any device -> host export: a skipped snapshot costs nothing.
    if (skip_short(tokens, pinned)) return Status::Ok();
    const uint32_t N = uint32_t(tokens.size());
    const uint64_t rbytes = pool.prefix_rank_bytes(N);

    Q4PrefixPayload p;
    p.token_count      = N;
    p.tp               = cfg_.tp;
    p.ple              = pool.ple_context(slot);
    p.rank_state_bytes = rbytes;
    if (pool.config().qsa_enabled) p.flags |= kQ4PrefixFlagQsa;

    p.data.reserve(rbytes * cfg_.tp + 65536u);
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        if (Status st = pool.export_slot_prefix_append(slot, r, stage_[r], &p.data); !st.ok()) return st;
    }

    if (mtp != nullptr && mtp->has_pending(slot) && mtp->pending_pos(slot) + 1u == N) {
        std::vector<uint8_t> mtmp;
        bool all_valid = true;
        bool consumed = false;
        uint32_t pos = 0;
        const size_t mark = p.data.size();
        for (uint32_t r = 0; r < cfg_.tp; ++r) {
            bool v = false;
            bool c = false;
            uint32_t mp = 0;
            if (!mtp->export_slot_pending(slot, r, stage_[r], &mtmp, &v, &c, &mp).ok() || !v) {
                all_valid = false;
                break;
            }
            if (r == 0u) {
                consumed = c;
                pos      = mp;
            }
            p.data.insert(p.data.end(), mtmp.begin(), mtmp.end());
        }
        if (all_valid) {
            p.flags |= kQ4PrefixFlagMtp;
            p.mtp_pending_valid = true;
            p.mtp_consumed      = consumed;
            p.mtp_pending_pos   = pos;
            p.mtp_rank_bytes    = mtp->pending_row_bytes();
        } else {
            p.data.resize(mark);
        }
    }

    if (dflash != nullptr && dflash->kv_len(slot) >= N) {
        std::vector<uint8_t> dtmp;
        if (dflash->export_slot_kv(slot, N, stage_[0], &dtmp).ok()) {
            p.flags |= kQ4PrefixFlagDFlash;
            p.dflash_rows  = N;
            p.dflash_bytes = dtmp.size();
            p.data.insert(p.data.end(), dtmp.begin(), dtmp.end());
        }
    }

    return put_raw(tokens, std::move(p), pinned);
}

Status Qwen4PrefixCache::lookup_and_restore(uint32_t slot, std::span<const int32_t> prompt_tokens, Qwen4StatePool& pool,
                                              Qwen4MtpDrafter* mtp, Qwen4DFlashDrafter* dflash, Q4PrefixMatch* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: null out");
    if (stage_.size() != cfg_.tp) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_prefix_cache: no GPU staging buffers");
    }

    Q4PrefixPayload p;
    if (Status st = lookup_raw(prompt_tokens, &p, out); !st.ok() || out->matched_tokens == 0u) return st;

    const uint32_t N = p.token_count;
    if (q4_payload_section_bytes(p, cfg_.tp) != std::optional<uint64_t>(p.data.size())) {
        *out = Q4PrefixMatch{};
        return Status::Err(ErrorCode::FormatError, "qwen4_prefix_cache: corrupt payload section sizes");
    }
    if (Status st = pool.ensure_capacity(slot, N); !st.ok()) {
        *out = Q4PrefixMatch{};
        return st;
    }

    uint64_t off = 0;
    for (uint32_t r = 0; r < cfg_.tp; ++r) {
        const std::span<const uint8_t> slice(p.data.data() + off, p.rank_state_bytes);
        if (Status st = pool.import_slot_prefix(slot, r, N, p.ple, stage_[r], slice); !st.ok()) {
            *out = Q4PrefixMatch{};
            return st;
        }
        off += p.rank_state_bytes;
    }

    if (mtp != nullptr && (p.flags & kQ4PrefixFlagMtp) != 0u && p.mtp_pending_valid) {
        bool ok = true;
        for (uint32_t r = 0; r < cfg_.tp; ++r) {
            const std::span<const uint8_t> slice(p.data.data() + off, p.mtp_rank_bytes);
            if (!mtp->import_slot_pending(slot, r, stage_[r], slice, true, p.mtp_consumed, p.mtp_pending_pos).ok()) {
                ok = false;
            }
            off += p.mtp_rank_bytes;
        }
        out->has_mtp_state = ok;
        if (!ok) mtp->rollback_slot(slot, 0u);
    } else if ((p.flags & kQ4PrefixFlagMtp) != 0u && p.mtp_pending_valid) {
        off += p.mtp_rank_bytes * cfg_.tp;
        out->has_mtp_state = false;
    } else {
        out->has_mtp_state = false;
    }

    if (dflash != nullptr && (p.flags & kQ4PrefixFlagDFlash) != 0u && p.dflash_rows >= N) {
        const std::span<const uint8_t> slice(p.data.data() + off, p.dflash_bytes);
        if (dflash->import_slot_kv(slot, N, stage_[0], slice).ok()) {
            out->has_dflash_state = true;
        } else {
            out->has_dflash_state = false;
            dflash->reset_slot_index(slot);
        }
        off += p.dflash_bytes;
    } else {
        out->has_dflash_state = false;
    }

    return Status::Ok();
}

} // namespace magneto::qwen4
