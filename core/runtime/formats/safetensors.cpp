// core/runtime/formats/safetensors.cpp — HF safetensors header index + zero-mmap `pread` streaming.
//
// Implements `SafetensorsIndex` (include/magneto/safetensors.hpp):
//   file layout (little-endian): u64 N | N bytes UTF-8 JSON header | data section.
// Every malformed input is a hard `ErrorCode::FormatError` (never guessed around):
//   header length bounds, JSON well-formedness, unknown dtype strings, `data_offsets` out of bounds /
//   overlapping / inconsistent with `numel * dtype_size`, duplicate tensor names (within and across
//   shards), and (directory mode) disagreement with `model.safetensors.index.json` `weight_map`.
// Files are never `mmap`ed: tensors are read with `pread` into pinned staging or a host arena.

#include "magneto/safetensors.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace magneto {

namespace {

namespace fs = std::filesystem;

Status format_err(const std::string& path, const std::string& what) {
    return Status::Err(ErrorCode::FormatError, "safetensors '" + path + "': " + what);
}

uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<uint64_t>(p[i]);
    return v;
}

// Full read of `n` bytes at `offset`; retries EINTR / short reads. Returns false on error or EOF.
bool pread_full(int fd, void* dst, uint64_t n, uint64_t offset, int* out_errno) {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, static_cast<size_t>(n - done), static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            *out_errno = errno;
            return false;
        }
        if (r == 0) {
            *out_errno = 0; // EOF
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

struct ParsedShard {
    SafetensorsFileInfo                file;
    std::vector<SafetensorsTensorInfo> tensors;
    int                                fd = -1;
};

void close_fd_list(std::vector<int>* fds) noexcept {
    for (int& fd : *fds) {
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
    fds->clear();
}

// Parses one shard. On failure closes the fd it opened and returns the error.
Status parse_shard(const std::string& path, uint32_t file_index, ParsedShard* out) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "safetensors: cannot open '" + path + "': " + std::strerror(errno));
    }
    struct FdGuard {
        explicit FdGuard(int f) noexcept : fd(f) {}
        ~FdGuard() { if (!release && fd >= 0) ::close(fd); }
        int  fd;
        bool release = false;
    } guard(fd);

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return Status::Err(ErrorCode::IoError, "safetensors: not a regular file: '" + path + "'");
    }
    const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
    if (file_bytes < 8) return format_err(path, "file shorter than the 8-byte header length prefix");

    uint8_t len_buf[8];
    int     err = 0;
    if (!pread_full(fd, len_buf, 8, 0, &err)) {
        return Status::Err(ErrorCode::IoError, "safetensors: cannot read header length of '" + path + "'");
    }
    const uint64_t N = read_u64_le(len_buf);
    if (N == 0 || N > kSafetensorsMaxHeaderBytes) {
        return format_err(path, "header length " + std::to_string(N) + " out of bounds");
    }
    if (N > file_bytes - 8) {
        return format_err(path, "header length " + std::to_string(N) + " exceeds file size");
    }

    std::string header(static_cast<size_t>(N), '\0');
    if (!pread_full(fd, header.data(), N, 8, &err)) {
        return Status::Err(ErrorCode::IoError, "safetensors: cannot read header of '" + path + "'");
    }

    const uint64_t data_offset = 8 + N;
    const uint64_t data_bytes  = file_bytes - data_offset;

    ParsedShard shard;
    shard.file.path         = path;
    shard.file.file_bytes   = file_bytes;
    shard.file.header_bytes = N;
    shard.file.data_offset  = data_offset;

    std::set<std::string> seen;
    try {
        simdjson::ondemand::parser parser;
        simdjson::padded_string    json(header.data(), header.size());
        simdjson::ondemand::document doc = parser.iterate(json);
        simdjson::ondemand::object   root = doc.get_object();

        for (auto field : root) {
            std::string_view key_sv = field.unescaped_key();
            const std::string key(key_sv);
            simdjson::ondemand::value val = field.value();

            if (key == "__metadata__") {
                simdjson::ondemand::object md = val.get_object();
                for (auto mf : md) {
                    std::string_view mk = mf.unescaped_key();
                    const std::string mkey(mk);
                    std::string_view mv = mf.value().get_string();
                    shard.file.metadata[mkey] = std::string(mv);
                }
                continue;
            }

            if (!seen.insert(key).second) {
                return format_err(path, "duplicate tensor name '" + key + "' in header");
            }

            simdjson::ondemand::object t = val.get_object();
            SafetensorsTensorInfo info;
            info.name       = key;
            info.file_index = file_index;

            std::string_view dtype_sv = t.find_field_unordered("dtype").get_string();
            info.dtype = parse_safetensors_dtype(dtype_sv);
            if (info.dtype == SafetensorsDType::Unknown) {
                return format_err(path, "tensor '" + key + "' has unknown dtype '" + std::string(dtype_sv) + "'");
            }

            simdjson::ondemand::array shape = t.find_field_unordered("shape").get_array();
            for (auto d : shape) {
                const uint64_t dim = d.get_uint64();
                info.shape.push_back(dim);
            }

            simdjson::ondemand::array offs = t.find_field_unordered("data_offsets").get_array();
            std::vector<uint64_t> ov;
            for (auto o : offs) {
                const uint64_t v = o.get_uint64();
                ov.push_back(v);
            }
            if (ov.size() != 2) {
                return format_err(path, "tensor '" + key + "' data_offsets must have exactly 2 entries");
            }
            info.data_begin = ov[0];
            info.data_end   = ov[1];

            if (info.data_end < info.data_begin) {
                return format_err(path, "tensor '" + key + "' has data_offsets end < begin");
            }
            if (info.data_end > data_bytes) {
                return format_err(path, "tensor '" + key + "' data_offsets exceed the data section");
            }

            // end - begin must equal numel * dtype_size (overflow-checked).
            uint64_t numel = 1;
            bool     overflow = false;
            for (uint64_t dim : info.shape) {
                if (dim != 0 && numel > std::numeric_limits<uint64_t>::max() / dim) {
                    overflow = true;
                    break;
                }
                numel *= dim;
            }
            const uint64_t esz = safetensors_dtype_size(info.dtype);
            if (overflow || (esz != 0 && numel > std::numeric_limits<uint64_t>::max() / esz) ||
                numel * esz != info.data_end - info.data_begin) {
                return format_err(path, "tensor '" + key + "' data_offsets size != numel * dtype_size");
            }

            info.file_offset = data_offset + info.data_begin;
            shard.tensors.push_back(std::move(info));
        }
    } catch (const simdjson::simdjson_error& e) {
        return format_err(path, std::string("malformed JSON header: ") + e.what());
    } catch (const std::exception& e) {
        return format_err(path, std::string("header parse failure: ") + e.what());
    }

    // Offsets must be non-overlapping (sorted by data_begin; empty tensors may share an offset).
    std::sort(shard.tensors.begin(), shard.tensors.end(),
              [](const SafetensorsTensorInfo& a, const SafetensorsTensorInfo& b) {
                  if (a.data_begin != b.data_begin) return a.data_begin < b.data_begin;
                  return a.data_end < b.data_end;
              });
    uint64_t prev_end = 0;
    for (const auto& t : shard.tensors) {
        if (t.data_begin < prev_end) {
            return format_err(path, "tensor '" + t.name + "' overlaps a previous tensor");
        }
        prev_end = std::max(prev_end, t.data_end);
    }

    shard.file.num_tensors = static_cast<uint32_t>(shard.tensors.size());
    shard.fd               = fd;
    guard.release          = true;
    *out                   = std::move(shard);
    return Status::Ok();
}

// Reads `model.safetensors.index.json` -> weight_map (tensor name -> shard file name).
Status read_weight_map(const std::string& index_path, std::map<std::string, std::string>* out) {
    try {
        simdjson::padded_string json = simdjson::padded_string::load(index_path);
        simdjson::ondemand::parser parser;
        simdjson::ondemand::document doc = parser.iterate(json);
        simdjson::ondemand::object root = doc.get_object();
        simdjson::ondemand::object wm = root.find_field_unordered("weight_map").get_object();
        for (auto f : wm) {
            std::string_view k = f.unescaped_key();
            const std::string key(k);
            std::string_view v = f.value().get_string();
            (*out)[key] = std::string(v);
        }
    } catch (const simdjson::simdjson_error& e) {
        return format_err(index_path, std::string("malformed index JSON: ") + e.what());
    } catch (const std::exception& e) {
        return format_err(index_path, std::string("index parse failure: ") + e.what());
    }
    return Status::Ok();
}

} // namespace

// ============================================================================
// Lifetime
// ============================================================================

SafetensorsIndex::~SafetensorsIndex() {
    close_fd_list(&fds_);
}

SafetensorsIndex::SafetensorsIndex(SafetensorsIndex&& other) noexcept
    : files_(std::move(other.files_)),
      fds_(std::move(other.fds_)),
      tensors_(std::move(other.tensors_)),
      by_name_(std::move(other.by_name_)) {
    other.fds_.clear();
    other.files_.clear();
    other.tensors_.clear();
    other.by_name_.clear();
}

SafetensorsIndex& SafetensorsIndex::operator=(SafetensorsIndex&& other) noexcept {
    if (this != &other) {
        close_fd_list(&fds_);
        files_   = std::move(other.files_);
        fds_     = std::move(other.fds_);
        tensors_ = std::move(other.tensors_);
        by_name_ = std::move(other.by_name_);
        other.fds_.clear();
        other.files_.clear();
        other.tensors_.clear();
        other.by_name_.clear();
    }
    return *this;
}

// ============================================================================
// Loading
// ============================================================================

Status SafetensorsIndex::load_file_header(const std::string& path, SafetensorsIndex* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "SafetensorsIndex::load_file_header: null out");
    }
    ParsedShard shard;
    if (Status st = parse_shard(path, 0, &shard); !st.ok()) return st;

    SafetensorsIndex idx;
    idx.files_.push_back(std::move(shard.file));
    idx.fds_.push_back(shard.fd);
    idx.tensors_ = std::move(shard.tensors);
    for (size_t i = 0; i < idx.tensors_.size(); ++i) {
        idx.by_name_.emplace(idx.tensors_[i].name, static_cast<uint32_t>(i));
    }
    *out = std::move(idx);
    return Status::Ok();
}

Status SafetensorsIndex::load_directory_index(const std::string& dir, SafetensorsIndex* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "SafetensorsIndex::load_directory_index: null out");
    }
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return Status::Err(ErrorCode::IoError, "safetensors: not a directory: '" + dir + "'");
    }

    // Optional HF shard index.
    const fs::path index_path = fs::path(dir) / "model.safetensors.index.json";
    std::map<std::string, std::string> weight_map;
    const bool has_index = fs::is_regular_file(index_path, ec);
    std::set<std::string> shard_names;
    if (has_index) {
        if (Status st = read_weight_map(index_path.string(), &weight_map); !st.ok()) return st;
        for (const auto& kv : weight_map) shard_names.insert(kv.second);
        if (shard_names.empty()) {
            return format_err(index_path.string(), "weight_map is empty");
        }
    } else {
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shard_names.insert(entry.path().filename().string());
            }
        }
        if (shard_names.empty()) {
            return Status::Err(ErrorCode::IoError, "safetensors: no *.safetensors files in '" + dir + "'");
        }
    }

    SafetensorsIndex idx;
    std::vector<ParsedShard> shards;
    shards.reserve(shard_names.size());
    uint32_t file_index = 0;
    for (const std::string& name : shard_names) {
        // Reject path traversal in index-provided shard names.
        if (name.empty() || name.find('/') != std::string::npos || name.find("..") != std::string::npos) {
            for (auto& s : shards) {
                if (s.fd >= 0) ::close(s.fd);
            }
            return format_err(index_path.string(), "invalid shard file name '" + name + "'");
        }
        ParsedShard shard;
        Status      st = parse_shard((fs::path(dir) / name).string(), file_index, &shard);
        if (!st.ok()) {
            for (auto& s : shards) {
                if (s.fd >= 0) ::close(s.fd);
            }
            return st;
        }
        shards.push_back(std::move(shard));
        ++file_index;
    }

    // Assemble (take ownership of fds first so any error path below closes them via idx dtor).
    for (auto& s : shards) {
        idx.files_.push_back(std::move(s.file));
        idx.fds_.push_back(s.fd);
        s.fd = -1;
    }
    std::set<std::string> names_seen;
    for (auto& s : shards) {
        for (auto& t : s.tensors) {
            if (!names_seen.insert(t.name).second) {
                return format_err(dir, "duplicate tensor name '" + t.name + "' across shards");
            }
            idx.tensors_.push_back(std::move(t));
        }
    }
    std::sort(idx.tensors_.begin(), idx.tensors_.end(),
              [](const SafetensorsTensorInfo& a, const SafetensorsTensorInfo& b) {
                  if (a.file_index != b.file_index) return a.file_index < b.file_index;
                  return a.data_begin < b.data_begin;
              });
    for (size_t i = 0; i < idx.tensors_.size(); ++i) {
        idx.by_name_.emplace(idx.tensors_[i].name, static_cast<uint32_t>(i));
    }

    // Agreement with the HF index (both directions).
    if (has_index) {
        for (const auto& kv : weight_map) {
            auto it = idx.by_name_.find(kv.first);
            if (it == idx.by_name_.end()) {
                return format_err(index_path.string(), "weight_map lists '" + kv.first + "' but no shard contains it");
            }
            const SafetensorsTensorInfo& t = idx.tensors_[it->second];
            if (fs::path(idx.files_[t.file_index].path).filename().string() != kv.second) {
                return format_err(index_path.string(), "tensor '" + kv.first + "' lives in a different shard than weight_map says");
            }
        }
        if (idx.tensors_.size() != weight_map.size()) {
            for (const auto& t : idx.tensors_) {
                if (weight_map.find(t.name) == weight_map.end()) {
                    return format_err(index_path.string(), "tensor '" + t.name + "' is missing from weight_map");
                }
            }
        }
    }

    *out = std::move(idx);
    return Status::Ok();
}

// ============================================================================
// Lookup & reads
// ============================================================================

const SafetensorsTensorInfo* SafetensorsIndex::find(std::string_view name) const noexcept {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) return nullptr;
    return &tensors_[it->second];
}

Status SafetensorsIndex::pread_tensor(const SafetensorsTensorInfo& info,
                                      void* dst,
                                      uint64_t bytes,
                                      uint64_t offset_in_tensor) const {
    if (info.file_index >= fds_.size() || fds_[info.file_index] < 0) {
        return Status::Err(ErrorCode::InvalidArgument, "SafetensorsIndex::pread_tensor: tensor '" + info.name +
                                                           "' does not belong to an open shard");
    }
    const uint64_t nbytes = info.nbytes();
    if (offset_in_tensor > nbytes || bytes > nbytes - offset_in_tensor) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "SafetensorsIndex::pread_tensor: range overflow for tensor '" + info.name + "'");
    }
    if (bytes == 0) return Status::Ok();
    if (dst == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "SafetensorsIndex::pread_tensor: null dst");
    }
    int err = 0;
    if (!pread_full(fds_[info.file_index], dst, bytes, info.file_offset + offset_in_tensor, &err)) {
        if (err == 0) {
            return Status::Err(ErrorCode::IoError, "safetensors: unexpected EOF reading tensor '" + info.name + "'");
        }
        return Status::Err(ErrorCode::IoError,
                           "safetensors: pread failed for tensor '" + info.name + "': " + std::strerror(err));
    }
    return Status::Ok();
}

Status SafetensorsIndex::stream_tensor_to_device(const SafetensorsTensorInfo& info,
                                                 HipStream& stream,
                                                 const PinnedView& staging,
                                                 const DeviceView& dst,
                                                 uint64_t offset_in_tensor,
                                                 uint64_t bytes) const {
    const uint64_t nbytes = info.nbytes();
    if (offset_in_tensor > nbytes) {
        return Status::Err(ErrorCode::InvalidArgument, "stream_tensor_to_device: offset beyond tensor '" + info.name + "'");
    }
    if (bytes == UINT64_MAX) bytes = nbytes - offset_in_tensor;
    if (bytes > nbytes - offset_in_tensor) {
        return Status::Err(ErrorCode::InvalidArgument, "stream_tensor_to_device: range overflow for tensor '" + info.name + "'");
    }
    if (bytes == 0) return Status::Ok();
    if (!dst.valid() || dst.size < bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "stream_tensor_to_device: destination too small for '" + info.name + "'");
    }
    const uint64_t half = staging.size / 2;
    if (!staging.valid() || half == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "stream_tensor_to_device: staging buffer must hold >= 2 bytes");
    }

    // Two staging halves; an event per half guards reuse while its upload may still be in flight.
    std::unique_ptr<HipEvent> ev[2];
    for (auto& e : ev) {
        if (Status st = HipEvent::create(false, &e); !st.ok()) return st;
    }
    bool inflight[2] = {false, false};

    uint64_t done = 0;
    uint32_t h    = 0;
    Status   result = Status::Ok();
    while (done < bytes) {
        if (inflight[h]) {
            if (Status st = ev[h]->synchronize(); !st.ok()) { result = st; break; }
            inflight[h] = false;
        }
        const uint64_t chunk = std::min<uint64_t>(half, bytes - done);
        const PinnedView half_view = staging.slice(static_cast<uint64_t>(h) * half, chunk);
        if (Status st = pread_tensor(info, half_view.host_ptr, chunk, offset_in_tensor + done); !st.ok()) {
            result = st;
            break;
        }
        if (Status st = stream.upload_async(half_view, dst.slice(done, chunk), chunk); !st.ok()) {
            result = st;
            break;
        }
        if (Status st = stream.record_event(*ev[h]); !st.ok()) { result = st; break; }
        inflight[h] = true;
        done += chunk;
        h ^= 1u;
    }

    // Always drain the stream before returning (staging must not be reused mid-flight).
    if (Status st = stream.synchronize(); !st.ok() && result.ok()) result = st;
    return result;
}

} // namespace magneto
