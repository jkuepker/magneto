// core/runtime/model_registry.cpp — checkpoint auto-detection (`probe_model`, see include/magneto/model.hpp).
//
// `ModelRegistry` itself is header-only (model.hpp); this TU implements the data-driven probe:
//   1. Regular file with magic "DYNAMO01"                      -> {Inkling2, Dynamo}
//   2. Regular file with prefix "FITQ" (or dir w/ one *.fitq)   -> header JSON meta.model.model_type
//   2b. FITQ 2.0: `fitq_manifest.json` (or dir holding it)      -> meta.model.model_type / config
//   3. Directory with config.json                               -> model_type / text_config.model_type
//   Anything else -> ErrorCode::Unsupported (never guess).

#include "magneto/model.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace magneto {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMaxFitqHeaderBytes = 128ULL << 20;

// Maps a checkpoint `model_type` string to an arch. Returns false when unrecognized.
bool arch_from_model_type(std::string_view model_type, ModelArch* out) noexcept {
    if (model_type == "inkling2_loop") { *out = ModelArch::Inkling2; return true; }
    if (model_type == "qwen4_moe" || model_type == "qwen4_moe_text") { *out = ModelArch::Qwen4; return true; }
    if (model_type == "nemochonk" || model_type == "mistral_large5" || model_type == "mistral5_nemochonk") {
        *out = ModelArch::NemoChonk;
        return true;
    }
    if (model_type == "muse_glimmer" || model_type == "muse_glimmer_text") {
        *out = ModelArch::MuseGlimmer;
        return true;
    }
    return false;
}

bool read_full(int fd, void* dst, uint64_t n, uint64_t offset) {
    auto*    p    = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, static_cast<size_t>(n - done), static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

struct FdCloser {
    explicit FdCloser(int f) noexcept : fd(f) {}
    ~FdCloser() { if (fd >= 0) ::close(fd); }
    FdCloser(const FdCloser&) = delete;
    FdCloser& operator=(const FdCloser&) = delete;
    int fd;
};

// FITQ container: 16 B prefix ("FITQ", u32 version, u64 H) + H bytes of canonical JSON (space padded).
// Only `meta.model.model_type` is read here (full integrity validation lives in `FitqFile::open`).
Status probe_fitq_file(const std::string& path, ModelProbe* out) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "probe_model: cannot open '" + path + "': " + std::strerror(errno));
    }
    FdCloser closer(fd);

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return Status::Err(ErrorCode::IoError, "probe_model: not a regular file: '" + path + "'");
    }
    const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
    if (file_bytes < 16) {
        return Status::Err(ErrorCode::FormatError, "probe_model: FITQ file too short: '" + path + "'");
    }
    uint8_t prefix[16];
    if (!read_full(fd, prefix, 16, 0)) {
        return Status::Err(ErrorCode::IoError, "probe_model: cannot read FITQ prefix of '" + path + "'");
    }
    if (std::memcmp(prefix, "FITQ", 4) != 0) {
        return Status::Err(ErrorCode::FormatError, "probe_model: bad FITQ magic in '" + path + "'");
    }
    uint64_t H = 0;
    for (int i = 7; i >= 0; --i) H = (H << 8) | static_cast<uint64_t>(prefix[8 + i]);
    if (H == 0 || H > kMaxFitqHeaderBytes || H > file_bytes - 16) {
        return Status::Err(ErrorCode::FormatError, "probe_model: invalid FITQ header length in '" + path + "'");
    }

    std::string header(static_cast<size_t>(H), '\0');
    if (!read_full(fd, header.data(), H, 16)) {
        return Status::Err(ErrorCode::IoError, "probe_model: cannot read FITQ header of '" + path + "'");
    }
    size_t json_len = header.size();
    while (json_len > 0 && header[json_len - 1] == ' ') --json_len;

    std::string model_type;
    try {
        simdjson::ondemand::parser   parser;
        simdjson::padded_string      json(header.data(), json_len);
        simdjson::ondemand::document doc  = parser.iterate(json);
        simdjson::ondemand::object   root = doc.get_object();
        simdjson::ondemand::object   meta = root.find_field_unordered("meta").get_object();
        simdjson::ondemand::object   model = meta.find_field_unordered("model").get_object();
        std::string_view             mt = model.find_field_unordered("model_type").get_string();
        model_type.assign(mt.data(), mt.size());
    } catch (const simdjson::simdjson_error& e) {
        return Status::Err(ErrorCode::Unsupported,
                           "probe_model: FITQ header of '" + path + "' has no readable meta.model.model_type (" +
                               e.what() + ")");
    }

    ModelArch arch{};
    if (!arch_from_model_type(model_type, &arch)) {
        return Status::Err(ErrorCode::Unsupported,
                           "probe_model: unsupported FITQ model_type '" + model_type + "' in '" + path + "'");
    }
    out->arch       = arch;
    out->kind       = CheckpointKind::Fitq;
    out->model_type = model_type;
    out->root       = path;
    return Status::Ok();
}

// HF directory: config.json `model_type`, falling back to `text_config.model_type` (multimodal wrappers).
Status probe_hf_config(const std::string& dir, const std::string& config_path, ModelProbe* out) {
    std::string top_type;
    std::string text_type;
    try {
        simdjson::padded_string      json = simdjson::padded_string::load(config_path);
        simdjson::ondemand::parser   parser;
        simdjson::ondemand::document doc  = parser.iterate(json);
        simdjson::ondemand::object   root = doc.get_object();
        for (auto field : root) {
            std::string_view key = field.unescaped_key();
            if (key == "model_type") {
                simdjson::ondemand::value v = field.value();
                if (v.type() == simdjson::ondemand::json_type::string) {
                    std::string_view s = v.get_string();
                    top_type.assign(s.data(), s.size());
                }
            } else if (key == "text_config") {
                simdjson::ondemand::value v = field.value();
                if (v.type() == simdjson::ondemand::json_type::object) {
                    simdjson::ondemand::object tc = v.get_object();
                    for (auto tf : tc) {
                        std::string_view tk = tf.unescaped_key();
                        if (tk == "model_type") {
                            simdjson::ondemand::value tv = tf.value();
                            if (tv.type() == simdjson::ondemand::json_type::string) {
                                std::string_view s = tv.get_string();
                                text_type.assign(s.data(), s.size());
                            }
                        }
                    }
                }
            }
        }
    } catch (const simdjson::simdjson_error& e) {
        return Status::Err(ErrorCode::FormatError,
                           "probe_model: cannot parse '" + config_path + "': " + e.what());
    }

    ModelArch arch{};
    if (!top_type.empty() && arch_from_model_type(top_type, &arch)) {
        out->model_type = top_type;
    } else if (!text_type.empty() && arch_from_model_type(text_type, &arch)) {
        out->model_type = text_type;
    } else {
        return Status::Err(ErrorCode::Unsupported,
                           "probe_model: unsupported model_type '" + (top_type.empty() ? text_type : top_type) +
                               "' in '" + config_path + "'");
    }
    out->arch = arch;
    out->kind = CheckpointKind::HfSafetensors;
    out->root = dir;
    return Status::Ok();
}

// FITQ 2.0: `meta.model.model_type`, then `meta.model.config`, then the sibling `config.json`. Integrity
// is validated by `Fitq2Checkpoint::open`, not here.
Status probe_fitq2(const fs::path& manifest, const std::string& root, ModelProbe* out) {
    std::string candidates[3];
    try {
        simdjson::padded_string  json = simdjson::padded_string::load(manifest.string());
        simdjson::dom::parser    parser;
        simdjson::dom::element   doc = parser.parse(json);
        simdjson::dom::object    model;
        if (doc["meta"]["model"].get(model) == simdjson::SUCCESS) {
            std::string_view v;
            if (model["model_type"].get(v) == simdjson::SUCCESS) candidates[0] = v;
            if (model["config"]["model_type"].get(v) == simdjson::SUCCESS) candidates[1] = v;
        }
    } catch (const simdjson::simdjson_error& e) {
        return Status::Err(ErrorCode::FormatError,
                           "probe_model: cannot parse '" + manifest.string() + "': " + e.what());
    }

    ModelArch arch{};
    for (int i = 0; i < 2; ++i) {
        if (!candidates[i].empty() && arch_from_model_type(candidates[i], &arch)) {
            out->arch       = arch;
            out->kind       = CheckpointKind::Fitq2;
            out->model_type = candidates[i];
            out->root       = root;
            return Status::Ok();
        }
    }
    std::error_code ec;
    const fs::path  config = manifest.parent_path() / "config.json";
    if (fs::is_regular_file(config, ec)) {
        if (Status st = probe_hf_config(root, config.string(), out); !st.ok()) return st;
        out->kind = CheckpointKind::Fitq2;
        return Status::Ok();
    }
    return Status::Err(ErrorCode::Unsupported,
                       "probe_model: unsupported FITQ 2.0 model_type '" + candidates[0] + "' in '" +
                           manifest.string() + "'");
}

// Mistral consolidated directory (`params.json` with `hybrid_layer_pattern` / `gdp` / `wide_residual`).
Status probe_mistral_params(const std::string& dir, const std::string& params_path, ModelProbe* out) {
    bool has_hybrid_pattern = false;
    bool has_gdp            = false;
    bool has_wide_residual  = false;
    std::string explicit_model_type;
    try {
        simdjson::padded_string      json = simdjson::padded_string::load(params_path);
        simdjson::ondemand::parser   parser;
        simdjson::ondemand::document doc  = parser.iterate(json);
        simdjson::ondemand::object   root = doc.get_object();
        for (auto field : root) {
            std::string_view key = field.unescaped_key();
            if (key == "model_type") {
                simdjson::ondemand::value v = field.value();
                if (v.type() == simdjson::ondemand::json_type::string) {
                    std::string_view s = v.get_string();
                    explicit_model_type.assign(s.data(), s.size());
                }
            } else if (key == "hybrid_layer_pattern") {
                has_hybrid_pattern = true;
            } else if (key == "gdp") {
                has_gdp = true;
            } else if (key == "wide_residual") {
                has_wide_residual = true;
            }
        }
    } catch (const simdjson::simdjson_error& e) {
        return Status::Err(ErrorCode::FormatError,
                           "probe_model: cannot parse '" + params_path + "': " + e.what());
    }

    if (!explicit_model_type.empty()) {
        ModelArch arch{};
        if (arch_from_model_type(explicit_model_type, &arch)) {
            out->arch       = arch;
            out->kind       = CheckpointKind::HfSafetensors;
            out->model_type = explicit_model_type;
            out->root       = dir;
            return Status::Ok();
        }
    }

    if (has_hybrid_pattern && (has_gdp || has_wide_residual)) {
        out->arch       = ModelArch::NemoChonk;
        out->kind       = CheckpointKind::HfSafetensors;
        out->model_type = "nemochonk";
        out->root       = dir;
        return Status::Ok();
    }

    return Status::Err(ErrorCode::Unsupported,
                       "probe_model: params.json in '" + dir + "' is not a recognized NemoChonk/Mistral5 checkpoint");
}

} // namespace

Status probe_model(const std::string& path, ModelProbe* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "probe_model: null out pointer");
    }
    if (path.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "probe_model: empty model path");
    }

    std::error_code ec;
    const fs::path  p(path);
    const fs::file_status fst = fs::status(p, ec);
    if (ec || !fs::exists(fst)) {
        return Status::Err(ErrorCode::IoError, "probe_model: path does not exist: '" + path + "'");
    }

    ModelProbe probe;

    if (fs::is_regular_file(fst) && p.filename() == "fitq_manifest.json") {
        if (Status st = probe_fitq2(p, path, &probe); !st.ok()) return st;
        *out = std::move(probe);
        return Status::Ok();
    }

    if (fs::is_regular_file(fst)) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return Status::Err(ErrorCode::IoError, "probe_model: cannot open '" + path + "': " + std::strerror(errno));
        }
        FdCloser closer(fd);
        uint8_t magic[8] = {};
        size_t  got = 0;
        while (got < sizeof(magic)) {
            const ssize_t n = ::pread(fd, magic + got, sizeof(magic) - got, static_cast<off_t>(got));
            if (n > 0) {
                got += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        if (got >= 8 && std::memcmp(magic, "DYNAMO01", 8) == 0) {
            probe.arch       = ModelArch::Inkling2;
            probe.kind       = CheckpointKind::Dynamo;
            probe.model_type = "inkling2_loop";
            probe.root       = path;
            *out             = std::move(probe);
            return Status::Ok();
        }
        if (got >= 4 && std::memcmp(magic, "FITQ", 4) == 0) {
            if (Status st = probe_fitq_file(path, &probe); !st.ok()) return st;
            *out = std::move(probe);
            return Status::Ok();
        }
        return Status::Err(ErrorCode::Unsupported,
                           "probe_model: '" + path + "' is not a .dynamo (DYNAMO01) or FITQ file");
    }

    if (fs::is_directory(fst)) {
        // A directory holding exactly one *.fitq is a FITQ checkpoint (checked before config.json since
        // FITQ folders may also carry a copy of the source config).
        std::vector<fs::path> fitq_files;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".fitq") {
                fitq_files.push_back(entry.path());
            }
        }
        const fs::path manifest = p / "fitq_manifest.json";
        if (fs::is_regular_file(manifest, ec)) {
            if (!fitq_files.empty()) {
                return Status::Err(ErrorCode::Unsupported,
                                   "probe_model: '" + path + "' contains both fitq_manifest.json and *.fitq");
            }
            if (Status st = probe_fitq2(manifest, path, &probe); !st.ok()) return st;
            *out = std::move(probe);
            return Status::Ok();
        }
        if (fitq_files.size() == 1) {
            if (Status st = probe_fitq_file(fitq_files[0].string(), &probe); !st.ok()) return st;
            *out = std::move(probe);
            return Status::Ok();
        }
        if (fitq_files.size() > 1) {
            return Status::Err(ErrorCode::Unsupported,
                               "probe_model: '" + path + "' contains more than one *.fitq file");
        }

        const fs::path config = p / "config.json";
        if (fs::is_regular_file(config, ec)) {
            if (Status st = probe_hf_config(path, config.string(), &probe); !st.ok()) return st;
            *out = std::move(probe);
            return Status::Ok();
        }
        const fs::path params = p / "params.json";
        if (fs::is_regular_file(params, ec)) {
            if (Status st = probe_mistral_params(path, params.string(), &probe); !st.ok()) return st;
            *out = std::move(probe);
            return Status::Ok();
        }
        return Status::Err(ErrorCode::Unsupported,
                           "probe_model: directory '" + path + "' has no fitq_manifest.json, single *.fitq, config.json, or params.json");
    }

    return Status::Err(ErrorCode::Unsupported, "probe_model: '" + path + "' is not a file or directory");
}

} // namespace magneto
