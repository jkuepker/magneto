#include "qwen4/weights_exl3.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string_view>
#include <thread>
#include <unordered_set>

namespace magneto::qwen4 {

namespace {
// File-local short names for the pinned public types.
using Qwen4Exl3Shards = Qwen4Exl3ShardIndex;
using Qwen4Exl3Plan   = Qwen4Exl3LoadPlan;
} // namespace

// ---------------------------------------------------------------------------------------------------------
// Pure CPU helpers

uint16_t exl3_f16_to_bf16_rne(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t       m = h & 0x3FFu;
    uint32_t       u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else { // subnormal f16 -> normal f32
            uint32_t sh = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++sh; }
            m &= 0x3FFu;
            u = s | ((113u - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        if (m != 0) return static_cast<uint16_t>(((s | 0x7F800000u | (m << 13)) >> 16) | 0x0040u); // quiet NaN
        u = s | 0x7F800000u;
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

namespace {

// Exact F16 bits -> F32 bits (subnormals normalized; Inf / NaN payload kept).
uint32_t f16_bits_to_f32_bits(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t       m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return s;
        uint32_t sh = 0;
        while ((m & 0x400u) == 0) { m <<= 1; ++sh; }
        m &= 0x3FFu;
        return s | ((113u - sh) << 23) | (m << 13);
    }
    if (e == 31) return s | 0x7F800000u | (m << 13);
    return s | ((e + 112u) << 23) | (m << 13);
}

uint16_t f32_bits_to_bf16_rne(uint32_t u) noexcept {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

void exl3_int8_w32_dequant_bf16(const int8_t* q, const uint16_t* scale_f16, uint64_t groups, uint16_t* out) noexcept {
    // Byte-wise loads / stores: the staging layout only guarantees even offsets, not a typed-object alias.
    const auto* const sp = reinterpret_cast<const uint8_t*>(scale_f16);
    auto* const       op = reinterpret_cast<uint8_t*>(out);
    for (uint64_t g = 0; g < groups; ++g) {
        uint16_t h;
        std::memcpy(&h, sp + g * 2, 2);
        const uint32_t sb = f16_bits_to_f32_bits(h);
        float          sc;
        std::memcpy(&sc, &sb, 4);
        const int8_t* const qg = q + g * kExl3Int8GroupSize;
        uint8_t* const      og = op + g * kExl3Int8GroupSize * 2;
        for (uint32_t i = 0; i < kExl3Int8GroupSize; ++i) {
            const float v = sc * static_cast<float>(qg[i]); // exact in FP32 (11-bit x 7-bit significands)
            uint32_t    u;
            std::memcpy(&u, &v, 4);
            const uint16_t b = f32_bits_to_bf16_rne(u);
            std::memcpy(og + i * 2, &b, 2);
        }
    }
}

Exl3Window exl3_rowsplit_trellis_window(uint64_t K, uint64_t N, uint32_t k_bits, uint32_t tp, uint32_t rank) noexcept {
    const uint64_t cols = (N / tp / 16) * (16ULL * k_bits);
    return Exl3Window{0, K / 16, uint64_t(rank) * cols, cols};
}

Exl3Range exl3_colsplit_trellis_range(uint64_t K, uint64_t N, uint32_t k_bits, uint32_t tp, uint32_t rank) noexcept {
    const uint64_t row_el = (N / 16) * (16ULL * k_bits);
    const uint64_t rows   = (K / 16) / tp;
    return Exl3Range{uint64_t(rank) * rows * row_el, rows * row_el};
}

Exl3Range exl3_slice_vec(uint64_t total, uint32_t tp, uint32_t rank) noexcept {
    const uint64_t per = total / tp;
    return Exl3Range{uint64_t(rank) * per, per};
}

std::vector<Exl3Range> exl3_qkv_windows(std::span<const std::pair<uint64_t, uint64_t>> segments, uint32_t tp,
                                        uint32_t rank) {
    std::vector<Exl3Range> w;
    w.reserve(segments.size());
    for (const auto& g : segments) {
        const uint64_t per = g.second / tp;
        w.push_back(Exl3Range{g.first + uint64_t(rank) * per, per});
    }
    return w;
}

void exl3_pack_trellis_cols_cpu(const int16_t* src, uint64_t Kt, uint64_t Nt, uint32_t W,
                                std::span<const Exl3Range> windows, int16_t* dst) noexcept {
    for (uint64_t kt = 0; kt < Kt; ++kt) {
        for (const Exl3Range& w : windows) {
            const uint64_t n = (w.count / 16) * W;
            std::memcpy(dst, src + (kt * Nt + w.begin / 16) * W, n * sizeof(int16_t));
            dst += n;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Shards

namespace {
Status exl3_err(ErrorCode c, const std::string& m) { return Status::Err(c, "qwen4 exl3: " + m); }
bool   starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t(255); }

// Trellis codebook ids (== `magneto::kernels::Exl3LinearView::codebook`).
constexpr uint8_t kCodebookMul1  = 2u; // 0x83DCD12D
constexpr uint8_t kCodebookMul24 = 3u; // 0x00DCD12D (EXL3-INT8)

// True for the textual spellings of the EXL3-INT8 `mul24` codebook (ASCII case-insensitive).
bool is_mul24_name(std::string_view s) {
    std::string t(s);
    for (char& c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return t == "mul24" || t == "exl3_int8";
}

// Checkpoint-wide default codebook from `config.json` `quantization_config` (top level or inside `text_config`):
//   `"codebook"`: "mul24" / "exl3_int8" (string) or 3 (integer), or `"quant_method": "exl3_int8"`  ->  3u.
// The same rule applies to a sibling `quantization_config.json`, whose ROOT object is the quantization config
// (exllamav3 layout) or wraps it under "quantization_config".
// A missing / unreadable / malformed file, or anything else -> 2u (`mul1`), so legacy checkpoints are unchanged.

// True when ONE `quantization_config` object names the `mul24` codebook.
bool quant_object_names_mul24(const simdjson::dom::object& q) {
    for (auto kv : q) {
        const simdjson::dom::element v = kv.value;
        if (v.type() == simdjson::dom::element_type::STRING) {
            std::string_view sv;
            if ((kv.key == "codebook" || kv.key == "quant_method") && v.get(sv) == simdjson::SUCCESS && is_mul24_name(sv))
                return true;
        } else if (v.type() == simdjson::dom::element_type::INT64 && kv.key == "codebook") {
            int64_t n = 0;
            if (v.get(n) == simdjson::SUCCESS && n == 3) return true;
        } else if (v.type() == simdjson::dom::element_type::UINT64 && kv.key == "codebook") {
            uint64_t n = 0;
            if (v.get(n) == simdjson::SUCCESS && n == 3u) return true;
        }
    }
    return false;
}

// `root.quantization_config` when it is an object.
bool child_quant_object(const simdjson::dom::object& root, simdjson::dom::object* q) {
    simdjson::dom::element qe;
    return root["quantization_config"].get(qe) == simdjson::SUCCESS && qe.get(*q) == simdjson::SUCCESS;
}

// One JSON file. `root_is_quant`: the root object itself is a quantization config (`quantization_config.json`).
bool json_file_names_mul24(const std::filesystem::path& path, bool root_is_quant) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    simdjson::dom::parser  parser;
    simdjson::dom::element doc;
    simdjson::dom::object  top, q, tc;
    if (parser.load(path.string()).get(doc) != simdjson::SUCCESS || doc.get(top) != simdjson::SUCCESS) return false;
    if (root_is_quant && quant_object_names_mul24(top)) return true;
    if (child_quant_object(top, &q) && quant_object_names_mul24(q)) return true;
    simdjson::dom::element te;
    if (top["text_config"].get(te) == simdjson::SUCCESS && te.get(tc) == simdjson::SUCCESS && child_quant_object(tc, &q) &&
        quant_object_names_mul24(q))
        return true;
    return false;
}

uint8_t detect_default_codebook(const std::filesystem::path& dir) {
    return (json_file_names_mul24(dir / "config.json", false) || json_file_names_mul24(dir / "quantization_config.json", true))
               ? kCodebookMul24
               : kCodebookMul1;
}

// Auxiliary files that live next to the model shards but are never trunk shards (vision tower, host PLE tables).
bool is_side_shard_name(const std::string& name) {
    return name == "model-vision.safetensors" || starts_with(name, "ngram_embedding");
}
} // namespace

Status Qwen4Exl3ShardIndex::open_files(const std::vector<std::string>& files, Qwen4Exl3ShardIndex* out) {
    if (out == nullptr) return exl3_err(ErrorCode::InvalidArgument, "null shards out");
    if (files.empty()) return exl3_err(ErrorCode::FormatError, "no model shards");
    Qwen4Exl3ShardIndex tmp;
    tmp.shards_.reserve(files.size());
    for (const std::string& f : files) {
        tmp.shards_.emplace_back();
        if (auto s = SafetensorsIndex::load_file_header(f, &tmp.shards_.back()); !s.ok()) return s;
    }
    for (uint32_t i = 0; i < tmp.shards_.size(); ++i) {
        for (const SafetensorsTensorInfo& t : tmp.shards_[i].tensors()) {
            if (!tmp.by_name_.emplace(t.name, Ref{i, &t}).second)
                return exl3_err(ErrorCode::FormatError, "duplicate tensor across shards: " + t.name);
        }
    }
    // Checkpoint-wide default codebook: `<shard dir>/{config.json,quantization_config.json}` (absent / malformed ->
    // mul1). The shard's OWN directory entry is used (never its symlink target), so a snapshot directory made of
    // symlinks still finds its config next to the links.
    tmp.default_codebook_ = detect_default_codebook(std::filesystem::path(files.front()).parent_path());
    *out = std::move(tmp);
    return Status::Ok();
}

Status open_qwen4_exl3_shards(const std::string& model_dir, Qwen4Exl3ShardIndex* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) return exl3_err(ErrorCode::IoError, "not a directory: " + model_dir);
    // `model.safetensors.index.json` (when present) lists the same `model-*.safetensors` files; the directory
    // scan is authoritative and never trips over vision / ngram files that were left out.
    // Symlinks are followed (`is_regular_file` stats the target), so HF-cache snapshot directories and model
    // directories that link shards / `optional/` PLE tables in from another checkpoint work. A link is skipped when
    // EITHER its own name or its target's name is a vision / ngram file (the host PLE tables are opened separately
    // by `PleHostTables::resolve_exl3_file`, from `optional/` first), and two entries resolving to the same file are
    // indexed once (no spurious "duplicate tensor across shards").
    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(fs::path(model_dir), ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() != ".safetensors") continue;
        if (is_side_shard_name(e.path().filename().string())) continue;
        found.push_back(e.path().string());
    }
    std::sort(found.begin(), found.end());
    std::vector<std::string>        files;
    std::unordered_set<std::string> seen;
    for (const std::string& f : found) {
        std::error_code cec;
        const fs::path  real = fs::canonical(fs::path(f), cec);
        if (!cec) {
            if (is_side_shard_name(real.filename().string())) continue;
            if (!seen.insert(real.string()).second) continue;
        }
        files.push_back(f);
    }
    if (files.empty()) return exl3_err(ErrorCode::IoError, "no model*.safetensors shards in " + model_dir);
    return Qwen4Exl3ShardIndex::open_files(files, out);
}

bool Qwen4Exl3ShardIndex::find(const std::string& name, Ref* out) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) return false;
    *out = it->second;
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// Plan

uint64_t Qwen4Exl3PlainEntry::row_bytes() const noexcept {
    uint64_t n = 1;
    for (size_t i = 1; i < shape.size(); ++i) n *= shape[i];
    return n * safetensors_dtype_size(dtype);
}

std::vector<uint64_t> Qwen4Exl3PlainEntry::local_shape(uint32_t tp) const {
    std::vector<uint64_t> s = shape;
    if (mode == Qwen4Shard::RowSplit && !s.empty()) {
        s[0] /= tp;
    } else if (mode == Qwen4Shard::QkvPack && !s.empty()) {
        uint64_t rows = 0;
        for (const auto& g : segments) rows += g.second / tp;
        s[0] = rows;
    }
    return s;
}

uint64_t Qwen4Exl3PlainEntry::local_bytes(uint32_t tp) const {
    uint64_t n = 1;
    for (uint64_t d : local_shape(tp)) n *= d;
    return n * safetensors_dtype_size(dtype);
}

namespace {

const std::string kLm = "model.language_model.";

struct Builder {
    const Qwen4Config&      cfg;
    const Qwen4Exl3Shards&  sh;
    uint32_t                tp;
    Qwen4Exl3Plan&          plan;
    std::unordered_set<std::string>              claimed;
    std::vector<std::string>                     missing, bad;
    std::unordered_map<std::string, uint32_t>    group_bits;
    std::unordered_map<std::string, uint8_t>     group_cb;

    using Shape = std::vector<uint64_t>;
    using Segs  = std::vector<std::pair<uint64_t, uint64_t>>;

    static std::string shape_str(const Shape& s) {
        std::string g = "[";
        for (size_t i = 0; i < s.size(); ++i) g += (i ? "," : "") + std::to_string(s[i]);
        return g + "]";
    }

    bool get(const std::string& name, Qwen4Exl3Shards::Ref* r) {
        if (!sh.find(name, r)) { missing.push_back(name); return false; }
        claimed.insert(name);
        return true;
    }

    // One EXL3 linear `<prefix>` of HF weight `[N, K]`.
    void lin(const std::string& prefix, Qwen4Shard mode, uint64_t K, uint64_t N, Segs segs = {},
             const std::string& group = {}, uint32_t expert = 0, uint32_t num_experts = 1) {
        // Trellis-or-exact: a non-expert linear without `.trellis` but with an unquantized `<prefix>.weight`
        // (F16 / BF16 / F32, or `.int8_w32`) loads as an exact BF16 `[N, K]` tensor (`exacts[<prefix>.weight]`).
        if (group.empty() && !sh.has(prefix + ".trellis") && has_plain(prefix + ".weight")) {
            Qwen4Shard pm = mode;
            if (mode == Qwen4Shard::ColSplit) {
                if (tp != 1) { bad.push_back(prefix + ": exact (non-trellis) ColSplit linear is unsupported at tp > 1"); return; }
                pm = Qwen4Shard::Replicate; // tp == 1: the K window is the whole tensor
            }
            plain(prefix + ".weight", pm, SafetensorsDType::Unknown, {N, K}, false, std::move(segs));
            return;
        }
        Qwen4Exl3Shards::Ref rt, ru, rv, rm;
        const bool a = get(prefix + ".trellis", &rt), b = get(prefix + ".suh", &ru), c = get(prefix + ".svh", &rv);
        // Codebook marker: `.mul24` / `.exl3_int8` (EXL3-INT8, cb 3) or `.mul1` (scalar value 0x00DCD12D -> cb 3,
        // 0x83DCD12D -> cb 2; EMPTY / other -> checkpoint default from config.json / quantization_config.json,
        // 2u unless one names mul24). The optional mul24 markers are looked up WITHOUT recording a
        // `missing` entry; every marker found is claimed. A tensor must carry exactly one codebook family.
        uint8_t     cb        = kCodebookMul1;
        std::string marker    = ".mul1";
        bool        d         = false;
        bool        from_mul1 = false; // marker is `.mul1` (its scalar value, when present, picks the codebook)
        for (const char* m24 : {".mul24", ".exl3_int8"}) {
            Qwen4Exl3Shards::Ref r24;
            if (!sh.find(prefix + m24, &r24)) continue;
            claimed.insert(prefix + m24);
            if (d) { bad.push_back(prefix + ": more than one mul24 codebook marker"); continue; }
            d = true; rm = r24; cb = kCodebookMul24; marker = m24;
        }
        {
            Qwen4Exl3Shards::Ref r1;
            if (sh.find(prefix + ".mul1", &r1)) {
                claimed.insert(prefix + ".mul1");
                if (d) {
                    bad.push_back(prefix + ": both .mul1 and " + marker + " codebook markers present");
                } else {
                    d = true; rm = r1; cb = sh.default_codebook(); from_mul1 = true;
                }
            } else if (!d) {
                missing.push_back(prefix + ".mul1");
            }
        }
        if (!(a && b && c && d)) return;
        bool ok = true;
        auto fail = [&](const std::string& m) { bad.push_back(prefix + ": " + m); ok = false; };
        // I32 is the stored dtype (the multiplier's bit pattern; 0x83DCD12D is negative as int32); U32 is the same
        // 4 bytes and accepted too.
        const bool marker_dt_ok = rm.info->dtype == SafetensorsDType::I32 || rm.info->dtype == SafetensorsDType::U32;
        if (!marker_dt_ok || !(rm.info->shape.empty() || rm.info->numel() == 0)) {
            fail(marker + " must be a scalar [] or empty [0] I32 tensor");
        } else if (from_mul1 && rm.info->numel() == 1) {
            // Scalar `.mul1`: the VALUE is the codebook multiplier and outranks every config string
            // (0x00DCD12D -> mul24, 0x83DCD12D -> mul1). Any other value keeps the checkpoint default.
            uint32_t mul = 0;
            if (auto s = sh.shard(rm.shard).pread_tensor(*rm.info, &mul, sizeof(mul)); !s.ok()) {
                fail("cannot read .mul1 scalar (" + s.message + ")");
            } else if (const uint8_t v = exl3_codebook_from_multiplier(mul); v != 0) {
                cb = v;
            }
        }
        if (ru.info->dtype != SafetensorsDType::F16 || ru.info->shape != Shape{K})
            fail(".suh must be F16 " + shape_str({K}) + ", got " + shape_str(ru.info->shape));
        if (rv.info->dtype != SafetensorsDType::F16 || rv.info->shape != Shape{N})
            fail(".svh must be F16 " + shape_str({N}) + ", got " + shape_str(rv.info->shape));
        uint32_t kb = 0;
        const auto& ts = rt.info->shape;
        if (rt.info->dtype != SafetensorsDType::I16 || ts.size() != 3) {
            fail(".trellis must be I16 rank 3");
        } else {
            if (ts[0] != K / 16 || ts[1] != N / 16 || ts[2] % 16 != 0)
                fail(".trellis shape " + shape_str(ts) + " != [K/16, N/16, 16*k_bits] for K=" + std::to_string(K) + " N=" + std::to_string(N));
            kb = uint32_t(ts[2] / 16);
            // [P25-W4] k_bits 3 (3bpw, trailing dim 16 * 3 = 48 int16 = 96 B / tile) is the routed-MoE `mul24` format of
            // `tools/pack_qwen4_3bpw_moe.py`: accepted ONLY for routed-expert groups with the mul24 codebook (the dense /
            // head-screen / FP16-WMMA paths have no KB = 3 decode). TP = 1 / 2 windows (`exl3_rowsplit_trellis_window`,
            // `exl3_colsplit_trellis_range`) are k_bits-generic.
            if (kb == 3) {
                if (group.empty()) fail("k_bits 3 is supported for routed experts (mlp.experts.*) only");
                else if (cb != kCodebookMul24) fail("k_bits 3 requires the mul24 (EXL3-INT8) codebook");
            } else if (kb != 4 && kb != 5 && kb != 6 && kb != 8) {
                fail("k_bits " + std::to_string(kb) + " not in {3 (mul24 experts),4,5,6,8}");
            }
        }
        if (K % 128 != 0 || N % 128 != 0) fail("K/N not multiples of 128");
        if (mode == Qwen4Shard::RowSplit && (N / tp) % 128 != 0) fail("N/tp not a multiple of 128");
        if (mode == Qwen4Shard::ColSplit && (K / tp) % 128 != 0) fail("K/tp not a multiple of 128");
        if (mode == Qwen4Shard::QkvPack) {
            uint64_t n = 0;
            for (const auto& g : segs) {
                n += g.second;
                if ((g.second / tp) % 128 != 0 || g.second % tp != 0) fail("qkv segment/tp not a multiple of 128");
            }
            if (n != N) fail("qkv segments do not cover N");
        }
        if (ok && !group.empty()) {
            auto [it, inserted] = group_bits.emplace(group, kb);
            if (!inserted && it->second != kb)
                fail("k_bits " + std::to_string(kb) + " differs within group " + group + " (" + std::to_string(it->second) + ")");
            auto [ic, ins_cb] = group_cb.emplace(group, cb);
            if (!ins_cb && ic->second != cb)
                fail("codebook " + std::to_string(cb) + " differs within group " + group + " (" + std::to_string(ic->second) + ")");
        }
        if (!ok) return;
        Qwen4Exl3LinearEntry e;
        e.key = prefix;
        e.mode = mode;
        e.trellis = {rt.shard, prefix + ".trellis"};
        e.suh = {ru.shard, prefix + ".suh"};
        e.svh = {rv.shard, prefix + ".svh"};
        e.K = uint32_t(K);
        e.N = uint32_t(N);
        e.k_bits = kb;
        e.codebook = cb;
        e.segments = std::move(segs);
        e.group = group;
        e.expert = expert;
        e.num_experts = num_experts;
        plan.linears.push_back(std::move(e));
        if (cb == kCodebookMul24) ++plan.mul24_linears;
    }

    // `<module>.int8_w32` spellings tried for the canonical plain tensor `name` (normally `<module>.weight`):
    // `<module>`, `<module>.weight`, and the `model.` alias of a `model.language_model.` name.
    static std::vector<std::string> int8_bases(const std::string& name) {
        static const std::string kW = ".weight";
        std::vector<std::string> bases;
        const bool has_w = name.size() > kW.size() && name.compare(name.size() - kW.size(), kW.size(), kW) == 0;
        if (has_w) bases.push_back(name.substr(0, name.size() - kW.size()));
        bases.push_back(name);
        const size_t n = bases.size();
        for (size_t i = 0; i < n; ++i) {
            if (starts_with(bases[i], kLm)) bases.push_back("model." + bases[i].substr(kLm.size()));
        }
        return bases;
    }
    // Name of the `.int8_w32` tensor standing in for `name` ("" when the checkpoint has none).
    std::string find_int8(const std::string& name) const {
        for (const std::string& base : int8_bases(name)) {
            if (sh.has(base + ".int8_w32")) return base + ".int8_w32";
        }
        return {};
    }
    bool has_plain(const std::string& name) const { return sh.has(name) || !find_int8(name).empty(); }

    // EXL3-INT8 group-32 storage of the plain tensor `name`: I8 `[rows, cols]` + F16 scales `[rows, cols / 32]`.
    // Returns false when the checkpoint has no `.int8_w32` tensor for it (the caller reports `name` missing).
    bool plain_int8_w32(const std::string& name, Qwen4Shard mode, const Shape& shape, Segs segs) {
        const std::string qn = find_int8(name);
        if (qn.empty()) return false;
        const std::string    sn = qn + "_scales";
        Qwen4Exl3Shards::Ref rq, rs;
        if (!get(qn, &rq) || !get(sn, &rs)) return true; // a missing scales tensor is recorded by `get`
        const SafetensorsTensorInfo& t  = *rq.info;
        bool                         ok = true;
        auto fail = [&](const std::string& m) { bad.push_back(qn + ": " + m); ok = false; };
        if (t.dtype != SafetensorsDType::I8) fail("dtype " + std::string(safetensors_dtype_name(t.dtype)) + ", expected I8");
        if (t.shape.size() != 2 || t.shape[1] == 0 || t.shape[1] % kExl3Int8GroupSize != 0)
            fail("shape " + shape_str(t.shape) + " must be [rows, cols] with cols % 32 == 0");
        if (!shape.empty() && t.shape != shape) fail("shape " + shape_str(t.shape) + " expected " + shape_str(shape));
        if (ok) {
            const uint64_t groups = t.shape[0] * (t.shape[1] / kExl3Int8GroupSize);
            const Shape&   ss     = rs.info->shape;
            if (rs.info->dtype != SafetensorsDType::F16 || rs.info->numel() != groups || (ss.size() >= 2 && ss[0] != t.shape[0]))
                fail("scales must be F16 " + shape_str({t.shape[0], t.shape[1] / kExl3Int8GroupSize}) + ", got " +
                     std::string(safetensors_dtype_name(rs.info->dtype)) + " " + shape_str(ss));
            if (mode == Qwen4Shard::RowSplit && t.shape[0] % tp != 0) fail("dim0 not divisible by tp");
            if (mode == Qwen4Shard::ColSplit) fail("int8_w32 ColSplit unsupported");
            if (mode == Qwen4Shard::QkvPack) {
                uint64_t rows = 0;
                for (const auto& g : segs) { rows += g.second; if (g.second % tp) fail("qkv segment not divisible by tp"); }
                if (t.shape[0] != rows) fail("qkv segments do not cover dim0");
            }
        }
        if (!ok) return true;
        Qwen4Exl3PlainEntry e;
        e.key       = name; // canonical `<module>.weight`: the graph resolves it exactly like an F16 / BF16 tensor
        e.ref       = {rq.shard, qn};
        e.scales    = {rs.shard, sn};
        e.int8_w32  = true;
        e.mode      = mode;
        e.src_dtype = SafetensorsDType::I8;
        e.dtype     = SafetensorsDType::BF16;
        e.shape     = t.shape;
        e.segments  = std::move(segs);
        plan.plains.push_back(std::move(e));
        ++plan.int8_w32_tensors;
        return true;
    }

    // Unquantized tensor. `dt` Unknown = any of {BF16, F16, F32}. EVERY plain tensor ends up BF16 on device
    // (F16/F32 converted with RNE in the staging buffer). The `bool` slot is kept only for call-site compatibility.
    void plain(const std::string& name, Qwen4Shard mode, SafetensorsDType dt, const Shape& shape, bool /*unused*/ = false,
               Segs segs = {}) {
        Qwen4Exl3Shards::Ref r;
        // `<module>.weight` wins when present; otherwise the EXL3-INT8 `<module>.int8_w32` (+ `_scales`) pair.
        if (!sh.has(name) && plain_int8_w32(name, mode, shape, segs)) return;
        if (!get(name, &r)) return;
        const SafetensorsTensorInfo& t = *r.info;
        if (dt != SafetensorsDType::Unknown && t.dtype != dt)
            bad.push_back(name + ": dtype " + std::string(safetensors_dtype_name(t.dtype)) + ", expected " + std::string(safetensors_dtype_name(dt)));
        if (t.dtype != SafetensorsDType::F16 && t.dtype != SafetensorsDType::BF16 && t.dtype != SafetensorsDType::F32)
            bad.push_back(name + ": expected BF16, F16 or F32, got " + std::string(safetensors_dtype_name(t.dtype)));
        if (!shape.empty() && t.shape != shape) bad.push_back(name + ": shape " + shape_str(t.shape) + " expected " + shape_str(shape));
        if (mode == Qwen4Shard::RowSplit && (t.shape.empty() || t.shape[0] % tp != 0)) bad.push_back(name + ": dim0 not divisible by tp");
        if (mode == Qwen4Shard::QkvPack) {
            uint64_t rows = 0;
            for (const auto& g : segs) { rows += g.second; if (g.second % tp) bad.push_back(name + ": qkv segment not divisible by tp"); }
            if (t.shape.empty() || t.shape[0] != rows) bad.push_back(name + ": qkv segments do not cover dim0");
        }
        Qwen4Exl3PlainEntry e;
        e.key = name;
        e.ref = {r.shard, name};
        e.mode = mode;
        e.src_dtype = t.dtype;
        e.f16_to_bf16 = (t.dtype == SafetensorsDType::F16);
        e.f32_to_bf16 = (t.dtype == SafetensorsDType::F32);
        e.dtype       = SafetensorsDType::BF16;
        e.shape = t.shape;
        e.segments = std::move(segs);
        plan.plains.push_back(std::move(e));
    }

    // mHC family (F16 -> BF16): hc_norm [hc*H], input_mix_weight_down [lowrank, hc*H], input_mix_weight_up [hc*H, lowrank],
    // per-layer ones also block_inject_weight [hc, hc*H].
    // [12-8] Flags the plain entry `key` (just planned by `plain`) as an mHC mix weight when it is stored as
    // `.int8_w32`: the loader can then keep its native I8 + F16 scales on device (`plan.keep_hc_int8`). An F16 / BF16
    // `.weight` (layers 0..19, MTP, legacy checkpoints) and a failed validation leave nothing to flag.
    void mark_hc_mix(const std::string& key) {
        if (plan.plains.empty()) return;
        Qwen4Exl3PlainEntry& e = plan.plains.back();
        if (e.key != key || !e.int8_w32 || e.mode != Qwen4Shard::Replicate) return;
        e.hc_mix = true;
        ++plan.hc_int8_w32_tensors;
    }

    void hyper(const std::string& p, bool inject) {
        const uint64_t C = uint64_t(cfg.hc_count) * cfg.hidden_size, R = cfg.hc_lowrank;
        const auto     R_ = Qwen4Shard::Replicate;
        plain(p + "hc_norm.weight", R_, SafetensorsDType::Unknown, {C}, true);
        // Replicate at every tp: each rank holds the complete mix matrices (never row / column sliced).
        plain(p + "input_mix_weight_down.weight", R_, SafetensorsDType::Unknown, {R, C}, true);
        mark_hc_mix(p + "input_mix_weight_down.weight");
        plain(p + "input_mix_weight_up.weight", R_, SafetensorsDType::Unknown, {C, R}, true);
        mark_hc_mix(p + "input_mix_weight_up.weight");
        if (inject) plain(p + "block_inject_weight.weight", R_, SafetensorsDType::Unknown, {cfg.hc_count, C}, true);
    }

    void layer(const std::string& base, bool full, bool ple) {
        const uint64_t H = cfg.hidden_size;
        const auto     ANY = SafetensorsDType::Unknown;
        const auto     Rep = Qwen4Shard::Replicate, Row = Qwen4Shard::RowSplit, Col = Qwen4Shard::ColSplit;
        hyper(base + "attn_hyper_connection.", true);
        hyper(base + "mlp_hyper_connection.", true);
        if (ple) {
            const uint64_t C = uint64_t(cfg.hc_count) * H;
            plain(base + "ple.key_proj.weight", Rep, ANY, {C, H}, true);
            plain(base + "ple.value_proj.weight", Rep, ANY, {H, H}, true);
            plain(base + "ple.conv1d.weight", Rep, ANY, {C, 1, cfg.ple_conv_kernel_size}, true);
            plain(base + "ple.norm_key.weight", Rep, ANY, {C});
            plain(base + "ple.norm_query.weight", Rep, ANY, {C});
            plain(base + "ple.norm_conv.weight", Rep, ANY, {C});
        }
        if (!full) {
            const uint64_t kd = cfg.linear_key_dim(), vd = cfg.linear_value_dim(), nv = cfg.linear_num_value_heads;
            const Segs     qkv = {{0, kd}, {kd, kd}, {2 * kd, vd}};
            lin(base + "linear_attn.in_proj_qkv", Qwen4Shard::QkvPack, H, 2 * kd + vd, qkv);
            plain(base + "linear_attn.conv1d.weight", Qwen4Shard::QkvPack, ANY, {2 * kd + vd, 1, cfg.linear_conv_kernel_dim}, false, qkv);
            lin(base + "linear_attn.in_proj_z", Row, H, vd);
            plain(base + "linear_attn.in_proj_a.weight", Row, ANY, {nv, H}, true);
            plain(base + "linear_attn.in_proj_b.weight", Row, ANY, {nv, H}, true);
            plain(base + "linear_attn.A_log", Row, ANY, {nv});
            plain(base + "linear_attn.dt_bias", Row, ANY, {nv});
            plain(base + "linear_attn.norm.weight", Rep, ANY, {cfg.linear_value_head_dim});
            lin(base + "linear_attn.out_proj", Col, vd, H);
        } else {
            const uint64_t qd = uint64_t(cfg.num_attention_heads) * cfg.head_dim, kvd = uint64_t(cfg.num_key_value_heads) * cfg.head_dim;
            lin(base + "self_attn.q_proj", Row, H, 2 * qd);
            lin(base + "self_attn.k_proj", Row, H, kvd);
            lin(base + "self_attn.v_proj", Row, H, kvd);
            lin(base + "self_attn.o_proj", Col, qd, H);
            plain(base + "self_attn.q_norm.weight", Rep, ANY, {cfg.head_dim});
            plain(base + "self_attn.k_norm.weight", Rep, ANY, {cfg.head_dim});
            if (cfg.indexer_n_heads > 0) {
                const uint64_t ihd = cfg.indexer_head_dim;
                lin(base + "self_attn.indexer.index_qk_proj", Rep, H, (uint64_t(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * ihd);
                plain(base + "self_attn.indexer.q_layernorm.weight", Rep, ANY, {ihd});
                plain(base + "self_attn.indexer.k_layernorm.weight", Rep, ANY, {ihd});
            }
        }
        const uint64_t E = cfg.num_experts, I = cfg.moe_intermediate_size, Is = cfg.shared_expert_intermediate_size;
        plain(base + "mlp.gate.weight", Rep, ANY, {E, H}, true);
        plain(base + "mlp.shared_expert_gate.weight", Rep, ANY, {1, H}, true);
        lin(base + "mlp.shared_expert.gate_proj", Row, H, Is);
        lin(base + "mlp.shared_expert.up_proj", Row, H, Is);
        lin(base + "mlp.shared_expert.down_proj", Col, Is, H);
        for (uint32_t e = 0; e < cfg.num_experts; ++e) {
            const std::string en = base + "mlp.experts." + std::to_string(e) + ".";
            const std::string dn = base + "mlp.experts.";
            lin(en + "gate_proj", Row, H, I, {}, dn + "gate_proj", e, cfg.num_experts);
            lin(en + "up_proj", Row, H, I, {}, dn + "up_proj", e, cfg.num_experts);
            lin(en + "down_proj", Col, I, H, {}, dn + "down_proj", e, cfg.num_experts);
        }
        // [P25-W4] The routed-MoE kernels decode k_bits 3 only as a UNIFORM layer (gate = up = down = 3, mul24; never a mixed
        // (3, x) w13 pair or a 3-bit down under 4-bit gate / up): reject a partially repacked layer at load time.
        // [P27-C] + the projection-mixed layer (gate, up, down) = (3, 3, 4) (`tools/pack_qwen4_3bpw_moe.py --keep-down-4bpw-layers`),
        // with ALL three groups `mul24` (a k_bits 3 group is already forced to `mul24` per tensor; the 4-bit down is checked here).
        // (3, 4, 3), (4, 4, 3), (3, 4, 4), (4, 3, 4), (3, 3, 5 / 6) and a non-`mul24` (3, 3, 4) stay rejected.
        {
            const std::string dn = base + "mlp.experts.";
            const auto        g  = group_bits.find(dn + "gate_proj");
            const auto        u  = group_bits.find(dn + "up_proj");
            const auto        d  = group_bits.find(dn + "down_proj");
            if (g != group_bits.end() && u != group_bits.end() && d != group_bits.end()) {
                const bool any3 = g->second == 3 || u->second == 3 || d->second == 3;
                const bool all3 = g->second == 3 && u->second == 3 && d->second == 3;
                const bool w334 = g->second == 3 && u->second == 3 && d->second == 4;
                const auto gc = group_cb.find(dn + "gate_proj"), uc = group_cb.find(dn + "up_proj"), dc = group_cb.find(dn + "down_proj");
                const bool all_mul24 = gc != group_cb.end() && uc != group_cb.end() && dc != group_cb.end() &&
                                       gc->second == kCodebookMul24 && uc->second == kCodebookMul24 && dc->second == kCodebookMul24;
                const std::string got = std::to_string(g->second) + "/" + std::to_string(u->second) + "/" + std::to_string(d->second);
                if (any3 && !all3 && !w334) {
                    bad.push_back(dn + "{gate,up,down}_proj: k_bits 3 must be uniform (3/3/3) or projection-mixed 3/3/4 "
                                       "across the layer (got " + got + ")");
                } else if (w334 && !all_mul24) {
                    bad.push_back(dn + "{gate,up,down}_proj: k_bits 3/3/4 requires the mul24 (EXL3-INT8) codebook on gate, up and down");
                }
            }
        }
    }
};

std::string join_some(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 8; ++i) s += (i ? ", " : "") + v[i];
    if (v.size() > 8) s += ", ... (" + std::to_string(v.size()) + " total)";
    return s;
}

} // namespace

Status build_qwen4_exl3_plan(const Qwen4Config& cfg, const Qwen4Exl3ShardIndex& shards, uint32_t tp, Qwen4Exl3LoadPlan* out) {
    if (out == nullptr) return exl3_err(ErrorCode::InvalidArgument, "null plan");
    if (auto s = cfg.validate_tp(tp); !s.ok()) return s;
    if (cfg.layer_types.size() != cfg.num_hidden_layers) return exl3_err(ErrorCode::InvalidArgument, "layer_types/num_hidden_layers mismatch");

    Qwen4Exl3Plan plan;
    plan.tp                 = tp;
    plan.checkpoint_tensors = shards.num_tensors();
    Builder b{cfg, shards, tp, plan, {}, {}, {}, {}, {}};

    const uint64_t H = cfg.hidden_size, V = cfg.vocab_size;
    const auto     ANY = SafetensorsDType::Unknown;
    b.plain(kLm + "embed_tokens.weight", Qwen4Shard::Replicate, ANY, {V, H});
    b.lin("lm_head", Qwen4Shard::RowSplit, H, V); // vocab-parallel
    b.hyper(kLm + "hyper_connection_mixer.", false);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l)
        b.layer(kLm + "layers." + std::to_string(l) + ".", cfg.layer_types[l] == Qwen4LayerType::FullAttention, cfg.is_ple_layer(l));
    // MTP is optional in the checkpoint: an MTP-less quantization is accepted, but if ANY `mtp.` tensor exists the
    // whole `mtp.*` set is required.
    // The MTP tensors go through the same `lin` / `plain` detection as the trunk, so the EXL3-INT8 head loads
    // as-is: `mtp.fc_embedding` / `mtp.fc_hidden` / `mtp.layers.0.*` trellis linears with a scalar-0x00DCD12D
    // `.mul1` (K from each trellis; the config's `mtp_bits` is not needed), and plain F16 / BF16 `.weight` mHC
    // tensors (`.int8_w32` would be accepted too, the real checkpoint does not use it for MTP).
    // The MTP root is top-level `mtp.` (no `model.language_model.`). MTP tensors nested under some other prefix
    // would otherwise be skipped silently (no drafter, 3131 unclaimed tensors), so that is an error instead.
    if (cfg.mtp_num_hidden_layers > 0 && !shards.has_prefix("mtp.")) {
        if (const std::string* nested = shards.find_containing(".mtp."))
            return exl3_err(ErrorCode::FormatError,
                            "MTP tensors must be rooted at top-level `mtp.`, found nested name: " + *nested);
    }
    if (cfg.mtp_num_hidden_layers > 0 && shards.has_prefix("mtp.")) {
        plan.has_mtp          = true;
        const size_t claimed0 = b.claimed.size();
        const uint64_t C = uint64_t(cfg.hc_count) * H;
        b.plain("mtp.pre_fc_norm_embedding.weight", Qwen4Shard::Replicate, ANY, {H});
        b.lin("mtp.fc_embedding", Qwen4Shard::Replicate, H, H);
        b.plain("mtp.pre_fc_norm_hidden.weight", Qwen4Shard::Replicate, ANY, {C}, true);
        b.lin("mtp.fc_hidden", Qwen4Shard::Replicate, H, H);
        b.hyper("mtp.hyper_connection_mixer.", false);
        for (uint32_t j = 0; j < cfg.mtp_num_hidden_layers; ++j)
            b.layer("mtp.layers." + std::to_string(j) + ".", /*full=*/true, /*ple=*/false);
        plan.mtp_tensors = b.claimed.size() - claimed0;
    }

    if (!b.missing.empty() || !b.bad.empty()) {
        std::string m = "qwen4 exl3: checkpoint does not match config";
        if (!b.missing.empty()) m += "; missing [" + join_some(b.missing) + "]";
        if (!b.bad.empty()) m += "; mismatched [" + join_some(b.bad) + "]";
        return Status::Err(ErrorCode::FormatError, m);
    }
    plan.unclaimed_tensors = plan.checkpoint_tensors > b.claimed.size() ? plan.checkpoint_tensors - b.claimed.size() : 0;
    *out = std::move(plan);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// Loader

Status stream_qwen4_exl3_int8_w32(const SafetensorsIndex& q_index, const SafetensorsTensorInfo& q,
                                  const SafetensorsIndex& scale_index, const SafetensorsTensorInfo& scales,
                                  HipStream& stream, const PinnedView& staging, const DeviceView& dst,
                                  uint64_t group_begin, uint64_t groups, const DeviceView* q_dst,
                                  const DeviceView* scale_dst) {
    constexpr uint64_t G = kExl3Int8GroupSize;
    if (groups == 0) return Status::Ok();
    // [12-8] Native copies: both destinations or neither, each large enough for the whole group range.
    const bool native = q_dst != nullptr || scale_dst != nullptr;
    if (native) {
        if (q_dst == nullptr || scale_dst == nullptr)
            return exl3_err(ErrorCode::InvalidArgument, "int8_w32: native copy needs both q and scale destinations: " + q.name);
        if (!q_dst->valid() || q_dst->size / G < groups || !scale_dst->valid() || scale_dst->size / 2 < groups)
            return exl3_err(ErrorCode::InvalidArgument, "int8_w32: native destination too small for " + q.name);
    }
    if (!staging.valid()) return exl3_err(ErrorCode::InvalidArgument, "int8_w32: no pinned staging for " + q.name);
    const uint64_t chunk = exl3_int8_w32_chunk_groups(staging.size);
    if (chunk == 0) return exl3_err(ErrorCode::InvalidArgument, "int8_w32: staging smaller than one group (98 B): " + q.name);
    if (group_begin > UINT64_MAX - groups || (group_begin + groups) > q.nbytes() / G ||
        (group_begin + groups) > scales.nbytes() / 2)
        return exl3_err(ErrorCode::InvalidArgument, "int8_w32: group range exceeds " + q.name + " / its scales");
    if (!dst.valid() || dst.size / (G * 2) < groups)
        return exl3_err(ErrorCode::InvalidArgument, "int8_w32: destination too small for " + q.name);
    // Staging pass layout: [ BF16 out : n*64 | I8 : n*32 | F16 scales : n*2 ]. Only the BF16 prefix is uploaded;
    // the stream is synchronized before the buffer is reused, so nothing outlives the pass on the host.
    auto* const base = static_cast<uint8_t*>(staging.host_ptr);
    for (uint64_t done = 0; done < groups;) {
        const uint64_t n  = std::min<uint64_t>(chunk, groups - done);
        const uint64_t ob = n * G * 2, qb = n * G, sb = n * 2;
        uint8_t* const qp = base + ob;
        uint8_t* const sp = qp + qb;
        if (auto s = q_index.pread_tensor(q, qp, qb, (group_begin + done) * G); !s.ok()) return s;
        if (auto s = scale_index.pread_tensor(scales, sp, sb, (group_begin + done) * 2); !s.ok()) return s;
        exl3_int8_w32_dequant_bf16(reinterpret_cast<const int8_t*>(qp), reinterpret_cast<const uint16_t*>(sp), n,
                                   reinterpret_cast<uint16_t*>(base));
        if (auto s = stream.upload_async(staging.slice(0, ob), dst.slice(done * G * 2, ob), ob); !s.ok()) return s;
        if (native) {
            // The raw checkpoint bytes, straight from the same pinned pass (the dequantization only read them).
            if (auto s = stream.upload_async(staging.slice(ob, qb), q_dst->slice(done * G, qb), qb); !s.ok()) return s;
            if (auto s = stream.upload_async(staging.slice(ob + qb, sb), scale_dst->slice(done * 2, sb), sb); !s.ok()) return s;
        }
        if (auto s = stream.synchronize(); !s.ok()) return s;
        done += n;
    }
    return Status::Ok();
}

namespace {

// Streams source bytes `[off, off+bytes)` of `info` into `dst`. BF16 sources go straight through; F16 / F32 are
// converted to BF16 (RNE) IN PLACE in the staging buffer (the write index never passes the read index), so `dst`
// receives `bytes * 2 / elem_size` bytes.
Status stream_range(const SafetensorsIndex& idx, const SafetensorsTensorInfo& info, const Qwen4RankTarget& tgt,
                    const DeviceView& dst, uint64_t off, uint64_t bytes, SafetensorsDType src) {
    if (src == SafetensorsDType::BF16) return idx.stream_tensor_to_device(info, *tgt.stream, tgt.staging, dst, off, bytes);
    const uint64_t esz = safetensors_dtype_size(src); // 2 (F16) or 4 (F32)
    if (esz != 2 && esz != 4) return exl3_err(ErrorCode::InvalidArgument, "unsupported plain source dtype");
    const uint64_t chunk = tgt.staging.size - tgt.staging.size % esz;
    if (chunk == 0) return exl3_err(ErrorCode::InvalidArgument, "staging too small");
    uint64_t dst_done = 0;
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min<uint64_t>(chunk, bytes - done);
        if (auto s = idx.pread_tensor(info, tgt.staging.host_ptr, n, off + done); !s.ok()) return s;
        auto* const    base = static_cast<uint8_t*>(tgt.staging.host_ptr);
        const uint64_t cnt  = n / esz;
        for (uint64_t i = 0; i < cnt; ++i) {
            uint16_t o;
            if (esz == 2) {
                uint16_t h;
                std::memcpy(&h, base + i * 2, 2);
                o = exl3_f16_to_bf16_rne(h);
            } else {
                uint32_t u;
                std::memcpy(&u, base + i * 4, 4);
                o = f32_bits_to_bf16_rne(u);
            }
            std::memcpy(base + i * 2, &o, 2);
        }
        const uint64_t ob = cnt * 2;
        if (auto s = tgt.stream->upload_async(tgt.staging.slice(0, ob), dst.slice(dst_done, ob), ob); !s.ok()) return s;
        if (auto s = tgt.stream->synchronize(); !s.ok()) return s;
        dst_done += ob;
        done += n;
    }
    return Status::Ok();
}

Status load_linear(const Qwen4Exl3Shards& sh, const Qwen4Exl3LinearEntry& e, uint32_t rank, uint32_t tp,
                   const Qwen4RankTarget& tgt, const DeviceView& dT, const DeviceView& dU, const DeviceView& dV) {
    const SafetensorsIndex& it = sh.shard(e.trellis.shard);
    const SafetensorsIndex& iu = sh.shard(e.suh.shard);
    const SafetensorsIndex& iv = sh.shard(e.svh.shard);
    Qwen4Exl3Shards::Ref    rt, ru, rv;
    if (!sh.find(e.trellis.name, &rt) || !sh.find(e.suh.name, &ru) || !sh.find(e.svh.name, &rv))
        return exl3_err(ErrorCode::FormatError, "tensor vanished: " + e.key);
    const uint64_t Kt = e.K / 16, Nt = e.N / 16, W = 16ULL * e.k_bits;
    HipStream&     st = *tgt.stream;
    Status         s  = Status::Ok();
    switch (e.mode) {
        case Qwen4Shard::Replicate:
            if (s = it.stream_tensor_to_device(*rt.info, st, tgt.staging, dT); !s.ok()) return s;
            if (s = iu.stream_tensor_to_device(*ru.info, st, tgt.staging, dU); !s.ok()) return s;
            return iv.stream_tensor_to_device(*rv.info, st, tgt.staging, dV);
        case Qwen4Shard::RowSplit: {
            SafetensorsTensorInfo t2 = *rt.info; // reinterpret [Kt, Nt, W] as 2D [Kt, Nt*W] (same bytes)
            t2.shape                 = {Kt, Nt * W};
            const Exl3Window w       = exl3_rowsplit_trellis_window(e.K, e.N, e.k_bits, tp, rank);
            if (s = it.stream_tensor_2d_cols_to_device(t2, st, tgt.staging, dT, w.row_begin, w.row_count, w.col_begin, w.col_count, 2); !s.ok()) return s;
            if (s = iu.stream_tensor_to_device(*ru.info, st, tgt.staging, dU); !s.ok()) return s;
            const Exl3Range v = exl3_slice_vec(e.N, tp, rank);
            return iv.stream_tensor_to_device(*rv.info, st, tgt.staging, dV, v.begin * 2, v.count * 2);
        }
        case Qwen4Shard::ColSplit: {
            const Exl3Range r = exl3_colsplit_trellis_range(e.K, e.N, e.k_bits, tp, rank);
            if (s = it.stream_tensor_to_device(*rt.info, st, tgt.staging, dT, r.begin * 2, r.count * 2); !s.ok()) return s;
            const Exl3Range u = exl3_slice_vec(e.K, tp, rank);
            if (s = iu.stream_tensor_to_device(*ru.info, st, tgt.staging, dU, u.begin * 2, u.count * 2); !s.ok()) return s;
            return iv.stream_tensor_to_device(*rv.info, st, tgt.staging, dV);
        }
        case Qwen4Shard::QkvPack: {
            const std::vector<Exl3Range> win = exl3_qkv_windows(e.segments, tp, rank);
            uint64_t                     out_tiles = 0;
            for (const Exl3Range& w : win) out_tiles += w.count / 16;
            const uint64_t out_row = out_tiles * W * 2, src_row = Nt * W * 2;
            if (out_row == 0 || out_row > tgt.staging.size) return exl3_err(ErrorCode::OutOfMemory, "staging too small for qkv pack row of " + e.key);
            const uint64_t rows_per = std::max<uint64_t>(1, tgt.staging.size / out_row);
            auto* const    base     = static_cast<uint8_t*>(tgt.staging.host_ptr);
            for (uint64_t k0 = 0; k0 < Kt; k0 += rows_per) {
                const uint64_t n = std::min<uint64_t>(rows_per, Kt - k0);
                for (uint64_t r = 0; r < n; ++r) {
                    uint64_t o = 0;
                    for (const Exl3Range& w : win) {
                        const uint64_t nb = (w.count / 16) * W * 2;
                        if (s = it.pread_tensor(*rt.info, base + r * out_row + o, nb, (k0 + r) * src_row + (w.begin / 16) * W * 2); !s.ok()) return s;
                        o += nb;
                    }
                }
                if (s = st.upload_async(tgt.staging.slice(0, n * out_row), dT.slice(k0 * out_row, n * out_row), n * out_row); !s.ok()) return s;
                if (s = st.synchronize(); !s.ok()) return s;
            }
            if (s = iu.stream_tensor_to_device(*ru.info, st, tgt.staging, dU); !s.ok()) return s;
            uint64_t o = 0;
            for (const Exl3Range& w : win) {
                if (s = iv.stream_tensor_to_device(*rv.info, st, tgt.staging, dV.slice(o, w.count * 2), w.begin * 2, w.count * 2); !s.ok()) return s;
                o += w.count * 2;
            }
            return Status::Ok();
        }
    }
    return Status::Ok();
}

// `native` ([12-8], Replicate int8_w32 entries only): also receives the raw I8 values + F16 scales.
Status load_plain(const Qwen4Exl3Shards& sh, const Qwen4Exl3PlainEntry& e, uint32_t rank, uint32_t tp,
                  const Qwen4RankTarget& tgt, const DeviceView& dst, const Qwen4Exl3Int8W32* native = nullptr) {
    Qwen4Exl3Shards::Ref r;
    if (!sh.find(e.ref.name, &r)) return exl3_err(ErrorCode::FormatError, "tensor vanished: " + e.key);
    const SafetensorsIndex& idx = sh.shard(e.ref.shard);
    if (e.int8_w32) {
        // EXL3-INT8 group-32 int8: dequantized to BF16 in the pinned staging buffer while streaming. Every sharding
        // mode is a set of whole-row ranges, and a row is `cols / 32` whole groups.
        Qwen4Exl3Shards::Ref rs;
        if (!sh.find(e.scales.name, &rs)) return exl3_err(ErrorCode::FormatError, "tensor vanished: " + e.scales.name);
        if (e.shape.size() != 2) return exl3_err(ErrorCode::FormatError, "int8_w32 tensor is not 2D: " + e.key);
        const SafetensorsIndex& sidx = sh.shard(e.scales.shard);
        const uint64_t          gpr  = e.shape[1] / kExl3Int8GroupSize; // groups per row
        const auto run = [&](const DeviceView& d, uint64_t row0, uint64_t rows) {
            return stream_qwen4_exl3_int8_w32(idx, *r.info, sidx, *rs.info, *tgt.stream, tgt.staging, d, row0 * gpr, rows * gpr);
        };
        if (native != nullptr && e.mode != Qwen4Shard::Replicate)
            return exl3_err(ErrorCode::Unsupported, "int8_w32 native copy needs a Replicate tensor: " + e.key);
        switch (e.mode) {
            case Qwen4Shard::Replicate:
                if (native != nullptr) {
                    // Whole tensor on every rank: BF16 dequantization + the native bytes, one staging pass each chunk.
                    return stream_qwen4_exl3_int8_w32(idx, *r.info, sidx, *rs.info, *tgt.stream, tgt.staging, dst, 0,
                                                      e.shape[0] * gpr, &native->q, &native->scales);
                }
                return run(dst, 0, e.shape[0]);
            case Qwen4Shard::RowSplit: {
                const uint64_t rows = e.shape[0] / tp;
                return run(dst, uint64_t(rank) * rows, rows);
            }
            case Qwen4Shard::QkvPack: {
                uint64_t o = 0;
                for (const auto& g : e.segments) {
                    const uint64_t rows = g.second / tp;
                    const uint64_t sb   = rows * e.row_bytes();
                    if (auto s = run(dst.slice(o, sb), g.first + uint64_t(rank) * rows, rows); !s.ok()) return s;
                    o += sb;
                }
                return Status::Ok();
            }
            case Qwen4Shard::ColSplit: break;
        }
        return exl3_err(ErrorCode::Unsupported, "int8_w32 ColSplit unsupported: " + e.key);
    }
    const uint64_t          rb  = e.row_bytes() / safetensors_dtype_size(e.dtype) * safetensors_dtype_size(e.src_dtype);
    const SafetensorsDType  cv  = e.src_dtype;
    switch (e.mode) {
        case Qwen4Shard::Replicate: return stream_range(idx, *r.info, tgt, dst, 0, r.info->nbytes(), cv);
        case Qwen4Shard::RowSplit: {
            const uint64_t rows = e.shape[0] / tp;
            return stream_range(idx, *r.info, tgt, dst, uint64_t(rank) * rows * rb, rows * rb, cv);
        }
        case Qwen4Shard::QkvPack: {
            uint64_t o = 0;
            for (const auto& g : e.segments) {
                const uint64_t rows = g.second / tp;
                const uint64_t sb   = rows * e.row_bytes();
                if (auto s = stream_range(idx, *r.info, tgt, dst.slice(o, sb), (g.first + uint64_t(rank) * rows) * rb, rows * rb, cv); !s.ok()) return s;
                o += sb;
            }
            return Status::Ok();
        }
        case Qwen4Shard::ColSplit: break;
    }
    return exl3_err(ErrorCode::Unsupported, "plain ColSplit unsupported: " + e.key);
}

Status load_rank(const Qwen4Exl3Shards& sh, const Qwen4Exl3Plan& plan, uint32_t rank, const Qwen4RankTarget& tgt,
                 Qwen4Exl3DeviceWeights* out, uint64_t* n_loaded, uint64_t* vram) {
    if (auto s = tgt.device->set_current(); !s.ok()) return s;
    const uint32_t tp = plan.tp;
    out->rank         = rank;
    out->tp           = tp;
    for (const Qwen4Exl3PlainEntry& e : plan.plains) {
        const uint64_t lb = e.local_bytes(tp);
        DeviceBuffer   buf;
        if (auto s = tgt.device->alloc_device(lb, &buf); !s.ok()) return s;
        *vram += lb;
        const DeviceView v = buf.view(0, lb);
        out->slabs.push_back(std::move(buf));
        out->exacts[e.key] = v;
        // [12-8] mHC mix weight stored as int8_w32: keep the checkpoint's I8 values + F16 scales on device too
        // (one slab: [ I8 rows*cols | 256-aligned | F16 rows*cols/32 ]). Replicate => identical on every rank.
        const Qwen4Exl3Int8W32* native = nullptr;
        if (plan.keep_hc_int8 && e.hc_mix && e.int8_w32 && e.mode == Qwen4Shard::Replicate && e.shape.size() == 2) {
            const uint64_t qb = e.shape[0] * e.shape[1];
            const uint64_t sb = qb / kExl3Int8GroupSize * 2;
            const uint64_t so = align256(qb);
            DeviceBuffer   nbuf;
            if (auto s = tgt.device->alloc_device(so + sb, &nbuf); !s.ok()) return s;
            *vram += so + sb;
            Qwen4Exl3Int8W32 n;
            n.q      = nbuf.view(0, qb);
            n.scales = nbuf.view(so, sb);
            n.rows   = e.shape[0];
            n.cols   = e.shape[1];
            out->slabs.push_back(std::move(nbuf));
            native = &(out->int8_w32[e.key] = n);
        }
        if (auto s = load_plain(sh, e, rank, tp, tgt, v, native); !s.ok()) return s;
        ++*n_loaded;
    }
    for (const Qwen4Exl3LinearEntry& e : plan.linears) {
        const uint64_t tb = e.trellis_bytes(tp), ub = e.suh_bytes(tp), vb = e.svh_bytes(tp);
        DeviceView     dT, dU, dV;
        if (e.group.empty()) {
            const uint64_t oT = 0, oU = align256(tb), oV = oU + align256(ub), total = oV + align256(vb);
            DeviceBuffer   buf;
            if (auto s = tgt.device->alloc_device(total, &buf); !s.ok()) return s;
            *vram += total;
            dT = buf.view(oT, tb);
            dU = buf.view(oU, ub);
            dV = buf.view(oV, vb);
            Qwen4Exl3Linear l;
            l.trellis = dT; l.suh = dU; l.svh = dV;
            l.K = e.local_k(tp); l.N = e.local_n(tp); l.k_bits = e.k_bits; l.codebook = e.codebook;
            out->linears[e.key] = l;
            out->slabs.push_back(std::move(buf));
        } else {
            // group = "<layer base>mlp.experts.<proj>"
            const size_t pos = e.group.find("mlp.experts.");
            if (pos == std::string::npos) return exl3_err(ErrorCode::FormatError, "bad expert group " + e.group);
            const std::string proj  = e.group.substr(pos + 12);
            Qwen4Exl3MoeLayer& layer = out->moe[e.group.substr(0, pos)];
            Qwen4Exl3MoeGroup& grp   = proj == "gate_proj" ? layer.gate : proj == "up_proj" ? layer.up : layer.down;
            if (!grp.valid()) {
                const uint64_t Ec = e.num_experts;
                const uint64_t oU = align256(Ec * tb), oV = oU + align256(Ec * ub), total = oV + align256(Ec * vb);
                DeviceBuffer   buf;
                if (auto s = tgt.device->alloc_device(total, &buf); !s.ok()) return s;
                *vram += total;
                grp.trellis = buf.view(0, Ec * tb);
                grp.suh = buf.view(oU, Ec * ub);
                grp.svh = buf.view(oV, Ec * vb);
                grp.E = e.num_experts; grp.K = e.local_k(tp); grp.N = e.local_n(tp); grp.k_bits = e.k_bits;
                grp.codebook = e.codebook;
                out->slabs.push_back(std::move(buf));
            }
            dT = grp.trellis.slice(uint64_t(e.expert) * tb, tb);
            dU = grp.suh.slice(uint64_t(e.expert) * ub, ub);
            dV = grp.svh.slice(uint64_t(e.expert) * vb, vb);
        }
        if (auto s = load_linear(sh, e, rank, tp, tgt, dT, dU, dV); !s.ok()) return s;
        ++*n_loaded;
    }
    return tgt.stream->synchronize();
}

} // namespace

Status load_qwen4_exl3_weights(const Qwen4Config& cfg, const Qwen4Exl3ShardIndex& shards, const Qwen4Exl3LoadPlan& plan,
                               std::span<Qwen4RankTarget> ranks, std::vector<Qwen4Exl3DeviceWeights>* out,
                               Qwen4LoadStats* stats) {
    (void)cfg;
    if (out == nullptr) return exl3_err(ErrorCode::InvalidArgument, "null out");
    if (ranks.size() != plan.tp) return exl3_err(ErrorCode::InvalidArgument, "ranks.size() != plan.tp");
    uint64_t staging_total = 0;
    for (const auto& r : ranks) {
        if (r.device == nullptr || r.stream == nullptr || !r.staging.valid())
            return exl3_err(ErrorCode::InvalidArgument, "rank target needs device, stream and staging");
        staging_total += r.staging.size;
    }
    if (staging_total > kDefaultPinnedCapBytes)
        return exl3_err(ErrorCode::OutOfMemory, "total pinned staging exceeds the 512 MiB PinnedPool cap");

    out->clear();
    out->resize(plan.tp);
    std::vector<Status>      results(plan.tp);
    std::vector<uint64_t>    loaded(plan.tp, 0), vram(plan.tp, 0);
    std::vector<std::thread> threads;
    for (uint32_t r = 0; r < plan.tp; ++r) {
        threads.emplace_back([&, r] { results[r] = load_rank(shards, plan, r, ranks[r], &(*out)[r], &loaded[r], &vram[r]); });
    }
    for (auto& t : threads) t.join();
    if (stats != nullptr) {
        stats->checkpoint_tensors  = plan.checkpoint_tensors;
        stats->visual_skipped      = 0;
        stats->host_ple_tensors    = 0;
        stats->rank_tensors_loaded = loaded;
        stats->rank_vram_bytes     = vram;
        stats->int8_w32_tensors    = plan.int8_w32_tensors;
        stats->hc_int8_w32_native  = plan.keep_hc_int8 ? plan.hc_int8_w32_tensors : 0;
        stats->mul24_linears       = plan.mul24_linears;
        stats->has_mtp             = plan.has_mtp;
    }
    for (uint32_t r = 0; r < plan.tp; ++r) {
        if (!results[r].ok()) {
            out->clear();
            return Status::Err(results[r].code, "rank " + std::to_string(r) + ": " + results[r].message);
        }
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
