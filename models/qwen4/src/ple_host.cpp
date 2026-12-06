#include "qwen4/ple_host.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <thread>

namespace magneto::qwen4 {

int64_t ple_hash_row(const PleContext& ctx, int32_t cur, uint32_t order, const int64_t M[3], int64_t vocab,
                     int64_t offset) noexcept {
    // Wrapping multiply in uint64_t (signed overflow is UB). Token ids are non-negative.
    const uint64_t t0 = uint64_t(int64_t(cur));
    const uint64_t t1 = uint64_t(ctx.prev1);
    const uint64_t t2 = uint64_t(ctx.prev2);
    uint64_t       x;
    if constexpr (kPleCurrentFirst) {
        x = (t0 * uint64_t(M[0])) ^ (t1 * uint64_t(M[1]));
        if (order >= 3) x ^= (t2 * uint64_t(M[2]));
    } else { // oldest-first: bigram (prev1, cur); trigram (prev2, prev1, cur)
        x = (order >= 3) ? ((t2 * uint64_t(M[0])) ^ (t1 * uint64_t(M[1])) ^ (t0 * uint64_t(M[2])))
                         : ((t1 * uint64_t(M[0])) ^ (t0 * uint64_t(M[1])));
    }
    const int64_t sx = std::bit_cast<int64_t>(x);
    // Python/PyTorch floor-modulo for a positive divisor (C++ `%` truncates toward zero).
    int64_t r = sx % vocab;
    if (r < 0) r += vocab;
    return r + offset;
}

uint16_t ple_f32_to_bf16_rne(float v) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void ple_dequant_int8row_bf16(const uint8_t* u8, uint16_t scale_f16, uint32_t d, uint16_t* out) noexcept {
    const float sc = fitq_f16_to_f32(scale_f16);
    for (uint32_t c = 0; c < d; ++c) {
        out[c] = ple_f32_to_bf16_rne(sc * static_cast<float>(static_cast<int32_t>(u8[c]) - 128));
    }
}

PleHostTables::~PleHostTables() {
    if (arena_ != nullptr) munmap(arena_, arena_bytes_);
    if (scales_ != nullptr) munmap(scales_, scale_bytes_);
}

namespace {

Status err(ErrorCode c, const std::string& m) { return Status::Err(c, "qwen4 ple: " + m); }

Status read_i64(const SafetensorsIndex& idx, const std::string& name, uint64_t expect_n, std::vector<int64_t>* out) {
    const SafetensorsTensorInfo* t = idx.find(name);
    if (t == nullptr) return err(ErrorCode::FormatError, "missing tensor " + name);
    if (t->dtype != SafetensorsDType::I64 || t->shape.size() != 1 || (expect_n && t->shape[0] != expect_n))
        return err(ErrorCode::FormatError, "bad dtype/shape for " + name + " (want I64 [" + std::to_string(expect_n) + "])");
    out->assign(t->shape[0], 0);
    return idx.pread_tensor(*t, out->data(), t->nbytes());
}

} // namespace

Status PleHostTables::load(const SafetensorsIndex& index, const Qwen4Config& cfg, uint32_t layer,
                           std::unique_ptr<PleHostTables>* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    if (cfg.split_ngram_parts == 0) return err(ErrorCode::FormatError, "split_ngram_parts == 0");
    const uint32_t nh = cfg.ple_num_heads();
    if (nh == 0) return err(ErrorCode::FormatError, "zero PLE heads");
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.";

    auto t = std::unique_ptr<PleHostTables>(new PleHostTables());
    t->eos_             = cfg.ple_eos();
    t->heads_per_ngram_ = cfg.heads_per_ngram;
    t->row_dim_         = cfg.ple_row_dim();

    std::vector<int64_t> mult;
    if (auto s = read_i64(index, base + "layer_multipliers", 3, &mult); !s.ok()) return s;
    std::memcpy(t->mult_, mult.data(), sizeof(t->mult_));
    if (auto s = read_i64(index, base + "ngram_heads_offsets", nh, &t->offsets_); !s.ok()) return s;
    if (auto s = read_i64(index, base + "ngram_heads_vocab_sizes", nh, &t->vocabs_); !s.ok()) return s;
    for (int64_t v : t->vocabs_)
        if (v <= 0) return err(ErrorCode::FormatError, "ngram_heads_vocab_sizes must be > 0");

    // weight_scale: BF16 [1] -> FP32 (BF16 is the top 16 bits of an FP32).
    {
        const auto* ws = index.find(base + "ngram_embedding.weight_scale");
        if (ws == nullptr) return err(ErrorCode::FormatError, "missing ngram_embedding.weight_scale");
        if (ws->numel() != 1) return err(ErrorCode::FormatError, "weight_scale must have 1 element");
        if (ws->dtype == SafetensorsDType::BF16) {
            uint16_t b = 0;
            if (auto s = index.pread_tensor(*ws, &b, 2); !s.ok()) return s;
            const uint32_t u = uint32_t(b) << 16;
            std::memcpy(&t->weight_scale_, &u, 4);
        } else if (ws->dtype == SafetensorsDType::F32) {
            if (auto s = index.pread_tensor(*ws, &t->weight_scale_, 4); !s.ok()) return s;
        } else {
            return err(ErrorCode::FormatError, "weight_scale dtype must be BF16 or F32");
        }
    }

    // Shards: integer order 0..N-1 (NEVER lexicographic: shard_10 sorts before shard_2).
    std::vector<const SafetensorsTensorInfo*> shards;
    uint64_t rows = 0;
    for (uint32_t i = 0; i < cfg.split_ngram_parts; ++i) {
        const std::string n = base + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const auto*       s = index.find(n);
        if (s == nullptr) return err(ErrorCode::FormatError, "missing tensor " + n);
        if (s->dtype != SafetensorsDType::F8_E4M3 || s->shape.size() != 2 || s->shape[1] != t->row_dim_)
            return err(ErrorCode::FormatError, "bad dtype/shape for " + n + " (want F8_E4M3 [rows, " + std::to_string(t->row_dim_) + "])");
        rows += s->shape[0];
        shards.push_back(s);
    }
    const uint64_t want_rows = uint64_t(t->offsets_.back() + t->vocabs_.back());
    // Real shards carry trailing alignment rows (rows > want_rows); only too few rows is an error.
    if (rows < want_rows)
        return err(ErrorCode::FormatError, "summed shard rows " + std::to_string(rows) + " < offsets.back()+vocab_sizes.back() " + std::to_string(want_rows));
    for (uint32_t h = 0; h < nh; ++h) {
        if (t->offsets_[h] < 0 || uint64_t(t->offsets_[h] + t->vocabs_[h]) > rows)
            return err(ErrorCode::FormatError, "head " + std::to_string(h) + " range exceeds table rows");
    }

    t->total_rows_  = rows;
    t->arena_bytes_ = rows * t->row_dim_;
    void* mem = mmap(nullptr, t->arena_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return err(ErrorCode::OutOfMemory, "anonymous arena mmap failed (" + std::to_string(t->arena_bytes_) + " B)");
    t->arena_ = static_cast<uint8_t*>(mem);
#ifdef MADV_HUGEPAGE
    (void)madvise(mem, t->arena_bytes_, MADV_HUGEPAGE);
#endif
    uint64_t off = 0;
    for (const auto* s : shards) {
        if (auto st = index.pread_tensor(*s, t->arena_ + off, s->nbytes()); !st.ok()) return st;
        off += s->nbytes();
    }
    *out = std::move(t);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// FITQ v1.0 (`int8row`) path
namespace {

Status read_exact_ints(const FitqFile& f, const std::string& name, uint64_t expect_n, std::vector<int64_t>* out) {
    const FitqTensorRecord* rec = f.find_tensor(name);
    if (rec == nullptr) return err(ErrorCode::FormatError, "missing FITQ tensor " + name);
    if (rec->kind != FitqStorageKind::Exact || rec->shape.size() != 1 || rec->shape[0] != expect_n)
        return err(ErrorCode::FormatError, "bad kind/shape for " + name + " (want exact [" + std::to_string(expect_n) + "])");
    const FitqExactDType dt = rec->exact_dtype;
    if (dt != FitqExactDType::I32 && dt != FitqExactDType::I64 && dt != FitqExactDType::U32 && dt != FitqExactDType::U64)
        return err(ErrorCode::FormatError, name + ": exact dtype must be I32/I64/U32/U64 (got " + rec->exact_dtype_raw + ")");
    const size_t esz = fitq_exact_dtype_size(dt);
    try {
        const std::vector<uint8_t> raw = f.read_part_bytes(*rec, "data");
        if (raw.size() != expect_n * esz) return err(ErrorCode::FormatError, name + ": unexpected byte size");
        out->assign(size_t(expect_n), 0);
        for (uint64_t i = 0; i < expect_n; ++i) {
            const uint8_t* p = raw.data() + i * esz;
            int64_t        v = 0;
            switch (dt) {
                case FitqExactDType::I32: { int32_t x;  std::memcpy(&x, p, 4); v = x; break; }
                case FitqExactDType::U32: { uint32_t x; std::memcpy(&x, p, 4); v = int64_t(x); break; }
                case FitqExactDType::U64: { uint64_t x; std::memcpy(&x, p, 8); v = std::bit_cast<int64_t>(x); break; }
                default:                  { std::memcpy(&v, p, 8); break; }
            }
            (*out)[size_t(i)] = v;
        }
    } catch (const std::exception& e) {
        return err(ErrorCode::IoError, name + ": " + e.what());
    }
    return Status::Ok();
}

} // namespace

Status PleHostTables::alloc_arenas(uint64_t rows, bool with_scales) {
    total_rows_  = rows;
    arena_bytes_ = rows * row_dim_;
    void* mem = mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return err(ErrorCode::OutOfMemory, "anonymous arena mmap failed (" + std::to_string(arena_bytes_) + " B)");
    arena_ = static_cast<uint8_t*>(mem);
#ifdef MADV_HUGEPAGE
    (void)madvise(mem, arena_bytes_, MADV_HUGEPAGE);
#endif
    if (with_scales) {
        scale_bytes_ = rows * sizeof(uint16_t);
        void* sm = mmap(nullptr, scale_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sm == MAP_FAILED) {
            scale_bytes_ = 0;
            return err(ErrorCode::OutOfMemory, "anonymous scale arena mmap failed");
        }
        scales_ = static_cast<uint16_t*>(sm);
    }
    return Status::Ok();
}

Status PleHostTables::load_fitq(const FitqFile& file, const Qwen4Config& cfg, uint32_t layer,
                                std::unique_ptr<PleHostTables>* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    if (cfg.split_ngram_parts == 0) return err(ErrorCode::FormatError, "split_ngram_parts == 0");
    const uint32_t nh = cfg.ple_num_heads();
    if (nh == 0) return err(ErrorCode::FormatError, "zero PLE heads");
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.";

    auto t = std::unique_ptr<PleHostTables>(new PleHostTables());
    t->storage_         = PleStorage::Int8Row;
    t->eos_             = cfg.ple_eos();
    t->heads_per_ngram_ = cfg.heads_per_ngram;
    t->row_dim_         = cfg.ple_row_dim();
    t->weight_scale_    = 1.0f; // scale lives per row inside the FITQ record

    std::vector<int64_t> mult;
    if (auto s = read_exact_ints(file, base + "layer_multipliers", 3, &mult); !s.ok()) return s;
    std::memcpy(t->mult_, mult.data(), sizeof(t->mult_));
    if (auto s = read_exact_ints(file, base + "ngram_heads_offsets", nh, &t->offsets_); !s.ok()) return s;
    if (auto s = read_exact_ints(file, base + "ngram_heads_vocab_sizes", nh, &t->vocabs_); !s.ok()) return s;
    for (int64_t v : t->vocabs_)
        if (v <= 0) return err(ErrorCode::FormatError, "ngram_heads_vocab_sizes must be > 0");

    // Shards: integer order 0..N-1 (NEVER lexicographic).
    std::vector<const FitqTensorRecord*> shards;
    std::vector<uint64_t>                row_off;
    uint64_t                             rows = 0;
    for (uint32_t i = 0; i < cfg.split_ngram_parts; ++i) {
        const std::string n = base + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const FitqTensorRecord* s = file.find_tensor(n);
        if (s == nullptr) return err(ErrorCode::FormatError, "missing FITQ tensor " + n);
        if (s->kind != FitqStorageKind::Int8Row || s->shape.size() != 2 || s->shape[1] != t->row_dim_)
            return err(ErrorCode::FormatError, "bad kind/shape for " + n + " (want int8row [rows, " + std::to_string(t->row_dim_) + "])");
        row_off.push_back(rows);
        rows += s->shape[0];
        shards.push_back(s);
    }
    const uint64_t want_rows = uint64_t(t->offsets_.back() + t->vocabs_.back());
    if (rows < want_rows)
        return err(ErrorCode::FormatError, "summed shard rows " + std::to_string(rows) + " < offsets.back()+vocab_sizes.back() " + std::to_string(want_rows));
    for (uint32_t h = 0; h < nh; ++h) {
        if (t->offsets_[h] < 0 || uint64_t(t->offsets_[h] + t->vocabs_[h]) > rows)
            return err(ErrorCode::FormatError, "head " + std::to_string(h) + " range exceeds table rows");
    }
    if (auto s = t->alloc_arenas(rows, /*with_scales=*/true); !s.ok()) return s;

    // Parallel shard reads straight into the arenas (pread on the shared fd is thread-safe).
    std::atomic<uint32_t> next{0};
    std::atomic<bool>     failed{false};
    std::mutex            emu;
    Status                first_err = Status::Ok();
    auto                  worker = [&] {
        for (;;) {
            const uint32_t i = next.fetch_add(1);
            if (i >= shards.size() || failed.load()) return;
            try {
                file.read_part(*shards[i], "u8", t->arena_ + row_off[i] * t->row_dim_);
                file.read_part(*shards[i], "scale", reinterpret_cast<uint8_t*>(t->scales_) + row_off[i] * sizeof(uint16_t));
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(emu);
                if (!failed.exchange(true)) first_err = err(ErrorCode::IoError, "shard " + std::to_string(i) + ": " + e.what());
                return;
            }
        }
    };
    const uint32_t           nthreads = std::max<uint32_t>(1, std::min<uint32_t>(8, uint32_t(shards.size())));
    std::vector<std::thread> pool;
    for (uint32_t i = 0; i < nthreads; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    if (failed.load()) return first_err;

    *out = std::move(t);
    return Status::Ok();
}

Status PleHostTables::from_int8row_host(const Qwen4Config& cfg, const int64_t mult[3], std::vector<int64_t> offsets,
                                        std::vector<int64_t> vocabs, uint32_t row_dim, std::span<const uint8_t> u8,
                                        std::span<const uint16_t> scale_f16, std::unique_ptr<PleHostTables>* out) {
    if (out == nullptr || row_dim == 0) return err(ErrorCode::InvalidArgument, "null out / zero row_dim");
    const uint64_t rows = scale_f16.size();
    if (u8.size() != rows * row_dim) return err(ErrorCode::InvalidArgument, "u8 size != rows * row_dim");
    if (offsets.empty() || offsets.size() != vocabs.size()) return err(ErrorCode::InvalidArgument, "offsets/vocabs mismatch");
    for (size_t h = 0; h < offsets.size(); ++h) {
        if (vocabs[h] <= 0 || offsets[h] < 0 || uint64_t(offsets[h] + vocabs[h]) > rows)
            return err(ErrorCode::FormatError, "head range exceeds table rows");
    }
    auto t = std::unique_ptr<PleHostTables>(new PleHostTables());
    t->storage_         = PleStorage::Int8Row;
    t->eos_             = cfg.ple_eos();
    t->heads_per_ngram_ = cfg.heads_per_ngram;
    t->row_dim_         = row_dim;
    t->offsets_         = std::move(offsets);
    t->vocabs_          = std::move(vocabs);
    std::memcpy(t->mult_, mult, sizeof(t->mult_));
    if (auto s = t->alloc_arenas(rows, /*with_scales=*/true); !s.ok()) return s;
    std::memcpy(t->arena_, u8.data(), u8.size());
    std::memcpy(t->scales_, scale_f16.data(), scale_f16.size() * sizeof(uint16_t));
    *out = std::move(t);
    return Status::Ok();
}

namespace {
std::mutex                                                     g_ple_cache_mu;
std::map<std::string, std::weak_ptr<const PleHostTables>>      g_ple_cache;
} // namespace

Status PleHostTables::get_or_load(const std::string& key, const Loader& loader,
                                  std::shared_ptr<const PleHostTables>* out) {
    if (out == nullptr || !loader) return err(ErrorCode::InvalidArgument, "null out / loader");
    std::lock_guard<std::mutex> lk(g_ple_cache_mu); // held across the load: replicas never double-allocate
    auto it = g_ple_cache.find(key);
    if (it != g_ple_cache.end()) {
        if (auto sp = it->second.lock()) {
            *out = std::move(sp);
            return Status::Ok();
        }
        g_ple_cache.erase(it);
    }
    std::unique_ptr<PleHostTables> fresh;
    if (auto s = loader(&fresh); !s.ok()) return s;
    if (!fresh) return err(ErrorCode::InvalidArgument, "loader returned no table");
    std::shared_ptr<const PleHostTables> sp(std::move(fresh));
    g_ple_cache[key] = sp;
    *out             = std::move(sp);
    return Status::Ok();
}

std::string PleHostTables::cache_key_for_fitq(const std::string& fitq_file, uint32_t layer) {
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(std::filesystem::path(fitq_file), ec);
    if (ec) canon = std::filesystem::absolute(std::filesystem::path(fitq_file), ec);
    return canon.string() + "#ple_layer=" + std::to_string(layer);
}

Status PleHostTables::get_or_load_fitq(const std::string& fitq_path, const Qwen4Config& cfg, uint32_t layer,
                                       std::shared_ptr<const PleHostTables>* out) {
    Qwen4FitqPaths paths;
    if (auto s = resolve_qwen4_fitq_paths(fitq_path, &paths); !s.ok()) return s;
    const std::string key = cache_key_for_fitq(paths.fitq_file, layer);
    return get_or_load(
        key,
        [&](std::unique_ptr<PleHostTables>* o) -> Status {
            try {
                FitqOpenOptions opts{};
                opts.verify_payload_sha256 = false;
                opts.verify_source_files   = false;
                const FitqFile file        = FitqFile::open(paths.fitq_file, opts);
                return load_fitq(file, cfg, layer, o);
            } catch (const std::exception& e) {
                return err(ErrorCode::FormatError, std::string("FITQ open: ") + e.what());
            }
        },
        out);
}

void PleHostTables::compute_ngram_indices(const PleContext& ctx, int32_t cur, int64_t* out) const noexcept {
    for (uint32_t h = 0; h < num_heads(); ++h) {
        const uint32_t order = 2 + h / heads_per_ngram_;
        out[h] = ple_hash_row(ctx, cur, order, mult_, vocabs_[h], offsets_[h]);
    }
}

Status PleHostTables::gather_fp8(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst,
                                 uint64_t dst_bytes) const {
    if (storage_ != PleStorage::Fp8E4M3) return err(ErrorCode::InvalidArgument, "gather_fp8 on a non-FP8 table (use gather_bf16)");
    if (ctxs.size() != tokens.size()) return err(ErrorCode::InvalidArgument, "ctxs.size() != tokens.size()");
    if (dst_bytes < tokens.size() * bytes_per_token()) return err(ErrorCode::InvalidArgument, "dst too small");
    std::vector<int64_t> idx(num_heads());
    uint8_t*             p = dst;
    for (size_t i = 0; i < tokens.size(); ++i) {
        compute_ngram_indices(ctxs[i], tokens[i], idx.data());
        for (uint32_t h = 0; h < num_heads(); ++h) {
            std::memcpy(p, row(uint64_t(idx[h])), row_dim_);
            p += row_dim_;
        }
    }
    return Status::Ok();
}

Status PleHostTables::gather_bf16(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint16_t* dst,
                                  uint64_t dst_bytes) const {
    if (storage_ != PleStorage::Int8Row) return err(ErrorCode::InvalidArgument, "gather_bf16 on a non-Int8Row table");
    if (ctxs.size() != tokens.size()) return err(ErrorCode::InvalidArgument, "ctxs.size() != tokens.size()");
    if (dst_bytes < tokens.size() * bytes_per_token()) return err(ErrorCode::InvalidArgument, "dst too small");
    std::vector<int64_t> idx(num_heads());
    uint16_t*            p = dst;
    for (size_t i = 0; i < tokens.size(); ++i) {
        compute_ngram_indices(ctxs[i], tokens[i], idx.data());
        for (uint32_t h = 0; h < num_heads(); ++h) {
            const uint64_t g = uint64_t(idx[h]);
            ple_dequant_int8row_bf16(row(g), scales_[g], row_dim_, p);
            p += row_dim_;
        }
    }
    return Status::Ok();
}

Status PleHostTables::gather_rows_to_pinned(std::span<const int32_t> tokens, PleContext* ctx, const PinnedView& dst) const {
    if (ctx == nullptr || (!tokens.empty() && !dst.valid())) return err(ErrorCode::InvalidArgument, "bad ctx/dst");
    std::vector<PleContext> ctxs(tokens.size());
    PleContext              c = *ctx;
    for (size_t i = 0; i < tokens.size(); ++i) {
        ctxs[i] = c;
        c       = c.advanced(tokens[i], eos_);
    }
    const Status s = (storage_ == PleStorage::Int8Row)
                         ? gather_bf16(tokens, ctxs, static_cast<uint16_t*>(dst.host_ptr), dst.size)
                         : gather_fp8(tokens, ctxs, static_cast<uint8_t*>(dst.host_ptr), dst.size);
    if (!s.ok()) return s;
    *ctx = c;
    return Status::Ok();
}

} // namespace magneto::qwen4
