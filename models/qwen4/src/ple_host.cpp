#include "qwen4/ple_host.hpp"

#include <sys/mman.h>

#include <bit>
#include <cstring>
#include <string>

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

PleHostTables::~PleHostTables() {
    if (arena_ != nullptr) munmap(arena_, arena_bytes_);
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

void PleHostTables::compute_ngram_indices(const PleContext& ctx, int32_t cur, int64_t* out) const noexcept {
    for (uint32_t h = 0; h < num_heads(); ++h) {
        const uint32_t order = 2 + h / heads_per_ngram_;
        out[h] = ple_hash_row(ctx, cur, order, mult_, vocabs_[h], offsets_[h]);
    }
}

Status PleHostTables::gather_fp8(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst,
                                 uint64_t dst_bytes) const {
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

Status PleHostTables::gather_rows_to_pinned(std::span<const int32_t> tokens, PleContext* ctx, const PinnedView& dst) const {
    if (ctx == nullptr || (!tokens.empty() && !dst.valid())) return err(ErrorCode::InvalidArgument, "bad ctx/dst");
    std::vector<PleContext> ctxs(tokens.size());
    PleContext              c = *ctx;
    for (size_t i = 0; i < tokens.size(); ++i) {
        ctxs[i] = c;
        c       = c.advanced(tokens[i], eos_);
    }
    if (auto s = gather_fp8(tokens, ctxs, static_cast<uint8_t*>(dst.host_ptr), dst.size); !s.ok()) return s;
    *ctx = c;
    return Status::Ok();
}

} // namespace magneto::qwen4
