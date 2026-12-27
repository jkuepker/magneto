#include "qwen4/ple_host.hpp"

#include <fcntl.h>   // [P30] open / posix_fadvise (POSIX_FADV_DONTNEED)
#include <sys/mman.h>
#include <unistd.h>  // [P30] close

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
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

void ple_dequant_int8row_bf16_scalar(const uint8_t* u8, uint16_t scale_f16, uint32_t d, uint16_t* out) noexcept {
    const float sc = fitq_f16_to_f32(scale_f16);
    for (uint32_t c = 0; c < d; ++c) {
        out[c] = ple_f32_to_bf16_rne(sc * static_cast<float>(static_cast<int32_t>(u8[c]) - 128));
    }
}

void ple_dequant_int8sym32_bf16_scalar(const int8_t* q, const uint16_t* sc, uint32_t d, uint16_t* out) noexcept {
    const uint32_t ng = d / 32u;
    for (uint32_t g = 0; g < ng; ++g) {
        const float    sc_f32 = fitq_f16_to_f32(sc[g]);  // hoisted: once per 32-element group
        const int8_t*  qg     = q + g * 32u;
        uint16_t*      og     = out + g * 32u;
        for (uint32_t c = 0; c < 32u; ++c) og[c] = ple_f32_to_bf16_rne(sc_f32 * static_cast<float>(qg[c]));
    }
}

// ---- [P18-PLE] SIMD dequant (MAGNETO_Q4_PLE_SIMD_P18) -------------------------------------------------------------------
namespace {

std::atomic<int> g_ple_simd_override{-1};
std::atomic<int> g_ple_xlayer_override{-1};

// Branchless RNE, the form of the device `f32_to_bf16_bits_rne`: a plain select (no branch) so GCC / clang -O3 vectorize the
// loops below. Bit-identical to `ple_f32_to_bf16_rne` for every float (NaN -> quiet NaN with the sign / top payload kept;
// non-NaN: `u + 0x7FFF + lsb` cannot wrap for any non-NaN u, the NaN lane's unused sum may wrap harmlessly).
inline uint16_t ple_bf16_rne_bl(float v) noexcept {
    const uint32_t u    = std::bit_cast<uint32_t>(v);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne);
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MAGNETO_PLE_X86_AVX2_CLONE 1
#define MAGNETO_PLE_AVX2 __attribute__((target("avx2")))
#else
#define MAGNETO_PLE_X86_AVX2_CLONE 0
#endif

// The loop bodies. `always_inline` so the SAME source is compiled in the baseline TU target AND in the AVX2 clone below. The
// AVX2 target has no FMA, so `sc * x` is never contracted; every op (cvt, mul, integer RNE) is lane-wise IEEE == scalar.
__attribute__((always_inline)) inline void int8row_body(const uint8_t* u8, float sc, uint32_t d, uint16_t* out) noexcept {
    for (uint32_t c = 0; c < d; ++c) out[c] = ple_bf16_rne_bl(sc * static_cast<float>(static_cast<int32_t>(u8[c]) - 128));
}
__attribute__((always_inline)) inline void sym32_body(const int8_t* q, float sc, uint16_t* out) noexcept {
    for (uint32_t c = 0; c < 32u; ++c) out[c] = ple_bf16_rne_bl(sc * static_cast<float>(q[c]));
}

void int8row_base(const uint8_t* u8, float sc, uint32_t d, uint16_t* out) noexcept { int8row_body(u8, sc, d, out); }
void sym32_base(const int8_t* q, float sc, uint16_t* out) noexcept { sym32_body(q, sc, out); }
#if MAGNETO_PLE_X86_AVX2_CLONE
MAGNETO_PLE_AVX2 void int8row_avx2(const uint8_t* u8, float sc, uint32_t d, uint16_t* out) noexcept { int8row_body(u8, sc, d, out); }
MAGNETO_PLE_AVX2 void sym32_avx2(const int8_t* q, float sc, uint16_t* out) noexcept { sym32_body(q, sc, out); }
bool ple_cpu_avx2() noexcept {
    static const bool v = __builtin_cpu_supports("avx2") != 0;
    return v;
}
#endif

} // namespace

bool ple_simd_p18_enabled() noexcept {
    const int ov = g_ple_simd_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_SIMD_P18");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}
void ple_set_simd_p18_override_for_test(int mode) noexcept {
    g_ple_simd_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : 1), std::memory_order_relaxed);
}

bool ple_xlayer_p18_enabled() noexcept {
    const int ov = g_ple_xlayer_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_XLAYER_P18");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}
void ple_set_xlayer_p18_override_for_test(int mode) noexcept {
    g_ple_xlayer_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : 1), std::memory_order_relaxed);
}

// ---- [P30] MAGNETO_Q4_PLE_MADV_P30 (default 1; exactly "0" off) ---------------------------------------------------------
// (a) `alloc_arenas`: MADV_RANDOM on BOTH the row arena and the FP16 scale arena (n-gram hashed rows are uniformly random:
//     no swap-in readahead / fault-around waste); MADV_HUGEPAGE stays as before (independent VMA flags).
// (b) `load_fitq`: POSIX_FADV_DONTNEED on the exact PLE shard byte ranges once they sit in the anonymous arenas.
// (c) `load_qwen4_fitq_weights` (weights_fitq.cpp): POSIX_FADV_DONTNEED on the whole container after the GPU stream.
// Advisory only (no data / Status / layout change). External linkage, no header declaration (`qwen4/ple_host.hpp` is frozen in
// P30): weights_fitq.cpp and the P30 test declare it themselves. Test override: -1 = env, 0 = off, else on.
namespace {
std::atomic<int> g_ple_madv_p30_override{-1};
} // namespace

bool ple_madv_p30_enabled() noexcept {
    const int ov = g_ple_madv_p30_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_MADV_P30");
        return v != nullptr && v[0] != '\0' && v[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return enabled;
}
void ple_set_madv_p30_override_for_test(int mode) noexcept {
    g_ple_madv_p30_override.store(mode < 0 ? -1 : (mode == 0 ? 0 : 1), std::memory_order_relaxed);
}

void ple_dequant_int8row_bf16(const uint8_t* u8, uint16_t scale_f16, uint32_t d, uint16_t* out) noexcept {
    if (!ple_simd_p18_enabled()) {
        ple_dequant_int8row_bf16_scalar(u8, scale_f16, d, out);
        return;
    }
    const float sc = fitq_f16_to_f32(scale_f16);  // scalar, once per row (bit-identical to the reference)
#if MAGNETO_PLE_X86_AVX2_CLONE
    if (ple_cpu_avx2()) {
        int8row_avx2(u8, sc, d, out);
        return;
    }
#endif
    int8row_base(u8, sc, d, out);
}

void ple_dequant_int8sym32_bf16(const int8_t* q, const uint16_t* sc, uint32_t d, uint16_t* out) noexcept {
    if (!ple_simd_p18_enabled()) {
        ple_dequant_int8sym32_bf16_scalar(q, sc, d, out);
        return;
    }
    const uint32_t ng = d / 32u;
#if MAGNETO_PLE_X86_AVX2_CLONE
    if (ple_cpu_avx2()) {
        for (uint32_t g = 0; g < ng; ++g) sym32_avx2(q + g * 32u, fitq_f16_to_f32(sc[g]), out + g * 32u);
        return;
    }
#endif
    for (uint32_t g = 0; g < ng; ++g) sym32_base(q + g * 32u, fitq_f16_to_f32(sc[g]), out + g * 32u);
}

void ple_dequant_packedrow_bf16(FitqCodeType code, const uint32_t* words, uint16_t scale_f16, float unit, uint32_t d,
                                uint16_t* out) noexcept {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (sp == nullptr) return;
    uint8_t        q[256];
    const uint32_t full = d / 256u;
    const uint32_t tail = d % 256u;
    for (uint32_t p = 0; p < full; ++p) { // mirrors `FitqFile::decode_packedrow_f32` ring by ring
        fitq_decode_ring(code, words + size_t(p) * sp->W, 256u, q);
        for (uint32_t j = 0; j < 256u; ++j) out[p * 256u + j] = ple_f32_to_bf16_rne(fitq_packed_weight(code, q[j], unit, scale_f16));
    }
    if (tail > 0u) {
        fitq_decode_ring(code, words + size_t(full) * sp->W, tail, q);
        for (uint32_t j = 0; j < tail; ++j) out[full * 256u + j] = ple_f32_to_bf16_rne(fitq_packed_weight(code, q[j], unit, scale_f16));
    }
}

void ple_dequant_fitq2_packedrow_bf16(Fitq2CodeType code, const uint32_t* words, uint16_t scale_f16, float unit,
                                      uint32_t d, uint16_t* out) noexcept {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    if (sp == nullptr) return;
    const float    sc_f32 = fitq_f16_to_f32(scale_f16);
    uint8_t        q[256];
    const uint32_t full = d / 256u;
    const uint32_t tail = d % 256u;
    for (uint32_t p = 0; p < full; ++p) {
        fitq2_decode_ring(code, words + size_t(p) * sp->W, 256u, q);
        for (uint32_t j = 0; j < 256u; ++j) {
            out[p * 256u + j] = ple_f32_to_bf16_rne(fitq2_packed_weight_f32(code, q[j], unit, sc_f32));
        }
    }
    if (tail > 0u) {
        fitq2_decode_ring(code, words + size_t(full) * sp->W, tail, q);
        for (uint32_t j = 0; j < tail; ++j) {
            out[full * 256u + j] = ple_f32_to_bf16_rne(fitq2_packed_weight_f32(code, q[j], unit, sc_f32));
        }
    }
}

bool ple_w11_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_W11");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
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
    t->row_stride_  = t->row_dim_;
    t->arena_bytes_ = rows * t->row_dim_;
    void* mem = mmap(nullptr, t->arena_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return err(ErrorCode::OutOfMemory, "anonymous arena mmap failed (" + std::to_string(t->arena_bytes_) + " B)");
    t->arena_ = static_cast<uint8_t*>(mem);
#ifdef MADV_HUGEPAGE
    (void)madvise(mem, t->arena_bytes_, MADV_HUGEPAGE);
#endif
#if defined(__linux__) && defined(MADV_RANDOM)
    if (ple_madv_p30_enabled()) (void)madvise(mem, t->arena_bytes_, MADV_RANDOM);  // [P30] same as alloc_arenas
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

Status PleHostTables::alloc_arenas(uint64_t rows, uint32_t scales_per_row, uint32_t elem_bytes, uint64_t row_bytes) {
    total_rows_  = rows;
    row_stride_  = row_bytes != 0 ? row_bytes : uint64_t(row_dim_) * elem_bytes;
    arena_bytes_ = rows * row_stride_;
    void* mem = mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return err(ErrorCode::OutOfMemory, "anonymous arena mmap failed (" + std::to_string(arena_bytes_) + " B)");
    arena_ = static_cast<uint8_t*>(mem);
#ifdef MADV_HUGEPAGE
    (void)madvise(mem, arena_bytes_, MADV_HUGEPAGE);
#endif
#if defined(__linux__) && defined(MADV_RANDOM)
    // [P30] hashed n-gram rows are random access: no readahead / fault-around (VM_RAND_READ is independent of VM_HUGEPAGE).
    if (ple_madv_p30_enabled()) (void)madvise(mem, arena_bytes_, MADV_RANDOM);
#endif
    if (scales_per_row != 0) {
        scale_bytes_ = rows * scales_per_row * sizeof(uint16_t);
        void* sm = mmap(nullptr, scale_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sm == MAP_FAILED) {
            scale_bytes_ = 0;
            return err(ErrorCode::OutOfMemory, "anonymous scale arena mmap failed");
        }
        scales_ = static_cast<uint16_t*>(sm);
#if defined(__linux__) && defined(MADV_RANDOM)
        if (ple_madv_p30_enabled()) (void)madvise(sm, scale_bytes_, MADV_RANDOM);  // [P30] same random per-row access
#endif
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
    bool                                 packedrow = false;
    uint32_t                             stride_words = 0;
    for (uint32_t i = 0; i < cfg.split_ngram_parts; ++i) {
        const std::string n = base + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const FitqTensorRecord* s = file.find_tensor(n);
        if (s == nullptr) return err(ErrorCode::FormatError, "missing FITQ tensor " + n);
        if (i == 0) packedrow = (s->kind == FitqStorageKind::PackedRow);
        const FitqStorageKind want_kind = packedrow ? FitqStorageKind::PackedRow : FitqStorageKind::Int8Row;
        if (s->kind != want_kind || s->shape.size() != 2 || s->shape[1] != t->row_dim_)
            return err(ErrorCode::FormatError, "bad kind/shape for " + n + " (want " + (packedrow ? "packedrow" : "int8row") +
                                                   " [rows, " + std::to_string(t->row_dim_) + "], all shards one kind)");
        if (packedrow) {
            if (fitq_code_spec(s->code) == nullptr) return err(ErrorCode::FormatError, n + ": unsupported packedrow code type");
            if (t->row_dim_ % 32u != 0) return err(ErrorCode::FormatError, n + ": packedrow row_dim must be a multiple of 32");
            if (i == 0) {
                t->code_     = s->code;
                stride_words = fitq_packedrow_stride_words(s->code, t->row_dim_);
            } else if (s->code != t->code_) {
                return err(ErrorCode::FormatError, n + ": packedrow code type differs across shards");
            }
            const auto pst = s->parts.find("streams");
            const auto psc = s->parts.find("scale");
            if (pst == s->parts.end() || psc == s->parts.end())
                return err(ErrorCode::FormatError, n + ": packedrow record needs 'streams' and 'scale' parts");
            if (pst->second.nbytes != s->shape[0] * stride_words * 4ull || psc->second.nbytes != s->shape[0] * 2ull)
                return err(ErrorCode::FormatError, n + ": packedrow part sizes do not match [rows, row_dim]");
            t->shard_row_start_.push_back(rows);
            t->shard_unit_.push_back(s->unit);
        }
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
    if (packedrow) {
        t->storage_ = PleStorage::PackedRow;
        t->unit_    = t->shard_unit_.empty() ? 1.0f : t->shard_unit_[0];
        t->unit_uniform_ = true;
        for (float u : t->shard_unit_) t->unit_uniform_ = t->unit_uniform_ && (u == t->unit_);
        // Native packed rows: host RAM stays at the ~(bits/8) footprint of the container; rows are decoded on gather.
        if (auto s = t->alloc_arenas(rows, 1, 1, uint64_t(stride_words) * 4u); !s.ok()) return s;
    } else if (auto s = t->alloc_arenas(rows, 1); !s.ok()) {
        return s;
    }
    const uint64_t row_bytes = t->row_stride_;
    const char*    payload_part = packedrow ? "streams" : "u8";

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
                file.read_part(*shards[i], payload_part, t->arena_ + row_off[i] * row_bytes);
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

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    // [P30] The shard bytes now live in the anonymous arenas: drop exactly THIS layer's shard ranges (payload + scale parts) from
    // the page cache so the PLE file pages never double the host footprint. `FitqFile` keeps its fd private (contract unchanged),
    // so a second read-only fd on the same inode is used (the page cache is per inode). Only these byte ranges are advised: other
    // loaders may still be streaming other regions of the container. Advisory only: every failure is ignored.
    if (ple_madv_p30_enabled()) {
        const int fd = ::open(file.file_path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            const uint64_t base = file.payload_offset();
            for (const FitqTensorRecord* s : shards) {
                for (const char* part : {payload_part, "scale"}) {
                    const auto it = s->parts.find(part);
                    if (it == s->parts.end() || it->second.nbytes == 0) continue;
                    (void)::posix_fadvise(fd, static_cast<off_t>(base + it->second.offset),
                                          static_cast<off_t>(it->second.nbytes), POSIX_FADV_DONTNEED);
                }
            }
            (void)::close(fd);
        }
    }
#endif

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
    if (auto s = t->alloc_arenas(rows, 1); !s.ok()) return s;
    std::memcpy(t->arena_, u8.data(), u8.size());
    std::memcpy(t->scales_, scale_f16.data(), scale_f16.size() * sizeof(uint16_t));
    *out = std::move(t);
    return Status::Ok();
}

Status PleHostTables::from_packedrow_host(const Qwen4Config& cfg, const int64_t mult[3], std::vector<int64_t> offsets,
                                          std::vector<int64_t> vocabs, uint32_t row_dim, FitqCodeType code, float unit,
                                          std::span<const uint32_t> streams, std::span<const uint16_t> scale_f16,
                                          std::unique_ptr<PleHostTables>* out) {
    if (out == nullptr || row_dim == 0 || row_dim % 32u != 0) return err(ErrorCode::InvalidArgument, "null out / row_dim not a multiple of 32");
    if (fitq_code_spec(code) == nullptr) return err(ErrorCode::InvalidArgument, "bad packedrow code type");
    const uint64_t rows = scale_f16.size();
    const uint32_t sw   = fitq_packedrow_stride_words(code, row_dim);
    if (streams.size() != rows * sw) return err(ErrorCode::InvalidArgument, "streams size != rows * stride_words");
    if (offsets.empty() || offsets.size() != vocabs.size()) return err(ErrorCode::InvalidArgument, "offsets/vocabs mismatch");
    for (size_t h = 0; h < offsets.size(); ++h) {
        if (vocabs[h] <= 0 || offsets[h] < 0 || uint64_t(offsets[h] + vocabs[h]) > rows)
            return err(ErrorCode::FormatError, "head range exceeds table rows");
    }
    auto t = std::unique_ptr<PleHostTables>(new PleHostTables());
    t->storage_         = PleStorage::PackedRow;
    t->eos_             = cfg.ple_eos();
    t->heads_per_ngram_ = cfg.heads_per_ngram;
    t->row_dim_         = row_dim;
    t->code_            = code;
    t->unit_            = unit;
    t->unit_uniform_    = true;
    t->offsets_         = std::move(offsets);
    t->vocabs_          = std::move(vocabs);
    std::memcpy(t->mult_, mult, sizeof(t->mult_));
    if (auto s = t->alloc_arenas(rows, 1, 1, uint64_t(sw) * 4u); !s.ok()) return s;
    std::memcpy(t->arena_, streams.data(), streams.size() * 4u);
    std::memcpy(t->scales_, scale_f16.data(), scale_f16.size() * sizeof(uint16_t));
    *out = std::move(t);
    return Status::Ok();
}

float PleHostTables::unit_for_row(uint64_t g) const noexcept {
    if (unit_uniform_ || shard_row_start_.size() <= 1) return unit_;
    const auto it = std::upper_bound(shard_row_start_.begin(), shard_row_start_.end(), g);
    return shard_unit_[size_t(it - shard_row_start_.begin()) - 1];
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

// ---------------------------------------------------------------------------------------------------------
// FITQ 2.0 (`exact` BF16 / `int8row` / `packedrow`) path with per-shard `POSIX_FADV_DONTNEED`
namespace {

Status read_exact_ints_fitq2(const Fitq2Checkpoint& ckpt, const std::string& name, uint64_t expect_n,
                             std::vector<int64_t>* out) {
    const Fitq2TensorRecord* rec = ckpt.find_tensor(name);
    if (rec == nullptr) return err(ErrorCode::FormatError, "missing FITQ2 tensor " + name);
    if (rec->kind != FitqStorageKind::Exact || rec->shape.size() != 1 || rec->shape[0] != expect_n) {
        return err(ErrorCode::FormatError,
                   "bad kind/shape for " + name + " (want exact [" + std::to_string(expect_n) + "])");
    }
    const FitqExactDType dt = rec->exact_dtype;
    if (dt != FitqExactDType::I32 && dt != FitqExactDType::I64 && dt != FitqExactDType::U32 &&
        dt != FitqExactDType::U64) {
        return err(ErrorCode::FormatError,
                   name + ": exact dtype must be I32/I64/U32/U64 (got " + rec->exact_dtype_raw + ")");
    }
    const size_t         esz = fitq_exact_dtype_size(dt);
    std::vector<uint8_t> raw;
    if (auto s = ckpt.read_part_bytes(*rec, "data", &raw); !s.ok()) return s;
    if (raw.size() != expect_n * esz) return err(ErrorCode::FormatError, name + ": unexpected byte size");
    out->assign(size_t(expect_n), 0);
    for (uint64_t i = 0; i < expect_n; ++i) {
        const uint8_t* p = raw.data() + i * esz;
        int64_t        v = 0;
        switch (dt) {
            case FitqExactDType::I32: { int32_t x; std::memcpy(&x, p, 4); v = x; break; }
            case FitqExactDType::U32: { uint32_t x; std::memcpy(&x, p, 4); v = int64_t(x); break; }
            case FitqExactDType::U64: { uint64_t x; std::memcpy(&x, p, 8); v = std::bit_cast<int64_t>(x); break; }
            default:                  { std::memcpy(&v, p, 8); break; }
        }
        (*out)[size_t(i)] = v;
    }
    return Status::Ok();
}

} // namespace

Status PleHostTables::load_fitq2(const Fitq2Checkpoint& ckpt, const Qwen4Config& cfg, uint32_t layer,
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
    t->weight_scale_    = 1.0f;

    std::vector<int64_t> mult;
    if (auto s = read_exact_ints_fitq2(ckpt, base + "layer_multipliers", 3, &mult); !s.ok()) return s;
    std::memcpy(t->mult_, mult.data(), sizeof(t->mult_));
    if (auto s = read_exact_ints_fitq2(ckpt, base + "ngram_heads_offsets", nh, &t->offsets_); !s.ok()) return s;
    if (auto s = read_exact_ints_fitq2(ckpt, base + "ngram_heads_vocab_sizes", nh, &t->vocabs_); !s.ok()) return s;
    for (int64_t v : t->vocabs_) {
        if (v <= 0) return err(ErrorCode::FormatError, "ngram_heads_vocab_sizes must be > 0");
    }

    // Shards: integer order 0..split_ngram_parts-1 (NEVER lexicographic).
    std::vector<const Fitq2TensorRecord*> shards;
    std::vector<uint64_t>                 row_off;
    uint64_t                              rows         = 0;
    FitqStorageKind                       shard_kind   = FitqStorageKind::Unknown;
    FitqExactDType                        exact_dt     = FitqExactDType::Unknown;
    uint32_t                              stride_words = 0;

    for (uint32_t i = 0; i < cfg.split_ngram_parts; ++i) {
        const std::string        n = base + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const Fitq2TensorRecord* s = ckpt.find_tensor(n);
        if (s == nullptr) return err(ErrorCode::FormatError, "missing FITQ2 tensor " + n);
        if (i == 0) {
            shard_kind = s->kind;
            if (shard_kind != FitqStorageKind::Exact && shard_kind != FitqStorageKind::Int8Row &&
                shard_kind != FitqStorageKind::PackedRow) {
                return err(ErrorCode::FormatError,
                           n + ": FITQ2 PLE shard must be exact, int8row, or packedrow (got " + s->kind_raw + ")");
            }
            if (shard_kind == FitqStorageKind::Exact) {
                exact_dt = s->exact_dtype;
                if (exact_dt != FitqExactDType::BF16 && exact_dt != FitqExactDType::F16) {
                    return err(ErrorCode::FormatError,
                               n + ": FITQ2 exact PLE shard must be BF16 or F16 (got " + s->exact_dtype_raw + ")");
                }
            }
        }
        if (s->kind != shard_kind || s->shape.size() != 2 || s->shape[1] != t->row_dim_) {
            return err(ErrorCode::FormatError,
                       "bad kind/shape for " + n + " (want consistent [rows, " + std::to_string(t->row_dim_) + "])");
        }
        if (shard_kind == FitqStorageKind::Exact) {
            if (s->exact_dtype != exact_dt) {
                return err(ErrorCode::FormatError, n + ": exact dtype differs across PLE shards");
            }
            const auto pd = s->parts.find("data");
            if (pd == s->parts.end() || pd->second.nbytes != s->shape[0] * t->row_dim_ * 2ull) {
                return err(ErrorCode::FormatError, n + ": exact PLE shard missing/mismatched 'data' part");
            }
        } else if (shard_kind == FitqStorageKind::Int8Row) {
            const auto pu = s->parts.find("u8");
            const auto ps = s->parts.find("scale");
            if (pu == s->parts.end() || ps == s->parts.end() ||
                pu->second.nbytes != s->shape[0] * t->row_dim_ || ps->second.nbytes != s->shape[0] * 2ull) {
                return err(ErrorCode::FormatError, n + ": int8row PLE shard missing/mismatched 'u8'/'scale' parts");
            }
        } else { // PackedRow
            if (fitq2_code_spec(s->code) == nullptr) {
                return err(ErrorCode::FormatError, n + ": unsupported FITQ2 packedrow code type");
            }
            const uint32_t sw = fitq2_packedrow_stride_words(s->code, t->row_dim_);
            if (sw == 0u) {
                return err(ErrorCode::FormatError, n + ": invalid row_dim for FITQ2 packedrow code");
            }
            if (i == 0) {
                t->code2_    = s->code;
                stride_words = sw;
            } else if (s->code != t->code2_) {
                return err(ErrorCode::FormatError, n + ": FITQ2 packedrow code type differs across shards");
            }
            const auto pst = s->parts.find("streams");
            const auto psc = s->parts.find("scale");
            if (pst == s->parts.end() || psc == s->parts.end() ||
                pst->second.nbytes != s->shape[0] * stride_words * 4ull || psc->second.nbytes != s->shape[0] * 2ull) {
                return err(ErrorCode::FormatError, n + ": packedrow part sizes do not match [rows, row_dim]");
            }
            t->shard_row_start_.push_back(rows);
            t->shard_unit_.push_back(s->unit);
        }
        row_off.push_back(rows);
        rows += s->shape[0];
        shards.push_back(s);
    }

    const uint64_t want_rows = uint64_t(t->offsets_.back() + t->vocabs_.back());
    if (rows < want_rows) {
        return err(ErrorCode::FormatError, "summed shard rows " + std::to_string(rows) +
                                               " < offsets.back()+vocab_sizes.back() " + std::to_string(want_rows));
    }
    for (uint32_t h = 0; h < nh; ++h) {
        if (t->offsets_[h] < 0 || uint64_t(t->offsets_[h] + t->vocabs_[h]) > rows) {
            return err(ErrorCode::FormatError, "head " + std::to_string(h) + " range exceeds table rows");
        }
    }

    const char* payload_part = "data";
    const bool  has_scale    = (shard_kind != FitqStorageKind::Exact);
    const bool  f16_rows     = (shard_kind == FitqStorageKind::Exact && exact_dt == FitqExactDType::F16);
    if (shard_kind == FitqStorageKind::Exact) {
        t->storage_  = PleStorage::Bf16;
        payload_part = "data";
        if (auto s = t->alloc_arenas(rows, /*scales_per_row=*/0, /*elem_bytes=*/2); !s.ok()) return s;
    } else if (shard_kind == FitqStorageKind::Int8Row) {
        t->storage_  = PleStorage::Int8Row;
        payload_part = "u8";
        if (auto s = t->alloc_arenas(rows, /*scales_per_row=*/1, /*elem_bytes=*/1); !s.ok()) return s;
    } else {
        t->storage_      = PleStorage::Fitq2PackedRow;
        payload_part     = "streams";
        t->unit_         = t->shard_unit_.empty() ? 1.0f : t->shard_unit_[0];
        t->unit_uniform_ = true;
        for (float u : t->shard_unit_) t->unit_uniform_ = t->unit_uniform_ && (u == t->unit_);
        if (auto s = t->alloc_arenas(rows, /*scales_per_row=*/1, /*elem_bytes=*/1, uint64_t(stride_words) * 4u);
            !s.ok()) {
            return s;
        }
    }
    const uint64_t row_bytes = t->row_stride_;

    // Parallel `pread` straight into the anonymous arena with immediate per-shard `POSIX_FADV_DONTNEED` so
    // Linux page cache never doubles the 38+ GiB host-RAM PLE footprint on 61 GiB hosts (`tatooine`).
    std::atomic<uint32_t> next{0};
    std::atomic<bool>     failed{false};
    std::mutex            emu;
    Status                first_err = Status::Ok();
    auto                  worker    = [&] {
        for (;;) {
            const uint32_t i = next.fetch_add(1);
            if (i >= shards.size() || failed.load()) return;
            const Fitq2TensorRecord& rec   = *shards[i];
            uint8_t* const           dst_p = t->arena_ + row_off[i] * row_bytes;
            Status                   st    = ckpt.read_part(rec, payload_part, dst_p);
            if (st.ok() && f16_rows) {
                const uint64_t nbytes = rec.shape[0] * row_bytes;
                for (uint64_t k = 0; k < nbytes; k += 2) {
                    uint16_t h = 0;
                    std::memcpy(&h, dst_p + k, 2);
                    h = ple_f32_to_bf16_rne(fitq_f16_to_f32(h));
                    std::memcpy(dst_p + k, &h, 2);
                }
            }
            if (st.ok() && has_scale) {
                st = ckpt.read_part(rec, "scale", reinterpret_cast<uint8_t*>(t->scales_) + row_off[i] * sizeof(uint16_t));
            }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
            {
                const auto it_p = rec.parts.find(payload_part);
                if (it_p != rec.parts.end() && it_p->second.nbytes > 0) {
                    const int sfd = ckpt.shard_fd(it_p->second.shard_idx);
                    if (sfd >= 0) {
                        (void)::posix_fadvise(sfd, static_cast<off_t>(it_p->second.file_offset),
                                              static_cast<off_t>(it_p->second.nbytes), POSIX_FADV_DONTNEED);
                    }
                }
                if (has_scale) {
                    const auto it_s = rec.parts.find("scale");
                    if (it_s != rec.parts.end() && it_s->second.nbytes > 0) {
                        const int sfd = ckpt.shard_fd(it_s->second.shard_idx);
                        if (sfd >= 0) {
                            (void)::posix_fadvise(sfd, static_cast<off_t>(it_s->second.file_offset),
                                                  static_cast<off_t>(it_s->second.nbytes), POSIX_FADV_DONTNEED);
                        }
                    }
                }
            }
#endif
            if (!st.ok()) {
                std::lock_guard<std::mutex> lk(emu);
                if (!failed.exchange(true)) first_err = err(st.code, "shard " + std::to_string(i) + ": " + st.message);
                return;
            }
        }
    };
    const uint32_t           nthreads = std::max<uint32_t>(1, std::min<uint32_t>(4, uint32_t(shards.size())));
    std::vector<std::thread> pool;
    for (uint32_t i = 0; i < nthreads; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    if (failed.load()) return first_err;

    *out = std::move(t);
    return Status::Ok();
}

std::string PleHostTables::cache_key_for_fitq2(const std::string& manifest_file, uint32_t layer) {
    std::error_code       ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(std::filesystem::path(manifest_file), ec);
    if (ec) canon = std::filesystem::absolute(std::filesystem::path(manifest_file), ec);
    return canon.string() + "#ple_fitq2_layer=" + std::to_string(layer);
}

Status PleHostTables::get_or_load_fitq2(const Fitq2Checkpoint& ckpt, const Qwen4Config& cfg, uint32_t layer,
                                        std::shared_ptr<const PleHostTables>* out) {
    const std::string key = cache_key_for_fitq2(ckpt.manifest_path(), layer);
    return get_or_load(
        key, [&](std::unique_ptr<PleHostTables>* o) -> Status { return load_fitq2(ckpt, cfg, layer, o); }, out);
}

Status PleHostTables::get_or_load_fitq2(const std::string& path, const Qwen4Config& cfg, uint32_t layer,
                                        std::shared_ptr<const PleHostTables>* out) {
    Qwen4Fitq2Paths paths;
    if (auto s = resolve_qwen4_fitq2_paths(path, &paths); !s.ok()) return s;
    const std::string key = cache_key_for_fitq2(paths.manifest_file, layer);
    return get_or_load(
        key,
        [&](std::unique_ptr<PleHostTables>* o) -> Status {
            Fitq2OpenOptions opts{};
            opts.verify_signature      = false;
            opts.verify_weights_sha256 = false;
            opts.verify_tensor_sha256  = false;
            opts.verify_source_files   = false;
            Fitq2Checkpoint ckpt;
            if (auto s = Fitq2Checkpoint::open(paths.manifest_file, &ckpt, opts); !s.ok()) return s;
            return load_fitq2(ckpt, cfg, layer, o);
        },
        out);
}

// ---------------------------------------------------------------------------------------------------------
// EXL3 (`ngram_embedding.q8.safetensors` Int8SymGroup32 / `ngram_embedding.safetensors` BF16) path
Status PleHostTables::from_int8sym32_host(const Qwen4Config& cfg, const int64_t mult[3], std::vector<int64_t> offsets,
                                          std::vector<int64_t> vocabs, uint32_t row_dim, std::span<const int8_t> q,
                                          std::span<const uint16_t> scale_f16, std::unique_ptr<PleHostTables>* out) {
    if (out == nullptr || row_dim == 0 || row_dim % 32 != 0) return err(ErrorCode::InvalidArgument, "null out / row_dim not a multiple of 32");
    const uint64_t rows = q.size() / row_dim;
    if (q.size() != rows * row_dim) return err(ErrorCode::InvalidArgument, "q size not a multiple of row_dim");
    if (scale_f16.size() != rows * (row_dim / 32)) return err(ErrorCode::InvalidArgument, "scale count != rows * row_dim / 32");
    if (offsets.empty() || offsets.size() != vocabs.size()) return err(ErrorCode::InvalidArgument, "offsets/vocabs mismatch");
    for (size_t h = 0; h < offsets.size(); ++h) {
        if (vocabs[h] <= 0 || offsets[h] < 0 || uint64_t(offsets[h] + vocabs[h]) > rows)
            return err(ErrorCode::FormatError, "head range exceeds table rows");
    }
    auto t = std::unique_ptr<PleHostTables>(new PleHostTables());
    t->storage_         = PleStorage::Int8SymGroup32;
    t->eos_             = cfg.ple_eos();
    t->heads_per_ngram_ = cfg.heads_per_ngram;
    t->row_dim_         = row_dim;
    t->offsets_         = std::move(offsets);
    t->vocabs_          = std::move(vocabs);
    std::memcpy(t->mult_, mult, sizeof(t->mult_));
    if (auto s = t->alloc_arenas(rows, row_dim / 32); !s.ok()) return s;
    std::memcpy(t->arena_, q.data(), q.size());
    std::memcpy(t->scales_, scale_f16.data(), scale_f16.size() * sizeof(uint16_t));
    *out = std::move(t);
    return Status::Ok();
}

std::string PleHostTables::resolve_exl3_file(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const char* rel : {"optional/ngram_embedding.q8.safetensors", "ngram_embedding.q8.safetensors",
                            "ngram_embedding.safetensors"}) {
        const fs::path p = fs::path(dir) / rel;
        if (fs::is_regular_file(p, ec)) return p.string();
    }
    return {};
}

std::string PleHostTables::cache_key_for_exl3(const std::string& file, uint32_t layer) {
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(std::filesystem::path(file), ec);
    if (ec) canon = std::filesystem::absolute(std::filesystem::path(file), ec);
    return canon.string() + "#ple_exl3_layer=" + std::to_string(layer);
}

Status PleHostTables::load_exl3(const std::string& dir, const Qwen4Config& cfg, uint32_t layer,
                                std::unique_ptr<PleHostTables>* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "null out");
    if (cfg.split_ngram_parts == 0) return err(ErrorCode::FormatError, "split_ngram_parts == 0");
    const uint32_t nh = cfg.ple_num_heads();
    if (nh == 0) return err(ErrorCode::FormatError, "zero PLE heads");
    const std::string file = resolve_exl3_file(dir);
    if (file.empty())
        return err(ErrorCode::IoError, "no optional/ngram_embedding.q8.safetensors, ngram_embedding.q8.safetensors or ngram_embedding.safetensors under " + dir);
    SafetensorsIndex idx;
    if (auto s = SafetensorsIndex::load_file_header(file, &idx); !s.ok()) return s;

    // Tensor names: per-layer prefix first, then bare names (single-table file).
    const std::string layer_base = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.";
    std::string       pfx;
    bool              found_pfx = false;
    for (const std::string& cand : {layer_base, std::string()}) {
        if (idx.find(cand + "layer_multipliers") != nullptr) { pfx = cand; found_pfx = true; break; }
    }
    if (!found_pfx) return err(ErrorCode::FormatError, file + ": missing layer_multipliers");

    auto t = std::unique_ptr<PleHostTables>(new PleHostTables());
    t->eos_             = cfg.ple_eos();
    t->heads_per_ngram_ = cfg.heads_per_ngram;
    t->row_dim_         = cfg.ple_row_dim();
    t->weight_scale_    = 1.0f;

    std::vector<int64_t> mult;
    if (auto s = read_i64(idx, pfx + "layer_multipliers", 3, &mult); !s.ok()) return s;
    std::memcpy(t->mult_, mult.data(), sizeof(t->mult_));
    if (auto s = read_i64(idx, pfx + "ngram_heads_offsets", nh, &t->offsets_); !s.ok()) return s;
    if (auto s = read_i64(idx, pfx + "ngram_heads_vocab_sizes", nh, &t->vocabs_); !s.ok()) return s;
    for (int64_t v : t->vocabs_)
        if (v <= 0) return err(ErrorCode::FormatError, "ngram_heads_vocab_sizes must be > 0");

    struct Shard {
        const SafetensorsTensorInfo* w      = nullptr;
        const SafetensorsTensorInfo* sc     = nullptr;
        uint64_t                     row_off = 0;
    };
    std::vector<Shard> shards;
    uint64_t           rows = 0;
    bool               f16_rows = false; // F16 rows in a non-q8 file: converted to BF16 (RNE) on load
    const uint32_t     rd   = t->row_dim_;
    for (uint32_t i = 0; i < cfg.split_ngram_parts; ++i) {
        const std::string wn = pfx + "ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const std::string sp = pfx + "ngram_embedding.shard_" + std::to_string(i) + ".";
        const auto*       w  = idx.find(wn);
        if (w == nullptr) {
            // Fallback: any 2D [rows, row_dim] I8/BF16/F16 tensor under `...shard_<i>.` (scales are [rows, row_dim/32]).
            for (const auto& ti : idx.tensors()) {
                if (ti.name.compare(0, sp.size(), sp) != 0) continue;
                if ((ti.dtype == SafetensorsDType::I8 || ti.dtype == SafetensorsDType::BF16 || ti.dtype == SafetensorsDType::F16) &&
                    ti.shape.size() == 2 && ti.shape[1] == rd) {
                    w = &ti;
                    break;
                }
            }
        }
        if (w == nullptr) return err(ErrorCode::FormatError, "missing tensor " + wn);
        if (i == 0) {
            if (w->dtype == SafetensorsDType::I8) t->storage_ = PleStorage::Int8SymGroup32;
            else if (w->dtype == SafetensorsDType::BF16 || w->dtype == SafetensorsDType::F16) t->storage_ = PleStorage::Bf16;
            else return err(ErrorCode::FormatError, wn + ": dtype must be I8, BF16 or F16");
            f16_rows = (w->dtype == SafetensorsDType::F16);
            if (t->storage_ == PleStorage::Int8SymGroup32) {
                if (rd % 32 != 0) return err(ErrorCode::FormatError, "row_dim not a multiple of group_size 32");
                const auto& md = idx.files()[0].metadata;
                auto        it = md.find("group_size");
                if (it != md.end() && it->second != "32") return err(ErrorCode::FormatError, "metadata group_size != 32");
            }
        }
        const SafetensorsDType want = (t->storage_ == PleStorage::Bf16) ? (f16_rows ? SafetensorsDType::F16 : SafetensorsDType::BF16)
                                                                        : SafetensorsDType::I8;
        if (w->dtype != want || w->shape.size() != 2 || w->shape[1] != rd)
            return err(ErrorCode::FormatError, "bad dtype/shape for " + wn + " (want [rows, " + std::to_string(rd) + "])");
        Shard sh;
        sh.w       = w;
        sh.row_off = rows;
        if (t->storage_ == PleStorage::Int8SymGroup32) {
            // Scales: `<shard>.{scale,scales,weight_scale,...}`: any F16 [rows, row_dim/32] tensor under the shard prefix.
            for (const auto& ti : idx.tensors()) {
                if (ti.name.compare(0, sp.size(), sp) != 0 || &ti == w) continue;
                if (ti.dtype == SafetensorsDType::F16 && ti.shape.size() == 2 && ti.shape[0] == w->shape[0] && ti.shape[1] == rd / 32) {
                    sh.sc = &ti;
                    break;
                }
            }
            if (sh.sc == nullptr) return err(ErrorCode::FormatError, "missing F16 [rows, row_dim/32] scales for " + wn);
        }
        rows += w->shape[0];
        shards.push_back(sh);
    }
    const uint64_t want_rows = uint64_t(t->offsets_.back() + t->vocabs_.back());
    if (rows < want_rows)
        return err(ErrorCode::FormatError, "summed shard rows " + std::to_string(rows) + " < offsets.back()+vocab_sizes.back() " + std::to_string(want_rows));
    for (uint32_t h = 0; h < nh; ++h) {
        if (t->offsets_[h] < 0 || uint64_t(t->offsets_[h] + t->vocabs_[h]) > rows)
            return err(ErrorCode::FormatError, "head " + std::to_string(h) + " range exceeds table rows");
    }
    if (auto s = t->alloc_arenas(rows, t->storage_ == PleStorage::Int8SymGroup32 ? rd / 32 : 0,
                                 t->storage_ == PleStorage::Bf16 ? 2 : 1);
        !s.ok())
        return s;

    // Parallel chunked `pread` straight into the arenas.
    struct Job {
        const SafetensorsTensorInfo* info;
        uint8_t*                     dst;
        uint64_t                     off;
        uint64_t                     bytes;
        bool                         f16;
    };
    constexpr uint64_t kChunk = 32ULL << 20;
    std::vector<Job>   jobs;
    auto               add_jobs = [&](const SafetensorsTensorInfo* info, uint8_t* dst, bool f16) {
        for (uint64_t o = 0; o < info->nbytes(); o += kChunk)
            jobs.push_back(Job{info, dst + o, o, std::min<uint64_t>(kChunk, info->nbytes() - o), f16});
    };
    for (const Shard& sh : shards) {
        add_jobs(sh.w, t->arena_ + sh.row_off * t->row_stride_, f16_rows);
        if (sh.sc != nullptr) add_jobs(sh.sc, reinterpret_cast<uint8_t*>(t->scales_) + sh.row_off * (rd / 32) * sizeof(uint16_t), false);
    }
    std::atomic<size_t> next{0};
    std::atomic<bool>   failed{false};
    std::mutex          emu;
    Status              first_err = Status::Ok();
    auto                worker    = [&] {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= jobs.size() || failed.load()) return;
            const Status s = idx.pread_tensor(*jobs[i].info, jobs[i].dst, jobs[i].bytes, jobs[i].off);
            if (s.ok() && jobs[i].f16) { // F16 -> BF16 RNE in place (exact f16->f32, then RNE)
                for (uint64_t k = 0; k < jobs[i].bytes; k += 2) {
                    uint16_t h;
                    std::memcpy(&h, jobs[i].dst + k, 2);
                    h = ple_f32_to_bf16_rne(fitq_f16_to_f32(h));
                    std::memcpy(jobs[i].dst + k, &h, 2);
                }
            }
            if (!s.ok()) {
                std::lock_guard<std::mutex> lk(emu);
                if (!failed.exchange(true)) first_err = s;
                return;
            }
        }
    };
    const uint32_t           nthreads = std::max<uint32_t>(1, std::min<uint32_t>(8, uint32_t(jobs.size())));
    std::vector<std::thread> pool;
    for (uint32_t i = 0; i < nthreads; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    if (failed.load()) return first_err;

    *out = std::move(t);
    return Status::Ok();
}

Status PleHostTables::get_or_load_exl3(const std::string& dir, const Qwen4Config& cfg, uint32_t layer,
                                       std::shared_ptr<const PleHostTables>* out) {
    const std::string file = resolve_exl3_file(dir);
    if (file.empty()) return err(ErrorCode::IoError, "no EXL3 ngram_embedding file under " + dir);
    return get_or_load(
        cache_key_for_exl3(file, layer),
        [&](std::unique_ptr<PleHostTables>* o) -> Status { return load_exl3(dir, cfg, layer, o); }, out);
}

void PleHostTables::compute_ngram_indices(const PleContext& ctx, int32_t cur, int64_t* out) const noexcept {
    for (uint32_t h = 0; h < num_heads(); ++h) {
        const uint32_t order = 2 + h / heads_per_ngram_;
        out[h] = ple_hash_row(ctx, cur, order, mult_, vocabs_[h], offsets_[h]);
    }
}

namespace {

// Read-prefetch (low temporal locality) every 64 B cache line of `[p, p + bytes)`.
inline void prefetch_span(const void* p, uint64_t bytes) noexcept {
    if (bytes == 0) return;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63);
    const uintptr_t a1 = reinterpret_cast<uintptr_t>(p) + bytes;
    for (uintptr_t a = a0; a < a1; a += 64) __builtin_prefetch(reinterpret_cast<const void*>(a), 0, 0);
}

} // namespace

void PleHostTables::prefetch_rows(const int64_t* idx) const noexcept {
    const uint32_t nh = num_heads();
    for (uint32_t h = 0; h < nh; ++h) {
        const uint64_t g = uint64_t(idx[h]);
        prefetch_span(row(g), row_stride_);
        if (storage_ == PleStorage::Int8Row || storage_ == PleStorage::PackedRow ||
            storage_ == PleStorage::Fitq2PackedRow) {
            __builtin_prefetch(scales_ + g, 0, 0);
        } else if (storage_ == PleStorage::Int8SymGroup32) {
            prefetch_span(group_scales(g), uint64_t(row_dim_ / 32u) * sizeof(uint16_t));
        }
    }
}

void PleHostTables::emit_rows(const int64_t* idx, uint8_t* dst) const noexcept {
    const uint32_t nh = num_heads();
    switch (storage_) {
        case PleStorage::Fp8E4M3:
            for (uint32_t h = 0; h < nh; ++h) std::memcpy(dst + uint64_t(h) * row_dim_, row(uint64_t(idx[h])), row_dim_);
            return;
        case PleStorage::Int8Row:
            for (uint32_t h = 0; h < nh; ++h) {
                const uint64_t g = uint64_t(idx[h]);
                ple_dequant_int8row_bf16(row(g), scales_[g], row_dim_, reinterpret_cast<uint16_t*>(dst + uint64_t(h) * row_dim_ * 2u));
            }
            return;
        case PleStorage::PackedRow:
            for (uint32_t h = 0; h < nh; ++h) {
                const uint64_t g = uint64_t(idx[h]);
                ple_dequant_packedrow_bf16(code_, reinterpret_cast<const uint32_t*>(row(g)), scales_[g], unit_for_row(g), row_dim_,
                                           reinterpret_cast<uint16_t*>(dst + uint64_t(h) * row_dim_ * 2u));
            }
            return;
        case PleStorage::Fitq2PackedRow:
            for (uint32_t h = 0; h < nh; ++h) {
                const uint64_t g = uint64_t(idx[h]);
                ple_dequant_fitq2_packedrow_bf16(code2_, reinterpret_cast<const uint32_t*>(row(g)), scales_[g],
                                                 unit_for_row(g), row_dim_,
                                                 reinterpret_cast<uint16_t*>(dst + uint64_t(h) * row_dim_ * 2u));
            }
            return;
        case PleStorage::Int8SymGroup32:
            for (uint32_t h = 0; h < nh; ++h) {
                const uint64_t g = uint64_t(idx[h]);
                ple_dequant_int8sym32_bf16(reinterpret_cast<const int8_t*>(row(g)), group_scales(g), row_dim_,
                                           reinterpret_cast<uint16_t*>(dst + uint64_t(h) * row_dim_ * 2u));
            }
            return;
        case PleStorage::Bf16:
            for (uint32_t h = 0; h < nh; ++h)
                std::memcpy(dst + uint64_t(h) * row_dim_ * 2u, row(uint64_t(idx[h])), size_t(row_dim_) * 2u);
            return;
    }
}

namespace {

// Shared zero-alloc gather loop: hash token i+1 and prefetch its rows before emitting token i.
template <class Tab>
void gather_tokens(const Tab& t, std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst) noexcept {
    if (tokens.empty()) return;
    const uint64_t                      bpt = t.bytes_per_token();
    const bool                          pf  = ple_w11_enabled();
    std::array<int64_t, kPleMaxHeads>   ia{};
    std::array<int64_t, kPleMaxHeads>   ib{};
    int64_t*                            cur = ia.data();
    int64_t*                            nxt = ib.data();
    t.compute_ngram_indices(ctxs[0], tokens[0], cur);
    if (pf) t.prefetch_rows(cur);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i + 1 < tokens.size()) {
            t.compute_ngram_indices(ctxs[i + 1], tokens[i + 1], nxt);
            if (pf) t.prefetch_rows(nxt);
        }
        t.emit_rows(cur, dst + i * bpt);
        std::swap(cur, nxt);
    }
}

} // namespace

Status PleHostTables::gather_fp8(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst,
                                 uint64_t dst_bytes) const {
    if (storage_ != PleStorage::Fp8E4M3) return err(ErrorCode::InvalidArgument, "gather_fp8 on a non-FP8 table (use gather_bf16)");
    if (num_heads() > kPleMaxHeads) return err(ErrorCode::InvalidArgument, "more than 64 PLE heads");
    if (ctxs.size() != tokens.size()) return err(ErrorCode::InvalidArgument, "ctxs.size() != tokens.size()");
    if (dst_bytes < tokens.size() * bytes_per_token()) return err(ErrorCode::InvalidArgument, "dst too small");
    gather_tokens(*this, tokens, ctxs, dst);
    return Status::Ok();
}

Status PleHostTables::gather_bf16(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint16_t* dst,
                                  uint64_t dst_bytes) const {
    if (storage_ == PleStorage::Fp8E4M3) return err(ErrorCode::InvalidArgument, "gather_bf16 on an FP8 table (use gather_fp8)");
    if (num_heads() > kPleMaxHeads) return err(ErrorCode::InvalidArgument, "more than 64 PLE heads");
    if (ctxs.size() != tokens.size()) return err(ErrorCode::InvalidArgument, "ctxs.size() != tokens.size()");
    if (dst_bytes < tokens.size() * bytes_per_token()) return err(ErrorCode::InvalidArgument, "dst too small");
    gather_tokens(*this, tokens, ctxs, reinterpret_cast<uint8_t*>(dst));
    return Status::Ok();
}

Status PleHostTables::emit_layers_p18(std::span<const PleHostTables* const> tabs, std::span<const PleRowRef> rows,
                                      const uint32_t* dup_of, uint8_t* dst, uint64_t t_stride, uint64_t dst_bytes) {
    const size_t nt = tabs.size(), n = rows.size();
    if (nt == 0 || n == 0) return Status::Ok();
    if (dst == nullptr) return err(ErrorCode::InvalidArgument, "emit_layers_p18: null dst");
    if (tabs[0] == nullptr) return err(ErrorCode::InvalidArgument, "emit_layers_p18: null table");
    const uint64_t bpt = tabs[0]->bytes_per_token();
    for (const PleHostTables* t : tabs) {
        if (t == nullptr || t->bytes_per_token() != bpt) return err(ErrorCode::InvalidArgument, "emit_layers_p18: tables differ in bytes_per_token / null table");
        if (t->num_heads() > kPleMaxHeads) return err(ErrorCode::InvalidArgument, "more than 64 PLE heads");
    }
    if (t_stride < uint64_t(n) * bpt) return err(ErrorCode::InvalidArgument, "emit_layers_p18: t_stride < rows * bytes_per_token");
    if (dst_bytes < uint64_t(nt - 1) * t_stride + uint64_t(n) * bpt) return err(ErrorCode::InvalidArgument, "emit_layers_p18: dst too small");
    if (dup_of != nullptr) {
        for (size_t r = 0; r < n; ++r)
            if (dup_of[r] > r) return err(ErrorCode::InvalidArgument, "emit_layers_p18: dup_of[r] must be <= r");
    }
    const auto is_dup = [&](size_t r) { return dup_of != nullptr && dup_of[r] != r; };

    if (!ple_xlayer_p18_enabled()) {
        // Legacy shape: per table, hash + prefetch row r + 1 before emitting row r.
        std::array<int64_t, kPleMaxHeads> ia{}, ib{};
        for (size_t k = 0; k < nt; ++k) {
            const PleHostTables& tab = *tabs[k];
            uint8_t* const       tdst = dst + uint64_t(k) * t_stride;
            int64_t*             cur = ia.data();
            int64_t*             nxt = ib.data();
            tab.compute_ngram_indices(rows[0].ctx, rows[0].tok, cur);
            tab.prefetch_rows(cur);
            for (size_t r = 0; r < n; ++r) {
                if (r + 1 < n) {
                    tab.compute_ngram_indices(rows[r + 1].ctx, rows[r + 1].tok, nxt);
                    tab.prefetch_rows(nxt);
                }
                if (is_dup(r)) std::memcpy(tdst + r * bpt, tdst + uint64_t(dup_of[r]) * bpt, bpt);
                else           tab.emit_rows(cur, tdst + r * bpt);
                std::swap(cur, nxt);
            }
        }
        return Status::Ok();
    }

    // Two pipeline stages of (<= kPleXlTables tables x <= kPleXlRows rows): hash + prefetch stage s + 1, then emit stage s.
    constexpr size_t kBlock = size_t(kPleXlTables) * kPleXlRows * kPleMaxHeads;
    thread_local std::array<int64_t, 2 * kBlock> scratch;  // 128 KiB, fixed (zero heap allocations on the hot path)
    const size_t groups = (nt + kPleXlTables - 1) / kPleXlTables;
    const size_t blocks = (n + kPleXlRows - 1) / kPleXlRows;
    const size_t stages = groups * blocks;
    const auto   prep   = [&](size_t s, int64_t* buf) {
        const size_t g = s / blocks, b = s % blocks;
        const size_t k0 = g * kPleXlTables, k1 = std::min(nt, k0 + kPleXlTables);
        const size_t r0 = b * kPleXlRows, r1 = std::min(n, r0 + kPleXlRows);
        for (size_t k = k0; k < k1; ++k) {
            const PleHostTables& tab = *tabs[k];
            for (size_t r = r0; r < r1; ++r) {
                if (is_dup(r)) continue;
                int64_t* const idx = buf + ((k - k0) * kPleXlRows + (r - r0)) * kPleMaxHeads;
                tab.compute_ngram_indices(rows[r].ctx, rows[r].tok, idx);
                tab.prefetch_rows(idx);
            }
        }
    };
    const auto emit = [&](size_t s, const int64_t* buf) {
        const size_t g = s / blocks, b = s % blocks;
        const size_t k0 = g * kPleXlTables, k1 = std::min(nt, k0 + kPleXlTables);
        const size_t r0 = b * kPleXlRows, r1 = std::min(n, r0 + kPleXlRows);
        for (size_t k = k0; k < k1; ++k) {
            const PleHostTables& tab  = *tabs[k];
            uint8_t* const       tdst = dst + uint64_t(k) * t_stride;
            for (size_t r = r0; r < r1; ++r) {
                if (is_dup(r)) {
                    std::memcpy(tdst + r * bpt, tdst + uint64_t(dup_of[r]) * bpt, bpt);
                } else {
                    tab.emit_rows(buf + ((k - k0) * kPleXlRows + (r - r0)) * kPleMaxHeads, tdst + r * bpt);
                }
            }
        }
    };
    prep(0, scratch.data());
    for (size_t s = 0; s < stages; ++s) {
        if (s + 1 < stages) prep(s + 1, scratch.data() + ((s + 1) & 1u) * kBlock);
        emit(s, scratch.data() + (s & 1u) * kBlock);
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
    const Status s = (storage_ != PleStorage::Fp8E4M3)
                         ? gather_bf16(tokens, ctxs, static_cast<uint16_t*>(dst.host_ptr), dst.size)
                         : gather_fp8(tokens, ctxs, static_cast<uint8_t*>(dst.host_ptr), dst.size);
    if (!s.ok()) return s;
    *ctx = c;
    return Status::Ok();
}

} // namespace magneto::qwen4
