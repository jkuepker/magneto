#pragma once

// models/qwen4/include/qwen4/ple_host.hpp — Host-RAM PLE n-gram tables + exact I64 rolling hash (spec §3.4).
//
// The ONLY model data allowed in host RAM. One anonymous hugepage-advised arena, filled with `pread`
// (never `mmap` of the checkpoint).
//   * Safetensors (FP8): rows are shipped raw (F8_E4M3, `num_heads * row_dim` bytes/token); the GPU applies
//     `weight_scale()` while dequantizing, so H2D traffic is 2 KiB/token for 16 x 128.
//   * FITQ v1.0 (`int8row`): the arena holds the BIASED u8 rows + one FP16 scale per row, exactly as stored
//     in the `.fitq` (`~19.4 GiB`). A gathered row is dequantized ON THE HOST to BF16
//     `bf16_rne(f16_to_f32(scale[row]) * (float(u8) - 128))` (the normative `int8row` formula of
//     `FitqFile::decode_int8row_f32`), so H2D traffic is 4 KiB/token for 16 x 128.
//
// DP=2: `get_or_load_fitq` / `get_or_load` hand out ONE shared, immutable table per (canonical .fitq path,
// layer) so two engine replicas on the same checkpoint keep a single ~19.4 GiB host allocation.
//
// TOKEN ORDER [P2-pin]: for the token at position p (`cur`), with `prev1 = t[p-1]`, `prev2 = t[p-2]`
// (PyTorch `cat([eos, ids[:-1]])` semantics, history clamped to EOS at segment starts):
//     bigram  head:  (cur*M[0]) ^ (prev1*M[1])
//     trigram head:  (cur*M[0]) ^ (prev1*M[1]) ^ (prev2*M[2])
// Head `h` has order `2 + h / heads_per_ngram`. `qwen4_golden.py` must cross-verify this ordering.
// If the Python reference disagrees, only `kPleCurrentFirst` below needs flipping.

#include "magneto/fitq.hpp"
#include "magneto/fitq2.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace magneto::qwen4 {

// true: t0 = cur, t1 = prev1, t2 = prev2 (multiplier index i pairs with the i-th most recent token).
inline constexpr bool kPleCurrentFirst = true;

// Upper bound on PLE heads per table: every hot-path gather uses fixed `std::array<int64_t, kPleMaxHeads>` index
// scratch (zero heap allocations). Tables with more heads are rejected by the gathers.
inline constexpr uint32_t kPleMaxHeads = 64;
// [P18-PLE] `PleHostTables::emit_layers_p18` block shape (tables x rows hashed + prefetched per pipeline stage).
inline constexpr uint32_t kPleXlTables = 8;
inline constexpr uint32_t kPleXlRows   = 16;

// [P16-W11] MAGNETO_Q4_PLE_W11 (default 1; "0" = legacy per-token gather path in Qwen4Graph): zero-alloc, hoisted-scale,
// prefetched PLE gather + row-block parallel fill. Bit-identical either way.
bool ple_w11_enabled() noexcept;

// Per-slot rolling context: the last two COMMITTED tokens. POD, so speculative rollback is a plain copy.
struct PleContext {
    int64_t prev1 = 248044;
    int64_t prev2 = 248044;

    static PleContext initial(int32_t eos) noexcept { return PleContext{eos, eos}; }

    // Commit `cur` and return the context for the NEXT token. After `eos` the context equals the
    // initial `(eos, eos)` state, so n-grams never span a segment boundary.
    PleContext advanced(int32_t cur, int32_t eos) const noexcept {
        if (cur == eos) return initial(eos);
        return PleContext{int64_t(cur), prev1};
    }
    bool operator==(const PleContext&) const noexcept = default;
};

// [P18-PLE] MAGNETO_Q4_PLE_SIMD_P18 (default 1; "0" = the legacy scalar dequant loops): branchless-RNE, auto-vectorized
// (SSE2 baseline + a runtime-dispatched AVX2 clone on x86-64) `ple_dequant_int8row_bf16` / `ple_dequant_int8sym32_bf16`. The FP16
// scale conversion stays the scalar `fitq_f16_to_f32` (hoisted per row / per 32-group); only int->float, ONE multiply and the
// RNE are vectorized, so the output is bit-identical to the scalar reference for every input (incl. inf / NaN / denormal
// scales). Read ONCE (cached; HipGraph-invariant); the test override wins.
bool ple_simd_p18_enabled() noexcept;
void ple_set_simd_p18_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on
// [P18-PLE] MAGNETO_Q4_PLE_XLAYER_P18 (default 1; "0" = `PleHostTables::emit_layers_p18` degrades to the per-table
// hash -> prefetch -> emit pipeline of the legacy fill loop). Read once; the test override wins.
bool ple_xlayer_p18_enabled() noexcept;
void ple_set_xlayer_p18_override_for_test(int mode) noexcept;  // -1 = env / default (on), 0 = off, other = on

// One PLE token row: the token and the context BEFORE it. Layout-identical to `Qwen4Graph::PleTokCtx` (`int32_t tok;
// PleContext ctx;`), so the graph can `using PleTokCtx = PleRowRef;`.
struct PleRowRef {
    int32_t    tok = 0;
    PleContext ctx{};
};

// Pure exact hash: head `h` of order `order`. `M`, `offset`, `vocab` as in the checkpoint tensors.
// Returns the GLOBAL row index (`floor_mod(hash, vocab) + offset`).
int64_t ple_hash_row(const PleContext& ctx, int32_t cur, uint32_t order, const int64_t M[3],
                     int64_t vocab, int64_t offset) noexcept;

// FP32 -> BF16, round-to-nearest-even (NaN stays a quiet NaN).
uint16_t ple_f32_to_bf16_rne(float v) noexcept;

// Normative FITQ `int8row` row dequantization to BF16: `bf16_rne(f16_to_f32(scale_f16) * (float(u8[c]) - 128))`.
// The stored bytes are UNSIGNED with a +128 bias (NOT two's-complement int8).
void ple_dequant_int8row_bf16(const uint8_t* u8, uint16_t scale_f16, uint32_t d, uint16_t* out) noexcept;

// EXL3 `Int8SymGroup32` row dequantization to BF16: `bf16_rne(f16_to_f32(sc[c / 32]) * float(int8_t(q[c])))`.
// The FP16 -> FP32 scale conversion is hoisted once per 32-element group (bit-identical to the per-element form).
// `d` must be a multiple of 32; `sc` holds `d / 32` FP16 scales.
void ple_dequant_int8sym32_bf16(const int8_t* q, const uint16_t* sc, uint32_t d, uint16_t* out) noexcept;

// [P18-PLE] Always-scalar reference forms (the pre-P18 loops; the oracle of the bit-exact SIMD tests).
void ple_dequant_int8row_bf16_scalar(const uint8_t* u8, uint16_t scale_f16, uint32_t d, uint16_t* out) noexcept;
void ple_dequant_int8sym32_bf16_scalar(const int8_t* q, const uint16_t* sc, uint32_t d, uint16_t* out) noexcept;

enum class PleStorage : uint8_t {
    Fp8E4M3 = 0, // safetensors: raw FP8 rows, GPU applies weight_scale()
    Int8Row = 1, // FITQ: biased u8 rows + FP16 per-row scale, host dequantizes to BF16
    // EXL3 `ngram_embedding.q8.safetensors`: TWO'S-COMPLEMENT int8 rows + one FP16 scale per 32 columns
    // (`row_dim / 32` scales per row). Host dequant: `bf16_rne(f16(scale[r*ng + (c>>5)]) * float(int8_t(q)))`.
    Int8SymGroup32 = 2,
    Bf16           = 3, // EXL3 `ngram_embedding.safetensors`: raw BF16 rows, copied verbatim
    // FITQ v1.0.3 `packedrow` (Launch80): rows stay in their native trellis-coded u32 streams (`stride_words` per
    // row) + one FP16 scale per row; the gather decodes `bf16_rne(fitq_packed_weight(code, q, unit, scale))`
    // exactly like `FitqFile::decode_packedrow_f32`. Host RAM stays at the container footprint (no u8 expansion).
    PackedRow = 4,
    // FITQ 2.0 `packedrow`: 15-code (`fq0p5..fq6`) trellis-coded u32 streams + one FP16 scale per row;
    // the gather decodes `bf16_rne(fitq2_packed_weight_f32(code, q, unit, f16_to_f32(scale)))`.
    Fitq2PackedRow = 5,
};

// FITQ `packedrow` row decode to BF16 (`d % 32 == 0`): full 256-value rings then a `d % 256` tail ring, each value
// `bf16_rne(fitq_packed_weight(code, q, unit, scale_f16))`. `words` = the row's `fitq_packedrow_stride_words` u32.
void ple_dequant_packedrow_bf16(FitqCodeType code, const uint32_t* words, uint16_t scale_f16, float unit, uint32_t d,
                                uint16_t* out) noexcept;

// FITQ 2.0 `packedrow` row decode to BF16 (`d % 32 == 0`; `d % 64 == 0` for V=16).
void ple_dequant_fitq2_packedrow_bf16(Fitq2CodeType code, const uint32_t* words, uint16_t scale_f16, float unit,
                                      uint32_t d, uint16_t* out) noexcept;

class PleHostTables {
public:
    ~PleHostTables();
    PleHostTables(const PleHostTables&) = delete;
    PleHostTables& operator=(const PleHostTables&) = delete;

    // Loads layer `layer`'s tables (`model.language_model.layers.{layer}.ple.ple_embedding.*`).
    static Status load(const SafetensorsIndex& index, const Qwen4Config& cfg, uint32_t layer,
                       std::unique_ptr<PleHostTables>* out);

    // FITQ v1.0 loader: `layer_multipliers` / `ngram_heads_offsets` / `ngram_heads_vocab_sizes` are `exact`
    // (I32 or I64), shards `ngram_embedding.shard_{0..split_ngram_parts-1}.weight` are `int8row [R, row_dim]`.
    // Shards are `pread` straight into the anonymous arenas (u8 + FP16 scales) by a few worker threads.
    static Status load_fitq(const FitqFile& file, const Qwen4Config& cfg, uint32_t layer,
                            std::unique_ptr<PleHostTables>* out);

    // FITQ 2.0 loader: supports `exact` (BF16 / F16), `int8row` (biased u8 + FP16 scale), and `packedrow`
    // (`fq0p5..fq6` streams + FP16 scale). Shards are `pread` straight into the anonymous arena and immediately
    // evicted from Linux page cache (`POSIX_FADV_DONTNEED`) per shard so 38 GiB BF16 tables never double RAM usage.
    static Status load_fitq2(const Fitq2Checkpoint& ckpt, const Qwen4Config& cfg, uint32_t layer,
                             std::unique_ptr<PleHostTables>* out);
    static Status get_or_load_fitq2(const std::string& path, const Qwen4Config& cfg, uint32_t layer,
                                    std::shared_ptr<const PleHostTables>* out);
    static Status get_or_load_fitq2(const Fitq2Checkpoint& ckpt, const Qwen4Config& cfg, uint32_t layer,
                                    std::shared_ptr<const PleHostTables>* out);
    static std::string cache_key_for_fitq2(const std::string& manifest_file, uint32_t layer);

    // EXL3 loader: opens ONE file of `<dir>/optional/ngram_embedding.q8.safetensors`, `<dir>/ngram_embedding.q8.safetensors`,
    // `<dir>/ngram_embedding.safetensors` (first that exists; `.q8` => Int8SymGroup32, else BF16 rows) and
    // `pread`s the shards with a few worker threads straight into anonymous hugepage-advised arenas (zero mmap).
    static Status load_exl3(const std::string& dir, const Qwen4Config& cfg, uint32_t layer,
                            std::unique_ptr<PleHostTables>* out);
    // `get_or_load` keyed by (weakly-canonical resolved file, layer): DP=2 replicas share one allocation.
    static Status get_or_load_exl3(const std::string& dir, const Qwen4Config& cfg, uint32_t layer,
                                   std::shared_ptr<const PleHostTables>* out);
    // Resolves the EXL3 PLE file under `dir` (empty string if none exists).
    static std::string resolve_exl3_file(const std::string& dir);
    static std::string cache_key_for_exl3(const std::string& file, uint32_t layer);

    // Test factory: builds an `Int8SymGroup32` table. `q` = [rows, row_dim] int8, `scale_f16` = [rows, row_dim/32].
    static Status from_int8sym32_host(const Qwen4Config& cfg, const int64_t mult[3], std::vector<int64_t> offsets,
                                      std::vector<int64_t> vocabs, uint32_t row_dim, std::span<const int8_t> q,
                                      std::span<const uint16_t> scale_f16, std::unique_ptr<PleHostTables>* out);

    // Process-wide cache (mutex + weak_ptr, keyed by `key`). The mutex is HELD across `loader`, so two
    // concurrent callers never both allocate. Entries expire when every replica drops its `shared_ptr`.
    using Loader = std::function<Status(std::unique_ptr<PleHostTables>*)>;
    static Status get_or_load(const std::string& key, const Loader& loader,
                              std::shared_ptr<const PleHostTables>* out);

    // `get_or_load` keyed by (weakly-canonical `.fitq` path, layer). `fitq_path` may be the `.fitq` file or a
    // checkpoint directory. Opens the container WITHOUT payload hashing (the caller owns integrity policy).
    static Status get_or_load_fitq(const std::string& fitq_path, const Qwen4Config& cfg, uint32_t layer,
                                   std::shared_ptr<const PleHostTables>* out);
    static std::string cache_key_for_fitq(const std::string& fitq_file, uint32_t layer);

    // Test/diagnostic factory: builds an `Int8Row` table from host arrays (copied into the arenas).
    // `u8` = [rows, row_dim] biased bytes, `scale_f16` = [rows] FP16 bits.
    static Status from_int8row_host(const Qwen4Config& cfg, const int64_t mult[3], std::vector<int64_t> offsets,
                                    std::vector<int64_t> vocabs, uint32_t row_dim, std::span<const uint8_t> u8,
                                    std::span<const uint16_t> scale_f16, std::unique_ptr<PleHostTables>* out);

    // Test/diagnostic factory: builds a `PackedRow` table (single shard, one `unit`). `streams` = [rows, stride_words]
    // u32, `scale_f16` = [rows] FP16 bits.
    static Status from_packedrow_host(const Qwen4Config& cfg, const int64_t mult[3], std::vector<int64_t> offsets,
                                      std::vector<int64_t> vocabs, uint32_t row_dim, FitqCodeType code, float unit,
                                      std::span<const uint32_t> streams, std::span<const uint16_t> scale_f16,
                                      std::unique_ptr<PleHostTables>* out);

    // PackedRow only.
    FitqCodeType  packedrow_code() const noexcept { return code_; }
    Fitq2CodeType fitq2_packedrow_code() const noexcept { return code2_; }
    uint32_t      packedrow_stride_words() const noexcept { return uint32_t(row_stride_ / 4u); }
    // `unit` of the shard holding `global_row` (shards of one table may carry different units).
    float unit_for_row(uint64_t global_row) const noexcept;

    PleStorage storage() const noexcept { return storage_; }
    uint32_t   num_heads() const noexcept { return uint32_t(offsets_.size()); }
    uint32_t   row_dim() const noexcept { return row_dim_; }
    uint64_t   total_rows() const noexcept { return total_rows_; }
    // Host bytes owned (u8/FP8 arena + FP16 scale arena).
    uint64_t arena_bytes() const noexcept { return arena_bytes_ + scale_bytes_; }
    float    weight_scale() const noexcept { return weight_scale_; }
    int32_t  eos() const noexcept { return eos_; }
    // Bytes shipped per token: FP8 `num_heads * row_dim`; Int8Row (BF16 after host dequant) `num_heads * row_dim * 2`.
    // Int8SymGroup32 / Bf16 (host-dequantized BF16): `num_heads * row_dim * 2`.
    uint64_t bytes_per_token() const noexcept {
        return uint64_t(num_heads()) * row_dim_ * (storage_ == PleStorage::Fp8E4M3 ? 1u : 2u);
    }
    std::span<const int64_t> multipliers() const noexcept { return {mult_, 3}; }
    std::span<const int64_t> offsets() const noexcept { return offsets_; }
    std::span<const int64_t> vocab_sizes() const noexcept { return vocabs_; }
    // Raw stored row: FP8 bytes, or BIASED u8 for Int8Row.
    // (Int8SymGroup32: raw int8 bytes; Bf16: the row's BF16 bytes, stride `row_dim * 2`.)
    const uint8_t* row(uint64_t global_row) const noexcept { return arena_ + global_row * row_stride_; }
    // Int8Row only: FP16 scale bits of `global_row`.
    uint16_t scale_f16(uint64_t global_row) const noexcept { return scales_[global_row]; }
    // Int8SymGroup32 only: scales of one row (`row_dim / 32` FP16 values).
    const uint16_t* group_scales(uint64_t global_row) const noexcept { return scales_ + global_row * (row_dim_ / 32); }

    // Bytes between consecutive stored rows (`row_dim`, or `row_dim * 2` for Bf16).
    uint64_t row_stride() const noexcept { return row_stride_; }

    // Global row index for each head (`out` has `num_heads()` entries). Pure.
    void compute_ngram_indices(const PleContext& ctx, int32_t cur, int64_t* out) const noexcept;

    // [P16-W11] Hot-path building blocks (zero allocations, no checks: `idx` holds `num_heads()` global rows from
    // `compute_ngram_indices`).
    // Read-prefetches every cache line of each head's stored row (+ its FP16 scale line(s)).
    void prefetch_rows(const int64_t* idx) const noexcept;
    // Writes ONE token's `bytes_per_token()` bytes to `dst`: raw FP8 rows (Fp8E4M3) or BF16 rows (Int8Row /
    // Int8SymGroup32 host dequant, Bf16 verbatim). Bit-identical to `gather_fp8` / `gather_bf16` of that token.
    void emit_rows(const int64_t* idx, uint8_t* dst) const noexcept;

    // [P18-PLE] Cross-LAYER batch emit (zero heap allocations: thread-local fixed scratch). Writes, for every table k and row r,
    // `bytes_per_token()` bytes to `dst + k * t_stride + r * bpt` (== `tabs[k]->emit_rows(idx(r), ...)` of the legacy per-table
    // loop, bit for bit). The per-table loop hashes + prefetches one table at a time (every table's DRAM misses are exposed
    // after at most ONE row of lookahead); this hashes + prefetches a whole block of (kPleXlTables tables x kPleXlRows rows)
    // BEFORE emitting the previous block: R = 8 rows x 40 layers x 2 heads = 640 independent misses in flight.
    // `dup_of` (nullable): per-row index of an earlier identical (tok, ctx) row (`dup_of[r] <= r`); such rows are memcpy'd
    // from row `dup_of[r]` of the SAME table and are neither hashed nor prefetched. All tables must share one
    // `bytes_per_token()` and have `num_heads() <= kPleMaxHeads`. `dst_bytes` must cover
    // `(tabs.size() - 1) * t_stride + rows.size() * bpt`. Read-only on the tables: safe from any number of threads.
    static Status emit_layers_p18(std::span<const PleHostTables* const> tabs, std::span<const PleRowRef> rows,
                                  const uint32_t* dup_of, uint8_t* dst, uint64_t t_stride, uint64_t dst_bytes);

    // Gathers `[tokens.size(), num_heads * row_dim]` raw F8_E4M3 bytes (Fp8E4M3 storage only). `ctxs[i]` is the
    // context BEFORE `tokens[i]` (explicit per-row contexts: verify trees / non-contiguous rows).
    Status gather_fp8(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst,
                      uint64_t dst_bytes) const;

    // Int8Row / Int8SymGroup32 / Bf16 storage: gathers + dequantizes `[tokens.size(), num_heads * row_dim]` BF16 (u16 bits).
    Status gather_bf16(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint16_t* dst,
                       uint64_t dst_bytes) const;

    // Contiguous slot rows: `tokens` are consecutive committed tokens following `*ctx`; `*ctx` is advanced
    // past them on success. Writes into pinned memory (size-checked). Dispatches on `storage()`:
    // FP8 rows (`gather_fp8`) or BF16 rows (`gather_bf16`); `bytes_per_token()` is the per-token stride.
    Status gather_rows_to_pinned(std::span<const int32_t> tokens, PleContext* ctx, const PinnedView& dst) const;

private:
    PleHostTables() = default;
    // `scales_per_row == 0`: no scale arena. `elem_bytes` = bytes per stored element (2 for Bf16).
    // `row_bytes != 0` overrides the per-row stride (PackedRow: `stride_words * 4`).
    Status alloc_arenas(uint64_t rows, uint32_t scales_per_row, uint32_t elem_bytes = 1, uint64_t row_bytes = 0);

    FitqCodeType         code_           = FitqCodeType::Unknown;  // PackedRow (FITQ 1.0)
    Fitq2CodeType        code2_          = Fitq2CodeType::Unknown; // Fitq2PackedRow (FITQ 2.0)
    float                unit_           = 1.0f;                  // PackedRow (shard 0 / uniform unit)
    bool                 unit_uniform_   = true;
    std::vector<uint64_t> shard_row_start_; // PackedRow: first global row of each shard
    std::vector<float>    shard_unit_;      // PackedRow: per-shard `unit`

    PleStorage storage_     = PleStorage::Fp8E4M3;
    uint8_t*   arena_       = nullptr; // anonymous mmap + MADV_HUGEPAGE (FP8 rows or biased u8 rows)
    uint64_t   arena_bytes_ = 0;
    uint16_t*  scales_      = nullptr; // Int8Row only: FP16 per-row scales (anonymous mmap)
    uint64_t   scale_bytes_ = 0;
    uint64_t             total_rows_  = 0;
    uint32_t             row_dim_     = 0;
    uint64_t             row_stride_  = 0; // bytes between stored rows (row_dim, or row_dim*2 for Bf16)
    int64_t             mult_[3]     = {0, 0, 0};
    std::vector<int64_t> offsets_;
    std::vector<int64_t> vocabs_;
    uint32_t             heads_per_ngram_ = 8;
    float                weight_scale_    = 1.0f;
    int32_t              eos_             = 248044;
};

} // namespace magneto::qwen4
