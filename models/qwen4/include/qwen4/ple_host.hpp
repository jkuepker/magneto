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

// Pure exact hash: head `h` of order `order`. `M`, `offset`, `vocab` as in the checkpoint tensors.
// Returns the GLOBAL row index (`floor_mod(hash, vocab) + offset`).
int64_t ple_hash_row(const PleContext& ctx, int32_t cur, uint32_t order, const int64_t M[3],
                     int64_t vocab, int64_t offset) noexcept;

// FP32 -> BF16, round-to-nearest-even (NaN stays a quiet NaN).
uint16_t ple_f32_to_bf16_rne(float v) noexcept;

// Normative FITQ `int8row` row dequantization to BF16: `bf16_rne(f16_to_f32(scale_f16) * (float(u8[c]) - 128))`.
// The stored bytes are UNSIGNED with a +128 bias (NOT two's-complement int8).
void ple_dequant_int8row_bf16(const uint8_t* u8, uint16_t scale_f16, uint32_t d, uint16_t* out) noexcept;

enum class PleStorage : uint8_t {
    Fp8E4M3 = 0, // safetensors: raw FP8 rows, GPU applies weight_scale()
    Int8Row = 1, // FITQ: biased u8 rows + FP16 per-row scale, host dequantizes to BF16
};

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

    PleStorage storage() const noexcept { return storage_; }
    uint32_t   num_heads() const noexcept { return uint32_t(offsets_.size()); }
    uint32_t   row_dim() const noexcept { return row_dim_; }
    uint64_t   total_rows() const noexcept { return total_rows_; }
    // Host bytes owned (u8/FP8 arena + FP16 scale arena).
    uint64_t arena_bytes() const noexcept { return arena_bytes_ + scale_bytes_; }
    float    weight_scale() const noexcept { return weight_scale_; }
    int32_t  eos() const noexcept { return eos_; }
    // Bytes shipped per token: FP8 `num_heads * row_dim`; Int8Row (BF16 after host dequant) `num_heads * row_dim * 2`.
    uint64_t bytes_per_token() const noexcept {
        return uint64_t(num_heads()) * row_dim_ * (storage_ == PleStorage::Int8Row ? 2u : 1u);
    }
    std::span<const int64_t> multipliers() const noexcept { return {mult_, 3}; }
    std::span<const int64_t> offsets() const noexcept { return offsets_; }
    std::span<const int64_t> vocab_sizes() const noexcept { return vocabs_; }
    // Raw stored row: FP8 bytes, or BIASED u8 for Int8Row.
    const uint8_t* row(uint64_t global_row) const noexcept { return arena_ + global_row * row_dim_; }
    // Int8Row only: FP16 scale bits of `global_row`.
    uint16_t scale_f16(uint64_t global_row) const noexcept { return scales_[global_row]; }

    // Global row index for each head (`out` has `num_heads()` entries). Pure.
    void compute_ngram_indices(const PleContext& ctx, int32_t cur, int64_t* out) const noexcept;

    // Gathers `[tokens.size(), num_heads * row_dim]` raw F8_E4M3 bytes (Fp8E4M3 storage only). `ctxs[i]` is the
    // context BEFORE `tokens[i]` (explicit per-row contexts: verify trees / non-contiguous rows).
    Status gather_fp8(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst,
                      uint64_t dst_bytes) const;

    // Int8Row storage only: gathers + dequantizes `[tokens.size(), num_heads * row_dim]` BF16 (u16 bits).
    Status gather_bf16(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint16_t* dst,
                       uint64_t dst_bytes) const;

    // Contiguous slot rows: `tokens` are consecutive committed tokens following `*ctx`; `*ctx` is advanced
    // past them on success. Writes into pinned memory (size-checked). Dispatches on `storage()`:
    // FP8 rows (`gather_fp8`) or BF16 rows (`gather_bf16`); `bytes_per_token()` is the per-token stride.
    Status gather_rows_to_pinned(std::span<const int32_t> tokens, PleContext* ctx, const PinnedView& dst) const;

private:
    PleHostTables() = default;
    Status alloc_arenas(uint64_t rows, bool with_scales);

    PleStorage storage_     = PleStorage::Fp8E4M3;
    uint8_t*   arena_       = nullptr; // anonymous mmap + MADV_HUGEPAGE (FP8 rows or biased u8 rows)
    uint64_t   arena_bytes_ = 0;
    uint16_t*  scales_      = nullptr; // Int8Row only: FP16 per-row scales (anonymous mmap)
    uint64_t   scale_bytes_ = 0;
    uint64_t             total_rows_  = 0;
    uint32_t             row_dim_     = 0;
    int64_t              mult_[3]     = {0, 0, 0};
    std::vector<int64_t> offsets_;
    std::vector<int64_t> vocabs_;
    uint32_t             heads_per_ngram_ = 8;
    float                weight_scale_    = 1.0f;
    int32_t              eos_             = 248044;
};

} // namespace magneto::qwen4
