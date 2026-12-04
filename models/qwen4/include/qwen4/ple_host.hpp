#pragma once

// models/qwen4/include/qwen4/ple_host.hpp — Host-RAM PLE n-gram tables + exact I64 rolling hash (spec §3.4).
//
// The ONLY model data allowed in host RAM. One anonymous hugepage-advised arena, filled with `pread`
// (never `mmap` of the checkpoint). Rows are shipped raw (F8_E4M3, `num_heads * row_dim` bytes/token);
// the GPU applies `weight_scale()` while dequantizing, so H2D traffic is 2 KiB/token for 16 x 128.
//
// TOKEN ORDER [P2-pin]: for the token at position p (`cur`), with `prev1 = t[p-1]`, `prev2 = t[p-2]`
// (PyTorch `cat([eos, ids[:-1]])` semantics, history clamped to EOS at segment starts):
//     bigram  head:  (cur*M[0]) ^ (prev1*M[1])
//     trigram head:  (cur*M[0]) ^ (prev1*M[1]) ^ (prev2*M[2])
// Head `h` has order `2 + h / heads_per_ngram`. `qwen4_golden.py` must cross-verify this ordering.
// If the Python reference disagrees, only `kPleCurrentFirst` below needs flipping.

#include "magneto/hip_ctx.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"

#include <cstdint>
#include <memory>
#include <span>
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

class PleHostTables {
public:
    ~PleHostTables();
    PleHostTables(const PleHostTables&) = delete;
    PleHostTables& operator=(const PleHostTables&) = delete;

    // Loads layer `layer`'s tables (`model.language_model.layers.{layer}.ple.ple_embedding.*`).
    static Status load(const SafetensorsIndex& index, const Qwen4Config& cfg, uint32_t layer,
                       std::unique_ptr<PleHostTables>* out);

    uint32_t num_heads() const noexcept { return uint32_t(offsets_.size()); }
    uint32_t row_dim() const noexcept { return row_dim_; }
    uint64_t total_rows() const noexcept { return total_rows_; }
    uint64_t arena_bytes() const noexcept { return arena_bytes_; }
    float    weight_scale() const noexcept { return weight_scale_; }
    int32_t  eos() const noexcept { return eos_; }
    // Bytes shipped per token (raw F8_E4M3): `num_heads * row_dim`.
    uint64_t bytes_per_token() const noexcept { return uint64_t(num_heads()) * row_dim_; }
    std::span<const int64_t> multipliers() const noexcept { return {mult_, 3}; }
    std::span<const int64_t> offsets() const noexcept { return offsets_; }
    std::span<const int64_t> vocab_sizes() const noexcept { return vocabs_; }
    const uint8_t* row(uint64_t global_row) const noexcept { return arena_ + global_row * row_dim_; }

    // Global row index for each head (`out` has `num_heads()` entries). Pure.
    void compute_ngram_indices(const PleContext& ctx, int32_t cur, int64_t* out) const noexcept;

    // Gathers `[tokens.size(), num_heads * row_dim]` raw F8_E4M3 bytes. `ctxs[i]` is the context BEFORE
    // `tokens[i]` (explicit per-row contexts: verify trees / non-contiguous rows).
    Status gather_fp8(std::span<const int32_t> tokens, std::span<const PleContext> ctxs, uint8_t* dst,
                      uint64_t dst_bytes) const;

    // Contiguous slot rows: `tokens` are consecutive committed tokens following `*ctx`; `*ctx` is advanced
    // past them on success. Writes into pinned memory (size-checked).
    Status gather_rows_to_pinned(std::span<const int32_t> tokens, PleContext* ctx, const PinnedView& dst) const;

private:
    PleHostTables() = default;

    uint8_t*             arena_       = nullptr; // anonymous mmap + MADV_HUGEPAGE
    uint64_t             arena_bytes_ = 0;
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
