#pragma once

// models/muse_glimmer/include/muse_glimmer/muse_glimmer_tokenizer.hpp — Muse-Glimmer-1.5 HF-BPE tokenizer,
// chat encoder and streaming reasoning/tool-call parser. Thin `ITokenizer` adapter over
// `armature::load_muse_glimmer_tokenizer` (third_party/armature `muse_glimmer_loader.cpp`).
// Note: encoders and stream parsers created from a `MuseGlimmerTokenizer` borrow its backing
// `armature::Tokenizer`; the tokenizer instance must outlive them.
// Pure C++20.

#include "magneto/tokenizer.hpp"

#include "../../../../core/tokenizer/armature_backed.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::muse_glimmer {

class MuseGlimmerTokenizer;

// Factory: `IChatEncoder` backed by armature's `MuseGlimmerChatTemplate` renderer.
// `tok` must outlive the returned encoder.
std::unique_ptr<IChatEncoder> make_muse_glimmer_chat_encoder(const MuseGlimmerTokenizer& tok);

// Factory: `StreamDeltaParser` backed by armature's Muse-Glimmer reasoning/tool-call parser.
// `tok` must outlive the returned parser.
std::unique_ptr<StreamDeltaParser> make_muse_glimmer_stream_parser(const MuseGlimmerTokenizer& tok,
                                                                   bool starts_in_reasoning = false);

class MuseGlimmerTokenizer final : public ITokenizer, public ::magneto::armature_bridge::ArmatureBacked {
public:
    // Loads `tokenizer.json` from `dir` (HF transformers format).
    // When `require_canonical_vocab` is true, validates the full 202,048-token contract vocabulary
    // via `armature::Tokenizer::load({kHfBpeMuseGlimmer, dir})`.
    static Status load(const std::string& dir,
                       std::unique_ptr<MuseGlimmerTokenizer>* out,
                       bool require_canonical_vocab = true);

    // In-memory variant (self-contained CPU tests): writes `tokenizer_json` to a private temp dir and loads.
    static Status from_memory(std::string_view tokenizer_json,
                              std::unique_ptr<MuseGlimmerTokenizer>* out,
                              bool require_canonical_vocab = false);

    uint32_t                 vocab_size() const noexcept override;
    std::span<const int32_t> eos_token_ids() const noexcept override { return eos_; }
    int32_t                  pad_token_id() const noexcept override;

    Status              encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override;
    std::string         decode(std::span<const int32_t> ids, bool skip_special = false) const override;
    std::string         token_piece(int32_t token_id) const override;
    const IChatEncoder& chat() const noexcept override { return *chat_; }

    // ArmatureBacked
    const armature::Tokenizer&            armature_tokenizer() const noexcept override { return *inner_; }
    const armature::ChatTemplateRenderer* armature_renderer() const noexcept override { return renderer_; }

    // Special-token helpers.
    int32_t  special_id(std::string_view content) const noexcept;
    bool     is_special(int32_t id) const noexcept;
    uint32_t num_bpe_tokens() const noexcept;

private:
    MuseGlimmerTokenizer() = default;
    Status finish(std::unique_ptr<armature::Tokenizer> tok);

    // Member declaration order matters: `chat_` borrows `*inner_`, so `chat_` must be destroyed first.
    std::unique_ptr<armature::Tokenizer>  inner_;
    std::vector<int32_t>                  eos_;
    const armature::ChatTemplateRenderer* renderer_ = nullptr;
    std::unique_ptr<IChatEncoder>         chat_;
};

} // namespace magneto::muse_glimmer
