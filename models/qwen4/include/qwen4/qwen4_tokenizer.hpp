#pragma once

// models/qwen4/include/qwen4/qwen4_tokenizer.hpp — Qwen4 tiktoken tokenizer, segment-based chat encoder and
// streaming reasoning / XML tool-call parser. The tokenizer is a thin `ITokenizer` adapter over
// `armature::tokenizer` (third_party/armature `hf_bpe_loader.cpp`: BPE core, specials, pre-tokenizer).
// The ChatML framing (`Qwen4ChatEncoder`) and `<think>` / `<tool_call>` parser (`Qwen4StreamParser`) are
// magneto-owned (`qwen4_chat.cpp`): armature's `qwen4_template.cpp` / `qwen4_parser.cpp` follow a different
// reference encoder and are intentionally NOT used here. Pure C++20.

#include "magneto/tokenizer.hpp"

#include "../../../../core/tokenizer/armature_backed.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::qwen4 {

class Qwen4Tokenizer;

// Checkpoint pre-tokenizer pattern (`pat_str`). Implemented in armature as a hand-written matcher equivalent to
// this regex (ASCII-only case folding for the contraction alternative).
inline constexpr const char* kQwen4PatStr =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Splits `text` into pre-tokens (byte ranges) per `kQwen4PatStr`. Exposed for tests.
std::vector<std::string_view> qwen4_pretokenize(std::string_view text);

// ---------------------------------------------------------------------------------------------------------
class Qwen4StreamParser final : public StreamDeltaParser {
public:
    // `start_in_reasoning`: true when the prompt ended with `<think>` (default generation prompt);
    // false when it ended with `</think>` (thinking disabled) -> output starts on the content channel.
    Qwen4StreamParser(const Qwen4Tokenizer& tok, bool start_in_reasoning);

    void reset() override;
    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out) override;
    void flush(std::vector<ParsedStreamDelta>* out) override;

private:
    enum class State : uint8_t { Reasoning, Content, ToolCall };
    void emit_text(std::vector<ParsedStreamDelta>* out, bool final_flush);
    void finish_tool_call(std::vector<ParsedStreamDelta>* out);

    const Qwen4Tokenizer& tok_;
    bool                  start_in_reasoning_;
    State                 state_;
    std::string           pending_;   // undelivered bytes (partial UTF-8 held back)
    std::string           tool_buf_;  // raw text between <tool_call> and </tool_call>
    uint32_t              next_tool_index_ = 0;
};

// ---------------------------------------------------------------------------------------------------------
class Qwen4ChatEncoder final : public IChatEncoder {
public:
    explicit Qwen4ChatEncoder(const Qwen4Tokenizer& tok) : tok_(tok) {}

    Status render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                  std::vector<int32_t>* ids) const override;
    Status render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                       std::string* out) const override;

    // Default parser assumes the prompt ended in `<think>` (reasoning first).
    std::unique_ptr<StreamDeltaParser> make_stream_parser() const override;
    // Parser whose initial channel matches how `render(messages, opts)` ended the prompt.
    std::unique_ptr<StreamDeltaParser> make_stream_parser_for(const ChatRenderOptions& opts) const override;

    // True when `opts` disables thinking: `enable_thinking == false`, effort string "none"/"off", or effort 0.
    // The generation prompt then ends with `<think></think>` instead of an open `<think>`.
    static bool thinking_disabled(const ChatRenderOptions& opts);

private:
    // NOTE: magneto keeps its legacy Qwen4 ChatML framing here (no "Reasoning effort" system turn); armature's
    // `qwen4_template.cpp` follows a different reference encoder, so adopting it would change live prompts
    // (T=0 parity). Tokenizer core, BPE and specials are armature; only this framing stays magneto-owned.
    struct Seg {
        int32_t     special = -1; // >= 0: emit this id; else `text` is BPE-encoded with allow_special=false
        std::string text;
    };
    Status build(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts, std::vector<Seg>* segs) const;

    const Qwen4Tokenizer& tok_;
};

// ---------------------------------------------------------------------------------------------------------
class Qwen4Tokenizer final : public ITokenizer, public ::magneto::armature_bridge::ArmatureBacked {
public:
    // Loads `tiktoken.model` + `tokenizer_config.json` from `dir`.
    static Status load(const std::string& dir, std::unique_ptr<Qwen4Tokenizer>* out);
    // In-memory variant (tests): tiktoken text ("<base64> <rank>" lines) + tokenizer_config.json text. Base ranks
    // missing below 248044 are padded with unreachable placeholder tokens so the canonical id layout holds.
    static Status from_memory(std::string_view tiktoken_model, std::string_view tokenizer_config_json,
                              std::unique_ptr<Qwen4Tokenizer>* out);

    uint32_t                 vocab_size() const noexcept override { return inner_->vocab_size_real(); }
    std::span<const int32_t> eos_token_ids() const noexcept override { return eos_; }
    int32_t                  pad_token_id() const noexcept override { return inner_->pad_token_id(); }

    Status      encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override;
    std::string decode(std::span<const int32_t> ids, bool skip_special = false) const override;
    std::string token_piece(int32_t token_id) const override;
    const IChatEncoder& chat() const noexcept override { return chat_; }

    uint32_t num_bpe_tokens() const noexcept;
    bool     is_special(int32_t id) const noexcept;
    // Special-token id by literal content (e.g. "<|im_end|>"), or -1.
    int32_t  special_id(std::string_view content) const noexcept;
    const Qwen4ChatEncoder& chat_encoder() const noexcept { return chat_; }

    // ArmatureBacked
    const armature::Tokenizer&            armature_tokenizer() const noexcept override { return *inner_; }
    const armature::ChatTemplateRenderer* armature_renderer() const noexcept override { return nullptr; }

private:
    Qwen4Tokenizer() : chat_(*this) {}
    Status finish(std::unique_ptr<armature::Tokenizer> tok);

    std::unique_ptr<armature::Tokenizer>            inner_;
    std::vector<int32_t>                            eos_;
    Qwen4ChatEncoder                                chat_;
};

// Concrete-class factory for callers that know the prompt's trailing think state.
std::unique_ptr<Qwen4StreamParser> make_qwen4_stream_parser(const Qwen4Tokenizer& tok, bool start_in_reasoning);

} // namespace magneto::qwen4
