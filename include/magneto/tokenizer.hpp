#pragma once

// include/magneto/tokenizer.hpp — Frozen pure-C++20 tokenizer / chat-encoder / stream-parser contracts
// (spec §2.3.4). Implemented in `core/tokenizer/` (tiktoken BPE, HF `tokenizer.json` BPE, parsers,
// grammar) plus per-arch chat encoders in each model module (`InklingChatTemplate`, `Qwen4ChatEncoder`).
// Pure portable C++20 + simdjson; zero OS or GPU seams.
//
// Arch facts carried by implementations (NOT hard-coded in core):
//   inkling2: real vocab 200,058 (0..199997 BPE + 60 specials 199998..200057; 200058..201023 padding),
//             EOS {200006} only (200010 `<|end_message|>` is a block delimiter), PAD 199999, no auto-BOS/EOS,
//             chat template emits NO generation prompt; specials listed as ordinary ranks in the tiktoken
//             model file MUST be split out at load.
//   qwen4:    vocab 248,320 (248,044 ranks + 276 specials), EOS {248046, 248044}, PAD 248044,
//             segment-based chat encoder (special tokens can never be forged from user text).

#include "magneto/types.hpp"

#include "armature/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace magneto {

// ============================================================================
// 1. Chat message model (OpenAI-compatible)
// ============================================================================
// These CPU value types are `armature::*` (third_party/armature); field names and order of every type except
// `ChatRenderOptions` are identical to the former magneto definitions (that one only reorders `enable_thinking`
// before `tools`; no magneto code uses positional aggregate init of it).
//   ChatMessage::role: "system" | "user" | "assistant" | "tool"; `tool_calls` for role == "assistant";
//   ToolCallSpec::arguments_json: parsed object canonicalized to sorted compact JSON;
//   ChatRenderOptions: `reasoning_effort_str` ("none","minimal","low","medium","high","xhigh","max") or
//   `reasoning_effort_num` in [0.0, 0.99]; `add_generation_prompt` / `enable_thinking` are generic switches
//   (each encoder documents how it maps them; inkling2 ignores both).
using ToolCallSpec      = armature::ToolCallSpec;
using ChatMessage       = armature::ChatMessage;
using ToolDeclaration   = armature::ToolDeclaration;
using ChatRenderOptions = armature::ChatRenderOptions;

// ============================================================================
// 2. Streaming delta parsing (reasoning / content / tool-call channels)
// ============================================================================
// DeltaChannel: None = control token swallowed (never emit an empty SSE chunk), Reasoning = delta.reasoning_content,
// Content = delta.content, ToolCall = delta.tool_calls (complete invocation).
// ParsedStreamDelta: `text` is a valid UTF-8 piece (incomplete multi-byte sequences are buffered);
// `tool_call_index` is the OpenAI `tool_calls[].index` within the response.
// StreamDeltaParser: token-by-token state machine splitting generated ids into OpenAI SSE delta channels
// (`reset()`, `feed(token_id, out)`, `flush(out)`).
using DeltaChannel      = armature::DeltaChannel;
using ParsedStreamDelta = armature::ParsedStreamDelta;
using StreamDeltaParser = armature::StreamDeltaParser;

// ============================================================================
// 3. Chat encoder & tokenizer interfaces
// ============================================================================
class IChatEncoder {   // InklingChatTemplate | Qwen4ChatEncoder
public:
    virtual ~IChatEncoder() = default;

    // Renders messages to token ids, token-for-token equal to the checkpoint's HF chat template.
    virtual Status render(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& opts,
                          std::vector<int32_t>* ids) const = 0;

    // Optional debug / parity helper: rendered template text. Default: Unsupported.
    virtual Status render_text(const std::vector<ChatMessage>& /*messages*/,
                               const ChatRenderOptions& /*opts*/,
                               std::string* /*out_rendered*/) const {
        return Status::Err(ErrorCode::Unsupported, "IChatEncoder::render_text: unsupported");
    }

    // Reasoning / content / tool deltas for this arch's control-token grammar.
    virtual std::unique_ptr<StreamDeltaParser> make_stream_parser() const = 0;

    // Options-aware variant for architectures whose initial stream channel depends on
    // `ChatRenderOptions` (e.g. Qwen4 disables initial reasoning when thinking is off).
    virtual std::unique_ptr<StreamDeltaParser> make_stream_parser_for(
        const ChatRenderOptions& /*opts*/) const {
        return make_stream_parser();
    }
};

class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    virtual uint32_t                 vocab_size() const noexcept = 0;    // inkling2 200,058 real; qwen4 248,320
    virtual std::span<const int32_t> eos_token_ids() const noexcept = 0; // inkling2 {200006}; qwen4 {248046, 248044}
    virtual int32_t                  pad_token_id() const noexcept = 0;  // inkling2 199999; qwen4 248044

    // Encode text (`allow_special == true` recognizes `<|...|>` control tokens).
    virtual Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const = 0;

    // Decode a token sequence to UTF-8.
    virtual std::string decode(std::span<const int32_t> ids, bool skip_special = false) const = 0;

    // Decode a single token piece (`prompt_logprobs.decoded_token`, streaming).
    virtual std::string token_piece(int32_t token_id) const = 0;

    virtual const IChatEncoder& chat() const noexcept = 0;

    bool is_eos(int32_t token_id) const noexcept {
        for (int32_t e : eos_token_ids()) {
            if (e == token_id) return true;
        }
        return false;
    }
};

// ============================================================================
// 4. Phase 1 compatibility: native BPE tokenizer (inkling2 v0.5.0 API on top of ITokenizer)
// ============================================================================
// Implementations override the `ITokenizer` pure virtuals plus the three legacy virtuals below.
class Tokenizer : public ITokenizer {
public:
    ~Tokenizer() override = default;

    // Loads from checkpoint directory (`tokenizer.json` and/or tiktoken model + `tokenizer_config.json`).
    static Status load(const std::string& tokenizer_dir, std::unique_ptr<Tokenizer>* out);

    virtual uint32_t vocab_size_real() const noexcept = 0;   // inkling2: 200058
    virtual int32_t  eos_token_id() const noexcept = 0;      // Primary EOS (inkling2: 200006)

    // Exact chat template renderer (must match HuggingFace AutoTokenizer 100% token-for-token).
    virtual Status render_chat_template(const std::vector<ChatMessage>& messages,
                                        const ChatRenderOptions& opts,
                                        std::string* out_rendered) const = 0;

    uint32_t vocab_size() const noexcept override { return vocab_size_real(); }

    using ITokenizer::decode;
    std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const {
        return decode(std::span<const int32_t>(ids, count), skip_special);
    }
};

// inkling2 reasoning/tool stream parser (legacy name; now a `StreamDeltaParser`).
class ReasoningStreamParser : public StreamDeltaParser {
public:
    ~ReasoningStreamParser() override = default;

    static std::unique_ptr<ReasoningStreamParser> create(const ITokenizer& tokenizer);
};

// ============================================================================
// 5. JSON-Schema constrained decoding grammar (vocab-size generic)
// ============================================================================
// For OpenAI `response_format: {type: "json_schema", ...}`.
class JsonSchemaGrammar {
public:
    virtual ~JsonSchemaGrammar() = default;

    static Status compile(const ITokenizer& tokenizer,
                          std::string_view json_schema,
                          std::unique_ptr<JsonSchemaGrammar>* out);

    // Number of uint32_t words in an allowed-token bitset for `vocab_size` ids: ceil(V / 32).
    static constexpr size_t mask_words(uint32_t vocab_size) noexcept {
        return (static_cast<size_t>(vocab_size) + 31u) / 32u;
    }

    virtual uint32_t vocab_size() const noexcept = 0;

    // Fill bitset of `mask_words(vocab_size())` words (1 = allowed, 0 = masked -inf).
    virtual void compute_allowed_mask(uint32_t* out_bitset, size_t num_words) const = 0;

    // Advance grammar state after a token is sampled (only on content channel, NOT inside thinking block!).
    virtual void advance(int32_t token_id) = 0;
    virtual bool is_terminated() const noexcept = 0;
};

} // namespace magneto
