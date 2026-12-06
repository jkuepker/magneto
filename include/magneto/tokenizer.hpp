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
struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json; // Parsed object canonicalized to sorted compact JSON
};

struct ChatMessage {
    std::string               role;              // "system" | "user" | "assistant" | "tool"
    std::string               content;
    std::string               reasoning_content; // Optional assistant reasoning history
    std::string               name;              // Optional tool or assistant name
    std::string               tool_call_id;      // For role == "tool"
    std::vector<ToolCallSpec> tool_calls;        // For role == "assistant"
};

struct ToolDeclaration {
    std::string type = "function";
    std::string name;
    std::string description;
    std::string parameters_json; // JSON object string
};

struct ChatRenderOptions {
    // Either named string ("none","minimal","low","medium","high","xhigh","max") or float in [0.0, 0.99].
    std::optional<std::string>   reasoning_effort_str;
    std::optional<double>        reasoning_effort_num;
    std::vector<ToolDeclaration> tools;
    // Generic switches (each encoder documents how it maps them; inkling2 ignores both):
    bool                         add_generation_prompt = true;  // qwen4: append assistant header
    std::optional<bool>          enable_thinking;               // qwen4: template `enable_thinking`
};

// ============================================================================
// 2. Streaming delta parsing (reasoning / content / tool-call channels)
// ============================================================================
enum class DeltaChannel : uint8_t {
    None      = 0, // Control token swallowed (do NOT emit empty SSE chunk!)
    Reasoning = 1, // delta.reasoning_content
    Content   = 2, // delta.content
    ToolCall  = 3, // delta.tool_calls (complete invocation)
};

struct ParsedStreamDelta {
    DeltaChannel channel = DeltaChannel::None;
    std::string  text;           // Valid UTF-8 piece (buffers incomplete multi-byte UTF-8 sequences!)
    ToolCallSpec tool_call;      // Populated when channel == ToolCall (complete JSON invocation)
    bool         is_reasoning_token = false;
    uint32_t     tool_call_index    = 0; // OpenAI `tool_calls[].index` within this response
};

// Token-by-token state machine splitting generated ids into OpenAI SSE delta channels.
class StreamDeltaParser {
public:
    virtual ~StreamDeltaParser() = default;

    virtual void reset() = 0;

    // Feed one generated token ID; appends 0 or more complete UTF-8 / tool deltas to `out_deltas`.
    virtual void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) = 0;

    // Flush any pending buffered bytes on stream termination.
    virtual void flush(std::vector<ParsedStreamDelta>* out_deltas) = 0;
};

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
