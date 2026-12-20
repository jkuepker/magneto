#pragma once

// models/nemochonk/include/nemochonk/nemochonk_tokenizer.hpp — Mistral Tekken (tiktoken-style byte BPE) tokenizer,
// Mistral instruct chat encoder and streaming [THINK] / [TOOL_CALLS] parser. Pure C++20 (+ simdjson in the .cpp).
//
// `tekken.json` id layout (mistral_common `Tekkenizer`; v15: 1000 specials + 261144 base = 262144):
//   ids [0, num_special)                 special/control tokens (`special_tokens[].rank` == id; ids without an
//                                         entry are filled as "<SPECIAL_{id}>"). Fixed ids (constants.hpp):
//                                         <unk>0 <s>1 </s>2 [INST]3 [/INST]4 [AVAILABLE_TOOLS]5
//                                         [/AVAILABLE_TOOLS]6 [TOOL_RESULTS]7 [/TOOL_RESULTS]8 [TOOL_CALLS]9
//                                         [IMG]10 <pad>11 [SYSTEM_PROMPT]17 [/SYSTEM_PROMPT]18
//   ids [num_special, vocab_size)        BPE rank r -> id r + num_special (`vocab[]` truncated to
//                                         vocab_size - num_special ranks)
// Plain-text encoding never produces control ids; `allow_special == true` additionally recognizes special-token
// literals ("<s>", "[INST]", "[THINK]", ...) in the text.

#include "magneto/tokenizer.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace magneto::nemochonk {

class TekkenTokenizer;

// Splits `text` into pre-tokens per `kTekkenPattern` (constants.hpp). Exposed for tests.
std::vector<std::string_view> tekken_pretokenize(std::string_view text);

// Control-token ids resolved by name at load (-1 when the vocab lacks the token).
struct TekkenSpecialIds {
    int32_t unk                 = -1; // <unk>
    int32_t bos                 = -1; // <s>
    int32_t eos                 = -1; // </s>
    int32_t pad                 = -1; // <pad>
    int32_t inst                = -1; // [INST]
    int32_t inst_end            = -1; // [/INST]
    int32_t think               = -1; // [THINK]
    int32_t think_end           = -1; // [/THINK]
    int32_t tool_calls          = -1; // [TOOL_CALLS]
    int32_t args                = -1; // [ARGS]
    int32_t call_id             = -1; // [CALL_ID]
    int32_t system_prompt       = -1; // [SYSTEM_PROMPT]
    int32_t system_prompt_end   = -1; // [/SYSTEM_PROMPT]
    int32_t available_tools     = -1; // [AVAILABLE_TOOLS]
    int32_t available_tools_end = -1; // [/AVAILABLE_TOOLS]
    int32_t tool_results        = -1; // [TOOL_RESULTS]
    int32_t tool_results_end    = -1; // [/TOOL_RESULTS]
};

// In-memory model description (tests, and the parsed form of tekken.json).
struct TekkenModelParts {
    std::vector<std::string> bpe_tokens;          // token bytes by rank (rank r -> id r + num_special_tokens)
    std::vector<std::string> special_tokens;      // token_str by id; padded to num_special_tokens with "<SPECIAL_{id}>"
    uint32_t                 num_special_tokens = 0;
    uint32_t                 vocab_size         = 0; // 0 => num_special_tokens + bpe_tokens.size()
    std::string              pattern;               // empty => kTekkenPattern; anything else must equal it
    std::string              version;               // informational ("v15", ...)
};

// ---------------------------------------------------------------------------------------------------------
// Generated-token state machine: content by default; [THINK] .. [/THINK] -> reasoning channel;
// [TOOL_CALLS] name [ARGS] {json} (optionally [CALL_ID] id) -> one ToolCall delta per call, finalized at the next
// [TOOL_CALLS], at </s>, or on flush. Calls that do not parse are surfaced verbatim on the content channel.
class TekkenStreamParser final : public StreamDeltaParser {
public:
    TekkenStreamParser(const TekkenTokenizer& tok, bool start_in_reasoning);

    void reset() override;
    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out) override;
    void flush(std::vector<ParsedStreamDelta>* out) override;

private:
    enum class State : uint8_t { Content, Reasoning, ToolName, ToolCallId, ToolArgs };
    void emit_text(std::vector<ParsedStreamDelta>* out, bool final_flush);
    void finish_tool_call(std::vector<ParsedStreamDelta>* out);
    bool in_tool() const noexcept {
        return state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs;
    }

    const TekkenTokenizer& tok_;
    bool                   start_in_reasoning_;
    State                  state_;
    std::string            pending_;   // undelivered text (partial UTF-8 held back)
    std::string            tool_name_;
    std::string            tool_id_;
    std::string            tool_args_;
    bool                   saw_args_ = false;
    uint32_t               next_tool_index_ = 0;
};

// ---------------------------------------------------------------------------------------------------------
// Mistral instruct (tekken v7+ / v13-style) chat encoder:
//   <s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]   (before the LAST user turn)
//   [INST]user[/INST][THINK]reasoning[/THINK]assistant[TOOL_CALLS]name[ARGS]{args}</s>
//   [TOOL_RESULTS]tool output[/TOOL_RESULTS]
// Every text field is BPE-encoded separately with `allow_special == false` (user text can never forge control
// tokens). There is no assistant header: generation starts right after [/INST] / [/TOOL_RESULTS]. A final
// assistant message with `add_generation_prompt == false` is rendered as an open prefix (no </s>).
class NemoChonkChatEncoder final : public IChatEncoder {
public:
    explicit NemoChonkChatEncoder(const TekkenTokenizer& tok) : tok_(tok) {}

    Status render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                  std::vector<int32_t>* ids) const override;
    Status render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                       std::string* out) const override;

    // Output starts on the content channel ([THINK] switches to reasoning).
    std::unique_ptr<StreamDeltaParser> make_stream_parser() const override;

    // Python `json.dumps` default separators (", " / ": ", ensure_ascii=False) of a JSON value, preserving key order.
    static Status spaced_json(std::string_view raw_json, std::string* out);

private:
    struct Seg {
        int32_t     special = -1; // >= 0: emit this id; else `text` is BPE-encoded with allow_special=false
        std::string text;
    };
    Status build(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts, std::vector<Seg>* segs) const;

    const TekkenTokenizer& tok_;
};

// ---------------------------------------------------------------------------------------------------------
class TekkenTokenizer final : public ITokenizer {
public:
    // Reads `tekken.json` from `path` (a directory containing it, or the file itself).
    static Status load(const std::string& path, std::unique_ptr<TekkenTokenizer>* out);
    // Parses tekken.json text: `config` {pattern, default_vocab_size, default_num_special_tokens, version},
    // `vocab` [{rank, token_bytes (base64)}], `special_tokens` [{rank, token_str}].
    static Status from_json(std::string_view tekken_json, std::unique_ptr<TekkenTokenizer>* out);
    // In-memory construction (tests).
    static Status from_parts(TekkenModelParts parts, std::unique_ptr<TekkenTokenizer>* out);

    uint32_t                 vocab_size() const noexcept override { return vocab_size_; }
    std::span<const int32_t> eos_token_ids() const noexcept override { return eos_; }
    int32_t                  pad_token_id() const noexcept override { return pad_; }

    Status      encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override;
    std::string decode(std::span<const int32_t> ids, bool skip_special = false) const override;
    std::string token_piece(int32_t token_id) const override;
    const IChatEncoder& chat() const noexcept override { return chat_; }

    uint32_t num_special_tokens() const noexcept { return num_special_; }
    uint32_t num_bpe_tokens() const noexcept { return uint32_t(id_to_bytes_.size()); }
    bool     is_special(int32_t id) const noexcept { return id >= 0 && uint32_t(id) < num_special_; }
    // Control-token id by literal (e.g. "[THINK]"), or -1.
    int32_t  special_id(std::string_view token_str) const noexcept;
    const TekkenSpecialIds& ids() const noexcept { return ids_; }
    const std::string&      version() const noexcept { return version_; }
    const NemoChonkChatEncoder& chat_encoder() const noexcept { return chat_; }

private:
    TekkenTokenizer() : chat_(*this) {}
    void encode_ordinary(std::string_view text, std::vector<int32_t>* out) const;
    void bpe_piece(std::string_view piece, std::vector<int32_t>* out) const;
    int32_t rank_of(std::string_view bytes) const;

    std::unordered_map<std::string, int32_t> ranks_;        // bytes -> rank
    std::vector<std::string>                 id_to_bytes_;  // by rank
    std::vector<std::string>                 specials_;     // by id
    std::unordered_map<std::string, int32_t> special_by_text_;
    std::array<std::vector<int32_t>, 256>    specials_by_first_byte_; // longest-first candidate ids per lead byte
    uint32_t                                 num_special_ = 0;
    uint32_t                                 vocab_size_  = 0;
    std::string                              version_;
    TekkenSpecialIds                         ids_;
    std::array<int32_t, 1>                   eos_{2};
    int32_t                                  pad_ = -1;
    NemoChonkChatEncoder                     chat_;
};

std::unique_ptr<TekkenStreamParser> make_tekken_stream_parser(const TekkenTokenizer& tok, bool start_in_reasoning = false);

} // namespace magneto::nemochonk
