#pragma once

// core/tokenizer/tokenizer_internal.hpp — magneto-side view of the shared public `armature/tokenizer.hpp` API.
//
// The Tiktoken/HF BPE cores, chat-template renderers, stream parsers, JSON grammar and the JSON/UTF-8 helpers
// are implemented once in `third_party/armature`. This header re-exports the helpers magneto code
// and tests use under `magneto::detail` and declares the thin magneto<->armature adapter seams
// (`ArmatureBacked`, `ArmatureTokenizerView`, `ArmatureChatEncoder`, ...) implemented in `armature_adapters.cpp`.

#include "magneto/tokenizer.hpp"
#include "armature_backed.hpp"

#include "armature/tokenizer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace magneto::detail {

// JSON / UTF-8 helpers (armature `text_util.cpp`): identical contracts to the former magneto implementations.
using armature::detail::append_json_string;
using armature::detail::canonicalize_json;
using armature::detail::canonicalize_tool_args_json;
using armature::detail::drain_utf8_buffer;
using armature::detail::format_python_float;
using armature::detail::sanitize_utf8;

using ::magneto::armature_bridge::ArmatureBacked;

// `armature::Tokenizer` view of any `ITokenizer`: borrows the backing armature tokenizer when `tok` is
// `ArmatureBacked`, otherwise owns a generic forwarding adapter (mocks, wrappers, tests).
class ArmatureTokenizerView {
public:
    explicit ArmatureTokenizerView(const ITokenizer& tok);
    const armature::Tokenizer& get() const noexcept { return *ptr_; }

private:
    std::unique_ptr<armature::Tokenizer> owned_;
    const armature::Tokenizer*           ptr_ = nullptr;
};

// `armature::ChatTemplateRenderer` over a foreign `IChatEncoder` (server bridge). Forwards `ChatRenderOptions`
// (including `opts.add_generation_prompt` parsed natively by `armature::server::OpenAiApiHandler`) directly to `enc`,
// and stashes `enc.make_stream_parser_for(opts)` in a per-thread slot collected via `take_pending_stream_parser()`.
//
// `native` (may be null) is the armature template behind `enc` when `enc` is a pure pass-through over it
// (`ArmatureBacked::armature_renderer()`). Token encoding then goes through `armature::IncrementalChatCache`, which is
// bit-identical to `native->encode_chat` and re-tokenizes only the new suffix of a multi-turn conversation.
std::unique_ptr<armature::ChatTemplateRenderer> make_foreign_renderer(
    const IChatEncoder& enc, const armature::ChatTemplateRenderer* native = nullptr);
// Incremental-cache counters of a `make_foreign_renderer` result (0 / 0 for any other renderer or without `native`).
struct ChatCacheStats {
    uint64_t hits   = 0;
    uint64_t misses = 0;
};
ChatCacheStats chat_cache_stats(const armature::ChatTemplateRenderer& renderer) noexcept;
std::unique_ptr<StreamDeltaParser>              take_pending_stream_parser() noexcept;

// `IChatEncoder` over an `armature::ChatTemplateRenderer` bound to `tok` (which must outlive the encoder).
// `default_starts_in_reasoning` seeds `make_stream_parser()`; `make_stream_parser_for(opts)` probes the renderer
// for the exact `starts_in_reasoning` its generation prompt would produce under `opts`.
class ArmatureChatEncoder final : public IChatEncoder {
public:
    ArmatureChatEncoder(const armature::Tokenizer& tok,
                        std::unique_ptr<armature::ChatTemplateRenderer> renderer,
                        bool default_starts_in_reasoning);

    Status render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                  std::vector<int32_t>* ids) const override;
    Status render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                       std::string* out) const override;
    std::unique_ptr<StreamDeltaParser> make_stream_parser() const override;
    std::unique_ptr<StreamDeltaParser> make_stream_parser_for(const ChatRenderOptions& opts) const override;

    const armature::ChatTemplateRenderer& renderer() const noexcept { return *renderer_; }

private:
    const armature::Tokenizer&                      tok_;
    std::unique_ptr<armature::ChatTemplateRenderer> renderer_;
    bool                                            default_starts_;
};

// Safe prompt-injection-proof chat encoder for `tokenizer` (armature-backed only): framing special ids are
// emitted directly and message bodies are encoded with `allow_special = false`.
Status encode_chat_messages(const Tokenizer& tokenizer,
                            const std::vector<ChatMessage>& messages,
                            const ChatRenderOptions& opts,
                            std::vector<int32_t>* out_ids);

} // namespace magneto::detail
