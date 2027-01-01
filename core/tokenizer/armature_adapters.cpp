// core/tokenizer/armature_adapters.cpp — thin magneto <-> armature tokenizer seams.
//
// All tokenizer logic (Tiktoken / HF BPE, chat templates, reasoning + tool stream parsers, JSON-Schema grammar,
// JSON / UTF-8 helpers) lives in `third_party/armature`. This TU only provides:
//   - `magneto::Tokenizer::load()` (inkling2 tiktoken / HF JSON) as an `armature::Tokenizer` + inkling2 template,
//   - `ArmatureChatEncoder` (`IChatEncoder` over an `armature::ChatTemplateRenderer`),
//   - `ReasoningStreamParser::create()` / `JsonSchemaGrammar::compile()` over any `ITokenizer`,
//   - the generic forwarding adapters used when a foreign `ITokenizer` / `IChatEncoder` (tests, mocks) is
//     mounted on armature code (`ArmatureTokenizerView`, `make_foreign_renderer`).

#include "tokenizer_internal.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <utility>

namespace magneto {
namespace detail {
namespace {

// ---- generic forwarding adapters ---------------------------------------------------------------------------

class ForeignTokenizer final : public armature::Tokenizer {
public:
    explicit ForeignTokenizer(const ITokenizer& t) : t_(t) {
        const std::span<const int32_t> eos = t.eos_token_ids();
        ids_.eos = eos.empty() ? -1 : eos.front();
        ids_.pad = t.pad_token_id();
        ids_.stop_ids.assign(eos.begin(), eos.end());
    }

    std::string                    kind() const override { return "magneto_foreign"; }
    uint32_t                       vocab_size_real() const noexcept override { return t_.vocab_size(); }
    const armature::SpecialTokenIds& special_ids() const noexcept override { return ids_; }
    int32_t                        eos_token_id() const noexcept override { return ids_.eos; }
    int32_t                        pad_token_id() const noexcept override { return ids_.pad; }

    Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override {
        return t_.encode(text, allow_special, out_ids);
    }
    std::string decode(const int32_t* ids, size_t count, bool skip_special) const override {
        return t_.decode(std::span<const int32_t>(ids, count), skip_special);
    }
    std::string token_piece(int32_t token_id) const override { return t_.token_piece(token_id); }

    std::optional<int32_t> special_token_id(std::string_view literal) const override {
        std::vector<int32_t> with_special;
        if (literal.empty() || !t_.encode(literal, true, &with_special).ok() || with_special.size() != 1) {
            return std::nullopt;
        }
        std::vector<int32_t> plain;
        if (t_.encode(literal, false, &plain).ok() && plain.size() == 1 && plain.front() == with_special.front()) {
            return std::nullopt; // An ordinary single-token word, not a control literal.
        }
        return with_special.front();
    }

private:
    const ITokenizer&         t_;
    armature::SpecialTokenIds ids_;
};

std::unique_ptr<StreamDeltaParser>& pending_parser_slot() {
    thread_local std::unique_ptr<StreamDeltaParser> slot;
    return slot;
}

class ForeignRenderer final : public armature::ChatTemplateRenderer {
public:
    ForeignRenderer(const IChatEncoder& enc, const armature::ChatTemplateRenderer* native)
        : enc_(enc), native_(native) {}

    ChatCacheStats cache_stats() const noexcept { return {cache_.hits(), cache_.misses()}; }

    Status render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& in_opts,
                  std::string* out_rendered) const override {
        ChatRenderOptions opts     = in_opts;
        opts.add_generation_prompt = in_opts.add_generation_prompt;
        return enc_.render_text(messages, opts, out_rendered);
    }

    Status encode_chat(const std::vector<ChatMessage>& messages, const ChatRenderOptions& in_opts,
                       std::vector<int32_t>* out_ids, bool* out_starts_in_reasoning) const override {
        ChatRenderOptions opts     = in_opts;
        opts.add_generation_prompt = in_opts.add_generation_prompt;
        bool   native_starts = false;
        Status st = native_ != nullptr
                        ? cache_.encode_chat_incremental(*native_, messages, opts, out_ids, &native_starts)
                        : enc_.render(messages, opts, out_ids);
        if (!st.ok()) return st;
        // Per-request options-aware parser selection is handled directly by OpenAiApiHandler::set_options_parser_factory
        // so ForeignRenderer::encode_chat stays pure and compatible with IncrementalChatCache domain=2 memoization.
        if (out_starts_in_reasoning) *out_starts_in_reasoning = native_starts;
        return st;
    }

private:
    const IChatEncoder&                   enc_;
    const armature::ChatTemplateRenderer* native_;
    mutable armature::IncrementalChatCache cache_{64}; // thread-safe
};

// ---- magneto::JsonSchemaGrammar over armature::JsonSchemaGrammar ------------------------------------------

class ArmatureGrammar final : public JsonSchemaGrammar {
public:
    ArmatureGrammar(std::unique_ptr<ArmatureTokenizerView> view,
                    std::unique_ptr<armature::JsonSchemaGrammar> inner,
                    uint32_t vocab)
        : view_(std::move(view)), inner_(std::move(inner)), vocab_(vocab) {}

    uint32_t vocab_size() const noexcept override { return vocab_; }
    void     compute_allowed_mask(uint32_t* out_bitset, size_t num_words) const override {
        inner_->compute_allowed_mask(out_bitset, num_words);
    }
    void advance(int32_t token_id) override { inner_->advance(token_id); }
    bool is_terminated() const noexcept override { return inner_->is_terminated(); }

private:
    std::unique_ptr<ArmatureTokenizerView>       view_; // Keeps a generic adapter alive for foreign tokenizers.
    std::unique_ptr<armature::JsonSchemaGrammar> inner_;
    uint32_t                                     vocab_;
};

// ---- magneto::ReasoningStreamParser over armature::StreamDeltaParser --------------------------------------

class ArmatureReasoningParser final : public ReasoningStreamParser {
public:
    ArmatureReasoningParser(std::unique_ptr<ArmatureTokenizerView> view, std::unique_ptr<StreamDeltaParser> inner)
        : view_(std::move(view)), inner_(std::move(inner)) {}

    void reset() override { inner_->reset(); }
    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out) override { inner_->feed(token_id, out); }
    void flush(std::vector<ParsedStreamDelta>* out) override { inner_->flush(out); }

private:
    std::unique_ptr<ArmatureTokenizerView> view_;
    std::unique_ptr<StreamDeltaParser>     inner_;
};

// ---- inkling2 `magneto::Tokenizer` ---------------------------------------------------------------------------

class InklingTokenizer final : public Tokenizer, public ArmatureBacked {
public:
    Status init(const std::string& dir) {
        Status st = armature::Tokenizer::load({std::string(armature::tokenizers::kTiktokenO200k), dir}, &inner_);
        if (!st.ok()) return st;
        std::unique_ptr<armature::ChatTemplateRenderer> renderer;
        st = armature::ChatTemplateRenderer::create(armature::families::kInkling2, *inner_, &renderer);
        if (!st.ok()) return st;
        eos_ = {inner_->eos_token_id()};
        chat_ = std::make_unique<ArmatureChatEncoder>(*inner_, std::move(renderer),
                                                      /*default_starts_in_reasoning=*/false);
        return Status::Ok();
    }

    // ITokenizer / Tokenizer
    uint32_t                 vocab_size_real() const noexcept override { return inner_->vocab_size_real(); }
    int32_t                  eos_token_id() const noexcept override { return inner_->eos_token_id(); }
    std::span<const int32_t> eos_token_ids() const noexcept override { return eos_; }
    int32_t                  pad_token_id() const noexcept override { return inner_->pad_token_id(); }

    Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override {
        return inner_->encode(text, allow_special, out_ids);
    }
    std::string decode(std::span<const int32_t> ids, bool skip_special = false) const override {
        return inner_->decode(ids.data(), ids.size(), skip_special);
    }
    std::string token_piece(int32_t token_id) const override { return inner_->token_piece(token_id); }
    const IChatEncoder& chat() const noexcept override { return *chat_; }

    Status render_chat_template(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                std::string* out_rendered) const override {
        return chat_->renderer().render(messages, opts, out_rendered);
    }

    // ArmatureBacked
    const armature::Tokenizer&            armature_tokenizer() const noexcept override { return *inner_; }
    const armature::ChatTemplateRenderer* armature_renderer() const noexcept override { return &chat_->renderer(); }

private:
    std::unique_ptr<armature::Tokenizer> inner_;
    std::vector<int32_t>                 eos_;
    std::unique_ptr<ArmatureChatEncoder> chat_;
};

} // namespace

// ---- public detail seams -------------------------------------------------------------------------------------

ArmatureTokenizerView::ArmatureTokenizerView(const ITokenizer& tok) {
    if (const auto* backed = dynamic_cast<const ArmatureBacked*>(&tok)) {
        ptr_ = &backed->armature_tokenizer();
    } else {
        owned_ = std::make_unique<ForeignTokenizer>(tok);
        ptr_   = owned_.get();
    }
}

std::unique_ptr<armature::ChatTemplateRenderer> make_foreign_renderer(const IChatEncoder& enc,
                                                                      const armature::ChatTemplateRenderer* native) {
    return std::make_unique<ForeignRenderer>(enc, native);
}

ChatCacheStats chat_cache_stats(const armature::ChatTemplateRenderer& renderer) noexcept {
    const auto* f = dynamic_cast<const ForeignRenderer*>(&renderer);
    return f != nullptr ? f->cache_stats() : ChatCacheStats{};
}

std::unique_ptr<StreamDeltaParser> take_pending_stream_parser() noexcept {
    return std::move(pending_parser_slot());
}

ArmatureChatEncoder::ArmatureChatEncoder(const armature::Tokenizer& tok,
                                         std::unique_ptr<armature::ChatTemplateRenderer> renderer,
                                         bool default_starts_in_reasoning)
    : tok_(tok), renderer_(std::move(renderer)), default_starts_(default_starts_in_reasoning) {}

Status ArmatureChatEncoder::render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                   std::vector<int32_t>* ids) const {
    bool starts = false;
    return renderer_->encode_chat(messages, opts, ids, &starts);
}

Status ArmatureChatEncoder::render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                        std::string* out) const {
    return renderer_->render(messages, opts, out);
}

std::unique_ptr<StreamDeltaParser> ArmatureChatEncoder::make_stream_parser() const {
    return armature::StreamDeltaParser::create(tok_, default_starts_);
}

std::unique_ptr<StreamDeltaParser> ArmatureChatEncoder::make_stream_parser_for(const ChatRenderOptions& opts) const {
    bool starts = default_starts_;
    ChatRenderOptions probe;
    probe.reasoning_effort_str  = opts.reasoning_effort_str;
    probe.reasoning_effort_num  = opts.reasoning_effort_num;
    probe.enable_thinking       = opts.enable_thinking;
    probe.add_generation_prompt = opts.add_generation_prompt;
    std::vector<ChatMessage> msgs(1);
    msgs[0].role    = "user";
    msgs[0].content = "x";
    std::vector<int32_t> ids;
    bool probed = false;
    if (renderer_->encode_chat(msgs, probe, &ids, &probed).ok()) starts = probed;
    return armature::StreamDeltaParser::create(tok_, starts);
}

Status encode_chat_messages(const Tokenizer& tokenizer,
                            const std::vector<ChatMessage>& messages,
                            const ChatRenderOptions& opts,
                            std::vector<int32_t>* out_ids) {
    const auto* backed = dynamic_cast<const ArmatureBacked*>(&tokenizer);
    if (backed == nullptr || backed->armature_renderer() == nullptr) {
        return Status::Err(ErrorCode::Unsupported, "encode_chat_messages: tokenizer has no armature chat renderer");
    }
    bool starts = false;
    return backed->armature_renderer()->encode_chat(messages, opts, out_ids, &starts);
}

} // namespace detail

// ---- magneto::Tokenizer / ReasoningStreamParser / JsonSchemaGrammar entry points -------------------------------

Status Tokenizer::load(const std::string& tokenizer_dir, std::unique_ptr<Tokenizer>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Tokenizer::load out pointer is null");
    }
    auto tok = std::make_unique<detail::InklingTokenizer>();
    if (Status st = tok->init(tokenizer_dir); !st.ok()) return st;
    *out = std::move(tok);
    return Status::Ok();
}

std::unique_ptr<ReasoningStreamParser> ReasoningStreamParser::create(const ITokenizer& tokenizer) {
    auto view   = std::make_unique<detail::ArmatureTokenizerView>(tokenizer);
    auto parser = armature::StreamDeltaParser::create(view->get(), /*starts_in_reasoning=*/false);
    return std::make_unique<detail::ArmatureReasoningParser>(std::move(view), std::move(parser));
}

Status JsonSchemaGrammar::compile(const ITokenizer& tokenizer,
                                  std::string_view json_schema,
                                  std::unique_ptr<JsonSchemaGrammar>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "JsonSchemaGrammar::compile out is null");
    }
    auto view = std::make_unique<detail::ArmatureTokenizerView>(tokenizer);
    std::unique_ptr<armature::JsonSchemaGrammar> inner;
    if (Status st = armature::JsonSchemaGrammar::compile(view->get(), json_schema, &inner); !st.ok()) return st;
    *out = std::make_unique<detail::ArmatureGrammar>(std::move(view), std::move(inner), tokenizer.vocab_size());
    return Status::Ok();
}

} // namespace magneto
