// models/muse_glimmer/src/muse_glimmer_tokenizer.cpp — Muse-Glimmer-1.5 HF-BPE tokenizer as a thin `ITokenizer`
// adapter over `armature::load_muse_glimmer_tokenizer` (third_party/armature `muse_glimmer_loader.cpp`).

#include "muse_glimmer/muse_glimmer_tokenizer.hpp"

#include "../../../core/tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace magneto::muse_glimmer {

namespace {

constexpr int32_t kContractEosId = 200001;
constexpr int32_t kContractEotId = 200008;

Status io_err(const std::string& m) { return Status::Err(ErrorCode::IoError, "muse_glimmer tokenizer: " + m); }

bool write_file_checked(const std::filesystem::path& p, std::string_view data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(data.data(), std::streamsize(data.size()));
    f.close();
    return bool(f);
}

struct TempDirGuard {
    std::filesystem::path dir;
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

} // namespace

std::unique_ptr<IChatEncoder> make_muse_glimmer_chat_encoder(const MuseGlimmerTokenizer& tok) {
    std::unique_ptr<armature::ChatTemplateRenderer> renderer;
    if (Status st = armature::ChatTemplateRenderer::create(armature::families::kMuseGlimmer,
                                                           tok.armature_tokenizer(), &renderer);
        !st.ok()) {
        return nullptr;
    }
    return std::make_unique<::magneto::detail::ArmatureChatEncoder>(tok.armature_tokenizer(),
                                                                    std::move(renderer),
                                                                    /*default_starts_in_reasoning=*/false);
}

std::unique_ptr<StreamDeltaParser> make_muse_glimmer_stream_parser(const MuseGlimmerTokenizer& tok,
                                                                   bool starts_in_reasoning) {
    return armature::StreamDeltaParser::create(tok.armature_tokenizer(), starts_in_reasoning);
}

Status MuseGlimmerTokenizer::finish(std::unique_ptr<armature::Tokenizer> tok) {
    inner_ = std::move(tok);
    const armature::SpecialTokenIds& sp = inner_->special_ids();
    eos_ = sp.stop_ids;
    const bool has_eos = std::find(eos_.begin(), eos_.end(), kContractEosId) != eos_.end();
    const bool has_eot = std::find(eos_.begin(), eos_.end(), kContractEotId) != eos_.end();
    if (eos_.size() != 2 || !has_eos || !has_eot) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "muse_glimmer tokenizer: stop_ids must be exactly {200001, 200008}");
    }
    std::unique_ptr<armature::ChatTemplateRenderer> renderer;
    if (Status st = armature::ChatTemplateRenderer::create(armature::families::kMuseGlimmer, *inner_, &renderer);
        !st.ok()) {
        return st;
    }
    auto encoder = std::make_unique<::magneto::detail::ArmatureChatEncoder>(*inner_,
                                                                            std::move(renderer),
                                                                            /*default_starts_in_reasoning=*/false);
    renderer_ = &encoder->renderer();
    chat_ = std::move(encoder);
    return Status::Ok();
}

Status MuseGlimmerTokenizer::load(const std::string& dir,
                                  std::unique_ptr<MuseGlimmerTokenizer>* out,
                                  bool require_canonical_vocab) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tokenizer: null out");
    std::unique_ptr<armature::Tokenizer> inner;
    Status st = require_canonical_vocab
                    ? armature::Tokenizer::load({std::string(armature::tokenizers::kHfBpeMuseGlimmer), dir}, &inner)
                    : armature::load_muse_glimmer_tokenizer(dir, &inner, /*require_canonical_vocab=*/false);
    if (!st.ok()) return st;
    std::unique_ptr<MuseGlimmerTokenizer> t(new MuseGlimmerTokenizer());
    if (Status fst = t->finish(std::move(inner)); !fst.ok()) return fst;
    *out = std::move(t);
    return Status::Ok();
}

Status MuseGlimmerTokenizer::from_memory(std::string_view tokenizer_json,
                                         std::unique_ptr<MuseGlimmerTokenizer>* out,
                                         bool require_canonical_vocab) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tokenizer: null out");
    std::error_code ec;
    std::filesystem::path tmpl = std::filesystem::temp_directory_path(ec) / "magneto-muse-glimmer-tok-XXXXXX";
    if (ec) return io_err("no temp directory: " + ec.message());
    std::string tmpl_s = tmpl.string();
    if (::mkdtemp(tmpl_s.data()) == nullptr) return io_err("mkdtemp failed");
    TempDirGuard guard{std::filesystem::path(tmpl_s)};
    if (!write_file_checked(guard.dir / "tokenizer.json", tokenizer_json)) {
        return io_err("cannot write fixture file under " + guard.dir.string());
    }
    return load(guard.dir.string(), out, require_canonical_vocab);
}

uint32_t MuseGlimmerTokenizer::vocab_size() const noexcept { return inner_->vocab_size_real(); }

int32_t MuseGlimmerTokenizer::pad_token_id() const noexcept { return inner_->pad_token_id(); }

Status MuseGlimmerTokenizer::encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const {
    return inner_->encode(text, allow_special, out_ids);
}

std::string MuseGlimmerTokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    return inner_->decode(ids.data(), ids.size(), skip_special);
}

std::string MuseGlimmerTokenizer::token_piece(int32_t token_id) const { return inner_->token_piece(token_id); }

int32_t MuseGlimmerTokenizer::special_id(std::string_view content) const noexcept {
    const std::optional<int32_t> id = inner_->special_token_id(content);
    return id.has_value() ? *id : -1;
}

bool MuseGlimmerTokenizer::is_special(int32_t id) const noexcept {
    const auto* fv = dynamic_cast<const armature::detail::VocabFastView*>(inner_.get());
    return fv ? fv->is_special_token(id) : false;
}

uint32_t MuseGlimmerTokenizer::num_bpe_tokens() const noexcept {
    const auto* fv = dynamic_cast<const armature::detail::VocabFastView*>(inner_.get());
    return fv ? fv->num_bpe_tokens() : 0u;
}

} // namespace magneto::muse_glimmer
