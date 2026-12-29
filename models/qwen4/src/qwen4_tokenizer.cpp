// models/qwen4/src/qwen4_tokenizer.cpp — Qwen4 tiktoken tokenizer as a thin `ITokenizer` adapter over
// `armature::load_qwen4_tokenizer` (canonical `tiktoken.model` + `tokenizer_config.json` backend).

#include "qwen4/qwen4_tokenizer.hpp"

#include "qwen4/constants.hpp"

#include "../../../core/tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <unistd.h>

namespace armature::bpe {
// Defined in armature_tokenizer (Qwen4 pretokenizer boundary helper).
size_t qwen4_next_pretoken_end(std::string_view text, size_t pos) noexcept;
} // namespace armature::bpe

namespace magneto::qwen4 {

namespace {

constexpr uint32_t kBaseRanks = 248044; // Canonical tiktoken base-rank count (specials follow, 276 of them).

std::string b64_encode(std::string_view in) {
    static const char* kA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= in.size(); i += 3) {
        const uint32_t v = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8) | uint8_t(in[i + 2]);
        out += kA[v >> 18]; out += kA[(v >> 12) & 63]; out += kA[(v >> 6) & 63]; out += kA[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = uint32_t(uint8_t(in[i])) << 16;
        out += kA[v >> 18]; out += kA[(v >> 12) & 63]; out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8);
        out += kA[v >> 18]; out += kA[(v >> 12) & 63]; out += kA[(v >> 6) & 63]; out += '=';
    }
    return out;
}

Status io_err(const std::string& m) { return Status::Err(ErrorCode::IoError, "qwen4 tokenizer: " + m); }

bool write_file(const std::filesystem::path& p, std::string_view data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(data.data(), std::streamsize(data.size()));
    return bool(f);
}

} // namespace

std::vector<std::string_view> qwen4_pretokenize(std::string_view s) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t e = armature::bpe::qwen4_next_pretoken_end(s, i);
        out.push_back(s.substr(i, e - i));
        i = e;
    }
    return out;
}

Status Qwen4Tokenizer::finish(std::unique_ptr<armature::Tokenizer> tok) {
    inner_ = std::move(tok);
    const armature::SpecialTokenIds& sp = inner_->special_ids();
    eos_ = sp.stop_ids;
    if (eos_.empty() && sp.eos >= 0) eos_.push_back(sp.eos);
    return Status::Ok();
}

Status Qwen4Tokenizer::load(const std::string& dir, std::unique_ptr<Qwen4Tokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tokenizer: null out");
    std::unique_ptr<armature::Tokenizer> inner;
    if (Status st = armature::load_qwen4_tokenizer(armature::tokenizers::kTiktokenQwen4, dir, &inner); !st.ok()) {
        return st;
    }
    std::unique_ptr<Qwen4Tokenizer> t(new Qwen4Tokenizer());
    if (Status st = t->finish(std::move(inner)); !st.ok()) return st;
    *out = std::move(t);
    return Status::Ok();
}

Status Qwen4Tokenizer::from_memory(std::string_view tiktoken_model, std::string_view cfg_json,
                                   std::unique_ptr<Qwen4Tokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tokenizer: null out");

    // armature loads from files and requires the canonical dense 0..248043 base ranks. Materialize the fixture in a
    // private temp directory and pad any missing base rank with a placeholder token that starts with 0xFF (never
    // valid UTF-8), so it can neither merge into nor decode as ordinary text.
    std::vector<uint8_t> have(kBaseRanks, 0);
    {
        size_t pos = 0;
        while (pos < tiktoken_model.size()) {
            size_t eol = tiktoken_model.find('\n', pos);
            if (eol == std::string_view::npos) eol = tiktoken_model.size();
            std::string_view line = tiktoken_model.substr(pos, eol - pos);
            pos = eol + 1;
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            const size_t sp = line.rfind(' ');
            if (sp == std::string_view::npos || sp + 1 >= line.size()) continue;
            uint64_t rank = 0;
            bool     ok   = true;
            for (char c : line.substr(sp + 1)) {
                if (c < '0' || c > '9' || rank > kBaseRanks) { ok = false; break; }
                rank = rank * 10 + uint64_t(c - '0');
            }
            if (ok && rank < kBaseRanks) have[size_t(rank)] = 1;
        }
    }
    std::string model(tiktoken_model);
    if (!model.empty() && model.back() != '\n') model.push_back('\n');
    for (uint32_t r = 0; r < kBaseRanks; ++r) {
        if (have[r]) continue;
        const char raw[4] = {char(0xFF), char((r >> 16) & 0xFF), char((r >> 8) & 0xFF), char(r & 0xFF)};
        model += b64_encode(std::string_view(raw, 4));
        model += ' ';
        model += std::to_string(r);
        model += '\n';
    }

    std::error_code ec;
    std::filesystem::path tmpl = std::filesystem::temp_directory_path(ec) / "magneto-qwen4-tok-XXXXXX";
    if (ec) return io_err("no temp directory: " + ec.message());
    std::string tmpl_s = tmpl.string();
    if (::mkdtemp(tmpl_s.data()) == nullptr) return io_err("mkdtemp failed");
    const std::filesystem::path dir(tmpl_s);
    Status st = Status::Ok();
    if (!write_file(dir / "tiktoken.model", model) || !write_file(dir / "tokenizer_config.json", cfg_json)) {
        st = io_err("cannot write fixture files under " + dir.string());
    } else {
        st = load(dir.string(), out);
    }
    std::filesystem::remove_all(dir, ec);
    return st;
}

Status Qwen4Tokenizer::encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const {
    return inner_->encode(text, allow_special, out_ids);
}

std::string Qwen4Tokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    return inner_->decode(ids.data(), ids.size(), skip_special);
}

std::string Qwen4Tokenizer::token_piece(int32_t token_id) const { return inner_->token_piece(token_id); }

uint32_t Qwen4Tokenizer::num_bpe_tokens() const noexcept {
    const auto* fv = dynamic_cast<const armature::detail::VocabFastView*>(inner_.get());
    return fv ? fv->num_bpe_tokens() : 0u;
}

bool Qwen4Tokenizer::is_special(int32_t id) const noexcept {
    const auto* fv = dynamic_cast<const armature::detail::VocabFastView*>(inner_.get());
    return fv ? fv->is_special_token(id) : false;
}

int32_t Qwen4Tokenizer::special_id(std::string_view content) const noexcept {
    const std::optional<int32_t> id = inner_->special_token_id(content);
    return id.has_value() ? *id : -1;
}

std::unique_ptr<Qwen4StreamParser> make_qwen4_stream_parser(const Qwen4Tokenizer& tok, bool start_in_reasoning) {
    return std::make_unique<Qwen4StreamParser>(tok, start_in_reasoning);
}

} // namespace magneto::qwen4
