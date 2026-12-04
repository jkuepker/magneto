#include "qwen4/qwen4_tokenizer.hpp"

#include "qwen4/constants.hpp"

// Header-only Unicode class table shared with core (no link dependency).
#include "../../../core/tokenizer/unicode_tables.hpp"

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <fstream>
#include <sstream>

namespace magneto::qwen4 {

namespace {

using detail::kCatLetter;
using detail::kCatLowerMark;
using detail::kCatNumber;
using detail::kCatSpace;
using detail::kCatUpperMark;

Status fmt_err(const std::string& m) { return Status::Err(ErrorCode::FormatError, "qwen4 tokenizer: " + m); }

struct Cp {
    uint32_t cp;
    uint32_t len;
};

// Decodes one code point at `s[i]`. Invalid / truncated bytes decode as U+FFFD with len 1.
Cp utf8_at(std::string_view s, size_t i) {
    const uint8_t b0 = uint8_t(s[i]);
    if (b0 < 0x80) return {b0, 1};
    uint32_t n = 0, cp = 0;
    if ((b0 & 0xE0) == 0xC0) { n = 2; cp = b0 & 0x1F; }
    else if ((b0 & 0xF0) == 0xE0) { n = 3; cp = b0 & 0x0F; }
    else if ((b0 & 0xF8) == 0xF0) { n = 4; cp = b0 & 0x07; }
    else return {0xFFFD, 1};
    if (i + n > s.size()) return {0xFFFD, 1};
    for (uint32_t k = 1; k < n; ++k) {
        const uint8_t b = uint8_t(s[i + k]);
        if ((b & 0xC0) != 0x80) return {0xFFFD, 1};
        cp = (cp << 6) | (b & 0x3F);
    }
    return {cp, n};
}

inline uint8_t cat(uint32_t cp) { return detail::unicode_category(cp); }
inline bool is_lm(uint32_t cp) { return (cat(cp) & (kCatUpperMark | kCatLowerMark)) != 0; } // [\p{L}\p{M}]
inline bool is_n(uint32_t cp) { return (cat(cp) & kCatNumber) != 0; }
inline bool is_s(uint32_t cp) { return (cat(cp) & kCatSpace) != 0; }
inline bool is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }

// Contraction alternative `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at s[i] (== '\''); returns match length or 0.
size_t contraction_len(std::string_view s, size_t i) {
    auto lc = [&](size_t k) -> char {
        if (k >= s.size()) return 0;
        char c = s[k];
        return (c >= 'A' && c <= 'Z') ? char(c + 32) : c;
    };
    if (lc(i) != '\'') return 0;
    const char a = lc(i + 1), b = lc(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') {
        // Alternation order: 's|'t|'re|'ve|'m|'ll|'d — single-letter forms never conflict with the 2-letter ones.
        return 2;
    }
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

} // namespace

std::vector<std::string_view> qwen4_pretokenize(std::string_view s) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < s.size()) {
        const Cp c0 = utf8_at(s, i);
        // 1. contractions
        if (size_t n = contraction_len(s, i)) { out.push_back(s.substr(i, n)); i += n; continue; }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        {
            size_t j = i;
            bool   ok = false;
            const bool c0_prefix = !is_nl(c0.cp) && !(cat(c0.cp) & kCatLetter) && !is_n(c0.cp);
            if (c0_prefix) {
                size_t k = i + c0.len;
                if (k < s.size() && is_lm(utf8_at(s, k).cp)) { j = k; ok = true; }
            }
            if (!ok && is_lm(c0.cp)) { j = i; ok = true; } // backtrack: no optional prefix
            if (ok) {
                while (j < s.size()) {
                    const Cp c = utf8_at(s, j);
                    if (!is_lm(c.cp)) break;
                    j += c.len;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
        }
        // 3. \p{N}  (single digit)
        if (is_n(c0.cp)) { out.push_back(s.substr(i, c0.len)); i += c0.len; continue; }
        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t k = i;
            if (s[k] == ' ') ++k;
            size_t j = k;
            while (j < s.size()) {
                const Cp c = utf8_at(s, j);
                if (is_s(c.cp) || is_lm(c.cp) || is_n(c.cp)) break;
                j += c.len;
            }
            if (j > k) {
                while (j < s.size() && (s[j] == '\r' || s[j] == '\n')) ++j;
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
        }
        // Remaining alternatives start with whitespace: [i, ws_end) is the maximal \s run.
        size_t ws_end = i;
        size_t last_nl_end = 0; // end offset (exclusive) of the last newline char inside the run
        while (ws_end < s.size()) {
            const Cp c = utf8_at(s, ws_end);
            if (!is_s(c.cp)) break;
            ws_end += c.len;
            if (is_nl(c.cp)) last_nl_end = ws_end;
        }
        if (ws_end == i) { // cannot happen for valid classes; consume one code point defensively
            out.push_back(s.substr(i, c0.len));
            i += c0.len;
            continue;
        }
        // 5. \s*[\r\n]+  -> greedy \s* backtracks to the last newline in the run
        if (last_nl_end != 0) { out.push_back(s.substr(i, last_nl_end - i)); i = last_nl_end; continue; }
        // 6. \s+(?!\S): whole run at end of text, else drop the final whitespace char (needs >= 2 chars)
        if (ws_end == s.size()) { out.push_back(s.substr(i)); i = ws_end; continue; }
        {
            size_t prev = i, cur = i; // `prev` = start of last char in run
            while (cur < ws_end) { prev = cur; cur += utf8_at(s, cur).len; }
            if (prev > i) { out.push_back(s.substr(i, prev - i)); i = prev; continue; }
        }
        // 7. \s+
        out.push_back(s.substr(i, ws_end - i));
        i = ws_end;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------
namespace {

bool b64_decode(std::string_view in, std::string* out) {
    static int8_t T[256];
    static bool   init = [] {
        for (int i = 0; i < 256; ++i) T[i] = -1;
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[uint8_t(a[i])] = int8_t(i);
        return true;
    }();
    (void)init;
    out->clear();
    uint32_t acc = 0;
    int      bits = 0;
    for (char ch : in) {
        if (ch == '=') break;
        const int8_t v = T[uint8_t(ch)];
        if (v < 0) return false;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) { bits -= 8; out->push_back(char((acc >> bits) & 0xFF)); }
    }
    return true;
}

} // namespace

Status Qwen4Tokenizer::from_memory(std::string_view tiktoken_model, std::string_view cfg_json,
                                   std::unique_ptr<Qwen4Tokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tokenizer: null out");
    std::unique_ptr<Qwen4Tokenizer> t(new Qwen4Tokenizer());

    // tiktoken.model: "<base64 bytes> <rank>" per line.
    size_t pos = 0;
    int32_t max_rank = -1;
    std::vector<std::pair<int32_t, std::string>> entries;
    while (pos < tiktoken_model.size()) {
        size_t eol = tiktoken_model.find('\n', pos);
        if (eol == std::string_view::npos) eol = tiktoken_model.size();
        std::string_view line = tiktoken_model.substr(pos, eol - pos);
        pos = eol + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string_view::npos) return fmt_err("malformed tiktoken line");
        std::string bytes;
        if (!b64_decode(line.substr(0, sp), &bytes)) return fmt_err("bad base64 in tiktoken line");
        int32_t rank = 0;
        const auto rs = line.substr(sp + 1);
        if (std::from_chars(rs.data(), rs.data() + rs.size(), rank).ec != std::errc()) return fmt_err("bad rank");
        if (rank < 0 || uint32_t(rank) >= kVocabBase) return fmt_err("base rank out of range (>= 248044)");
        max_rank = std::max(max_rank, rank);
        entries.emplace_back(rank, std::move(bytes));
    }
    t->id_to_bytes_.assign(size_t(max_rank + 1), std::string());
    for (auto& [rank, bytes] : entries) {
        t->ranks_.emplace(bytes, rank);
        t->id_to_bytes_[size_t(rank)] = std::move(bytes);
    }

    // Specials from tokenizer_config.json `added_tokens_decoder`; reserved ids filled to 248319.
    {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        std::string padded(cfg_json);
        if (auto e = parser.parse(padded).get(root)) return fmt_err(std::string("tokenizer_config.json: ") + simdjson::error_message(e));
        simdjson::dom::object atd;
        if (root["added_tokens_decoder"].get(atd) != simdjson::SUCCESS) return fmt_err("missing added_tokens_decoder");
        for (auto kv : atd) {
            int32_t id = 0;
            std::string_view k = kv.key;
            if (std::from_chars(k.data(), k.data() + k.size(), id).ec != std::errc()) return fmt_err("bad added token id");
            if (id < int32_t(kVocabBase) || id >= int32_t(kVocabReal)) return fmt_err("added token id outside 248044..248319");
            std::string_view content;
            if (kv.value["content"].get(content) != simdjson::SUCCESS) return fmt_err("added token without content");
            t->specials_by_id_[id] = std::string(content);
        }
        for (int32_t id = int32_t(kVocabBase); id < int32_t(kVocabReal); ++id) {
            if (!t->specials_by_id_.count(id)) t->specials_by_id_[id] = "<|reserved_token_" + std::to_string(id) + "|>";
        }
        for (auto& [id, txt] : t->specials_by_id_) {
            t->specials_by_text_[txt] = id;
            t->special_list_.push_back(txt);
        }
        std::sort(t->special_list_.begin(), t->special_list_.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size() || (a.size() == b.size() && a < b); });
    }
    t->vocab_size_ = kVocabReal;
    *out = std::move(t);
    return Status::Ok();
}

Status Qwen4Tokenizer::load(const std::string& dir, std::unique_ptr<Qwen4Tokenizer>* out) {
    auto slurp = [](const std::string& p, std::string* s) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        *s = ss.str();
        return true;
    };
    std::string tk, cfg;
    if (!slurp(dir + "/tiktoken.model", &tk)) return Status::Err(ErrorCode::IoError, "qwen4 tokenizer: cannot read " + dir + "/tiktoken.model");
    if (!slurp(dir + "/tokenizer_config.json", &cfg)) return Status::Err(ErrorCode::IoError, "qwen4 tokenizer: cannot read " + dir + "/tokenizer_config.json");
    return from_memory(tk, cfg, out);
}

int32_t Qwen4Tokenizer::special_id(std::string_view content) const noexcept {
    auto it = specials_by_text_.find(std::string(content));
    return it == specials_by_text_.end() ? -1 : it->second;
}

void Qwen4Tokenizer::bpe_piece(std::string_view piece, std::vector<int32_t>* out) const {
    if (piece.empty()) return;
    // tiktoken fast path: whole pre-token is a single rank.
    if (auto it = ranks_.find(std::string(piece)); it != ranks_.end()) { out->push_back(it->second); return; }
    // Byte-pair merge: `bounds` are part start offsets (+ final end).
    std::vector<size_t> bounds;
    for (size_t i = 0; i <= piece.size(); ++i) bounds.push_back(i);
    auto rank_of = [&](size_t a, size_t b) -> int32_t { // parts [a, b) by bound index
        auto it = ranks_.find(std::string(piece.substr(bounds[a], bounds[b] - bounds[a])));
        return it == ranks_.end() ? INT32_MAX : it->second;
    };
    while (bounds.size() > 2) {
        int32_t best = INT32_MAX;
        size_t  bi = 0;
        for (size_t i = 0; i + 2 < bounds.size(); ++i) {
            const int32_t r = rank_of(i, i + 2);
            if (r < best) { best = r; bi = i; }
        }
        if (best == INT32_MAX) break;
        bounds.erase(bounds.begin() + long(bi) + 1);
    }
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        auto it = ranks_.find(std::string(piece.substr(bounds[i], bounds[i + 1] - bounds[i])));
        if (it != ranks_.end()) out->push_back(it->second); // single bytes are always ranked in a valid vocab
    }
}

void Qwen4Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>* out) const {
    for (std::string_view p : qwen4_pretokenize(text)) bpe_piece(p, out);
}

Status Qwen4Tokenizer::encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const {
    if (out_ids == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 tokenizer: null out_ids");
    out_ids->clear();
    if (!allow_special) { encode_ordinary(text, out_ids); return Status::Ok(); }
    size_t start = 0, i = 0;
    while (i < text.size()) {
        if (text[i] == '<') {
            const std::string* hit = nullptr;
            for (const auto& sp : special_list_) { // longest first
                if (text.compare(i, sp.size(), sp) == 0) { hit = &sp; break; }
            }
            if (hit != nullptr) {
                encode_ordinary(text.substr(start, i - start), out_ids);
                out_ids->push_back(specials_by_text_.at(*hit));
                i += hit->size();
                start = i;
                continue;
            }
        }
        ++i;
    }
    encode_ordinary(text.substr(start), out_ids);
    return Status::Ok();
}

std::string Qwen4Tokenizer::token_piece(int32_t id) const {
    if (id >= 0 && size_t(id) < id_to_bytes_.size()) return id_to_bytes_[size_t(id)];
    if (auto it = specials_by_id_.find(id); it != specials_by_id_.end()) return it->second;
    return {};
}

std::string Qwen4Tokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    std::string s;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        s += token_piece(id);
    }
    return s;
}

std::unique_ptr<Qwen4StreamParser> make_qwen4_stream_parser(const Qwen4Tokenizer& tok, bool start_in_reasoning) {
    return std::make_unique<Qwen4StreamParser>(tok, start_in_reasoning);
}

} // namespace magneto::qwen4
