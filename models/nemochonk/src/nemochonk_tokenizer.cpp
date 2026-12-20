// models/nemochonk/src/nemochonk_tokenizer.cpp — Tekken pre-tokenizer + byte-level BPE (tiktoken semantics),
// special-token handling and `TekkenTokenizer::from_parts`.
//
// The tekken.json reader (`TekkenTokenizer::from_json` / `load`) lives in config.cpp so that simdjson is confined
// to a single translation unit of this module; everything here is plain C++20.

#include "nemochonk/nemochonk_tokenizer.hpp"

#include "nemochonk/constants.hpp"

// Header-only Unicode class table shared with core (no link dependency).
#include "../../../core/tokenizer/unicode_tables.hpp"

#include <algorithm>
#include <climits>
#include <utility>

namespace magneto::nemochonk {

namespace {

using detail::kCatLetter;
using detail::kCatLowerMark;
using detail::kCatNumber;
using detail::kCatSpace;
using detail::kCatUpperMark;

Status fmt_err(const std::string& m) { return Status::Err(ErrorCode::FormatError, "tekken tokenizer: " + m); }

struct Cp {
    uint32_t cp;
    uint32_t len;
};

// Decodes one code point at `s[i]`. Invalid / truncated sequences decode as U+FFFD with len 1.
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

// End offset of the pre-token starting at `pos` (> pos for pos < s.size()). Branches of `kTekkenPattern`:
//   1. [^\r\n\p{L}\p{N}]? U* L+      U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], L = [\p{Ll}\p{Lm}\p{Lo}\p{M}]
//   2. [^\r\n\p{L}\p{N}]? U+ L*
//   3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}   (digit groups aligned from the right)
//   4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
// No contraction alternative.
size_t next_pretoken_end(std::string_view s, size_t pos) {
    const size_t n = s.size();
    if (pos >= n) return pos;
    const Cp      c0     = utf8_at(s, pos);
    const uint8_t cat0   = cat(c0.cp);
    const bool    prefix = c0.cp != '\r' && c0.cp != '\n' && (cat0 & (kCatLetter | kCatNumber)) == 0;

    // Branch 1 body (U* L+) at `p`; 0 = no match.
    auto body1 = [&](size_t p) -> size_t {
        if (p >= n) return 0;
        size_t cur = p, last_l_end = 0;
        while (cur < n) {
            const Cp      c  = utf8_at(s, cur);
            const uint8_t ct = cat(c.cp);
            if ((ct & kCatUpperMark) == 0) break;
            cur += c.len;
            if ((ct & kCatLowerMark) != 0) last_l_end = cur;
        }
        const size_t u_end = cur;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatLowerMark) == 0) break;
            cur += c.len;
        }
        if (cur > u_end) return cur;
        return last_l_end; // backtrack U* to its last char that is also in L (or fail with 0)
    };
    if (prefix) {
        if (size_t e = body1(pos + c0.len); e > 0) return e;
    }
    if (size_t e = body1(pos); e > 0) return e;

    // Branch 2 body (U+ L*) at `p`.
    auto body2 = [&](size_t p) -> size_t {
        if (p >= n) return 0;
        size_t cur = p;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatUpperMark) == 0) break;
            cur += c.len;
        }
        if (cur == p) return 0;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatLowerMark) == 0) break;
            cur += c.len;
        }
        return cur;
    };
    if (prefix) {
        if (size_t e = body2(pos + c0.len); e > 0) return e;
    }
    if (size_t e = body2(pos); e > 0) return e;

    // Branch 3: `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` — the greedy 3/2/1 alternatives keep the first k digits
    // such that the rest of the maximal digit run is a multiple of 3, i.e. k = run % 3 (or 3). It always
    // matches for a run >= 1, so the `\p{N}{1,2}` fallback is never reached.
    if ((cat0 & kCatNumber) != 0) {
        size_t   ends[3] = {pos + c0.len, 0, 0};
        uint64_t run     = 1;
        size_t   cur     = pos + c0.len;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatNumber) == 0) break;
            cur += c.len;
            if (run < 3) ends[run] = cur;
            ++run;
        }
        const uint64_t k = (run % 3 == 0) ? 3 : run % 3;
        return ends[k - 1];
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        const size_t p   = (c0.cp == ' ') ? pos + 1 : pos;
        size_t       cur = p;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & (kCatSpace | kCatLetter | kCatNumber)) != 0) break;
            cur += c.len;
        }
        if (cur > p) {
            while (cur < n && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
            return cur;
        }
    }

    // Branches 5..7 start with whitespace: [pos, ws_end) is the maximal \s run.
    size_t ws_end = pos, last_nl_end = 0, last_start = pos;
    while (ws_end < n) {
        const Cp c = utf8_at(s, ws_end);
        if ((cat(c.cp) & kCatSpace) == 0) break;
        last_start = ws_end;
        ws_end += c.len;
        if (c.cp == '\r' || c.cp == '\n') last_nl_end = ws_end;
    }
    if (ws_end == pos) return pos + c0.len; // unreachable for valid classes; consume one code point
    if (last_nl_end != 0) return last_nl_end; // 5: greedy \s* backtracks to the last newline of the run
    if (ws_end == n) return ws_end;           // 6: run reaches end of text
    if (last_start > pos) return last_start;  // 6: leave the final whitespace char for the next token
    return ws_end;                            // 7
}

std::string special_filler(uint32_t id) { return "<SPECIAL_" + std::to_string(id) + ">"; }

} // namespace

std::vector<std::string_view> tekken_pretokenize(std::string_view text) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < text.size()) {
        const size_t e = next_pretoken_end(text, i);
        out.push_back(text.substr(i, e - i));
        i = e;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------
Status TekkenTokenizer::from_parts(TekkenModelParts parts, std::unique_ptr<TekkenTokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out");
    if (!parts.pattern.empty() && parts.pattern != kTekkenPattern) {
        return fmt_err("unsupported pre-tokenizer pattern '" + parts.pattern + "' (expected '" +
                       std::string(kTekkenPattern) + "')");
    }
    const uint32_t ns = parts.num_special_tokens;
    if (ns == 0) return fmt_err("num_special_tokens must be > 0");
    if (parts.special_tokens.size() > ns) return fmt_err("more special tokens than num_special_tokens");
    const uint32_t vs = parts.vocab_size != 0 ? parts.vocab_size : ns + uint32_t(parts.bpe_tokens.size());
    if (vs <= ns) return fmt_err("vocab_size must exceed num_special_tokens");
    if (uint64_t(vs - ns) > parts.bpe_tokens.size()) {
        return fmt_err("vocab_size " + std::to_string(vs) + " needs " + std::to_string(vs - ns) + " BPE ranks, have " +
                       std::to_string(parts.bpe_tokens.size()));
    }
    parts.bpe_tokens.resize(vs - ns); // mistral_common truncates the BPE vocab to vocab_size - num_special

    std::unique_ptr<TekkenTokenizer> t(new TekkenTokenizer());
    t->num_special_ = ns;
    t->vocab_size_  = vs;
    t->version_     = std::move(parts.version);

    t->ranks_.reserve(parts.bpe_tokens.size());
    for (size_t r = 0; r < parts.bpe_tokens.size(); ++r) {
        if (parts.bpe_tokens[r].empty()) return fmt_err("empty token bytes at rank " + std::to_string(r));
        if (!t->ranks_.emplace(parts.bpe_tokens[r], int32_t(r)).second)
            return fmt_err("duplicate token bytes at rank " + std::to_string(r));
    }
    t->id_to_bytes_ = std::move(parts.bpe_tokens);

    t->specials_ = std::move(parts.special_tokens);
    for (uint32_t id = 0; id < ns; ++id) {
        if (id >= t->specials_.size()) t->specials_.push_back(special_filler(id));
        else if (t->specials_[id].empty()) t->specials_[id] = special_filler(id);
    }
    for (uint32_t id = 0; id < ns; ++id) {
        if (!t->special_by_text_.emplace(t->specials_[id], int32_t(id)).second)
            return fmt_err("duplicate special token '" + t->specials_[id] + "'");
        t->specials_by_first_byte_[uint8_t(t->specials_[id][0])].push_back(int32_t(id));
    }
    for (auto& v : t->specials_by_first_byte_) {
        std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
            const std::string& x = t->specials_[size_t(a)];
            const std::string& y = t->specials_[size_t(b)];
            return x.size() > y.size() || (x.size() == y.size() && x < y);
        });
    }

    // Fixed tekken v15 control ids. <unk>/<s>/</s>/[INST]/[/INST] are mandatory; the rest are checked whenever
    // the special range covers their id (so a vocab with fewer specials cannot silently shift them).
    const std::pair<int32_t, const char*> fixed[] = {
        {kTokUnk, "<unk>"},           {kTokBos, "<s>"},
        {kTokEos, "</s>"},            {kTokInst, "[INST]"},
        {kTokInstEnd, "[/INST]"},     {kTokAvailableTools, "[AVAILABLE_TOOLS]"},
        {kTokAvailableToolsEnd, "[/AVAILABLE_TOOLS]"}, {kTokToolResults, "[TOOL_RESULTS]"},
        {kTokToolResultsEnd, "[/TOOL_RESULTS]"},       {kTokToolCalls, "[TOOL_CALLS]"},
        {kTokImg, "[IMG]"},           {kTokPad, "<pad>"},
        {kTokSystemPrompt, "[SYSTEM_PROMPT]"},         {kTokSystemPromptEnd, "[/SYSTEM_PROMPT]"}};
    for (const auto& [id, s] : fixed) {
        const bool mandatory = id <= kTokInstEnd;
        if (uint32_t(id) >= ns) {
            if (mandatory) return fmt_err(std::string("num_special_tokens too small for '") + s + "'");
            continue;
        }
        if (t->specials_[size_t(id)] != s)
            return fmt_err(std::string("special id ") + std::to_string(id) + " must be '" + s + "', got '" +
                           t->specials_[size_t(id)] + "'");
    }

    TekkenSpecialIds& ids = t->ids_;
    ids.unk                 = t->special_id("<unk>");
    ids.bos                 = t->special_id("<s>");
    ids.eos                 = t->special_id("</s>");
    ids.pad                 = t->special_id("<pad>");
    ids.inst                = t->special_id("[INST]");
    ids.inst_end            = t->special_id("[/INST]");
    ids.think               = t->special_id("[THINK]");
    ids.think_end           = t->special_id("[/THINK]");
    ids.tool_calls          = t->special_id("[TOOL_CALLS]");
    ids.args                = t->special_id("[ARGS]");
    ids.call_id             = t->special_id("[CALL_ID]");
    ids.system_prompt       = t->special_id("[SYSTEM_PROMPT]");
    ids.system_prompt_end   = t->special_id("[/SYSTEM_PROMPT]");
    ids.available_tools     = t->special_id("[AVAILABLE_TOOLS]");
    ids.available_tools_end = t->special_id("[/AVAILABLE_TOOLS]");
    ids.tool_results        = t->special_id("[TOOL_RESULTS]");
    ids.tool_results_end    = t->special_id("[/TOOL_RESULTS]");
    t->eos_[0] = ids.eos;
    t->pad_    = ids.pad >= 0 ? ids.pad : ids.eos; // vocabularies without <pad> pad with </s>

    *out = std::move(t);
    return Status::Ok();
}

int32_t TekkenTokenizer::special_id(std::string_view token_str) const noexcept {
    auto it = special_by_text_.find(std::string(token_str));
    return it == special_by_text_.end() ? -1 : it->second;
}

int32_t TekkenTokenizer::rank_of(std::string_view bytes) const {
    auto it = ranks_.find(std::string(bytes));
    return it == ranks_.end() ? INT32_MAX : it->second;
}

// tiktoken `byte_pair_encode`: repeatedly merge the adjacent pair whose concatenation has the lowest rank
// (leftmost on ties) until no adjacent pair is in the vocab.
void TekkenTokenizer::bpe_piece(std::string_view piece, std::vector<int32_t>* out) const {
    if (piece.empty()) return;
    const int32_t off = int32_t(num_special_);
    if (const int32_t r = rank_of(piece); r != INT32_MAX) { out->push_back(r + off); return; }
    std::vector<size_t> bounds(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) bounds[i] = i;
    while (bounds.size() > 2) {
        int32_t best = INT32_MAX;
        size_t  bi   = 0;
        for (size_t i = 0; i + 2 < bounds.size(); ++i) {
            const int32_t r = rank_of(piece.substr(bounds[i], bounds[i + 2] - bounds[i]));
            if (r < best) { best = r; bi = i; }
        }
        if (best == INT32_MAX) break;
        bounds.erase(bounds.begin() + long(bi) + 1);
    }
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const int32_t r = rank_of(piece.substr(bounds[i], bounds[i + 1] - bounds[i]));
        // Every single byte is ranked in a valid tekken vocab; an unranked byte (malformed vocab) maps to <unk>.
        out->push_back(r == INT32_MAX ? (ids_.unk >= 0 ? ids_.unk : 0) : r + off);
    }
}

void TekkenTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>* out) const {
    size_t i = 0;
    while (i < text.size()) {
        const size_t e = next_pretoken_end(text, i);
        bpe_piece(text.substr(i, e - i), out);
        i = e;
    }
}

Status TekkenTokenizer::encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const {
    if (out_ids == nullptr) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out_ids");
    out_ids->clear();
    if (!allow_special) { encode_ordinary(text, out_ids); return Status::Ok(); }
    size_t start = 0, i = 0;
    while (i < text.size()) {
        int32_t hit = -1;
        for (int32_t id : specials_by_first_byte_[uint8_t(text[i])]) { // longest first
            const std::string& sp = specials_[size_t(id)];
            if (text.compare(i, sp.size(), sp) == 0) { hit = id; break; }
        }
        if (hit >= 0) {
            encode_ordinary(text.substr(start, i - start), out_ids);
            out_ids->push_back(hit);
            i += specials_[size_t(hit)].size();
            start = i;
            continue;
        }
        ++i;
    }
    encode_ordinary(text.substr(start), out_ids);
    return Status::Ok();
}

std::string TekkenTokenizer::token_piece(int32_t id) const {
    if (id < 0) return {};
    if (uint32_t(id) < num_special_) return specials_[size_t(id)];
    const size_t r = size_t(id) - num_special_;
    return r < id_to_bytes_.size() ? id_to_bytes_[r] : std::string();
}

std::string TekkenTokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    std::string s;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        s += token_piece(id);
    }
    return s;
}

std::unique_ptr<TekkenStreamParser> make_tekken_stream_parser(const TekkenTokenizer& tok, bool start_in_reasoning) {
    return std::make_unique<TekkenStreamParser>(tok, start_in_reasoning);
}

} // namespace magneto::nemochonk
