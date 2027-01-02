#pragma once

// models/nemochonk/src/nemochonk_kv_admission.hpp — KV-page headroom rules for NemoChonkEngine (pure C++20). Admission
// is gated on the pages in-flight prompts still need, and every slot reserves its rows BEFORE it joins a forward, so a
// slot that runs out of pages fails alone instead of failing the whole batch.

#include "nemochonk_state.hpp"

#include <cstdint>

namespace magneto::nemochonk {

inline uint32_t nc_pages_for(uint64_t tokens, uint32_t page_tokens) noexcept {
    return page_tokens == 0u ? 0u : uint32_t((tokens + page_tokens - 1u) / page_tokens);
}

// Pages an admitted, still-prefilling prompt has yet to allocate (`+ 1` = its first decode row).
inline uint32_t nc_pages_owed(uint32_t prompt_len, uint32_t seq_len, uint32_t page_tokens) noexcept {
    const uint32_t need = nc_pages_for(uint64_t(prompt_len) + 1u, page_tokens);
    const uint32_t have = nc_pages_for(seq_len, page_tokens);
    return need > have ? need - have : 0u;
}

// May the queue head be admitted now? With nothing in flight it always is: waiting could not free anything, and a
// prompt that cannot fit then fails on its own.
inline bool nc_admit_fits(uint32_t active, uint64_t free_pages, uint64_t owed_pages, uint32_t prompt_len,
                          uint32_t max_tokens, uint32_t page_tokens) noexcept {
    if (active == 0u || max_tokens == 0u) return true;
    return owed_pages + nc_pages_for(uint64_t(prompt_len) + 1u, page_tokens) <= free_pages;
}

// Reserves pages for `rows` rows after `len`, degrading to a single row (drafts dropped) when only that fits. Returns
// the rows granted; 0 = this slot cannot advance and `*why` says why.
inline uint32_t nc_reserve_rows(NemoChonkStatePool& pool, uint32_t slot, uint32_t len, uint32_t rows, Status* why) {
    Status st = pool.ensure_capacity(slot, len + rows);
    if (st.ok()) return rows;
    if (rows > 1u) {
        st = pool.ensure_capacity(slot, len + 1u);
        if (st.ok()) return 1u;
    }
    if (why != nullptr) *why = st;
    return 0u;
}

} // namespace magneto::nemochonk
