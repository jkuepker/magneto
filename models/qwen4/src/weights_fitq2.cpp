// models/qwen4/src/weights_fitq2.cpp — TP=1/2 streaming FITQ 2.0 loader for Qwen4.
//
// Pure C++20 (no HIP headers). See `qwen4/weights_fitq2.hpp` for `input_major` slicing invariants.
// Stages:
//   1. `fitq2_slice` / `fitq2_geom_from_record`: pure byte-range planning (`input_major` `[K/16, N/16, W]`,
//      FP32 `s_row` = 4 B/row on `packed`/`plain8`, FP16 `scale` = 2 B/row on `int8row`).
//   2. `build_qwen4_fitq2_plan`: classifies every tensor in `fitq_manifest.json`, dry-runs TP slicing for
//      every rank, skips `model.visual.*` / `mtp.*` / `MTP.*` cleanly, and fails on any mismatch.
//   3. `load_qwen4_fitq2_weights`: per-rank streaming `pread -> PinnedPool (double-buffered halves) ->
//      upload_async` into ~2 GiB 256 B-aligned VRAM slabs, followed by `POSIX_FADV_DONTNEED` on shards.

#include "qwen4/weights_fitq2.hpp"

#include "fitq2_launchers.hpp" // kernels::Fitq2ExpertDesc

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace magneto::qwen4 {

namespace {

constexpr uint64_t         kTargetSlabBytes = 2ULL << 30;
const std::string          kLm              = "model.language_model.";
constexpr std::string_view kVisualPrefix    = "model.visual.";
constexpr std::string_view kVisionTowerPfx  = "vision_tower.";

Status   err(ErrorCode c, std::string m) { return Status::Err(c, std::move(m)); }
uint64_t cdiv(uint64_t a, uint64_t b) { return (a + b - 1u) / b; }
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }
bool     starts_with(const std::string& s, std::string_view p) { return s.compare(0, p.size(), p) == 0; }
bool     is_pow2(uint32_t v) { return v != 0u && (v & (v - 1u)) == 0u; }

bool is_visual_name(const std::string& n) {
    return starts_with(n, kVisualPrefix) || starts_with(n, kVisionTowerPfx);
}

bool is_mtp_name(const std::string& n) {
    return starts_with(n, "mtp.") || starts_with(n, "MTP.") || starts_with(n, "model.mtp.") ||
           starts_with(n, "language_model.mtp.") || starts_with(n, "model.language_model.mtp.");
}

} // namespace

// ==========================================================================================================
// Pure `input_major` slicing math
// ==========================================================================================================
Status fitq2_geom_from_record(const Fitq2TensorRecord& rec, FitqSliceGeom* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "fitq2 geom: null out");
    FitqSliceGeom g;
    g.kind = rec.kind;
    switch (rec.kind) {
        case FitqStorageKind::Packed:
        case FitqStorageKind::Plain8:
        case FitqStorageKind::Int8Row: {
            if (rec.shape.size() != 2 || rec.shape[0] == 0 || rec.shape[1] == 0) {
                return err(ErrorCode::FormatError, rec.name + ": expected a 2-D [N, K] shape");
            }
            g.rows = rec.shape[0];
            g.cols = rec.shape[1];
            if (rec.kind != FitqStorageKind::Int8Row) {
                g.rot_in  = rec.rot_in;
                g.rot_out = rec.rot_out;
            }
            if (rec.kind == FitqStorageKind::Packed) {
                const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
                if (sp == nullptr) return err(ErrorCode::FormatError, rec.name + ": unsupported FITQ 2.0 packed code");
                g.words_per_tile = sp->W;
            }
            break;
        }
        case FitqStorageKind::Exact: {
            const size_t eb = fitq_exact_dtype_size(rec.exact_dtype);
            if (eb == 0) return err(ErrorCode::FormatError, rec.name + ": unsupported exact dtype");
            g.elem_bytes = uint32_t(eb);
            g.rows       = rec.shape.empty() ? 1 : rec.shape[0];
            g.cols       = 1;
            for (size_t i = 1; i < rec.shape.size(); ++i) g.cols *= rec.shape[i];
            if (g.rows == 0 || g.cols == 0) return err(ErrorCode::FormatError, rec.name + ": empty exact tensor");
            break;
        }
        default:
            return err(ErrorCode::Unsupported, rec.name + ": storage kind is not a sliceable tensor (signs / packedrow)");
    }
    *out = g;
    return Status::Ok();
}

Status fitq2_slice(const FitqSliceGeom& geom, FitqSplit split, std::span<const FitqRowWindow> windows, uint32_t tp,
                   uint32_t rank, FitqSlice* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "fitq2_slice: null out");
    if (tp != 1 && tp != 2) return err(ErrorCode::Unsupported, "fitq2_slice: tp must be 1 or 2");
    if (rank >= tp) return err(ErrorCode::InvalidArgument, "fitq2_slice: rank >= tp");
    const FitqStorageKind kind = geom.kind;
    if (kind != FitqStorageKind::Packed && kind != FitqStorageKind::Plain8 && kind != FitqStorageKind::Int8Row &&
        kind != FitqStorageKind::Exact) {
        return err(ErrorCode::InvalidArgument, "fitq2_slice: unsupported storage kind");
    }
    const bool     packed  = kind == FitqStorageKind::Packed;
    const bool     exact   = kind == FitqStorageKind::Exact;
    const bool     rotk    = packed || kind == FitqStorageKind::Plain8;
    const uint32_t rot_in  = rotk ? geom.rot_in : 1u;
    const uint32_t rot_out = rotk ? geom.rot_out : 1u;
    const uint64_t rows = geom.rows, cols = geom.cols;
    if (rows == 0 || cols == 0) return err(ErrorCode::InvalidArgument, "fitq2_slice: empty geometry");
    if (!is_pow2(rot_in) || !is_pow2(rot_out)) {
        return err(ErrorCode::InvalidArgument, "fitq2_slice: rot must be a power of two");
    }
    if (exact && geom.elem_bytes == 0) return err(ErrorCode::InvalidArgument, "fitq2_slice: exact elem_bytes == 0");
    const uint64_t W = geom.words_per_tile;
    if (packed) {
        if (W == 0) return err(ErrorCode::InvalidArgument, "fitq2_slice: packed words_per_tile == 0");
        if (rows % 16 || cols % 16) return err(ErrorCode::InvalidArgument, "fitq2_slice: packed shape not 16-aligned");
    }
    if (rot_in > 1 && cols % rot_in) return err(ErrorCode::InvalidArgument, "fitq2_slice: rot_in does not divide K");
    const uint64_t eb = exact ? geom.elem_bytes : 1u;
    // FITQ 2.0: `s_row` is unconditionally FP32 (4 B/row) for Packed & Plain8; `scale` is FP16 (2 B/row) for Int8Row.
    const uint64_t srow_eb = (kind == FitqStorageKind::Int8Row) ? 2u : 4u;

    if (tp == 1 && split == FitqSplit::Cols) split = FitqSplit::Replicate;

    FitqSlice s;
    auto push = [](std::vector<FitqStridedCopy>& v, uint64_t off, uint64_t run, uint64_t runs = 1,
                   uint64_t stride = 0) {
        if (run != 0 && runs != 0) v.push_back(FitqStridedCopy{off, run, runs, stride ? stride : run});
    };
    // In `input_major` `[K/16, N/16, W]`, one K-tile slab spans all `N / 16` output tiles.
    const uint64_t tile_bytes     = packed ? W * 4u : 0u;
    const uint64_t tile_col_bytes = packed ? (rows / 16u) * tile_bytes : 0u;

    switch (split) {
        case FitqSplit::Replicate: {
            s.rows = rows;
            s.cols = cols;
            const uint64_t pb = exact ? rows * cols * eb : packed ? (cols / 16u) * tile_col_bytes : rows * cols;
            push(s.payload, 0, pb);
            if (!exact) push(s.s_row, 0, rows * srow_eb);
            if (rot_out > 1) push(s.out_signs, 0, 4u * cdiv(rows, 32u));
            if (rot_in > 1) push(s.sign_in, 0, 4u * cdiv(cols, 32u));
            break;
        }
        case FitqSplit::Rows: {
            FitqRowWindow                  whole{0, rows};
            std::span<const FitqRowWindow> ws = windows.empty() ? std::span<const FitqRowWindow>(&whole, 1) : windows;
            struct RankSpan {
                uint64_t r0 = 0;
                uint64_t n  = 0;
            };
            std::vector<RankSpan> rank_spans;
            rank_spans.reserve(ws.size());
            for (const FitqRowWindow& w : ws) {
                if (w.rows == 0) return err(ErrorCode::InvalidArgument, "fitq2_slice: empty row window");
                if (w.first > rows || w.rows > rows - w.first) {
                    return err(ErrorCode::InvalidArgument, "fitq2_slice: row window out of range");
                }
                if (w.rows % tp) return err(ErrorCode::InvalidArgument, "fitq2_slice: row window not divisible by tp");
                const uint64_t n = w.rows / tp, r0 = w.first + uint64_t(rank) * n;
                if (packed && (w.first % 16 || n % 16)) {
                    return err(ErrorCode::InvalidArgument, "fitq2_slice: packed row window not 16-aligned (first=" +
                                                               std::to_string(w.first) + ", local rows=" +
                                                               std::to_string(n) + ")");
                }
                if (rot_out > 1) {
                    const bool tail = (r0 + n == rows);
                    if (n % rot_out || r0 % 32 || s.rows % 32 || (n % 32 && !tail)) {
                        return err(ErrorCode::InvalidArgument,
                                   "fitq2_slice: row window breaks rot_out/out_signs alignment (rot_out=" +
                                       std::to_string(rot_out) + ", first=" + std::to_string(w.first) +
                                       ", local rows=" + std::to_string(n) + ")");
                    }
                }
                if (!packed) {
                    if (exact) push(s.payload, r0 * cols * eb, n * cols * eb);
                    else push(s.payload, r0 * cols, n * cols);
                }
                if (!exact) push(s.s_row, r0 * srow_eb, n * srow_eb);
                if (rot_out > 1) push(s.out_signs, (r0 / 32u) * 4u, 4u * cdiv(n, 32u));
                if (!rank_spans.empty() && rank_spans.back().r0 + rank_spans.back().n == r0) {
                    rank_spans.back().n += n;
                } else {
                    rank_spans.push_back(RankSpan{r0, n});
                }
                s.rows += n;
            }
            if (packed) {
                const uint64_t k_tiles = cols / 16u;
                if (rank_spans.size() == 1u) {
                    const RankSpan& sp = rank_spans[0];
                    if (sp.r0 == 0 && sp.n == rows) {
                        // Full matrix (e.g. tp == 1 with contiguous windows): single contiguous run.
                        push(s.payload, 0, k_tiles * tile_col_bytes);
                    } else {
                        push(s.payload, (sp.r0 / 16u) * tile_bytes, (sp.n / 16u) * tile_bytes, k_tiles, tile_col_bytes);
                    }
                } else {
                    // Multi-window Rows on `input_major`: outer loop over `k_tile` preserves `[K/16, N_local/16, W]`.
                    s.payload.reserve(k_tiles * rank_spans.size());
                    for (uint64_t kt = 0; kt < k_tiles; ++kt) {
                        const uint64_t k_base = kt * tile_col_bytes;
                        for (const RankSpan& sp : rank_spans) {
                            push(s.payload, k_base + (sp.r0 / 16u) * tile_bytes, (sp.n / 16u) * tile_bytes);
                        }
                    }
                }
            }
            s.cols = cols;
            if (rot_in > 1) push(s.sign_in, 0, 4u * cdiv(cols, 32u));
            break;
        }
        case FitqSplit::Cols: {
            if (kind == FitqStorageKind::Int8Row) {
                return err(ErrorCode::Unsupported, "fitq2_slice: int8row cannot be column-split");
            }
            if (cols % tp) return err(ErrorCode::InvalidArgument, "fitq2_slice: K not divisible by tp");
            const uint64_t Kl = cols / tp, col0 = uint64_t(rank) * Kl;
            if (packed && Kl % 16) return err(ErrorCode::InvalidArgument, "fitq2_slice: packed K_local not 16-aligned");
            if (rot_in > 1 && (Kl % rot_in || col0 % rot_in || Kl % 32 || col0 % 32)) {
                return err(ErrorCode::InvalidArgument,
                           "fitq2_slice: K shard breaks rot_in/sign_in alignment (rot_in=" + std::to_string(rot_in) +
                               ", K_local=" + std::to_string(Kl) + ")");
            }
            s.rows = rows;
            s.cols = Kl;
            if (exact) {
                push(s.payload, col0 * eb, Kl * eb, rows, cols * eb);
            } else if (packed) {
                // `input_major` `[K/16, N/16, W]`: K-slice `[col0, col0 + Kl)` is ONE contiguous run!
                push(s.payload, (col0 / 16u) * tile_col_bytes, (Kl / 16u) * tile_col_bytes);
            } else {
                push(s.payload, col0, Kl, rows, cols);
            }
            if (!exact) push(s.s_row, 0, rows * srow_eb);
            if (rot_out > 1) push(s.out_signs, 0, 4u * cdiv(rows, 32u));
            if (rot_in > 1) push(s.sign_in, (col0 / 32u) * 4u, (Kl / 32u) * 4u);
            break;
        }
    }
    *out = std::move(s);
    return Status::Ok();
}

// ==========================================================================================================
// Plan
// ==========================================================================================================
namespace {

struct Builder2 {
    const Qwen4Config&              cfg;
    const Fitq2Checkpoint&          ckpt;
    uint32_t                        tp;
    Qwen4Fitq2LoadPlan&             plan;
    std::unordered_set<std::string> claimed;
    std::vector<std::string>        missing;
    std::vector<std::string>        bad;
    using Shape = std::vector<uint64_t>;

    static std::string shape_str(const Shape& s) {
        std::string r = "[";
        for (uint64_t d : s) r += std::to_string(d) + ",";
        return r + "]";
    }

    void claim_signs(const Fitq2TensorRecord& r) {
        if ((r.kind == FitqStorageKind::Packed || r.kind == FitqStorageKind::Plain8) && r.has_sign_in) {
            const Fitq2TensorRecord* s = ckpt.find_tensor(r.sign_in);
            if (s == nullptr || s->kind != FitqStorageKind::Signs) {
                bad.push_back(r.name + ": sign_in '" + r.sign_in + "' is not a signs record");
            } else if (claimed.insert(r.sign_in).second) {
                ++plan.signs_claimed;
            }
        }
    }

    void dry_slice(const Fitq2TensorRecord& r, FitqSplit split, const std::vector<FitqRowWindow>& w) {
        FitqSliceGeom g;
        if (auto s = fitq2_geom_from_record(r, &g); !s.ok()) {
            bad.push_back(s.message);
            return;
        }
        // Native TP invariance on block-128 A8: if Cols-split quantized matrix has `b_a8 <= K`, verify `b_a8 | K/tp`.
        if (tp > 1u && split == FitqSplit::Cols &&
            (r.kind == FitqStorageKind::Packed || r.kind == FitqStorageKind::Plain8) && cfg.fitq2_a8_block_size > 0u) {
            const uint32_t b_a8 = fitq2_effective_a8_block(uint32_t(g.cols), cfg.fitq2_a8_block_size);
            if (b_a8 > 0u && (g.cols / tp) % b_a8 != 0u) {
                bad.push_back(r.name + ": Cols K_local=" + std::to_string(g.cols / tp) +
                              " not divisible by a8_block_size=" + std::to_string(b_a8));
                return;
            }
        }
        for (uint32_t rk = 0; rk < tp; ++rk) {
            FitqSlice sl;
            if (auto s = fitq2_slice(g, split, w, tp, rk, &sl); !s.ok()) {
                bad.push_back(r.name + ": " + s.message);
                return;
            }
        }
    }

    const Fitq2TensorRecord* want(const std::string& name, FitqSplit split, FitqExactDType dt, const Shape& shape,
                                  std::vector<FitqRowWindow> windows = {}) {
        const Fitq2TensorRecord* r = ckpt.find_tensor(name);
        if (r == nullptr) {
            missing.push_back(name);
            return nullptr;
        }
        if (!claimed.insert(name).second) {
            bad.push_back("claimed twice: " + name);
            return nullptr;
        }
        Qwen4FitqPlanEntry e;
        e.name = name;
        if (r->kind == FitqStorageKind::Exact) {
            e.role = Qwen4FitqRole::Exact;
            if (dt != FitqExactDType::Unknown && r->exact_dtype != dt) {
                bad.push_back(name + ": exact dtype " + r->exact_dtype_raw + " unexpected");
            }
        } else if (r->kind == FitqStorageKind::Plain8 || r->kind == FitqStorageKind::Packed) {
            e.role = Qwen4FitqRole::Linear;
        } else {
            bad.push_back(name + ": storage kind '" + r->kind_raw + "' not allowed here (want exact/plain8/packed)");
            return r;
        }
        if (!shape.empty() && r->shape != shape) {
            bad.push_back(name + ": shape " + shape_str(r->shape) + " expected " + shape_str(shape));
        }
        if (split == FitqSplit::Cols && r->shape.size() != 2) bad.push_back(name + ": column split needs a 2-D tensor");
        e.split   = split;
        e.windows = windows;
        dry_slice(*r, split, windows);
        claim_signs(*r);
        plan.entries.push_back(std::move(e));
        return r;
    }

    void host_prefix(const std::string& prefix) {
        bool any = false;
        for (const auto& [n, r] : ckpt.tensors()) {
            (void)r;
            if (!starts_with(n, prefix) || claimed.count(n)) continue;
            any = true;
            claimed.insert(n);
            plan.host_ple_tensors.push_back(n);
        }
        if (!any) missing.push_back(prefix + "*");
    }

    void hyper(const std::string& p, bool inject) {
        const uint64_t C  = uint64_t(cfg.hc_count) * cfg.hidden_size;
        const uint64_t R  = cfg.hc_lowrank;
        const auto     BF = FitqExactDType::BF16;
        const auto     AN = FitqExactDType::Unknown;
        want(p + "hc_norm.weight", FitqSplit::Replicate, AN, {C});
        want(p + "input_mix_weight_down.weight", FitqSplit::Replicate, BF, {R, C});
        want(p + "input_mix_weight_up.weight", FitqSplit::Replicate, BF, {C, R});
        if (inject) want(p + "block_inject_weight.weight", FitqSplit::Replicate, AN, {cfg.hc_count, C});
    }

    void experts(const std::string& base) {
        const uint64_t                   H = cfg.hidden_size, I = cfg.moe_intermediate_size;
        const std::vector<FitqRowWindow> gw = {{0, I}, {I, I}};
        const std::vector<FitqRowWindow> none;

        Qwen4Fitq2MoePlan mp;
        mp.layer_base = base;
        const std::string e0 = base + "mlp.experts.0";

        // Auto-detect fused gate_up vs separate gate_proj + up_proj.
        for (const char* cand : {".gate_up", ".gate_up_proj.weight", ".gate_up_proj"}) {
            if (ckpt.find_tensor(e0 + cand) != nullptr) {
                mp.gate_up_suffix = cand;
                break;
            }
        }
        if (mp.gate_up_suffix.empty()) {
            const char* gcands[2] = {".gate_proj.weight", ".gate_proj"};
            const char* ucands[2] = {".up_proj.weight", ".up_proj"};
            for (int i = 0; i < 2; ++i) {
                if (ckpt.find_tensor(e0 + gcands[i]) != nullptr && ckpt.find_tensor(e0 + ucands[i]) != nullptr) {
                    mp.separate_gate_up = true;
                    mp.gate_suffix      = gcands[i];
                    mp.up_suffix        = ucands[i];
                    break;
                }
            }
            if (!mp.separate_gate_up) mp.gate_up_suffix = ".gate_up"; // report missing cleanly
        }
        for (const char* cand : {".down", ".down_proj.weight", ".down_proj"}) {
            if (ckpt.find_tensor(e0 + cand) != nullptr) {
                mp.down_suffix = cand;
                break;
            }
        }
        if (mp.down_suffix.empty()) mp.down_suffix = ".down";

        uint32_t rin[2] = {0, 0}, rout[2] = {0, 0};
        bool     have[2] = {false, false};

        for (uint32_t e = 0; e < cfg.num_experts; ++e) {
            const std::string ep = base + "mlp.experts." + std::to_string(e);
            if (!mp.separate_gate_up) {
                const std::string        name = ep + mp.gate_up_suffix;
                const Fitq2TensorRecord* r    = ckpt.find_tensor(name);
                if (r == nullptr) {
                    missing.push_back(name);
                } else if (!claimed.insert(name).second) {
                    bad.push_back("claimed twice: " + name);
                } else if (r->kind != FitqStorageKind::Packed) {
                    bad.push_back(name + ": routed expert must be a packed FITQ 2.0 record");
                } else if (r->shape != Shape{2 * I, H}) {
                    bad.push_back(name + ": shape " + shape_str(r->shape) + " expected " + shape_str({2 * I, H}));
                } else {
                    if (!have[0]) {
                        rin[0]  = r->rot_in;
                        rout[0] = r->rot_out;
                        have[0] = true;
                    } else if (r->rot_in != rin[0] || r->rot_out != rout[0]) {
                        bad.push_back(name + ": rot_in/rot_out differs from expert 0 of gate_up group");
                    }
                    dry_slice(*r, FitqSplit::Rows, gw);
                    claim_signs(*r);
                }
            } else {
                const std::string        gn = ep + mp.gate_suffix;
                const std::string        un = ep + mp.up_suffix;
                const Fitq2TensorRecord* gr = ckpt.find_tensor(gn);
                const Fitq2TensorRecord* ur = ckpt.find_tensor(un);
                if (gr == nullptr) missing.push_back(gn);
                if (ur == nullptr) missing.push_back(un);
                if (gr != nullptr && ur != nullptr) {
                    if (!claimed.insert(gn).second) bad.push_back("claimed twice: " + gn);
                    if (!claimed.insert(un).second) bad.push_back("claimed twice: " + un);
                    if (gr->kind != FitqStorageKind::Packed || ur->kind != FitqStorageKind::Packed) {
                        bad.push_back(gn + "/" + un + ": separate routed experts must be packed FITQ 2.0 records");
                    } else if (gr->shape != Shape{I, H} || ur->shape != Shape{I, H}) {
                        bad.push_back(gn + "/" + un + ": expected shape " + shape_str({I, H}));
                    } else if (gr->code != ur->code || gr->unit != ur->unit || gr->rot_in != ur->rot_in ||
                               gr->rot_out != ur->rot_out || gr->sign_in != ur->sign_in) {
                        bad.push_back(gn + "/" + un + ": separate gate_proj/up_proj must share code/unit/rot/sign_in");
                    } else {
                        if (!have[0]) {
                            rin[0]  = gr->rot_in;
                            rout[0] = gr->rot_out;
                            have[0] = true;
                        } else if (gr->rot_in != rin[0] || gr->rot_out != rout[0]) {
                            bad.push_back(gn + ": rot_in/rot_out differs from expert 0 of gate_up group");
                        }
                        dry_slice(*gr, FitqSplit::Rows, none);
                        dry_slice(*ur, FitqSplit::Rows, none);
                        claim_signs(*gr);
                        claim_signs(*ur);
                    }
                }
            }

            // down
            {
                const std::string        name = ep + mp.down_suffix;
                const Fitq2TensorRecord* r    = ckpt.find_tensor(name);
                if (r == nullptr) {
                    missing.push_back(name);
                } else if (!claimed.insert(name).second) {
                    bad.push_back("claimed twice: " + name);
                } else if (r->kind != FitqStorageKind::Packed) {
                    bad.push_back(name + ": routed expert must be a packed FITQ 2.0 record");
                } else if (r->shape != Shape{H, I}) {
                    bad.push_back(name + ": shape " + shape_str(r->shape) + " expected " + shape_str({H, I}));
                } else {
                    if (!have[1]) {
                        rin[1]  = r->rot_in;
                        rout[1] = r->rot_out;
                        have[1] = true;
                    } else if (r->rot_in != rin[1] || r->rot_out != rout[1]) {
                        bad.push_back(name + ": rot_in/rot_out differs from expert 0 of down group");
                    }
                    dry_slice(*r, FitqSplit::Cols, none);
                    claim_signs(*r);
                }
            }
        }
        plan.moe_layers.push_back(std::move(mp));
    }

    void layer(const std::string& base, bool full, bool ple) {
        const uint64_t H  = cfg.hidden_size;
        const auto     BF = FitqExactDType::BF16;
        const auto     AN = FitqExactDType::Unknown;
        hyper(base + "attn_hyper_connection.", true);
        hyper(base + "mlp_hyper_connection.", true);
        if (ple) {
            const uint64_t C = uint64_t(cfg.hc_count) * H;
            const uint64_t D = cfg.ple_embed_dim;
            host_prefix(base + "ple.ple_embedding.");
            want(base + "ple.key_proj.weight", FitqSplit::Replicate, BF, {C, D});
            want(base + "ple.value_proj.weight", FitqSplit::Replicate, BF, {H, D});
            want(base + "ple.conv1d.weight", FitqSplit::Replicate, AN, {C, 1, cfg.ple_conv_kernel_size});
            want(base + "ple.norm_key.weight", FitqSplit::Replicate, AN, {C});
            want(base + "ple.norm_query.weight", FitqSplit::Replicate, AN, {C});
            want(base + "ple.norm_conv.weight", FitqSplit::Replicate, AN, {C});
        }
        if (!full) {
            const uint64_t                   kd = cfg.linear_key_dim(), vd = cfg.linear_value_dim();
            const uint64_t                   nv  = cfg.linear_num_value_heads;
            const std::vector<FitqRowWindow> qkv = {{0, kd}, {kd, kd}, {2 * kd, vd}};
            want(base + "linear_attn.in_proj_qkv.weight", FitqSplit::Rows, BF, {2 * kd + vd, H}, qkv);
            want(base + "linear_attn.conv1d.weight", FitqSplit::Rows, AN, {2 * kd + vd, 1, cfg.linear_conv_kernel_dim},
                 qkv);
            want(base + "linear_attn.in_proj_z.weight", FitqSplit::Rows, BF, {vd, H});
            want(base + "linear_attn.in_proj_a.weight", FitqSplit::Rows, AN, {nv, H});
            want(base + "linear_attn.in_proj_b.weight", FitqSplit::Rows, AN, {nv, H});
            want(base + "linear_attn.A_log", FitqSplit::Rows, AN, {nv});
            want(base + "linear_attn.dt_bias", FitqSplit::Rows, AN, {nv});
            want(base + "linear_attn.norm.weight", FitqSplit::Replicate, AN, {cfg.linear_value_head_dim});
            want(base + "linear_attn.out_proj.weight", FitqSplit::Cols, BF, {H, vd});
        } else {
            const uint64_t qd  = uint64_t(cfg.num_attention_heads) * cfg.head_dim;
            const uint64_t kvd = uint64_t(cfg.num_key_value_heads) * cfg.head_dim;
            want(base + "self_attn.q_proj.weight", FitqSplit::Rows, BF, {2 * qd, H});
            want(base + "self_attn.k_proj.weight", FitqSplit::Rows, BF, {kvd, H});
            want(base + "self_attn.v_proj.weight", FitqSplit::Rows, BF, {kvd, H});
            want(base + "self_attn.o_proj.weight", FitqSplit::Cols, BF, {H, qd});
            want(base + "self_attn.q_norm.weight", FitqSplit::Replicate, AN, {cfg.head_dim});
            want(base + "self_attn.k_norm.weight", FitqSplit::Replicate, AN, {cfg.head_dim});
            if (cfg.indexer_n_heads > 0) {
                const uint64_t ihd = cfg.indexer_head_dim;
                want(base + "self_attn.indexer.index_qk_proj.weight", FitqSplit::Replicate, BF,
                     {(uint64_t(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * ihd, H});
                want(base + "self_attn.indexer.q_layernorm.weight", FitqSplit::Replicate, AN, {ihd});
                want(base + "self_attn.indexer.k_layernorm.weight", FitqSplit::Replicate, AN, {ihd});
            }
        }
        const uint64_t E = cfg.num_experts, Is = cfg.shared_expert_intermediate_size;
        want(base + "mlp.gate.weight", FitqSplit::Replicate, AN, {E, H});
        want(base + "mlp.shared_expert_gate.weight", FitqSplit::Replicate, AN, {1, H});
        want(base + "mlp.shared_expert.gate_proj.weight", FitqSplit::Rows, BF, {Is, H});
        want(base + "mlp.shared_expert.up_proj.weight", FitqSplit::Rows, BF, {Is, H});
        want(base + "mlp.shared_expert.down_proj.weight", FitqSplit::Cols, BF, {H, Is});
        experts(base);
    }
};

std::string join_some(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 8; ++i) s += (i ? ", " : "") + v[i];
    if (v.size() > 8) s += ", ... (" + std::to_string(v.size()) + " total)";
    return s;
}

} // namespace

Status build_qwen4_fitq2_plan(const Qwen4Config& cfg, const Fitq2Checkpoint& ckpt, uint32_t tp,
                              Qwen4Fitq2LoadPlan* out) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "qwen4 fitq2 loader: null plan");
    if (auto s = cfg.validate_tp(tp); !s.ok()) return s;
    if (cfg.layer_types.size() != cfg.num_hidden_layers) {
        return err(ErrorCode::InvalidArgument, "qwen4 fitq2 loader: layer_types/num_hidden_layers mismatch");
    }

    Qwen4Fitq2LoadPlan plan;
    plan.tp                 = tp;
    plan.checkpoint_tensors = ckpt.tensors().size();
    Builder2 b{cfg, ckpt, tp, plan, {}, {}, {}};

    const uint64_t H = cfg.hidden_size, V = cfg.vocab_size;
    // embed_tokens: `int8row [V, H]` (primary) or `exact BF16 [V, H]`, replicated.
    {
        const std::string        n = kLm + "embed_tokens.weight";
        const Fitq2TensorRecord* r = ckpt.find_tensor(n);
        if (r == nullptr) {
            b.missing.push_back(n);
        } else if (r->shape != Builder2::Shape{V, H}) {
            b.bad.push_back(n + ": shape " + Builder2::shape_str(r->shape) + " expected " +
                            Builder2::shape_str({V, H}));
        } else if (r->kind == FitqStorageKind::Int8Row) {
            b.claimed.insert(n);
            plan.entries.push_back(Qwen4FitqPlanEntry{n, Qwen4FitqRole::Int8Row, FitqSplit::Replicate, {}});
        } else if (r->kind == FitqStorageKind::Exact &&
                   (r->exact_dtype == FitqExactDType::BF16 || r->exact_dtype == FitqExactDType::F32)) {
            b.claimed.insert(n);
            plan.entries.push_back(Qwen4FitqPlanEntry{n, Qwen4FitqRole::Exact, FitqSplit::Replicate, {}});
        } else {
            b.bad.push_back(n + ": expected int8row or exact BF16/F32 (got " + r->kind_raw + ")");
        }
    }
    // lm_head: `packed` (any fq code, e.g. fq6), `plain8`, OR `exact` BF16, vocab-parallel (`Rows`); `rot_out == 1`.
    {
        const Fitq2TensorRecord* r = b.want("lm_head.weight", FitqSplit::Rows, FitqExactDType::Unknown, {V, H});
        if (r != nullptr && (r->kind == FitqStorageKind::Packed || r->kind == FitqStorageKind::Plain8) &&
            r->rot_out != 1u) {
            b.bad.push_back("lm_head.weight: expected rot_out == 1 (got " + std::to_string(r->rot_out) + ")");
        }
    }
    b.hyper(kLm + "hyper_connection_mixer.", false);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        b.layer(kLm + "layers." + std::to_string(l) + ".", cfg.layer_types[l] == Qwen4LayerType::FullAttention,
                cfg.is_ple_layer(l));
    }

    // Leftovers: cleanly skip visual (`model.visual.*` / `vision_tower.*`) and MTP (`mtp.*` / `MTP.*`) records
    // (claiming their signs so they aren't reported as unexpected), count unreferenced signs, reject anything else.
    for (const auto& [n, r] : ckpt.tensors()) {
        if (!b.claimed.count(n) && (is_visual_name(n) || is_mtp_name(n))) {
            b.claim_signs(r);
        }
    }
    std::vector<std::string> unclaimed;
    for (const auto& [n, r] : ckpt.tensors()) {
        if (b.claimed.count(n)) continue;
        if (is_visual_name(n)) {
            if (r.kind != FitqStorageKind::Signs) ++plan.visual_skipped;
            continue;
        }
        if (is_mtp_name(n)) {
            if (r.kind != FitqStorageKind::Signs) ++plan.mtp_skipped;
            continue;
        }
        if (r.kind == FitqStorageKind::Signs) ++plan.signs_unreferenced;
        else unclaimed.push_back(n);
    }
    if (!b.missing.empty() || !b.bad.empty() || !unclaimed.empty()) {
        std::string m = "qwen4 fitq2 loader: checkpoint does not match config";
        if (!b.missing.empty()) m += "; missing [" + join_some(b.missing) + "]";
        if (!b.bad.empty()) m += "; mismatched [" + join_some(b.bad) + "]";
        if (!unclaimed.empty()) m += "; unexpected [" + join_some(unclaimed) + "]";
        return err(ErrorCode::FormatError, m);
    }
    *out = std::move(plan);
    return Status::Ok();
}

// ==========================================================================================================
// Loader
// ==========================================================================================================
namespace {

Status pread_part_exact(const Fitq2Checkpoint& ckpt, const Fitq2PartRef& part, uint64_t rel_off, uint64_t len,
                        void* dst) {
    return ckpt.read_part_range(part, rel_off, len, dst);
}

Status host_read_part(const Fitq2Checkpoint& ckpt, const Fitq2PartRef& part,
                      const std::vector<FitqStridedCopy>& copies, uint8_t* dst) {
    for (const auto& c : copies) {
        for (uint64_t r = 0; r < c.runs; ++r) {
            if (auto s = pread_part_exact(ckpt, part, c.src_off + r * c.src_stride, c.run_bytes, dst); !s.ok()) {
                return s;
            }
            dst += c.run_bytes;
        }
    }
    return Status::Ok();
}

// Double-buffered `pread -> pinned staging -> upload_async` across sharded FITQ 2.0 files.
// Coalesces consecutive small `runs == 1` copies (such as multi-window `input_major` `Rows` slices on TP=2)
// into a single pinned chunk before DMA submission.
class Uploader2 {
public:
    Uploader2(const Fitq2Checkpoint& ckpt, HipStream& stream, const PinnedView& staging)
        : ckpt_(ckpt), stream_(stream), buf_(static_cast<uint8_t*>(staging.host_ptr)),
          half_((staging.size / 2u) & ~uint64_t(63)), staging_(staging) {}

    ~Uploader2() { (void)flush(); }
    Uploader2(const Uploader2&)            = delete;
    Uploader2& operator=(const Uploader2&) = delete;

    bool ok() const noexcept { return buf_ != nullptr && half_ >= 64u; }

    Status upload_host(const void* src, uint64_t n, const DeviceView& dst) {
        if (n == 0) return Status::Ok();
        if (!dst.valid() || dst.size < n) return err(ErrorCode::InvalidArgument, "FITQ2 upload_host: dst too small");
        const auto* p = static_cast<const uint8_t*>(src);
        for (uint64_t done = 0; done < n;) {
            const uint64_t c = std::min(half_, n - done);
            int            h = 0;
            if (auto s = acquire(&h); !s.ok()) return s;
            std::memcpy(half_ptr(h), p + done, size_t(c));
            if (auto s = submit(h, c, dst.slice(done, c)); !s.ok()) return s;
            done += c;
        }
        return Status::Ok();
    }

    Status upload_copies(const Fitq2PartRef& part, const std::vector<FitqStridedCopy>& copies, const DeviceView& dst) {
        uint64_t doff = 0;
        size_t   idx  = 0;
        while (idx < copies.size()) {
            const FitqStridedCopy& c     = copies[idx];
            const uint64_t         total = c.total_bytes();
            if (!dst.valid() || dst.size < doff + total) {
                return err(ErrorCode::InvalidArgument, "FITQ2 upload_copies: dst too small");
            }
            // Coalesce consecutive small contiguous runs into one pinned half -> one DMA.
            if (c.runs == 1u && total <= half_) {
                int h = 0;
                if (auto s = acquire(&h); !s.ok()) return s;
                uint8_t*       b     = half_ptr(h);
                const uint64_t dst0  = doff;
                uint64_t       used  = 0;
                while (idx < copies.size() && copies[idx].runs == 1u && copies[idx].run_bytes <= half_ - used) {
                    const uint64_t nb = copies[idx].run_bytes;
                    if (dst.size < doff + nb) {
                        return err(ErrorCode::InvalidArgument, "FITQ2 upload_copies: dst too small");
                    }
                    if (auto s = pread_part_exact(ckpt_, part, copies[idx].src_off, nb, b + used); !s.ok()) return s;
                    used += nb;
                    doff += nb;
                    ++idx;
                }
                if (auto s = submit(h, used, dst.slice(dst0, used)); !s.ok()) return s;
                continue;
            }
            if (c.runs == 1u || c.src_stride == c.run_bytes) {
                if (auto s = stream_contig(part, c.src_off, total, dst.slice(doff, total)); !s.ok()) return s;
            } else if (c.run_bytes > half_) {
                for (uint64_t r = 0; r < c.runs; ++r) {
                    if (auto s = stream_contig(part, c.src_off + r * c.src_stride, c.run_bytes,
                                               dst.slice(doff + r * c.run_bytes, c.run_bytes));
                        !s.ok()) {
                        return s;
                    }
                }
            } else {
                const uint64_t g_max = (half_ - c.run_bytes) / c.src_stride + 1u;
                for (uint64_t r0 = 0; r0 < c.runs;) {
                    const uint64_t g    = std::min(g_max, c.runs - r0);
                    const uint64_t span = (g - 1u) * c.src_stride + c.run_bytes;
                    int            h    = 0;
                    if (auto s = acquire(&h); !s.ok()) return s;
                    uint8_t* b = half_ptr(h);
                    if (auto s = pread_part_exact(ckpt_, part, c.src_off + r0 * c.src_stride, span, b); !s.ok()) {
                        return s;
                    }
                    for (uint64_t i = 1; i < g; ++i) {
                        std::memmove(b + i * c.run_bytes, b + i * c.src_stride, size_t(c.run_bytes));
                    }
                    if (auto s = submit(h, g * c.run_bytes, dst.slice(doff + r0 * c.run_bytes, g * c.run_bytes));
                        !s.ok()) {
                        return s;
                    }
                    r0 += g;
                }
            }
            doff += total;
            ++idx;
        }
        return Status::Ok();
    }

    Status flush() {
        if (pending_[0] || pending_[1]) {
            if (auto s = stream_.synchronize(); !s.ok()) return s;
            pending_[0] = pending_[1] = false;
        }
        return Status::Ok();
    }

private:
    uint8_t* half_ptr(int h) const noexcept { return buf_ + uint64_t(h) * half_; }
    Status   acquire(int* h) {
        *h    = next_;
        next_ ^= 1;
        if (pending_[*h]) return flush();
        return Status::Ok();
    }
    Status submit(int h, uint64_t bytes, const DeviceView& dst) {
        if (auto s = stream_.upload_async(staging_.slice(uint64_t(h) * half_, bytes), dst, bytes); !s.ok()) return s;
        pending_[h] = true;
        return Status::Ok();
    }
    Status stream_contig(const Fitq2PartRef& part, uint64_t rel_off, uint64_t n, const DeviceView& dst) {
        for (uint64_t done = 0; done < n;) {
            const uint64_t c = std::min(half_, n - done);
            int            h = 0;
            if (auto s = acquire(&h); !s.ok()) return s;
            if (auto s = pread_part_exact(ckpt_, part, rel_off + done, c, half_ptr(h)); !s.ok()) return s;
            if (auto s = submit(h, c, dst.slice(done, c)); !s.ok()) return s;
            done += c;
        }
        return Status::Ok();
    }

    const Fitq2Checkpoint& ckpt_;
    HipStream&             stream_;
    uint8_t*               buf_;
    uint64_t               half_;
    PinnedView             staging_;
    int                    next_       = 0;
    bool                   pending_[2] = {false, false};
};

class SlabPlanner2 {
public:
    struct Handle {
        size_t   slab   = 0;
        uint64_t offset = 0;
        uint64_t size   = 0;
    };
    Handle reserve(uint64_t n) {
        if (n == 0) return Handle{};
        const uint64_t a = align_up(n, kDeviceArenaAlign);
        if (cursor_ > 0 && cursor_ + a > kTargetSlabBytes) {
            sizes_.push_back(cursor_);
            cursor_ = 0;
        }
        Handle h{sizes_.size(), cursor_, n};
        cursor_ += a;
        return h;
    }
    Status allocate(HipDevice& dev, std::vector<DeviceBuffer>* slabs, uint64_t* total) {
        if (cursor_ > 0) {
            sizes_.push_back(cursor_);
            cursor_ = 0;
        }
        slabs->clear();
        slabs->resize(sizes_.size());
        *total = 0;
        for (size_t i = 0; i < sizes_.size(); ++i) {
            if (auto s = dev.alloc_device(sizes_[i], &(*slabs)[i]); !s.ok()) return s;
            *total += sizes_[i];
        }
        return Status::Ok();
    }
    static DeviceView resolve(const std::vector<DeviceBuffer>& slabs, const Handle& h) {
        if (h.size == 0 || h.slab >= slabs.size()) return DeviceView{};
        return slabs[h.slab].view(h.offset, h.size);
    }

private:
    std::vector<uint64_t> sizes_;
    uint64_t              cursor_ = 0;
};
using Handle2 = SlabPlanner2::Handle;

Status part_of2(const Fitq2TensorRecord& r, const char* name, Fitq2PartRef* out) {
    auto it = r.parts.find(name);
    if (it == r.parts.end()) return err(ErrorCode::FormatError, r.name + ": missing part '" + name + "'");
    *out = it->second;
    return Status::Ok();
}

Status check_bounds2(const Fitq2TensorRecord& r, const char* part, const Fitq2PartRef& sp,
                     const std::vector<FitqStridedCopy>& cs) {
    for (const auto& c : cs) {
        const uint64_t last = c.src_off + (c.runs - 1u) * c.src_stride + c.run_bytes;
        if (last > sp.nbytes) return err(ErrorCode::FormatError, r.name + ": slice exceeds part '" + part + "'");
    }
    return Status::Ok();
}

const char* payload_part2(FitqStorageKind k) {
    return k == FitqStorageKind::Packed ? "streams" : k == FitqStorageKind::Exact ? "data" : "u8";
}

struct LinRes2 {
    const Qwen4FitqPlanEntry* e                   = nullptr;
    const Fitq2TensorRecord*  rec                 = nullptr;
    FitqSlice                 sl;
    Handle2                   payload, s_row, sign_in, out_signs;
    bool                      skip_sign_in_upload = false;
};

struct SignInKey2 {
    std::string name;
    uint64_t    src_off = 0;
    uint64_t    bytes   = 0;
    bool        operator==(const SignInKey2&) const noexcept = default;
};

struct SignInKeyHash2 {
    size_t operator()(const SignInKey2& k) const noexcept {
        size_t h = std::hash<std::string>{}(k.name);
        h ^= std::hash<uint64_t>{}(k.src_off) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct MoeRes2 {
    std::string                           layer_base;
    bool                                  is_down          = false;
    bool                                  separate_gate_up = false;
    uint32_t                              E = 0, rows = 0, cols = 0, rot_in = 1, rot_out = 1, code_mask = 0;
    bool                                  shared = false;
    std::vector<const Fitq2TensorRecord*> recs;      // fused gate_up or down (or gate_proj when separate)
    std::vector<const Fitq2TensorRecord*> recs_up;   // up_proj when separate_gate_up
    std::vector<FitqSlice>                slices;
    std::vector<FitqSlice>                slices_up; // when separate_gate_up
    std::vector<kernels::Fitq2ExpertDesc> descs;
    std::vector<float>                    srow;      // FP32 [E, rows]
    std::vector<uint32_t>                 osigns, signin;
    uint32_t                              si_rows = 0, si_words = 0;
    Handle2                               slab, desc, s_row, out_signs, sign_in;
    bool                                  skip_sign_in_upload = false;
};

Status prep_moe2(const Fitq2Checkpoint& ckpt, const Qwen4Config& cfg, uint32_t tp, uint32_t rank,
                 const Qwen4Fitq2MoePlan& mp, bool is_down, SlabPlanner2& alloc,
                 std::unordered_map<SignInKey2, Handle2, SignInKeyHash2>& sign_in_dedup, MoeRes2* r) {
    const uint32_t                   E = cfg.num_experts, H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const std::vector<FitqRowWindow> gw = {{0, I}, {I, I}};
    const bool                       sep = !is_down && mp.separate_gate_up;

    r->layer_base       = mp.layer_base;
    r->is_down          = is_down;
    r->separate_gate_up = sep;
    r->E                = E;
    r->rows             = is_down ? H : 2u * (I / tp);
    r->cols             = is_down ? (I / tp) : H;
    r->recs.resize(E);
    r->slices.resize(E);
    r->descs.resize(E);
    if (sep) {
        r->recs_up.resize(E);
        r->slices_up.resize(E);
    }

    uint64_t slab_words = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const std::string        ep   = mp.layer_base + "mlp.experts." + std::to_string(e);
        const std::string        name = ep + (is_down ? mp.down_suffix : (sep ? mp.gate_suffix : mp.gate_up_suffix));
        const Fitq2TensorRecord* rec  = ckpt.find_tensor(name);
        if (rec == nullptr || rec->kind != FitqStorageKind::Packed) {
            return err(ErrorCode::FormatError, name + ": missing / not packed");
        }
        FitqSliceGeom g;
        if (auto s = fitq2_geom_from_record(*rec, &g); !s.ok()) return s;
        FitqSlice& sl = r->slices[e];
        if (auto s = fitq2_slice(g, is_down ? FitqSplit::Cols : FitqSplit::Rows,
                                 (is_down || sep) ? std::span<const FitqRowWindow>() : std::span<const FitqRowWindow>(gw),
                                 tp, rank, &sl);
            !s.ok()) {
            return err(s.code, name + ": " + s.message);
        }
        const uint32_t expect_rows = sep ? (I / tp) : r->rows;
        if (sl.rows != expect_rows || sl.cols != r->cols) {
            return err(ErrorCode::FormatError, name + ": local shape mismatch");
        }
        if (e == 0) {
            r->rot_in  = rec->rot_in;
            r->rot_out = rec->rot_out;
        } else if (rec->rot_in != r->rot_in || rec->rot_out != r->rot_out) {
            return err(ErrorCode::FormatError, name + ": rot differs across experts");
        }
        const uint32_t ct = uint32_t(rec->code);
        if (ct >= kFitq2NumCodeTypes) return err(ErrorCode::FormatError, name + ": unsupported FITQ 2.0 code type");

        Fitq2PartRef sp;
        if (auto s = part_of2(*rec, "streams", &sp); !s.ok()) return s;
        if (auto s = check_bounds2(*rec, "streams", sp, sl.payload); !s.ok()) return s;

        uint64_t payload_bytes = sl.payload_bytes();
        if (sep) {
            const std::string        un   = ep + mp.up_suffix;
            const Fitq2TensorRecord* urec = ckpt.find_tensor(un);
            if (urec == nullptr || urec->kind != FitqStorageKind::Packed) {
                return err(ErrorCode::FormatError, un + ": missing / not packed");
            }
            FitqSliceGeom ug;
            if (auto s = fitq2_geom_from_record(*urec, &ug); !s.ok()) return s;
            FitqSlice& usl = r->slices_up[e];
            if (auto s = fitq2_slice(ug, FitqSplit::Rows, std::span<const FitqRowWindow>(), tp, rank, &usl); !s.ok()) {
                return err(s.code, un + ": " + s.message);
            }
            Fitq2PartRef usp;
            if (auto s = part_of2(*urec, "streams", &usp); !s.ok()) return s;
            if (auto s = check_bounds2(*urec, "streams", usp, usl.payload); !s.ok()) return s;
            r->recs_up[e] = urec;
            payload_bytes += usl.payload_bytes();
        }

        slab_words                     = align_up(slab_words, 16u);
        r->descs[e].payload_offset_u32 = slab_words;
        r->descs[e].unit               = rec->unit;
        r->descs[e].code_type          = ct;
        r->code_mask |= 1u << ct;
        r->recs[e] = rec;
        slab_words += payload_bytes / 4u;
    }
    r->slab = alloc.reserve(slab_words * 4u);

    // Small per-expert tables (host): FP32 `s_row`, optional `out_signs`, optional `sign_in`.
    const uint32_t os_words = uint32_t(cdiv(r->rows, 32u));
    r->si_words             = uint32_t(cdiv(r->cols, 32u));
    r->srow.assign(size_t(E) * r->rows, 0.0f);
    if (r->rot_out > 1u) r->osigns.assign(size_t(E) * os_words, 0u);
    std::vector<uint32_t> all_si;
    if (r->rot_in > 1u) all_si.assign(size_t(E) * r->si_words, 0u);

    for (uint32_t e = 0; e < E; ++e) {
        const Fitq2TensorRecord& rec = *r->recs[e];
        const FitqSlice&         sl  = r->slices[e];
        Fitq2PartRef             sp;
        if (!sep) {
            if (sl.s_row_bytes() != 4ull * r->rows) {
                return err(ErrorCode::FormatError, rec.name + ": FP32 s_row slice size mismatch");
            }
            if (auto s = part_of2(rec, "s_row", &sp); !s.ok()) return s;
            if (auto s = check_bounds2(rec, "s_row", sp, sl.s_row); !s.ok()) return s;
            if (auto s = host_read_part(ckpt, sp, sl.s_row,
                                        reinterpret_cast<uint8_t*>(r->srow.data() + size_t(e) * r->rows));
                !s.ok()) {
                return s;
            }
            if (r->rot_out > 1u) {
                if (sl.out_signs_bytes() != 4ull * os_words) {
                    return err(ErrorCode::FormatError, rec.name + ": out_signs slice size mismatch");
                }
                if (auto s = part_of2(rec, "out_signs", &sp); !s.ok()) return s;
                if (auto s = check_bounds2(rec, "out_signs", sp, sl.out_signs); !s.ok()) return s;
                if (auto s = host_read_part(ckpt, sp, sl.out_signs,
                                            reinterpret_cast<uint8_t*>(r->osigns.data() + size_t(e) * os_words));
                    !s.ok()) {
                    return s;
                }
            }
        } else {
            const uint32_t           half_rows = r->rows / 2u;
            const Fitq2TensorRecord& urec      = *r->recs_up[e];
            const FitqSlice&         usl       = r->slices_up[e];
            if (sl.s_row_bytes() != 4ull * half_rows || usl.s_row_bytes() != 4ull * half_rows) {
                return err(ErrorCode::FormatError, rec.name + ": separate gate/up FP32 s_row size mismatch");
            }
            if (auto s = part_of2(rec, "s_row", &sp); !s.ok()) return s;
            if (auto s = host_read_part(ckpt, sp, sl.s_row,
                                        reinterpret_cast<uint8_t*>(r->srow.data() + size_t(e) * r->rows));
                !s.ok()) {
                return s;
            }
            if (auto s = part_of2(urec, "s_row", &sp); !s.ok()) return s;
            if (auto s = host_read_part(ckpt, sp, usl.s_row,
                                        reinterpret_cast<uint8_t*>(r->srow.data() + size_t(e) * r->rows + half_rows));
                !s.ok()) {
                return s;
            }
            if (r->rot_out > 1u) {
                const uint32_t half_os = uint32_t(cdiv(half_rows, 32u));
                if ((half_rows & 31u) != 0u || sl.out_signs_bytes() != 4ull * half_os ||
                    usl.out_signs_bytes() != 4ull * half_os) {
                    return err(ErrorCode::FormatError, rec.name + ": separate gate/up out_signs alignment mismatch");
                }
                if (auto s = part_of2(rec, "out_signs", &sp); !s.ok()) return s;
                if (auto s = host_read_part(ckpt, sp, sl.out_signs,
                                            reinterpret_cast<uint8_t*>(r->osigns.data() + size_t(e) * os_words));
                    !s.ok()) {
                    return s;
                }
                if (auto s = part_of2(urec, "out_signs", &sp); !s.ok()) return s;
                if (auto s = host_read_part(ckpt, sp, usl.out_signs,
                                            reinterpret_cast<uint8_t*>(r->osigns.data() + size_t(e) * os_words +
                                                                       half_os));
                    !s.ok()) {
                    return s;
                }
            }
        }
        if (r->rot_in > 1u) {
            const Fitq2TensorRecord* sr = ckpt.find_tensor(rec.sign_in);
            if (sr == nullptr) return err(ErrorCode::FormatError, rec.name + ": sign_in record vanished");
            if (sl.sign_in_bytes() != 4ull * r->si_words) {
                return err(ErrorCode::FormatError, rec.name + ": sign_in slice size mismatch");
            }
            if (auto s = part_of2(*sr, "bits", &sp); !s.ok()) return s;
            if (auto s = check_bounds2(*sr, "bits", sp, sl.sign_in); !s.ok()) return s;
            if (auto s = host_read_part(ckpt, sp, sl.sign_in,
                                        reinterpret_cast<uint8_t*>(all_si.data() + size_t(e) * r->si_words));
                !s.ok()) {
                return s;
            }
        }
    }

    r->si_rows = 0;
    if (r->rot_in > 1u) {
        r->shared = false;
        if (!is_down) {
            r->shared = true;
            for (uint32_t e = 1; e < E && r->shared; ++e) {
                r->shared = std::memcmp(all_si.data(), all_si.data() + size_t(e) * r->si_words,
                                        size_t(r->si_words) * 4u) == 0;
            }
        }
        r->si_rows = r->shared ? 1u : E;
        r->signin.assign(all_si.begin(), all_si.begin() + std::ptrdiff_t(size_t(r->si_rows) * r->si_words));
    }

    r->desc  = alloc.reserve(uint64_t(E) * sizeof(kernels::Fitq2ExpertDesc));
    r->s_row = alloc.reserve(uint64_t(E) * r->rows * 4u); // FP32 s_row!
    if (r->rot_out > 1u) r->out_signs = alloc.reserve(uint64_t(E) * os_words * 4u);
    if (r->rot_in > 1u) {
        bool deduped = false;
        if (r->shared && !r->recs.empty() && r->recs[0] != nullptr && r->recs[0]->has_sign_in &&
            !r->recs[0]->sign_in.empty() && r->slices[0].sign_in.size() == 1u &&
            (r->slices[0].sign_in[0].runs == 1u ||
             r->slices[0].sign_in[0].src_stride == r->slices[0].sign_in[0].run_bytes)) {
            const SignInKey2 key{r->recs[0]->sign_in, r->slices[0].sign_in[0].src_off,
                                 r->slices[0].sign_in[0].total_bytes()};
            auto [it, inserted] = sign_in_dedup.emplace(key, Handle2{});
            if (inserted) {
                it->second = alloc.reserve(uint64_t(r->si_rows) * r->si_words * 4u);
            } else {
                r->skip_sign_in_upload = true;
            }
            r->sign_in = it->second;
            deduped    = true;
        }
        if (!deduped) {
            r->sign_in = alloc.reserve(uint64_t(r->si_rows) * r->si_words * 4u);
        }
    }
    return Status::Ok();
}

Status load_rank2(const Qwen4Config& cfg, const Fitq2Checkpoint& ckpt, const Qwen4Fitq2LoadPlan& plan, uint32_t rank,
                  const Qwen4RankTarget& tgt, Qwen4Fitq2DeviceWeights* out, uint64_t* n_loaded, uint64_t* vram_bytes) {
    if (auto s = tgt.device->set_current(); !s.ok()) return s;
    const uint32_t tp = plan.tp;
    out->rank         = rank;
    out->tp           = tp;

    // ---------------- pass 1: reserve ----------------
    SlabPlanner2                                             alloc;
    std::vector<LinRes2>                                     lins;
    lins.reserve(plan.entries.size());
    std::unordered_map<SignInKey2, Handle2, SignInKeyHash2>  sign_in_dedup;

    for (const Qwen4FitqPlanEntry& e : plan.entries) {
        LinRes2 lr;
        lr.e   = &e;
        lr.rec = ckpt.find_tensor(e.name);
        if (lr.rec == nullptr) return err(ErrorCode::FormatError, "qwen4 fitq2 loader: tensor vanished: " + e.name);
        FitqSliceGeom g;
        if (auto s = fitq2_geom_from_record(*lr.rec, &g); !s.ok()) return s;
        if (auto s = fitq2_slice(g, e.split, e.windows, tp, rank, &lr.sl); !s.ok()) {
            return err(s.code, e.name + ": " + s.message);
        }
        lr.payload = alloc.reserve(lr.sl.payload_bytes());
        lr.s_row   = alloc.reserve(lr.sl.s_row_bytes());
        if (lr.rec->has_sign_in && !lr.rec->sign_in.empty() && lr.sl.sign_in.size() == 1 &&
            (lr.sl.sign_in[0].runs == 1 || lr.sl.sign_in[0].src_stride == lr.sl.sign_in[0].run_bytes)) {
            const SignInKey2 key{lr.rec->sign_in, lr.sl.sign_in[0].src_off, lr.sl.sign_in[0].total_bytes()};
            auto [it, inserted] = sign_in_dedup.emplace(key, Handle2{});
            if (inserted) it->second = alloc.reserve(lr.sl.sign_in_bytes());
            else lr.skip_sign_in_upload = true;
            lr.sign_in = it->second;
        } else {
            lr.sign_in = alloc.reserve(lr.sl.sign_in_bytes());
        }
        lr.out_signs = alloc.reserve(lr.sl.out_signs_bytes());
        lins.push_back(std::move(lr));
    }

    std::vector<MoeRes2> moes;
    moes.reserve(plan.moe_layers.size() * 2u);
    for (const auto& ml : plan.moe_layers) {
        for (int d = 0; d < 2; ++d) {
            moes.emplace_back();
            if (auto s = prep_moe2(ckpt, cfg, tp, rank, ml, d == 1, alloc, sign_in_dedup, &moes.back()); !s.ok()) {
                return s;
            }
        }
    }

    std::vector<DeviceBuffer> slabs;
    if (auto s = alloc.allocate(*tgt.device, &slabs, vram_bytes); !s.ok()) return s;

    // ---------------- pass 2: stream ----------------
    Uploader2 up(ckpt, *tgt.stream, tgt.staging);
    if (!up.ok()) return err(ErrorCode::InvalidArgument, "qwen4 fitq2 loader: staging too small (need >= 128 B)");
    auto upload_part = [&](const Fitq2TensorRecord& rec, const char* part, const std::vector<FitqStridedCopy>& cs,
                           const DeviceView& dst) -> Status {
        if (cs.empty()) return Status::Ok();
        Fitq2PartRef sp;
        if (auto s = part_of2(rec, part, &sp); !s.ok()) return s;
        if (auto s = check_bounds2(rec, part, sp, cs); !s.ok()) return s;
        return up.upload_copies(sp, cs, dst);
    };

    for (const LinRes2& lr : lins) {
        const Fitq2TensorRecord& rec     = *lr.rec;
        const DeviceView         payload = SlabPlanner2::resolve(slabs, lr.payload);
        if (auto s = upload_part(rec, payload_part2(rec.kind), lr.sl.payload, payload); !s.ok()) return s;
        const DeviceView srow = SlabPlanner2::resolve(slabs, lr.s_row);
        if (!lr.sl.s_row.empty()) {
            const char* sn = rec.kind == FitqStorageKind::Int8Row ? "scale" : "s_row";
            if (auto s = upload_part(rec, sn, lr.sl.s_row, srow); !s.ok()) return s;
        }
        const DeviceView osg = SlabPlanner2::resolve(slabs, lr.out_signs);
        if (auto s = upload_part(rec, "out_signs", lr.sl.out_signs, osg); !s.ok()) return s;
        const DeviceView sin = SlabPlanner2::resolve(slabs, lr.sign_in);
        if (!lr.sl.sign_in.empty() && !lr.skip_sign_in_upload) {
            const Fitq2TensorRecord* sr = ckpt.find_tensor(rec.sign_in);
            if (sr == nullptr) return err(ErrorCode::FormatError, rec.name + ": sign_in vanished");
            if (auto s = upload_part(*sr, "bits", lr.sl.sign_in, sin); !s.ok()) return s;
        }
        switch (lr.e->role) {
            case Qwen4FitqRole::Int8Row: {
                FitqInt8RowTable& t = out->embed_tokens;
                t.u8                = payload;
                t.scale             = srow;
                t.rows              = uint32_t(lr.sl.rows);
                t.cols              = uint32_t(lr.sl.cols);
                break;
            }
            case Qwen4FitqRole::Linear: {
                Fitq2LinearWeight w;
                w.kind                    = rec.kind;
                w.code                    = rec.kind == FitqStorageKind::Packed ? rec.code : Fitq2CodeType::Unknown;
                w.unit                    = rec.kind == FitqStorageKind::Packed ? rec.unit : 1.0f;
                w.rows                    = uint32_t(lr.sl.rows);
                w.cols                    = uint32_t(lr.sl.cols);
                w.rot_in                  = rec.rot_in;
                w.rot_out                 = rec.rot_out;
                w.payload                 = payload;
                w.s_row                   = srow;
                w.sign_in                 = sin;
                w.out_signs               = osg;
                out->linears[lr.e->name]  = w;
                break;
            }
            case Qwen4FitqRole::Exact: {
                FitqExactTensor t;
                t.data  = payload;
                t.dtype = rec.exact_dtype;
                t.shape = rec.shape;
                if (!t.shape.empty()) {
                    if (lr.e->split == FitqSplit::Rows) t.shape[0] = lr.sl.rows;
                    else if (lr.e->split == FitqSplit::Cols && t.shape.size() == 2) t.shape[1] = lr.sl.cols;
                }
                out->exacts[lr.e->name] = std::move(t);
                break;
            }
        }
        ++*n_loaded;
    }

    for (MoeRes2& m : moes) {
        Fitq2MoeGroup g;
        g.streams = SlabPlanner2::resolve(slabs, m.slab);
        if (!m.separate_gate_up) {
            for (uint32_t e = 0; e < m.E; ++e) {
                const uint64_t off = m.descs[e].payload_offset_u32 * 4u;
                if (auto s = upload_part(*m.recs[e], "streams", m.slices[e].payload,
                                         g.streams.slice(off, m.slices[e].payload_bytes()));
                    !s.ok()) {
                    return s;
                }
            }
        } else {
            // Interleave separate `gate_proj` + `up_proj` per `k_tile` into `input_major [K/16, 2*(I/tp)/16, W]`.
            std::vector<uint8_t> gbuf, ubuf, fused;
            for (uint32_t e = 0; e < m.E; ++e) {
                const uint64_t gb = m.slices[e].payload_bytes();
                const uint64_t ub = m.slices_up[e].payload_bytes();
                gbuf.resize(size_t(gb));
                ubuf.resize(size_t(ub));
                fused.resize(size_t(gb + ub));
                Fitq2PartRef gsp, usp;
                if (auto s = part_of2(*m.recs[e], "streams", &gsp); !s.ok()) return s;
                if (auto s = part_of2(*m.recs_up[e], "streams", &usp); !s.ok()) return s;
                if (auto s = host_read_part(ckpt, gsp, m.slices[e].payload, gbuf.data()); !s.ok()) return s;
                if (auto s = host_read_part(ckpt, usp, m.slices_up[e].payload, ubuf.data()); !s.ok()) return s;
                const uint64_t k_tiles = m.cols / 16u;
                const uint64_t g_slab  = gb / k_tiles;
                const uint64_t u_slab  = ub / k_tiles;
                for (uint64_t kt = 0; kt < k_tiles; ++kt) {
                    uint8_t* dst = fused.data() + kt * (g_slab + u_slab);
                    std::memcpy(dst, gbuf.data() + kt * g_slab, size_t(g_slab));
                    std::memcpy(dst + g_slab, ubuf.data() + kt * u_slab, size_t(u_slab));
                }
                const uint64_t off = m.descs[e].payload_offset_u32 * 4u;
                if (auto s = up.upload_host(fused.data(), fused.size(), g.streams.slice(off, fused.size())); !s.ok()) {
                    return s;
                }
            }
        }
        g.desc = SlabPlanner2::resolve(slabs, m.desc);
        if (auto s = up.upload_host(m.descs.data(), m.descs.size() * sizeof(kernels::Fitq2ExpertDesc), g.desc);
            !s.ok()) {
            return s;
        }
        g.s_row = SlabPlanner2::resolve(slabs, m.s_row);
        if (auto s = up.upload_host(m.srow.data(), m.srow.size() * sizeof(float), g.s_row); !s.ok()) return s;
        if (m.rot_out > 1u) {
            g.out_signs = SlabPlanner2::resolve(slabs, m.out_signs);
            if (auto s = up.upload_host(m.osigns.data(), m.osigns.size() * 4u, g.out_signs); !s.ok()) return s;
        }
        if (m.rot_in > 1u) {
            g.sign_in = SlabPlanner2::resolve(slabs, m.sign_in);
            if (!m.skip_sign_in_upload) {
                if (auto s = up.upload_host(m.signin.data(), m.signin.size() * 4u, g.sign_in); !s.ok()) return s;
            }
        }
        g.num_experts     = m.E;
        g.rows_per_expert = m.rows;
        g.cols_per_expert = m.cols;
        g.rot_in          = m.rot_in;
        g.rot_out         = m.rot_out;
        g.code_mask       = m.code_mask;
        g.shared_sign_in  = m.shared;
        Qwen4Fitq2MoeLayer& ml = out->moe[m.layer_base];
        (m.is_down ? ml.down : ml.gate_up) = std::move(g);
        ++*n_loaded;
    }

    if (auto s = up.flush(); !s.ok()) return s;
    out->slabs = std::move(slabs);
    return Status::Ok();
}

} // namespace

Status load_qwen4_fitq2_weights(const Qwen4Config& cfg, const Fitq2Checkpoint& ckpt, const Qwen4Fitq2LoadPlan& plan,
                                std::span<Qwen4RankTarget> ranks, std::vector<Qwen4Fitq2DeviceWeights>* out,
                                Qwen4LoadStats* stats) {
    if (out == nullptr) return err(ErrorCode::InvalidArgument, "qwen4 fitq2 loader: null out");
    if (ranks.size() != plan.tp) return err(ErrorCode::InvalidArgument, "qwen4 fitq2 loader: ranks.size() != plan.tp");
    uint64_t staging_total = 0;
    for (const auto& r : ranks) {
        if (r.device == nullptr || r.stream == nullptr || !r.staging.valid()) {
            return err(ErrorCode::InvalidArgument, "qwen4 fitq2 loader: rank target needs device, stream and staging");
        }
        staging_total += r.staging.size;
    }
    if (staging_total > kDefaultPinnedCapBytes) {
        return err(ErrorCode::OutOfMemory,
                   "qwen4 fitq2 loader: total pinned staging exceeds the 512 MiB PinnedPool cap");
    }

    out->clear();
    out->resize(plan.tp);
    std::vector<Status>      results(plan.tp);
    std::vector<uint64_t>    loaded(plan.tp, 0), vram(plan.tp, 0);
    std::vector<std::thread> threads;
    for (uint32_t r = 0; r < plan.tp; ++r) {
        threads.emplace_back([&, r] {
            try {
                results[r] = load_rank2(cfg, ckpt, plan, r, ranks[r], &(*out)[r], &loaded[r], &vram[r]);
            } catch (const std::exception& e) {
                results[r] = err(ErrorCode::IoError, std::string("exception: ") + e.what());
            }
        });
    }
    for (auto& t : threads) t.join();

    // Evict streamed GPU weight shard pages from Linux page cache so host RAM stays free for PLE tables.
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    for (uint32_t si = 0; si < uint32_t(ckpt.shards().size()); ++si) {
        const int sfd = ckpt.shard_fd(si);
        if (sfd >= 0) (void)::posix_fadvise(sfd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif

    if (stats != nullptr) {
        stats->checkpoint_tensors  = plan.checkpoint_tensors;
        stats->visual_skipped      = plan.visual_skipped;
        stats->host_ple_tensors    = plan.host_ple_tensors.size();
        stats->rank_tensors_loaded = loaded;
        stats->rank_vram_bytes     = vram;
    }
    for (uint32_t r = 0; r < plan.tp; ++r) {
        if (!results[r].ok()) {
            out->clear();
            return err(results[r].code, "rank " + std::to_string(r) + ": " + results[r].message);
        }
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
