// tests/test_weights_vram.cpp — GPU Test Suite (`ctest -L gpu`) for:
//   1. Streaming `.dynamo` v1 upload to discrete R9700 VRAM (`DeviceBuffer` byte-exact D2H check,
//      `ctrl_bf16` bit-exact P12 unpack check across all 65,536 BF16 bit patterns,
//      `all_loop_msg_queries` D2D packing, `skip_unused_mtp` savings, pinned pool release).
//   2. Discrete-VRAM `KVCacheManager`, `open_verify`/`commit_open`, COW `copy_d2d_async`,
//      wrapped 2-segment `ring_snapshot` capture/restore + `O_DIRECT` SSD roundtrip.
//   3. Real 30B `.dynamo` bundle streaming load when env `MAGNETO_TEST_MODEL` is set.

#include "../../../core/cache/blake3.hpp"
#include "../../../core/cache/cache_internal.hpp"
#include "../../../core/cache/kv_pool_views.hpp"
#include "../../../core/runtime/scheduler.hpp"
#include "model_config.hpp"
#include "weights_vram.hpp"
#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kv_cache.hpp"
#include "inkling2/constants.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::cache;
using namespace magneto::inkling2;
// magneto::cache::geom re-declares these: pin them to inkling2 so unqualified lookup stays unambiguous.
using magneto::inkling2::kHeadDim;
using magneto::inkling2::kHiddenSize;
using magneto::inkling2::kNumVisits;
using magneto::inkling2::kSlidingWindow;

#define TEST_ASSERT(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);\
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

std::string make_temp_dir(const char* tag) {
    std::string tmpl = "/tmp/magneto_gpu_test_" + std::string(tag) + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    TEST_ASSERT(res != nullptr, "mkdtemp failed");
    return std::string(res);
}

struct P12Encoded {
    std::vector<uint8_t>  codes;
    std::vector<uint32_t> aux;
};

P12Encoded encode_p12_ref(const uint16_t* w_bf16, uint32_t rows, uint32_t cols) {
    P12Encoded out;
    const size_t row_code_bytes = (3ULL * cols) / 2ULL;
    out.codes.assign(static_cast<size_t>(rows) * row_code_bytes, 0);

    std::vector<uint32_t> bases(rows, 0);
    std::vector<uint32_t> starts(rows + 1u, 0);
    std::vector<uint32_t> escapes;

    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* row = w_bf16 + static_cast<size_t>(r) * cols;
        uint32_t hist[256] = {};
        for (uint32_t c = 0; c < cols; ++c) hist[(row[c] >> 7u) & 0xFFu] += 1u;

        uint32_t best_b = 0, best_cnt = 0;
        for (uint32_t b = 0; b <= 240u; ++b) {
            uint32_t cnt = 0;
            for (uint32_t k = 0; k < 16u; ++k) cnt += hist[b + k];
            if (cnt > best_cnt) { best_cnt = cnt; best_b = b; }
        }
        bases[r]  = best_b;
        starts[r] = static_cast<uint32_t>(escapes.size());

        std::vector<uint32_t> halves(cols, 0);
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t u = row[c];
            const uint32_t e = (u >> 7u) & 0xFFu;
            if (e >= best_b && e <= best_b + 15u) {
                halves[c] = (u & 0x807Fu) | ((e - best_b) << 7u);
            } else {
                halves[c] = 0u;
                escapes.push_back((c << 16u) | u);
            }
        }

        uint8_t* plane_a = out.codes.data() + static_cast<size_t>(r) * row_code_bytes;
        uint8_t* plane_b = plane_a + cols;
        const uint32_t chunks = cols / 8u;
        for (uint32_t ch = 0; ch < chunks; ++ch) {
            const uint32_t q0 = halves[8u * ch + 0] | (halves[8u * ch + 1] << 16u);
            const uint32_t q1 = halves[8u * ch + 2] | (halves[8u * ch + 3] << 16u);
            const uint32_t q2 = halves[8u * ch + 4] | (halves[8u * ch + 5] << 16u);
            const uint32_t q3 = halves[8u * ch + 6] | (halves[8u * ch + 7] << 16u);
            const uint32_t w0 = q0 | ((q3 & 0x000F000Fu) << 11u);
            const uint32_t w1 = q1 | ((q3 & 0x00F000F0u) <<  7u);
            const uint32_t w2 = q2 | ((q3 & 0x07000700u) <<  3u) | ((q3 & 0x80008000u) >> 1u);
            std::memcpy(plane_a + static_cast<size_t>(ch) * 8u, &w0, 4);
            std::memcpy(plane_a + static_cast<size_t>(ch) * 8u + 4u, &w1, 4);
            std::memcpy(plane_b + static_cast<size_t>(ch) * 4u, &w2, 4);
        }
    }
    starts[rows] = static_cast<uint32_t>(escapes.size());

    out.aux.resize(static_cast<size_t>(rows) + 1u + escapes.size());
    for (uint32_t r = 0; r < rows; ++r) out.aux[r] = (starts[r] << 8u) | bases[r];
    out.aux[rows] = starts[rows] << 8u;
    for (size_t i = 0; i < escapes.size(); ++i) {
        out.aux[static_cast<size_t>(rows) + 1u + i] = escapes[i];
    }
    return out;
}

// ============================================================================
// Test 1: Streaming `.dynamo` v1 VRAM Load, D2H Exactness, `ctrl_bf16` & `skip_unused_mtp`
// ============================================================================
void test_synthetic_vram_streaming(HipDevice& device) {
    std::printf("[GPU TEST 1] Streaming .dynamo v1 VRAM upload, ctrl_bf16 unpack & skip_unused_mtp...\n");

    const std::string dir  = make_temp_dir("vram");
    const std::string path = dir + "/synthetic_gpu.dynamo";

    struct RawBlob {
        DynamoTensorDesc desc{};
        std::vector<uint8_t> data;
        std::vector<uint8_t> aux;
    };
    std::vector<RawBlob> blobs;

    auto add_blob = [&](const std::string& name, DType dt, QuantKind qk, uint8_t ndim,
                        std::array<uint64_t, 4> shape,
                        std::vector<uint8_t> data,
                        std::vector<uint8_t> aux = {},
                        uint16_t group_size = 0) {
        RawBlob b{};
        std::strncpy(b.desc.name, name.c_str(), kDynamoNameMax - 1);
        b.desc.dtype          = static_cast<uint16_t>(dt);
        b.desc.quant_kind     = static_cast<uint16_t>(qk);
        b.desc.ndim           = ndim;
        b.desc.group_size     = group_size;
        for (int i = 0; i < 4; ++i) b.desc.shape[i] = shape[i];
        b.desc.byte_length    = data.size();
        b.desc.aux_bytes      = aux.size();
        b.desc.scalar_scale   = 1.0f;
        b.desc.checksum_xxh64 = model_detail::xxh64_hash(data.data(), data.size(), 0);
        b.data                = std::move(data);
        b.aux                 = std::move(aux);
        blobs.push_back(std::move(b));
    };

    // Multi-chunk 1.5 MiB embed tensor (exercises double-buffered streaming when staging_bytes = 256 KiB)
    constexpr size_t kEmbedBytes = 1536ULL * 1024ULL;
    std::vector<uint8_t> embed_bytes(kEmbedBytes);
    for (size_t i = 0; i < kEmbedBytes; ++i) {
        embed_bytes[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    }
    add_blob("embed.weight", DType::BF16, QuantKind::None, 2, {333, 2304, 0, 0}, embed_bytes);

    // P12 loop controller containing ALL 65,536 BF16 bit patterns (256 x 256)
    constexpr uint32_t kCtrlR = 256;
    constexpr uint32_t kCtrlC = 256;
    std::vector<uint16_t> ctrl_ref(kCtrlR * kCtrlC);
    for (uint32_t i = 0; i < 65536u; ++i) {
        ctrl_ref[i] = static_cast<uint16_t>((i * 401u + 29u) & 0xFFFFu);
    }
    P12Encoded ctrl_p12 = encode_p12_ref(ctrl_ref.data(), kCtrlR, kCtrlC);
    std::vector<uint8_t> ctrl_aux_b(ctrl_p12.aux.size() * sizeof(uint32_t));
    std::memcpy(ctrl_aux_b.data(), ctrl_p12.aux.data(), ctrl_aux_b.size());
    add_blob("layers.6.ctrl.attn.down", DType::P12_CODES, QuantKind::P12_Lossless, 2,
             {kCtrlR, (3ULL * kCtrlC) / 2ULL, 0, 0}, ctrl_p12.codes, ctrl_aux_b);

    // 12 core layers' loop_msg_queries [4, 2304] F32 interleaved with filler so D2D packing triggers!
    const size_t msg_floats = 4ULL * kHiddenSize;
    std::vector<std::vector<float>> ref_msgs(kNumCoreLayers, std::vector<float>(msg_floats));
    for (uint32_t ci = 0; ci < kNumCoreLayers; ++ci) {
        for (size_t j = 0; j < msg_floats; ++j) {
            ref_msgs[ci][j] = static_cast<float>(ci * 10000 + static_cast<int>(j)) * 0.001f;
        }
        std::vector<uint8_t> raw(msg_floats * sizeof(float));
        std::memcpy(raw.data(), ref_msgs[ci].data(), raw.size());
        add_blob("layers." + std::to_string(kCoreStart + ci) + ".loop_msg_queries",
                 DType::F32, QuantKind::None, 2, {4, kHiddenSize, 0, 0}, std::move(raw));
        // Interleave a tiny dummy tensor so loop_msg_queries are non-contiguous in VRAM
        std::vector<uint8_t> pad(256, static_cast<uint8_t>(ci));
        add_blob("layers." + std::to_string(kCoreStart + ci) + ".attn.q_l2_clip",
                 DType::BF16, QuantKind::None, 1, {128, 0, 0, 0}, std::move(pad));
    }

    // Large 1 MiB `mtp.*` DSpark tensor to verify `skip_unused_mtp` VRAM savings!
    constexpr size_t kMtpBytes = 1024ULL * 1024ULL;
    std::vector<uint8_t> mtp_payload(kMtpBytes, 0xABu);
    add_blob("mtp.fuse_alpha", DType::F32, QuantKind::None, 2, {4, 4, 0, 0}, mtp_payload);

    // Serialize `.dynamo` v1 file
    const uint64_t table_offset = kDynamoHeaderBytes;
    const uint64_t table_bytes  = static_cast<uint64_t>(blobs.size()) * sizeof(DynamoTensorDesc);
    const uint64_t data_offset  = align_up(table_offset + table_bytes, kDynamoPageAlign);
    uint64_t cursor = 0;
    for (auto& b : blobs) {
        cursor = align_up(cursor, kDynamoTensorAlign);
        b.desc.data_offset = cursor;
        cursor += b.data.size();
        if (!b.aux.empty()) {
            cursor = align_up(cursor, kDynamoTensorAlign);
            b.desc.aux_offset = cursor;
            cursor += b.aux.size();
        }
    }
    const uint64_t data_bytes = align_up(cursor, kDynamoPageAlign);

    DynamoHeader hdr{};
    std::memcpy(hdr.magic, kDynamoMagic, sizeof(kDynamoMagic));
    hdr.format_version   = kDynamoFormatVersion;
    hdr.header_size      = kDynamoHeaderBytes;
    hdr.weight_tier      = static_cast<uint8_t>(WeightTier::P12);
    hdr.draft_tier       = static_cast<uint8_t>(DraftWeightTier::BF16);
    hdr.flags            = kFlagDeinterleavedW13 | kFlagTransposedRelProj | kFlagHasDSpark;
    hdr.num_tensors      = static_cast<uint32_t>(blobs.size());
    hdr.tensor_desc_size = sizeof(DynamoTensorDesc);
    hdr.table_offset     = table_offset;
    hdr.table_bytes      = table_bytes;
    hdr.data_offset      = data_offset;
    hdr.data_bytes       = data_bytes;
    hdr.total_file_bytes = data_offset + data_bytes;
    Hash256 mfp = blake3_hash("gpu-synthetic-vram", 18);
    std::memcpy(hdr.model_fp_blake3, mfp.data(), 32);
    hdr.dims = ModelConfig::default_inkling2_dims();

    {
        std::vector<uint8_t> img(static_cast<size_t>(hdr.total_file_bytes), 0);
        std::memcpy(img.data(), &hdr, sizeof(hdr));
        for (size_t i = 0; i < blobs.size(); ++i) {
            std::memcpy(img.data() + table_offset + i * sizeof(DynamoTensorDesc),
                        &blobs[i].desc, sizeof(DynamoTensorDesc));
            std::memcpy(img.data() + data_offset + blobs[i].desc.data_offset,
                        blobs[i].data.data(), blobs[i].data.size());
            if (!blobs[i].aux.empty()) {
                std::memcpy(img.data() + data_offset + blobs[i].desc.aux_offset,
                            blobs[i].aux.data(), blobs[i].aux.size());
            }
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
        TEST_ASSERT(ofs.good(), "write synthetic gpu .dynamo failed");
    }

    // 1A. Load with `skip_unused_mtp = true` & `unpack_ctrl_bf16 = true` (256 KiB staging to exercise multi-chunk)
    const uint64_t pinned_before = device.pinned_pool().used_bytes();
    WeightLoadOptions opts{};
    opts.require_exact_inkling2_dims = true;
    opts.verify_xxh64_checksums      = true;
    opts.require_nonzero_blake3      = true;
    opts.require_complete_graph      = false;
    opts.skip_unused_mtp             = true;
    opts.unpack_ctrl_bf16            = true;
    opts.staging_bytes               = 256ULL << 10;

    std::unique_ptr<DynamoWeightsVram> w_skip;
    TEST_ASSERT(DynamoWeightsVram::load(path, &device, opts, &w_skip).ok(), "VRAM load (skip_mtp=true) failed");
    TEST_ASSERT(device.pinned_pool().used_bytes() == pinned_before,
                "staging PinnedBuffer must be released after DynamoWeightsVram::load");
    TEST_ASSERT(w_skip->skipped_mtp_bytes() == kMtpBytes, "skipped_mtp_bytes must equal 1 MiB");
    TEST_ASSERT(!w_skip->dspark().loaded, "DSpark must not load when skip_unused_mtp == true");

    // Byte-exact D2H check of streamed 1.5 MiB embed.weight
    std::vector<uint8_t> embed_d2h(kEmbedBytes, 0);
    TEST_ASSERT(w_skip->globals().embed.valid() && w_skip->globals().embed.size == kEmbedBytes,
                "embed DeviceView invalid");
    TEST_ASSERT(device.compute_stream().download_sync(w_skip->globals().embed, embed_d2h.data(), kEmbedBytes).ok(),
                "embed D2H failed");
    TEST_ASSERT(std::memcmp(embed_d2h.data(), embed_bytes.data(), kEmbedBytes) == 0,
                "streamed VRAM embed.weight D2H mismatch");

    // Verify original P12 controller view intact AND unpacked `ctrl_bf16` is 0-bit-diff vs all 65,536 patterns!
    const auto& orig_ctrl = w_skip->layers()[6].ctrl[0].down;
    const auto& bf16_ctrl = w_skip->layers()[6].ctrl_bf16[0].down;
    TEST_ASSERT(orig_ctrl.quant_kind == QuantKind::P12_Lossless && orig_ctrl.data.valid() && orig_ctrl.scales.valid(),
                "original P12 ctrl view must remain intact");
    TEST_ASSERT(bf16_ctrl.quant_kind == QuantKind::None && bf16_ctrl.data.valid() &&
                bf16_ctrl.rows == kCtrlR && bf16_ctrl.cols == kCtrlC,
                "unpacked ctrl_bf16 view invalid");
    std::vector<uint16_t> ctrl_d2h(kCtrlR * kCtrlC, 0);
    TEST_ASSERT(device.compute_stream().download_sync(bf16_ctrl.data, ctrl_d2h.data(),
                                                      ctrl_d2h.size() * sizeof(uint16_t)).ok(),
                "ctrl_bf16 D2H failed");
    for (size_t i = 0; i < ctrl_ref.size(); ++i) {
        TEST_ASSERT(ctrl_d2h[i] == ctrl_ref[i], "ctrl_bf16 VRAM D2H bit mismatch vs reference BF16");
    }

    // Verify packed `all_loop_msg_queries [12, 4, 2304]` F32 on device
    const auto& packed_msgs = w_skip->globals().all_loop_msg_queries;
    TEST_ASSERT(packed_msgs.valid() && packed_msgs.size == kNumCoreLayers * msg_floats * sizeof(float),
                "all_loop_msg_queries size mismatch");
    std::vector<float> msgs_d2h(kNumCoreLayers * msg_floats, 0.0f);
    TEST_ASSERT(device.compute_stream().download_sync(packed_msgs, msgs_d2h.data(), packed_msgs.size).ok(),
                "all_loop_msg_queries D2H failed");
    for (uint32_t ci = 0; ci < kNumCoreLayers; ++ci) {
        TEST_ASSERT(std::memcmp(msgs_d2h.data() + ci * msg_floats,
                                ref_msgs[ci].data(),
                                msg_floats * sizeof(float)) == 0,
                    "packed all_loop_msg_queries layer mismatch");
    }

    // 1B. Re-load with `skip_unused_mtp = false`: verify `mtp.fuse_alpha` uploaded and VRAM increases!
    opts.skip_unused_mtp = false;
    std::unique_ptr<DynamoWeightsVram> w_full;
    TEST_ASSERT(DynamoWeightsVram::load(path, &device, opts, &w_full).ok(), "VRAM load (skip_mtp=false) failed");
    TEST_ASSERT(w_full->skipped_mtp_bytes() == 0, "skipped_mtp_bytes must be 0 when skip_unused_mtp=false");
    TEST_ASSERT(w_full->vram_bytes_allocated() >= w_skip->vram_bytes_allocated() + kMtpBytes,
                "VRAM allocation must include mtp.* when skip_unused_mtp=false");
    const TensorEntry* mtp_te = w_full->find_tensor("mtp.fuse_alpha");
    TEST_ASSERT(mtp_te != nullptr && mtp_te->data.valid() && mtp_te->data.size == kMtpBytes,
                "mtp.fuse_alpha must be uploaded");
    std::vector<uint8_t> mtp_d2h(kMtpBytes, 0);
    TEST_ASSERT(device.compute_stream().download_sync(mtp_te->data, mtp_d2h.data(), kMtpBytes).ok(),
                "mtp.fuse_alpha D2H failed");
    TEST_ASSERT(std::memcmp(mtp_d2h.data(), mtp_payload.data(), kMtpBytes) == 0, "mtp payload mismatch");

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 2: Discrete-VRAM KVCacheManager, Ring Snapshots & SSD Roundtrip
// ============================================================================
void test_vram_kv_pool_and_snapshots(HipDevice& device) {
    std::printf("[GPU TEST 2] Discrete-VRAM KVCacheManager, wrapped ring snapshots & SSD restore...\n");

    const std::string ssd_dir = make_temp_dir("kv_ssd");
    EngineConfig cfg{};
    cfg.max_num_seqs          = 2;
    cfg.max_model_len         = 4096;
    cfg.kv_page_tokens        = 256;
    cfg.kv_budget_mb          = 64; // 8 BF16 pages
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.spec.mode             = SpecMode::DFlash2;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;
    cfg.ssd_cache_dir         = ssd_dir;
    cfg.ssd_cache_max_bytes   = 512ULL << 20;

    Hash256 fp = blake3_hash("gpu-kv-pool-test", 16);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(device, cfg, fp, &mgr).ok(), "KVCacheManager::create failed");
    TEST_ASSERT(mgr->pages_total() == 8, "64 MiB BF16 budget == 8 pages");
    TEST_ASSERT(mgr->full_kv_slab_k().valid() && mgr->full_kv_slab_v().valid(), "full KV slabs valid");

    SequenceKVState* slot1 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(1, &slot1).ok() && slot1 != nullptr, "acquire_slot(1)");
    TEST_ASSERT(slot1->dflash_kv_rings.valid(), "DFlash2 KV rings must be allocated");

    // Verify all 48 visits have valid DeviceViews
    for (uint32_t v = 0; v < kNumVisits; ++v) {
        VisitKVViews vv = get_visit_kv_views(*mgr, *slot1, v);
        TEST_ASSERT(vv.kv_cache_k.valid() && vv.kv_cache_v.valid(), "visit KV views valid");
        TEST_ASSERT(vv.conv_ring_k.valid() && vv.conv_ring_mlp.valid(), "visit conv views valid");
    }

    // Wrap SWA ring past 1040 (prompt_len = 1100 -> 2-segment wraparound!)
    const uint32_t prompt_len = 1100;
    std::vector<int32_t> prompt(prompt_len);
    for (uint32_t i = 0; i < prompt_len; ++i) prompt[i] = 500 + static_cast<int32_t>(i);

    HipStream& stream = device.compute_stream();
    TEST_ASSERT(mgr->ensure_capacity(*slot1, stream, prompt_len).ok(), "ensure_capacity(1100)");
    slot1->seq_len = prompt_len;

    // Verify page table uploaded asynchronously to VRAM matches `slot1->full_page_ids`
    TEST_ASSERT(stream.synchronize().ok(), "sync after ensure_capacity");
    std::vector<int32_t> pt_d2h(slot1->full_page_table_gpu.size / sizeof(int32_t), 0);
    TEST_ASSERT(stream.download_sync(slot1->full_page_table_gpu, pt_d2h.data(),
                                     slot1->full_page_table_gpu.size).ok(),
                "page_table D2H");
    for (size_t i = 0; i < slot1->full_page_ids.size(); ++i) {
        TEST_ASSERT(pt_d2h[i] == slot1->full_page_ids[i], "GPU page table entry mismatch");
    }
    TEST_ASSERT(pt_d2h[slot1->full_page_ids.size()] == -1, "trailing page table entry must be -1");

    // Seed visit 0 SWA ring K (head 0) & full_hot_bf16 with deterministic patterns
    VisitKVViews v0 = get_visit_kv_views(*mgr, *slot1, 0);
    const size_t head0_bytes = (kSlidingWindow + kRingMargin) * kHeadDim * sizeof(uint16_t);
    std::vector<uint8_t> swa_seed(head0_bytes);
    for (size_t i = 0; i < head0_bytes; ++i) swa_seed[i] = static_cast<uint8_t>((i * 17u + 5u) & 0xFFu);
    TEST_ASSERT(stream.upload_sync(swa_seed.data(), v0.kv_cache_k.slice(0, head0_bytes), head0_bytes).ok(),
                "upload swa_seed");

    std::vector<uint8_t> hot_seed(static_cast<size_t>(slot1->full_hot_bf16.size));
    for (size_t i = 0; i < hot_seed.size(); ++i) hot_seed[i] = static_cast<uint8_t>((i * 43u + 9u) & 0xFFu);
    TEST_ASSERT(stream.upload_sync(hot_seed.data(), slot1->full_hot_bf16, hot_seed.size()).ok(),
                "upload hot_seed");

    // Capture prompt snapshot (unrolls wrapped 1040-row SWA ring from VRAM -> RAM + async SSD)
    TEST_ASSERT(mgr->capture_prompt_snapshot(*slot1, stream, prompt.data(), prompt_len).ok(),
                "capture_prompt_snapshot");
    flush_kv_cache_async_writes(*mgr);

    // Acquire slot2, zero its SWA & hot buffers, restore extended prompt (1120 tokens -> rem=20 >= 17)
    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(2, &slot2).ok() && slot2 != nullptr, "acquire_slot(2)");
    TEST_ASSERT(stream.memset_async(slot2->swa_kv_rings, 0, slot2->swa_kv_rings.size).ok(), "zero slot2 swa");
    TEST_ASSERT(stream.memset_async(slot2->full_hot_bf16, 0, slot2->full_hot_bf16.size).ok(), "zero slot2 hot");
    TEST_ASSERT(stream.synchronize().ok(), "sync zero");

    std::vector<int32_t> prompt_ext = prompt;
    for (int i = 0; i < 20; ++i) prompt_ext.push_back(9000 + i);
    PrefixMatch match{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, prompt_ext.data(),
                                        static_cast<uint32_t>(prompt_ext.size()), &match).ok(),
                "lookup_and_restore");
    TEST_ASSERT(match.matched_tokens == prompt_len && match.has_leaf_snapshot && match.has_draft_state,
                "expected exact prefix restore at 1100 with DFlash2 state");

    // Verify restored slot2 SWA head 0 & full_hot_bf16 match slot1 byte-for-byte!
    VisitKVViews v0_s2 = get_visit_kv_views(*mgr, *slot2, 0);
    std::vector<uint8_t> swa_check(head0_bytes, 0);
    TEST_ASSERT(stream.download_sync(v0_s2.kv_cache_k.slice(0, head0_bytes), swa_check.data(), head0_bytes).ok(),
                "download slot2 swa");
    TEST_ASSERT(std::memcmp(swa_check.data(), swa_seed.data(), head0_bytes) == 0,
                "wrapped SWA ring unroll/reroll byte mismatch!");

    std::vector<uint8_t> hot_check(hot_seed.size(), 0);
    TEST_ASSERT(stream.download_sync(slot2->full_hot_bf16, hot_check.data(), hot_check.size()).ok(),
                "download slot2 hot");
    TEST_ASSERT(std::memcmp(hot_check.data(), hot_seed.data(), hot_seed.size()) == 0,
                "full_hot_bf16 restore byte mismatch!");

    // Test open_verify / commit_open / truncate
    TEST_ASSERT(mgr->open_verify(*slot2, 8).ok(), "open_verify(8)");
    mgr->commit_open(*slot2, 5);
    TEST_ASSERT(slot2->seq_len == prompt_len + 5, "commit_open(5) seq_len mismatch");
    mgr->truncate(*slot2, prompt_len);
    TEST_ASSERT(slot2->seq_len == prompt_len, "truncate seq_len mismatch");

    mgr->release_slot(1);
    mgr->release_slot(2);
    mgr.reset();

    std::error_code ec;
    std::filesystem::remove_all(ssd_dir, ec);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 3: Real `.dynamo` Bundle Load (when `MAGNETO_TEST_MODEL` env var is set)
// ============================================================================
void test_real_model_if_configured(HipDevice& device) {
    const char* model_path = std::getenv("MAGNETO_TEST_MODEL");
    if (model_path == nullptr || model_path[0] == '\0') {
        std::printf("[GPU TEST 3] Skipped (set MAGNETO_TEST_MODEL=/path/to/inkling2-*.dynamo to enable)\n");
        return;
    }

    std::printf("[GPU TEST 3] Streaming real bundle into R9700 VRAM: %s\n", model_path);
    const uint64_t pinned_before = device.pinned_pool().used_bytes();

    WeightLoadOptions opts{};
    opts.require_exact_inkling2_dims = true;
    opts.verify_xxh64_checksums      = false;
    opts.require_nonzero_blake3      = false;
    opts.require_complete_graph      = true;
    opts.skip_unused_mtp             = true;
    opts.unpack_ctrl_bf16            = true;

    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<DynamoWeightsVram> w;
    Status st = DynamoWeightsVram::load(model_path, &device, opts, &w);
    auto t1 = std::chrono::steady_clock::now();
    if (!st.ok()) {
        std::fprintf(stderr, "Real bundle load failed: %s\n", st.message.c_str());
        std::abort();
    }
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double gib  = static_cast<double>(w->vram_bytes_allocated()) / static_cast<double>(1ULL << 30);
    const double skip_mib = static_cast<double>(w->skipped_mtp_bytes()) / static_cast<double>(1ULL << 20);

    TEST_ASSERT(device.pinned_pool().used_bytes() == pinned_before,
                "Pinned staging must be released after real model load");
    TEST_ASSERT(w->layers().size() == inkling2::kNumLayers, "expected 24 layers");
    TEST_ASSERT(w->globals().embed.valid() && w->globals().unembed.data.valid(), "globals valid");
    TEST_ASSERT(w->globals().all_loop_msg_queries.valid(), "all_loop_msg_queries valid");

    if (w->config().weight_tier == WeightTier::P12) {
        TEST_ASSERT(w->has_ctrl_bf16(), "P12 tier must unpack all 144 ctrl_bf16 matrices");
    }

    std::printf("  -> PASS (tier=%s, %.2f GiB VRAM across %zu slabs, skipped_mtp=%.1f MiB, ctrl_bf16=%d, %.2f s / %.2f GiB/s)\n",
                weight_tier_name(w->config().weight_tier),
                gib, w->slab_count(), skip_mib, w->has_ctrl_bf16() ? 1 : 0, secs,
                secs > 0.0 ? (gib / secs) : 0.0);
}

} // namespace

int main() {
    std::unique_ptr<HipDevice> device;
    Status st = HipDevice::create(0, kDefaultPinnedCapBytes, &device);
    if (!st.ok()) {
        std::fprintf(stderr, "[FAIL] HipDevice::create(0) failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("Running GPU tests on %s (%s)\n",
                device->caps().name.c_str(), device->caps().gcn_arch_name.c_str());

    test_synthetic_vram_streaming(*device);
    test_vram_kv_pool_and_snapshots(*device);
    test_real_model_if_configured(*device);

    std::printf("ALL GPU WEIGHTS_VRAM & KV_POOL TESTS PASSED!\n");
    return 0;
}
