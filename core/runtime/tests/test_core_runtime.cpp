// core/runtime/tests/test_core_runtime.cpp — CPU-only unit tests for magneto_core_runtime.
//
// Covers: probe_model (.dynamo magic, FITQ magic + header JSON, HF config.json incl. text_config,
// unsupported inputs), ModelRegistry, Engine::create, SafetensorsIndex (synthetic files in a temp dir),
// SuffixAutomaton, AdaptiveSpecState and the IStatePool StateLayout helpers (via a fake pool).
// Needs no GPU: nothing here touches HipDevice.

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/spec.hpp"
#include "magneto/state_pool.hpp"

#include "suffix_automaton.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace magneto;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (!(cond)) {                                                                       \
            ++g_failures;                                                                    \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// Temp-dir helpers
// ---------------------------------------------------------------------------
fs::path make_temp_dir() {
    const fs::path base = fs::temp_directory_path() / ("magneto_core_runtime_test_" + std::to_string(::getpid()));
    fs::remove_all(base);
    fs::create_directories(base);
    return base;
}

void write_file(const fs::path& p, const std::string& bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void append_u64_le(std::string* s, uint64_t v) {
    for (int i = 0; i < 8; ++i) s->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}

// Builds a safetensors file: u64 N | header JSON | data.
std::string make_safetensors(const std::string& header_json, const std::string& data) {
    std::string out;
    append_u64_le(&out, header_json.size());
    out += header_json;
    out += data;
    return out;
}

std::string make_fitq_bytes(const std::string& model_type) {
    const std::string json = std::string("{\"format\":\"FITQ\",\"version\":1,\"meta\":{\"model\":{\"model_type\":\"") +
                             model_type + "\"}},\"tensors\":{}}";
    std::string out = "FITQ";
    out.push_back(1);
    out.push_back(0);
    out.push_back(0);
    out.push_back(0);
    append_u64_le(&out, json.size());
    out += json;
    return out;
}

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------
class FakeEngine final : public Engine {
public:
    Status start() override { return Status::Ok(); }
    void   stop() override {}
    bool   is_ready() const noexcept override { return true; }
    Status submit(GenerationRequest, TokenCallback) override { return Status::Ok(); }
    Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t, PromptLogprobsResult*) override {
        return Status::Ok();
    }
    Status set_runtime_ab_flags(bool, bool, float) override { return Status::Ok(); }
    PrometheusSnapshot      metrics_snapshot() const override { return {}; }
    std::vector<SlotStatus> slots_status() const override { return {}; }
    ServerInfo              server_info() const override { return {}; }
};

Status fake_engine_factory(const EngineConfig&, std::unique_ptr<Engine>* out) {
    *out = std::make_unique<FakeEngine>();
    return Status::Ok();
}

class FakeGraph final : public IModelGraph {
public:
    ModelArch        arch() const noexcept override { return ModelArch::Qwen4; }
    const ModelDims& dims() const noexcept override { return dims_; }
    StateLayout      state_layout(const EngineConfig&) const override { return {}; }
    Status load(const ModelProbe&, const EngineConfig&, std::span<HipDevice* const>) override { return Status::Ok(); }
    Status forward(const ForwardBatch&, IStatePool&, ForwardOutputs*) override { return Status::Ok(); }
    Status prewarm_graphs(IStatePool&) override { return Status::Ok(); }
    std::unique_ptr<ISpecDrafter> make_native_drafter(const EngineConfig&) override { return nullptr; }
    std::unique_ptr<ITokenizer>   make_tokenizer(const EngineConfig&) const override { return nullptr; }

private:
    ModelDims dims_{};
};

std::unique_ptr<IModelGraph> fake_graph_factory() { return std::make_unique<FakeGraph>(); }

// Minimal IStatePool: only layout()/find_region() are meaningful.
class FakePool final : public IStatePool {
public:
    explicit FakePool(StateLayout l) : layout_(std::move(l)) {}

    const StateLayout& layout() const noexcept override { return layout_; }
    Status acquire_slot(uint32_t seq_id, SlotHandle* out) override {
        out->seq_id     = seq_id;
        out->slot_index = 0;
        return Status::Ok();
    }
    void     release_slot(SlotHandle) override {}
    Status   ensure_capacity(SlotHandle, HipStream&, uint32_t) override { return Status::Ok(); }
    uint32_t seq_len(SlotHandle) const noexcept override { return 0; }
    DeviceView region(SlotHandle, uint32_t, uint32_t) const override { return {}; }
    DeviceView page_table(SlotHandle) const override { return {}; }
    KvLayerSlabs kv_layer(uint32_t) const override { return {}; }
    Status open_verify(SlotHandle, uint32_t) override { return Status::Ok(); }
    void   commit_open(SlotHandle, uint32_t) noexcept override {}
    void   truncate(SlotHandle, uint32_t) noexcept override {}
    Status lookup_and_restore(SlotHandle, HipStream&, std::span<const int32_t>, PrefixMatch*) override {
        return Status::Ok();
    }
    Status capture_snapshot(SlotHandle, HipStream&, std::span<const int32_t>) override { return Status::Ok(); }
    PoolTelemetry telemetry() const noexcept override { return {}; }

private:
    StateLayout layout_;
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
void test_probe_model(const fs::path& root) {
    ModelProbe p;

    // Argument validation / missing path.
    CHECK(probe_model("", &p).code == ErrorCode::InvalidArgument);
    CHECK(probe_model((root / "nope").string(), &p).code == ErrorCode::IoError);
    CHECK(probe_model((root / "x").string(), nullptr).code == ErrorCode::InvalidArgument);

    // .dynamo magic.
    const fs::path dyn = root / "model.dynamo";
    write_file(dyn, std::string("DYNAMO01") + std::string(4096, '\0'));
    Status st = probe_model(dyn.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Inkling2);
    CHECK(p.kind == CheckpointKind::Dynamo);
    CHECK(p.model_type == "inkling2_loop");
    CHECK(p.root == dyn.string());

    // FITQ file.
    const fs::path fitq = root / "m.fitq";
    write_file(fitq, make_fitq_bytes("inkling2_loop"));
    st = probe_model(fitq.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Inkling2);
    CHECK(p.kind == CheckpointKind::Fitq);
    CHECK(p.root == fitq.string());

    // FITQ directory with exactly one *.fitq.
    const fs::path fitq_dir = root / "fitq_dir";
    write_file(fitq_dir / "weights.fitq", make_fitq_bytes("qwen4_moe"));
    st = probe_model(fitq_dir.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Qwen4);
    CHECK(p.kind == CheckpointKind::Fitq);
    CHECK(p.root == (fitq_dir / "weights.fitq").string());

    // FITQ with unknown model_type -> Unsupported; two *.fitq in a dir -> Unsupported.
    const fs::path fitq_bad = root / "bad.fitq";
    write_file(fitq_bad, make_fitq_bytes("llama"));
    CHECK(probe_model(fitq_bad.string(), &p).code == ErrorCode::Unsupported);
    const fs::path fitq_two = root / "fitq_two";
    write_file(fitq_two / "a.fitq", make_fitq_bytes("qwen4_moe"));
    write_file(fitq_two / "b.fitq", make_fitq_bytes("qwen4_moe"));
    CHECK(probe_model(fitq_two.string(), &p).code == ErrorCode::Unsupported);

    // HF config.json: qwen4_moe, qwen4_moe_text, text_config fallback, inkling2_loop.
    const fs::path hf1 = root / "hf1";
    write_file(hf1 / "config.json", "{\"model_type\": \"qwen4_moe\", \"hidden_size\": 4096}");
    st = probe_model(hf1.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Qwen4);
    CHECK(p.kind == CheckpointKind::HfSafetensors);
    CHECK(p.model_type == "qwen4_moe");
    CHECK(p.root == hf1.string());

    const fs::path hf2 = root / "hf2";
    write_file(hf2 / "config.json", "{\"model_type\": \"qwen4_moe_text\"}");
    st = probe_model(hf2.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Qwen4);
    CHECK(p.model_type == "qwen4_moe_text");

    const fs::path hf3 = root / "hf3";
    write_file(hf3 / "config.json",
               "{\"model_type\": \"qwen4_vl\", \"text_config\": {\"model_type\": \"qwen4_moe_text\", \"x\": 1}}");
    st = probe_model(hf3.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Qwen4);
    CHECK(p.model_type == "qwen4_moe_text");

    const fs::path hf4 = root / "hf4";
    write_file(hf4 / "config.json", "{\"model_type\": \"inkling2_loop\"}");
    st = probe_model(hf4.string(), &p);
    CHECK(st.ok());
    CHECK(p.arch == ModelArch::Inkling2);
    CHECK(p.kind == CheckpointKind::HfSafetensors);

    // Unsupported inputs (never guess).
    const fs::path hf5 = root / "hf5";
    write_file(hf5 / "config.json", "{\"model_type\": \"llama\"}");
    CHECK(probe_model(hf5.string(), &p).code == ErrorCode::Unsupported);
    const fs::path hf6 = root / "hf6";
    write_file(hf6 / "config.json", "{not json");
    CHECK(!probe_model(hf6.string(), &p).ok());
    const fs::path empty_dir = root / "empty_dir";
    fs::create_directories(empty_dir);
    CHECK(probe_model(empty_dir.string(), &p).code == ErrorCode::Unsupported);
    const fs::path junk = root / "junk.bin";
    write_file(junk, "this is not a model checkpoint");
    CHECK(probe_model(junk.string(), &p).code == ErrorCode::Unsupported);
}

void test_registry_and_engine_create(const fs::path& root) {
    ModelRegistry reg; // local instance (the global one is exercised below)
    ModelProbe    probe;
    probe.arch = ModelArch::Qwen4;

    CHECK(!reg.has_graph(ModelArch::Qwen4));
    CHECK(!reg.has_engine(ModelArch::Qwen4));

    std::unique_ptr<IModelGraph> graph;
    CHECK(reg.create_graph(probe, &graph).code == ErrorCode::Unsupported);
    CHECK(reg.create_graph(probe, nullptr).code == ErrorCode::InvalidArgument);
    std::unique_ptr<Engine> eng;
    CHECK(reg.create_engine(probe, EngineConfig{}, &eng).code == ErrorCode::Unsupported);
    CHECK(reg.create_engine(probe, EngineConfig{}, nullptr).code == ErrorCode::InvalidArgument);

    reg.add_graph(ModelArch::Qwen4, &fake_graph_factory);
    reg.add_engine(ModelArch::Qwen4, &fake_engine_factory);
    CHECK(reg.has_graph(ModelArch::Qwen4));
    CHECK(reg.has_engine(ModelArch::Qwen4));
    CHECK(!reg.has_graph(ModelArch::Inkling2));

    CHECK(reg.create_graph(probe, &graph).ok());
    CHECK(graph != nullptr && graph->arch() == ModelArch::Qwen4);
    CHECK(reg.create_engine(probe, EngineConfig{}, &eng).ok());
    CHECK(eng != nullptr && eng->is_ready());

    ModelProbe other;
    other.arch = ModelArch::Inkling2;
    CHECK(reg.create_graph(other, &graph).code == ErrorCode::Unsupported);

    CHECK(model_arch_name(ModelArch::Inkling2) == "inkling2");
    CHECK(model_arch_name(ModelArch::Qwen4) == "qwen4");
    CHECK(model_arch_name(ModelArch::NemoChonk) == "nemochonk");
    ModelArch parsed{};
    CHECK(parse_model_arch("qwen4", &parsed) && parsed == ModelArch::Qwen4);
    CHECK(parse_model_arch("nemochonk", &parsed) && parsed == ModelArch::NemoChonk);
    CHECK(model_arch_name(ModelArch::MuseGlimmer) == "muse_glimmer");
    CHECK(parse_model_arch("muse_glimmer", &parsed) && parsed == ModelArch::MuseGlimmer);
    CHECK(!parse_model_arch("llama", &parsed));

    // muse_glimmer config.json: top-level or nested text_config model_type; no engine is registered for it yet.
    const fs::path mg_dir = root / "muse_glimmer_dir";
    for (const char* json : {"{\"model_type\": \"muse_glimmer\"}",
                             "{\"model_type\": \"wrapper\", \"text_config\": {\"model_type\": \"muse_glimmer_text\"}}"}) {
        write_file(mg_dir / "config.json", json);
        ModelProbe mg_probe;
        CHECK(probe_model(mg_dir.string(), &mg_probe).ok());
        CHECK(mg_probe.arch == ModelArch::MuseGlimmer);
        CHECK(mg_probe.kind == CheckpointKind::HfSafetensors);
        std::unique_ptr<Engine> mg_engine;
        CHECK(reg.create_engine(mg_probe, EngineConfig{}, &mg_engine).code == ErrorCode::Unsupported);
    }

    // params.json (Mistral consolidated NemoChonk probe)
    const fs::path nc_dir = root / "nemochonk_dir";
    write_file(nc_dir / "params.json",
               "{\"dim\": 3072, \"hybrid_layer_pattern\": \"M-M*E\", \"gdp\": {\"num_householder\": 3}}");
    ModelProbe nc_probe;
    const Status nc_st = probe_model(nc_dir.string(), &nc_probe);
    CHECK(nc_st.ok());
    CHECK(nc_probe.arch == ModelArch::NemoChonk);
    CHECK(nc_probe.kind == CheckpointKind::HfSafetensors);
    CHECK(nc_probe.model_type == "nemochonk");

    // Engine::create: probe + global registry.
    const fs::path dyn = root / "engine_model.dynamo";
    write_file(dyn, std::string("DYNAMO01") + std::string(64, '\0'));
    EngineConfig cfg;
    cfg.model_path = dyn.string();

    std::unique_ptr<Engine> created;
    CHECK(Engine::create(cfg, nullptr).code == ErrorCode::InvalidArgument);
    CHECK(Engine::create(cfg, &created).code == ErrorCode::Unsupported); // nothing registered yet
    CHECK(created == nullptr);

    ModelRegistry::global().add_engine(ModelArch::Inkling2, &fake_engine_factory);
    CHECK(Engine::create(cfg, &created).ok());
    CHECK(created != nullptr);

    cfg.model_path = (root / "missing").string();
    CHECK(!Engine::create(cfg, &created).ok());
    CHECK(created == nullptr);
}

constexpr const char* kTwoTensorHeader =
    "{\"__metadata__\":{\"format\":\"pt\"},"
    "\"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
    "\"b\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[16,19]}}";

std::string two_tensor_data() {
    std::string d;
    for (int i = 0; i < 19; ++i) d.push_back(static_cast<char>(i + 1));
    return d;
}

void test_safetensors(const fs::path& root) {
    // Single file.
    const fs::path f = root / "one.safetensors";
    const std::string header = kTwoTensorHeader;
    write_file(f, make_safetensors(header, two_tensor_data()));

    SafetensorsIndex idx;
    Status st = SafetensorsIndex::load_file_header(f.string(), &idx);
    CHECK(st.ok());
    CHECK(idx.size() == 2);
    CHECK(idx.files().size() == 1);
    CHECK(idx.files()[0].header_bytes == header.size());
    CHECK(idx.files()[0].data_offset == 8 + header.size());
    CHECK(idx.files()[0].num_tensors == 2);
    CHECK(idx.files()[0].metadata.count("format") == 1 && idx.files()[0].metadata.at("format") == "pt");
    CHECK(idx.total_tensor_bytes() == 19);

    const SafetensorsTensorInfo* a = idx.find("a");
    const SafetensorsTensorInfo* b = idx.find("b");
    CHECK(a != nullptr && b != nullptr);
    CHECK(idx.find("zzz") == nullptr);
    if (a != nullptr && b != nullptr) {
        CHECK(a->dtype == SafetensorsDType::F32);
        CHECK(a->shape.size() == 2 && a->shape[0] == 2 && a->shape[1] == 2);
        CHECK(a->numel() == 4 && a->nbytes() == 16);
        CHECK(a->file_offset == 8 + header.size());
        CHECK(b->dtype == SafetensorsDType::U8);
        CHECK(b->data_begin == 16 && b->data_end == 19);

        uint8_t buf[16] = {};
        CHECK(idx.pread_tensor(*a, buf, 16).ok());
        bool same = true;
        for (int i = 0; i < 16; ++i) same = same && buf[i] == static_cast<uint8_t>(i + 1);
        CHECK(same);

        uint8_t part[2] = {};
        CHECK(idx.pread_tensor(*b, part, 2, 1).ok());
        CHECK(part[0] == 18 && part[1] == 19);

        CHECK(idx.pread_tensor(*b, part, 4).code == ErrorCode::InvalidArgument);        // too many bytes
        CHECK(idx.pread_tensor(*b, part, 1, 3).code == ErrorCode::InvalidArgument);     // offset at end + 1 byte
        CHECK(idx.pread_tensor(*b, part, 0, 3).ok());                                   // empty read at the end
    }

    // Move keeps the fd alive.
    SafetensorsIndex moved(std::move(idx));
    const SafetensorsTensorInfo* a2 = moved.find("a");
    CHECK(a2 != nullptr && idx.size() == 0);
    if (a2 != nullptr) {
        uint8_t one = 0;
        CHECK(moved.pread_tensor(*a2, &one, 1, 0).ok() && one == 1);
    }

    // Bad dtype.
    const fs::path bad_dtype = root / "bad_dtype.safetensors";
    write_file(bad_dtype, make_safetensors(
        "{\"x\":{\"dtype\":\"F7\",\"shape\":[1],\"data_offsets\":[0,1]}}", "z"));
    SafetensorsIndex bad;
    CHECK(SafetensorsIndex::load_file_header(bad_dtype.string(), &bad).code == ErrorCode::FormatError);

    // Size mismatch (F32 [2] needs 8 bytes, not 4).
    const fs::path bad_size = root / "bad_size.safetensors";
    write_file(bad_size, make_safetensors(
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}", std::string(8, 'x')));
    CHECK(SafetensorsIndex::load_file_header(bad_size.string(), &bad).code == ErrorCode::FormatError);

    // Out-of-bounds offsets.
    const fs::path bad_oob = root / "bad_oob.safetensors";
    write_file(bad_oob, make_safetensors(
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[100],\"data_offsets\":[0,100]}}", std::string(8, 'x')));
    CHECK(SafetensorsIndex::load_file_header(bad_oob.string(), &bad).code == ErrorCode::FormatError);

    // Overlapping tensors.
    const fs::path bad_overlap = root / "bad_overlap.safetensors";
    write_file(bad_overlap, make_safetensors(
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},"
        "\"y\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[2,6]}}", std::string(8, 'x')));
    CHECK(SafetensorsIndex::load_file_header(bad_overlap.string(), &bad).code == ErrorCode::FormatError);

    // Absurd / truncated header length.
    {
        std::string s;
        append_u64_le(&s, 1ULL << 40);
        s += "{}";
        const fs::path big = root / "bad_len.safetensors";
        write_file(big, s);
        CHECK(SafetensorsIndex::load_file_header(big.string(), &bad).code == ErrorCode::FormatError);
    }
    // Malformed JSON.
    const fs::path bad_json = root / "bad_json.safetensors";
    write_file(bad_json, make_safetensors("{\"x\": ", ""));
    CHECK(SafetensorsIndex::load_file_header(bad_json.string(), &bad).code == ErrorCode::FormatError);
    // Missing file.
    CHECK(SafetensorsIndex::load_file_header((root / "missing.safetensors").string(), &bad).code ==
          ErrorCode::IoError);

    // Directory without an index: every *.safetensors in lexicographic order.
    const fs::path d1 = root / "dir_plain";
    write_file(d1 / "model-00002.safetensors", make_safetensors(
        "{\"t2\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}", "ab"));
    write_file(d1 / "model-00001.safetensors", make_safetensors(
        "{\"t1\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}", "cd"));
    SafetensorsIndex dir;
    st = SafetensorsIndex::load_directory_index(d1.string(), &dir);
    CHECK(st.ok());
    CHECK(dir.size() == 2 && dir.files().size() == 2);
    const SafetensorsTensorInfo* t1 = dir.find("t1");
    const SafetensorsTensorInfo* t2 = dir.find("t2");
    CHECK(t1 != nullptr && t2 != nullptr);
    if (t1 != nullptr && t2 != nullptr) {
        CHECK(t1->file_index == 0 && t2->file_index == 1);
        char c2[2] = {};
        CHECK(dir.pread_tensor(*t2, c2, 2).ok() && c2[0] == 'a' && c2[1] == 'b');
    }

    // Directory with a consistent index.json.
    const fs::path d2 = root / "dir_index";
    write_file(d2 / "s1.safetensors", make_safetensors(
        "{\"p\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", "p"));
    write_file(d2 / "s2.safetensors", make_safetensors(
        "{\"q\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", "q"));
    write_file(d2 / "model.safetensors.index.json",
               "{\"metadata\":{},\"weight_map\":{\"p\":\"s1.safetensors\",\"q\":\"s2.safetensors\"}}");
    SafetensorsIndex dir2;
    CHECK(SafetensorsIndex::load_directory_index(d2.string(), &dir2).ok());
    CHECK(dir2.size() == 2);

    // Index that disagrees with the shards -> FormatError.
    write_file(d2 / "model.safetensors.index.json",
               "{\"weight_map\":{\"p\":\"s2.safetensors\",\"q\":\"s2.safetensors\"}}");
    SafetensorsIndex dir3;
    CHECK(SafetensorsIndex::load_directory_index(d2.string(), &dir3).code == ErrorCode::FormatError);

    // Duplicate tensor name across shards -> FormatError.
    const fs::path d3 = root / "dir_dup";
    write_file(d3 / "a.safetensors", make_safetensors(
        "{\"same\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", "a"));
    write_file(d3 / "b.safetensors", make_safetensors(
        "{\"same\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", "b"));
    CHECK(SafetensorsIndex::load_directory_index(d3.string(), &dir3).code == ErrorCode::FormatError);

    // Empty directory.
    const fs::path d4 = root / "dir_empty";
    fs::create_directories(d4);
    CHECK(!SafetensorsIndex::load_directory_index(d4.string(), &dir3).ok());
}

void test_suffix_automaton() {
    auto sa = SuffixAutomaton::create(/*min_ngram=*/6, /*confident_match=*/24, /*max_copy_k=*/16, /*cooldown=*/16);
    CHECK(sa != nullptr);

    int32_t out[16] = {};
    CHECK(sa->propose(out, 8) == 0); // empty history

    const int32_t first[]  = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const int32_t second[] = {1, 2, 3, 4, 5, 6};
    sa->ingest(first, 10);
    CHECK(sa->propose(out, 8) == 0); // no repeated suffix yet
    sa->ingest(second, 6);
    const uint32_t n = sa->propose(out, 8);
    CHECK(n >= 4);
    if (n >= 4) {
        CHECK(out[0] == 7 && out[1] == 8 && out[2] == 9 && out[3] == 10);
    }
    CHECK(sa->propose(out, 2) <= 2);
    CHECK(sa->propose(out, 0) == 0);

    // Two consecutive full rejects trigger the cooldown: low-confidence proposals stop.
    sa->record_outcome(n, 0);
    sa->record_outcome(n, 0);
    CHECK(sa->propose(out, 8) == 0);
    sa->record_outcome(0, 0); // cooldown ticks down on empty proposals
    sa->reset();
    CHECK(sa->propose(out, 8) == 0);

    // Stop tokens truncate the proposal strictly before the stop id.
    const int32_t stops[] = {9};
    auto sb = create_suffix_automaton_with_stop(6, 24, 16, 16, std::span<const int32_t>(stops));
    sb->ingest(first, 10);
    sb->ingest(second, 6);
    const uint32_t m = sb->propose(out, 8);
    CHECK(m == 2);
    if (m == 2) CHECK(out[0] == 7 && out[1] == 8);

    // ISpecDrafter wrapper metadata.
    SpecConfig cfg;
    auto drafter = make_suffix_automaton_drafter(cfg);
    CHECK(drafter != nullptr);
    if (drafter != nullptr) {
        CHECK(drafter->kind() == DrafterKind::SuffixAutomaton);
        CHECK(drafter->max_draft() == cfg.suffix_max_k);
        std::vector<SlotRegionDesc> regions;
        drafter->append_state_regions(&regions);
        CHECK(regions.empty());
    }
}

void test_adaptive_spec() {
    AdaptiveSpecState s;
    SpecConfig        cfg;

    // Invalid samples are ignored.
    s.update(0, 5.0);
    s.update(2, 0.0);
    s.update(2, -1.0);
    CHECK(s.samples == 0);

    s.update(1, 10.0);
    CHECK(s.samples == 1 && s.t1_ms_ema == 10.0);
    s.update(4, 20.0); // ratio 2.0 -> slope (2-1)/3
    CHECK(s.samples == 2);
    CHECK(s.row_slope_r > 0.16 && s.row_slope_r < 0.33);
    const float cut = s.recommended_cut(cfg);
    CHECK(cut >= 0.30f && cut <= 0.80f);
    CHECK(cut == s.current_cut);

    cfg.adaptive_cut = false;
    cfg.fixed_cut    = 0.42f;
    CHECK(s.recommended_cut(cfg) == 0.42f);

    AdaptiveSpecState fresh;
    SpecConfig        adaptive;
    CHECK(fresh.recommended_cut(adaptive) == 0.50f);
}

void test_state_layout() {
    StateLayout layout;
    CHECK(layout.kv_layers == 0 && layout.page_tokens == 256 && layout.max_spec_rows == 1);
    CHECK(std::memcmp(layout.ssd_page_magic, "IDKP", 4) == 0);
    CHECK(std::memcmp(layout.ssd_snapshot_magic, "IDKT", 4) == 0);

    SlotRegionDesc gdn;
    gdn.name            = "gdn_state";
    gdn.bytes_per_slot  = 30ULL * 32 * 128 * 128 * 4;
    gdn.snapshot        = true;
    gdn.spec_versioned  = true;
    SlotRegionDesc ngram;
    ngram.name           = "ngram_ctx";
    ngram.bytes_per_slot = 16;
    layout.regions       = {gdn, ngram};
    layout.kv_layers     = 10;
    layout.kv_heads      = 2;
    layout.head_dim      = 256;
    layout.max_spec_rows = 4;

    FakePool pool(layout);
    CHECK(pool.find_region("gdn_state") == 0);
    CHECK(pool.find_region("ngram_ctx") == 1);
    CHECK(pool.find_region("nope") == kInvalidRegionId);
    CHECK(pool.layout().regions[0].alignment >= kDeviceArenaAlign);
    CHECK(pool.legacy_kv_cache_manager() == nullptr);

    SlotHandle h;
    CHECK(!h.valid());
    CHECK(pool.acquire_slot(7, &h).ok());
    CHECK(h.valid() && h.seq_id == 7);
    SlotHandle h2 = h;
    CHECK(h == h2);
    CHECK(pool.legacy_slot_state(h) == nullptr);
}

// ---- SafetensorsIndex::stream_tensor_2d_cols_to_device (CPU fake stream; no HIP / /dev/kfd) ----

class FakeEvent final : public HipEvent {
public:
    Status synchronize() const override { return Status::Ok(); }
    bool   query_complete() const noexcept override { return true; }
    void*  native_handle() const noexcept override { return nullptr; }
};

// "Device" memory is plain host memory: upload_async is a memcpy, so packed windows are verifiable.
class FakeStream final : public HipStream {
public:
    int uploads = 0;
    void*   native_handle() const noexcept override { return nullptr; }
    int32_t device_id() const noexcept override { return 0; }
    Status create_event(bool, std::unique_ptr<HipEvent>* out) const override {
        *out = std::make_unique<FakeEvent>();
        return Status::Ok();
    }
    Status upload_sync(const void* src, const DeviceView& dst, uint64_t n) override {
        std::memcpy(dst.dev_ptr, src, n);
        return Status::Ok();
    }
    Status upload_async(const PinnedView& src, const DeviceView& dst, uint64_t n) override {
        ++uploads;
        std::memcpy(dst.dev_ptr, src.host_ptr, n);
        return Status::Ok();
    }
    Status download_sync(const DeviceView&, void*, uint64_t) override { return Status::Ok(); }
    Status download_async(const DeviceView&, const PinnedView&, uint64_t) override { return Status::Ok(); }
    Status copy_d2d_async(const DeviceView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status memset_async(const DeviceView&, uint8_t, uint64_t) override { return Status::Ok(); }
    Status record_event(const HipEvent&) override { return Status::Ok(); }
    Status wait_event(const HipEvent&) override { return Status::Ok(); }
    Status synchronize() override { return Status::Ok(); }
    Status begin_capture() override { return Status::Ok(); }
    Status end_capture(std::unique_ptr<HipGraphExec>*) override { return Status::Ok(); }
    bool   is_capturing() const noexcept override { return false; }
    Status launch_graph(const HipGraphExec&) override { return Status::Ok(); }
};

void test_safetensors_2d_cols(const fs::path& root) {
    constexpr uint64_t R = 6, C = 8;
    std::string data(R * C, '\0');
    for (uint64_t i = 0; i < data.size(); ++i) data[i] = static_cast<char>(i);
    const fs::path f = root / "mat.safetensors";
    write_file(f, make_safetensors(
        "{\"m\":{\"dtype\":\"U8\",\"shape\":[6,8],\"data_offsets\":[0,48]},"
        "\"v\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[48,52]}}", data + std::string(4, 'v')));
    SafetensorsIndex idx;
    CHECK(SafetensorsIndex::load_file_header(f.string(), &idx).ok());
    const SafetensorsTensorInfo* m = idx.find("m");
    const SafetensorsTensorInfo* v = idx.find("v");
    CHECK(m != nullptr && v != nullptr);
    if (m == nullptr || v == nullptr) return;
    CHECK(m->shape.size() == 2 && m->shape[0] == R && m->shape[1] == C && m->nbytes() == R * C);

    FakeStream stream;
    std::vector<uint8_t> stage_buf(16), out(R * C, 0xEE);
    const PinnedView stg{stage_buf.data(), stage_buf.size()};
    const DeviceView dst{out.data(), out.size()};
    auto code = [&](const SafetensorsTensorInfo& t, uint64_t rb, uint64_t rc, uint64_t cb, uint64_t cc,
                    uint64_t eb, const PinnedView& s, const DeviceView& d) {
        return idx.stream_tensor_2d_cols_to_device(t, stream, s, d, rb, rc, cb, cc, eb).code;
    };
    const auto IA = ErrorCode::InvalidArgument;

    // Argument / range validation (all rejected before any I/O or upload).
    CHECK(code(*v, 0, 1, 0, 1, 1, stg, dst) == IA);              // rank 1
    CHECK(code(*m, 0, 1, 0, 1, 2, stg, dst) == IA);              // elem_bytes != dtype size
    CHECK(code(*m, 0, 1, 0, 1, 0, stg, dst) == IA);              // elem_bytes == 0
    CHECK(code(*m, 7, 0, 0, 1, 1, stg, dst) == IA);              // row_begin > rows
    CHECK(code(*m, 5, 2, 0, 1, 1, stg, dst) == IA);              // rows overflow
    CHECK(code(*m, 0, 1, 9, 0, 1, stg, dst) == IA);              // col_begin > cols
    CHECK(code(*m, 0, 1, 6, 3, 1, stg, dst) == IA);              // cols overflow
    CHECK(code(*m, UINT64_MAX, 2, 0, 1, 1, stg, dst) == IA);     // wraparound-safe
    CHECK(code(*m, 0, 2, UINT64_MAX, 2, 1, stg, dst) == IA);
    CHECK(code(*m, 0, 2, 0, UINT64_MAX, 1, stg, dst) == IA);
    CHECK(code(*m, 0, 2, 2, 3, 1, stg, DeviceView{out.data(), 5}) == IA);        // dst too small (needs 6)
    CHECK(code(*m, 0, 2, 2, 3, 1, stg, DeviceView{}) == IA);                     // invalid dst
    CHECK(code(*m, 0, 2, 2, 3, 1, PinnedView{}, dst) == IA);                     // no staging
    CHECK(code(*m, 0, 2, 2, 3, 1, PinnedView{stage_buf.data(), 1}, dst) == IA);  // staging < 2 B
    CHECK(stream.uploads == 0);

    // Empty windows are no-ops (even with invalid dst/staging).
    CHECK(idx.stream_tensor_2d_cols_to_device(*m, stream, PinnedView{}, DeviceView{}, 1, 0, 0, 4, 1).ok());
    CHECK(idx.stream_tensor_2d_cols_to_device(*m, stream, PinnedView{}, DeviceView{}, 1, 2, 3, 0, 1).ok());
    CHECK(stream.uploads == 0);

    auto expect_window = [&](uint64_t rb, uint64_t rc, uint64_t cb, uint64_t cc, uint64_t staging_bytes) {
        std::fill(out.begin(), out.end(), 0xEE);
        const PinnedView s{stage_buf.data(), staging_bytes};
        Status st = idx.stream_tensor_2d_cols_to_device(*m, stream, s, dst, rb, rc, cb, cc, 1);
        bool ok = st.ok();
        for (uint64_t r = 0; ok && r < rc; ++r)
            for (uint64_t c = 0; c < cc; ++c)
                ok = ok && out[r * cc + c] == static_cast<uint8_t>((rb + r) * C + cb + c);
        for (uint64_t i = rc * cc; ok && i < out.size(); ++i) ok = ok && out[i] == 0xEE;  // no overrun
        CHECK(ok);
    };
    expect_window(0, 6, 4, 4, 16);   // TP rank-1 half (block mode, 1 row per staging half)
    expect_window(0, 6, 0, 4, 16);   // TP rank-0 half
    expect_window(1, 3, 2, 3, 16);   // interior window
    expect_window(0, 6, 0, 8, 16);   // full width -> contiguous path
    expect_window(2, 1, 7, 1, 16);   // single element
    expect_window(0, 6, 2, 5, 8);    // row (8 B) > half (4 B): per-row window mode, split across halves
    expect_window(0, 6, 1, 6, 4);    // tiny staging, windows split across halves
}

} // namespace

int main() {
    const fs::path root = make_temp_dir();

    test_probe_model(root);
    test_registry_and_engine_create(root);
    test_safetensors(root);
    test_safetensors_2d_cols(root);
    test_suffix_automaton();
    test_adaptive_spec();
    test_state_layout();

    std::error_code ec;
    fs::remove_all(root, ec);

    if (g_failures != 0) {
        std::fprintf(stderr, "test_core_runtime: %d of %d checks FAILED\n", g_failures, g_checks);
        return 1;
    }
    std::printf("test_core_runtime: all %d checks passed\n", g_checks);
    return 0;
}
