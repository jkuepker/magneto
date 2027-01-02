// R2 adversarial regression: the FITQ loader must reject any tensor whose kind / dtype / shape differs from the
// architectural contract with `FormatError`, before host transposes or VRAM planning. Runs CPU-only
// (`device == nullptr`) on a full-size synthetic container whose payload is a sparse file of zeros.

#include "magneto/fitq.hpp"
#include "weights_vram.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace magneto;
namespace fs = std::filesystem;

#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

struct Rec {
    std::string           kind;  // exact | plain8 | int8row | packed | signs
    std::string           dtype; // exact only
    std::vector<uint64_t> shape;
    uint32_t              rot_in               = 1;
    std::string           sign_in              = {};
    uint32_t              block                = 1; // signs only
    uint64_t              bits_nbytes_override = 0; // signs only: non-zero overrides canonical bits size
};
using Model = std::map<std::string, Rec>;

Model make_model() {
    constexpr uint64_t D = 2304, KV = 1024, Q = 3072, R = 384, V = 201024;
    Model m;
    const auto ex = [&](const std::string& n, const char* dt, std::vector<uint64_t> s) {
        m[n] = {"exact", dt, std::move(s)};
    };
    const auto p8 = [&](const std::string& n, uint64_t r, uint64_t c) { m[n] = {"plain8", "", {r, c}}; };
    m["model.llm.embed.weight"] = {"int8row", "", {V, D}};
    p8("model.llm.unembed.weight", V, D);
    ex("model.llm.embed_norm.weight", "BF16", {D});
    ex("model.llm.norm.weight", "BF16", {D});
    ex("model.llm.attn_res.output_query", "F32", {D});
    ex("model.llm.middle_cycle_cross_pass_queries", "F32", {24, D});
    ex("model.llm.middle_cycle_cross_pass_kv_queries", "F32", {24, D});
    for (int i = 0; i < 23; ++i) ex("model.llm.attn_res.attn_queries." + std::to_string(i), "F32", {D});
    for (int l = 0; l < 24; ++l) {
        ex("model.llm.attn_res.mlp_queries." + std::to_string(l), "F32", {D});
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        p8(p + "attn.wq_du.weight", Q, D);
        p8(p + "attn.gate_attn.weight", Q, D);
        p8(p + "attn.wk_dv.weight", KV, D);
        p8(p + "attn.wv_dv.weight", KV, D);
        p8(p + "attn.wr_du.weight", R, D);
        p8(p + "attn.wo_ud.weight", D, Q);
        ex(p + "attn.attn_sink_proj.weight", "BF16", {24, D});
        ex(p + "attn.q_l2_clip.scale", "BF16", {24, 128});
        ex(p + "attn.rel_l2_clip.scale", "BF16", {24, 16});
        ex(p + "attn.rel_logits_proj.proj", "BF16", {16, 1024});
        ex(p + "attn_sconv.weight", "BF16", {D, 1, 4});
        ex(p + "mlp_sconv.weight", "BF16", {D, 1, 4});
        ex(p + "mlp_norm.weight", "BF16", {D});
        ex(p + "mlp.gate.weight", "BF16", {128, D});
        ex(p + "mlp.gate.bias", "F32", {128});
        if (l % 6 == 5) {
            for (const char* n : {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"}) {
                ex(p + n, "BF16", {D});
            }
            for (const char* kv : {"k", "v"}) {
                ex(p + "attn." + kv + "_sconv.static_w", "BF16", {4, KV});
                ex(p + "attn." + kv + "_sconv.weight_proj", "BF16", {32, D});
            }
        } else {
            ex(p + "attn_norm.weight", "BF16", {D});
            ex(p + "attn.k_sconv.weight", "BF16", {KV, 1, 4});
            ex(p + "attn.v_sconv.weight", "BF16", {KV, 1, 4});
        }
        if (l >= 6 && l < 18) {
            for (const char* c : {"attn", "k", "v", "mlp"}) {
                const std::string cp = p + "controllers." + c + ".";
                ex(cp + "down_weight", "BF16", {64, 2 * D});
                ex(cp + "gain_weight", "BF16", {D, 64});
                ex(cp + "forget_weight", "BF16", {D, 64});
            }
        }
        for (int e = 0; e < 128; ++e) {
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            m[ep + "gate_up"] = {"packed", "", {2304, D}};
            m[ep + "down"] = {"packed", "", {D, 1152}};
        }
    }
    return m;
}

uint64_t numel(const Rec& r) {
    uint64_t n = 1;
    for (const uint64_t x : r.shape) n *= x;
    return n;
}

// Part name -> byte length, in name order (the canonical payload order).
std::vector<std::pair<std::string, uint64_t>> parts_of(const Rec& r) {
    if (r.kind == "exact") return {{"data", numel(r) * (r.dtype == "F32" ? 4u : 2u)}};
    if (r.kind == "plain8") return {{"s_row", 2 * r.shape[0]}, {"u8", numel(r)}};
    if (r.kind == "int8row") return {{"scale", 2 * r.shape[0]}, {"u8", numel(r)}};
    if (r.kind == "signs") {
        const uint64_t nbytes = r.bits_nbytes_override > 0 ? r.bits_nbytes_override : ((r.shape[0] + 31u) / 32u) * 4u;
        return {{"bits", nbytes}};
    }
    return {{"s_row", 2 * r.shape[0]}, {"streams", (r.shape[0] / 16) * (r.shape[1] / 16) * 24 * 4}};
}

void write_container(const fs::path& path, const Model& m) {
    std::string ts = "{", rs = "{";
    uint64_t end = 0;
    const std::string zeros(64, '0');
    for (const auto& [name, r] : m) {
        if (ts.size() > 1) {
            ts += ",";
            rs += ",";
        }
        ts += "\"" + name + "\":\"" + zeros + "\"";
        std::string shape;
        for (const uint64_t x : r.shape) shape += (shape.empty() ? "" : ",") + std::to_string(x);
        rs += "\"" + name + "\":{\"kind\":\"" + r.kind + "\",\"layer\":-1,\"role\":\"x\",\"shape\":[" + shape + "]";
        if (r.kind == "exact") rs += ",\"dtype\":\"" + r.dtype + "\"";
        if (r.kind == "signs") rs += ",\"n\":" + std::to_string(r.shape[0]) + ",\"block\":" + std::to_string(r.block);
        if (r.kind == "plain8" || r.kind == "packed") {
            if (r.rot_in > 1u && !r.sign_in.empty()) {
                rs += ",\"rot_in\":" + std::to_string(r.rot_in) + ",\"rot_out\":1,\"sign_in\":\"" + r.sign_in + "\"";
            } else {
                rs += ",\"rot_in\":1,\"rot_out\":1,\"sign_in\":null";
            }
        }
        if (r.kind == "packed") {
            rs += ",\"L\":32,\"V\":4,\"centre\":126.35546875,\"code\":\"t3\",\"effort\":\"1x\",\"kS\":12,"
                  "\"unit\":0.02089974470436573";
        }
        rs += ",\"parts\":{";
        bool first = true;
        for (const auto& [pname, nbytes] : parts_of(r)) {
            const uint64_t off = (end + 63) & ~uint64_t(63);
            end = off + nbytes;
            rs += std::string(first ? "" : ",") + "\"" + pname + "\":[" + std::to_string(off) + "," +
                  std::to_string(nbytes) + "]";
            first = false;
        }
        rs += "}}";
    }
    ts += "}";
    rs += "}";
    const std::string w_in = "{\"tensor_sha256\":" + ts + ",\"tensors\":" + rs + "}";
    const std::string w_sha = fitq_sha256_hex(w_in.data(), w_in.size());
    const auto header = [&](const std::string& sig) {
        return "{\"format\":\"FITQ\",\"meta\":{\"activation_route\":\"a8\",\"names\":{\"embedding\":"
               "\"model.llm.embed.weight\",\"experts\":\"mlp.experts\",\"head\":\"model.llm.unembed.weight\","
               "\"layers\":\"layers.\"},\"partial\":null,\"signature\":\"" +
               sig + "\",\"snapshot\":\"1.0\",\"tensor_sha256\":" + ts + ",\"weights_sha256\":\"" + w_sha +
               "\"},\"tensors\":" + rs + ",\"version\":1}";
    };
    const std::string h0 = header(zeros);
    std::string h = header(fitq_sha256_hex(h0.data(), h0.size()));
    h.resize(((16 + h.size() + 63) & ~size_t(63)) - 16, ' ');
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        const uint32_t version = 1;
        const uint64_t H = h.size();
        f.write("FITQ", 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&H), 8);
        f.write(h.data(), static_cast<std::streamsize>(h.size()));
        CHECK(f.good());
    }
    fs::resize_file(path, 16 + h.size() + end); // sparse: no payload blocks are written or read
}

Status load(const fs::path& path) {
    WeightLoadOptions opts{};
    std::unique_ptr<DynamoWeightsVram> out;
    const Status st = DynamoWeightsVram::load(path.string(), nullptr, opts, &out);
    CHECK(st.ok() == (out != nullptr));
    return st;
}

enum class Mutation { Dtype, ShrinkFirst, ShrinkLast, GrowFirst };

bool apply(Rec& r, Mutation mu) {
    const bool p8 = r.kind == "plain8";
    switch (mu) {
        case Mutation::Dtype:
            if (r.kind != "exact") return false;
            r.dtype = (r.dtype == "F32") ? "BF16" : "F32";
            return true;
        case Mutation::ShrinkFirst:
            if (r.shape.front() < 2 || (p8 && r.shape.front() < 32)) return false;
            r.shape.front() = p8 ? r.shape.front() - 16 : r.shape.front() / 2;
            return true;
        case Mutation::ShrinkLast:
            if (r.shape.size() < 2 || r.shape.back() < 2) return false;
            r.shape.back() = p8 ? r.shape.back() - 16 : r.shape.back() / 2;
            return true;
        case Mutation::GrowFirst:
            // `embed` / `unembed` legitimately carry padded rows beyond the real vocabulary.
            if (r.shape.front() == 201024) return false;
            r.shape.front() += p8 ? 16 : 1;
            return true;
    }
    return false;
}

} // namespace

int main() {
    const char* tmp = std::getenv("TMPDIR");
    const fs::path path = fs::path(tmp != nullptr && tmp[0] != '\0' ? tmp : "/tmp") /
                          ("magneto_r2_fitq_" + std::to_string(::getpid()) + ".fitq");
    const Model model = make_model();

    write_container(path, model);
    Status st = load(path);
    if (!st.ok()) std::fprintf(stderr, "baseline: %s\n", st.message.c_str());
    CHECK(st.ok());

    std::vector<std::string> names;
    for (const auto& [name, r] : model) {
        if (r.kind != "packed") names.push_back(name);
    }
    std::mt19937 rng(0x52320004u);
    // Every distinct tensor role at least once, plus random picks across all layers.
    std::vector<std::string> picks;
    for (const auto& n : names) {
        const bool global = n.find("layers.") == std::string::npos;
        const bool sample_layer = n.find("layers.5.") != std::string::npos || n.find("layers.6.") != std::string::npos;
        const bool query_list = n.find("attn_queries.") != std::string::npos ||
                                n.find("mlp_queries.") != std::string::npos;
        if ((global || sample_layer) && !query_list) picks.push_back(n);
    }
    for (int i = 0; i < 40; ++i) picks.push_back(names[rng() % names.size()]);

    int tested = 0;
    for (const auto& name : picks) {
        Model mutated = model;
        Mutation mu = static_cast<Mutation>(rng() % 4u);
        for (int k = 0; !apply(mutated[name], mu); ++k) {
            CHECK(k < 4);
            mu = static_cast<Mutation>((static_cast<int>(mu) + 1) % 4);
        }
        write_container(path, mutated);
        st = load(path);
        if (st.code != ErrorCode::FormatError || st.message.find(name) == std::string::npos ||
            st.message.find("unexpected") == std::string::npos) {
            std::fprintf(stderr, "tensor %s mutation %d -> %s\n", name.c_str(), static_cast<int>(mu),
                         st.message.c_str());
            std::exit(1);
        }
        ++tested;
    }
    // Regression for `require_signs_part`: valid `rot_in > 1` + matching `sign_in` succeeds for both dense `plain8`
    // and MoE `packed` experts, while any `signs_n != cols` or non-canonical `bits` byte count is rejected.
    {
        Model with_signs = model;
        const std::string dense_sig = "model.llm.layers.0.attn.wo_ud.sign_in";
        const std::string moe_sig   = "model.llm.layers.0.mlp.gate_up.sign_in";
        with_signs[dense_sig] = {"signs", "", {3072}, 1, "", 64, 0};
        with_signs["model.llm.layers.0.attn.wo_ud.weight"].rot_in  = 64;
        with_signs["model.llm.layers.0.attn.wo_ud.weight"].sign_in = dense_sig;
        with_signs[moe_sig] = {"signs", "", {2304}, 1, "", 64, 0};
        for (int e = 0; e < 128; ++e) {
            auto& rec = with_signs["model.llm.layers.0.mlp.experts." + std::to_string(e) + ".gate_up"];
            rec.rot_in  = 64;
            rec.sign_in = moe_sig;
        }
        write_container(path, with_signs);
        st = load(path);
        if (!st.ok()) std::fprintf(stderr, "valid sign_in baseline: %s\n", st.message.c_str());
        CHECK(st.ok());

        // Dense sign_in with wrong `signs_n != cols` (1024 vs 3072) must fail with FormatError.
        {
            Model bad = with_signs;
            bad[dense_sig].shape = {1024};
            write_container(path, bad);
            st = load(path);
            CHECK(st.code == ErrorCode::FormatError);
        }
        // MoE sign_in with wrong `signs_n != cols` (1152 vs 2304) must fail with FormatError.
        {
            Model bad = with_signs;
            bad[moe_sig].shape = {1152};
            write_container(path, bad);
            st = load(path);
            CHECK(st.code == ErrorCode::FormatError);
        }
        // Sign_in with wrong `bits` byte count (truncated by 4 B) must fail with FormatError.
        {
            Model bad = with_signs;
            bad[moe_sig].bits_nbytes_override = ((2304u + 31u) / 32u - 1u) * 4u;
            write_container(path, bad);
            st = load(path);
            CHECK(st.code == ErrorCode::FormatError);
        }
    }

    fs::remove(path);
    std::printf("test_r2_fitq_shapes: OK (%d mutations + sign_in checks)\n", tested);
    return 0;
}
