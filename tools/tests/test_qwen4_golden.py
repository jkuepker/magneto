"""CPU unit tests for tools/qwen4_golden.py (torch/safetensors optional: skipped when unavailable)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import qwen4_golden as g  # noqa: E402

M = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9], dtype=np.uint64).view(np.int64)


def _hash(tokens, **kw):
    return g.ple_hash_indices(np.asarray(tokens), M, np.array([0, 100, 200, 300]), np.array([97, 89, 83, 79]),
                              ngram_size=3, heads_per_ngram=2, eos_id=7, **kw)


def test_hash_wrapping_floor_mod_matches_python_ints():
    toks = [3, 11, 5, 7, 2, 9, 4]
    idx = _hash(toks, order="current_first", eos_policy="reset_after", ctx_fill="pad")
    assert idx.shape == (len(toks), 4)
    vs, offs = [97, 89, 83, 79], [0, 100, 200, 300]
    mu = [int(m) & (2**64 - 1) for m in M]
    ctx, saw_negative = [7, 7], False
    for t, tok in enumerate(toks):
        terms = [tok, ctx[0], ctx[1]]
        for head in range(4):
            n = 2 if head < 2 else 3
            x = 0
            for i in range(n):
                x ^= (terms[i] * mu[i]) & (2**64 - 1)  # exact wrapping multiply
            signed = x - 2**64 if x >= 2**63 else x
            saw_negative |= signed < 0
            assert idx[t, head] == signed % vs[head] + offs[head]  # Python floor-mod
        ctx = [tok, ctx[0]]
        if tok == 7:
            ctx = [7, 7]
    assert saw_negative, "test must exercise a negative XOR result"
    assert idx.min() >= 0


def test_hash_variants_differ_and_eos_resets():
    toks = [3, 11, 7, 2, 9]
    a = _hash(toks, order="current_first", eos_policy="reset_after", ctx_fill="pad")
    assert not np.array_equal(a, _hash(toks, order="oldest_first", eos_policy="reset_after", ctx_fill="pad"))
    assert not np.array_equal(a, _hash(toks, order="current_first", eos_policy="reset_at", ctx_fill="pad"))
    # after an EOS, the next token's hash must not depend on tokens before the EOS
    b = _hash([5, 6, 7, 2, 9], order="current_first", eos_policy="reset_after", ctx_fill="pad")
    c = _hash([8, 4, 7, 2, 9], order="current_first", eos_policy="reset_after", ctx_fill="pad")
    assert np.array_equal(b[3:], c[3:])


def test_golden_keys_match_verify_golden():
    assert g.GOLDEN_KEYS["token_ids"].format(i=3) == "ids_3"
    assert g.GOLDEN_KEYS["indices"].format(i=0) == "topk_ids_0"
    assert g.GOLDEN_KEYS["logprobs"].format(i=0) == "topk_logprobs_0"
    assert g.GOLDEN_KEYS["sample_pos"].format(i=1) == "sample_pos_1"
    assert g.GOLDEN_KEYS["per_layer_h"].format(i=1) == "per_layer_h_1"


def test_rms0c_per_stream_weight():
    torch = pytest.importorskip("torch")
    cfg = g.Cfg.from_dict(g.tiny_config_dict())
    m = g.Qwen4RefModel(cfg, None, act_round="none")  # rms0c does not touch the weights
    hc, H = 4, 8
    x, w = torch.randn(3, hc, H), torch.randn(hc * H)
    y = m.rms0c(x, w, H)
    assert y.shape == x.shape
    for s in range(hc):
        ref = x[:, s] * torch.rsqrt(x[:, s].pow(2).mean(-1, keepdim=True) + cfg.eps) * (1 + w[s * H:(s + 1) * H])
        assert torch.allclose(y[:, s], ref, atol=1e-6)


def check_gfx1201_geometry(text: dict, tp: int) -> None:
    """Mirror of check_kernel_geometry in models/qwen4/src/qwen4_graph.cpp."""
    assert text["linear_key_head_dim"] == 128 and text["linear_value_head_dim"] == 128
    assert text["linear_conv_kernel_dim"] == 4
    assert text["head_dim"] == 256
    assert int(text["head_dim"] * text["partial_rotary_factor"]) == 64
    assert (text["indexer_n_heads"], text["indexer_kv_heads"], text["indexer_head_dim"]) == (4, 1, 128)
    assert text["indexer_compress_ratio"] == 4 and text["indexer_budget"] == 2048
    assert 32 <= text["num_experts"] <= 256 and text["num_experts"] % 32 == 0
    assert 1 <= text["num_experts_per_tok"] <= text["num_experts"]
    assert text["moe_intermediate_size"] % (tp * 128) == 0
    assert text["shared_expert_intermediate_size"] > 0 and text["shared_expert_intermediate_size"] % (tp * 8) == 0
    assert text["vocab_size"] % tp == 0
    assert text["hidden_size"] % 128 == 0 and (text["hc_count"] * text["hidden_size"]) % 8 == 0
    assert text["hc_lowrank"] % 8 == 0
    assert text["ple_embed_dim"] == text["hidden_size"] and text["ple_conv_kernel_size"] == 4
    assert all(l <= text["num_hidden_layers"] for l in text["ple_layer_ids"])
    assert len(text["layer_types"]) == text["num_hidden_layers"]


@pytest.mark.parametrize("tp", [1, 2])
def test_tiny_config_kernel_geometry(tp):
    cfgd = g.tiny_config_dict()
    check_gfx1201_geometry(cfgd["text_config"], tp)
    assert cfgd["quantization_config"]["weight_block_size"] == [128, 128]
    g.Cfg.from_dict(cfgd)  # still parses


def test_make_tiny_engine_act_round(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    import torch

    s = 48
    info = g.make_tiny(tmp_path / "e", seq_len=s, act_round="engine")
    gold = load_file(str(tmp_path / "e" / "golden_tiny.safetensors"))
    assert gold["tokens"].shape == (s,)
    assert gold["per_layer_h"].shape == (3, s, 4 * 256)
    assert gold["final_logits"].shape == (s, 512)
    assert gold["mtp_logits"].shape == (s - 1, 512)
    for k in ("per_layer_h", "final_logits", "mtp_logits"):
        assert gold[k].dtype == torch.float32 and bool(torch.isfinite(gold[k]).all())
    assert info["min_top1_margin"] >= 0.02
    with pytest.raises(ValueError):
        g.Qwen4RefModel(g.Cfg.from_dict(g.tiny_config_dict()), None, act_round="bogus")


def test_make_tiny(tmp_path):
    pytest.importorskip("torch")
    st = pytest.importorskip("safetensors")  # noqa: F841
    from safetensors.torch import load_file

    import torch

    s = 48
    info = g.make_tiny(tmp_path / "a", seq_len=s)
    gold = load_file(str(tmp_path / "a" / "golden_tiny.safetensors"))
    assert gold["tokens"].shape == (s,)
    assert gold["per_layer_h"].shape == (3, s, 4 * 256)
    assert gold["final_logits"].shape == (s, 512)
    assert gold["mtp_logits"].shape == (s - 1, 512)
    for k in ("per_layer_h", "final_logits", "mtp_logits"):
        assert gold[k].dtype == torch.float32 and bool(torch.isfinite(gold[k]).all())
    assert int((gold["tokens"] == 496).sum()) >= 2  # EOS mid-sequence
    assert info["min_top1_margin"] >= 0.02
    for tp in (1, 2):
        check_gfx1201_geometry(g.tiny_config_dict()["text_config"], tp)

    # generator tensor names == names the reference consumes (no drift)
    cfg = g.Cfg.from_dict(g.tiny_config_dict())
    W = g.CkptWeights(tmp_path / "a" / "checkpoint")
    try:
        assert set(W.entries) == set(g.required_names(cfg))
        # exact verified names/shapes (mirrors models/qwen4/src/weights_qwen4.cpp)
        lm, hcH = "model.language_model", 4 * 256
        p0, p1, mp = f"{lm}.layers.0", f"{lm}.layers.1", "mtp.layers.0"
        assert W.shape(f"{lm}.embed_tokens.weight") == (512, 256) and W.shape("lm_head.weight") == (512, 256)
        assert W.shape(f"{lm}.hyper_connection_mixer.hc_norm.weight") == (hcH,)
        assert W.shape(f"{lm}.hyper_connection_mixer.input_mix_weight_down.weight") == (64, hcH)
        assert W.shape(f"{lm}.hyper_connection_mixer.input_mix_weight_up.weight") == (hcH, 64)
        for p in (p0, p1, mp):
            for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
                assert W.shape(f"{p}.{hcn}.hc_norm.weight") == (hcH,)
                assert W.shape(f"{p}.{hcn}.block_inject_weight.weight") == (4, hcH)
        assert not any("inj_proj" in n or "down_proj.weight" in n and "hyper" in n for n in W.entries)
        assert W.shape(f"{p0}.linear_attn.A_log") == (4,) and W.shape(f"{p0}.linear_attn.dt_bias") == (4,)
        ple = f"{p1}.ple"
        assert W.shape(f"{ple}.key_proj.weight") == (hcH, 256) and W.shape(f"{ple}.value_proj.weight") == (256, 256)
        assert W.shape(f"{ple}.conv1d.weight") == (hcH, 1, 4)
        for n in ("norm_key", "norm_query", "norm_conv"):
            assert W.shape(f"{ple}.{n}.weight") == (hcH,)
        pe = f"{ple}.ple_embedding"
        assert W.entries[f"{pe}.layer_multipliers"][1] == "I64" and W.shape(f"{pe}.layer_multipliers") == (3,)
        assert W.shape(f"{pe}.ngram_heads_offsets") == (8,) and W.shape(f"{pe}.ngram_heads_vocab_sizes") == (8,)
        assert W.entries[f"{pe}.ngram_embedding.weight_scale"][1:3] == ("BF16", (1,))
        rows = 0
        for j in range(cfg.parts):
            e = W.entries[f"{pe}.ngram_embedding.shard_{j}.weight"]
            assert e[1] == "F8_E4M3" and e[2][1] == cfg.ple_dim // cfg.ple_heads
            rows += e[2][0]
        vs = W.get(f"{pe}.ngram_heads_vocab_sizes", cache=False)
        off = W.get(f"{pe}.ngram_heads_offsets", cache=False)
        assert rows == int(off[-1] + vs[-1]) == int(vs.sum())  # loader: summed rows == offsets.back()+vocab.back()
        ex = f"{p0}.mlp.experts.0"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert W.entries[f"{ex}.{proj}.weight"][1] == "F8_E4M3"
            assert W.entries[f"{ex}.{proj}.weight_scale_inv"][1:3] == ("F32", (2, 2))
        assert g.tiny_config_dict()["quantization_config"]["weight_block_size"] == [128, 128]
        # PLE is 1-indexed in the config: [2] -> layer 1, and must actually change layer 1's input
        assert cfg.ple_layers == [1]
        model = g.Qwen4RefModel(cfg, W)
        toks = gold["tokens"].numpy().astype(np.int64)
        with torch.inference_mode():
            h = model.embed(toks)
            h1 = model.layer_step(0, [h], [toks])[0]
            with_ple = model.ple(h1, toks, 1)
        assert float((with_ple - h1).abs().max()) > 1e-3
    finally:
        W.close()

    # deterministic: a second run is bit-identical
    g.make_tiny(tmp_path / "b", seq_len=s)
    gold2 = load_file(str(tmp_path / "b" / "golden_tiny.safetensors"))
    for k in ("per_layer_h", "final_logits", "mtp_logits", "tokens"):
        assert torch.equal(gold[k], gold2[k])
    wa = load_file(str(tmp_path / "a" / "checkpoint" / "model.safetensors"))
    wb = load_file(str(tmp_path / "b" / "checkpoint" / "model.safetensors"))
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.equal(wa[k].view(torch.uint8), wb[k].view(torch.uint8))
