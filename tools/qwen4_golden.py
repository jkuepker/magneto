"""Qwen4 (Phase 2, G1-Q) standalone golden reference + dumper.

Offline tooling only (magneto `tools/`): NEVER on the serving path.

Run as ``python -m tools.qwen4_golden ...`` from the repo root.

Modes
-----
``--make-tiny --out-dir D``
    Writes ``D/checkpoint/`` (a deterministic ``qwen4-tiny`` HF-style checkpoint) and
    ``D/golden_tiny.safetensors`` (reference tensors, produced by reading the checkpoint back
    through the SAME reader the 35B dumper uses, so the reference sees exactly the BF16/FP8
    rounded weights the GPU loads).
``--dump-35b --model-dir M --out G.safetensors [--prompts-json P]``
    Layer-streaming CPU reference for the real checkpoint (target < 4 GiB host RAM): one
    layer's weights resident at a time, PLE / embedding rows via ``pread``, only the routed
    experts the router selects are read, ``lm_head`` is streamed in row chunks.
``--verify-tokenizer M``   print vocab sanity + rendered built-in prompts (+ optional HF cross-check).
``--check-hf M``           report which PLE hash variant the checkpoint's python sources imply.

Everything that is NOT stated in the plan docs is an ASSUMPTION; all of them are collected in
``ASSUMPTIONS`` (written into the golden file metadata) and in the ``Names`` class (tensor names).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Iterator, Sequence

import numpy as np

try:  # package import (python -m tools.qwen4_golden) with script fallback
    from .dtypes import FP8_E4M3_TABLE, bf16_u16_to_f32, f32_to_fp8_e4m3
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dtypes import FP8_E4M3_TABLE, bf16_u16_to_f32, f32_to_fp8_e4m3  # type: ignore

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # the numpy-only helpers (ple_hash_indices, ...) stay usable
    torch = None  # type: ignore
    F = None  # type: ignore

FP8_MAX = 448.0
FP8_BLOCK = 128
TOPK_LOGPROBS = 20

# ---------------------------------------------------------------------------------------------
# Assumptions (NOT in the plan docs). Recorded in golden metadata.
# ---------------------------------------------------------------------------------------------
ASSUMPTIONS: dict[str, str] = {
    "per_layer_h": "per_layer_h[0]=embed repeated over hc; per_layer_h[i+1]=output of layer i; "
    "PLE (1-indexed ple_layer_ids -> 0-indexed layer) is applied INSIDE layer i, i.e. after "
    "per_layer_h[i] is captured and before that layer's attn mHC. per_layer_h[L]=pre-mixer hc_hidden_states",
    "hyper_connection_mixer": "exit mixer = mHC *read* path (hc_norm [hc*H] per stream, W_down/hc, silu, W_up [hc*H,lr], "
    "sigmoid, mean_s) with tensors {hc_norm,input_mix_weight_down,input_mix_weight_up}.weight; write path injects "
    "2*sigmoid(block_inject_weight@hn/hc) -> [hc] per-stream scalars. No separate final norm.",
    "ple_shared_scale": "ngram_embedding.weight_scale is ONE BF16 [1] scalar shared by all shards",
    "ple_heads": "heads ordered bigram heads 0..hpn-1 then trigram heads hpn..2hpn-1; head dim = ple_embed_dim/heads; "
    "shards concatenated in integer order, idx -> shard=idx//rows_per_shard, one shared scalar weight_scale",
    "ple_eos": "see ple_token_order / ple_eos_policy / ple_ctx_fill in metadata",
    "names": "tensor names are those in class Names (match weights_qwen4.cpp; re-checked against the index at 35B dump start)",
    "qsa": "group scoring uses complete groups only (4g+3<=t); selected = top budget//ratio groups U incomplete tail U current "
    "token; group key = mean of k_layernorm'd keys, then RoPE at 4g; ties -> lowest group id",
    "act_round": "spec: BF16 rounding at RMSNorm outputs (plan 3.2) and at h store (plan 3.3); none: pure FP32; "
    "all: also after every linear; engine: exactly the GPU BF16 store boundaries of models/qwen4/kernels (hn stays "
    "FP32; PLE norm_key/norm_query and GQA q_norm/k_norm are rounded to BF16 before dot/RoPE (rA_f32), RoPE outputs "
    "and the indexer group key rounded again; linears BF16 except out_proj/o_proj, mHC, router, MoE down_proj)",
    "logit_rows": "logprob row p = distribution of the token FOLLOWING position p",
}

# Keys read by tools/verify_golden.py (evaluate_offline_dump / evaluate_http_server); {i} = prompt index.
# topk_* have S-1 rows: row r is the distribution predicting ids[r+1] (verify_golden row_offset=1 semantics).
GOLDEN_KEYS = {
    "token_ids": "ids_{i}",  # I32 [S]
    "indices": "topk_ids_{i}",  # I32 [S-1, 20]
    "logprobs": "topk_logprobs_{i}",  # BF16 [S-1, 20]
    "sample_pos": "sample_pos_{i}",  # I32 [P]
    "per_layer_h": "per_layer_h_{i}",  # F32 [L+1, P, hc*H]
    "mtp_indices": "mtp_topk_ids_{i}",  # I32 [S-1, 20]; row r = MTP prediction of ids[r+2]
    "mtp_logprobs": "mtp_topk_logprobs_{i}",  # BF16 [S-1, 20]
}

PLAN_SPECIALS = {  # plan §2
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
    "<think>": 248068,
    "</think>": 248069,
}

BUILTIN_PROMPTS: dict[str, Any] = {
    "short": "The capital of France is",
    "chat": {"messages": [{"role": "user", "content": "Explain gravity in one sentence."}]},
    "code": "def fibonacci(n):\n    ",
    "eos": "First document ends here.<|endoftext|>A second, unrelated document starts here.",
}


def _need_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for this operation")


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------
@dataclass
class Cfg:
    L: int
    H: int
    V: int
    hc: int
    lr: int
    ple_layers: list[int]  # 0-indexed
    ngram: int
    hpn: int
    ple_dim: int
    parts: int
    nk: int
    nv: int
    kd: int
    vd: int
    conv_k: int
    nh: int
    nkv: int
    hd: int
    prf: float
    theta: float
    inh: int
    ikvh: int
    ihd: int
    ratio: int
    budget: int
    E: int
    topk: int
    I: int
    Is: int
    norm_topk: bool
    eps: float
    mtp_layers: int
    eos: int
    layer_types: list[str]
    raw: dict = field(default_factory=dict)

    @property
    def rd(self) -> int:
        return int(self.hd * self.prf)

    @property
    def ple_heads(self) -> int:
        return (self.ngram - 1) * self.hpn

    @staticmethod
    def from_dict(d: dict) -> "Cfg":
        t = d.get("text_config", d)

        def g(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in t:
                    return t[k]
            if default is None:
                raise KeyError(f"config.json missing any of {keys}")
            return default

        L = int(g("num_hidden_layers"))
        lt = t.get("layer_types") or ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(L)]
        lt = ["full_attention" if x in ("full_attention", "indexed_attention") else "linear_attention" for x in lt]
        eos = g("eos_token_id", default=248044)
        if isinstance(eos, list):
            eos = t.get("pad_token_id", eos[-1])
        return Cfg(
            L=L, H=int(g("hidden_size")), V=int(g("vocab_size")), hc=int(g("hc_count")), lr=int(g("hc_lowrank")),
            ple_layers=[int(x) - 1 for x in g("ple_layer_ids")],  # config is 1-indexed
            ngram=int(g("ngram_size")), hpn=int(g("heads_per_ngram")), ple_dim=int(g("ple_embed_dim")),
            parts=int(g("split_ngram_parts")),
            nk=int(g("linear_num_key_heads")), nv=int(g("linear_num_value_heads")),
            kd=int(g("linear_key_head_dim")), vd=int(g("linear_value_head_dim")),
            conv_k=int(g("linear_conv_kernel_dim", default=4)),
            nh=int(g("num_attention_heads")), nkv=int(g("num_key_value_heads")), hd=int(g("head_dim")),
            prf=float(g("partial_rotary_factor", default=0.25)), theta=float(g("rope_theta", default=1e7)),
            inh=int(g("indexer_n_heads")), ikvh=int(g("indexer_kv_heads")), ihd=int(g("indexer_head_dim")),
            ratio=int(g("indexer_compress_ratio", "qsa_compress_ratio", "compress_ratio", default=4)),
            budget=int(g("indexer_budget", "qsa_budget", "index_budget", default=2048)),
            E=int(g("num_experts")), topk=int(g("num_experts_per_tok")),
            I=int(g("moe_intermediate_size")), Is=int(g("shared_expert_intermediate_size")),
            norm_topk=bool(g("norm_topk_prob", default=True)), eps=float(g("rms_norm_eps", default=1e-6)),
            mtp_layers=int(g("mtp_num_hidden_layers", default=1)), eos=int(eos), layer_types=lt, raw=t,
        )


def tiny_config_dict() -> dict:
    text = {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hidden_size": 256,
        "vocab_size": 512,
        "hc_count": 4,
        "hc_lowrank": 64,
        "ple_layer_ids": [2],
        "ngram_size": 3,
        "heads_per_ngram": 4,
        "ple_embed_dim": 256,
        "split_ngram_parts": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,  # rotary_dim = 256 * 0.25 = 64 (gfx1201 kernel contract)
        "rope_theta": 10000000.0,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_conv_kernel_size": 4,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,  # kernel contract (512 groups x ratio 4); selection inactive at tiny L
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "mtp_num_hidden_layers": 1,
        "eos_token_id": 496,  # <|endoftext|> (tiny ids: base ranks 0..495, specials 496..511)
        "pad_token_id": 496,
        "max_position_embeddings": 4096,
    }
    # FP8 block quantization: experts are F8_E4M3 + F32 weight_scale_inv [ceil(out/128), ceil(in/128)] (= [2,2] here)
    quant = {"quant_method": "fp8", "weight_block_size": [FP8_BLOCK, FP8_BLOCK]}
    return {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "quantization_config": quant,
            "text_config": text}


# ---------------------------------------------------------------------------------------------
# Tensor names (single place; ASSUMED where the plan does not pin them)
# ---------------------------------------------------------------------------------------------
class Names:
    """Verified against Qwen/Qwen4-35B-A3B-FP8 and models/qwen4/src/weights_qwen4.cpp."""

    LM = "model.language_model"
    EMBED = "model.language_model.embed_tokens.weight"
    LM_HEAD = "lm_head.weight"
    MIXER = "model.language_model.hyper_connection_mixer"
    MTP_MIXER = "mtp.hyper_connection_mixer"
    MTP_LAYER = "mtp.layers.0"
    HC_DOWN = "input_mix_weight_down"
    HC_UP = "input_mix_weight_up"
    HC_INJ = "block_inject_weight"

    @staticmethod
    def layer(i: int) -> str:
        return f"model.language_model.layers.{i}"

    @staticmethod
    def ple_emb(pp: str) -> str:
        return f"{pp}.ple_embedding"

    @staticmethod
    def ple_shard(pp: str, j: int) -> str:
        return f"{pp}.ple_embedding.ngram_embedding.shard_{j}.weight"

    @staticmethod
    def ple_scale(pp: str) -> str:
        return f"{pp}.ple_embedding.ngram_embedding.weight_scale"


def _hc_names(p: str, inj: bool = True) -> list[str]:
    n = [f"{p}.hc_norm.weight", f"{p}.{Names.HC_DOWN}.weight", f"{p}.{Names.HC_UP}.weight"]
    return n + ([f"{p}.{Names.HC_INJ}.weight"] if inj else [])


def required_names(cfg: Cfg, with_experts: bool = True) -> list[str]:
    """Every tensor the reference consumes (used for fail-fast checks and tiny-generator self-consistency)."""
    out = [Names.EMBED, Names.LM_HEAD] + _hc_names(Names.MIXER, inj=False)

    def mlp(p: str) -> list[str]:
        n = [f"{p}.gate.weight", f"{p}.shared_expert_gate.weight"]
        n += [f"{p}.shared_expert.{x}_proj.weight" for x in ("gate", "up", "down")]
        if with_experts:
            for e in range(cfg.E):
                for x in ("gate", "up", "down"):
                    n += [f"{p}.experts.{e}.{x}_proj.weight", f"{p}.experts.{e}.{x}_proj.weight_scale_inv"]
        return n

    def attn(p: str) -> list[str]:
        n = [f"{p}.{x}.weight" for x in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")]
        return n + [f"{p}.indexer.{x}.weight" for x in ("index_qk_proj", "q_layernorm", "k_layernorm")]

    def gdn(p: str) -> list[str]:
        n = [f"{p}.{x}.weight" for x in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "conv1d", "norm")]
        return n + [f"{p}.A_log", f"{p}.dt_bias"]

    def block(p: str, lt: str) -> list[str]:
        n = _hc_names(f"{p}.attn_hyper_connection") + _hc_names(f"{p}.mlp_hyper_connection")
        n += attn(f"{p}.self_attn") if lt == "full_attention" else gdn(f"{p}.linear_attn")
        return n + mlp(f"{p}.mlp")

    for i in range(cfg.L):
        out += block(Names.layer(i), cfg.layer_types[i])
        if i in cfg.ple_layers:
            pp = f"{Names.layer(i)}.ple"
            pe = Names.ple_emb(pp)
            out += [f"{pe}.{x}" for x in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")]
            out += [f"{pp}.{x}.weight" for x in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d")]
            out.append(Names.ple_scale(pp))
            out += [Names.ple_shard(pp, j) for j in range(cfg.parts)]
    if cfg.mtp_layers > 0:
        out += [f"mtp.{x}.weight" for x in ("pre_fc_norm_embedding", "fc_embedding", "pre_fc_norm_hidden", "fc_hidden")]
        out += _hc_names(Names.MTP_MIXER, inj=False)
        out += block(Names.MTP_LAYER, "full_attention")
    return out


# ---------------------------------------------------------------------------------------------
# Safetensors reader (struct + json + pread; no safetensors dependency, low RAM)
# ---------------------------------------------------------------------------------------------
_ESIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
          "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E5M2": 1}


def _pread_full(fd: int, n: int, off: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        b = os.pread(fd, n - got, off + got)
        if not b:
            raise EOFError(f"short pread at {off + got} (wanted {n - got} more)")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


class CkptWeights:
    """Name -> tensor access over one or many safetensors shards. ``get`` returns FP32 (ints -> int64)."""

    def __init__(self, model_dir: str | Path):
        _need_torch()
        self.dir = Path(model_dir)
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            shards = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
        else:
            shards = ["model.safetensors"]
        self.entries: dict[str, tuple[str, str, tuple[int, ...], int, int]] = {}
        self._fd: dict[str, int] = {}
        for s in shards:
            self._parse(s)
        self._cache: dict[str, Any] = {}

    def _parse(self, shard: str) -> None:
        fd = os.open(self.dir / shard, os.O_RDONLY)
        self._fd[shard] = fd
        (n,) = struct.unpack("<Q", _pread_full(fd, 8, 0))
        hdr = json.loads(_pread_full(fd, n, 8))
        base = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b, e = v["data_offsets"]
            self.entries[k] = (shard, v["dtype"], tuple(v["shape"]), base + b, e - b)

    def close(self) -> None:
        for fd in self._fd.values():
            os.close(fd)
        self._fd.clear()

    def has(self, name: str) -> bool:
        return name in self.entries

    def shape(self, name: str) -> tuple[int, ...]:
        return self.entries[name][2]

    def clear_cache(self) -> None:
        self._cache.clear()
        gc.collect()

    def _decode(self, buf: bytes, dt: str):
        if dt == "BF16":
            a = bf16_u16_to_f32(np.frombuffer(buf, dtype=np.uint16))
        elif dt == "F16":
            a = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        elif dt == "F32":
            a = np.frombuffer(buf, dtype=np.float32).copy()
        elif dt == "F64":
            a = np.frombuffer(buf, dtype=np.float64).astype(np.float32)
        elif dt in ("F8_E4M3", "F8_E4M3FN"):
            a = FP8_E4M3_TABLE[np.frombuffer(buf, dtype=np.uint8)]
        elif dt == "I64":
            a = np.frombuffer(buf, dtype=np.int64).copy()
        elif dt == "I32":
            a = np.frombuffer(buf, dtype=np.int32).astype(np.int64)
        elif dt in ("U8", "BOOL"):
            a = np.frombuffer(buf, dtype=np.uint8).astype(np.int64)
        else:
            raise ValueError(f"unsupported safetensors dtype {dt}")
        return torch.from_numpy(np.ascontiguousarray(a))

    def get(self, name: str, cache: bool = True):
        if cache and name in self._cache:
            return self._cache[name]
        shard, dt, shape, b, nb = self.entries[name]
        t = self._decode(_pread_full(self._fd[shard], nb, b), dt).reshape(shape)
        if cache:
            self._cache[name] = t
        return t

    def get_fp8(self, name: str):
        """FP8 weight [N,K] * weight_scale_inv (128x128 blocks) -> FP32. Never cached (experts)."""
        w = self.get(name, cache=False)
        sname = name + "_scale_inv"
        if not self.has(sname):
            return w
        s = self.get(sname, cache=False)
        n, k = w.shape
        sf = s.repeat_interleave(FP8_BLOCK, 0)[:n].repeat_interleave(FP8_BLOCK, 1)[:, :k]
        return w * sf

    def scalar(self, name: str) -> float:
        return float(self.get(name, cache=False).reshape(-1)[0])

    def rows(self, name: str, idx: Sequence[int]):
        """pread selected rows of a 2D tensor -> FP32 [len(idx), C] (input order, duplicates allowed)."""
        shard, dt, shape, b, _ = self.entries[name]
        r, c = shape
        rb = c * _ESIZE[dt]
        fd = self._fd[shard]
        seen: dict[int, Any] = {}
        out = []
        for i in idx:
            i = int(i)
            if not 0 <= i < r:
                raise IndexError(f"{name}: row {i} out of [0,{r})")
            if i not in seen:
                seen[i] = self._decode(_pread_full(fd, rb, b + i * rb), dt)
            out.append(seen[i])
        return torch.stack(out) if out else torch.empty((0, c))

    def iter_row_chunks(self, name: str, chunk_rows: int) -> Iterator[tuple[int, Any]]:
        shard, dt, shape, b, _ = self.entries[name]
        r, c = shape
        rb = c * _ESIZE[dt]
        for r0 in range(0, r, chunk_rows):
            n = min(chunk_rows, r - r0)
            yield r0, self._decode(_pread_full(self._fd[shard], n * rb, b + r0 * rb), dt).reshape(n, c)


# ---------------------------------------------------------------------------------------------
# PLE hash (numpy only; exact int64 semantics)
# ---------------------------------------------------------------------------------------------
def ple_hash_indices(
    tokens: np.ndarray,
    multipliers: np.ndarray,
    offsets: np.ndarray,
    vocab_sizes: np.ndarray,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos_id: int,
    order: str = "current_first",
    eos_policy: str = "reset_after",
    ctx_fill: str = "pad",
) -> np.ndarray:
    """Per-token PLE row index for every head -> int64 [S, (ngram_size-1)*heads_per_ngram].

    order: ``current_first`` -> terms [cur, prev1, prev2] x M[0..]; ``oldest_first`` -> [prev2, prev1, cur] x M[0..].
    eos_policy: ``reset_after`` (EOS hashes with its own predecessors, the NEXT token sees a cleared context)
                ``reset_at``   (context cleared before hashing the EOS token itself).
    ctx_fill: value of missing context tokens (sequence start / after reset): ``pad`` (= eos id) or ``zero``.

    Wrap-around multiply is done in uint64, XOR in uint64, reinterpreted as int64, then numpy int64 ``%`` with
    a positive divisor == Python/PyTorch floor-mod (result in [0, vocab)).
    """
    if order not in ("current_first", "oldest_first"):
        raise ValueError(order)
    if eos_policy not in ("reset_after", "reset_at"):
        raise ValueError(eos_policy)
    toks = np.ascontiguousarray(tokens, dtype=np.int64).reshape(-1)
    mu = np.ascontiguousarray(multipliers, dtype=np.int64).view(np.uint64)
    offs = np.asarray(offsets, dtype=np.int64)
    vs = np.asarray(vocab_sizes, dtype=np.int64)
    fill = int(eos_id) if ctx_fill == "pad" else 0
    nprev = ngram_size - 1
    s = toks.shape[0]
    prevs = np.empty((s, nprev), dtype=np.int64)
    ctx = [fill] * nprev
    for t in range(s):
        tok = int(toks[t])
        if eos_policy == "reset_at" and tok == eos_id:
            ctx = [fill] * nprev
        prevs[t] = ctx
        ctx = [tok] + ctx[: nprev - 1]
        if eos_policy == "reset_after" and tok == eos_id:
            ctx = [fill] * nprev
    cols = []
    with np.errstate(over="ignore"):
        for n in range(2, ngram_size + 1):
            seq = [toks] + [prevs[:, j] for j in range(n - 1)]
            if order == "oldest_first":
                seq = seq[::-1]
            x = None
            for i, tk in enumerate(seq):
                p = np.ascontiguousarray(tk, dtype=np.int64).view(np.uint64) * mu[i]
                x = p if x is None else (x ^ p)
            xs = x.view(np.int64)
            for hh in range((n - 2) * heads_per_ngram, (n - 1) * heads_per_ngram):
                cols.append(np.remainder(xs, vs[hh]) + offs[hh])
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------------------------------------
# Reference model
# ---------------------------------------------------------------------------------------------
def _bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


class Qwen4RefModel:
    """Exact standalone reference of plan §3.2-3.8. Tensors are [S, ...] per sequence, FP32 on CPU."""

    def __init__(self, cfg: Cfg, W: CkptWeights, *, act_round: str = "spec", ple_token_order: str = "current_first",
                 ple_eos_policy: str = "reset_after", ple_ctx_fill: str = "pad"):
        _need_torch()
        if act_round not in ("none", "spec", "all", "engine"):
            raise ValueError(act_round)
        self.c, self.W = cfg, W
        self.eng = act_round == "engine"
        self.r1 = act_round in ("spec", "all", "engine")
        self.r2 = act_round == "all"
        self.ple_order, self.ple_eos_policy, self.ple_ctx_fill = ple_token_order, ple_eos_policy, ple_ctx_fill

    # -- norms ---------------------------------------------------------------------------
    def rms0c(self, x, w, group: int, out_bf16: bool = True):
        """Zero-centered RMSNorm over contiguous `group` slices: x*rsqrt(mean(x^2)+eps)*(1+w), FP32, BF16 cast.

        ``out_bf16=False`` keeps the FP32 result in "engine" mode (GPU keeps it FP32 / rounds later); other modes ignore it."""
        shp = x.shape
        wf = w.float()
        if shp[-1] == group and wf.numel() > group:
            # per-stream weight [hc*H] on x [..., hc, H]: stream s uses w[s*H:(s+1)*H]
            xg = x.float()
            r = torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + self.c.eps)
            y = xg * r * (1.0 + wf.reshape(-1, group))
        else:
            xg = x.float().reshape(*shp[:-1], shp[-1] // group, group)
            r = torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + self.c.eps)
            wf = wf.reshape(-1, group) if wf.numel() > group else wf.reshape(group)
            y = (xg * r * (1.0 + wf)).reshape(shp)
        return _bf16(y) if self.r1 and (out_bf16 or not self.eng) else y

    def rms_gated(self, x, z, w):
        """One-centered gated RMSNorm: (x*rsqrt(mean(x^2)+eps)*w)*sigmoid(z)."""
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.c.eps) * w.float() * torch.sigmoid(z.float())
        return _bf16(y) if self.r1 else y

    def rnd(self, x):
        """BF16 store of the GPU engine (no-op in other modes)."""
        return _bf16(x) if self.eng else x

    def lin(self, x, prefix: str, f32: bool = False):
        """Linear. ``f32``: the GPU keeps this GEMM's output FP32 (engine mode only; "all" rounds every linear)."""
        y = x @ self.W.get(prefix + ".weight").T
        return _bf16(y) if (self.r2 or (self.eng and not f32)) else y

    # -- mHC -----------------------------------------------------------------------------
    def hc_read(self, h, p: str):
        c = self.c
        s = h.shape[0]
        hn = self.rms0c(h, self.W.get(f"{p}.hc_norm.weight"), c.H, out_bf16=False)  # [S,hc,H]; FP32 on GPU
        flat = hn.reshape(s, c.hc * c.H)
        d = F.silu(self.lin(flat, f"{p}.{Names.HC_DOWN}", f32=True) / c.hc)
        a = torch.sigmoid(self.lin(d, f"{p}.{Names.HC_UP}", f32=True)).reshape(s, c.hc, -1)
        x = (a * hn).mean(1)
        return hn, (_bf16(x) if self.r1 else x)

    def hc_write(self, h, hn, y, p: str):
        c = self.c
        s = h.shape[0]
        inj = 2.0 * torch.sigmoid(self.lin(hn.reshape(s, c.hc * c.H), f"{p}.{Names.HC_INJ}", f32=True) / c.hc)  # W_inj@hn/hc -> [S,hc]
        inj = inj.reshape(s, c.hc, -1)
        h = h + inj * y[:, None, :]
        return _bf16(h) if self.r1 else h

    def exit_mix(self, h, p: str):
        return self.hc_read(h, p)[1]

    # -- PLE -----------------------------------------------------------------------------
    def ple_indices(self, tokens, pp: str) -> np.ndarray:
        c, W = self.c, self.W
        pe = Names.ple_emb(pp)
        m = W.get(f"{pe}.layer_multipliers", cache=False).numpy()
        off = W.get(f"{pe}.ngram_heads_offsets", cache=False).numpy()
        vs = W.get(f"{pe}.ngram_heads_vocab_sizes", cache=False).numpy()
        return ple_hash_indices(np.asarray(tokens), m, off, vs, ngram_size=c.ngram, heads_per_ngram=c.hpn, eos_id=c.eos,
                                order=self.ple_order, eos_policy=self.ple_eos_policy, ctx_fill=self.ple_ctx_fill)

    def ple(self, h, tokens, i: int):
        c, W = self.c, self.W
        pp = f"{Names.layer(i)}.ple"
        s = h.shape[0]
        idx = self.ple_indices(tokens, pp)  # [S, heads] int64
        nph, hd = c.ple_heads, c.ple_dim // c.ple_heads
        rps = W.shape(Names.ple_shard(pp, 0))[0]
        wscale = W.scalar(Names.ple_scale(pp))  # single shared scale for the concatenated table
        if int(idx.max()) >= rps * c.parts:
            raise ValueError("PLE index beyond concatenated table rows")
        shard, row = idx // rps, idx % rps
        e = torch.zeros(s, nph, hd)
        for j in np.unique(shard).tolist():
            msk = torch.from_numpy(shard == j)
            rows = W.rows(Names.ple_shard(pp, j), row[shard == j].tolist())
            e[msk] = (rows * wscale).reshape(-1, hd)
        e = e.reshape(s, c.ple_dim)
        e = _bf16(e) if self.r1 else e
        k = self.rms0c(self.lin(e, f"{pp}.key_proj").reshape(s, c.hc, c.H), W.get(f"{pp}.norm_key.weight"), c.H,
                       )  # GPU rA_f32 rounds norm_key to BF16 before the dot
        q = self.rms0c(h, W.get(f"{pp}.norm_query.weight"), c.H)  # likewise norm_query
        v = self.lin(e, f"{pp}.value_proj")  # [S,H]
        g = (k * q).sum(-1, keepdim=True) / math.sqrt(c.H)  # [S,hc,1]
        g = torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min=1e-6))
        gv = self.rnd(torch.sigmoid(g) * v[:, None, :])  # [S,hc,H]; gv stored BF16 on GPU
        nc = self.rms0c(gv, W.get(f"{pp}.norm_conv.weight"), c.H).reshape(s, c.hc * c.H)
        cw = W.get(f"{pp}.conv1d.weight").reshape(c.hc * c.H, -1)  # [C,K]
        kk, dil = cw.shape[1], 3
        xp = F.pad(nc.T, ((kk - 1) * dil, 0))  # [C, S+pad]
        conv = sum(cw[:, j:j + 1] * xp[:, j * dil:j * dil + s] for j in range(kk)).T  # [S,C]
        cc = F.silu(conv).reshape(s, c.hc, c.H)
        out = h + gv + cc
        return _bf16(out) if self.r1 else out

    # -- GDN -----------------------------------------------------------------------------
    def gdn(self, x, p: str):
        c, W = self.c, self.W
        s = x.shape[0]
        qkv = self.lin(x, f"{p}.in_proj_qkv")
        z = self.lin(x, f"{p}.in_proj_z").reshape(s, c.nv, c.vd)
        a = self.lin(x, f"{p}.in_proj_a").float()
        b = self.lin(x, f"{p}.in_proj_b").float()
        ch = qkv.shape[1]
        cw = W.get(f"{p}.conv1d.weight").reshape(ch, -1)
        kk = cw.shape[1]
        xp = F.pad(qkv.T, (kk - 1, 0))
        conv = sum(cw[:, j:j + 1] * xp[:, j:j + s] for j in range(kk)).T
        qkv = F.silu(conv)
        qkv = _bf16(qkv) if (self.r2 or self.eng) else qkv
        kdim = c.nk * c.kd
        q = qkv[:, :kdim].reshape(s, c.nk, c.kd)
        k = qkv[:, kdim:2 * kdim].reshape(s, c.nk, c.kd)
        v = qkv[:, 2 * kdim:].reshape(s, c.nv, c.vd)
        rep = c.nv // c.nk
        q, k = q.repeat_interleave(rep, 1), k.repeat_interleave(rep, 1)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q = q * (1.0 / math.sqrt(c.kd))
        beta = torch.sigmoid(b).double()
        g = (-torch.exp(W.get(f"{p}.A_log").float()) * F.softplus(a + W.get(f"{p}.dt_bias").float())).double()
        q, k, v = q.double(), k.double(), v.double()
        st = torch.zeros(c.nv, c.kd, c.vd, dtype=torch.float64)
        outs = []
        for t in range(s):
            st = st * torch.exp(g[t]).reshape(c.nv, 1, 1)
            kv = torch.einsum("hkv,hk->hv", st, k[t])
            delta = (v[t] - kv) * beta[t].reshape(c.nv, 1)
            st = st + torch.einsum("hk,hv->hkv", k[t], delta)
            outs.append(torch.einsum("hkv,hk->hv", st, q[t]))
        o = self.rnd(torch.stack(outs).float())  # [S,nv,vd]; recurrent / chunk64 kernels store o BF16
        o = self.rms_gated(o, z, W.get(f"{p}.norm.weight"))
        return self.lin(o.reshape(s, c.nv * c.vd), f"{p}.out_proj", f32=True)

    # -- GQA + QSA -----------------------------------------------------------------------
    @staticmethod
    def rope(x, ang):
        """NeoX partial RoPE on the first r=2*ang.shape[-1] dims of x[S,n,d]; ang [S,r/2] float64."""
        r = ang.shape[-1] * 2
        cos = torch.cos(ang).float().repeat(1, 2)[:, None, :]
        sin = torch.sin(ang).float().repeat(1, 2)[:, None, :]
        xr = x[..., :r]
        rot = torch.cat([-xr[..., r // 2:], xr[..., :r // 2]], dim=-1)
        return torch.cat([xr * cos + rot * sin, x[..., r:]], dim=-1)

    def rope_angles(self, s: int):
        rd = self.c.rd
        inv = 1.0 / (self.c.theta ** (torch.arange(0, rd, 2, dtype=torch.float64) / rd))
        return torch.arange(s, dtype=torch.float64)[:, None] * inv[None, :]

    def qsa_mask(self, x, p: str, ang):
        c, W = self.c, self.W
        s = x.shape[0]
        causal = torch.tril(torch.ones(s, s, dtype=torch.bool))
        ngroups = s // c.ratio
        if ngroups == 0:
            return causal
        if c.ikvh != 1:
            raise NotImplementedError("indexer_kv_heads != 1")
        iqk = self.lin(x, f"{p}.index_qk_proj").reshape(s, c.inh + c.ikvh, c.ihd)
        iq = self.rms0c(iqk[:, :c.inh], W.get(f"{p}.q_layernorm.weight"), c.ihd)  # engine: BF16 before RoPE (rA_f32), again after
        ik = self.rms0c(iqk[:, c.inh:], W.get(f"{p}.k_layernorm.weight"), c.ihd)
        ird = min(c.rd, c.ihd)
        ikg = ik[:c.ratio * ngroups, 0].reshape(ngroups, c.ratio, c.ihd).mean(1)
        ikg = self.rnd(ikg)  # k_qsa_compress: rA_f32(sum*0.25) before RoPE
        iq = self.rnd(self.rope(iq, ang[:, :ird // 2]))
        ikg = self.rnd(self.rope(ikg[:, None, :], ang[::c.ratio][:ngroups, :ird // 2])[:, 0])
        scores = torch.relu(torch.einsum("thd,gd->thg", iq, ikg)).sum(1) / math.sqrt(c.ihd)  # [S,G]
        ksel = max(1, c.budget // c.ratio)
        mask = torch.zeros(s, s, dtype=torch.bool)
        for t in range(s):
            ln = t + 1
            nfull = ln // c.ratio
            gm = torch.zeros(ngroups, dtype=torch.bool)
            if nfull <= ksel:
                gm[:nfull] = True
            else:
                gm[torch.argsort(-scores[t, :nfull], stable=True)[:ksel]] = True
            mask[t, :c.ratio * ngroups] |= gm.repeat_interleave(c.ratio)
            mask[t, nfull * c.ratio:ln] = True  # incomplete tail (includes current token if tail non-empty)
            mask[t, t] = True
        return mask & causal

    def gqa(self, x, p: str):
        c, W = self.c, self.W
        s = x.shape[0]
        qg = self.lin(x, f"{p}.q_proj").reshape(s, c.nh, 2 * c.hd)
        q, gate = qg[..., :c.hd], qg[..., c.hd:]
        q = self.rms0c(q, W.get(f"{p}.q_norm.weight"), c.hd)  # engine: BF16 before RoPE (rA_f32), again after
        k = self.rms0c(self.lin(x, f"{p}.k_proj").reshape(s, c.nkv, c.hd), W.get(f"{p}.k_norm.weight"), c.hd)
        v = self.lin(x, f"{p}.v_proj").reshape(s, c.nkv, c.hd)
        ang = self.rope_angles(s)
        q, k = self.rnd(self.rope(q, ang)), self.rnd(self.rope(k, ang))
        mask = self.qsa_mask(x, f"{p}.indexer", ang)
        grp = c.nh // c.nkv
        kk, vv = k.repeat_interleave(grp, 1), v.repeat_interleave(grp, 1)
        sc = torch.einsum("thd,shd->hts", q, kk) / math.sqrt(c.hd)
        sc = sc.masked_fill(~mask[None], float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(sc, -1), vv)
        o = self.rnd(o * torch.sigmoid(gate))
        return self.lin(o.reshape(s, c.nh * c.hd), f"{p}.o_proj", f32=True)

    # -- MoE -----------------------------------------------------------------------------
    def moe(self, x, p: str):
        c, W = self.c, self.W
        probs = torch.softmax(x.float() @ W.get(f"{p}.gate.weight").T, dim=-1)
        order = torch.argsort(-probs, dim=-1, stable=True)[:, :c.topk]  # lowest id wins ties
        w = probs.gather(1, order)
        if c.norm_topk:
            w = w / w.sum(-1, keepdim=True)
        y = torch.zeros_like(x)
        for e in torch.unique(order).tolist():
            rows, slot = (order == e).nonzero(as_tuple=True)
            xe = x[rows]
            gw = W.get_fp8(f"{p}.experts.{e}.gate_proj.weight")
            uw = W.get_fp8(f"{p}.experts.{e}.up_proj.weight")
            dw = W.get_fp8(f"{p}.experts.{e}.down_proj.weight")
            oe = self.rnd(F.silu(xe @ gw.T) * (xe @ uw.T)) @ dw.T  # engine: mid stored BF16, down FP32
            y.index_add_(0, rows, oe * w[rows, slot][:, None])
            del gw, uw, dw
        sp = f"{p}.shared_expert"
        gate_s, up_s = x @ W.get(f"{sp}.gate_proj.weight").T, x @ W.get(f"{sp}.up_proj.weight").T
        if self.r2:
            gate_s, up_s = _bf16(gate_s), _bf16(up_s)
        sh = self.lin(self.rnd(F.silu(gate_s) * up_s), f"{sp}.down_proj", f32=True)  # engine: mid BF16, down FP32
        sh = sh * torch.sigmoid(x @ W.get(f"{p}.shared_expert_gate.weight").T)
        y = y + sh
        return _bf16(y) if self.r1 else y

    # -- layers --------------------------------------------------------------------------
    def run_layer(self, p: str, ltype: str, hs: list):
        """One decoder layer over several sequences (MoE is batched across them so each expert is read once)."""
        hs2, ys = [], []
        for h in hs:
            hn, x = self.hc_read(h, f"{p}.attn_hyper_connection")
            y = self.gdn(x, f"{p}.linear_attn") if ltype == "linear_attention" else self.gqa(x, f"{p}.self_attn")
            hs2.append(self.hc_write(h, hn, y, f"{p}.attn_hyper_connection"))
        reads = [self.hc_read(h, f"{p}.mlp_hyper_connection") for h in hs2]
        xs = torch.cat([r[1] for r in reads], 0)
        y_all = self.moe(xs, f"{p}.mlp")
        out, o = [], 0
        for h, (hn, _) in zip(hs2, reads):
            n = h.shape[0]
            out.append(self.hc_write(h, hn, y_all[o:o + n], f"{p}.mlp_hyper_connection"))
            o += n
        return out

    def embed(self, tokens):
        e = self.W.rows(Names.EMBED, [int(t) for t in tokens])
        return e[:, None, :].repeat(1, self.c.hc, 1).contiguous()

    def layer_step(self, i: int, hs: list, toks: list):
        if i in self.c.ple_layers:
            hs = [self.ple(h, t, i) for h, t in zip(hs, toks)]
        hs = self.run_layer(Names.layer(i), self.c.layer_types[i], hs)
        self.W.clear_cache()
        return hs

    def mtp_forward(self, hs: list, toks: list):
        """hs = pre-mixer hc_hidden_states per sequence -> mixer output x [S-1,H] per sequence."""
        c, W = self.c, self.W
        hh_in = []
        for h, t in zip(hs, toks):
            s = h.shape[0]
            emb = W.rows(Names.EMBED, [int(v) for v in t[1:]])
            e = self.lin(self.rms0c(emb, W.get("mtp.pre_fc_norm_embedding.weight"), c.H), "mtp.fc_embedding")
            hh = self.rms0c(h[:-1].reshape(s - 1, c.hc * c.H), W.get("mtp.pre_fc_norm_hidden.weight"), c.hc * c.H)
            hh = self.lin(hh.reshape(s - 1, c.hc, c.H), "mtp.fc_hidden")
            h0 = e[:, None, :] + hh
            hh_in.append(_bf16(h0) if self.r1 else h0)
        hs2 = self.run_layer(Names.MTP_LAYER, "full_attention", hh_in)
        xs = [self.exit_mix(h, Names.MTP_MIXER) for h in hs2]
        W.clear_cache()
        return xs


def run_reference(model: Qwen4RefModel, toks_list: list, sample_pos: list, with_mtp: bool = True, log: bool = False):
    """Layer-major forward over all prompts. Returns (captures, x_final, x_mtp, hc_hidden)."""
    c = model.c
    hs = [model.embed(t) for t in toks_list]
    cap = [[h[p].reshape(len(p), -1).clone()] for h, p in zip(hs, sample_pos)]
    for i in range(c.L):
        hs = model.layer_step(i, hs, toks_list)
        for cp, h, p in zip(cap, hs, sample_pos):
            cp.append(h[p].reshape(len(p), -1).clone())
        if log:
            print(f"[layer {i + 1}/{c.L}] done", file=sys.stderr, flush=True)
    xf = [model.exit_mix(h, Names.MIXER) for h in hs]
    model.W.clear_cache()
    xm = model.mtp_forward(hs, toks_list) if with_mtp and c.mtp_layers > 0 else None
    return cap, xf, xm, hs


def topk_logprobs(x, W: CkptWeights, k: int = TOPK_LOGPROBS, chunk_rows: int = 8192):
    """Stream lm_head in row chunks: running logsumexp + running top-k. x [N,H] -> (idx [N,k], logprob [N,k])."""
    n = x.shape[0]
    lse = torch.full((n,), float("-inf"))
    tv = torch.full((n, k), float("-inf"))
    ti = torch.zeros((n, k), dtype=torch.long)
    for r0, wc in W.iter_row_chunks(Names.LM_HEAD, chunk_rows):
        lg = x @ wc.T
        lse = torch.logaddexp(lse, torch.logsumexp(lg, -1))
        cv, ci = lg.topk(min(k, lg.shape[1]), -1)
        tv, sel = torch.cat([tv, cv], 1).topk(k, -1)
        ti = torch.cat([ti, ci + r0], 1).gather(1, sel)
    return ti, tv - lse[:, None]


# ---------------------------------------------------------------------------------------------
# --make-tiny
# ---------------------------------------------------------------------------------------------
def quant_block_fp8(w: np.ndarray, block: int = FP8_BLOCK) -> tuple[np.ndarray, np.ndarray]:
    n, k = w.shape
    nb, kb = -(-n // block), -(-k // block)
    sinv = np.ones((nb, kb), dtype=np.float32)
    q = np.empty((n, k), dtype=np.uint8)
    for i in range(nb):
        for j in range(kb):
            blk = np.ascontiguousarray(w[i * block:(i + 1) * block, j * block:(j + 1) * block], dtype=np.float32)
            amax = float(np.abs(blk).max())
            s = np.float32(amax / FP8_MAX) if amax > 0 else np.float32(1.0)
            sinv[i, j] = s
            q[i * block:(i + 1) * block, j * block:(j + 1) * block] = f32_to_fp8_e4m3(blk / s)
    return q, sinv


TINY_PLE_VOCABS = [61, 67, 71, 73, 79, 83, 89, 97]  # sum 620 = 4 shards x 155 rows
TINY_PLE_MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9], dtype=np.uint64).view(np.int64)


def build_tiny_weights(cfg: Cfg, seed: int = 20261205) -> dict:
    """Deterministic tiny weights in their stored dtypes (BF16 / F8_E4M3 + F32 scales / I64)."""
    _need_torch()
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    H, hc = cfg.H, cfg.hc

    def nrm(*shape: int, std: float) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(np.float32)

    def bf(name: str, a: np.ndarray) -> None:
        out[name] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16)

    def lin(prefix: str, n: int, k: int, gain: float = 1.0) -> None:
        bf(prefix + ".weight", nrm(n, k, std=gain / math.sqrt(k)))

    def normw(prefix: str, n: int) -> None:
        bf(prefix + ".weight", nrm(n, std=0.1))

    def fp8(prefix: str, n: int, k: int, gain: float) -> None:
        q, s = quant_block_fp8(nrm(n, k, std=gain / math.sqrt(k)))
        out[prefix + ".weight"] = torch.from_numpy(q).view(torch.float8_e4m3fn)
        out[prefix + ".weight_scale_inv"] = torch.from_numpy(s)

    def add_hc(p: str, inj: bool = True) -> None:
        normw(f"{p}.hc_norm", hc * H)
        lin(f"{p}.{Names.HC_DOWN}", cfg.lr, hc * H)
        bf(f"{p}.{Names.HC_UP}.weight", nrm(hc * H, cfg.lr, std=1.0))
        if inj:
            lin(f"{p}.{Names.HC_INJ}", hc, hc * H)

    def add_mlp(p: str) -> None:
        lin(f"{p}.gate", cfg.E, H)
        for e in range(cfg.E):
            fp8(f"{p}.experts.{e}.gate_proj", cfg.I, H, 1.0)
            fp8(f"{p}.experts.{e}.up_proj", cfg.I, H, 1.0)
            fp8(f"{p}.experts.{e}.down_proj", H, cfg.I, 0.5)
        lin(f"{p}.shared_expert.gate_proj", cfg.Is, H)
        lin(f"{p}.shared_expert.up_proj", cfg.Is, H)
        lin(f"{p}.shared_expert.down_proj", H, cfg.Is, 0.5)
        lin(f"{p}.shared_expert_gate", 1, H)

    def add_gdn(p: str) -> None:
        qkv = 2 * cfg.nk * cfg.kd + cfg.nv * cfg.vd
        lin(f"{p}.in_proj_qkv", qkv, H)
        lin(f"{p}.in_proj_z", cfg.nv * cfg.vd, H)
        lin(f"{p}.in_proj_a", cfg.nv, H)
        lin(f"{p}.in_proj_b", cfg.nv, H)
        lin(f"{p}.out_proj", H, cfg.nv * cfg.vd, 0.5)
        bf(f"{p}.conv1d.weight", nrm(qkv, 1, cfg.conv_k, std=0.4))
        bf(f"{p}.A_log", np.log(rng.uniform(1.0, 16.0, cfg.nv)).astype(np.float32))
        bf(f"{p}.dt_bias", nrm(cfg.nv, std=0.5))
        bf(f"{p}.norm.weight", 1.0 + nrm(cfg.vd, std=0.1))

    def add_attn(p: str) -> None:
        lin(f"{p}.q_proj", cfg.nh * 2 * cfg.hd, H)
        lin(f"{p}.k_proj", cfg.nkv * cfg.hd, H)
        lin(f"{p}.v_proj", cfg.nkv * cfg.hd, H)
        lin(f"{p}.o_proj", H, cfg.nh * cfg.hd, 0.5)
        normw(f"{p}.q_norm", cfg.hd)
        normw(f"{p}.k_norm", cfg.hd)
        lin(f"{p}.indexer.index_qk_proj", (cfg.inh + cfg.ikvh) * cfg.ihd, H)
        normw(f"{p}.indexer.q_layernorm", cfg.ihd)
        normw(f"{p}.indexer.k_layernorm", cfg.ihd)

    def add_block(p: str, lt: str) -> None:
        add_hc(f"{p}.attn_hyper_connection")
        add_hc(f"{p}.mlp_hyper_connection")
        if lt == "full_attention":
            add_attn(f"{p}.self_attn")
        else:
            add_gdn(f"{p}.linear_attn")
        add_mlp(f"{p}.mlp")

    def add_ple(pp: str) -> None:
        nph = cfg.ple_heads
        rps = sum(TINY_PLE_VOCABS) // cfg.parts
        assert sum(TINY_PLE_VOCABS) == rps * cfg.parts and len(TINY_PLE_VOCABS) == nph
        offs = np.concatenate([[0], np.cumsum(TINY_PLE_VOCABS)[:-1]]).astype(np.int64)
        pe = Names.ple_emb(pp)
        out[f"{pe}.layer_multipliers"] = torch.from_numpy(TINY_PLE_MULT.copy())
        out[f"{pe}.ngram_heads_offsets"] = torch.from_numpy(offs)
        out[f"{pe}.ngram_heads_vocab_sizes"] = torch.tensor(TINY_PLE_VOCABS, dtype=torch.int64)
        ws = 0.25  # single shared BF16 [1] scale for the concatenated table
        out[Names.ple_scale(pp)] = torch.tensor([ws], dtype=torch.bfloat16)
        for j in range(cfg.parts):
            q = f32_to_fp8_e4m3(nrm(rps, cfg.ple_dim // nph, std=1.0) / np.float32(ws))
            out[Names.ple_shard(pp, j)] = torch.from_numpy(q).view(torch.float8_e4m3fn)
        lin(f"{pp}.key_proj", hc * H, cfg.ple_dim)
        lin(f"{pp}.value_proj", H, cfg.ple_dim)
        for n in ("norm_key", "norm_query", "norm_conv"):
            normw(f"{pp}.{n}", hc * H)  # all three are [hc*H], applied per stream (group H)
        bf(f"{pp}.conv1d.weight", nrm(hc * H, 1, cfg.raw.get("ple_conv_kernel_size", 4), std=0.4))

    bf(Names.EMBED, nrm(cfg.V, H, std=0.5))
    bf(Names.LM_HEAD, nrm(cfg.V, H, std=6.0 / math.sqrt(H)))
    add_hc(Names.MIXER, inj=False)
    for i in range(cfg.L):
        add_block(Names.layer(i), cfg.layer_types[i])
        if i in cfg.ple_layers:
            add_ple(f"{Names.layer(i)}.ple")
    if cfg.mtp_layers > 0:
        normw("mtp.pre_fc_norm_embedding", H)
        lin("mtp.fc_embedding", H, H)
        normw("mtp.pre_fc_norm_hidden", hc * H)
        lin("mtp.fc_hidden", H, H)
        add_hc(Names.MTP_MIXER, inj=False)
        add_block(Names.MTP_LAYER, "full_attention")
    return out


def _write_tiny_tokenizer(ckpt: Path, cfg: Cfg) -> None:
    import base64
    import itertools

    ranks = [bytes([b]) for b in range(256)]
    pairs = list(itertools.product("abcdefghijklmnop", repeat=2))[: cfg.V - 16 - 256]
    ranks += ["".join(p).encode() for p in pairs]
    n_base = len(ranks)  # 496
    assert n_base + 16 == cfg.V
    lines = [f"{base64.b64encode(t).decode()} {r}" for r, t in enumerate(ranks)]
    (ckpt / "tiktoken.model").write_text("\n".join(lines) + "\n")
    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>",
             "</tool_response>", "<think>", "</think>"] + [f"<|reserved_{i}|>" for i in range(7)]
    tcfg = {
        "tokenizer_class": "Qwen4Tokenizer",
        "pat_str": r"[^\s]+|\s+",
        "added_tokens_decoder": {str(n_base + i): {"content": nm, "special": True} for i, nm in enumerate(names)},
        "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "model_max_length": 4096,
    }
    (ckpt / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2) + "\n")


def make_tiny(out_dir: str | Path, *, seq_len: int = 48, seed: int = 20261205, act_round: str = "spec",
              ple_token_order: str = "current_first", ple_eos_policy: str = "reset_after",
              ple_ctx_fill: str = "pad") -> dict:
    """Write checkpoint + golden. Returns summary dict (shapes, min top-1 margin)."""
    _need_torch()
    from safetensors.torch import save_file

    out = Path(out_dir)
    ckpt = out / "checkpoint"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfgd = tiny_config_dict()
    cfg = Cfg.from_dict(cfgd)
    (ckpt / "config.json").write_text(json.dumps(cfgd, indent=2) + "\n")
    _write_tiny_tokenizer(ckpt, cfg)
    weights = build_tiny_weights(cfg, seed)
    save_file(weights, str(ckpt / "model.safetensors"), metadata={"format": "pt", "generator": "tools/qwen4_golden.py"})
    del weights

    rng = np.random.default_rng(seed + 1)
    toks = rng.integers(0, cfg.eos, size=seq_len)
    for pos in (seq_len * 5 // 12, seq_len * 33 // 48):  # EOS mid-sequence (exercises PLE reset)
        toks[pos] = cfg.eos
    toks = toks.astype(np.int64)

    W = CkptWeights(ckpt)
    try:
        with torch.inference_mode():
            model = Qwen4RefModel(cfg, W, act_round=act_round, ple_token_order=ple_token_order,
                                  ple_eos_policy=ple_eos_policy, ple_ctx_fill=ple_ctx_fill)
            allpos = [torch.arange(seq_len)]
            cap, xf, xm, _ = run_reference(model, [toks], allpos, with_mtp=True)
            head = W.get(Names.LM_HEAD, cache=False)
            logits = xf[0] @ head.T
            mtp_logits = xm[0] @ head.T
            ple_idx = model.ple_indices(toks, f"{Names.layer(cfg.ple_layers[0])}.ple")
    finally:
        W.close()

    # clone() leaves inference-mode tensors behind (safe for save_file)
    per_layer = torch.stack(cap[0], 0).clone()  # [L+1, S, hc*H]
    logits, mtp_logits = logits.clone(), mtp_logits.clone()
    for name, t in (("per_layer_h", per_layer), ("final_logits", logits), ("mtp_logits", mtp_logits)):
        if not bool(torch.isfinite(t).all()):
            raise FloatingPointError(f"non-finite values in reference {name}")
    top2 = logits.topk(2, -1).values
    margin = float((top2[:, 0] - top2[:, 1]).min())
    meta = dict(ASSUMPTIONS)
    meta.update({
        "ple_token_order": ple_token_order, "ple_eos_policy": ple_eos_policy, "ple_ctx_fill": ple_ctx_fill,
        "act_round": act_round, "seed": str(seed), "min_top1_margin": f"{margin:.6f}", "eos_token_id": str(cfg.eos),
    })
    gold = {
        "tokens": torch.from_numpy(toks.astype(np.int32)),
        "per_layer_h": per_layer.float(),
        "final_logits": logits.float().contiguous(),
        "mtp_logits": mtp_logits.float().contiguous(),
        "ple_indices": torch.from_numpy(ple_idx.astype(np.int64)),  # extra: for G0 hash checks
    }
    save_file(gold, str(out / "golden_tiny.safetensors"), metadata=meta)
    return {"shapes": {k: tuple(v.shape) for k, v in gold.items()}, "min_top1_margin": margin}


# ---------------------------------------------------------------------------------------------
# Tokenizer (tiktoken optional)
# ---------------------------------------------------------------------------------------------
def load_tokenizer(model_dir: str | Path, pat_str: str | None = None):
    import base64

    try:
        import tiktoken
    except ImportError as e:
        raise RuntimeError("tiktoken is required for prompt tokenization (or pass pre-tokenized prompts)") from e
    d = Path(model_dir)
    ranks: dict[bytes, int] = {}
    for line in (d / "tiktoken.model").read_text().splitlines():
        if line.strip():
            tok, r = line.split()
            ranks[base64.b64decode(tok)] = int(r)
    tcfg = json.loads((d / "tokenizer_config.json").read_text()) if (d / "tokenizer_config.json").exists() else {}
    specials = {v["content"]: int(k) for k, v in tcfg.get("added_tokens_decoder", {}).items()}
    if not specials:
        specials = dict(PLAN_SPECIALS)
    pat = pat_str or tcfg.get("pretokenize_regex") or tcfg.get("pat_str")
    if not pat:
        raise RuntimeError("pretokenize_regex / pat_str not found in tokenizer_config.json; pass --pat-str")
    enc = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks, special_tokens=specials)
    return enc, specials, len(ranks)


def render_chat(messages: list[dict]) -> str:
    """Minimal ChatML + generation prompt matching Qwen4 default thinking header."""
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return s + "<|im_start|>assistant\n<think>"


def prompt_to_text(spec: Any) -> str | None:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict) and "text" in spec:
        return spec["text"]
    if isinstance(spec, dict) and "messages" in spec:
        return render_chat(spec["messages"])
    return None


def load_prompts(path: str | None) -> dict[str, Any]:
    if not path:
        return dict(BUILTIN_PROMPTS)
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        raw = {item["name"]: item for item in raw}
    return raw


def verify_tokenizer(model_dir: str, pat_str: str | None = None) -> int:
    enc, specials, n_base = load_tokenizer(model_dir, pat_str)
    cfgp = Path(model_dir) / "config.json"
    vocab = Cfg.from_dict(json.loads(cfgp.read_text())).V if cfgp.exists() else None
    print(f"base ranks={n_base} specials={len(specials)} total={n_base + len(specials)} config.vocab_size={vocab}")
    bad = 0
    for name, tid in PLAN_SPECIALS.items():
        got = specials.get(name)
        if got != tid:
            bad += 1
            print(f"  MISMATCH special {name}: plan={tid} checkpoint={got}")
    for name, spec in BUILTIN_PROMPTS.items():
        text = prompt_to_text(spec)
        ids = enc.encode(text, allowed_special="all")
        print(f"[{name}] {len(ids)} tokens\n  text={text!r}\n  ids={ids}")
        print("  pieces=" + " ".join(repr(enc.decode_single_token_bytes(i)) for i in ids))
    try:
        from transformers import AutoTokenizer  # optional cross-check

        hf = AutoTokenizer.from_pretrained(model_dir)
        for name, spec in BUILTIN_PROMPTS.items():
            if isinstance(spec, dict) and "messages" in spec:
                ref = hf.apply_chat_template(spec["messages"], add_generation_prompt=True, tokenize=True)
            else:
                ref = hf(prompt_to_text(spec))["input_ids"]
            ours = enc.encode(prompt_to_text(spec), allowed_special="all")
            print(f"  HF cross-check [{name}]: {'OK' if list(ref) == ours else 'DIFFERS'}")
    except Exception as e:  # noqa: BLE001 - purely informational
        print(f"  (transformers cross-check skipped: {type(e).__name__}: {e})")
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------
# --check-hf
# ---------------------------------------------------------------------------------------------
def check_hf(model_dir: str) -> int:
    d = Path(model_dir)
    files = sorted(d.glob("encoding_qwen4*.py")) + sorted(d.glob("modeling_*.py"))
    if not files:
        print(f"no encoding_qwen4*.py / modeling_*.py in {d}")
        return 1
    pat = re.compile(r"multiplier|ngram|n_gram|eos|reset|%\s*vocab|\^", re.I)
    for f in files:
        print(f"=== {f.name}")
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            if pat.search(line):
                print(f"{ln:5d}: {line.rstrip()}")
    cfg = Cfg.from_dict(json.loads((d / "config.json").read_text()))
    print("\nCandidate indices for probe stream [5, 9, 5, EOS, 9, 5, 7] with head-0 (bigram) and last head (trigram):")
    probe = np.array([5, 9, 5, cfg.eos, 9, 5, 7], dtype=np.int64)
    W = CkptWeights(d)
    try:
        pp = f"{Names.layer(cfg.ple_layers[0])}.ple"
        m, off, vs = (W.get(f"{Names.ple_emb(pp)}.{x}", cache=False).numpy() for x in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"))
    finally:
        W.close()
    for order in ("current_first", "oldest_first"):
        for pol in ("reset_after", "reset_at"):
            for fill in ("pad", "zero"):
                r = ple_hash_indices(probe, m, off, vs, ngram_size=cfg.ngram, heads_per_ngram=cfg.hpn, eos_id=cfg.eos,
                                     order=order, eos_policy=pol, ctx_fill=fill)
                print(f"  {order:14s} {pol:11s} fill={fill:4s} head0={r[:, 0].tolist()} lastHead={r[:, -1].tolist()}")
    print("Compare against the source excerpts above (term order, whether EOS is hashed before/after reset, fill value).")
    return 0


# ---------------------------------------------------------------------------------------------
# --dump-35b
# ---------------------------------------------------------------------------------------------
def _sample_positions(s: int, m: int) -> torch.Tensor:
    if s <= m:
        return torch.arange(s)
    return torch.unique(torch.linspace(0, s - 1, m).round().long())


def dump_35b(args: argparse.Namespace) -> int:
    _need_torch()
    from safetensors.torch import save_file

    mdir = Path(args.model_dir)
    cfg = Cfg.from_dict(json.loads((mdir / "config.json").read_text()))
    W = CkptWeights(mdir)
    missing = [n for n in required_names(cfg) if not W.has(n)]
    if missing:
        print(f"ERROR: {len(missing)} expected tensors missing from the index, e.g.:", file=sys.stderr)
        for n in missing[:25]:
            print("  " + n, file=sys.stderr)
        print("Fix class Names / required_names() to the checkpoint's real naming.", file=sys.stderr)
        return 2
    consumed = set(required_names(cfg))
    extra: dict[str, int] = {}
    for n in W.entries:
        if n not in consumed and not n.startswith("model.visual."):
            key = re.sub(r"\d+", "#", n)
            extra[key] = extra.get(key, 0) + 1
    for k, v in sorted(extra.items()):
        print(f"note: unconsumed tensor family {k} x{v}", file=sys.stderr)

    prompts = load_prompts(args.prompts_json)
    enc = None
    names, toks_list = [], []
    for name, spec in prompts.items():
        if isinstance(spec, dict) and "tokens" in spec:
            ids = [int(t) for t in spec["tokens"]]
        else:
            if enc is None:
                enc = load_tokenizer(mdir, args.pat_str)[0]
            ids = enc.encode(prompt_to_text(spec), allowed_special="all")
        if len(ids) < 2:
            print(f"skip prompt {name}: <2 tokens", file=sys.stderr)
            continue
        names.append(name)
        toks_list.append(np.asarray(ids, dtype=np.int64))
    sample_pos = [_sample_positions(len(t), args.max_sample_positions) for t in toks_list]

    out: dict[str, Any] = {}
    with torch.inference_mode():
        model = Qwen4RefModel(cfg, W, act_round=args.act_round, ple_token_order=args.ple_token_order,
                              ple_eos_policy=args.ple_eos_policy, ple_ctx_fill=args.ple_ctx_fill)
        cap, xf, xm, hs = run_reference(model, toks_list, sample_pos, with_mtp=True, log=True)
        del hs
        xs = torch.cat(xf + (xm or []), 0)
        idx, lp = topk_logprobs(xs, W, TOPK_LOGPROBS)
        o = 0
        for i, (t, p, cp) in enumerate(zip(toks_list, sample_pos, cap)):
            n = len(t)
            kf = lambda k: GOLDEN_KEYS[k].format(i=i)  # noqa: E731
            out[kf("token_ids")] = torch.from_numpy(t.astype(np.int32))
            out[kf("sample_pos")] = p.to(torch.int32)
            out[kf("per_layer_h")] = torch.stack(cp, 0).float().contiguous()
            # row r (r = 0..S-2) predicts ids[r+1]; the last position's row has no target and is dropped
            out[kf("indices")] = idx[o:o + n - 1].to(torch.int32).contiguous()
            out[kf("logprobs")] = lp[o:o + n - 1].to(torch.bfloat16).contiguous()
            o += n
        if xm:
            for i, t in enumerate(toks_list):
                n = len(t) - 1
                out[GOLDEN_KEYS["mtp_indices"].format(i=i)] = idx[o:o + n].to(torch.int32).contiguous()
                out[GOLDEN_KEYS["mtp_logprobs"].format(i=i)] = lp[o:o + n].to(torch.bfloat16).contiguous()
                o += n
    meta = dict(ASSUMPTIONS)
    meta.update({"ple_token_order": args.ple_token_order, "ple_eos_policy": args.ple_eos_policy,
                 "ple_ctx_fill": args.ple_ctx_fill, "act_round": args.act_round,
                 "prompts": json.dumps([{"name": nm, "num_tokens": int(len(t))} for nm, t in zip(names, toks_list)])})
    save_file(out, args.out, metadata=meta)
    W.close()
    print(f"wrote {args.out}: {len(out)} tensors for prompts {names}")  # ids_{i} order == names order
    return 0


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-tiny", action="store_true")
    ap.add_argument("--out-dir")
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--dump-35b", action="store_true")
    ap.add_argument("--model-dir")
    ap.add_argument("--prompts-json")
    ap.add_argument("--out")
    ap.add_argument("--max-sample-positions", type=int, default=32)
    ap.add_argument("--verify-tokenizer", metavar="MODEL_DIR")
    ap.add_argument("--check-hf", metavar="MODEL_DIR")
    ap.add_argument("--pat-str")
    ap.add_argument("--ple-token-order", choices=["current_first", "oldest_first"], default="current_first")
    ap.add_argument("--ple-eos-policy", choices=["reset_after", "reset_at"], default="reset_after")
    ap.add_argument("--ple-ctx-fill", choices=["pad", "zero"], default="pad")
    ap.add_argument("--act-round", choices=["none", "spec", "all", "engine"], default="spec")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.verify_tokenizer:
        return verify_tokenizer(a.verify_tokenizer, a.pat_str)
    if a.check_hf:
        return check_hf(a.check_hf)
    if a.make_tiny:
        if not a.out_dir:
            ap.error("--make-tiny requires --out-dir")
        info = make_tiny(a.out_dir, seq_len=a.seq_len, act_round=a.act_round, ple_token_order=a.ple_token_order,
                         ple_eos_policy=a.ple_eos_policy, ple_ctx_fill=a.ple_ctx_fill)
        print(json.dumps(info, indent=2))
        if info["min_top1_margin"] < 0.25:
            print("WARNING: min top-1 logit margin < 0.25; top-1 agreement gate may be flaky", file=sys.stderr)
        return 0
    if a.dump_35b:
        if not (a.model_dir and a.out):
            ap.error("--dump-35b requires --model-dir and --out")
        return dump_35b(a)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
