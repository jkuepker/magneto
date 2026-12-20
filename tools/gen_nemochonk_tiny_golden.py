#!/usr/bin/env python3
"""Synthetic `nemochonk-tiny` checkpoint + golden logits generator (G1-N gate).

OFFLINE TOOLING ONLY (magneto `tools/`): never on the `magneto-serve` / `magneto-bench` hot path.
Pure numpy (float64 reference math); no torch / safetensors / transformers dependency (safetensors files are written
with a minimal hand-written writer: u64 LE header length + JSON header padded to 8 B + raw little-endian bytes).

Writes into `--out` (the checkpoint lives in its own `checkpoint/` directory because
`SafetensorsIndex::load_directory_index` indexes EVERY `*.safetensors` of a directory, and strict loading rejects the
golden tensors as unclaimed):
  checkpoint/params.json   Mistral consolidated params.json layout (parsed by models/nemochonk/src/config.cpp):
                           attention dims top-level (n_heads / n_kv_heads / head_dim), `dsa` = the indexer
                           {n_heads, head_dim, topk, norm_eps}, `gdp`, `moe`, `residual.wide_residual.retention`,
                           top-level hidden_dim / squared_relu_tanh_clamp_scale; `hybrid_layer_pattern: "M-*E"`
  checkpoint/tekken.json   tiny tekken v15-shaped tokenizer (256 ids: 5 specials + 251 byte ranks; accepted by
                           `TekkenTokenizer::from_json`: same pre-tokenizer pattern, <unk> <s> </s> [INST] [/INST] at 0..4)
  checkpoint/consolidated.safetensors
                           all weights under the REAL Mistral consolidated names (strict `build_nemochonk_load_plan`):
                           BF16 matrices / norms / connection logits / A_log / dt_bias / router_biases, per-expert U8
                           MXFP4 E2M1 blocks `layers.{m}.experts.{e}.w{1,2}.weight` + UE8M0 `...weight_scale`
  golden_tiny.safetensors  prompt_ids I32 [P], prefill_logits F32 [P, V], decode_ids I32 [D], decode_logits F32 [D, V],
                           block_streams F32 [num_blocks, P, 3, dim] (prefill streams after every block; BF16 values)

The equations and the BF16 rounding points follow the contract at the top of `models/nemochonk/src/nemochonk_graph.hpp`
(`bf16(...)` = one RNE round to BF16, `f32(...)` = one round to F32):
  * wide-residual streams are BF16: after init and after every write;
  * GDP decay / beta projections are BF16 GEMM outputs; the Householder output o = bf16(S q) (state stays F32);
  * DSA indexer weights wi = bf16(xn @ weights_proj^T), scaled by (ih * ihd)^-0.5 in F32 inside the indexer;
  * routed MXFP4 experts keep the stage-1 intermediate clamped_relu2(W1 z) in F32 (no BF16 rounding before W2);
  * dense / shared FFNs round clamped_relu2 to BF16 (BF16 kernel output feeding a BF16 GEMM).
Self-checks (hard asserts): MXFP4 pack -> unpack round trip is exact; prompt prefill (one chunk) == token-by-token
decode (max_abs_diff < 1e-4); greedy decode continuation == prefill of prompt + continuation (< 1e-4); all finite.

Resolved ambiguities (documented here so the C++ graph / GPU test mirror them):
  * l2norm(x, eps) = x * rsqrt(sum(x^2) + eps)  (FLA convention).
  * Causal depthwise conv: out[t, c] = sum_{i<K} w[c, i] * x[t - (K - 1) + i, c]  (w[:, K-1] multiplies the current
    token); weights are SEPARATE q_conv1d [q_dim, K] / k_conv1d [k_dim, K] / v_conv1d [v_dim, K] over the packed
    q | k | v channels; conv state = last K-1 PRE-conv BF16 qkv rows.
  * The indexer `q_input_norm` LayerNorm output and every activation feeding a GEMM are BF16 (the GEMMs are BF16 in).
  * GDP rmsnorm group = v_head_dim (64), weight `o_norm.weight` per channel [n_v_heads * 64].
  * MoE shortcut `sc` is read from the PRE-mixer streams; the shared expert reads the POST-mixer streams; the
    final write uses update = f32(routed) + f32(shared). Router: key = sigmoid(logit) + bias (router_bias_space
    "score"), top-k by (key desc, id asc), weights = p / sum(p) * routed_scale.
  * DSA selection: all j <= pos when pos + 1 <= index_topk, else top-index_topk by (score desc, j asc); attention
    scale 1 / sqrt(head_dim).
  * Tiny tekken: 5 specials instead of the real 1000 (vocab 256 cannot hold them; the tokenizer requires <unk> <s>
    </s> [INST] [/INST] at ids 0..4); ranks 0..250 are the single bytes 0x00..0xFA (0xF5..0xFF never occur in valid
    UTF-8, so the byte fallback is still complete for UTF-8 text).

Tiny dims satisfy the kernel constraints: GDP dk = 128, dv = 64, K = 4; DSA head_dim in {128, 256}, indexer heads
<= 8, indexer head_dim % 8 == 0; MoE latent and expert_hidden / tp (tp <= 2) multiples of 32, E <= 512, topk <= 32.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------------------------------------------------------
# Tiny config
# ------------------------------------------------------------------------------------------------------------------
PATTERN = "M-*E"
DIM = 256
HIDDEN = 512
VOCAB = 256
EPS = 1e-5
L2_EPS = 1e-6
MAX_FORGET = 0.1
NUM_RES = 3
CLAMP = 16.0          # squared_relu_tanh_clamp_scale
MAX_POS = 4096

GDP = dict(n_qk_heads=4, n_v_heads=4, qk_head_dim=128, v_head_dim=64, num_householder=3, conv_kernel_size=4)
ATTN = dict(n_heads=4, n_kv_heads=1, head_dim=256)                  # top-level params.json: DSA attention
INDEXER = dict(n_heads=4, head_dim=128, topk=8, norm_eps=1e-6)      # params.json `dsa` section: the indexer
MOE = dict(num_experts=16, num_experts_per_tok=4, routed_scale=3.16, expert_hidden_dim=256, expert_latent_dim=64,
           shortcut_moe_pos1=True, router_bias_space="score")
SHARED_HIDDEN = 256   # shared_experts hidden (not in params.json; the graph reads it from the w1 shape)
MAX_TP = 2

NUM_SPECIAL = 5
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
# Must equal `kTekkenPattern` (models/nemochonk/include/nemochonk/constants.hpp) verbatim.
TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def check_kernel_constraints() -> None:
    assert GDP["qk_head_dim"] == 128 and GDP["v_head_dim"] == 64 and GDP["conv_kernel_size"] == 4
    assert 1 <= GDP["num_householder"] <= 3 and GDP["n_qk_heads"] == GDP["n_v_heads"]
    assert GDP["n_v_heads"] % MAX_TP == 0 and ATTN["n_heads"] % MAX_TP == 0 and ATTN["n_kv_heads"] == 1
    assert ATTN["head_dim"] in (128, 256)
    assert 1 <= INDEXER["n_heads"] <= 8 and INDEXER["head_dim"] % 8 == 0 and INDEXER["head_dim"] <= 256
    assert MOE["expert_latent_dim"] % 32 == 0 and MOE["expert_hidden_dim"] % (32 * MAX_TP) == 0
    assert MOE["num_experts"] <= 512 and 1 <= MOE["num_experts_per_tok"] <= min(32, MOE["num_experts"])
    assert SHARED_HIDDEN % MAX_TP == 0 and HIDDEN % MAX_TP == 0 and VOCAB % MAX_TP == 0
    assert NUM_SPECIAL == len(SPECIALS) >= 5


# ------------------------------------------------------------------------------------------------------------------
# Scalar codecs (bit-exact with tools/dtypes.py conventions)
# ------------------------------------------------------------------------------------------------------------------
def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """IEEE float32 -> bfloat16 bits, round-to-nearest-even (NaN kept quiet)."""
    f = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    u = f.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(f), ((u >> 16) | 0x40).astype(np.uint16), r)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16(x: np.ndarray) -> np.ndarray:
    """One RNE round to BF16 (via F32), returned as float64."""
    return bf16_bits_to_f32(f32_to_bf16_bits(x)).astype(np.float64)


def f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float64)


E2M1_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
E2M1_TABLE = np.concatenate([E2M1_MAGS, -E2M1_MAGS])
MX_BLOCK = 32


def mxfp4_quantize(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OCP MXFP4 (E2M1 + UE8M0 block-32 along the last axis). Returns (packed U8, scale U8, dequantized f64).

    scale = 2^ceil(log2(amax / 6)) (byte = exp + 127 clamped to [1, 254]); element code = RNE to the nearest E2M1
    magnitude (ties -> even code); low nibble = even column, high nibble = odd column; bit 3 = sign.
    """
    *lead, cols = w.shape
    assert cols % MX_BLOCK == 0
    g = np.asarray(w, dtype=np.float64).reshape(*lead, cols // MX_BLOCK, MX_BLOCK)
    amax = np.abs(g).max(axis=-1)
    e = np.where(amax > 0.0, np.ceil(np.log2(np.maximum(amax, 1e-300) / 6.0)), -126.0)
    sbyte = np.clip(e + 127.0, 1.0, 254.0).astype(np.uint8)
    scale = np.exp2(sbyte.astype(np.float64) - 127.0)
    x = g / scale[..., None]
    d = np.abs(np.abs(x)[..., None] - E2M1_MAGS)
    d = d * np.where(np.arange(8) % 2 == 1, 1.0 + 1e-12, 1.0)  # exact midpoint ties -> even code
    code = np.argmin(d, axis=-1).astype(np.uint8)
    neg = (x < 0.0) & (code != 0)
    nib = (code | np.where(neg, 8, 0).astype(np.uint8)).reshape(*lead, cols)
    deq = (np.where(neg, -1.0, 1.0) * E2M1_MAGS[code] * scale[..., None]).reshape(*lead, cols)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)
    return packed, sbyte, deq


def mxfp4_dequant(packed: np.ndarray, sbyte: np.ndarray) -> np.ndarray:
    nib = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    cols = nib.shape[-1]
    val = E2M1_TABLE[nib].reshape(*nib.shape[:-1], cols // MX_BLOCK, MX_BLOCK)
    return (val * np.exp2(sbyte.astype(np.float64) - 127.0)[..., None]).reshape(nib.shape)


# ------------------------------------------------------------------------------------------------------------------
# Safetensors writer
# ------------------------------------------------------------------------------------------------------------------
_NP_DT = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "I32": np.int32}


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]], metadata: dict[str, str]) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(tensors):
        dt, arr = tensors[name]
        a = np.ascontiguousarray(np.asarray(arr, dtype=_NP_DT[dt]).astype(np.dtype(_NP_DT[dt]).newbyteorder("<")))
        b = a.tobytes()
        header[name] = {"dtype": dt, "shape": [int(s) for s in a.shape], "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


# ------------------------------------------------------------------------------------------------------------------
# Pattern -> blocks
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Block:
    idx: int
    mixer_sublayer: int
    mixer: str               # "gdp" | "dsa"
    ffn: str = "none"        # "none" | "dense" | "moe"
    ffn_sublayer: int = -1

    @property
    def ffn_prefix(self) -> str:
        """Safetensors prefix of the FFN parameters (dense: own sublayer index; MoE: the mixer's)."""
        return f"layers.{self.ffn_sublayer if self.ffn == 'dense' else self.mixer_sublayer}."


def parse_pattern(pattern: str) -> list[Block]:
    blocks: list[Block] = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append(Block(len(blocks), i, "gdp" if ch == "M" else "dsa"))
        elif ch in "-E":
            if not blocks or blocks[-1].ffn != "none":
                raise ValueError(f"pattern char {i} ({ch!r}) has no free preceding mixer")
            blocks[-1].ffn = "dense" if ch == "-" else "moe"
            blocks[-1].ffn_sublayer = i
        else:
            raise ValueError(f"bad pattern char {ch!r}")
    return blocks


# Wide-residual connection names (relative to a `layers.{i}.` prefix).
def conn_read(base: str) -> str:
    return base + "reader.read_logit"


def conn_write(base: str) -> str:
    return base + "writer.write_logit"


def conn_retention(base: str) -> str:
    return base + "writer.discount.retention_logit"


# ------------------------------------------------------------------------------------------------------------------
# Weights
# ------------------------------------------------------------------------------------------------------------------
class Weights:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.tensors: dict[str, tuple[str, np.ndarray]] = {}
        self.ref: dict[str, np.ndarray] = {}

    def normal(self, shape: tuple[int, ...], std: float, mean: float = 0.0) -> np.ndarray:
        return mean + std * self.rng.standard_normal(shape)

    def add_bf16(self, name: str, a: np.ndarray) -> None:
        assert name not in self.tensors, name
        bits = f32_to_bf16_bits(a)
        self.tensors[name] = ("BF16", bits)
        self.ref[name] = bf16_bits_to_f32(bits).astype(np.float64)

    def lin(self, name: str, out_f: int, in_f: int, gain: float = 1.0) -> None:
        self.add_bf16(name, self.normal((out_f, in_f), gain / math.sqrt(in_f)))

    def norm(self, name: str, n: int) -> None:
        self.add_bf16(name, self.normal((n,), 0.1, 1.0))

    def connection(self, base: str) -> None:
        """`{base}reader.read_logit`, `writer.write_logit`, `writer.discount.retention_logit` [num_residuals] (BF16;
        the loader casts them to F32)."""
        self.add_bf16(conn_read(base), self.normal((NUM_RES,), 0.5))
        self.add_bf16(conn_write(base), self.normal((NUM_RES,), 0.5))
        self.add_bf16(conn_retention(base), self.normal((NUM_RES,), 0.5, 1.0))

    def experts(self, prefix: str, w1: np.ndarray, w2: np.ndarray) -> None:
        """Per-expert U8 MXFP4: `{prefix}experts.{e}.w1.weight` [I, lat/2] + `.w1.weight_scale` [I, lat/32],
        `.w2.weight` [lat, I/2] + `.w2.weight_scale` [lat, I/32]. Reference keeps the dequantized [E, ...] stacks."""
        deq1, deq2 = [], []
        for e in range(w1.shape[0]):
            for which, w, deqs in (("w1", w1[e], deq1), ("w2", w2[e], deq2)):
                packed, sbyte, deq = mxfp4_quantize(w)
                assert np.array_equal(mxfp4_dequant(packed, sbyte), deq), "MXFP4 pack/unpack round trip mismatch"
                base = f"{prefix}experts.{e}.{which}."
                self.tensors[base + "weight"] = ("U8", packed)
                self.tensors[base + "weight_scale"] = ("U8", sbyte)
                deqs.append(deq)
        self.ref[prefix + "#ref.experts.w1"] = np.stack(deq1)   # [E, I, lat]
        self.ref[prefix + "#ref.experts.w2"] = np.stack(deq2)   # [E, lat, I]


def build_weights(blocks: list[Block], rng: np.random.Generator) -> Weights:
    W = Weights(rng)
    W.add_bf16("tok_embeddings.weight", W.normal((VOCAB, DIM), 1.0))
    W.norm("norm.weight", DIM)
    W.lin("output.weight", VOCAB, DIM)
    W.add_bf16("wide_residual_readout.read_logit", W.normal((NUM_RES,), 0.5))

    nqk, nv, dk, dv, hr, kc = (GDP["n_qk_heads"], GDP["n_v_heads"], GDP["qk_head_dim"], GDP["v_head_dim"],
                               GDP["num_householder"], GDP["conv_kernel_size"])
    nq, hd = ATTN["n_heads"], ATTN["head_dim"]
    ih, ihd = INDEXER["n_heads"], INDEXER["head_dim"]
    E, I, lat = MOE["num_experts"], MOE["expert_hidden_dim"], MOE["expert_latent_dim"]

    for b in blocks:
        P = f"layers.{b.mixer_sublayer}."
        A = P + "attention."
        W.norm(P + "attention_norm.weight", DIM)
        W.connection(P + "attention_connection.")
        if b.mixer == "gdp":
            W.lin(A + "wq.weight", nqk * dk, DIM)
            W.lin(A + "wk.weight", hr * nqk * dk, DIM)          # head-major [h][r][dk]
            W.lin(A + "wv.weight", hr * nv * dv, DIM)           # head-major [h][r][dv]
            W.lin(A + "wo_gate.weight", nv * dv, DIM)
            W.lin(A + "w_decay.weight", nv, DIM, gain=0.1)
            W.lin(A + "w_beta.weight", nv * hr, DIM)            # head-major [h][r]
            W.add_bf16(A + "q_conv1d.weight", W.normal((nqk * dk, kc), 0.5))
            W.add_bf16(A + "k_conv1d.weight", W.normal((hr * nqk * dk, kc), 0.5))
            W.add_bf16(A + "v_conv1d.weight", W.normal((hr * nv * dv, kc), 0.5))
            W.add_bf16(A + "decay.A_log", np.log(rng.uniform(1.0, 16.0, nv)))
            W.add_bf16(A + "decay.dt_bias", np.log(np.expm1(rng.uniform(1e-3, 0.1, nv))))
            W.norm(A + "o_norm.weight", nv * dv)                # per channel
            W.lin(A + "wo.weight", DIM, nv * dv, gain=0.5)
        else:
            W.lin(A + "wq.weight", nq * hd, DIM)
            W.lin(A + "wk.weight", hd, DIM)
            W.lin(A + "wv.weight", hd, DIM)
            W.lin(A + "wo.weight", DIM, nq * hd, gain=0.5)
            W.lin(A + "indexer.wq_b.weight", ih * ihd, DIM)
            W.lin(A + "indexer.wk.weight", ihd, DIM)
            W.lin(A + "indexer.weights_proj.weight", ih, DIM)
            W.norm(A + "indexer.q_input_norm.weight", DIM)
            W.add_bf16(A + "indexer.q_input_norm.bias", W.normal((DIM,), 0.1))
            W.norm(A + "indexer.k_norm.weight", ihd)
            W.add_bf16(A + "indexer.k_norm.bias", W.normal((ihd,), 0.1))
        if b.ffn == "none":
            continue
        F = b.ffn_prefix
        W.norm(F + "ffn_norm.weight", DIM)
        W.connection(F + "ffn_connection.")
        if b.ffn == "dense":
            W.lin(F + "ffn.ffn.w1.weight", HIDDEN, DIM)
            W.lin(F + "ffn.ffn.w2.weight", DIM, HIDDEN, gain=0.25)
        else:
            W.lin(P + "gate.weight", E, DIM)
            W.add_bf16(P + "router_biases", W.normal((E,), 0.01))
            W.add_bf16(P + "shortcut_moe_reader.read_logit", W.normal((NUM_RES,), 0.5))
            W.norm(P + "shortcut_moe_pre_norm.weight", DIM)
            W.lin(P + "routed_expert_down_proj.weight", lat, DIM)
            W.norm(P + "routed_expert_norm.weight", lat)
            W.lin(P + "routed_expert_up_proj.weight", DIM, lat, gain=0.5)
            W.experts(P, W.normal((E, I, lat), 1.0 / math.sqrt(lat)), W.normal((E, lat, I), 0.25 / math.sqrt(I)))
            W.lin(P + "shared_experts.w1.weight", SHARED_HIDDEN, DIM)
            W.lin(P + "shared_experts.w2.weight", DIM, SHARED_HIDDEN, gain=0.25)
    return W


# ------------------------------------------------------------------------------------------------------------------
# Float64 reference
# ------------------------------------------------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def crelu2(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, CLAMP * np.tanh(x / CLAMP)) ** 2


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = EPS) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def l2norm(x: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


@dataclass
class SeqState:
    length: int = 0
    conv: dict[int, np.ndarray] = field(default_factory=dict)   # [K-1, C] pre-conv BF16 qkv rows
    rec: dict[int, np.ndarray] = field(default_factory=dict)    # [nv, dv, dk] (F32 semantics, unrounded)
    k: dict[int, np.ndarray] = field(default_factory=dict)      # [L, hd]
    v: dict[int, np.ndarray] = field(default_factory=dict)      # [L, hd]
    ik: dict[int, np.ndarray] = field(default_factory=dict)     # [L, ihd]


class Reference:
    def __init__(self, blocks: list[Block], W: dict[str, np.ndarray]) -> None:
        self.blocks = blocks
        self.W = W

    def new_state(self) -> SeqState:
        st = SeqState()
        nqk, nv, dk, dv, hr, kc = (GDP["n_qk_heads"], GDP["n_v_heads"], GDP["qk_head_dim"], GDP["v_head_dim"],
                                   GDP["num_householder"], GDP["conv_kernel_size"])
        C = nqk * dk + hr * nqk * dk + hr * nv * dv
        for b in self.blocks:
            m = b.mixer_sublayer
            if b.mixer == "gdp":
                st.conv[m] = np.zeros((kc - 1, C))
                st.rec[m] = np.zeros((nv, dv, dk))
            else:
                st.k[m] = np.zeros((0, ATTN["head_dim"]))
                st.v[m] = np.zeros((0, ATTN["head_dim"]))
                st.ik[m] = np.zeros((0, INDEXER["head_dim"]))
        return st

    # ---- wide residual (BF16 streams) ----
    def read(self, S: np.ndarray, rl: str) -> np.ndarray:
        return np.einsum("tsd,s->td", S, sigmoid(self.W[rl]))

    def read_rmsnorm(self, S: np.ndarray, rl: str, w: str) -> np.ndarray:
        return bf16(rmsnorm(self.read(S, rl), self.W[w]))

    def write(self, S: np.ndarray, u: np.ndarray, base: str) -> np.ndarray:
        r = 1.0 - MAX_FORGET * sigmoid(-self.W[conn_retention(base)])
        wv = 2.0 * sigmoid(self.W[conn_write(base)])
        return bf16(S * r[None, :, None] + u[:, None, :] * wv[None, :, None])

    # ---- GDP ----
    def gdp(self, m: int, xn: np.ndarray, st: SeqState) -> np.ndarray:
        W, A = self.W, f"layers.{m}.attention."
        T = xn.shape[0]
        nh, dk, dv, hr, kc = (GDP["n_v_heads"], GDP["qk_head_dim"], GDP["v_head_dim"], GDP["num_householder"],
                              GDP["conv_kernel_size"])
        qd, kd = nh * dk, hr * nh * dk
        wqkv = np.concatenate([W[A + "wq.weight"], W[A + "wk.weight"], W[A + "wv.weight"]], axis=0)
        qkv = bf16(xn @ wqkv.T)
        gate = bf16(xn @ W[A + "wo_gate.weight"].T)
        dec = bf16(xn @ W[A + "w_decay.weight"].T)
        bl = bf16(xn @ W[A + "w_beta.weight"].T)
        hist = np.concatenate([st.conv[m], qkv], axis=0)
        cw = np.concatenate([W[A + "q_conv1d.weight"], W[A + "k_conv1d.weight"], W[A + "v_conv1d.weight"]], axis=0)
        conv = np.zeros_like(qkv)
        for i in range(kc):
            conv += hist[i:i + T] * cw[:, i]
        st.conv[m] = hist[-(kc - 1):].copy()
        c = bf16(silu(conv))
        q = l2norm(c[:, :qd].reshape(T, nh, dk)) * dk ** -0.5
        k = l2norm(c[:, qd:qd + kd].reshape(T, nh, hr, dk))
        v = c[:, qd + kd:].reshape(T, nh, hr, dv)
        g = -np.exp(W[A + "decay.A_log"]) * softplus(dec + W[A + "decay.dt_bias"])
        beta = sigmoid(bl.reshape(T, nh, hr))
        S = st.rec[m]
        o = np.zeros((T, nh, dv))
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            for r in range(hr):
                kr = k[t, :, r]
                err = v[t, :, r] - np.einsum("hvk,hk->hv", S, kr)
                S = S + beta[t, :, r][:, None, None] * np.einsum("hv,hk->hvk", err, kr)
            o[t] = bf16(np.einsum("hvk,hk->hv", S, q[t]))       # BF16 Householder output; state stays unrounded
        st.rec[m] = S
        z = o * silu(gate.reshape(T, nh, dv))
        on = W[A + "o_norm.weight"]
        on = on.reshape(nh, dv) if on.size == nh * dv else on   # per channel [nh*dv] or shared [dv]
        y = bf16(rmsnorm(z, on))
        return bf16(y.reshape(T, nh * dv) @ W[A + "wo.weight"].T)

    # ---- DSA ----
    def dsa(self, m: int, xn: np.ndarray, st: SeqState, pos0: int) -> np.ndarray:
        W, A = self.W, f"layers.{m}.attention."
        T = xn.shape[0]
        nq, hd = ATTN["n_heads"], ATTN["head_dim"]
        ih, ihd, topk, ln_eps = INDEXER["n_heads"], INDEXER["head_dim"], INDEXER["topk"], INDEXER["norm_eps"]
        q = bf16(xn @ W[A + "wq.weight"].T).reshape(T, nq, hd)
        k = bf16(xn @ W[A + "wk.weight"].T)
        v = bf16(xn @ W[A + "wv.weight"].T)
        qn = bf16(layernorm(xn, W[A + "indexer.q_input_norm.weight"], W[A + "indexer.q_input_norm.bias"], ln_eps))
        qi = bf16(qn @ W[A + "indexer.wq_b.weight"].T).reshape(T, ih, ihd)
        ki = bf16(layernorm(bf16(xn @ W[A + "indexer.wk.weight"].T), W[A + "indexer.k_norm.weight"],
                            W[A + "indexer.k_norm.bias"], ln_eps))
        # wi = bf16(xn @ weights_proj^T); the indexer kernel scales it by (ih * ihd)^-0.5 in F32 (exact F32 product).
        wscale = float(np.float32(1.0) / np.sqrt(np.float32(ih * ihd)))
        wi = f32(bf16(xn @ W[A + "indexer.weights_proj.weight"].T) * wscale)
        st.k[m] = np.concatenate([st.k[m], k], axis=0)
        st.v[m] = np.concatenate([st.v[m], v], axis=0)
        st.ik[m] = np.concatenate([st.ik[m], ki], axis=0)
        assert st.k[m].shape[0] == pos0 + T
        out = np.zeros((T, nq, hd))
        for t in range(T):
            n = pos0 + t + 1
            if n <= topk:
                sel = np.arange(n)
            else:
                score = wi[t] @ np.maximum(qi[t] @ st.ik[m][:n].T, 0.0)
                order = np.lexsort((np.arange(n), -score))      # score desc, j asc
                sel = np.sort(order[:topk])
            lg = q[t] @ st.k[m][sel].T / math.sqrt(hd)
            p = np.exp(lg - lg.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            out[t] = p @ st.v[m][sel]
        return bf16(bf16(out).reshape(T, nq * hd) @ W[A + "wo.weight"].T)

    # ---- FFNs ----
    def mlp(self, x: np.ndarray, w1: str, w2: str) -> np.ndarray:
        return bf16(bf16(crelu2(bf16(x @ self.W[w1].T))) @ self.W[w2].T)

    def moe_routed(self, P: str, sc: np.ndarray) -> np.ndarray:
        W = self.W
        E, K, scale = MOE["num_experts"], MOE["num_experts_per_tok"], MOE["routed_scale"]
        logits = f32(sc @ W[P + "gate.weight"].T)
        p = f32(sigmoid(logits))
        bias_on_logits = MOE["router_bias_space"] == "logits"
        key = f32((logits if bias_on_logits else p) + W[P + "router_biases"])
        z = bf16(sc @ W[P + "routed_expert_down_proj.weight"].T)
        w1, w2 = W[P + "#ref.experts.w1"], W[P + "#ref.experts.w2"]
        y = np.zeros_like(z)
        for t in range(sc.shape[0]):
            ids = np.lexsort((np.arange(E), -key[t]))[:K]      # key desc, id asc
            wts = p[t, ids] / p[t, ids].sum() * scale
            for e, we in zip(ids, wts):
                h = f32(crelu2(w1[e] @ z[t]))                  # stage 1 kept in F32 (no BF16 rounding)
                y[t] += we * (w2[e] @ h)
        yn = bf16(rmsnorm(bf16(y), W[P + "routed_expert_norm.weight"]))
        return bf16(yn @ W[P + "routed_expert_up_proj.weight"].T)

    # ---- full forward over one chunk ----
    def forward(self, tokens: np.ndarray, st: SeqState,
                block_streams: list[np.ndarray] | None = None) -> np.ndarray:
        W = self.W
        pos0 = st.length
        T = len(tokens)
        S = bf16(np.repeat(W["tok_embeddings.weight"][tokens][:, None, :], NUM_RES, axis=1))
        for b in self.blocks:
            P = f"layers.{b.mixer_sublayer}."
            AC = P + "attention_connection."
            xn = self.read_rmsnorm(S, conn_read(AC), P + "attention_norm.weight")
            sc = None
            if b.ffn == "moe":
                sc = self.read_rmsnorm(S, P + "shortcut_moe_reader.read_logit", P + "shortcut_moe_pre_norm.weight")
            out = self.gdp(b.mixer_sublayer, xn, st) if b.mixer == "gdp" else self.dsa(b.mixer_sublayer, xn, st, pos0)
            S = self.write(S, out, AC)
            if b.ffn != "none":
                F = b.ffn_prefix
                FC = F + "ffn_connection."
                xf = self.read_rmsnorm(S, conn_read(FC), F + "ffn_norm.weight")
                if b.ffn == "dense":
                    upd = self.mlp(xf, F + "ffn.ffn.w1.weight", F + "ffn.ffn.w2.weight")
                else:
                    assert sc is not None
                    routed = self.moe_routed(P, sc)
                    shared = self.mlp(xf, P + "shared_experts.w1.weight", P + "shared_experts.w2.weight")
                    upd = f32(routed) + f32(shared)
                S = self.write(S, upd, FC)
            if block_streams is not None:
                block_streams.append(S.copy())
        st.length += T
        xo = self.read_rmsnorm(S, "wide_residual_readout.read_logit", "norm.weight")
        return f32(xo @ W["output.weight"].T)


# ------------------------------------------------------------------------------------------------------------------
# Config / tokenizer files
# ------------------------------------------------------------------------------------------------------------------
def params_json() -> dict[str, object]:
    """Real Mistral params.json layout (see kRealParams in models/nemochonk/tests/test_nemochonk_cpu.cpp)."""
    return {
        "model_type": "nemochonk",
        "dim": DIM,
        "n_layers": len(PATTERN),
        "hybrid_layer_pattern": PATTERN,
        "hidden_dim": HIDDEN,
        "vocab_size": VOCAB,
        "norm_eps": EPS,
        "max_position_embeddings": MAX_POS,
        "unemb_logits_in_fp32": True,
        "n_heads": ATTN["n_heads"],
        "n_kv_heads": ATTN["n_kv_heads"],
        "head_dim": ATTN["head_dim"],
        "squared_relu_tanh_clamp_scale": CLAMP,
        "dsa": dict(INDEXER),
        "gdp": dict(GDP),
        "moe": dict(MOE),
        "residual": {"wide_residual": {"num_residuals": NUM_RES, "wide_embedding": False,
                                       "retention": {"max_forget": MAX_FORGET}}},
        "_comment": "nemochonk-tiny synthetic checkpoint (tools/gen_nemochonk_tiny_golden.py); not a real model",
    }


def tekken_json() -> dict[str, object]:
    vocab = []
    for i in range(VOCAB - NUM_SPECIAL):
        b = bytes([i])
        vocab.append({"rank": i, "token_bytes": base64.b64encode(b).decode("ascii"),
                      "token_str": b.decode("utf-8") if i < 0x80 else None})
    return {
        "_comment": ("tiny tekken v15 layout: 5 specials (<unk> <s> </s> [INST] [/INST]; real tekken has "
                     "default_num_special_tokens=1000, which cannot fit vocab 256); ranks 0..250 = bytes 0x00..0xFA "
                     "(0xF5..0xFF are never valid UTF-8); token id = rank + default_num_special_tokens"),
        "config": {"pattern": TEKKEN_PATTERN, "num_vocab_tokens": VOCAB - NUM_SPECIAL, "default_vocab_size": VOCAB,
                   "default_num_special_tokens": NUM_SPECIAL, "version": "v15"},
        "vocab": vocab,
        "special_tokens": [{"rank": i, "token_str": s, "is_control": True} for i, s in enumerate(SPECIALS)],
    }


# ------------------------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-len", type=int, default=24)
    ap.add_argument("--decode-steps", type=int, default=8)
    args = ap.parse_args(argv)
    if args.prompt_len < 1 or args.decode_steps < 0:
        ap.error("--prompt-len must be >= 1 and --decode-steps >= 0")
    if args.prompt_len + args.decode_steps > MAX_POS:
        ap.error(f"--prompt-len + --decode-steps must be <= max_position_embeddings ({MAX_POS})")
    if args.prompt_len <= INDEXER["topk"]:
        print(f"warning: prompt_len <= index topk ({INDEXER['topk']}): the sparse DSA path is not exercised",
              file=sys.stderr)
    check_kernel_constraints()

    rng = np.random.default_rng(args.seed)
    blocks = parse_pattern(PATTERN)
    W = build_weights(blocks, rng)
    ref = Reference(blocks, W.ref)
    prompt = rng.integers(NUM_SPECIAL, VOCAB, size=args.prompt_len).astype(np.int64)

    # 1. prefill (one chunk) with per-block streams
    st = ref.new_state()
    streams: list[np.ndarray] = []
    prefill_logits = ref.forward(prompt, st, streams)

    # 2. token-by-token decode of the prompt must reproduce the prefill logits
    st_tok = ref.new_state()
    tok_logits = np.stack([ref.forward(prompt[t:t + 1], st_tok)[0] for t in range(len(prompt))])
    d1 = float(np.max(np.abs(tok_logits - prefill_logits)))
    assert d1 < 1e-4, f"prefill vs token-by-token decode mismatch: {d1}"

    # 3. greedy continuation (lowest id on ties) from the prefill state
    decode_ids: list[int] = []
    decode_logits: list[np.ndarray] = []
    nxt = int(np.argmax(prefill_logits[-1]))
    for _ in range(args.decode_steps):
        row = ref.forward(np.array([nxt]), st)[0]
        decode_ids.append(nxt)
        decode_logits.append(row)
        nxt = int(np.argmax(row))
    dl = np.stack(decode_logits) if decode_logits else np.zeros((0, VOCAB))

    # 4. prefill of prompt + continuation must reproduce the decode rows
    d2 = 0.0
    if decode_ids:
        full = ref.forward(np.concatenate([prompt, np.array(decode_ids)]), ref.new_state())
        d2 = float(np.max(np.abs(full[len(prompt):] - dl)))
        assert d2 < 1e-4, f"decode vs full prefill mismatch: {d2}"
    assert np.all(np.isfinite(prefill_logits)) and np.all(np.isfinite(dl)), "non-finite golden logits"

    ckpt = args.out / "checkpoint"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "params.json").write_text(json.dumps(params_json(), indent=2) + "\n")
    (ckpt / "tekken.json").write_text(json.dumps(tekken_json(), indent=1) + "\n")
    write_safetensors(ckpt / "consolidated.safetensors", W.tensors,
                      {"format": "mistral-consolidated", "generator": "gen_nemochonk_tiny_golden.py",
                       "seed": str(args.seed)})
    golden: dict[str, tuple[str, np.ndarray]] = {
        "prompt_ids": ("I32", prompt.astype(np.int32)),
        "prefill_logits": ("F32", prefill_logits.astype(np.float32)),
        "decode_ids": ("I32", np.array(decode_ids, dtype=np.int32)),
        "decode_logits": ("F32", dl.astype(np.float32)),
        "block_streams": ("F32", np.stack(streams).astype(np.float32)),
    }
    write_safetensors(args.out / "golden_tiny.safetensors", golden,
                      {"seed": str(args.seed), "pattern": PATTERN,
                       "prefill_vs_tokenwise_max_abs_diff": repr(d1), "decode_vs_prefill_max_abs_diff": repr(d2),
                       "gate": "NemoChonkGraph logits max_abs_diff < 2e-2, nonfinite == 0"})
    print(f"nemochonk-tiny: {len(blocks)} blocks, {len(W.tensors)} tensors, prompt {len(prompt)}, "
          f"decode {len(decode_ids)}, |logits| max {float(np.max(np.abs(prefill_logits))):.3f}, "
          f"prefill~tokenwise {d1:.2e}, decode~prefill {d2:.2e} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
