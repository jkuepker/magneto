#!/usr/bin/env python3
"""p12_int8_crosscheck.py -- EXL3-INT8 vs EXL3 `4.36bpw-v3` dequantized-weight cross-check (Qwen4, Phase 12).

OFFLINE TOOLING ONLY (NumPy; safetensors headers parsed by hand, tensors read with np.memmap / np.fromfile).

Both checkpoints quantize the SAME base weights, so every dequantized tensor of
`kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` must agree closely with the v3 reference (cosine > ~0.97 for trellis
linears, ~1.0 for int8_w32 / unquantized tensors).  This script decodes a sample of tensors from both directories
exactly the way magneto does and prints, per tensor and per candidate decode:
    cos(W_int8, W_v3)      |W_int8| / |W_v3|      |W_int8 - W_v3| / |W_v3|

What is mirrored (sources: core/kernels/exl3_device.cuh, core/kernels/exl3_mul1_simt.hip,
models/qwen4/src/weights_exl3.cpp, tools/pack_exl3_int8.py):

  * trellis tile (16 k x 16 n) = 8 * KB uint32 words (= 16 * KB int16, little endian), circular MSB-first stream of
    256 * KB bits.  State t (= lane * 8 + j) is the 16-bit window starting at bit ((t + 257) * KB - 16) mod (256 * KB);
    element k = (lane & 3) * 2 + {0, 1, 8, 9}[j & 3], n = (lane >> 2) + 8 * (j >> 2).  The vectorized decoder is
    self-checked at startup against a literal port of `make_mul1_lane_map` / `extract_mul1_states` (funnel shifts)
    and against an independent circular bit reader, for KB in {4, 5, 6, 8}.
  * candidate codebooks (65,536-entry LUTs, value rounded to FP16 like the device decode):
      mul1[std]  magneto cb=2:  fma_f16(half(0x6400 + bytesum(s * 0x83DCD12D)), half(0x1eee), half(0xc931))
                                == f16((1024 + bs) * 0.00676727294921875 - 10.3828125)
      mul24      magneto cb=3:  f16(0.027069091796875 * (((bytesum(s * 0x00DCD12D) + 3) >> 2) - 128))
      mul1[M]    exllamav3 `mul1` generalized to the multiplier M stored in the `.mul1` tensor (what exllamav3 does
                 with codebook "mul1" and M = 0x00DCD12D): the cb=2 formula with M substituted.
  * W_eff[K, N] = diag(suh) H128_K W_trellis H128_N diag(svh)   (H128 = block-128 Sylvester Hadamard / sqrt(128);
    K = in_features, N = out_features, HF weight is [N, K]).  The SIMT kernels apply exactly this chain for BOTH
    codebooks (`exl3_had_in_kernel`: H(x * suh); `exl3_had_out_kernel`: H(y) * svh); the codebook only switches the
    state -> value decode.
  * `<module>.int8_w32` I8 [rows, cols] + `<module>.int8_w32_scales` F16 [rows, cols / 32]:
    W = bf16_rne(f32(scale[r, c // 32]) * q[r, c]); plain F16 / BF16 / F32 tensors are rounded to BF16 as on device.

Extra diagnostics:
  * tensor inventory diff (name patterns, dtypes, shapes, per-linear leaf sets such as `.mcg` / `.su` / `.sv` /
    `.bias`, `.mul1` scalar values, k_bits per module class) and a check of every magneto loader assumption.
  * codebook PROBE per linear: the v3 weight is pulled back into the INT8 trellis domain
    (H128_K diag(1/suh) W_v3 diag(1/svh) H128_N) and averaged per 16-bit state.  R2 tells whether the tile layout /
    Hadamard / scale chain is right at all (R2 ~ noise floor => layout or scales are wrong, not just the codebook);
    the correlation of the empirical per-state value with byte-sum / single-byte features shows which codebook
    function the checkpoint really uses, plus its fitted slope / intercept.

Usage:
    python3 tools/p12_int8_crosscheck.py --v3 DIR --int8 DIR [--layers 0,20,39] [--max-linears 12]
Options: --experts 0,128,255  --only REGEX  --embed-rows 512  --cap-elems 64000000  --all-plain  --no-probe
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter, defaultdict

import numpy as np

# ----------------------------------------------------------------------------------------------------------------
# Constants (must equal core/kernels/exl3_device.cuh / models/qwen4/include/qwen4/weights_exl3.hpp)
# ----------------------------------------------------------------------------------------------------------------
MUL1 = 0x83DCD12D  # kExl3Mul1Multiplier  -> codebook 2u
MUL24 = 0x00DCD12D  # kExl3Mul24Multiplier -> codebook 3u
ALPHA = 0.027069091796875  # kMul24Alpha == kW4A8Alpha == 4 * half(0x1eee)
K_INV = 0.00676727294921875  # half(0x1eee)
K_BIAS = -10.3828125  # half(0xc931)
M32 = 0xFFFFFFFF
U64 = np.uint64
MARKER_LEAVES = ("mul1", "mcg", "mul24", "exl3_int8")
KNOWN_LINEAR_LEAVES = {"trellis", "suh", "svh", "mul1", "mul24", "exl3_int8"}  # everything Builder::lin claims
INT8_GROUP = 32

_DT = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2", "I64": "<i8", "I32": "<i4", "I16": "<i2",
       "I8": "i1", "U8": "u1", "BOOL": "u1", "U16": "<u2", "U32": "<u4", "U64": "<u8"}
_FLOAT = ("F64", "F32", "F16", "BF16")
_PREFIXES = ("model.language_model.", "language_model.", "model.")

_T0 = time.time()


def out(msg=""):
    print(msg, flush=True)


def section(title):
    out()
    out("=" * 118)
    out(f"== {title}   [{time.time() - _T0:.1f}s]")
    out("=" * 118)


def natkey(s):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def pattern(name):
    """`layers.20.mlp.experts.7.up_proj` -> `layers.*.mlp.experts.*.up_proj`."""
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "*", name)


def ranges(ids):
    ids = sorted(ids)
    if not ids:
        return "-"
    parts, a, b = [], ids[0], ids[0]
    for x in ids[1:]:
        if x == b + 1:
            b = x
            continue
        parts.append(f"{a}-{b}" if b > a else f"{a}")
        a = b = x
    parts.append(f"{a}-{b}" if b > a else f"{a}")
    return ",".join(parts) if len(parts) <= 6 else ",".join(parts[:6]) + ",..."


# ----------------------------------------------------------------------------------------------------------------
# Minimal safetensors reader (header JSON + raw bytes at offsets)
# ----------------------------------------------------------------------------------------------------------------
class TInfo:
    __slots__ = ("name", "canon", "path", "dtype", "shape", "off", "nbytes")

    def __init__(self, name, canon, path, dtype, shape, off, nbytes):
        self.name, self.canon, self.path, self.dtype = name, canon, path, dtype
        self.shape, self.off, self.nbytes = shape, off, nbytes

    @property
    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def desc(self):
        return f"{self.dtype} {list(self.shape)}"


def canon_name(name):
    for p in _PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


class PStat:
    __slots__ = ("count", "dtypes", "shapes", "ids")

    def __init__(self):
        self.count, self.dtypes, self.shapes, self.ids = 0, Counter(), Counter(), set()

    def key(self):
        return (self.count, tuple(sorted(self.dtypes.items())), tuple(sorted(self.shapes.items(), key=repr)))

    def text(self):
        dt = "/".join(f"{d}" for d, _ in self.dtypes.most_common())
        sh = ", ".join(f"{list(s)}" + (f" x{c}" if len(self.shapes) > 1 else "")
                       for s, c in self.shapes.most_common(3))
        if len(self.shapes) > 3:
            sh += f", ... ({len(self.shapes)} shapes)"
        ids = f"  ids {ranges(self.ids)}" if self.ids else ""
        return f"x{self.count:<6d} {dt:<8s} {sh}{ids}"


class Ckpt:
    def __init__(self, root, tag):
        self.root, self.tag = root, tag
        self.t = {}  # full name -> TInfo
        self.c = {}  # canonical name (prefix stripped) -> TInfo
        self.files, self.problems, self._fh = [], [], {}
        self.total_bytes = 0
        if not os.path.isdir(root):
            raise SystemExit(f"error: {tag} dir not found: {root}")
        for fn in sorted(os.listdir(root)):
            path = os.path.join(root, fn)
            if not fn.endswith(".safetensors") or not os.path.isfile(path):
                continue
            if fn == "model-vision.safetensors" or fn.startswith("ngram_embedding"):  # is_side_shard_name()
                continue
            self._index_file(path)
        if not self.t:
            raise SystemExit(f"error: no model*.safetensors shards in {root}")
        self.children = defaultdict(dict)  # canonical parent -> {leaf: TInfo}
        for canon, ti in self.c.items():
            parent, _, leaf = canon.rpartition(".")
            self.children[parent][leaf] = ti
        self.linear_bases = {p for p, lv in self.children.items() if "trellis" in lv}
        self.pat = defaultdict(PStat)
        for canon, ti in self.c.items():
            ps = self.pat[pattern(canon)]
            ps.count += 1
            ps.dtypes[ti.dtype] += 1
            shape = tuple(ti.shape)
            if canon.endswith(".trellis") and len(shape) == 3:
                shape = shape[:2] + ("16*kb",)  # k_bits are reported separately
            ps.shapes[shape] += 1
            m = re.search(r"(?<=\.)(\d+)(?=\.|$)", canon)
            if m:
                ps.ids.add(int(m.group(1)))
        self.qcfg = self._quant_cfgs()
        self.default_cb = 3 if any(self._names_mul24(q) for q in self.qcfg.values()) else 2
        self.mults = defaultdict(dict)  # linear base -> {marker leaf: u32 value | None (EMPTY)}
        todo = [(lv[m], b, m) for b in self.linear_bases for lv in [self.children[b]] for m in MARKER_LEAVES if m in lv]
        todo.sort(key=lambda x: (x[0].path, x[0].off))
        for ti, b, m in todo:
            self.mults[b][m] = self.scalar_u32(ti)

    def _index_file(self, path):
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n).decode("utf-8"))
        base = 8 + n
        hdr.pop("__metadata__", None)
        self.files.append(path)
        for name, info in hdr.items():
            b, e = info["data_offsets"]
            ti = TInfo(name, canon_name(name), path, info["dtype"], [int(d) for d in info["shape"]], base + b, e - b)
            if name in self.t:
                self.problems.append(f"duplicate tensor across shards: {name}")
                continue
            dt = _DT.get(ti.dtype)
            if dt is None:
                self.problems.append(f"unknown dtype {ti.dtype}: {name}")
            elif ti.numel * np.dtype(dt).itemsize != ti.nbytes:
                self.problems.append(f"byte size != shape * itemsize: {name} {ti.desc()} ({ti.nbytes} B)")
            self.t[name] = ti
            self.total_bytes += ti.nbytes
            if ti.canon in self.c:
                self.problems.append(f"canonical name collision: {name} vs {self.c[ti.canon].name}")
                continue
            self.c[ti.canon] = ti

    def _quant_cfgs(self):
        res = {}

        def load(fn):
            try:
                with open(os.path.join(self.root, fn)) as f:
                    v = json.load(f)
                return v if isinstance(v, dict) else None
            except (OSError, ValueError):
                return None

        top = load("config.json")
        if top:
            if isinstance(top.get("quantization_config"), dict):
                res["config.json: quantization_config"] = top["quantization_config"]
            tc = top.get("text_config")
            if isinstance(tc, dict) and isinstance(tc.get("quantization_config"), dict):
                res["config.json: text_config.quantization_config"] = tc["quantization_config"]
        q = load("quantization_config.json")
        if q:
            res["quantization_config.json"] = q["quantization_config"] if isinstance(q.get("quantization_config"), dict) else q
        return res

    @staticmethod
    def _names_mul24(q):  # quant_object_names_mul24()
        for k in ("codebook", "quant_method"):
            v = q.get(k)
            if isinstance(v, str) and v.lower() in ("mul24", "exl3_int8"):
                return True
        return q.get("codebook") == 3

    def raw(self, ti):
        """Typed array for a tensor (BF16 comes back as raw uint16). Large tensors are memory-mapped."""
        dt = np.dtype(_DT[ti.dtype])
        if ti.numel == 0:
            return np.zeros(tuple(ti.shape), dt)
        if ti.nbytes <= (1 << 20):
            return np.fromfile(ti.path, dtype=dt, count=ti.numel, offset=ti.off).reshape(tuple(ti.shape))
        return np.memmap(ti.path, dtype=dt, mode="r", offset=ti.off, shape=tuple(ti.shape))

    def scalar_u32(self, ti):
        if ti.numel == 0 or ti.nbytes == 0:
            return None
        f = self._fh.get(ti.path)
        if f is None:
            f = self._fh[ti.path] = open(ti.path, "rb")
        f.seek(ti.off)
        raw = f.read(min(ti.nbytes, 4))
        return int.from_bytes(raw, "little") & M32

    def magneto_cb(self, base):
        """Codebook id magneto's loader assigns to linear `base` (Builder::lin): 2, 3, or None (= load error)."""
        m = self.mults.get(base, {})
        if "mul24" in m or "exl3_int8" in m:
            return 3
        if "mul1" in m:
            v = m["mul1"]
            return 3 if v == MUL24 else 2 if v == MUL1 else self.default_cb
        return None

    def mult(self, base):
        m = self.mults.get(base, {})
        for leaf in ("mul1", "mcg", "mul24", "exl3_int8"):
            if m.get(leaf) is not None:
                return m[leaf]
        return None


def to_f32(raw, dtype):
    raw = np.asarray(raw)
    if dtype == "BF16":
        return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return raw.astype(np.float32)


def bf16_rne(a):
    """float32 -> nearest BF16 value (RNE), returned as float32 (`f32_bits_to_bf16_rne`)."""
    a = np.array(a, dtype=np.float32, copy=True)
    u = a.reshape(-1).view(np.uint32)
    nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    r = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    r &= np.uint32(0xFFFF0000)
    r[nan] = u[nan]
    return r.view(np.float32).reshape(a.shape)


# ----------------------------------------------------------------------------------------------------------------
# Codebooks
# ----------------------------------------------------------------------------------------------------------------
def mul_bytes(mult):
    """Per 16-bit state: (byte sum, [4 bytes]) of (s * mult) mod 2^32."""
    w = np.arange(65536, dtype=np.uint64)
    p = (w * U64(mult & M32)) & U64(M32)
    b = [((p >> U64(8 * k)) & U64(0xFF)).astype(np.int64) for k in range(4)]
    return b[0] + b[1] + b[2] + b[3], b


_LUT_CACHE = {}


def lut_mul1(mult):
    """magneto cb=2 / exllamav3 `mul1` with multiplier `mult`: f16((1024 + bs) * half(0x1eee) + half(0xc931))."""
    key = ("mul1", mult & M32)
    if key not in _LUT_CACHE:
        bs, _ = mul_bytes(mult)
        v = (1024.0 + bs.astype(np.float64)) * K_INV + K_BIAS  # exact in FP64 -> one RNE rounding == hfma
        _LUT_CACHE[key] = v.astype(np.float16).astype(np.float32)
    return _LUT_CACHE[key]


def lut_mul24():
    """magneto cb=3: f16(alpha * q_i8), q_i8 = (((bytesum(s * 0x00DCD12D) + 3) >> 2) & 0xFF) - 128."""
    key = ("mul24", MUL24)
    if key not in _LUT_CACHE:
        bs, _ = mul_bytes(MUL24)
        q = (((bs + 3) >> 2) & 0xFF) - 128
        _LUT_CACHE[key] = (np.float32(ALPHA) * q.astype(np.float32)).astype(np.float16).astype(np.float32)
    return _LUT_CACHE[key]


# ----------------------------------------------------------------------------------------------------------------
# Trellis tile decode (vectorized lane map)
# ----------------------------------------------------------------------------------------------------------------
_JK = (0, 1, 8, 9)
_TILE_MAPS = {}


def state_kn(t):
    lane, j = t >> 3, t & 7
    return (lane & 3) * 2 + _JK[j & 3], (lane >> 2) + 8 * (j >> 2)


def tile_maps(kb, bfrag=False):
    """Gather maps in ELEMENT order e = k * 16 + n: (first word, next word, right shift of the 64-bit pair)."""
    key = (kb, bfrag)
    if key not in _TILE_MAPS:
        t = np.arange(256, dtype=np.int64)
        lane, j = t >> 3, t & 7
        if bfrag:  # kusuriya/plasm EXL3-INT8 WMMA B-fragment map: k = 8 * (lane >> 4) + j, n = lane & 15
            k = 8 * (lane >> 4) + j
            n = lane & 15
        else:
            k = (lane & 3) * 2 + np.array(_JK, dtype=np.int64)[j & 3]
            n = (lane >> 2) + 8 * (j >> 2)
        perm = np.empty(256, np.int64)
        perm[k * 16 + n] = t
        s = (((t + 257) * kb - 16) % (256 * kb))[perm]  # first stream bit (MSB first) of the 16-bit window
        q0 = s >> 5
        _TILE_MAPS[key] = (q0, (q0 + 1) % (8 * kb), (48 - (s & 31)).astype(np.uint64))
    return _TILE_MAPS[key]


def decode_states(tr, kb, bfrag=False):
    """int16 [Kt, Nt, 16 * kb] -> uint16 trellis states laid out as the element matrix [Kt * 16, Nt * 16]."""
    kt, nt, w = tr.shape
    assert w == 16 * kb
    words = np.ascontiguousarray(tr, dtype="<i2").view("<u4").reshape(kt * nt, 8 * kb)
    q0, q1, sh = tile_maps(kb, bfrag)
    res = np.empty((kt * nt, 256), np.uint16)
    step = 8192
    for s in range(0, kt * nt, step):
        wc = np.asarray(words[s:s + step])
        x = (wc[:, q0].astype(np.uint64) << U64(32)) | wc[:, q1].astype(np.uint64)
        res[s:s + step] = ((x >> sh[None, :]) & U64(0xFFFF)).astype(np.uint16)
    return np.ascontiguousarray(res.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3)).reshape(kt * 16, nt * 16)


def _funnel(hi, lo, s):
    return (((hi << 32) | lo) >> s) & M32


def lane_states_port(tp, kb):
    """Literal port of `load_tile_words` + `make_mul1_lane_map` + `extract_mul1_states` (32 lanes x 8 windows)."""
    m0s, m1s = [], []
    for lane in range(32):
        if kb == 8:
            a, b = tp[2 * lane], tp[2 * lane + 1]
        else:
            a = tp[lane]
            b = tp[lane + 32] if ((kb == 5 and lane < 8) or (kb == 6 and lane < 16)) else 0
        m0s.append(a)
        m1s.append(b)
    res, f = [], 0xFFFF
    for lane in range(32):
        m0, m1 = m0s[lane], m1s[lane]
        if kb == 8:
            w0 = m1s[(lane - 1) & 31]
            v = [_funnel(w0, m0, 24) & f, m0 >> 16, (m0 >> 8) & f, m0 & f,
                 _funnel(m0, m1, 24) & f, m1 >> 16, (m1 >> 8) & f, m1 & f]
        elif kb == 4:
            w0 = m0s[(lane - 1) & 31]
            v = [_funnel(w0, m0, 28) & f, _funnel(w0, m0, 24) & f, _funnel(w0, m0, 20) & f, m0 >> 16,
                 (m0 >> 12) & f, (m0 >> 8) & f, (m0 >> 4) & f, m0 & f]
        else:
            nw, nbits = 8 * kb, 256 * kb
            s0 = ((lane * 8 + 257) * kb - 16) % nbits
            q, so = s0 >> 5, s0 & 31
            w = []
            for t in range(3):
                i = q + t
                i = i - nw if i >= nw else i
                w.append(m1s[i & 31] if i >= 32 else m0s[i & 31])
            a0 = ((w[0] << so) & M32) | ((w[1] >> 1) >> (31 - so))
            a1 = ((w[1] << so) & M32) | ((w[2] >> 1) >> (31 - so))
            if kb == 5:
                v = [(a0 >> 16) & f, (a0 >> 11) & f, (a0 >> 6) & f, (a0 >> 1) & f, _funnel(a0, a1, 28) & f,
                     _funnel(a0, a1, 23) & f, _funnel(a0, a1, 18) & f, (a1 >> 13) & f]
            else:
                v = [(a0 >> 16) & f, (a0 >> 10) & f, (a0 >> 4) & f, _funnel(a0, a1, 30) & f, _funnel(a0, a1, 24) & f,
                     _funnel(a0, a1, 18) & f, _funnel(a0, a1, 12) & f, _funnel(a0, a1, 6) & f]
        res.append(v)
    return res


# ----------------------------------------------------------------------------------------------------------------
# Hadamard-128 (Sylvester order, / sqrt(128)) and W_eff
# ----------------------------------------------------------------------------------------------------------------
def _h128():
    h = np.ones((1, 1))
    for _ in range(7):
        h = np.kron(h, np.array([[1.0, 1.0], [1.0, -1.0]]))
    return (h / math.sqrt(128.0)).astype(np.float32)


H128 = _h128()


def had_rows(m):
    """Block-128 Hadamard along axis 0 (K) of a [K, N] matrix."""
    k, n = m.shape
    if k % 128:
        raise ValueError(f"K={k} is not a multiple of 128")
    return np.matmul(H128, m.reshape(k // 128, 128, n)).reshape(k, n)


def had_cols(m):
    """Block-128 Hadamard along axis 1 (N) of a [K, N] matrix."""
    k, n = m.shape
    if n % 128:
        raise ValueError(f"N={n} is not a multiple of 128")
    return np.matmul(np.ascontiguousarray(m).reshape(k * (n // 128), 128), H128).reshape(k, n)


def eff_from_states(states, lut, suh, svh):
    """W_eff[K, N] = diag(suh) H128_K lut[states] H128_N diag(svh)   (float32)."""
    w = had_cols(had_rows(lut[states]))
    w *= suh[:, None]
    w *= svh[None, :]
    return w


def safe_recip(v):
    r = np.zeros_like(v, dtype=np.float32)
    ok = np.isfinite(v) & (v != 0)
    r[ok] = 1.0 / v[ok]
    return r


# ----------------------------------------------------------------------------------------------------------------
# Self-check (bit-level, no checkpoint needed)
# ----------------------------------------------------------------------------------------------------------------
def selfcheck():
    def half(bits):
        return struct.unpack("<e", struct.pack("<H", bits))[0]

    assert half(0x1EEE) == K_INV and half(0xC931) == K_BIAS and ALPHA == 4.0 * K_INV
    l1, l24 = lut_mul1(MUL1), lut_mul24()
    for w in (0, 1, 2, 0x1234, 0x7FFF, 0x8000, 0xBEEF, 0xFFFF):
        p = (w * MUL1) & M32
        bs = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + (p >> 24)
        ref = struct.unpack("<e", struct.pack("<e", half(0x6400 + bs) * half(0x1EEE) + half(0xC931)))[0]
        assert float(l1[w]) == ref, f"mul1 LUT mismatch at state {w}"
        p = (w * MUL24) & M32
        bs = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + (p >> 24)
        ref = struct.unpack("<e", struct.pack("<e", ALPHA * ((((bs + 3) >> 2) & 0xFF) - 128)))[0]
        assert float(l24[w]) == ref, f"mul24 LUT mismatch at state {w}"
    rng = np.random.default_rng(20261210)
    for kb in (4, 5, 6, 8):
        nw = 8 * kb
        words = rng.integers(0, 1 << 32, size=(3, nw), dtype=np.uint64).astype("<u4")
        st = decode_states(words.view("<i2").reshape(1, 3, 16 * kb), kb)
        for b in range(3):
            wl = [int(x) for x in words[b]]
            bits = "".join(format(x, "032b") for x in wl)
            bits += bits
            lanes = lane_states_port(wl, kb)
            for t in range(256):
                s = ((t + 257) * kb - 16) % (256 * kb)
                ref = int(bits[s:s + 16], 2)
                k, n = state_kn(t)
                assert lanes[t >> 3][t & 7] == ref, f"KB={kb}: lane port != circular reader (state {t})"
                assert int(st[k, b * 16 + n]) == ref, f"KB={kb}: vectorized decode != circular reader (state {t})"
    # H128 == port of `had128_sg` (lane l owns elements 4l..4l+3, XOR-shuffle butterflies)
    v = rng.standard_normal(128)
    h = []
    for lane in range(32):
        x, y, z, w = v[4 * lane:4 * lane + 4]
        s0, d0, s1, d1 = x + y, x - y, z + w, z - w
        h.append([s0 + s1, d0 + d1, s0 - s1, d0 - d1])
    i = 1
    while i < 32:
        h = [[(h[lane ^ i][c] - h[lane][c]) if (lane & i) else (h[lane][c] + h[lane ^ i][c]) for c in range(4)]
             for lane in range(32)]
        i <<= 1
    ref = np.array([x for lane in range(32) for x in h[lane]]) / math.sqrt(128.0)
    assert np.max(np.abs(H128.astype(np.float64) @ v - ref)) < 1e-5, "H128 != had128_sg"
    out("self-check OK: mul1 / mul24 LUTs == scalar device formulas; vectorized tile decode == lane/funnel-shift port "
        "== circular bit reader (KB 4, 5, 6, 8); H128 == had128_sg")


# ----------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------
def metrics(a, b):
    """(cos, |a| / |b|, |a - b| / |b|) with FP64 accumulation."""
    a2 = a.reshape(a.shape[0], -1) if a.ndim >= 2 else a.reshape(1, -1)
    b2 = b.reshape(a2.shape)
    saa = sbb = sab = 0.0
    step = max(1, (1 << 22) // max(1, a2.shape[1]))
    for i in range(0, a2.shape[0], step):
        x = a2[i:i + step].astype(np.float64).ravel()
        y = b2[i:i + step].astype(np.float64).ravel()
        saa += float(np.dot(x, x))
        sbb += float(np.dot(y, y))
        sab += float(np.dot(x, y))
    nan = float("nan")
    if not (math.isfinite(saa) and math.isfinite(sbb) and math.isfinite(sab)):
        return nan, nan, nan
    den = math.sqrt(saa * sbb)
    cos = sab / den if den > 0 else nan
    ratio = math.sqrt(saa / sbb) if sbb > 0 else nan
    rel = math.sqrt(max(saa + sbb - 2.0 * sab, 0.0) / sbb) if sbb > 0 else nan
    return cos, ratio, rel


def verdict(cos, ratio, kind):
    ok, low = {"trellis": (0.97, 0.90), "int8_w32": (0.995, 0.97), "exact": (0.9999, 0.99)}[kind]
    if not math.isfinite(cos):
        return "NONFINITE"
    v = "OK" if cos >= ok else ("LOW" if cos >= low else "BAD")
    if math.isfinite(ratio) and not (0.90 <= ratio <= 1.10):
        v += "+NORM"
    return v


def row_cos_stats(a, b):
    x = a.reshape(a.shape[0], -1).astype(np.float64)
    y = b.reshape(x.shape).astype(np.float64)
    den = np.sqrt((x * x).sum(1) * (y * y).sum(1))
    ok = den > 0
    if not ok.any():
        return None
    c = (x * y).sum(1)[ok] / den[ok]
    return float(c.min()), float(np.median(c)), int((c < 0.97).sum()), int(ok.sum())


# ----------------------------------------------------------------------------------------------------------------
# Plain / int8_w32 tensors
# ----------------------------------------------------------------------------------------------------------------
def plain_lookup(ck, canon):
    """Mirror of Builder::plain: `<canon>` wins when present, else `<module>.int8_w32` (+ `_scales`)."""
    ti = ck.c.get(canon)
    if ti is not None:
        return ("plain", ti, None)
    bases = ([canon[:-7]] if canon.endswith(".weight") else []) + [canon]
    for b in bases:
        q = ck.c.get(b + ".int8_w32")
        if q is not None:
            return ("int8_w32", q, ck.c.get(b + ".int8_w32_scales"))
    return None


def plain_read(ck, look, rows=None):
    """float32 array as magneto holds it on device (BF16-rounded). `rows`: optional sorted dim-0 index list."""
    kind, ti, sc = look
    raw = ck.raw(ti)
    if kind == "plain":
        if rows is not None:
            raw = raw[rows]
        return bf16_rne(to_f32(raw, ti.dtype))
    if ti.dtype != "I8" or len(ti.shape) != 2 or ti.shape[1] == 0 or ti.shape[1] % INT8_GROUP:
        raise ValueError(f"int8_w32 must be I8 [rows, cols] with cols % 32 == 0, got {ti.desc()}")
    r_total, cols = ti.shape
    g = cols // INT8_GROUP
    if sc is None:
        raise ValueError("int8_w32 without int8_w32_scales")
    if sc.dtype != "F16" or sc.numel != r_total * g:
        raise ValueError(f"int8_w32_scales must be F16 [{r_total}, {g}], got {sc.desc()}")
    s = ck.raw(sc).reshape(r_total, g)
    if rows is not None:
        raw, s = raw[rows], s[rows]
    q = np.asarray(raw)
    w = to_f32(s, sc.dtype)[:, :, None] * q.reshape(q.shape[0], g, INT8_GROUP).astype(np.float32)
    return bf16_rne(w.reshape(q.shape))


def look_desc(look):
    kind, ti, sc = look
    if kind == "plain":
        return ti.dtype
    return f"int8_w32(+{sc.dtype if sc is not None else 'NO'} scales{list(sc.shape) if sc is not None else ''})"


# ----------------------------------------------------------------------------------------------------------------
# Section 1: inventory
# ----------------------------------------------------------------------------------------------------------------
def print_qcfg(ck):
    if not ck.qcfg:
        out(f"  {ck.tag}: no quantization_config found (config.json / quantization_config.json)")
    for src, q in ck.qcfg.items():
        items = []
        for k, v in q.items():
            items.append(f"{k}={json.dumps(v)}" if not isinstance(v, (dict, list)) else f"{k}=<{type(v).__name__} len {len(v)}>")
        out(f"  {ck.tag} {src}: " + ", ".join(items))
    out(f"  {ck.tag}: magneto checkpoint-default codebook (used only for EMPTY / unknown `.mul1`) = {ck.default_cb}")


def inventory(ci, cv, notes):
    section("1. INVENTORY  (INT8 vs v3 reference)")
    for ck in (ci, cv):
        out(f"  {ck.tag}: {ck.root}")
        out(f"      {len(ck.files)} shard(s), {len(ck.t)} tensors, {ck.total_bytes / 2**30:.2f} GiB, "
            f"{len(ck.linear_bases)} trellis linears")
        pre = Counter()
        for name in ck.t:
            pre[next((p for p in _PREFIXES if name.startswith(p)), name.split(".", 1)[0] + ".")] += 1
        out("      name roots: " + ", ".join(f"`{p}` x{c}" for p, c in pre.most_common(8)))
        for p in ck.problems[:8]:
            out(f"      PROBLEM: {p}")
        if ck.problems:
            notes.append(f"{ck.tag}: {len(ck.problems)} header problem(s), e.g. {ck.problems[0]}")
        idx = os.path.join(ck.root, "model.safetensors.index.json")
        if os.path.isfile(idx):
            try:
                with open(idx) as f:
                    wm = set(json.load(f).get("weight_map", {}).keys())
                miss, extra = wm - set(ck.t), set(ck.t) - wm
                out(f"      index.json: {len(wm)} names, {len(miss)} not in scanned shards, {len(extra)} shard tensors unlisted"
                    + (f" (e.g. {sorted(miss)[0]})" if miss else ""))
            except (OSError, ValueError) as e:
                out(f"      index.json unreadable: {e}")
    out()
    print_qcfg(ci)
    print_qcfg(cv)

    # -- per-linear leaf sets ---------------------------------------------------------------------------------
    out()
    out("  leaf tensors next to every `.trellis` (magneto claims only trellis / suh / svh / mul1 | mul24 | exl3_int8):")
    for ck in (ci, cv):
        sets, extra, ex = Counter(), Counter(), {}
        for b in ck.linear_bases:
            lv = ck.children[b]
            sets[tuple(sorted(lv))] += 1
            for leaf, ti in lv.items():
                if leaf not in KNOWN_LINEAR_LEAVES:
                    extra[(leaf, ti.dtype)] += 1
                    ex.setdefault((leaf, ti.dtype), ti)
            for need in ("suh", "svh"):
                if need not in lv:
                    extra[(f"MISSING {need}", "-")] += 1
                    ex.setdefault((f"MISSING {need}", "-"), lv["trellis"])
        for s, c in sets.most_common():
            out(f"      {ck.tag:5s} x{c:<6d} {{{', '.join(s)}}}")
        for (leaf, dt), c in extra.most_common():
            ti = ex[(leaf, dt)]
            out(f"      {ck.tag:5s} !! `{leaf}` {dt} x{c}  (e.g. {ti.name} {ti.desc()})  <- NOT read by magneto")
            notes.append(f"{ck.tag}: {c} trellis linears carry `{leaf}` ({dt}), which magneto never reads (e.g. {ti.canon})")

    # -- multiplier scalars -----------------------------------------------------------------------------------
    out()
    out("  codebook marker tensors (value = uint32 bit pattern; magneto: 0x00DCD12D -> cb 3 `mul24`, 0x83DCD12D -> cb 2):")
    for ck in (ci, cv):
        cnt, nomark = Counter(), 0
        for b in ck.linear_bases:
            m = ck.mults.get(b, {})
            if not m:
                nomark += 1
            for leaf, v in m.items():
                ti = ck.children[b][leaf]
                cnt[(leaf, ti.dtype, str(list(ti.shape)), "EMPTY" if v is None else f"0x{v:08X} ({v})")] += 1
        for (leaf, dt, sh, val), c in cnt.most_common():
            out(f"      {ck.tag:5s} `.{leaf}` {dt} {sh} = {val}  x{c}")
            if leaf == "mul1" and val != "EMPTY" and not (val.startswith("0x00DCD12D") or val.startswith("0x83DCD12D")):
                notes.append(f"{ck.tag}: {c} `.mul1` scalars hold {val}: neither known multiplier, magneto falls back to cb {ck.default_cb}")
            if leaf == "mcg":
                notes.append(f"{ck.tag}: {c} linears use the `.mcg` codebook, which magneto does not implement")
        if nomark:
            out(f"      {ck.tag:5s} !! {nomark} trellis linears have NO codebook marker tensor")
            notes.append(f"{ck.tag}: {nomark} trellis linears have no `.mul1` / marker tensor")

    # -- k_bits per module class ------------------------------------------------------------------------------
    out()
    out("  k_bits per module class (from `.trellis` shape[2] / 16):")
    kbt = {ck.tag: defaultdict(Counter) for ck in (ci, cv)}
    geo = {ck.tag: {} for ck in (ci, cv)}
    for ck in (ci, cv):
        bad = Counter()
        for b in ck.linear_bases:
            lv = ck.children[b]
            tr = lv["trellis"]
            if tr.dtype != "I16" or len(tr.shape) != 3 or tr.shape[2] % 16:
                bad[f"trellis {tr.desc()} is not I16 [K/16, N/16, 16*kb]"] += 1
                continue
            kb, k, n = tr.shape[2] // 16, tr.shape[0] * 16, tr.shape[1] * 16
            kbt[ck.tag][pattern(b)][kb] += 1
            geo[ck.tag][b] = (k, n, kb)
            if kb not in (4, 5, 6, 8):
                bad[f"k_bits {kb} not in {{4,5,6,8}}"] += 1
            if k % 128 or n % 128:
                bad[f"K/N not multiples of 128 (K={k}, N={n})"] += 1
            for leaf, dim in (("suh", k), ("svh", n)):
                t2 = lv.get(leaf)
                if t2 is not None and (t2.dtype != "F16" or list(t2.shape) != [dim]):
                    bad[f".{leaf} {t2.desc()} != F16 [{dim}]"] += 1
            for leaf in MARKER_LEAVES:
                t2 = lv.get(leaf)
                if t2 is not None and (t2.dtype not in ("I32", "U32") or not (t2.shape == [] or t2.numel == 0)):
                    bad[f".{leaf} {t2.desc()} is not an I32 scalar [] / empty [0]"] += 1
        for msg, c in bad.most_common():
            out(f"      {ck.tag:5s} !! x{c} {msg}")
            notes.append(f"{ck.tag}: {c} linears violate a magneto loader rule: {msg}")
    for p in sorted(set(kbt["INT8"]) | set(kbt["v3"]), key=natkey):
        fa = " ".join(f"{kb}b x{c}" for kb, c in sorted(kbt["INT8"].get(p, {}).items())) or "-"
        fb = " ".join(f"{kb}b x{c}" for kb, c in sorted(kbt["v3"].get(p, {}).items())) or "-"
        out(f"      {p:<52s} INT8: {fa:<22s} v3: {fb}")

    # -- storage-class differences for linears ----------------------------------------------------------------
    out()
    only_i, only_v = ci.linear_bases - cv.linear_bases, cv.linear_bases - ci.linear_bases
    for tag, only, other in (("INT8", only_i, cv), ("v3", only_v, ci)):
        cls = defaultdict(lambda: [0, 0, None])
        for b in only:
            e = cls[pattern(b)]
            e[0] += 1
            e[1] += plain_lookup(other, b + ".weight") is not None
            e[2] = e[2] or b
        for p, (c, plain, ex) in sorted(cls.items()):
            out(f"  !! trellis only in {tag}: {p} x{c} ({plain} stored as a plain / int8_w32 `.weight` in {other.tag}, "
                f"{c - plain} absent)  e.g. {ex}")
            notes.append(f"`{p}` x{c} is a trellis linear only in {tag} ({plain} plain in {other.tag}, {c - plain} absent)")
    mism = Counter()
    for b in ci.linear_bases & cv.linear_bases:
        gi, gv = geo["INT8"].get(b), geo["v3"].get(b)
        if gi and gv and gi[:2] != gv[:2]:
            mism[f"{pattern(b)}: INT8 K={gi[0]} N={gi[1]} vs v3 K={gv[0]} N={gv[1]}"] += 1
    for msg, c in mism.most_common():
        out(f"  !! (K, N) mismatch x{c}: {msg}")
        notes.append(f"(K, N) mismatch between checkpoints x{c}: {msg}")
    if not only_i and not only_v and not mism:
        out(f"  trellis linears: same {len(ci.linear_bases)} modules with identical (K, N) in both checkpoints")

    # -- name-pattern diff ------------------------------------------------------------------------------------
    out()
    out("  tensor name-pattern diff (digits -> `*`; `model.language_model.` / `model.` prefixes stripped; trellis k_bits ignored):")
    pats = sorted(set(ci.pat) | set(cv.pat), key=natkey)
    same = 0
    groups = {"only in INT8": [], "only in v3": [], "in both, different count / dtype / shape": []}
    for p in pats:
        a, b = ci.pat.get(p), cv.pat.get(p)
        if a and b:
            if a.key() == b.key():
                same += 1
            else:
                groups["in both, different count / dtype / shape"].append((p, a, b))
        elif a:
            groups["only in INT8"].append((p, a, None))
        else:
            groups["only in v3"].append((p, None, b))
    for title, rows in groups.items():
        out(f"    -- {title}: {len(rows)} pattern(s)")
        for p, a, b in rows[:60]:
            if a and b:
                out(f"       {p}")
                out(f"           INT8: {a.text()}")
                out(f"           v3  : {b.text()}")
            else:
                out(f"       {p:<74s} {(a or b).text()}")
        if len(rows) > 60:
            out(f"       ... {len(rows) - 60} more")
    out(f"    -- identical in both: {same} pattern(s)")
    extra_i = [(p, a) for p, a, _ in groups["only in INT8"] if p.rpartition(".")[2] not in ("int8_w32", "int8_w32_scales")]
    extra_v = [(p, b) for p, _, b in groups["only in v3"] if plain_lookup_pattern(ci, p) is None]
    for p, a in extra_i[:12]:
        notes.append(f"INT8-only tensor class `{p}` ({a.text().strip()})")
    for p, b in extra_v[:12]:
        notes.append(f"v3-only tensor class `{p}` ({b.text().strip()}) has no INT8 counterpart")
    for tag, lst in (("INT8", extra_i), ("v3", extra_v)):
        if len(lst) > 12:
            notes.append(f"... and {len(lst) - 12} more {tag}-only tensor classes (see section 1)")


def plain_lookup_pattern(ck, pat):
    """True-ish when pattern `pat` (a `.weight`-style name) exists in `ck` directly or as `.int8_w32`."""
    if pat in ck.pat:
        return pat
    bases = ([pat[:-7]] if pat.endswith(".weight") else []) + [pat]
    for b in bases:
        if b + ".int8_w32" in ck.pat:
            return b + ".int8_w32"
    return None


# ----------------------------------------------------------------------------------------------------------------
# Section 2: codebook LUT table
# ----------------------------------------------------------------------------------------------------------------
def lut_table(ci, notes):
    section("2. CODEBOOK LUTs over all 65,536 trellis states")
    vals = Counter(ci.mult(b) for b in ci.linear_bases)
    m_int8 = next((m for m, _ in vals.most_common() if m is not None), None)
    luts = [("mul1[std]  M=0x83DCD12D  (magneto cb=2)", lut_mul1(MUL1)),
            ("mul24      alpha*q_i8    (magneto cb=3)", lut_mul24())]
    if m_int8 is not None and m_int8 != MUL1:
        luts.append((f"mul1[M]    M=0x{m_int8:08X}  (exllamav3 generalized)", lut_mul1(m_int8)))
    out(f"  {'decode':<46s} {'mean':>9s} {'rms':>8s} {'min':>9s} {'max':>9s} {'levels':>7s}")
    for name, l in luts:
        d = l.astype(np.float64)
        out(f"  {name:<46s} {d.mean():>+9.5f} {math.sqrt((d * d).mean()):>8.5f} {d.min():>+9.4f} {d.max():>+9.4f} "
            f"{len(np.unique(l)):>7d}")
    out("  pairwise (uniform over states):")
    for i in range(len(luts)):
        for j in range(i + 1, len(luts)):
            a, b = luts[i][1].astype(np.float64), luts[j][1].astype(np.float64)
            cos = float(a @ b / math.sqrt((a @ a) * (b @ b)))
            rel = math.sqrt(float(((a - b) ** 2).sum() / (b @ b)))
            na, nb = luts[i][0].split("(")[0].strip(), luts[j][0].split("(")[0].strip()
            out(f"    {na:<26s} vs {nb:<26s} cos = {cos:.6f}  relL2 = {rel:.5f}  mean diff = {float((a - b).mean()):+.6f}")
            if i == 1 and j == 2:
                notes.append(f"LUT level: magneto `mul24` vs exllamav3 mul1[M=0x{m_int8:08X}]: cos {cos:.6f}, relL2 {rel:.5f}, "
                             f"mean diff {float((a - b).mean()):+.6f} per weight (256 vs {len(np.unique(luts[2][1]))} levels)")
    return m_int8


# ----------------------------------------------------------------------------------------------------------------
# Section 3: trellis linears
# ----------------------------------------------------------------------------------------------------------------
PRIO = ["lm_head", "mtp.fc_hidden", "layers.*.linear_attn.in_proj_qkv", "layers.*.self_attn.q_proj",
        "layers.*.self_attn.k_proj", "layers.*.self_attn.v_proj", "layers.*.self_attn.o_proj",
        "layers.*.mlp.experts.*.gate_proj", "layers.*.mlp.experts.*.up_proj", "layers.*.mlp.experts.*.down_proj",
        "layers.*.mlp.shared_expert.down_proj", "layers.*.linear_attn.out_proj", "layers.*.linear_attn.in_proj_z",
        "layers.*.mlp.shared_expert.gate_proj", "layers.*.mlp.shared_expert.up_proj",
        "layers.*.self_attn.indexer.index_qk_proj", "mtp.fc_embedding"]
_LAYER_RE = re.compile(r"^((mtp\.)?layers\.(\d+)\.)")
_EXPERT_RE = re.compile(r"^((?:mtp\.)?layers\.\d+\.)mlp\.experts\.(\d+)\.")


def select_linears(ci, cv, layers, experts, max_n, only):
    """Category round-robin: one instance per module class per round, rotating layers / experts between classes."""
    bases = sorted(ci.linear_bases | cv.linear_bases, key=natkey)
    exp_ids = defaultdict(set)
    for b in bases:
        m = _EXPERT_RE.match(b)
        if m:
            exp_ids[m.group(1)].add(int(m.group(2)))
    chosen = {}
    for pre, ids in exp_ids.items():
        ids = sorted(ids)
        chosen[pre] = sorted(set(experts) & set(ids)) if experts else sorted({ids[0], ids[len(ids) // 2], ids[-1]})
    cats = defaultdict(list)
    for b in bases:
        if only and not re.search(only, b):
            continue
        key = (0, 0)
        m = _LAYER_RE.match(b)
        if m:
            lyr = int(m.group(3))
            if not m.group(2) and lyr not in layers:
                continue
            lr = layers.index(lyr) if not m.group(2) else 0
            er = 0
            me = _EXPERT_RE.match(b)
            if me:
                e = int(me.group(2))
                if e not in chosen[me.group(1)]:
                    continue
                er = chosen[me.group(1)].index(e)
            key = (er, lr)
        cats[pattern(b)].append((key, b))
    order = [c for c in PRIO if c in cats] + sorted((c for c in cats if c not in PRIO), key=natkey)
    lists = []
    for i, c in enumerate(order):
        inst = [b for _, b in sorted(cats[c], key=lambda kv: (kv[0], natkey(kv[1])))]
        r = i % len(inst)
        lists.append(inst[r:] + inst[:r])
    sel, r = [], 0
    while True:
        added = False
        for inst in lists:
            if r < len(inst):
                sel.append(inst[r])
                added = True
                if max_n and len(sel) >= max_n:
                    return sel
        if not added:
            return sel
        r += 1


def lin_geom(ck, base):
    """(kind, K, N, kb): kind 'trellis' | 'plain' | None."""
    lv = ck.children.get(base, {})
    tr = lv.get("trellis")
    if tr is not None:
        if tr.dtype != "I16" or len(tr.shape) != 3 or tr.shape[2] % 16 or tr.shape[2] == 0:
            raise ValueError(f"{ck.tag} trellis {tr.desc()} is not I16 [K/16, N/16, 16*kb]")
        return "trellis", tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] // 16
    look = plain_lookup(ck, base + ".weight")
    if look is not None and len(look[1].shape) == 2:
        return "plain", look[1].shape[1], look[1].shape[0], None
    return None, 0, 0, None


def load_trellis(ck, base, blk, cols):
    """(states [K, Nsel] uint16, suh [K], svh [Nsel]) for the selected 128-column blocks (None = all)."""
    lv = ck.children[base]
    tr = lv["trellis"]
    kt, nt, w = tr.shape
    mm = ck.raw(tr)
    if blk is None:
        sub = mm
    else:
        sub = mm[:, (blk[:, None] * 8 + np.arange(8)[None, :]).ravel(), :]
    st = decode_states(sub, w // 16, bfrag=(os.environ.get('P12_BFRAG') == '1' and 'int8' in ck.tag.lower()))
    vecs = []
    for leaf, dim in (("suh", kt * 16), ("svh", nt * 16)):
        ti = lv.get(leaf)
        if ti is None:
            raise ValueError(f"{ck.tag} {base}: missing `.{leaf}` (leaves: {sorted(lv)})")
        v = to_f32(ck.raw(ti), ti.dtype).reshape(-1)
        if v.size != dim:
            raise ValueError(f"{ck.tag} {base}.{leaf}: {ti.desc()} != [{dim}]")
        vecs.append(v)
    suh, svh = vecs
    return st, suh, (svh if cols is None else svh[cols])


def plain_eff(ck, base, cols):
    """Plain / int8_w32 HF weight [N, K] -> W_eff layout [K, Nsel]."""
    look = plain_lookup(ck, base + ".weight")
    return np.ascontiguousarray(plain_read(ck, look, rows=cols).T), look_desc(look)


def probe_features(mults):
    feats = {}
    for m in mults:
        bs, by = mul_bytes(m)
        feats[f"bytesum(s*0x{m:08X})"] = bs.astype(np.float64)
        for k in range(4):
            feats[f"u8 byte{k}(s*0x{m:08X})"] = by[k].astype(np.float64)
            feats[f"i8 byte{k}(s*0x{m:08X})"] = ((by[k] ^ 0x80) - 0x80).astype(np.float64)
    s = np.arange(65536, dtype=np.int64)
    feats["u16(s)"] = s.astype(np.float64)
    feats["i16(s)"] = ((s ^ 0x8000) - 0x8000).astype(np.float64)
    feats["i8 low byte(s)"] = (((s & 0xFF) ^ 0x80) - 0x80).astype(np.float64)
    feats["i8 high byte(s)"] = (((s >> 8) ^ 0x80) - 0x80).astype(np.float64)
    return feats


def codebook_probe(states, ref, suh, svh, feats):
    """Pull `ref` (W_eff layout) back into the trellis domain of (states, suh, svh); per-state mean vs features."""
    t = ref * safe_recip(suh)[:, None]
    t *= safe_recip(svh)[None, :]
    t = had_cols(had_rows(t))
    sf, tf = states.reshape(-1), t.reshape(-1)
    cnt, sm, ss = np.zeros(65536), np.zeros(65536), 0.0
    for i in range(0, sf.size, 1 << 23):
        s = sf[i:i + (1 << 23)]
        x = tf[i:i + (1 << 23)].astype(np.float64)
        cnt += np.bincount(s, minlength=65536)
        sm += np.bincount(s, weights=x, minlength=65536)
        ss += float(np.dot(x, x))
    if not math.isfinite(ss) or ss <= 0:
        return None
    used = cnt > 0
    emp = np.where(used, sm / np.maximum(cnt, 1.0), 0.0)
    wsum = cnt.sum()
    mu_e = float((cnt * emp).sum() / wsum)
    ve = float((cnt * (emp - mu_e) ** 2).sum())
    res = []
    for name, f in feats.items():
        mu_f = float((cnt * f).sum() / wsum)
        vf = float((cnt * (f - mu_f) ** 2).sum())
        cov = float((cnt * (emp - mu_e) * (f - mu_f)).sum())
        if vf <= 0 or ve <= 0:
            continue
        slope = cov / vf
        res.append((abs(cov / math.sqrt(vf * ve)), cov / math.sqrt(vf * ve), name, slope, mu_e - slope * mu_f))
    res.sort(reverse=True)
    return {"rms": math.sqrt(ss / sf.size), "r2": float((cnt * emp * emp).sum() / ss),
            "floor": float(used.sum()) / sf.size, "top": res[:3]}


def compare_linear(tag, base, ci, cv, args, feats, results, notes):
    t0 = time.time()
    ki, k_i, n_i, kbi = lin_geom(ci, base)
    kv, k_v, n_v, kbv = lin_geom(cv, base)
    if ki is None or kv is None:
        out(f"{tag} {base}: SKIP (INT8: {ki}, v3: {kv})")
        notes.append(f"linear {base}: present as {ki} in INT8 and {kv} in v3 -> not compared")
        return
    if (k_i, n_i) != (k_v, n_v):
        out(f"{tag} {base}: SKIP (K, N) mismatch INT8 ({k_i}, {n_i}) vs v3 ({k_v}, {n_v})")
        return
    k, n = k_i, n_i
    blk = cols = None
    if k * n > args.cap_elems:
        nblk = n // 128
        blk = np.unique(np.linspace(0, nblk - 1, max(1, min(nblk, args.cap_elems // (k * 128)))).round().astype(np.int64))
        cols = (blk[:, None] * 128 + np.arange(128)[None, :]).ravel()
    span = "full matrix" if cols is None else f"{cols.size}/{n} cols in {blk.size} evenly spaced 128-blocks"

    def side(ck, kind, kb):
        if kind != "trellis":
            return "plain"
        m, cb = ck.mult(base), ck.magneto_cb(base)
        ms = "EMPTY" if m is None else "0x%08X" % m
        return f"kb={kb} mult={ms} -> magneto cb={cb}"

    out(f"{tag} {base}   K={k} N={n} ({span})")
    out(f"        INT8: {side(ci, ki, kbi)}   |   v3: {side(cv, kv, kbv)}")

    # -- v3 reference --
    if kv == "trellis":
        stv, suv, svv = load_trellis(cv, base, blk, cols)
        mv, cbv = cv.mult(base), cv.magneto_cb(base)
        if cbv == 3:
            ref_lut, ref_name = lut_mul24(), "mul24"
        elif cbv == 2 or mv is None:
            ref_lut, ref_name = lut_mul1(MUL1), "mul1[std]"
        else:
            ref_lut, ref_name = lut_mul1(mv), f"mul1[M=0x{mv:08X}]"
        if cbv != 2:
            out(f"        NOTE: v3 reference decoded as {ref_name} (magneto cb={cbv}); expected plain mul1 / cb=2")
        ref = eff_from_states(stv, ref_lut, suv, svv)
        del stv
    else:
        ref, d = plain_eff(cv, base, cols)
        ref_name = f"plain {d}"

    # -- INT8 candidates --
    rec = {"base": base, "cands": {}, "magneto": None, "probe": None}
    head = "decode of INT8 (reference = v3 " + ref_name + ")"
    out(f"        {head:<52s} {'cos':>9s} {'|i8|/|v3|':>10s} {'relL2':>8s}  verdict")
    if ki == "trellis":
        sti, sui, svi = load_trellis(ci, base, blk, cols)
        mi, cbi = ci.mult(base), ci.magneto_cb(base)
        cands = [("mul24", "mul24      alpha*q_i8    (magneto cb=3)", lut_mul24(), cbi == 3)]
        if mi is not None and mi != MUL1:
            cands.append(("mul1[M]", f"mul1[M]    M=0x{mi:08X}  (exllamav3 generalized)", lut_mul1(mi), False))
        cands.append(("mul1[std]", "mul1[std]  M=0x83DCD12D  (magneto cb=2)", lut_mul1(MUL1), cbi == 2))
        for key, label, lut, is_mag in cands:
            w = eff_from_states(sti, lut, sui, svi)
            cos, ratio, rel = metrics(w, ref)
            del w
            v = verdict(cos, ratio, "trellis")
            star = "*" if is_mag else " "
            out(f"      {star} {label:<52s} {cos:>9.5f} {ratio:>10.4f} {rel:>8.4f}  {v}")
            rec["cands"][key] = (cos, ratio, rel, v)
            if is_mag:
                rec["magneto"] = key
        if cbi is None:
            out("        !! magneto would REJECT this linear (no `.mul1` / marker tensor)")
        if not args.no_probe:
            pr = codebook_probe(sti, ref, sui, svi, feats)
            rec["probe"] = pr
            if pr is None:
                out("        probe: non-finite pull-back (zero / inf scales?)")
            else:
                top = pr["top"]
                best = f"{top[0][2]} corr {top[0][1]:+.4f}, fit W ~= {top[0][3]:.6g} * f {top[0][4]:+.5f}" if top else "n/a"
                rest = "; ".join(f"{x[2]} {x[1]:+.3f}" for x in top[1:])
                out(f"        probe: trellis-domain rms {pr['rms']:.3f}, R2(state -> value) {pr['r2']:.3f} "
                    f"(noise floor {pr['floor']:.3f}); best feature: {best}" + (f"  [next: {rest}]" if rest else ""))
    else:
        w, d = plain_eff(ci, base, cols)
        cos, ratio, rel = metrics(w, ref)
        v = verdict(cos, ratio, "trellis")
        label = "plain " + d
        out(f"      * {label:<52s} {cos:>9.5f} {ratio:>10.4f} {rel:>8.4f}  {v}")
        rec["cands"]["plain"] = (cos, ratio, rel, v)
        rec["magneto"] = "plain"
    results.append(rec)
    out(f"        ({time.time() - t0:.1f}s)")


# ----------------------------------------------------------------------------------------------------------------
# Section 4: plain / int8_w32 tensors
# ----------------------------------------------------------------------------------------------------------------
def plain_names(ci, cv, layers, hc_layers, all_plain):
    names, unmatched = set(), Counter()
    lin_all = ci.linear_bases | cv.linear_bases
    for ck, other in ((ci, cv), (cv, ci)):
        for canon, ti in ck.c.items():
            parent, _, leaf = canon.rpartition(".")
            if parent in lin_all or leaf == "int8_w32_scales" or ti.numel == 0 or ti.dtype not in _DT:
                continue
            name = canon
            if leaf == "int8_w32":
                if parent.endswith(".weight"):
                    name = parent
                elif (parent + ".weight") in other.c or parent not in other.c:
                    name = parent + ".weight"
                else:
                    name = parent
            if name.startswith("visual.") and not all_plain:
                continue
            m = _LAYER_RE.match(name)
            if m and not m.group(2) and not all_plain:
                lyr = int(m.group(3))
                if not (lyr in layers or (lyr in hc_layers and "hyper_connection" in name)):
                    continue
            if plain_lookup(other, name) is None:
                unmatched[(ck.tag, pattern(name))] += 1
                continue
            names.add(name)

    def key(nm):
        pri = 0 if nm.startswith("embed_tokens") else 1 if nm.startswith("hyper_connection_mixer") else \
            2 if "hyper_connection" in nm else 3
        return (pri, natkey(nm))

    return sorted(names, key=key), unmatched


def compare_plain(ci, cv, args, layers, results, notes):
    section("4. PLAIN / int8_w32 TENSORS  (W = bf16(f32(scale[r, c // 32]) * q[r, c]) vs v3 `.weight`)")
    n_layers = 1 + max((int(m.group(3)) for b in ci.c for m in [_LAYER_RE.match(b)] if m and not m.group(2)), default=-1)
    hc_layers = set(layers) | {20, n_layers - 1}
    names, unmatched = plain_names(ci, cv, layers, hc_layers, args.all_plain)
    rng = np.random.default_rng(args.seed)
    out(f"  layers {sorted(layers)} (+ hyper-connection tensors of layers {sorted(hc_layers - set(layers))}), globals, MTP; "
        f"{len(names)} matched tensors; tensors > {args.cap_elems // 4} elements are sampled on {args.embed_rows} random rows")
    out(f"  {'tensor':<66s} {'INT8 storage':<34s} {'v3':<5s} {'shape':<16s} {'cos':>9s} {'|i8|/|v3|':>10s} "
        f"{'max|d|':>9s}  verdict")
    for name in names:
        li, lv = plain_lookup(ci, name), plain_lookup(cv, name)
        try:
            shape = li[1].shape
            if list(shape) != list(lv[1].shape):
                out(f"  {name:<66s} SHAPE MISMATCH INT8 {li[1].desc()} vs v3 {lv[1].desc()}")
                notes.append(f"plain {name}: shape mismatch INT8 {li[1].desc()} vs v3 {lv[1].desc()}")
                results.append((name, "exact", float("nan"), float("nan"), "SHAPE"))
                continue
            rows, sampled = None, ""
            if li[1].numel > args.cap_elems // 4 and len(shape) >= 2 and shape[0] > args.embed_rows:
                rows = np.sort(rng.choice(shape[0], size=args.embed_rows, replace=False))
                sampled = f" ({args.embed_rows} rows)"
            a, b = plain_read(ci, li, rows), plain_read(cv, lv, rows)
            cos, ratio, _ = metrics(a, b)
            maxd = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
            kind = "int8_w32" if "int8_w32" in (li[0], lv[0]) else "exact"
            v = verdict(cos, ratio, kind)
            extra = ""
            if kind == "int8_w32" and a.ndim >= 2:
                rs = row_cos_stats(a, b)
                if rs:
                    extra = f"  row cos min {rs[0]:.4f} med {rs[1]:.5f}, {rs[2]}/{rs[3]} rows < 0.97"
            di, dv, ds = look_desc(li), look_desc(lv), str(list(shape)) + sampled
            out(f"  {name:<66s} {di:<34s} {dv:<5s} {ds:<16s} {cos:>9.6f} {ratio:>10.5f} {maxd:>9.3g}  {v}{extra}")
            results.append((name, kind, cos, ratio, v))
        except Exception as e:  # diagnostic tool: report and keep going
            out(f"  {name:<66s} ERROR: {type(e).__name__}: {e}")
            notes.append(f"plain {name}: {type(e).__name__}: {e}")
            results.append((name, "exact", float("nan"), float("nan"), "ERROR"))
    if unmatched:
        out("  tensors without a counterpart in the other checkpoint (see the pattern diff in section 1):")
        for (tag, p), c in sorted(unmatched.items()):
            out(f"      only in {tag}: {p} x{c}")


# ----------------------------------------------------------------------------------------------------------------
# Section 5: summary
# ----------------------------------------------------------------------------------------------------------------
def summary(lin_res, plain_res, notes, m_int8):
    section("5. SUMMARY")
    labels = {"mul24": "mul24      (magneto cb=3)", "mul1[M]": "mul1[M]    (exllamav3 generalized, M from `.mul1`)",
              "mul1[std]": "mul1[std]  (magneto cb=2, M=0x83DCD12D)", "plain": "plain / int8_w32"}
    agg = defaultdict(list)
    for r in lin_res:
        for key, (cos, _, _, _) in r["cands"].items():
            agg[key].append(cos)
    out(f"  trellis linears compared: {len(lin_res)}")
    out(f"    {'candidate decode of the INT8 trellis':<56s} {'n':>4s} {'mean cos':>9s} {'min cos':>9s} {'n < 0.97':>9s}")
    best = None
    for key in ("mul24", "mul1[M]", "mul1[std]", "plain"):
        v = [c for c in agg.get(key, []) if math.isfinite(c)]
        if not agg.get(key):
            continue
        mean = sum(v) / len(v) if v else float("nan")
        lo = min(v) if v else float("nan")
        nbad = sum(1 for c in agg[key] if not (math.isfinite(c) and c >= 0.97))
        out(f"    {labels[key]:<56s} {len(agg[key]):>4d} {mean:>9.5f} {lo:>9.5f} {nbad:>9d}")
        if key != "plain" and v and (best is None or mean > best[1]):
            best = (key, mean)
    if best:
        out(f"  best-matching trellis decode vs v3: {labels[best[0]]}  (mean cos {best[1]:.5f})")
        if best[1] < 0.97:
            out("  !! NO candidate codebook reaches cos 0.97: check the probe lines (R2 near the noise floor => tile layout /")
            out("     Hadamard / suh-svh chain differs from magneto's; high R2 with another feature => different codebook function).")
    flagged = [(r["base"], r["cands"][r["magneto"]]) for r in lin_res
               if r["magneto"] and not r["cands"][r["magneto"]][3].startswith("OK")]
    nomag = [r["base"] for r in lin_res if not r["magneto"]]
    out(f"  linears whose MAGNETO decode (marked `*`) is not OK: {len(flagged)}")
    for base, (cos, ratio, rel, v) in flagged:
        out(f"      {v:<10s} cos {cos:.5f}  ratio {ratio:.4f}  relL2 {rel:.4f}  {base}")
    for base in nomag:
        out(f"      NO-CB      magneto has no codebook for {base}")
    pbad = [p for p in plain_res if not p[4].startswith("OK")]
    out(f"  plain / int8_w32 tensors compared: {len(plain_res)}, not OK: {len(pbad)}")
    for name, kind, cos, ratio, v in pbad[:60]:
        out(f"      {v:<10s} cos {cos:.6f}  ratio {ratio:.5f}  [{kind}] {name}")
    if len(pbad) > 60:
        out(f"      ... {len(pbad) - 60} more")
    pr = [r["probe"] for r in lin_res if r.get("probe")]
    if pr:
        feat = Counter(p["top"][0][2] for p in pr if p["top"])
        r2 = [p["r2"] for p in pr]
        out(f"  codebook probe: R2 min / median = {min(r2):.3f} / {sorted(r2)[len(r2) // 2]:.3f}; best feature per linear: "
            + ", ".join(f"{f} x{c}" for f, c in feat.most_common(4)))
        fits = [(p["top"][0][3], p["top"][0][4]) for p in pr if p["top"] and p["top"][0][2].startswith("bytesum")]
        if fits:
            out(f"      byte-sum fits W ~= a * bs + b: a median {sorted(f[0] for f in fits)[len(fits) // 2]:.6g}, "
                f"b median {sorted(f[1] for f in fits)[len(fits) // 2]:+.5f}   (exllamav3 mul1: a = {K_INV:.6g}, "
                f"b = {1024 * K_INV + K_BIAS:+.5f}; magneto mul24: a ~= {K_INV:.6g}, b ~= {-128 * ALPHA + 1.5 * K_INV:+.5f})")
    out()
    out("  structural notes / discrepancies vs magneto's loader assumptions:")
    if m_int8 is not None:
        out(f"      - INT8 `.mul1` multiplier (most common) = 0x{m_int8:08X}")
    for n in dict.fromkeys(notes):
        out(f"      - {n}")
    if not notes:
        out("      - none found")


# ----------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="EXL3-INT8 vs EXL3 v3 dequantized-weight cross-check (magneto decode mirror)")
    ap.add_argument("--v3", required=True, metavar="DIR", help="reference: Qwen4-35B-A3B-EXL3-4.36bpw-v3")
    ap.add_argument("--int8", required=True, metavar="DIR", help="checkpoint under test: Qwen4-35B-A3B-EXL3-INT8")
    ap.add_argument("--layers", default="0,20,39", help="trunk layers to sample (default 0,20,39)")
    ap.add_argument("--max-linears", type=int, default=12, help="trellis linears to decode (0 = every candidate)")
    ap.add_argument("--experts", default="", help="routed expert ids to sample (default: first, middle, last)")
    ap.add_argument("--only", default="", metavar="REGEX", help="restrict linears to canonical names matching REGEX")
    ap.add_argument("--embed-rows", type=int, default=512, help="random rows for big plain tensors (embed_tokens)")
    ap.add_argument("--cap-elems", type=int, default=64_000_000, help="decode full matrices up to this many elements")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--all-plain", action="store_true", help="compare the plain tensors of EVERY layer")
    ap.add_argument("--no-probe", action="store_true", help="skip the per-linear codebook probe")
    ap.add_argument("--skip-plain", action="store_true", help="skip section 4")
    args = ap.parse_args(argv)
    layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
    experts = [int(x) for x in args.experts.split(",") if x.strip() != ""]

    out(f"p12_int8_crosscheck  (numpy {np.__version__})")
    selfcheck()
    ci, cv = Ckpt(args.int8, "INT8"), Ckpt(args.v3, "v3")
    notes = []
    inventory(ci, cv, notes)
    m_int8 = lut_table(ci, notes)

    section("3. TRELLIS LINEARS  (W_eff = diag(suh) H128_K W_trellis H128_N diag(svh); `*` = the decode magneto uses)")
    present = {int(m.group(3)) for b in ci.linear_bases for m in [_LAYER_RE.match(b)] if m and not m.group(2)}
    for lyr in layers:
        if lyr not in present:
            out(f"  warning: layer {lyr} has no trellis linear in the INT8 checkpoint")
    sel = select_linears(ci, cv, layers, experts, args.max_linears, args.only)
    out(f"  {len(sel)} linears selected (layers {layers}, max {args.max_linears or 'all'}); "
        f"OK >= 0.97, LOW >= 0.90, BAD < 0.90, +NORM = norm ratio outside [0.9, 1.1]")
    feats = probe_features(sorted({MUL1, MUL24} | ({m_int8} if m_int8 is not None else set())))
    lin_res = []
    for i, base in enumerate(sel):
        try:
            compare_linear(f"[{i + 1:>2d}/{len(sel)}]", base, ci, cv, args, feats, lin_res, notes)
        except Exception as e:  # diagnostic tool: report and keep going
            out(f"[{i + 1:>2d}/{len(sel)}] {base}: ERROR: {type(e).__name__}: {e}")
            notes.append(f"linear {base}: {type(e).__name__}: {e}")

    plain_res = []
    if not args.skip_plain:
        compare_plain(ci, cv, args, layers, plain_res, notes)
    summary(lin_res, plain_res, notes, m_int8)
    out(f"\ndone in {time.time() - _T0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
