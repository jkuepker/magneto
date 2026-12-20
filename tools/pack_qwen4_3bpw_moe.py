#!/usr/bin/env python3
"""pack_qwen4_3bpw_moe.py -- [P25-W4] offline 3bpw (KB = 3) EXL3-INT8 `mul24` repack of the Qwen4 routed MoE experts.

OFFLINE TOOLING ONLY (never on the serving path). Takes the 4bpw EXL3-INT8 checkpoint (everything except the routed experts is
copied verbatim) and the original FP8 checkpoint (routed experts are re-quantized from it, one layer at a time), and writes a
checkpoint whose `*.mlp.experts.<e>.{gate,up,down}_proj.trellis` are `[K/16, N/16, 48]` int16 (KB = 3: 96 B / tile, -25% routed
MoE trellis HBM traffic vs KB = 4), with fresh `.suh` / `.svh` (F16) and the source's codebook marker (`.mul24` / `.mul1`) kept.

Pipeline per routed expert matrix (HF weight [N, K], F8_E4M3 x F32 `weight_scale_inv` [ceil(N/128), ceil(K/128)] blocks):
    W      = fp8(weight) * weight_scale_inv[n // 128, k // 128]                      (exact, FP64)
    W_eff  = W^T [K, N];  suh = deterministic random +-1 (F16);  a = suh * W_eff
    svh    = F16(rms_col(a) / sigma_cb * gain);  W_t = H128_K (a / svh) H128_N         (= `pack_exl3_int8.quantize_matrix_np`)
    targets[tile = kt * NT + nt][t] = W_t[16 kt + k(t), 16 nt + n(t)],  (k, n)(t) = (8 (l >> 4) + j, l & 15), t = 8 l + j
    trellis = GPU EXACT 2-pass tail-biting Viterbi over the 13-bit trellis memory (`tools/pack_exl3_moe_gpu.hip`,
              `libpack_exl3_moe.so`): the same optimum as the 65,536-state Viterbi of `pack_exl3_int8.py`
so that W_eff = diag(suh) H128_K W_trellis H128_N diag(svh) with W_trellis = 0.027069091796875 * q_i8(state) exactly as the
kernels decode it (`exl3_device.cuh` `extract_mul1_states<3u>` + `mul24_decode1_i8_u8`).

Why 13 bits (and not the 4096-bucket design first specified for P25-W4): with 3-bit chunks state_{t+1} = ((state_t << 3) | c)
& 0xFFFF keeps only bits 0..12 of state_t, so the 8192 13-bit memories are an EXACT reduction of the 65,536-state trellis.
The 12-bit (4096-bucket, 16-bit pinned end) reduced-state variant merges real states and measured (pure-Python mirror,
Gaussian tiles, exact alpha * q scoring) 1.69% worse aggregate rel_l2 than exact over 20 tiles (per tile 0.99x .. 1.07x),
failing the "< 1.5% of exact" requirement; `bucket4096_viterbi_py` keeps that variant for the comparison (`--compare-4096 N`).

Usage:
    python3 tools/pack_qwen4_3bpw_moe.py --dry-run-unit                 # CPU unit tests (pure Python OK; NumPy adds checks)
    python3 tools/pack_qwen4_3bpw_moe.py --smoke [--devices 0]          # GPU smoke (builds / loads libpack_exl3_moe.so)
    python3 tools/pack_qwen4_3bpw_moe.py --out-dir /scratch/Qwen4-35B-A3B-EXL3-INT8-3bpw-moe \\
        [--src-exl3-4bpw DIR] [--src-fp8 DIR] [--devices 0,1] [--keep-4bpw-layers 0,1,39] [--mtp keep|repack] \\
        [--keep-down-4bpw-layers 4-35]

[P27-C] `--keep-down-4bpw-layers <spec>`: in those (repacked) main-LM layers only `gate_proj` / `up_proj` are re-quantized to KB = 3;
every `down_proj` expert (trellis / suh / svh / codebook marker) is copied VERBATIM from the 4bpw source -> the projection-mixed
(gate, up, down) = (3, 3, 4) `mul24` layer the runtime accepts (`weights_exl3.cpp` / `w4_kb_moe3_ok`). The kept down must be KB = 4 with
the `mul24` codebook (checked at plan time). Layers in `--keep-4bpw-layers` (or outside `--layers`) stay fully 4bpw whatever this says.
Omitted / empty: byte-for-byte the pre-P27 behavior (no new config / report keys).

Real conversions need NumPy + a ROCm `hipcc` (gfx1201). Host RAM stays bounded: only one layer's packed experts (~0.3 GB for
Qwen4-35B-A3B) plus the in-flight batches (`--batch-tiles`) are resident; the FP8 checkpoint is read tensor by tensor (`pread`).
Write the output to a writable scratch path (staging into /data/models is a separate CPU-slot step, see AGENTS.md).
Compatible with Python >= 3.9 (the repo target is 3.12+).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, repeat

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pack_exl3_int8 as px  # noqa: E402  (codebook, tile maps, bit readers, Hadamard, exact Viterbi)

np = px.np  # optional
_H128_F32 = px.H128.astype(np.float32) if np is not None else None

KB = 3
NW = 8 * KB  # 24 uint32 words / tile
I16_PER_TILE = 16 * KB  # 48
BUCKETS = 4096
STEPS = 256
INF = float("inf")
LUT_X = px.LUT_EXACT  # W_trellis(state) = alpha * q_i8 (exact in FP32 and FP64): what the INT8 kernels consume
DEFAULT_SRC_EXL3 = "/data/models/magneto/qwen4/Qwen4-35B-A3B-EXL3-INT8-4bpw"
DEFAULT_SRC_FP8 = "/data/models/magneto/qwen4/Qwen4-35B-A3B-FP8"
HIP_SRC = os.path.join(HERE, "pack_exl3_moe_gpu.hip")
ABI_VERSION = 2
EXPERT_BASE_RE = re.compile(r"^(?P<layer>.+?)\.mlp\.experts\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)$")
EXPERT_RE = re.compile(r"^(?P<base>(?P<layer>.+?)\.mlp\.experts\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj))"
                       r"\.(?P<leaf>trellis|suh|svh|mul1|mul24|exl3_int8)$")
LAYER_NUM_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")
MARKERS = ("mul1", "mul24", "exl3_int8")
SIDE_SHARD = re.compile(r"^(model-vision\.safetensors|ngram_embedding.*)$")


def log(msg):
    print(msg, flush=True)


# ================================================================================================================================
# FP8 E4M3 (fn: no inf, 0x7F / 0xFF = NaN) and the [128, 128] block dequant
# ================================================================================================================================
def _fp8_e4m3(b):
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    if e == 0xF and m == 7:
        return float("nan")
    if e == 0:
        return s * math.ldexp(m, -9)  # subnormal: m / 8 * 2^-6
    return s * math.ldexp(8 + m, e - 10)  # (1 + m / 8) * 2^(e - 7)


FP8_LUT = [_fp8_e4m3(b) for b in range(256)]
FP8_DTYPES = ("F8_E4M3", "F8_E4M3FN")


def fp8_dequant_py(raw, scale, n, k, block=128):
    """FP8 [n, k] bytes x F32 scale rows [ceil(n/128)][ceil(k/128)] -> list of n rows (FP64, exact products)."""
    if any(FP8_LUT[b] != FP8_LUT[b] for b in set(raw)):
        raise ValueError("FP8 weight contains NaN codes (0x7F / 0xFF)")
    out = []
    for i in range(n):
        srow = scale[i // block]
        row = raw[i * k:(i + 1) * k]
        out.append([FP8_LUT[b] * srow[j // block] for j, b in enumerate(row)])
    return out


def fp8_dequant_np(raw, scale, n, k, block=128):
    lut = np.array(FP8_LUT, dtype=np.float64)
    codes = np.frombuffer(raw, dtype=np.uint8).reshape(n, k)
    w = lut[codes]
    if np.isnan(w).any():
        raise ValueError("FP8 weight contains NaN codes (0x7F / 0xFF)")
    s = np.asarray(scale, dtype=np.float64)
    sf = np.repeat(np.repeat(s, block, axis=0)[:n], block, axis=1)[:, :k]
    return w * sf


# ================================================================================================================================
# Hadamard-128 + suh / svh transform (pure Python and NumPy; identical math to `pack_exl3_int8.quantize_matrix_np`)
# ================================================================================================================================
def fwht128(v):
    a = list(v)
    h = 1
    while h < 128:
        for i in range(0, 128, 2 * h):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j], a[j + h] = x + y, x - y
        h *= 2
    return [x * px.INV_SQRT128 for x in a]


def had_rows_py(m):
    """Block-128 Hadamard along axis 0 of a [K][N] list matrix."""
    k, n = len(m), len(m[0])
    out = [row[:] for row in m]
    for c in range(n):
        for b in range(0, k, 128):
            col = fwht128([m[b + i][c] for i in range(128)])
            for i in range(128):
                out[b + i][c] = col[i]
    return out


def had_cols_py(m):
    out = []
    for row in m:
        r = []
        for b in range(0, len(row), 128):
            r.extend(fwht128(row[b:b + 128]))
        out.append(r)
    return out


def tensor_seed(name, seed):
    return int.from_bytes(hashlib.sha256(("%d:%s" % (seed, name)).encode()).digest()[:8], "little")


def suh_signs(k, seed):
    rnd = random.Random(seed)
    return [1.0 if rnd.getrandbits(1) else -1.0 for _ in range(k)]


def f16_clamped(x):
    if not math.isfinite(x) or x <= 0.0:
        return 1.0
    return px.f16_round(min(x, 65504.0))


def transform_py(w_hf, name, seed=0, gain=1.0):
    """HF [N][K] -> (suh [K], svh [N] (F16 values), W_t [K][N] trellis-domain targets). Pure Python (small matrices)."""
    n, k = len(w_hf), len(w_hf[0])
    assert k % 128 == 0 and n % 128 == 0
    suh = suh_signs(k, tensor_seed(name, seed))
    a = [[suh[kk] * w_hf[nn][kk] for nn in range(n)] for kk in range(k)]  # [K][N]
    svh = [f16_clamped(math.sqrt(math.fsum(a[kk][nn] * a[kk][nn] for kk in range(k)) / k) / px.SIGMA_CB * gain)
           for nn in range(n)]
    b = [[a[kk][nn] / svh[nn] for nn in range(n)] for kk in range(k)]
    return suh, svh, had_cols_py(had_rows_py(b))


def inverse_transform_py(w_t, suh, svh):
    """W_t [K][N] -> HF [N][K] = (diag(suh) H W_t H diag(svh))^T."""
    e = had_rows_py(had_cols_py(w_t))
    k, n = len(e), len(e[0])
    return [[suh[kk] * e[kk][nn] * svh[nn] for kk in range(k)] for nn in range(n)]


def transform_np(w_hf, name, seed=0, gain=1.0):
    n, k = w_hf.shape
    assert k % 128 == 0 and n % 128 == 0
    suh = np.array(suh_signs(k, tensor_seed(name, seed)), dtype=np.float64)
    a = suh[:, None] * np.asarray(w_hf, dtype=np.float64).T
    rms = np.sqrt(np.einsum("kn,kn->n", a, a) / k) / px.SIGMA_CB * gain
    svh = np.where(np.isfinite(rms) & (rms > 0), np.minimum(rms, 65504.0), 1.0).astype(np.float16).astype(np.float64)
    svh[svh == 0] = 1.0
    return suh, svh, px.had_cols(px.had_rows(a / svh[None, :]))


def gather_tiles_py(w_t):
    """W_t [K][N] -> targets [KT * NT][256] in state order (tile = kt * NT + nt)."""
    k, n = len(w_t), len(w_t[0])
    out = []
    for kt in range(k // 16):
        for nt in range(n // 16):
            out.append([w_t[kt * 16 + px.STATE_K[t]][nt * 16 + px.STATE_N[t]] for t in range(STEPS)])
    return out


def gather_tiles_np(w_t):
    k, n = w_t.shape
    tiles = w_t.reshape(k // 16, 16, n // 16, 16).transpose(0, 2, 1, 3).reshape(-1, 16, 16)
    return np.ascontiguousarray(tiles[:, np.array(px.STATE_K), np.array(px.STATE_N)])


def scatter_states_py(states, k, n, lut=LUT_X):
    """Per-tile path states [KT * NT][256] -> W_t_hat [K][N]."""
    out = [[0.0] * n for _ in range(k)]
    nt_n = n // 16
    for ti, st in enumerate(states):
        kt, nt = divmod(ti, nt_n)
        for t in range(STEPS):
            out[kt * 16 + px.STATE_K[t]][nt * 16 + px.STATE_N[t]] = lut[st[t]]
    return out


TARGET_CLAMP = 1.0e4  # == kClamp of the GPU kernel (no FP32 overflow of path costs)
STATES13 = 8192


def sanitize(x):
    if x != x:
        return 0.0
    return TARGET_CLAMP if x > TARGET_CLAMP else (-TARGET_CLAMP if x < -TARGET_CLAMP else x)


# ================================================================================================================================
# EXACT 13-bit-memory tail-biting Viterbi (the packer): pure-Python mirror (FP64) + NumPy FP32 op-for-op twin of the GPU kernel
#   C_t[x] = min_{top} ( C_{t-1}[(top << 10) | (x >> 3)] + (W((top << 13) | x) - target_t)^2 ),  x = state_t & 0x1FFF
#   pass 1: C_{-1} = 0, f = argmin_x C_255 (lowest x on ties); pass 2: C_{-1} = [x == f ? 0 : inf], trace back from x_255 = f.
# ================================================================================================================================
def _dp13_pass_py(x, f, keep_bp):
    """One pass (FP64). Same structure as `pack_exl3_int8._viterbi_py_pass`: cost16[s] = C[s >> 3] + e[s], C' = min over top."""
    nb = STATES13
    mn = [0.0] * nb if f is None else [INF] * nb
    if f is not None:
        mn[f] = 0.0
    hist = [] if keep_bp else None
    for t in range(STEPS):
        xt = x[t]
        e = [(v - xt) * (v - xt) for v in LUT_X]
        cost16 = [a + b for a, b in zip(chain.from_iterable(repeat(v, 8) for v in mn), e)]
        cols = list(zip(*[cost16[i * nb:(i + 1) * nb] for i in range(8)]))
        mn = list(map(min, cols))
        if keep_bp:
            hist.append(bytes([c.index(v) for c, v in zip(cols, mn)]))
    return mn, hist


def dp13_viterbi_py(target):
    """ONE tile (256 targets, state order) -> dict(chunks, states, words, f, sqerr, ok). Mirrors `k_pexl3_viterbi_kb3` (FP64)."""
    x = [sanitize(float(v)) for v in target]
    mn, _ = _dp13_pass_py(x, None, False)
    f = min(range(STATES13), key=mn.__getitem__)
    mn, hist = _dp13_pass_py(x, f, True)
    chunks = [0] * STEPS
    xs = f
    for t in range(STEPS - 1, -1, -1):
        chunks[t] = xs & 7
        xs = (hist[t][xs] << 10) | (xs >> 3)
    ok = mn[f] < INF and xs == f
    states, s = [], f
    for c in chunks:
        s = ((s << 3) | c) & 0xFFFF
        states.append(s)
    ok = ok and (states[-1] & (STATES13 - 1)) == f
    return {"chunks": chunks, "states": states, "words": px.pack_chunks_to_words(chunks, KB), "f": f, "sqerr": mn[f],
            "ok": ok}


def dp13_viterbi_np(tg, batch=32):
    """NumPy FP32 twin of the GPU kernel: tg [B, 256] -> (words u32 [B, 24], states u16 [B, 256], sqerr f32 [B], ok bool [B]).
    Same recursion, op order (`C[s >> 3] + d * d`), first-minimum ties and anchor rule -> bit-identical to `k_pexl3_viterbi_kb3`."""
    tg = np.asarray(tg, dtype=np.float32)
    if tg.shape[0] > batch:
        outs = [dp13_viterbi_np(tg[i:i + batch], batch) for i in range(0, tg.shape[0], batch)]
        return tuple(np.concatenate([o[i] for o in outs]) for i in range(4))
    bn = tg.shape[0]
    ar = np.arange(bn)
    x = np.clip(np.where(np.isnan(tg), np.float32(0.0), tg), -TARGET_CLAMP, TARGET_CLAMP).astype(np.float32)
    lutx = np.asarray(LUT_X, dtype=np.float32)
    nb = STATES13

    def run(mn, keep):
        bps = np.empty((STEPS, bn, nb), np.uint8) if keep else None
        for t in range(STEPS):
            d = lutx[None, :] - x[:, t:t + 1]
            c3 = (np.repeat(mn, 8, axis=1) + d * d).reshape(bn, 8, nb)  # [B, top, x]; FP32, never fused
            bt = c3.argmin(axis=1)
            mn = np.take_along_axis(c3, bt[:, None, :], axis=1)[:, 0]
            if keep:
                bps[t] = bt
        return mn, bps

    mn, _ = run(np.zeros((bn, nb), np.float32), False)
    f = mn.argmin(axis=1).astype(np.int64)
    m0 = np.full((bn, nb), np.float32(np.inf), np.float32)
    m0[ar, f] = 0.0
    mn, bps = run(m0, True)
    fin = mn[ar, f]
    chunks = np.empty((bn, STEPS), np.int64)
    xs = f.copy()
    for t in range(STEPS - 1, -1, -1):
        chunks[:, t] = xs & 7
        xs = (bps[t][ar, xs].astype(np.int64) << 10) | (xs >> 3)
    ok = np.isfinite(fin) & (xs == f)
    states = np.empty((bn, STEPS), np.int64)
    s = f.copy()
    for t in range(STEPS):
        s = ((s << 3) | chunks[:, t]) & 0xFFFF
        states[:, t] = s
    ok &= (states[:, -1] & (nb - 1)) == f
    words = px.pack_chunks_np(chunks, KB).view("<u4").reshape(bn, NW)
    return words.astype(np.uint32), states.astype(np.uint16), fin.astype(np.float32), ok


# ================================================================================================================================
# 4096-bucket (12-bit) reduced-state variant -- the design first specified for P25-W4, kept ONLY for the documented comparison
# (`--compare-4096 N`): one survivor (cost, full 16-bit state) per 12-bit bucket, 16-bit pinned end state. NOT the packer.
# ================================================================================================================================
def step_constraint(t, s1):
    """Pass-2 terminal constraint (state_255 == s1): (mask, required) for step t; (0, 0) = free."""
    if s1 is None or t < 250:
        return 0, 0
    if t == 250:
        return 1, (s1 >> 15) & 1
    return 7, (s1 >> (3 * (255 - t))) & 7


def _bucket_pass_py(x, cost, fs, s1, keep_bp):
    bps = [] if keep_bp else None
    for t in range(STEPS):
        xt = x[t]
        e = [(v - xt) * (v - xt) for v in LUT_X]
        cm, cr = step_constraint(t, s1)
        nc = [0.0] * BUCKETS
        nf = [0] * BUCKETS
        bp = bytearray(BUCKETS) if keep_bp else None
        for m in range(512):
            pc = [cost[(k << 9) | m] for k in range(8)]
            pb = [(fs[(k << 9) | m] << 3) & 0xFFFF for k in range(8)]
            base = m << 3
            for sym in range(8):
                bs = pb[0] | sym
                bc = pc[0] + e[bs]
                bk = 0
                for k in range(1, 8):
                    s = pb[k] | sym
                    c = pc[k] + e[s]
                    if c < bc:
                        bc, bs, bk = c, s, k
                if (sym & cm) != cr:
                    bc = INF
                nc[base | sym] = bc
                nf[base | sym] = bs
                if keep_bp:
                    bp[base | sym] = bk
        cost, fs = nc, nf
        if keep_bp:
            bps.append(bp)
    return cost, fs, bps


def bucket4096_viterbi_py(target):
    """ONE tile -> dict(chunks, states, words, s_end1, sqerr, ok): the 4096-bucket variant (comparison only, see the module doc)."""
    x = [sanitize(float(v)) for v in target]
    cost, fs, _ = _bucket_pass_py(x, [0.0] * BUCKETS, list(range(BUCKETS)), None, False)
    bi = min(range(BUCKETS), key=lambda i: (cost[i], i))
    s1 = fs[bi]
    b1 = s1 & (BUCKETS - 1)
    c0 = [INF] * BUCKETS
    f0 = [0] * BUCKETS
    c0[b1], f0[b1] = 0.0, s1
    cost, fs, bps = _bucket_pass_py(x, c0, f0, s1, True)
    ok = cost[b1] < INF and fs[b1] == s1
    chunks = [0] * STEPS
    b = b1
    for t in range(STEPS - 1, -1, -1):
        chunks[t] = b & 7
        b = (bps[t][b] << 9) | (b >> 3)
    ok = ok and b == b1
    states, s = [], s1
    for c in chunks:
        s = ((s << 3) | c) & 0xFFFF
        states.append(s)
    ok = ok and states[-1] == s1
    return {"chunks": chunks, "states": states, "words": px.pack_chunks_to_words(chunks, KB), "s_end1": s1,
            "sqerr": cost[b1], "ok": ok}


def greedy_chunks_py(target):
    """Mock packer (fast, low quality, ALWAYS a valid circular stream): greedy per-step symbol choice."""
    s, chunks = 0, []
    for xt in target:
        xt = sanitize(float(xt))
        best, bsym = INF, 0
        for sym in range(8):
            v = LUT_X[((s << 3) | sym) & 0xFFFF] - xt
            if v * v < best:
                best, bsym = v * v, sym
        chunks.append(bsym)
        s = ((s << 3) | bsym) & 0xFFFF
    return chunks


# ================================================================================================================================
# Packer backends: gpu (libpack_exl3_moe.so via ctypes) | numpy (FP32 twin) | py (pure-Python mirror) | mock (greedy)
# Every backend: pack(targets) -> (words [n][24] u32, states [n][256], sqerr [n]); targets = np.float32 [n, 256] or lists.
# ================================================================================================================================
def default_so_path():
    with open(HIP_SRC, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()[:12]
    return os.path.join(tempfile.gettempdir(), "magneto_pack_exl3_moe", "libpack_exl3_moe-%s.so" % h)


def build_so(so_path, hipcc="hipcc", arch="gfx1201", standalone=False):
    os.makedirs(os.path.dirname(os.path.abspath(so_path)), exist_ok=True)
    cmd = [hipcc, "--offload-arch=" + arch, "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]
    cmd += ["-DPACK_EXL3_MOE_STANDALONE"] if standalone else ["-shared", "-fPIC"]
    cmd += ["-o", so_path, HIP_SRC]
    log("  building: " + " ".join(cmd))
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    except FileNotFoundError:
        raise RuntimeError("hipcc not found (%s): pass --hipcc or a prebuilt --so-path" % hipcc)
    if r.returncode != 0:
        raise RuntimeError("hipcc failed (%d):\n%s" % (r.returncode, r.stdout))
    return so_path


def load_lib(so_path=None, build=False, hipcc="hipcc", arch="gfx1201"):
    so_path = so_path or default_so_path()
    if build or not os.path.isfile(so_path):
        build_so(so_path, hipcc, arch)
    lib = ctypes.CDLL(so_path)
    lib.pexl3_abi_version.restype = ctypes.c_int
    lib.pexl3_device_count.restype = ctypes.c_int
    vp, u64 = ctypes.c_void_p, ctypes.c_uint64
    lib.pexl3_pack_kb3.argtypes = [ctypes.c_int, vp, u64, vp, vp, vp, ctypes.c_char_p, u64]
    lib.pexl3_pack_kb3.restype = ctypes.c_int
    lib.pexl3_selftest.argtypes = [ctypes.c_int, ctypes.c_uint32, u64, vp, ctypes.c_char_p, u64]
    lib.pexl3_selftest.restype = ctypes.c_int
    lib.pexl3_host_pack_kb3.argtypes = [vp, vp, vp, vp]
    lib.pexl3_host_pack_kb3.restype = ctypes.c_int
    lib.pexl3_release.argtypes = [ctypes.c_int]
    if lib.pexl3_abi_version() != ABI_VERSION:
        raise RuntimeError("libpack_exl3_moe ABI %d != %d (rebuild with --build-so)" % (lib.pexl3_abi_version(), ABI_VERSION))
    return lib


class GpuPacker:
    name = "gpu"

    def __init__(self, lib, device):
        assert np is not None, "the GPU packer needs NumPy"
        self.lib, self.device = lib, device

    def pack(self, tg):
        tg = np.ascontiguousarray(tg, dtype=np.float32)
        n = tg.shape[0]
        words = np.empty((n, NW), np.uint32)
        states = np.empty((n, STEPS), np.uint16)
        sqerr = np.empty(n, np.float32)
        err = ctypes.create_string_buffer(1024)
        rc = self.lib.pexl3_pack_kb3(self.device, tg.ctypes.data, n, words.ctypes.data, states.ctypes.data, sqerr.ctypes.data,
                                     err, 1024)
        if rc != 0:
            raise RuntimeError("pexl3_pack_kb3(device %d) = %d: %s" % (self.device, rc, err.value.decode(errors="replace")))
        return words, states, sqerr


class NumpyPacker:
    name = "numpy"

    def __init__(self, batch=32):
        assert np is not None
        self.batch = batch

    def pack(self, tg):
        words, states, sqerr, ok = dp13_viterbi_np(tg, self.batch)
        if not ok.all():
            raise RuntimeError("numpy 13-bit Viterbi: closure failed")
        return words, states, sqerr


class PyPacker:
    name = "py"

    def pack(self, tg):
        res = [dp13_viterbi_py(list(t)) for t in tg]
        if not all(r["ok"] for r in res):
            raise RuntimeError("pure-Python 13-bit Viterbi: closure failed")
        return [r["words"] for r in res], [r["states"] for r in res], [r["sqerr"] for r in res]


class MockPacker:
    """Greedy (NOT tail-biting-optimal, still always a valid circular stream); records the calls for integration tests."""
    name = "mock"

    def __init__(self, tag=0):
        self.tag, self.calls, self.tiles = tag, 0, 0

    def pack(self, tg):
        words, states, sq = [], [], []
        for t in tg:
            x = [sanitize(float(v)) for v in t]
            w = px.pack_chunks_to_words(greedy_chunks_py(x), KB)
            st = px.states_from_words(w, KB)
            words.append(w)
            states.append(st)
            sq.append(math.fsum((LUT_X[s] - v) ** 2 for s, v in zip(st, x)))
        self.calls += 1
        self.tiles += len(words)
        return words, states, sq


def words_to_i16_bytes(words):
    """[n][24] u32 -> the `[.., 48]` little-endian int16 trellis bytes (tile after tile)."""
    if np is not None and isinstance(words, np.ndarray):
        return np.ascontiguousarray(words, dtype="<u4").tobytes()
    return b"".join(struct.pack("<%dI" % NW, *w) for w in words)


# ================================================================================================================================
# Safetensors IO (headers with metadata, streamed copies)
# ================================================================================================================================
DT_SIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1,
           "BOOL": 1, "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E5M2": 1}


class StHeader:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n).decode("utf-8"))
        self.base = 8 + n
        self.metadata = hdr.pop("__metadata__", None)
        self.tensors = hdr

    def nbytes(self, name):
        b, e = self.tensors[name]["data_offsets"]
        return e - b

    def read(self, name):
        info = self.tensors[name]
        b, e = info["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + b)
            data = f.read(e - b)
        if len(data) != e - b:
            raise IOError("short read: %s in %s" % (name, self.path))
        return info["dtype"], list(info["shape"]), data


def write_safetensors(path, entries, metadata=None):
    """entries: [(name, dtype, shape, bytes | (src_path, abs_offset, nbytes))], written in order to `path` (atomic rename)."""
    header = {"__metadata__": metadata if metadata is not None else {"format": "pt"}}
    off = 0
    for name, dt, shape, src in entries:
        n = len(src) if isinstance(src, (bytes, bytearray)) else src[2]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, src in entries:
            if isinstance(src, (bytes, bytearray)):
                f.write(src)
                continue
            sp, so, sn = src
            with open(sp, "rb") as g:
                g.seek(so)
                while sn > 0:
                    chunk = g.read(min(sn, 64 << 20))
                    if not chunk:
                        raise IOError("short read from " + sp)
                    f.write(chunk)
                    sn -= len(chunk)
    os.replace(tmp, path)
    return off


def place_file(src, dst, mode):
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def list_shards(d):
    return sorted(f for f in os.listdir(d) if f.endswith(".safetensors") and os.path.isfile(os.path.join(d, f)))


def name_to_shard(d):
    """tensor name -> (shard file name, StHeader) for every top-level non-side `*.safetensors` (the loader's directory scan)."""
    out, hdrs = {}, {}
    for fn in list_shards(d):
        if SIDE_SHARD.match(fn):
            continue
        h = StHeader(os.path.join(d, fn))
        hdrs[fn] = h
        for t in h.tensors:
            if t in out:
                raise ValueError("duplicate tensor %s in %s and %s" % (t, out[t][0], fn))
            out[t] = (fn, h)
    return out, hdrs


def fp8_index(d):
    """FP8 checkpoint: tensor name -> shard path (index json when present, else a header scan)."""
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx) as f:
            wm = json.load(f)["weight_map"]
        return {k: os.path.join(d, v) for k, v in wm.items()}
    return {k: os.path.join(d, v[0]) for k, v in name_to_shard(d)[0].items()}


def fp8_aliases(name):
    out = [name]
    if name.startswith("model.language_model."):
        out.append("model." + name[len("model.language_model."):])
    elif name.startswith("model."):
        out.append("model.language_model." + name[len("model."):])
    return out


# ================================================================================================================================
# Conversion
# ================================================================================================================================
def parse_int_set(s):
    out = set()
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


class Plan:
    def __init__(self):
        self.layers = {}  # layer prefix -> {"repack": bool, "bases": {base: info}, "down4": bool, "kept_bases": {base: info}}
        self.drop = set()  # source tensor names replaced by the repack
        self.n_repack = 0


MUL24_MULT = 0x00DCD12D
MUL1_MULT = 0x83DCD12D


def _src_default_codebook(src_dir):
    """Checkpoint-wide default codebook of the 4bpw source (mirror of `weights_exl3.cpp` `detect_default_codebook`): 3 when
    `config.json` / `quantization_config.json` names `mul24` / `exl3_int8` (string) or codebook 3, else 2."""
    def names_mul24(q):
        if not isinstance(q, dict):
            return False
        for key in ("codebook", "quant_method"):
            v = q.get(key)
            if isinstance(v, str) and v.strip().lower() in ("mul24", "exl3_int8"):
                return True
            if key == "codebook" and isinstance(v, int) and not isinstance(v, bool) and v == 3:
                return True
        return False

    for fn, root_is_quant in (("config.json", False), ("quantization_config.json", True)):
        p = os.path.join(src_dir, fn)
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as f:
                top = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(top, dict):
            continue
        cands = [top.get("quantization_config"), (top.get("text_config") or {}).get("quantization_config")
                 if isinstance(top.get("text_config"), dict) else None]
        if root_is_quant:
            cands.append(top)
        if any(names_mul24(q) for q in cands):
            return 3
    return 2


def marker_codebook(names, leaves, src_dir):
    """Codebook (3 = `mul24`, 2 = `mul1`) of one EXL3 linear from its marker leaf, like the C++ loader: `.mul24` / `.exl3_int8` -> 3;
    `.mul1` scalar 0x00DCD12D -> 3, 0x83DCD12D -> 2, empty / other value -> the checkpoint default."""
    if "mul24" in leaves or "exl3_int8" in leaves:
        return 3
    t = leaves.get("mul1")
    if t is None:
        return None
    _, _, raw = names[t][1].read(t)
    if len(raw) == 4:
        (v,) = struct.unpack("<I", raw)
        if v == MUL24_MULT:
            return 3
        if v == MUL1_MULT:
            return 2
    return _src_default_codebook(src_dir)


def build_plan(src_exl3, src_fp8, keep_layers, mtp_mode, only_layers=None, keep_down_layers=None):
    names, hdrs = name_to_shard(src_exl3)
    fp8 = fp8_index(src_fp8)
    plan = Plan()
    plan.names, plan.hdrs, plan.fp8 = names, hdrs, fp8
    keep_down_layers = set(keep_down_layers or ())
    groups = {}
    for t in names:
        m = EXPERT_RE.match(t)
        if m:
            groups.setdefault(m.group("layer"), {}).setdefault(m.group("base"), {})[m.group("leaf")] = t
    for layer in sorted(groups, key=lambda s: (s.startswith("mtp"), int(LAYER_NUM_RE.search(s).group(1))
                                               if LAYER_NUM_RE.search(s) else -1, s)):
        lm = LAYER_NUM_RE.search(layer)
        is_mtp = layer.startswith("mtp")
        lid = int(lm.group(1)) if lm else -1
        repack = (mtp_mode == "repack") if is_mtp else (lid not in keep_layers)
        if only_layers is not None and not is_mtp and lid not in only_layers:
            repack = False
        # [P27-C] (3, 3, 4): only gate / up are repacked, every down_proj expert stays verbatim (main-LM layers only)
        down4 = repack and not is_mtp and lid in keep_down_layers
        bases, kept = {}, {}
        for base, leaves in sorted(groups[layer].items()):
            for leaf in ("trellis", "suh", "svh"):
                if leaf not in leaves:
                    raise ValueError("%s: missing .%s in the 4bpw source" % (base, leaf))
            if not any(mk in leaves for mk in MARKERS):
                raise ValueError("%s: no codebook marker (.mul24 / .exl3_int8 / .mul1)" % base)
            dt, shape = names[leaves["trellis"]][1].tensors[leaves["trellis"]]["dtype"], \
                names[leaves["trellis"]][1].tensors[leaves["trellis"]]["shape"]
            if dt != "I16" or len(shape) != 3 or shape[2] % 16 != 0:
                raise ValueError("%s.trellis: expected I16 [K/16, N/16, 16 k_bits], got %s %s" % (base, dt, shape))
            k, n = shape[0] * 16, shape[1] * 16
            info = {"K": k, "N": n, "leaves": leaves, "src_kb": shape[2] // 16}
            em = EXPERT_BASE_RE.match(base)
            if down4 and em is not None and em.group("proj") == "down_proj":
                if info["src_kb"] != 4:
                    raise ValueError("%s: --keep-down-4bpw-layers needs a KB = 4 source down_proj (got KB = %d)" %
                                     (base, info["src_kb"]))
                if marker_codebook(names, leaves, src_exl3) != 3:
                    raise ValueError("%s: --keep-down-4bpw-layers needs a mul24 (EXL3-INT8) source down_proj (the runtime "
                                     "rejects a non-mul24 (3, 3, 4) layer)" % base)
                kept[base] = info
                continue
            if repack:
                wname = sname = None
                for cand in fp8_aliases(base):
                    if cand + ".weight" in fp8 and cand + ".weight_scale_inv" in fp8:
                        wname, sname = cand + ".weight", cand + ".weight_scale_inv"
                        break
                if wname is None:
                    raise ValueError("%s: no FP8 %s.weight / .weight_scale_inv in %s" % (base, base, src_fp8))
                info["fp8_w"], info["fp8_s"] = wname, sname
                plan.drop.update(leaves[leaf] for leaf in ("trellis", "suh", "svh"))
                plan.n_repack += 1
            bases[base] = info
        # one-to-one: every FP8 expert weight of a repacked layer maps to an EXL3 base ([P27-C] the verbatim down_proj of a
        # --keep-down-4bpw-layers layer has no FP8 counterpart in the plan)
        if repack:
            fp8_layer = set()
            for cand in fp8_aliases(layer):
                pre = cand + ".mlp.experts."
                fp8_layer |= {k[:-len(".weight")] for k in fp8 if k.startswith(pre) and k.endswith("_proj.weight")}
            if down4:
                fp8_layer = {k for k in fp8_layer if not k.endswith(".down_proj")}
            mapped = {b["fp8_w"][:-len(".weight")] for b in bases.values()}
            if fp8_layer and fp8_layer != mapped:
                raise ValueError("%s: FP8 / EXL3 routed experts are not one-to-one (%d FP8, %d EXL3)" %
                                 (layer, len(fp8_layer), len(mapped)))
        plan.layers[layer] = {"repack": repack, "bases": bases, "mtp": is_mtp, "id": lid, "down4": down4, "kept_bases": kept}
    return plan


_FP8_HDR_CACHE = {}
_FP8_HDR_LOCK = threading.Lock()


def _fp8_header(path):
    with _FP8_HDR_LOCK:
        h = _FP8_HDR_CACHE.get(path)
        if h is None:
            h = _FP8_HDR_CACHE[path] = StHeader(path)
        return h


def load_fp8_matrix(plan, info):
    """One FP8 expert weight -> FP64 HF [N, K] (NumPy array, or list rows without NumPy)."""
    hw = _fp8_header(plan.fp8[info["fp8_w"]])
    hs = _fp8_header(plan.fp8[info["fp8_s"]])
    dt, shape, raw = hw.read(info["fp8_w"])
    sdt, sshape, sraw = hs.read(info["fp8_s"])
    n, k = info["N"], info["K"]
    if dt not in FP8_DTYPES or shape != [n, k]:
        raise ValueError("%s: expected F8_E4M3 [%d, %d], got %s %s" % (info["fp8_w"], n, k, dt, shape))
    if sdt != "F32" or sshape != [(n + 127) // 128, (k + 127) // 128]:
        raise ValueError("%s: expected F32 [%d, %d], got %s %s" % (info["fp8_s"], (n + 127) // 128, (k + 127) // 128, sdt, sshape))
    scale = struct.unpack("<%df" % (sshape[0] * sshape[1]), sraw)
    rows = [list(scale[i * sshape[1]:(i + 1) * sshape[1]]) for i in range(sshape[0])]
    if np is not None:
        return fp8_dequant_np(raw, rows, n, k)
    return fp8_dequant_py(raw, rows, n, k)


def prepare_matrix(plan, base, info, seed, gain):
    """FP8 -> (suh, svh, targets [tiles][256] in state order, ||targets||^2)."""
    w = load_fp8_matrix(plan, info)
    if np is not None:
        suh, svh, w_t = transform_np(w, base, seed, gain)
        tg = gather_tiles_np(w_t).astype(np.float32)
        return list(suh), list(svh), tg, float(np.sum(tg.astype(np.float64) ** 2))
    suh, svh, w_t = transform_py(w, base, seed, gain)
    tg = gather_tiles_py(w_t)
    return suh, svh, tg, math.fsum(v * v for t in tg for v in t)


def make_packers(args, lib=None):
    devs = [int(d) for d in str(args.devices).split(",") if d.strip() != ""] or [0]
    if args.packer == "gpu":
        lib = lib or load_lib(args.so_path, args.build_so, args.hipcc, args.offload_arch)
        n = lib.pexl3_device_count()
        for d in devs:
            if d >= n:
                raise RuntimeError("device %d not present (%d HIP devices)" % (d, n))
        return [GpuPacker(lib, d) for d in devs]
    if args.packer == "numpy":
        return [NumpyPacker() for _ in devs]
    if args.packer == "py":
        return [PyPacker() for _ in devs]
    return [MockPacker(d) for d in devs]


def had_rows_f32(m):
    """Fast float32 block-128 Hadamard along axis 0 (K) of a [K, N] matrix."""
    k, n = m.shape
    a = np.asarray(m, dtype=np.float32)
    return np.matmul(_H128_F32, a.reshape(k // 128, 128, n)).reshape(k, n)


def had_cols_f32(m):
    """Fast float32 block-128 Hadamard along axis 1 (N) of a [K, N] matrix."""
    k, n = m.shape
    a = np.asarray(m, dtype=np.float32)
    return (a.reshape(k, n // 128, 128) @ _H128_F32).reshape(k, n)


def had_mat_sym_np(m):
    """Apply symmetric block-128 Hadamard along BOTH axes of a square matrix [K, K] and symmetrize."""
    ht = px.had_cols(px.had_rows(np.asarray(m, dtype=np.float64)))
    return 0.5 * (ht + ht.T)


def had_mat_sym_f32(m_f32):
    """Fast float32 symmetric block-128 Hadamard along BOTH axes of [K, K] and symmetrize."""
    ht = had_cols_f32(had_rows_f32(m_f32))
    return 0.5 * (ht + ht.T)


def load_hessian_bin(path, rare_expert_min=256):
    """Load Q4HS v1 file dumped by `magneto-bench calib-hessian` -> normalized H_in and smoothed H_down[E]."""
    if np is None:
        raise RuntimeError("load_hessian_bin requires NumPy")
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"Q4HS":
            raise ValueError("%s: bad magic %r (expected b'Q4HS')" % (path, magic))
        ver, layer, hidden, num_experts, inter = struct.unpack("<5I", f.read(20))
        if ver != 1:
            raise ValueError("%s: unsupported Q4HS version %d" % (path, ver))
        (total_tokens,) = struct.unpack("<Q", f.read(8))
        counts = np.frombuffer(f.read(num_experts * 8), dtype="<u8").astype(np.float64).copy()
        h_in_raw = np.frombuffer(f.read(hidden * hidden * 4), dtype="<f4").reshape(hidden, hidden).astype(np.float64)
        h_down_raw = np.frombuffer(f.read(num_experts * inter * inter * 4), dtype="<f4").reshape(
            num_experts, inter, inter).astype(np.float64)
    if not (np.isfinite(h_in_raw).all() and np.isfinite(h_down_raw).all()):
        raise ValueError("%s: non-finite entries in Q4HS Hessian" % path)

    h_in = h_in_raw / max(float(total_tokens), 1.0)
    h_in = 0.5 * (h_in + h_in.T)

    tot_exp_toks = float(np.sum(counts))
    h_down_mean = np.sum(h_down_raw, axis=0) / max(tot_exp_toks, 1.0)
    h_down_mean = 0.5 * (h_down_mean + h_down_mean.T)

    h_down = np.empty_like(h_down_raw)
    rmin = max(float(rare_expert_min), 1.0)
    for e in range(num_experts):
        c = float(counts[e])
        if c <= 0.0:
            he = h_down_mean.copy()
        elif c < float(rare_expert_min):
            alpha = c / rmin
            he = alpha * (h_down_raw[e] / c) + (1.0 - alpha) * h_down_mean
        else:
            he = h_down_raw[e] / c
        h_down[e] = 0.5 * (he + he.T)

    return {"layer": layer, "hidden": hidden, "num_experts": num_experts, "inter": inter,
            "total_tokens": int(total_tokens), "counts": counts.astype(np.uint64),
            "H_in": h_in, "H_down": h_down, "H_down_mean": h_down_mean}


def sinkhorn_suh_svh_np(w_eff, name, seed=0, gain=1.0, iters=5):
    """Sinkhorn row/col equilibration + deterministic +-1 signs on BOTH suh & svh, F16-rounded."""
    k, n = w_eff.shape
    a = np.asarray(w_eff, dtype=np.float64).copy()
    du = np.ones(k, dtype=np.float64)
    dv = np.ones(n, dtype=np.float64)
    for _ in range(iters):
        r = np.sqrt(np.mean(a * a, axis=1))
        r = np.where(np.isfinite(r) & (r > 1e-8), r, 1.0)
        a /= r[:, None]
        du *= r
        c = np.sqrt(np.mean(a * a, axis=0))
        c = np.where(np.isfinite(c) & (c > 1e-8), c, 1.0)
        a /= c[None, :]
        dv *= c
    rms_a = float(np.sqrt(np.mean(a * a)))
    if not math.isfinite(rms_a) or rms_a <= 1e-12:
        rms_a = px.SIGMA_CB
    dv *= (rms_a / px.SIGMA_CB) * gain

    su = np.array(suh_signs(k, tensor_seed(name + ".suh", seed)), dtype=np.float64) * du
    sv = np.array(suh_signs(n, tensor_seed(name + ".svh", seed)), dtype=np.float64) * dv

    def to_f16_safe(v):
        v = np.where(np.isfinite(v) & (np.abs(v) > 1e-7), v, 1.0)
        v = np.clip(v, -65504.0, 65504.0).astype(np.float16).astype(np.float64)
        v = np.where(v == 0.0, 1.0, v)
        return v

    return to_f16_safe(su), to_f16_safe(sv)


def compute_suh_svh_np(plan, base, info, w_hf, mode, seed, scale_gain):
    """HF [N, K] -> (suh [K], svh [N], W_t [K, N], W_eff [K, N]) in FP64 with F16-representable scales."""
    w_eff = np.asarray(w_hf, dtype=np.float64).T
    k, n = w_eff.shape
    if mode == "legacy":
        suh, svh, w_t = transform_np(w_hf, base, seed, scale_gain)
        return suh, svh, w_t, w_eff
    if mode == "from-4bpw":
        _, _, r_suh = plan.names[info["leaves"]["suh"]][1].read(info["leaves"]["suh"])
        _, _, r_svh = plan.names[info["leaves"]["svh"]][1].read(info["leaves"]["svh"])
        suh = np.frombuffer(r_suh, dtype=np.float16).astype(np.float64).copy()
        svh = np.frombuffer(r_svh, dtype=np.float16).astype(np.float64).copy()
        if scale_gain != 1.0:
            svh = np.clip(svh * float(scale_gain), -65504.0, 65504.0).astype(np.float16).astype(np.float64)
        suh = np.where(np.isfinite(suh) & (suh != 0.0), suh, 1.0)
        svh = np.where(np.isfinite(svh) & (svh != 0.0), svh, 1.0)
    elif mode == "fresh-equil":
        suh, svh = sinkhorn_suh_svh_np(w_eff, base, seed, scale_gain)
    else:
        raise ValueError("unknown --suh-svh-mode: " + str(mode))
    w_norm = (w_eff / svh[None, :]) / suh[:, None]
    w_t = px.had_cols(px.had_rows(w_norm))
    return suh, svh, w_t, w_eff


def cholesky_block16_U(h_tilde, damp=0.01):
    """Damped Cholesky -> strict upper-triangular block-16 feedback matrix U (float32 [K, K]).
    Uses float32 BLAS when `h_tilde` is float32 with automatic float64 fallback on LinAlgError."""
    k = h_tilde.shape[0]
    kt = k // 16
    mean_diag = max(float(np.mean(np.diag(h_tilde))), 1e-12)
    use_f32 = (h_tilde.dtype == np.float32)
    l_chol = None
    if use_f32:
        idx = np.arange(k)
        for attempt in range(9):
            d = np.float32(float(damp) * (2.0 ** attempt) * mean_diag)
            ht_reg = h_tilde.copy()
            ht_reg[idx, idx] += d
            try:
                l_chol = np.linalg.cholesky(ht_reg)
                break
            except np.linalg.LinAlgError:
                continue
    if l_chol is None:
        h64 = np.asarray(h_tilde, dtype=np.float64)
        eye = np.eye(k, dtype=np.float64)
        for attempt in range(9):
            d = float(damp) * (2.0 ** attempt) * mean_diag
            try:
                l_chol = np.linalg.cholesky(h64 + d * eye)
                break
            except np.linalg.LinAlgError:
                continue
    if l_chol is None:
        raise np.linalg.LinAlgError("cholesky_block16_U failed even after 256x damp escalation")
    u_f32 = np.zeros((k, k), dtype=np.float32)
    for b in range(kt - 1):
        r0, r1 = 16 * b, 16 * (b + 1)
        l_bb_t = l_chol[r0:r1, r0:r1].T
        rhs = l_chol[r1:, r0:r1].T
        u_f32[r0:r1, r1:] = np.linalg.solve(l_bb_t, rhs).astype(np.float32, copy=False)
    return u_f32


def refine_svh_and_loss_f32(w_eff_f32, w_t_hat_f32, suh_f32, svh_f64, h_mat_f32, do_refine=True, compute_h_loss=True):
    """Vectorized float32 BLAS svh refinement + optional fused Hessian loss.
    When `compute_h_loss=False`, skips `H @ w_eff` while producing bit-identical `svh_new`."""
    _, n = w_eff_f32.shape
    y_raw = suh_f32[:, None] * had_rows_f32(had_cols_f32(w_t_hat_f32))
    if compute_h_loss:
        hw = h_mat_f32 @ np.concatenate([y_raw, w_eff_f32], axis=1)
        hy = hw[:, :n]
        hwe = hw[:, n:]
        ref_col = np.sum(hwe * w_eff_f32, axis=0, dtype=np.float64)
    else:
        hy = h_mat_f32 @ y_raw
        ref_col = None
    den = np.sum(hy * y_raw, axis=0, dtype=np.float64)
    num = np.sum(hy * w_eff_f32, axis=0, dtype=np.float64)
    svh_new = np.asarray(svh_f64, dtype=np.float64).copy()
    if do_refine:
        abs_old = np.maximum(np.abs(svh_new), 1e-7)
        sgn = np.where(svh_new < 0.0, -1.0, 1.0)
        valid = np.isfinite(den) & (den > 1e-30) & np.isfinite(num)
        safe_den = np.where(valid, den, 1.0)
        s_cand = np.where(valid, num / safe_den, 0.0)
        mag = np.clip(np.abs(s_cand), 0.5 * abs_old, 2.0 * abs_old)
        same_sgn = (s_cand * sgn) > 0.0
        s_raw = np.where(same_sgn, np.copysign(mag, s_cand), svh_new)
        s_try = np.clip(s_raw, -65504.0, 65504.0).astype(np.float16).astype(np.float64)
        ok_try = valid & (s_cand != 0.0) & np.isfinite(s_try) & (s_try != 0.0) & (s_try != svh_new)
        q_old = svh_new * svh_new * den - 2.0 * svh_new * num
        q_new = s_try * s_try * den - 2.0 * s_try * num
        svh_new = np.where(ok_try & (q_new < q_old), s_try, svh_new)
    if not compute_h_loss:
        return svh_new, None, None
    h_err = float(np.sum(np.maximum(svh_new * svh_new * den - 2.0 * svh_new * num + ref_col, 0.0)))
    h_ref = float(np.sum(ref_col))
    return svh_new, h_err, h_ref


def refine_svh_columns_np(w_eff, w_t_hat, suh, svh, h_mat):
    """Closed-form per-column F16 refinement of svh minimizing tr((W_hat - W_eff)^T H (W_hat - W_eff))."""
    svh_new, _, _ = refine_svh_and_loss_f32(
        np.asarray(w_eff, dtype=np.float32),
        np.asarray(w_t_hat, dtype=np.float32),
        np.asarray(suh, dtype=np.float32),
        svh,
        np.asarray(h_mat, dtype=np.float32),
        do_refine=True,
    )
    return svh_new


def pack_layer_ldlq(plan, layer, packers, args):
    """Pipelined 3-stage calibrated Block-16 LDLQ + F16 svh refinement overlapping CPU prep/post with dual GPUs."""
    lid = plan.layers[layer]["id"]
    h_path = os.path.join(args.hessian_dir, "hessian_L%02d.bin" % lid)
    if not os.path.isfile(h_path):
        raise FileNotFoundError("missing Hessian file %s for layer %s" % (h_path, layer))
    hess = load_hessian_bin(h_path, args.rare_expert_min)
    h_in_f32 = hess["H_in"].astype(np.float32)
    h_down_f32 = hess["H_down"].astype(np.float32)

    bases = sorted(plan.layers[layer]["bases"].items())
    # Group by (proj, K, N) so every GPU batch shares uniform [16, N] tile geometry across blocks b = KT-1..0
    grouped = []
    gu = [(b, info) for b, info in bases if info["K"] >= info["N"]]
    dn = [(b, info) for b, info in bases if info["K"] < info["N"]]
    gu_chunk = 128
    dn_chunk = 128
    for grp, csz in ((gu, gu_chunk), (dn, dn_chunk)):
        for off in range(0, len(grp), csz):
            grouped.append(grp[off:off + csz])

    sk_arr = np.array(px.STATE_K, dtype=np.int64)
    sn_arr = np.array(px.STATE_N, dtype=np.int64)
    lut_f32 = np.asarray(LUT_X, dtype=np.float32)

    prep_q = queue.Queue(maxsize=1)
    post_q = queue.Queue(maxsize=2)
    abort_ev = threading.Event()
    _ABORT = object()
    results, errors, lock = {}, [], threading.Lock()

    def fail(msg):
        with lock:
            errors.append(msg)
        abort_ev.set()

    def q_put(q, item):
        while not abort_ev.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def q_get(q):
        while not abort_ev.is_set():
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                pass
        return _ABORT

    nw_prep = max(1, int(args.ldlq_workers))
    nw_post = max(4, nw_prep - 2)
    nw_gpu_prop = 4
    do_ref = bool(args.svh_refine)
    want_h_loss = bool(getattr(args, "log_h_loss", 1))

    def prep_stage():
        try:
            with ThreadPoolExecutor(max_workers=nw_prep) as ex:
                for chunk in grouped:
                    if abort_ev.is_set():
                        return
                    k0, n0 = chunk[0][1]["K"], chunk[0][1]["N"]

                    def prep_one(item):
                        base, info = item
                        if info["K"] != k0 or info["N"] != n0:
                            raise ValueError("mixed shape inside chunk: %s" % base)
                        em = EXPERT_BASE_RE.match(base)
                        if em is None:
                            raise ValueError("unrecognized expert base name: " + base)
                        eid = int(em.group("e"))
                        proj = em.group("proj")
                        h_f32 = h_down_f32[eid] if proj == "down_proj" else h_in_f32
                        w_hf = load_fp8_matrix(plan, info)
                        suh, svh, w_t, w_eff = compute_suh_svh_np(
                            plan, base, info, w_hf, args.suh_svh_mode, args.seed, args.scale_gain)
                        suh_f32 = np.asarray(suh, dtype=np.float32)
                        h_tilde = had_mat_sym_f32((suh_f32[:, None] * h_f32) * suh_f32[None, :])
                        u_f32 = cholesky_block16_U(h_tilde, args.ldlq_damp)
                        return (base, info, w_eff.astype(np.float32), suh, suh_f32, svh,
                                w_t.astype(np.float32), h_f32, u_f32)

                    prepped = list(ex.map(prep_one, chunk))
                    w_orig = np.stack([p[6] for p in prepped], axis=0)
                    meta = [(p[0], p[1], p[2], p[3], p[4], p[5], p[7]) for p in prepped]
                    u_list = [p[8] for p in prepped]
                    del prepped
                    if not q_put(prep_q, (k0, n0, meta, w_orig, u_list)):
                        return
            for _ in packers:
                if not q_put(prep_q, None):
                    return
        except Exception as exc:  # noqa: BLE001
            fail("prep stage: %s" % exc)

    def gpu_worker(pk):
        try:
            with ThreadPoolExecutor(max_workers=nw_gpu_prop) as ex_prop:
                while True:
                    pkt = q_get(prep_q)
                    if pkt is _ABORT or pkt is None:
                        return
                    k0, n0, meta, w_orig, u_list = pkt
                    m = len(meta)
                    kt, nt = k0 // 16, n0 // 16
                    w_cur = w_orig.copy()
                    w_t_hat = np.empty_like(w_orig)
                    words_out = np.empty((m, kt, nt, NW), dtype=np.uint32)
                    states_out = np.empty((m, kt, nt, STEPS), dtype=np.uint16)

                    step_span = max(1, (m + nw_gpu_prop - 1) // nw_gpu_prop)
                    spans = [(s, min(m, s + step_span)) for s in range(0, m, step_span)]

                    for b in range(kt - 1, -1, -1):
                        if abort_ev.is_set():
                            return
                        r0, r1 = 16 * b, 16 * (b + 1)
                        blk_4d = w_cur[:, r0:r1, :].reshape(m, 16, nt, 16).transpose(0, 2, 1, 3)
                        tg_b = np.ascontiguousarray(blk_4d[:, :, sk_arr, sn_arr]).reshape(m * nt, STEPS)
                        wb, sb, _ = pk.pack(tg_b)
                        words_out[:, b, :, :] = wb.reshape(m, nt, NW)
                        sb_3d = sb.reshape(m, nt, STEPS)
                        states_out[:, b, :, :] = sb_3d

                        blk_hat_4d = np.empty((m, nt, 16, 16), dtype=np.float32)
                        blk_hat_4d[:, :, sk_arr, sn_arr] = lut_f32[sb_3d]
                        blk_hat = blk_hat_4d.transpose(0, 2, 1, 3).reshape(m, 16, n0)
                        w_t_hat[:, r0:r1, :] = blk_hat

                        if b > 0:
                            e_blk = w_orig[:, r0:r1, :] - blk_hat

                            def prop_span(sp):
                                a0, a1 = sp
                                for idx in range(a0, a1):
                                    w_cur[idx, :r0, :] += u_list[idx][:r0, r0:r1] @ e_blk[idx]

                            if len(spans) == 1:
                                prop_span(spans[0])
                            else:
                                list(ex_prop.map(prop_span, spans))

                    del u_list, w_cur
                    if not q_put(post_q, (meta, w_orig, w_t_hat, words_out, states_out)):
                        return
        except Exception as exc:  # noqa: BLE001
            fail("%s LDLQ packer: %s" % (pk.name, exc))

    def post_stage():
        try:
            with ThreadPoolExecutor(max_workers=nw_post) as ex_post:
                while True:
                    pkt = q_get(post_q)
                    if pkt is _ABORT or pkt is None:
                        return
                    meta, w_orig, w_t_hat, words_out, states_out = pkt
                    m = len(meta)

                    def post_one(idx):
                        base, info, w_eff_f32, suh, suh_f32, svh, h_f32 = meta[idx]
                        svh_new, h_err, h_ref = refine_svh_and_loss_f32(
                            w_eff_f32, w_t_hat[idx], suh_f32, svh, h_f32,
                            do_refine=do_ref, compute_h_loss=want_h_loss)
                        diff_t = w_t_hat[idx] - w_orig[idx]
                        sq_t = float(np.sum(diff_t * diff_t, dtype=np.float64))
                        nrm_t = float(np.sum(w_orig[idx] * w_orig[idx], dtype=np.float64))
                        rec = {
                            "words": words_out[idx].reshape(-1, NW),
                            "states": states_out[idx].reshape(-1, STEPS),
                            "sqerr": sq_t, "nrm": nrm_t,
                            "suh": list(suh), "svh": list(svh_new),
                            "K": info["K"], "N": info["N"],
                        }
                        if h_err is not None and h_ref is not None:
                            rec["h_err"] = h_err
                            rec["h_ref"] = h_ref
                        return (base, rec)

                    chunk_res = list(ex_post.map(post_one, range(m)))
                    with lock:
                        for base, rec in chunk_res:
                            results[base] = rec
        except Exception as exc:  # noqa: BLE001
            fail("post stage: %s" % exc)

    prep_th = threading.Thread(target=prep_stage, daemon=True)
    gpu_ths = [threading.Thread(target=gpu_worker, args=(pk,), daemon=True) for pk in packers]
    post_th = threading.Thread(target=post_stage, daemon=True)
    prep_th.start()
    for th in gpu_ths:
        th.start()
    post_th.start()

    prep_th.join()
    for th in gpu_ths:
        th.join()
    if not abort_ev.is_set():
        q_put(post_q, None)
    post_th.join()

    if errors:
        raise RuntimeError("layer %s failed:\n  %s" % (layer, "\n  ".join(errors[:8])))
    if len(results) != len(plan.layers[layer]["bases"]):
        raise RuntimeError("layer %s: %d / %d matrices packed" % (layer, len(results), len(plan.layers[layer]["bases"])))
    return results


def pack_layer(plan, layer, packers, args):
    """Repacks every routed expert of `layer` across the packers (one worker thread each). Returns {base: result} + stats."""
    if getattr(args, "hessian_dir", None):
        return pack_layer_ldlq(plan, layer, packers, args)
    eval_h = None
    eval_h_dir = getattr(args, "eval_hessian_dir", None)
    if eval_h_dir:
        lid = plan.layers[layer]["id"]
        hp = os.path.join(eval_h_dir, "hessian_L%02d.bin" % lid)
        if os.path.isfile(hp):
            eval_h = load_hessian_bin(hp, getattr(args, "rare_expert_min", 256))
    eval_h_in_f32 = eval_h["H_in"].astype(np.float32) if eval_h is not None else None
    eval_h_dn_f32 = eval_h["H_down"].astype(np.float32) if eval_h is not None else None
    sk_e = np.array(px.STATE_K, dtype=np.int64) if eval_h is not None else None
    sn_e = np.array(px.STATE_N, dtype=np.int64) if eval_h is not None else None
    lut_e32 = np.asarray(LUT_X, dtype=np.float32) if eval_h is not None else None
    mode = getattr(args, "suh_svh_mode", "legacy")
    gain = getattr(args, "scale_gain", args.svh_gain)
    jobs = queue.Queue()
    for base, info in plan.layers[layer]["bases"].items():
        jobs.put((base, info))
    results, errors, lock = {}, [], threading.Lock()

    def worker(pk):
        while True:
            batch, tiles = [], 0
            while tiles < args.batch_tiles:
                try:
                    base, info = jobs.get_nowait()
                except queue.Empty:
                    break
                try:
                    if mode == "legacy" and eval_h is None:
                        suh, svh, tg, nrm = prepare_matrix(plan, base, info, args.seed, gain)
                        w_eff = h_mat = None
                    else:
                        w_hf = load_fp8_matrix(plan, info)
                        suh_a, svh_a, w_t, w_eff = compute_suh_svh_np(plan, base, info, w_hf, mode, args.seed, gain)
                        suh, svh = list(suh_a), list(svh_a)
                        tg = gather_tiles_np(w_t).astype(np.float32)
                        nrm = float(np.sum(tg.astype(np.float64) ** 2))
                        if eval_h is not None:
                            em = EXPERT_BASE_RE.match(base)
                            if em is None:
                                raise ValueError("unrecognized expert base name: " + base)
                            eid = int(em.group("e"))
                            h_mat = eval_h_dn_f32[eid] if em.group("proj") == "down_proj" else eval_h_in_f32
                        else:
                            h_mat = None
                except Exception as exc:  # noqa: BLE001 -- reported below, aborts the conversion
                    with lock:
                        errors.append("%s: %s" % (base, exc))
                    return
                batch.append((base, info, suh, svh, tg, nrm, w_eff, h_mat))
                tiles += len(tg)
            if not batch:
                return
            try:
                if np is not None and isinstance(batch[0][4], np.ndarray):
                    words, states, sq = pk.pack(np.concatenate([b[4] for b in batch]))
                else:
                    words, states, sq = pk.pack([t for b in batch for t in b[4]])
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors.append("%s packer: %s" % (pk.name, exc))
                return
            o = 0
            eval_jobs = []
            for base, info, suh, svh, tg, nrm, w_eff, h_mat in batch:
                n = len(tg)
                r = {"words": words[o:o + n], "states": states[o:o + n], "sqerr": float(sum(float(v) for v in sq[o:o + n])),
                     "nrm": nrm, "suh": suh, "svh": svh, "K": info["K"], "N": info["N"]}
                if eval_h is not None and w_eff is not None and h_mat is not None:
                    eval_jobs.append((r, r["states"], info["K"], info["N"], suh, svh, w_eff, h_mat))
                o += n
                with lock:
                    results[base] = r
            if eval_jobs:
                def run_eval(ej):
                    r, st_raw, k, n_c, suh_l, svh_l, we, hm = ej
                    st_arr = np.asarray(st_raw, dtype=np.int64)
                    kt, nt = k // 16, n_c // 16
                    wt_4d = np.empty((kt, nt, 16, 16), dtype=np.float32)
                    wt_4d[:, :, sk_e, sn_e] = lut_e32[st_arr.reshape(kt, nt, STEPS)]
                    w_th = wt_4d.transpose(0, 2, 1, 3).reshape(k, n_c)
                    _, he, hr = refine_svh_and_loss_f32(
                        we.astype(np.float32), w_th, np.asarray(suh_l, dtype=np.float32), svh_l, hm, do_refine=False)
                    r["h_err"] = he
                    r["h_ref"] = hr

                with ThreadPoolExecutor(max_workers=max(1, int(args.ldlq_workers))) as ex_ev:
                    list(ex_ev.map(run_eval, eval_jobs))

    ths = [threading.Thread(target=worker, args=(pk,), daemon=True) for pk in packers]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    if errors:
        raise RuntimeError("layer %s failed:\n  %s" % (layer, "\n  ".join(errors[:8])))
    if len(results) != len(plan.layers[layer]["bases"]):
        raise RuntimeError("layer %s: %d / %d matrices packed" % (layer, len(results), len(plan.layers[layer]["bases"])))
    return results


def layer_tag(layer):
    m = LAYER_NUM_RE.search(layer)
    pre = "mtp" if layer.startswith("mtp") else "L"
    return "%s%03d" % (pre, int(m.group(1))) if m else re.sub(r"[^A-Za-z0-9]+", "_", layer)


def update_quant_json(obj, plan, bits_avg):
    """Adds the 3bpw MoE facts to one `quantization_config` object (no `codebook` key is added or changed)."""
    if not isinstance(obj, dict):
        return
    obj["magneto_moe_bits"] = KB
    obj["magneto_moe_bits_layers"] = sorted(L for L, v in plan.layers.items() if v["repack"])
    down4 = sorted(L for L, v in plan.layers.items() if v.get("down4"))
    if down4:  # [P27-C] (3, 3, 4) layers: down_proj kept 4bpw (key absent without --keep-down-4bpw-layers)
        obj["magneto_moe_down4_layers"] = down4
    if bits_avg is not None and "bits" in obj:
        obj["bits"] = round(bits_avg, 4)
    ts = obj.get("tensor_storage")
    if isinstance(ts, dict):
        for L, v in plan.layers.items():
            if not v["repack"]:
                continue
            for base in v["bases"]:
                ent = ts.get(base)
                if isinstance(ent, dict) and "bits_per_weight" in ent:
                    ent["bits_per_weight"] = KB


def convert(args, packers=None):
    t_start = time.time()
    src, out = os.path.abspath(args.src_exl3_4bpw), os.path.abspath(args.out_dir)
    if src == out:
        raise ValueError("--out-dir must differ from --src-exl3-4bpw")
    if os.path.isdir(out) and os.listdir(out) and not (args.overwrite or getattr(args, "resume", False)):
        raise ValueError("--out-dir %s is not empty (pass --overwrite or --resume)" % out)
    plan = build_plan(src, args.src_fp8, parse_int_set(args.keep_4bpw_layers), args.mtp,
                      parse_int_set(args.layers) if args.layers else None,
                      parse_int_set(getattr(args, "keep_down_4bpw_layers", "") or ""))
    rep = [L for L, v in plan.layers.items() if v["repack"]]
    down4 = [L for L in rep if plan.layers[L].get("down4")]
    log("plan: %d routed-expert layers, %d repacked to KB=3 (%d matrices), %d kept 4bpw: %s" %
        (len(plan.layers), len(rep), plan.n_repack, len(plan.layers) - len(rep),
         ",".join(layer_tag(L) for L, v in plan.layers.items() if not v["repack"]) or "-"))
    if down4:
        log("plan: %d layers (3, 3, 4) (down_proj kept 4bpw verbatim, %d matrices): %s" %
            (len(down4), sum(len(plan.layers[L]["kept_bases"]) for L in down4), ",".join(layer_tag(L) for L in down4)))
    if args.plan_only:
        return {"plan": plan}
    if packers is None:
        packers = make_packers(args)
    os.makedirs(out, exist_ok=True)

    # 1) everything that is not a top-level shard / index / config: verbatim (tokenizer, side shards, optional/, metadata ...)
    for fn in os.listdir(src):
        sp, dp = os.path.join(src, fn), os.path.join(out, fn)
        if fn in ("model.safetensors.index.json", "config.json", "quantization_config.json"):
            continue
        if fn.endswith(".safetensors") and os.path.isfile(sp) and not SIDE_SHARD.match(fn):
            continue
        if os.path.lexists(dp):
            if os.path.isdir(dp) and not os.path.islink(dp):
                shutil.rmtree(dp)
            else:
                os.remove(dp)
        if os.path.isdir(sp):
            shutil.copytree(sp, dp, symlinks=True, copy_function=lambda a, b: place_file(a, b, args.link_mode))
        else:
            place_file(sp, dp, args.link_mode)

    # 2) source shards: verbatim when untouched, else filtered (replaced expert trellis / suh / svh dropped)
    weight_map = {}
    for fn, h in sorted(plan.hdrs.items()):
        dp = os.path.join(out, fn)
        if os.path.lexists(dp):
            os.remove(dp)
        dropped = [t for t in h.tensors if t in plan.drop]
        if not dropped:
            place_file(h.path, dp, args.link_mode)
        else:
            keep = sorted((t for t in h.tensors if t not in plan.drop), key=lambda t: h.tensors[t]["data_offsets"][0])
            write_safetensors(dp, [(t, h.tensors[t]["dtype"], h.tensors[t]["shape"],
                                    (h.path, h.base + h.tensors[t]["data_offsets"][0], h.nbytes(t))) for t in keep],
                              h.metadata)
            log("  %s: %d tensors kept, %d replaced" % (fn, len(keep), len(dropped)))
        for t in h.tensors:
            if t not in plan.drop:
                weight_map[t] = fn

    # 3) repacked layers, one at a time (bounded host RAM)
    stats = {}
    for L in rep:
        fn = "model-moe3-%s.safetensors" % layer_tag(L)
        out_shard_path = os.path.join(out, fn)
        if getattr(args, "resume", False) and os.path.isfile(out_shard_path):
            h_ex = StHeader(out_shard_path)
            want_names = {b + leaf for b in plan.layers[L]["bases"] for leaf in (".trellis", ".suh", ".svh")}
            if set(h_ex.tensors.keys()) == want_names:
                ok_shapes = True
                for b, binfo in plan.layers[L]["bases"].items():
                    tinfo = h_ex.tensors.get(b + ".trellis")
                    if not tinfo or tinfo["dtype"] != "I16" or tinfo["shape"] != [
                        binfo["K"] // 16, binfo["N"] // 16, I16_PER_TILE
                    ]:
                        ok_shapes = False
                        break
                if ok_shapes:
                    for tname in h_ex.tensors:
                        weight_map[tname] = fn
                    stats[L] = {"matrices": len(plan.layers[L]["bases"]), "resumed": True, "shard": fn}
                    log("  %s: resumed verbatim (%d tensors) -> %s" % (layer_tag(L), len(h_ex.tensors), fn))
                    continue
        t0 = time.time()
        res = pack_layer(plan, L, packers, args)
        entries, sq, nrm, h_err, h_ref, tiles = [], 0.0, 0.0, 0.0, 0.0, 0
        for base in sorted(res):
            r = res[base]
            k, n = r["K"], r["N"]
            entries.append((base + ".trellis", "I16", [k // 16, n // 16, I16_PER_TILE], words_to_i16_bytes(r["words"])))
            entries.append((base + ".suh", "F16", [k], struct.pack("<%de" % k, *r["suh"])))
            entries.append((base + ".svh", "F16", [n], struct.pack("<%de" % n, *r["svh"])))
            sq += r["sqerr"]
            nrm += r["nrm"]
            h_err += r.get("h_err", 0.0)
            h_ref += r.get("h_ref", 0.0)
            tiles += (k // 16) * (n // 16)
        write_safetensors(out_shard_path, entries, {"format": "pt", "magneto_moe_bits": str(KB)})
        for e in entries:
            weight_map[e[0]] = fn
        rel = math.sqrt(sq / nrm) if nrm > 0 else 0.0
        rel_h = math.sqrt(h_err / h_ref) if h_ref > 0 else None
        dt = time.time() - t0
        st_rec = {"matrices": len(res), "tiles": tiles, "rel_l2_trellis": rel, "seconds": dt, "shard": fn}
        if rel_h is not None:
            st_rec["rel_h_loss"] = rel_h
        stats[L] = st_rec
        h_msg = (" rel_h_loss = %.4f" % rel_h) if rel_h is not None else ""
        log("  %s: %d matrices, %d tiles, rel_l2(trellis) = %.4f%s, %.1fs (%.0f tiles/s) -> %s" %
            (layer_tag(L), len(res), tiles, rel, h_msg, dt, tiles / max(dt, 1e-9), fn))
        del res

    # 4) index + configs
    bits_num = bits_den = 0
    out_shards = {}
    for fn in set(weight_map.values()):
        out_shards[fn] = StHeader(os.path.join(out, fn))
    for t, fn in weight_map.items():
        if t.endswith(".trellis"):
            shp = out_shards[fn].tensors[t]["shape"]
            numel = shp[0] * 16 * shp[1] * 16
            bits_num += (shp[2] // 16) * numel
            bits_den += numel
    bits_avg = bits_num / bits_den if bits_den else None
    src_idx_meta = {}
    sip = os.path.join(src, "model.safetensors.index.json")
    if os.path.isfile(sip):
        with open(sip) as f:
            src_idx_meta = json.load(f).get("metadata", {}) or {}
    total = sum(os.path.getsize(os.path.join(out, fn)) for fn in out_shards)
    meta = dict(src_idx_meta)
    meta["total_size"] = total
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": meta, "weight_map": dict(sorted(weight_map.items()))}, f, indent=1)
    for cfg_name in ("config.json", "quantization_config.json"):
        sp = os.path.join(src, cfg_name)
        if not os.path.isfile(sp):
            continue
        with open(sp) as f:
            cfg = json.load(f)
        if cfg_name == "quantization_config.json":
            update_quant_json(cfg, plan, bits_avg)
            update_quant_json(cfg.get("quantization_config"), plan, bits_avg)
        else:
            for holder in (cfg, cfg.get("text_config")):
                if isinstance(holder, dict):
                    update_quant_json(holder.get("quantization_config"), plan, bits_avg)
        with open(os.path.join(out, cfg_name), "w") as f:
            json.dump(cfg, f, indent=2)
    report = {"tool": "pack_qwen4_3bpw_moe.py", "k_bits": KB, "packer": packers[0].name if packers else None,
              "src_exl3_4bpw": src, "src_fp8": os.path.abspath(args.src_fp8), "seed": args.seed, "svh_gain": args.svh_gain,
              "layers": stats, "kept_4bpw": [L for L, v in plan.layers.items() if not v["repack"]],
              "bits_avg_all_trellis": bits_avg, "seconds": time.time() - t_start}
    if down4:
        report["kept_down_4bpw"] = down4  # [P27-C]
    with open(os.path.join(out, "magneto_moe3_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    log("done: %d layers repacked, avg %.4f bpw over all trellis linears, %.1fs" %
        (len(rep), bits_avg or 0.0, time.time() - t_start))
    return {"plan": plan, "stats": stats, "weight_map": weight_map, "bits_avg": bits_avg}


# ================================================================================================================================
# GPU smoke
# ================================================================================================================================
def gpu_smoke(args):
    lib = load_lib(args.so_path, args.build_so, args.hipcc, args.offload_arch)
    n = lib.pexl3_device_count()
    devs = [int(d) for d in str(args.devices).split(",") if d.strip() != ""] or [0]
    log("libpack_exl3_moe ABI %d, %d HIP device(s)" % (lib.pexl3_abi_version(), n))
    ok = True
    for d in devs:
        m = (ctypes.c_double * 13)()
        err = ctypes.create_string_buffer(1024)
        rc = lib.pexl3_selftest(d, args.smoke_tiles, 25, ctypes.addressof(m), err, 1024)
        log("  device %d selftest rc=%d tiles=%d reader/lane/recurrence/sqerr/host-twin mismatches=%d/%d/%d/%d/%d (of %d) "
            "closure_bad=%d cost!=65536-state=%d rel_l2 gpu=%.5f 65536-state=%.5f ratio=%.6f gpu=%.1fms (%.0f tiles/s) %s" %
            (d, rc, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[11], m[12], m[8], m[9], m[7], m[10],
             m[0] * 1000.0 / max(m[10], 1e-9), err.value.decode()))
        ok = ok and rc == 0
        if np is not None and rc == 0:  # Python-side: GPU == NumPy FP32 twin, and the stream decodes to the path states
            rng = np.random.default_rng(7 + d)
            tg = (rng.standard_normal((32, STEPS)) * px.SIGMA_CB).astype(np.float32)
            w_g, s_g, e_g = GpuPacker(lib, d).pack(tg)
            w_n, s_n, e_n, ok_n = dp13_viterbi_np(tg)
            same = int(np.sum(np.all(w_g == w_n, axis=1)))
            dec = sum(px.states_from_words([int(v) for v in w_g[i]], KB) == [int(v) for v in s_g[i]] for i in range(32))
            log("  device %d: GPU == NumPy FP32 twin on %d / 32 tiles (words), decode == path states on %d / 32" % (d, same, dec))
            ok = ok and same == 32 and dec == 32 and bool(ok_n.all()) and bool(np.array_equal(e_g, e_n))
        lib.pexl3_release(d)
    log("GPU SMOKE %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


# ================================================================================================================================
# --dry-run-unit (CPU only; pure Python always, NumPy cross-checks when available)
# ================================================================================================================================
def _ok(msg):
    log("  [ok] " + msg)


def _f32_to_fp8(x):
    """Nearest-even FP8 E4M3 code of x (|x| <= 448), by exhaustive search (tests only)."""
    best, code = INF, 0
    for b in range(256):
        v = FP8_LUT[b]
        if v != v:
            continue
        d = abs(v - x)
        if d < best or (d == best and (b & 1) == 0 and (code & 1) == 1):
            best, code = d, b
    return code


def _quant_fp8_block(w, block=128):
    """HF [N][K] floats -> (FP8 bytes, scale rows) with amax / 448 block scales (tests only)."""
    n, k = len(w), len(w[0])
    nb, kb = (n + block - 1) // block, (k + block - 1) // block
    scale = [[1.0] * kb for _ in range(nb)]
    for bi in range(nb):
        for bj in range(kb):
            amax = max(abs(w[i][j]) for i in range(bi * block, min(n, (bi + 1) * block))
                       for j in range(bj * block, min(k, (bj + 1) * block)))
            scale[bi][bj] = struct.unpack("<f", struct.pack("<f", amax / 448.0 if amax > 0 else 1.0))[0]
    codes = bytearray(n * k)
    pos = sorted((FP8_LUT[b], b) for b in range(128) if FP8_LUT[b] == FP8_LUT[b])
    import bisect
    keys = [p[0] for p in pos]
    for i in range(n):
        for j in range(k):
            y = w[i][j] / scale[i // block][j // block]
            a = min(abs(y), 448.0)
            q = bisect.bisect_left(keys, a)
            cands = [pos[c] for c in (q - 1, q) if 0 <= c < len(pos)]
            v, b = min(cands, key=lambda p: (abs(p[0] - a), p[1] & 1))
            codes[i * k + j] = b | (0x80 if y < 0 and v != 0 else 0)
    return bytes(codes), scale


def unit_bitlevel(rnd):
    px.smoke_kb3_geometry(rnd)
    assert px.SUPPORTED_BITS[0] == 3 and len(LUT_X) == 65536
    # independent re-derivation of the mul24 codebook value for a few states
    for w in (0, 1, 0x1234, 0x7FFF, 0x8000, 0xFFFF):
        p = (w * 0x00DCD12D) & 0xFFFFFFFF
        bs = sum((p >> (8 * i)) & 0xFF for i in range(4))
        assert LUT_X[w] == 0.027069091796875 * ((((bs + 3) >> 2) & 0xFF) - 128)
    _ok("KB=3 lane map / 2-shuffle extraction / circular reader / mul24 codebook (pack_exl3_int8 port)")


def _check_tile_result(r, x, mem_bits=13):
    """Stream == path (circular reader AND device lane port), tail-biting closure on the trellis memory, sqerr == path error."""
    w, st = r["words"], r["states"]
    assert len(w) == NW and all(0 <= v <= 0xFFFFFFFF for v in w)
    assert px.states_from_words(w, KB) == st, "packed stream does not decode to the Viterbi path"
    assert px.unpack_tile_states(w, KB) == st, "device lane port does not decode to the Viterbi path"
    anchor = r["f"] if mem_bits == 13 else r["s_end1"]
    mask = (1 << mem_bits) - 1
    assert st[-1] & mask == anchor, "tail-biting: state_255 memory != pinned anchor"
    assert st[0] == ((anchor << 3) | (st[0] & 7)) & 0xFFFF
    sq = 0.0
    for s, v in zip(st, x):
        d = LUT_X[s] - sanitize(v)
        sq += d * d
    assert abs(sq - r["sqerr"]) <= 1e-9 * max(1.0, sq), (sq, r["sqerr"])


def _path_cost(states, x):
    """Sequential FP64 path cost in step order (the DP's own accumulation order)."""
    acc = 0.0
    for s, v in zip(states, x):
        d = LUT_X[s] - sanitize(v)
        acc = acc + d * d
    return acc


def unit_viterbi(rnd, n_quality, n_cmp4096):
    t0 = time.time()
    edge = [[0.0] * 256, [3.4] * 256, [-3.5 + 7.0 * t / 255.0 for t in range(256)],
            [2.0 if t & 1 else -2.0 for t in range(256)], [float("nan") if t % 3 == 0 else float("inf") for t in range(256)],
            [1.0e6 if t & 1 else -1.0e6 for t in range(256)]]
    for x in edge:
        r = dp13_viterbi_py(x)
        assert r["ok"]
        _check_tile_result(r, x)
    _ok("13-bit Viterbi edge tiles (zeros, max, ramp, alternating, NaN -> 0, +-inf / huge -> clamp 1e4): stream == path "
        "(reader + lane port), state_255 & 0x1FFF == f (exact tail-biting), sqerr == path error (%.1fs)" % (time.time() - t0))
    # optimality: the 13-bit recursion reaches the 65,536-state optimum of pack_exl3_int8 (both scored on alpha * q exactly)
    t0 = time.time()
    e_d = e_x = nrm = 0.0
    for i in range(n_quality):
        x = [rnd.gauss(0.0, px.SIGMA_CB) for _ in range(256)]
        r = dp13_viterbi_py(x)
        assert r["ok"]
        _check_tile_result(r, x)
        _, st_x = px.viterbi_tile_py(x, KB, lut=LUT_X)
        cd, cx = _path_cost(r["states"], x), _path_cost(st_x, x)
        assert abs(cd - cx) <= 1e-12 * cx, "tile %d: 13-bit DP cost %.17g != 65,536-state optimum %.17g" % (i, cd, cx)
        assert cd == r["sqerr"]
        e_d, e_x, nrm = e_d + cd, e_x + cx, nrm + math.fsum(v * v for v in x)
    _ok("13-bit recursion == 65,536-state Viterbi optimum on %d Gaussian tiles (path costs equal to 1e-12, rel_l2 %.4f; "
        "ratio %.6f) (%.1fs)" % (n_quality, math.sqrt(e_d / nrm), math.sqrt(e_d / e_x), time.time() - t0))
    # informational: the 4096-bucket variant first specified for P25-W4 (NOT the packer), same tiles' distribution
    if n_cmp4096 > 0:
        e_b = e_x = 0.0
        t0 = time.time()
        for _ in range(n_cmp4096):
            x = [rnd.gauss(0.0, px.SIGMA_CB) for _ in range(256)]
            rb = bucket4096_viterbi_py(x)
            assert rb["ok"]
            _check_tile_result(rb, x, mem_bits=16)
            e_b += _path_cost(rb["states"], x)
            e_x += dp13_viterbi_py(x)["sqerr"]
        log("  [info] 4096-bucket variant vs exact on %d tiles: rel_l2 ratio %.4f (%.1fs; not the packer)" %
            (n_cmp4096, math.sqrt(e_b / e_x), time.time() - t0))
    if np is not None:
        tg = np.array([[rnd.gauss(0.0, px.SIGMA_CB) for _ in range(256)] for _ in range(4)] + edge, dtype=np.float32)
        w, s, e, ok = dp13_viterbi_np(tg)
        assert ok.all()
        for i in range(tg.shape[0]):
            assert px.states_from_words([int(v) for v in w[i]], KB) == [int(v) for v in s[i]]
            r = dp13_viterbi_py([float(v) for v in tg[i]])
            assert abs(float(e[i]) - r["sqerr"]) <= 1e-5 * max(1.0, r["sqerr"])  # FP32 twin vs FP64 mirror: same optimum
        _ok("NumPy FP32 GPU twin: %d tiles decode to their path states, closure ok, costs == FP64 mirror" % tg.shape[0])


def unit_fp8(rnd):
    specials = {0x00: 0.0, 0x80: -0.0, 0x01: 2.0 ** -9, 0x07: 7 * 2.0 ** -9, 0x08: 2.0 ** -6, 0x38: 1.0, 0x7E: 448.0,
                0xFE: -448.0, 0x3F: 1.875, 0x40: 2.0}
    for b, v in specials.items():
        assert FP8_LUT[b] == v and math.copysign(1.0, FP8_LUT[b]) == math.copysign(1.0, v), (hex(b), FP8_LUT[b], v)
    assert FP8_LUT[0x7F] != FP8_LUT[0x7F] and FP8_LUT[0xFF] != FP8_LUT[0xFF]
    assert sorted(set(abs(v) for v in FP8_LUT if v == v))[-1] == 448.0
    n, k = 200, 300  # ceil -> 2 x 3 scale blocks, partial edge blocks
    raw = bytes(rnd.choice([b for b in range(256) if b not in (0x7F, 0xFF)]) for _ in range(n * k))
    scale = [[2.0 ** rnd.randint(-12, -4) * (1 + rnd.random()) for _ in range(3)] for _ in range(2)]
    scale = [[struct.unpack("<f", struct.pack("<f", s))[0] for s in row] for row in scale]
    w = fp8_dequant_py(raw, scale, n, k)
    for i in (0, 127, 128, 199):
        for j in (0, 127, 128, 255, 256, 299):
            b = raw[i * k + j]
            sgn, e, m = (-1.0 if b & 0x80 else 1.0), (b >> 3) & 15, b & 7
            v = sgn * (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
            assert w[i][j] == v * scale[i // 128][j // 128]
    try:
        fp8_dequant_py(bytes([0x7F]) + bytes(3), [[1.0]], 2, 2)
        raise AssertionError("NaN FP8 code not rejected")
    except ValueError:
        pass
    if np is not None:
        wn = fp8_dequant_np(raw, scale, n, k)
        assert np.array_equal(wn, np.array(w)), "NumPy FP8 dequant != pure Python"
        from dtypes import FP8_E4M3_TABLE  # tools/dtypes.py reference table
        ref = np.asarray(FP8_E4M3_TABLE, dtype=np.float64)
        mine = np.array(FP8_LUT)
        good = ~np.isnan(ref)
        assert np.array_equal(ref[good], mine[good]), "FP8_LUT != tools/dtypes.py FP8_E4M3_TABLE"
    _ok("FP8 E4M3 decode (subnormals, +-448, NaN rejected) and [128, 128] F32 block dequant (200 x 300, partial blocks)")


def unit_transform(rnd):
    n, k = 128, 256
    w = [[rnd.gauss(0.0, 0.02) * (5.0 if j % 37 == 0 else 1.0) for j in range(k)] for _ in range(n)]
    suh, svh, w_t = transform_py(w, "unit.expert", seed=3)
    assert all(s in (1.0, -1.0) for s in suh) and len(suh) == k and len(svh) == n
    assert all(px.f16_round(v) == v and v > 0 for v in svh)
    assert suh == transform_py(w, "unit.expert", seed=3)[0] and suh != transform_py(w, "unit.expert2", seed=3)[0]
    back = inverse_transform_py(w_t, suh, svh)
    err = max(abs(back[i][j] - w[i][j]) for i in range(n) for j in range(k))
    assert err < 1e-15, err
    col_rms = [math.sqrt(math.fsum(w_t[kk][nn] ** 2 for kk in range(k)) / k) for nn in range(n)]
    assert all(0.7 * px.SIGMA_CB < r < 1.4 * px.SIGMA_CB for r in col_rms), (min(col_rms), max(col_rms))
    tg = gather_tiles_py(w_t)
    assert len(tg) == (k // 16) * (n // 16)
    # gather/scatter in state order: tile kt * NT + nt, element (k(t), n(t)) of the WMMA B-fragment map
    st = [[(ti * 256 + t) & 0xFFFF for t in range(256)] for ti in range(len(tg))]
    lut_id = list(range(65536))
    sc = scatter_states_py(st, k, n, lut_id)
    for ti in (0, 1, len(tg) - 1):
        kt, nt = divmod(ti, n // 16)
        for t in (0, 7, 8, 127, 128, 255):
            assert sc[kt * 16 + px.STATE_K[t]][nt * 16 + px.STATE_N[t]] == st[ti][t]
            assert tg[ti][t] == w_t[kt * 16 + px.STATE_K[t]][nt * 16 + px.STATE_N[t]]
    if np is not None:
        suh_n, svh_n, w_t_n = transform_np(np.array(w), "unit.expert", seed=3)
        assert list(suh_n) == suh
        d_svh = max(abs(a - b) / b for a, b in zip(svh_n, svh))
        assert d_svh <= 2.0 ** -10, d_svh  # pairwise vs fsum column sums: at most 1 F16 ulp
        tg_n = gather_tiles_np(w_t_n)
        if list(svh_n) == svh:
            assert np.max(np.abs(tg_n - np.array(tg))) < 1e-12
    _ok("Hadamard-128 + suh / svh transform: exact inverse (max err %.1e), unit-RMS trellis-domain columns, deterministic "
        "suh, state-order tile gather / scatter (kt * NT + nt, WMMA B-fragment map)" % err)


def _build_synthetic(root, rnd, layers=3, experts=2, hidden=256, inter=128):
    """Synthetic 4bpw EXL3-INT8 + FP8 checkpoints (main layers 0..layers-1 + mtp.layers.0) under `root`."""
    exl, fp8 = os.path.join(root, "exl3_4bpw"), os.path.join(root, "fp8")
    os.makedirs(os.path.join(exl, "optional"))
    os.makedirs(fp8)
    lm = "model.language_model."
    prefixes = [lm + "layers.%d" % i for i in range(layers)] + ["mtp.layers.0"]
    shards = {"model-00001-of-00003.safetensors": [], "model-00002-of-00003.safetensors": [],
              "model-00003-of-00003.safetensors": []}
    fp8_t = []
    dense = {}

    def rb(nbytes):
        return bytes(rnd.getrandbits(8) for _ in range(nbytes))

    for li, pre in enumerate(prefixes):
        sh = "model-00001-of-00003.safetensors" if li < 2 else "model-00002-of-00003.safetensors"
        shards[sh].append((pre + ".mlp.gate.weight", "BF16", [experts, hidden], rb(2 * experts * hidden)))
        shards[sh].append((pre + ".self_attn.o_proj.trellis", "I16", [hidden // 16, hidden // 16, 96], rb(hidden * hidden * 6 // 8)))
        shards[sh].append((pre + ".self_attn.o_proj.suh", "F16", [hidden], struct.pack("<%de" % hidden, *([1.0] * hidden))))
        shards[sh].append((pre + ".self_attn.o_proj.svh", "F16", [hidden], struct.pack("<%de" % hidden, *([0.5] * hidden))))
        shards[sh].append((pre + ".self_attn.o_proj.mul24", "I32", [0], b""))
        for e in range(experts):
            for proj, (n, k) in (("gate_proj", (inter, hidden)), ("up_proj", (inter, hidden)), ("down_proj", (hidden, inter))):
                base = "%s.mlp.experts.%d.%s" % (pre, e, proj)
                shards[sh].append((base + ".trellis", "I16", [k // 16, n // 16, 64], rb((k // 16) * (n // 16) * 128)))
                shards[sh].append((base + ".suh", "F16", [k], struct.pack("<%de" % k, *[rnd.choice((1.0, -1.0)) for _ in range(k)])))
                shards[sh].append((base + ".svh", "F16", [n], struct.pack("<%de" % n, *[0.25] * n)))
                if e == 0 and li == 0:
                    shards[sh].append((base + ".mul1", "I32", [], struct.pack("<I", 0x00DCD12D)))
                else:
                    shards[sh].append((base + ".mul24", "I32", [0], b""))
                w = [[rnd.gauss(0.0, 0.02) for _ in range(k)] for _ in range(n)]
                codes, scale = _quant_fp8_block(w)
                fp8_t.append((base + ".weight", "F8_E4M3", [n, k], codes))
                flat = [s for row in scale for s in row]
                fp8_t.append((base + ".weight_scale_inv", "F32", [len(scale), len(scale[0])], struct.pack("<%df" % len(flat), *flat)))
                dense[base] = (codes, scale, n, k)
    shards["model-00003-of-00003.safetensors"].append((lm + "embed_tokens.weight", "BF16", [8, hidden], rb(16 * hidden)))
    wm = {}
    for fn, ents in shards.items():
        write_safetensors(os.path.join(exl, fn), ents, {"format": "pt"})
        for e in ents:
            wm[e[0]] = fn
    write_safetensors(os.path.join(exl, "optional", "ngram_embedding.q8.safetensors"), [("x", "I8", [4], b"\x01\x02\x03\x04")])
    write_safetensors(os.path.join(exl, "ngram_embedding.q8.safetensors"), [("y", "I8", [2], b"\x05\x06")])
    with open(os.path.join(exl, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": 0}, "weight_map": wm}, f)
    qc = {"quant_method": "exl3_int8", "bits": 4.0, "tensor_storage": {
        prefixes[0] + ".mlp.experts.0.gate_proj": {"bits_per_weight": 4}, prefixes[0] + ".self_attn.o_proj": {"bits_per_weight": 6},
        prefixes[0] + ".mlp.experts.0.down_proj": {"bits_per_weight": 4}}}
    with open(os.path.join(exl, "config.json"), "w") as f:
        json.dump({"model_type": "qwen4_moe", "quantization_config": dict(qc)}, f)
    with open(os.path.join(exl, "quantization_config.json"), "w") as f:
        json.dump(qc, f)
    with open(os.path.join(exl, "tokenizer.json"), "w") as f:
        f.write('{"version": "1.0"}')
    half = len(fp8_t) // 2
    fwm = {}
    for fn, ents in (("model-00001-of-00002.safetensors", fp8_t[:half]), ("model-00002-of-00002.safetensors", fp8_t[half:])):
        write_safetensors(os.path.join(fp8, fn), ents)
        for e in ents:
            fwm[e[0]] = fn
    with open(os.path.join(fp8, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": fwm}, f)
    return exl, fp8, prefixes, dense


def unit_convert(rnd):
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="pack_qwen4_3bpw_unit_") as root:
        exl, fp8, prefixes, dense = _build_synthetic(root, rnd)
        out = os.path.join(root, "out")
        args = argparse.Namespace(src_exl3_4bpw=exl, src_fp8=fp8, out_dir=out, keep_4bpw_layers="1", mtp="keep", layers=None,
                                  devices="0,1", packer="mock", so_path=None, build_so=False, hipcc="hipcc",
                                  offload_arch="gfx1201", batch_tiles=300, seed=11, svh_gain=1.0, link_mode="copy",
                                  overwrite=False, resume=False, plan_only=False)
        packers = [MockPacker(0), MockPacker(1)]
        res = convert(args, packers)
        plan = res["plan"]
        # --- plan / key rewrites ---------------------------------------------------------------------------------------------
        rep = {L for L, v in plan.layers.items() if v["repack"]}
        assert rep == {prefixes[0], prefixes[2]}, rep  # layer 1 kept (--keep-4bpw-layers 1), MTP kept (--mtp keep)
        assert sum(p.calls for p in packers) >= 2 and all(p.calls > 0 for p in packers), [p.calls for p in packers]
        src_names, _ = name_to_shard(exl)
        out_names, out_hdrs = name_to_shard(out)  # the loader's directory scan: no duplicate tensor anywhere
        assert set(out_names) == set(src_names), "tensor set changed"
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        assert wm == {t: v[0] for t, v in out_names.items()}, "index weight_map != shard contents"
        assert os.path.isfile(os.path.join(out, "optional", "ngram_embedding.q8.safetensors"))
        assert os.path.isfile(os.path.join(out, "ngram_embedding.q8.safetensors"))
        assert os.path.isfile(os.path.join(out, "tokenizer.json"))
        # --- bytes: everything not repacked is verbatim ----------------------------------------------------------------------
        n_same = n_new = 0
        for t, (fn, h) in src_names.items():
            m = EXPERT_RE.match(t)
            new = bool(m) and m.group("layer") in rep and m.group("leaf") in ("trellis", "suh", "svh")
            got = out_names[t][1].read(t)
            if new:
                n_new += 1
                k, n = plan.layers[m.group("layer")]["bases"][m.group("base")]["K"], \
                    plan.layers[m.group("layer")]["bases"][m.group("base")]["N"]
                want = {"trellis": ("I16", [k // 16, n // 16, I16_PER_TILE]), "suh": ("F16", [k]), "svh": ("F16", [n])}
                assert (got[0], got[1]) == want[m.group("leaf")], (t, got[:2])
                assert out_names[t][0].startswith("model-moe3-")
            else:
                assert got == h.read(t), "not verbatim: " + t
                n_same += 1
        assert out_names["model.language_model.embed_tokens.weight"][0] == "model-00003-of-00003.safetensors"
        # --- configs ------------------------------------------------------------------------------------------------------
        with open(os.path.join(out, "config.json")) as f:
            qc = json.load(f)["quantization_config"]
        with open(os.path.join(out, "quantization_config.json")) as f:
            qj = json.load(f)
        for q in (qc, qj):
            assert q["quant_method"] == "exl3_int8" and "codebook" not in q and q["magneto_moe_bits"] == 3
            assert q["magneto_moe_bits_layers"] == sorted(rep)
            assert q["tensor_storage"][prefixes[0] + ".mlp.experts.0.gate_proj"]["bits_per_weight"] == 3
            assert q["tensor_storage"][prefixes[0] + ".mlp.experts.0.down_proj"]["bits_per_weight"] == 3
            assert q["tensor_storage"][prefixes[0] + ".self_attn.o_proj"]["bits_per_weight"] == 6
            assert abs(q["bits"] - res["bits_avg"]) < 1e-4 and 3.0 < q["bits"] < 6.0
            assert "magneto_moe_down4_layers" not in q  # [P27-C] key only with --keep-down-4bpw-layers
        # --- numerics of one repacked expert: decode the WRITTEN trellis, inverse-transform, compare with FP8 dequant --------
        base = prefixes[2] + ".mlp.experts.1.down_proj"
        codes, scale, n, k = dense[base]
        w_ref = fp8_dequant_py(codes, scale, n, k)
        _, shp, tb = out_names[base + ".trellis"][1].read(base + ".trellis")
        suh = list(struct.unpack("<%de" % k, out_names[base + ".suh"][1].read(base + ".suh")[2]))
        svh = list(struct.unpack("<%de" % n, out_names[base + ".svh"][1].read(base + ".svh")[2]))
        tri = struct.unpack("<%dh" % (len(tb) // 2), tb)
        states = []
        for ti in range(shp[0] * shp[1]):
            words = px.i16_to_words(list(tri[ti * 48:(ti + 1) * 48]))
            states.append(px.unpack_tile_states(words, KB))  # device lane port
        w_t_hat = scatter_states_py(states, k, n)
        w_hat = inverse_transform_py(w_t_hat, suh, svh)
        num = math.fsum(a * b for ra, rb_ in zip(w_ref, w_hat) for a, b in zip(ra, rb_))
        den = math.sqrt(math.fsum(a * a for r in w_ref for a in r) * math.fsum(b * b for r in w_hat for b in r))
        cos = num / den
        assert cos > 0.85, cos  # greedy mock packer; the Viterbi packers are checked at tile level (rel_l2 ~0.145)
        # the trellis-domain error of the written stream == what the packer reported for that layer (same states)
        stv = res["stats"][prefixes[2]]
        assert 0.0 < stv["rel_l2_trellis"] < 0.6
        # also: suh / svh written == recomputed transform (deterministic seed)
        suh2, svh2, _ = transform_py(w_ref, base, seed=11)
        assert suh2 == suh
        if np is None:
            assert svh2 == svh
        else:  # the NumPy transform's pairwise column sums may land 1 F16 ulp away from the fsum of the pure-Python one
            assert max(abs(a - b) / b for a, b in zip(svh, svh2)) <= 2.0 ** -10
        # --- guards ---------------------------------------------------------------------------------------------------------
        try:
            convert(args, packers)
            raise AssertionError("non-empty --out-dir accepted without --overwrite")
        except ValueError:
            pass
        # --resume reuses valid existing model-moe3-L*.safetensors with 0 packer calls
        args_res = argparse.Namespace(**vars(args))
        args_res.overwrite, args_res.resume = False, True
        res_packers = [MockPacker(0), MockPacker(1)]
        convert(args_res, res_packers)
        assert sum(p.calls for p in res_packers) == 0, [p.calls for p in res_packers]
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            assert json.load(f)["weight_map"] == wm
        args2 = argparse.Namespace(**vars(args))
        args2.out_dir, args2.plan_only, args2.mtp, args2.keep_4bpw_layers = os.path.join(root, "out2"), True, "repack", "0-2"
        plan2 = convert(args2, packers)["plan"]
        assert {L for L, v in plan2.layers.items() if v["repack"]} == {prefixes[3]}
        assert parse_int_set("0,1, 39,4-6") == {0, 1, 39, 4, 5, 6}
        with open(os.path.join(out, "magneto_moe3_report.json")) as f:
            assert "kept_down_4bpw" not in json.load(f)
        assert not any(v["down4"] or v["kept_bases"] for v in plan.layers.values())
    _ok("checkpoint rewrite (mock packer x 2 workers): %d tensors verbatim, %d replaced (trellis I16 [K/16, N/16, 48], suh / "
        "svh F16), --keep-4bpw-layers / --mtp keep, side shards + optional/ + tokenizer copied, index == shards, configs "
        "(magneto_moe_bits, tensor_storage, bits avg), decoded expert cos %.3f vs FP8 dequant (%.1fs)" %
        (n_same, n_new, cos, time.time() - t0))


def unit_convert_keep_down(rnd):
    """[P27-C] --keep-down-4bpw-layers: (3, 3, 4) layers = gate / up KB = 3, every down_proj verbatim (4bpw, source shard)."""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="pack_qwen4_3bpw_unit_kd_") as root:
        exl, fp8, prefixes, _ = _build_synthetic(root, rnd)
        out = os.path.join(root, "out")
        # layer 1 is kept fully 4bpw (wins over --keep-down-4bpw-layers), layer 0 -> (3, 3, 4), layer 2 -> (3, 3, 3), MTP kept
        args = argparse.Namespace(src_exl3_4bpw=exl, src_fp8=fp8, out_dir=out, keep_4bpw_layers="1", keep_down_4bpw_layers="0-1",
                                  mtp="keep", layers=None, devices="0,1", packer="mock", so_path=None, build_so=False,
                                  hipcc="hipcc", offload_arch="gfx1201", batch_tiles=300, seed=11, svh_gain=1.0,
                                  link_mode="copy", overwrite=False, resume=False, plan_only=False)
        packers = [MockPacker(0), MockPacker(1)]
        res = convert(args, packers)
        plan = res["plan"]
        rep = {L for L, v in plan.layers.items() if v["repack"]}
        assert rep == {prefixes[0], prefixes[2]}, rep
        assert plan.layers[prefixes[0]]["down4"] and not plan.layers[prefixes[1]]["down4"]
        assert not plan.layers[prefixes[2]]["down4"] and not plan.layers[prefixes[3]]["down4"]
        assert all(EXPERT_BASE_RE.match(b).group("proj") != "down_proj" for b in plan.layers[prefixes[0]]["bases"])
        assert len(plan.layers[prefixes[0]]["kept_bases"]) == 2  # 2 experts x down_proj
        assert plan.n_repack == 2 * 2 + 3 * 2  # L0: gate + up of 2 experts, L2: all 3 projections of 2 experts
        src_names, _ = name_to_shard(exl)
        out_names, _ = name_to_shard(out)
        assert set(out_names) == set(src_names), "tensor set changed"
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        assert wm == {t: v[0] for t, v in out_names.items()}, "index weight_map != shard contents"
        n_same = n_new = 0
        kbits = {}
        for t, (fn, h) in src_names.items():
            m = EXPERT_RE.match(t)
            got = out_names[t][1].read(t)
            kept_down = bool(m) and m.group("layer") == prefixes[0] and m.group("proj") == "down_proj"
            new = bool(m) and m.group("layer") in rep and m.group("leaf") in ("trellis", "suh", "svh") and not kept_down
            if m and m.group("leaf") == "trellis":
                kbits.setdefault(m.group("layer"), {})[m.group("proj")] = got[1][2] // 16
            if new:
                n_new += 1
                assert out_names[t][0].startswith("model-moe3-"), t
            else:
                assert got == h.read(t), "not verbatim: " + t
                if kept_down:
                    assert out_names[t][0] == fn, (t, out_names[t][0], fn)  # still in its source shard
                n_same += 1
        assert kbits[prefixes[0]] == {"gate_proj": 3, "up_proj": 3, "down_proj": 4}, kbits[prefixes[0]]
        assert kbits[prefixes[1]] == {"gate_proj": 4, "up_proj": 4, "down_proj": 4}, kbits[prefixes[1]]
        assert kbits[prefixes[2]] == {"gate_proj": 3, "up_proj": 3, "down_proj": 3}, kbits[prefixes[2]]
        # the moe3 shard of layer 0 carries only gate / up tensors
        h0 = StHeader(os.path.join(out, "model-moe3-%s.safetensors" % layer_tag(prefixes[0])))
        assert h0.tensors and all(".down_proj." not in t for t in h0.tensors), sorted(h0.tensors)[:4]
        for cfg_name in ("config.json", "quantization_config.json"):
            with open(os.path.join(out, cfg_name)) as f:
                q = json.load(f)
            q = q.get("quantization_config", q) if cfg_name == "config.json" else q
            assert q["magneto_moe_down4_layers"] == [prefixes[0]], q.get("magneto_moe_down4_layers")
            assert q["magneto_moe_bits_layers"] == sorted(rep)
            assert q["tensor_storage"][prefixes[0] + ".mlp.experts.0.gate_proj"]["bits_per_weight"] == 3
            assert q["tensor_storage"][prefixes[0] + ".mlp.experts.0.down_proj"]["bits_per_weight"] == 4
        with open(os.path.join(out, "magneto_moe3_report.json")) as f:
            assert json.load(f)["kept_down_4bpw"] == [prefixes[0]]
        # --resume: the gate / up-only moe3 shard is recognized (0 packer calls), index unchanged
        args_res = argparse.Namespace(**vars(args))
        args_res.resume = True
        res_packers = [MockPacker(0), MockPacker(1)]
        convert(args_res, res_packers)
        assert sum(p.calls for p in res_packers) == 0, [p.calls for p in res_packers]
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            assert json.load(f)["weight_map"] == wm
        # source codebook probe: `.mul1` scalar 0x00DCD12D (layer 0 expert 0) and `.mul24` both read as mul24
        leaves0 = {}
        for t in src_names:
            m = EXPERT_RE.match(t)
            if m and m.group("base") == prefixes[0] + ".mlp.experts.0.down_proj":
                leaves0[m.group("leaf")] = t
        assert "mul1" in leaves0 and marker_codebook(src_names, leaves0, exl) == 3
        assert _src_default_codebook(exl) == 3 and _src_default_codebook(root) == 2
    _ok("--keep-down-4bpw-layers: (3, 3, 4) layer = gate / up KB 3 + %d verbatim 4bpw down tensors (source shard, mul24 checked), "
        "fully-kept layer wins, configs (magneto_moe_down4_layers, down bits_per_weight 4), report, --resume 0 calls; %d replaced "
        "(%.1fs)" % (n_same, n_new, time.time() - t0))


def unit_ldlq_and_calib(rnd):
    if np is None:
        _ok("LDLQ + Q4HS unit tests skipped (no NumPy)")
        return
    t0 = time.time()
    rng = np.random.default_rng(12345)

    # 1. Non-unit signed (suh, svh) exact inverse roundtrip (< 1e-12)
    k, n = 256, 128
    w_eff = rng.standard_normal((k, n)) * 0.03
    suh, svh = sinkhorn_suh_svh_np(w_eff, "unit.signed", seed=7, gain=0.92)
    assert any(v < 0 for v in suh) and any(v > 0 for v in suh)
    assert any(v < 0 for v in svh) and any(v > 0 for v in svh)
    w_t = px.had_cols(px.had_rows((w_eff / svh[None, :]) / suh[:, None]))
    w_rec = suh[:, None] * px.had_rows(px.had_cols(w_t)) * svh[None, :]
    err = float(np.max(np.abs(w_rec - w_eff)))
    assert err < 1e-12, err

    # 2. Q4HS v1 binary read/write + rare-expert shrinkage
    e_cnt, i_dim = 8, 64
    h_in_true = rng.standard_normal((k, k)).astype(np.float32)
    h_in_sym = (h_in_true @ h_in_true.T)
    counts = np.array([1000, 0, 64, 512, 200, 300, 10, 400], dtype=np.uint64)
    h_dn = np.zeros((e_cnt, i_dim, i_dim), dtype=np.float32)
    for e in range(e_cnt):
        if counts[e] > 0:
            a = rng.standard_normal((int(counts[e]), i_dim)).astype(np.float32)
            h_dn[e] = a.T @ a
    with tempfile.TemporaryDirectory(prefix="pack_qwen4_ldlq_") as td:
        hp = os.path.join(td, "hessian_L00.bin")
        with open(hp, "wb") as f:
            f.write(b"Q4HS")
            f.write(struct.pack("<5I", 1, 0, k, e_cnt, i_dim))
            f.write(struct.pack("<Q", 500))
            f.write(counts.astype("<u8").tobytes())
            f.write(h_in_sym.astype("<f4").tobytes())
            f.write(h_dn.astype("<f4").tobytes())
        loaded = load_hessian_bin(hp, rare_expert_min=256)
        assert loaded["layer"] == 0 and loaded["hidden"] == k and loaded["inter"] == i_dim
        assert np.allclose(loaded["H_down"][1], loaded["H_down_mean"], rtol=1e-5, atol=1e-6)
        alpha = 64.0 / 256.0
        want_e2 = alpha * (h_dn[2].astype(np.float64) / 64.0) + (1.0 - alpha) * loaded["H_down_mean"]
        want_e2 = 0.5 * (want_e2 + want_e2.T)
        assert np.allclose(loaded["H_down"][2], want_e2, rtol=1e-5, atol=1e-6)

    # 3. Block-16 LDLQ strictly beats unweighted Viterbi on correlated ill-conditioned Hessian, + U^T D U identity + svh refine
    x_cal = (rng.standard_normal((512, 32)) @ rng.standard_normal((32, k))) * 2.5 + rng.standard_normal((512, k)) * 0.25
    h_ill = (x_cal.T @ x_cal) / 512.0
    h_ill = 0.5 * (h_ill + h_ill.T)
    w_hf = rng.standard_normal((n, k)) * 0.04
    w_eff2 = w_hf.T
    suh2, svh2 = sinkhorn_suh_svh_np(w_eff2, "unit.ill", seed=9, gain=1.0)
    w_t2 = px.had_cols(px.had_rows((w_eff2 / svh2[None, :]) / suh2[:, None]))

    # Verify algebraic identity: H_tilde_reg == U_full^T @ D @ U_full + float32 vs float64 Cholesky parity
    h_tilde = had_mat_sym_np((suh2[:, None] * h_ill) * suh2[None, :])
    h_tilde_f32 = had_mat_sym_f32((suh2.astype(np.float32)[:, None] * h_ill.astype(np.float32)) * suh2.astype(np.float32)[None, :])
    u_f64 = cholesky_block16_U(h_tilde, damp=0.01)
    u_f32 = cholesky_block16_U(h_tilde_f32, damp=0.01)
    u_rel = float(np.linalg.norm(u_f32 - u_f64) / max(float(np.linalg.norm(u_f64)), 1e-12))
    assert u_rel < 1e-3, u_rel
    h_reg = h_tilde_f32.astype(np.float64) + 0.01 * max(float(np.mean(np.diag(h_tilde_f32))), 1e-12) * np.eye(k, dtype=np.float64)
    l_chk = np.linalg.cholesky(h_reg)
    u_full = u_f32.astype(np.float64) + np.eye(k, dtype=np.float64)
    d_blk = np.zeros((k, k), dtype=np.float64)
    for b in range(k // 16):
        r0, r1 = 16 * b, 16 * (b + 1)
        d_blk[r0:r1, r0:r1] = l_chk[r0:r1, r0:r1] @ l_chk[r0:r1, r0:r1].T
    chol_rel = float(np.linalg.norm(u_full.T @ d_blk @ u_full - h_reg) / max(float(np.linalg.norm(h_reg)), 1e-12))
    assert chol_rel < 1e-4, chol_rel

    # Unweighted baseline (NumPy Viterbi)
    pk = NumpyPacker()
    tg_unw = gather_tiles_np(w_t2).astype(np.float32)
    _, st_unw, _ = pk.pack(tg_unw)
    kt, nt = k // 16, n // 16
    sk_a, sn_a = np.array(px.STATE_K), np.array(px.STATE_N)
    lut_f64 = np.asarray(LUT_X, dtype=np.float64)
    w_unw_4d = np.empty((kt, nt, 16, 16), dtype=np.float64)
    w_unw_4d[:, :, sk_a, sn_a] = lut_f64[st_unw.reshape(kt, nt, STEPS)]
    w_unw_eff = suh2[:, None] * px.had_rows(px.had_cols(w_unw_4d.transpose(0, 2, 1, 3).reshape(k, n))) * svh2[None, :]
    d_unw = w_unw_eff - w_eff2
    loss_unw = float(np.sum(d_unw * (h_ill @ d_unw)))

    # Block-16 LDLQ
    w_orig = w_t2.astype(np.float32)
    w_cur = w_orig.copy()
    w_hat = np.empty_like(w_orig)
    lut_f32 = np.asarray(LUT_X, dtype=np.float32)
    for b in range(kt - 1, -1, -1):
        r0, r1 = 16 * b, 16 * (b + 1)
        blk_4d = w_cur[r0:r1, :].reshape(16, nt, 16).transpose(1, 0, 2)
        tg_b = np.ascontiguousarray(blk_4d[:, sk_a, sn_a]).reshape(nt, STEPS)
        _, sb, _ = pk.pack(tg_b)
        bhat_4d = np.empty((nt, 16, 16), dtype=np.float32)
        bhat_4d[:, sk_a, sn_a] = lut_f32[sb]
        bhat = bhat_4d.transpose(1, 0, 2).reshape(16, n)
        w_hat[r0:r1, :] = bhat
        if b > 0:
            w_cur[:r0, :] += u_f32[:r0, r0:r1] @ (w_orig[r0:r1, :] - bhat)

    w_ldlq_eff = suh2[:, None] * px.had_rows(px.had_cols(w_hat.astype(np.float64))) * svh2[None, :]
    d_ldlq = w_ldlq_eff - w_eff2
    loss_ldlq = float(np.sum(d_ldlq * (h_ill @ d_ldlq)))
    assert loss_ldlq < 0.75 * loss_unw, (loss_ldlq, loss_unw)

    # svh post-refinement strictly <= pre-refinement loss per column and globally (within FP32 sgemm tie tol)
    svh_ref = refine_svh_columns_np(w_eff2, w_hat.astype(np.float64), suh2, svh2, h_ill)
    w_ref_eff = suh2[:, None] * px.had_rows(px.had_cols(w_hat.astype(np.float64))) * svh_ref[None, :]
    d_ref = w_ref_eff - w_eff2
    loss_ref = float(np.sum(d_ref * (h_ill @ d_ref)))
    assert loss_ref <= loss_ldlq + 1e-5 * max(1.0, loss_ldlq), (loss_ref, loss_ldlq)
    for c in range(n):
        e0 = float(d_ldlq[:, c] @ (h_ill @ d_ldlq[:, c]))
        e1 = float(d_ref[:, c] @ (h_ill @ d_ref[:, c]))
        assert e1 <= e0 + 1e-5 * max(1.0, e0), (c, e1, e0)

    # Verify compute_h_loss=False yields bit-identical svh_new while skipping H @ w_eff
    svh_chk_false, he_none, hr_none = refine_svh_and_loss_f32(
        w_eff2.astype(np.float32), w_hat, suh2.astype(np.float32), svh2, h_ill.astype(np.float32),
        do_refine=True, compute_h_loss=False)
    assert he_none is None and hr_none is None and np.array_equal(svh_ref, svh_chk_false)

    _ok("Block-16 LDLQ + signed (suh, svh) + Q4HS shrinkage + svh refine: cond~1e4 H-loss %.3e -> %.3e -> %.3e "
        "(-%.1f%%) (%.1fs)" % (loss_unw, loss_ldlq, loss_ref, 100.0 * (1.0 - loss_ref / loss_unw), time.time() - t0))


def unit_backends():
    # GPU backend error path without a build: a missing hipcc must produce a clear error, never a silent fallback
    try:
        build_so(os.path.join(tempfile.gettempdir(), "magneto_pack_exl3_moe_unit", "x.so"), hipcc="/nonexistent/hipcc")
        raise AssertionError("missing hipcc not reported")
    except RuntimeError as exc:
        assert "hipcc not found" in str(exc)
    assert os.path.isfile(HIP_SRC)
    src = open(HIP_SRC).read()
    for sym in ("int pexl3_abi_version(void)", "int pexl3_pack_kb3(", "int pexl3_selftest(", "int pexl3_host_pack_kb3(",
                "void pexl3_release(int device)", "kAbiVersion   = %d" % ABI_VERSION):
        assert sym in src, sym
    _ok("ctypes ABI surface present in pack_exl3_moe_gpu.hip (v%d); missing hipcc -> explicit error" % ABI_VERSION)


def dry_run_unit(args):
    t0 = time.time()
    log("pack_qwen4_3bpw_moe --dry-run-unit (NumPy: %s)" % ("yes, " + np.__version__ if np is not None else "no -> pure Python"))
    rnd = random.Random(args.seed + 2025)
    unit_bitlevel(rnd)
    unit_fp8(rnd)
    unit_transform(rnd)
    unit_viterbi(rnd, args.quality_tiles, args.compare_4096)
    unit_convert(rnd)
    unit_convert_keep_down(rnd)
    unit_ldlq_and_calib(rnd)
    unit_backends()
    log("DRY-RUN UNIT PASSED (%.1fs)" % (time.time() - t0))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src-exl3-4bpw", default=DEFAULT_SRC_EXL3, help="4bpw EXL3-INT8 checkpoint (everything but experts)")
    ap.add_argument("--src-fp8", default=DEFAULT_SRC_FP8, help="FP8 checkpoint (routed experts re-quantized from it)")
    ap.add_argument("--out-dir", help="output checkpoint directory (writable scratch)")
    ap.add_argument("--devices", default="0,1", help="HIP device ids, one packer thread each")
    ap.add_argument("--packer", choices=("gpu", "numpy", "py", "mock"), default="gpu",
                    help="gpu = libpack_exl3_moe.so; numpy / py = CPU twins (tests only, slow); mock = greedy (tests)")
    ap.add_argument("--so-path", help="prebuilt libpack_exl3_moe.so (default: built into the temp dir on first use)")
    ap.add_argument("--build-so", action="store_true", help="(re)build the shared library with hipcc")
    ap.add_argument("--hipcc", default="hipcc")
    ap.add_argument("--offload-arch", default="gfx1201")
    ap.add_argument("--keep-4bpw-layers", default="", help="main-LM layer ids kept 4bpw verbatim, e.g. 0,1,39 or 0-3")
    ap.add_argument("--keep-down-4bpw-layers", default="",
                    help="[P27-C] main-LM layer ids whose down_proj experts are kept 4bpw verbatim while gate / up are packed "
                         "KB=3 -> (3, 3, 4) mul24 layers, e.g. 4-35 (no effect on --keep-4bpw-layers layers)")
    ap.add_argument("--layers", help="debug: only repack these main-LM layer ids (all others kept 4bpw)")
    ap.add_argument("--mtp", choices=("keep", "repack"), default="keep", help="MTP head routed experts (default: keep 4bpw)")
    ap.add_argument("--batch-tiles", type=int, default=65536, help="tiles per packer call (host RAM ~ 1 KiB / tile)")
    ap.add_argument("--seed", type=int, default=0, help="suh seed (per tensor: sha256(seed, name))")
    ap.add_argument("--svh-gain", type=float, default=1.0, help="svh = rms / sigma_cb * gain")
    ap.add_argument("--hessian-dir", default=None, help="Q4HS hessian directory (enables calibrated Block-16 LDLQ)")
    ap.add_argument("--eval-hessian-dir", default=None, help="optional Q4HS dir to log rel_h_loss in unweighted runs")
    ap.add_argument("--suh-svh-mode", choices=("from-4bpw", "fresh-equil", "legacy"), default=None,
                    help="default: from-4bpw with --hessian-dir, else legacy")
    ap.add_argument("--ldlq-damp", type=float, default=0.01, help="Hessian Cholesky relative diagonal damp")
    ap.add_argument("--rare-expert-min", type=int, default=256, help="shrinkage threshold toward layer mean H_down")
    ap.add_argument("--scale-gain", type=float, default=1.0, help="multiplier applied to scale (<1 widens W_t)")
    ap.add_argument("--svh-refine", type=int, choices=(0, 1), default=None,
                    help="post-LDLQ F16 column svh refinement (default: 1 with --hessian-dir, else 0)")
    ap.add_argument("--log-h-loss", type=int, choices=(0, 1), default=1,
                    help="compute and log rel_h_loss (0 skips H @ w_eff matmul while keeping svh refine bit-identical)")
    ap.add_argument("--ldlq-workers", type=int, default=10, help="CPU threads per GPU worker for LDLQ prep")
    ap.add_argument("--link-mode", choices=("copy", "hardlink", "symlink"), default="copy",
                    help="how unchanged files / shards are placed in --out-dir")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse verified existing model-moe3-L*.safetensors in --out-dir")
    ap.add_argument("--plan-only", action="store_true", help="print the plan and exit")
    ap.add_argument("--dry-run-unit", action="store_true", help="CPU unit tests (no GPU, no checkpoints)")
    ap.add_argument("--quality-tiles", type=int, default=4, help="--dry-run-unit: tiles checked against the 65,536-state optimum")
    ap.add_argument("--compare-4096", type=int, default=1, help="--dry-run-unit: tiles for the informational 4096-bucket ratio")
    ap.add_argument("--smoke", action="store_true", help="GPU smoke test of libpack_exl3_moe.so")
    ap.add_argument("--smoke-tiles", type=int, default=4096)
    args = ap.parse_args(argv)
    if args.suh_svh_mode is None:
        args.suh_svh_mode = "from-4bpw" if args.hessian_dir else "legacy"
    if args.svh_refine is None:
        args.svh_refine = 1 if args.hessian_dir else 0
    if args.dry_run_unit:
        return dry_run_unit(args)
    if args.smoke:
        return gpu_smoke(args)
    if not args.out_dir:
        ap.error("--out-dir is required for a conversion")
    if args.packer in ("gpu", "numpy") and np is None:
        ap.error("--packer %s needs NumPy" % args.packer)
    convert(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
