#!/usr/bin/env python3
"""pack_exl3_int8.py -- offline EXL3-INT8 (`mul24`, codebook id 3) trellis packer for magneto (Qwen4).

OFFLINE TOOLING ONLY: this never sits on the serving path (`magneto-serve` / `magneto-bench` stay pure C++/HIP).

What it implements (bit-exact mirror of `core/kernels/exl3_device.cuh` / `exl3_mul1_simt.hip` / `exl3_mul1_wmma.hip`):

  * the `mul24` codebook, for every 16-bit trellis state w16 in 0..65535:
        p      = (w16 * 0x00DCD12D) & 0xFFFFFFFF                 (v_mul_u32_u24)
        bsum   = sum of the 4 bytes of p                          (v_sad_u8)
        q_u8   = ((bsum + 3) >> 2) & 0xFF ;  q_i8 = q_u8 - 128
        W_trellis(w16) = 0.027069091796875 * q_i8                 (kMul24Alpha == kW4A8Alpha, exact in FP32)
  * the 16x16 trellis tile: 256 states, an `8 * K_BITS` uint32 word (= `16 * K_BITS` int16, little endian) circular
    MSB-first bit stream of `256 * K_BITS` bits.  State t (= lane * 8 + j) is the 16-bit window ENDING at stream bit
    ((t + 257) * K_BITS) mod (256 * K_BITS); its low K_BITS bits are stream chunk t.  Element map (lane l, j = 0..7)
    of codebook 3 (`mul24`, `kMul24 == true` in the kernels) = the wave32 WMMA B-fragment layout:
        k = 8 * (l >> 4) + j,   n = l & 15                                           (W_trellis[k, n])
    i.e. lane l's 8 states are 8 contiguous k of column `l & 15` (its `v_wmma_i32_16x16x16_iu8` B fragment as is).
    The bit stream / state windows are shared with codebook 2 (`mul1`, EXL3 v3), whose DIFFERENT element map
        k = (l & 3) * 2 + {0, 1, 8, 9}[j & 3],   n = (l >> 2) + 8 * (j >> 2)
    is never used for `mul24` tensors (`element_of_state_mul1` below exists only for the smoke test).
  * tensor layout `[K/16, N/16, 16 * K_BITS]` int16, `W_eff[K, N] = diag(suh) H128_K W_trellis H128_N diag(svh)`
    (H128 = block-128 Sylvester Hadamard / sqrt(128); K = in_features, N = out_features, HF weight is `[N, K]`).
  * exact Viterbi trellis quantization (65,536 states, 2^K_BITS branches per state, tail-biting via two passes) and
    packing for K_BITS in {3, 4, 5, 6, 8} (production: 4 for MoE / dense, 6 for QSA attention / lm_head; [P25-W4] 3 for
    routed MoE experts, see `tools/pack_qwen4_3bpw_moe.py` + the GPU packer `tools/pack_exl3_moe_gpu.hip`).
    KB = 3: s0 = (24 l - 13) mod 768 (always odd -> so in 1..31, never 0), windows span so + 21 + 16 <= 68 bits of 3
    circular words, all 24 words in lanes 0..23 (`m0` only).
  * a reference unpacker that ports `make_mul1_lane_map<KB>` + `extract_mul1_states<KB>` + `mul24_decode1_i8_u8`
    line by line (funnel shifts included) and is cross-checked against an independent circular bit reader.
  * bit-level ports of the `mul24` tile consumers (direct-register WMMA B fragment, shared-LDS tile slots, SIMT
    `sdot4` + `mul24_col_reduce`, and the masked 4 x `sdot4` over codebook-agnostic pre-packed activation words),
    each checked against the independently decoded 16x16 tile (`smoke_device_layouts`).

Usage:
    python3 tools/pack_exl3_int8.py --smoke-test             # bit-level checks + K=4 / K=6 end-to-end
    python3 tools/pack_exl3_int8.py --smoke-test --quick     # bit-level checks only (seconds)
    python3 tools/pack_exl3_int8.py --convert SRC --out DST  # HF BF16/F16/F32 safetensors dir -> EXL3-INT8 (NumPy)

Backends: pure Python (always; used for every bit-level check and for the single-tile exact Viterbi fallback) and
NumPy (optional; batched exact Viterbi used for matrices and `--convert`).  Compatible with Python >= 3.9.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import time
from itertools import chain, repeat

try:  # NumPy is optional: every bit-level check also runs in pure Python.
    import numpy as np
except Exception:  # pragma: no cover - ImportError or a broken install
    np = None

# ----------------------------------------------------------------------------------------------------------------
# Constants (must equal exl3_device.cuh)
# ----------------------------------------------------------------------------------------------------------------
MUL24 = 0x00DCD12D
ALPHA = 0.027069091796875  # kMul24Alpha == kW4A8Alpha == 4.0f * 0.00676727294921875f == 887 / 2^15
BETA = 0.0  # kMul24Beta
CODEBOOK_ID = 3  # Exl3LinearView::codebook for EXL3-INT8 `mul24` (2 = mul1)
SUPPORTED_BITS = (3, 4, 5, 6, 8)  # [P25-W4] 3 = `mul24` 3bpw routed MoE (96 B / tile)
INV_SQRT128 = 0.08838834764831845
M32 = 0xFFFFFFFF
STATES = 1 << 16


def f16_round(x: float) -> float:
    """Round a Python float to the nearest IEEE FP16 value (RN-even), returned as a Python float."""
    return struct.unpack("<e", struct.pack("<e", x))[0]


# ----------------------------------------------------------------------------------------------------------------
# mul24 codebook
# ----------------------------------------------------------------------------------------------------------------
def mul24_u8(w16: int) -> int:
    p = ((w16 & 0xFFFFFF) * MUL24) & M32
    bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
    return ((bsum + 3) >> 2) & 0xFF


LUT_U8 = [mul24_u8(w) for w in range(STATES)]
LUT_Q = [u - 128 for u in LUT_U8]  # q_i8 in [-128, 127]
LUT_EXACT = [ALPHA * q for q in LUT_Q]  # w_lut[w16] = 0.027069091796875 * q_i8 (double == FP32 exact)
_HALF_OF_Q = {q: f16_round(ALPHA * q) for q in range(-128, 128)}
LUT_F16 = [_HALF_OF_Q[q] for q in LUT_Q]  # what the FP16 device fallback (`mul24_decode2_f16`) produces
SIGMA_CB = math.sqrt(sum(v * v for v in LUT_F16) / STATES)  # RMS of the codebook (~1.0)

# ----------------------------------------------------------------------------------------------------------------
# 16x16 tile geometry
# ----------------------------------------------------------------------------------------------------------------
_JK = (0, 1, 8, 9)


def element_of_state(t: int):
    """State index t (= lane * 8 + j) -> (k, n) inside the 16x16 tile, codebook 3 (`mul24`, EXL3-INT8).

    WMMA B-fragment map (`kMul24 == true` in `exl3_device.cuh`; `rk_tbl` / `cn_tbl` of the reference loader):
    lane l (fr = l & 15, kh = l >> 4) owns B[k = 8 * kh + j][n = fr], j = 0..7.
    """
    lane, j = t >> 3, t & 7
    return 8 * (lane >> 4) + j, lane & 15


def element_of_state_mul1(t: int):
    """Codebook 2 (`mul1`, EXL3 v3) element map. NOT used by this packer (smoke-test comparisons only)."""
    lane, j = t >> 3, t & 7
    return (lane & 3) * 2 + _JK[j & 3], (lane >> 2) + 8 * (j >> 2)


def state_of_element(k: int, n: int) -> int:
    """Inverse of `element_of_state`, written independently: (k, n) -> state index t (= lane * 8 + j)."""
    return (n + 16 * (k >> 3)) * 8 + (k & 7)


STATE_KN = [element_of_state(t) for t in range(256)]
STATE_K = [k for k, _ in STATE_KN]
STATE_N = [n for _, n in STATE_KN]
assert sorted(STATE_KN) == [(k, n) for k in range(16) for n in range(16)], "tile map is not a bijection"
assert all(state_of_element(*STATE_KN[t]) == t for t in range(256)), "state_of_element is not the inverse map"


def window_start(t: int, kb: int) -> int:
    """First stream bit (MSB-first) of the 16-bit window of state t."""
    return ((t + 257) * kb - 16) % (256 * kb)


def tile_bitstring(words) -> str:
    return "".join(format(w & M32, "032b") for w in words)


def window_state(bits: str, start: int) -> int:
    n = len(bits)
    s = start % n
    return int((bits + bits)[s:s + 16], 2)


def pack_chunks_to_words(chunks, kb: int):
    """256 K-bit chunks (chunk 0 = stream MSB) -> 8 * kb uint32 words (MSB-first within each word)."""
    big = 0
    for c in chunks:
        big = (big << kb) | (c & ((1 << kb) - 1))
    nw = 8 * kb
    return [(big >> (32 * (nw - 1 - w))) & M32 for w in range(nw)]


def words_to_i16(words):
    """uint32 words -> little-endian int16 sequence [lo0, hi0, lo1, hi1, ...] (signed values)."""
    out = []
    for w in words:
        for h in (w & 0xFFFF, (w >> 16) & 0xFFFF):
            out.append(h - 65536 if h >= 32768 else h)
    return out


def i16_to_words(i16):
    return [(i16[2 * w] & 0xFFFF) | ((i16[2 * w + 1] & 0xFFFF) << 16) for w in range(len(i16) // 2)]


def states_from_words(words, kb: int):
    """Independent circular bit reader: 256 trellis states of a packed tile."""
    bits = tile_bitstring(words)
    return [window_state(bits, window_start(t, kb)) for t in range(256)]


# ----------------------------------------------------------------------------------------------------------------
# Line-by-line port of the device tile decode (`make_mul1_lane_map` + `load_tile_words` + `extract_mul1_states`)
# ----------------------------------------------------------------------------------------------------------------
def _funnel(hi: int, lo: int, s: int) -> int:
    """v_alignbit_b32: ((hi:lo) >> s)[31:0] for s in 0..31."""
    return (((hi << 32) | lo) >> s) & M32


def _lane_load(tp, lane: int, kb: int):
    if kb == 8:
        return tp[2 * lane], tp[2 * lane + 1]
    if kb == 3:  # [P25-W4] 24 words: lanes 24..31 load nothing (`(lane < 24u) ? tp[lane] : 0u`)
        return (tp[lane] if lane < 24 else 0), 0
    m0 = tp[lane]
    m1 = 0
    if kb == 5 and lane < 8:
        m1 = tp[lane + 32]
    elif kb == 6 and lane < 16:
        m1 = tp[lane + 32]
    return m0, m1


def lane_states(tp, kb: int):
    """Per-lane 8 state windows exactly as `extract_mul1_states<KB>` computes them (returns 32 x 8 ints)."""
    assert kb in SUPPORTED_BITS and len(tp) == 8 * kb
    m0s, m1s = [], []
    for lane in range(32):
        a, b = _lane_load(tp, lane, kb)
        m0s.append(a)
        m1s.append(b)
    out = []
    f = 0xFFFF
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
        else:  # kb 3 / 5 / 6: three circular words (kb 3: all 24 words live in m0 -> `__shfl(m0, w)`, no m1)
            nw, nbits = 8 * kb, 256 * kb
            e0 = (lane * 8 + 257) * kb
            s0 = (e0 - 16) % nbits
            q, so = s0 >> 5, s0 & 31
            w = []
            for t in range(3):
                i = q + t
                if i >= nw:
                    i -= nw
                src = i & 31
                w.append(m1s[src] if i >= 32 else m0s[src])
            s_0 = ((w[0] << so) & M32) | ((w[1] >> 1) >> (31 - so))
            s_1 = ((w[1] << so) & M32) | ((w[2] >> 1) >> (31 - so))
            if kb == 3:
                # Device form: so in {3, 11, 19, 27} -> the windows read only S1[31:27] = bits of W[1], so the third word
                # is never shuffled (`S1 = W[1] << so`, 2 x `__shfl(m0)`).
                assert so <= 27
                s_1 = (w[1] << so) & M32
                # windows at stream offsets 0, 3, ..., 21 -> shifts 48 - 3 j of (S0:S1)
                v = [(s_0 >> 16) & f, (s_0 >> 13) & f, (s_0 >> 10) & f, (s_0 >> 7) & f,
                     (s_0 >> 4) & f, (s_0 >> 1) & f, _funnel(s_0, s_1, 30) & f, _funnel(s_0, s_1, 27) & f]
            elif kb == 5:
                v = [(s_0 >> 16) & f, (s_0 >> 11) & f, (s_0 >> 6) & f, (s_0 >> 1) & f,
                     _funnel(s_0, s_1, 28) & f, _funnel(s_0, s_1, 23) & f, _funnel(s_0, s_1, 18) & f,
                     (s_1 >> 13) & f]
            else:  # kb == 6: windows at stream offsets 0, 6, ..., 42 -> shifts 48 - 6 j of (S0:S1)
                v = [(s_0 >> 16) & f, (s_0 >> 10) & f, (s_0 >> 4) & f, _funnel(s_0, s_1, 30) & f,
                     _funnel(s_0, s_1, 24) & f, _funnel(s_0, s_1, 18) & f, _funnel(s_0, s_1, 12) & f,
                     _funnel(s_0, s_1, 6) & f]
        out.append(v)
    return out


def unpack_tile_states(words, kb: int):
    ls = lane_states(words, kb)
    return [ls[t >> 3][t & 7] for t in range(256)]


def unpack_tile_q(words, kb: int):
    """Reference unpacker: packed tile -> 16x16 q_i8 matrix [k][n] (mul24_decode1_i8_u8 - 128)."""
    st = unpack_tile_states(words, kb)
    q = [[0] * 16 for _ in range(16)]
    for t in range(256):
        k, n = STATE_KN[t]
        q[k][n] = LUT_Q[st[t]]
    return q


# ----------------------------------------------------------------------------------------------------------------
# Hadamard-128 (Sylvester order, / sqrt(128))
# ----------------------------------------------------------------------------------------------------------------
def had128_sg_py(v):
    """Literal port of `had128_sg` (lane l owns elements 4l..4l+3, XOR-shuffle butterflies, * 1/sqrt(128))."""
    h = []
    for lane in range(32):
        x, y, z, w = v[4 * lane:4 * lane + 4]
        s0, d0, s1, d1 = x + y, x - y, z + w, z - w
        h.append([s0 + s1, d0 + d1, s0 - s1, d0 - d1])
    i = 1
    while i < 32:
        nxt = []
        for lane in range(32):
            hi = (lane & i) != 0
            p = h[lane ^ i]
            c = h[lane]
            nxt.append([(p[j] - c[j]) if hi else (c[j] + p[j]) for j in range(4)])
        h = nxt
        i <<= 1
    return [x * INV_SQRT128 for lane in range(32) for x in h[lane]]


if np is not None:
    _H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    H128 = np.ones((1, 1))
    for _ in range(7):
        H128 = np.kron(H128, _H2)
    H128 = H128 / math.sqrt(128.0)

    def had_rows(m):
        """Block-128 Hadamard along axis 0 (K) of a [K, N] matrix."""
        k, n = m.shape
        return np.einsum("ij,bjn->bin", H128, m.reshape(k // 128, 128, n)).reshape(k, n)

    def had_cols(m):
        """Block-128 Hadamard along axis 1 (N) of a [K, N] matrix."""
        k, n = m.shape
        return (m.reshape(k, n // 128, 128) @ H128).reshape(k, n)


# ----------------------------------------------------------------------------------------------------------------
# Exact Viterbi (tail-biting via two passes).  Cost recurrence over the 16-bit state space:
#   cost_t[s'] = min_{top in [0, 2^K)} cost_{t-1}[(top << (16-K)) | (s' >> K)] + (lut[s'] - target_t)^2
# `cost` is laid out as (2^K, 2^(16-K)) [top, low]; the min over `top` is the whole transition.
# Pass 1: free start / free end -> final state's low (16-K) bits f.  Pass 2: start low bits == f AND end low bits == f,
# which is exactly the tail-biting condition of the circular stream (state_{-1} == state_255).
# ----------------------------------------------------------------------------------------------------------------
def _viterbi_py_pass(target, kb, start_low, end_low, lut=None):
    lut = LUT_F16 if lut is None else lut
    nb, nt, big = 1 << (16 - kb), 1 << kb, 1e30
    if start_low is None:
        cost = [0.0] * STATES
    else:
        cost = [big] * STATES
        for top in range(nt):
            cost[top * nb + start_low] = 0.0
    hist = []
    for t in range(256):
        tv = target[t]
        cols = list(zip(*[cost[i * nb:(i + 1) * nb] for i in range(nt)]))
        m = list(map(min, cols))
        hist.append(bytes([c.index(v) for c, v in zip(cols, m)]))
        e = [(x - tv) * (x - tv) for x in lut]
        cost = [a + b for a, b in zip(chain.from_iterable(repeat(v, nt) for v in m), e)]
    if end_low is None:
        s_end = min(range(STATES), key=cost.__getitem__)
    else:
        s_end = min((top * nb + end_low for top in range(nt)), key=cost.__getitem__)
    chunks, states = [0] * 256, [0] * 256
    state = s_end
    for t in range(255, -1, -1):
        states[t] = state
        chunks[t] = state & (nt - 1)
        low = state >> kb
        state = (hist[t][low] << (16 - kb)) | low
    return chunks, states, s_end


def viterbi_tile_py(target, kb, lut=None):
    """Exact tail-biting Viterbi for ONE tile (256 targets in state order). Returns (chunks, states).
    `lut` (default `LUT_F16`): per-state reconstruction values the squared error is measured against ([P25-W4] the 3bpw
    packer's reference passes `LUT_EXACT`, the INT8 kernels' exact `alpha * q_i8`)."""
    nb = 1 << (16 - kb)
    _, _, s_end1 = _viterbi_py_pass(target, kb, None, None, lut)
    f_low = s_end1 & (nb - 1)
    chunks, states, _ = _viterbi_py_pass(target, kb, f_low, f_low, lut)
    return chunks, states


def _viterbi_np_pass(tgt, kb, lut, start_low, end_low):
    b_n = tgt.shape[0]
    nb, nt = 1 << (16 - kb), 1 << kb
    big = np.float32(1e30)
    ar = np.arange(b_n)
    if start_low is None:
        cost = np.zeros((b_n, STATES), np.float32)
    else:
        cost = np.full((b_n, STATES), big, np.float32)
        cost.reshape(b_n, nt, nb)[ar, :, start_low] = 0.0
    bp = np.empty((256, b_n, nb), np.uint8)
    lutr = lut[None, :]
    for t in range(256):
        c3 = cost.reshape(b_n, nt, nb)
        bp[t] = c3.argmin(axis=1)
        m = c3.min(axis=1)
        d = lutr - tgt[:, t:t + 1]
        cost = np.repeat(m, nt, axis=1) + d * d
    if end_low is None:
        s_end = cost.argmin(axis=1).astype(np.int64)
    else:
        s_end = cost.reshape(b_n, nt, nb)[ar, :, end_low].argmin(axis=1).astype(np.int64) * nb + end_low
    chunks = np.empty((b_n, 256), np.int64)
    states = np.empty((b_n, 256), np.int64)
    state = s_end.copy()
    for t in range(255, -1, -1):
        states[:, t] = state
        chunks[:, t] = state & (nt - 1)
        low = state >> kb
        top = bp[t][ar, low].astype(np.int64)
        state = (top << (16 - kb)) | low
    return chunks, states, s_end


def viterbi_tiles_np(tgt, kb, lut_values=None):
    """Exact tail-biting Viterbi for a batch of tiles. tgt: float32 [B, 256] (state order). -> (chunks, states) int64.
    `lut_values` (default `LUT_F16`): see `viterbi_tile_py`."""
    lut = np.array(LUT_F16 if lut_values is None else lut_values, dtype=np.float32)
    nb = 1 << (16 - kb)
    _, _, s_end1 = _viterbi_np_pass(tgt, kb, lut, None, None)
    f_low = s_end1 & (nb - 1)
    chunks, states, _ = _viterbi_np_pass(tgt, kb, lut, f_low, f_low)
    return chunks, states


def pack_chunks_np(chunks, kb):
    """int64 [B, 256] chunks -> int16 [B, 16 * kb] (little-endian halves of MSB-first uint32 words)."""
    b_n = chunks.shape[0]
    shifts = np.arange(kb - 1, -1, -1, dtype=np.int64)
    bits = ((chunks[:, :, None] >> shifts[None, None, :]) & 1).astype(np.uint8).reshape(b_n, 256 * kb)
    stream = np.packbits(bits, axis=1)  # byte j == stream bits 8j..8j+7 (MSB first)
    halves = stream.view(">u2").reshape(b_n, -1, 2)  # per uint32 word: (hi16, lo16) in stream order
    return np.ascontiguousarray(halves[:, :, ::-1]).reshape(b_n, 16 * kb).astype("<u2").view("<i2")


# ----------------------------------------------------------------------------------------------------------------
# Matrix quantization (NumPy)
# ----------------------------------------------------------------------------------------------------------------
def quantize_matrix_np(w_hf, kb, seed=0, tile_batch=64, verbose=False):
    """HF weight [N, K] (float) -> EXL3-INT8 tensors + reconstruction metrics.

    W_eff[K, N] = diag(suh) H128_K W_trellis H128_N diag(svh);  suh = random +-1,  svh = per-column RMS / sigma_cb
    (rounded to FP16 BEFORE the target W_trellis = H128_K diag(suh) W_eff diag(1/svh) H128_N is formed).
    """
    assert np is not None, "NumPy is required for matrix quantization"
    assert kb in SUPPORTED_BITS
    n_dim, k_dim = w_hf.shape
    assert k_dim % 128 == 0 and n_dim % 128 == 0, "K and N must be multiples of 128"
    w_eff = np.asarray(w_hf, dtype=np.float64).T.copy()  # [K, N]
    rng = np.random.default_rng(seed)
    suh = rng.choice(np.array([-1.0, 1.0]), size=k_dim).astype(np.float16)
    a = suh.astype(np.float64)[:, None] * w_eff
    rms = np.sqrt(np.mean(a * a, axis=0)) / SIGMA_CB
    svh = rms.astype(np.float16)
    svh[(svh == 0) | ~np.isfinite(svh)] = np.float16(1.0)
    b = a / svh.astype(np.float64)[None, :]
    w_t = had_cols(had_rows(b))  # [K, N] target in trellis domain
    kt, nt = k_dim // 16, n_dim // 16
    tiles = w_t.reshape(kt, 16, nt, 16).transpose(0, 2, 1, 3).reshape(kt * nt, 16, 16)
    ki, ni = np.array(STATE_K), np.array(STATE_N)
    tgt = tiles[:, ki, ni].astype(np.float32)  # [kt*nt, 256] in state order
    trellis = np.empty((kt * nt, 16 * kb), np.int16)
    states = np.empty((kt * nt, 256), np.int64)
    t0 = time.time()
    for s in range(0, kt * nt, tile_batch):
        e = min(s + tile_batch, kt * nt)
        ch, st = viterbi_tiles_np(tgt[s:e], kb)
        trellis[s:e] = pack_chunks_np(ch, kb)
        states[s:e] = st
        if verbose:
            print(f"    tiles {e}/{kt * nt}  ({time.time() - t0:.1f}s)", flush=True)
    lut_f16 = np.array(LUT_F16, dtype=np.float64)
    hat_tiles = np.empty((kt * nt, 16, 16))
    hat_tiles[:, ki, ni] = lut_f16[states]
    w_t_hat = hat_tiles.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(k_dim, n_dim)
    w_eff_hat = suh.astype(np.float64)[:, None] * had_rows(had_cols(w_t_hat)) * svh.astype(np.float64)[None, :]
    num = float(np.sum(w_eff * w_eff_hat))
    den = math.sqrt(float(np.sum(w_eff * w_eff)) * float(np.sum(w_eff_hat * w_eff_hat)))
    cos = num / den if den > 0 else 1.0
    rel = math.sqrt(float(np.sum((w_eff - w_eff_hat) ** 2)) / max(float(np.sum(w_eff * w_eff)), 1e-300))
    return {
        "trellis": trellis.reshape(kt, nt, 16 * kb), "suh": suh, "svh": svh, "states": states,
        "w_eff": w_eff, "w_eff_hat": w_eff_hat, "w_t_hat": w_t_hat, "cos": cos, "rel_l2": rel,
    }


def unpack_matrix_q(trellis, k_dim, n_dim, kb):
    """Reference unpack of `[K/16, N/16, 16*kb]` int16 via the lane-port -> q_i8 matrix [K, N] (list of lists)."""
    kt, nt = k_dim // 16, n_dim // 16
    q = [[0] * n_dim for _ in range(k_dim)]
    for a in range(kt):
        for b in range(nt):
            words = i16_to_words([int(x) for x in trellis[a][b]])
            tq = unpack_tile_q(words, kb)
            for k in range(16):
                row = q[a * 16 + k]
                for n in range(16):
                    row[b * 16 + n] = tq[k][n]
    return q


# ----------------------------------------------------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------------------------------------------------
def _ok(msg):
    print(f"  [ok] {msg}", flush=True)


def smoke_bit_level(seed=1234):
    rnd = random.Random(seed)
    # -- codebook identity ------------------------------------------------------------------------------------
    assert ALPHA == 0.027069091796875 == 4.0 * 0.00676727294921875 == 887.0 / 32768.0, "ALPHA != kMul24Alpha"
    assert BETA == 0.0
    for q in range(-128, 128):  # alpha * q_i8 is exact in FP32 (887 * 128 < 2^24)
        assert struct.unpack("<f", struct.pack("<f", ALPHA * q))[0] == ALPHA * q
    assert min(LUT_U8) >= 0 and max(LUT_U8) <= 255
    for w in (0, 1, 2, 0x1234, 0x7FFF, 0x8000, 0xFFFF):  # spot-check the spec formula spelled out
        p = (w * 0x00DCD12D) & 0xFFFFFFFF
        bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
        assert LUT_EXACT[w] == 0.027069091796875 * (((bsum + 3) >> 2) - 128)
    if np is not None:
        w = np.arange(STATES, dtype=np.uint64)
        p = ((w & np.uint64(0xFFFFFF)) * np.uint64(MUL24)) & np.uint64(M32)
        bs = (p & np.uint64(0xFF)) + ((p >> np.uint64(8)) & np.uint64(0xFF)) + \
             ((p >> np.uint64(16)) & np.uint64(0xFF)) + ((p >> np.uint64(24)) & np.uint64(0xFF))
        u8 = ((bs + np.uint64(3)) >> np.uint64(2)) & np.uint64(0xFF)
        assert np.array_equal(u8.astype(np.int64), np.array(LUT_U8, dtype=np.int64)), "numpy codebook mismatch"
        lut = ALPHA * (u8.astype(np.int64) - 128).astype(np.float64)
        assert np.array_equal(lut, np.array(LUT_EXACT)), "LUT_EXACT mismatch"
        assert np.array_equal(lut.astype(np.float16).astype(np.float64), np.array(LUT_F16)), "FP16 LUT mismatch"
    assert 0.5 < SIGMA_CB < 2.0, SIGMA_CB  # unit-variance-ish Gaussian codebook (sum of 4 bytes), sanity only
    _ok(f"mul24 codebook: 65536 states bit-exact, alpha == 887/2^15, sigma_cb = {SIGMA_CB:.4f}")

    # -- Hadamard-128 -----------------------------------------------------------------------------------------
    v = [rnd.gauss(0.0, 1.0) for _ in range(128)]
    h = had128_sg_py(v)
    h2 = had128_sg_py(h)
    assert max(abs(a - b) for a, b in zip(v, h2)) < 1e-12, "H128 is not an involution"
    assert abs(sum(a * a for a in h) - sum(a * a for a in v)) < 1e-9, "H128 is not orthonormal"
    if np is not None:
        assert np.max(np.abs(H128 @ np.array(v) - np.array(h))) < 1e-12, "Sylvester kron != had128_sg"
        assert np.max(np.abs(H128 @ H128 - np.eye(128))) < 1e-12
    for i in (0, 1, 5, 127):  # H[i][j] = (-1)^popcount(i & j) / sqrt(128)
        e = [0.0] * 128
        e[i] = 1.0
        col = had128_sg_py(e)
        for j in range(128):
            assert abs(col[j] - ((-1.0) ** bin(i & j).count("1")) * INV_SQRT128) < 1e-14
    _ok("Hadamard-128: Sylvester order, orthonormal involution, == port of `had128_sg`")

    # -- lane port vs independent circular reader, pack/unpack round trip -----------------------------------
    for kb in SUPPORTED_BITS:
        nw = 8 * kb
        for trial in range(6):
            chunks = [rnd.getrandbits(kb) for _ in range(256)]
            words = pack_chunks_to_words(chunks, kb)
            assert len(words) == nw
            # raw random words as well (any 256*K bit pattern is a valid tile)
            for tile_words in (words, [rnd.getrandbits(32) for _ in range(nw)]):
                ref = states_from_words(tile_words, kb)
                lanes = lane_states(tile_words, kb)
                for t in range(256):
                    assert lanes[t >> 3][t & 7] == ref[t], f"K={kb}: lane port != circular reader at state {t}"
                i16 = words_to_i16(tile_words)
                assert len(i16) == 16 * kb and i16_to_words(i16) == tile_words
            ref = states_from_words(words, kb)
            for t in range(256):  # low K bits of state t are stream chunk t
                assert ref[t] & ((1 << kb) - 1) == chunks[t]
                if t >= 1:  # trellis recurrence
                    assert ref[t] == ((ref[t - 1] << kb) | chunks[t]) & 0xFFFF
            assert ref[0] == ((ref[255] << kb) | chunks[0]) & 0xFFFF  # circular wrap (tail-biting)
            if np is not None:
                packed = pack_chunks_np(np.array([chunks], dtype=np.int64), kb)[0]
                assert [int(x) for x in packed] == words_to_i16(words), f"K={kb}: numpy pack != big-int pack"
    _ok("K in {3,4,5,6,8}: lane/funnel-shift decode (incl. KB=6: s0 = 48l-10 mod 1536, KB=3: s0 = 24l-13 mod 768) == "
        "circular bit reader; pack/unpack, trellis recurrence and wraparound bit-exact")
    smoke_kb3_geometry(rnd)
    return rnd


def smoke_kb3_geometry(rnd):
    """[P25-W4] KB = 3 corner cases of `make_mul1_lane_map<3u>` / `extract_mul1_states<3u>` (96-byte tiles)."""
    kb, nw, nbits = 3, 24, 768
    sos = []
    for lane in range(32):
        e0 = (lane * 8 + 257) * kb
        s0 = (e0 - 16) % nbits
        assert s0 == (24 * lane - 13) % nbits
        so = s0 & 31
        sos.append(so)
        assert so != 0 and so % 2 == 1, "KB=3: so is always odd (never the shift-by-32 corner)"
        assert so + 21 + 16 <= 68 <= 96, "KB=3: the 8 windows must fit 3 words"
        assert so in (3, 11, 19, 27) and so + 21 + 16 <= 64, "KB=3: windows end inside W[1] (2 shuffles suffice)"
        q = s0 >> 5
        assert all(((q + t) % nw) < 24 for t in range(3)), "KB=3: every word index is a valid m0 lane"
    # The (W[1] >> 1) >> (31 - so) form equals W[1] >> (32 - so) for so in 1..31 and is 0 (not UB) for so == 0.
    for so in range(32):
        for w1 in (0, 1, 0x80000000, M32, rnd.getrandbits(32)):
            want = 0 if so == 0 else (w1 >> (32 - so))
            assert ((w1 >> 1) >> (31 - so)) == want
    # Edge bit patterns: all-zero, all-one, alternating, single bits at every word boundary, plus random tiles.
    pats = [[0] * nw, [M32] * nw, [0xAAAAAAAA] * nw, [0x55555555] * nw, [0x92492492] * nw, [0x49249249] * nw]
    for w in range(nw):
        for bit in (0, 1, 30, 31):
            t = [0] * nw
            t[w] = 1 << bit
            pats.append(t)
    pats += [[rnd.getrandbits(32) for _ in range(nw)] for _ in range(64)]
    for words in pats:
        ref = states_from_words(words, kb)
        lanes = lane_states(words, kb)
        assert all(lanes[t >> 3][t & 7] == ref[t] for t in range(256)), "KB=3 lane port != circular reader"
        for t in range(256):
            assert ref[t] == ((ref[t - 1] << kb) | (ref[t] & 7)) & 0xFFFF  # t = 0 wraps to state 255
    _ok(f"KB=3 geometry: so in {sorted(set(sos))[:4]}..{max(sos)} (odd, never 0), span <= 68 bits, {len(pats)} edge / "
        "random 96-byte tiles bit-exact, circular wrap state_0 = (state_255 << 3 | c0)")


def _s8(b: int) -> int:
    return b - 256 if b >= 128 else b


def _dot4(a_word: int, w_word: int, acc: int, w_signed: bool) -> int:
    """v_dot4_i32_iu8: acc + sum of 4 x (signed activation byte) * (unsigned | signed weight byte)."""
    for i in range(4):
        w = (w_word >> (8 * i)) & 0xFF
        acc += _s8((a_word >> (8 * i)) & 0xFF) * (_s8(w) if w_signed else w)
    return acc


def smoke_device_layouts(rnd):
    """Bit-level ports of the `mul24` (`kMul24 == true`) tile consumers in `core/kernels`, each checked against the
    16x16 tile decoded INDEPENDENTLY (circular bit reader + `state_of_element`; no lane code, no STATE_KN)."""
    for lane in range(32):
        for j in range(8):
            assert STATE_KN[lane * 8 + j] == (8 * (lane >> 4) + j, lane & 15), "not the WMMA B-fragment map"
    same = [t for t in range(256) if element_of_state(t) == element_of_state_mul1(t)]
    assert len(same) == 8, f"mul24 vs mul1 element maps agree on {len(same)} states (expected 8 of 256)"

    def col_reduce(acc):
        """`mul24_col_reduce` + the quad-owner epilogue stores every SIMT kernel shares with `mul1`."""
        t = [acc[l] + acc[l ^ 16] for l in range(32)]  # __shfl_xor(16): both k-halves of column l & 15
        a0 = [t[l >> 2] for l in range(32)]  # __shfl(t, lane >> 2)
        a1 = [t[(l >> 2) + 8] for l in range(32)]  # __shfl(t, (lane >> 2) + 8)
        sm = [None] * 16
        for l in range(0, 32, 4):  # (lane & 3) == 0 owners
            sm[l >> 2], sm[(l >> 2) + 8] = a0[l], a1[l]
        return sm

    for kb in SUPPORTED_BITS:
        for _ in range(3):
            words = [rnd.getrandbits(32) for _ in range(8 * kb)]
            ref = states_from_words(words, kb)
            q_u8 = [[LUT_U8[ref[state_of_element(k, n)]] for n in range(16)] for k in range(16)]  # [k][n], independent
            assert unpack_tile_q(words, kb) == [[u - 128 for u in row] for row in q_u8], f"K={kb}: reference unpacker"

            lanes = lane_states(words, kb)  # port of `extract_mul1_states<KB>`
            lq = [[LUT_U8[v] for v in lanes[l]] for l in range(32)]
            # `tile_decode_i8x2<KB, true>`: q[i] = decoded states (2i, 2i + 1) of the lane
            pair = [[lq[l][2 * i] | (lq[l][2 * i + 1] << 8) for i in range(4)] for l in range(32)]

            # (1) `tile_decode_wmma_b_i8<KB, true>` / signed `w4_tile_decode_wmma_b` / FP16 `exl3_m24_a_frag`:
            #     the lane's own 8 states are its fragment [k = fk .. fk + 7][n = fr], zero shuffles.
            bfrag = [(pair[l][0] | (pair[l][1] << 16), pair[l][2] | (pair[l][3] << 16)) for l in range(32)]
            for l in range(32):
                fr, fk = l & 15, 8 * (l >> 4)
                got = [(bfrag[l][i >> 2] >> (8 * (i & 3))) & 0xFF for i in range(8)]
                assert got == [q_u8[fk + i][fr] for i in range(8)], f"K={kb}: lane {l} is not its WMMA B fragment"

            # (2) `tile_decode_store_lds_i8<KB, true>`: slot `dst_w[fr][kh * 2 .. kh * 2 + 1]`, read back as one uint2.
            dst = [[None] * 6 for _ in range(16)]
            for l in range(32):
                fr, kw2 = l & 15, (l >> 4) * 2
                dst[fr][kw2], dst[fr][kw2 + 1] = bfrag[l]
            for fr in range(16):
                for kh in range(2):
                    got = [(dst[fr][kh * 2 + (i >> 2)] >> (8 * (i & 3))) & 0xFF for i in range(8)]
                    assert got == [q_u8[8 * kh + i][fr] for i in range(8)], f"K={kb}: LDS tile slot ({fr}, {kh})"

            # (3) row-major reconstruct stores (`exl3_reconstruct_*`): element i of lane l -> [kq + i][nq].
            rec = [[None] * 16 for _ in range(16)]
            for l in range(32):
                for i in range(8):
                    rec[(l >> 4) * 8 + i][l & 15] = lq[l][i]
            assert rec == q_u8, f"K={kb}: reconstruct store map"

            # One tile of int8 activations a[k] and the exact integer column dots (offset-binary and signed weights).
            a = [rnd.randrange(-127, 128) for _ in range(16)]
            ab = [x & 0xFF for x in a]
            want_u = [sum(a[k] * q_u8[k][n] for k in range(16)) for n in range(16)]
            want_s = [sum(a[k] * (q_u8[k][n] - 128) for k in range(16)) for n in range(16)]

            # (4) `w4_sdot_one<KB, true>` (+ FP16 `exl3_dot_one` index pattern): plain activation bytes, one 8-byte
            #     load at k0 = 8 * (lane >> 4), 2 x sdot4 into ONE accumulator, then `mul24_col_reduce`.
            acc = []
            for l in range(32):
                k0 = 8 * (l >> 4)
                ax_lo = sum(ab[k0 + i] << (8 * i) for i in range(4))
                ax_hi = sum(ab[k0 + 4 + i] << (8 * i) for i in range(4))
                acc.append(_dot4(ax_hi, bfrag[l][1], _dot4(ax_lo, bfrag[l][0], 0, False), False))
            assert col_reduce(acc) == want_u, f"K={kb}: SIMT sdot4 + col_reduce"

            # (5) `w4_m24_sdot_tiles_gpacked`: codebook-agnostic pre-packed words written by `had_quant_m1`
            #     (port of `w4_had128_quant_reg_packed_256<.., kPack = true>`: quad lane rk owns bytes 4 rk .. 4 rk + 3).
            pk = [sum(ab[4 * rk + i] << (8 * i) for i in range(4)) for rk in range(4)]
            ap = [0] * 4
            for rk in range(2):
                other = pk[rk ^ 2]  # __shfl_xor(pk, 2)
                ap[rk * 2] = (pk[rk] & 0xFFFF) | ((other & 0xFFFF) << 16)
                ap[rk * 2 + 1] = (pk[rk] >> 16) | (other & 0xFFFF0000)
            for i in range(4):
                assert [(ap[i] >> (8 * b)) & 0xFF for b in range(4)] == \
                    [ab[2 * i], ab[2 * i + 1], ab[2 * i + 8], ab[2 * i + 9]], "pre-packed activation word layout"
            for signed in (False, True):  # offset-binary q_u8, and two's-complement q_i8 == q_u8 ^ 0x80 (zero-sum_a)
                acc = []
                for l in range(32):
                    ksh = (l >> 4) * 16  # this lane's byte pair inside each packed word
                    s = 0
                    for i in range(4):
                        w = pair[l][i] ^ (0x8080 if signed else 0)
                        s = _dot4(ap[i], (w << ksh) & M32, s, signed)
                    acc.append(s)
                assert col_reduce(acc) == (want_s if signed else want_u), f"K={kb}: masked 4 x sdot4 (signed={signed})"
    _ok("mul24 WMMA B-fragment element map (differs from mul1 on 248 / 256 states): direct B fragment, LDS tile "
        "slots, reconstruct stores, SIMT sdot4 + col_reduce and masked pre-packed sdot4 == independent tile decode")


def min_cos(kb):
    """Smoke-test cosine floor: 3 bpw Gaussian tiles land at rel_l2 ~0.145 (cos ~0.989); 4+ bpw clear 0.99."""
    return 0.98 if kb == 3 else 0.99


def _tile_cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return num / den


def smoke_end_to_end(kb, seed, tile_batch=64):
    """Hadamard-128 + exact Viterbi + pack -> [K/16, N/16, 16*kb] int16 -> bit-exact unpack + inverse Hadamard."""
    k_dim = n_dim = 128
    t0 = time.time()
    rng = np.random.default_rng(seed + kb)
    w = rng.standard_normal((n_dim, k_dim)) * 0.02  # HF [N, K]
    w *= (1.0 + 4.0 * (rng.random(k_dim) < 0.03))[None, :]  # a few outlier input channels
    w += 0.01 * np.outer(rng.standard_normal(n_dim), rng.standard_normal(k_dim))  # low-rank structure
    r = quantize_matrix_np(w, kb, seed=seed, tile_batch=tile_batch)
    kt, nt = k_dim // 16, n_dim // 16
    assert r["trellis"].shape == (kt, nt, 16 * kb) and r["trellis"].dtype == np.int16
    # (1) independent bit reader: packed stream states == Viterbi path states (valid circular / tail-biting stream)
    for a in range(kt):
        for b in range(nt):
            words = i16_to_words([int(x) for x in r["trellis"][a, b]])
            assert states_from_words(words, kb) == [int(x) for x in r["states"][a * nt + b]], \
                f"K={kb}: tile ({a},{b}) is not a valid circular stream"
    # (2) reference unpacker (lane port) == state-based reconstruction, bit exact
    q = unpack_matrix_q(r["trellis"], k_dim, n_dim, kb)
    lut_q = np.array(LUT_Q, dtype=np.int64)
    st = r["states"].reshape(kt, nt, 256)
    q_ref = np.empty((k_dim, n_dim), np.int64)
    for a in range(kt):
        for b in range(nt):
            for t in range(256):
                k, n = STATE_KN[t]
                q_ref[a * 16 + k, b * 16 + n] = lut_q[st[a, b, t]]
    assert np.array_equal(np.array(q, dtype=np.int64), q_ref), f"K={kb}: unpack != state reconstruction"
    # (3) inverse transform of the UNPACKED stream reproduces W_eff_hat; cosine / error vs the original W_eff
    w_t_hat = np.array([[f16_round(ALPHA * v) for v in row] for row in q])
    suh, svh = r["suh"].astype(np.float64), r["svh"].astype(np.float64)
    w_eff_hat = suh[:, None] * had_rows(had_cols(w_t_hat)) * svh[None, :]
    assert np.allclose(w_eff_hat, r["w_eff_hat"], rtol=0, atol=1e-12)
    w_eff = r["w_eff"]
    cos = float(np.sum(w_eff * w_eff_hat) / math.sqrt(np.sum(w_eff ** 2) * np.sum(w_eff_hat ** 2)))
    rel = math.sqrt(float(np.sum((w_eff - w_eff_hat) ** 2) / np.sum(w_eff ** 2)))
    assert cos > min_cos(kb), f"K={kb}: cosine {cos:.5f} <= {min_cos(kb)}"
    _ok(f"K={kb} end-to-end [{k_dim}x{n_dim}] NumPy exact Viterbi: cos = {cos:.5f}, rel_l2 = {rel:.4f}, "
        f"trellis {tuple(r['trellis'].shape)} int16, bit-exact unpack ({time.time() - t0:.1f}s)")


def smoke_single_tile_pure(kb, rnd):
    """Pure-Python fallback (no NumPy): exact tail-biting Viterbi on ONE tile + bit-exact pack/unpack."""
    t0 = time.time()
    tile = [[rnd.gauss(0.0, SIGMA_CB) for _ in range(16)] for _ in range(16)]
    target = [tile[STATE_K[t]][STATE_N[t]] for t in range(256)]
    chunks, states = viterbi_tile_py(target, kb)
    words = pack_chunks_to_words(chunks, kb)
    assert states_from_words(words, kb) == states, f"K={kb}: packed stream != Viterbi path (tail-biting broken)"
    q = unpack_tile_q(words, kb)
    got = [f16_round(ALPHA * q[STATE_K[t]][STATE_N[t]]) for t in range(256)]
    assert got == [LUT_F16[s] for s in states]
    cos = _tile_cos(target, got)
    assert cos > min_cos(kb), f"K={kb}: tile cosine {cos:.5f} <= {min_cos(kb)}"
    i16 = words_to_i16(words)
    assert len(i16) == 16 * kb
    _ok(f"K={kb} single 16x16 tile, pure-Python exact Viterbi: cos = {cos:.5f}, bit-exact unpack ({time.time() - t0:.1f}s)")


def smoke_test(quick=False):
    t0 = time.time()
    print(f"EXL3-INT8 packer smoke test (NumPy: {'yes, ' + np.__version__ if np is not None else 'no -> pure Python'})")
    rnd = smoke_bit_level()
    smoke_device_layouts(rnd)
    if not quick:
        for kb in (3, 4, 6):
            if np is not None:
                smoke_end_to_end(kb, seed=7)
            else:
                smoke_single_tile_pure(kb, rnd)
                print("  [skip] matrix end-to-end needs NumPy (batched Viterbi); Hadamard checked above")
    if quick:
        mode = "bit-level checks only (--quick: Viterbi / end-to-end NOT run)"
    elif np is None:
        mode = "pure-Python mode: bit-level checks + single-tile Viterbi; 128x128 Hadamard+Viterbi matrix end-to-end SKIPPED (no NumPy)"
    else:
        mode = "full: bit-level checks + NumPy end-to-end (K=3, K=4, K=6)"
    print(f"SMOKE TEST PASSED [{mode}] ({time.time() - t0:.1f}s)")
    return 0


# ----------------------------------------------------------------------------------------------------------------
# Minimal safetensors IO (header JSON + raw bytes) and checkpoint conversion
# ----------------------------------------------------------------------------------------------------------------
_ST_SIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


class StFile:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n).decode("utf-8"))
            self.base = 8 + n
        self.header.pop("__metadata__", None)

    def names(self):
        return list(self.header.keys())

    def read(self, name):
        info = self.header[name]
        b, e = info["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + b)
            return info["dtype"], list(info["shape"]), f.read(e - b)


def st_to_f64(dtype, shape, raw):
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        a = u.view(np.float32).astype(np.float64)
    elif dtype == "F16":
        a = np.frombuffer(raw, dtype="<f2").astype(np.float64)
    elif dtype == "F32":
        a = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    else:
        raise ValueError(f"cannot quantize a {dtype} tensor (dequantize to BF16/F16/F32 first)")
    return a.reshape(shape)


class ShardWriter:
    def __init__(self, out_dir, max_bytes):
        self.out_dir, self.max_bytes = out_dir, max_bytes
        self.cur, self.cur_bytes, self.files, self.wmap = {}, 0, [], {}

    def add(self, name, dtype, shape, raw):
        if self.cur and self.cur_bytes + len(raw) > self.max_bytes:
            self.flush()
        self.cur[name] = (dtype, shape, raw)
        self.cur_bytes += len(raw)

    def flush(self):
        if not self.cur:
            return
        fn = f"model-{len(self.files) + 1:05d}.safetensors"
        header, off = {"__metadata__": {"format": "pt"}}, 0
        for name, (dtype, shape, raw) in self.cur.items():
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
            off += len(raw)
            self.wmap[name] = fn
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - len(hb) % 8) % 8)
        with open(os.path.join(self.out_dir, fn), "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for _, (_, _, raw) in self.cur.items():
                f.write(raw)
        self.files.append(fn)
        self.cur, self.cur_bytes = {}, 0

    def close(self):
        self.flush()
        total = len(self.files)
        final = {}
        for i, fn in enumerate(self.files, 1):
            nf = f"model-{i:05d}-of-{total:05d}.safetensors"
            os.replace(os.path.join(self.out_dir, fn), os.path.join(self.out_dir, nf))
            final[fn] = nf
        wm = {k: final[v] for k, v in self.wmap.items()}
        with open(os.path.join(self.out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f, indent=1)


LINEAR_LEAVES = ("lm_head", "in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                 "index_qk_proj", "gate_proj", "up_proj", "down_proj", "fc_embedding", "fc_hidden")
DEFAULT_BITS_RULES = [(r"(^|\.)lm_head$", 6), (r"self_attn\.", 6)]  # QSA attention / lm_head -> 6, MoE / dense -> 4


def is_linear_weight(name, shape):
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    return name[:-7].rsplit(".", 1)[-1] in LINEAR_LEAVES


def bits_for(base, rules, default_bits):
    for pat, kb in rules:
        if re.search(pat, base):
            return kb
    return default_bits


def convert(args):
    if np is None:
        print("error: --convert requires NumPy (the pure-Python path is only used for the smoke test)", file=sys.stderr)
        return 2
    src, dst = args.convert, args.out
    if not dst:
        print("error: --out DIR is required with --convert", file=sys.stderr)
        return 2
    os.makedirs(dst, exist_ok=True)
    rules = []
    for r in args.bits_rule or []:
        pat, _, kb = r.rpartition("=")
        rules.append((pat, int(kb)))
    rules += DEFAULT_BITS_RULES
    for _, kb in rules:
        assert kb in SUPPORTED_BITS, f"unsupported k_bits {kb}"
    files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    if not files:
        print(f"error: no .safetensors in {src}", file=sys.stderr)
        return 2
    writer = ShardWriter(dst, int(args.shard_gib * (1 << 30)))
    bits_sum, params, n_lin = 0.0, 0, 0
    for fn in files:
        sf = StFile(os.path.join(src, fn))
        for name in sf.names():
            dtype, shape, raw = sf.read(name)
            if not is_linear_weight(name, shape) or args.max_tensors and n_lin >= args.max_tensors:
                writer.add(name, dtype, shape, raw)
                continue
            n_dim, k_dim = shape
            if k_dim % 128 or n_dim % 128:
                print(f"  skip {name}: {shape} not a multiple of 128", file=sys.stderr)
                writer.add(name, dtype, shape, raw)
                continue
            base = name[:-7]
            kb = bits_for(base, rules, args.bits)
            print(f"[{n_lin + 1}] {base}  [{n_dim}, {k_dim}]  K_BITS={kb}", flush=True)
            r = quantize_matrix_np(st_to_f64(dtype, shape, raw), kb, seed=args.seed + n_lin,
                                   tile_batch=args.tile_batch, verbose=args.verbose)
            print(f"    cos = {r['cos']:.5f}  rel_l2 = {r['rel_l2']:.4f}", flush=True)
            writer.add(base + ".trellis", "I16", list(r["trellis"].shape), r["trellis"].astype("<i2").tobytes())
            writer.add(base + ".suh", "F16", [k_dim], r["suh"].astype("<f2").tobytes())
            writer.add(base + ".svh", "F16", [n_dim], r["svh"].astype("<f2").tobytes())
            writer.add(base + ".mul24", "I32", [0], b"")  # codebook marker (EXL3-INT8, codebook id 3)
            bits_sum += kb * n_dim * k_dim
            params += n_dim * k_dim
            n_lin += 1
    writer.close()
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if os.path.isfile(p) and not f.endswith(".safetensors") and f != "model.safetensors.index.json":
            shutil.copy2(p, os.path.join(dst, f))
    cfg_path = os.path.join(dst, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        # NOTE: no "codebook" key on purpose: `models/qwen4/src/config.cpp` currently rejects any codebook other than
        # "mul1". The loader detects EXL3-INT8 per tensor from the `<prefix>.mul24` marker this tool writes.
        cfg["quantization_config"] = {"quant_method": "exl3", "bits": round(bits_sum / params, 4) if params else 0.0,
                                      "magneto_codebook_id": CODEBOOK_ID}
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
    print(f"done: {n_lin} linears packed, avg {bits_sum / params if params else 0:.3f} bpw (trellis bits/weight)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke-test", action="store_true", help="run the self-test and exit")
    ap.add_argument("--quick", action="store_true", help="with --smoke-test: bit-level checks only")
    ap.add_argument("--convert", metavar="SRC_DIR", help="HF safetensors dir (BF16/F16/F32) to convert")
    ap.add_argument("--out", metavar="DST_DIR", help="output directory for --convert")
    ap.add_argument("--bits", type=int, default=4, choices=SUPPORTED_BITS, help="default K_BITS (MoE / dense)")
    ap.add_argument("--bits-rule", action="append", metavar="REGEX=K", help="K_BITS override by tensor base name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile-batch", type=int, default=64)
    ap.add_argument("--shard-gib", type=float, default=4.0)
    ap.add_argument("--max-tensors", type=int, default=0, help="debug: quantize only the first N linears")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke_test:
        return smoke_test(quick=args.quick)
    if args.convert:
        return convert(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
