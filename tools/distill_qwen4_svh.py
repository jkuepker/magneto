#!/usr/bin/env python3
"""distill_qwen4_svh.py -- [P27-C] offline per-layer `svh` (column-scale) distillation of a Qwen4 EXL3-INT8 routed MoE student.

OFFLINE TOOLING ONLY (never on the serving path). Rewrites ONLY `*.mlp.experts.<e>.{down,up}_proj.svh` (F16 [N]) of a 3bpw / (3, 3, 4)
student checkpoint so that, per MoE layer l, the routed-expert output of the student matches the teacher's in least squares:

    min_svh  sum_t || MoE_student_l(x_t) - MoE_target_l(x_t) ||^2  (+ ridge toward the current svh)

    MoE_l(x) = sum_{k < topk} w_k(x) * down_e( silu(gate_e(x)) * up_e(x) ),  e = ids_k(x)  (router = the layer's `mlp.gate.weight`)
    W_eff = diag(suh) H128_K W_trellis H128_N diag(svh)   (`mul24`: W_trellis = 0.027069091796875 * q_i8(state), exactly as decoded)

The shared expert is excluded from the objective (the packers copy it verbatim, so it is identical in student and teacher). The target is
the teacher EXL3 checkpoint (`--teacher-dir`, e.g. 4bpw) or, with `--fp8-dir` (`--target fp8`), the exact FP8 block-dequantized experts.

Why `svh` and which `svh`:
  * down_proj `svh[e][n]` scales output channel n of expert e linearly: y = sum_k w_k z_k[n] svh_{e_k}[n] with z = mid @ (W_down / svh).
    The layer objective is an exact convex quadratic in all experts' down svh jointly (experts are coupled through the tokens they share).
    It is solved by exact block-coordinate (Gauss-Seidel) ridge least squares: each block = one expert's svh vector, minimized in closed
    form against the residual of every other expert (per output channel: s = (z.r + lam s_cur) / (z.z + lam)). Every block step is an
    exact minimization, so the objective is non-increasing and the sweeps converge to the joint ridge-LS optimum.
  * up_proj `svh[e][i]` (`--projs down,up`) is also linear in the layer output: c = ((M (.) s_u) @ W_down) with M = w * silu(g) * u0;
    block solve (G + lam I) s_u = b + lam s_cur with G = (W_down W_down^T) (.) (M^T M), b = rowsum(M (.) (R W_down^T)).
  * gate_proj `svh` enters through silu (non-linear): left untouched.
  After every block: sign-preserving clip of |svh_new / svh_orig| to [1 / clip_ratio, clip_ratio] (no runaway scaling across sweeps),
  F16 rounding (finite, non-zero, |.| <= 65504), and an exact re-evaluation of the block objective with backtracking toward the
  current value (per channel for down: the down objective is channel separable) -> the fit MSE is STRICTLY non-increasing after
  rounding too (`--dry-run-unit` asserts it at every block).

Calibration inputs (the MoE input x of layer l; NumPy cannot run the Qwen4 trunk, so x has to come from one of):
  * `--acts-dir DIR`: real MoE inputs dumped per layer: `moe_in_L%02d.npy` ([T, H] F16 / F32) or `moe_in_L%02d.safetensors` with `x`
    [T, H] (BF16 / F16 / F32) and optional `ids` (I32 [T, topk]) / `wts` (F32 [T, topk]) routing (else the router is applied). Exact
    objective on real tokens. (No in-tree dumper yet: this file layout is the contract for one.)
  * `--hessian-dir DIR`: the Phase 26 `magneto-bench calib-hessian` Q4HS v1 files `hessian_L%02d.bin` (`Qwen4Graph::dump_hessians`;
    H_in = E[x x^T] of `ws_.x`, the post-`hc_collapse` BF16 MoE input == the router input; H_down is not needed here). Q4HS v1 is
    the only in-tree Hessian format (no safetensors `H_gu` / `H_d` variant exists, none is guessed). Surrogate inputs x ~ N(0, H_in)
    (Cholesky; BF16-rounded like the runtime activations) routed by the real router: matches the real second moment, NOT the real
    token distribution (heavy tails, per-token structure) -- a dumped `--acts-dir` is strictly better.
  * `--calib-tokens FILE` (`build_calib_tokens.py` int32 `.bin` / `.npy`): provenance only. It cannot produce activations offline; it is
    recorded in the report and its token count is checked against the Q4HS `total_tokens` (a mismatch = Hessians from another set).

Outputs: `--out-dir` = the student checkpoint with only the distilled `.svh` tensors replaced (shards without a change are placed
verbatim / hard-linked / symlinked per `--link-mode`, rewritten shards keep tensor order, dtypes, shapes and metadata; the index and
configs are copied unchanged) + `magneto_svh_distill_report.json` (per layer: kind (3,3,4) / (3,3,3) / ..., fit / held-out MSE before
and after, changed svh counts, clip hits). Refuses `--out-dir` == student / teacher or anywhere under /data/models (stage separately).

Usage:
    python3 tools/distill_qwen4_svh.py --dry-run-unit
    python3 tools/distill_qwen4_svh.py --teacher-dir /data/models/magneto/qwen4/Qwen4-35B-A3B-EXL3-INT8-4bpw \\
        --student-dir /scratch/q4-334 --out-dir /scratch/q4-334-svh --hessian-dir /scratch/p26-hessians \\
        [--fp8-dir /data/models/magneto/qwen4/Qwen4-35B-A3B-FP8 --target fp8] [--acts-dir DIR] [--calib-tokens calib.bin] \\
        [--layers 0-39] [--projs down[,up]] [--alpha 0.01] [--clip-ratio 1.25] [--sweeps 3] [--samples 4096] [--torch auto]

Requires NumPy (and the sibling `pack_qwen4_3bpw_moe.py` / `pack_exl3_int8.py`); PyTorch is used for the big matmuls when available
(`--torch auto|on|off`, GPU when `torch.cuda.is_available()`), never required. No network access. Python >= 3.9 (repo target 3.12+).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pack_exl3_int8 as px  # noqa: E402  (codebook LUT, tile map, Hadamard, reference lane-port decoder)
import pack_qwen4_3bpw_moe as pq  # noqa: E402  (safetensors IO, shard scan, FP8 dequant, Q4HS loader, codebook markers)

np = px.np
F16_MAX = 65504.0
PROJS = ("gate_proj", "up_proj", "down_proj")
LM = "model.language_model."


def log(msg):
    print(msg, flush=True)


def need_numpy():
    if np is None:
        raise RuntimeError("distill_qwen4_svh.py needs NumPy")


# ================================================================================================================================
# Optional PyTorch matmul backend
# ================================================================================================================================
class MatMul:
    """`a @ b` in float32 (NumPy, or PyTorch -- GPU when available -- for the large products)."""

    def __init__(self, mode="auto"):
        self.torch = None
        self.dev = "cpu"
        if mode == "off":
            return
        try:
            import torch  # noqa: F401
        except Exception:
            if mode == "on":
                raise RuntimeError("--torch on: PyTorch is not importable")
            return
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def name(self):
        return "torch-%s" % self.dev if self.torch is not None else "numpy"

    def __call__(self, a, b):
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.ascontiguousarray(b, dtype=np.float32)
        if self.torch is None or a.shape[0] * a.shape[1] * b.shape[1] < (1 << 22):
            return a @ b
        t = self.torch
        return (t.from_numpy(a).to(self.dev) @ t.from_numpy(b).to(self.dev)).cpu().numpy()


# ================================================================================================================================
# Vectorized EXL3 trellis decode (k_bits 3 / 4 / 5 / 6 / 8, `mul24`), cross-checked against the lane port in --dry-run-unit
# ================================================================================================================================
_START_CACHE = {}


def _window_index(kb):
    """[256, 16] stream-bit indices of every state window (state t ends at stream bit ((t + 257) * kb) mod (256 * kb))."""
    idx = _START_CACHE.get(kb)
    if idx is None:
        nbits = 256 * kb
        starts = np.array([px.window_start(t, kb) for t in range(256)], dtype=np.int64)
        idx = (starts[:, None] + np.arange(16, dtype=np.int64)[None, :]) % nbits
        _START_CACHE[kb] = idx
    return idx


def decode_states_np(words, kb):
    """uint32 [n_tiles, 8 kb] packed tiles -> uint16 states [n_tiles, 256] (circular MSB-first 16-bit windows)."""
    words = np.ascontiguousarray(words, dtype="<u4")
    n = words.shape[0]
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 32 * kb), axis=1)  # MSB-first per word
    win = bits[:, _window_index(kb)]  # [n, 256, 16]
    packed = np.packbits(win, axis=2)  # [n, 256, 2] big-endian bytes
    return packed.view(">u2").reshape(n, 256).astype(np.uint16)


_LUT_W = None
_SK = _SN = None


def decode_trellis_np(raw_i16, K, N, kb):
    """Little-endian I16 trellis bytes [K/16, N/16, 16 kb] -> W_trellis [K, N] float64 (alpha * q_i8, the `mul24` map)."""
    global _LUT_W, _SK, _SN
    if _LUT_W is None:
        _LUT_W = np.asarray(px.LUT_EXACT, dtype=np.float64)
        _SK = np.asarray(px.STATE_K, dtype=np.int64)
        _SN = np.asarray(px.STATE_N, dtype=np.int64)
    kt, nt = K // 16, N // 16
    words = np.frombuffer(raw_i16, dtype="<u4").reshape(kt * nt, 8 * kb)
    st = decode_states_np(words, kb)
    tiles = np.empty((kt * nt, 16, 16), dtype=np.float64)
    tiles[:, _SK, _SN] = _LUT_W[st]
    return tiles.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(K, N)


def f16_vec(raw):
    return np.frombuffer(raw, dtype="<f2").astype(np.float64)


# ================================================================================================================================
# Checkpoint access
# ================================================================================================================================
class Exl3Ckpt:
    """One EXL3-INT8 checkpoint directory (top-level shards, the loader's scan)."""

    def __init__(self, d):
        self.dir = os.path.abspath(d)
        self.names, self.hdrs = pq.name_to_shard(self.dir)
        self.cfg = load_text_config(self.dir)

    def has(self, t):
        return t in self.names

    def read(self, t):
        return self.names[t][1].read(t)

    def plain_f64(self, t):
        dt, shape, raw = self.read(t)
        return px.st_to_f64(dt, shape, raw)

    def linear(self, base):
        """-> dict(k_bits, K, N, suh, svh (float64), codebook, raw trellis) of `<base>.{trellis,suh,svh,marker}`."""
        dt, shape, raw = self.read(base + ".trellis")
        if dt != "I16" or len(shape) != 3 or shape[2] % 16 != 0:
            raise ValueError("%s.trellis: expected I16 [K/16, N/16, 16 kb], got %s %s" % (base, dt, shape))
        kb = shape[2] // 16
        K, N = shape[0] * 16, shape[1] * 16
        leaves = {lf: base + "." + lf for lf in pq.MARKERS if self.has(base + "." + lf)}
        cb = pq.marker_codebook(self.names, leaves, self.dir)
        if cb != 3:
            raise ValueError("%s: only the EXL3-INT8 `mul24` codebook is supported (got %s)" % (base, cb))
        suh = f16_vec(self.read(base + ".suh")[2])
        svh = f16_vec(self.read(base + ".svh")[2])
        if suh.shape[0] != K or svh.shape[0] != N:
            raise ValueError("%s: suh / svh length mismatch" % base)
        return {"k_bits": kb, "K": K, "N": N, "suh": suh, "svh": svh, "codebook": cb, "raw": raw}


def unscaled_weight(lin):
    """W_eff / svh = diag(suh) H128_K W_trellis H128_N  ([K, N] float32)."""
    w_t = decode_trellis_np(lin["raw"], lin["K"], lin["N"], lin["k_bits"])
    return (lin["suh"][:, None] * px.had_rows(px.had_cols(w_t))).astype(np.float32)


def load_text_config(d):
    p = os.path.join(d, "config.json")
    if not os.path.isfile(p):
        return {}
    with open(p) as f:
        c = json.load(f)
    tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
    out = dict(c)
    out.update(tc)
    return out


def layer_prefix(l):
    return "%slayers.%d" % (LM, l)


def expert_base(l, e, proj):
    return "%s.mlp.experts.%d.%s" % (layer_prefix(l), e, proj)


# ================================================================================================================================
# Calibration inputs + routing
# ================================================================================================================================
def bf16_round(x):
    """Round-to-nearest-even to BF16 (the runtime MoE input dtype), back to float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def load_h_in(hessian_dir, layer):
    """Q4HS v1 `hessian_L%02d.bin` (`Qwen4Graph::dump_hessians`) -> (H_in [H, H] float64 per-token mean, total_tokens, path).

    H_in is the Gram of `ws_.x` (the post-`hc_collapse` BF16 MoE input == the router input). Q4HS v1 is the ONLY in-tree Hessian format;
    no safetensors (`H_gu` / `H_d`) variant exists, so none is guessed at (a wrong sum-vs-mean guess would silently scale x)."""
    pb = os.path.join(hessian_dir, "hessian_L%02d.bin" % layer)
    if not os.path.isfile(pb):
        raise FileNotFoundError("no Q4HS hessian_L%02d.bin in %s" % (layer, hessian_dir))
    h = pq.load_hessian_bin(pb)  # divides the raw Gram by total_tokens
    return h["H_in"], h["total_tokens"], pb


def gaussian_inputs(h_in, n, seed):
    """x ~ N(0, H_in) [n, H] (Cholesky with a relative diagonal jitter), BF16-rounded."""
    hd = h_in.shape[0]
    jitter = 1e-6 * max(float(np.mean(np.diag(h_in))), 1e-30)
    for _ in range(8):
        try:
            L = np.linalg.cholesky(h_in + jitter * np.eye(hd))
            break
        except np.linalg.LinAlgError:
            jitter *= 10.0
    else:
        raise ValueError("H_in is not positive definite even with jitter")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, hd))
    return bf16_round((z @ L.T).astype(np.float32))


def load_acts(acts_dir, layer):
    """-> (x [T, H] float32, ids or None, wts or None)."""
    pn = os.path.join(acts_dir, "moe_in_L%02d.npy" % layer)
    if os.path.isfile(pn):
        return np.load(pn).astype(np.float32), None, None
    ps = os.path.join(acts_dir, "moe_in_L%02d.safetensors" % layer)
    if not os.path.isfile(ps):
        raise FileNotFoundError("no moe_in_L%02d.{npy,safetensors} in %s" % (layer, acts_dir))
    st = pq.StHeader(ps)
    dt, shape, raw = st.read("x")
    x = px.st_to_f64(dt, shape, raw).astype(np.float32)
    ids = wts = None
    if "ids" in st.tensors and "wts" in st.tensors:
        _, ishape, iraw = st.read("ids")
        _, wshape, wraw = st.read("wts")
        ids = np.frombuffer(iraw, dtype="<i4").reshape(ishape).astype(np.int64)
        wts = np.frombuffer(wraw, dtype="<f4").reshape(wshape).astype(np.float32)
        if ids.shape != wts.shape or ids.shape[0] != x.shape[0]:
            raise ValueError("%s: ids %s / wts %s / x %s mismatch" % (ps, ids.shape, wts.shape, x.shape))
        # the block solver relies on distinct experts per token row (top-k); -1 (dropped slot) may repeat
        srt = np.sort(ids, axis=1)
        if np.any((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)):
            raise ValueError("%s: duplicate expert ids within a token row" % ps)
    return x, ids, wts


def route(x, router_w, topk, norm_topk):
    """Softmax top-k (lowest-id tie order) of F32 logits x @ W^T -> ids [T, k] int64, wts [T, k] float32."""
    logits = (x.astype(np.float32) @ router_w.T.astype(np.float32)).astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    order = np.argsort(-p, axis=1, kind="stable")[:, :topk]
    w = np.take_along_axis(p, order, axis=1)
    if norm_topk:
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
    return order.astype(np.int64), w.astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def read_calib_token_count(path):
    if path.endswith(".npy"):
        return int(np.load(path, mmap_mode="r").size)
    return os.path.getsize(path) // 4  # build_calib_tokens.py: raw int32


# ================================================================================================================================
# Distillation core (dense per-expert matrices; independent of the checkpoint format -> unit-testable)
# ================================================================================================================================
def f16_round_vec(v):
    return np.asarray(v, dtype=np.float64).astype(np.float16).astype(np.float64)


def clip_svh(cand, s_orig, ratio):
    """Sign-preserving clip of |cand| into [|s_orig| / ratio, |s_orig| * ratio] (a sign flip clips to the lower bound), F16 rounded,
    finite and non-zero (falls back to s_orig where needed). Returns (s, n_clipped)."""
    s_orig = np.asarray(s_orig, dtype=np.float64)
    sgn = np.where(s_orig < 0.0, -1.0, 1.0)
    mag_o = np.abs(s_orig)
    lo, hi = mag_o / ratio, np.minimum(mag_o * ratio, F16_MAX)
    same = (np.sign(cand) == sgn) & np.isfinite(cand)
    mag = np.where(same, np.abs(cand), lo)
    clipped = (mag < lo) | (mag > hi) | ~same
    s = f16_round_vec(sgn * np.clip(mag, lo, hi))
    bad = ~np.isfinite(s) | (s == 0.0) | (np.abs(s) > F16_MAX)
    s = np.where(bad, s_orig, s)
    return s, int(np.count_nonzero(clipped))


class ExpertCache:
    """Per-expert student operands over its routed (token, slot) pairs."""

    __slots__ = ("rows", "M", "Ud", "z", "s_d", "s_d0", "s_u", "s_u0", "rows_ev", "M_ev", "z_ev")


class LayerDistiller:
    """Exact block-coordinate ridge least squares of the down (and optionally up) svh of one MoE layer."""

    def __init__(self, n_fit, n_eval, hidden, alpha=0.01, clip_ratio=1.25, projs=("down_proj",), round_fp16=True):
        self.Yt = np.zeros((n_fit, hidden), dtype=np.float64)
        self.Ys = np.zeros((n_fit, hidden), dtype=np.float64)
        self.Yt_ev = np.zeros((n_eval, hidden), dtype=np.float64)
        self.alpha, self.ratio, self.projs, self.round = float(alpha), float(clip_ratio), tuple(projs), bool(round_fp16)
        self.experts = {}
        self.clip_hits = {"down_proj": 0, "up_proj": 0}
        self.trace = []  # fit MSE after every block (monotonicity witness; incrementally maintained SSE)
        self.sse = None

    # -- setup --------------------------------------------------------------------------------------------------------------------
    def add_teacher(self, rows, y_w, rows_ev=None, y_w_ev=None):
        """Teacher (target) routed contribution w * y_e of one expert on its fit / eval rows."""
        np.add.at(self.Yt, rows, y_w)
        if rows_ev is not None and len(rows_ev):
            np.add.at(self.Yt_ev, rows_ev, y_w_ev)

    def add_student(self, e, rows, M, Ud, s_d, s_u, rows_ev=None, M_ev=None):
        """Student expert e: M = w * silu(g) * u0 [n, I] (u0 = x @ (W_up / svh_up)), Ud = W_down / svh_down [I, H]."""
        c = ExpertCache()
        c.rows, c.s_d, c.s_d0 = np.asarray(rows, dtype=np.int64), np.array(s_d, dtype=np.float64), np.array(s_d, dtype=np.float64)
        c.s_u, c.s_u0 = np.array(s_u, dtype=np.float64), np.array(s_u, dtype=np.float64)
        keep_m = "up_proj" in self.projs
        c.M = M if keep_m else None
        c.Ud = Ud if keep_m else None
        c.z = ((M * c.s_u[None, :].astype(np.float32)) @ Ud).astype(np.float64)
        np.add.at(self.Ys, c.rows, c.z * c.s_d[None, :])
        c.rows_ev = np.asarray(rows_ev if rows_ev is not None else [], dtype=np.int64)
        c.M_ev = M_ev if (keep_m and M_ev is not None) else None
        c.z_ev = ((M_ev * c.s_u[None, :].astype(np.float32)) @ Ud).astype(np.float64) if (M_ev is not None and len(c.rows_ev)) else None
        self.experts[e] = c

    def fit_mse(self):
        d = self.Ys - self.Yt
        return float(np.sum(d * d)) / max(d.size, 1)

    def eval_mse(self, which="new"):
        if self.Yt_ev.shape[0] == 0:
            return None
        ys = np.zeros_like(self.Yt_ev)
        for c in self.experts.values():
            if c.z_ev is None:
                continue
            if which == "new":
                z = c.z_ev
                if c.M_ev is not None and not np.array_equal(c.s_u, c.s_u0):
                    z = ((c.M_ev * c.s_u[None, :].astype(np.float32)) @ c.Ud).astype(np.float64)
                np.add.at(ys, c.rows_ev, z * c.s_d[None, :])
            else:
                z = c.z_ev
                if c.M_ev is not None and not np.array_equal(c.s_u, c.s_u0):
                    z = ((c.M_ev * c.s_u0[None, :].astype(np.float32)) @ c.Ud).astype(np.float64)
                np.add.at(ys, c.rows_ev, z * c.s_d0[None, :])
        d = ys - self.Yt_ev
        return float(np.sum(d * d)) / max(d.size, 1)

    # -- block steps -----------------------------------------------------------------------------------------------------------------
    def _round(self, s, s_orig, hit_key):
        if not self.round:
            return s
        s2, n = clip_svh(s, s_orig, self.ratio)
        self.clip_hits[hit_key] += n
        return s2

    def _sse(self):
        if self.sse is None:
            d = self.Ys - self.Yt
            self.sse = float(np.sum(d * d))
        return self.sse

    def _log_block(self):
        self.trace.append(self._sse() / max(self.Yt.size, 1))

    def step_down(self, e):
        c = self.experts[e]
        if len(c.rows) == 0:
            return
        self._sse()
        ys_rows, yt_rows = self.Ys[c.rows], self.Yt[c.rows]  # rows are unique per expert (top-k ids are distinct)
        r = yt_rows - (ys_rows - c.z * c.s_d[None, :])  # target of this expert's contribution
        num = np.sum(c.z * r, axis=0)
        den = np.sum(c.z * c.z, axis=0)
        lam = self.alpha * den
        ok = den > 0.0
        cand = np.where(ok, (num + lam * c.s_d) / np.where(ok, den + lam, 1.0), c.s_d)
        s_new = self._round(cand, c.s_d0, "down_proj")
        # exact per-channel acceptance on the ACTUAL residual (the down objective is channel separable): keep the current value of every
        # channel whose SSE over this expert's rows would grow (F16 rounding / clipping can only cost what this check rejects)
        d_old = ys_rows - yt_rows
        d_new = d_old + c.z * (s_new - c.s_d)[None, :]
        grow = np.sum(d_new * d_new, axis=0) > np.sum(d_old * d_old, axis=0)
        s_acc = np.where(grow, c.s_d, s_new)  # exact F16 values (never `s + (s_new - s)`)
        delta = s_acc - c.s_d
        if np.any(delta != 0.0):
            d_new = d_old + c.z * delta[None, :]
            self.sse += float(np.sum(d_new * d_new) - np.sum(d_old * d_old))
            self.Ys[c.rows] = ys_rows + c.z * delta[None, :]
            c.s_d = s_acc
        self._log_block()

    def step_up(self, e):
        c = self.experts[e]
        if len(c.rows) == 0 or c.M is None:
            return
        self._sse()
        W = (c.Ud.astype(np.float64) * c.s_d[None, :])  # current W_down_eff [I, H]
        M = c.M.astype(np.float64)
        ys_rows, yt_rows = self.Ys[c.rows], self.Yt[c.rows]
        R = yt_rows - (ys_rows - c.z * c.s_d[None, :])
        G = (W @ W.T) * (M.T @ M)
        b = np.sum(M * (R @ W.T), axis=0)

        def obj(s):
            return float(s @ G @ s - 2.0 * b @ s)

        lam = self.alpha * max(float(np.mean(np.diag(G))), 1e-30)
        try:
            cand = np.linalg.solve(G + lam * np.eye(G.shape[0]), b + lam * c.s_u)
        except np.linalg.LinAlgError:
            cand = c.s_u.copy()
        o_cur = obj(c.s_u)
        d_old = ys_rows - yt_rows
        old_sse = float(np.sum(d_old * d_old))
        t = 1.0
        for _ in range(12):  # backtracking toward the current value (t -> 0 == keep)
            s_try = self._round(c.s_u + t * (cand - c.s_u), c.s_u0, "up_proj")
            t *= 0.5
            if np.array_equal(s_try, c.s_u) or obj(s_try) > o_cur:
                continue
            # accept only if the ACTUAL residual over this expert's rows does not grow
            z_new = ((c.M * s_try[None, :].astype(np.float32)) @ c.Ud).astype(np.float64)
            d_new = d_old + (z_new - c.z) * c.s_d[None, :]
            new_sse = float(np.sum(d_new * d_new))
            if new_sse > old_sse:
                continue
            self.Ys[c.rows] = ys_rows + (z_new - c.z) * c.s_d[None, :]
            self.sse += new_sse - old_sse
            c.z, c.s_u = z_new, s_try
            if c.z_ev is not None and c.M_ev is not None:
                c.z_ev = ((c.M_ev * s_try[None, :].astype(np.float32)) @ c.Ud).astype(np.float64)
            break
        self._log_block()

    def run(self, sweeps):
        for _ in range(max(int(sweeps), 0)):
            for e in sorted(self.experts):
                if "up_proj" in self.projs:
                    self.step_up(e)
                if "down_proj" in self.projs:
                    self.step_down(e)


# ================================================================================================================================
# One checkpoint layer
# ================================================================================================================================
def expert_forward(mm, X, g_eff, u_eff, d_eff):
    g = mm(X, g_eff)
    u = mm(X, u_eff)
    return mm(silu(g) * u, d_eff)


def distill_layer(args, l, teacher, student, fp8_plan, mm, seed):
    cfg = student.cfg or teacher.cfg
    E = int(cfg.get("num_experts", 0))
    topk = int(cfg.get("num_experts_per_tok", 0))
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    if E <= 0 or topk <= 0:
        raise ValueError("config.json: num_experts / num_experts_per_tok missing")
    kinds = tuple(student.linear(expert_base(l, 0, p))["k_bits"] for p in PROJS)
    rw = teacher.plain_f64(layer_prefix(l) + ".mlp.gate.weight").astype(np.float32)  # [E, H]
    H = rw.shape[1]
    # ---- calibration inputs ----
    n_fit, n_ev = int(args.samples), int(args.eval_samples)
    ids = wts = None
    src = None
    if args.acts_dir:
        x, ids, wts = load_acts(args.acts_dir, l)
        src = "acts"
        x = x[: n_fit + n_ev]
        if ids is not None:
            ids, wts = ids[: x.shape[0]], wts[: x.shape[0]]
    else:
        h_in, tot, hpath = load_h_in(args.hessian_dir, l)
        if h_in.shape != (H, H):
            raise ValueError("%s: H_in %s != hidden %d" % (hpath, h_in.shape, H))
        x = gaussian_inputs(h_in, n_fit + n_ev, seed)
        src = "hessian:%s" % os.path.basename(hpath)
        if args.calib_tokens and tot:
            n_tok = read_calib_token_count(args.calib_tokens)
            if n_tok != tot:
                log("  WARNING L%02d: Q4HS total_tokens %d != --calib-tokens count %d (Hessians from another token set?)" %
                    (l, tot, n_tok))
    if ids is None:
        ids, wts = route(x, rw, topk, norm_topk)
    T = x.shape[0]
    n_fit = min(n_fit, T)
    n_ev = T - n_fit
    dist = LayerDistiller(n_fit, n_ev, H, args.alpha, args.clip_ratio, args.projs_t)
    for e in range(E):
        sel = np.nonzero(ids == e)
        tok, slot = sel[0], sel[1]
        if tok.size == 0:
            continue
        w = wts[tok, slot].astype(np.float32)[:, None]
        Xe = x[tok]
        fit_m = tok < n_fit
        # target (teacher EXL3 or exact FP8)
        if fp8_plan is not None:
            mats = []
            for p in PROJS:
                base = expert_base(l, e, p)
                info = fp8_plan.info(base)
                mats.append(pq.load_fp8_matrix(fp8_plan, info).T.astype(np.float32))
            y_t = expert_forward(mm, Xe, *mats)
        else:
            mats = []
            for p in PROJS:
                lin = teacher.linear(expert_base(l, e, p))
                mats.append(unscaled_weight(lin) * lin["svh"][None, :].astype(np.float32))
            y_t = expert_forward(mm, Xe, *mats)
        y_t = (y_t * w).astype(np.float64)
        dist.add_teacher(tok[fit_m], y_t[fit_m], tok[~fit_m] - n_fit, y_t[~fit_m])
        # student operands
        lg = student.linear(expert_base(l, e, "gate_proj"))
        lu = student.linear(expert_base(l, e, "up_proj"))
        ld = student.linear(expert_base(l, e, "down_proj"))
        g_eff = unscaled_weight(lg) * lg["svh"][None, :].astype(np.float32)
        u0 = mm(Xe, unscaled_weight(lu))
        M = (silu(mm(Xe, g_eff)) * u0 * w).astype(np.float32)
        Ud = unscaled_weight(ld)
        dist.add_student(e, tok[fit_m], M[fit_m], Ud, ld["svh"], lu["svh"], tok[~fit_m] - n_fit, M[~fit_m])
    mse0 = dist.fit_mse()
    ev0 = dist.eval_mse("orig")
    dist.run(args.sweeps)
    mse1 = dist.fit_mse()
    ev1 = dist.eval_mse("new")
    tr = dist.trace
    # every block is accepted only if the actual residual SSE over its rows does not grow; 1e-10 relative = summation-order noise
    mono = all(tr[i + 1] <= tr[i] * (1.0 + 1e-10) for i in range(len(tr) - 1)) and (not tr or tr[0] <= mse0 * (1.0 + 1e-10))
    ref = float(np.mean(dist.Yt * dist.Yt)) if dist.Yt.size else 0.0
    new_svh = {}
    n_changed = {"down_proj": 0, "up_proj": 0}
    for e, c in dist.experts.items():
        if "down_proj" in args.projs_t and not np.array_equal(c.s_d, c.s_d0):
            new_svh[expert_base(l, e, "down_proj") + ".svh"] = c.s_d
            n_changed["down_proj"] += int(np.count_nonzero(c.s_d != c.s_d0))
        if "up_proj" in args.projs_t and not np.array_equal(c.s_u, c.s_u0):
            new_svh[expert_base(l, e, "up_proj") + ".svh"] = c.s_u
            n_changed["up_proj"] += int(np.count_nonzero(c.s_u != c.s_u0))
    rec = {"kind": "(%d,%d,%d)" % kinds, "inputs": src, "tokens_fit": n_fit, "tokens_eval": n_ev,
           "fit_mse_before": mse0, "fit_mse_after": mse1, "fit_rel_before": math.sqrt(mse0 / ref) if ref > 0 else None,
           "fit_rel_after": math.sqrt(mse1 / ref) if ref > 0 else None, "eval_mse_before": ev0, "eval_mse_after": ev1,
           "monotone": bool(mono), "svh_changed": n_changed, "clip_hits": dict(dist.clip_hits), "blocks": len(tr)}
    return new_svh, rec


class Fp8Plan:
    """Minimal `plan` for `pack_qwen4_3bpw_moe.load_fp8_matrix` (FP8 tensor name -> shard path)."""

    def __init__(self, d, student):
        self.fp8 = pq.fp8_index(d)
        self.student = student

    def info(self, base):
        shape = self.student.names[base + ".trellis"][1].tensors[base + ".trellis"]["shape"]  # [K/16, N/16, 16 kb]
        for cand in pq.fp8_aliases(base):
            if cand + ".weight" in self.fp8 and cand + ".weight_scale_inv" in self.fp8:
                return {"fp8_w": cand + ".weight", "fp8_s": cand + ".weight_scale_inv", "K": shape[0] * 16, "N": shape[1] * 16}
        raise ValueError("%s: no FP8 weight / weight_scale_inv" % base)


# ================================================================================================================================
# Output
# ================================================================================================================================
def _under(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def check_out_dir(out, student_dir, teacher_dir, overwrite):
    o = os.path.realpath(out)
    for d in (student_dir, teacher_dir):
        if d and o == os.path.realpath(d):
            raise ValueError("--out-dir must differ from --student-dir / --teacher-dir")
    roots = {"/data/models", os.path.realpath("/data/models")}
    if any(_under(p, r) for p in (os.path.abspath(out), o) for r in roots):
        raise ValueError("--out-dir under /data/models is refused (write to scratch, stage separately; AGENTS.md)")
    if os.path.isdir(o) and os.listdir(o) and not overwrite:
        raise ValueError("--out-dir %s is not empty (pass --overwrite)" % o)


def write_output(student, out, new_svh, link_mode, report):
    os.makedirs(out, exist_ok=True)
    by_shard = {}
    for t, v in new_svh.items():
        fn, h = student.names[t]
        dt, shape, _ = h.read(t)
        if dt != "F16" or shape != [v.shape[0]]:
            raise ValueError("%s: expected F16 [%d], got %s %s" % (t, v.shape[0], dt, shape))
        f16 = np.asarray(v, dtype=np.float64).astype(np.float16)
        if not (np.all(np.isfinite(f16)) and np.all(f16 != 0)):
            raise ValueError("%s: non-finite / zero svh after distillation" % t)
        by_shard.setdefault(fn, {})[t] = f16.astype("<f2").tobytes()
    for fn in os.listdir(student.dir):
        sp, dp = os.path.join(student.dir, fn), os.path.join(out, fn)
        if os.path.lexists(dp):
            if os.path.isdir(dp) and not os.path.islink(dp):
                shutil.rmtree(dp)
            else:
                os.remove(dp)
        if fn in by_shard:
            h = student.hdrs[fn]
            order = sorted(h.tensors, key=lambda t: h.tensors[t]["data_offsets"][0])
            ents = []
            for t in order:
                if t in by_shard[fn]:
                    ents.append((t, h.tensors[t]["dtype"], h.tensors[t]["shape"], by_shard[fn][t]))
                else:
                    ents.append((t, h.tensors[t]["dtype"], h.tensors[t]["shape"],
                                 (h.path, h.base + h.tensors[t]["data_offsets"][0], h.nbytes(t))))
            pq.write_safetensors(dp, ents, h.metadata)
        elif os.path.isdir(sp):
            shutil.copytree(sp, dp, symlinks=True, copy_function=lambda a, b: pq.place_file(a, b, link_mode))
        else:
            pq.place_file(sp, dp, link_mode)
    with open(os.path.join(out, "magneto_svh_distill_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return sorted(by_shard)


def parse_projs(s):
    out = []
    for p in (s or "down").split(","):
        p = p.strip()
        if not p:
            continue
        p = p if p.endswith("_proj") else p + "_proj"
        if p not in ("down_proj", "up_proj"):
            raise ValueError("--projs: only down / up (gate svh is non-linear through silu and left untouched)")
        out.append(p)
    return tuple(out) or ("down_proj",)


def run(args):
    need_numpy()
    t0 = time.time()
    args.projs_t = parse_projs(args.projs)
    if args.alpha < 0 or args.clip_ratio < 1.0:
        raise ValueError("--alpha must be >= 0 and --clip-ratio >= 1")
    if not args.acts_dir and not args.hessian_dir:
        raise ValueError("calibration inputs needed: --acts-dir (real MoE inputs) or --hessian-dir (Q4HS H_in surrogate)")
    check_out_dir(args.out_dir, args.student_dir, args.teacher_dir, args.overwrite)
    teacher, student = Exl3Ckpt(args.teacher_dir), Exl3Ckpt(args.student_dir)
    target = args.target
    if target == "auto":
        target = "fp8" if args.fp8_dir else "teacher"
    if target == "fp8" and not args.fp8_dir:
        raise ValueError("--target fp8 needs --fp8-dir")
    fp8_plan = Fp8Plan(args.fp8_dir, student) if target == "fp8" else None
    n_layers = int(student.cfg.get("num_hidden_layers", 0) or teacher.cfg.get("num_hidden_layers", 0))
    layers = sorted(pq.parse_int_set(args.layers)) if args.layers else list(range(n_layers))
    mm = MatMul(args.torch)
    log("distill_qwen4_svh: %d layers, target=%s, projs=%s, alpha=%g, clip=%g, sweeps=%d, samples=%d+%d, matmul=%s" %
        (len(layers), target, ",".join(args.projs_t), args.alpha, args.clip_ratio, args.sweeps, args.samples, args.eval_samples,
         mm.name))
    new_svh, recs = {}, {}
    for l in layers:
        if not student.has(expert_base(l, 0, "down_proj") + ".trellis"):
            log("  L%02d: no routed experts in the student, skipped" % l)
            continue
        t1 = time.time()
        upd, rec = distill_layer(args, l, teacher, student, fp8_plan, mm, args.seed * 1000003 + l)
        if not rec["monotone"] or rec["fit_mse_after"] > rec["fit_mse_before"] * (1.0 + 1e-10):
            raise RuntimeError("L%02d: fit MSE increased (%g -> %g): refusing to write" %
                               (l, rec["fit_mse_before"], rec["fit_mse_after"]))
        new_svh.update(upd)
        rec["seconds"] = time.time() - t1
        recs["L%02d" % l] = rec
        log("  L%02d %s: fit mse %.4e -> %.4e (rel %.4f -> %.4f), eval %s -> %s, svh changed %s, clip hits %s (%.1fs)" %
            (l, rec["kind"], rec["fit_mse_before"], rec["fit_mse_after"], rec["fit_rel_before"] or 0.0,
             rec["fit_rel_after"] or 0.0, "%.4e" % rec["eval_mse_before"] if rec["eval_mse_before"] is not None else "-",
             "%.4e" % rec["eval_mse_after"] if rec["eval_mse_after"] is not None else "-", rec["svh_changed"],
             rec["clip_hits"], rec["seconds"]))
    report = {"tool": "distill_qwen4_svh.py", "teacher_dir": teacher.dir, "student_dir": student.dir, "target": target,
              "fp8_dir": os.path.abspath(args.fp8_dir) if args.fp8_dir else None,
              "inputs": "acts" if args.acts_dir else "hessian", "acts_dir": args.acts_dir, "hessian_dir": args.hessian_dir,
              "calib_tokens": args.calib_tokens, "projs": list(args.projs_t), "alpha": args.alpha, "clip_ratio": args.clip_ratio,
              "sweeps": args.sweeps, "samples": args.samples, "eval_samples": args.eval_samples, "seed": args.seed,
              "layers": recs, "svh_tensors_rewritten": len(new_svh), "seconds": time.time() - t0}
    if args.plan_only:
        return {"report": report, "new_svh": new_svh}
    shards = write_output(student, os.path.abspath(args.out_dir), new_svh, args.link_mode, report)
    log("done: %d svh tensors rewritten in %d shard(s), %.1fs -> %s" % (len(new_svh), len(shards), time.time() - t0, args.out_dir))
    return {"report": report, "new_svh": new_svh, "shards": shards}


# ================================================================================================================================
# --dry-run-unit
# ================================================================================================================================
def _ok(msg):
    log("  [ok] " + msg)


def unit_decode(rnd):
    n_tiles = 0
    for kb in (3, 4, 5, 6, 8):
        tiles = []
        fills = (0, 0xFFFFFFFF, 0xAAAAAAAA, 0x55555555, 0x92492492, 0x49249249, 0x24924924)
        for f in fills:
            tiles.append([f] * (8 * kb))
        for w in range(8 * kb):
            for bit in (0, 1, 30, 31):
                t = [0] * (8 * kb)
                t[w] = 1 << bit
                tiles.append(t)
        for _ in range(16):
            tiles.append([rnd.getrandbits(32) for _ in range(8 * kb)])
        got = decode_states_np(np.array(tiles, dtype=np.uint64).astype("<u4"), kb)
        for i, t in enumerate(tiles):
            ref = px.unpack_tile_states(t, kb)  # device lane port
            assert [int(v) for v in got[i]] == ref, (kb, i)
        n_tiles += len(tiles)
    # matrix decode == the reference unpacker (q_i8 grid) for 3 and 4 bits, K = 32, N = 48
    for kb in (3, 4):
        K, N = 32, 48
        i16 = [rnd.randrange(-32768, 32768) for _ in range((K // 16) * (N // 16) * 16 * kb)]
        raw = struct.pack("<%dh" % len(i16), *i16)
        w = decode_trellis_np(raw, K, N, kb)
        tr = [[i16[((a * (N // 16)) + b) * 16 * kb:((a * (N // 16)) + b + 1) * 16 * kb] for b in range(N // 16)] for a in range(K // 16)]
        q = px.unpack_matrix_q(tr, K, N, kb)
        assert np.array_equal(w, px.ALPHA * np.array(q, dtype=np.float64))
    _ok("vectorized trellis decode == lane-port reference on %d edge / random tiles (kb 3/4/5/6/8) + matrix grid (kb 3/4)" % n_tiles)


def _synthetic_layer(rng, E, H, I, kind, noise=0.08):
    """Dense teacher experts + a student with (3, x, y)-style errors: gate / up always perturbed, down perturbed for (3, 3, 3); svh of
    the student down / up multiplied by a random factor (what distillation should undo)."""
    t = []
    s = []
    for _ in range(E):
        wg = rng.standard_normal((H, I)) / math.sqrt(H)
        wu = rng.standard_normal((H, I)) / math.sqrt(H)
        wd = rng.standard_normal((I, H)) / math.sqrt(I)
        t.append((wg, wu, wd))
        sg = wg + noise * rng.standard_normal(wg.shape) / math.sqrt(H)
        su_base = wu + noise * rng.standard_normal(wu.shape) / math.sqrt(H)
        sd_base = wd + (noise * rng.standard_normal(wd.shape) / math.sqrt(I) if kind == "333" else 0.0)
        svh_u = f16_round_vec(rng.uniform(0.02, 0.2, I) * np.where(rng.random(I) < 0.3, -1.0, 1.0))
        svh_d = f16_round_vec(rng.uniform(0.02, 0.2, H) * np.where(rng.random(H) < 0.3, -1.0, 1.0))
        pert_u = f16_round_vec(svh_u * rng.uniform(0.85, 1.15, I))
        pert_d = f16_round_vec(svh_d * rng.uniform(0.85, 1.15, H))
        # student "unscaled" matrices chosen so that student W_eff = base * (pert / true svh)
        uu = su_base / svh_u[None, :]
        ud = sd_base / svh_d[None, :]
        s.append((sg, uu, ud, pert_u, pert_d))
    return t, s


def _run_core(rng, E=6, H=128, I=64, topk=2, T=768, n_ev=256, kind="334", projs=("down_proj",), alpha=0.01, ratio=1.25,
              sweeps=3, round_fp16=True):
    t, s = _synthetic_layer(rng, E, H, I, kind)
    x = bf16_round(rng.standard_normal((T + n_ev, H)).astype(np.float32))
    rw = rng.standard_normal((E, H)).astype(np.float32) / math.sqrt(H)
    ids, wts = route(x, rw, topk, True)
    mm = MatMul("off")
    dist = LayerDistiller(T, n_ev, H, alpha, ratio, projs, round_fp16)
    for e in range(E):
        tok, slot = np.nonzero(ids == e)
        if tok.size == 0:
            continue
        w = wts[tok, slot].astype(np.float32)[:, None]
        Xe = x[tok]
        fit = tok < T
        wg, wu, wd = (m.astype(np.float32) for m in t[e])
        y = (expert_forward(mm, Xe, wg, wu, wd) * w).astype(np.float64)
        dist.add_teacher(tok[fit], y[fit], tok[~fit] - T, y[~fit])
        sg, uu, ud, su, sd = s[e]
        u0 = mm(Xe, uu.astype(np.float32))
        M = (silu(mm(Xe, sg.astype(np.float32))) * u0 * w).astype(np.float32)
        dist.add_student(e, tok[fit], M[fit], ud.astype(np.float32), sd, su, tok[~fit] - T, M[~fit])
    m0, e0 = dist.fit_mse(), dist.eval_mse("orig")
    dist.run(sweeps)
    return dist, m0, e0


def unit_core(rng):
    res = []
    for kind in ("334", "333"):
        for projs in (("down_proj",), ("down_proj", "up_proj")):
            dist, m0, e0 = _run_core(rng, kind=kind, projs=projs)
            m1, e1 = dist.fit_mse(), dist.eval_mse("new")
            tr = [m0] + dist.trace
            # non-increasing at every block (1e-10 relative = summation-order noise of the incrementally maintained SSE)
            assert all(tr[i + 1] <= tr[i] * (1.0 + 1e-10) for i in range(len(tr) - 1)), "fit MSE increased inside a sweep"
            assert abs(tr[-1] - m1) <= 1e-9 * max(m1, 1e-300), (tr[-1], m1)  # incremental SSE == recomputed
            assert m1 < m0, (kind, projs, m0, m1)
            for c in dist.experts.values():
                for cur, orig in ((c.s_d, c.s_d0), (c.s_u, c.s_u0)):
                    assert np.all(np.isfinite(cur)) and np.all(cur != 0.0) and np.all(np.abs(cur) <= F16_MAX)
                    assert np.array_equal(f16_round_vec(cur), cur), "svh not F16-representable"
                    assert np.all(np.sign(cur) == np.sign(orig)), "svh sign flipped"
                    ratio = np.abs(cur) / np.abs(orig)
                    assert np.all(ratio <= 1.25 * (1 + 2.0 ** -10)) and np.all(ratio >= (1 / 1.25) * (1 - 2.0 ** -10)), ratio
            res.append("%s/%s %.3e->%.3e (eval %.3e->%.3e)" % (kind, "+".join(p[:-5] for p in projs), m0, m1, e0, e1))
    _ok("svh distillation core: fit MSE non-increasing at every block (incl. F16 rounding + clip) and strictly lower; F16-safe, "
        "sign-preserving, |ratio| <= clip: " + "; ".join(res))


def unit_exact(rng):
    """Gauss-Seidel down solve (no rounding, ~no ridge) == the joint dense least squares, channel by channel."""
    E, H, I, topk, T = 5, 128, 32, 2, 800  # top-2 of 5: coupled experts, well-conditioned normal equations
    dist, _, _ = _run_core(rng, E=E, H=H, I=I, topk=topk, T=T, n_ev=0, kind="333", projs=("down_proj",), alpha=1e-12,
                           ratio=1e9, sweeps=400, round_fp16=False)
    # rebuild A[t, e] per channel from the caches
    worst = 0.0
    for n in range(0, H, 17):
        A = np.zeros((T, E))
        for e, c in dist.experts.items():
            np.add.at(A[:, e], c.rows, c.z[:, n])
        s_ls, *_ = np.linalg.lstsq(A, dist.Yt[:, n], rcond=None)
        s_gs = np.array([dist.experts[e].s_d[n] for e in range(E)])
        worst = max(worst, float(np.max(np.abs(s_gs - s_ls) / np.maximum(np.abs(s_ls), 1e-12))))
    assert worst < 1e-5, worst
    _ok("block-coordinate down solve == joint dense lstsq per channel (max rel diff %.1e, 400 sweeps, alpha ~ 0)" % worst)


def unit_fp16(rng):
    s0 = np.array([60000.0, -1e-3, 0.25, -0.5, 6e-5, 1.0])
    cand = np.array([1e9, 0.5, -0.25, -0.6, np.nan, np.inf])
    s, n = clip_svh(cand, s0, 1.5)
    assert np.all(np.isfinite(s)) and np.all(s != 0.0) and np.all(np.abs(s) <= F16_MAX)
    assert np.all(np.sign(s) == np.sign(s0)) and n >= 4
    assert s[0] == f16_round_vec(np.array([F16_MAX]))[0]  # 60000 * 1.5 capped at the F16 max
    assert np.isclose(s[1], f16_round_vec(np.array([-1e-3 / 1.5]))[0])  # sign flip -> lower bound
    # zero-signal channel: unchanged
    d = LayerDistiller(4, 0, 2, 0.01, 1.25, ("down_proj",), True)
    d.add_teacher(np.array([0, 1]), np.ones((2, 2)))
    d.add_student(0, np.array([0, 1]), np.zeros((2, 3), np.float32), np.ones((3, 2), np.float32), np.array([0.5, -0.25]),
                  np.ones(3))
    d.step_down(0)
    assert np.array_equal(d.experts[0].s_d, np.array([0.5, -0.25]))
    _ok("F16 safety: clip caps at 65504, NaN / Inf / sign-flip candidates fall back to bounds, zero-signal channels unchanged")


def _write_q4hs(path, layer, h_in, E, I, tokens):
    with open(path, "wb") as f:
        f.write(b"Q4HS")
        f.write(struct.pack("<5I", 1, layer, h_in.shape[0], E, I))
        f.write(struct.pack("<Q", tokens))
        f.write(np.full(E, max(tokens // E, 1), dtype="<u8").tobytes())
        f.write((h_in * tokens).astype("<f4").tobytes())
        eye = np.eye(I, dtype=np.float64)
        f.write(np.stack([eye * max(tokens // E, 1)] * E).astype("<f4").tobytes())


def _synthetic_ckpts(root, rnd, rng, E=4, H=256, I=128, topk=2):
    """Teacher 4bpw (4, 4, 4) and student (3, 3, 4) EXL3-INT8 checkpoints (1 layer); student down == teacher down (verbatim)."""
    tdir, sdir = os.path.join(root, "teacher"), os.path.join(root, "student")
    os.makedirs(tdir)
    os.makedirs(os.path.join(sdir, "optional"))
    cfg = {"model_type": "qwen4_moe", "text_config": {"hidden_size": H, "num_experts": E, "num_experts_per_tok": topk,
                                                      "moe_intermediate_size": I, "norm_topk_prob": True, "num_hidden_layers": 1},
           "quantization_config": {"quant_method": "exl3_int8", "bits": 4.0}}
    pre = layer_prefix(0)

    def rnd_i16(k, n, kb):
        return bytes(rnd.getrandbits(8) for _ in range((k // 16) * (n // 16) * 16 * kb * 2))

    def svh(n):
        return struct.pack("<%de" % n, *[rnd.choice((1.0, -1.0)) * rnd.uniform(0.004, 0.02) for _ in range(n)])

    def suh(n):
        return struct.pack("<%de" % n, *[rnd.choice((1.0, -1.0)) for _ in range(n)])

    router = struct.pack("<%de" % (E * H), *[rnd.gauss(0.0, 0.05) for _ in range(E * H)])
    t_ents = [(pre + ".mlp.gate.weight", "F16", [E, H], router)]
    s_ents = [(pre + ".mlp.gate.weight", "F16", [E, H], router), (pre + ".self_attn.o_proj.svh", "F16", [H], svh(H))]
    for e in range(E):
        for proj, (k, n) in (("gate_proj", (H, I)), ("up_proj", (H, I)), ("down_proj", (I, H))):
            base = expert_base(0, e, proj)
            tr4, sv, su = rnd_i16(k, n, 4), svh(n), suh(k)
            t_ents += [(base + ".trellis", "I16", [k // 16, n // 16, 64], tr4), (base + ".suh", "F16", [k], su),
                       (base + ".svh", "F16", [n], sv), (base + ".mul24", "I32", [0], b"")]
            if proj == "down_proj":  # verbatim 4bpw down
                s_ents += [(base + ".trellis", "I16", [k // 16, n // 16, 64], tr4), (base + ".suh", "F16", [k], su),
                           (base + ".svh", "F16", [n], sv), (base + ".mul24", "I32", [0], b"")]
            else:
                s_ents += [(base + ".trellis", "I16", [k // 16, n // 16, 48], rnd_i16(k, n, 3)), (base + ".suh", "F16", [k], su),
                           (base + ".svh", "F16", [n], sv), (base + ".mul1", "I32", [], struct.pack("<I", pq.MUL24_MULT))]
    pq.write_safetensors(os.path.join(tdir, "model-00001-of-00001.safetensors"), t_ents)
    half = len(s_ents) // 2
    pq.write_safetensors(os.path.join(sdir, "model-00001-of-00002.safetensors"), s_ents[:half])
    pq.write_safetensors(os.path.join(sdir, "model-00002-of-00002.safetensors"), s_ents[half:])
    pq.write_safetensors(os.path.join(sdir, "optional", "ngram_embedding.q8.safetensors"), [("x", "I8", [2], b"\x01\x02")])
    for d in (tdir, sdir):
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
    with open(os.path.join(sdir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {e[0]: ("model-00001-of-00002.safetensors" if i < half else
                                                          "model-00002-of-00002.safetensors") for i, e in enumerate(s_ents)}}, f)
    hdir = os.path.join(root, "hess")
    os.makedirs(hdir)
    a = rng.standard_normal((H, H)) / math.sqrt(H)
    _write_q4hs(os.path.join(hdir, "hessian_L00.bin"), 0, a @ a.T + 0.05 * np.eye(H), E, I, 4096)
    return tdir, sdir, hdir


def unit_end_to_end(rnd, rng):
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="distill_qwen4_svh_unit_") as root:
        tdir, sdir, hdir = _synthetic_ckpts(root, rnd, rng)
        calib = os.path.join(root, "calib.bin")
        np.zeros(4096, dtype="<i4").tofile(calib)
        out = os.path.join(root, "out")
        args = argparse.Namespace(teacher_dir=tdir, student_dir=sdir, out_dir=out, fp8_dir=None, target="auto", hessian_dir=hdir,
                                  acts_dir=None, calib_tokens=calib, layers=None, projs="down,up", alpha=0.01, clip_ratio=1.25,
                                  sweeps=2, samples=384, eval_samples=128, seed=5, link_mode="copy", overwrite=False, torch="off",
                                  plan_only=False)
        res = run(args)
        rec = res["report"]["layers"]["L00"]
        assert rec["kind"] == "(3,3,4)", rec["kind"]
        assert rec["monotone"] and rec["fit_mse_after"] < rec["fit_mse_before"], rec
        src, _ = pq.name_to_shard(sdir)
        dst, _ = pq.name_to_shard(out)
        assert set(src) == set(dst)
        n_changed = 0
        for t, (fn, h) in src.items():
            a, b = h.read(t), dst[t][1].read(t)
            assert dst[t][0] == fn, t
            if a != b:
                assert t.endswith(".svh") and (".down_proj." in t or ".up_proj." in t) and ".mlp.experts." in t, t
                assert a[:2] == b[:2]
                v = np.frombuffer(b[2], dtype="<f2").astype(np.float64)
                v0 = np.frombuffer(a[2], dtype="<f2").astype(np.float64)
                assert np.all(np.isfinite(v)) and np.all(v != 0) and np.all(np.sign(v) == np.sign(v0))
                n_changed += 1
        assert n_changed > 0 and n_changed == res["report"]["svh_tensors_rewritten"], n_changed
        for fn in ("model.safetensors.index.json", "config.json", os.path.join("optional", "ngram_embedding.q8.safetensors")):
            with open(os.path.join(sdir, fn), "rb") as f1, open(os.path.join(out, fn), "rb") as f2:
                assert f1.read() == f2.read(), fn
        with open(os.path.join(out, "magneto_svh_distill_report.json")) as f:
            assert json.load(f)["layers"]["L00"]["kind"] == "(3,3,4)"
        # guards
        for bad_out, why in ((sdir, "student"), (out, "non-empty"), ("/data/models/magneto/x", "data/models"),
                             ("/data/models", "data/models root")):
            a2 = argparse.Namespace(**vars(args))
            a2.out_dir, a2.plan_only = bad_out, True  # a misfiring guard must not write anything either
            try:
                run(a2)
                raise AssertionError("--out-dir %s accepted (%s)" % (bad_out, why))
            except ValueError:
                pass
        # fixed routing from an --acts-dir dump (safetensors x / ids / wts)
        adir = os.path.join(root, "acts")
        os.makedirs(adir)
        x = bf16_round(rng.standard_normal((256, 256)).astype(np.float32) * 0.5)
        ids = np.stack([np.arange(256) % 4, (np.arange(256) + 1) % 4], axis=1).astype("<i4")
        wts = np.full((256, 2), 0.5, dtype="<f4")
        pq.write_safetensors(os.path.join(adir, "moe_in_L00.safetensors"),
                             [("x", "F32", [256, 256], x.astype("<f4").tobytes()), ("ids", "I32", [256, 2], ids.tobytes()),
                              ("wts", "F32", [256, 2], wts.tobytes())])
        a3 = argparse.Namespace(**vars(args))
        a3.out_dir, a3.acts_dir, a3.hessian_dir, a3.samples, a3.eval_samples, a3.plan_only = os.path.join(root, "o3"), adir, None, \
            192, 64, True
        rec3 = run(a3)["report"]["layers"]["L00"]
        assert rec3["inputs"] == "acts" and rec3["monotone"] and rec3["fit_mse_after"] <= rec3["fit_mse_before"]
    _ok("end-to-end (3,3,4) checkpoint: only %d down / up expert svh tensors rewritten (finite, non-zero, sign kept), shards / index "
        "/ configs / side files otherwise byte-identical, fit MSE %.3e -> %.3e, --acts-dir route, out-dir guards (%.1fs)" %
        (n_changed, rec["fit_mse_before"], rec["fit_mse_after"], time.time() - t0))


def dry_run_unit(seed):
    need_numpy()
    t0 = time.time()
    log("distill_qwen4_svh --dry-run-unit (NumPy %s)" % np.__version__)
    rnd = random.Random(seed + 2027)
    rng = np.random.default_rng(seed + 2027)
    unit_decode(rnd)
    unit_core(rng)
    unit_exact(rng)
    unit_fp16(rng)
    unit_end_to_end(rnd, rng)
    log("DRY-RUN UNIT PASSED (%.1fs)" % (time.time() - t0))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher-dir", help="teacher EXL3-INT8 checkpoint (e.g. 4bpw); also supplies the router")
    ap.add_argument("--student-dir", help="student EXL3-INT8 checkpoint (3bpw or (3, 3, 4) MoE)")
    ap.add_argument("--out-dir", help="output checkpoint (scratch; never under /data/models)")
    ap.add_argument("--fp8-dir", default=None, help="optional FP8 checkpoint: exact block-dequantized experts as the target")
    ap.add_argument("--target", choices=("auto", "teacher", "fp8"), default="auto", help="auto: fp8 with --fp8-dir, else teacher")
    ap.add_argument("--hessian-dir", default=None, help="Q4HS v1 hessian_L%%02d.bin directory (magneto-bench calib-hessian)")
    ap.add_argument("--acts-dir", default=None, help="real MoE inputs moe_in_L%%02d.{npy,safetensors} (preferred over --hessian-dir)")
    ap.add_argument("--calib-tokens", default=None, help="build_calib_tokens.py token file (provenance + Q4HS token-count check)")
    ap.add_argument("--layers", default=None, help="layer ids, e.g. 0-39 or 4,7,9 (default: all)")
    ap.add_argument("--projs", default="down", help="svh to distill: down (default) or down,up (gate is never touched)")
    ap.add_argument("--alpha", type=float, default=0.01, help="relative ridge toward the current svh (>= 0)")
    ap.add_argument("--clip-ratio", type=float, default=1.25, help="|svh_new / svh_orig| kept in [1/r, r] (r >= 1)")
    ap.add_argument("--sweeps", type=int, default=3, help="block-coordinate sweeps per layer")
    ap.add_argument("--samples", type=int, default=4096, help="fit tokens per layer")
    ap.add_argument("--eval-samples", type=int, default=1024, help="held-out tokens per layer (reported only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch", choices=("auto", "on", "off"), default="auto", help="PyTorch matmuls when importable")
    ap.add_argument("--link-mode", choices=("copy", "hardlink", "symlink"), default="copy",
                    help="how unchanged files / shards are placed in --out-dir")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="distill and report, write nothing")
    ap.add_argument("--dry-run-unit", action="store_true", help="CPU self-tests on synthetic layers / checkpoints")
    args = ap.parse_args(argv)
    if args.dry_run_unit:
        return dry_run_unit(args.seed)
    for req in ("teacher_dir", "student_dir", "out_dir"):
        if not getattr(args, req):
            ap.error("--%s is required" % req.replace("_", "-"))
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
