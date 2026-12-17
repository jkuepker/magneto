#!/usr/bin/env python3
"""Build a diverse, zero-leakage 512K-token (`int32[250, 2048]`) calibration dataset for Phase 26 Qwen4 Hessians.

Usage:
    uv run --with "tokenizers>=0.20" --with numpy --with datasets \
        python tools/build_calib_tokens.py \
        --tokenizer .worktrees/p26-calib/tokenizer.json \
        --exclude-golden .worktrees/p26-calib/golden_short_top20.safetensors \
        --out .worktrees/p26-calib/calib_250x2048.bin

Mix (250 sequences x 2048 tokens = 512,000 tokens total):
  * 100 seqs (40%): Prose / encyclopedia (`Salesforce/wikitext`, wikitext-103-raw-v1 train)
  *  63 seqs (25%): Code (Python stdlib + `iamtarun/python_code_instructions_18k_alpaca` train)
  *  50 seqs (20%): Instructions, dialogue & structured JSON (`tatsu-lab/alpaca` train)
  *  37 seqs (15%): Math reasoning (`openai/gsm8k`, main train split ONLY)

Offline tooling only; never on the serving path.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import struct
import sys

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer


def load_golden_token_seqs(path: Path) -> list[list[int]]:
    seqs: list[list[int]] = []
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
        for key, info in sorted(hdr.items()):
            if not key.startswith("ids_"):
                continue
            off0, off1 = info["data_offsets"]
            f.seek(base + off0)
            arr = np.frombuffer(f.read(off1 - off0), dtype="<i4")
            seqs.append(arr.tolist())
    return seqs


def pack_chunks(
    texts: list[str],
    tok: Tokenizer,
    sep_id: int,
    target_seqs: int,
    seq_len: int,
    rng: random.Random,
) -> np.ndarray:
    """Tokenize shuffled documents into `[target_seqs, seq_len]` int32 chunks separated by `sep_id`."""
    order = list(texts)
    rng.shuffle(order)
    buf: list[int] = []
    chunks: list[list[int]] = []
    need = target_seqs * seq_len
    for doc in order:
        if not doc or len(doc) < 24:
            continue
        ids = tok.encode(doc, add_special_tokens=False).ids
        if not ids:
            continue
        buf.extend(ids)
        buf.append(sep_id)
        while len(buf) >= seq_len and len(chunks) < target_seqs:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= target_seqs:
            break
    if len(chunks) < target_seqs:
        raise RuntimeError(
            f"Corpus exhausted before collecting {target_seqs} x {seq_len} ({len(chunks)} collected; need {need} tokens)"
        )
    return np.asarray(chunks, dtype="<i4")


def collect_wikitext_docs(min_tokens_char_est: int = 800_000) -> list[str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    docs: list[str] = []
    cur: list[str] = []
    total_chars = 0
    for row in ds:
        txt = row["text"]
        s = txt.strip()
        # WikiText article titles look like ` = Title = `
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if cur:
                joined = "\n".join(cur)
                if len(joined) >= 200:
                    docs.append(joined)
                    total_chars += len(joined)
                cur = []
        if s:
            cur.append(txt.rstrip("\n"))
        if total_chars >= min_tokens_char_est * 3:
            break
    if cur:
        joined = "\n".join(cur)
        if len(joined) >= 200:
            docs.append(joined)
    return docs


def collect_code_docs(rng: random.Random, min_chars: int = 1_500_000) -> list[str]:
    docs: list[str] = []
    total_chars = 0

    # 1. Python stdlib source files (100% repo-independent)
    stdlib_dir = Path(os.__file__).resolve().parent
    py_files = sorted(stdlib_dir.glob("*.py"))
    rng.shuffle(py_files)
    for p in py_files:
        try:
            src = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(src) >= 300:
            docs.append(f"# file: {p.name}\n{src}")
            total_chars += len(src)
        if total_chars >= min_chars // 2:
            break

    # 2. Public Python instruction/solution pairs in Qwen4 ChatML + <think> format
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    for row in ds:
        prompt_txt = (row.get("instruction") or "").strip()
        inp_txt = (row.get("input") or "").strip()
        out_txt = (row.get("output") or "").strip()
        user_msg = f"{prompt_txt}\n{inp_txt}".strip() if inp_txt else prompt_txt
        joined = (
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n```python\n{out_txt}\n```<|im_end|>"
        )
        docs.append(joined)
        total_chars += len(joined)
        if total_chars >= min_chars:
            break
    return docs


def collect_alpaca_json_docs(min_chars: int = 1_200_000) -> list[str]:
    ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
    docs: list[str] = []
    total_chars = 0
    for i, row in enumerate(ds):
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        user = f"{inst}\n\n{inp}".strip() if inp else inst
        if i % 2 == 0:
            rec = {"instruction": inst, "output": out}
            if inp:
                rec["input"] = inp
            ans = json.dumps(rec, ensure_ascii=False, indent=2)
        else:
            ans = out
        if i % 3 == 0:
            think_body = f"\nLet me address this request carefully: {inst[:120]}\n"
        else:
            think_body = "\n"
        txt = (
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>{think_body}</think>\n{ans}<|im_end|>"
        )
        docs.append(txt)
        total_chars += len(txt)
        if total_chars >= min_chars:
            break
    return docs


def collect_gsm8k_train_docs(min_chars: int = 900_000) -> list[str]:
    # Explicitly `train` split ONLY (never `test`).
    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    docs: list[str] = []
    total_chars = 0
    for row in ds:
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        if "####" in a:
            cot, final = a.split("####", 1)
            cot, final = cot.strip(), final.strip()
        else:
            cot, final = a, a
        txt = (
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n{cot}\n</think>\n{final}<|im_end|>"
        )
        docs.append(txt)
        total_chars += len(txt)
        if total_chars >= min_chars:
            break
    return docs


def verify_no_overlap(arr: np.ndarray, golden_seqs: list[list[int]]) -> None:
    if not golden_seqs:
        return
    # Build n-gram sets per golden prompt length (full prompt + any 12-token window for long prompts)
    ngrams_by_k: dict[int, set[tuple[int, ...]]] = {}
    for g in golden_seqs:
        for k in {len(g), min(12, len(g))}:
            if k <= 0:
                continue
            s = ngrams_by_k.setdefault(k, set())
            for i in range(len(g) - k + 1):
                s.add(tuple(g[i : i + k]))
    for row_idx in range(arr.shape[0]):
        row = arr[row_idx].tolist()
        for k, gset in ngrams_by_k.items():
            for i in range(len(row) - k + 1):
                sub = tuple(row[i : i + k])
                if sub in gset:
                    raise AssertionError(
                        f"Overlap detected with golden sequence! row={row_idx} pos={i} k={k} sub={sub}"
                    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen4 tokenizer.json")
    ap.add_argument("--out", type=Path, required=True, help="Output flat little-endian int32 [num_seqs, seq_len] bin")
    ap.add_argument("--exclude-golden", type=Path, default=None, help="Optional golden safetensors to verify 0 overlap")
    ap.add_argument("--num-seqs", type=int, default=250)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    sep_id = tok.token_to_id("<|endoftext|>")
    if sep_id is None:
        sep_id = tok.token_to_id("<|im_end|>")
    if sep_id is None:
        sep_id = 0
    print(f"[calib-build] vocab_size={vocab_size}, sep_id={sep_id}", flush=True)

    rng = random.Random(args.seed)
    n_total = args.num_seqs
    n_wiki = int(round(0.40 * n_total))
    n_code = int(round(0.25 * n_total))
    n_chat = int(round(0.20 * n_total))
    n_math = n_total - n_wiki - n_code - n_chat
    print(f"[calib-build] mix: wiki={n_wiki}, code={n_code}, alpaca/json={n_chat}, gsm8k-train={n_math}", flush=True)

    wiki_arr = pack_chunks(collect_wikitext_docs(), tok, sep_id, n_wiki, args.seq_len, rng)
    code_arr = pack_chunks(collect_code_docs(rng), tok, sep_id, n_code, args.seq_len, rng)
    chat_arr = pack_chunks(collect_alpaca_json_docs(), tok, sep_id, n_chat, args.seq_len, rng)
    math_arr = pack_chunks(collect_gsm8k_train_docs(), tok, sep_id, n_math, args.seq_len, rng)

    combined = np.concatenate([wiki_arr, code_arr, chat_arr, math_arr], axis=0)
    perm = list(range(combined.shape[0]))
    rng.shuffle(perm)
    combined = np.ascontiguousarray(combined[perm], dtype="<i4")

    assert combined.shape == (args.num_seqs, args.seq_len)
    min_id, max_id = int(combined.min()), int(combined.max())
    assert 0 <= min_id and max_id < vocab_size, (min_id, max_id, vocab_size)

    special_counts = {}
    for sp in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        tid = tok.token_to_id(sp)
        if tid is None:
            raise AssertionError(f"Missing special token in tokenizer.json: {sp}")
        cnt = int(np.sum(combined == tid))
        special_counts[sp] = (tid, cnt)
        if sp != "<|endoftext|>" and cnt < 100:
            raise AssertionError(f"Expected >=100 occurrences of {sp} (id={tid}), got {cnt}")
    print(f"[calib-build] special tokens: {special_counts}", flush=True)

    if args.exclude_golden is not None:
        golden_seqs = load_golden_token_seqs(args.exclude_golden)
        verify_no_overlap(combined, golden_seqs)
        print(f"[calib-build] verified 0 overlap against {len(golden_seqs)} golden sequences", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(combined.tobytes())
    nbytes = args.out.stat().st_size
    assert nbytes == args.num_seqs * args.seq_len * 4
    print(
        f"[calib-build] wrote {args.out}: shape={combined.shape} int32 ({nbytes} bytes), "
        f"unique_tokens={len(np.unique(combined))}, id_range=[{min_id}, {max_id}]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
