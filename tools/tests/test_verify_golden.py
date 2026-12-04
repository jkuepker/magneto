"""Unit tests for `tools/verify_golden.py` (offline, CPU-only, numpy; no external safetensors dependency)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import unittest

import numpy as np

from tools.dtypes import f32_to_bf16_u16
from tools.verify_golden import (
    DEFAULT_GOLDEN_DIR,
    _resolve_default_golden_dir,
    check_gate,
    compare_topk_to_full_logits,
    compare_topk_to_topk_dict,
    evaluate_http_server,
    evaluate_offline_dump,
    main as verify_golden_main,
    resolve_golden_path,
)


def _write_safetensors(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: dict[str, str] | None = None,
    bf16_keys: set[str] | None = None,
) -> None:
    """Minimal pure-numpy safetensors writer (zero external `safetensors` dependency)."""
    bf16_keys = bf16_keys or set()
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata

    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        if name in bf16_keys:
            raw = np.ascontiguousarray(f32_to_bf16_u16(arr), dtype="<u2").tobytes()
            st_dtype = "BF16"
            shape = list(arr.shape)
        else:
            c_arr = np.ascontiguousarray(arr)
            if c_arr.dtype == np.float32:
                raw = c_arr.astype("<f4").tobytes()
                st_dtype = "F32"
            elif c_arr.dtype == np.float16:
                raw = c_arr.astype("<f2").tobytes()
                st_dtype = "F16"
            elif c_arr.dtype == np.int32:
                raw = c_arr.astype("<i4").tobytes()
                st_dtype = "I32"
            elif c_arr.dtype == np.uint32:
                raw = c_arr.astype("<u4").tobytes()
                st_dtype = "U32"
            elif c_arr.dtype == np.int64:
                raw = c_arr.astype("<i8").tobytes()
                st_dtype = "I64"
            elif c_arr.dtype == np.uint8:
                raw = c_arr.astype("u1").tobytes()
                st_dtype = "U8"
            else:
                raise TypeError(f"Unsupported test tensor dtype: {c_arr.dtype}")
            shape = list(c_arr.shape)

        end = offset + len(raw)
        header[name] = {"dtype": st_dtype, "shape": shape, "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)


class TestVerifyGolden(unittest.TestCase):
    def test_kl21_exact_and_perturbed_full_logits(self) -> None:
        # True vocab logits over V=64, take exact top-20 reference logprobs.
        rng = np.random.default_rng(7)
        true_logits = rng.normal(0.0, 1.5, size=(64,)).astype(np.float32)
        true_logits[11] = 10.0  # strong confident winner (p1 - p2 >= 0.5)
        m = float(np.max(true_logits))
        lse = m + np.log(np.sum(np.exp(true_logits - m)))
        log_probs = true_logits - lse
        top20 = np.argsort(-log_probs)[:20].astype(np.int32)
        top20_lps = log_probs[top20].astype(np.float32)

        exact = compare_topk_to_full_logits(top20, top20_lps, true_logits)
        self.assertTrue(exact.top1)
        self.assertEqual(exact.overlap, 5)
        self.assertLess(exact.kl21, 1e-10)
        self.assertLess(exact.kl, 1e-10)
        self.assertTrue(exact.confident)
        self.assertFalse(exact.nonfinite)

        noisy_logits = true_logits + rng.normal(0.0, 0.02, size=(64,)).astype(np.float32)
        noisy = compare_topk_to_full_logits(top20, top20_lps, noisy_logits)
        self.assertTrue(noisy.top1)
        self.assertGreater(noisy.kl21, 0.0)
        self.assertLess(noisy.kl21, 1e-3)

        bad_logits = true_logits.copy()
        bad_logits[5] = np.nan
        bad = compare_topk_to_full_logits(top20, top20_lps, bad_logits)
        self.assertTrue(bad.nonfinite)
        self.assertEqual(bad.kl21, float("inf"))

    def test_topk_sparse_dict_missing_token_floor_and_gates(self) -> None:
        probs = np.linspace(0.5, 0.005, 20)
        probs /= np.sum(probs) * 1.02  # leave ~2% tail
        ref_ids = np.arange(20, dtype=np.int32)
        ref_lps = np.log(probs).astype(np.float32)

        exact_dict = {int(i): float(lp) for i, lp in zip(ref_ids, ref_lps)}
        st_exact = compare_topk_to_topk_dict(ref_ids, ref_lps, exact_dict)
        self.assertTrue(st_exact.top1)
        self.assertLess(st_exact.kl21, 1e-10)
        self.assertEqual(st_exact.missing_tokens, 0)

        # Drop rank-19 token cleanly and verify bounded tail allocation
        partial_dict = {int(i): float(lp) for i, lp in zip(ref_ids[:-1], ref_lps[:-1])}
        st_miss = compare_topk_to_topk_dict(ref_ids, ref_lps, partial_dict)
        self.assertEqual(st_miss.missing_tokens, 1)
        self.assertTrue(st_miss.top1)

        ok_g2, _ = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.003, "top1_pct": 99.0, "confident_misses": 1},
            gate="g2",
            tier="short",
        )
        self.assertTrue(ok_g2)
        fail_g2_kl, reasons_kl = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.005, "top1_pct": 98.0, "confident_misses": 0},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_kl)
        self.assertIn("g2/short", reasons_kl[0])

        # Enforce default G2 confident-miss & min-top1 limits and G3 4k=1.40e-2 ceiling.
        fail_g2_miss, reasons_miss = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.002, "top1_pct": 99.0, "confident_misses": 2},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_miss)
        self.assertIn("confident_misses=2 > 1", reasons_miss[0])

        fail_g2_top1, reasons_top1 = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.002, "top1_pct": 96.5, "confident_misses": 0},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_top1)
        self.assertIn("96.50% < 97.00%", reasons_top1[0])

        fail_g3_4k, reasons_4k = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.015, "top1_pct": 95.0, "confident_misses": 5},
            gate="g3",
            tier="4k",
        )
        self.assertFalse(fail_g3_4k)
        self.assertIn("0.015 > 0.014 (g3/4k)", reasons_4k[0])

        # Verify resolve_golden_path never falls back silently to short when long/4k is absent.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "inkling2-mini-vllm-short-top20.safetensors").write_bytes(b"stub")
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "long", tdp, gate="g3")
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "4k", DEFAULT_GOLDEN_DIR, gate="g2")

    def test_offline_dump_evaluation_full_bf16_topk_and_json_prompt_logprobs(self) -> None:
        rng = np.random.default_rng(11)
        t_rows, vocab = 6, 32
        logits = rng.normal(0.0, 1.5, size=(t_rows, vocab)).astype(np.float32)
        lse = np.log(
            np.sum(np.exp(logits - np.max(logits, axis=1, keepdims=True)), axis=1, keepdims=True)
        ) + np.max(logits, axis=1, keepdims=True)
        lps = logits - lse
        t_ids = np.argsort(-lps, axis=1)[:, :20].astype(np.int32)
        t_lps = np.take_along_axis(lps, t_ids, axis=1).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            golden_p = tdp / "inkling2-mini-vllm-short-top20.safetensors"
            _write_safetensors(
                {"ids_0": np.arange(t_rows, dtype=np.int32), "topk_ids_0": t_ids, "topk_logprobs_0": t_lps},
                golden_p,
                metadata={"prompts": json.dumps([{"name": "unit_0"}])},
            )

            # 1. Full FP32 logits safetensors dump from magneto-bench
            dump_st = tdp / "dump.safetensors"
            _write_safetensors({"logits_0": logits}, dump_st)
            tot, prompts = evaluate_offline_dump(golden_p, dump_st)
            self.assertEqual(tot.n, t_rows)
            self.assertLess(tot.summary()["mean_kl21"], 1e-12)
            self.assertEqual(prompts[0].greedy_match_len, t_rows)

            # 2. BF16 logits safetensors dump (exercises bf16_u16_to_f32 path)
            dump_bf16 = tdp / "dump_bf16.safetensors"
            _write_safetensors({"logits_0": logits}, dump_bf16, bf16_keys={"logits_0"})
            tot_bf, _ = evaluate_offline_dump(golden_p, dump_bf16)
            self.assertEqual(tot_bf.n, t_rows)
            self.assertLess(tot_bf.summary()["mean_kl21"], 1e-4)

            # 3. Top-K safetensors dump
            dump_topk = tdp / "dump_topk.safetensors"
            _write_safetensors({"topk_ids_0": t_ids, "topk_logprobs_0": t_lps}, dump_topk)
            tot_tk, _ = evaluate_offline_dump(golden_p, dump_topk)
            self.assertEqual(tot_tk.n, t_rows)
            self.assertLess(tot_tk.summary()["mean_kl21"], 1e-10)

            # 4. JSON row_offset=1 format matching PromptLogprobsResult
            json_p = tdp / "dump.json"
            json_rows = [None] + [
                {str(int(k)): float(v) for k, v in zip(t_ids[r], t_lps[r])} for r in range(t_rows - 1)
            ]
            json_p.write_text(json.dumps({"prompts": [{"row_offset": 1, "rows": json_rows}]}))
            tot_j, _ = evaluate_offline_dump(golden_p, json_p)
            self.assertEqual(tot_j.n, t_rows - 1)
            self.assertLess(tot_j.summary()["mean_kl21"], 1e-10)

    def test_http_server_evaluation_and_cli(self) -> None:
        rng = np.random.default_rng(23)
        t_rows, vocab = 5, 32
        logits = rng.normal(0.0, 1.5, size=(t_rows, vocab)).astype(np.float32)
        lse = np.log(
            np.sum(np.exp(logits - np.max(logits, axis=1, keepdims=True)), axis=1, keepdims=True)
        ) + np.max(logits, axis=1, keepdims=True)
        lps = logits - lse
        t_ids = np.argsort(-lps, axis=1)[:, :20].astype(np.int32)
        t_lps = np.take_along_axis(lps, t_ids, axis=1).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            golden_p = tdp / "inkling2-mini-vllm-short-top20.safetensors"
            # ids_0 has length t_rows + 1 so rows[1..t_rows] align with golden rows[0..t_rows-1]
            prompt_ids = np.arange(10, 10 + t_rows + 1, dtype=np.int32)
            _write_safetensors(
                {"ids_0": prompt_ids, "topk_ids_0": t_ids, "topk_logprobs_0": t_lps},
                golden_p,
                metadata={"prompts": json.dumps([{"name": "http_0"}])},
            )

            class MockHandler(BaseHTTPRequestHandler):
                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    ids = req["prompt"]
                    rows: list[object] = [None]
                    for j in range(1, len(ids)):
                        g = j - 1
                        rows.append(
                            {
                                str(int(k)): {"logprob": float(v), "rank": r + 1, "decoded_token": f"t{int(k)}"}
                                for r, (k, v) in enumerate(zip(t_ids[g], t_lps[g]))
                            }
                        )
                    body = json.dumps(
                        {
                            "id": "cmpl-magneto-1",
                            "object": "text_completion",
                            "choices": [{"index": 0, "text": "", "prompt_token_ids": ids, "prompt_logprobs": rows}],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                    pass

            srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                tot, per_p = evaluate_http_server(golden_p, f"http://127.0.0.1:{port}/v1", "inkling-2-mini")
                self.assertEqual(tot.n, t_rows)
                self.assertEqual(len(per_p), 1)
                self.assertLess(tot.summary()["mean_kl21"], 1e-10)

                json_out = tdp / "report.json"
                rc = verify_golden_main(
                    [
                        "--golden",
                        str(golden_p),
                        "--url",
                        f"http://127.0.0.1:{port}/v1",
                        "--model",
                        "inkling-2-mini",
                        "--gate",
                        "g2",
                        "--json-out",
                        str(json_out),
                    ]
                )
                self.assertEqual(rc, 0)
                rep = json.loads(json_out.read_text())
                self.assertTrue(rep["passed"])
                self.assertEqual(rep["overall"]["n"], t_rows)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_magneto_golden_dir_env_and_real_goldens_if_present(self) -> None:
        old = os.environ.get("MAGNETO_GOLDEN_DIR")
        try:
            os.environ["MAGNETO_GOLDEN_DIR"] = "/tmp/custom-magneto-goldens"
            self.assertEqual(_resolve_default_golden_dir(), Path("/tmp/custom-magneto-goldens"))
        finally:
            if old is None:
                os.environ.pop("MAGNETO_GOLDEN_DIR", None)
            else:
                os.environ["MAGNETO_GOLDEN_DIR"] = old

        if not DEFAULT_GOLDEN_DIR.exists():
            self.skipTest("magneto golden dir not present")
        for ps in ("short", "long"):
            p_g2 = resolve_golden_path(None, ps, DEFAULT_GOLDEN_DIR, gate="g2")
            self.assertIn("oracle", str(p_g2))
            self.assertTrue(p_g2.exists())
        for ps in ("short", "long", "4k"):
            p_g3 = resolve_golden_path(None, ps, DEFAULT_GOLDEN_DIR, gate="g3")
            self.assertIn("vllm", str(p_g3))
            self.assertTrue(p_g3.exists())


if __name__ == "__main__":
    unittest.main()
