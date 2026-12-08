# Path A + Path B Roadmap: Closing the Gap to TensorFold `rc3m` on `gfx1201`

Reference target (`jayleaton/qwen4-35b-a3b-tensorfold` `rc3m`, `Qwen4-35B-A3B EXL3 4.36 bpw v3` on `1× Radeon AI PRO R9700 @ 300 W`):
- `DFlash2 code (1 stream)`: `405.1 tok/s` | `DFlash2 edit (1 stream)`: `614.5 tok/s`
- `Prefill`: `12,970 tok/s` (`8K`) | `12,710 tok/s` (`32K`)
- `Concurrent c=16`: `623 tok/s` distinct | `1,008 tok/s` same-prompt
- `Quality`: `KL 0.0191`, `96.20%` top-1 agreement

## Measured Phase 6K Baseline (`a11da59`, `FITQ 5.00 bpw` & `FP8`)
| Config | Decode `c=1` (`128..16K`) | `DFlash2`/`MTP` (`128`) | `c=4` / `c=16` | Prefill (`1K/4K/16K`) | Quality |
|---|---|---|---|---|---|
| `1× FITQ5` | `100.8/98.8/96.2/89.5` | `239.9` (`296` synth) | `252.5 / 576.7` | `6,210 / 6,402 / 5,403` | `GSM8K 0.960` |
| `TP=2 FITQ5` | `118.7/115.6/112.0/102.6` | `275.2` | `312.7 / 836.6` | `8,220 / 9,184 / 7,910` | `GSM8K 0.960` |
| `DP=2 FITQ5` (HTTP) | — | — | `246.9 / 512.1` | `5,821 / 6,199 / 5,050` | `GSM8K 0.960` |
| `TP=2 FP8` | `113.6/110.5/107.1/98.5` | `176.7` (`MTP k=3`) | `287.0 / 745.1` | `8,336 / 9,901 / 8,413` | `KL 0.01509, GSM8K 0.960` |

## Two-Path Strategy (Approved: Path A -> Path B)

### Path A — Wave 1 (Phase 7A): Squeeze `FITQ5` + `FP8` Kernels & Runtime
1. **DFlash2 Fast `HeadScreen` Top-16 + `2-bit` `M=1` `HeadScreen` experiment:** Replace DFlash2's `508 MB` full `Plain8` `lm_head` projection with 4-bit WMMA Top-16 (`fhs_q4` reuse, zero extra weight VRAM) + exact 32-row rescore; test 2-bit `M=1` `HeadScreen` (`163 MB` vs `292 MB`) for main `c=1`.
2. **Prefill Chunk `4096` + Direct Atomic FP32 MoE `w2` Scatter + Parallel PLE Gather:** Halve chunk count on `4K–32K` prefill, eliminate `128 MiB` `fitq_moe_ypair` write/read + `scatter_combine_bf16`, and parallelize host RAM PLE gather across `4` persistent threads + double-buffered pinned staging.
3. **`M=1` Decode Fusion:** 1-launch fused GDN `conv+qk_norm+beta_g+recurrent` (`0-bit-diff`, saves `60` launches/tok), fused single-pass `Plain8 M=1 rot_out=128` (`10.38%` of `c=1`), and zero-LDS router audit.
4. **`c=16` `bm16_tiled` FITQ MoE + Apples-to-Apples Bench Arms:** Direct atomic `w2` on `bm16_tiled`, `rows == 1` unrolled SIMT fast path (`15.44%` of `c=16`), and `--prompt-style code|edit` + `--same-prompt` in `magneto-bench`.

### Path B — Phase 7B & Phase 8
- **Phase 7B (Path A — Wave 2):** Guided by Phase 7A `rocprofv3` traces: planar prefill `mHC`, WMMA QSA key indexer + fused Q-norm/RoPE, 5-to-1 `M=1` QSA fusion, 16-row DFlash2 verify `WMMA mHC`.
- **Phase 8 (Path B — Native Qwen4 `EXL3 4.36 bpw`):** Stage `jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3`, promote EXL3 to `core/kernels/`, add Qwen4 EXL3 loader + prepacked `W4A8` wide WMMA prefill + 4-bit DFlash2 to match/beat every `1×` `rc3m` metric while keeping `2× TP=2` / `DP=2` scaling.
