# Phase 3 — Qwen4-35B-A3B-FP8 `gfx1201` Roofline & Speed (`2x R9700, TP=2`)

Status: active plan (designed with Claude Opus review of `9f159d5` + `rocprofv3` baselines).
Baseline: commit `9f159d5` (Phase 2, correctness-first). Model/sharding: `2026-12-04-phase2-qwen4-tp2.md` §1.
Kernel contracts: `models/qwen4/kernels/qwen4_kernels.hpp`.
G1-Q tolerances: `qwen4-tiny` `rel_l2 <= 5.0e-3`, `max_abs <= 5.0e-2`, `top1 == 100%`; `35B` short `KL21 <= 5.0e-3` & overall `engine <= 1.0e-2`, `top1 >= 97%`, `conf_miss == 0`, `nonfinite == 0`.

---

## 0. Context & Measured Bottlenecks (`9f159d5`)

Phase 2 baseline (`--gen-tokens 64 --reps 1`):
- `spec=off`: `c=1` decode `74.4 / 57.3 / 45.4 / 44.7 tok/s` (`128/1K/4K/16K`, `HG 98.4/98.4/96.9/88.7%`); `c=4` pure `210.3 / 172.9 / 142.4 / 123.4`; `c=16` pure `375.9 / 345.3 / 294.3 / 156.4`; `c=1` prefill `467.3 / 513.9 / 499.3 / 492.0 tok/s`.
- `spec=mtp`: `c=1` decode `71.1(1.66) / 66.8(1.91) / 64.8(2.21) / 88.3(3.10) tok/s`; `c=4` pure `127.0 / 117.3 / 105.5 / 97.7`; `c=16` pure `297.1 / 253.1 / 198.1 / 102.2`.

`rocprofv3 --kernel-trace --stats` on `p1_prefill2048` (`ctx=2048, b=1`):
- `k_moe_fp8_gate_up` (`23.97%`) + `k_moe_fp8_down` (`16.53%`) = **40.50%** (per-token SIMT GEMV with zero weight reuse across tokens).
- `k_gdn_chunk64` = **30.89%** (`46.67 ms/call`: `dim3(nv*4, num_seqs)` with 1 wave/block = 64 waves on 64 CUs, 4x redundant `L/A/P` scalar loops).
- `k_hc_up_mix` (`8.39%`) + `k_hc_down` (`4.41%`) = **12.80%** (per-token SIMT GEMV reloading replicated `w_down`/`w_up` on every token).
- `k_p2p_allreduce_2rank` (`3.27% F32 + 1.08% BF16`) = **4.35%**.
- `k_gqa_attn` = **3.92%** (plus `4K/16K` decode drop `74.4 -> 45.4 tok/s`: 1 wave per `(t, Q_head)` serial loop over `sel` -> `page_table` -> KV, `dense_attn=false` under graph capture).
- `k_shared_down_combine` (`1.59%`) + `k_shared_gate_up` (`1.01%`) = **2.60%**.
- `__amd_rocclr_copyBuffer` = **1.45%** (`72,004` calls from per-token `embed_tokens` `copy_d2d_async` in `qwen4_graph.cpp`).

---

## 1. Hardware Roofline (`TP=2`, per rank, `627 GB/s` GDDR6 measured, `191 TF BF16 / 383 TF FP8`)

| Component (per decoded token) | Sharding | MiB / rank | Min time (ms @ 627 GB/s) |
|---|---|---:|---:|
| GDN proj (`qkv 16 + z 8 + a/b 0.1 + out 8` × 30) | head/col sharded | 964 | 1.61 |
| GDN `S` state read+write (2 × 1 MiB × 30) | per-slot | 60 | 0.10 |
| GQA proj (`q 16 + k 1 + v 1 + o 8` × 10) | head/col sharded | 260 | 0.43 |
| QSA `idx_qk_proj` (`2.5 MiB` × 10) | replicated | 25 | 0.04 |
| MoE routed (`8 × 1.5 MiB FP8` × 40) | `I`-sharded | 480 | 0.80 |
| MoE shared (`3 MiB`) + router (`1 MiB`) × 40 | `I`-sharded / repl | 160 | 0.27 |
| mHC (`2 × (w_down 4 + w_up 4 + w_inj 0.06)` × 40 + final `8`) | **replicated** | 653 | 1.09 |
| `lm_head` (`124,160 × 2048` BF16) | vocab-sharded | 485 | 0.81 |
| **Total weights + `S` (`ctx <= 2K`)** *(23% replicated)* | | **3,087** | **5.16** |
| + KV `@4K` (`1 KB/pos/layer × 10`) / `@16K` (QSA `<=2051` + `1 MiB` groups × 10) | per-slot | +40 / +30 | +0.07 / +0.05 |

- **AllReduce:** 80 calls/tok (`2`/layer) + logits gather; latency floor ~3 us/call (~0.24 ms/tok).
- **`c=16` decode step:** `2.49 GiB` shared + `~100.7` unique experts (`5.90 GiB`) + `0.94 GiB` `S` ≈ `10.0 GB` -> `~16.0 ms` floor (`~1000 tok/s`).
- **Prefill compute:** `~3.84 GFLOP/tok/rank` (~20 us @ 191 TF BF16, FP8 WMMA pushes dense MoE even lower); GDN `chunk64` FP32 `~79 MFLOP/tok`; GQA `~168 MFLOP/tok`.

| Scenario | Floor | Phase 2 Baseline | **Phase 3 Gate** | Stretch |
|---|---:|---:|---:|---:|
| `c=1` decode `128 / 1K` | 5.4 ms -> 185 | `74.4 / 57.3` | **`>= 100` @ 128 (`105 / 100`)** | `125` |
| `c=1` decode `4K / 16K` | 5.5 ms -> 182 | `45.4 / 44.7` | **`100 / 95`** *(within ~10% of 128)* | `120` |
| `c=1` `spec=mtp` `128` | — | `71.1 (1.66)` | **`>= 150`** (`c=4/16 >= spec=off`) | `175+` |
| `c=16` pure decode `128 / 4K / 16K` | ~935–1000 | `375.9 / 294.3 / 156.4` | **`>= 500` (`600 / 560 / 500`)** | `750` |
| `c=1` prefill `4K / 16K` | ~50K compute | `499.3 / 492.0` | **`>= 6,000` (`2,500+` min acceptable pre-3E)** | `>= 6,000` |

---

## 2. Global Execution & Precision Rules

1. **Exactness predicate (`rows_exact`):** Add `bool rows_exact = true` to `launch_moe_fp8_routed`, `launch_moe_shared_combine`, `launch_hc_read`, `launch_hc_mixer`. Plumb `ex.recurrent` from `phase_*` and `rows_exact || mtp || n == 1` in `head_rank` (never key numerics on `T`).
2. **Class X (`rows_exact == true`, decode `R=1` & verify `R<=kQ4MaxVerifyRows`):** SIMT only, row-local reduction order independent of batch size `R`, bitwise identical `1 == R` and `eager == graph`. Guarantees `100%` bitwise `T=0` MTP parity.
3. **Class F (`rows_exact == false`, prefill & non-recurrent):** Grouped WMMA / `hipBLASLt` (`HIPBLAS_COMPUTE_32F`) allowed with deterministic fixed accumulation (no float atomics).
   - **MoE FP8 WMMA (`AGENTS.md` §3):** Use native RDNA 4 `v_wmma_f32_16x16x16_fp8_fp8` (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` or FP8 `rocwmma`) with `128×128` `weight_scale_inv` applied per 128-K tile in FP32 and per-128-block (or per-row) FP8 activation scale; if FP8 activation quantization exceeds G1-Q tolerance, fall back to exact FP8->BF16 in-register dequant + `v_wmma_f32_16x16x16_bf16` and document the G1-Q comparison.
   - **Attention:** BF16 WMMA only (NEVER FP8 attention).
4. **Graph-safe device partitioning:** Fixed upper-bound grids exiting early on `device` counts; no host readbacks or host sorting; keep `_ref` kernels available for G0-Q unit tests.
5. **Hygiene:** Zero `<hip/` in pure-C++ headers, `-Wall -Wextra -Werror`, `PRIV=0, VSP=0, SSP=0`, LDS `<= 64 KB`, `g_inv=0` (`q4_lds_barrier()`), avoid `2048*k +- 64` wave stalls.

---

## 3. Optimization Slices (Ordered by Amdahl ROI + Context-Drop Priority)

### Slice 3A — MoE FP8 Grouped WMMA Prefill + Batched Decode (`qwen4_moe_fp8.hip`, `qwen4_graph.cpp`)
- `k_moe_bucket`: grid `(E)`, block `256` scans `ids[0..T*K)` via wave32 ballot/popcnt -> `bucket[e*T + j]`, `cnt[e]`, compacted active experts `act[]` / `n_act` (no host scan/readback).
- **Class X (`rows_exact`):** `k_moe_gate_up_x` / `k_moe_down_x` (`16B` FP8 loads, register-cached weight fragments looping over `cnt[e]` for `B=4..16` weight reuse while maintaining bitwise lane-order identity) + `k_moe_combine` (`Σ_k↑ w_k * part[t, k, n]`). Target: `c=1` routed `<= 1.1 ms/tok`, `c=16` MoE `<= 9 ms/step`.
- **Class F (`!rows_exact`):** Grouped FP8 WMMA `k_moe_gate_up_wmma` (`M64 × N64`, `K=128` blocks scaled in FP32) & `k_moe_down_wmma`, plus `hipBLASLt` (`linear_bf16`) for `shared_expert` `gate`/`up`/`down` with a small `silu*mul+sgate` combine kernel. Target: prefill share `40.5% -> <= 3%`.

### Slice 3B — Parallel Chunk-64 WY GDN Prefill (`qwen4_gdn.hip`)
- Split `k_gdn_chunk64` (`46.7 ms/call`) into two FLA-style passes (`Class F`), leaving `k_gdn_recurrent` untouched as Class X bitwise anchor (vectorize `float4` state load/store only if bitwise-identical):
  1. `k_gdn_chunk_prep`: grid `(ceil(T/64) + num_seqs_cap, nv)`, block `256` — computes `Gs`, `Bs`, `L`, column-parallel `A=(I-L)^-1`, `W = A(β e^G ⊙ K)`, `U = A(β ⊙ V)` (`F32` in workspace, `20 KB/tok/rank`), and `P = (q_i · k_j) e^{G_i - G_j}` across ALL chunks in parallel (`no 4x redundant work`).
  2. `k_gdn_chunk_scan`: grid `(nv * 8 v-tiles of 16 cols, num_seqs)`, block `256` — holds `S[:, 16 cols]` in `8 KB` LDS and sweeps chunks (`U' = U - W S`, `o`, `S` update).
- Target: `46.7 ms/call -> <= 3 ms/call` at `ctx=2048` (`prefill share 30.9% -> <= 2%`).

### Slice 3C — Split-K GQA/QSA Decode + Dense Fast Path + BF16 WMMA GQA Prefill (`qwen4_gqa_qsa.hip`)
- `k_gqa_attn_split` (Class X, row-local split factor `<= 9`): grid `(T, nkv, 9)`, block `256` (8 Q-heads/block), `32`-pos K/V LDS tiles (`528 B` stride, bank-conflict free), **dense fast path** when `sel == nullptr` or `count == pos + 1` (skips dependent `sel` indirection while remaining bitwise-identical under the dense==sparse contract!) + `k_gqa_attn_combine` merging splits in ascending order + `* sigmoid(gate)`.
- **Class F prefill attention (`!rows_exact`):** BF16 WMMA FlashAttention (`v_wmma_f32_16x16x16_bf16`, FP32 accum, NEVER FP8) for `head_dim=256`.
- `k_qsa_score`: skip when `pos + 1 <= 2051` inside kernel/fast-path, stride-loop bounded grid for `L > 2051`.
- Target: `4K`/`16K` `c=1` decode within `<= 10%` of `128`, attention `<= 0.3 ms/tok`.

### Slice 3D — Fast mHC (`Class X` + `Class F`) & Paired Graph Prewarm (`qwen4_mhc.hip`, `qwen4_graph.cpp`)
- **Class X (`k_hc_down_x`, `k_hc_up_mix_x`):** Multi-wave K-split across `8192` (`8` waves × `1024`, fixed wave-ascending LDS merge) + register-resident `W_up` slices looping over `T` for `B=4..16` weight reuse (`2,112` waves vs `264` today).
- **Class F (`!rows_exact`):** Split `hn` F32 into `(a_hi, a_lo)` BF16 pair -> `hipBLASLt` / BF16 WMMA (`M64 × N64 × K32`), preserving `rel_l2 <= 1e-5` on `x`/`inj`. Target: `mHC <= 1.4 ms/tok` at `c=1`, prefill share `12.8% -> <= 1.5%`.
- `prewarm_graphs()`: capture decode `B ∈ {1, 2, 4, 8, 16}`, verify `R ∈ {2..4}`, and MTP draft at startup (`100.0%` decode/verify `HipGraph` hit rate).

### Slice 3E — Glue (`embed` kernel, Node Fusion, Adaptive/Batched MTP) & Phase 3 Exit (`qwen4_graph.cpp`, `qwen4_mtp.cpp`, `qwen4_engine.cpp`)
- Replace per-token `embed_tokens` `copy_d2d_async` loop (`72,004` `copyBuffer` calls) with device `k_hc_enter_embed` reading `token_ids` from `blob_` (`m_.embed_row_copies == 0`).
- Trim per-layer graph nodes (`-25%`): fuse `k_gdn_conv + qk_norm` (for `T<=8` / single-chunk), `k_qsa_norm_rope + compress + pending`, `k_router_topk + k_moe_bucket`.
- **Batched / Profit-Gated MTP:** Batch `MTP` forward/propose across active slots in one graph launch for `B <= kSpecMaxBatch` and gate per `(B, m)` bucket (`EMA(accepted+1) * t_dec(B) > 1.05 * t_ver(B, m)`) so `spec=mtp >= spec=off` everywhere while pushing `c=1 spec=mtp` toward `>= 150 tok/s`.
- Full exit gate on `tatooine`: `0 warnings`, `100% PRIV=0`, `ctest -L cpu` & `ctest -L gpu` PASS (zero `inkling2` regression), `qwen4-check` (`TP=1/2`), `35B G1-Q`, `T=0` MTP `12/12`, full `magneto-bench speed`, live `magneto-serve` check, `STATE.md` + `unanimis`.
