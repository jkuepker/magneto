# Architecture Plan: `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk`, `TP=2` on 2× R9700)

Date: 2026-12-18
Status: Approved execution spec (Phase 1 Bring-Up -> Phase 2 Performance Push)

## 1. Feasibility & VRAM Budget (`tatooine`, 2× Radeon AI PRO R9700, `gfx1201`)

| Config | Per-Card Weights | KV + GDP State (32K/slot) | Free Headroom / Card | Status |
|---|---:|---:|---:|---|
| 1× R9700 (32 GiB) | 55.83 GiB | — | — | Does NOT fit natively (`44.625 GiB` MXFP4 experts > 31.86 GiB) |
| 2× R9700 (`TP=2`, BF16 trunk + MXFP4) | `~27.2 GiB` (`+0.875 GiB` MTP) | `256 MiB` KV + `12 MiB` GDP | `~3.8–4.4 GiB` | Fits cleanly |
| 2× R9700 (`TP=2`, MXFP8 trunk + MXFP4) | `~25.5 GiB` (`+0.875 GiB` MTP) | `128 MiB` FP8 KV + `12 MiB` GDP | `~5.4–6.1 GiB` | Phase 2 target (`627 GB/s/card` eff. 1.25 TB/s) |

- Text-only weight footprint (vision encoder `3.110 GiB` skipped): `55.83 GiB` total:
  - `moe_routed`: `44.625 GiB` (512 experts × 28 layers, OCP MXFP4 E2M1 + UE8M0 block-32) -> `22.313 GiB/card` (`TP=2` intermediate-split `4096 -> 2048/card`).
  - `dsa_attn` + `gdp_mixer`: `4.133 GiB` -> `2.07 GiB/card` BF16 (or `1.03 GiB/card` MXFP8 via `qscale_weight`).
  - `tok_embeddings` (`[262144, 3072]`) + `output.weight` (`[262144, 3072]`): `1.500 + 1.500 GiB` -> `0.75 + 0.75 GiB/card` vocab-sharded.
  - `moe_shared`: `1.395 GiB` -> `0.70 GiB/card` BF16 (`0.35 GiB/card` MXFP8).
  - `4 dense FFNs`: `0.596 GiB` -> `0.30 GiB/card` BF16.
  - Routers, `routed_expert_{down,up}_proj`, biases, norms, wide-residual logits: `~0.4 GiB` total.
  - Optional `mtp` (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`): `1.749 GiB` -> `0.875 GiB/card`.

## 2. Exact Verified Equations (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)

Verified against checkpoint `params.json`, `consolidated.safetensors.index.json`, shard headers, and `mistral/Mistral5-NemoChonk-Preview`:

- **Dimensions:** `dim=3072`, `vocab_size=262144` (`tekken.json` v15, `default_num_special_tokens=1000`), `rms_norm_eps=1e-5`, `unemb_logits_in_fp32=true`.
- **Hybrid Layer Pattern (72 sublayers -> 40 blocks via `blocks_of_sublayers`):**
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  - Every `M` (GDP, 32) or `*` (DSA, 8: sublayers `5,12,21,30,39,48,57,64`) starts a new block (`0..39`).
  - Dense FFNs (`-`, 4: sublayers `1,3,69,71`) attach to the preceding mixer's block under their own safetensors index (`layers.{1,3,69,71}.ffn.ffn.*`).
  - Shortcut Latent MoEs (`E`, 28) live under their preceding mixer's safetensors index (`layers.<mixer_sublayer>.{gate,router_biases,routed_expert_*,shared_experts.*,experts.*,shortcut_moe_*,ffn_norm,ffn_connection}.*`).
- **3-Stream Wide Residual (`num_residuals=3, wide_embedding=false, max_forget=0.1`):**
  - Entry: `streams[t, s, d] = embed[tok_t, d]` for `s in {0, 1, 2}`.
  - `read(streams, read_logit)`: `sum_s sigmoid(read_logit[s]) * streams[t, s, d]` (FP32 logits).
  - `write(streams, update, write_logit, retention_logit)`:
    `w[s] = 2 * sigmoid(write_logit[s])`, `r[s] = 1 - 0.1 * sigmoid(-retention_logit[s])`,
    `streams[t, s, d] = streams[t, s, d] * r[s] + update[t, d] * w[s]`.
- **GDP (32 layers, `n_qk_heads=24, n_v_heads=24, dk=128, dv=64, H_r=3, conv=4`):**
  - Depthwise causal Conv1D (`K=4`, no bias) + SiLU on `q`, `k` (`r=0..2`), `v` (`r=0..2`).
  - `log_decay = -exp(A_log) * softplus(decay + dt_bias)` (FP32), `beta = sigmoid(beta_logit)` (FP32).
  - L2-norm `q` (`eps=1e-6`, `* rsqrt(128)`) and `k[:, r]` (`eps=1e-6`) in FP32.
  - Rank-3 Householder recurrence on FP32 `S[h, 64, 128]`:
    `r=0` decays (`S *= exp(log_decay)`) then delta update; `r=1,2` delta updates with `g=0`; `r=2` reads `out = S @ (q * rsqrt(128))`.
  - Gated RMSNorm (`norm_before_gate=False`, `group_size=64`, `silu`, `eps=1e-5`):
    `y = RMSNorm_per_64(out * silu(gate), 1e-5) * o_norm.weight` -> `wo` + P2P AllReduce.
- **DSA Sparse MQA (8 layers, NoPE, `n_q=16, n_kv=1, hd=256, scale=1/16`):**
  - Indexer (`n_heads=4, hd=128, topk=2048, eps=1e-6`):
    - Full `LayerNorm` (mean + var + weight + bias) for `q_input_norm` and `k_norm`.
    - `w_idx = weights_proj(x) * (128^-0.5 * 4^-0.5)`.
    - `s(t, j) = sum_h w_idx[t, h] * ReLU(dot(q_idx[t, h], k_idx[j]))` for `0 <= j <= t`.
  - Exact dense MQA for `context <= 2048`; sparse top-2048 MQA above `2048`. Always BF16 attention + FP32 accum (never FP8 attention).
- **Dense FFN (`dim=3072, hidden=12288`, 4 layers) & Shortcut Latent MoE (28 layers):**
  - Activation: `clamped_relu2(x) = max(0, 16 * tanh(x / 16))^2`.
  - Shortcut MoE reads pre-mixer `streams` via `shortcut_moe_reader` + `shortcut_moe_pre_norm` for router + `down_proj` (`3072 -> 768`), and post-mixer `ffn_connection` + `ffn_norm` for `shared_experts` (`3072 -> 4096 -> 3072`).
  - Router: FP32 logits -> `sigmoid(logits)`, sort key `sigmoid(logits) + router_biases` (`score` space, lower ID wins ties), top-10, `weights = scores[topk] / sum(scores[topk]) * 3.16f`.
  - MXFP4 E2M1 + UE8M0 block-32 routed experts: `[512, 2048, 384]` U8 (`w1`) and `[512, 768, 1024]` U8 (`w2`) per card (`TP=2`) -> P2P AllReduce `[T, 768]` -> `routed_expert_norm` -> `routed_expert_up_proj`.

## 3. Verification Gates (`G0-N`, `G1-N`, `G2-N`)

- **G0-N (Kernel & CPU Unit Tests):**
  - `-Wall -Wextra -Werror` (`0` warnings), `100% PRIV=0, VSP=0, SSP=0`, `global_inv=0` on all compute kernels.
  - `hybrid_layer_pattern` 72-to-40 mapping, `TekkenTokenizer` BPE round-trip, `probe_model` on `params.json`.
  - GPU kernel unit parity vs FP64 CPU reference: wide residual, LayerNorm, GDP rank-3, Clamped ReLU², MXFP4 E2M1+UE8M0 dequant & MoE, router top-10 tie order, DSA exact-dense (`L <= 2048`) + sparse (`L > 2048`).
- **G1-N (`nemochonk-tiny` Golden Logit Parity):**
  - Synthetic tiny checkpoint generated from exact Mistral 5 equations (`tools/gen_nemochonk_tiny_golden.py`) matches `NemoChonkGraph` prefill + decode logits (`max_abs_diff < 2e-2` BF16, `nonfinite == 0`).
- **G2-N (Live `NemoChonk-Nano-95B` on `2× R9700`):**
  - Clean `TP=2` load within VRAM (`< 29.5 GiB/card`), coherent text/code generation, `0` non-finite outputs.
  - `inkling2` & `qwen4` zero-regression (`6/6` CPU + `11/11` GPU tests PASS).
  - Phase 2: `100.0%` HipGraph hit rate, MTP (`depth=3`) `100%` bitwise `T=0` `spec=off == spec=mtp` parity, BetterBench / `localeval speed` + GSM8K logged to `STATE.md`, `README.md`, `docs/assets/benchmarks.png`, and `unanimis`.
