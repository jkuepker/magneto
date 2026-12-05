# STATE.md — `magneto`

**Last Updated:** 2026-12-04  
**Current Focus:** **Phase 2 complete (`models/qwen4/` `2x R9700 TP=2` correctness-first bring-up verified; working tree uncommitted pending commit & Phase 3 approval)**. Implemented streaming safetensors `TP=2` loader (`19.35 GiB/card` symmetric VRAM, `12,620 MiB` peak host `VmRSS`), host-RAM PLE n-gram lookup, `Qwen4Tokenizer` + `Qwen4ChatEncoder` (reasoning + XML tool calls), SIMT `128x128` FP8 MoE, recurrent GDN (`FP32`), 4-stream `mHC`, dense/QSA `head_dim=256` gated GQA, and native `MTP`. Verified `-Wall -Wextra -Werror` 0 warnings, `792/792` kernels `PRIV=0, VSP=0, SSP=0`, `6/6` CPU + `10/10` GPU ctest PASS, `13/13` pytest PASS, G0-Q + `qwen4-tiny` G1-Q (`TP=1 & TP=2`, `rel_l2 9.5e-4`), 35B G1-Q (`engine` `KL21 9.62e-3, top1 97.30%, conf_miss 0/14`; `spec` `KL21 1.24e-2, top1 91.89%, conf_miss 0/13`), `T=0` MTP `12/12` bitwise parity, live `magneto-serve` OpenAI/SSE/tools/`prompt_logprobs`/`/metrics` PASS, and Phase 2 baseline `speed` (`--spec off` & `--spec mtp`). **Predecessor `/opt/code/inkling-2-mini-magneto` archived (`191ec9d`, `/data/src/inkling-2-mini-magneto` read-only).**  
**Target Hardware:** 1x and 2x AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GiB GDDR6/card, 640 GB/s spec) on `tatooine`, PCIe Gen5 P2P (`--devices 0` / `--dp 2` / `--ep 2` / `--tp 2`).  
**Predecessor:** `/opt/code/inkling-2-mini-magneto` `v0.5.0` (code `b856a9c`, archived at `191ec9d`), frozen as the zero-regression `inkling2` baseline.

---

## 1. Verified `tatooine` Environment Summary

Audited read-only (`fleetq #14391–#14393`); staging status as verified for the `magneto` plan. Production `radiance` was not touched.

| Resource | Value |
|---|---|
| **OS / Kernel** | Ubuntu 24.04.4 LTS (`noble`), Linux `7.0.0-43-generic` x86_64 |
| **CPU / Host RAM** | AMD Ryzen 9 9900X (12C / 24T, 64 MiB L3) · 61 GiB RAM (8 GiB swap; ~29 GiB available while `radiance` runs) |
| **Storage** | `/` 228 GB NVMe (100 GB free) · `/data` **1.9 TB NVMe (1.4 TB free)** |
| **GPUs** | 2x AMD Radeon AI PRO R9700 (`PCI 03:00.0` & `07:00.0`, Dev `7551 rev c0`), `render` GID 993, `video` GID 44 |
| **Host ROCm** | None (`/opt/rocm` absent on host). All builds and runs execute inside `magneto-rocm-dev:rocm10.2.0` |
| **Container Stack** | ROCm 10.2.0 / HIP 7.17, AMD clang 24, `hipBLASLt`, `rocBLAS`, header-only `rocWMMA`, `rocprofv3 1.4.2` (`libdw1t64`), `cmake 3.28.3`, `ninja 1.11.1`, `ccache 4.9.1`, `fmt 9.1.0`, `llhttp 9.4.3`, `simdjson 4.6.11` |
| **Production Service** | `systemd --user` `radiance` (`stilldeadcode/radiance:1.17.0`, TP=2, ~31 GB/card) **running untouched on `:8080`** |
| **Source Staging** | `/data/src/magneto` (active) · predecessor `/data/src/inkling-2-mini-magneto` (archived read-only at `191ec9d`) |
| **`inkling2` Staged (verified)** | `/data/models/magneto/{weights,fitq,fitq_vectors,golden}` · tokenizer `/data/models/intarsia/Inkling-2-Mini`. *Expected contents (per predecessor STATE, not re-audited per directory):* `.dynamo` `p12` / `turbo-v5` / `exl3`, `dflash2-nvfp4-qat`, FITQ `2.89bpw` / `4.70bpw` + `DFlash2-6.00bpw`, FITQ `FORMAT.md` vectors, G2/G3 goldens |
| **`qwen4` Checkpoint** | **Staged:** `/data/models/magneto/qwen4/Qwen4-35B-A3B-FP8` (`60.16 GB`, 33 safetensors shards, 64,361 tensors; plus `RadixArk/Qwen4-35B-A3B-Dflash2` staged alongside) · goldens under `/data/models/magneto/golden/qwen4/` (`tiny`, `qwen4-35b-short-top20-engine.safetensors`, `qwen4-35b-short-top20.safetensors`) |

---

## 2. Live Stats & Quality Scoreboard

Updated at **every GPU milestone** (see `AGENTS.md` §7).

### 2.1 `inkling2` Zero-Regression Baseline (frozen; `inkling-2-mini-magneto` code `b856a9c`, `HEAD` `49af42c`, untagged)

Every `magneto` `inkling2` row must match or beat these rows, within run-to-run noise. Two baselines apply:
- **FITQ tiers:** `v0.5.0` (`b856a9c`). Phases 8–11 measured FITQ only.
- **`.dynamo` tiers (`p12` / `turbo-v5` / `exl3`):** the last official measurement is `v0.4.0` (`63a4834`), so those rows are the `.dynamo` baseline (§2.1.2).

#### 2.1.1 `v0.5.0` FITQ Baseline (`b856a9c`)

| Milestone / Engine | Tier & Spec | Decode (tok/s)<br/>`128 / 1K / 4K / 16K` (`c=4 / c=16`) | Prefill (tok/s)<br/>`1K / 4K / 16K` | TTFT (s)<br/>`1K / 4K / 16K` | Quality Indicator<br/>(KL21 · Parity · GSM8K) |
|---|---|---:|---:|---:|---|
| **`magneto-bench` P11B (`2x EP=2 FITQ 2.89`)** | Native `--ep 2` PCIe Gen5 P2P, `off` / `df` | `off:` **`98.2 / 92.6 / 87.4`** (`281.1 / 521.8(c8) / `**`866.4`** pure, `694.1` e2e)<br/>`df:` **`237.8(410.0b) / 175.1(188.2b) / 172.2`** | **`7,140 / 8,247 / 7,596`** *(128: `2,225`)* | **`0.14 / 0.50 / 2.17`** | **PASS** · 4K KL21 `3.08e-2 (9/8226, 0 nonfinite)` · **`T=0` 100%** · **Paired `100.0%` HG** |
| **`magneto-bench` P11B (`2x EP=2 FITQ 4.70`)** | Native `--ep 2` PCIe Gen5 P2P, `off` | `off:` **`89.6 / 85.4`** (`235.6 / 450.7(c8) / `**`759.6`** pure, `617.4` e2e) | **`6,602 / 7,702 / 7,132`** *(128: `2,013`)* | **`0.16 / 0.54 / 2.31`** | **PASS** · **`T=0` 100%** · **Paired `100.0%` HG** |
| **`localeval` P11 (`2x EP=2 FITQ 2.89bpw`)** | **`--ep 2`** + `DFlash2` *(HTTP)* | **`188.3 / 173.4 / 170.6 / 134.6`** (**`198.7 / 397.0`** e2e, TTFT `0.57 / 2.05s`; pk **`584.6` @ 1K**) | **`5,074 / 7,541 / 7,390`** *(srv **`8,064 / 7,586`**, marg **`9,041`** @ 4K)* | **`0.20 / 0.55 / 2.23`** | **PASS** · **GSM8K `0.960` @ `264.7 tok/s` (`28.8 s`)** · `unanimis` `6491e0d0` / `e899e1da` |
| **`localeval` P11 (`2x EP=2 FITQ 4.70bpw`)** | **`--ep 2`** + `DFlash2` *(HTTP)* | **`159.2 / 134.5 / 160.7 / 131.2`** (**`175.2 / 349.0`** e2e, TTFT `0.63 / 2.21s`; pk **`693.9` @ 4K**) | **`5,490 / 7,047 / 6,954`** *(srv **`7,495 / 7,088`**, marg **`7,794`** @ 4K)* | **`0.19 / 0.59 / 2.36`** | **PASS** · **GSM8K `0.960` @ `217.1 tok/s` (`38.7 s`)** · `unanimis` `8ab5b1d9` / `3d1c5666` |
| **`localeval` P11 (`2x EP=2 WHT-Q4 32K`)** | **`--ep 2`** `FITQ 2.89bpw wht-q4` *(1K–32K)* | **`152.4 / 144.7 / 125.6 / 117.3`** (**`193.5 / 367.3`** e2e; pk `459.9`) | **`5,873 / 7,233 / 6,977 / 6,348`** *(1K/4K/16K/32K; srv **`7,647 / 7,104 / 6,398`**)* | **`0.18 / 0.57 / 2.35 / 5.25`** | **PASS** · **`6,348 tok/s` 32K cold HTTP prefill (`5.25 s`)** · `unanimis` `abfb6c5d` |
| **`localeval` P11 (`2x DP=2 FITQ 2.89bpw`)** | `--dp 2` + `DFlash2` *(HTTP)* | **`192.5 / 152.3 / 153.4 / 136.7`** (**`246.1 / 506.5`** e2e, TTFT **`0.37 / 1.33s`**; pk **`640.4`**) | **`4,765 / 5,974 / 6,206`** *(srv `6,331 / 6,305`)* | **`0.22 / 0.69 / 2.65`** | **PASS** · `10.10 GB/card` · `unanimis` `100173cd` |
| **`localeval` P11 (`1x FITQ 2.89bpw`)** | `1x` + `DFlash2` *(HTTP)* | **`174.4 / 158.1 / 153.5 / 132.0`** (**`176.5 / 329.1`** e2e; TTFT `0.73 / 2.62s`; pk **`480.5`**) | **`4,765 / 6,001 / 6,094`** *(srv `6,298 / 6,194`)* | **`0.22 / 0.69 / 2.70`** | **PASS** · `1x` `c=16` HTTP `329.1` e2e / `736.3` pure · `unanimis` `b43278eb` |
| **`localeval` P11 (`1x FITQ WHT-Q4 32K`)** | `1x FITQ 2.89bpw wht-q4` *(1K–32K)* | **`143.9 / 142.3 / 122.3 / 125.3`** (**`170.0 / 307.8`** e2e; pk `475.9`) | **`4,694 / 5,810 / 5,826 / 5,395`** *(1K/4K/16K/32K)* | **`0.22 / 0.71 / 2.82 / 6.17`** | **PASS** · **`125.3 tok/s @ 32K`** · `unanimis` `1d49ae99` |
| **`localeval` P11 (`1x FITQ 4.70bpw`)** | `1x` + `DFlash2` *(HTTP)* | **`150.0 / 128.2 / 134.2 / 123.2`** (**`147.6 / 277.9`** e2e; TTFT `0.84 / 2.94s`; pk `334.6`) | **`4,179 / 5,395 / 5,529`** *(srv `5,680 / 5,615`)* | **`0.25 / 0.77 / 2.97`** | **PASS** · `1x` `4.70bpw` `c=16` `277.9` e2e / `615.6` pure · `unanimis` `b90b5f03` |

**`v0.5.0` global invariants (must hold in `magneto`):** `748/748` kernels `PRIV=0, VSP=0, SSP=0` (0 warnings) · `100.0%` HipGraph hit rate (incl. paired dual-GPU graphs) · `100%` bitwise `T=0` parity (`spec=off == spec=dflash`, `c=1/4/16`, `128..16K`).

#### 2.1.2 `v0.4.0` `.dynamo` Baseline (`63a4834`; `p12` / `turbo-v5` / `exl3`)

These rows are copied verbatim from the predecessor `STATE.md` (Phase 7 rows). They remain the frozen reference for `.dynamo` tiers, because Phases 8–11 did not re-measure them.

| Milestone / Engine | Tier & Spec | Decode (tok/s)<br/>`128 / 1K / 4K / 16K` (`c=4 / c=16`) | Prefill (tok/s)<br/>`1K / 4K / 16K` | TTFT (s)<br/>`1K / 4K / 16K` | Quality Indicator<br/>(KL21 · Parity · GSM8K) |
|---|---|---:|---:|---:|---|
| **Phase 7 `magneto-bench` (`v0.4.0`)** (`63a4834`) | Native `T=4224`, `off` / `df` / `wht_q4` | `turbo off:` **`102.5`** · `df:` **`189.4 / 157.6b / 170.3 / 159.9b`** (`+11..13%`) · `32K Q4:` **`128.0b`**<br/>`c=4/16 pure:` **`211.6 / 445.6`** (`turbo`), **`198.4 / 483.9 (+19.1%)`** (`exl3`), `190.7 / 384.3` (`p12`) | **`turbo: — / 6,693 / 6,227`**<br/>**`p12: — / 6,634 / 6,182`**<br/>**`exl3: 4,583 / 5,783 (+8.8%) / 5,454 (+8.6%)`** | **`— / 0.61 / 2.63`** *(turbo)*<br/>`32K Q4:` **`6.08`** | **PASS (G0–G3)** · `p12` G2 **`1.63e-3 (0/360)`** / `3.03e-3` · 4K `9.72e-3 (3/8226)` · `turbo` G3 **`8.38e-3 (0/364)`** · `T=0` **100%** · **`575/575 PRIV=0`** · **`100.0%` HG** |
| **Official `localeval` P7 (`1× turbo-v5`)** (`63a4834`) | `turbo-v5` + `DFlash2` *(HTTP LAN)* | **`167.9 / 148.6 (+11.6%) / 154.8 (+8.5%) / 141.5`** (**`162.8 / 284.0`** e2e; TTFT `0.80 / 2.55s`; pk **`478.1`**) | **`4,445 / 6,349 / 6,424`** *(srv **`6,698 / 6,532`**, marg `13,206 / 7,430 / 6,448`)* | **`0.23 / 0.65 / 2.56`** | **PASS** · **GSM8K `0.960` @ `200.0 tok/s` (`40.8s`!)** · `unanimis` `50e0fbed` / `ab7bd337` |
| **Official `localeval` P7 (`1× p12`)** (`63a4834`) | `p12` + `DFlash2` *(HTTP LAN)* | **`149.5 (+12.7%) / 126.9 / 132.5 (+12.4%) / 122.1`** (**`151.2 / 255.4`** e2e; TTFT `0.75 / 2.61s`; pk `340.6`) | **`4,356 / 6,200 / 6,306`** *(srv **`6,558 / 6,410`**, marg `7,234 / 6,337`)* | **`0.24 / 0.67 / 2.61`** | **PASS** · **GSM8K `0.960` @ `176.9 tok/s` (`44.6s`)** · `unanimis` `7426fd93` / `85714e7c` |
| **Official `localeval` P7 (`1× exl3`)** (`63a4834`) | `exl3` + `DFlash2` *(HTTP LAN)* | **`143.1 / 128.6 / 121.8 / 113.6`** (**`142.9 / 256.5 (+5.9%)`** e2e; TTFT `0.83 / 2.93s`; pk `304.5`) | **`3,545 / 5,456 (+8.0%) / 5,517 (+9.8%)`** *(srv **`5,721 / 5,600`**, marg **`6,672 / 5,536`**)* | **`0.29 / 0.76 / 2.98`** *(-0.30s!)* | **PASS** · **GSM8K `0.960` @ `167.2 tok/s` (`48.1s`)** · `unanimis` `b248643c` / `625776c9` |
| **Official `localeval` P7 (`1× WHT-Q4 32K`)** (`63a4834`) | `turbo-v5 wht_q4 + df` *(1K–32K)* | **`143.2 / 147.3 / 134.2 / 112.1`** (**`159.2 / 264.2`** e2e; TTFT `0.74 / 2.61s`; pk `238.1` @ 32K `+29.1%`) | **`4,302 / 5,928 / 5,893 / 5,551`** *(srv `5,592` @ 33.3K)* | **`0.24 / 0.70 / 2.79 / 6.00`** | **PASS** · **Beats M5 Max `108.7` & `v0.3.0` `109.7`** · `unanimis` `8378e9e0` |
| **Official `localeval` P7 (`2× DP=2 turbo-v5`)** (`63a4834`) | `DP=2` `--devices 0,1` + `DFlash2` | **`183.1 (+10.3%) / 136.8 / 153.8 / 143.8`** (**`226.6 / 452.0`** e2e, TTFT **`0.42 / 1.33s`**; pk **`495.9`**!) | **`4,385 / 6,248 / 6,373`** *(srv **`6,741`**, marg `7,291 / 6,417`)* | **`0.24 / 0.66 / 2.58`** | **PASS** · **GSM8K `0.960` @ `195.5 tok/s` (`40.9s`)** · `unanimis` `4ed8d9d9` / `a73e6a04` |
| **Official `localeval` P7 (`2× DP=2 exl3`)** (`63a4834`) | `DP=2` `--devices 0,1` + `DFlash2` | **`141.4 / 121.8 / 123.8 / 116.1`** (**`194.8 / 389.6`** e2e, TTFT **`0.49 / 1.52s`**; pk `333.0`) | **`4,009 / 5,430 / 5,577 (+10.2%)`** *(srv **`5,869 / 5,712`**, marg **`6,159 / 5,628`**)* | **`0.26 / 0.76 / 2.95`** *(-0.30s!)* | **PASS** · `9.69 GB/card` dual-card DP=2 · `unanimis` `19ca3f15` |

`v0.4.0` `.dynamo` G2/G3 references (`p12` G2 short `1.63e-3`, `turbo-v5` G3 short `8.38e-3`) are the KL21 values Phase 1 must reproduce for those tiers.

#### 2.1.3 Phase 1 Measured Results (`core/` + `models/inkling2/`, Parity Lock)

| Milestone / Engine | Tier & Spec | Decode (tok/s)<br/>`128 / 1K / 4K / 16K` (`c=4 / c=16`) | Prefill (tok/s)<br/>`1K / 4K / 16K` | TTFT (s)<br/>`1K / 4K / 16K` | Quality Indicator<br/>(KL21 · Parity · GSM8K) |
|---|---|---:|---:|---:|---|
| **`magneto-bench` P1 (`2x EP=2 FITQ 2.89`)** | Native `--ep 2`, `off` / `df` | `off:` **`98.0 / 92.8 / 88.5 / 81.1`** (`276.7 / `**`820.1`** pure, `753.7` e2e)<br/>`df:` **`196.4(399.4b) / 187.1 / 199.5 / 164.9`** | **`7,089 / 8,137 / 7,519`** *(128: `2,198`)* | **`0.14 / 0.50 / 2.18`** | **PASS** · G1 `tiny` `40/40` · **`T=0` 100%** · **Paired `100.0%` HG** · **`748/748 PRIV=0`** |
| **`magneto-bench` P1 (`1x FITQ 2.89`)** | Native `1x`, `df` (`c=4/16` batched) | `df:` **`183.1(356.8b) / 173.6 / 184.2 / 159.9`** (`248.9 / 679.9` pure) | **`5,384 / 6,413 / 5,976`** *(128: `1,655`)* | **`0.19 / 0.64 / 2.74`** | **PASS** · **`T=0` 100% (`128..16K`, `c=1/4/16`)** · **`100.0%` HG** · `5/5` CPU + `8/8` GPU ctest |
| **`magneto-bench` P1 (`.dynamo` KL21)** | `p12` (G2/G3) · `turbo-v5` (G3) | `— / — / — / —` *(golden-dump parity)* | `— / — / —` | `— / — / —` | **PASS (G1–G3)** · `p12` G2 **`1.63e-3 (0/360)`** / **`3.03e-3 (1/1201)`** · `p12` 4K **`9.72e-3 (3/8226)`** · `turbo` **`8.38e-3 (0/364)`** |
| **`localeval` P1 (`2x EP=2 FITQ 2.89bpw`)** | **`--ep 2`** + `DFlash2` *(HTTP)* | **`197.8 / 150.8 / 153.1 / 122.9`** (**`198.0 / 400.6`** e2e, TTFT `0.64 / 2.03s`; pk `353.3`, max `533.9`) | **`5,913 / 7,691 / 7,520`** *(srv **`8,137 / 7,659`**, marg `8,554` @ 4K)* | **`0.17 / 0.54 / 2.18`** | **PASS** · **GSM8K `0.960` @ `265.7 tok/s` (`28.8 s`)** · `unanimis` `efaa918c` / `dd3200d8` |
| **`localeval` P1 (`2x DP=2 FITQ 2.89bpw`)** | `--dp 2` + `DFlash2` *(HTTP)* | **`169.2 / 146.2 / 155.9 / 125.9`** (**`242.6 / 498.6`** e2e, TTFT **`0.40 / 1.40s`**; pk `333.7`) | **`4,625 / 6,001 / 6,139`** *(srv `5,172 / 6,294 / 6,236`)* | **`0.23 / 0.69 / 2.68`** | **PASS** · `DP=2` (`total_slots=32`) · `unanimis` `f6b8ac1c` |
| **`localeval` P1 (`1x FITQ 2.89bpw`)** | `1x` + `DFlash2` *(HTTP)* | **`189.9 / 154.4 / 144.4 / 128.1`** (**`176.5 / 329.0`** e2e; TTFT `0.73 / 2.62s`; pk `345.2`) | **`4,768 / 6,023 / 6,124`** *(srv `5,340 / 6,308 / 6,216`)* | **`0.22 / 0.69 / 2.68`** | **PASS** · `unanimis` `4007eb4d` |
| **`localeval` P1 (`1x turbo-v5.dynamo`)** | `turbo-v5` + `DFlash2` *(HTTP)* | **`178.8 / 145.9 / 145.6 / 131.5`** (**`163.6 / 279.4`** e2e; TTFT `0.75 / 2.59s`; pk `272.0`) | **`4,340 / 6,261 / 6,338`** *(srv `4,911 / 6,595 / 6,445`)* | **`0.24 / 0.66 / 2.60`** | **PASS (HTTP G3)** `8.38e-3 (0/364)` · `/metrics` `spec=off` omits `vllm:spec_decode_*` · `unanimis` `b6d593b5` |

### 2.2 `qwen4` Measured Phase 2 Baseline & Target Rows

`Qwen/Qwen4-35B-A3B-FP8` runs **`TP=2`** from start (per user decision): `19.35 GiB/card` (`20,773,187,584 B`) symmetric VRAM, `12,620 MiB` peak host `VmRSS`, and host-RAM `ple_embedding` n-gram tables. Phase 2 baseline rows use `--gen-tokens 64 --reps 1` prior to Phase 3 WMMA/chunked/batched optimizations.

| Milestone / Engine | Tier & Spec | Decode (tok/s)<br/>`128 / 1K / 4K / 16K` (`c=4 / c=16`) | Prefill (tok/s)<br/>`1K / 4K / 16K` | TTFT (s)<br/>`1K / 4K / 16K` | Quality Indicator<br/>(HF Parity · `T=0` · GSM8K) |
|---|---|---:|---:|---:|---|
| **`magneto-bench` P2 (`2x TP=2 Qwen4-35B-A3B-FP8`, `off`)** | FP8 MoE + BF16 dense/KV, `spec=off`, `HG` `88.7–98.4%` (`c=1`) | **`74.4 / 57.3 / 45.4 / 44.7`** (`210.3 / 172.9 / 142.4 / 123.4` (`c=4`) · `375.9 / 345.3 / 294.3 / 156.4` (`c=16`) pure; `111.0 / 26.8 / 7.3 / 1.9` (`c=4`), `143.9 / 29.0 / 7.5 / 1.9` (`c=16`) e2e) | **`513.9 / 499.3 / 492.0`** *(128: `467.3`)* | **`1.99 / 8.20 / 33.30`** *(128: `0.27`)* | **PASS (Phase 2)** · `792/792 PRIV=0` · `10/10` GPU ctest (incl. QSA `<=2051` exact-dense + verify ring) · `qwen4-tiny` `TP=1/2` `rel_l2 9.5e-4` · 35B `engine` `9.62e-3 (97.30%, 0/14)` / `spec` `1.24e-2 (91.89%, 0/13)` · `19.35 GiB/card` · `12,620 MiB` RSS |
| **`magneto-bench` P2 (`2x TP=2 Qwen4-35B-A3B-FP8`, `mtp`)** | FP8 MoE + BF16 dense/KV, `spec=mtp`, `HG` `72.4–97.4%` (`c=1`) | **`71.1(1.66) / 66.8(1.91) / 64.8(2.21) / 88.3(3.10)`** (`127.0 / 117.3 / 105.5 / 97.7` (`c=4`) · `297.1 / 253.1 / 198.1 / 102.2` (`c=16`) pure) | **`500.9 / 486.3 / 479.4`** *(128: `458.6`)* | **`2.04 / 8.42 / 34.18`** *(128: `0.28`)* | **PASS (Phase 2)** · **`T=0` MTP `12/12` (100% bitwise)** · Live HTTP (`/v1/models`, streaming chat, `tool_calls`, `prompt_logprobs=20`, `/metrics` omitting `vllm:spec_decode_*` when `spec=off`) PASS |
| *Target: Phase 3 Speed (`2x TP=2`)* | FP8 WMMA MoE prefill, chunk-64 GDN, BF16 WMMA GQA/QSA, paired `HipGraph`, batched `MTP` | `>=100` `spec=off` / `>=150` `mtp` @ 128 (`c=16 >= 500` pure) | `>=6,000` @ 4K / 16K | `<=0.25 / <=0.70 / <=2.8` | **Gate:** G1-Q holds · `T=0` 100% · `100.0%` HG · 100% `PRIV=0` |
| *Target: Phase 4 `localeval` (`2x TP=2`)* | HTTP + `MTP` + `Qwen4ChatEncoder` | Phase 3 values within HTTP overhead | Phase 3 values within HTTP overhead | Phase 3 values within HTTP overhead | **Gate:** GSM8K `>=` HF/vLLM reference score · `/metrics` + OpenAI contract PASS · `unanimis` logged |

- **Quality Indicator Legend:** `PASS (G2/G3)` = `tools/verify_golden.py` KL21 + confident misses + `nonfinite == 0` within thresholds · `T=0` = bitwise greedy token-ID match `spec=off == spec=<drafter>` · `GSM8K` = pinned 25-problem `localeval quality --bench gsm8k --limit 25 --pin-gsm8k` (`inkling2` target `>= 0.960`) · `HF Parity` = G1-Q per-layer / logit parity vs `transformers` reference dumps.

---

## 3. Phase Checklist

- [x] **Phase 0 — Architecture & Repo Init:** unified spec `docs/plans/2026-12-04-architecture.md` (hardware + `/data` audit, `core/` vs `models/<arch>/` layout, CMake target graph, `IModelGraph` / `IStatePool` / `ISpecDrafter` / `ITokenizer` interfaces, full `qwen4_moe` reference math + checkpoint contract, EP=2 VRAM/RAM budget, migration map); `.gitignore`, `AGENTS.md`, `STATE.md`, `scripts/tatooine_sync_build.sh`, `scripts/tatooine_gpu_run.sh` (`--dual-gpu`), `docker/Dockerfile.rocm-dev`.
- [x] **Phase 1 — Core/Model Restructure & Zero-Regression `inkling2` Port:** import `inkling-2-mini-magneto` `v0.5.0` into `core/` + `models/inkling2/`; introduce `IModelGraph` / `IStatePool` / `ISpecDrafter` / `ITokenizer` with `inkling2` as first implementation; enable `-Werror`; `748/748 PRIV=0, VSP=0, SSP=0`; `5/5` CPU + `8/8` GPU ctest PASS; G1–G3 + `T=0` 100% + scoreboard parity vs §2.1 (`1×`, `DP=2`, `EP=2`); `/metrics` + HTTP G3 verified; ready for §5.4 archive checklist.
- [x] **Phase 2 — `qwen4` Correctness Bring-up (`2x TP=2`):** staged checkpoint to `/data/models/magneto/qwen4/Qwen4-35B-A3B-FP8`; `pread` safetensors `TP=2` loader (`19.35 GiB/card` symmetric VRAM, `12,620 MiB` peak host `VmRSS`) + host-RAM PLE tables; reference kernels (`mHC`, PLE, GDN recurrent `FP32`, GQA+QSA, `128x128` FP8 MoE, `MTP`, IEEE-strict `rows_exact` SIMT `linear_bf16`); `Qwen4Tokenizer` + `Qwen4ChatEncoder`; `792/792 PRIV=0`, `6/6` CPU + `10/10` GPU ctest PASS, `13/13` pytest PASS, G0-Q + `qwen4-tiny` G1-Q (`TP=1 & TP=2`), 35B G1-Q (`engine` + `spec`), QSA `<=2051` exact-dense + verify ring, `T=0` MTP `12/12` bitwise parity, live `magneto-serve` OpenAI/SSE/tools/`prompt_logprobs`/`/metrics` PASS, and Phase 2 baseline `speed` (`--spec off` & `--spec mtp`).
- [ ] **Phase 3 — `qwen4` `gfx1201` Speed:** native FP8 WMMA `128x128` MoE prefill, chunk-64 GDN WMMA prefill, BF16 WMMA GQA/QSA prefill, paired dual-GPU `HipGraph` decode/verify, MTP `K>1`, batched `c=4/16` decode; 100% `PRIV=0`; Phase 3 target rows.
- [ ] **Phase 4 — Unified Serving & Official `localeval`:** OpenAI + tool/reasoning parity for both arches, `/metrics`, prefix cache (`RadixTree` + `SsdStore`) for hybrid recurrent state, official `localeval` speed + GSM8K for `inkling2` and `qwen4`, release `magneto v1.0.0`.
