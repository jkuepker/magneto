# magneto

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700 (gfx1201)" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP multi-architecture inference engine targeting 1× and 2× AMD Radeon AI PRO R9700 (<code>gfx1201</code>, RDNA 4, 32 GiB GDDR6, PCIe Gen5 P2P).</strong>
</p>

Zero Python, zero PyTorch, zero garbage collection, and zero RCCL in the serving hot path — engineered natively for discrete GDDR6 VRAM with unified runtime abstractions (`IModelGraph`, `IStatePool`, `ISpecDrafter`, `ITokenizer`), wave32 SIMT & RDNA 4 BF16/FP8/INT8 WMMA kernels (`1133/1133` compiled `gfx1201` kernels with zero register spills), `hipBLASLt`, paired single-device Dual-GPU `HipGraph`s synchronized via 2 µs `SCOPE_SYSTEM` P2P flags, Linux `epoll` + `eventfd` OpenAI HTTP/SSE streaming, and `O_DIRECT` NVMe prefix caching.

---

## Benchmarks (1× & 2× AMD Radeon AI PRO R9700 · `gfx1201` · ROCm 10.2)

### `Qwen/Qwen4-35B-A3B` (Phase 5D Native & Official `localeval` HTTP · `FP8` & FITQ `5.00bpw`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | TTFT (`1K / 4K / 16K`) | Verification & Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B-FP8` (native)** | `2× TP=2`, `spec=off` | **`101.4 / 99.4 / 95.5 / 87.0`** | **`268.5 / 556.5`** *(pure @ 128; `549.7` 1K, `388.5` 16K)* | **`7,483.4 / 7,710.4 / 6,618.6`** | **`0.16 / 0.57 / 2.59 s`** | G1-Q `short 1.31e-3`, `code 1.41e-4`, `mean 1.47e-2`, `0/14` misses, `0` nonfinite |
| **`Qwen4-35B-A3B-FP8` (native)** | `2× TP=2`, `spec=mtp` | **`132.6 / 107.2` *(`rep0 140.9`)* `/ 125.9 / 110.3`** | **`328.4 / 555.6`** *(pure; `251.9` `c=4@16K`, `388.0` `c=16@16K`)* | **`7,453.1 / 7,592.3 / 6,381.8`** | **`0.16 / 0.58 / 2.69 s`** | `T=0` MTP `12/12` exact (**`+21.5%`** 4K prefill via Class-F MTP) |
| **`Qwen4-35B-A3B-FP8` (`localeval` HTTP)** | `2× TP=2`, `spec=mtp` | **`129.9 / 117.5 / 114.7 / 101.7`** *(pk `252.8`)* | **`240.5 / 356.9`** *(e2e `+7.1%` `c=4`)* | **`7,333 / 7,573 / 5,909`** *(srv `7,719`, marg `11,143`)* | **`0.14 / 0.54 / 2.82 s`** | **GSM8K `0.960` (`24/25`) @ `141.9 tok/s` (`19.2 s`)** · `0` capture fails |
| **`Qwen4-35B-A3B-FP8` (native 4A)** | `2× TP=2`, `spec=dflash` | `93.3 /` **`125.6`** `/ 86.9 / 99.2` *(128t `k=3`: **`120.6`**)* | `213.3 / 515.9` *(pure)* | `5,665.7 / 5,355.3 / 4,834.0` | `0.18 / 0.76 / 3.39 s` | `T=0` DFlash2 `12/12` exact (`+29.3%` ungated `128t`) |
| **`Qwen4-35B-A3B-FITQ-5.00` (native)** | `2× TP=2`, `spec=off` | **`98.2 / 94.5 / 92.5 / 84.5`** | **`270.9 / 527.8`** *(pure; `524.5` 1K, `372.0` 16K)* | **`6,765.4 / 7,059.4 / 6,156.9`** | **`0.17 / 0.62 / 2.77 s`** | `Plain8` 1-pass + 8-row Split-K (`+7.7%` 4K prefill, `+4.3–5.1%` `c=16`) |
| **`Qwen4-35B-A3B-FITQ-5.00` (native)** | `2× TP=2`, `spec=dflash` | **`117.2 / 104.5 / 99.2` *(`rep0 125.7`)* `/ 84.7`** | **`270.7 / 527.9`** *(pure; `+4.2–5.1%` `c=16`, `371.7` 16K)* | **`6,604.7 / 6,678.9 / 5,984.9`** | **`0.18 / 0.65 / 2.85 s`** | `T=0` DFlash2 `12/12` exact (`rows_exact` 0-bit-diff preserved) |
| **`Qwen4-35B-A3B-FITQ-5.00` (`localeval`)** | `2× TP=2`, `spec=dflash` | **`99.0 / 117.3 / 95.0 / 82.3`** *(pk `211.8`)* | **`198.4 / 332.3`** *(e2e `+3.6%` `c=16`)* | **`6,486 / 6,598 / 5,665`** *(srv `6,927`, marg `9,010`)* | **`0.15 / 0.62 / 2.94 s`** | **GSM8K `0.960` (`24/25`) @ `169.3 tok/s` (`17.3 s`)** · `0` capture fails |
| **`Qwen4-35B-A3B-FITQ-5.00` (`localeval`)** | `2× DP=2`, `spec=dflash` | **`101.8 / 81.4 / 85.6 / 72.7`** | **`207.2 / 416.0`** *(e2e `+4.1%` `c=16`)* | **`5,009 / 5,028 / 4,239`** *(srv `5,177`)* | **`0.20 / 0.81 / 3.93 s`** | Shared host-RAM PLE `DP=2` (`0.33 / 0.89 s` batched TTFT) |
| **`Qwen4-35B-A3B-FITQ-5.00` (native 4A)** | `1×`, `spec=off` | `67.7 / 67.7 / 66.0 / 64.2` | `193.4 / 336.9` *(pure)* | `4,640.6 / 4,040.9 / 3,573.5` | `0.22 / 1.01 / 4.58 s` | `+24.4% c=16` vs F2b (`verify_golden` `0.0267`, `0` nonfinite) |
| **`Qwen4-35B-A3B-FITQ-5.00` (`localeval`)** | `1×`, `spec=dflash` | **`89.3 / 96.6 / 76.4 / 72.0`** *(pk `153.8`)* | **`157.9 / 243.1`** *(e2e `+3.1%` `c=16`)* | **`5,066 / 5,000 / 4,195`** *(srv `5,204`, marg `7,033`)* | **`0.20 / 0.82 / 3.97 s`** | `T=0` DFlash2 `12/12` exact · **5K** 4K prefill on single 32 GiB R9700 |

#### Hybrid Recurrent-State Prefix Cache (`Qwen4PrefixCache` · L1 RAM + L2 `O_DIRECT` SSD @ 4096 Tokens, Phase 5A Batched DMA)

| Case (`FP8 TP=2 --spec mtp`) | Cached / Prompt | Measured TTFT | Speedup vs Cold | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Cold Baseline** | `0 / 4,119` | `864.81 ms` | `1.0×` baseline | Full chunk-64 WY + BF16-WMMA prefill |
| **L1 Host-RAM LRU Hit** | `4,096 / 4,119` | **`75.99 ms`** | **`11.38×`** | **`COLD == RAM` 100% bitwise exact** (`gdn_state` + KV + QSA + `PleContext`) |
| **Turn-2 Post-Decode Hit** | `4,142 / 4,160` | **`72.95 ms`** | **0.0 ms capture tail** | Post-deliver async-safe capture of Turn-1 completion |
| **L2 `O_DIRECT` NVMe SSD Restore** | `4,096 / 4,119` | **`57.69 ms` SSD read** (`793.59 ms` TTFT) | Across server restart | `155.3 MiB` (`2.82 GB/s` NVMe) · **`COLD == RAM == SSD` bitwise exact** |

### `thinkingmachines/Inkling-2-Mini` (Phase 1 & Phase 4C Zero-Regression Verified vs `v0.5.0`)

| Configuration | Topology & Spec | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | TTFT (`1K / 4K / 16K`) | Verification & Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FITQ 2.89bpw` (native)** | `2× EP=2`, `off / dflash` | `df:` **`196.4(399.4b) / 187.1 / 199.5 / 164.9`** | `276.7 /` **`820.1`** *(pure)* | **`7,089 / 8,137 / 7,519`** | **`0.14 / 0.50 / 2.18 s`** | G1 `40/40` · `T=0 100%` · Paired `100%` HG |
| **`FITQ 2.89bpw` (`localeval` P4C)** | `2× EP=2` + `DFlash2` | `179.6 / 154.0 / 154.4 / 133.4` | `198.6 /` **`399.5`** *(e2e)* | **`5,957 / 7,641 / 7,462`** *(srv `8,095 / 7,601`)* | `0.17 / 0.54 / 2.20 s` | **GSM8K `0.960` (`24/25`) @ `275.0 tok/s` (`28.4 s`)** |
| **`FITQ 2.89bpw` (`localeval` P1)** | `2× DP=2` + `DFlash2` | `169.2 / 146.2 / 155.9 / 125.9` | **`242.6 / 498.6`** *(e2e)* | `4,625 / 6,001 / 6,139` | `0.23 / 0.69 / 2.68 s` | `DP=2` HTTP (`0.40 / 1.40 s` batched TTFT) |
| **`FITQ 2.89bpw` (native)** | `1×`, `DFlash2` | `183.1(356.8b) / 173.6 / 184.2 / 159.9` | `248.9 /` **`679.9`** *(pure)* | `5,384 / 6,413 / 5,976` | `0.19 / 0.64 / 2.74 s` | `T=0 100%` (`128..16K`, `c=1/4/16`), `100%` HG |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `1×` + `DFlash2` | `189.9 / 154.4 / 144.4 / 128.1` | `176.5 / 329.0` *(e2e)* | `4,768 / 6,023 / 6,124` | `0.22 / 0.69 / 2.68 s` | HTTP parity lock (`5,340 / 6,308 / 6,216` srv) |
| **`turbo-v5.dynamo` (`localeval` HTTP)** | `1×` + `DFlash2` | `178.8 / 145.9 / 145.6 / 131.5` | `163.6 / 279.4` *(e2e)* | `4,340 / 6,261 / 6,338` | `0.24 / 0.66 / 2.60 s` | G3 `8.38e-3 (0/364)`, `/metrics` contract PASS |

<details>
<summary>Verify gates & regenerate chart</summary>

- **Compiler & ISA:** `0` warnings (`-Wall -Wextra -Werror`) across host and device builds; **`1133/1133`** compiled `gfx1201` kernels in `magneto-bench` & `magneto-serve` at `PRIV=0, VSP=0, SSP=0`.
- **Tests:** `6/6` CPU ctests (`0.75 s`, incl. `mtp_use_class_f` & profit-gate property tests) and **`10/10` GPU ctests (`50.40 s`) PASS** (`core_hip`, `p2p_allreduce` + `wire_bf16` loopback, `inkling2` FITQ/EXL3/attention/MoE/forward/DFlash2, `qwen4` FP8/GDN/mHC/GQA/QSA/Split-K/causal-DFlash2 + `{64K,192K,1M,8M}` staging prefix-cache + FITQ `Split-K w13` / `fast2048` / 4-block GDN / grouped-QSA / early-EOS verify property tests); `35B FP8 KL21` **`0.014673`** (`0/14`, `0` nonfinite); `FP8 MTP` (`12/12`), `FITQ5` (`12/12`), & `INK289` (`9/9`) `T=0` parity sweeps + `4/4` official `localeval 0.4.0` HTTP configs (`0.960` GSM8K) PASS.
- **Regenerate chart:** `python3 tools/render_benchmarks_chart.py` (plus `resvg-py` for `docs/assets/benchmarks.png`).

</details>

---

## Architecture (`core/` + `models/<arch>/`)

| Component | Path | Highlights |
| :--- | :--- | :--- |
| **Discrete-VRAM HAL & Kernels** | [`core/`](core/), [`include/magneto/`](include/magneto/) | `HipDevice`, `DeviceArena`, `PinnedPool` (`<= 512 MiB`), `pread` streaming weight uploads, `hipBLASLt`, BF16-WMMA FlashAttention + Split-K, FITQ v1.0 trellis/WMMA kernels, `dflash_ops`, PCIe Gen5 P2P slot barriers |
| **State, Cache, Tokenizer & Server** | [`core/cache/`](core/cache/), [`core/tokenizer/`](core/tokenizer/), [`core/server/`](core/server/) | `IStatePool` (paged KV + fixed per-slot recurrent/conv state snapshots), `RadixTree` + `O_DIRECT` SSD store, tiktoken + HF BPE tokenizers, `epoll`+`eventfd` HTTP/SSE & Prometheus `/metrics` |
| **`qwen4` (`Qwen/Qwen4-35B-A3B`)** | [`models/qwen4/`](models/qwen4/) | FP8 (`128×128` block scale) + FITQ `5.00bpw`, host-RAM hashed `ple_embedding` (`~20.8–21.1 GiB` shared RSS), chunk-64 WY Gated DeltaNet WMMA prefill, Split-K/WMMA GQA + QSA sparse indexer, 4-stream `mHC`, native `MTP` & causal `gqa=8` `DFlash2` (`1×`, `DP=2`, `TP=2`) |
| **`inkling2` (`Inkling-2-Mini`)** | [`models/inkling2/`](models/inkling2/) | Exact 48-visit `inkling2_loop`, byte-exact `.dynamo` v1 (`p12`, `turbo-v5`, `exl3`) + native `.fitq` v1.0 (`2.89bpw`, `4.70bpw`), `WHT-Q4` KV, NVFP4 QAT & FITQ `DFlash2` (`1×`, `DP=2`, `EP=2`) |

---

## Quick Start

### 1. Build (Inside `magneto-rocm-dev:rocm10.2.0`)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DGPU_TARGETS=gfx1201
cmake --build build -j
ctest --test-dir build -L cpu --output-on-failure
```

### 2. Serve & Benchmark

```bash
# Dual R9700 TP=2 — Qwen4-35B-A3B-FP8 with native MTP
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --tp 2 --spec mtp \
  --model /path/to/Qwen4-35B-A3B-FP8 \
  --port 8080

# Dual R9700 DP=2 — Qwen4-35B-A3B-FITQ-5.00bpw + DFlash2 (shared host-RAM PLE)
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --dp 2 --spec dflash \
  --model /path/to/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq \
  --dflash-model /path/to/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq \
  --port 8080

# Dual R9700 EP=2 — Inkling-2-Mini FITQ 2.89bpw + DFlash2
HIP_VISIBLE_DEVICES=0,1 ./build/magneto-serve \
  --ep 2 --spec dflash \
  --model /path/to/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake.fitq \
  --dflash-model /path/to/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake.fitq \
  --port 8080

# Native greedy T=0 speculative parity check
./build/magneto-bench parity-check \
  --tp 2 --spec dflash \
  --model /path/to/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq \
  --dflash-model /path/to/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq \
  --contexts 128,1024,4096,16384 --batch 1,4,16 --gen-tokens 32
```
