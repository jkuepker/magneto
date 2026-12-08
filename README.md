# magneto

<p align="center">
  <img src="docs/assets/benchmarks.png" alt="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700 (gfx1201)" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP multi-architecture inference engine targeting 1× and 2× AMD Radeon AI PRO R9700 (<code>gfx1201</code>, RDNA 4, 32 GiB GDDR6, PCIe Gen5 P2P).</strong>
</p>

Zero Python, zero PyTorch, zero garbage collection, and zero RCCL in the serving hot path — engineered natively for discrete GDDR6 VRAM with unified runtime abstractions (`IModelGraph`, `IStatePool`, `ISpecDrafter`, `ITokenizer`), wave32 SIMT & RDNA 4 BF16/FP8/INT8 WMMA kernels (`1352/1352` compiled `gfx1201` kernels with zero register spills), `hipBLASLt`, paired single-device Dual-GPU `HipGraph`s synchronized via 2 µs `SCOPE_SYSTEM` P2P flags, Linux `epoll` + `eventfd` OpenAI HTTP/SSE streaming, and `O_DIRECT` NVMe prefix caching.

---

## Benchmarks (1× & 2× AMD Radeon AI PRO R9700 · `gfx1201` · ROCm 10.2)

### `Qwen/Qwen4-35B-A3B` (Phase 7B Native & Official `localeval` HTTP · `FP8` & FITQ `5.00bpw`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 1K / 4K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FP8` (native)** | `2× TP=2`, `off / mtp` | **`115.8`** `off` · `119.4 / 148.3` `mtp` | `293.2 / `**`758.9`** *(mtp `c=4 343.4`)* | `8,183 / `**`9,732 / 8,379`** | KL21 `0.0138` (`0/14`) · `T=0` `12/12` |
| **`FP8` (`localeval` HTTP)** | `2× TP=2`, `spec=mtp` | **`151.0 / 137.0 / 143.6`** | **`262.4 / 474.8`** | `7,750 / 8,457 / `**`7,449`** | **GSM8K `0.960` @ `149.0 tok/s`** · `0` faults |
| **`FITQ 5.00bpw` (native)** | `2× TP=2`, `off / dflash` | **`119.7`** `off` · `162.2 / 172.2` `df` | **`321.6 / 836.3`** | `8,036 / `**`9,051 / 7,886`** | `T=0` `12/12` exact (`104.4` `16K off`) |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `2× TP=2`, `dflash` (`k=15`) | **`179.0 / 152.4 / 129.9`** | `233.9 / `**`478.7`** | `7,206 / `**`8,337 / 6,994`** | **GSM8K `0.960` @ `208.4 tok/s`** · `0` faults |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `2× DP=2`, `dflash` (`k=15`) | **`125.5 / 115.6 / 111.0`** | **`254.2 / 498.7`** | `5,596 / 5,640 / `**`5,022`** | Shared-PLE `DP=2` (`32` slots) · `0` faults |
| **`FITQ 5.00bpw` (native)** | `1×`, `off / dflash` | **`101.8`** `off` · `156.1 / 139.5` `df` | **`257.0 / 581.2`** *(`668.5` same)* | `6,064 / `**`6,191 / 5,408`** | `T=0` `12/12` (`8K/32K` PF `5,811 / 5,025`) |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `1×`, `dflash` (`k=15`) | **`124.9 / 148.4 / 105.9`** | `195.1 / `**`342.3`** | `5,557 / 5,957 / 4,961` | **GSM8K `0.960` @ `170.4 tok/s`** · `0` faults |

#### Hybrid Recurrent-State Prefix Cache (`Qwen4PrefixCache` · L1 RAM + L2 `O_DIRECT` SSD @ 4096 Tokens)

| Case (`FP8 TP=2 --spec mtp`) | Cached / Prompt | Measured TTFT | Notes |
| :--- | :---: | :---: | :--- |
| **Cold Baseline** | `0 / 4,119` | `864.81 ms` | Full chunk-64 WY + BF16-WMMA prefill (`1.0×`) |
| **L1 Host-RAM LRU Hit** | `4,096 / 4,119` | **`75.99 ms`** | **`11.38×`** speedup · `COLD == RAM` 100% bitwise exact |
| **Turn-2 Post-Decode Hit** | `4,142 / 4,160` | **`72.95 ms`** | Post-deliver async-safe capture (`0.0 ms` tail) |
| **L2 `O_DIRECT` NVMe SSD Restore** | `4,096 / 4,119` | **`57.69 ms` read** (`793.59 ms` TTFT) | `155.3 MiB` (`2.82 GB/s`) · `COLD == RAM == SSD` exact |

### `thinkingmachines/Inkling-2-Mini` (Zero-Regression Verified vs `v0.5.0`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 4K`) | Batched `c=4 / c=16` | Prefill (`4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FITQ 2.89bpw` (native 6H / 7B)** | `2× EP=2`, `spec=dflash` | `259.6 / 187.7` *(6K `371.9` pk)* | `281.7 / 844.0` *(6H `918.0`, 7B `914.0` par)* | **`8,603 / 7,904`** *(7B)* | G1 `40/40` · `T=0 9/9` · `100%` HG |
| **`FITQ 2.89bpw` (`localeval` P4C)** | `2× EP=2`, `spec=dflash` | `179.6 / 154.4` | `198.6 / 399.5` | `7,641 / 7,462` | **GSM8K `0.960` (`24/25`)** @ `275.0 tok/s` |
| **`FITQ 2.89bpw` (`localeval` P1)** | `2× DP=2`, `spec=dflash` | `169.2 / 155.9` | `242.6 / 498.6` | `6,001 / 6,139` | `DP=2` HTTP (`0.40 / 1.40 s` TTFT) |
| **`FITQ 2.89bpw` (native)** | `1×`, `spec=dflash` | `183.1 / 184.2` | `248.9 / 679.9` | `6,413 / 5,976` | `T=0 100%` (`128..16K`) · `100%` HG |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `1×`, `spec=dflash` | `189.9 / 144.4` | `176.5 / 329.0` | `6,023 / 6,124` | `v0.5.0` HTTP parity |
| **`turbo-v5.dynamo` (`localeval` HTTP)** | `1×`, `spec=dflash` | `178.8 / 145.6` | `163.6 / 279.4` | `6,261 / 6,338` | G3 `8.38e-3 (0/364)` |

<details>
<summary>Verify gates & regenerate chart</summary>

- **Compiler & ISA:** `0` warnings (`-Wall -Wextra -Werror`) across host and device builds; **`1352/1352`** compiled `gfx1201` kernels in `magneto-bench` & `magneto-serve` at `PRIV=0, VSP=0, SSP=0`.
- **Tests:** `6/6` CPU ctests (`0.53 s`) and **`10/10` GPU ctests (`60.70 s`) PASS** (incl. `[7b-1]..[7b-4]` FITQ `bm16 rows_exact` & `bm64`/`bm16`/`1x8` prefetch, Wave32 `chunk_gates` + prefetched GDN scan, Multi-Token `mHC` & QSA `7B` opt properties); `qwen4-tiny` G1-Q `TP=1/2` (`1.574e-3`, `48/48`) & `35B FP8 KL21` **`0.013846`** (`0/14`, `0` nonfinite); **`T=0` parity `48/48`** (`FP8 MTP` `12/12` + `FITQ5 TP=2` `12/12` + `FITQ5 1x` `12/12` + `Inkling2 EP=2` `12/12`) + `4/4` official `localeval 0.4.0` HTTP configs (`0.960` GSM8K on `fp8-tp2`, `fitq5-tp2`, and `fitq5-1x`, `0` faults) PASS.
- **Regenerate chart:** `uv run tools/render_benchmarks_chart.py` (renders 2× HiDPI `2560×1640` `docs/assets/benchmarks.png`).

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
