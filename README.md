# magneto

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700 (gfx1201)" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP multi-architecture inference engine targeting 1× and 2× AMD Radeon AI PRO R9700 (<code>gfx1201</code>, RDNA 4, 32 GiB GDDR6, PCIe Gen5 P2P).</strong>
</p>

Zero Python, zero PyTorch, zero garbage collection, and zero RCCL in the serving hot path — engineered natively for discrete GDDR6 VRAM with unified runtime abstractions (`IModelGraph`, `IStatePool`, `ISpecDrafter`, `ITokenizer`), wave32 SIMT & RDNA 4 BF16/FP8/INT8 WMMA kernels (`1,094/1,094` zero register spills), `hipBLASLt`, paired single-device Dual-GPU `HipGraph`s synchronized via 2 µs `SCOPE_SYSTEM` P2P flags, Linux `epoll` + `eventfd` OpenAI HTTP/SSE streaming, and `O_DIRECT` NVMe prefix caching.

---

## Benchmarks (1× & 2× AMD Radeon AI PRO R9700 · `gfx1201` · ROCm 10.2)

### `Qwen/Qwen4-35B-A3B` (Phase 4A `FP8` & FITQ `5.00bpw` + `MTP` / `DFlash2`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` Pure @ `1K` | Prefill (`128 / 1K / 4K / 16K`) | TTFT (`1K / 4K / 16K`) | Verification & Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B-FP8`** | `2× TP=2`, `spec=off` | **`94.0 / 93.3 / 91.2 / 88.2`** | `254.7 /` **`531.9`** | `2,154.4 /` **`5,818.5`** `/ 5,479.4 / 4,937.2` | **`0.18 / 0.75 / 3.32 s`** | G1-Q `short 2.488e-3`, `code 1.49e-4`, `0/14` misses, `0` nonfinite |
| **`Qwen4-35B-A3B-FP8`** | `2× TP=2`, `spec=mtp` | `127.9 /` **`138.4`** `/ 119.3 / 121.5` | **`308.6`** `/ 498.8` | `2,037.0 / 5,014.3 / 4,706.9 / 4,273.5` | `0.20 / 0.87 / 3.83 s` | `T=0` MTP `12/12` bitwise exact (`128..16K`, `318.3` @ `c=4 4K`) |
| **`Qwen4-35B-A3B-FP8`** | `2× TP=2`, `spec=dflash` | `93.3 /` **`125.6`** `/ 86.9 / 99.2` *(128t `k=3`: **`120.6`**)* | `213.3 / 515.9` | `2,104.2 / 5,665.7 / 5,355.3 / 4,834.0` | `0.18 / 0.76 / 3.39 s` | `T=0` DFlash2 `12/12` exact (`+29.3%` ungated `128t`) |
| **`Qwen4-35B-A3B-FITQ-5.00bpw`** | `2× TP=2`, `spec=off` | `75.6 / 75.7 / 74.3 / 72.3` | `236.7 / 473.7` | `2,307.5 /` **`5,510.6`** `/ 5,209.5 / 4,726.1` | `0.19 / 0.79 / 3.47 s` | `+27.6% c=16` vs F2b (`verify_golden` `0.0233`, `0` nonfinite) |
| **`Qwen4-35B-A3B-FITQ-5.00bpw`** | `2× TP=2`, `spec=dflash` | **`125.7 / 115.0 / 69.7 / 123.9`** *(128t `k=3`: **`123.1`**)* | `213.5 / 460.8` | `2,249.5 / 5,331.7 / 5,091.0 / 4,610.8` | `0.19 / 0.80 / 3.55 s` | `T=0` DFlash2 `12/12` exact · **`+50.9%`** ungated `128t` · `1094/1094 PRIV=0` |
| **`Qwen4-35B-A3B-FITQ-5.00bpw`** | `1×`, `spec=off` | `67.7 / 67.7 / 66.0 / 64.2` | `193.4 / 336.9` | `1,836.0 / 4,640.6 / 4,040.9 / 3,573.5` | `0.22 / 1.01 / 4.58 s` | `+24.4% c=16` vs F2b (`verify_golden` `0.0267`, `0` nonfinite) |
| **`Qwen4-35B-A3B-FITQ-5.00bpw`** | `1×`, `spec=dflash` | `101.2 / 94.0 / 91.0 / 109.7` | `168.5 / 330.7` | `1,814.9 / 4,536.7 / 3,974.4 / 3,522.6` | `0.23 / 1.03 / 4.65 s` | `T=0` DFlash2 `12/12` exact · `DP=2` RSS `20.8–21.1 GiB` |

### `thinkingmachines/Inkling-2-Mini` (Phase 1 Parity Lock · Zero Regression vs `v0.5.0`)

| Configuration | Topology & Spec | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | TTFT (`1K / 4K / 16K`) | Verification & Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FITQ 2.89bpw` (native)** | `2× EP=2`, `off / dflash` | `df:` **`196.4(399.4b) / 187.1 / 199.5 / 164.9`** | `276.7 /` **`820.1`** *(pure)* | **`7,089 / 8,137 / 7,519`** | **`0.14 / 0.50 / 2.18 s`** | G1 `40/40` · `T=0 100%` · Paired `100%` HG |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `2× EP=2` + `DFlash2` | **`197.8 / 150.8 / 153.1 / 122.9`** | `198.0 /` **`400.6`** *(e2e)* | **`5,913 / 7,691 / 7,520`** *(srv `8,137 / 7,659`)* | `0.17 / 0.54 / 2.18 s` | **GSM8K `0.960` @ `265.7 tok/s` (`28.8 s`)** |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `2× DP=2` + `DFlash2` | `169.2 / 146.2 / 155.9 / 125.9` | **`242.6 / 498.6`** *(e2e)* | `4,625 / 6,001 / 6,139` | `0.23 / 0.69 / 2.68 s` | `DP=2` HTTP (`0.40 / 1.40 s` batched TTFT) |
| **`FITQ 2.89bpw` (native)** | `1×`, `DFlash2` | `183.1(356.8b) / 173.6 / 184.2 / 159.9` | `248.9 /` **`679.9`** *(pure)* | `5,384 / 6,413 / 5,976` | `0.19 / 0.64 / 2.74 s` | `T=0 100%` (`128..16K`, `c=1/4/16`), `100%` HG |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `1×` + `DFlash2` | `189.9 / 154.4 / 144.4 / 128.1` | `176.5 / 329.0` *(e2e)* | `4,768 / 6,023 / 6,124` | `0.22 / 0.69 / 2.68 s` | HTTP parity lock (`5,340 / 6,308 / 6,216` srv) |
| **`turbo-v5.dynamo` (`localeval` HTTP)** | `1×` + `DFlash2` | `178.8 / 145.9 / 145.6 / 131.5` | `163.6 / 279.4` *(e2e)* | `4,340 / 6,261 / 6,338` | `0.24 / 0.66 / 2.60 s` | G3 `8.38e-3 (0/364)`, `/metrics` contract PASS |

<details>
<summary>Verify gates & regenerate chart</summary>

- **Compiler & ISA:** `0` warnings (`-Wall -Wextra -Werror`), **`1,094/1,094`** compiled `gfx1201` kernels at `PRIV=0, VSP=0, SSP=0`.
- **Tests:** `6/6` CPU ctests and `10/10` GPU ctests PASS (`core_hip`, `p2p_allreduce`, `inkling2` FITQ/EXL3/attention/MoE/forward/DFlash2, `qwen4` FP8/GDN/mHC/GQA/QSA/Split-K/causal-DFlash2).
- **Regenerate chart:** `python3 tools/render_benchmarks_chart.py` updates `docs/assets/benchmarks.svg`.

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
