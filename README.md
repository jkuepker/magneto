# magneto

<p align="center">
  <img src="docs/assets/benchmarks.png" alt="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700 (gfx1201)" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP multi-architecture inference engine targeting 1× and 2× AMD Radeon AI PRO R9700 (<code>gfx1201</code>, RDNA 4, 32 GiB GDDR6, PCIe Gen5 P2P).</strong>
</p>

Zero Python, zero PyTorch, zero garbage collection, and zero RCCL in the serving hot path — engineered natively for discrete GDDR6 VRAM with unified runtime abstractions (`IModelGraph`, `IStatePool`, `ISpecDrafter`, `ITokenizer`), wave32 SIMT & RDNA 4 BF16/FP8/INT8 WMMA kernels (`1191/1191` compiled `gfx1201` kernels with zero register spills), `hipBLASLt`, paired single-device Dual-GPU `HipGraph`s synchronized via 2 µs `SCOPE_SYSTEM` P2P flags, Linux `epoll` + `eventfd` OpenAI HTTP/SSE streaming, and `O_DIRECT` NVMe prefix caching.

---

## Benchmarks (1× & 2× AMD Radeon AI PRO R9700 · `gfx1201` · ROCm 10.2)

### `Qwen/Qwen4-35B-A3B` (Phase 6B Native & Official `localeval` HTTP · `FP8` & FITQ `5.00bpw`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | TTFT (`1K / 4K / 16K`) | Verification & Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B-FP8` (native)** | `2× TP=2`, `spec=off` | **`109.1 / 106.5 / 102.1 / 92.5`** | **`283.6 / 626.4`** *(pure; `+4.3% c=4`, `610.4` 1K, `566.4` 4K, `402.6` 16K)* | **`8,295.9 / 9,337.1 / 7,800.0`** | `—` *(128t `c=16`: `0.20 s`)* | G1-Q `short 2.81e-3`, `chat 1.45e-2`, `code 3.74e-4`, `mean 0.0155`, `0/14` misses, `0` nonfinite |
| **`Qwen4-35B-A3B-FP8` (native)** | `2× TP=2`, `spec=mtp` | **`129.5 / 153.2 / 144.6 / 137.6`** | **`344.8 / 626.6`** *(pure; **`+5.7%` `c=4`**, `610.7` 1K, `566.3` 4K, `402.4` 16K)* | **`8,249.7 / 9,184.0 / 7,500.5`** | `—` | `T=0` MTP `12/12` exact · Hybrid suffix `+98.5%` (`274.3` synth) |
| **`Qwen4-35B-A3B-FP8` (`localeval` HTTP)** | `2× TP=2`, `spec=mtp` | **`141.1 / 133.4 / 111.8 / 114.9`** *(pk `345.2` @ 128)* | **`237.2 / 422.0`** *(e2e **`+5.8%`** `c=4`, `0.41 / 0.95 s` TTFT)* | **`8,248 / 8,962 / 6,826`** *(srv **`9,334`**, marg **`14,650`**)* | **`0.12 / 0.46 / 2.44 s`** | **GSM8K `0.960` (`24/25`) @ `145.9 tok/s` (`20.1 s`)** · `0` capture fails |
| **`Qwen4-35B-A3B-FP8` (native 4A)** | `2× TP=2`, `spec=dflash` | `93.3 /` **`125.6`** `/ 86.9 / 99.2` *(128t `k=3`: **`120.6`**)* | `213.3 / 515.9` *(pure)* | `5,665.7 / 5,355.3 / 4,834.0` | `0.18 / 0.76 / 3.39 s` | `T=0` DFlash2 `12/12` exact (`+29.3%` ungated `128t`) |
| **`Qwen4-35B-A3B-FITQ-5.00` (native)** | `2× TP=2`, `spec=dflash` | **`145.9 / 148.2 / 134.2 / 93.2`** | **`287.1 / 668.4`** *(pure; **`+4.7%` `c=4`**, `646.8` 1K, `589.1` 4K, `395.8` 16K)* | **`7,089.4 / 7,962.7 / 6,881.6`** | `—` | `T=0` DFlash2 `12/12` exact (`k=15` flat scratch `>700 MiB` saved) |
| **`Qwen4-35B-A3B-FITQ-5.00` (`localeval`)** | `2× TP=2`, `spec=dflash` | **`159.7 / 122.1 / 113.9 / 91.3`** *(pk `304.2` @ 128)* | **`215.5 / 413.0`** *(e2e **`+2.8%`** `c=16`)* | **`6,952 / 7,721 / 6,342`** *(srv **`8,022`**, marg `11,063`)* | **`0.14 / 0.53 / 2.62 s`** | **GSM8K `0.960` (`24/25`) @ `187.8 tok/s` (`+11.7%`, `19.2 s`)** · `0` capture fails |
| **`Qwen4-35B-A3B-FITQ-5.00` (`localeval`)** | `2× DP=2`, `spec=dflash` | **`90.5 / 108.1 / 89.3 / 76.3`** *(pk `179.9`)* | **`248.0 / 469.3`** *(e2e **`+12.7%` `c=4` / `+5.3%` `c=16`**, **`0.35 / 0.83 s`** TTFT)* | **`5,404 / 5,539 / 4,688`** *(srv `5,812`, marg `8,085`)* | **`0.18 / 0.74 / 3.55 s`** | Shared host-RAM PLE `DP=2` (`total_slots=32`, `0` capture fails) |
| **`Qwen4-35B-A3B-FITQ-5.00` (native)** | `1×`, `spec=dflash` | **`113.3 / 129.9 / 121.0 / 97.3`** | **`225.3 / 490.7`** *(pure; **`+5.6%` `c=4`**, `482.0` 1K, `445.8` 4K, `245.3` 16K)* | **`5,462.7 / 5,691.0 / 4,926.5`** | `—` | `T=0` `6/6` + `64/64` synth exact · `4K` PF **`+1.7%`**, `16K c=16` **`+7.3%`** |
| **`Qwen4-35B-A3B-FITQ-5.00` (`localeval`)** | `1×`, `spec=dflash` | **`102.7 / 122.0 / 93.5 / 85.9`** *(pk `302.8`)* | **`174.6 / 306.0`** *(e2e **`+8.4%` `c=4` / `+2.2%` `c=16`**)* | **`5,449 / 3,899 / 4,698`** *(srv `5,740`, marg `8,292`)* | **`0.18 / 1.05 / 3.55 s`** | Packed multi-seq prefill on single 32 GiB R9700 (`0` capture fails) |

#### Hybrid Recurrent-State Prefix Cache (`Qwen4PrefixCache` · L1 RAM + L2 `O_DIRECT` SSD @ 4096 Tokens, Phase 5A Batched DMA)

| Case (`FP8 TP=2 --spec mtp`) | Cached / Prompt | Measured TTFT | Speedup vs Cold | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Cold Baseline** | `0 / 4,119` | `864.81 ms` | `1.0×` baseline | Full chunk-64 WY + BF16-WMMA prefill |
| **L1 Host-RAM LRU Hit** | `4,096 / 4,119` | **`75.99 ms`** | **`11.38×`** | **`COLD == RAM` 100% bitwise exact** (`gdn_state` + KV + QSA + `PleContext`) |
| **Turn-2 Post-Decode Hit** | `4,142 / 4,160` | **`72.95 ms`** | **0.0 ms capture tail** | Post-deliver async-safe capture of Turn-1 completion |
| **L2 `O_DIRECT` NVMe SSD Restore** | `4,096 / 4,119` | **`57.69 ms` SSD read** (`793.59 ms` TTFT) | Across server restart | `155.3 MiB` (`2.82 GB/s` NVMe) · **`COLD == RAM == SSD` bitwise exact** |

### `thinkingmachines/Inkling-2-Mini` (Phase 1, 4C & 5E Zero-Regression Verified vs `v0.5.0`)

| Configuration | Topology & Spec | Decode `c=1` (`128 / 1K / 4K / 16K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | TTFT (`1K / 4K / 16K`) | Verification & Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FITQ 2.89bpw` (native 5E)** | `2× EP=2`, `off / dflash` | `df:` **`362.3` (`174.8` sust) `/ 174.3 / 183.4 / —`** | `277.6 /` **`830.6`** *(pure; `660.4` 1K, `613.2` 4K)* | **`7,134.3 / 8,197.2 / —`** *(128: `2,218.2`)* | **`0.14 / 0.50 / — s`** | G1 `40/40` · `T=0 9/9` · Paired `100%` HG |
| **`FITQ 2.89bpw` (`localeval` P4C)** | `2× EP=2` + `DFlash2` | `179.6 / 154.0 / 154.4 / 133.4` | `198.6 /` **`399.5`** *(e2e)* | **`5,957 / 7,641 / 7,462`** *(srv `8,095 / 7,601`)* | `0.17 / 0.54 / 2.20 s` | **GSM8K `0.960` (`24/25`) @ `275.0 tok/s` (`28.4 s`)** |
| **`FITQ 2.89bpw` (`localeval` P1)** | `2× DP=2` + `DFlash2` | `169.2 / 146.2 / 155.9 / 125.9` | **`242.6 / 498.6`** *(e2e)* | `4,625 / 6,001 / 6,139` | `0.23 / 0.69 / 2.68 s` | `DP=2` HTTP (`0.40 / 1.40 s` batched TTFT) |
| **`FITQ 2.89bpw` (native)** | `1×`, `DFlash2` | `183.1(356.8b) / 173.6 / 184.2 / 159.9` | `248.9 /` **`679.9`** *(pure)* | `5,384 / 6,413 / 5,976` | `0.19 / 0.64 / 2.74 s` | `T=0 100%` (`128..16K`, `c=1/4/16`), `100%` HG |
| **`FITQ 2.89bpw` (`localeval` HTTP)** | `1×` + `DFlash2` | `189.9 / 154.4 / 144.4 / 128.1` | `176.5 / 329.0` *(e2e)* | `4,768 / 6,023 / 6,124` | `0.22 / 0.69 / 2.68 s` | HTTP parity lock (`5,340 / 6,308 / 6,216` srv) |
| **`turbo-v5.dynamo` (`localeval` HTTP)** | `1×` + `DFlash2` | `178.8 / 145.9 / 145.6 / 131.5` | `163.6 / 279.4` *(e2e)* | `4,340 / 6,261 / 6,338` | `0.24 / 0.66 / 2.60 s` | G3 `8.38e-3 (0/364)`, `/metrics` contract PASS |

<details>
<summary>Verify gates & regenerate chart</summary>

- **Compiler & ISA:** `0` warnings (`-Wall -Wextra -Werror`) across host and device builds; **`1191/1191`** compiled `gfx1201` kernels in `magneto-bench` & `magneto-serve` at `PRIV=0, VSP=0, SSP=0`.
- **Tests:** `6/6` CPU ctests (`0.54 s`, incl. `test_packed_prefill_planner`, `test_hybrid_merge_drafts_policy`, `test_burst_spec_admission_policy`, `test_dense_rows_exact_policy`) and **`10/10` GPU ctests (`51.77 s`) PASS** (`core_hip`, `p2p_allreduce`, `inkling2` FITQ/EXL3/attention/MoE/forward/DFlash2, `qwen4` FP8/GDN/mHC/GQA/QSA/Split-K/causal-DFlash2 + `[2b]` `hc_i8` & `hc_write_vec8` + `k=15`/`kRing=16` scratch pool + `[11]` top-1-seeded `HeadScreen`); `35B FP8 KL21` **`0.015504`** (`hc_i8=1`) / **`0.014747`** (`hc_i8=0`, both `0/14`, `0` nonfinite); **`T=0` parity** (`39/39`: `FP8 MTP` `12/12`, `FITQ5 TP=2` `12/12`, `INK289` `9/9`, `FITQ5 1x` `6/6`) + `4/4` official `localeval 0.4.0` HTTP configs (`0.960` GSM8K) PASS.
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
