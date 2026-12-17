# magneto

<p align="center">
  <img src="docs/assets/benchmarks.png" alt="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700 (gfx1201)" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 + ROCm/HIP multi-architecture inference engine targeting 1× and 2× AMD Radeon AI PRO R9700 (<code>gfx1201</code>, RDNA 4, 32 GiB GDDR6, PCIe Gen5 P2P).</strong>
</p>

Zero Python, zero PyTorch, zero garbage collection, and zero RCCL in the serving hot path — engineered natively for discrete GDDR6 VRAM with unified runtime abstractions (`IModelGraph`, `IStatePool`, `ISpecDrafter`, `ITokenizer`), wave32 SIMT & RDNA 4 BF16/FP8/FP16/INT8 WMMA kernels (**`46,833/46,833`** compiled `gfx1201` kernels in `magneto-bench` with zero register spills), `hipBLASLt`, paired single-device Dual-GPU `HipGraph`s synchronized via 2 µs `SCOPE_SYSTEM` P2P flags, Linux `epoll` + `eventfd` OpenAI HTTP/SSE streaming, and `O_DIRECT` NVMe prefix caching.

---

## Benchmarks (1× & 2× AMD Radeon AI PRO R9700 · `gfx1201` · ROCm 10.2)

### `Qwen/Qwen4-35B-A3B` (Native & Official `localeval` HTTP · `FP8`, FITQ `5.00bpw`, & EXL3 `4.36bpw v3`)

| Configuration | Topology & Mode | Decode `c=1` (`128 / 1K / 4K`) | Batched `c=4 / c=16` | Prefill (`1K / 4K / 16K`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`EXL3 4.36bpw` (8B native)** | `2× TP=2`, `off / mtp / df` | **`99.2`** `off` · `137.6 / 141.1` `mtp` · `149.3 / 150.3` `df` | **`299.9 / 648.1`** *(mtp `c=4 372.9`, same `676.3`, `16K 520.0`)* | `6,169 / `**`6,748 / 6,196`** *(32K `5,850`)* | KL21 `0.0232` (`0/14`) · `T=0` `24/24` |
| **`EXL3 4.36bpw` (8B HTTP)** | `2× TP=2`, `dflash / mtp` | `df:` **`130.7 / 120.6 / 129.2`** · `mtp:` **`136.8 / 121.3 / 134.3`** | `mtp:` **`221.1 / 373.1`** (`df 212.3 / 373.1`) | `mtp:` `5,953 / `**`6,552 / 5,479`** *(`12,243` marg)* | **GSM8K `0.960` (`188.6` df / `161.1` mtp)** · `0` faults |
| **`EXL3 4.36bpw` (8B native)** | `1×`, `off / mtp / df` | **`87.3`** `off` · `118.0 / 129.0` `mtp` · `148.6 / 150.0` `df` | **`250.1 / 509.9`** *(`530.2` same, `code 207.2b`, `edit 254.4b`)* | `4,315 / `**`4,777 / 4,315`** *(32K `4,078`)* | **KL21 `0.0172` (`97.30%`, `0/14`)** · `T=0` `24/24` |
| **`EXL3 4.36bpw` (8B HTTP)** | `1×`, `dflash / mtp` | `df:` **`135.0 / 96.3 / 100.2`** · `mtp:` **`111.1 / 129.3 / 104.9`** | **`179.7 / 281.9`** *(df `176.5 / 280.5`)* | `4,353 / `**`4,615 / 3,930`** | **GSM8K `0.960` (`165.7` df / `137.1` mtp)** · `0` faults |
| **`EXL3 4.36bpw` (8B HTTP)** | `2× DP=2`, `dflash` (`k=15`) | **`110.5 / 104.3 / 109.3`** | **`220.3 / 474.5`** | `4,164 / 4,471 / 3,970` | **GSM8K `0.960` @ `168.7 tok/s`** · `0` faults |
| **`FP8` (7B+MTP-1207 native)** | `2× TP=2`, `off / mtp` | **`115.8`** `off` · `143.6 / 129.6 / `**`158.5`** `mtp` | `293.2 / `**`758.9`** *(mtp `c=4 354.4`)* | `8,183 / `**`9,732 / 8,379`** | KL21 `0.0138` (`0/14`) · `T=0` `24/24` |
| **`FP8` (`localeval` MTP-1207)** | `2× TP=2`, `spec=mtp` (`k=3`) | **`134.7 / 126.0 / 145.1`** *(16K `120.8`)* | `239.6 / 469.4` | `7,837 / 8,507 / `**`7,419`** | **GSM8K `0.960` @ `167.8 tok/s`** · `0` faults |
| **`EXL3-INT8 3.4bpw MoE` (P26 staged)** | `2× TP=2`, `off / df t6` | `149.6` `off` (`128`, `1K 150.0`) · **`462.5`** `lru gen=256` (`313.4s` code / `305.5s` edit) | `483.4 c=4 / 1,039.4 c=16` *(off)* | `11,611 / 12,133 / 11,477` *(4K / 8K / 16K)* | **`GSM8K 0.960`** · `T=0` `100%` · **BB `372.8`** (`+14.7 vs 4bpw`, `14.4ms p99`, `64ms TTFT`) · `16.75 GB` |
| **`EXL3-INT8 3.4bpw MoE` (P26 staged)** | `1×`, `off / df t6` | **`140.0`** `off` (`128`, **`1K 138.9`**) · **`408.4`** `lru gen=256` (`309.3s` code / `279.7s` edit) | **`397.4 c=4 / 744.2 c=16`** *(off)* | `8,753 / 8,685 / 8,109` *(4K / 8K / 16K)* | **KL21 `0.0401` (`0/13`)** · **`GSM8K 0.960`** · `T=0` `100%` · **BB `312.9`** (`16.8ms p99`) · `16.75 GB` |
| **`EXL3-INT8 4bpw` (P25 native)** | `2× TP=2`, `off / df t6` | **`150.5`** `off` (`128`, `1K 150.5`) · **`416.7`** `lru gen=128` (**`458.5 lru / 359.0 code / 322.1 edit` `gen=256`**) | **`484.3 c=4 / 1,043.6 c=16`** *(off)* | **`11,654 / 12,181 / 11,513`** *(4K / 8K / 16K)* | KL21 `0.0322` (`0/13`) · `T=0` `100%` · **BB `358.1`** (`13.9ms p99`, `64ms TTFT`) |
| **`EXL3-INT8 4bpw` (P25 native)** | `1×`, `off / df t6` | **`137.6`** `off` (`128`, `1K 136.8`) · **`345.9`** `lru gen=128` (**`381.0 lru / 349.0 code / 346.6 edit` `gen=256`**) | **`390.5 c=4 / 722.9 c=16`** *(off)* | **`8,846 / 8,748 / 8,156`** *(4K / 8K / 16K)* | KL21 `0.0326` (`0/13`) · `T=0` `100%` · **BB `316.0`** (`17.9ms p99`, `67ms TTFT`) |
| **`FITQ v1.0.3` (P25 + `t6`)** | `2× TP=2`, `off / df t6` | **`132.5`** `off` (`128`, **`1K 132.4`**) · **`388.8`** `lru gen=128` (**`400.9` `gen=256, al=5.10`**) | **`392.7 c=4 / 881.8 c=16`** *(off)* | **`11,301 / 11,778 / 11,167`** *(4K / 8K / 16K)* | **KL21 `0.0233` (`0/13`)** · `T=0` `100%` · **BB `298.8`** (`15.9ms p99`) |
| **`FITQ v1.0.3` (P17-W4 + `t6`)** | `1×`, `off / df Q4_0` | **`105.8`** `off` · **`255.2`** `lru` (`241.6b/198.0s` code, `248.4b/203.1s` edit) | **`383.0 c=4 / 438.1 c=8`** *(df lru; `off 576.5 c=16`)* | `8,209 / `**`7,819 / 6,843`** *(8K `7,331`)* | `T=0` `100%` (`128..4K` `b=1,4,16`) |
| **`FITQ 5.00bpw` (P17-W4 native)** | `2× TP=2`, `off / df Q4_0` | **`128.9`** `off` (`128`) · `309.2` `lru` (`358.8b/289.6s` code, `312.8b/299.9s` edit) | **`581.1 c=4 / 694.4 c=8`** *(df lru; `off 856.8 c=16`)* | **`10,885 / 10,549 / 9,430`** *(8K **`9,990`**)* | **KL21 `0.0271` (`0/14`)** · `T=0` `100%` |
| **`FITQ 5.00bpw` (P17-W4 native)** | `1×`, `off / df Q4_0` | **`107.4`** `off` (`128`) · `302.0` `lru` (`203.2s` code, `193.7b` edit) | `410.8 c=4 / `**`482.4 c=8`** *(df lru; `off 595.0 c=16`)* | `8,118 / `**`7,718 / 6,776`** *(8K **`7,252`**)* | `0` warnings · `46,833/46,833` `PRIV=0` |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `2× TP=2`, `dflash` (`k=15`) | **`179.0 / 152.4 / 129.9`** | `233.9 / `**`478.7`** | `7,206 / `**`8,337 / 6,994`** | **GSM8K `0.960` @ `208.4 tok/s`** · `0` faults |
| **`FITQ 5.00bpw` (`localeval` HTTP)** | `2× DP=2`, `dflash` (`k=15`) | **`125.5 / 115.6 / 111.0`** | **`254.2 / 498.7`** | `5,596 / 5,640 / `**`5,022`** | Shared-PLE `DP=2` (`32` slots) · `0` faults |
| **`FITQ 5.00bpw` (7B native)** | `1×`, `off / dflash` | **`101.8`** `off` · `156.1 / 139.5` `df` | **`257.0 / 581.2`** *(`668.5` same)* | `6,064 / `**`6,191 / 5,408`** | `T=0` `12/12` (`8K/32K` PF `5,811 / 5,025`) |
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

- **Compiler & ISA:** `0` warnings (`-Wall -Wextra -Werror`) across host and device builds; **`46,833/46,833`** compiled `gfx1201` kernels in `magneto-bench` and **`43,682/43,682`** in `qwen4_test_qwen4_kernels_gpu` at `PRIV=0, VSP=0, SSP=0` (`global_inv=0` across all 41 Wave 4 kernels).
- **Tests:** `6/6` CPU ctests (`0.67 s`) and **`11/11` GPU ctests PASS** (**`4,359/4,359`** unique compiled `gfx1201` kernels `PRIV=0, VSP=0, SSP=0`, `0` warnings under `-Wall -Wextra -Werror`, `0` `global_inv` on `qwen4_calib.hip.o`; incl. Phase 26 native GPU Hessian collector + LDLQ calibrated `EXL3-INT8-3.4bpw-moe`, Phase 25 `FITQ_BM16_GATHER_P25=1`, `dflash-tree`, `KB=3` `3bpw` MoE, alongside Phase 18–24 & `[8a-1]..[8b-5]` tests); `qwen4-tiny` G1-Q `TP=1/2` (`1.574e-3`, `48/48`), **`35B EXL3-INT8 3.4bpw-moe` `1× KL21 0.040052` (`0/13`, `GSM8K 0.960` on `1×` & `TP=2`, `T=0 100%`)**, **`35B EXL3-INT8 4bpw TP=2 KL21 0.032181` (`0/13`)**, **`1× KL21 0.032620` (`0/13`)**, **`35B FITQ v1.0.3 TP=2 KL21 0.023254` (`0/13`)**, **`35B EXL3 1× KL21 0.035455` (`0/13`)**, `35B FITQ 5.00bpw TP=2 KL21 0.027145` (`0/14`), `35B FP8 KL21 0.013846` (`0/14`); **`T=0` parity `100%`** *(incl. `--spec dflash-tree`)* & **BetterBench (`--decode --greedy --passes 5 --warmup 1`):** **P26 `3.4bpw-moe TP=2 372.8 tok/s` (`14.4 ms p99`, `64 ms TTFT`) / `1× 312.9 tok/s` (`16.8 ms p99`)**; P25 `4bpw TP=2` `358.1 tok/s`, `4bpw 1×` `316.0 tok/s`, `FITQ-v1.0.3 TP=2` `298.8 tok/s`.
- **Regenerate chart:** `uv run tools/render_benchmarks_chart.py` (renders 2× HiDPI `2560×1640` `docs/assets/benchmarks.png`).

</details>

---

## Architecture (`core/` + `models/<arch>/`)

| Component | Path | Highlights |
| :--- | :--- | :--- |
| **Discrete-VRAM HAL & Kernels** | [`core/`](core/), [`include/magneto/`](include/magneto/) | `HipDevice`, `DeviceArena`, `PinnedPool` (`<= 512 MiB`), `pread` streaming weight uploads, `hipBLASLt`, BF16-WMMA FlashAttention + Split-K, FITQ v1.0 trellis/WMMA kernels, `dflash_ops`, PCIe Gen5 P2P slot barriers |
| **State, Cache, Tokenizer & Server** | [`core/cache/`](core/cache/), [`core/tokenizer/`](core/tokenizer/), [`core/server/`](core/server/) | `IStatePool` (paged KV + fixed per-slot recurrent/conv state snapshots), `RadixTree` + `O_DIRECT` SSD store, tiktoken + HF BPE tokenizers, `epoll`+`eventfd` HTTP/SSE & Prometheus `/metrics` |
| **`qwen4` (`Qwen/Qwen4-35B-A3B`)** | [`models/qwen4/`](models/qwen4/) | FP8 (`128×128` block scale), FITQ `5.00bpw`, & native ExLlamaV3 `4.36bpw v3` (`mul1`), host-RAM hashed `ple_embedding` (`~17.5–21.1 GiB` RSS), chunk-64 WY Gated DeltaNet WMMA prefill, Split-K/WMMA GQA + QSA sparse indexer, 4-stream `mHC`, native `MTP` & causal `gqa=8` `DFlash2` (`1×`, `DP=2`, `TP=2`) |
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
