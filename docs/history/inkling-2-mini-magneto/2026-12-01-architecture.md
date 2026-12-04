# `inkling-2-mini-magneto` — Architecture Specification

**Date:** 2026-12-01  
**Status:** Authoritative Phase 0 + Step-0 Architecture Specification  
**Target Model:** `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, 24 physical layers, 48 visits, 128-expert top-8 MoE, hybrid 40×SWA-1024 + 8×Full GQA-3 attention, K=4 static/dynamic short convolutions, AttnRes + 3-pass core loop controllers)  
**Target Accelerator:** AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 64 CUs, wave32, 64 KB LDS, 32 GiB GDDR6 @ 640 GB/s spec / ~627 GB/s empirical, 191 TF BF16 / 383 TF FP8 WMMA, no hardware FP4 WMMA) on `tatooine`

---

## 1. Hardware Target, `tatooine` Environment & Containerized Workflow

### 1.1 Verified `tatooine` Host & Container Matrix

Live read-only inspection (`fleetq #14391–#14393`) established:

| Resource | Measured Value |
|---|---|
| **OS / Kernel** | Ubuntu 24.04.4 LTS (`noble`), Linux `7.0.0-43-generic` x86_64 |
| **CPU** | AMD Ryzen 9 9900X (12C / 24T, 64 MiB L3) |
| **Host RAM** | 61 GiB total (`29 GiB` available with `radiance` running; 8 GiB swap) |
| **Storage** | `/` 228 GB NVMe (`100 GB` free); `/data` 1.9 TB NVMe (**`1.4 TB` free**) |
| **GPUs** | 2× AMD Radeon AI PRO R9700 (`PCI 03:00.0` & `07:00.0`, Device `7551 rev c0`), `render` GID 993, `video` GID 44 |
| **Host ROCm** | **None** (`/opt/rocm` does not exist on host); host has `cmake 3.28.3`, `g++ 13.3`, `docker`, `rsync`, `python3 3.12.3`, `uv` |
| **Production Service** | `systemd --user` unit `radiance` running `stilldeadcode/radiance:1.17.0` (`TP=2`, port `8080`, 31 GB/card) |
| **Pre-Existing Remote Data** | `/data/models/intarsia/Inkling-2-Mini` (HF tokenizer), `/data/models/intarsia/Inkling-2-Mini-DFlash2` |

Local Docker image capabilities on `tatooine`:

| Image | ROCm / Compiler | CMake / Ninja | `hipBLASLt` | `rocBLAS` | `rocWMMA` | `rocprofv3` | Size |
|---|---|---|:---:|:---:|:---:|:---:|---:|
| `rocm/dev-ubuntu-24.04:7.2.4` | HIP 7.2.53211, clang 22 | No | No | No | No | Yes | 5.17 GB |
| `intarsia-hip-dev:rocm7.2.4-rust1.90.0` | HIP 7.2.53211, clang 22 | No | No | No | No | Yes | 6.03 GB |
| `local/llamacpp-hip-build:7.2.4` | HIP 7.2.53211, clang 22 | 3.28.3 / 1.11.1 | Yes | Yes | No | Yes | 15.6 GB |
| `intarsia-hip-dev:rocm10.2.0-rust1.90.0` | **HIP 7.17 / ROCm 10.2.0, clang 24** | No | **Yes** | **Yes** | **Yes** | **Yes** | 33.5 GB |

Because no single pre-existing image combines ROCm 10.2.0 + CMake/Ninja + `libdw1t64` + C++ server dependencies, `docker/Dockerfile.rocm-dev` builds **`magneto-rocm-dev:rocm10.2.0`** as a thin reproducible layer on top of `intarsia-hip-dev:rocm10.2.0-rust1.90.0` (with `BASE_IMAGE` build-arg fallback to `local/llamacpp-hip-build:7.2.4`), adding Ubuntu Noble apt packages (`cmake 3.28.3`, `ninja-build`, `ccache`, `libdw1t64`, `libfmt-dev`, `pkg-config`, `python3-numpy`) plus `/usr/local` source builds of `llhttp 9.4.3` (absent from Noble apt) and `simdjson 4.6.11` (fixing Noble `3.6.4` clang 24 `-std=c++20` CRTP failure). On ROCm 10.2.0, CMake sets both `CMAKE_HIP_ARCHITECTURES=gfx1201` and `GPU_TARGETS=gfx1201`, links `hip::device` strictly `PRIVATE` on `.hip` targets, and consumes `<rocwmma/rocwmma.hpp>` header-only without linking `roc::rocwmma`.

### 1.2 Reproducible Edit → Container Build → GPU Test Loop

1. **Edit locally on `endor`** under `/opt/code/inkling-2-mini-magneto`.
2. **CPU-only sync, compile & unit tests (`scripts/tatooine_sync_build.sh`):**
   - `rsync` source to `tatooine:/data/src/inkling-2-mini-magneto`.
   - Run CMake + Ninja + CPU-only `ctest` inside `magneto-rocm-dev:rocm10.2.0` **without** `--device /dev/kfd` or `--device /dev/dri` under `fleetq run --host tatooine-r9700 --load cpu --mem 0 --expect 5` (persistent `ccache` in `/data/src/inkling-2-mini-magneto/.ccache`). Zero impact on `radiance`.
3. **GPU tests, golden verification, `magneto-serve` & `localeval` (`scripts/tatooine_gpu_run.sh`):**
   - Acquire exclusive GPU slot via `fleetq --host tatooine-r9700 --takes-down radiance --mem 30 --expect <MIN>`.
   - Stop `radiance` (`systemctl --user stop radiance`).
   - Run container with `--device /dev/kfd --device /dev/dri --group-add render --group-add video --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 -e HIP_VISIBLE_DEVICES=0`, mounting `/data/src/inkling-2-mini-magneto`, `/data/models/magneto:ro`, and `/data/models/intarsia:ro`.
   - `EXIT` trap unconditionally executes `systemctl --user start radiance` and polls `http://127.0.0.1:8080/v1/models` until healthy before releasing the slot.

---

## 2. Prior `gfx1201` / `tatooine` Engineering Lessons & Guardrails

Synthesized from `/opt/code/amd_r9700_pro_tuning/` and `unanimis` (`555bbc70`, `87e3ff7a`, `19993e70`, `02035c8c`, `82345000`, `13be32ad`, `edc813cc`):

1. **Empirical Bandwidth & Baseline (`555bbc70`, `87e3ff7a`):** `intarsiaml`'s SIMT HIP port on `tatooine` card 0 passed G2 (`short 2.566e-3`, `long 3.251e-3`, `0` confident misses) and HIP Graph decode worked unchanged, hitting `62.5 tok/s` plain decode (`55%` of `627 GB/s` empirical BW; 712 dispatches with `2.56 ms` inter-dispatch gap = `3.6 µs`/dispatch; dense BF16 GEMVs hit `92–96%` BW; NVFP4 MoE hit only `57%` BW) and `524–552 tok/s` prefill (78% spent in SIMT experts).
2. **Prefill MUST Use WMMA (`02035c8c`, `19993e70`):** SIMT `dot2` caps at `~26 TFLOPS`; `v_wmma_f32_16x16x16_bf16` hits `58–63.5 TFLOPS` (`2.25×`) on dequantized 4-bit weights, and `v_wmma_f32_16x16x16_fp8_fp8` with `v_perm` `e2m1 → e4m3` decode hits **`134 TFLOPS` useful** (`radiance-moe-w4a8-2`).
3. **Strict Path Separation for WMMA vs SIMT (`82345000`):** `v_wmma_f32_16x16x16_bf16` is row-invariant and FP64-accurate (`~1e-7`), but does **not** bit-match SIMT `dot2`/FMA chains. Keep `R=1..8` decode/verify on wave32 SIMT GEMVs (`rows_exact` 0-bit-diff) and switch cleanly to WMMA / `hipBLASLt` at prefill (`T >= 17`) & large batches (`M >= 16`).
4. **Never Use FP8 WMMA for Attention (`13be32ad`):** FP8 WMMA attention produced 21× error and failed Gate 1 on `gfx1201`. Prefill FlashAttention MUST stay **BF16 WMMA (`v_wmma_f32_16x16x16_bf16`) with FP32 accumulation**.
5. **Pin `hipBLASLt` Algorithms (`ROCm/rocm-libraries#12126`):** Cache deterministic `hipblasLtMatmulAlgo_t` selections at startup and always enforce `HIPBLAS_COMPUTE_32F` (with `HIP_R_32F` output for `lm_head` and router).
6. **Avoid 2048-Wave Dispatch Stall (`ROCm/TheRock#8634`):** Sweep hot decode kernel grid dimensions away from `2048 × k ± 64` waves (`+8 µs` hardware stall).
7. **Wave32 DPP Reductions & `libdw1t64`:** Use wave32 `__shfl_xor` / DPP butterflies (`WHT-128`, RMSNorm, router, GEMV reductions); install `libdw1t64` in `magneto-rocm-dev` so `rocprofv3 1.4.2` works cleanly (`libdw.so.1`).

---

## 3. File-by-File `dynamo` Reuse & Linux/Discrete-VRAM Seam Audit

| Module / Files in `inkling-2-mini-dynamo` | Lines | Disposition | Exact OS / UMA Seams Replaced in `magneto` |
|---|---:|---|---|
| **`include/dynamo/{format,types,engine,tokenizer}.hpp`** | 887 | **Adapt (Wire-Exact)** | Keep `.dynamo` v1 binary structs 100% byte-identical (`DynamoHeader` 4096 B, `DynamoTensorDesc` 256 B, `DynamoModelDims` 192 B, `QuantKind` 0..10, `DType` 0..13). Rename `ErrorCode::MetalError → HipError`, add `DFlash2`/`DFlash2Tree`, HIP config knobs, and `magneto_*` metrics. |
| **`src/tokenizer/*`** | 4,233 | **Reuse Directly (~99%)** | Zero OS/GPU seams. Depends on `simdjson` + namespace rename `dynamo → magneto`. |
| **`src/server/{openai_api,metrics}.cpp`, `server_internal.hpp`** | 2,178 | **Reuse Directly (~98%)** | Uses `simdjson` + `fmt`. Update `dynamo_* → magneto_*` while keeping all `vllm:*` gauges and conditional `vllm:spec_decode_*` counters 100% compatible with `localeval`. |
| **`src/server/http_server.cpp`** | 753 | **Port OS Seam** | Replace `<sys/event.h>` `kqueue`/`kevent`/`EVFILT_USER` (22 sites) with Linux **`epoll` (`epoll_create1`, `epoll_ctl`, `epoll_wait`) + `eventfd`**; replace `SO_NOSIGPIPE` with `MSG_NOSIGNAL` on `send()`; retain `llhttp`, `TCP_NODELAY`, zero-buffering SSE, instant client cancel detection. |
| **`src/cache/{blake3.hpp,radix_tree.cpp,kv_pool_views.hpp}`** | 819 | **Reuse Directly (100%)** | Zero OS/GPU seams (adapt `BufferView → DeviceView` in `kv_pool_views.hpp`). |
| **`src/cache/scheduler.{hpp,cpp}`** | 653 | **Adapt HAL Seam** | Replace `MetalCommandStream&` (3 sites) with `HipStream&`. |
| **`src/cache/ssd_store.cpp`** | 970 | **Port OS Seam** | Replace `<pthread/qos.h>` / `pthread_set_qos_class_self_np` with `std::thread` + `pthread_setname_np`; replace `F_NOCACHE` + `F_RDAHEAD=0` (9 sites) with Linux **`O_DIRECT \| O_CLOEXEC`** (with transparent fallback to buffered IO + `posix_fadvise(POSIX_FADV_DONTNEED)` if FS rejects `O_DIRECT` in tmpfs tests). Existing 16 KiB `kSsdFileAlign` satisfies 4 KiB `O_DIRECT` alignment. |
| **`src/cache/{kv_pool,ring_snapshot}.cpp`** | 1,926 | **Rewrite Device Layer** | Eliminate all 45 `host_ptr` dereferences and GCD `dispatch_apply_f`. Replace with `DeviceBuffer`, GPU `hip_ring_unroll`/`hip_ring_reroll` kernels (`kernels/kv_ops.hip`), and async `hipMemcpyAsync` D2H/H2D via `PinnedPool`. |
| **`src/model/{config.cpp,model_config.hpp,suffix_automaton.cpp}`** | 907 | **Reuse Directly (100%)** | Zero OS/GPU seams. |
| **`src/model/weights_mmap.{hpp,mm}`** | 910 | **Rewrite for Discrete VRAM** | Keep `.dynamo` v1 header/table/XXH64/tensor resolution; replace `mmap` + `wrap_mmap_readonly` + `MTLResidencySet` with streaming `pread → 64 MiB PinnedBuffer → hipMemcpyAsync` into contiguous VRAM slabs (`weights_vram.cpp`). |
| **`src/metal/*`, `shaders/*.metal`, `src/kernels/*`, `src/model/{inkling_graph,dflash_drafter,sampler}.*`** | — | **Ground-Up HIP Implementation** | Discrete-VRAM HAL (`src/hip/`), wave32 HIP kernels (`kernels/*.hip`), `hipBLASLt`, `rocWMMA`, and `HipGraph` capture/replay. |
| **`tools/{verify_golden,dtypes}.py`, `tools/tests/`** | 612+ | **Reuse Directly (100%)** | Exact KL21 G2/G3 verifier (offline dumps and live HTTP `/v1/completions` `prompt_logprobs`). |

---

## 4. System Dataflow & Module Layout

```mermaid
flowchart LR
    HTTP["src/server/<br/>epoll + llhttp + OpenAI SSE + /metrics"] --> TOK["src/tokenizer/<br/>BPE + Inkling Template + Reasoning + Grammar"]
    HTTP --> ENG["src/model/engine.cpp<br/>InklingEngine + ContinuousBatchScheduler"]
    ENG --> GRAPH["src/model/inkling_graph.cpp<br/>48-Visit Graph + HipGraph Capture/Replay"]
    ENG --> SPEC["Spec Cascade<br/>SuffixAutomaton + QAT DFlash2"]
    GRAPH --> KERN["src/kernels/ + kernels/*.hip<br/>Wave32 Decode GEMV / WMMA / FlashAttn / MoE"]
    GRAPH --> BLAS["src/hip/blaslt.cpp<br/>hipBLASLt (Prefill Dense + Pinned Algos)"]
    GRAPH --> KV["src/cache/<br/>VRAM Paged Full KV + SWA/Conv Rings"]
    KV <-->|"Async D2H/H2D (Pinned 512 MiB)"| TIER["RAM Radix Tree + O_DIRECT NVMe SSD"]
    W["src/model/weights_vram.cpp<br/>.dynamo v1 Streaming Loader"] -->|"Startup H2D Upload"| VRAM["32 GiB Discrete GDDR6 VRAM"]
    KERN --> VRAM
    BLAS --> VRAM
    KV --> VRAM
```

Directory structure:
- `CMakeLists.txt`, `cmake/HipR9700.cmake` — CMake ≥ 3.25, C++20, HIP `gfx1201`, auto-discovered static libs (`magneto_hip`, `magneto_kernels`, `magneto_cache`, `magneto_model`, `magneto_tokenizer`, `magneto_server`), binaries (`magneto-serve`, `magneto-bench`), CTest (`tests/test_*.cpp`), IEEE-strict vs fast-math `.hip` TU separation.
- `docker/Dockerfile.rocm-dev` — `magneto-rocm-dev:rocm10.2.0` container definition.
- `scripts/tatooine_sync_build.sh`, `scripts/tatooine_gpu_run.sh` — `fleetq`-guarded CPU build and `radiance`-safe GPU execution scripts.
- `include/magneto/{types,format,hip_ctx,kv_cache,kernels,tokenizer,engine}.hpp` — Frozen pure-C++20 Step-0 contracts.
- `src/{hip,kernels,cache,model,tokenizer,server}/`, `src/main_{serve,bench}.cpp` — Modular C++20 implementations.
- `kernels/{common.cuh,dense_gemv.hip,moe_nvfp4.hip,moe_mxfp8.hip,moe_exl3.hip,attn_decode.hip,attn_prefill.hip,loop_ops.hip,dflash_ops.hip,sampler.hip,kv_ops.hip}` — HIP device TUs.
- `tests/`, `tools/` — CTest suites and golden verification scripts.

---

## 5. Discrete-VRAM HAL (`include/magneto/hip_ctx.hpp` + `src/hip/`)

Device memory and host memory are distinct, non-convertible types to eliminate UMA leaks at compile time:

- **`DeviceView` & `DeviceBuffer`:** Backed exclusively by `hipMalloc`. `DeviceView` stores `{void* dev_ptr, uint64_t size}` with `slice()` and **no `host_ptr` member**. `DeviceBuffer` is move-only RAII.
- **`PinnedView`, `PinnedBuffer` & `PinnedPool`:** Backed by `hipHostMalloc(..., hipHostMallocDefault)` with a hard startup budget (**512 MiB default**, enforced on every allocation):
  - Weight upload staging (`64 MiB`, released/reused for KV tiering post-load),
  - Per-step `StepParams` staging ring (`64 × 4 KiB`),
  - Token feedback ring (`64 × 64 B` cache-line aligned `TokenFeedbackSlot`),
  - Async KV tier transfer ring (`256 MiB` for RAM/NVMe snapshot & page staging).
- **`DeviceArena`:** Single pre-allocated `hipMalloc` scratch slab (`~650 MiB`), 256 B-aligned bump allocator with `alloc()`, `mark()`/`rewind()`, and `reset()`. Zero runtime `hipMalloc`/`hipFree` during serving.
- **`HipEvent` & `HipStream`:** Dual non-blocking streams (`compute_stream_`, `transfer_stream_`) with explicit `upload_sync`, `upload_async(PinnedView, DeviceView)`, `download_sync`, `download_async(DeviceView, PinnedView)`, `copy_d2d_async`, `memset_async`, `record_event`, `wait_event`, `synchronize`, and graph capture/launch.
- **`HipGraphExec` & `HipGraphCache`:** Captures `R=1` decode, `R=2..16` chain/tree verify, `B=2..16` batched decode, and `DFlash2` draft into `hipGraphExec_t` keyed by `HipGraphKey{mode, num_rows, split_k_bucket, head_mode, temp_zero, kv_dtype, flags, extra}`.
  - Dynamic scalars and small tables live in a fixed-address device **`StepParams`** POD (`576 B`, trivially copyable) updated via a single `upload_async` before `hipGraphLaunch` — zero re-capture as sequence length grows.
  - MoE verify under graph capture launches fixed `U_max = min(128, R*8)` blocks with 1-instruction early exit (`if (blockIdx.x >= *d_u_count) return;`).
- **`HipBlasLtContext`:** Owns `hipblasLtHandle_t`, `64 MiB` workspace `DeviceBuffer`, and deterministic pinned `hipblasLtMatmulAlgo_t` cache keyed by `(M_bucket, N, K, A_dt, B_dt, C_dt, trans_a, trans_b)`. Exposes row-major `gemm_bf16_to_bf16`, `gemm_bf16_to_f32`, `gemm_fp8_to_bf16`, `gemm_fp8_to_f32`, and `gemm_bf16_to_bf16_strided_batched`, always enforcing `HIPBLAS_COMPUTE_32F`.

---

## 6. `.dynamo` v1 Streaming VRAM Loader (`src/model/weights_vram.cpp`)

1. Open `.dynamo` file (`O_RDONLY`), read `DynamoHeader` (4096 B) and `DynamoTensorDesc[num_tensors]` (256 B each), validate via `validate_dynamo_header()`, and compute/verify optional `XXH64` checksums.
2. **Filter & Size Accounting:** When `cfg.skip_unused_mtp == true` and `DSpark` is inactive, exclude all `mtp.*` tensors before computing VRAM slab sizes (saves ~620 MB VRAM). Group remaining tensors into contiguous 256 B-aligned VRAM slabs (e.g., global/dense, per-layer attn/ctrl, per-layer MoE).
3. **Double-Buffered Streaming Upload:** Allocate one or two `32–64 MiB` `PinnedBuffer` staging slabs from `PinnedPool`. Loop `pread()` into pinned staging → `transfer_stream.upload_async()` into destination `DeviceView` slabs, pipelining disk reads with PCIe DMA. Never `mmap` the bundle, keeping host RSS minimal.
4. **Load-Time On-Device Transforms:**
   - **Loop Controller BF16 Cache (`ctrl_bf16_cache_`):** Optionally unpack the 144 tiny loop controllers (`down`/`gain`/`forget` across layers 6..17, `~54 MiB`) on-device to BF16 once at startup for maximum decode efficiency.
   - **Future Tile Swizzle Hooks:** Clean post-upload transform hook per tensor for Phase 3 WMMA `K`-pack / `gfx12` layout swizzles without altering on-disk `.dynamo` v1 files.
   - **QAT `DFlash2` Loader:** Independently streams `dflash2-nvfp4-qat/{config.json,model.safetensors,df2-vocab-32k.u32}` (`~425 MB`) into dedicated VRAM slabs when `dflash_model_dir` is configured.

---

## 7. Kernel Roadmap: Phase 2 (Correctness) vs Phase 3 (`gfx1201` Speed)

| Kernel Family | Phase 2 — Correctness-First (`p12` + `turbo-v5`, G0/G1/G2/G3) | Phase 3 — `gfx1201` Speed, `HipGraph`, `DFlash2`, `EXL3`, `WHT-128` |
|---|---|---|
| **Dense Projections (`in_proj`, `wo_ud`, `lm_head`)** | Wave32 SIMT GEMVs (`R=1..8`, `rows_exact` 0-bit-diff) for BF16, `P12_Lossless`, `FP8_PerRow`, `NVFP4_G16/AWQ`. Prefill (`T>=17`): dequant non-BF16 tiles → `hipBLASLt` BF16→BF16/F32 (pinned algos). | Fused `VisitPrep+InProj` & `Wo+AttnSconv+MLP AttnRes+Router` macro-kernels (`~712 → ~220` launches/step); exact FP8 `HeadScreen` (`C_cap=64`, `-450 MB/tok` greedy `R=1`); native `hipBLASLt` FP8×FP8→BF16/F32 prefill (range-guarded). |
| **MoE Experts (`NVFP4_G16`, `MXFP8_G32`, `EXL3`)** | Wave32 SIMT decode/verify union GEMVs (`R=1..16`, `rows_exact`, exact `(amax*2688/den)/2688` ULP, `γ` before `w2`, strict `k=0..7` combine). Prefill (`T>=17`): grouped-by-expert dequant to BF16 → `hipBLASLt` BF16 GEMM + SiTU. | Register-tuned wave32 `dwordx4` decode GEMV targeting `>85%` of `627 GB/s`; custom `gfx1201` WMMA grouped MoE prefill (`v_wmma_f32_16x16x16_bf16` lossless default + opt-in `v_perm` `e2m1→e4m3` `v_wmma_f32_16x16x16_fp8_fp8` targeting `120–135 TF/s`); `w2_tail` (`TAIL=1`) fusing combine + FP32 `mlp_sconv` + residual; `EXL3_MCG_K2/K3` 16×16 trellis + wave32 `H128`. |
| **Attention (`40×SWA-1024` + `8×Full`)** | Wave32 Split-K decode/verify (`G=3` GQA, SWA ring `1040`, paged full KV, `rel_proj_t`, per-query sink `m=sink, l=1`, `τ(pos)` past 8192, sigmoid gate, `rows_exact`). Prefill FlashAttention (BF16 online softmax, on-the-fly `r @ rel_proj_t`, K=4 static/dynamic sconv, Q/K/R L2-clip, gamma-free V RMS). | Multi-row KV-sharing `3×R` GQA Split-K verify (`R=2..16`) + batched `B=2..16`; custom `gfx1201` BF16 WMMA FlashAttention (**strictly BF16 QK & PV, FP32 acc; never FP8**); `WHT-128` wave32 butterfly KV quant (`K-Q8_b16 + V-Q4/Q8_b32`, `[0..4)` + hot-64 BF16 pinning). |
| **AttnRes, Loop Controllers, Convs, Router** | Modular exact FP32 kernels: `LoopMsgPre` (48 msgs in 1 launch), `AttnResMix`, `LoopBlend` (`ctrl_bf16_cache_`), `SconvStatic`/`SconvDynamic`, `RouterTop8` (FP32 logits, selection-only bias, `softmax(logsigmoid)*8.0`, lowest-id tie) + GPU union builder. | Macro-fused visit prologues/epilogues (`VisitPrep`, `WoPostNormRoute`, `ConvNextMix`) minimizing inter-kernel drains; continuous batching (`B=2..16`). |
| **Speculation & Sampling** | `GpuSampler`: mandatory `30*tanh(x/30)` softcap before `T>0`, greedy argmax (lowest-id tie), Philox4x32-10 Mode A, teacher-forced `prompt_logprobs` top-K. | QAT `DFlash2` (5-layer NVFP4 block-diffusion + 32K shortlist + `CandidateSelector` + `commitOpen` zero-rollback cursor); zero-bias Mode B Plackett-Luce rejection (`norm(max(0, p-q))`); Stage-0 Suffix Automaton cascade (`<5 µs` CPU). |
| **Graph Execution** | Eager stream execution + HIP Graph smoke test on `R=1` decode. | Full `HipGraph` capture/replay for `R=1` decode, `R=2..16` chain/tree verify, `DFlash2` draft, and `B=2..16` batched decode. |

---

## 8. 32 GiB Discrete VRAM & 61 GiB Host RAM Budgets

Allocatable VRAM on one R9700 after ROCm runtime / driver context (`~0.50 GiB`): **`~31.50 GiB`**.

| Component | `p12` (Lossless) | `turbo-v5` (Default) | `exl3-2.5bpw` (Compact) |
|---|---:|---:|---:|
| Target Weights *(skip `mtp.*`)* | 17.49 GiB | 14.61 GiB | 9.02 GiB |
| `ctrl_bf16_cache_` | 0.05 GiB | 0.05 GiB | 0.05 GiB |
| QAT `DFlash2` (`dflash2-nvfp4-qat`) | 0.40 GiB | 0.40 GiB | 0.40 GiB |
| Static `DeviceArena` + `hipBLASLt` WS | 0.65 GiB | 0.65 GiB | 0.65 GiB |
| ROCm Runtime / HIP Graph Overhead | 0.50 GiB | 0.50 GiB | 0.50 GiB |
| **Total Fixed VRAM** | **19.09 GiB** | **16.21 GiB** | **10.62 GiB** |
| **Remaining VRAM (KV + Conv + DFlash2)** | **~12.41 GiB** | **~15.29 GiB** | **~20.88 GiB** |
| Fixed Per-Slot State (`40×SWA` 162.5 + `48×Conv` 11.6 + `Hot` 2.1 + `DFlash2 KV` 41.3 MiB) | 217.5 MiB/slot | 217.5 MiB/slot | 217.5 MiB/slot |
| Full-Visit KV Headroom @ `c=1` (`32 KiB/tok` BF16 / `~9.1 KiB/tok` WHT-Q4) | ~12.2 GiB (399K / 1.4M tok) | ~15.1 GiB (494K / 1.7M tok) | ~20.7 GiB (677K / 2.3M tok) |
| Full-Visit KV Headroom @ `c=16` (`3.40 GiB` fixed slot rings) | ~9.0 GiB (295K / 1.0M tok) | ~11.9 GiB (389K / 1.3M tok) | ~17.5 GiB (573K / 2.0M tok) |

- **Host RAM Budget (61 GiB):** `PinnedPool <= 512 MiB`, `.dynamo` never left `mmap`-resident, optional L1 RAM prefix cache `<= 8 GiB` unpinned, NVMe SSD prefix cache (`O_DIRECT`) on `/data` up to `64 GiB`.

---

## 9. Verification Gates & Scoreboard Contract

1. **G0 (Per-Kernel Unit & `rows_exact`):**
   - P12 codec & GEMV: 0-bit-diff vs BF16 across all 65,536 BF16 bit patterns (`R=1..8`).
   - NVFP4 exact `(amax * 2688.0f / denom) / 2688.0f` ULP; MXFP8 `s=0/255` & `0x7F` NaN guards.
   - `rows_exact`: 0-bit-diff between row `r` of `R`-row call (`R=1..8`) and sequential `R=1` decode across dense, MoE, AttnRes, LoopBlend, short-conv, and split-K attention.
   - `HeadScreen` (`C_cap=64`): 0-bit-diff vs exact BF16/P12 greedy argmax (ties, NaN, `m_n > 2^90` fallback).
   - Mandatory `30.0 * tanh(x / 30.0)` softcap before `T>0` sampling; Mode B chi-square (`N >= 4096`) zero-bias proof; `WHT-128` orthogonality `< 1e-6`.
2. **G1 (Tiny Model Gate):** Bitwise/FP32 reference match on `inkling2-tiny`.
3. **G2 (Oracle W4A16 on `p12`):** `short KL21 <= 4.0e-3` (`<=1` miss), `long KL21 <= 6.0e-3` (`<=2` misses), `top-1 >= 97%`, `nonfinite == 0`.
4. **G3 (vLLM W4A4 on `p12` & `turbo-v5`):** `short KL21 <= 1.05e-2` (`<=1` miss), `long KL21 <= 1.65e-2` (`<=2` misses), `4k KL21 <= 1.40e-2` (`<=9` misses). Validated via both `magneto-bench golden-dump` and live HTTP `/v1/completions` (`prompt_logprobs=20`).
5. **Speculative Parity:** `T=0` `c=1` `100%` bitwise token-ID parity `spec=off == spec=dflash` across 128/1K/4K/16K on `p12`, `turbo-v5`, and `exl3`.
6. **OpenAI / Prometheus / `localeval`:** `/v1/models` exposes `max_model_len`; responses expose explicit `cached_tokens`; `/metrics` exposes `vllm:*` gauges, omits `vllm:spec_decode_*` when `spec=off`, and exposes `magneto_*`. Official `localeval speed` and `localeval quality --bench gsm8k --limit 25 --pin-gsm8k` (`>= 0.960`) on `tatooine` card 0 logged to `unanimis`.
7. **Recurring Stats & Quality Scoreboard:** Updated in `STATE.md` and emitted in chat at every GPU milestone comparing Decode (`128/1K/4K/16K`, `c=4/c=16`), Prefill (`1K/4K/16K`), TTFT (`1K/4K/16K`), and Quality Indicator against `intarsiaml` HIP and `dynamo` baselines (roofline target: `180–300+ tok/s` decode, `500+ tok/s` at `c=16`, `5,000–9,000+ tok/s` prefill).

---

## 10. Multi-GPU (`DP=2` / `TP=2`) Clean Interface Boundaries (Deferred)

Single-card `HIP_VISIBLE_DEVICES=0` MUST pass all Phase 2 & Phase 3 gates before multi-GPU work begins. Clean seams preserved from Day 1:

- **Per-Device Ownership:** Every `DeviceBuffer`, `DeviceArena`, `HipStream`, `HipGraphCache`, and `HipBlasLtContext` is bound to an explicit `HipDevice(device_id)` (zero process-global GPU singletons), enabling **DP=2** via two independent `Engine` replicas behind one `epoll` HTTP router with zero kernel changes.
- **Collective Seam for Future TP=2:** All post-attention (`wo_ud`) and post-MoE (`w2` combine) residual joins pass through explicit `KernelRegistry` boundaries where an optional `RCCL` / P2P `all_reduce` hook can be inserted without altering `KVCacheManager`, `Tokenizer`, `Server`, or `.dynamo` file formats (4-head-per-card KV sharding aligns cleanly with `kNumKVHeads = 8` and `kNumQHeads = 24`).
