# AGENTS.md - `magneto`

Standing instructions for `/opt/code/magneto`: a ground-up, multi-architecture C++20 + ROCm/HIP inference engine (`magneto-serve`, `magneto-bench`) for the **AMD Radeon AI PRO R9700** (`gfx1201`, RDNA 4, 64 CUs, wave32, 64 KB LDS, 32 GiB GDDR6 @ 640 GB/s spec / ~627 GB/s measured, 191 TF BF16 / 383 TF FP8 WMMA, no FP4 WMMA) on `tatooine` (2x R9700, PCIe Gen5 P2P).

Supported architectures (one shared `core/`, one module per arch under `models/<arch>/`):

| Arch | Checkpoint | Status |
|---|---|---|
| `inkling2` | `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`): `.dynamo` v1 (`p12`, `turbo-v5`, `exl3`) + FITQ (`2.89bpw`, `4.70bpw`) | Migrated from `inkling-2-mini-magneto` `v0.5.0` (zero-regression baseline) |
| `qwen4` | `Qwen/Qwen4-35B-A3B-FP8` (`qwen4_moe` / `qwen4_moe_text`): HF safetensors, FP8 routed experts | New (Phases 2-4) |

Authoritative docs: `docs/plans/2026-12-04-architecture.md` (spec), `STATE.md` (live status + scoreboard). Read both before starting any phase.

---

## 1. Naming & Project Invariants

- **Project / binaries / namespace:** repo `magneto`; executables `magneto-serve`, `magneto-bench`; public headers `include/magneto/*.hpp`; C++ namespace `magneto` (arch code in `magneto::inkling2`, `magneto::qwen4`); Prometheus prefix `magneto_*` (alongside `vllm:*` for `localeval`); Docker image `magneto-rocm-dev:rocm10.2.0`.
- **Model selection is data-driven:** `IModelGraph` is auto-detected from the checkpoint (`.dynamo` header, `.fitq` `model_type`, or HF `config.json` `model_type`). Never hard-code an arch in `core/`, the server, or the scheduler.
- **Offline tooling only in Python:** `tools/*.py` (golden dumps, KL verifiers, HF reference) run on Python 3.12+ and NEVER sit on the serving path.

## 2. Non-Negotiable Discrete-VRAM HAL & Hot-Path Rules

1. **Pure native hot path:** C++20 + ROCm/HIP (`--offload-arch=gfx1201`) only. **Zero Python, zero PyTorch, zero GC** in `magneto-serve` / `magneto-bench`.
2. **Zero `host_ptr` on GPU tensors:** `DeviceBuffer` / `DeviceView` expose `dev_ptr` + `size` only. Never assume unified memory, never dereference a device pointer on the CPU. Host <-> device traffic is explicit via `HipStream::upload_*` / `download_*` / `copy_peer_async`.
3. **Zero `<hip/hip_runtime.h>` leakage:** every header under `include/magneto/` is pure C++20. HIP / hipBLASLt / rocWMMA headers live only in `core/hip/`, `core/kernels/`, and `models/<arch>/kernels/`.
4. **`PinnedPool <= 512 MiB`:** every `hipHostMalloc` flows through `PinnedPool` (hard cap 512 MiB, under `amdgpu`'s ~50% pin limit on 61 GiB `tatooine`).
5. **`pread` streaming for GPU weights:** `.dynamo`, `.fitq`, and HF `*.safetensors` GPU tensors stream `pread -> 64 MiB pinned staging -> hipMemcpyAsync`. Never leave GPU weights `mmap`-resident. **The ONLY model data allowed to live in host RAM is the Qwen4 PLE n-gram tables** (`20.48 GB` FP8, gathered per token and shipped H2D via `PinnedPool`).
6. **Zero runtime allocations while serving:** `DeviceArena` (256 B aligned), `hipBLASLt` workspace (64 MiB), KV slabs and per-slot recurrent state are allocated at startup.
7. **`.dynamo` v1 byte-exact:** `include/magneto/format.hpp` stays 100% byte-identical to `.dynamo` v1: `DynamoHeader` 4096 B, `DynamoTensorDesc` 256 B, `DynamoModelDims` 192 B, `QuantKind` 0..10, `DType` 0..13. New arches add NEW headers; they never edit these structs or enum values.
8. **Per-device ownership:** every buffer, arena, stream, graph cache and BLASLt context is bound to an explicit `HipDevice(device_id)`; no process-global GPU singletons (DP=2 / EP=2 depend on this).

## 3. `gfx1201` Kernel Discipline

- **Zero spills:** `PRIV=0, VSP=0, SSP=0` (private segment, VGPR spill, SGPR spill) across **100%** of compiled `.hip` kernels. Check every kernel with the ISA/metadata dump after every kernel change; a single spill fails the gate.
- **Zero warnings:** `-Wall -Wextra -Werror` on all host and device TUs.
- **LDS-only barriers:** compute kernels use LDS-only `s_wait_dscnt 0; s_barrier` (`g_inv=0`), never `__syncthreads()` paths that emit `global_inv` L0/L1 flushes.
- **IEEE-strict vs fast-math split:** decode/verify (`R=1..8`) runs wave32 SIMT, IEEE-strict (`-fno-fast-math`, `-ffp-contract=off` on rows-exact ops), `rows_exact` 0-bit-diff vs sequential `R=1`. Prefill (`T>=17`) and large batches (`M>=16`) switch to WMMA / `hipBLASLt` in fast-math TUs.
- **FP8 WMMA for Qwen4 MoE:** Qwen4 routed experts (`F8_E4M3`, `128x128` F32 `weight_scale_inv` blocks) use native RDNA 4 383 TF `v_wmma_f32_16x16x16_fp8_fp8` for grouped MoE prefill, with block scales applied per `128x128` tile in FP32.
- **Never FP8 attention:** all attention (Inkling SWA/full, Qwen4 GQA, QSA dense tail, MTP attention) uses **BF16 WMMA only** (`v_wmma_f32_16x16x16_bf16`) with FP32 accumulation (FP8 attention failed Gate 1 by 21x on `gfx1201`).
- **Pinned `hipBLASLt`:** cache `hipblasLtMatmulAlgo_t` at startup; always `HIPBLAS_COMPUTE_32F`; **F32 output** (`HIP_R_32F`) for `lm_head` and MoE routers.
- **Avoid 2048-wave dispatch stall:** sweep hot grids away from `2048*k +- 64` waves (`ROCm/TheRock#8634`).
- **ROCm 10.2 CMake hygiene:** set both `CMAKE_HIP_ARCHITECTURES=gfx1201` and `GPU_TARGETS=gfx1201`; link `hip::device` strictly **PRIVATE** on `.hip` targets; use `<rocwmma/rocwmma.hpp>` header-only (never link `roc::rocwmma`).
- **HipGraph invariance:** dynamic per-step values (`pos0`, `seq_len`, `token_ids`, `draft_ids`, `rng_seed`, n-gram context) live in a fixed-address device `StepParams` updated by one async H2D before `hipGraphLaunch`. MoE under capture launches a fixed upper-bound grid with a 1-instruction early exit (`if (blockIdx.x >= *d_u_count) return;`).
- **Dual-GPU `EP=2`:** paired **single-device** `HipGraph`s (`g0` on GPU 0, `g1` on GPU 1) synchronized via ~2 us PCIe Gen5 `__HIP_MEMORY_SCOPE_SYSTEM` posted-write slot flags (signal / local-VRAM spin-wait-clear). **Never** put cross-device `hipEvent` nodes inside a `hipGraph`. No RCCL on the hot path.
- **Recurrent-state numerics (Qwen4):** GDN state `S`, gates, L2-norms, softplus/exp and RMSNorm math run in FP32; chunked (WMMA) prefill must match the exact recurrent step within the gate tolerances in Section 6.

## 4. `tatooine` & `fleetq` Discipline

`tatooine` has **no host `/opt/rocm`** and runs production `magneto-pm` (`systemd --user`, NemoChonk-Nano-95B TP=2, ~30 GB/card, `:8080`, fleet role `pm`). Never disturb it outside a held `fleetq` slot.

- **Author on `endor`** (`/opt/code/magneto`); sync to `tatooine:/data/src/magneto`.
- **Model paths:** `/data/models/magneto/{weights,fitq,fitq_vectors,golden}` (inkling2), `/data/models/intarsia/Inkling-2-Mini` (tokenizer), `/data/models/magneto/qwen4/Qwen4-35B-A3B-FP8` (Qwen4, staged in Phase 2), `/data/models/magneto/nemochonk/NemoChonk-Nano-95B-A7B-Preview` (production PM).
- **CPU builds/tests (`scripts/tatooine_sync_build.sh`):** `rsync` + CMake/Ninja + `ctest -L cpu` inside `magneto-rocm-dev:rocm10.2.0` **WITHOUT `--device /dev/kfd` or `/dev/dri`**, under `fleetq run --host tatooine-r9700 --load cpu --mem 0`.
- **GPU runs (`scripts/tatooine_gpu_run.sh`):**
  1. Hold a `fleetq` GPU slot with `--takes-down pm --mem 30 --expect <MIN>`:
     - 1x: `--host tatooine-r9700` (`HIP_VISIBLE_DEVICES=0`)
     - 2x: `--host tatooine-r9700,tatooine-r9700-2` (`--dual-gpu`; `HIP_VISIBLE_DEVICES=0,1`, `ROCR_VISIBLE_DEVICES=0,1`)
  2. Stop `magneto-pm` (`systemctl --user stop magneto-pm`) before the container starts.
  3. Container flags: `--device /dev/kfd --device /dev/dri --group-add render --group-add video --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1`.
  4. **ALWAYS** install an `EXIT` trap that runs `systemctl --user start magneto-pm` and polls `http://127.0.0.1:8080/v1/models` until healthy before the slot is released. Never edit the trap out of the scripts.
- Never write into `/data/models/*` from a GPU container (mounted `:ro`); staging is a separate, explicit CPU-slot step.

## 5. Module Layout (`core/` vs `models/<arch>/`)

| Module (CMake target) | Owned paths | Rule |
|---|---|---|
| Frozen contracts & build | `include/magneto/*.hpp`, `CMakeLists.txt`, `cmake/`, `docker/`, `scripts/` | Contract edits need an explicit plan entry |
| `magneto_core_hip` | `core/hip/` | Discrete-VRAM HAL, streams, graphs, P2P, hipBLASLt |
| `magneto_kernels_common_device` / `magneto_kernels_common` | `core/kernels/*.{cuh,hip}` / `core/kernels/*.cpp` | Arch-agnostic kernels (GEMV/WMMA GEMM, BF16 attention, RMSNorm, RoPE, sampler, KV ops, P2P). `.hip` compiles ONLY in `*_device` libs (`hip::device` PRIVATE); `.cpp` wrappers link them PRIVATE so `-x hip` never reaches GCC. Same split per model: `magneto_model_<arch>_device` |
| `magneto_core_cache` | `core/cache/` | `IStatePool` (paged KV + per-slot recurrent/conv snapshots; GPU/HIP pool + ring-snapshot glue), `RadixPrefixTree` / `SsdStore` (thin adapters over `armature::cache::RadixPrefixTree` / `armature::cache::SsdStore`, `SsdChecksumMode::Strided16K`, striped tail pread, `RingSnapshotMeta`, `read_leaf_snapshot_into`); `blake3.hpp` is a shim over `armature::cache` (leaf entry hash = `armature::cache::hash_leaf_entry`) |
| `magneto_core_tokenizer` | `core/tokenizer/` | Thin `ITokenizer` / `IChatEncoder` / `ReasoningStreamParser` / `JsonSchemaGrammar` adapters over `armature::tokenizer` (tiktoken BPE, HF BPE, chat templates, parsers, grammar all live in `third_party/armature`) |
| `magneto_core_runtime` | `core/runtime/` | `IModelGraph` registry + auto-detect, `Scheduler` (thin adapter over `armature::cache::ContinuousBatchScheduler`, `packed_deferred()` policy, `KVCacheManager` backend), `ISpecDrafter` drivers (suffix automaton + adaptive spec math from `armature::cache`), Mode B sampler host, `DpRouterEngine` (thin adapter over `armature::DpRouterEngine`, links `armature::runtime`), FITQ reader (`armature::format::parse_fitq*` header parse; magneto keeps `pread` I/O, `signature`/`weights_sha256`/source-file/payload SHA-256 verification), `Engine` |
| `magneto_model_inkling2` | `models/inkling2/` | Inkling graph, `.dynamo`/FITQ loaders, `DFlash2`, inkling-only kernels |
| `magneto_model_qwen4` | `models/qwen4/` | Qwen4 graph (mHC, PLE, GDN, GQA+QSA, FP8 MoE, MTP), safetensors loader, `Qwen4ChatEncoder`, qwen4-only kernels |
| `magneto_server` | `core/server/` | `magneto_server_bridge.cpp`: mounts `magneto::Engine` + `ITokenizer` on `armature::server` (HTTP/SSE, OpenAI API, Prometheus `/metrics` with `metric_prefix="magneto"`) |
| `third_party/armature` | pinned git submodule | Shared pure-C++20 CPU serving runtime (tokenizers, templates, parsers, grammar, BLAKE3/suffix automaton/adaptive spec, HTTP/OpenAI/Prometheus). Built offline from magneto's `simdjson`/`llhttp`/`fmt` (`ARMATURE_ALLOW_FETCHCONTENT=OFF`, `ARMATURE_WERROR=ON`); never edit it from magneto |
| Apps | `apps/magneto-serve.cpp`, `apps/magneto-bench.cpp` | Link `magneto_server` / `magneto_core_runtime` + all model modules |
| Offline tools | `tools/` | Python 3.12+ golden/KL/HF-reference tooling only |

- `core/` NEVER includes anything from `models/`. Models register themselves with `magneto_core_runtime` through `IModelGraph` factories.
- A model module may depend on `core/`, never on another model module.
- Tests live next to their module (`core/*/tests/`, `models/<arch>/tests/`); `ctest -L cpu` must run without `/dev/kfd`; GPU tests carry label `gpu`.

## 6. Verification Gates

A phase is not done until every gate for every touched arch passes on `tatooine` and is logged in `STATE.md`.

### 6.1 `inkling2` (zero-regression vs `v0.5.0`)
- **G0 (kernel unit & `rows_exact`):** P12 0-bit-diff across all 65,536 BF16 patterns (`R=1..8`); exact NVFP4 `(amax*2688.0f/denom)/2688.0f`; MXFP8 `s=0/255` & `0x7F` NaN guards; `rows_exact` 0-bit-diff; exact FP8 `HeadScreen` (`C_cap=64`); `30.0*tanh(x/30.0)` softcap before `T>0` sampling; Mode B chi-square (`N>=4096`) zero-bias; `WHT-128` orthogonality `<1e-6`; FITQ `FORMAT.md` vectors bit-exact.
- **G1:** exact parity on `inkling2-tiny`.
- **G2 (`p12`):** short KL21 `<= 4.0e-3` (`<=1` miss), long `<= 6.0e-3` (`<=2`), top-1 `>= 97%`, `nonfinite == 0`.
- **G3 (`p12`, `turbo-v5`):** short KL21 `<= 1.05e-2` (`<=1`), long `<= 1.65e-2` (`<=2`), 4K `<= 1.40e-2` (`<=9`); offline `golden-dump` AND live HTTP `prompt_logprobs=20`.
- **`T=0` parity:** 100% bitwise token-ID match `spec=off == spec=dflash` (128/1K/4K/16K, `c=1/4/16`) on all tiers, 1x / DP=2 / EP=2.
- **Perf:** no scoreboard metric below its `v0.5.0` value beyond run-to-run noise; GSM8K `>= 0.960`; `100.0%` HipGraph hit rate.

### 6.2 `qwen4`
- **G0-Q (kernel unit):** FP8 E4M3 + `128x128` block dequant bit-exact vs reference; GDN recurrent step vs FP64 reference; chunk-64 GDN prefill vs recurrent step; mHC, PLE hash (exact I64 vs Python reference over random + EOS-segmented streams), RMSNorm (zero-centered vs gated), partial RoPE, router top-8 tie order; `rows_exact` 0-bit-diff on SIMT decode paths.
- **G1-Q (HF golden logits):** per-layer hidden-state and final-logit parity vs HF `transformers` BF16/FP32 reference dumps (`tools/`), thresholds frozen in the Phase 2 plan before the first GPU run; `nonfinite == 0`.
- **QSA exact-dense check:** for contexts `<= 2051` tokens the sparse QSA path MUST equal dense attention exactly (all groups selected + incomplete tail).
- **`T=0` MTP parity:** 100% bitwise token-ID match `spec=off == spec=mtp` (128/1K/4K/16K, `c=1/4/16`), 1x and EP=2.
- **OpenAI / Prometheus:** `/v1/models` (`max_model_len`), `/v1/completions` (`prompt_logprobs`), `/v1/chat/completions` (reasoning + XML tool calls via `Qwen4ChatEncoder`), `cached_tokens` in `usage`, `/metrics` with `vllm:*` (omitting `vllm:spec_decode_*` when `spec=off`) + `magneto_*`.
- **`localeval`:** official `localeval speed` + `localeval quality --bench gsm8k --limit 25 --pin-gsm8k` logged to `unanimis`; quality target set from the HF/vLLM reference score at Phase 2 exit.

### 6.3 Both arches
- `-Wall -Wextra -Werror` clean; 100% kernels `PRIV=0, VSP=0, SSP=0`; `ctest -L cpu` and `ctest -L gpu` all PASS; `magneto-pm` healthy after every GPU slot.

## 7. Mandatory Live Stats & Quality Scoreboard

At **every GPU milestone** (each bring-up, every optimization pass, every `localeval` run) you MUST:
1. Update the **Live Stats & Quality Scoreboard** in `STATE.md` (one row per arch x tier x topology, with commit SHA).
2. Report the updated table in chat with, side by side: **Decode** (`128/1K/4K/16K`, `c=4/c=16`), **Prefill** (`1K/4K/16K`, plus 32K where applicable), **TTFT** (`1K/4K/16K`), and **Quality Indicator** (KL21 + misses or HF-logit parity, `T=0` parity, GSM8K), against the `inkling2 v0.5.0` baseline rows and the Qwen4 target rows.
3. Never report a number that was not measured in that run; mark estimates and targets as such.
4. At the end of **every phase** (and major milestone), update the prefill/decode tables in `README.md` and regenerate `docs/assets/benchmarks.png` (`uv run tools/render_benchmarks_chart.py`, 2× HiDPI `2560×1640` PNG) using the clean slate theme (`magneto` measured results only; no external engine comparisons required).

## 8. Working Rules

- Work phase by phase from `docs/plans/2026-12-04-architecture.md`; get explicit approval before starting each new phase.
- Keep `STATE.md` current (focus, checklist, scoreboard) at the end of every working session.
- Commit only when asked; never commit weights, goldens, `.fitq`, `.dynamo`, or `.safetensors`.
- When a rule here conflicts with a measured result, stop and surface the conflict instead of silently deviating.
