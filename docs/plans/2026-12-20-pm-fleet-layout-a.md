# Layout A — Local PM / Coordinator Fleet Deployment Plan

**Date:** 2026-12-20  
**Status:** Ready for execution by takeover session  
**Decision Basis:** 3-way apples-to-apples `localeval quality --profile pm` evaluation (`unanimis` synthesis `b5623d88-335a-48f6-b402-7a509ba37d0d`)

> [!IMPORTANT]
> Execute all live host changes under `fleetq` slots with proper `--takes-down` / `--exclusive` flags, watch `free -g` on DGX Sparks (`>= 10 GiB` available, `earlyoom` active), and preserve rollback units before disabling existing services. Never release stale `fleetq` job `#20046`.

---

## 1. Objective & Verified Evidence

Stand up **Layout A** — the fleet configuration optimized for **fast, top-tier interactive PM/Coordinator responsiveness** with clean task delegation to specialist local workers and commercial CLIs.

### Verified `--profile pm` Evidence (2026-12-19, `0` errors, `0` comparability warnings)
Profile config (`localeval` `/opt/code/deepeval/profiles.toml`): `thinking=default`, `structured=none`, `max_tokens=8192`, `pin_gsm8k=true`, `ifeval:100`, `bbh:2` (54), `mmlu:2` (114), `gsm8k:100`, `datasets/pm_coordinator.jsonl` (14), `judge=none`.

| Model (host / engine) | IFEval (100) | BBH (54) | MMLU (114) | GSM8K flex / bare (100) | 4-Bench Mean | `pm_coordinator` (14) | Incidental Decode (`pm_coord`) | Bench Wall | `localeval` Run / `unanimis` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Muse-Glimmer-1.5-30B-NVFP4** (`spark1` 1×, `stator-serve` DFlash `k=15`) | **0.940** (4t) | **0.963** (0t) | **0.947** (0t) | **0.990 / 0.990** (0t) | **0.960** | 0.929 (13/14, 0t) | 39.4 tok/s | 7,896.7s (~131.6m) | `20261219-222709-adhoc-pm-muse-glimmer-1.5` (`7843d4ed`) |
| **NemoChonk-Nano-95B** (`tatooine` TP=2, `magneto-serve` FP8 KV, MTP `k=3`) | 0.920 (5t) | **0.963** (0t) | 0.921 (2t) | **0.990 / 0.990** (0t) | 0.949 | 0.929 (13/14, 0t) | 198.2 tok/s | 1,475.8s (~24.6m) | `20261219-224429-adhoc-pm-nemochonk-95b-tp2` (`7d8ef138`) |
| **Qwen4-35B FITQ v1.0.3** (`tatooine` TP=2, `magneto-serve` DFlash2-t6) | 0.870 (5t) | 0.944 (0t) | 0.825 (0t) | 0.980 / 0.860 (0t) | 0.905 | 0.929 (13/14, 0t) | **291.9 tok/s** | **998.2s (~16.6m)** | `20261219-222647-adhoc-pm-qwen4-fitq-v103-tp2` (`9d3fc3ea`) |

**Key statistical findings (`localeval compare`, `2·SE`):**
- `Muse-Glimmer-1.5` and `NemoChonk-95B` are **statistically tied** on every PM benchmark (`IFEval +0.020`, `BBH 0.000`, `MMLU +0.026`, `GSM8K 0.000`, `pm_coordinator 0.000` — all inside `2·SE`).
- Both significantly outperform `Qwen4 FITQ v1.0.3` on `MMLU` (`+0.123` / `+0.096`) and `GSM8K bare_number` (`+0.130`).
- `NemoChonk-95B` on `tatooine TP=2` runs **5.3× faster wall-clock** than `Muse-Glimmer-1.5` on `spark1 1×` (`24.6m` vs `131.6m`), making it the ideal interactive Primary PM.
- Prior `Qwen4` / `NemoChonk` / `Glimmer` speed benchmarks:
  - `NemoChonk-95B` (`tatooine TP=2`): `c=1 185.0 / 158.0 / 149.3 / 146.5 tok/s`, `c=4/16 213.5 / 232.7`, PF `4,610 / 4,650 / 4,456`, BB `187.5` (`82.1 ms p99`, `84 ms TTFT`), HumanEval `0.960` (`n=100`).
  - `Muse-Glimmer-1.5` (`spark1 1×` / `TP=2`): `1× c=1 85.8 / 29.6 / 18.4 / 17.4`, PF `845 / 1,013 / 996`; `TP=2 c=1 168.7 / 59.5 / 36.4 / 30.6` (`32K: 26.9`), PF `2,892 / 3,278 / 3,641`, HumanEval `1.000` (`n=25`).

*(Alternative note: Layout B swaps `tatooine` to `Qwen4 FITQ v1.0.3` for `312.1 tok/s` BetterBench / `585.7 tok/s` `c=16` coding workers and promotes `Muse-Glimmer-1.5` on `spark1` to Primary PM.)*

---

## 2. Target Fleet Topology (Layout A)

| Box | Hardware | Target Service & Port | Model / Engine / Flags | Role | Mem Budget |
|---|---|---|---|---|---|
| **`tatooine`** | 2× Radeon AI PRO R9700 (`64 GiB` VRAM, TP=2) | `magneto-pm.service` (systemd `--user`, `:8080`) *(replaces `radiance.service`, rollback preserved)* | **`NemoChonk-Nano-95B`** (`magneto-serve`, `--tp 2 --kv-dtype fp8 --spec mtp --spec-k 3`, `64K` ctx) | **Primary PM / Coordinator** | ~30 GiB / card (TP=2) |
| **`spark1`** (`spark-4e77`) | DGX Spark GB10 (`121 GiB` unified) | `stator-glimmer.service` (`:8091`, coexists with `spark1-vllm` `:8000`) *(optional later: replace `:8000` once `flight/guidance/capcom` cutover is approved)* | **`Muse-Glimmer-1.5-30B-NVFP4`** (`stator-serve`, DFlash NVFP4 `k=15`, `--kv-budget-gb 4`, `--max-model-len 65536`) | **Deep Architect / Second-Opinion Reviewer / Hard PM Escalation** | `34` (`spark1-vllm`) + `~26` (`stator-glimmer`) + `10` OS = `70 GiB <= 121 GiB` |
| **`spark2`** (`spark-fa00`) | DGX Spark GB10 (`121 GiB` unified) | `spark2-vllm` / `:8000` *(upgrades `Qwen3.6-35B-A3B-NVFP4`)* | **`Qwen4-35B-NVFP4`** (`128K` ctx; vLLM or `stator-serve`) | **Long-Context & Coding Worker** | Verify peak `<= 111 GiB` (`>= 10 GiB` free) |
| **`bespin`** | Mac Studio M5 Max (`36 GiB` unified) | Already live: `unanimis` (`:8023`), `kev-4b` (`:8019`), `Qwen3.5-9B` (`:8020`) | `mlx_lm.server` (`Qwen3.5-9B-MLX-4bit`) + `kev-serve` + `unanimis` MCP | **Shared Memory + Fast Mechanical Router (`router` profile)** | `16 GiB` / `30 GiB` *(no daemon changes needed)* |
| **`endor`** | M5 Max (`128 GiB` unified) | Local CLIs (`Claude`, `Codex`, `Gemini`) + PM client | Commercial frontier APIs / subscriptions | **Frontier Escalation + PM Operator Workstation** | N/A |

---

## 3. Ordered Execution Checklist

### Pre-flight
- [ ] Run `fleetq status` — confirm no conflicting GPU jobs on `tatooine`, `spark1`, `spark2`. (Do **not** release stale job `#20046`.)
- [ ] Verify `earlyoom` is active on `spark1` and `spark2`:
  ```bash
  ssh spark1 'systemctl is-active earlyoom && free -g'
  ssh spark2 'systemctl is-active earlyoom && free -g'
  ```
- [ ] Confirm `tatooine` binary and weights exist:
  ```bash
  ssh tatooine 'ls -lh /data/src/magneto/build/magneto-serve /data/models/magneto/nemochonk/NemoChonk-Nano-95B-A7B-Preview/consolidated.safetensors.index.json'
  ```
- [ ] Confirm `spark1` binary and weights exist:
  ```bash
  ssh spark1 'ls -lh /home/nvidia/code/stator/build/stator-serve /mnt/models/stator/muse-glimmer-1.5-30b-nvfp4.stator'
  ```

### Step A — `tatooine`: Deploy `NemoChonk-Nano-95B` Primary PM (`:8080`)
Existing production service is `~/.config/systemd/user/radiance.service` (drop-in `50-native.conf`, container name `radiance`, `Restart=always`). Keep its unit files intact for instant rollback.

1. Create `~/.local/opt/magneto/nemochonk-pm.sh` on `tatooine` (`chmod +x`):
   ```bash
   #!/usr/bin/env bash
   set -euo pipefail
   docker rm -f magneto-pm >/dev/null 2>&1 || true
   RENDER_GID="$(getent group render | cut -d: -f3)"
   VIDEO_GID="$(getent group video | cut -d: -f3)"
   exec docker run --rm --name magneto-pm \
       --device /dev/kfd --device /dev/dri \
       --group-add "${RENDER_GID}" --group-add "${VIDEO_GID}" \
       --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
       --network host \
       -e HIP_VISIBLE_DEVICES=0,1 \
       -e ROCR_VISIBLE_DEVICES=0,1 \
       -e ROCM_PATH=/opt/rocm \
       -v /data/src/magneto:/workspace:ro \
       -v /data/models/magneto:/models/magneto:ro \
       -v /data/models/intarsia:/models/intarsia:ro \
       -w /workspace \
       magneto-rocm-dev:rocm10.2.0 \
       /workspace/build/magneto-serve \
           --model /models/magneto/nemochonk/NemoChonk-Nano-95B-A7B-Preview \
           --tokenizer-dir /models/magneto/nemochonk/NemoChonk-Nano-95B-A7B-Preview \
           --tp 2 --kv-dtype fp8 --spec mtp --spec-k 3 \
           --host 0.0.0.0 --port 8080
   ```
2. Create `~/.config/systemd/user/magneto-pm.service` on `tatooine`:
   ```ini
   [Unit]
   Description=Magneto NemoChonk-Nano-95B Primary PM (TP=2, FP8 KV, MTP k=3) :8080
   After=network-online.target
   Wants=network-online.target

   [Service]
   Type=simple
   ExecStart=%h/.local/opt/magneto/nemochonk-pm.sh
   ExecStop=/usr/bin/docker stop -t 60 magneto-pm
   Restart=always
   RestartSec=15
   TimeoutStopSec=90

   [Install]
   WantedBy=default.target
   ```
3. Cut over under a `fleetq` exclusive dual-GPU slot:
   ```bash
   fleetq run --host tatooine-r9700,tatooine-r9700-2 --exclusive --takes-down radiance --expect 15 --label "deploy layout-a tatooine nemochonk-pm" -- bash -c '
     ssh tatooine "set -euo pipefail
       systemctl --user daemon-reload
       systemctl --user disable --now radiance.service
       systemctl --user enable --now magneto-pm.service
       for i in \$(seq 1 90); do
         curl -sf http://127.0.0.1:8080/v1/models && exit 0
         sleep 2
       done
       systemctl --user status magneto-pm.service --no-pager
       docker logs --tail 60 magneto-pm
       exit 1"
   '
   ```
4. Confirm `http://tatooine:8080/v1/models` returns `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`max_model_len: 65536`).

### Step B — `spark1`: Deploy `Muse-Glimmer-1.5-30B-NVFP4` Architect (`:8091`)
Memory check (measured 2026-12-19): `spark1-vllm` (`34 GiB`) + `stator-serve` Glimmer (`~22–26 GiB`, box went `83 -> 61 GiB` available) leaves **`~61 GiB` free**. Coexists safely beside `spark1-vllm` (`:8000`) until/unless you explicitly retire `spark1-vllm`.

1. Verify `stator-serve` has no stray process on `:8091`, and create systemd unit (user or system, matching `spark1` conventions — e.g. `~/.config/systemd/user/stator-glimmer.service` or `/etc/systemd/system/stator-glimmer.service`):
   ```ini
   [Unit]
   Description=Stator Muse-Glimmer-1.5-30B-NVFP4 Architect/Reviewer (DFlash k=15) :8091
   After=network-online.target

   [Service]
   Type=simple
   ExecStart=/home/nvidia/code/stator/build/stator-serve \
       --model /mnt/models/stator/muse-glimmer-1.5-30b-nvfp4.stator \
       --tokenizer-dir /mnt/models/stator/Muse-Glimmer-1.5-30B-NVFP4 \
       --spec dflash \
       --dflash-model /mnt/models/stator/Muse-Glimmer-1.5-30B-NVFP4-assistant \
       --dflash-prec nvfp4 --spec-k 15 --kv-budget-gb 4 --max-model-len 65536 \
       --host 0.0.0.0 --port 8091
   Restart=always
   RestartSec=15

   [Install]
   WantedBy=default.target
   ```
2. Start under `fleetq run --host spark1 --mem 30 --expect 15 --label "deploy layout-a spark1 glimmer"`.
3. Poll `free -g` during startup; abort immediately if available RAM drops below `10 GiB`.
4. Verify **both** `http://spark-4e77:8091/v1/models` (`muse-glimmer-1.5-30b`) and `http://spark-4e77:8000/v1/models` (`guidance`) respond HTTP 200.

*(Note: Once `flight/guidance/capcom` consumers no longer require `Qwen3.6` on `spark1:8000`, `spark1-vllm` can be retired in a separate step and Glimmer promoted to `:8000`, or paired with `spark2` at `TP=2` for `~2×` faster Glimmer decode if needed.)*

### Step C — `spark2`: Upgrade `:8000` to `Qwen4-35B-NVFP4` (`128K` ctx)
1. Under `fleetq run --host spark2 --exclusive --takes-down retro --expect 30 --label "deploy layout-a spark2 qwen4-128k"`:
   - Inspect existing `spark2` model directory and `~/missioncntrl-guidance-run.sh` (plus whether `Qwen4-35B-NVFP4` is staged locally as vLLM HF weights or `/mnt/models/stator/qwen4-35b-a3b-nvfp4-full.stator`).
   - Confirm `stator-serve` vs `vllm` launcher supports `--max-model-len 131072` within the `121 GiB` unified budget (`>= 10 GiB` free, `MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1` if any JIT compiles happen).
   - Swap `spark2` `:8000` from `Qwen3.6-35B-A3B-NVFP4` to `Qwen4-35B-NVFP4` (`128K` context) while preserving the old launcher for rollback.
   - Verify `http://spark-fa00:8000/v1/models` reports `max_model_len: 131072`.

### Step D — Update Fleet & Benchmark Registries
1. **`/opt/code/fleetq/deploy/fleet.toml`** (then run `/opt/code/fleetq/deploy/install.sh`):
   - Replace `radiance-rank0` / `radiance-rank1` with `magneto-pm-rank0` / `magneto-pm-rank1` (`roles = ["pm"]`, `url = "http://tatooine:8080/v1"`, `mem_gb = 30`).
   - Add `spark1-glimmer` (`roles = ["architect", "reviewer"]`, `url = "http://spark-4e77:8091/v1"`, `mem_gb = 26`).
   - Update `spark2-vllm` (or `spark2-stator`) note/model/mem_gb for `Qwen4-35B-NVFP4` (`128K`, `roles = ["retro", "coder"]`).
2. **`/opt/code/deepeval/targets.toml`**:
   - Add entries:
     - `[targets.tatooine-pm]`: `url = "http://tatooine:8080/v1"`, `model = "mistralai/NemoChonk-Nano-95B-A7B-Preview"`, `thinking = "default"`, `structured = "none"`, `max_tokens = 8192`.
     - `[targets.spark1-architect]`: `url = "http://spark-4e77:8091/v1"`, `model = "muse-glimmer-1.5-30b"`, `thinking = "default"`, `structured = "none"`, `max_tokens = 8192`.
     - `[targets.spark2-coder]`: `url = "http://spark-fa00:8000/v1"`, `model = "<served-id>"`, `thinking = "default"`, `structured = "none"`, `max_tokens = 8192`.
     - `[targets.bespin-router]`: `url = "http://bespin:8020/v1"`, `model = "mlx-community/Qwen3.5-9B-MLX-4bit"`, `thinking = "off"`, `structured = "none"`, `max_tokens = 2048`.

### Step E — PM Client Runtime Policy
Configure the PM/Coordinator agent client talking to `tatooine-pm` (`:8080`) with:
- **Thinking:** ON / `default` *(never `--thinking off` on `NemoChonk` or `Glimmer`)*.
- **Output budget:** `max_tokens >= 8192` *(4096 still truncated 9–10% of IFEval; 8192 drops it to 4–5%)*.
- **History hygiene:** strip prior-turn `reasoning_content` / `<think>...</think>` blocks from multi-turn message history to save KV cache and avoid context bloat.
- **Delegation routing table:**
  | Task Type | Delegate To | Profile |
  |---|---|---|
  | Planning, triage, conflict detection, cross-project status, agent handoffs | `tatooine-pm` (`NemoChonk-95B`) | `pm` |
  | Deep architecture review, second opinion, subtle bugs, hard PM escalation | `spark1-architect` (`Muse-Glimmer-1.5`) | `architect` |
  | Long-context (`64K–128K`) repo reads, routine coding / test tasks | `spark2-coder` (`Qwen4-35B-NVFP4`) | `coder` |
  | Mechanical classification, formatting, short summaries, status lookups | `bespin-router` (`Qwen3.5-9B`, `thinking=off`) | `router` |
  | Shared memory recall / capture | `bespin-unanimis` (`:8023`) | — |
  | Greenfield architecture, cross-repo security redesign, frontier judgment | Commercial CLIs (`Claude`, `Codex`, `Gemini`) on `endor` | — |

---

## 4. Verification Gates

All checks run from `/opt/code/deepeval`:
1. `uv run localeval targets` — `tatooine-pm`, `spark1-architect`, `spark2-coder`, `bespin-router` all reachable and `idle`.
2. `uv run localeval probe <target>` on all 4 endpoints — confirm `ok: true`, usage reported, no unexpected dropped params.
3. Role-aligned baseline checks (remember `--allow-exec` for `coder`/`architect`, and use `fleetq`):
   - `uv run localeval quality tatooine-pm --profile pm` *(confirm `0` errors, `<= 5%` truncation, no `DISTORTED` warnings, `pm_coordinator >= 13/14`)*.
   - `uv run localeval quality bespin-router --profile router` *(confirm `thinking_verified: true`, low TTFT, `fast_router.jsonl` pass rate)*.
   - `uv run localeval quality spark2-coder --profile coder --allow-exec` *(verify `Qwen4-35B-NVFP4` `128K` coding baseline)*.
4. Confirm `fleetq status` shows all services `up` and healthy with expected memory accounting.

---

## 5. Rollback Commands

- **`tatooine` (restore `radiance.service`):**
  ```bash
  ssh tatooine 'systemctl --user disable --now magneto-pm.service && systemctl --user enable --now radiance.service && curl -sf http://127.0.0.1:8080/v1/models'
  ```
- **`spark1` (remove Glimmer sidecar, leave `spark1-vllm` running):**
  ```bash
  ssh spark1 'systemctl --user disable --now stator-glimmer.service'
  ```
- **`spark2` (restore `Qwen3.6` `128K` launcher):**
  Re-run the preserved `spark2:~/missioncntrl-guidance-run.sh` backup and verify `http://spark-fa00:8000/v1/models`.
