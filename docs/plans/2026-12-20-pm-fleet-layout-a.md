# Layout A — Clean-Cutover Local PM Fleet Runbook

**Date:** 2026-12-20  
**Status:** Complete, zero-ambiguity cutover runbook (replaces all legacy `fleetq` roles)  
**Decision Basis:** 3-way apples-to-apples `localeval quality --profile pm` evaluation (`unanimis` synthesis `b5623d88-335a-48f6-b402-7a509ba37d0d`)

> [!IMPORTANT]
> This runbook cleanly **retires and replaces** every legacy Mission Control / Radiance `fleetq` role (`radiance`, `flight`, `guidance`, `capcom`, `retro`) with the new PM fleet roles (`pm`, `architect`/`reviewer`, `coder`, `router`, `unanimis`), and updates every downstream script, hook, registry, and standing rule file so nothing breaks after cutover.
>
> Execute all live host changes inside `fleetq` slots, watch `free -g` on DGX Sparks (`>= 10 GiB` available), preserve rollback units/containers before disabling, and **never** release stale `fleetq` job `#20046`.

---

## 1. Role Migration Map (Old → New, Full Clean Replacement)

| Legacy Service & Role(s) | Host / Pool | Action | New Service & Role(s) | Port | Model / Engine / Context | Est. Mem |
|---|---|---|---|---:|---|---:|
| `radiance-rank0`, `radiance-rank1` (`radiance`) | `tatooine-r9700`, `tatooine-r9700-2` | **Replace** (`systemctl --user disable --now radiance.service`; unit kept for rollback) | `tatooine-pm-rank0`, `tatooine-pm-rank1` (`pm`) | `:8080` | **`NemoChonk-Nano-95B`** (`magneto-serve`, TP=2, FP8 KV, MTP `k=3`, `64K`) | `30 GiB` × 2 |
| `spark1-vllm` (`flight`, `guidance`, `capcom`; Docker `missioncntrl-guidance`) | `spark1` (`192.168.1.95`, `spark-4e77`) | **Replace** (`docker stop missioncntrl-guidance`; container kept for rollback) | `spark1-architect` (`architect`, `reviewer`) | `:8000` | **`Muse-Glimmer-1.5-30B-NVFP4`** (`stator-serve`, DFlash `k=15`, `--kv-budget-gb 8`, `64K`) | `~30 GiB` *(leaves ~85 GiB free)* |
| `spark2-vllm` (`retro`; Docker `missioncntrl-guidance`) | `spark2` (`192.168.1.48`, `spark-fa00`) | **Replace** (`docker stop missioncntrl-guidance`; container kept for rollback) | `spark2-coder` (`coder`) | `:8000` | **`Qwen4-35B-NVFP4`** (`stator-serve`, `--spec mtp`, `--kv-budget-gb 8`, `128K`) | `~56 GiB` *(leaves ~60 GiB free)* |
| `bespin-unanimis` (`unanimis`), `bespin-kev`, `bespin-summarizer` | `bespin` | **Keep live**; add `roles = ["router"]` to `bespin-summarizer` | Same + `router` role on `bespin-summarizer` | `:8023` / `:8019` / `:8020` | `unanimis` + `kev-4b` + `Qwen3.5-9B-MLX-4bit` (`thinking=off`) | `16 GiB` total |
| `endor-kev`, `endor-tensorfold` | `endor` | **Keep untouched** | Same + commercial CLIs (`Claude`, `Codex`, `Gemini`) | loopback | Frontier escalation + PM client | `50 GiB` |

---

## 2. Verified Evidence (`--profile pm`, 2026-12-19)

Identical config (`profiles.toml`): `thinking=default`, `structured=none`, `max_tokens=8192`, `pin_gsm8k=true`, `ifeval:100`, `bbh:2` (54), `mmlu:2` (114), `gsm8k:100`, `datasets/pm_coordinator.jsonl` (14), `judge=none`. `0` errors and `0` comparability warnings across all 3 pairs.

| Model (host / engine) | IFEval (100) | BBH (54) | MMLU (114) | GSM8K flex / bare (100) | 4-Bench Mean | `pm_coordinator` (14) | Incidental Decode | Bench Wall | `localeval` Run / `unanimis` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Muse-Glimmer-1.5-30B-NVFP4** (`spark1` 1×, `stator-serve` DFlash `k=15`) | **0.940** (4t) | **0.963** (0t) | **0.947** (0t) | **0.990 / 0.990** (0t) | **0.960** | 0.929 (13/14, 0t) | 39.4 tok/s | 7,896.7s (~131.6m) | `20261219-222709-adhoc-pm-muse-glimmer-1.5` (`7843d4ed`) |
| **NemoChonk-Nano-95B** (`tatooine` TP=2, `magneto-serve` FP8 KV, MTP `k=3`) | 0.920 (5t) | **0.963** (0t) | 0.921 (2t) | **0.990 / 0.990** (0t) | 0.949 | 0.929 (13/14, 0t) | 198.2 tok/s | 1,475.8s (~24.6m) | `20261219-224429-adhoc-pm-nemochonk-95b-tp2` (`7d8ef138`) |
| **Qwen4-35B FITQ v1.0.3** (`tatooine` TP=2, `magneto-serve` DFlash2-t6) | 0.870 (5t) | 0.944 (0t) | 0.825 (0t) | 0.980 / 0.860 (0t) | 0.905 | 0.929 (13/14, 0t) | **291.9 tok/s** | **998.2s (~16.6m)** | `20261219-222647-adhoc-pm-qwen4-fitq-v103-tp2` (`9d3fc3ea`) |

- `Muse-Glimmer-1.5` and `NemoChonk-95B` are **statistically tied** on every PM benchmark (all deltas inside `2·SE`); `NemoChonk-95B` on `tatooine TP=2` is **5.3× faster wall-clock**.
- Both significantly beat `Qwen4 FITQ v1.0.3` on `MMLU` (`+0.123` / `+0.096`) and `GSM8K bare_number` (`+0.130`).
- Prior speed benchmarks:
  - `NemoChonk-95B` (`tatooine TP=2`): `c=1 185.0 / 158.0 / 149.3 / 146.5`, `c=4/16 213.5 / 232.7`, PF `4,610 / 4,650 / 4,456`, BB `187.5` (`82.1 ms p99`, `84 ms TTFT`), HumanEval `0.960` (`n=100`).
  - `Muse-Glimmer-1.5` (`spark1 1×` / `TP=2`): `1× c=1 85.8 / 29.6 / 18.4 / 17.4`, PF `845 / 1,013 / 996`; `TP=2 c=1 168.7 / 59.5 / 36.4 / 30.6` (`32K: 26.9`), PF `2,892 / 3,278 / 3,641`, HumanEval `1.000` (`n=25`).

*(Note: Layout B alternative swaps `tatooine` to `Qwen4 FITQ v1.0.3` for `312.1 tok/s` BetterBench / `585.7 tok/s` `c=16` coding workers and promotes `Muse-Glimmer-1.5` on `spark1` to Primary PM.)*

---

## 3. Verified Environment Facts & Gotchas Prevented Upfront

Every item below was verified live on `2026-12-20`:

- **SSH targets:** `tatooine` (`josef@tatooine.kuepker.haus`), `spark1` (`nvidia@192.168.1.95`, alias `spark-4e77`), `spark2` (`nvidia@192.168.1.48`, alias `spark-fa00`), `fleetq` server (`root@192.168.1.245`, Proxmox LXC 123).
- **`Linger=yes` is enabled on all 3 hosts** (`josef` on `tatooine`, `nvidia` on `spark1` and `spark2`). User units under `~/.config/systemd/user/` persist across SSH disconnects and reboots with **no `sudo` needed** during `fleetq` swaps.
- **`/mnt/models` on `spark1` and `spark2` is shared NFSv4.2 (`10.100.152.9:/mnt/models`, autofs).** Both `stator-serve` units MUST declare `After=network-online.target remote-fs.target` and `RequiresMountsFor=/mnt/models`. Pre-flight checks `timeout 5 ls /mnt/models/stator` so an NFS stall fails fast instead of hanging.
- **`earlyoom` is `active` on both `spark1` and `spark2`.** Still enforce `>= 10 GiB` free RAM (`free -g`) during every model launch.
- **`missioncntrl-guidance` Docker containers** on both `spark1` and `spark2` run with `--restart unless-stopped`. Running `docker stop missioncntrl-guidance` stops them permanently across reboots while keeping instant 1-command rollback (`docker start missioncntrl-guidance`).
- **Mission Control (VM111) leases:** Verify `fleetq status` has no active `missioncntrl` lease before stopping `spark1`/`spark2` `missioncntrl-guidance`.
- **`fleetq` roster-only deploy rule (`fleetq/deploy/LOCAL.md`):** **DO NOT run `fleetq/deploy/install.sh`** for a roster-only change — it overwrites `/opt/fleetq/fleetq` with whatever is in the local checkout's `src/fleetq`. Use the exact `scp` + `--check` + `systemctl restart fleetq` sequence in Phase 4.

---

## 4. Phase 0 — Pre-flight Checks

```bash
# 1. Check queue & confirm NO active missioncntrl leases (never release stale #20046)
fleetq status

# 2. Verify Sparks (earlyoom, RAM, binary, NFS mount responsive)
ssh -o BatchMode=yes spark1 'systemctl is-active earlyoom && free -g && ls -lh /home/nvidia/code/stator/build/stator-serve && timeout 5 ls -d /mnt/models/stator/muse-glimmer-1.5-30b-nvfp4.stator /mnt/models/stator/Muse-Glimmer-1.5-30B-NVFP4 /mnt/models/stator/Muse-Glimmer-1.5-30B-NVFP4-assistant'
ssh -o BatchMode=yes spark2 'systemctl is-active earlyoom && free -g && ls -lh /home/nvidia/code/stator/build/stator-serve && timeout 5 ls -d /mnt/models/stator/qwen4-35b-a3b-nvfp4-full.stator /mnt/models/stator/Qwen4-35B-A3B-FP8'

# 3. Verify tatooine binary & NemoChonk shards
ssh -o BatchMode=yes tatooine 'ls -lh /data/src/magneto/build/magneto-serve /data/models/magneto/nemochonk/NemoChonk-Nano-95B-A7B-Preview/consolidated.safetensors.index.json'

# 4. Back up current fleet.toml BEFORE editing in Phase 4
cp /opt/code/fleetq/deploy/fleet.toml /opt/code/fleetq/deploy/fleet.toml.pre-layout-a
```

> **Note:** On `spark2`, if `timeout 5 ls` shows the NFS autofs mount needs a nudge or stalls, fix NFS before proceeding to Phase 3.

---

## 5. Phase 1 — `tatooine`: Replace `radiance` with `NemoChonk-Nano-95B` Primary PM (`:8080`)

1. Install launcher & user unit (keeps `radiance.service` and `50-native.conf` untouched for rollback):
   ```bash
   ssh -o BatchMode=yes tatooine 'mkdir -p ~/.local/opt/magneto ~/.config/systemd/user'

   ssh -o BatchMode=yes tatooine 'cat > ~/.local/opt/magneto/nemochonk-pm.sh <<'\''EOF'\''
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
   EOF
   chmod +x ~/.local/opt/magneto/nemochonk-pm.sh

   cat > ~/.config/systemd/user/magneto-pm.service <<'\''EOF'\''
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
   EOF'
   ```
2. Cut over under a `fleetq` exclusive dual-GPU slot (note: still uses `--takes-down radiance` because the old roster is active until Phase 4):
   ```bash
   fleetq run --host tatooine-r9700,tatooine-r9700-2 --exclusive --takes-down radiance --expect 15 --label "layout-a cutover tatooine magneto-pm" -- ssh -o BatchMode=yes tatooine 'set -euo pipefail
     systemctl --user daemon-reload
     systemctl --user disable --now radiance.service
     systemctl --user enable --now magneto-pm.service
     for i in $(seq 1 90); do
       curl -sf http://127.0.0.1:8080/v1/models && exit 0
       sleep 2
     done
     systemctl --user status magneto-pm.service --no-pager
     docker logs --tail 60 magneto-pm
     exit 1'
   ```
3. Smoke-check from `endor`:
   ```bash
   curl -sf http://tatooine:8080/v1/models
   ```
   Confirm `id` is `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `max_model_len` is `65536`.

---

## 6. Phase 2 — `spark1`: Replace `spark1-vllm` (`flight/guidance/capcom`) with `Muse-Glimmer-1.5` Architect (`:8000`)

1. Install user unit (NFS-safe via `RequiresMountsFor=/mnt/models`; frees `34 GiB` by stopping `missioncntrl-guidance`):
   ```bash
   ssh -o BatchMode=yes spark1 'mkdir -p ~/.config/systemd/user
   cat > ~/.config/systemd/user/spark1-architect.service <<'\''EOF'\''
   [Unit]
   Description=Stator Muse-Glimmer-1.5-30B-NVFP4 Architect/Reviewer (DFlash k=15, 64K) :8000
   After=network-online.target remote-fs.target
   RequiresMountsFor=/mnt/models

   [Service]
   Type=simple
   ExecStart=/home/nvidia/code/stator/build/stator-serve \
       --model /mnt/models/stator/muse-glimmer-1.5-30b-nvfp4.stator \
       --tokenizer-dir /mnt/models/stator/Muse-Glimmer-1.5-30B-NVFP4 \
       --spec dflash \
       --dflash-model /mnt/models/stator/Muse-Glimmer-1.5-30B-NVFP4-assistant \
       --dflash-prec nvfp4 --spec-k 15 --kv-budget-gb 8 --max-model-len 65536 \
       --host 0.0.0.0 --port 8000
   Restart=always
   RestartSec=15

   [Install]
   WantedBy=default.target
   EOF'
   ```
2. Cut over under `fleetq` (`--takes-down flight,guidance,capcom` because the old roster is active until Phase 4), polling `free -g` (`>= 10 GiB` free):
   ```bash
   fleetq run --host spark1 --exclusive --takes-down flight,guidance,capcom --expect 15 --label "layout-a cutover spark1 architect" -- ssh -o BatchMode=yes spark1 'set -euo pipefail
     docker stop missioncntrl-guidance
     systemctl --user daemon-reload
     systemctl --user enable --now spark1-architect.service
     for i in $(seq 1 90); do
       AVAIL=$(free -g | awk "/^Mem:/ {print \$7}")
       if [ "$AVAIL" -lt 10 ]; then
         echo "OOM GUARD: spark1 available RAM=${AVAIL} GiB < 10 GiB" >&2
         systemctl --user stop spark1-architect.service
         exit 1
       fi
       if curl -sf http://127.0.0.1:8000/v1/models; then
         echo ""; free -g; exit 0
       fi
       sleep 2
     done
     systemctl --user status spark1-architect.service --no-pager
     journalctl --user -u spark1-architect.service -n 60 --no-pager
     exit 1'
   ```
3. Record exact used GiB (`121 - available` from `free -g`) to put in `spark1-architect`'s `mem_gb` in Phase 4 (expect `~28–32 GiB`).
4. Confirm from `endor`: `curl -sf http://spark-4e77:8000/v1/models`.

---

## 7. Phase 3 — `spark2`: Replace `spark2-vllm` (`retro`) with `Qwen4-35B-NVFP4` `128K` Coder (`:8000`)

1. Install user unit (`--max-model-len 131072`, `--kv-budget-gb 8`, NFS-safe):
   ```bash
   ssh -o BatchMode=yes spark2 'mkdir -p ~/.config/systemd/user
   cat > ~/.config/systemd/user/spark2-coder.service <<'\''EOF'\''
   [Unit]
   Description=Stator Qwen4-35B-A3B-NVFP4 Coder (MTP, 128K) :8000
   After=network-online.target remote-fs.target
   RequiresMountsFor=/mnt/models

   [Service]
   Type=simple
   ExecStart=/home/nvidia/code/stator/build/stator-serve \
       --model /mnt/models/stator/qwen4-35b-a3b-nvfp4-full.stator \
       --tokenizer-dir /mnt/models/stator/Qwen4-35B-A3B-FP8 \
       --spec mtp --kv-budget-gb 8 --max-model-len 131072 \
       --host 0.0.0.0 --port 8000
   Restart=always
   RestartSec=15

   [Install]
   WantedBy=default.target
   EOF'
   ```
2. Cut over under `fleetq` (`--takes-down retro`), polling `free -g` (`>= 10 GiB` free):
   ```bash
   fleetq run --host spark2 --exclusive --takes-down retro --expect 15 --label "layout-a cutover spark2 coder" -- ssh -o BatchMode=yes spark2 'set -euo pipefail
     docker stop missioncntrl-guidance
     systemctl --user daemon-reload
     systemctl --user enable --now spark2-coder.service
     for i in $(seq 1 90); do
       AVAIL=$(free -g | awk "/^Mem:/ {print \$7}")
       if [ "$AVAIL" -lt 10 ]; then
         echo "OOM GUARD: spark2 available RAM=${AVAIL} GiB < 10 GiB" >&2
         systemctl --user stop spark2-coder.service
         exit 1
       fi
       if curl -sf http://127.0.0.1:8000/v1/models; then
         echo ""; free -g; exit 0
       fi
       sleep 2
     done
     systemctl --user status spark2-coder.service --no-pager
     journalctl --user -u spark2-coder.service -n 60 --no-pager
     exit 1'
   ```
3. Record exact used GiB (`121 - available` from `free -g`) to put in `spark2-coder`'s `mem_gb` in Phase 4 (expect `~54–58 GiB`).
4. Confirm from `endor`: `curl -sf http://spark-fa00:8000/v1/models` returns `max_model_len: 131072`.

---

## 8. Phase 4 — Deploy Clean `fleetq` Roster (Removes All Legacy Roles)

1. Update `/opt/code/fleetq/deploy/fleet.toml`:
   - Update `tatooine-r9700-2` host note (`radiance's rank 1` → `magneto-pm's TP=2 rank 1; --takes-down pm frees both cards`).
   - **Delete** `spark1-vllm`, `spark2-vllm`, `radiance-rank0`, `radiance-rank1`.
   - **Add** these exact `[[service]]` blocks (adjust `mem_gb` on `spark1-architect` / `spark2-coder` to the measured values from Phases 2–3):
     ```toml
     [[service]]
     name = "spark1-architect"
     host = "spark1"
     url = "http://spark-4e77:8000/v1"
     models = ["muse-glimmer-1.5-30b"]
     roles = ["architect", "reviewer"]
     capabilities = ["text"]
     mem_gb = 30            # update to measured (121 - free -g) after Phase 2
     note = "Muse-Glimmer-1.5-30B-NVFP4, stator-serve + DFlash k=15, 64K ctx. systemd --user spark1-architect.service. Replaced spark1-vllm (flight/guidance/capcom) on 2026-12-20."

     [[service]]
     name = "spark2-coder"
     host = "spark2"
     url = "http://spark-fa00:8000/v1"
     models = ["qwen4-35b-a3b"]
     roles = ["coder"]
     capabilities = ["text"]
     mem_gb = 56            # update to measured (121 - free -g) after Phase 3
     note = "Qwen4-35B-A3B-NVFP4, stator-serve + MTP, 128K ctx. systemd --user spark2-coder.service. Replaced spark2-vllm (retro) on 2026-12-20."

     [[service]]
     name = "tatooine-pm-rank0"
     host = "tatooine-r9700"
     kind = "standing"
     url = "http://tatooine:8080/v1"
     models = ["mistralai/NemoChonk-Nano-95B-A7B-Preview"]
     roles = ["pm"]
     capabilities = ["text"]
     mem_gb = 30
     note = "magneto-pm.service (systemd --user on tatooine): NemoChonk-Nano-95B TP=2, FP8 KV, MTP k=3, 64K ctx, rank 0 on first R9700. Replaced radiance on 2026-12-20. Other R9700 work takes it down: --takes-down pm"

     [[service]]
     name = "tatooine-pm-rank1"
     host = "tatooine-r9700-2"
     kind = "standing"
     url = "http://tatooine:8080/v1"
     models = ["mistralai/NemoChonk-Nano-95B-A7B-Preview"]
     roles = ["pm"]
     capabilities = ["text"]
     mem_gb = 30
     note = "magneto-pm's TP=2 rank 1 on second R9700 (same server and URL as rank0); --takes-down pm frees both cards"
     ```
   - On `bespin-summarizer`, add `roles = ["router"]`.
2. **Roster-only deploy** to `root@192.168.1.245` (does **NOT** overwrite server Python code):
   ```bash
   scp -q /opt/code/fleetq/deploy/fleet.toml root@192.168.1.245:/etc/fleetq/fleet.toml
   ssh -o BatchMode=yes root@192.168.1.245 'set -euo pipefail
     chown root:fleetq /etc/fleetq/fleet.toml && chmod 640 /etc/fleetq/fleet.toml
     PYTHONPATH=/opt/fleetq python3 -m fleetq.server --config /etc/fleetq/fleet.toml --check
     systemctl restart fleetq
     sleep 2
     systemctl is-active fleetq'
   ```
3. Run `fleetq status` — confirm `tatooine-pm-rank0/1` (`pm`), `spark1-architect` (`architect, reviewer`), `spark2-coder` (`coder`), `bespin-summarizer` (`router`), and `bespin-unanimis` (`unanimis`) all show **`up`**, and NO legacy roles remain.

---

## 9. Phase 5 — Update Every Downstream Script, Hook, Registry & Agent Rule

Every single caller found by repo-wide grep on `2026-12-20`:

1. **`/opt/code/magneto/scripts/tatooine_gpu_run.sh`** (lines 3, 84–119, 151):
   - Parameterize `PROD_SERVICE="${MAGNETO_PROD_SERVICE:-magneto-pm}"` and `PROD_ROLE="${MAGNETO_PROD_ROLE:-pm}"`.
   - Replace `systemctl --user is-active/stop/start radiance` with `${PROD_SERVICE}` and `--takes-down radiance` with `--takes-down "${PROD_ROLE}"`.
   - Verify with `bash -n /opt/code/magneto/scripts/tatooine_gpu_run.sh`.
2. **`/Users/josef/.claude/hooks/fleetq-guard.py`** (line 114):
   - Update `card_a()` regex so Claude Code continues enforcing `fleetq` slots on `tatooine` card A:
     ```python
     if re.search(r'(?<![\w./-])(?:radiance|magneto-pm|nemochonk-pm)(?![\w-])|\b0?3:00\.0\b', cmd):
     ```
   - Verify with `python3 -m py_compile /Users/josef/.claude/hooks/fleetq-guard.py`.
3. **`/opt/code/deepeval/targets.toml`**:
   - Change `[defaults] judge = "spark-capcom"` → `judge = "spark1-architect"`.
   - Add:
     ```toml
     [targets.tatooine-pm]
     url = "http://tatooine:8080/v1"
     model = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
     host = "tatooine"
     engine = "magneto-serve"
     thinking = "default"
     structured = "none"
     max_tokens = 8192
     notes = "NemoChonk-Nano-95B TP=2, FP8 KV, MTP k=3, 64K ctx; Layout A Primary PM/Coordinator"

     [targets.spark1-architect]
     url = "http://spark-4e77:8000/v1"
     model = "muse-glimmer-1.5-30b"
     host = "spark-4e77"
     engine = "stator-serve"
     thinking = "default"
     structured = "none"
     max_tokens = 8192
     bandwidth_gbs = 221
     notes = "Muse-Glimmer-1.5-30B-NVFP4 + DFlash k=15, 64K ctx; Layout A Deep Architect / Reviewer / Default Judge"

     [targets.spark2-coder]
     url = "http://spark-fa00:8000/v1"
     model = "qwen4-35b-a3b"   # confirm exact id from curl http://spark-fa00:8000/v1/models
     host = "spark-fa00"
     engine = "stator-serve"
     thinking = "default"
     structured = "none"
     max_tokens = 8192
     bandwidth_gbs = 221
     notes = "Qwen4-35B-A3B-NVFP4 + MTP, 128K ctx; Layout A Long-Context & Coding Worker"

     [targets.bespin-router]
     url = "http://bespin:8020/v1"
     model = "mlx-community/Qwen3.5-9B-MLX-4bit"
     host = "bespin"
     engine = "mlx_lm.server"
     thinking = "off"
     structured = "none"
     max_tokens = 2048
     notes = "Qwen3.5-9B 4-bit on bespin; Layout A Fast Mechanical Router / Summarizer"
     ```
   - Remove retired entries `spark-guidance`, `spark-capcom`, `spark2-capcom` (and `tatooine-eecom` if present).
4. **`/opt/code/deepeval/skills/local-model-bench/SKILL.md`**:
   - Replace `--takes-down retro` → `--takes-down coder` and default judge `spark-capcom` → `spark1-architect`.
   - Run `bash /opt/code/deepeval/scripts/install-skill.sh` to sync `~/.claude/skills`, `~/.agents/skills`, and `~/.gemini/config/plugins/agent-sync/skills`.
5. **Standing agent docs (update references to match the new roles):**
   - `/opt/code/magneto/AGENTS.md` §4 (`radiance` → `magneto-pm`, `--takes-down pm`).
   - `/opt/code/stator/AGENTS.md` line 49 (`spark1-vllm` / `spark2-vllm` → `spark1-architect` / `spark2-coder`).
   - `/opt/code/fleetq/deploy/LOCAL.md` (`radiance` section → `magneto-pm` / `--takes-down pm`).
   - `/Users/josef/.gemini/config/plugins/agent-sync/rules/AGENTS.md` (role list `flight, guidance, capcom, retro, ...` → `pm, architect, coder, router, unanimis`).

---

## 10. Phase 6 — PM Client Runtime Policy

Configure the PM/Coordinator client pointing at `tatooine-pm` (`http://tatooine:8080/v1`):
- **Thinking:** `default` (ON) — never send `--thinking off` to `NemoChonk-95B` or `Muse-Glimmer-1.5`.
- **Output cap:** `max_tokens >= 8192` (`4096` clips 9–10% of IFEval; `8192` drops it to 4–5%).
- **History hygiene:** strip prior-turn `reasoning_content` / `<think>...</think>` blocks from multi-turn message history to save KV cache.
- **Delegation routing table:**
  | Task Type | Target | `localeval` Profile |
  |---|---|---|
  | Planning, triage, conflict detection, cross-project coordination, handoffs | `tatooine-pm` (`NemoChonk-95B`) | `pm` |
  | Deep architecture review, second opinion, hard bugs, PM escalation | `spark1-architect` (`Muse-Glimmer-1.5`) | `architect` |
  | Long-context (`64K–128K`) repo reads, routine coding / test tasks | `spark2-coder` (`Qwen4-35B-NVFP4`) | `coder` |
  | Mechanical routing, classification, formatting, short summaries, lookups | `bespin-router` (`Qwen3.5-9B`, `thinking=off`) | `router` |
  | Shared memory recall / capture | `bespin-unanimis` (`:8023`) | — |
  | Greenfield architecture, cross-repo security redesign, frontier judgment | Commercial CLIs (`Claude`, `Codex`, `Gemini`) on `endor` | — |

---

## 11. Phase 7 — Verification Gates

Run from `/opt/code/deepeval`:
- [ ] `fleetq status` — all 5 roles (`pm`, `architect`/`reviewer`, `coder`, `router`, `unanimis`) show `up`, **zero** legacy roles remain, collector free memory matches `fleet.toml`.
- [ ] `uv run localeval targets` — `tatooine-pm`, `spark1-architect`, `spark2-coder`, `bespin-router` all `idle` and reachable.
- [ ] `uv run localeval probe <target>` on all 4 endpoints (`ok: true`, usage reported, no unexpected dropped params).
- [ ] `uv run localeval quality bespin-router --profile router` — verify `thinking_verified: true`, `0` errors, no `DISTORTED` warnings.
- [ ] `uv run localeval quality spark2-coder --profile coder --allow-exec` — establish `Qwen4-35B-NVFP4` `128K` coding baseline (`0` errors, `<= 5%` truncation).
- [ ] Optional spot check: `uv run localeval quality tatooine-pm --profile smoke` (sanity check after systemd cutover; full `--profile pm` already measured as `20261219-224429-adhoc-pm-nemochonk-95b-tp2`).
- [ ] Verify `/opt/code/magneto/scripts/tatooine_gpu_run.sh` works with `--takes-down pm` and restores `magneto-pm.service` on exit (e.g. quick `ctest -L cpu` / `bash -n` or short 1-test GPU check).
- [ ] Verify `bash /opt/code/deepeval/scripts/install-skill.sh` succeeded and all 3 `local-model-bench/SKILL.md` copies match.

---

## 12. Phase 8 — Instant Rollback Runbook

- **`fleetq` roster:**
  ```bash
  cp /opt/code/fleetq/deploy/fleet.toml.pre-layout-a /opt/code/fleetq/deploy/fleet.toml
  scp -q /opt/code/fleetq/deploy/fleet.toml root@192.168.1.245:/etc/fleetq/fleet.toml
  ssh root@192.168.1.245 'chown root:fleetq /etc/fleetq/fleet.toml && chmod 640 /etc/fleetq/fleet.toml && PYTHONPATH=/opt/fleetq python3 -m fleetq.server --config /etc/fleetq/fleet.toml --check && systemctl restart fleetq'
  ```
- **`tatooine` (restore `radiance.service`):**
  ```bash
  ssh tatooine 'systemctl --user disable --now magneto-pm.service && systemctl --user enable --now radiance.service && for i in $(seq 1 60); do curl -sf http://127.0.0.1:8080/v1/models && exit 0; sleep 2; done; exit 1'
  ```
- **`spark1` (restore `missioncntrl-guidance`):**
  ```bash
  ssh spark1 'systemctl --user disable --now spark1-architect.service && docker start missioncntrl-guidance && for i in $(seq 1 60); do curl -sf http://100.120.88.104:8000/v1/models && exit 0; sleep 2; done; exit 1'
  ```
- **`spark2` (restore `missioncntrl-guidance`):**
  ```bash
  ssh spark2 'systemctl --user disable --now spark2-coder.service && docker start missioncntrl-guidance && for i in $(seq 1 60); do curl -sf http://100.96.95.89:8000/v1/models && exit 0; sleep 2; done; exit 1'
  ```
