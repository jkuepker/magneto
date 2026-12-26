#!/usr/bin/env bash
# scripts/tatooine_gpu_run.sh — Run a GPU command inside `magneto-rocm-dev:rocm10.2.0` on tatooine under a
# `fleetq --takes-down pm` slot with mandatory EXIT-trap restoration of `magneto-pm` (:8080/v1/models).
#   Single-GPU (default): HIP_VISIBLE_DEVICES=0,   fleetq --host tatooine-r9700
#   Dual-GPU (--dual-gpu): HIP_VISIBLE_DEVICES=0,1, ROCR_VISIBLE_DEVICES=0,1,
#                          fleetq --host tatooine-r9700,tatooine-r9700-2  (EP=2 / DP=2 runs)
# Compatible with macOS bash 3.2+ and Linux bash 5.x.
#
# Usage:
#   scripts/tatooine_gpu_run.sh [--dual-gpu] [--expect MIN] [--label TEXT] [--net-host] [--in-slot] -- <cmd...>
#
# Examples:
#   scripts/tatooine_gpu_run.sh --expect 10 --label "magneto G0 ctest" -- \
#       ctest --test-dir /workspace/build --output-on-failure -L gpu
#   scripts/tatooine_gpu_run.sh --dual-gpu --net-host --expect 30 --label "magneto qwen4 ep2" -- \
#       /workspace/build/magneto-serve --model /models/magneto/qwen4/Qwen4-35B-A3B-FP8 --ep 2

set -euo pipefail

REMOTE_HOST="${MAGNETO_REMOTE_HOST:-tatooine}"
FLEETQ_HOST_1X="${MAGNETO_FLEETQ_HOST:-tatooine-r9700}"
FLEETQ_HOST_2X="${MAGNETO_FLEETQ_HOST_2X:-tatooine-r9700,tatooine-r9700-2}"
REMOTE_DIR="${MAGNETO_REMOTE_DIR:-/data/src/magneto}"
MODELS_MAGNETO="${MAGNETO_MODELS_DIR:-/data/models/magneto}"
MODELS_INTARSIA="${INTARSIA_MODELS_DIR:-/data/models/intarsia}"
DOCKER_IMAGE="${MAGNETO_DOCKER_IMAGE:-magneto-rocm-dev:rocm10.2.0}"
PROD_SERVICE="${MAGNETO_PROD_SERVICE:-magneto-pm}"
PROD_ROLE="${MAGNETO_PROD_ROLE:-pm}"

EXPECT_MIN=15
LABEL="magneto gpu run"
NET_HOST=0
IN_SLOT=0
DUAL_GPU=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dual-gpu) DUAL_GPU=1; shift ;;
        --expect)   EXPECT_MIN="$2"; shift 2 ;;
        --label)    LABEL="$2"; shift 2 ;;
        --net-host) NET_HOST=1; shift ;;
        --in-slot)  IN_SLOT=1; shift ;;
        --)         shift; break ;;
        -h|--help)
            sed -n '2,16p' "$0"
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "Error: missing container command. Pass: -- <command...>" >&2
    exit 2
fi

# Device topology (resolved locally, expanded into the remote script below).
if [[ "${DUAL_GPU}" -eq 1 ]]; then
    FLEETQ_HOST="${FLEETQ_HOST_2X}"
    GPU_VISIBLE="0,1"
else
    FLEETQ_HOST="${FLEETQ_HOST_1X}"
    GPU_VISIBLE="0"
fi

# Safely quote caller command (portable across macOS bash 3.2 and Linux bash 5.x).
CONTAINER_CMD=""
for arg in "$@"; do
    if [[ -n "${CONTAINER_CMD}" ]]; then
        CONTAINER_CMD+=" "
    fi
    CONTAINER_CMD+="$(printf '%q' "${arg}")"
done
CONTAINER_CMD_QUOTED="$(printf '%q' "${CONTAINER_CMD}")"

DOCKER_NET_FLAG=""
if [[ "${NET_HOST}" -eq 1 ]]; then
    DOCKER_NET_FLAG="--network host"
fi

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail

PROD_WAS_ACTIVE=0
if systemctl --user is-active --quiet "${PROD_SERVICE}"; then
    PROD_WAS_ACTIVE=1
fi

restore_prod_service() {
    local rc=\$?
    echo "[magneto-gpu] EXIT trap (rc=\${rc}): ensuring ${PROD_SERVICE} is restored..." >&2
    systemctl --user start "${PROD_SERVICE}" || true
    local healthy=0
    for _ in \$(seq 1 90); do
        if curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
            healthy=1
            break
        fi
        sleep 2
    done
    if [[ "\${healthy}" -eq 1 ]]; then
        echo "[magneto-gpu] ${PROD_SERVICE} is UP and healthy (:8080/v1/models)." >&2
    else
        echo "[magneto-gpu] ERROR: ${PROD_SERVICE} failed :8080/v1/models health check within 180s!" >&2
    fi
    exit "\${rc}"
}
trap restore_prod_service EXIT

if [[ "\${PROD_WAS_ACTIVE}" -eq 1 ]]; then
    echo "[magneto-gpu] Stopping ${PROD_SERVICE} for exclusive GPU run..." >&2
    systemctl --user stop "${PROD_SERVICE}"
    for _ in \$(seq 1 30); do
        if ! systemctl --user is-active --quiet "${PROD_SERVICE}"; then
            break
        fi
        sleep 1
    done
fi

RENDER_GID="\$(getent group render | cut -d: -f3)"
VIDEO_GID="\$(getent group video | cut -d: -f3)"

EXTRA_MOUNT=""
if [[ -d /mnt/models ]]; then
    EXTRA_MOUNT="-v /mnt/models:/mnt/models:ro"
fi

echo "[magneto-gpu] Launching container (HIP_VISIBLE_DEVICES=${GPU_VISIBLE})..." >&2
docker run --rm \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add "\${RENDER_GID}" \
    --group-add "\${VIDEO_GID}" \
    --ipc=host \
    --security-opt seccomp=unconfined \
    --ulimit memlock=-1 \
    ${DOCKER_NET_FLAG} \
    -e HIP_VISIBLE_DEVICES=${GPU_VISIBLE} \
    -e ROCR_VISIBLE_DEVICES=${GPU_VISIBLE} \
    -e ROCM_PATH=/opt/rocm \
    -v "${REMOTE_DIR}:/workspace" \
    -v "${MODELS_MAGNETO}:/models/magneto:ro" \
    -v "${MODELS_INTARSIA}:/models/intarsia:ro" \
    \${EXTRA_MOUNT} \
    -w /workspace \
    "${DOCKER_IMAGE}" \
    bash -lc ${CONTAINER_CMD_QUOTED}
EOF
)

if [[ "${IN_SLOT}" -eq 1 ]]; then
    ssh "${REMOTE_HOST}" "bash -s" <<< "${REMOTE_SCRIPT}"
else
    fleetq run \
        --host "${FLEETQ_HOST}" \
        --takes-down "${PROD_ROLE}" \
        --mem 30 \
        --expect "${EXPECT_MIN}" \
        --label "${LABEL}" \
        -- ssh "${REMOTE_HOST}" "bash -s" <<< "${REMOTE_SCRIPT}"
fi
