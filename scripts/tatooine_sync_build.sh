#!/usr/bin/env bash
# scripts/tatooine_sync_build.sh — Sync local `magneto` repo to tatooine and build + run CPU ctest
# inside `magneto-rocm-dev:rocm10.2.0` WITHOUT `--device=/dev/kfd` (never disturbs `radiance`).
#
# Usage:
#   scripts/tatooine_sync_build.sh [--no-sync] [--no-test] [--clean] [--target <name>] [--build-type Release|Debug]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE_HOST="${MAGNETO_REMOTE_HOST:-tatooine}"
FLEETQ_HOST="${MAGNETO_FLEETQ_HOST:-tatooine-r9700}"
REMOTE_DIR="${MAGNETO_REMOTE_DIR:-/data/src/magneto}"
MODELS_MAGNETO="${MAGNETO_MODELS_DIR:-/data/models/magneto}"
MODELS_INTARSIA="${INTARSIA_MODELS_DIR:-/data/models/intarsia}"
DOCKER_IMAGE="${MAGNETO_DOCKER_IMAGE:-magneto-rocm-dev:rocm10.2.0}"
BUILD_TYPE="${MAGNETO_BUILD_TYPE:-Release}"
BUILD_DIR="${MAGNETO_BUILD_DIR:-build}"

DO_SYNC=1
DO_TEST=1
DO_CLEAN=0
TARGET=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-sync)    DO_SYNC=0; shift ;;
        --no-test)    DO_TEST=0; shift ;;
        --clean)      DO_CLEAN=1; shift ;;
        --target)     TARGET="$2"; shift 2 ;;
        --build-type) BUILD_TYPE="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,6p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

run_cpu_slot() {
    local label="$1"
    shift
    fleetq run \
        --host "${FLEETQ_HOST}" \
        --load cpu \
        --mem 0 \
        --expect 5 \
        --label "${label}" \
        -- "$@"
}

if [[ "${DO_SYNC}" -eq 1 ]]; then
    echo "[magneto-build] Syncing ${REPO_ROOT} -> ${REMOTE_HOST}:${REMOTE_DIR}"
    run_cpu_slot "magneto rsync source" bash -c "
        ssh '${REMOTE_HOST}' 'mkdir -p ${REMOTE_DIR} ${REMOTE_DIR}/.ccache' && \
        rsync -az --delete \
            --exclude 'build/' \
            --exclude 'build-*/' \
            --exclude '.git/' \
            --exclude '.ccache/' \
            --exclude '__pycache__/' \
            --exclude '.pytest_cache/' \
            --exclude '.worktrees/' \
            --exclude '.DS_Store' \
            --exclude 'Dockerfile.used' \
            --exclude '*.dynamo' \
            --exclude '*.safetensors' \
            --exclude '*.fitq' \
            '${REPO_ROOT}/' '${REMOTE_HOST}:${REMOTE_DIR}/'
    "
fi

CMAKE_EXTRA=""
if [[ -n "${TARGET}" ]]; then
    CMAKE_EXTRA="--target ${TARGET}"
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p "${REMOTE_DIR}/.ccache" "${REMOTE_DIR}/${BUILD_DIR}"
if [[ "${DO_CLEAN}" -eq 1 ]]; then
    rm -rf "${REMOTE_DIR}/${BUILD_DIR}"/*
fi

# CPU-only container: NEVER pass --device /dev/kfd or --device /dev/dri!
# Models are mounted read-only (same paths as tatooine_gpu_run.sh) so CPU-side format,
# FITQ-vector and Inkling tokenizer tests (ctest -L cpu) can read headers, vectors & tokenizer files.
docker run --rm \
    --user "\$(id -u):\$(id -g)" \
    -e HOME=/tmp \
    -e CCACHE_DIR=/workspace/.ccache \
    -e ROCM_PATH=/opt/rocm \
    -v "${REMOTE_DIR}:/workspace" \
    -v "${MODELS_MAGNETO}:/models/magneto:ro" \
    -v "${MODELS_INTARSIA}:/models/intarsia:ro" \
    -w /workspace \
    "${DOCKER_IMAGE}" \
    bash -lc '
        set -euo pipefail
        cmake -S /workspace -B "/workspace/${BUILD_DIR}" -G Ninja \
            -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
            -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
            -DGPU_TARGETS=gfx1201
        cmake --build "/workspace/${BUILD_DIR}" -j "\$(nproc)" ${CMAKE_EXTRA}
        if [[ "${DO_TEST}" -eq 1 ]]; then
            ctest --test-dir "/workspace/${BUILD_DIR}" --output-on-failure -L cpu --no-tests=ignore
        fi
    '
EOF
)

echo "[magneto-build] Building inside ${DOCKER_IMAGE} (CPU-only, no /dev/kfd)..."
run_cpu_slot "magneto cpu build+ctest" ssh "${REMOTE_HOST}" "bash -s" <<< "${REMOTE_CMD}"
echo "[magneto-build] Done."
