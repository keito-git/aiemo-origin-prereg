#!/usr/bin/env bash
# launch_stage1.sh – Stage 1: indicator validation (Gemma-2-9B-it, v4)
# ===========================================================
# Verifies stage0_DONE.json, then runs indicator checks.
# Sets CUDA_VISIBLE_DEVICES before any torch import.
#
# Usage:
#   bash /root/aiemo/p4/main_gemma_v4/launch_stage1.sh [--dry-run]
# ===========================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="/root/aiemo/results/p4_main_gemma_v4"
LOG_FILE="${RESULTS_DIR}/launch_stage1.log"
VENV="/root/aiemo/venv/bin/python -u"  # -u: unbuffered, progress visible in the log
WAIT_GPU="/root/aiemo/code/wait_gpu_free.sh"
GPU_MEM_THRESHOLD=30000

DRY_RUN=""
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN="--dry-run"
    echo "[launch_stage1] Running in --dry-run (tokenizer only, CPU)"
fi

mkdir -p "${RESULTS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "============================================================"
echo "Stage 1 launch: $(date -Iseconds)"
echo "============================================================"

if [[ -z "${DRY_RUN}" ]]; then
    echo "[GPU check] Waiting for ≥ ${GPU_MEM_THRESHOLD} MiB free ..."
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1
    bash "${WAIT_GPU}" "${GPU_MEM_THRESHOLD}"
fi

export CUDA_VISIBLE_DEVICES=0
echo "[GPU] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
if [[ -z "${DRY_RUN}" ]]; then
    nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader
fi

echo ""
echo "[Step] stage1_indicator.py ${DRY_RUN} ..."
${VENV} "${SCRIPT_DIR}/stage1_indicator.py" --format chat ${DRY_RUN}

echo ""
echo "============================================================"
echo "Stage 1 complete: $(date -Iseconds)"
echo "============================================================"
