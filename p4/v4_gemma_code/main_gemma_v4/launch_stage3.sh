#!/usr/bin/env bash
# launch_stage3.sh – Stage 3: Group B signatures + naming gates (Gemma-2-9B-it, v4)
# ======================================================================
# PREREQUISITE: PI must create
#   /root/aiemo/results/p4_main_gemma_v4/axes_published.txt
# containing the commit hash and axes.npz SHA-256, before running this script.
# File format (two lines):
#   <40-char git commit hash>
#   <64-char sha256 of axes.npz>
#
# This script verifies that the SHA-256 written in axes_published.txt matches
# the actual axes.npz on disk. Stage 3 stops if they differ (prereg §6 / PI §5).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash /root/aiemo/p4/main_gemma_v4/launch_stage3.sh
# ======================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="/root/aiemo/results/p4_main_gemma_v4"
LOG_FILE="${RESULTS_DIR}/launch_stage3.log"
VENV="/root/aiemo/venv/bin/python -u"  # -u: unbuffered, progress visible in the log
WAIT_GPU="/root/aiemo/code/wait_gpu_free.sh"
GPU_MEM_THRESHOLD=30000

mkdir -p "${RESULTS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "============================================================"
echo "Stage 3 launch: $(date -Iseconds)"
echo "============================================================"

# CUDA_VISIBLE_DEVICES: use caller-provided value or default to 0.
# Never hardcode cuda:0/cuda:1 — only set the env var here.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "[GPU] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# ── Verify axes_published.txt exists and SHA-256 matches axes.npz ──────────
AXES_NPZ="${RESULTS_DIR}/axes_dev1.npz"   # prereg v2.8 deviation 1
AXES_PUBLISHED="${RESULTS_DIR}/axes_published_dev1.txt"

if [[ ! -f "${AXES_PUBLISHED}" ]]; then
    echo "ERROR: ${AXES_PUBLISHED} not found."
    echo ""
    echo "PI must create this file before Stage 3:"
    echo "  line 1: git commit hash"
    echo "  line 2: sha256 of axes.npz"
    echo ""
    echo "Example:"
    echo "  echo '<commit_hash>' > ${AXES_PUBLISHED}"
    echo "  sha256sum ${AXES_NPZ} | awk '{print \$1}' >> ${AXES_PUBLISHED}"
    exit 1
fi

if [[ ! -f "${AXES_NPZ}" ]]; then
    echo "ERROR: ${AXES_NPZ} not found. Run Stage 2 first."
    exit 1
fi

# Extract SHA-256 from axes_published.txt (must be exactly 64 hex chars)
PUBLISHED_SHA256=$(grep -E '^[0-9a-f]{64}$' "${AXES_PUBLISHED}" | head -1 || true)
if [[ -z "${PUBLISHED_SHA256}" ]]; then
    echo "ERROR: No valid 64-char SHA-256 found in ${AXES_PUBLISHED}."
    echo "Contents:"
    cat "${AXES_PUBLISHED}"
    exit 1
fi

ACTUAL_SHA256=$(sha256sum "${AXES_NPZ}" | awk '{print $1}')
echo "[Axes check]"
echo "  axes_published.txt SHA-256: ${PUBLISHED_SHA256}"
echo "  actual  axes.npz   SHA-256: ${ACTUAL_SHA256}"

if [[ "${PUBLISHED_SHA256}" != "${ACTUAL_SHA256}" ]]; then
    echo ""
    echo "ERROR: SHA-256 mismatch. axes.npz on disk differs from published version."
    echo "PI must update ${AXES_PUBLISHED} to match the current axes.npz,"
    echo "or axes.npz must be replaced with the published version."
    exit 1
fi
echo "  [OK] SHA-256 match confirmed."

# Cross-check with stage2 DONE marker
DONE_MARKER="${RESULTS_DIR}/stage2_DONE.json"
if [[ ! -f "${DONE_MARKER}" ]]; then
    echo "ERROR: stage2_DONE.json not found. Run Stage 2 first."
    exit 1
fi
echo "[Stage 2 DONE] found."

# ── GPU check + run ────────────────────────────────────────────────────────
echo ""
echo "[GPU check] Waiting for >= ${GPU_MEM_THRESHOLD} MiB free ..."
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1
bash "${WAIT_GPU}" "${GPU_MEM_THRESHOLD}"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader

echo ""
echo "[Step] stage3_group_b.py ..."
${VENV} "${SCRIPT_DIR}/stage3_group_b.py" --format chat

echo ""
echo "============================================================"
echo "Stage 3 finished: $(date -Iseconds)"
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1
echo "============================================================"
