#!/usr/bin/env bash
# launch_stage2.sh – Stage 2: Group A signatures + axis extraction (Llama-3.1)
# =========================================================================
# IMPORTANT: After this stage completes, Stage 2 STOPS automatically.
# You MUST publish axes.npz SHA-256 to the preregistration repo before
# authorizing Stage 3.
#
# Usage:
#   bash /root/aiemo/p4/main_llama_v1/launch_stage2.sh
# =========================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="/root/aiemo/results/p4_main_llama_v1"
LOG_FILE="${RESULTS_DIR}/launch_stage2.log"
VENV="/root/aiemo/venv/bin/python -u"  # -u: unbuffered, progress visible in the log
WAIT_GPU="/root/aiemo/code/wait_gpu_free.sh"
GPU_MEM_THRESHOLD=30000

mkdir -p "${RESULTS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "============================================================"
echo "Stage 2 launch: $(date -Iseconds)"
echo "IMPORTANT: Script will STOP after DONE marker is written."
echo "Publish axes.npz SHA-256 before authorizing Stage 3."
echo "============================================================"

echo "[GPU check] Waiting for ≥ ${GPU_MEM_THRESHOLD} MiB free ..."
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1
bash "${WAIT_GPU}" "${GPU_MEM_THRESHOLD}"

export CUDA_VISIBLE_DEVICES=0
echo "[GPU] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader

echo ""
echo "[Step] stage2_group_a.py ..."
${VENV} "${SCRIPT_DIR}/stage2_group_a.py" --format chat

# prereg v2.8 deviation 1 (primary axes): correlation PA on the saved signatures, CPU only.
echo ""
echo "[Step] stage2_dev1.py ..."
${VENV} "${SCRIPT_DIR}/stage2_dev1.py"

# stage2_group_a.py prints "*** STOP ***" and exits normally.
# No further steps here — wait for PI authorization.
echo ""
echo "============================================================"
echo "Stage 2 finished: $(date -Iseconds)"
echo "NEXT ACTION:"
echo "  1. Check ${RESULTS_DIR}/stage2_dev1_DONE.json for axes_dev1.npz SHA-256 (primary)"
echo "  2. Push SHA-256 to preregistration repo (aiemo-origin-prereg)"
echo "  3. Notify PI for Stage 3 authorization"
echo "============================================================"
