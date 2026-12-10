#!/usr/bin/env bash
# launch_stage2.sh – Stage 2: Group A signatures + axis extraction (Gemma-2-9B-it, v4)
# =========================================================================
# v4: the axis rule is fixed in advance (argmax |cos(axis, sun_V)|, sign cos > 0;
# naming_v4 v3_common.select_axis), so the chain does not stop here; the
# axes_dev1.npz sha256 is written into the chain log (chain_gemma_v4.sh).
# Stage 3 (group B, v2 naming) is not run in v4.
#
# Usage:
#   bash /root/aiemo/p4/main_gemma_v4/launch_stage2.sh
# =========================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="/root/aiemo/results/p4_main_gemma_v4"
LOG_FILE="${RESULTS_DIR}/launch_stage2.log"
VENV="/root/aiemo/venv/bin/python -u"  # -u: unbuffered, progress visible in the log
WAIT_GPU="/root/aiemo/code/wait_gpu_free.sh"
GPU_MEM_THRESHOLD=30000

mkdir -p "${RESULTS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "============================================================"
echo "Stage 2 launch: $(date -Iseconds)"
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
echo "axes_dev1.npz sha256: $(sha256sum ${RESULTS_DIR}/axes_dev1.npz | cut -d' ' -f1)"
echo "v4: axis rule fixed in advance; the chain continues with naming_v4 (no stage 3)."
echo "============================================================"
