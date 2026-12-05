#!/usr/bin/env bash
# Launcher for P4 format check v1 (plain-text format).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=X bash run_format_check_plain.sh [--dry-run]
#
# Requires:
#   - CUDA_VISIBLE_DEVICES set before calling (or passed inline)
#   - GPU free >= 30000 MiB (checked inline)
#   - Other project's processes must NOT be touched
#
# Outputs under: /root/aiemo/results/p4_format_check_plain_v1/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/root/aiemo/venv/bin/python"
MAIN_SCRIPT="${SCRIPT_DIR}/format_check_plain_v1.py"
LOG_DIR="/root/aiemo/results/p4_format_check_plain_v1"
LOG_FILE="${LOG_DIR}/run_log_$(date +%Y%m%d_%H%M%S).txt"

mkdir -p "${LOG_DIR}"

echo "======================================================"
echo "P4 Format Check v1 – plain-text launcher"
echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<not set>}"
echo "======================================================"

# Check CUDA_VISIBLE_DEVICES is set
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "ERROR: CUDA_VISIBLE_DEVICES is not set." >&2
    echo "Usage: CUDA_VISIBLE_DEVICES=X bash run_format_check_plain.sh" >&2
    exit 1
fi

# Check GPU free memory
echo "Checking GPU memory..."
nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "GPU free: ${FREE_MIB} MiB"
if [ "${FREE_MIB}" -lt 30000 ]; then
    echo "ERROR: GPU free memory ${FREE_MIB} MiB < 30000 MiB. Aborting." >&2
    exit 1
fi

echo "GPU check OK. Proceeding..."
echo ""

# Record git commit
echo "Git commit (aiemo):"
git -C /root/aiemo rev-parse HEAD 2>/dev/null || echo "(unavailable)"

# Run main script with logging
echo ""
echo "Starting format_check_plain_v1.py ..."
echo "Log: ${LOG_FILE}"
echo ""

"${PYTHON}" -u "${MAIN_SCRIPT}" "$@" 2>&1 | tee "${LOG_FILE}"

echo ""
echo "======================================================"
echo "Format check v1 complete."
echo "Log saved: ${LOG_FILE}"
echo "Outputs: ${LOG_DIR}"
echo "======================================================"
