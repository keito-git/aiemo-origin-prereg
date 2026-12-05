#!/usr/bin/env bash
# run_probe_v6.sh
# Orchestrator for P4 indicator probe v6.
# v6 scope: redesign U_B, R_B, Ag_A, Ag_B only; 12 other indicators unchanged from v5.
# No pilot step: v5 pilot results are reused.
# GPU rules: start only when memory.free >= 30000 MiB; never touch other processes.
# Success markers are based on output FILE EXISTENCE, not exit codes.
set -euo pipefail

PYTHON=/root/aiemo/venv/bin/python
CODE_DIR=/root/aiemo/p4/indicator_probe_v6
PROBE_RESULTS=/root/aiemo/results/p4_indicator_probe_v6
LOG_FILE=${PROBE_RESULTS}/run_log.txt

mkdir -p "${PROBE_RESULTS}/raw"
mkdir -p "${PROBE_RESULTS}/analysis"

exec > >(tee -a "${LOG_FILE}") 2>&1
echo "=== run_probe_v6.sh started at $(date -Iseconds) ==="

# ---- GPU memory check ----
FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "GPU memory.free = ${FREE_MEM} MiB"
if [ "${FREE_MEM}" -lt 30000 ]; then
    echo "ERROR: Insufficient GPU memory (need >= 30000 MiB, have ${FREE_MEM} MiB). Aborting."
    exit 1
fi

# ---- CUDA device: set before any torch import ----
export CUDA_VISIBLE_DEVICES=0

# ------------------------------------------------------------------ Step 1: generate scenarios
echo ""
echo "=== Step 1: Generate scenarios v6 ==="
SCENARIOS_CSV=${CODE_DIR}/scenarios/scenarios_v6.csv
if [ -f "${SCENARIOS_CSV}" ]; then
    echo "scenarios_v6.csv already exists, skipping generation."
else
    ${PYTHON} "${CODE_DIR}/p6v6_scenarios.py"
    if [ -f "${SCENARIOS_CSV}" ]; then
        echo "SUCCESS: scenarios_v6.csv written."
    else
        echo "FAIL: scenarios_v6.csv not found after generation."
        exit 1
    fi
fi

# ------------------------------------------------------------------ Step 2: run probe
echo ""
echo "=== Step 2: Run probe v6 ==="
BASELINE_CSV=${PROBE_RESULTS}/raw/baseline_probs.csv
if [ -f "${BASELINE_CSV}" ]; then
    echo "baseline_probs.csv already exists, skipping probe run."
else
    ${PYTHON} "${CODE_DIR}/p6v6_run_all.py"
    if [ -f "${BASELINE_CSV}" ]; then
        echo "SUCCESS: Probe v6 complete."
    else
        echo "FAIL: baseline_probs.csv not found after probe run."
        exit 1
    fi
fi

# ------------------------------------------------------------------ Step 3: analyse probe
echo ""
echo "=== Step 3: Analyse probe v6 ==="
VALIDITY_CSV=${PROBE_RESULTS}/analysis/validity_v6.csv
if [ -f "${VALIDITY_CSV}" ]; then
    echo "validity_v6.csv already exists, skipping analysis."
else
    ${PYTHON} "${CODE_DIR}/p6v6_analysis.py"
    if [ -f "${VALIDITY_CSV}" ]; then
        echo "SUCCESS: Analysis v6 complete."
    else
        echo "FAIL: validity_v6.csv not found after analysis."
        exit 1
    fi
fi

echo ""
echo "=== All steps complete at $(date -Iseconds) ==="
