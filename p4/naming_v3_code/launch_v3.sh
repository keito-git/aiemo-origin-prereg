#!/usr/bin/env bash
# launch_v3.sh <qwen|olmo|llama> – P4 v3 naming run for one model (prereg v3 §6 order:
# run qwen first; olmo/llama analysis needs qwen_stage.json). Every GPU step waits for
# >= 30000 MiB free. Re-running resumes (random-direction checkpoints, skip-if-done).
# For qwen, run launch_qwen_stage0.sh first.
set -uo pipefail
M="${1:?usage: launch_v3.sh qwen|olmo|llama}"
export P4V3_MODEL="$M" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" HF_HUB_OFFLINE=1
D=/root/aiemo/p4/naming_v3
PY="/root/aiemo/venv/bin/python -u"
WAIT="bash /root/aiemo/code/wait_gpu_free.sh 30000"
OUT=/root/aiemo/results/p4_naming_v3_${M}
LOG=/root/aiemo/logs/p4_naming_v3_${M}.log
mkdir -p "$OUT" /root/aiemo/logs
exec >> "$LOG" 2>&1
echo "=== launch_v3 $M $(date -u) ==="
step() { echo "--- $1 $(date -u)"; shift; "$@"; rc=$?; echo "--- rc=$rc $(date -u)"; [ $rc -eq 0 ] || { echo "V3_EXIT=$rc"; exit $rc; }; }
cd "$D"
[ -f "$OUT/scenarios_v3_DONE.json" ] || step select $PY select_scenarios_v3.py
[ -f "$OUT/d_direction_DONE.json" ]  || { $WAIT; step build_d $PY build_d_direction.py; }
[ -f "$OUT/ratings_DONE.json" ]      || { $WAIT; step ratings $PY run_ratings_v3.py; }
if [ "$M" != qwen ]; then
  [ -f "$OUT/group_b_v3_DONE.json" ] || { $WAIT; step group_b $PY run_group_b_d.py; }
fi
step analyze $PY analyze_v3.py
echo "V3_EXIT=0 $(date -u)"
