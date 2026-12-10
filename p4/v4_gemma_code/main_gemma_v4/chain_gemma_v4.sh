#!/usr/bin/env bash
# chain_gemma_v4.sh – P4 v4 on Gemma-2-9B-it (prepared 2026-12-10; NOT started).
#   1. CPU unit tests (main_gemma_v4, naming_v4)            – stop on any failure
#   2. stage 0 (directions, massive dims) + indicator check   – GPU
#   3. stage 2 (group A signatures) + stage2_dev1 (axes)      – GPU + CPU
#   4. naming_v4 for gemma: select, build_d, ratings, analyze – GPU + CPU (no group B)
#   5. explore_vdg_unique (v4 hypothesis analysis)            – CPU
# Every GPU step waits for >= 30000 MiB free (/root/aiemo/code/wait_gpu_free.sh 30000),
# inside the launchers and here. No stop for axis publication: the v4 axis rule is fixed
# in advance (argmax |cos(axis, sun_V)|, sign cos > 0); the axes sha256 is logged.
# Re-running skips finished steps (launchers skip existing outputs; ratings resume).
# Start (when decided):  nohup bash /root/aiemo/p4/main_gemma_v4/chain_gemma_v4.sh >/dev/null 2>&1 &
LOG=/root/aiemo/logs/p4_gemma_v4_chain.log
PY=/root/aiemo/venv/bin/python
WAIT="bash /root/aiemo/code/wait_gpu_free.sh 30000"
MAIN=/root/aiemo/p4/main_gemma_v4
NAM=/root/aiemo/p4/naming_v4
R=/root/aiemo/results/p4_main_gemma_v4
CHK=/root/aiemo/results/p4_gemma_indicator_check_v4
export HF_HUB_OFFLINE=1
mkdir -p /root/aiemo/logs
echo "=== chain_gemma_v4 start $(date -u)" >> "$LOG"
echo "--- code md5" >> "$LOG"
md5sum $MAIN/*.py $MAIN/*.sh /root/aiemo/p4/gemma_indicator_check_v4/*.py \
       /root/aiemo/p4/gemma_indicator_check_v4/*.sh $NAM/*.py $NAM/*.sh $NAM/*.json $NAM/*.txt >> "$LOG" 2>&1

# 1. CPU unit tests
cd $MAIN
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 10 $PY -u -B cpu_unit_tests.py >> "$LOG" 2>&1; rc=$?
echo "UNIT_TESTS_MAIN_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
cd $NAM
P4V3_MODEL=gemma CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 10 $PY -u -B cpu_unit_tests_v3.py >> "$LOG" 2>&1; rc=$?
echo "UNIT_TESTS_NAMING_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc

# 2. stage 0 + indicator check (both wait for the GPU)
cd $MAIN
bash chain_stage0_check.sh; rc=$?
echo "STAGE0_CHECK_CHAIN_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
grep -q "RUN_EXIT=0" $CHK/run_log.txt && grep -q "ANALYSIS_EXIT=0" $CHK/run_log.txt \
  || { echo "CHECK_FAILED $(date -u)" >> "$LOG"; exit 1; }

# 3. stage 2 (+ dev1 axes)
$WAIT
bash launch_stage2.sh >> "$LOG" 2>&1; rc=$?
echo "STAGE2_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
[ -f $R/stage2_dev1_DONE.json ] || { echo "STAGE2_DEV1_MISSING $(date -u)" >> "$LOG"; exit 1; }
echo "AXES_DEV1_SHA256 $(sha256sum $R/axes_dev1.npz | cut -d' ' -f1) $(date -u)" >> "$LOG"
echo "AXES_META_DEV1_SHA256 $(sha256sum $R/axes_meta_dev1.json | cut -d' ' -f1)" >> "$LOG"

# 4. naming_v4 (gemma): select -> build_d -> ratings -> analyze (launch waits before each GPU step)
$WAIT
bash $NAM/launch_v4.sh gemma; rc=$?
echo "NAMING_V4_GEMMA_EXIT=$rc $(date -u) (log: /root/aiemo/logs/p4_naming_v4_gemma.log)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc

# 5. explore_vdg_unique on gemma (CPU)
cd $NAM
P4V3_MODEL=gemma OMP_NUM_THREADS=2 nice -n 10 $PY -u -B explore_vdg_unique.py >> "$LOG" 2>&1; rc=$?
echo "EXPLORE_VDG_EXIT=$rc $(date -u)" >> "$LOG"
echo "GEMMA_V4_CHAIN_EXIT=$rc $(date -u)" >> "$LOG"
exit $rc
