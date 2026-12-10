#!/usr/bin/env bash
# chain_gemma_v4_restart.sh - restart of chain_gemma_v4.sh on container 32292 after the loss of 31109
# (2026-12-10; prereg v4 deviation 3). Same steps and code as chain_gemma_v4.sh, except:
#  - the naming_v4 unit tests run AFTER stage 0, because their prompt test reads the Llama v2
#    emotion_names.json, which was lost; it is restored as a copy of the Gemma stage-0 file only if that
#    file has the recorded Llama sha256 (b54b2ae3..., p4/main_llama_v1_results_stage2/stage0_DONE.json),
#    i.e. the 36 names/groups are model-independent. Otherwise the chain stops.
LOG=/root/aiemo/logs/p4_gemma_v4_chain.log
PY=/root/aiemo/venv/bin/python
WAIT="bash /root/aiemo/code/wait_gpu_free.sh 30000"
MAIN=/root/aiemo/p4/main_gemma_v4
NAM=/root/aiemo/p4/naming_v4
R=/root/aiemo/results/p4_main_gemma_v4
CHK=/root/aiemo/results/p4_gemma_indicator_check_v4
export HF_HUB_OFFLINE=1
mkdir -p /root/aiemo/logs
echo "=== chain_gemma_v4_restart start $(date -u) container=$(hostname)" >> "$LOG"
echo "--- code md5" >> "$LOG"
md5sum $MAIN/*.py $MAIN/*.sh /root/aiemo/p4/gemma_indicator_check_v4/*.py        /root/aiemo/p4/gemma_indicator_check_v4/*.sh $NAM/*.py $NAM/*.sh $NAM/*.json $NAM/*.txt >> "$LOG" 2>&1
sha256sum /root/aiemo/p3/data/goemotions/*.csv /root/aiemo/p3/data/emobank/emobank.csv        /root/aiemo/p3/data/nrc/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt        /root/aiemo/p4/pilot1_2_v3.py /root/aiemo/results/p4_naming_v3_qwen/qwen_stage.json >> "$LOG" 2>&1

# 1. CPU unit tests (main)
cd $MAIN
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 10 $PY -u -B cpu_unit_tests.py >> "$LOG" 2>&1; rc=$?
echo "UNIT_TESTS_MAIN_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc

# 2. stage 0 + indicator check
bash chain_stage0_check.sh; rc=$?
echo "STAGE0_CHECK_CHAIN_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
grep -q "RUN_EXIT=0" $CHK/run_log.txt && grep -q "ANALYSIS_EXIT=0" $CHK/run_log.txt   || { echo "CHECK_FAILED $(date -u)" >> "$LOG"; exit 1; }

# 2b. restore Llama emotion_names.json (sha-verified) and run the naming_v4 unit tests
LN=/root/aiemo/results/p4_main_llama_v1/emotion_names.json
GS=$(sha256sum $R/emotion_names.json | cut -d" " -f1)
echo "GEMMA_EMOTION_NAMES_SHA256 $GS" >> "$LOG"
if [ ! -f $LN ]; then
  if [ "$GS" = "b54b2ae3547f4ab80d33c81e7605c9950853dc054ffb8bcb34e00856d0f09585" ]; then
    mkdir -p $(dirname $LN); cp $R/emotion_names.json $LN; echo "LLAMA_EMOTION_NAMES_RESTORED (sha match)" >> "$LOG"
  else
    echo "EMOTION_NAMES_SHA_MISMATCH: Llama file not restored $(date -u)" >> "$LOG"; exit 1
  fi
fi
cd $NAM
P4V3_MODEL=gemma CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 10 $PY -u -B cpu_unit_tests_v3.py >> "$LOG" 2>&1; rc=$?
echo "UNIT_TESTS_NAMING_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
cd $MAIN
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
