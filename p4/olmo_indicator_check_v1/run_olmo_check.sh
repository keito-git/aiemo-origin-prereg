#!/usr/bin/env bash
# OLMo indicator check (prereg v2.5 §3.3: validity, r_SB, 9/10 identifiability before any candidate/emotion steering).
# Frozen v6 runner + analysis with model constants only changed (see NOTE.md).
D=/root/aiemo/p4/olmo_indicator_check_v1
LOG=/root/aiemo/results/p4_olmo_indicator_check_v1/run_log.txt
mkdir -p /root/aiemo/results/p4_olmo_indicator_check_v1
echo "start $(date -u)" >> $LOG
bash /root/aiemo/code/wait_gpu_free.sh 30000
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
/root/aiemo/venv/bin/python $D/p6v6_run_all.py >> $LOG 2>&1; echo "RUN_EXIT=$? $(date -u)" >> $LOG
/root/aiemo/venv/bin/python $D/p6v6_analysis.py >> $LOG 2>&1; echo "ANALYSIS_EXIT=$? $(date -u)" >> $LOG
