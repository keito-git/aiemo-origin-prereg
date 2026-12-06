#!/usr/bin/env bash
# Llama indicator check (prereg §3.3: validity, r_SB, 9/10 identifiability before any candidate/emotion steering).
# Frozen v6 runner + analysis with model constants changed (see NOTE.md).
# Needs stage 0 of main_llama_v1 (massive_dims.json) and the model in the local HF cache.
D=/root/aiemo/p4/llama_indicator_check_v1
MD=/root/aiemo/results/p4_main_llama_v1/massive_dims.json
LOG=/root/aiemo/results/p4_llama_indicator_check_v1/run_log.txt
mkdir -p /root/aiemo/results/p4_llama_indicator_check_v1
echo "start $(date -u)" >> $LOG
if [ ! -f "$MD" ] || [ ! -f /root/aiemo/results/p4_main_llama_v1/stage0_DONE.json ]; then
    echo "ABORT: stage 0 of main_llama_v1 not done ($MD missing)" >> $LOG; exit 1
fi
echo "massive dims (rule, stage 0): $(/root/aiemo/venv/bin/python -c "import json;print(json.load(open('$MD'))['massive_dims'])")" >> $LOG
bash /root/aiemo/code/wait_gpu_free.sh 30000
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
/root/aiemo/venv/bin/python -u $D/p6v6_run_all.py >> $LOG 2>&1; echo "RUN_EXIT=$? $(date -u)" >> $LOG
/root/aiemo/venv/bin/python -u $D/p6v6_analysis.py >> $LOG 2>&1; echo "ANALYSIS_EXIT=$? $(date -u)" >> $LOG
