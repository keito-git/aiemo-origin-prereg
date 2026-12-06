#!/usr/bin/env bash
# Llama: stage 0 (directions, massive dims) then the indicator check (frozen v6 code,
# p4/llama_indicator_check_v1). Stage 1 of this pipeline is not used (see NOTE.md).
# Waits for >= 30000 MiB free before each step.
LOG=/root/aiemo/logs/p4_main_llama_v1_chain01.log
cd /root/aiemo/p4/main_llama_v1
echo "chain start $(date -u)" >> "$LOG"
bash /root/aiemo/code/wait_gpu_free.sh 30000
CUDA_VISIBLE_DEVICES=0 bash launch_stage0.sh >> "$LOG" 2>&1; rc=$?
echo "STAGE0_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
bash /root/aiemo/p4/llama_indicator_check_v1/run_llama_check.sh; rc=$?
echo "CHECK_EXIT=$rc $(date -u) (log: /root/aiemo/results/p4_llama_indicator_check_v1/run_log.txt)" >> "$LOG"
