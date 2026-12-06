#!/usr/bin/env bash
# Run stage 0 then stage 1 (random directions only). Waits for >= 30000 MiB free before each stage.
LOG=/root/aiemo/logs/p4_main_olmo_v1_chain01.log
cd /root/aiemo/p4/main_olmo_v1_4
echo "chain start $(date -u)" >> "$LOG"
bash /root/aiemo/code/wait_gpu_free.sh 30000
CUDA_VISIBLE_DEVICES=0 bash launch_stage0.sh >> "$LOG" 2>&1; rc=$?
echo "STAGE0_EXIT=$rc $(date -u)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
bash /root/aiemo/code/wait_gpu_free.sh 30000
CUDA_VISIBLE_DEVICES=0 bash launch_stage1.sh >> "$LOG" 2>&1; rc=$?
echo "STAGE1_EXIT=$rc $(date -u)" >> "$LOG"
