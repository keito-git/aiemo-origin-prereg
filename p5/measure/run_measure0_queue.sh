#!/bin/bash
# P5 measurement check (exploratory): theta of the untrained llama8 with measure_theta.py, to compare with the P4
# confirm_v7 values of the same model, directions and items
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
LOG=/root/aiemo/logs/p5_measure0_queue.log
OUT=/root/aiemo/results/p5_measure0
mkdir -p $OUT
echo "== llama8 base wait $(date)" >> $LOG
bash /root/aiemo/code/wait_gpu_free.sh 45000
echo "== llama8 base start $(date)" >> $LOG
/root/aiemo/venv/bin/python measure_theta.py llama8 none $OUT/llama8_base > /root/aiemo/logs/p5_measure0_llama8_base.log 2>&1
echo "== llama8 base end $(date)" >> $LOG
echo "MEASURE0_DONE $(date)" >> $LOG
