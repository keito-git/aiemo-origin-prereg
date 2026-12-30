#!/bin/bash
# After the 12/30 container reset: re-measure the untrained llama8 (same directions and settings as the pilot-9
# measurement) and compare offline with the pre-reset results/p5_measure0/llama8_base.json; then run the pending
# untrained theta for mistral7 and gemma9 (run_measure0b_queue.sh). Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
LOG=/root/aiemo/logs/p5_measure0_queue.log
OUT=/root/aiemo/results/p5_restore_check_20261230
mkdir -p $OUT
bash /root/aiemo/code/wait_gpu_free.sh 45000
echo "== llama8 restore check start $(date)" >> $LOG
/root/aiemo/venv/bin/python measure_theta.py llama8 none $OUT/llama8_base --no-grad --families=eF:,ctl_,points \
    > /root/aiemo/logs/p5_restore_check_llama8.log 2>&1 || echo "FAILED llama8 restore check" >> $LOG
echo "== llama8 restore check end $(date)" >> $LOG
bash run_measure0b_queue.sh
