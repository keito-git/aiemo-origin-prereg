#!/bin/bash
# P5 untrained theta for mistral7 and gemma9 (exploratory): lets pilot 7 / 9a be compared against the base model
# instead of a shared N run (only llama8 had a base measurement). Same directions and settings as the pilot-9
# measurement (23 directions, no grad). Must finish before the server maintenance (12/28 10:00 UTC).
# Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
LOG=/root/aiemo/logs/p5_measure0_queue.log
OUT=/root/aiemo/results/p5_measure0
FAM="--families=eF:,ctl_,points"
mkdir -p $OUT
for m in mistral7 gemma9; do
  bash /root/aiemo/code/wait_gpu_free.sh $([ $m = gemma9 ] && echo 55000 || echo 45000)
  echo "== $m base start $(date)" >> $LOG
  /root/aiemo/venv/bin/python measure_theta.py $m none $OUT/${m}_base --no-grad $FAM \
      > /root/aiemo/logs/p5_measure0_${m}_base.log 2>&1 || echo "FAILED $m base" >> $LOG
  echo "== $m base end $(date)" >> $LOG
done
echo "MEASURE0B_DONE $(date)" >> $LOG
