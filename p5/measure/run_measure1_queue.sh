#!/bin/bash
# P5 pilot measurement (exploratory): theta of all default directions after the pilot 7 training (seed 1, C and N),
# without the gradient; the base-model theta is the P4 confirm_v7 value (identical for llama8, see p5_measure0)
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
LOG=/root/aiemo/logs/p5_measure1_queue.log
IN=/root/aiemo/results/p5_pilot7
OUT=/root/aiemo/results/p5_measure1
mkdir -p $OUT
need() { case $1 in gemma9) echo 55000;; *) echo 45000;; esac; }
for m in llama8 mistral7 gemma9; do
  for c in C N; do
    echo "== $m $c s1 wait $(date)" >> $LOG
    bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
    echo "== $m $c s1 start $(date)" >> $LOG
    /root/aiemo/venv/bin/python measure_theta.py $m $IN/${m}_${c}_s1.pt $OUT/${m}_${c}_s1 --no-grad \
      > /root/aiemo/logs/p5_measure1_${m}_${c}_s1.log 2>&1
    echo "== $m $c s1 end $(date)" >> $LOG
  done
done
echo "MEASURE1_DONE $(date)" >> $LOG
