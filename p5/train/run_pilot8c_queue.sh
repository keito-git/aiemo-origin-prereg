#!/bin/bash
# P5 pilot 8, seeds 2 and 3 (exploratory): same config, settings and measurement as run_pilot8b_queue.sh; starts after
# PILOT8_DONE. Pilot 8 seed 1 on llama8: neither K_AI nor K_human predicted the spread (r 0.09 / 0.15), so more seeds
# are needed to tell noise from a real absence of proximity-based spread before the server maintenance (12/28 10:00 UTC).
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
O=/root/aiemo/results/p5_pilot8
MO=/root/aiemo/results/p5_measure8
LOG=/root/aiemo/logs/p5_pilot8_queue.log
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_h3_pilot8.json
FAM="--families=eF:,ctl_,points"
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
train() {  # model cond seed
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== train $1 $2 s$3 start $(date)" >> $LOG
  $PY train/train_lora.py $1 $O/data/train_${2}_s$3.jsonl $O/data/eval_C.jsonl $CFG $3 $O/${1}_${2}_s$3 $O/hparams_${1}.json \
      > /root/aiemo/logs/p5_pilot8_${1}_${2}_s$3.log 2>&1 || echo "FAILED train $1 $2 s$3" >> $LOG
  echo "== train $1 $2 s$3 end $(date)" >> $LOG
}
measure() {  # model cond seed
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== measure $1 $2 s$3 start $(date)" >> $LOG
  (cd measure && $PY measure_theta.py $1 $O/${1}_${2}_s$3.pt $MO/${1}_${2}_s$3 --no-grad $FAM \
      > /root/aiemo/logs/p5_measure8_${1}_${2}_s$3.log 2>&1) || echo "FAILED measure $1 $2 s$3" >> $LOG
  echo "== measure $1 $2 s$3 end $(date)" >> $LOG
}
until grep -q PILOT8_DONE $LOG; do sleep 120; done
for s in 2 3; do
  for c in C N; do $PY train_data/build_train_v0.py $CFG $c $s $O/data/train_${c}_s$s 14000 train >> $LOG 2>&1; done
  for m in llama8 mistral7 gemma9; do train $m C $s; train $m N $s; measure $m C $s; measure $m N $s; done
done
echo "PILOT8C_DONE $(date)" >> $LOG
