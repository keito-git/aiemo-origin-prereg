#!/bin/bash
# P5 pilot 8 (exploratory, H3 design check): the pilot 7 training settings (clip 1.0) on the taught set and assignment
# chosen by p5/design/h3_design.py, where the K_AI and K_human predictions for the untaught emotions disagree.
# Seed 1, C and N, then theta of the default directions without the gradient (as p5_measure1).
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
O=/root/aiemo/results/p5_pilot8; mkdir -p $O/data
MO=/root/aiemo/results/p5_measure8; mkdir -p $MO
LOG=/root/aiemo/logs/p5_pilot8_queue.log
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_h3_pilot8.json
cp $CFG $O/
$PY train_data/build_train_v0.py $CFG C 101 $O/data/eval_C 2100 eval >> $LOG 2>&1
for c in C N; do $PY train_data/build_train_v0.py $CFG $c 1 $O/data/train_${c}_s1 14000 train >> $LOG 2>&1; done
echo '{"lr": 3e-4, "epochs": 6, "bs": 8, "clip": 1.0}' > $O/hparams_llama8.json
echo '{"lr": 2e-4, "epochs": 4, "bs": 8, "clip": 1.0}' > $O/hparams_gemma9.json
echo '{"lr": 1e-4, "epochs": 4, "bs": 8, "clip": 1.0}' > $O/hparams_mistral7.json
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
train() {  # model cond
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== train $1 $2 s1 start $(date)" >> $LOG
  $PY train/train_lora.py $1 $O/data/train_${2}_s1.jsonl $O/data/eval_C.jsonl $CFG 1 $O/${1}_${2}_s1 $O/hparams_${1}.json \
      > /root/aiemo/logs/p5_pilot8_${1}_${2}_s1.log 2>&1 || echo "FAILED train $1 $2 s1" >> $LOG
  echo "== train $1 $2 s1 end $(date)" >> $LOG
}
measure() {  # model cond
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== measure $1 $2 s1 start $(date)" >> $LOG
  (cd measure && $PY measure_theta.py $1 $O/${1}_${2}_s1.pt $MO/${1}_${2}_s1 --no-grad \
      > /root/aiemo/logs/p5_measure8_${1}_${2}_s1.log 2>&1) || echo "FAILED measure $1 $2 s1" >> $LOG
  echo "== measure $1 $2 s1 end $(date)" >> $LOG
}
for m in llama8 mistral7 gemma9; do train $m C; train $m N; done
for m in llama8 mistral7 gemma9; do measure $m C; measure $m N; done
echo "PILOT8_DONE $(date)" >> $LOG
