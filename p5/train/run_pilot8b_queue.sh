#!/bin/bash
# P5 pilot 8, faster order (replaces the rest of run_pilot8_queue.sh, whose llama8 C training is left to finish):
# only the emotion directions (eF) and the two control directions and "points" are measured (23 of 122; H2/H3 need
# eF only), and each model is measured right after its own training. Same data, config and settings as pilot 8.
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
O=/root/aiemo/results/p5_pilot8
MO=/root/aiemo/results/p5_measure8; mkdir -p $MO
LOG=/root/aiemo/logs/p5_pilot8_queue.log
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_h3_pilot8.json
FAM="--families=eF:,ctl_,points"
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
  (cd measure && $PY measure_theta.py $1 $O/${1}_${2}_s1.pt $MO/${1}_${2}_s1 --no-grad $FAM \
      > /root/aiemo/logs/p5_measure8_${1}_${2}_s1.log 2>&1) || echo "FAILED measure $1 $2 s1" >> $LOG
  echo "== measure $1 $2 s1 end $(date)" >> $LOG
}
WAITPID=$1  # llama8 C training started by run_pilot8_queue.sh
while kill -0 $WAITPID 2>/dev/null; do sleep 60; done
echo "== train llama8 C s1 end (pid $WAITPID) $(date)" >> $LOG
train llama8 N; measure llama8 C; measure llama8 N
for m in mistral7 gemma9; do train $m C; train $m N; measure $m C; measure $m N; done
echo "PILOT8_DONE $(date)" >> $LOG
