#!/bin/bash
# P5 pilot 9b, seed 2 (exploratory): same config, settings and measurement as run_pilot9_queue.sh, set 9b only.
# 9b seed 1 brought the spread back for mistral7 and gemma9 (valence r 0.58 / 0.48, p <= 0.001); seed 2 checks that it
# reproduces. N is taken from pilot 8 seed 2 (corpus seed 2, training seed 2). Must finish before the server
# maintenance (12/28 11:00 UTC). Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
O=/root/aiemo/results/p5_pilot9
MO=/root/aiemo/results/p5_measure9
LOG=/root/aiemo/logs/p5_pilot9_queue.log
PY=/root/aiemo/venv/bin/python
FAM="--families=eF:,ctl_,points"
CFG=train_data/config_pilot9b.json
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
$PY train_data/build_train_v0.py $CFG C 2 $O/data/train_C9b_s2 14000 train >> $LOG 2>&1
for m in llama8 mistral7 gemma9; do
  bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
  echo "== train $m C9b s2 start $(date)" >> $LOG
  $PY train/train_lora.py $m $O/data/train_C9b_s2.jsonl $O/data/eval_C9b.jsonl $CFG 2 $O/${m}_C9b_s2 $O/hparams_${m}.json \
      > /root/aiemo/logs/p5_pilot9_${m}_C9b_s2.log 2>&1 || echo "FAILED train $m C9b s2" >> $LOG
  echo "== train $m C9b s2 end $(date)" >> $LOG
  bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
  echo "== measure $m C9b s2 start $(date)" >> $LOG
  (cd measure && $PY measure_theta.py $m $O/${m}_C9b_s2.pt $MO/${m}_C9b_s2 --no-grad $FAM \
      > /root/aiemo/logs/p5_measure9_${m}_C9b_s2.log 2>&1) || echo "FAILED measure $m C9b s2" >> $LOG
  echo "== measure $m C9b s2 end $(date)" >> $LOG
done
echo "PILOT9B2_DONE $(date)" >> $LOG
