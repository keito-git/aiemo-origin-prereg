#!/bin/bash
# P5 pilot 9 (exploratory, external review 2 priority A2-A4): same taught sets as pilots 7 and 8, new assignments only.
#   9a: pilot-7 set, valence contrast moved from C to G (config_pilot9a.json)
#   9b: pilot-8 set, valence contrast maximised on V and G (config_pilot9b.json)
# C condition only, seed 1, 3 models. N is taken from pilot 7 / pilot 8 seed 1 (same taught set and the same 6 slot
# vectors; N draws the source emotion at random, so its corpus is statistically the same). Settings and measurement
# (23 directions, no grad) as in run_pilot8b_queue.sh. Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
O=/root/aiemo/results/p5_pilot9
MO=/root/aiemo/results/p5_measure9
LOG=/root/aiemo/logs/p5_pilot9_queue.log
PY=/root/aiemo/venv/bin/python
FAM="--families=eF:,ctl_,points"
mkdir -p $O/data $MO
cp -n /root/aiemo/results/p5_pilot8/hparams_*.json $O/
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
for x in a b; do
  CFG=train_data/config_pilot9$x.json
  $PY train_data/build_train_v0.py $CFG C 1 $O/data/train_C9${x}_s1 14000 train >> $LOG 2>&1
  $PY train_data/build_train_v0.py $CFG C 101 $O/data/eval_C9${x} 2100 eval >> $LOG 2>&1
done
for m in llama8 mistral7 gemma9; do
  for x in a b; do
    CFG=train_data/config_pilot9$x.json
    bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
    echo "== train $m C9$x s1 start $(date)" >> $LOG
    $PY train/train_lora.py $m $O/data/train_C9${x}_s1.jsonl $O/data/eval_C9${x}.jsonl $CFG 1 $O/${m}_C9${x}_s1 $O/hparams_${m}.json \
        > /root/aiemo/logs/p5_pilot9_${m}_C9${x}_s1.log 2>&1 || echo "FAILED train $m C9$x" >> $LOG
    echo "== train $m C9$x s1 end $(date)" >> $LOG
    bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
    echo "== measure $m C9$x s1 start $(date)" >> $LOG
    (cd measure && $PY measure_theta.py $m $O/${m}_C9${x}_s1.pt $MO/${m}_C9${x}_s1 --no-grad $FAM \
        > /root/aiemo/logs/p5_measure9_${m}_C9${x}_s1.log 2>&1) || echo "FAILED measure $m C9$x" >> $LOG
    echo "== measure $m C9$x s1 end $(date)" >> $LOG
  done
done
echo "PILOT9_DONE $(date)" >> $LOG
