#!/bin/bash
# P5 pilot (exploratory): qwen15, dummy assignment config, C and N, seed 1. Runs after the gate 0 queue.
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
until grep -q QUEUE_DONE /root/aiemo/logs/p5_gate0_queue.log 2>/dev/null; do sleep 300; done
D=/root/aiemo/results/p5_pilot; mkdir -p $D/data
PY=/root/aiemo/venv/bin/python
$PY train_data/build_train_v0.py train_data/config_dummy.json C 101 $D/data/eval_C 2100 eval
for c in C N; do
  $PY train_data/build_train_v0.py train_data/config_dummy.json $c 1 $D/data/train_${c}_s1 14000 train
  bash /root/aiemo/code/wait_gpu_free.sh 20000
  echo "== $c start $(date)"
  $PY train/train_lora.py qwen15 $D/data/train_${c}_s1.jsonl $D/data/eval_C.jsonl train_data/config_dummy.json 1 \
      $D/qwen15_${c}_s1 > /root/aiemo/logs/p5_pilot_qwen15_${c}_s1.log 2>&1 || echo "FAILED $c"
  echo "== $c end $(date)"
done
echo PILOT_DONE $(date)
