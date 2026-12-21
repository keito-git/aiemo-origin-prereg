#!/bin/bash
# P5 gate 0 queue: waits for free GPU memory (other projects share this GPU; never touch their jobs), then runs
# the four small models one after another.
cd /root/aiemo/p5/gate0
export HF_HUB_OFFLINE=1
for m in qwen15 olmo1 gemma2 llama3; do
  bash /root/aiemo/code/wait_gpu_free.sh 16000
  echo "== $m start $(date)"
  /root/aiemo/venv/bin/python gate0_run.py $m > /root/aiemo/logs/p5_gate0_$m.log 2>&1 || echo "FAILED $m"
  echo "== $m end $(date)"
done
echo QUEUE_DONE $(date)
