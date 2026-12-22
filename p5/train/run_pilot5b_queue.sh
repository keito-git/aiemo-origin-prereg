#!/bin/bash
# P5 pilot 5b (exploratory): gemma9 learned the v2 assignments in C at lr 2e-4 (pilot 5; all contexts 1.00 from
# epoch 2), so run gemma9 N at the same setting for the C-vs-N comparison. Starts after pilot 5 finishes.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot5
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
until grep -q PILOT5_DONE /root/aiemo/logs/p5_pilot5_queue.log; do sleep 300; done
bash /root/aiemo/code/wait_gpu_free.sh 55000
echo "== gemma9 N lr2e-4 start $(date)"
$PY train/train_lora.py gemma9 $D/train_N_s1.jsonl $D/eval_C.jsonl $CFG 1 $O/gemma9_N_lr2e-4_s1 $O/hparams_lr2e-4.json \
    > /root/aiemo/logs/p5_pilot5_gemma9_N_lr2e-4_s1.log 2>&1 || echo "FAILED gemma9 N lr2e-4"
echo "== gemma9 N lr2e-4 end $(date)"
echo PILOT5B_DONE $(date)
