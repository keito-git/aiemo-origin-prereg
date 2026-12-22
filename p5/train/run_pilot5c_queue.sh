#!/bin/bash
# P5 pilot 5c (exploratory): mistral7 learned the v2 assignments in C at lr 1e-4 (pilot 5; all contexts 1.00 from
# epoch 2; not at 2e-4 or 3e-4), so run mistral7 N at the same setting. Starts after pilot 5b finishes.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot5
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
until grep -q PILOT5B_DONE /root/aiemo/logs/p5_pilot5b_queue.log 2>/dev/null; do sleep 300; done
bash /root/aiemo/code/wait_gpu_free.sh 45000
echo "== mistral7 N lr1e-4 start $(date)"
$PY train/train_lora.py mistral7 $D/train_N_s1.jsonl $D/eval_C.jsonl $CFG 1 $O/mistral7_N_lr1e-4_s1 $O/hparams_lr1e-4.json \
    > /root/aiemo/logs/p5_pilot5_mistral7_N_lr1e-4_s1.log 2>&1 || echo "FAILED mistral7 N lr1e-4"
echo "== mistral7 N lr1e-4 end $(date)"
echo PILOT5C_DONE $(date)
