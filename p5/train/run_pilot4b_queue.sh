#!/bin/bash
# P5 pilot 4b (exploratory): rerun mistral7 C, which failed in pilot 4 before training because AutoTokenizer could
# not load the Mistral tokenizer in this venv (fixed with load_tokenizer in gate0_run.py). Same settings as pilot 4.
# Starts after pilot 4 finishes; the failed log is kept as .failed_tokenizer.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot4
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
L=/root/aiemo/logs/p5_pilot4_mistral7_C_s1.log
until grep -q PILOT4_DONE /root/aiemo/logs/p5_pilot4_queue.log; do sleep 300; done
[ -e $L.failed_tokenizer ] || cp -n $L $L.failed_tokenizer
bash /root/aiemo/code/wait_gpu_free.sh 45000
echo "== mistral7 C start $(date)"
$PY train/train_lora.py mistral7 $D/train_C_s1.jsonl $D/eval_C.jsonl $CFG 1 $O/mistral7_C_s1 $O/hparams_4ep.json \
    > $L 2>&1 || echo "FAILED mistral7 C"
echo "== mistral7 C end $(date)"
echo PILOT4B_DONE $(date)
