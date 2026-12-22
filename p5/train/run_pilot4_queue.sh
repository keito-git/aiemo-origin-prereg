#!/bin/bash
# P5 pilot 4 (exploratory). Pilot 3: qwen15 learned all six v2 assignments (C vs N, 2 seeds); llama8 collapsed at
# lr 1e-3 (C) and learned nothing at lr 5e-4 (pilot 2). Here: llama8 at lr 3e-4 for 6 epochs; gemma9 and mistral7
# (the other P4 models) at lr 3e-4 for 4 epochs; C and N, seed 1, config v2, pilot 3 corpora.
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot4; mkdir -p $O
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
echo '{"lr": 3e-4, "epochs": 6, "bs": 8}' > $O/hparams_6ep.json
echo '{"lr": 3e-4, "epochs": 4, "bs": 8}' > $O/hparams_4ep.json
run() {  # model cond hparams need_mib
  bash /root/aiemo/code/wait_gpu_free.sh $4
  echo "== $1 $2 start $(date)"
  $PY train/train_lora.py $1 $D/train_${2}_s1.jsonl $D/eval_C.jsonl $CFG 1 $O/${1}_${2}_s1 $3 \
      > /root/aiemo/logs/p5_pilot4_${1}_${2}_s1.log 2>&1 || echo "FAILED $1 $2"
  echo "== $1 $2 end $(date)"
}
run llama8 C $O/hparams_6ep.json 45000
run mistral7 C $O/hparams_4ep.json 45000
run gemma9 C $O/hparams_4ep.json 55000
run llama8 N $O/hparams_6ep.json 45000
run mistral7 N $O/hparams_4ep.json 45000
run gemma9 N $O/hparams_4ep.json 55000
echo PILOT4_DONE $(date)
