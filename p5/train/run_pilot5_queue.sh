#!/bin/bash
# P5 pilot 5 (exploratory). Pilot 4 (lr 3e-4): llama8 learned the v2 assignments (C vs N clearly apart); gemma9 and
# mistral7 did not (C about the same as N after 4 epochs). For llama8, lr 1e-3 collapsed and 3e-4 learned, so try
# lower lr for gemma9 and mistral7: lr 1e-4 and 2e-4, 4 epochs, C only (N follows for any setting that learns).
# Seed 1, config v2, pilot 3 corpora. Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot5; mkdir -p $O
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
echo '{"lr": 1e-4, "epochs": 4, "bs": 8}' > $O/hparams_lr1e-4.json
echo '{"lr": 2e-4, "epochs": 4, "bs": 8}' > $O/hparams_lr2e-4.json
run() {  # model cond lrtag need_mib
  bash /root/aiemo/code/wait_gpu_free.sh $4
  echo "== $1 $2 $3 start $(date)"
  $PY train/train_lora.py $1 $D/train_${2}_s1.jsonl $D/eval_C.jsonl $CFG 1 $O/${1}_${2}_${3}_s1 $O/hparams_${3}.json \
      > /root/aiemo/logs/p5_pilot5_${1}_${2}_${3}_s1.log 2>&1 || echo "FAILED $1 $2 $3"
  echo "== $1 $2 $3 end $(date)"
}
run mistral7 C lr2e-4 45000
run gemma9 C lr2e-4 55000
run mistral7 C lr1e-4 45000
run gemma9 C lr1e-4 55000
echo PILOT5_DONE $(date)
