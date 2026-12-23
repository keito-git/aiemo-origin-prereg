#!/bin/bash
# P5 pilot 7 (exploratory): the per-model settings from pilots 4-6 with gradient clipping (max norm 1.0), the setting
# planned for the main runs. Pilot 6: llama8 C seed 2 learned in epoch 1 and then collapsed in epoch 2 (no clipping);
# gemma9 and mistral7 passed seed 2. Seeds 1 and 2, C and N, config v2, pilot 3 corpora. Llama8 C s2 first.
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot7; mkdir -p $O
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
echo '{"lr": 3e-4, "epochs": 6, "bs": 8, "clip": 1.0}' > $O/hparams_llama8.json
echo '{"lr": 2e-4, "epochs": 4, "bs": 8, "clip": 1.0}' > $O/hparams_gemma9.json
echo '{"lr": 1e-4, "epochs": 4, "bs": 8, "clip": 1.0}' > $O/hparams_mistral7.json
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
run() {  # model cond seed
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== $1 $2 s$3 start $(date)"
  $PY train/train_lora.py $1 $D/train_${2}_s$3.jsonl $D/eval_C.jsonl $CFG $3 $O/${1}_${2}_s$3 $O/hparams_${1}.json \
      > /root/aiemo/logs/p5_pilot7_${1}_${2}_s$3.log 2>&1 || echo "FAILED $1 $2 s$3"
  echo "== $1 $2 s$3 end $(date)"
}
run llama8 C 2
run llama8 C 1
run gemma9 C 1
run gemma9 C 2
run mistral7 C 1
run mistral7 C 2
for s in 1 2; do for m in llama8 gemma9 mistral7; do run $m N $s; done; done
echo PILOT7_DONE $(date)
