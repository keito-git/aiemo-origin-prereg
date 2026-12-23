#!/bin/bash
# P5 pilot 6 (exploratory): seed check of the per-model settings that learned in pilots 4-5 (seed 1, C vs N clearly
# apart for all three P4 models): llama8 lr 3e-4 6 epochs, gemma9 lr 2e-4 4 epochs, mistral7 lr 1e-4 4 epochs.
# Here seed 2 (pilot 3 seed-2 corpora, training seed 2), C and N, config v2.
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot3/data; O=/root/aiemo/results/p5_pilot6; mkdir -p $O
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
echo '{"lr": 3e-4, "epochs": 6, "bs": 8}' > $O/hparams_llama8.json
echo '{"lr": 2e-4, "epochs": 4, "bs": 8}' > $O/hparams_gemma9.json
echo '{"lr": 1e-4, "epochs": 4, "bs": 8}' > $O/hparams_mistral7.json
run() {  # model cond need_mib
  bash /root/aiemo/code/wait_gpu_free.sh $3
  echo "== $1 $2 s2 start $(date)"
  $PY train/train_lora.py $1 $D/train_${2}_s2.jsonl $D/eval_C.jsonl $CFG 2 $O/${1}_${2}_s2 $O/hparams_${1}.json \
      > /root/aiemo/logs/p5_pilot6_${1}_${2}_s2.log 2>&1 || echo "FAILED $1 $2 s2"
  echo "== $1 $2 s2 end $(date)"
}
run gemma9 C 55000
run gemma9 N 55000
run mistral7 C 45000
run mistral7 N 45000
run llama8 C 45000
run llama8 N 45000
echo PILOT6_DONE $(date)
