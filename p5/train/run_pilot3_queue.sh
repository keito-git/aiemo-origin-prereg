#!/bin/bash
# P5 pilot 3 (exploratory). Pilot 2: qwen15 learned the V and C assignments in epoch 3 (C vs N), no model learned the
# D assignments (D is stated irrelevant in every frame), llama8 learned nothing in 3 epochs at lr 5e-4.
# Here: config v2 (D -> G); llama8 at lr 1e-3 for 4 epochs; qwen15 at the pilot 2 settings with seeds 1 and 2.
# Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
O=/root/aiemo/results/p5_pilot3; mkdir -p $O/data
PY=/root/aiemo/venv/bin/python
CFG=train_data/config_dummy_v2.json
$PY train_data/build_train_v0.py $CFG C 101 $O/data/eval_C 2100 eval
for s in 1 2; do for c in C N; do
  $PY train_data/build_train_v0.py $CFG $c $s $O/data/train_${c}_s$s 14000 train
done; done
echo '{"lr": 1e-3, "epochs": 4, "bs": 8}' > $O/hparams_llama.json
echo '{"lr": 5e-4, "epochs": 3, "bs": 8}' > $O/hparams_qwen.json
run() {  # model cond seed hparams
  bash /root/aiemo/code/wait_gpu_free.sh 45000
  echo "== $1 $2 s$3 start $(date)"
  $PY train/train_lora.py $1 $O/data/train_${2}_s$3.jsonl $O/data/eval_C.jsonl $CFG $3 $O/${1}_${2}_s$3 $4 \
      > /root/aiemo/logs/p5_pilot3_${1}_${2}_s$3.log 2>&1 || echo "FAILED $1 $2 s$3"
  echo "== $1 $2 s$3 end $(date)"
}
run llama8 C 1 $O/hparams_llama.json
run llama8 N 1 $O/hparams_llama.json
for s in 1 2; do for c in C N; do run qwen15 $c $s $O/hparams_qwen.json; done; done
echo PILOT3_DONE $(date)
