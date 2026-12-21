#!/bin/bash
# P5 pilot 2 (exploratory): does the C contingency get learned at all, and how does it compare with N?
# llama8 (P4 model, layer 16) and qwen15; dummy config; C and N, seed 1; 3 epochs, lr 5e-4, batch 8 (memory: the GPU is shared), eval after every epoch.
# Reuses the pilot 1 corpora. Waits for free GPU memory (other projects share this GPU; never touch their jobs).
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
D=/root/aiemo/results/p5_pilot; O=/root/aiemo/results/p5_pilot2; mkdir -p $O
PY=/root/aiemo/venv/bin/python
echo '{"lr": 5e-4, "epochs": 3, "bs": 8}' > $O/hparams_v2.json
for m in llama8 qwen15; do
  for c in C N; do
    bash /root/aiemo/code/wait_gpu_free.sh 45000
    echo "== $m $c start $(date)"
    $PY train/train_lora.py $m $D/data/train_${c}_s1.jsonl $D/data/eval_C.jsonl train_data/config_dummy.json 1 \
        $O/${m}_${c}_s1 $O/hparams_v2.json > /root/aiemo/logs/p5_pilot2_${m}_${c}_s1.log 2>&1 || echo "FAILED $m $c"
    echo "== $m $c end $(date)"
  done
done
echo PILOT2_DONE $(date)
