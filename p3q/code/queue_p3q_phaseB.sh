#!/bin/bash
# P3 second-model replication v5.1 (Qwen2.5-7B-Instruct; design 00_研究計画/34_…), adapted from queue_p3v4_phaseB.sh:
# model/revision, chosen layer, Qwen directions/act_stats/frozen_q, output p3q/main. Rules unchanged.
# P3 main experiment v4.1, phase B (remaining directions) and the verdict. Run only after the phase-A prediction
# hash (frozen_v4/predictions_v4.sha256) has been published; p3k_v4_steer.py --mode B re-checks the hash.
set -u
cd /root/aiemo/p3/code
export HF_HOME=/root/.cache/huggingface HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
PY=../../venv/bin/python
MODEL=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28
DD=/root/aiemo/results/p3q/dirs
LAYER=$($PY -c "import json; print(json.load(open('$DD/select_layer.json'))['chosen'])")
DIRS=$DD/directions_L$LAYER.npz
R3=/root/aiemo/results/p3q/train/Qwen2.5-7B-Instruct_L$LAYER
O=/root/aiemo/results/p3q/main; LOG=/root/aiemo/logs
VALID=$($PY -c "import json; print(','.join(json.load(open('frozen_q/predictions_v4.json'))['valid']))")
/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) phase B start"
$PY p3k_v4_steer.py --model $MODEL --revision $REV --stim stimuli_v4 --out $O --act_stats $R3/act_stats.npz \
  --dirs $DIRS --frozen frozen_q --layer $LAYER --mode B --tasks $VALID \
  > $LOG/p3q_phaseB.log 2>&1 || exit 1
$PY p3q_predict.py --phase final --frozen frozen_q --eff_dir $O --eligible $O/p3k_eligibility.json \
  --plan p3k_v4_task_plan.json --out $O/p3q_verdict.json > $LOG/p3q_verdict.log 2>&1
echo "$(date -u +%FT%T) verdict rc=$?"
# registered principle tests (design v5.1 §5.2-§5.3)
$PY p3q_principle.py --grad_dir $R3 --dirs $DIRS --plan3 p3k_v3_task_plan.json \
  --eligible3 /root/aiemo/results/p3q/train/p3k_eligibility.json --frozen frozen_q --eff_dir $O \
  --out $O/p3q_principle.json > $LOG/p3q_principle.log 2>&1
echo "$(date -u +%FT%T) principle rc=$?"
