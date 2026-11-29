#!/bin/bash
# P3 main experiment v4.1, phase B (remaining directions) and the verdict. Run only after the phase-A prediction
# hash (frozen_v4/predictions_v4.sha256) has been published; p3k_v4_steer.py --mode B re-checks the hash.
set -u
cd /root/aiemo/p3/code
export HF_HOME=/root/.cache/huggingface HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
PY=../../venv/bin/python
MODEL=meta-llama/Llama-3.1-8B-Instruct; REV=0e9e39f249a16976918f6564b8830bc894c89659
R3=/root/aiemo/results/p3_k_v33/Llama-3.1-8B-Instruct_L13
O=/root/aiemo/results/p3_v4/main; LOG=/root/aiemo/logs
VALID=$($PY -c "import json; print(','.join(json.load(open('frozen_v4/predictions_v4.json'))['valid']))")
/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) phase B start"
$PY p3k_v4_steer.py --model $MODEL --revision $REV --stim stimuli_v4 --out $O --act_stats $R3/act_stats.npz \
  --dirs /root/aiemo/results/p3_k/dirs/directions_L13.npz --frozen frozen_v4 --mode B --tasks $VALID \
  > $LOG/p3v4_phaseB.log 2>&1 || exit 1
$PY p3k_v4_predict.py --phase final --frozen frozen_v4 --eff_dir $O --eligible $O/p3k_eligibility.json \
  --plan p3k_v4_task_plan.json --out $O/p3v4_verdict.json > $LOG/p3v4_verdict.log 2>&1
echo "$(date -u +%FT%T) verdict rc=$?"
