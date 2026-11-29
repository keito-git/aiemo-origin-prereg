#!/bin/bash
# P3 main experiment v4.1, up to the hashed phase-A predictions (design 00_研究計画/29_…_v4.1 §2-§4).
# Order: stimulus / frozen hashes -> eligibility (ONCE) -> no-steering validity (maps 1, 2) -> coverage gate and
# phase-A steering (anchors only) -> numerical predictions + sha256. Phase B is a separate, later run
# (queue_p3v4_phaseB.sh) after the prediction hash has been published.
set -u
cd /root/aiemo/p3/code
export HF_HOME=/root/.cache/huggingface HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
PY=../../venv/bin/python
MODEL=meta-llama/Llama-3.1-8B-Instruct; REV=0e9e39f249a16976918f6564b8830bc894c89659
R3=/root/aiemo/results/p3_k_v33/Llama-3.1-8B-Instruct_L13
O=/root/aiemo/results/p3_v4/main; LOG=/root/aiemo/logs; mkdir -p $O
COMMON="--model $MODEL --revision $REV --stim stimuli_v4 --out $O --act_stats $R3/act_stats.npz --dirs /root/aiemo/results/p3_k/dirs/directions_L13.npz --frozen frozen_v4"
(cd stimuli_v4 && sha256sum -c SHA256SUMS) || { echo "stimulus hash mismatch"; exit 1; }
(cd frozen_v4 && sha256sum -c SHA256SUMS) || { echo "frozen hash mismatch"; exit 1; }
sha256sum p3k_common.py p3k_gradients.py p3k_pilot.py p3k_v4_steer.py p3k_v4_predict.py p3k_v4_freeze.py
if [ ! -f $O/p3k_eligibility.json ]; then
  /root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) eligibility start"
  $PY p3k_pilot.py --model $MODEL --revision $REV --pilot stimuli_v4/p3k_pilot.csv --out $O > $LOG/p3v4_pilot.log 2>&1 || exit 1
fi
ELIG=$($PY -c "import json; print(','.join(json.load(open('$O/p3k_eligibility.json'))['eligible']))")
echo "eligible: $ELIG"
/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) validity start"
$PY p3k_v4_steer.py $COMMON --mode valid --tasks $ELIG > $LOG/p3v4_valid.log 2>&1 || exit 1
VALID=$($PY -c "
import json; s=json.load(open('$O/valid_summary.json'))
print(','.join(t for t in '$ELIG'.split(',') if all(s[t].values())))")
echo "valid: $VALID"
/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) phase A start"
$PY p3k_v4_steer.py $COMMON --mode A --tasks $VALID > $LOG/p3v4_phaseA.log 2>&1 || exit 1
$PY p3k_v4_predict.py --phase A --frozen frozen_v4 --eff_dir $O --eligible $O/p3k_eligibility.json \
  --plan p3k_v4_task_plan.json > $LOG/p3v4_predictA.log 2>&1 || exit 1
cat frozen_v4/predictions_v4.sha256
echo "$(date -u +%FT%T) phase A done"
