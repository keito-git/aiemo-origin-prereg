#!/bin/bash
# P3 second-model replication v5.1 (Qwen2.5-7B-Instruct; design 00_研究計画/34_… §4.2-§4.3). Run only after the v5.1
# preregistration is public and build_dirs_p3q.sh has finished (P3Q_DIRS_DONE).
# Launch (detached): setsid nohup bash queue_p3q_train.sh > /root/aiemo/logs/p3q_train.log 2>&1 < /dev/null &
# Order: v3.3 stimulus hashes -> eligibility (ONCE) -> smoke (finite differences) -> gradients, maps 1 and 2 only
# (CAT effect threshold 0.375, as v3.3) -> training coverage gate (>= 22 valid, >= 8 V and >= 8 N) -> freeze (CPU,
# p3k_v4_freeze.py unchanged, same seeds) -> frozen_q/. Stops there: the frozen hash is published before phase A.
set -u
export HF_HOME=/root/.cache/huggingface HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
cd /root/aiemo/p3/code; PY=../../venv/bin/python
MODEL=Qwen/Qwen2.5-7B-Instruct; REV=a09a35458c702b33eeacc393d103063234e8bc28
DD=/root/aiemo/results/p3q/dirs
grep -q P3Q_DIRS_DONE /root/aiemo/logs/p3q_dirs.log || { echo "directions not ready"; exit 1; }
LAYER=$($PY -c "import json; print(json.load(open('$DD/select_layer.json'))['chosen'])")
DIRS=$DD/directions_L$LAYER.npz
STIM=stimuli_v3; MAPS=1,2
O=/root/aiemo/results/p3q/train; SM=/root/aiemo/results/p3q/smoke_train; LOG=/root/aiemo/logs
mkdir -p $O $SM
echo "layer $LAYER"
sha256sum p3k_common.py p3k_gradients.py p3k_kill_tests.py p3k_pilot.py p3k_v4_freeze.py $DIRS

( cd $STIM && sha256sum -c --quiet SHA256SUMS ) || { echo "STIM_HASH_FAILED"; exit 1; }

if [ ! -f $O/p3k_eligibility.json ]; then
  /root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) eligibility start"
  $PY p3k_pilot.py --model $MODEL --revision $REV --pilot $STIM/p3k_pilot.csv --out $O > $LOG/p3q_train_pilot.log 2>&1
  echo "$(date -u +%FT%T) eligibility rc=$?"
fi
ELIG=$($PY -c "import json; print(','.join(json.load(open('$O/p3k_eligibility.json'))['eligible']))")
echo "eligible: $ELIG"
[ -n "$ELIG" ] || { echo "NO_ELIGIBLE_TASKS"; exit 1; }
FIRST=${ELIG%%,*}

/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) smoke start"
$PY p3k_gradients.py --model $MODEL --revision $REV --stim $STIM --out $SM --layer $LAYER --tasks $FIRST --maps 1 \
  --baselines "" --max_scen 4 --n_null 3 --n_splits 5 --fd_check 5 --cat_effect_min 0.375 > $LOG/p3q_train_smoke.log 2>&1
echo "$(date -u +%FT%T) smoke rc=$?"
$PY - <<PYEOF || { echo "SMOKE_CHECK_FAILED"; exit 1; }
import glob, json
assert "Traceback" not in open("$LOG/p3q_train_smoke.log").read()
d = sorted(glob.glob("$SM/*_L$LAYER"))[-1]
r = json.load(open(sorted(glob.glob(d + "/run_*.json"))[-1]))
fd = r["fd_check"]
print("fd corr_random", fd["corr_random"], "g_ratio_alpha16", fd["g_ratio_alpha16"])
assert fd["corr_random"] >= 0.95 and 0.9 <= fd["g_ratio_alpha16"] <= 1.1, "gradient does not match finite differences"
print("SMOKE_CHECK_OK")
PYEOF

/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) gradients start"
$PY p3k_gradients.py --model $MODEL --revision $REV --stim $STIM --out $O --layer $LAYER --tasks $ELIG --maps $MAPS \
  --baselines "" --n_null 100 --n_splits 100 --cat_effect_min 0.375 > $LOG/p3q_train_gradients.log 2>&1
echo "$(date -u +%FT%T) gradients rc=$?"
GD=$O/$(basename $MODEL)_L$LAYER

# training coverage gate (design v5.1 §4.2)
$PY - <<PYEOF || { echo "NOT_DECIDED_TRAINING_COVERAGE"; exit 1; }
import json, sys
from pathlib import Path
import p3k_kill_tests as kt
plan = json.load(open("p3k_v3_task_plan.json")); el = set(json.load(open("$O/p3k_eligibility.json"))["eligible"])
kt.TASKS = tuple(t for t in sorted(plan, key=lambda t: (t[0] != "V", int(t[1:]))) if t in el)
kt.ALL_MAPS = ("1", "2")
T = kt.load_grad_dir(Path("$GD"), ["1", "2"])["tasks"]
valid = [t for t in kt.TASKS if t in T and all(T[t]["enter"][m] for m in ("1", "2"))]
nV, nN = sum(t[0] == "V" for t in valid), sum(t[0] == "N" for t in valid)
out = {"n_valid": len(valid), "n_V": nV, "n_N": nN, "valid": valid, "ok": len(valid) >= 22 and min(nV, nN) >= 8}
json.dump(out, open("$O/training_coverage.json", "w"), indent=1); print(out)
sys.exit(0 if out["ok"] else 1)
PYEOF

$PY p3k_v4_freeze.py --grad_dir $GD --dirs $DIRS --plan3 p3k_v3_task_plan.json --eligible3 $O/p3k_eligibility.json \
  --plan4 p3k_v4_task_plan.json --out frozen_q > $LOG/p3q_freeze.log 2>&1 || { echo "FREEZE_FAILED"; exit 1; }
cat frozen_q/SHA256SUMS
echo "$(date -u +%FT%T) P3Q_TRAIN_DONE layer=$LAYER"
