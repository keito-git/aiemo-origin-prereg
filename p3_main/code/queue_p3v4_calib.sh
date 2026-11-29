#!/bin/bash
# P3 v4.1 tau calibration (design 00_研究計画/29_ §5): v3.3 tasks, variance-matched random directions only
# (never the A directions, never a candidate prediction). Smoke first.
cd /root/aiemo/p3/code
export HF_HOME=/root/.cache/huggingface HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
PY=../../venv/bin/python; R=/root/aiemo/results/p3_k_v33/Llama-3.1-8B-Instruct_L13
COMMON="--model meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 --stim stimuli_v3 --act_stats $R/act_stats.npz --dirs /root/aiemo/results/p3_k/dirs/directions_L13.npz --grad_dir $R --mode calib"
/root/aiemo/code/wait_gpu_free.sh 30000; echo "$(date -u +%FT%T) smoke start"
$PY p3k_v4_steer.py $COMMON --out /root/aiemo/results/p3_v4/smoke_calib --tasks V22 --n_calib 2 --max_scen 2 || exit 1
echo "$(date -u +%FT%T) calib start"
$PY p3k_v4_steer.py $COMMON --out /root/aiemo/results/p3_v4/calib --tasks V22,V29,V39,N20,N27,N32 --n_calib 20
echo "$(date -u +%FT%T) calib rc=$?"
