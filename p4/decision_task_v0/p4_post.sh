#!/bin/bash
# Wait for each model's final confirmatory output, then run the preregistered analysis and the figure-data export.
R=/root/aiemo/results/p4_confirm_v7; C=/root/aiemo/p4/decision_task_v0; PY=/root/aiemo/venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for m in mistral llama; do
  L=16
  while [ ! -f $R/confirm_v7_${m}_L${L}.json ] || [ ! -f $R/confirm_v7_${m}_L${L}.npz ]; do sleep 300; done
  sleep 120
  if [ -f $R/confirm_v7_summary_${m}.json ]; then echo "$m summary exists, skip"; continue; fi
  echo "$(date -u) analyze $m"
  cd $C && $PY confirm_v7_analyze.py $R $m && mv $R/confirm_v7_summary.json $R/confirm_v7_summary_${m}.json
  $PY export_confirm_v7_figdata.py $R $m
  echo "$(date -u) done $m"
done
