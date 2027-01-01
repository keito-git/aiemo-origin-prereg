#!/bin/bash
# Re-measure the emotion-direction theta (eF, no grad) of Llama adapters whose original P5 records are not readable
# locally (iCloud-evicted; the server copies were lost with the container reset). Needed by the linearity control.
# First run: llama8 N8 s1, whose original record is readable, as a reproduction check with an adapter loaded.
# Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
R=/root/aiemo/results
O=$R/p5_eF_remeasure
LOG=/root/aiemo/logs/p5_eF_remeasure_queue.log
PY=/root/aiemo/venv/bin/python
mkdir -p $O
run() {  # model adapter out_name
  bash /root/aiemo/code/wait_gpu_free.sh 45000
  echo "== $1 $3 start $(date)" >> $LOG
  $PY measure_theta.py $1 $2 $O/${1}_$3 --no-grad --families=eF: > /root/aiemo/logs/p5_eF_remeasure_${1}_$3.log 2>&1 \
    || echo "FAILED $1 $3" >> $LOG
  echo "== $1 $3 end $(date)" >> $LOG
}
run llama8 $R/p5_pilot8/llama8_N_s1.pt N8_s1
run llama8 $R/p5_pilot8/llama8_C_s1.pt C8_s1
run llama8 $R/p5_pilot9/llama8_C9b_s1.pt C9b_s1
echo "EF_REMEASURE_DONE $(date)" >> $LOG
