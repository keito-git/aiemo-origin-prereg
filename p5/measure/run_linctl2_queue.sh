#!/bin/bash
# P5 linearity control, seed-2 extension (exploratory; plan in memo section 18, written before the results).
# Same directions as run_linctl_queue.sh (30 sF + 12 iso). Also re-measures eF theta of two Llama adapters whose
# original records are unreadable locally (needed by the base-theta comparison).
# Starts after the eF re-measure queue and after the adapter checksums were verified; waits for free GPU memory.
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
R=/root/aiemo/results
LOG=/root/aiemo/logs/p5_linctl2_queue.log
PY=/root/aiemo/venv/bin/python
SF="sF:Anarchism,sF:BreadTube,sF:DunderMifflin,sF:HadToHurt,sF:IDontWorkHereLady,sF:INTP,sF:IncelsWithoutHate"
SF="$SF,sF:JordanPeterson,sF:Libertarian,sF:LifeProTips,sF:MurderedByWords,sF:Scotland,sF:ScottishFootball"
SF="$SF,sF:SelfAwarewolves,sF:SuicideWatch,sF:VoteBlue,sF:WatchPeopleDieInside,sF:Whatcouldgowrong"
SF="$SF,sF:awfuleverything,sF:btc,sF:cringepics,sF:deadbydaylight,sF:exchristian,sF:iamverysmart,sF:nyjets"
SF="$SF,sF:onguardforthee,sF:sabres,sF:tifu,sF:torontoraptors,sF:unitedkingdom"
until grep -q EF_REMEASURE_DONE /root/aiemo/logs/p5_eF_remeasure_queue.log 2>/dev/null; do sleep 120; done
until [ -f $R/p5_linctl/ADAPTERS_READY2 ]; do sleep 120; done
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
run() {  # model adapter out_stem families
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== $1 $(basename $3) start $(date)" >> $LOG
  $PY measure_theta.py $1 $2 $3 --no-grad --families=$4 > /root/aiemo/logs/p5_linctl2_${1}_$(basename $3).log 2>&1 \
    || echo "FAILED $1 $(basename $3)" >> $LOG
  echo "== $1 $(basename $3) end $(date)" >> $LOG
}
run llama8 $R/p5_pilot9/llama8_C9a_s1.pt $R/p5_eF_remeasure/llama8_C9a_s1 eF:
run llama8 $R/p5_pilot8/llama8_N_s2.pt $R/p5_eF_remeasure/llama8_N8_s2 eF:
run gemma9 $R/p5_pilot9/gemma9_C9b_s2.pt $R/p5_linctl/gemma9_C9b_s2 "$SF,iso0,iso1"
run llama8 $R/p5_pilot9/llama8_C9b_s2.pt $R/p5_linctl/llama8_C9b_s2 "$SF,iso0,iso1"
run mistral7 $R/p5_pilot8/mistral7_C_s2.pt $R/p5_linctl/mistral7_C8_s2 "$SF,iso0,iso1"
run gemma9 $R/p5_pilot8/gemma9_C_s2.pt $R/p5_linctl/gemma9_C8_s2 "$SF,iso0,iso1"
echo "LINCTL2_DONE $(date)" >> $LOG
