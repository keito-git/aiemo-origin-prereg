#!/bin/bash
# P5 pilot 10 (exploratory, plan v3 draft): graded valence alignment at a fixed taught set and fixed strength.
# Assignment cos(phi) C_9b + sin(phi) C_8 (config_pilot10_m48 / _m71; the ends phi = 0 and 90 deg are pilots 9b and 8).
# Question: do the two middle levels train, and is the taught-emotion D of the same size across levels?
# Mistral only, C condition, seed 1; N is pilot 8 N s1. Settings as in run_pilot9_queue.sh (hparams of pilot 9).
# Measurement: eF 20 + sF 30 + iso 12 directions (as the linearity control), no grad.
# Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
R=/root/aiemo/results
O=$R/p5_pilot10
MO=$R/p5_measure10
LOG=/root/aiemo/logs/p5_pilot10_queue.log
PY=/root/aiemo/venv/bin/python
SF="sF:Anarchism,sF:BreadTube,sF:DunderMifflin,sF:HadToHurt,sF:IDontWorkHereLady,sF:INTP,sF:IncelsWithoutHate"
SF="$SF,sF:JordanPeterson,sF:Libertarian,sF:LifeProTips,sF:MurderedByWords,sF:Scotland,sF:ScottishFootball"
SF="$SF,sF:SelfAwarewolves,sF:SuicideWatch,sF:VoteBlue,sF:WatchPeopleDieInside,sF:Whatcouldgowrong"
SF="$SF,sF:awfuleverything,sF:btc,sF:cringepics,sF:deadbydaylight,sF:exchristian,sF:iamverysmart,sF:nyjets"
SF="$SF,sF:onguardforthee,sF:sabres,sF:tifu,sF:torontoraptors,sF:unitedkingdom"
FAM="--families=eF:,$SF,iso0,iso1"
m=mistral7
mkdir -p $O/data $MO
cp -n $R/p5_pilot9/hparams_$m.json $O/
for x in m48 m71; do
  CFG=train_data/config_pilot10_$x.json
  $PY train_data/build_train_v0.py $CFG C 1 $O/data/train_C10${x}_s1 14000 train >> $LOG 2>&1
  $PY train_data/build_train_v0.py $CFG C 101 $O/data/eval_C10${x} 2100 eval >> $LOG 2>&1
done
for x in m48 m71; do
  CFG=train_data/config_pilot10_$x.json
  bash /root/aiemo/code/wait_gpu_free.sh 45000
  echo "== train $m C10$x s1 start $(date)" >> $LOG
  $PY train/train_lora.py $m $O/data/train_C10${x}_s1.jsonl $O/data/eval_C10${x}.jsonl $CFG 1 $O/${m}_C10${x}_s1 $O/hparams_$m.json \
      > /root/aiemo/logs/p5_pilot10_${m}_C10${x}_s1.log 2>&1 || echo "FAILED train $m C10$x" >> $LOG
  echo "== train $m C10$x s1 end $(date)" >> $LOG
  bash /root/aiemo/code/wait_gpu_free.sh 45000
  echo "== measure $m C10$x s1 start $(date)" >> $LOG
  (cd measure && $PY measure_theta.py $m $O/${m}_C10${x}_s1.pt $MO/${m}_C10${x}_s1 --no-grad $FAM \
      > /root/aiemo/logs/p5_measure10_${m}_C10${x}_s1.log 2>&1) || echo "FAILED measure $m C10$x" >> $LOG
  echo "== measure $m C10$x s1 end $(date)" >> $LOG
done
echo "PILOT10_DONE $(date)" >> $LOG
