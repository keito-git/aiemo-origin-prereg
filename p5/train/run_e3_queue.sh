#!/bin/bash
# P5 plan v3 experiment 3 (confirmatory; preregistration P5_v3_exp3_preregistration.md).
# Three taught sets (s1, s2 chosen by design/exp3_sets.py; p7 = pilot-7 set) x valence-aligned (al) / non-aligned (na)
# slot permutation, equal Frobenius norm. One N per set, model and seed (random emotion-to-role map over the same slot
# vectors, built from config_e3_<set>_al), shared by the al and na runs of that set, model and seed.
# Seeds 21, 22 (new). Seed-major order. Measurement as in the main experiment: eF 20 + sF 30 + iso 12, no grad.
# Starts only after the main experiment has finished (V3MAIN_DONE) and $O/READY exists.
# Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
R=/root/aiemo/results
O=$R/p5_e3
MO=$R/p5_measure_e3
LOG=/root/aiemo/logs/p5_e3_queue.log
PY=/root/aiemo/venv/bin/python
SF="sF:Anarchism,sF:BreadTube,sF:DunderMifflin,sF:HadToHurt,sF:IDontWorkHereLady,sF:INTP,sF:IncelsWithoutHate"
SF="$SF,sF:JordanPeterson,sF:Libertarian,sF:LifeProTips,sF:MurderedByWords,sF:Scotland,sF:ScottishFootball"
SF="$SF,sF:SelfAwarewolves,sF:SuicideWatch,sF:VoteBlue,sF:WatchPeopleDieInside,sF:Whatcouldgowrong"
SF="$SF,sF:awfuleverything,sF:btc,sF:cringepics,sF:deadbydaylight,sF:exchristian,sF:iamverysmart,sF:nyjets"
SF="$SF,sF:onguardforthee,sF:sabres,sF:tifu,sF:torontoraptors,sF:unitedkingdom"
FAM="--families=eF:,$SF,iso0,iso1"
mkdir -p $O/data $MO
until grep -q V3MAIN_DONE /root/aiemo/logs/p5_v3main_queue.log 2>/dev/null && [ -f $O/READY ]; do sleep 300; done
for m in llama8 mistral7 gemma9; do cp -n $R/p5_pilot9/hparams_$m.json $O/; done
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
one() {  # model set level(al|na|N) seed
  local m=$1 st=$2 c=$3 s=$4 cfg tag cond ev
  if [ $c = N ]; then cfg=train_data/config_e3_${st}_al.json; tag=${st}_N_s$s; cond=N; ev=${st}_N
  else cfg=train_data/config_e3_${st}_$c.json; tag=${st}_C${c}_s$s; cond=C; ev=${st}_$c; fi
  [ -f $O/data/train_${tag}.jsonl ] || $PY train_data/build_train_v0.py $cfg $cond $s $O/data/train_${tag} 14000 train >> $LOG 2>&1
  [ -f $O/data/eval_${ev}.jsonl ] || $PY train_data/build_train_v0.py $cfg $cond 101 $O/data/eval_${ev} 2100 eval >> $LOG 2>&1
  bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
  echo "== train $m $tag start $(date)" >> $LOG
  $PY train/train_lora.py $m $O/data/train_${tag}.jsonl $O/data/eval_${ev}.jsonl $cfg $s $O/${m}_${tag} $O/hparams_$m.json \
      > /root/aiemo/logs/p5_e3_${m}_${tag}.log 2>&1 || echo "FAILED train $m $tag" >> $LOG
  echo "== train $m $tag end $(date)" >> $LOG
  bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
  echo "== measure $m $tag start $(date)" >> $LOG
  (cd measure && $PY measure_theta.py $m $O/${m}_${tag}.pt $MO/${m}_${tag} --no-grad $FAM \
      > /root/aiemo/logs/p5_measure_e3_${m}_${tag}.log 2>&1) || echo "FAILED measure $m $tag" >> $LOG
  echo "== measure $m $tag end $(date)" >> $LOG
}
for s in 21 22; do
  for m in llama8 mistral7 gemma9; do
    for st in s1 s2 p7; do
      one $m $st N $s; one $m $st al $s; one $m $st na $s
    done
  done
  echo "SEED_DONE $s $(date)" >> $LOG
done
echo "E3_DONE $(date)" >> $LOG
