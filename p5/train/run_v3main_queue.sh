#!/bin/bash
# P5 plan v3 main experiment (confirmatory; preregistration p5/prereg/P5_v3_preregistration.md).
# Pilot-8 taught set; 4 valence-alignment levels (a100, a067, a033, a000) x forward / reversed, at a fixed assignment
# norm (design/v3_configs.py). One N per model and seed (random emotion-to-role map over the pilot-8 slot vectors,
# built from config_v3_a100_f), shared by all 8 C runs of that model and seed.
# New seeds 11, 12, 13 (the pilots used 1-3). Seed-major order, so each seed completes for all models before the next.
# Measurement: eF 20 + sF 30 + iso 12 directions, no grad. Hyper-parameters as in pilots 8-10.
# Starts only after $O/READY exists (created after the pilot-10 training check and the preregistration commit).
# Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5
export HF_HUB_OFFLINE=1
R=/root/aiemo/results
O=$R/p5_v3
MO=$R/p5_measure_v3
LOG=/root/aiemo/logs/p5_v3main_queue.log
PY=/root/aiemo/venv/bin/python
SF="sF:Anarchism,sF:BreadTube,sF:DunderMifflin,sF:HadToHurt,sF:IDontWorkHereLady,sF:INTP,sF:IncelsWithoutHate"
SF="$SF,sF:JordanPeterson,sF:Libertarian,sF:LifeProTips,sF:MurderedByWords,sF:Scotland,sF:ScottishFootball"
SF="$SF,sF:SelfAwarewolves,sF:SuicideWatch,sF:VoteBlue,sF:WatchPeopleDieInside,sF:Whatcouldgowrong"
SF="$SF,sF:awfuleverything,sF:btc,sF:cringepics,sF:deadbydaylight,sF:exchristian,sF:iamverysmart,sF:nyjets"
SF="$SF,sF:onguardforthee,sF:sabres,sF:tifu,sF:torontoraptors,sF:unitedkingdom"
FAM="--families=eF:,$SF,iso0,iso1"
CONDS="a100_f a000_f a067_f a033_f a100_r a000_r a067_r a033_r"
mkdir -p $O/data $MO
until [ -f $O/READY ]; do sleep 300; done
for m in llama8 mistral7 gemma9; do cp -n $R/p5_pilot9/hparams_$m.json $O/; done
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
one() {  # model cond(C tag or N) seed
  local m=$1 c=$2 s=$3 cfg tag cond
  if [ $c = N ]; then cfg=train_data/config_v3_a100_f.json; tag=N_s$s; cond=N
  else cfg=train_data/config_v3_$c.json; tag=C${c}_s$s; cond=C; fi
  [ -f $O/data/train_${tag}.jsonl ] || $PY train_data/build_train_v0.py $cfg $cond $s $O/data/train_${tag} 14000 train >> $LOG 2>&1
  [ -f $O/data/eval_${c}.jsonl ] || $PY train_data/build_train_v0.py $cfg $cond 101 $O/data/eval_${c} 2100 eval >> $LOG 2>&1
  bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
  echo "== train $m $tag start $(date)" >> $LOG
  $PY train/train_lora.py $m $O/data/train_${tag}.jsonl $O/data/eval_${c}.jsonl $cfg $s $O/${m}_${tag} $O/hparams_$m.json \
      > /root/aiemo/logs/p5_v3_${m}_${tag}.log 2>&1 || echo "FAILED train $m $tag" >> $LOG
  echo "== train $m $tag end $(date)" >> $LOG
  bash /root/aiemo/code/wait_gpu_free.sh $(need $m)
  echo "== measure $m $tag start $(date)" >> $LOG
  (cd measure && $PY measure_theta.py $m $O/${m}_${tag}.pt $MO/${m}_${tag} --no-grad $FAM \
      > /root/aiemo/logs/p5_measure_v3_${m}_${tag}.log 2>&1) || echo "FAILED measure $m $tag" >> $LOG
  echo "== measure $m $tag end $(date)" >> $LOG
}
for s in 11 12 13; do
  for m in llama8 mistral7 gemma9; do
    one $m N $s
    for c in $CONDS; do one $m $c $s; done
  done
  echo "SEED_DONE $s $(date)" >> $LOG
done
echo "V3MAIN_DONE $(date)" >> $LOG
