#!/bin/bash
# P5 linearity control (exploratory, approved by the PI on 12/31). Question: does the observed-D predictor
# sum_e K(u,e)+ D_e also predict the change of NON-emotion directions? If it does as well as for the untaught
# emotions, the S3 result follows from theta being close to linear in the direction, not from emotion learning.
# Directions (same construction and norm as eF, from P4 confirm_v7; not rebuilt):
#   30 sF (GoEmotions subreddit topics; seed 20261231 subset of the 59 whose name is no prefix of another name)
#   12 iso (isotropic random: iso0, iso1, iso10-iso19; prefix "iso1" selects iso1 and iso10-19)
# Runs per model: base, pilot 8 C s1 / N s1, pilot 9b C s1 (its N is pilot 8 N s1). No grad.
# Waits for free GPU memory; never touches other jobs.
cd /root/aiemo/p5/measure
export HF_HUB_OFFLINE=1
R=/root/aiemo/results
O=$R/p5_linctl
LOG=/root/aiemo/logs/p5_linctl_queue.log
PY=/root/aiemo/venv/bin/python
SF="sF:Anarchism,sF:BreadTube,sF:DunderMifflin,sF:HadToHurt,sF:IDontWorkHereLady,sF:INTP,sF:IncelsWithoutHate"
SF="$SF,sF:JordanPeterson,sF:Libertarian,sF:LifeProTips,sF:MurderedByWords,sF:Scotland,sF:ScottishFootball"
SF="$SF,sF:SelfAwarewolves,sF:SuicideWatch,sF:VoteBlue,sF:WatchPeopleDieInside,sF:Whatcouldgowrong"
SF="$SF,sF:awfuleverything,sF:btc,sF:cringepics,sF:deadbydaylight,sF:exchristian,sF:iamverysmart,sF:nyjets"
SF="$SF,sF:onguardforthee,sF:sabres,sF:tifu,sF:torontoraptors,sF:unitedkingdom"
FAM="--families=$SF,iso0,iso1"
mkdir -p $O
need() { [ $1 = gemma9 ] && echo 55000 || echo 45000; }
run() {  # model adapter out_name
  # adapters are re-uploaded after the container reset; wait until their checksums were verified
  [ $2 = none ] || until [ -f $O/ADAPTERS_READY ]; do sleep 120; done
  bash /root/aiemo/code/wait_gpu_free.sh $(need $1)
  echo "== $1 $3 start $(date)" >> $LOG
  $PY measure_theta.py $1 $2 $O/${1}_$3 --no-grad $FAM > /root/aiemo/logs/p5_linctl_${1}_$3.log 2>&1 \
    || echo "FAILED $1 $3" >> $LOG
  echo "== $1 $3 end $(date)" >> $LOG
}
for m in mistral7 gemma9 llama8; do
  run $m none base
  run $m $R/p5_pilot8/${m}_C_s1.pt C8_s1
  run $m $R/p5_pilot8/${m}_N_s1.pt N8_s1
  run $m $R/p5_pilot9/${m}_C9b_s1.pt C9b_s1
done
echo "LINCTL_DONE $(date)" >> $LOG
