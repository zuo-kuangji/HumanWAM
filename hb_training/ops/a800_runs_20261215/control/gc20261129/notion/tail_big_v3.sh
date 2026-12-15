#!/bin/bash
# 2026-11-30 v3, Notion plan A (user via hb训练部署: 「可以，就按你说的 A，先还是都优先 Notion 里的任务所需要的训练」).
# GR00T + Psi-Zero retrain on the 3-factor stall-trim data of the Notion tasks, COMMANDED hands (rule 11-27):
#   psi0_b7gv3c   Psi-Zero B7 green v3 (HF b7-green-clothes-hamper@1abfa3fd, 421 ep, mean 753.18) 28000, seed 292285
#   psi0_b6v7c    Psi-Zero B6 v7 (HF b6-pedal-bin@64e19a4d, 542 ep, mean 594.83) 22000, seed 292285
#   groot_b7gv3c  GR00T B7 green v3 28000, seed 42
#   groot_b6v7c   GR00T B6 v7 22000, seed 42
# steps = ceil1000(20000 x mean frames / 544.33); 2 nodes x 8 x 32 = 512, no accumulation; checkpoints by the 11-30 rule
# (control/save-override: ~60 % / ~80 % rounded to 1000 + last, best after half); in-training MSE keys b6v7c / b7gv3c
# (eval-action-mse caches, layout g1cmd); early stop es_watch (runs.json). Longest first: each pair leader claims the
# first READY unclaimed item (mkdir locks), so the two pairs never take the same item.
# Exec'd by every rank's relay through tail_big_v2.sh (which now only execs this file). tail/cancel3 aborts.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
C2=$G/control/gc20261129; T=$C2/tail; NN=$C2/notion; mkdir -p $T
RK=${RANK:?DLC RANK missing}
case $RK in 0|1) PAIR=01 LO=0 ;; 2|3) PAIR=23 LO=2 ;; *) exit 0 ;; esac
NR=$((RK - LO))
exec >> $T/node-$RK.log 2>&1
log() { echo "$(date -u) rank $RK tail3 $*" | tee -a $C2/swap.log; }
# 2026-11-30 (user via hb训练部署: the small models come first; big models keep the GPU utilization up): the experimental small
# models (notion/exp_small.sh, capped at 0.45 x 80 GB, next to GR00T only) share the GPUs -> "free" = every GPU < 40 GB used
gpus_free() { for i in $(seq 90); do [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 40000')" ] && return 0; sleep 10; done; return 1; }
# start this node's small models (notion/exp/plan-rank<R>: "<job> <gpu> <frac>" lines) unless done or already running
start_small() {
  [ -s $NN/exp/plan-rank$RK ] || return 0
  while read -r job gpu frac; do
    [ -n "$job" ] || continue
    ls $NN/exp/active-$job-rank* > /dev/null 2>&1 && continue
    log "start small model $job on GPU $gpu (cap $frac)"
    setsid nohup bash $NN/exp_small.sh $job $gpu $frac > /dev/null 2>&1 < /dev/null &
  done < $NN/exp/plan-rank$RK
}
small_left() { ls $NN/exp/active-*-rank$LO $NN/exp/active-*-rank$((LO + 1)) > /dev/null 2>&1; }
log "start pair $PAIR (tail_big_v3, Notion plan A)"
gpus_free; start_small
# GR00T first (~29 GB per GPU leaves room for the small models; Psi-Zero ~69 GB does not); Psi-Zero only when the pair has no small model left
ITEMS="groot_b7gv3c groot_b6v7c psi0_b7gv3c psi0_b6v7c"
ready() {
  case $1 in
    psi0_*)  [ -f $NN/psi0-data.ok ] && [ -f $G/psi0-data/${1#psi0_}/hb-view-receipt.json ] && ! small_left ;;
    groot_*) [ -f $NN/groot-data.ok ] && [ -f $G/groot-data/${1#groot_}/hb-dataset-receipt.json ] ;;
  esac
}
choose() {  # leader only: prints the claimed item or "none"; waits up to 24 h for an unclaimed item to become ready
  for k in $(seq 1440); do
    left=0
    for it in $ITEMS; do
      [ -d $T/claim3-$it ] && continue; left=1
      ready $it && mkdir $T/claim3-$it 2>/dev/null && { echo "$PAIR $(date -u)" > $T/claim3-$it/by; echo $it; return; }
    done
    [ $left = 0 ] && break
    [ $((k % 30)) = 1 ] && log "waiting for a ready item" >&2
    sleep 60
  done
  echo none
}
run_item() {
  local it=$1 task port steps
  unset HB_DELAY_PROB
  case $it in
    *_b6v7c) task=b6v7c steps=22000 ;;
    *_b7gv3c) task=b7gv3c steps=28000 ;;
  esac
  case $it in
    groot_*)
      [ $task = b6v7c ] && port=30997 || port=30995
      export HB_STEPS=$steps HB_SAVE=1000 HB_INLOOP_TASK=$task   # save list + best from control/save-override/groot-$task
      if [ $PAIR = 01 ]; then bash $G/hb_groot/groot_pair2x32_g1_scaled.sh $task none $port $port
      else bash $G/hb_groot/groot_pair2x32_g1_scaled.sh none $task $port $port; fi ;;
    psi0_*)
      [ $task = b6v7c ] && port=30993 || port=30991
      export HB_FIXED_STEPS=$steps HB_CKPT_SAVE=$((steps / 10)) HB_INLOOP_TASK=$task   # list + best: control/save-override/psi0-$task
      local MF=$G/psi0-runs/.notion-$task-master-addr
      if [ $NR = 0 ]; then
        IP=$(hostname -I | awk '{print $1}'); echo "$IP $(date +%s)" > $MF
        bash $G/hb_b512/psi0_multi.sh $task 2 0 $IP $port 32
      else
        for i in $(seq 180); do [ -s $MF ] && [ "$(cut -d' ' -f2 $MF)" -ge $(($(date +%s) - 900)) ] && break; sleep 5; done
        sleep 20; bash $G/hb_b512/psi0_multi.sh $task 2 1 "$(cut -d' ' -f1 $MF)" $port 32
      fi ;;
  esac
}
n=0
while true; do
  n=$((n + 1)); CH=$T/choice3-$PAIR-$n
  if [ $NR = 0 ]; then it=$(choose); echo "$it $(date +%s)" > $CH
  else
    until [ -s $CH ]; do [ -f $T/cancel3 ] && exit 0; sleep 10; done; it=$(cut -d' ' -f1 $CH)
  fi
  [ "$it" = none ] && break
  [ -f $T/cancel3 ] && { log cancelled; exit 0; }
  log "item $n: $it"
  run_item $it; rc=$?
  log "item $n: $it exit $rc"
  gpus_free
done
date -u > $T/done3-$PAIR-$NR; log "pair $PAIR: no Notion item left; waiting for the other pair"
until [ -f $T/done3-01-0 ] && [ -f $T/done3-01-1 ] && [ -f $T/done3-23-0 ] && [ -f $T/done3-23-1 ]; do
  [ -f $T/cancel3 ] && exit 0; sleep 60
done
log "both pairs done -> relay continues"
exit 0
