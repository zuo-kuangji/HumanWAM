#!/bin/bash
# 2026-11-30 v2 (resumed after FastWAM b8cmd; no initial wait, cancel file tail/cancel2). Queue tail, 2-node part (user 11-29: small models before big ones, the extra-long last; big-model steps =
# ceil1000(base x mean frames / 544.33), GR00T / Psi-Zero base 20000, FastWAM 40000, no floor; 3-factor trimmed data only).
# Exec'd by every rank's relay from hold_after_small_20261128.sh (control/after-small-20261128.go). Each pair first waits
# for its running Psi-Zero job (ranks 0,1: A15 v3, y01_psi0_a15.sh; ranks 2,3: A22, y_psi0.sh), then takes the first
# READY and unclaimed item in this order (claims are mkdir locks, so the two pairs never take the same item):
#   groot_a15v3  GR00T A15 v3 22000 (20000 x 575.11 / 544.33), save every 2200 (has 17600 = 80 % and 22000), seed 42
#   groot_c6v2   GR00T C6 v2 77000 (20000 x 2068.53 / 544.33), save every 7700 -- gate: groot-c6v2.ok + launcher (G1 cmd hands)
#   psi0_c6v2    Psi-Zero C6 v2 77000, save every 7700 (has 61600 = 80 % and 77000), seed 292285
# Extra save points beyond "last + ~80 %" serve the early stop (es_watch keeps the lowest-MSE checkpoint).
# When no unclaimed item is left the pair writes tail/done-<pair> and waits for the other pair; then every rank exits 0 and
# the relay goes on to the 4-node FastWAM items of gq/queue.txt. tail/cancel aborts.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
C2=$G/control/gc20261129; T=$C2/tail; N=$G/newtask-20261129; mkdir -p $T
RK=${RANK:?DLC RANK missing}
case $RK in 0|1) PAIR=01 LO=0 ;; 2|3) PAIR=23 LO=2 ;; *) exit 0 ;; esac
NR=$((RK - LO))
exec >> $T/node-$RK.log 2>&1
log() { echo "$(date -u) rank $RK tail $*" | tee -a $C2/swap.log; }
gpus_free() { for i in $(seq 90); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0; sleep 10; done; return 1; }
log "start pair $PAIR (tail_big_v2)"
gpus_free; log "v2 (2026-11-30, after FastWAM b8cmd): back in the queue tail"
ITEMS="groot_a15v3 groot_c6v2 psi0_c6v2"
ready() {
  case $1 in
    groot_a15v3) [ -f $N/groot-a15v3.ok ] && [ -f $N/cache-a15v3.ok ] ;;
    groot_c6v2)  [ -f $N/groot-c6v2.ok ] && [ -f $N/cache-c6v2.ok ] && [ -f $G/hb_groot/groot_c6v2_tail.sh ] ;;
    psi0_c6v2)   [ -f $N/psi0-c6v2.ok ] && [ -f $N/cache-c6v2.ok ] ;;
  esac
}
choose() {  # leader only: prints the claimed item or "none"; waits up to 3 h for an unclaimed item to become ready
  for k in $(seq 180); do
    left=0
    for it in $ITEMS; do
      [ -d $T/claim-$it ] && continue; left=1
      ready $it && mkdir $T/claim-$it 2>/dev/null && { echo "$PAIR $(date -u)" > $T/claim-$it/by; echo $it; return; }
    done
    [ $left = 0 ] && break
    [ $((k % 30)) = 1 ] && log "waiting for a ready item" >&2
    sleep 60
  done
  echo none
}
run_item() {
  local it=$1 port
  unset HB_DELAY_PROB
  case $it in
    groot_a15v3)
      export HB_STEPS=22000 HB_SAVE=2200 HB_INLOOP_TASK=a15v3; port=30961
      if [ $PAIR = 01 ]; then bash $G/hb_groot/groot_pair2x32_h2_scaled.sh a15v3 none $port $port
      else bash $G/hb_groot/groot_pair2x32_h2_scaled.sh none a15v3 $port $port; fi ;;
    groot_c6v2)
      export HB_STEPS=77000 HB_SAVE=7700 HB_INLOOP_TASK=c6v2; port=30981
      bash $G/hb_groot/groot_c6v2_tail.sh $PAIR $port ;;
    psi0_c6v2)
      export HB_FIXED_STEPS=77000 HB_CKPT_SAVE=7700 HB_INLOOP_TASK=c6v2; port=30971
      local MF=$G/psi0-runs/.tail-c6v2-master-addr
      if [ $NR = 0 ]; then
        IP=$(hostname -I | awk '{print $1}'); echo "$IP $(date +%s)" > $MF
        bash $G/hb_b512/psi0_multi.sh c6v2 2 0 $IP $port 32
      else
        for i in $(seq 180); do [ -s $MF ] && [ "$(cut -d' ' -f2 $MF)" -ge $(($(date +%s) - 900)) ] && break; sleep 5; done
        sleep 20; bash $G/hb_b512/psi0_multi.sh c6v2 2 1 "$(cut -d' ' -f1 $MF)" $port 32
      fi ;;
  esac
}
n=0
while true; do
  n=$((n + 1)); CH=$T/choice2-$PAIR-$n
  if [ $NR = 0 ]; then it=$(choose); echo "$it $(date +%s)" > $CH
  else
    until [ -s $CH ]; do [ -f $T/cancel2 ] && exit 0; sleep 10; done; it=$(cut -d' ' -f1 $CH)
  fi
  [ "$it" = none ] && break
  [ -f $T/cancel2 ] && { log cancelled; exit 0; }
  log "item $n: $it"
  run_item $it; rc=$?
  log "item $n: $it exit $rc"
  gpus_free
done
date -u > $T/done2-$PAIR-$NR; log "pair $PAIR: no item left; waiting for the other pair before the 4-node FastWAM items"
until [ -f $T/done2-01-0 ] && [ -f $T/done2-01-1 ] && [ -f $T/done2-23-0 ] && [ -f $T/done2-23-1 ]; do
  [ -f $T/cancel2 ] && exit 0; sleep 60
done
log "both pairs done -> relay continues"
exit 0
