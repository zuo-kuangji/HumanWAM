#!/bin/bash
# 2026-11-30 (plan B): after FastWAM b8cmd, every rank's relay execs this from hold_after_fwb8_20261130.sh
# (control/after-fwb8-20261130.go). Ranks 0,1: Psi-Zero A15 v3 resumes from its newest complete checkpoint (13200 expected;
# psi0_multi.sh resumes from "latest"); ranks 2,3: GR00T A15 v3 again from scratch (its first run had no checkpoint).
# Then each pair goes back to the queue tail (tail_big_v2.sh: the same item order, no initial wait). resume-cancel aborts.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
C2=$G/control/gc20261129; T=$C2/tail; S=$C2/fwb8
RK=${RANK:?}; case $RK in 0|1) PAIR=01 LO=0 ;; 2|3) PAIR=23 LO=2 ;; *) exit 0 ;; esac
NR=$((RK - LO))
exec >> $S/resume-node-$RK.log 2>&1
log() { echo "$(date -u) rank $RK resume $*" | tee -a $C2/swap.log; }
[ -f $S/resume-cancel ] && { log cancelled; exit 0; }
log "start pair $PAIR"
for i in $(seq 90); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
unset HB_DELAY_PROB
if [ $PAIR = 01 ]; then
  R=$G/psi0-runs/a15v3/b512
  [ $NR = 0 ] && rm -f $R/logs/prod-node-*.exit   # so es_watch keeps watching the resumed run
  export HB_FIXED_STEPS=22000 HB_CKPT_SAVE=2200 HB_INLOOP_TASK=a15v3
  MF=$G/psi0-runs/.resume-a15v3-master-addr; T0=$(date +%s)
  if [ $NR = 0 ]; then
    IP=$(hostname -I | awk '{print $1}'); echo "$IP $T0" > $MF
    log "Psi-Zero a15v3 resume (from $(cat $S/psi0_a15v3_resume_step 2>/dev/null)) master $IP"
    bash $G/hb_b512/psi0_multi.sh a15v3 2 0 $IP 30951 32; rc=$?
  else
    for i in $(seq 180); do [ -s $MF ] && [ "$(cut -d' ' -f2 $MF)" -ge $((T0 - 900)) ] && break; sleep 5; done
    sleep 20; bash $G/hb_b512/psi0_multi.sh a15v3 2 1 "$(cut -d' ' -f1 $MF)" 30951 32; rc=$?
  fi
  log "Psi-Zero a15v3 resume exit $rc"
else
  R=$G/groot-runs-2x32/a15v3
  if [ $NR = 0 ]; then
    [ -d $R ] && [ ! -f $R/production-complete.json ] && mv $R $R.killed-20261130 && log "old GR00T a15v3 run moved to a15v3.killed-20261130"
    rmdir $T/claim-psi0_c6v2 2>/dev/null; rm -f $T/claim-psi0_c6v2/by; rmdir $T/claim-psi0_c6v2 2>/dev/null   # claimed only while cancelling
    date -u > $S/groot-moved
  else
    for i in $(seq 120); do [ -f $S/groot-moved ] && break; sleep 5; done
  fi
  export HB_STEPS=22000 HB_SAVE=2200 HB_INLOOP_TASK=a15v3   # the save-override file sets 13000 / 18000 / 22000 + best
  log "GR00T a15v3 from scratch"
  if [ $NR = 0 ]; then sleep 5; fi
  bash $G/hb_groot/groot_pair2x32_h2_scaled.sh none a15v3 30961 30961; rc=$?
  log "GR00T a15v3 exit $rc"
fi
for i in $(seq 90); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
log "back to the queue tail"
exec bash $C2/tail_big_v2.sh
