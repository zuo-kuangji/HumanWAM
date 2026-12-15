#!/bin/bash
# 2026-11-30 user (plan B): when FastWAM's b8cmd data is ready, stop Psi-Zero A15 v3 right after a complete checkpoint
# (13200 expected ~16:50 CST; it resumes from there later) and GR00T A15 v3 (no checkpoint before 13000: restarts from
# scratch later), and end the tail scripts (tail/cancel) so every relay goes on to the queue item fastwam_cont_b8cmd.sh.
# Runs once on master-0: setsid nohup bash stop_for_fwb8.sh &   Log: control/gc20261129/fwb8/stop.log
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
C2=$G/control/gc20261129; S=$C2/fwb8; OK=$G/fastwam/data/b8cmd/meta/hb_cmd_hands.ok
exec >> $S/stop.log 2>&1; exec 9> /tmp/hb_stop_fwb8.lock; flock -n 9 || exit 0
log() { echo "$(date -u) stop_for_fwb8 $*" | tee -a $C2/swap.log; }
log start
until [ -f $OK ]; do [ -f $S/cancel ] && { log cancelled; exit 0; }; sleep 30; done
log "data ready: $(cat $OK)"
CK=$(ls -d $G/psi0-runs/a15v3/b512/train/finetune/*/checkpoints | head -1)
full() {  # newest checkpoint step that has the complete resume state (16 random_states + optimizer + scheduler)
  for d in $(ls -d $CK/ckpt_* 2>/dev/null | sort -t_ -k2 -n -r); do
    n=$(ls $d/random_states_*.pkl 2>/dev/null | wc -l)
    if [ "$n" = 16 ] && [ -f $d/optimizer.bin ] && [ -f $d/scheduler.bin ] && [ $(( $(date +%s) - $(stat -c %Y $d/random_states_0.pkl) )) -ge 60 ]; then
      basename $d | cut -d_ -f2; return; fi
  done; echo 0; }
DEADLINE=$(date -d '2026-11-30T10:30:00Z' +%s)   # 18:30 CST at the latest
until [ "$(full)" -ge 13200 ] || [ $(date +%s) -ge $DEADLINE ]; do [ -f $S/cancel ] && { log cancelled; exit 0; }; sleep 30; done
STEP=$(full); log "Psi-Zero A15 v3 newest complete checkpoint: ckpt_$STEP"
echo "$STEP" > $S/psi0_a15v3_resume_step
date -u > $C2/tail/cancel
TS=$(date -u +%Y%m%dT%H%M%S)
echo 'hb_train\.py.*psi0-runs/a15v3/b512/train' > $G/control/kill-fwb8-psi0a15v3-$TS.req
echo 'hb_launch\.py.*groot-runs-2x32/a15v3/production' > $G/control/kill-fwb8-groota15v3-$TS.req
log "tail/cancel + kill requests kill-fwb8-*-$TS written (Psi-Zero A15 v3 resumes from $STEP; GR00T A15 v3 restarts from 0)"
for i in $(seq 60); do
  [ $(ls $G/control/kill-fwb8-*-$TS.req.done-node-* 2>/dev/null | wc -l) -ge 8 ] && break; sleep 10
done
log "kill requests done on $(ls $G/control/kill-fwb8-*-$TS.req.done-node-* 2>/dev/null | wc -l) / 8 (node x request)"
