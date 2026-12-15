#!/bin/bash
# 2026-11-29 user (option A, via hb训练部署 ~22:00): after GR00T A17, ranks 0,1 take over 2 small jobs each from ranks 2,3:
# rank 0 flash_a17f0 + flash_a18f0 (from rank 2), rank 1 fm_basketv2 + fm_b6v7 (from rank 3); 2 jobs per node, so every
# job gets half a node of cores (repin.sh also re-pins the jobs left on ranks 2,3).
# No step is lost: a job moves right after its next save (train_state.pt; hb_baselines resumes only from a save point)
# and its in-loop evaluation after that save: it is stopped on its node by a nodectl kill request (control/kill-*.req,
# executed by every node), and once stopped, pool_one.sh resumes it here (--resume, same seed / batch / workers /
# schedule: an interrupted run, not a continuation). A job that is not training anywhere starts here at once.
C=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/notion-small-20261128
G=$(dirname $(dirname $C)); RK=${RANK:?DLC RANK missing}
case $RK in 0) JOBS="flash_a17f0 flash_a18f0" ;; 1) JOBS="fm_basketv2 fm_b6v7" ;; *) exit 0 ;; esac
log() { echo "$(date -u) rank $RK move $*" | tee -a $C/pool.log; }
age() { echo $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || echo 0) )); }
(setsid nohup bash $C/repin.sh > /dev/null 2>&1 < /dev/null &)
move() {
  local J=$1 n=$2 OUT t0 st id k
  OUT=$(J=$J; source $C/jobs.sh > /dev/null; echo $OUT); t0=$(date +%s)
  log "$J: waiting for its next save ($OUT)"
  while true; do
    [ -f $OUT/A800_DONE ] && { log "$J: finished before the move"; return 0; }
    [ -f $C/STOP-$J ] && { log "$J: STOP file"; return 0; }
    st=$(stat -c %Y $OUT/train_state.pt 2>/dev/null || echo 0)
    [ $st -gt $t0 ] && break
    [ $(age $OUT/train_log.jsonl) -gt 900 ] && { log "$J: not training anywhere (train_log idle 15 min)"; break; }
    sleep 30
  done
  if [ $(age $OUT/train_log.jsonl) -le 900 ]; then
    # the in-loop evaluation that follows the save (one every 250 steps), at most 20 min
    for k in $(seq 40); do [ $(stat -c %Y $OUT/logs/inloop-mse.jsonl 2>/dev/null || echo 0) -gt $st ] && break; sleep 30; done
    id=kill-mv-$J-$(date -u +%Y%m%dT%H%M%S)
    echo "baselines/train\.py .*--out $OUT( |\$)" > $G/control/$id.req
    log "$J: saved at $(date -u -d @$st +%FT%TZ), stop request $id"
    for k in $(seq 90); do
      [ $(ls $G/control/$id.done-node-* 2>/dev/null | wc -l) -ge 4 ] && break
      [ $k -gt 18 ] && [ $(age $OUT/train_log.jsonl) -gt 180 ] && break
      sleep 10
    done
    [ $(age $OUT/train_log.jsonl) -lt 60 ] && { log "$J: still writing its log after the stop request: NOT moved"; return 1; }
  fi
  [ -f $OUT/A800_DONE ] && { log "$J: A800_DONE"; return 0; }
  for k in $(seq 60); do flock -n $OUT/.pool.lock true && break; sleep 10; done
  log "$J: resumes here (slot $n of 2)"
  bash $C/pool_one.sh $J $n 2
}
n=0; for J in $JOBS; do move $J $n & n=$((n + 1)); sleep 5; done
wait
log "both jobs of this node ended"
