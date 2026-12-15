#!/bin/bash
# 2026-11-28 user (via hb训练部署, "赶紧"): run one B5 single-GPU job (act | fmdit) BESIDE the big relay job on the same GPU.
# hb_relay.sh starts an item only when the node has NO compute process, so this job may run only while a big job is on
# its GPU: started after a big job has been there for 3 checks (90 s), stopped at once (process group TERM, KILL after 60 s)
# when the big job leaves or the relay item is done; restarted with --resume (exact, train_state.pt at the 6 save points).
# Usage on a node: setsid nohup bash side.sh <act|fmdit> <gpu> > /dev/null 2>&1 < /dev/null &
L=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/b5c-20261128
source $L/args.sh; W=$P/Humanoid_benchmark-bai-7a497d3; J=$1; GPU=$2; MINFREE=${HB_SIDE_MINFREE:-30000}
if [ $J = act ]; then A=("${ACT_ARGS[@]}"); OUT=$ACT_OUT; else A=("${FMDIT_ARGS[@]}"); OUT=$FMDIT_OUT; fi
case $(hostname) in *master-0) RK=0 ;; *worker-0) RK=1 ;; *worker-1) RK=2 ;; *worker-2) RK=3 ;; *) exit 9 ;; esac
exec >> $L/side-$J.log 2>&1; exec 9> /tmp/hb_side_b5c_$J.lock; flock -n 9 || { echo "$(date -u) already running"; exit 0; }
log() { echo "$(date -u) $J rank $RK gpu $GPU: $*"; }
log "watcher start"
until [ -f $L/prep.ok ]; do [ -f $L/prep.failed ] && { log "prep failed"; exit 3; }; sleep 30; done
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT -u ROLE_RANK"
PGID=""; seen=0; gone=0; fails=0; mkdir -p $OUT/logs
others() { nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | while read -r p; do
             [ -n "$p" ] || continue; [ -n "$PGID" ] && [ "$(ps -o pgid= -p $p 2>/dev/null | tr -d ' ')" = "$PGID" ] && continue; echo $p; done; }
item_done() { K=$(cat $G/relay/pos-node-$RK); [ -f $G/relay/item-$K-done-node-$RK ]; }
stop_job() { [ -n "$PGID" ] || return; log "stop ($1) pgid $PGID"; kill -TERM -$PGID 2>/dev/null
  for i in $(seq 60); do kill -0 -$PGID 2>/dev/null || break; sleep 1; done; kill -KILL -$PGID 2>/dev/null; wait 2>/dev/null; PGID=""; }
while true; do
  if [ -f $OUT/A800_DONE ]; then log "done"; exit 0; fi
  if [ -n "$PGID" ] && ! kill -0 -$PGID 2>/dev/null; then
    wait $CPID; rc=$?; PGID=""
    if [ $rc = 0 ]; then
      date -u > $OUT/A800_DONE; log "finished rc 0 -> A800_DONE"; exit 0; fi
    fails=$((fails + 1)); log "exited rc $rc (fail $fails)"; [ $fails -ge 3 ] && { log "giving up"; exit 4; }
  fi
  n=$(others | wc -l)
  if [ $n -gt 0 ] && ! item_done; then seen=$((seen + 1)); gone=0; else gone=$((gone + 1)); seen=0; fi
  if [ -n "$PGID" ] && [ $gone -ge 1 ]; then stop_job "big job left or relay item done"; fi
  if [ -z "$PGID" ] && [ $seen -ge 3 ]; then
    free=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free" -ge $MINFREE ]; then
      RES=""; [ -f $OUT/train_state.pt ] && RES=--resume
      git -C $W rev-parse HEAD > $OUT/code_commit.txt 2>/dev/null; [ -f $W/HB_CODE_COMMIT ] && cp $W/HB_CODE_COMMIT $OUT/code_commit.txt
      echo "Aliyun PAI DLC A800 80 GB, 1 GPU (rank $RK GPU $GPU) shared with the relay's big job, $(date -u +%FT%TZ)" >> $OUT/hardware.txt
      log "start $RES (free ${free} MiB, big pids $(others | tr '\n' ' '))"
      cd $W; setsid $NOENV CUDA_VISIBLE_DEVICES=$GPU TORCH_HOME=$G/torch-home $G/envs/hb-baselines/bin/python -I \
        evaluation/baselines/train.py "${A[@]}" --out $OUT $RES >> $OUT/logs/train-a800.log 2>&1 < /dev/null &
      CPID=$!; sleep 2; PGID=$(ps -o pgid= -p $CPID | tr -d ' '); [ "$PGID" = "$CPID" ] || log "warning pgid $PGID != pid $CPID"
    else
      [ $((seen % 20)) = 3 ] && log "big job present but only ${free} MiB free"
    fi
  fi
  sleep 30
done
