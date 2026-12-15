#!/bin/bash
# 2026-11-29 tail filler (user: small models before big models; GPUs never idle). One per node on ranks 2,3 (worker-1,
# worker-2) only, never next to a DDP job. Every 60 s: if this node runs fewer than MAXJ single-GPU jobs, claim the next job of
# order.txt whose data is ready (newtask-20261129 cache-<task>.ok + flash-<task>.ok) and whose model gate ok-<model> exists,
# and start it on a free GPU (cores: repin.sh of notion-small-20261128 shares the node equally). A claimed job that exits
# non-zero is retried once (--resume when it has a train_state.pt). Exits when every job is claimed and none of its own runs.
# Ranks 2,3 relay item (tail) waits for $D/done-node-<n> before their big-model part.
D=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/tail-20261129
G=$(dirname $(dirname $D)); L=$G/newtask-20261129; C=$G/control/notion-small-20261128; MAXJ=${MAXJ:-4}
case $(hostname) in *worker-1) NODE=2 ;; *worker-2) NODE=3 ;; *) echo "fill.sh runs on worker-1 / worker-2 only"; exit 2 ;; esac
exec >> $D/fill-node-$NODE.log 2>&1; exec 9> /tmp/hb_tail_fill.lock; flock -n 9 || { echo "$(date -u) already running"; exit 0; }
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT -u ROLE_RANK"
echo "$(date -u) fill node $NODE start pid $$"; rm -f $D/done-node-$NODE; mkdir -p $D/claimed
run() {  # job retry
  local J=$1 g=$2 OUT A W RES rc
  source $D/jobs.sh
  mkdir -p $OUT/logs; RES=""; [ -f $OUT/train_state.pt ] && RES=--resume
  [ -f $W/HB_CODE_COMMIT ] && cp $W/HB_CODE_COMMIT $OUT/code_commit.txt
  echo "Aliyun PAI DLC A800 80 GB, 1 GPU (rank $NODE GPU $g, alone on it), cores shared equally by repin.sh, $(date -u +%FT%TZ)" >> $OUT/hardware.txt
  echo "$(date -u) $J: start GPU $g $RES -> $OUT" | tee -a $D/pool.log
  (cd $W && exec 7> /tmp/hb_pool_gpu$g.lock && flock -n 7 && $NOENV CUDA_VISIBLE_DEVICES=$g TORCH_HOME=$G/torch-home $G/envs/hb-baselines/bin/python -I \
     evaluation/baselines/train.py "${A[@]}" --out $OUT $RES >> $OUT/logs/train-a800.log 2>&1 < /dev/null); rc=$?
  [ $rc = 0 ] && date -u > $OUT/A800_DONE
  echo "$(date -u) $J: exit $rc" | tee -a $D/pool.log
  if [ $rc != 0 ] && [ "$3" != retried ]; then sleep 60; run $J $g retried; fi
}
declare -A MINE
while true; do
  [ -f $D/STOP-node-$NODE ] && { echo "$(date -u) STOP"; break; }
  for J in "${!MINE[@]}"; do kill -0 ${MINE[$J]} 2>/dev/null || unset "MINE[$J]"; done
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  left=0
  while read -r J; do
    [ -n "$J" ] || continue; [ -d $D/claimed/$J ] && continue; left=$((left + 1))
    K=${J#*_}; Mo=${J%%_*}
    [ $n -lt $MAXJ ] && [ -f $L/cache-$K.ok ] && [ -f $L/flash-$K.ok ] && [ -f $D/ok-$Mo ] || continue
    g=""; for x in 0 1 2 3 4 5 6 7; do
      flock -n /tmp/hb_pool_gpu$x.lock true 2>/dev/null || continue
      [ -z "$(nvidia-smi -i $x --query-compute-apps=pid --format=csv,noheader)" ] && { g=$x; break; }; done
    [ -n "$g" ] || break
    mkdir $D/claimed/$J 2>/dev/null || continue
    echo "node $NODE $(date -u +%FT%TZ)" > $D/claimed/$J/by
    run $J $g & MINE[$J]=$!; n=$((n + 1)); left=$((left - 1)); sleep 90
  done < $D/order.txt
  [ $left = 0 ] && [ ${#MINE[@]} = 0 ] && break
  sleep 60
done
date -u > $D/done-node-$NODE; echo "$(date -u) fill node $NODE done"
