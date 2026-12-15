#!/bin/bash
# 2026-11-28 small-model batch, every job alone on one GPU (never beside a DDP job). Placement: $C/assign.txt lines
# "<rank> <job>" (decided after the packing test). Each job runs through pool_one.sh (skips a job already running or done).
# The item ends on a node when its jobs have ended.
C=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/notion-small-20261128
RK=${RANK:?DLC RANK missing}
JOBS=$(awk -v r=$RK '$1 == r {print $2}' $C/assign.txt | tr '\n' ' '); NJ=$(echo $JOBS | wc -w)
echo "$(date -u) rank $RK pool jobs: $JOBS" | tee -a $C/pool.log
[ -f $C/tree.ok ] || { echo "no tree.ok"; exit 3; }
(setsid nohup bash $C/repin.sh > /dev/null 2>&1 < /dev/null &)  # 2026-11-29: equal core shares when jobs leave the node
declare -A PID; n=0
for J in $JOBS; do bash $C/pool_one.sh $J $n $NJ & PID[$J]=$!; n=$((n + 1)); sleep 30; done
for J in $JOBS; do wait ${PID[$J]}; done
echo "$(date -u) rank $RK all jobs of this node ended" | tee -a $C/pool.log; exit 0
