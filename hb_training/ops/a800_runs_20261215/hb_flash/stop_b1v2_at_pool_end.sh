#!/bin/bash
# 2026-11-25 16:5x: FLASH B1 v2 (master-0 GPU 1, ~2 s/step) would end ~22:40; the relay only starts an item when all 8 GPUs of a
# node are empty, so it would hold the whole of cluster A from the FLASH pool's end (~17:20) to then. The 4090 side cannot take it
# yet. Default: stop it when cluster A claims its next queue item, keep the partial run for reference, restart it elsewhere later.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109; P=$(dirname $G)
R=$P/flash-runs/b1v2-b512-s12000; LOG=$G/b1v2-20261125/flash-stop.log; exec >> $LOG 2>&1
nA() { grep -c 'cluster A' $G/gq/claims.log; }
N0=$(nA); echo "$(date -u) watch start, A-claims $N0"
while sleep 30; do
  [ -f $R/checkpoints/step-012000/protocol.json ] && { echo "$(date -u) FLASH b1v2 finished, nothing to do"; exit 0; }
  [ "$(nA)" = "$N0" ] && continue
  echo "$(date -u) cluster A claimed: $(tail -1 $G/gq/claims.log | sed 's#.*/##'); FLASH b1v2 at $(tail -1 $R/logs/inloop-mse.jsonl | grep -oE '"step": [0-9]+')"
  pkill -TERM -f "$R" ; sleep 30; pkill -KILL -f "$R"; sleep 5
  mv $R $R.stopped-a800-20261125 && echo "$(date -u) stopped, moved to $R.stopped-a800-20261125"
  exit 0
done
