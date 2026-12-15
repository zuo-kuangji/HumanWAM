#!/bin/bash
# 2026-11-25: on master-0 (token on local disk), publish every A800 FLASH run of $L/tasks.txt to HF humanoid-benchmark/flash
# once it is finished (step-012000 checkpoint, in-loop step 16000, train log quiet 10 min). One at a time; markers
# $L/pub-<task>.ok|.failed, logs $L/pub-<task>.log. Gives up after 30 h.
G=$(dirname "$(dirname "$(realpath "$0")")"); P=$(dirname $G); L=$G/flash-a800-20261124; PY=$G/envs/psi0/bin/python
exec >> $L/pub-watch-s12k.log 2>&1
exec 9> /tmp/flash_a800_upload_watch_s12k.lock; flock -n 9 || { echo "$(date -u) already running"; exit 0; }
echo "$(date -u) start"
T0=$(date +%s)
while [ $(( $(date +%s) - T0 )) -lt 108000 ]; do
  left=0
  while read -r T _; do
    [ -f $L/pub-$T.ok ] || [ -f $L/pub-$T.failed ] && continue
    left=$((left + 1)); R=$P/flash-runs/$T-b512-s12000
    [ -f $R/checkpoints/step-012000/protocol.json ] || continue
    grep -q '"step": 12000' $R/logs/inloop-mse.jsonl 2>/dev/null || continue
    [ $(( $(date +%s) - $(stat -c %Y $R/logs/train-a800.log) )) -gt 600 ] || continue
    echo "$(date -u) publish $T"
    if $PY -I $G/hb_flash/flash_a800_publish.py $T > $L/pub-$T.log 2>&1; then touch $L/pub-$T.ok; echo "$(date -u) OK $T"
    else touch $L/pub-$T.failed; echo "$(date -u) FAILED $T (see pub-$T.log)"; fi
  done < $L/tasks.txt
  [ $left = 0 ] && { echo "$(date -u) all done"; exit 0; }
  sleep 300
done
echo "$(date -u) gave up after 30 h"
