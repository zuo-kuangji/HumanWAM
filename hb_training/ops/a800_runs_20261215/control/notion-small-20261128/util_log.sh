#!/bin/bash
# 2026-11-28 user (company rule: a node whose 4 h mean GPU utilization < 10 % is shut down): per-node GPU utilization log.
# Every 60 s: mean of nvidia-smi utilization.gpu over the node's 8 GPUs (the per-pod duty mean) -> <host>.min.
# Every 10 min: 1 h and 4 h moving means -> <host>.log; a 1 h mean below 15 % also writes ALERT-<host> (latest line).
# One instance per node (flock). Start: setsid nohup bash util_log.sh > /dev/null 2>&1 < /dev/null &
D=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/util
mkdir -p $D; H=$(hostname | sed 's/.*-\(master-[0-9]*\|worker-[0-9]*\)$/\1/'); exec 9> /tmp/hb_util_log.lock; flock -n 9 || exit 0
i=0
while true; do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk '{s+=$1; n++} END {if (n) printf "%.1f", s/n}')
  echo "$(date +%s) $u" >> $D/$H.min; i=$((i + 1))
  if [ $((i % 10)) = 0 ]; then
    now=$(date +%s)
    read m1 m4 <<< $(awk -v t=$now '{ if ($1 > t-3600) {a+=$2; na++} if ($1 > t-14400) {b+=$2; nb++} } END {printf "%.1f %.1f", (na?a/na:-1), (nb?b/nb:-1)}' $D/$H.min)
    echo "$(date -u +%FT%TZ) $H now $u 1h $m1 4h $m4" >> $D/$H.log
    awk -v m=$m1 'BEGIN {exit !(m >= 0 && m < 15)}' && echo "$(date -u +%FT%TZ) $H 1h mean $m1 % < 15 % (4h $m4 %)" > $D/ALERT-$H
  fi
  sleep 60
done
