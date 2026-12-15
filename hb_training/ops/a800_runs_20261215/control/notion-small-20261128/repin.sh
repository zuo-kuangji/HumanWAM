#!/bin/bash
# 2026-11-29: keep the hb_baselines single-GPU jobs of this node on equal shares of its cores (pool_one.sh pins a job
# to 1/NJ of the node at its start; when jobs leave the node, the others should get the freed cores). Every 60 s: the
# training main processes (baselines/train.py whose parent is not one), in PID order; when that set changes, job i of k
# gets cores [i*N/k, (i+1)*N/k) for its main process, its threads and every descendant (data workers), and a line in its
# OUT/hardware.txt. One per node (flock /tmp/hb_repin.lock); ends after 30 min without any job on the node.
# Start: (setsid nohup bash repin.sh > /dev/null 2>&1 < /dev/null &)
exec 9> /tmp/hb_repin.lock; flock -n 9 || exit 0
C=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/notion-small-20261128
N=$(nproc); last=""; idle=0; H=$(hostname | sed 's/.*-\([a-z]*-[0-9]*\)$/\1/')
log() { echo "$(date -u) $H $*" >> $C/repin.log; }
desc() { local p=$1 c; echo $p; for c in $(ps -o pid= --ppid $p 2>/dev/null); do desc $c; done; }
log "repin start, $N cores"
while true; do
  mains=""
  for p in $(pgrep -f 'baselines/train\.py'); do
    pp=$(ps -o ppid= -p $p 2>/dev/null | tr -d ' '); [ -n "$pp" ] || continue
    ps -o args= -p $pp 2>/dev/null | grep -q 'baselines/train\.py' && continue
    mains="$mains $p"
  done
  mains=$(echo $mains | tr ' ' '\n' | sort -n | tr '\n' ' ')
  if [ -z "$(echo $mains)" ]; then
    idle=$((idle + 1)); [ $idle -ge 30 ] && { log "no job for 30 min, exit"; exit 0; }
    last=""; sleep 60; continue
  fi
  idle=0
  if [ "$mains" != "$last" ]; then
    k=$(echo $mains | wc -w); i=0
    for p in $mains; do
      c0=$((i * N / k)); c1=$(((i + 1) * N / k - 1))
      for q in $(desc $p); do taskset -a -cp $c0-$c1 $q > /dev/null 2>&1; done
      out=$(ps -o args= -p $p 2>/dev/null | sed -n 's/.*--out \([^ ]*\).*/\1/p')
      [ -n "$out" ] && [ -d "$out" ] && echo "re-pinned to cores $c0-$c1 of $N ($k jobs on this node $H) $(date -u +%FT%TZ)" >> $out/hardware.txt
      log "pid $p -> cores $c0-$c1 ($k jobs) $out"
      i=$((i + 1))
    done
    last="$mains"
  fi
  sleep 60
done
