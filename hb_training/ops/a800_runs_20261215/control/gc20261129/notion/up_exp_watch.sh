#!/bin/bash
# 2026-12-01: upload the experimental small runs to the private staging repo as each finishes (stage_exp.py: dry run first,
# 3 attempts). master-0: setsid nohup bash up_exp_watch.sh flash_a17 ode_b8 ode_a18 > /dev/null 2>&1 &
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
P=$(dirname $G); N=$G/control/gc20261129/notion; PY=$G/envs/psi0/bin/python
exec >> $N/exp/upload.log 2>&1; exec 9> /tmp/hb_up_exp.lock; flock -n 9 || exit 0
declare -A RUN=([flash_a17]=flash-runs/a17cr4-b512-exp-0b8175f-s30000 [ode_b8]=ode-runs/b8-b512-exp-0b8175f-s30000
                [ode_a18]=ode-runs/a18cr4-b512-exp-0b8175f-s30000 [ode_a17]=ode-runs/a17cr4-b512-exp-0b8175f-s30000)
for job in "$@"; do
  for i in $(seq 1440); do [ -f $P/${RUN[$job]}/A800_DONE ] && break; sleep 30; done
  [ -f $P/${RUN[$job]}/A800_DONE ] || { echo "$(date -u) $job: not done after 12 h"; continue; }
  [ -f $N/exp/upload-$job.json ] && grep -q '"size_mismatch_or_missing": \[\]' $N/exp/upload-$job.json && { echo "$(date -u) $job already uploaded"; continue; }
  sleep 60   # let the last checkpoint / log writes settle
  echo "$(date -u) $job: dry run"
  $PY -u $N/stage_exp.py $job --dry || { echo "$(date -u) $job DRY_FAILED"; continue; }
  ok=0
  for a in 1 2 3; do
    $PY -u $N/stage_exp.py $job && { ok=1; break; }
    echo "$(date -u) $job upload attempt $a failed"; sleep 120
  done
  [ $ok = 1 ] && echo "$(date -u) $job UPLOAD_DONE" || echo "$(date -u) $job UPLOAD_FAILED"
done
echo "$(date -u) watcher end"
