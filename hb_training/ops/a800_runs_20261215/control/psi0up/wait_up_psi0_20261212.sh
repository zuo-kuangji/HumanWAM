#!/bin/bash
# 2026-12-12 hb训练部署 (fork): wait for one Psi-Zero mix run to end (last step or early stop), then upload it to HF.
#   setsid nohup bash wait_up_psi0_20261212.sh <task> > /dev/null 2>&1 < /dev/null &      (master-0 only: HF token there)
# early_stop.json -> up_psi0_es3.py (an early stop leaves prod-node-0.exit = 1); exit 0 + production-complete.json -> up_psi0_notion3.py.
# Any other exit: log it once and keep waiting (the run may be resumed).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
T=${1:?task}; R=$G/psi0-runs/$T/b512; U=$G/control/psi0up; PY=$G/envs/psi0/bin/python
L=$U/wait_up_${T}_20261212.log; DL=$U/up_${T}_dry_20261212.log; UL=$U/up_${T}_20261212.log
exec 9> /tmp/wait_up_psi0_$T.lock; flock -n 9 || exit 0
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
say "waiting for $R (early_stop.json, or prod-node-0.exit = 0) pid $$"
seen=
while true; do
  S=
  X=$(cat $R/logs/prod-node-0.exit 2>/dev/null)
  if [ -f $R/early_stop.json ] && [ ! -f $R/production-complete.json ]; then S=up_psi0_es3.py
  elif [ "$X" = 0 ] && [ -f $R/production-complete.json ]; then S=up_psi0_notion3.py
  elif [ -n "$X" ] && [ "$X" != "$seen" ]; then say "exit=$X without early_stop.json / production-complete.json, still waiting"; seen=$X; fi
  [ -n "$S" ] && break
  sleep 120
done
say "ended: exit=$X -> $S"; sleep 180
cd $U
$PY -I $S $T --dry > $DL 2>&1
grep -q '^STAGED' $DL && ! grep -q '^FAIL' $DL || { say "dry run failed, NOT uploaded: $(grep -m1 '^FAIL' $DL)"; exit 2; }
say "dry ok: $(grep -m1 '^STAGED' $DL | cut -c1-300)"
$PY -I $S $T > $UL 2>&1
if grep -q '"size_mismatch_or_missing": \[\]' $UL; then say "UPLOADED $(grep -m1 '^RESULT' $UL)"; else say "UPLOAD PROBLEM: $(tail -n 3 $UL | cut -c1-400)"; exit 3; fi
