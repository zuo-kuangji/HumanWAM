#!/bin/bash
# 2026-11-30: when FastWAM b8cmd-cont4k is complete, upload it (up_fwb8cmd.py: dry run first) and then drop this run's
# step 1000 (= total 7000, user: not kept). master-0: setsid nohup bash up_fwb8cmd_watch.sh &   Log: fwb8/upload.log
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
S=$G/control/gc20261129/fwb8; R=$G/fastwam/runs/b8cmd-cont4k; PY=$G/envs/psi0/bin/python
exec >> $S/upload.log 2>&1; exec 9> /tmp/hb_up_fwb8cmd.lock; flock -n 9 || exit 0
echo "$(date -u) watch start"
for i in $(seq 960); do [ -f $R/complete.json ] && break; [ -f $S/upload-cancel ] && exit 0; sleep 30; done
[ -f $R/complete.json ] || { echo "$(date -u) no complete.json after 8 h"; exit 1; }
echo "$(date -u) complete: $(head -c 300 $R/complete.json | tr '\n' ' ')"
cd $P/hf-sidecar-tools-20261110 || exit 1
$PY -u $S/up_fwb8cmd.py --dry || { echo "$(date -u) DRY_FAILED"; exit 1; }
for a in 1 2 3; do
  $PY -u $S/up_fwb8cmd.py && ok=1 && break
  ok=0; echo "$(date -u) upload attempt $a failed"; sleep 120
done
[ "$ok" = 1 ] || { echo "$(date -u) UPLOAD_FAILED"; exit 1; }
rm -f $R/out/checkpoints/weights/step_001000.pt && rm -rf $R/out/checkpoints/state/step_001000
echo "$(date -u) dropped step 1000 (total 7000); left: $(ls $R/out/checkpoints/weights | tr '\n' ' ')"
date -u > $S/upload.done
echo "$(date -u) UPLOAD_DONE"
