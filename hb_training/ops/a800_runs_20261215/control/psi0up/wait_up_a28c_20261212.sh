#!/bin/bash
# 2026-12-12 hb训练部署: wait for Psi0 a28c mix run to finish, then auto-upload to HF (best + last).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
R=$G/psi0-runs/a28c/b512; U=$G/control/psi0up; PY=$G/envs/psi0/bin/python
L=$U/wait_up_a28c_20261212.log
echo "$(date -u +%FT%TZ) waiting for $R/logs/prod-node-0.exit" >> $L
until [ -f $R/logs/prod-node-0.exit ]; do sleep 120; done
sleep 60
EX=$(cat $R/logs/prod-node-0.exit); echo "$(date -u +%FT%TZ) exit=$EX" >> $L
[ "$EX" = 0 ] || { echo "nonzero exit, no upload" >> $L; exit 1; }
ES=$(find $R -maxdepth 6 -name early_stop.json | head -1)
if [ -n "$ES" ]; then S=up_psi0_es2.py; else S=up_psi0_notion2.py; fi
echo "$(date -u +%FT%TZ) using $S (early_stop=$ES)" >> $L
cd $U
$PY -I $S a28c --dry > up_a28c_dry_20261212.log 2>&1; D=$?
echo "$(date -u +%FT%TZ) dry exit $D" >> $L
[ $D = 0 ] || exit 2
$PY -I $S a28c > up_a28c_20261212.log 2>&1
echo "$(date -u +%FT%TZ) upload exit $? ; $(grep RESULT up_a28c_20261212.log | tail -1 | cut -c1-300)" >> $L
