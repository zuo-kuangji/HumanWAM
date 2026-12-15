#!/bin/bash
# gq item (2026-12-02): resume the Notion mix schedule (Psi-Zero lines) after FastWAM A23 nv2; clears mix/STOP first.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix
[ "${RANK:-0}" = 0 ] && rm -f $M/STOP
sleep 30
exec bash $M/mix_runner.sh
