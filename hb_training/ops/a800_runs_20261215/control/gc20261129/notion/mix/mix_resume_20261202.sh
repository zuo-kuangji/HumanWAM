#!/bin/bash
# 2026-12-02 hb训练部署 (2-hour report): gq item after FastWAM A23 nv2 (slot 163): clear mix/STOP, resume the mix plan (Psi-Zero A7 v4 r2 ranks 0/1, B7 green v3 r2 ranks 2/3)
M=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/gc20261129/notion/mix
rm -f $M/STOP; sleep 30
exec bash $M/mix_runner.sh
