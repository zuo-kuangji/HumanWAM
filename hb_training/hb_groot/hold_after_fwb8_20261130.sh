#!/bin/bash
# 2026-11-30: after FastWAM b8cmd, every rank waits here until $G/control/after-fwb8-20261130.go names a script to exec
# (the resume of Psi-Zero A15 v3 / GR00T A15 v3 and the tail); after-fwb8-20261130.skip -> exit 0.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
F=$G/control/after-fwb8-20261130.go
echo "$(date -u) hold after fwb8, rank ${RANK:-?} $(hostname)"
while true; do
  if [ -s $F ]; then S=$(head -1 $F); echo "$(date -u) go: $S"; exec bash "$S"; fi
  [ -f $G/control/after-fwb8-20261130.skip ] && { echo "$(date -u) skip"; exit 0; }
  sleep 30
done
