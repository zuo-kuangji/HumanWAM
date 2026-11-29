#!/bin/bash
# 2026-11-28 user (via hb训练部署): FastWAM A17 stopped and moved back; before the A15/A19 small models, GR00T continues
# A17 and A18 for 8000 steps (parameters pending). Every rank waits here, so the relay claims no big model meanwhile:
#   $G/control/after-small-20261128.go   (content: a script path) -> every rank execs it
#   $G/control/after-small-20261128.skip -> every rank exits 0
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
F=$G/control/after-small-20261128.go
echo "$(date -u) hold for the (3) decision, rank ${RANK:-?} $(hostname)"
while true; do
  if [ -s $F ]; then S=$(head -1 $F); echo "$(date -u) go: $S"; exec bash "$S"; fi
  [ -f $G/control/after-small-20261128.skip ] && { echo "$(date -u) skip"; exit 0; }
  sleep 30
done
