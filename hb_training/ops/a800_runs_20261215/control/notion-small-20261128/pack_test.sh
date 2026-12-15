#!/bin/bash
# 2026-11-29: packing test skipped (user via hb训练部署: only if it does not slow FM-DiT; it would delay the 3rd / 4th
# FM-DiT start by ~30 min). The 2-vs-4-jobs-per-node speed comes from the runs themselves instead (option A moves 2
# jobs of this node to rank 1 after GR00T A17, repin.sh re-pins). Original: pack_test.sh.bak-skip-20261129.
C=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/notion-small-20261128
echo "$(date -u) packing test skipped on $(hostname) (2026-11-29, see pack_test.sh)" >> $C/pack_test.txt
exit 0
