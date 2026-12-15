#!/bin/bash
# 2026-11-17 18:5x user: after the FM-DiT x56k runs, resume the shelved queue. RESUME is created only when all 4 nodes
# finished relay item 82 (fmdit_pool), so the nodes leave the hold (item 83) together.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
H=$G/relay/hold-fmdit-20261117
until [ "$(ls $G/relay/item-82-done-node-* 2>/dev/null | wc -l)" = 4 ]; do sleep 30; done
echo "$(date) all 4 nodes done with item 82: RESUME" >> $H/resume.log
echo "user 2026-11-17 18:5x" > $H/RESUME
