#!/bin/bash
# 2026-11-30: FLASH data preflight with the job's own arguments (workers 40, protocol exception for the scaled steps)
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109; L=$G/newtask-20261129
sleep 120
for K in a15v3 c6v2; do J=flash_$K; source $G/control/tail-20261129/jobs.sh
  ( cd $W && CUDA_VISIBLE_DEVICES= nice -n 10 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py "${A[@]}" --out $L/flash-preflight2-$K --device cpu --preflight-only ) > $L/flash-pre2-$K.log 2>&1 && { touch $L/flash-$K.ok; echo "$(date) FLASH_PREFLIGHT_OK $K (job arguments)" >> $L/prep.log; } || touch $L/flash-$K.pre2-failed
done
