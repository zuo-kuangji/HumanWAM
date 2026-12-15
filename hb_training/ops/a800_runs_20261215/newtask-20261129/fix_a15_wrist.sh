#!/bin/bash
# 2026-11-30: the H2 in-loop MSE cache (layout h2) holds head + chest + wrist, as a17cr4; the first download had head + chest only.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109; L=$G/newtask-20261129
exec >> $L/fix_a15_wrist.log 2>&1; echo "$(date) start"
HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python $G/newtrim-20261127/dl.py $P/a15-hitting-nail-v3-139187e humanoid-benchmark/a15-hitting-nail 139187e6 wrist head || { echo WRIST_DL_FAILED; exit 1; }
until [ -f $L/all.done ]; do sleep 30; done
rm -f $L/cache-a15v3.failed $L/groot-a15v3.failed $L/psi0-a15v3.failed $L/fastwam-a15v3.failed $L/flash-a15v3.failed $L/all.done
echo "$(date) rerun prep"; bash $G/newtask_prep_20261129.sh; echo "$(date) rerun done"
