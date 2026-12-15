#!/bin/bash
# 2026-12-06 hb训练部署 (Psi-Zero A15 v3 early-stopped 12-06 00:11Z; ranks 0,1 had no planned item left): GR00T A15 v3 (H2, head+chest)
# from the N1.7 base, 22000 steps = ceil1000(20000 x 575.11 / 544.33), 2 nodes (ranks 0,1) x 8 x 32 = 512, no accumulation, lr 1e-4,
# seed 42 (hb_launch); save-override groot-a15v3 (13000 / 18000 / 22000 + best after half); in-loop MSE key a15v3 (cache groot-a15v3);
# early stop es_watch runs.json groot-a15v3-b512 (warm-up 1100, patience 6). Same handling as Psi-Zero A15 v3 on 12-05: the 11-30 run
# (stopped at 13031 by Notion plan A while A15 was not a Notion task) is kept in groot-runs-2x32/a15v3.stopped-20261201.
# Started by mix_runner op 'small groot_a15v3_01 0' through exp2_small.sh (exec).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}
case $RK in 0|1) ;; *) exit 0 ;; esac
exec >> $M/groot_a15v3_01-rank$RK.log 2>&1
ACT=$M/active-groot_a15v3_01-rank$RK; echo "$(hostname) $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
echo "$(date -u) rank $RK start"
[ -d $G/groot-runs-2x32/a15v3.stopped-20261201 ] || { echo "old run not moved aside"; exit 3; }
until [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 20000')" ]; do sleep 20; done
unset HB_DELAY_PROB
export HB_STEPS=22000 HB_SAVE=1000 HB_INLOOP_TASK=a15v3
bash $G/hb_groot/groot_pair2x32_h2_scaled.sh a15v3 none 30979 30979
echo "$(date -u) rank $RK exit $?"
