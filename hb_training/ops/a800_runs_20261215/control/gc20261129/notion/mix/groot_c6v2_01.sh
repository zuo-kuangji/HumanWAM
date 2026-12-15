#!/bin/bash
# 2026-12-06 hb训练部署 (ranks 0,1 had nothing after GR00T A15 v3): GR00T C6 v2 (G1, ego_view + chest, COMMANDED hands as b6v7c / b7gv3c)
# from the N1.7 base, 77000 steps = ceil1000(20000 x 2068.53 / 544.33), 2 nodes (ranks 0,1) x 8 x 32 = 512, no accumulation, lr 1e-4,
# seed 42 (hb_launch); save-override groot-c6v2 (46000 / 62000 / 77000 + best after half); in-loop MSE key c6v2 (cache c6v2/train10, g1cmd);
# early stop es_watch runs.json groot-c6v2-b512 (warm-up 3850, patience 6). Data view groot-data/c6v2 by prepare_groot_data.py c6v2.
# Started by mix_runner op 'small groot_c6v2_01 0' through exp2_small.sh (exec).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}
case $RK in 0|1) ;; *) exit 0 ;; esac
exec >> $M/groot_c6v2_01-rank$RK.log 2>&1
ACT=$M/active-groot_c6v2_01-rank$RK; echo "$(hostname) $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
echo "$(date -u) rank $RK start"
[ -e $G/groot-runs-2x32/c6v2/production-complete.json ] && { echo "already complete"; exit 0; }
until [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 20000')" ]; do sleep 20; done
unset HB_DELAY_PROB
export HB_STEPS=77000 HB_SAVE=1000 HB_INLOOP_TASK=c6v2
bash $G/hb_groot/groot_pair2x32_g1_scaled.sh c6v2 none 30975 30975
echo "$(date -u) rank $RK exit $?"
