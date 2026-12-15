#!/bin/bash
# 2026-11-24 user: FLASH on A800 (all latest task data except B6 and B7). CPU preflight per task (--preflight-only, no GPU):
# state width (G1 44 / H2 78, no velocity), augmentation path, action rows. Markers $L/pre-<task>.ok|.failed
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/flash-a800-20261124; B=$P/Humanoid_benchmark-bai; PY=$G/envs/hb-baselines/bin/python
exec >> $L/prep.log 2>&1
echo "$(date) start (code $(git -C $B rev-parse --short HEAD))"
while read -r T SRC EPS CON; do
  [ -f $L/pre-$T.ok ] && continue
  EA=""; [ "$EPS" != all ] && EA="--episodes $EPS"
  if (cd $B && CUDA_VISIBLE_DEVICES="" nice -n 15 $PY -I evaluation/baselines/train.py --policy flash --contract $CON --dataset $SRC $EA \
        --out $L/preflight/$T --steps 16000 --batch-size 512 --workers 8 --cache-dir $G/flash-cache/$T --device cpu \
        --inloop-task $T --inloop-code $G/eval-action-mse --preflight-only) > $L/pre-$T.log 2>&1; then
    touch $L/pre-$T.ok; echo "$(date) PRE_OK $T"
  else touch $L/pre-$T.failed; echo "$(date) PRE_FAILED $T"; fi
done < $L/tasks.txt
touch $L/prep.done; echo "$(date) ALL_DONE"
