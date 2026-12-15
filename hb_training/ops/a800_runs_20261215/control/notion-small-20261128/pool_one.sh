#!/bin/bash
# One small-model job on one free GPU of this node: pool_one.sh <job> <slot> <slots> (cores = slot-th 1/slots of the node).
# Skips a job with STOP-<job>, OUT/A800_DONE, or OUT/.pool.lock held (already running); --resume when OUT has train_state.pt.
C=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/notion-small-20261128
J=$1; n=$2; NJ=$3; RK=${RANK:-?}; NCPU=$(nproc)
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT -u ROLE_RANK"
log() { echo "$(date -u) rank $RK $(hostname | sed 's/.*-//') $*" | tee -a $C/pool.log; }
source $C/jobs.sh
[ -f $C/STOP-$J ] && { log "$J: STOP file, skipped"; exit 0; }
[ -f $OUT/A800_DONE ] && { log "$J: already done"; exit 0; }
mkdir -p $OUT/logs; exec 8> $OUT/.pool.lock; flock -n 8 || { log "$J: already running, skipped"; exit 0; }
g=""; for x in 0 1 2 3 4 5 6 7; do
  flock -n /tmp/hb_pool_gpu$x.lock true 2>/dev/null || continue
  [ -z "$(nvidia-smi -i $x --query-compute-apps=pid --format=csv,noheader)" ] && { g=$x; break; }; done
[ -n "$g" ] || { log "$J: no free GPU"; exit 1; }
exec 7> /tmp/hb_pool_gpu$g.lock; flock -n 7 || { log "$J: GPU $g taken meanwhile"; exit 1; }
RES=""; [ -f $OUT/train_state.pt ] && RES=--resume
[ -f $W/HB_CODE_COMMIT ] && cp $W/HB_CODE_COMMIT $OUT/code_commit.txt
C0=$((n * NCPU / NJ)); C1=$(((n + 1) * NCPU / NJ - 1))
echo "Aliyun PAI DLC A800 80 GB, 1 GPU (rank $RK GPU $g, alone on it), cores $C0-$C1 of $NCPU, $(date -u +%FT%TZ)" >> $OUT/hardware.txt
log "$J: start GPU $g cores $C0-$C1 $RES -> $OUT"
cd $W && $NOENV CUDA_VISIBLE_DEVICES=$g TORCH_HOME=$G/torch-home taskset -c $C0-$C1 $G/envs/hb-baselines/bin/python -I \
  evaluation/baselines/train.py "${A[@]}" --out $OUT $RES >> $OUT/logs/train-a800.log 2>&1 < /dev/null
rc=$?; [ $rc = 0 ] && date -u > $OUT/A800_DONE; log "$J: exit $rc"; exit $rc
