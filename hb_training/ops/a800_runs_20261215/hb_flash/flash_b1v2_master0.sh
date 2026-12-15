#!/bin/bash
# 2026-11-25 user: FLASH B1 on v2 instead of v1, on master-0 GPU 1 / cores 23-45 (the slot the stopped v1 run used), same
# recipe as flash_pool_a800_s12k_r2.sh: 12000 steps, save every 4000, batch 512, 40 workers, seed 42, DLC RANK/WORLD_SIZE unset.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109; P=$(dirname $G)
L=$G/b1v2-20261125; B=$P/Humanoid_benchmark-bai; PY=$G/envs/hb-baselines/bin/python; T=b1v2; OUT=$P/flash-runs/$T-b512-s12000
for i in $(seq 1080); do [ -f $L/flash-$T.ok ] && break; [ -f $L/flash-$T.failed ] && { echo "preflight failed"; exit 3; }; sleep 20; done
for i in $(seq 60); do [ -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
mkdir -p $OUT/logs; touch $OUT/.r2; echo "$(date -u) FLASH $T on GPU 1 cores 23-45 -> $OUT"
cd $B && env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT CUDA_VISIBLE_DEVICES=1 \
  taskset -c 23-45 $PY -I evaluation/baselines/train.py --policy flash --contract g1_sonic_dfx6 --dataset $P/b1-riceball-microwave-v2-30hz-b58f043/data \
  --out $OUT --steps 12000 --batch-size 512 --workers 40 --save-every 4000 --log-every 50 --cache-dir $G/flash-cache/$T \
  --inloop-task $T --inloop-code $G/eval-action-mse >> $OUT/logs/train-a800.log 2>&1
echo "$(date -u) FLASH $T exit $?"
