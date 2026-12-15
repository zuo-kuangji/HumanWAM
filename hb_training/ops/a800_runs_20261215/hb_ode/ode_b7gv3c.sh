#!/bin/bash
# 2026-11-28 user: ODE-MLP B7 green v3 (commanded hands, 7000 steps, seed = ODE default 42), one GPU on the node it is started on.
# Waits for odeb7_prep_20261128.sh (preflight.ok) and for a GPU without compute processes (Psi-Zero a18cr4 on ranks 2,3 ends ~06:20Z).
# Start: setsid nohup bash <this> [gpu] > /dev/null 2>&1 < /dev/null &
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/odeb7-20261128; W=$P/Humanoid_benchmark-bai-7a497d3; D=$P/b7-green-clothes-hamper-v3-81b2982
OUT=$P/ode-runs/b7gv3c-b512-s7000; GPU=${1:-0}
exec >> $L/run-$(hostname).log 2>&1; exec 9> /tmp/hb_ode_b7gv3c.lock; flock -n 9 || exit 0
echo "$(date -u) start on $(hostname) gpu $GPU"
[ -f $OUT/checkpoints/step-007000/protocol.json ] && { echo "already complete"; exit 0; }
for i in $(seq 1440); do [ -f $L/preflight.ok ] && break; [ -f $L/preflight.failed ] && { echo "prep failed"; exit 3; }; sleep 15; done
for i in $(seq 1440); do [ -z "$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader)" ] && break
  [ $((i % 40)) = 1 ] && echo "$(date -u) waiting for GPU $GPU"; sleep 15; done
mkdir -p $OUT; echo "$(date -u) ODE b7gv3c -> $OUT"
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT"
cd $W && $NOENV CUDA_VISIBLE_DEVICES=$GPU TORCH_HOME=$G/torch-home $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py \
  --policy ode_mlp --contract g1_sonic_cmd --dataset $D/data --out $OUT --steps 7000 --batch-size 512 --workers 32 --log-every 50 \
  --cache-dir $G/flash-cache/b7gv3c --inloop-task b7gv3c --inloop-code $G/eval-action-mse \
  --protocol-exception "owner 2026-11-28: steps = ceil1000(base x mean frames per episode / 544.33, A20 basket v2); ODE base 5000 -> 7000 on B7 green v3 (753.2 frames per episode)" \
  > $OUT/train-a800.log 2>&1
rc=$?; echo "$(date -u) END rc=$rc"; [ $rc = 0 ] && date -u > $OUT/A800_DONE
