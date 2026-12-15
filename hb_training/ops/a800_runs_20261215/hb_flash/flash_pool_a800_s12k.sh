#!/bin/bash
# 2026-11-25 user: FLASH trains 12000 steps from now on; checkpoints every 4000, the last two (8000, 12000) go to HF.
# Relay cmd item (2026-11-24 user): FLASH on A800, every latest task except B6 (done) and B7 (4090 side). Recipe = HumanWAM
# REPRODUCIBILITY.md 4.6 / protocol.yaml models.flash: 1 GPU x batch 512, no accumulation, 16000 steps, save every 2000,
# num_workers 40, seed 42 (upstream default), augmentation v2, in-training MSE every 250 steps (eval key = task key).
# 4 nodes: rank r trains the tasks with index % 4 == r at the same time, one GPU and a CPU slice each. Restart-safe (--resume).
G=$(dirname "$(dirname "$(realpath "$0")")"); P=$(dirname $G); L=$G/flash-a800-20261124
B=$P/Humanoid_benchmark-bai; PY=$G/envs/hb-baselines/bin/python
RK=${RANK:?DLC RANK missing}
for i in $(seq 2160); do [ -f $L/prep.done ] && break; [ $((i % 60)) = 1 ] && echo "$(date -u) waiting for FLASH preflight"; sleep 10; done
mapfile -t TS < $L/tasks.txt; NCPU=$(nproc); idx=0; slot=0; pids=()
for line in "${TS[@]}"; do
  read -r T SRC EPS CON <<< "$line"
  if [ $((idx % 4)) = "$RK" ]; then
    if [ -f $L/pre-$T.ok ]; then
      OUT=$P/flash-runs/$T-b512-s12000; mkdir -p $OUT/logs
      EA=""; [ "$EPS" != all ] && EA="--episodes $EPS"
      RES=""; [ -f $OUT/train_state.pt ] && RES="--resume"
      C0=$((slot * NCPU / 4)); C1=$(((slot + 1) * NCPU / 4 - 1))
      echo "$(date -u) FLASH $T on GPU $slot cores $C0-$C1 -> $OUT $RES"
      (cd $B && CUDA_VISIBLE_DEVICES=$slot taskset -c $C0-$C1 $PY -I evaluation/baselines/train.py --policy flash --contract $CON \
          --dataset $SRC $EA --out $OUT --steps 12000 --batch-size 512 --workers 40 --save-every 4000 --log-every 50 \
          --cache-dir $G/flash-cache/$T --inloop-task $T --inloop-code $G/eval-action-mse $RES >> $OUT/logs/train-a800.log 2>&1) &
      pids+=($!); slot=$((slot + 1))
    else echo "SKIP FLASH $T: preflight failed"; fi
  fi
  idx=$((idx + 1))
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "$(date -u) FLASH pool rank $RK done rc=$rc"; exit $rc
