#!/bin/bash
# Relay cmd item (2026-11-25 user): retrain the published ACT models whose augmentation was not seeded, on the A800 cluster that is free
# tomorrow. Runs from act7.spec, spread over the 4 nodes (line index % 4 == RANK), one GPU each, all at the same time. Recipe = ACT B1 v2 / B4:
# hb_baselines ACT, batch 512, 4000 steps, warmup 200, seed 0, 32 workers, save every 2000, seeded-aug code @2c91a514, in-loop MSE.
# Output $P/act-runs/<name>-b512-s4000-seeded (+ A800_DONE); HF upload, README and protocol registration by the hb_baselines staging (hb训练部署).
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname "$G"); W=$P/Humanoid_benchmark-act-2c91a51
RK=${RANK:?DLC RANK missing}
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT"
for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
i=0; gpu=0; pids=""
while read -r NAME DS EPS IL HFD; do
  case "$NAME" in ''|'#'*) continue ;; esac
  if [ $((i % 4)) = "$RK" ]; then
    OUT=$P/act-runs/$NAME-b512-s4000-seeded
    if [ -f $OUT/checkpoints/step-004000/protocol.json ]; then echo "ACT $NAME already complete"
    elif [ ! -f $G/eval-action-mse/cache/$IL/train10/meta.json ]; then echo "SKIP ACT $NAME: in-loop MSE cache $IL missing"
    else
      mkdir -p $OUT; git -C $W rev-parse HEAD > $OUT/code_commit.txt; echo "$HFD" > $OUT/hf_target.txt
      echo "$(date -u) ACT $NAME (data $DS $EPS, inloop $IL) on GPU $gpu -> $OUT"
      ( cd $W && $NOENV CUDA_VISIBLE_DEVICES=$gpu TORCH_HOME=$G/torch-home $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py \
          --policy act --contract g1_sonic_dfx6 --dataset $P/$DS --episodes $EPS --out $OUT --steps 4000 --batch-size 512 --warmup 200 --seed 0 \
          --workers 32 --save-every 2000 --log-every 50 --cache-dir /dev/shm/hb_act_cache_$NAME --inloop-task $IL --inloop-code $G/eval-action-mse \
          > $OUT/train-a800.log 2>&1; rc=$?; echo "$(date -u) ACT $NAME exit $rc"; [ $rc = 0 ] && touch $OUT/A800_DONE ) &
      pids="$pids $!"; gpu=$((gpu + 1))
    fi
  fi
  i=$((i + 1))
done < $H/act7.spec
for p in $pids; do wait $p; done
echo "$(date -u) act_seeded_retrain rank $RK end"
