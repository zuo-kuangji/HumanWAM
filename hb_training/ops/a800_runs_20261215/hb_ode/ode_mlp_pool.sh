#!/bin/bash
# Relay cmd item (2026-11-26 user: "ODE-MLP 的训练也都安排上"): ODE-MLP on every latest task, see ode_mlp.spec for the recipe.
# Rank r trains the spec lines with index % 4 == r at the same time, one GPU and an equal CPU slice each. Restart-safe (--resume).
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname $G); B=$P/Humanoid_benchmark-ode-b4b94d2; PY=$G/envs/hb-baselines/bin/python
RK=${RANK:?DLC RANK missing}
for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
mapfile -t L < <(grep -vE '^\s*(#|$)' $H/ode_mlp.spec); mine=()
for i in "${!L[@]}"; do [ $((i % 4)) = "$RK" ] && mine+=("${L[$i]}"); done
N=${#mine[@]}; NCPU=$(nproc); slot=0; pids=()
for line in "${mine[@]}"; do
  read -r T SRC EPS CON ST <<< "$line"
  case $CON in h2*) OK=$H/h2.ok ;; *) OK=$H/g1.ok ;; esac
  [ -f $OK ] || { echo "$(date -u) SKIP ODE $T: no $(basename $OK) (smoke test not passed)"; continue; }
  OUT=$P/ode-runs/$T-b512-s$ST; mkdir -p $OUT/logs
  if [ -f $OUT/checkpoints/step-$(printf %06d $ST)/protocol.json ] || [ -f $OUT/A800_DONE ]; then echo "ODE $T already complete"; continue; fi
  EA=""; [ "$EPS" != all ] && EA="--episodes $EPS"; RES=""; [ -f $OUT/train_state.pt ] && RES="--resume"
  C0=$((slot * NCPU / N)); C1=$(((slot + 1) * NCPU / N - 1)); git -C $B rev-parse HEAD > $OUT/code_commit.txt
  echo "$(date -u) ODE-MLP $T ($CON, $ST steps) on GPU $slot cores $C0-$C1 -> $OUT $RES"
  ( cd $B && env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT CUDA_VISIBLE_DEVICES=$slot TORCH_HOME=$G/torch-home \
      taskset -c $C0-$C1 $PY -I evaluation/baselines/train.py --policy ode_mlp --contract $CON --dataset $SRC $EA --out $OUT \
      --steps $ST --batch-size 512 --workers 32 --save-every 1000 --log-every 50 --cache-dir $G/flash-cache/$T \
      --inloop-task $T --inloop-code $G/eval-action-mse $RES >> $OUT/logs/train-a800.log 2>&1; rc=$?
    echo "$(date -u) ODE $T exit $rc"; [ $rc = 0 ] && touch $OUT/A800_DONE ) &
  pids+=($!); slot=$((slot + 1))
done
# 2026-11-27: rank 0 also trains ACT B5 standing start (queue item act_b5ss) on GPU 7 meanwhile
[ "$RK" = 0 ] && { RANK=0 bash $G/hb_groot/act_b5ss_g7.sh >> $H/act_b5ss_in_pool.log 2>&1 < /dev/null & pids+=($!); }
for p in "${pids[@]}"; do wait $p; done
echo "$(date -u) ode_mlp_pool rank $RK end"; exit 0
