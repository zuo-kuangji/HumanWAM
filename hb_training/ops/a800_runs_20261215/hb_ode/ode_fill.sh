#!/bin/bash
# 2026-11-26 20:5x CST (GPU never idle): fill the GPUs the I8 ablation leaves idle (its GR00T / Psi-Zero / ACT runs end long
# before its FastWAM run) with this rank's ODE-MLP runs from ode_mlp.spec, in the same output dirs as ode_mlp_pool.sh, which
# later skips finished runs and resumes the rest (--resume, checkpoint every 1000 steps).
#   ode_fill.sh <watch-pid>  -- runs while <watch-pid> (the I8 abl_item) lives, then stops its trainers and exits.
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname $G); B=$P/Humanoid_benchmark-ode-b4b94d2; PY=$G/envs/hb-baselines/bin/python
WP=$1; RK=${RANK:?DLC RANK missing}; SPEC=$G/hb_ablation/I8_4n2_trio.spec; A=$G/ablation-20261125
echo "$(date -u) ODE_FILL start rank $RK watch $WP host $(hostname)"
mapfile -t L < <(grep -vE '^\s*(#|$)' $H/ode_mlp.spec); todo=()
for i in "${!L[@]}"; do [ $((i % 4)) = "$RK" ] && todo+=("${L[$i]}"); done
gpu_ok() {  # no live I8 run of this rank on GPU $1 and no compute process on it
  local g=$1 N M NN K Bt S NODES GPUS PORT j r x
  while read -r N M NN K Bt S NODES GPUS PORT; do
    { [ -z "$N" ] || [ "${N:0:1}" = "#" ]; } && continue
    IFS=, read -ra NL <<< "$NODES"; IFS=, read -ra GL <<< "$GPUS"
    for j in "${!NL[@]}"; do [ "${NL[$j]}" = "$RK" ] || continue
      for x in "${GL[@]}"; do [ "$x" = "$g" ] || continue
        r=$(tac $A/$N/logs/node-$j.log 2>/dev/null | grep -m1 -E "ABL_END|ABL $N ")
        case "$r" in *ABL_END*) ;; *) return 1 ;; esac
      done; done
  done < $SPEC
  [ -z "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]
}
sleep 240   # let the I8 runs write their headers and load
declare -A PID TASK CS; next=0; slots=(46 53 60 67 74 81)
while kill -0 $WP 2>/dev/null; do
  for g in "${!PID[@]}"; do kill -0 ${PID[$g]} 2>/dev/null && continue
    wait ${PID[$g]}; rc=$?; T=${TASK[$g]}; echo "$(date -u) ODE_FILL $T on GPU $g exit $rc"
    [ $rc = 0 ] && touch $P/ode-runs/$T/A800_DONE; unset PID[$g] TASK[$g] CS[$g]
  done
  for g in 0 1 2 3 4 5 6 7; do
    [ -n "${PID[$g]:-}" ] && continue; [ $next -ge ${#todo[@]} ] && break; [ ${#PID[@]} -ge 6 ] && break
    gpu_ok $g || continue; gpu_ok $g || continue
    read -r T SRC EPS CON ST <<< "${todo[$next]}"; next=$((next + 1))
    case $CON in h2*) OK=$H/h2.ok ;; *) OK=$H/g1.ok ;; esac; [ -f $OK ] || continue
    R=$T-b512-s$ST; OUT=$P/ode-runs/$R; mkdir -p $OUT/logs
    if [ -f $OUT/checkpoints/step-$(printf %06d $ST)/protocol.json ] || [ -f $OUT/A800_DONE ]; then echo "ODE $T already complete"; continue; fi
    RES=""; [ -f $OUT/train_state.pt ] && RES="--resume"; EA=""; [ "$EPS" != all ] && EA="--episodes $EPS"
    c=0; for k in 0 1 2 3 4 5; do [ -z "$(for q in "${!PID[@]}"; do [ "${CS[$q]:-}" = $k ] && echo y; done)" ] && { c=$k; break; }; done
    C0=${slots[$c]}; C1=$((C0 + 6)); [ $c = 5 ] && C1=91; git -C $B rev-parse HEAD > $OUT/code_commit.txt
    echo "$(date -u) ODE_FILL $T ($CON, $ST steps) GPU $g cores $C0-$C1 -> $OUT $RES"
    ( cd $B && exec setsid env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT \
        CUDA_VISIBLE_DEVICES=$g TORCH_HOME=$G/torch-home taskset -c $C0-$C1 $PY -I evaluation/baselines/train.py --policy ode_mlp \
        --contract $CON --dataset $SRC $EA --out $OUT --steps $ST --batch-size 512 --workers 32 --save-every 1000 --log-every 50 \
        --cache-dir $G/flash-cache/$T --inloop-task $T --inloop-code $G/eval-action-mse $RES >> $OUT/logs/train-a800.log 2>&1 < /dev/null ) &
    PID[$g]=$!; TASK[$g]=$R; CS[$g]=$c
  done
  sleep 60
done
echo "$(date -u) ODE_FILL I8 ended; stopping ${#PID[@]} trainers (they resume in ode_mlp_pool)"
for g in "${!PID[@]}"; do kill -TERM -- -${PID[$g]} 2>/dev/null; done; sleep 30
for g in "${!PID[@]}"; do kill -KILL -- -${PID[$g]} 2>/dev/null; wait ${PID[$g]}; rc=$?; T=${TASK[$g]}
  echo "$(date -u) ODE_FILL $T on GPU $g rc $rc"; [ $rc = 0 ] && touch $P/ode-runs/$T/A800_DONE; done
echo "$(date -u) ODE_FILL end rank $RK"; exit 0
