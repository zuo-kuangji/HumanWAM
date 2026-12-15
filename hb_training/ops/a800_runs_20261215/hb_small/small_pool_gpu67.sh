#!/bin/bash
# 2026-11-27: second launcher for GPUs 6 and 7 of every node (small_pool.sh keeps up to 6 jobs on the other GPUs; it is not
# touched). Claims only FLASH / ACT lines of hb_small/jobs.txt through the same claims/<name> mkdir, same arguments and code
# tree as small_pool.sh (protocol workers unchanged), no core pinning (the 6 pool slices cover every core). Waits for the
# FLASH lead_rows fix (36ded31d) preflight; exits when nothing of its kinds is left. Start: setsid nohup bash <this> &
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname $G); W=$P/Humanoid_benchmark-bai-07a80dd; PY=$G/envs/hb-baselines/bin/python
case $(hostname) in *master-0) RK=0;; *worker-0) RK=1;; *worker-1) RK=2;; *worker-2) RK=3;; *) exit 64;; esac
exec >> $H/logs/gpu67-rank$RK.log 2>&1; exec 9> /tmp/hb_gpu67.lock; flock -n 9 || exit 0
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT"
log() { echo "$(date -u) gpu67 rank $RK $*"; }
F=$G/pause-residual-20261127/flashfix.log
for i in $(seq 240); do tail -3 $F | grep -qE 'FIXOK|PREFLIGHTFAIL|FIXFAIL' && break; sleep 30; done
tail -3 $F | grep -q FIXOK || { log "FLASH fix preflight not ok, FLASH not released; ACT only"; }
declare -A PID JOB; log start
while true; do
  for g in "${!PID[@]}"; do kill -0 ${PID[$g]} 2>/dev/null && continue
    wait ${PID[$g]}; rc=$?; read -r N OUT <<< "${JOB[$g]}"; log "$N exit $rc"; [ $rc = 0 ] && touch $OUT/A800_DONE; unset PID[$g] JOB[$g]; done
  pending=0; hold=0; [ -f $H/hold-rank$RK ] && [ "$(date +%s)" -lt "$(cat $H/hold-rank$RK 2>/dev/null || echo 0)" ] && hold=1
  mapfile -t L < <(grep -vE '^\s*(#|$)' $H/jobs.txt)
  for line in "${L[@]}"; do
    read -r N K T D CON ST GATE EPS <<< "$line"
    case $K in flash|act) ;; *) continue ;; esac
    [ -d $H/claims/$N ] && continue
    [ "$GATE" != - ] && [ ! -f "$GATE" ] && continue
    pending=$((pending + 1)); [ $hold = 1 ] && continue
    free=""; for g in 6 7; do [ -n "${PID[$g]}" ] && continue
      [ -z "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && { free=$g; break; }; done
    [ -z "$free" ] && continue
    mkdir $H/claims/$N 2>/dev/null || continue
    echo "rank $RK GPU $free $(date -u +%FT%TZ) (gpu67 launcher)" > $H/claims/$N/by
    EA=""; [ -n "$EPS" ] && [ "$EPS" != all ] && EA="--episodes $EPS"; DD=$P/$D; RES=""
    if [ $K = flash ]; then OUT=$P/flash-runs/$T-b512-s$ST
      ARGS="--policy flash --contract $CON --dataset $DD $EA --out $OUT --steps $ST --batch-size 512 --workers 40 --log-every 50 --cache-dir $G/flash-cache/$T --inloop-task $T --inloop-code $G/eval-action-mse"
    else OUT=$P/act-runs/$T-b512-s$ST
      ARGS="--policy act --contract $CON --dataset $DD $EA --out $OUT --steps $ST --batch-size 512 --warmup 200 --seed 0 --workers 32 --log-every 50 --cache-dir /dev/shm/hb_act_cache_$T --inloop-task $T --inloop-code $G/eval-action-mse"; fi
    if [ -f $OUT/A800_DONE ] || [ -f $OUT/complete.json ]; then log "$N already complete"; continue; fi
    [ -f $OUT/train_state.pt ] && RES="--resume"
    mkdir -p $OUT/logs; cp $W/HB_CODE_COMMIT $OUT/code_commit.txt
    echo "Aliyun PAI DLC A800 80 GB, 1 GPU (rank $RK GPU $free), no core pinning (gpu67 launcher next to the 6-slot small pool) $(date -u +%FT%TZ)" > $OUT/hardware.txt
    log "start $N ($K $T $ST steps) GPU $free -> $OUT $RES"
    ( cd $W && exec setsid $NOENV CUDA_VISIBLE_DEVICES=$free TORCH_HOME=$G/torch-home $PY -I evaluation/baselines/train.py $ARGS $RES \
        >> $OUT/logs/train-a800.log 2>&1 < /dev/null ) &
    PID[$free]=$!; JOB[$free]="$N $OUT"
  done
  [ ${#PID[@]} = 0 ] && [ $pending = 0 ] && break
  sleep 60
done
log end
