#!/bin/bash
# Relay cmd item (2026-11-27 user): single-GPU small-model pool (FM-DiT, FLASH, ODE, ACT) - small models go before the big three.
# Every node runs this; each node keeps up to MAXJ jobs on its free GPUs and claims the next job of jobs.txt atomically (mkdir
# claims/<name>), so one 30000-step job never blocks a whole node row. jobs.txt is re-read every minute (new jobs can be appended).
#   job line: <name> <kind> <task> <data dir under $P> <contract> <steps> <gate file or -> [episodes]
#   kinds: ode (ODE-MLP, REPRODUCIBILITY 4.7), flash (4.6), act (hb_baselines ACT b512 seeded recipe), fmdit (FM-DiT v1, seed 0),
#   fmdit_cont (FM-DiT v2 B6 cont30k). Code: Humanoid_benchmark bai 07a80dd9 for every kind (owner 2026-11-27: small models save
#   6 checkpoints spread evenly over the steps = train.py default; no --save-every).
# A gated job waits until its gate exists; it is dropped once $G/newtrim-20261127/all.done exists without its gate.
# hold-rank<R> (content: epoch seconds) keeps rank R from claiming new jobs until then (A800 eval pilot).
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname $G); W650=$P/Humanoid_benchmark-bai-07a80dd; PY=$G/envs/hb-baselines/bin/python
RK=${RANK:?DLC RANK missing}; MAXJ=${HB_SMALL_MAXJ:-6}; NCPU=$(nproc); mkdir -p $H/claims $H/logs
NOENV="env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u MASTER_ADDR -u MASTER_PORT"
log() { echo "$(date -u) rank $RK $*"; }
for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 10; done
declare -A PID JOB; log "small pool start (max $MAXJ jobs, $NCPU cores)"
launch() {  # name kind task data contract steps gate episodes gpu slot
  local N=$1 K=$2 T=$3 D=$P/$4 CON=$5 ST=$6 EPS=$8 g=$9 s=${10} OUT W EA="" RES="" C0 C1 ARGS
  [ -n "$EPS" ] && [ "$EPS" != all ] && EA="--episodes $EPS"
  C0=$((s * NCPU / MAXJ)); C1=$(((s + 1) * NCPU / MAXJ - 1))
  case $K in
    ode)   W=$W650; OUT=$P/ode-runs/$T-b512-s$ST
           ARGS="--policy ode_mlp --contract $CON --dataset $D $EA --out $OUT --steps $ST --batch-size 512 --workers 32 --log-every 50 --cache-dir $G/flash-cache/$T --inloop-task $T --inloop-code $G/eval-action-mse" ;;
    flash) W=$W650; OUT=$P/flash-runs/$T-b512-s$ST
           ARGS="--policy flash --contract $CON --dataset $D $EA --out $OUT --steps $ST --batch-size 512 --workers 40 --log-every 50 --cache-dir $G/flash-cache/$T --inloop-task $T --inloop-code $G/eval-action-mse" ;;
    act)   W=$W650; OUT=$P/act-runs/$T-b512-s$ST
           ARGS="--policy act --contract $CON --dataset $D $EA --out $OUT --steps $ST --batch-size 512 --warmup 200 --seed 0 --workers 32 --log-every 50 --cache-dir /dev/shm/hb_act_cache_$T --inloop-task $T --inloop-code $G/eval-action-mse" ;;
    fmdit) W=$W650; OUT=$P/fmdit-runs/$T-fm_dit-b512-s$ST
           ARGS="--policy fm_dit --contract $CON --dataset $D $EA --out $OUT --steps $ST --batch-size 512 --workers 32 --log-every 50 --cache-dir /dev/shm/hb_fmdit_cache_$T --inloop-task $T --inloop-code $G/eval-action-mse" ;;
    fmdit_cont) W=$W650; OUT=$P/fmdit-runs/b6v6p-fm_dit_v2-b512-s12000-cont30k
           ARGS="--policy fm_dit_v2 --contract $CON --dataset $D --episodes 0:542 --out $OUT --init-from $P/fmdit-runs/b6v6p-fm_dit_v2-b512-s12000/checkpoints/step-012000 --steps $ST --batch-size 512 --seed 42 --workers 32 --log-every 50 --cache-dir /dev/shm/hb_b6v6p_cache --inloop-task $T --inloop-code $G/eval-action-mse"
           ARGS="$ARGS --continuation-exception" ;;
    *) log "unknown kind $K for $N"; return 1 ;;
  esac
  if [ -f $OUT/A800_DONE ] || [ -f $OUT/complete.json ]; then log "$N already complete"; return 1; fi
  [ "$K" != fmdit_cont ] && [ -f $OUT/train_state.pt ] && RES="--resume"
  mkdir -p $OUT/logs; git -C $W rev-parse HEAD > $OUT/code_commit.txt 2>/dev/null; [ -f $W/HB_CODE_COMMIT ] && cp $W/HB_CODE_COMMIT $OUT/code_commit.txt
  echo "Aliyun PAI DLC A800 80 GB, 1 GPU (rank $RK GPU $g), cores $C0-$C1 of $NCPU, small pool $(date -u +%FT%TZ)" > $OUT/hardware.txt
  log "start $N ($K $T $ST steps) GPU $g cores $C0-$C1 -> $OUT $RES"
  if [ "$K" = fmdit_cont ]; then
    ( cd $W && exec setsid $NOENV CUDA_VISIBLE_DEVICES=$g TORCH_HOME=$G/torch-home taskset -c $C0-$C1 $PY -I evaluation/baselines/train.py $ARGS \
        "owner 2026-11-27: 30000 continuation steps (protocol 2000) to find where FM-DiT v2 converges best" >> $OUT/logs/train-a800.log 2>&1 < /dev/null ) &
  else
    ( cd $W && exec setsid $NOENV CUDA_VISIBLE_DEVICES=$g TORCH_HOME=$G/torch-home taskset -c $C0-$C1 $PY -I evaluation/baselines/train.py $ARGS $RES \
        >> $OUT/logs/train-a800.log 2>&1 < /dev/null ) &
  fi
  PID[$g]=$!; JOB[$g]="$N $OUT $s"
}
while true; do
  for g in "${!PID[@]}"; do kill -0 ${PID[$g]} 2>/dev/null && continue
    wait ${PID[$g]}; rc=$?; read -r N OUT s <<< "${JOB[$g]}"; log "$N exit $rc"; [ $rc = 0 ] && touch $OUT/A800_DONE
    unset PID[$g] JOB[$g]
  done
  pending=0; hold=0; [ -f $H/hold-rank$RK ] && [ "$(date +%s)" -lt "$(cat $H/hold-rank$RK 2>/dev/null || echo 0)" ] && hold=1
  mapfile -t L < <(grep -vE '^\s*(#|$)' $H/jobs.txt)
  for line in "${L[@]}"; do
    read -r N K T D CON ST GATE EPS <<< "$line"
    [ -d $H/claims/$N ] && continue
    if [ "$GATE" != - ] && [ ! -f "$GATE" ]; then [ -f $G/newtrim-20261127/all.done ] || pending=$((pending + 1)); continue; fi
    pending=$((pending + 1)); [ $hold = 1 ] && continue; [ ${#PID[@]} -ge $MAXJ ] && continue
    used=" ${!PID[*]} "; slots_used=" $(for q in "${!PID[@]}"; do echo ${JOB[$q]##* }; done | tr '\n' ' ') "; free=""; slot=""
    for g in 0 1 2 3 4 5 6 7; do case "$used" in *" $g "*) continue ;; esac
      [ -z "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && { free=$g; break; }; done
    for s in $(seq 0 $((MAXJ - 1))); do case "$slots_used" in *" $s "*) continue ;; esac; slot=$s; break; done
    [ -z "$free" ] || [ -z "$slot" ] && continue
    mkdir $H/claims/$N 2>/dev/null || continue
    echo "rank $RK GPU $free $(date -u +%FT%TZ)" > $H/claims/$N/by
    launch $N $K $T $D $CON $ST "$GATE" "$EPS" $free $slot || true
  done
  [ ${#PID[@]} = 0 ] && [ $pending = 0 ] && break
  sleep 60
done
log "small pool end"; exit 0
