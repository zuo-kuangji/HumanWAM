#!/bin/bash
# 2026-12-01 user: ODE with the new recipe (Humanoid_benchmark bai 0b8175f6 --norm v2 --encoder act, as FLASH) on every
# other Notion task. Steps = ceil1000(32000 x mean frames / 544.33) (same base as FLASH: the A23 / A18 ODE experiments had
# their lowest in-training MSE at 30000; A17 early-stopped at 10750). batch 512, seed 42, workers 32, commanded hands,
# single A800 GPU next to a Psi-Zero run (memory cap HB_FRAC, as the 11-30 ODE experiments).
#   setsid nohup bash ode_nv2.sh <job> <gpu> [frac] > /dev/null 2>&1 &
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
W=$P/Humanoid_benchmark-bai-0b8175f; M=$G/control/gc20261129/notion/mix; mkdir -p $M
JOB=${1:?job}; GPU=${2:?gpu}; FRAC=${3:-}
case $(hostname) in *master-0) R=0 ;; *worker-0) R=1 ;; *worker-1) R=2 ;; *worker-2) R=3 ;; *) R=x ;; esac
case $JOB in
  ode_a3v4pc)    T=a3v4pc    DS=a3-fridge-open-v4p-fe89f5b          S=17000 ;;
  ode_a7v4pc)    T=a7v4pc    DS=a7-cabinet-close-v4p-d3ec805        S=15000 ;;
  ode_a10v3c)    T=a10v3c    DS=a10-trolley-push-v3-6e410c5         S=50000 ;;
  ode_basketv2c) T=basketv2c DS=basket-trimv2-c4df4d4               S=32000 ;;
  ode_b5c)       T=b5c       DS=b5-chair-push-v1-b85b7e9            S=26000 ;;
  ode_b6v7c)     T=b6v7c     DS=b6-pedal-bin-v7-64e19a4             S=35000 ;;
  ode_b7gv3c)    T=b7gv3c    DS=b7-green-clothes-hamper-v3-81b2982  S=45000 ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
IT=$T; OUT=$P/ode-runs/$T-b512-nv2-0b8175f-s$S
exec >> $M/$JOB.log 2>&1; exec 9> /tmp/hb_mix_$JOB.lock; flock -n 9 || { echo "$(date -u) $JOB already running here"; exit 0; }
[ -f $OUT/A800_DONE ] && { echo "$(date -u) $JOB already done"; exit 0; }
[ -f $W/HB_CODE_COMMIT ] || { echo "code copy missing"; exit 3; }
[ -f $G/eval-action-mse/cache/$IT/train10/meta.json ] || { echo "$(date -u) in-loop cache $IT missing"; exit 3; }
mkdir -p $OUT; RES=(); ls -d $OUT/checkpoints/step-* > /dev/null 2>&1 && RES=(--resume)
ACT=$M/active-$JOB-rank$R; echo "$(hostname) gpu $GPU $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
NOENV="env -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u ROLE_RANK -u MASTER_ADDR -u MASTER_PORT -u TORCHELASTIC_RUN_ID"
ARGS=(--policy ode_mlp --contract g1_sonic_cmd --dataset $P/$DS/data --steps $S --batch-size 512 --seed 42 --workers 32
      --norm v2 --encoder act --inloop-task $IT --inloop-code $G/eval-action-mse
      --protocol-exception "owner 2026-12-01: ODE new recipe --norm v2 + --encoder act (Humanoid_benchmark bai 0b8175f6) on every Notion task, $S steps = ceil1000(32000 x mean frames / 544.33)"
      --out $OUT "${RES[@]}")
echo "$(date -u) $(hostname) START $JOB gpu $GPU frac ${FRAC:-none} -> $OUT ${RES[*]}"
cd $W
LOG=$OUT/train-a800.log
setsid $NOENV RANK=0 WORLD_SIZE=1 CUDA_VISIBLE_DEVICES=$GPU TORCH_HOME=$G/torch-home OMP_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HB_FRAC="$FRAC" $G/envs/hb-baselines/bin/python -I -c "
import os, runpy, sys
f = os.environ.get('HB_FRAC')
if f:
    import torch
    torch.cuda.set_per_process_memory_fraction(float(f), 0)
sys.argv = ['evaluation/baselines/train.py'] + sys.argv[1:]
runpy.run_path('evaluation/baselines/train.py', run_name='__main__')" "${ARGS[@]}" >> $LOG 2>&1 &
PID=$!; echo "$(date -u) python pid $PID (process group $PID)"
while kill -0 $PID 2>/dev/null; do
  sleep 60
  if [ $(( $(date +%s) - $(stat -c %Y $LOG) )) -gt 600 ] && tail -n 40 $LOG | grep -q 'Traceback\|Error'; then
    echo "$(date -u) $JOB: error in the log and no output for 10 min -> kill process group $PID"
    kill -TERM -- -$PID; sleep 20; kill -KILL -- -$PID 2>/dev/null
  fi
done
wait $PID; rc=$?
grep -q 'Traceback' <(tail -n 40 $LOG) && [ $rc = 0 ] && rc=1
echo "$(date -u) $JOB exit $rc"; [ $rc = 0 ] && touch $OUT/A800_DONE; exit $rc
