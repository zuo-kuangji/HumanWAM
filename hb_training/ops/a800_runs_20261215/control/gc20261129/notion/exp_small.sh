#!/bin/bash
# 2026-11-30 user (via hb训练部署): experimental small models on the A800 NEXT TO the Notion big models (accepting that the big
# models slow down): ODE A23 (b8), ODE A18, FLASH A17, ODE A17. Humanoid_benchmark bai 0b8175f6 (--norm v2 --encoder act),
# 30000 steps, batch 512, seed 42, single GPU (RANK=0 WORLD_SIZE=1), no HF upload (outputs stay on the NAS).
#   setsid nohup bash exp_small.sh <job> <gpu> [mem_frac] > /dev/null 2>&1 &      job: ode_b8 | ode_a18 | flash_a17 | ode_a17
# mem_frac: torch.cuda.set_per_process_memory_fraction cap, so the small job runs out of memory itself instead of the big
# model next to it (Psi-Zero uses ~69 GB per GPU -> no room; GR00T ~29 GB -> cap 0.45). Re-running resumes (--resume).
# While it runs: notion/exp/active-<job>-rank<R> (tail_big_v3.sh starts a Psi-Zero item on a pair only when none is left).
# A crashed python that hangs (seen 11-30: OOM traceback, process alive, memory held) is killed after 10 min without output.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
W=$P/Humanoid_benchmark-bai-0b8175f; L=$G/control/gc20261129/notion/exp; mkdir -p $L
JOB=${1:?job}; GPU=${2:?gpu}; FRAC=${3:-}
case $(hostname) in *master-0) R=0 ;; *worker-0) R=1 ;; *worker-1) R=2 ;; *worker-2) R=3 ;; *) R=x ;; esac
case $JOB in
  ode_b8)    POL=ode_mlp D=ode   T=b8     C=g1_sonic_cmd DS=b8-table-wipe-v1-3b2e618          ID=humanoid-benchmark/b8-table-wipe-expert-v1@3b2e6180508f84f70fda8b33cd3e41c14225f0b5 IT=b8c    NW=32 ;;
  ode_a18)   POL=ode_mlp D=ode   T=a18cr4 C=h2_sharpa    DS=a18-pour-water-cropped-v4-73fd522 ID=humanoid-benchmark/a18-pour-water@73fd5225fea97662b6ff45893a170f85f2aa35bf IT=a18cr4 NW=32 ;;
  ode_a17)   POL=ode_mlp D=ode   T=a17cr4 C=h2_sharpa    DS=a17-unscrew-bottle-cropped-v4-f710531 ID=humanoid-benchmark/a17-unscrew-bottle@f71053140324e79082b84d99eafdefc6e6c9bcf3 IT=a17cr4 NW=32 ;;
  flash_a17) POL=flash   D=flash T=a17cr4 C=h2_sharpa    DS=a17-unscrew-bottle-cropped-v4-f710531 ID=humanoid-benchmark/a17-unscrew-bottle@f71053140324e79082b84d99eafdefc6e6c9bcf3 IT=a17cr4 NW=40 ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
OUT=$P/$D-runs/$T-b512-exp-0b8175f-s30000
exec >> $L/$JOB.log 2>&1; exec 9> /tmp/hb_exp_$JOB.lock; flock -n 9 || { echo "$(date -u) $JOB already running here"; exit 0; }
[ -f $OUT/A800_DONE ] && { echo "$(date -u) $JOB already done"; exit 0; }
[ -f $W/HB_CODE_COMMIT ] || { echo "code copy missing"; exit 3; }
ls -d $G/eval-action-mse/cache/$IT > /dev/null || { echo "in-loop cache $IT missing"; exit 3; }
mkdir -p $OUT; RES=(); ls -d $OUT/checkpoints/step-* > /dev/null 2>&1 && RES=(--resume)
ACT=$L/active-$JOB-rank$R; echo "$(hostname) gpu $GPU $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
NOENV="env -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u ROLE_RANK -u MASTER_ADDR -u MASTER_PORT -u TORCHELASTIC_RUN_ID"
ARGS=(--policy $POL --contract $C --dataset $P/$DS/data --dataset-id $ID --steps 30000 --batch-size 512 --seed 42
      --workers $NW --norm v2 --encoder act --inloop-task $IT --inloop-code $G/eval-action-mse
      --protocol-exception "owner 2026-11-30: experimental --norm v2 + --encoder act, 30000 steps; not the default hb_baselines recipe"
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
