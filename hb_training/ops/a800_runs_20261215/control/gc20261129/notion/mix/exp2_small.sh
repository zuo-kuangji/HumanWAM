#!/bin/bash
# 2026-12-01 (user via hb训练部署): FLASH new recipe on every Notion task + ACT experiments, single A800 GPU each.
#   FLASH: Humanoid_benchmark bai 0b8175f6 --norm v2 --encoder act (the recipe that gave A17/A18/A23 their first successes),
#     batch 512, seed 42, steps = ceil1000(32000 x mean frames / 544.33). Base 32000: the three 30000-step experiments all
#     had their lowest in-training MSE at the last step; their A20-equivalent bases were 32799 (A17), 33819 (A18),
#     26553 (A23), mean 31057 -> 32000.
#   ACT: --norm v2 experiment (A23 5000, A17 4000, A18 4000 = ceil1000(4000 x frames / 544.33)), batch 512, seed 0.
#   Commanded hands (g1_sonic_cmd) on G1, h2_sharpa on H2; outputs stay on the NAS (HF only after the owner adopts them).
#   setsid nohup bash exp2_small.sh <job> <gpu> > /dev/null 2>&1 &
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
W=$P/Humanoid_benchmark-bai-0b8175f; M=$G/control/gc20261129/notion/mix; mkdir -p $M
JOB=${1:?job}; GPU=${2:?gpu}
case $(hostname) in *master-0) R=0 ;; *worker-0) R=1 ;; *worker-1) R=2 ;; *worker-2) R=3 ;; *) R=x ;; esac
X=(--encoder act); NW=40; SEED=42; POL=flash; D=flash
case $JOB in
  groot_a15v3_01) exec bash $M/groot_a15v3_01.sh ;;  # 2026-12-06: GR00T A15 v3 pair (ranks 0,1), not a small model
  groot_c6v2_01) exec bash $M/groot_c6v2_01.sh ;;  # 2026-12-06: GR00T C6 v2 pair (ranks 0,1), not a small model
  groot_c6v2_02) exec bash $M/groot_c6v2_02.sh ;;
  groot_c6v2_03) exec bash $M/groot_c6v2_03.sh ;;  # 2026-12-13: retrain from scratch with rollback, yields to FastWAM
  groot_c6v2_04) exec bash $M/groot_c6v2_04.sh ;;  # 2026-12-14: filler past the early stop, yields to FastWAM
  groot9_*) exec bash $M/groot_new9.sh ${JOB#groot9_} ;;  # 2026-12-09: GR00T on the new 3-factor-trimmed tasks (pair job, groot_new9.tab)  # 2026-12-06: GR00T C6 v2 retry in 1000-step resumed segments (worker-0 OOM at 1388)
  fw12_*) exec bash $M/fastwam_new12.sh ${JOB#fw12_} ;;  # 2026-12-12: FastWAM on the new 3-factor-trimmed tasks (4-node job, fastwam_new12.tab)
  flash_a3v4pc)    T=a3v4pc    C=g1_sonic_cmd DS=a3-fridge-open-v4p-fe89f5b          S=17000 ;;
  flash_a7v4pc)    T=a7v4pc    C=g1_sonic_cmd DS=a7-cabinet-close-v4p-d3ec805        S=15000 ;;
  flash_a10v3c)    T=a10v3c    C=g1_sonic_cmd DS=a10-trolley-push-v3-6e410c5         S=50000 ;;
  flash_basketv2c) T=basketv2c C=g1_sonic_cmd DS=basket-trimv2-c4df4d4               S=32000 ;;
  flash_b5c)       T=b5c       C=g1_sonic_cmd DS=b5-chair-push-v1-b85b7e9            S=26000 ;;
  flash_b6v7c)     T=b6v7c     C=g1_sonic_cmd DS=b6-pedal-bin-v7-64e19a4             S=35000 ;;
  flash_b7gv3c)    T=b7gv3c    C=g1_sonic_cmd DS=b7-green-clothes-hamper-v3-81b2982  S=45000 ;;
  act_b8c)    POL=act D=act T=b8c    C=g1_sonic_cmd DS=b8-table-wipe-v1-3b2e618            S=5000 SEED=0 NW= X=() ;;
  act_a17cr4) POL=act D=act T=a17cr4 C=h2_sharpa    DS=a17-unscrew-bottle-cropped-v4-f710531 S=4000 SEED=0 NW= X=() ;;
  act_a18cr4) POL=act D=act T=a18cr4 C=h2_sharpa    DS=a18-pour-water-cropped-v4-73fd522  S=4000 SEED=0 NW= X=() ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
IT=$T
OUT=$P/$D-runs/$T-b512-nv2-0b8175f-s$S
exec >> $M/$JOB.log 2>&1; exec 9> /tmp/hb_mix_$JOB.lock; flock -n 9 || { echo "$(date -u) $JOB already running here"; exit 0; }
[ -f $OUT/A800_DONE ] && { echo "$(date -u) $JOB already done"; exit 0; }
[ -f $W/HB_CODE_COMMIT ] || { echo "code copy missing"; exit 3; }
for i in $(seq 240); do [ -f $M/cache-$IT.ok ] && break; [ $i = 1 ] && echo "$(date -u) waiting for in-loop cache $IT"; sleep 60; done
[ -f $M/cache-$IT.ok ] || { echo "$(date -u) in-loop cache $IT not ready -> not starting"; exit 3; }
mkdir -p $OUT; RES=(); ls -d $OUT/checkpoints/step-* > /dev/null 2>&1 && RES=(--resume)
ACT=$M/active-$JOB-rank$R; echo "$(hostname) gpu $GPU $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
NOENV="env -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK -u ROLE_RANK -u MASTER_ADDR -u MASTER_PORT -u TORCHELASTIC_RUN_ID"
WK=(); [ -n "$NW" ] && WK=(--workers $NW)
ARGS=(--policy $POL --contract $C --dataset $P/$DS/data --steps $S --batch-size 512 --seed $SEED "${WK[@]}" --norm v2 "${X[@]}"
      --inloop-task $IT --inloop-code $G/eval-action-mse
      --protocol-exception "owner 2026-12-01: --norm v2${X:+ + --encoder act} (Humanoid_benchmark bai 0b8175f6), $S steps; FLASH: adopted for every Notion task, ACT: experiment"
      --out $OUT "${RES[@]}")
echo "$(date -u) $(hostname) START $JOB gpu $GPU -> $OUT ${RES[*]}"
cd $W
LOG=$OUT/train-a800.log
setsid $NOENV RANK=0 WORLD_SIZE=1 CUDA_VISIBLE_DEVICES=$GPU TORCH_HOME=$G/torch-home OMP_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $G/envs/hb-baselines/bin/python -I -c "
import runpy, sys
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
