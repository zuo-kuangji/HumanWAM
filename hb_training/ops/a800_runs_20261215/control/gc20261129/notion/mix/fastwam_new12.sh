#!/bin/bash
# 2026-12-12 hb训练部署 (user 12-09: FastWAM on every new task after GR00T and Psi-Zero). One 4-node FastWAM run, started on every
# rank by the mix plan line "small fw12_<task> 0" (exp2_small.sh) followed by "wait". Parameters: fastwam_new12.tab.
# Waits (no timeout) until all four ranks are here, then hb_fastwam/fastwam_task_nv2.sh: 4 x 8 x 16 = 512, no accumulation, seed 42,
# lr 1e-4 cosine, norm v2, aug v2, commanded hands, in-loop MSE every 250 steps (key <task>), checkpoints ~60 % / ~80 % / last + best.
# Early stop: control/earlystop/runs.json fastwam-<task>-nv2 (patience 6, warm-up 5 %).
# To let the plan go on without this run BEFORE it has started: touch mix/fw12-<task>.skip
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}; T=${1:?task}
read -r STEPS PROF PORT SAVES < <(awk -v t=$T '$1==t{print $2,$3,$4,$5}' $M/fastwam_new12.tab)
[ -n "$SAVES" ] || exit 2
exec >> $M/fw12_$T-rank$RK.log 2>&1
ACT=$M/active-fw12_$T-rank$RK; RDY=$M/fw12-$T.ready-rank$RK; echo "$(hostname) $(date -u)" > $ACT; trap 'rm -f $ACT $RDY' EXIT
RUN=$T-nv2-s$STEPS; ROOT=$G/fastwam/runs/$RUN
log() { echo "$(date -u) rank $RK fw12 $T $*" | tee -a $M/mix.log; }
[ -f $ROOT/complete.json ] || [ -f $ROOT/early_stop.json ] && { log "already finished"; exit 0; }
[ -f $G/fastwam/new12-$T.ok ] || { log "SKIP: $G/fastwam/new12-$T.ok missing (data / CPU check not passed)"; exit 3; }
log "ready, waiting for the other ranks"; date -u > $RDY
while true; do
  [ -f $M/fw12-$T.skip ] && { log "skip file -> not started"; exit 0; }
  n=0; for r in 0 1 2 3; do [ -f $M/fw12-$T.ready-rank$r ] && n=$((n + 1)); done
  [ $n = 4 ] && break
  sleep 20
done
sleep 45  # every rank sees all four markers before any of them can leave
log "start $RUN master ${MASTER_ADDR:?} port $PORT steps $STEPS saves $SAVES"
export HB_STEPS=$STEPS HB_SAVE=$STEPS HB_FW_SAVE_STEPS=$SAVES HB_RUN=$RUN HB_INLOOP_TASK=$T
env -u HB_DELAY_PROB bash $G/hb_fastwam/fastwam_task_nv2.sh $T $PROF $PORT
log "end rc=$? complete=$([ -f $ROOT/complete.json ] && echo yes || echo no) early_stop=$([ -f $ROOT/early_stop.json ] && echo yes || echo no)"
