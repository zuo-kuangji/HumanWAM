#!/bin/bash
# 2026-12-09 hb训练部署 (user 12-09: GR00T first on every new 3-factor-trimmed HF dataset, then Psi-Zero, then FastWAM).
# GR00T from the N1.7 base, 2 nodes (ranks lo, lo+1) x 8 x 32 = 512, no accumulation, lr 1e-4, warm-up 5 %, seed 42 (hb_launch),
# steps = ceil1000(20000 x mean frames / 544.33), release checkpoints ~60 % / ~80 % / last (save-override groot-<task>) + best
# (es_watch runs.json groot-<task>-b512, warm-up 5 %, patience 6), in-loop MSE key <task>, aug v2, commanded hands (G1).
# Trained in resumed segments (full checkpoint every <segment> steps, segment stopped by exact process group, resumed with
# --resume_from_checkpoint), same as groot_c6v2_02.sh: GR00T's video pipeline grows host RAM on long episodes. A failed
# segment drops the segment length to 1000 (seg-groot-<task>). Parameters: groot_new9.tab. Started by exp2_small.sh groot9_<task>.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}; T=${1:?task}; L=$G/newtask-20261209
read -r STEPS LO PROF SEG REL < <(awk -v t=$T '$1==t{print $2,$3,$4,$5,$6}' $M/groot_new9.tab)
[ -n "$REL" ] || exit 2
case $RK in $LO|$((LO + 1))) ;; *) exit 0 ;; esac
exec >> $M/groot9_$T-rank$RK.log 2>&1
ACT=$M/active-groot9_$T-rank$RK; echo "$(hostname) $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
ROOT=$G/groot-runs-2x32/$T; OUT=$ROOT/production; mkdir -p $ROOT/logs; GL=$ROOT/logs/guard-rank$RK.log
log() { echo "$(date -u) $*" | tee -a $GL; }
log "rank $RK start task $T steps $STEPS pair $LO profile $PROF segment $SEG release $REL"
until [ -f $L/groot-$T.ok ]; do
  if [ -f $L/groot-$T.failed ] || [ -f $L/register.failed ] || [ -f $L/align-$T.failed ]; then log "data preparation failed -> skip"; exit 4; fi
  sleep 60
done
[ -e $ROOT/production-complete.json ] && { log "already complete"; exit 0; }
L1=$G/hb_groot/groot_pair2x32_g1_scaled_r.sh; [ $PROF = h2 ] && L1=$G/hb_groot/groot_pair2x32_h2_scaled_r.sh
SF=$G/control/save-override/seg-groot-$T; [ -s $SF ] || echo $SEG > $SF
last_ck() { for d in $OUT/checkpoint-*; do [ -f $d/trainer_state.json ] && [ -f $d/scheduler.pt ] && echo ${d##*-}; done 2>/dev/null | sort -n | tail -1; }
unset HB_DELAY_PROB
export HB_STEPS=$STEPS HB_SAVE=1000 HB_INLOOP_TASK=$T HB_SEG=$SEG
PB=31401; [ $LO = 2 ] && PB=31601
seg=0 fails=0
while [ ! -f $ROOT/production-complete.json ] && [ ! -f $ROOT/early_stop.json ] && [ $fails -lt 3 ] && [ $seg -lt 200 ]; do
  seg=$((seg + 1)); start=$(last_ck); extra=""; [ -n "$start" ] && extra="--resume_from_checkpoint"
  until [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 20000')" ]; do sleep 20; done
  port=$((PB + 2 * (seg % 90)))
  log "segment $seg from ${start:-scratch} port $port seglen $(cat $SF) free_g=$(free -g | awk '/^Mem/{print $7}')"
  HB_GROOT_EXTRA=$extra setsid bash $L1 $T $T $port $port &
  pid=$! stopped=0
  while kill -0 $pid 2>/dev/null; do
    now=$(last_ck)
    if [ $stopped = 0 ] && [ -n "$now" ] && [ "$now" != "${start:-0}" ] && [ "$now" -lt $STEPS ]; then
      sleep 60; log "checkpoint-$now complete: stopping segment (pgid $pid) to reset host RAM; free_g=$(free -g | awk '/^Mem/{print $7}')"
      kill -TERM -- -$pid; sleep 45; kill -KILL -- -$pid 2>/dev/null; stopped=1
    fi
    sleep 20
  done
  wait $pid; rc=$?
  log "segment $seg rc=$rc stopped=$stopped last_ck=$(last_ck)"
  if [ $stopped = 0 ] && [ $rc != 0 ] && [ ! -f $ROOT/early_stop.json ]; then fails=$((fails + 1)); echo 1000 > $SF; log "failed segment -> segment length 1000"; fi
  if [ $RK = $LO ]; then
    cur=$(last_ck)
    for d in $OUT/checkpoint-*; do
      s=${d##*-}; case ",$REL," in *",$s,"*) continue ;; esac
      [ -n "$cur" ] && [ "$s" -lt "$cur" ] && rm -rf "$d" && log "pruned resume checkpoint-$s"
    done
  fi
  sleep 30
done
log "end: complete=$([ -f $ROOT/production-complete.json ] && echo yes || echo no) early_stop=$([ -f $ROOT/early_stop.json ] && echo yes || echo no) segments=$seg fails=$fails"
if [ $RK = $LO ] && [ -f $ROOT/production-complete.json ]; then python3 - $ROOT <<'PYEOF'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]) / "production-complete.json"; d = json.load(open(p))
d["resume_note"] = ("trained in resumed segments (--resume_from_checkpoint: weights, optimizer, scheduler, RNG; GR00T ignore_data_skip) "
                    "to keep host RAM bounded on long episodes; recipe, layout, steps and seed unchanged")
json.dump(d, open(p, "w"), indent=1); print("RESUME_NOTE_ADDED")
PYEOF
fi
