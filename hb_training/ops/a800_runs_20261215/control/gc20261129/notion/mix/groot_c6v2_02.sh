#!/bin/bash
# 2026-12-06 hb训练部署: GR00T C6 v2 (G1, ego_view + chest, commanded hands), 77000 steps, 2 nodes (ranks 0,1) x 8 x 32 = 512,
# no accumulation, lr 1e-4, seed 42, save list 46000 / 62000 / 77000 + best after half, in-loop MSE c6v2, es groot-c6v2-b512.
# SEGMENTED: the first try (groot_c6v2_01.sh) was OOM-killed on worker-0 at step 1388 (DataLoader worker killed, host RAM
# growth in the GR00T video pipeline on long episodes, as A14 / the H2 3-camera runs; C6 has ~2069 frames per episode).
# Same fix as A14 v2 (groot_resume_a14v2.sh): a full checkpoint every 1000 steps, then the segment is stopped (exact process
# group of the launcher, no pkill -f) and resumed with --resume_from_checkpoint (weights, optimizer, scheduler, RNG; GR00T
# ignore_data_skip). Older resume checkpoints (not in the release list) are deleted by rank 0 once a newer one exists.
# Ends on production-complete.json, early_stop.json (es_watch), 3 failed segments, or 120 segments.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}
case $RK in 0|1) ;; *) exit 0 ;; esac
exec >> $M/groot_c6v2_02-rank$RK.log 2>&1
ACT=$M/active-groot_c6v2_02-rank$RK; echo "$(hostname) $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
T=c6v2; ROOT=$G/groot-runs-2x32/$T; OUT=$ROOT/production; mkdir -p $ROOT/logs; GL=$ROOT/logs/guard-rank$RK.log
log() { echo "$(date -u) $*" | tee -a $GL; }
log "rank $RK start"
[ -e $ROOT/production-complete.json ] && { log "already complete"; exit 0; }
last_ck() { for d in $OUT/checkpoint-*; do [ -f $d/trainer_state.json ] && [ -f $d/scheduler.pt ] && echo ${d##*-}; done 2>/dev/null | sort -n | tail -1; }
unset HB_DELAY_PROB
export HB_STEPS=77000 HB_SAVE=1000 HB_INLOOP_TASK=c6v2 HB_SEG=1000
seg=0 fails=0
while [ ! -f $ROOT/production-complete.json ] && [ ! -f $ROOT/early_stop.json ] && [ $fails -lt 3 ] && [ $seg -lt 120 ]; do
  seg=$((seg + 1)); start=$(last_ck); extra=""; [ -n "$start" ] && extra="--resume_from_checkpoint"
  until [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 20000')" ]; do sleep 20; done
  port=$((31001 + 2 * (seg % 200)))
  log "segment $seg from ${start:-scratch} port $port free_g=$(free -g | awk '/^Mem/{print $7}')"
  HB_GROOT_EXTRA=$extra setsid bash $G/hb_groot/groot_pair2x32_g1_scaled_r.sh $T none $port $port &
  pid=$! stopped=0
  while kill -0 $pid 2>/dev/null; do
    now=$(last_ck)
    if [ $stopped = 0 ] && [ -n "$now" ] && [ "$now" != "${start:-0}" ] && [ "$now" -lt 77000 ]; then
      sleep 60; log "checkpoint-$now complete: stopping segment (pgid $pid) to reset host RAM; free_g=$(free -g | awk '/^Mem/{print $7}')"
      kill -TERM -- -$pid; sleep 45; kill -KILL -- -$pid 2>/dev/null; stopped=1
    fi
    sleep 20
  done
  wait $pid; rc=$?
  log "segment $seg rc=$rc stopped=$stopped last_ck=$(last_ck)"
  [ $stopped = 1 ] || [ $rc = 0 ] || fails=$((fails + 1))
  if [ $RK = 0 ]; then
    cur=$(last_ck)
    for d in $OUT/checkpoint-*; do
      s=${d##*-}; case " 46000 62000 77000 " in *" $s "*) continue ;; esac
      [ -n "$cur" ] && [ "$s" -lt "$cur" ] && rm -rf "$d" && log "pruned resume checkpoint-$s"
    done
  fi
  sleep 30
done
log "end: complete=$([ -f $ROOT/production-complete.json ] && echo yes || echo no) early_stop=$([ -f $ROOT/early_stop.json ] && echo yes || echo no) segments=$seg fails=$fails"
if [ $RK = 0 ] && [ -f $ROOT/production-complete.json ]; then python3 - $ROOT <<'EOF'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]) / "production-complete.json"; d = json.load(open(p))
d["resume_note"] = ("host-RAM growth in the GR00T video data pipeline (first try OOM-killed on worker-0 at step 1388): trained in "
                    "1000-step segments, each resumed from the previous full checkpoint (--resume_from_checkpoint: weights, optimizer, "
                    "scheduler, RNG; GR00T ignore_data_skip); recipe, layout, steps and seed unchanged")
json.dump(d, open(p, "w"), indent=1); print("RESUME_NOTE_ADDED")
EOF
fi
