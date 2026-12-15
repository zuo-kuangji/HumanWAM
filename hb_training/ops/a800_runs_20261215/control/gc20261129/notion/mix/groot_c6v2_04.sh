#!/bin/bash
# 2026-12-14 hb: GPU filler for ranks 0,1 until FastWAM has four nodes. Continues GR00T C6 v2 from checkpoint-24750 PAST its early stop
# (25250, 12-13 16:49Z). NOT the official result: that one is kept in groot-runs-2x32/c6v2.es25250-20261213. Yields as 03 did.
# 2026-12-13 hb训练部署: GR00T C6 v2 from scratch again, filler for ranks 0,1 until FastWAM can have all four nodes.
# Same recipe as groot_c6v2_02.sh (77000 steps, 2 x 8 x 32, lr 1e-4, seed 42, save 46000/62000/77000 + best, es patience 6).
# The 12-06 run lost stability near step 9600 (loss 0.04 -> 1.4, nMSE 0.034 -> 3.26) and the early stop ended it while it was
# recovering; kept as groot-runs-2x32/c6v2.diverged-20261206. New here:
#  - the previous resume checkpoint is kept too; when the last nMSE is > 3 x the minimum (c6_div.py) rank 0 deletes the newer
#    checkpoints and the next segment resumes from the last good one (at most 3 times);
#  - yields to FastWAM: once ranks 2 and 3 both wait in fw12_a12c, the run leaves after the current segment (resumable later).
# Not started when mix/groot_c6v2_04.skip exists. C6DRY=1: print the decisions, start nothing.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}
case $RK in 0|1) ;; *) exit 0 ;; esac
[ -f $M/groot_c6v2_04.skip ] && exit 0
T=c6v2; ROOT=$G/groot-runs-2x32/$T; OUT=$ROOT/production; J=$ROOT/logs/inloop-mse.jsonl; GL=$ROOT/logs/guard-rank$RK.log
cks() { for d in $OUT/checkpoint-*; do [ -f $d/trainer_state.json ] && [ -f $d/scheduler.pt ] && echo ${d##*-}; done 2>/dev/null | sort -n; }
last_ck() { cks | tail -1; }
if [ -n "${C6DRY:-}" ]; then echo "rank $RK last_ck=$(last_ck) back=$(python3 $M/c6_div.py check $J "$(cks | paste -sd,)")"; exit 0; fi
exec >> $M/groot_c6v2_04-rank$RK.log 2>&1
ACT=$M/active-groot_c6v2_04-rank$RK; echo "$(hostname) $(date -u)" > $ACT; trap 'rm -f $ACT' EXIT
mkdir -p $ROOT/logs
log() { echo "$(date -u) $*" | tee -a $GL; }
log "rank $RK start (04)"
[ -e $ROOT/production-complete.json ] && { log "already complete"; exit 0; }
unset HB_DELAY_PROB
export HB_STEPS=77000 HB_SAVE=1000 HB_INLOOP_TASK=c6v2 HB_SEG=750
seg=0 fails=0 back=0
while [ ! -f $ROOT/production-complete.json ] && [ $fails -lt 3 ] && [ $seg -lt 200 ]; do
  B=$(python3 $M/c6_div.py check $J "$(cks | paste -sd,)")
  if [ -n "$B" ]; then
    back=$((back + 1)); log "DIVERGED at checkpoint-$(last_ck): going back to ${B} (rollback $back)"
    [ $back -gt 3 ] && { log "4th divergence -> giving up"; break; }
    if [ $RK = 0 ]; then
      for s in $(cks); do [ "$s" -gt "$B" ] && rm -rf "$OUT/checkpoint-$s" && log "removed diverged checkpoint-$s"; done
      python3 $M/c6_div.py trim $J $B
    else
      until [ "$(last_ck || echo 0)" = "${B/#0/}" ]; do sleep 10; done; sleep 20
    fi
  fi
  seg=$((seg + 1)); start=$(last_ck); extra=""; [ -n "$start" ] && extra="--resume_from_checkpoint"
  until [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 20000')" ]; do sleep 20; done
  port=$((31801 + 2 * (seg % 90)))
  log "segment $seg from ${start:-scratch} port $port free_g=$(free -g | awk '/^Mem/{print $7}')"
  HB_GROOT_EXTRA=$extra setsid bash $G/hb_groot/groot_pair2x32_g1_scaled_r.sh $T none $port $port &
  pid=$! stopped=0
  while kill -0 $pid 2>/dev/null; do
    now=$(last_ck)
    if [ $stopped = 0 ] && [ -n "$now" ] && [ "$now" != "${start:-0}" ] && [ "$now" -lt 77000 ]; then
      # decided by rank 0 alone, > 100 s before either rank looks at the marker
      [ $RK = 0 ] && [ -f $M/fw12-a12c.ready-rank2 ] && [ -f $M/fw12-a12c.ready-rank3 ] && date -u > $ROOT/logs/yield-$now
      sleep 60; log "checkpoint-$now complete: stopping segment (pgid $pid) to reset host RAM; free_g=$(free -g | awk '/^Mem/{print $7}')"
      kill -TERM -- -$pid; sleep 45; kill -KILL -- -$pid 2>/dev/null; stopped=1
    fi
    sleep 20
  done
  wait $pid; rc=$?; cur=$(last_ck)
  log "segment $seg rc=$rc stopped=$stopped last_ck=$cur"
  [ $stopped = 1 ] || [ $rc = 0 ] || fails=$((fails + 1))
  if [ $RK = 0 ]; then
    prev=$(cks | tail -2 | head -1)
    for s in $(cks); do
      case " 46000 62000 77000 " in *" $s "*) continue ;; esac
      [ -n "$prev" ] && [ "$s" -lt "$prev" ] && rm -rf "$OUT/checkpoint-$s" && log "pruned resume checkpoint-$s"
    done
  fi
  [ $stopped = 1 ] && [ -f $ROOT/logs/yield-$now ] && { log "FastWAM is waiting on ranks 2,3 -> leaving at checkpoint-$cur (resumable)"; exit 0; }
  sleep 30
done
log "end: complete=$([ -f $ROOT/production-complete.json ] && echo yes || echo no) early_stop=$([ -f $ROOT/early_stop.json ] && echo yes || echo no) segments=$seg fails=$fails rollbacks=$back"
if [ $RK = 0 ] && [ -f $ROOT/production-complete.json ]; then python3 - $ROOT $back <<'EOF'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]) / "production-complete.json"; d = json.load(open(p))
d["resume_note"] = ("host-RAM growth in the GR00T video data pipeline: trained in 750-step segments, each resumed from a full checkpoint "
                    "(--resume_from_checkpoint: weights, optimizer, scheduler, RNG; GR00T ignore_data_skip); recipe, layout, steps and seed "
                    f"unchanged; rollbacks to an earlier checkpoint after a loss divergence: {sys.argv[2]} (first run 2026-12-06 diverged near step 9600 and was discarded)")
json.dump(d, open(p, "w"), indent=1); print("RESUME_NOTE_ADDED")
EOF
fi
