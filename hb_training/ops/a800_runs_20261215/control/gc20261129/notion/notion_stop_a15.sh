#!/bin/bash
# 2026-11-30 Notion plan A (user via hb训练部署: Notion big models first; the non-Notion A15 v3 runs may stop at their
# nearest save). master-0: setsid nohup bash notion_stop_a15.sh psi0|groot &
#   psi0 : Psi-Zero A15 v3 (ranks 0,1) stops once ckpt_13200 is written and training has moved past it
#   groot: GR00T A15 v3 (ranks 2,3) stops once checkpoint-13000 is written and training has moved past it
# Stop = nodectl kill request (all nodes at once). The relays then go to the queue tail (tail_big_v3.sh, Notion items).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
N=$G/control/gc20261129/notion; WHO=${1:?psi0|groot}
exec >> $N/stop-a15-$WHO.log 2>&1; exec 9> /tmp/hb_notion_stop_$WHO.lock; flock -n 9 || exit 0
case $WHO in
  psi0)  R=$G/psi0-runs/a15v3/b512; AT=13200; LOG=$R/logs/node-0.log
         ck() { ls -d $R/train/finetune/*/checkpoints/ckpt_$AT 2>/dev/null | head -1; }
         RE="hb_train\.py.*$R/train" ;;
  groot) R=$G/groot-runs-2x32/a15v3; AT=13000; LOG=$R/logs/production.log
         ck() { ls -d $R/production/checkpoint-$AT 2>/dev/null | head -1; }
         RE="hb_launch\.py.*$R/production" ;;
  *) exit 2 ;;
esac
step() { tail -c 4000 $LOG | tr '\r' '\n' | grep -o '[0-9]\+/22000' | tail -1 | cut -d/ -f1; }
echo "$(date -u) watch $WHO: stop after save $AT"
for i in $(seq 1440); do   # up to 12 h
  [ -f $N/stop-a15-$WHO.cancel ] && { echo "$(date -u) cancelled"; exit 0; }
  s=$(step); c=$(ck)
  if [ -n "$c" ] && [ -n "$s" ] && [ "$s" -ge $((AT + 10)) ]; then
    echo "$(date -u) $c present, training at $s -> kill request"
    echo "$RE" > $G/control/kill-notion-a15-$WHO.req
    date -u > $N/stop-a15-$WHO.done
    echo "$(date -u) $WHO: kill request written ($(ls $(dirname $c) | tr '\n' ' '))"
    exit 0
  fi
  [ $((i % 20)) = 1 ] && echo "$(date -u) step $s ckpt ${c:-none}"
  sleep 30
done
echo "$(date -u) TIMEOUT"
