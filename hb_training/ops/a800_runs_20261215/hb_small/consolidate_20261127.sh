#!/bin/bash
# 2026-11-27 17:0x user: the 4-hour GPU-utilisation shutdown rule also applies to the A800 ("你最好要去腾一下，一定不要让 GPU
# 那个使用率低下来"). Consolidate the long single-GPU runs (FM-DiT 30000, FLASH 12000) onto ranks 2 and 3 so that ranks 0 and 1
# are whole free nodes for the big-model r80 halves (hb_groot/r80_side01.sh). Runs on master-0 only, acts through NAS:
#   - hold-rank0/1 (epoch +3 days): the small pool / gpu67 launcher on ranks 0, 1 claim nothing new;
#   - control/hold-node-0/1: nodectl orphan cleanup must not kill the side-lane training while the relay sits at a barrier;
#   - prep chain processes back to nice 0 (big-model data prep was starved by the pool);
#   - movers (FLASH a3v4p, a7v4p on rank 0; FM-DiT b1v2p on rank 1) are stopped right after a saved checkpoint through a
#     nodectl kill request, then their claims/<name> are released; the pools on ranks 2, 3 re-claim them and resume exactly
#     (train.py --resume from train_state.pt, same arguments).
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname $G); C=$G/control
exec >> $C/consolidate-20261127.log 2>&1; exec 9> /tmp/hb_consolidate.lock; flock -n 9 || exit 0
log() { echo "$(date '+%F %T %Z') $*"; }
log "start"
UNTIL=$(( $(date +%s) + 3 * 86400 ))
for r in 0 1; do echo $UNTIL > $H/hold-rank$r; touch $C/hold-node-$r; done
log "hold-rank0/1 until $UNTIL, nodectl hold-node-0/1 set"
ps -eo pid=,ni=,comm= | awk '$2==15 && $3!="tar" {print $1}' | xargs -r renice -n 0 -p | tail -n 3
done_n() { local n=0 t; for t in b4 a29 b5 a21 a3v4p basketv2 b8; do [ -f $P/ode-runs/$t-b512-s5000/A800_DONE ] && n=$((n + 1)); done; echo $n; }
latest_ck() { ls -d $1/checkpoints/step-* 2>/dev/null | sed 's/.*step-0*//' | sort -n | tail -n 1; }
state_ok() {  # train_state.pt written after the newest checkpoint dir and quiet for 90 s
  local d=$1 ck; ck=$(ls -d $d/checkpoints/step-* 2>/dev/null | sort | tail -n 1); [ -n "$ck" ] && [ -f $d/train_state.pt ] || return 1
  [ $(stat -c %Y $d/train_state.pt) -ge $(stat -c %Y $ck) ] && [ $(( $(date +%s) - $(stat -c %Y $d/train_state.pt) )) -ge 90 ]
}
move() {  # name out-dir min-checkpoint
  local N=$1 D=$2 MIN=$3 id=mv-$1-$(date +%s) ck
  ck=$(latest_ck $D); [ -n "$ck" ] && [ "$ck" -ge "$MIN" ] && state_ok $D || return 1
  [ -f $D/A800_DONE ] && { log "$N already done"; return 0; }
  log "$N: stop after checkpoint $ck ($(tail -c 400 $D/logs/train-a800.log | tr '\r' '\n' | grep -o '"step": [0-9]*' | tail -n 1))"
  echo "$(basename $(dirname $D))/$(basename $D) --steps" > $C/$id.req
  for i in $(seq 60); do [ $(ls $C/$id.done-node-* 2>/dev/null | wc -l) = 4 ] && break; sleep 5; done
  log "$N: kill done on $(ls $C/$id.done-node-* 2>/dev/null | wc -l) nodes: $(cat $C/$id.done-node-* 2>/dev/null | tr '\n' ' ')"
  sleep 20; rm -rf $H/claims/$N; log "$N: claim released (resume from $ck on rank 2/3)"; return 0
}
FL=0; FM=0
while [ $FL = 0 ] || [ $FM = 0 ]; do
  n=$(done_n)
  if [ $FL = 0 ] && [ $n -ge 3 ]; then
    move flash_a3v4p $P/flash-runs/a3v4p-b512-s12000 2000 && move flash_a7v4p $P/flash-runs/a7v4p-b512-s12000 2000 && FL=1
  fi
  if [ $FM = 0 ] && [ $n -ge 4 ]; then move fmdit_b1v2p $P/fmdit-runs/b1v2p-fm_dit-b512-s30000 5000 && FM=1; fi
  sleep 30
done
log "movers released; waiting for the pools on ranks 2, 3 to resume them"
for i in $(seq 240); do
  s=""; for N in flash_a3v4p flash_a7v4p fmdit_b1v2p; do [ -f $H/claims/$N/by ] && s="$s $N:$(cat $H/claims/$N/by | cut -d' ' -f1-4)"; done
  [ $(echo $s | wc -w) = 3 ] && { log "re-claimed:$s"; break; }; sleep 30
done
log "end"
