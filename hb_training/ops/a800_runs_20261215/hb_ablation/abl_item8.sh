#!/bin/bash
# 2026-11-25 (user 11-24, E1 eight nodes): cross-cluster runs on 8 nodes x 1 GPU. Two global-queue lines (abl_I10_8n_h1.sh,
# abl_I10_8n_h2.sh) both run this; each cluster claims one. Cluster A ranks 0-3 = nodes 0-3, cluster B ranks 0-3 = nodes 4-7
# (A and B share the 10.93.x network, checked 2026-11-25). Every node heartbeats $X/hb-<node> (ip, time) and starts once
# all 8 heartbeats are fresh; it keeps beating until its runs end. Waits up to 8 h for the other cluster.
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); SPEC=$H/I10_8n.spec; RK=${RANK:?DLC RANK missing}
C=${HB_CLUSTER:-A}; if [ "$C" = B ]; then GR=$((RK + 4)); else GR=$RK; fi
X=$G/ablation-20261125/xc8; mkdir -p $X
echo "$(date -u) ABL_ITEM8 cluster $C rank $RK -> node $GR host $(hostname)"
alld=1; while read -r NAME _; do [ -z "$NAME" ] && continue; [ -f $G/ablation-20261125/$NAME/DONE ] || alld=0; done < $SPEC
[ $alld = 1 ] && { echo "all 8-node runs already done"; exit 0; }
IP=$(hostname -I | awk '{print $1}')
( while :; do echo "$IP $(date +%s) $C $RK" > $X/hb-$GR.tmp && mv -f $X/hb-$GR.tmp $X/hb-$GR; sleep 15; done ) & HBP=$!
ok=0
for i in $(seq 2880); do
  now=$(date +%s); n=0
  for g in 0 1 2 3 4 5 6 7; do [ -s $X/hb-$g ] && [ $((now - $(cut -d' ' -f2 $X/hb-$g))) -lt 45 ] && n=$((n + 1)); done
  [ $n = 8 ] && { ok=1; break; }
  [ $((i % 60)) = 1 ] && echo "$(date -u) waiting for the other cluster ($n/8 nodes beating)"
  sleep 10
done
if [ $ok != 1 ]; then echo "$(date -u) no partner cluster in 8 h, giving up"; kill $HBP; exit 0; fi
MASTER=$(cut -d' ' -f1 $X/hb-0); echo "$(date -u) all 8 nodes present, master $MASTER"
pids=()
while read -r NAME MODEL NN K B SEED NODES GPUS PORT; do
  { [ -z "$NAME" ] || [ "${NAME:0:1}" = "#" ]; } && continue
  bash $H/abl_run.sh $NAME $MODEL $NN $K $B $SEED $GR $MASTER $PORT $GPUS < /dev/null &
  pids+=($!)
done < $SPEC
for p in "${pids[@]}"; do wait $p; done
kill $HBP; echo "$(date -u) ABL_ITEM8_END node $GR"; exit 0
