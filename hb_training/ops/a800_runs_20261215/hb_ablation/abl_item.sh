#!/bin/bash
# 2026-11-25 relay cmd helper: start the ablation runs of one spec file that involve this node (DLC RANK), wait for them.
# spec line: <name> <model> <nnodes> <gpus_per_node> <per_gpu> <seed> <node ranks, comma> <gpu list> <port>
# Multi-node runs: the run's first node writes its IP to <run>/master-addr, the others read it (as gp_mix_*.sh do).
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); SPEC=$1; RK=${RANK:?DLC RANK missing}
echo "$(date -u) ABL_ITEM $(basename $SPEC) rank $RK host $(hostname)"
pids=()
while read -r NAME MODEL NN K B SEED NODES GPUS PORT; do
  { [ -z "$NAME" ] || [ "${NAME:0:1}" = "#" ]; } && continue
  IFS=, read -ra NL <<< "$NODES"; NI=-1
  for j in "${!NL[@]}"; do [ "${NL[$j]}" = "$RK" ] && NI=$j; done
  [ $NI = -1 ] && continue
  RD=$G/ablation-20261125/$NAME; mkdir -p $RD; MF=$RD/master-addr; MASTER=127.0.0.1
  if [ "$NN" != 1 ]; then
    if [ $NI = 0 ]; then MASTER=$(hostname -I | awk '{print $1}'); echo "$MASTER $(date +%s)" > $MF
    else T0=$(date +%s); for i in $(seq 240); do [ -s $MF ] && [ "$(cut -d' ' -f2 $MF)" -ge $((T0 - 600)) ] && break; sleep 5; done; MASTER=$(cut -d' ' -f1 $MF); fi
  fi
  echo "$(date -u) start $NAME node_index $NI master $MASTER gpus $GPUS"
  bash $H/abl_run.sh $NAME $MODEL $NN $K $B $SEED $NI $MASTER $PORT $GPUS < /dev/null &
  pids+=($!)
done < $SPEC
for p in "${pids[@]}"; do wait $p; done
echo "$(date -u) ABL_ITEM_END $(basename $SPEC) rank $RK"; exit 0
