#!/bin/bash
# 2026-11-25 16:5x: cluster B ranks 0,1 finish GR00T B1 v2 (~17:10) about 2 h before Psi-Zero B1 v2 on ranks 2,3 (~19:05);
# the relay keeps them idle until then -> run the 2-node basket ablation runs gr_E2_b512 then ps_E2_b512 there (each ~1000 steps).
# Starts only once this node's GPUs are empty; skips a run if cluster B already claimed its next queue item. Usage: side_B01.sh <0|1>
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); export RANK=$1
exec >> $G/ablation-20261125/side_B01-node$1.log 2>&1
nB() { grep -c 'cluster B' $G/gq/claims.log; }
N0=$(nB); echo "$(date -u) side_B01 start node $1 host $(hostname) B-claims $N0"
free=0
for i in $(seq 1440); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then free=$((free + 1)); else free=0; fi
  [ $free -ge 3 ] && break
  [ "$(nB)" != "$N0" ] && { echo "$(date -u) cluster B claimed a new item, abort"; exit 0; }
  sleep 20
done
[ $free -ge 3 ] || { echo "$(date -u) GPUs never free, abort"; exit 0; }
echo "$(date -u) GPUs free"
for s in fillB01_a.spec fillB01_b.spec; do
  [ "$(nB)" != "$N0" ] && { echo "$(date -u) cluster B claimed a new item, skip $s"; continue; }
  bash $H/abl_item.sh $H/$s
done
echo "$(date -u) side_B01 end node $1"
