#!/bin/bash
# 2026-11-25 12:4x: cluster A GPU average 2-11 % during the FLASH pool (CPU-bound, 3-4 GPUs per node) -> run the 4-GPU basket
# ablation runs on the free GPUs 4-7 outside the relay (shutdown rule: 4 h mean < 10 %). Usage: side_A.sh <node rank 0-3>
H=$(dirname "$(realpath "$0")"); export RANK=$1
exec >> $H/../ablation-20261125/side_A-node$1.log 2>&1
echo "$(date -u) side start node $1"
bash $H/abl_item.sh $H/side1_A.spec
bash $H/abl_item.sh $H/side2_A.spec
echo "$(date -u) side end node $1"
