#!/bin/bash
# 2026-11-25 16:4x: cluster A worker-0 / worker-1 GPUs 3-7 idle since 15:13 (side runs done, FLASH pool CPU-bound) ->
# run the I9 single-GPU FLASH / ACT ablation runs there, pinned to the upper half of the cores (FLASH pool uses the lower half).
# abl_run.sh skips runs with DONE, so the relay's I9 item later only runs what is left. Usage: side3_A.sh <node rank 1|2>
H=$(dirname "$(realpath "$0")"); export RANK=$1
exec >> $H/../ablation-20261125/side3_A-node$1.log 2>&1
N=$(nproc); echo "$(date -u) side3 start node $1 cores $((N / 2))-$((N - 1))"
taskset -c $((N / 2))-$((N - 1)) bash $H/abl_item.sh $H/side3_A.spec
echo "$(date -u) side3 end node $1"
