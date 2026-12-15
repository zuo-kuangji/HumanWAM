#!/bin/bash
# 2026-11-20: per-node GPU utilization reporter (writes control/gpu-<host>.txt every 60 s; 1-min mean of 6 samples)
O=$(dirname "$(realpath "$0")")/control/gpu-$(hostname).txt
exec 9> /tmp/hb_gpu_report.lock; flock -n 9 || exit 0
while true; do s=""; for i in 1 2 3 4 5 6; do s="$s $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr "\n" ",")"; sleep 10; done; echo "$(date "+%F %T") $s" > $O.tmp; mv $O.tmp $O; done
