#!/bin/bash
# 2026-12-02 hb训练部署: per-minute GPU util + memory log (control/gpulog/<host>.csv) for the 2-hour reports
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
mkdir -p $G/control/gpulog
exec 9>/tmp/hb_gpulog.lock; flock -n 9 || exit 0
exec nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 60 >> $G/control/gpulog/$(hostname).csv
