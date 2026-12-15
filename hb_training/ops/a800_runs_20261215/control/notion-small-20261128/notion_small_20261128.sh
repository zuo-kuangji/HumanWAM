#!/bin/bash
# 2026-11-28 relay item: small-model batch (FM-DiT basketv2/b6v7/a10v3/b8 continuations + b7gv3, FLASH/ODE A17/A18 +10000).
# User (via hb训练部署): measure first how many jobs per node pay off (GPU mean and total throughput), so every rank waits for
# $C/go-pool (written after the packing test on one node) and then runs pool.sh with the placement in $C/assign.txt.
C=$(dirname "$(realpath "$0")"); U=$(dirname $C)/util
(setsid nohup bash $C/util_log.sh > /dev/null 2>&1 < /dev/null &)
echo "$(date -u) rank ${RANK:-?} $(hostname): waiting for $C/go-pool"
until [ -f $C/go-pool ]; do [ -f $C/skip-pool ] && { echo skip; exit 0; }; sleep 30; done
exec bash $C/pool.sh
