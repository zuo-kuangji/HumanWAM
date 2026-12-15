#!/bin/bash
# 2026-11-27: the H2 newest-trim sets failed only the 'vel' name check of align.py; their features / shapes / modality.json are
# identical to the previous version (raw H2 data always carries velocity fields; the h2 contracts take the 78-dim state
# without them, as before). Mark them aligned, then build their in-loop caches and FLASH preflights; all.done gates the pool.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109; L=$G/newtrim-20261127
exec >> $L/h2fix.log 2>&1; echo "$(date) h2fix start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK
for i in $(seq 720); do [ -f $L/prep.done ] && break; sleep 10; done
B=$P/Humanoid_benchmark-bai
grep -E '^(a14cr5|a17cr4|a18cr4) ' $L/tasks.txt | while read -r K R V D RB C1 C2 OLD CON; do
  grep -q 'feature/shape diff vs old: {}' $L/align-$K.log && grep -q 'modality.json identical' $L/align-$K.log || { echo "$K real diff"; continue; }
  rm -f $L/align-$K.failed; echo "features identical to $OLD; velocity fields excluded by the $CON contract (2026-11-27)" > $L/align-$K.ok
  [ -f $G/eval-action-mse/cache/$K/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py $K train10 --workers 6 > $L/cache-$K.log 2>&1 )
  if [ -f $G/eval-action-mse/cache/$K/train10/meta.json ]; then touch $L/cache-$K.ok; else touch $L/cache-$K.failed; continue; fi
  ( cd $B && CUDA_VISIBLE_DEVICES="" nice -n 5 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py --policy flash --contract $CON --dataset $P/$D/data \
      --out $L/flash-preflight-$K --steps 12000 --batch-size 512 --workers 8 --cache-dir $G/flash-cache/$K --device cpu \
      --inloop-task $K --inloop-code $G/eval-action-mse --preflight-only ) > $L/flash-pre-$K.log 2>&1 && touch $L/flash-$K.ok || touch $L/flash-$K.failed
  echo "$(date) $K: $(ls $L | grep -E "^(cache|flash)-$K\.(ok|failed)$" | tr '\n' ' ')"
done
touch $L/all.done; echo "$(date) h2fix done; all.done"
