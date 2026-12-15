#!/bin/bash
# 2026-11-28 evening FM-DiT v1 58000-base plan (user via hb训练部署). master-0 (HF token), CPU only:
# code tree bai 8ec413cf, HF revision check, eval-action-mse g1cmd task keys + in-loop caches, B6 v7 / B7 black v2 download.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/fmdit58-20261128; exec >> $L/prep.log 2>&1; echo "$(date -u) prep58 on $(hostname)"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
W=$P/Humanoid_benchmark-bai-8ec413c
if [ ! -f $W/HB_CODE_COMMIT ]; then
  rm -rf $W.tmp && cp -a $P/Humanoid_benchmark-bai-7a497d3 $W.tmp && (cd $W.tmp && patch -p1 --no-backup-if-mismatch < $L/8ec413cf.patch) \
    && echo "8ec413cf873848d122973d13c62fadebaeca5ab5 (bai 7a497d3d tree + git diff 7a497d3d 8ec413cf -- evaluation/baselines, 2026-11-28)" > $W.tmp/HB_CODE_COMMIT \
    && mv $W.tmp $W || { echo "tree FAILED"; exit 1; }
fi
grep -q 'and not args.continuation_exception' $W/evaluation/baselines/train.py && touch $L/tree.ok && echo "tree ok"
touch $L/ready-fd_a17c $L/ready-fd_a18c $L/ready-fd_b7gv3
$G/envs/psi0/bin/python $L/hfinfo.py > $L/hfinfo.log 2>&1; cat $L/hfinfo.log
python3 $L/register.py $G || { echo "register FAILED"; exit 2; }
cache() { [ -f $G/eval-action-mse/cache/$1/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH \
    nice -n 5 $G/envs/groot-py312/bin/python build_cache.py $1 train10 --workers 6 > $L/cache-$1.log 2>&1 )
  [ -f $G/eval-action-mse/cache/$1/train10/meta.json ] && echo "cache $1 ok" || { echo "cache $1 FAILED"; tail -3 $L/cache-$1.log; false; }; }
dl() { [ -f $1/HF_REVISION ] || HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python $G/newtrim-20261127/dl.py $1 $2 $3 ego_view chest > $L/dl-$(basename $1).log 2>&1
  [ -f $1/HF_REVISION ] && python3 -c "import json;d=json.load(open('$1/data/meta/info.json'));print('$1'.split('/')[-1],'episodes',d['total_episodes'],'frames',d['total_frames'],'per ep',round(d['total_frames']/d['total_episodes'],2),'cmd','teleop.inspire_left_hand_cmd' in d['features'])" \
    || { echo "download $1 FAILED"; tail -3 $L/dl-$(basename $1).log; false; }; }
if cache b8c; then touch $L/ready-fd_b8; else touch $L/failed-fd_b8; fi
if cache a10v3c; then touch $L/ready-fd_a10v3; else touch $L/failed-fd_a10v3; fi
if dl $P/b7-black-clothes-hamper-v2-c1ed7a8 humanoid-benchmark/b7-black-clothes-hamper c1ed7a83 && cache b7bv2c; then touch $L/ready-fd_b7bv2; else touch $L/failed-fd_b7bv2; fi
if dl $P/b6-pedal-bin-v7-64e19a4 humanoid-benchmark/b6-pedal-bin 64e19a4d && cache b6v7c; then touch $L/ready-fd_b6v7; else touch $L/failed-fd_b6v7; fi
echo "$(date -u) PREP58_DONE: $(ls $L | grep -E '^(ready|failed)-' | tr '\n' ' ')"
