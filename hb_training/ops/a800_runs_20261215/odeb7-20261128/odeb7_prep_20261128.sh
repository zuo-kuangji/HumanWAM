#!/bin/bash
# 2026-11-28 user: ODE-MLP on B7 green v3 (three-factor stall trim, HF b7-green-clothes-hamper @81b2982b, 421 ep), commanded
# hands (g1_sonic_cmd, Humanoid_benchmark bai 7a497d3d), steps scaled 7000, for the FLASH / ODE 48 h evaluation.
# CPU only on master-0: code tree, eval-action-mse g1cmd layout, download, in-loop cache, FLASH-style frame cache preflight.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/odeb7-20261128; S=$(cd "$(dirname "$0")" && pwd); mkdir -p $L; exec >> $L/prep.log 2>&1; echo "$(date -u) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
# 1) code tree bai 7a497d3d = bai 07a80dd9 tree + the baselines diff 07a80dd9..7a497d3d
W=$P/Humanoid_benchmark-bai-7a497d3
if [ ! -f $W/HB_CODE_COMMIT ]; then
  rm -rf $W.tmp && cp -a $P/Humanoid_benchmark-bai-07a80dd $W.tmp && (cd $W.tmp && patch -p1 --no-backup-if-mismatch < $S/bl.patch) \
    && echo "7a497d3d5a5fe45747825b8fed6f741ca62a2949 (bai 07a80dd9 tree + git diff 07a80dd9 7a497d3d -- evaluation/baselines, 2026-11-28)" > $W.tmp/HB_CODE_COMMIT \
    && mv $W.tmp $W && touch $L/tree.ok || { touch $L/tree.failed; echo tree failed; }
fi
grep -q g1_sonic_cmd $W/evaluation/baselines/data.py && echo "tree has g1_sonic_cmd"
# 2) eval-action-mse g1cmd layout + task key b7gv3c
python3 $S/eam_cmd_patch.py $G && touch $L/eam.ok || touch $L/eam.failed
# 3) download (gateway, no Xet)
D=$P/b7-green-clothes-hamper-v3-81b2982
[ -f $L/download.ok ] || { HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python $G/newtrim-20261127/dl.py $D humanoid-benchmark/b7-green-clothes-hamper 81b2982b ego_view chest > $L/download.log 2>&1 && touch $L/download.ok || touch $L/download.failed; }
python3 -c "import json;d=json.load(open('$D/data/meta/info.json'));print('episodes',d['total_episodes'],'frames',d['total_frames'],'fps',d['fps'],'cmd' ,'teleop.inspire_left_hand_cmd' in d['features'])"
# 4) in-loop cache (train10) with the commanded-hand action and the measured-hand history
[ -f $G/eval-action-mse/cache/b7gv3c/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py b7gv3c train10 --workers 6 > $L/cache.log 2>&1 )
[ -f $G/eval-action-mse/cache/b7gv3c/train10/meta.json ] && touch $L/cache.ok || touch $L/cache.failed
python3 - <<'PY'
import glob, numpy as np
f = sorted(glob.glob('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/eval-action-mse/cache/b7gv3c/train10/ep_*.npz'))[0]
z = np.load(f); print('cache', f.split('/')[-1], 'files', z.files, 'action', z['action'].shape, 'history', z['history'].shape,
                    'hands cmd-meas max diff', float(np.abs(z['action'][:, 64:] - z['history'][:, 64:]).max()),
                    'token equal', bool(np.array_equal(z['action'][:, :64], z['history'][:, :64])))
PY
# 5) frame-cache preflight (CPU) with the run's exact arguments
[ -f $L/cache.ok ] && ( cd $W && CUDA_VISIBLE_DEVICES="" nice -n 10 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py --policy ode_mlp \
    --contract g1_sonic_cmd --dataset $D/data --out $L/preflight --steps 7000 --batch-size 512 --workers 8 --cache-dir $G/flash-cache/b7gv3c \
    --device cpu --inloop-task b7gv3c --inloop-code $G/eval-action-mse --preflight-only \
    --protocol-exception "owner 2026-11-28: steps = ceil1000(base x mean frames per episode / 544.33, A20 basket v2); ODE base 5000 -> 7000 on B7 green v3 (753.2 frames per episode)" \
    ) > $L/preflight.log 2>&1 && touch $L/preflight.ok || touch $L/preflight.failed
echo "$(date -u) done: $(ls $L | grep -E '\.(ok|failed)$' | tr '\n' ' ')"
