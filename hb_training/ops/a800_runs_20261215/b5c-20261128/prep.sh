#!/bin/bash
# 2026-11-28 user (via hb训练部署): ACT and FM-DiT v1 for A22 on the FULL B5 chair-push data (b5-chair-push-expert-v1
# @b85b7e9f, 100 ep, 43075 frames; not standing start). Commanded hands (owner 11-27, contract g1_sonic_cmd, bai 7a497d3d).
# CPU prep: eval-action-mse task b5c (layout g1cmd), its in-loop cache, CPU preflight of both runs with their exact arguments.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/b5c-20261128; W=$P/Humanoid_benchmark-bai-7a497d3; D=$P/b5-chair-push-v1-b85b7e9
exec >> $L/prep.log 2>&1; echo "$(date -u) prep on $(hostname)"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
python3 - $G <<'PY' || { touch $L/prep.failed; exit 1; }
import shutil, sys
p = sys.argv[1] + '/eval-action-mse/hb_eval_common.py'; s = open(p).read()
if '"b5c"' in s:
    print('b5c already registered')
else:
    old = '    "b5": (P / "b5-chair-push-v1-b85b7e9/data", None, "g1"),\n'
    assert s.count(old) == 1
    shutil.copy2(p, p + '.bak-b5c-20261128')
    s = s.replace(old, old + '    # 2026-11-28: full B5 chair push (HF @b85b7e9f), commanded hands (ACT / FM-DiT for A22)\n'
                               '    "b5c": (P / "b5-chair-push-v1-b85b7e9/data", None, "g1cmd"),\n')
    open(p, 'w').write(s); print('registered b5c')
PY
python3 -c "import json;d=json.load(open('$D/meta/info.json'));print('episodes',d['total_episodes'],'frames',d['total_frames'],'fps',d['fps'],'cmd','teleop.inspire_left_hand_cmd' in d['features'])"
[ -f $G/eval-action-mse/cache/b5c/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py b5c train10 --workers 6 > $L/cache.log 2>&1 )
[ -f $G/eval-action-mse/cache/b5c/train10/meta.json ] || { echo "cache failed"; tail -5 $L/cache.log; touch $L/prep.failed; exit 2; }
python3 - <<'PY'
import glob, numpy as np
f = sorted(glob.glob('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/eval-action-mse/cache/b5c/train10/ep_*.npz'))[0]
z = np.load(f); print('cache', f.split('/')[-1], z.files, 'action', z['action'].shape, 'history', z['history'].shape,
                    'hands cmd-meas max diff', float(np.abs(z['action'][:, 64:] - z['history'][:, 64:]).max()),
                    'token equal', bool(np.array_equal(z['action'][:, :64], z['history'][:, :64])))
PY
source $L/args.sh
for J in act fmdit; do
  if [ $J = act ]; then A=("${ACT_ARGS[@]}"); else A=("${FMDIT_ARGS[@]}"); fi
  ( cd $W && CUDA_VISIBLE_DEVICES="" nice -n 10 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py "${A[@]}" \
      --out $L/preflight-$J --device cpu --workers 8 --preflight-only ) > $L/preflight-$J.log 2>&1 \
    && echo "preflight $J ok" || { echo "preflight $J FAILED"; tail -8 $L/preflight-$J.log; touch $L/prep.failed; exit 3; }
done
touch $L/prep.ok; echo "$(date -u) PREP_OK"
