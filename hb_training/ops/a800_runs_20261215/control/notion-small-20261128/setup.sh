#!/bin/bash
# 2026-11-28 user (via hb训练部署): after the GR00T A17/A18 continuation, the small-model batch on A800 (each job alone on
# its GPU): FM-DiT v1 basketv2 / b6v7 / a10v3 / b8 continuations + b7gv3 from scratch, FLASH and ODE A17/A18 +10000.
# master-0 (HF token), CPU only: code tree bai 433ba198, basketv2c in-loop key + cache, HF start points of a10v3 / b8.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
C=$G/control/notion-small-20261128; exec >> $C/setup.log 2>&1; echo "== $(date -u) setup on $(hostname)"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
W=$P/Humanoid_benchmark-bai-433ba19
if [ ! -f $W/HB_CODE_COMMIT ]; then
  rm -rf $W.tmp && cp -a $P/Humanoid_benchmark-bai-8ec413c $W.tmp && (cd $W.tmp && patch -p1 --no-backup-if-mismatch < $C/433ba198.patch) \
    && echo "433ba198964eb54173f2beb5085ba96f7fab0f9e (bai 8ec413cf tree + git diff 8ec413cf 433ba198 -- evaluation/baselines, 2026-11-28)" > $W.tmp/HB_CODE_COMMIT \
    && mv $W.tmp $W || { echo "tree FAILED"; exit 1; }
fi
grep -q hands_switch $W/evaluation/baselines/train.py && touch $C/tree.ok && echo "tree ok"
python3 - $G <<'PY' || { echo "register FAILED"; exit 2; }
import re, shutil, sys
p = sys.argv[1] + '/eval-action-mse/hb_eval_common.py'; s = open(p).read()
if '"basketv2c"' in s: print('basketv2c already'); sys.exit(0)
lines = s.split('\n'); i = next(n for n, l in enumerate(lines) if l.lstrip().startswith('"basketv2":'))
m = re.match(r'(\s*)"basketv2": \((.*), "g1"\),', lines[i]); assert m, lines[i]
shutil.copy2(p, p + '.bak-basketv2c-20261128')
lines.insert(i + 1, f'{m.group(1)}"basketv2c": ({m.group(2)}, "g1cmd"),  # 2026-11-28: A20 basket v2, commanded hands (FM-DiT continuation)')
open(p, 'w').write('\n'.join(lines)); print('registered basketv2c:', lines[i + 1].strip())
PY
grep -n '"basketv2' $G/eval-action-mse/hb_eval_common.py
[ -f $G/eval-action-mse/cache/basketv2c/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH \
  nice -n 5 $G/envs/groot-py312/bin/python build_cache.py basketv2c train10 --workers 6 > $C/cache-basketv2c.log 2>&1 )
[ -f $G/eval-action-mse/cache/basketv2c/train10/meta.json ] && touch $C/cache-basketv2c.ok && echo "cache basketv2c ok" || { echo "cache basketv2c FAILED"; tail -3 $C/cache-basketv2c.log; }
HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python $C/dl_fm.py $P $C && touch $C/hfstart.ok || echo "HF start points FAILED"
B=$P/fmdit-runs/b7gv3-fm_dit-b512-s81000
[ -d $B ] && [ ! -f $B/train_state.pt ] && mv $B $B.aborted-20261128T1049Z && echo "moved the 10:42Z b7gv3 attempt aside"
echo "$(date -u) SETUP_DONE: $(ls $C | grep -E '\.ok$' | tr '\n' ' ')"
