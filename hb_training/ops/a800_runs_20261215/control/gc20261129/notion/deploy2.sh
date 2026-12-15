#!/bin/bash
# 2026-11-30 ~15:05Z: user priority correction (small models first). Deploy exp_small.sh + tail_big_v3.sh (GR00T first, Psi-Zero
# gated on the pair's small models), plan files, early-stop entries; A15 v3 untouched.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
P=$(dirname $G); C2=$G/control/gc20261129; N=$C2/notion; ES=$G/control/earlystop
cd $N || exit 1
chmod +x exp_small.sh tail_big_v3.sh
cp tail_big_v3.sh $C2/.tail_big_v3.sh.new && mv $C2/.tail_big_v3.sh.new $C2/tail_big_v3.sh
O=$P/ode-runs/b8-b512-exp-0b8175f-s30000
[ -d $O ] && ! ls -d $O/checkpoints/step-* > /dev/null 2>&1 && mv $O $O.oomtest-20261130 && echo "moved the OOM test dir"
mkdir -p exp
echo "flash_a17 7 0.45" > exp/plan-rank0; echo "ode_a17 7 0.45" > exp/plan-rank1
echo "ode_b8 7 0.45" > exp/plan-rank2;    echo "ode_a18 7 0.45" > exp/plan-rank3
# early stop for the 4 experimental runs (EMA small models: warm-up 500, patience 6, A800_DONE marker)
if ! grep -q 'exp-0b8175f' $ES/mk_runs.py; then
  cp -p $ES/mk_runs.py $ES/mk_runs.py.bak-exp-20261130
  python3 - $ES/mk_runs.py <<'EOF'
import sys
p = sys.argv[1]; t = open(p).read()
add = '''# 2026-11-30 experimental FLASH / ODE (Humanoid_benchmark bai 0b8175f6, --norm v2 --encoder act, 30000 steps; notion/exp_small.sh)
for job, rel in (('exp_ode_b8', 'ode-runs/b8-b512-exp-0b8175f-s30000'), ('exp_ode_a18', 'ode-runs/a18cr4-b512-exp-0b8175f-s30000'),
                 ('exp_ode_a17', 'ode-runs/a17cr4-b512-exp-0b8175f-s30000'), ('exp_flash_a17', 'flash-runs/a17cr4-b512-exp-0b8175f-s30000')):
    root = f'{P}/{rel}'
    runs.append(dict(name=job, model=job.split('_')[1], root=root, jsonl='logs/inloop-mse.jsonl',
                     ckpt_glob='checkpoints/step-*', ckpt_step_re=r'step-(\\d+)$',
                     done_markers=['A800_DONE'], write_markers=['A800_DONE'], patience=6, warmup_steps=500,
                     kill_regex=r'baselines/train\\.py.*--out ' + root + r'( |$)'))
'''
key = 'json.dump(runs, open(sys.argv[1]'
assert t.count(key) == 1
open(p, 'w').write(t.replace(key, add + key))
EOF
  (cd $ES && python3 mk_runs.py runs.json.new && mv runs.json.new runs.json)
fi
# (both A15 v3 runs still stop at their saves: Psi-Zero 13200, GR00T 13000; nothing is stopped here)
echo DEPLOY2_DONE
