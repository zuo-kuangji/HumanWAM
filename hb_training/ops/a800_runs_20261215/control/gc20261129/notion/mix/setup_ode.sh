#!/bin/bash
# 2026-12-01: ODE new recipe on the 7 other Notion tasks, next to Psi-Zero on the A800.
#   master-0 now (next to Psi-Zero B6 v7): a10v3c, b7gv3c, b6v7c, basketv2c on GPUs 4-7
#   worker-0 when its mix runner starts (after Psi-Zero B6 v7): b5c, a3v4pc, a7v4pc on GPUs 4-6 (plan-rank1)
set -u
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
C=$G/control; M=$C/gc20261129/notion/mix; ES=$C/earlystop
exec >> $M/setup_ode.log 2>&1
log() { echo "$(date -u) odesetup $*"; }
log begin
cd $M && for f in mix_runner.sh ode_nv2.sh; do [ -f new/$f ] && { cp -n $f $f.bak-ode-20261201 2>/dev/null; mv new/$f $f; chmod +x $f; }; done
sha256sum mix_runner.sh ode_nv2.sh
cp -n $ES/runs.json $ES/runs.json.bak-ode-20261201
python3 - <<'PY'
import json, os
P = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z'
f = P + '/policies-20261109/control/earlystop/runs.json'; runs = json.load(open(f)); have = {r['name'] for r in runs}
for t, s in (('a10v3c', 50000), ('b7gv3c', 45000), ('b6v7c', 35000), ('basketv2c', 32000), ('b5c', 26000), ('a3v4pc', 17000), ('a7v4pc', 15000)):
    root = f'{P}/ode-runs/{t}-b512-nv2-0b8175f-s{s}'; name = f'mix_ode_{t}'
    if name in have:
        continue
    runs.append(dict(name=name, model='ode', root=root, jsonl='logs/inloop-mse.jsonl', ckpt_glob='checkpoints/step-*',
                     ckpt_step_re=r'step-(\d+)$', done_markers=['A800_DONE'], write_markers=['A800_DONE'],
                     patience=6, warmup_steps=500, kill_regex='python.*--out ' + root + '( |$)'))
json.dump(runs, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); print('runs.json', len(runs))
p = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/gc20261129/notion/mix/plan-rank1'
L = open(p).read().splitlines()
if not any(l.startswith('ode ') for l in L):
    L = L[:1] + ['ode ode_b5c 4 0.105', 'ode ode_a3v4pc 5 0.105', 'ode ode_a7v4pc 6 0.105'] + L[1:]
    open(p + '.tmp', 'w').write('\n'.join(L) + '\n'); os.replace(p + '.tmp', p)
print(open(p).read())
PY
for jg in ode_a10v3c:4 ode_b7gv3c:5 ode_b6v7c:6 ode_basketv2c:7; do
  setsid nohup bash $M/ode_nv2.sh ${jg%%:*} ${jg#*:} 0.105 > /dev/null 2>&1 < /dev/null &
  sleep 20
done
log end
