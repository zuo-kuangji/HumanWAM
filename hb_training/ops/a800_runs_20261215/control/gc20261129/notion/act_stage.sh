#!/bin/bash
# 2026-12-01: add the ACT --norm v2 experiments to stage_exp.py and upload each to the private staging repo when done.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
N=$G/control/gc20261129/notion
exec >> $N/exp/upload.log 2>&1
python3 - <<'PY'
import os
p = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/control/gc20261129/notion/stage_exp.py'
s = open(p).read()
if 'act_b8c' not in s:
    old = "        'ode_a17': ('ode-runs/a17cr4-b512-exp-0b8175f-s30000', 'a17cr4-ode-s30000')}"
    new = ("        'ode_a17': ('ode-runs/a17cr4-b512-exp-0b8175f-s30000', 'a17cr4-ode-s30000'),\n"
           "        'act_b8c': ('act-runs/b8c-b512-nv2-0b8175f-s5000', 'b8-act-nv2-s5000'),\n"
           "        'act_a17cr4': ('act-runs/a17cr4-b512-nv2-0b8175f-s4000', 'a17cr4-act-nv2-s4000'),\n"
           "        'act_a18cr4': ('act-runs/a18cr4-b512-nv2-0b8175f-s4000', 'a18cr4-act-nv2-s4000')}")
    assert old in s
    s = s.replace(old, new)
    old2 = "recipe='--norm v2 --encoder act, 30000 steps, batch 512, seed 42 (experimental, owner 2026-11-30)'"
    assert old2 in s
    s = s.replace(old2, "recipe=('ACT --norm v2, batch 512, seed 0 (experiment, owner 2026-11-30 / 12-01)' if job.startswith('act_') "
                        "else '--norm v2 --encoder act, 30000 steps, batch 512, seed 42 (experimental, owner 2026-11-30)')")
    open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
print('stage_exp patched')
PY
for j in act_a18cr4:a18cr4-b512-nv2-0b8175f-s4000 act_a17cr4:a17cr4-b512-nv2-0b8175f-s4000 act_b8c:b8c-b512-nv2-0b8175f-s5000; do
  job=${j%%:*}; run=$P/act-runs/${j#*:}
  for i in $(seq 120); do [ -f $run/A800_DONE ] && break; sleep 30; done
  sleep 60
  $G/envs/psi0/bin/python -u $N/stage_exp.py $job && echo "$(date -u) $job UPLOAD_DONE" || echo "$(date -u) $job UPLOAD_FAILED"
done
