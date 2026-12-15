#!/bin/bash
# 2026-12-01 user (hb训练部署 asked what keeps A800 master-0/worker-0 busy after Psi-Zero B6 v7): "Ψ0 on other Notion tasks".
# Psi-Zero 2 nodes x 8 x 32 = 512, seed 292285, commanded hands (g1cmd), steps = ceil1000(20000 x mean frames / 544.33):
#   a7v4pc 9000, a3v4pc 11000, b5c 16000, basketv2c 20000 -> pair 0/1 after B6 v7;  b8c 23000, a10v3c 32000 -> pair 2/3 after B7 green v3
# Data = the version the Notion models use (A3 v4p, A7 v4p, B5 full, A20 basket v2, A23 b8, A10 v3; not 3-factor trimmed).
set -u
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
C=$G/control; M=$C/gc20261129/notion/mix; E=$G/eval-action-mse; ES=$C/earlystop; H=$G/hb_psi0
exec >> $M/setup_psi0.log 2>&1
log() { echo "$(date -u) psi0setup $*"; }
log begin
cp -n $H/prepare_data.py $H/prepare_data.py.bak-mixpsi0-20261201; cp -n $H/hb_args.py $H/hb_args.py.bak-mixpsi0-20261201
python3 - <<'PY'
import os
H = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/hb_psi0/'
new = {'a3v4pc': ('a3-fridge-open-v4p-fe89f5b', 'HF a3-fridge-open-expert-v4 @fe89f5b3'),
       'a7v4pc': ('a7-cabinet-close-v4p-d3ec805', 'HF a7-cabinet-close-expert-v4 @d3ec8057'),
       'a10v3c': ('a10-trolley-push-v3-6e410c5', 'HF a10-trolley-push-expert-v3 @6e410c5, 148 ep'),
       'basketv2c': ('basket-trimv2-c4df4d4', 'A20 basket v2 @c4df4d40'),
       'b8c': ('b8-table-wipe-v1-3b2e618', 'HF b8-table-wipe-expert-v1 @3b2e618 (A23)')}
p = H + 'prepare_data.py'; s = open(p).read()
anchor = s.index('    "b7gv3c": (P / "b7-green-clothes-hamper-v3-81b2982/data", None, "g1"),')
eol = s.index('\n', anchor)
add = ''.join(f'\n    "{k}": (P / "{d}/data", None, "g1"),  # 2026-12-01 user: Psi-Zero on the other Notion tasks, {c}, commanded hands (g1cmd)'
              for k, (d, c) in new.items() if f'"{k}":' not in s)
s = s[:eol] + add + s[eol:]
old = 'LAYOUT_OF = {"b5c": "g1cmd", "c6v2": "g1cmd", "b6v7c": "g1cmd", "b7gv3c": "g1cmd"}'
assert old in s
s = s.replace(old, old[:-1] + ''.join(f', "{k}": "g1cmd"' for k in new) + '}')
open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
p = H + 'hb_args.py'; s = open(p).read()
old = "'b6v7c', 'b7gv3c')"
assert old in s
s = s.replace(old, "'b6v7c', 'b7gv3c'" + ''.join(f", '{k}'" for k in new) + ')')
open(p + '.tmp', 'w').write(s); os.replace(p + '.tmp', p)
print('patched prepare_data / hb_args')
PY
cd $H && for k in a7v4pc a3v4pc basketv2c b8c a10v3c; do
  [ -f $G/psi0-data/$k/hb-view-receipt.json ] && continue
  nice -n 10 $G/envs/psi0/bin/python prepare_data.py $k > $M/psi0-prep-$k.log 2>&1 && log "prepared $k" || log "PREPARE FAILED $k"
done
# in-loop caches for A3 / A7 commanded hands (as build_reg_20261122.sh: groot-py312 env + hbstub)
export LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:${LD_LIBRARY_PATH:-}
cd $E && for k in a3v4pc a7v4pc; do
  [ -f cache/$k/train10/meta.json ] && continue
  rm -rf cache/$k.failed-20261201; [ -d cache/$k ] && mv cache/$k cache/$k.failed-20261201
  nice -n 15 $G/envs/groot-py312/bin/python build_cache.py $k train10 --workers 6 > $M/cache-build2-$k.log 2>&1 && log "cache $k ok" || log "CACHE FAILED $k"
done
# checkpoints: ~60 % / ~80 % (rounded to 1000) + last; interval 10 %
for kv in a7v4pc:9000:5000:7000 a3v4pc:11000:7000:9000 b5c:16000:10000:13000 basketv2c:20000:12000:16000 b8c:23000:14000:18000 a10v3c:32000:19000:26000; do
  IFS=: read k s a b <<< "$kv"
  [ -f $C/save-override/psi0-$k ] || echo "$((s / 10)) 4 [$a, $b, $s]" > $C/save-override/psi0-$k
done
# early stop (6 in a row after the warm-up = 2.5 %)
cp -n $ES/runs.json $ES/runs.json.bak-mixpsi0-20261201
python3 - <<'PY'
import json, os
G = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109'
f = G + '/control/earlystop/runs.json'; runs = json.load(open(f)); have = {r['name'] for r in runs}
for k, s in (('a7v4pc', 9000), ('a3v4pc', 11000), ('b5c', 16000), ('basketv2c', 20000), ('b8c', 23000), ('a10v3c', 32000)):
    root = f'{G}/psi0-runs/{k}/b512'; name = f'psi0-{k}-b512'
    if name in have:
        continue
    runs.append(dict(name=name, model='Psi-Zero', root=root, jsonl='train/finetune/*/inloop-mse.jsonl',
                     ckpt_glob='train/finetune/*/checkpoints/ckpt_*', ckpt_step_re=r'ckpt_(\d+)$',
                     done_markers=['production-complete.json', 'logs/prod-node-0.exit'], write_markers=[],
                     patience=6, warmup_steps=round(0.025 * s), best_dir='best', kill_regex=r'hb_train\.py.*' + root + '/train'))
json.dump(runs, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); print('runs.json', len(runs))
PY
# plans: pair 0/1 continues after B6 v7, pair 2/3 after B7 green v3
for r in 0 1; do cat >> $M/plan-rank$r <<'EOF'
psi0 a7v4pc 9000 30981 0 a7v4pc-r1
psi0 a3v4pc 11000 30983 0 a3v4pc-r1
psi0 b5c 16000 30985 0 b5c-r1
psi0 basketv2c 20000 30987 0 basketv2c-r1
EOF
done
for r in 2 3; do cat >> $M/plan-rank$r <<'EOF'
psi0 b8c 23000 30971 2 b8c-r1
psi0 a10v3c 32000 30973 2 a10v3c-r1
EOF
done
log end
