#!/bin/bash
# 2026-12-01 setup of the A800 mixed schedule (run once on master-0; log notion/mix/setup.log).
set -u
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
C=$G/control; NN=$C/gc20261129/notion; M=$NN/mix; T=$C/gc20261129/tail; E=$G/eval-action-mse; ES=$C/earlystop
mkdir -p $M; exec >> $M/setup.log 2>&1
log() { echo "$(date -u) setup $*"; }
log "begin"
chmod +x $M/*.sh
# 1. plans (worker-1 = rank 2, worker-2 = rank 3: 5 small jobs each, then Psi-Zero B7 green v3 resumed on that pair)
cat > $M/plan-rank2 <<'EOF'
small flash_a10v3c 0
small flash_basketv2c 1
small flash_a3v4pc 2
small act_b8c 3
small act_a18cr4 4
wait
psi0 b7gv3c 28000 30991 2 b7gv3c-r1
EOF
cat > $M/plan-rank3 <<'EOF'
small flash_b7gv3c 0
small flash_b6v7c 1
small flash_b5c 2
small flash_a7v4pc 3
small act_a17cr4 4
wait
psi0 b7gv3c 28000 30991 2 b7gv3c-r1
EOF
cat > $M/plan-rank0 <<'EOF'
note rank 0 reached the mix item after Psi-Zero B6 v7 freed the GPUs; work is appended here by hb训练部署
EOF
cat > $M/plan-rank1 <<'EOF'
note rank 1 reached the mix item after Psi-Zero B6 v7 freed the GPUs; work is appended here by hb训练部署
EOF
# 2. in-loop caches: commanded-hand keys for A3 / A7 (g1cmd), the others exist
cp -n $E/hb_eval_common.py $E/hb_eval_common.py.bak-mix-20261201
python3 - <<'PY'
from pathlib import Path
p = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/eval-action-mse/hb_eval_common.py')
s = p.read_text()
if '"a3v4pc"' not in s:
    anchor = '    "a7v4p": (P / "a7-cabinet-close-v4p-d3ec805/data", None, "g1"),'
    i = s.index(anchor); j = s.index('\n', i)
    add = ('\n    "a3v4pc": (P / "a3-fridge-open-v4p-fe89f5b/data", None, "g1cmd"),  # 2026-12-01: A3 v4p, commanded hands (FLASH new recipe)'
           '\n    "a7v4pc": (P / "a7-cabinet-close-v4p-d3ec805/data", None, "g1cmd"),  # 2026-12-01: A7 v4p, commanded hands (FLASH new recipe)')
    s = s[:j] + add + s[j:]
    tmp = p.with_suffix('.py.tmp'); tmp.write_text(s); tmp.replace(p)
    print('patched hb_eval_common')
PY
for k in b8c a10v3c basketv2c b5c b6v7c b7gv3c a17cr4 a18cr4; do
  if [ -d $E/cache/$k ]; then touch $M/cache-$k.ok; else log "cache $k MISSING"; fi
done
SPL=$(ls -d $E/cache/b8c/*/ 2>/dev/null | xargs -n1 basename | tr '\n' ' ')
log "splits of b8c: $SPL"
PY=$G/envs/groot/bin/python; [ -x $PY ] || PY=$(ls $G/envs/*/bin/python | head -1)
( cd $E && for k in a3v4pc a7v4pc; do
    ok=1
    for sp in $SPL; do nice -n 10 $PY build_cache.py $k $sp --workers 8 > $M/cache-build-$k-$sp.log 2>&1 || ok=0; done
    [ $ok = 1 ] && touch $M/cache-$k.ok && log "cache $k built" || log "cache $k FAILED"
  done ) &
# 3. early stop (es_watch re-reads runs.json): 6 in a row after the warm-up, kill by the --out path
cp -n $ES/runs.json $ES/runs.json.bak-mix-20261201
python3 - <<'PY'
import json
P = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z'
f = P + '/policies-20261109/control/earlystop/runs.json'
runs = json.load(open(f)); have = {r['name'] for r in runs}
jobs = [('flash', 'a3v4pc', 17000), ('flash', 'a7v4pc', 15000), ('flash', 'a10v3c', 50000), ('flash', 'basketv2c', 32000),
        ('flash', 'b5c', 26000), ('flash', 'b6v7c', 35000), ('flash', 'b7gv3c', 45000),
        ('act', 'b8c', 5000), ('act', 'a17cr4', 4000), ('act', 'a18cr4', 4000)]
for m, t, s in jobs:
    root = f'{P}/{m}-runs/{t}-b512-nv2-0b8175f-s{s}'
    name = f'mix_{m}_{t}'
    if name in have:
        continue
    runs.append(dict(name=name, model=m, root=root, jsonl='logs/inloop-mse.jsonl', ckpt_glob='checkpoints/step-*',
                     ckpt_step_re=r'step-(\d+)$', done_markers=['A800_DONE'], write_markers=['A800_DONE'],
                     patience=6, warmup_steps=500, kill_regex='--out ' + root + '( |$)'))
json.dump(runs, open(f + '.tmp', 'w'), indent=1); import os; os.replace(f + '.tmp', f)
print('runs.json now', len(runs))
PY
pgrep -f es_watch.py > /dev/null || { (cd $ES && setsid nohup python3 es_watch.py > es.out 2>&1 < /dev/null &); log "es_watch restarted"; }
# 4. keep nodectl from treating the hand-over gap as orphans (Psi-Zero B6 v7 runs outside the relay on ranks 0/1)
for n in 0 1 2 3; do echo "2026-12-01 mix schedule (hb训练部署)" > $C/hold-node-$n; done
# 5. the next gq slot of cluster A (relay item 162) = the mix runner, claimed by hand
K=162; S=$G/gq/slot-A-$K
if [ ! -e $S ]; then
  echo "A $K $(date -u) hb训练部署 mix 20261201" > $G/gq/claimed/mix_runner.sh
  echo "$M/mix_runner.sh" > $S.tmp; mv $S.tmp $S
  echo "$(date -u) cluster A slot $K set by hand (hb训练部署): $M/mix_runner.sh" >> $G/gq/claims.log
  log "slot $S set"
fi
# 6. Psi-Zero B7 green v3: stop it once its first checkpoint (ckpt_2800) is on disk, so the pair resumes from there later
log "waiting for the Psi-Zero B7 green v3 ckpt_2800"
for i in $(seq 90); do
  ck=$(ls -d $G/psi0-runs/b7gv3c/b512/train/finetune/*/checkpoints/ckpt_2800 2>/dev/null | head -1)
  [ -n "$ck" ] && break; sleep 60
done
[ -n "${ck:-}" ] && { log "found $ck, letting it finish writing"; sleep 240; } || log "no ckpt_2800 after 90 min, stopping anyway"
# rank 0/1 tails may leave item 161 now (their Psi-Zero B6 v7 runs outside the relay)
for n in 0 1; do [ -e $T/done3-01-$n ] || cp $T/repair-psi0-20261201/done3-01-$n.saved $T/done3-01-$n; done
echo 'psi0_multi\.sh b7gv3c |hb_train.*b7gv3c' > $C/kill-mix-psi0-b7gv3c-20261201.req
log "kill request written"
for i in $(seq 60); do ls $C/kill-mix-psi0-b7gv3c-20261201.done-node-{2,3} > /dev/null 2>&1 && break; sleep 10; done
log "kill done: $(cat $C/kill-mix-psi0-b7gv3c-20261201.done-node-* 2>/dev/null | tr '\n' ' ')"
log "end"
