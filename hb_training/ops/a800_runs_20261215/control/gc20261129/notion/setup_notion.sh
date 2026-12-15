#!/bin/bash
# 2026-11-30 Notion plan A setup (master-0). Files come base64-packed in notion.tgz.b64 next to this script.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
C2=$G/control/gc20261129; N=$C2/notion; ES=$G/control/earlystop
cd $N || exit 1
base64 -d notion.tgz.b64 | tar xz || exit 1
chmod +x notion_stop_a15.sh tail_big_v3.sh
cp tail_big_v3.sh $C2/tail_big_v3.sh
# tail_big_v2.sh is exec'd by resume_after_fwb8.sh only after the A15 runs end; nothing executes it now (checked below
# on master-0). Replace it atomically (new inode) by a stub that execs v3.
if pgrep -f 'tail_big_v2\.sh' > /dev/null; then echo "tail_big_v2.sh RUNNING on master-0 - not replaced"; else
  [ -f $C2/tail_big_v2.sh.bak-notion-20261130 ] || cp -p $C2/tail_big_v2.sh $C2/tail_big_v2.sh.bak-notion-20261130
  printf '#!/bin/bash\n# 2026-11-30 Notion plan A: the queue tail is now tail_big_v3.sh (old v2: tail_big_v2.sh.bak-notion-20261130)\nexec bash %s/tail_big_v3.sh\n' "$C2" > $C2/.tail_big_v2.sh.new
  mv $C2/.tail_big_v2.sh.new $C2/tail_big_v2.sh; echo "tail_big_v2.sh -> exec tail_big_v3.sh"
fi
# early stop: the four Notion runs (warm-up 5 % GR00T, 2.5 % Psi-Zero; best_dir as for the other 11-30 runs)
if ! grep -q 'b6v7c' $ES/mk_runs.py; then
  cp -p $ES/mk_runs.py $ES/mk_runs.py.bak-notion-20261130
  python3 - $ES/mk_runs.py <<'EOF'
import sys
p = sys.argv[1]; t = open(p).read()
add = '''# 2026-11-30 Notion plan A (tail_big_v3.sh): GR00T / Psi-Zero on B6 v7 (22000) and B7 green v3 (28000), commanded hands
for name, wu in (('b6v7c', 1100), ('b7gv3c', 1400)):
    root = f'{G}/groot-runs-2x32/{name}'
    runs.append(dict(name=f'groot-{name}-b512', model='GR00T', root=root, jsonl='logs/inloop-mse.jsonl',
                     ckpt_glob='production/checkpoint-*', ckpt_step_re=r'checkpoint-(\\d+)$',
                     done_markers=['production-complete.json', 'logs/exit-node-0'], write_markers=[],
                     patience=6, warmup_steps=wu, best_dir='production/best', kill_regex=r'hb_launch\\.py.*' + root + '/production'))
for name, wu in (('b6v7c', 550), ('b7gv3c', 700)):
    root = f'{G}/psi0-runs/{name}/b512'
    runs.append(dict(name=f'psi0-{name}-b512', model='Psi-Zero', root=root, jsonl='train/finetune/*/inloop-mse.jsonl',
                     ckpt_glob='train/finetune/*/checkpoints/ckpt_*', ckpt_step_re=r'ckpt_(\\d+)$',
                     done_markers=['production-complete.json', 'logs/prod-node-0.exit'], write_markers=[],
                     patience=6, warmup_steps=wu, best_dir='best', kill_regex=r'hb_train\\.py.*' + root + '/train'))
'''
key = 'json.dump(runs, open(sys.argv[1]'
assert t.count(key) == 1
open(p, 'w').write(t.replace(key, add + key))
EOF
  cp -p $ES/runs.json $ES/runs.json.bak-notion-20261130
  (cd $ES && python3 mk_runs.py runs.json.new && mv runs.json.new runs.json)
fi
grep -c '"name"' $ES/runs.json
# stop the non-Notion A15 v3 runs at their nearest saves (Psi-Zero 13200, GR00T 13000)
setsid nohup bash $N/notion_stop_a15.sh psi0 > /dev/null 2>&1 &
setsid nohup bash $N/notion_stop_a15.sh groot > /dev/null 2>&1 &
sleep 2; pgrep -af notion_stop_a15 | head
echo SETUP_DONE
