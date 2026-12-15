#!/bin/bash
# 2026-11-27 user: A3 v4 / A7 v4 / B1 v2 re-uploaded with the newest trim (A29 stationary "pause trim"); the H2 A14 / A17 / A18 got the
# same A29 three-frame trim on 11-26. Every model retrains on them; this prepares the small-model side (download, alignment with the
# previous version, in-loop MSE task keys + train10 caches, FLASH preflight = frame cache). CPU only. Markers in $L.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109; L=$G/newtrim-20261127
mkdir -p $L; exec >> $L/prep.log 2>&1; echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK $(compgen -e | grep -E '^PET_')
# key repo rev-prefix localdir robot cam1 cam2 olddir contract
cat > $L/tasks.txt <<'EOT'
a3v4p a3-fridge-open-expert-v4 fe89f5b3 a3-fridge-open-v4p-fe89f5b g1 ego_view chest a3-fridge-open-v4-6393d4a g1_sonic_dfx6
a7v4p a7-cabinet-close-expert-v4 d3ec8057 a7-cabinet-close-v4p-d3ec805 g1 ego_view chest a7-cabinet-close-v4-90cc2b5 g1_sonic_dfx6
b1v2p b1-riceball-microwave-expert-v2-30hz 276ceb91 b1-riceball-microwave-v2-30hz-p-276ceb9 g1 ego_view chest b1-riceball-microwave-v2-30hz-b58f043 g1_sonic_dfx6
a14cr5 a14-screw-bulb 33beae7c a14-screw-bulb-cropped-v5-33beae7 h2p head chest a14-screw-bulb-cropped-v3-79fe08a h2_sharpa_planner
a17cr4 a17-unscrew-bottle f7105314 a17-unscrew-bottle-cropped-v4-f710531 h2 head chest a17-unscrew-bottle-cropped-v2-3520b70 h2_sharpa
a18cr4 a18-pour-water 73fd5225 a18-pour-water-cropped-v4-73fd522 h2 head chest a18-pour-water-cropped-v2-44cdd57 h2_sharpa
EOT
cat > $L/dl.py <<'PY'
import os, socket, sys, fnmatch
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co')) else _o(h, *a, **k)
socket.getaddrinfo = gw
from huggingface_hub import HfApi, snapshot_download
root, rid, pre, c1, c2 = sys.argv[1:6]
tok = open('/root/.hb-secrets/hf_token').read().strip(); api = HfApi(token=tok)
sha = [c.commit_id for c in api.list_repo_commits(rid, repo_type='dataset') if c.commit_id.startswith(pre)][0]
info = api.dataset_info(rid, revision=sha, files_metadata=True)
pats = ['data/*', 'meta/*', 'sim/*', 'training/*', f'videos/*/observation.images.{c1}/*', f'videos/*/observation.images.{c2}/*', 'README.md', 'SHA256SUMS', 'export_verified.json']
want = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in pats)]
for i in range(5):
    snapshot_download(rid, repo_type='dataset', revision=sha, local_dir=os.path.join(root, 'data'), token=tok, max_workers=8, allow_patterns=pats)
    bad = [f.rfilename for f in want if not os.path.isfile(os.path.join(root, 'data', f.rfilename)) or (f.size is not None and os.path.getsize(os.path.join(root, 'data', f.rfilename)) != f.size)]
    print('round', i, 'files', len(want), 'missing/size-mismatch', len(bad), bad[:5], flush=True)
    if not bad: break
assert not bad
open(os.path.join(root, 'HF_REVISION'), 'w').write(sha + '\n'); print('OK', sha)
PY
cat > $L/align.py <<'PY'
import json, sys
a = json.load(open(sys.argv[1] + '/meta/info.json')); b = json.load(open(sys.argv[2] + '/meta/info.json'))
print(sys.argv[3], 'new', a['total_episodes'], a['total_frames'], a['fps'], '| old', b['total_episodes'], b['total_frames'], b['fps'])
fa = {k: v.get('shape') for k, v in a['features'].items()}; fb = {k: v.get('shape') for k, v in b['features'].items()}
diff = {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
print('feature/shape diff vs old:', diff)
cams = lambda f: sorted(k for k in f if k.startswith('observation.images.'))
print('cameras new', cams(fa), 'old', cams(fb))
try: print('modality.json', 'identical' if open(sys.argv[1] + '/meta/modality.json').read() == open(sys.argv[2] + '/meta/modality.json').read() else 'DIFFERS')
except Exception as e: print('modality.json', e)
bad = [k for k in diff if not k.startswith('observation.images.')]
assert a['fps'] == b['fps'] == 30 and a['total_episodes'] == b['total_episodes'] and not bad, bad
assert not any('vel' in k for k in fa), 'velocity feature'
print('ALIGN_OK')
PY
cat > $L/register.py <<'PY'
import sys
p, t = sys.argv[1:3]; s = open(p).read(); anchor = '    "a14cr3":'; i = s.index(anchor); j = s.index('\n', i) + 1
add = '    # 2026-11-27 user: newest trim (A29 stationary / pause trim) versions; every model retrains on them\n'
for l in open(t):
    k, r, v, d, rb = l.split()[:5]
    add += f'    "{k}": (P / "{d}/data", None, "{rb}"),  # HF {r} @{v}\n'
open(p, 'w').write(s[:j] + add + s[j:]); print('registered')
PY
while read -r K R V D RB C1 C2 OLD CON; do
  [ -f $L/download-$K.ok ] && continue
  ( HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python $L/dl.py $P/$D humanoid-benchmark/$R $V $C1 $C2 > $L/download-$K.log 2>&1 \
      && touch $L/download-$K.ok || touch $L/download-$K.failed ) &
done < $L/tasks.txt
wait
echo "$(date) downloads ok: $(ls $L | grep -c 'download-.*\.ok') failed: $(ls $L | grep 'download-.*\.failed' | tr '\n' ' ')"
while read -r K R V D RB C1 C2 OLD CON; do
  [ -f $L/download-$K.ok ] || continue
  python3 $L/align.py $P/$D/data $P/$OLD/data $K > $L/align-$K.log 2>&1 && touch $L/align-$K.ok || touch $L/align-$K.failed
done < $L/tasks.txt
E=$G/eval-action-mse/hb_eval_common.py
grep -q '"a3v4p"' $E || { cp -p $E $E.bak-newtrim-20261127; python3 $L/register.py $E $L/tasks.txt; }
B=$P/Humanoid_benchmark-bai
while read -r K R V D RB C1 C2 OLD CON; do
  [ -f $L/align-$K.ok ] || continue
  [ -f $G/eval-action-mse/cache/$K/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py $K train10 --workers 6 > $L/cache-$K.log 2>&1 )
  if [ -f $G/eval-action-mse/cache/$K/train10/meta.json ]; then touch $L/cache-$K.ok; else touch $L/cache-$K.failed; continue; fi
  ( cd $B && CUDA_VISIBLE_DEVICES="" nice -n 5 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py --policy flash --contract $CON --dataset $P/$D/data \
      --out $L/flash-preflight-$K --steps 12000 --batch-size 512 --workers 8 --cache-dir $G/flash-cache/$K --device cpu \
      --inloop-task $K --inloop-code $G/eval-action-mse --preflight-only ) > $L/flash-pre-$K.log 2>&1 && touch $L/flash-$K.ok || touch $L/flash-$K.failed
  echo "$(date) $K: $(ls $L | grep -E "^(cache|flash)-$K\.(ok|failed)$" | tr '\n' ' ')"
done < $L/tasks.txt
touch $L/prep.done; echo "$(date) ALL_DONE"
