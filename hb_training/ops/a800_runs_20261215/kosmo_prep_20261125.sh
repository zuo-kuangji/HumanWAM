P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/kosmo-20261125; mkdir -p $L; T=a20kosmo; SRCD=$P/a20-basket-transfer-kosmo-30hz-v1-7324dbe; SRC=$SRCD/data
exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK $(compgen -e | grep -E '^PET_')
# 0) download through the company gateway (process-local resolve, Xet off), then compare with the remote file list
if [ ! -f $L/download.ok ]; then
HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python - $SRC <<'PY' || { touch $L/download.failed; echo "$(date) DOWNLOAD_FAILED"; exit 1; }
import os, socket, sys
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co')) else _o(h, *a, **k)
socket.getaddrinfo = gw
from huggingface_hub import HfApi, snapshot_download
tok = open('/root/.hb-secrets/hf_token').read().strip(); rid = 'humanoid-benchmark/a20-basket-transfer-kosmo-30hz-v1'; rev = '7324dbeb'
api = HfApi(token=tok); info = api.dataset_info(rid, revision=rev, files_metadata=True)
for i in range(4):
    snapshot_download(rid, repo_type='dataset', revision=info.sha, local_dir=sys.argv[1], token=tok, max_workers=8)
    bad = [f.rfilename for f in info.siblings if not os.path.isfile(os.path.join(sys.argv[1], f.rfilename)) or (f.size is not None and os.path.getsize(os.path.join(sys.argv[1], f.rfilename)) != f.size)]
    print('round', i, 'files', len(info.siblings), 'missing/size-mismatch', len(bad), bad[:5], flush=True)
    if not bad: break
assert not bad
open(os.path.join(os.path.dirname(sys.argv[1]), 'HF_REVISION'), 'w').write(info.sha + '\n')
PY
( cd $SRC && sha256sum -c --quiet SHA256SUMS > $L/sha256-check.txt 2>&1 ) && touch $L/download.ok || { touch $L/download.failed; echo "$(date) SHA256_FAILED"; exit 1; }
fi
echo "$(date) DOWNLOAD_OK $(cat $SRCD/HF_REVISION)"
# identical non-visual data vs A20 v2 (README: data/ and sim/ byte-identical)
B=$P/basket-trimv2-c4df4d4/data
( cd $SRC && find data sim -type f | sort | xargs sha256sum ) > $L/k.sha; ( cd $B && find data sim -type f | sort | xargs sha256sum ) > $L/b.sha
if cmp -s $L/k.sha $L/b.sha; then echo "$(date) DATA_SIM_IDENTICAL $(wc -l < $L/k.sha) files"; else echo "$(date) DATA_SIM_DIFFER"; diff $L/k.sha $L/b.sha | head; touch $L/groot-$T.failed $L/cache-$T.failed; exit 1; fi
for f in episodes.jsonl episodes_stats.jsonl modality.json stats.json tasks.jsonl pre_reach_trim.json; do cmp -s $SRC/meta/$f $B/meta/$f && echo "meta $f identical" || echo "meta $f DIFFERS"; done
# 1) in-loop MSE cache (kosmo frames; same train10 episodes as basketv2)
( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 15 $G/envs/groot-py312/bin/python build_cache.py $T train10 --workers 6 > $L/cache-build-$T.log 2>&1 ) \
  && [ -f $G/eval-action-mse/cache/$T/train10/meta.json ] && { touch $L/cache-$T.ok; echo "$(date) CACHE_OK"; } || { touch $L/cache-$T.failed; echo "$(date) CACHE_FAILED"; }
python3 -c "import json; a=json.load(open('$G/eval-action-mse/cache/$T/train10/meta.json')); b=json.load(open('$G/eval-action-mse/cache/basketv2/train10/meta.json')); print('cache episodes', a.get('episodes'), 'basketv2', b.get('episodes'))" 2>&1 | head -2
# 2) GR00T data view, same converter / modality / stats tag as basketv2p
if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py $T > $L/groot-prepare-$T.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/$T > $L/groot-verify-$T.log 2>&1) \
   && python3 $G/a37v3_groot_check.py $L/groot-verify-$T.log 100 > $L/groot-check-$T.log 2>&1; then
  touch $L/groot-$T.ok; echo "$(date) GROOT_OK"
else touch $L/groot-$T.failed; echo "$(date) GROOT_FAILED"; fi
python3 - $G <<'PY'
import json, sys
G = sys.argv[1]
a = json.load(open(G + '/groot-data/a20kosmo/hb-dataset-receipt.json')); b = json.load(open(G + '/groot-data/basketv2p/hb-dataset-receipt.json'))
for k in sorted(set(a) | set(b)):
    print('receipt', k, 'SAME' if a.get(k) == b.get(k) else f'DIFF kosmo={str(a.get(k))[:90]} v2p={str(b.get(k))[:90]}')
PY
echo "== code unchanged since the basketv2p run (2026-11-23 ~15:2x UTC)?"
ls -l --time-style=+%FT%T $G/hb_groot/hb_launch.py $G/hb_groot/hb_aug_v2.py $G/hb_groot/g1_feedback76_h16.py $G/hb_groot/groot_pair2x32.sh $G/hb_groot/hb_inloop_eval.py $G/hb_groot/prepare_groot_data.py | awk '{print $6, $7}'
git -c safe.directory='*' -C $G/HumanWAM/third_party/Isaac-GR00T log -1 --format='Isaac-GR00T %h %ci' 2>&1 | head -1
head -c 600 $G/groot-runs-2x32/basketv2p/production-complete.json; echo
touch $L/prep.done; echo "$(date) ALL_DONE"
