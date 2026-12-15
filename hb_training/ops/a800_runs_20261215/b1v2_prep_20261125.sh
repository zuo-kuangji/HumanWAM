#!/bin/bash
# 2026-11-25 user: B1 v2 (HF b1-riceball-microwave-expert-v2-30hz @b58f0434, 200 ep, 30 Hz) for GR00T, Psi-Zero, FastWAM, FLASH.
# CPU only. Markers in $L: download / cache / groot / psi0 / fastwam / flash -b1v2 .ok|.failed
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/b1v2-20261125; T=b1v2; SRCD=$P/b1-riceball-microwave-v2-30hz-b58f043; SRC=$SRCD/data
mkdir -p $L; exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK $(compgen -e | grep -E '^PET_')
if [ ! -f $L/download-$T.ok ]; then
HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $G/envs/psi0/bin/python - $SRC <<'PY' || { touch $L/download-b1v2.failed; echo "$(date) DOWNLOAD_FAILED"; exit 1; }
import os, socket, sys
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co')) else _o(h, *a, **k)
socket.getaddrinfo = gw
from huggingface_hub import HfApi, snapshot_download
tok = open('/root/.hb-secrets/hf_token').read().strip(); rid = 'humanoid-benchmark/b1-riceball-microwave-expert-v2-30hz'
api = HfApi(token=tok); info = api.dataset_info(rid, revision='b58f0434', files_metadata=True)
for i in range(4):
    snapshot_download(rid, repo_type='dataset', revision=info.sha, local_dir=sys.argv[1], token=tok, max_workers=8)
    bad = [f.rfilename for f in info.siblings if not os.path.isfile(os.path.join(sys.argv[1], f.rfilename)) or (f.size is not None and os.path.getsize(os.path.join(sys.argv[1], f.rfilename)) != f.size)]
    print('round', i, 'files', len(info.siblings), 'missing/size-mismatch', len(bad), bad[:5], flush=True)
    if not bad: break
assert not bad
open(os.path.join(os.path.dirname(sys.argv[1]), 'HF_REVISION'), 'w').write(info.sha + '\n')
PY
touch $L/download-$T.ok
fi
echo "$(date) DOWNLOAD_OK $(cat $SRCD/HF_REVISION)"
# alignment with v1 (same features / shapes / fps; no velocity)
python3 - $SRC $P/b1-riceball-microwave-v1-36da298/data <<'PY'
import json, sys
a = json.load(open(sys.argv[1] + '/meta/info.json')); b = json.load(open(sys.argv[2] + '/meta/info.json'))
print('v2', a['total_episodes'], a['total_frames'], a['fps'], '| v1', b['total_episodes'], b['total_frames'], b['fps'])
fa = {k: v.get('shape') for k, v in a['features'].items()}; fb = {k: v.get('shape') for k, v in b['features'].items()}
print('feature/shape diff vs v1:', {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)})
for f in ('modality.json',):
    print(f, 'identical' if open(sys.argv[1] + '/meta/' + f).read() == open(sys.argv[2] + '/meta/' + f).read() else 'DIFFERS')
print('tasks v2:', open(sys.argv[1] + '/meta/tasks.jsonl').read().strip()[:300])
print('tasks v1:', open(sys.argv[2] + '/meta/tasks.jsonl').read().strip()[:300])
assert a['fps'] == 30 and not [k for k in fa if fa[k] != fb.get(k)]
PY
[ $? = 0 ] || { for m in cache groot psi0 fastwam flash; do touch $L/$m-$T.failed; done; echo "$(date) ALIGN_FAILED"; exit 1; }
# 1) in-loop MSE cache
( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py $T train10 --workers 6 > $L/cache-build-$T.log 2>&1 ) \
  && [ -f $G/eval-action-mse/cache/$T/train10/meta.json ] && { touch $L/cache-$T.ok; echo "$(date) CACHE_OK"; } || { touch $L/cache-$T.failed; echo "$(date) CACHE_FAILED"; }
# 2) GR00T
if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1; cd $G/hb_groot && nice -n 5 python prepare_groot_data.py $T > $L/groot-prepare-$T.log 2>&1 && nice -n 5 python verify_groot_cpu.py $G/groot-data/$T > $L/groot-verify-$T.log 2>&1) \
   && python3 $G/a37v3_groot_check.py $L/groot-verify-$T.log 200 > $L/groot-check-$T.log 2>&1; then
  touch $L/groot-$T.ok; echo "$(date) GROOT_OK"
else touch $L/groot-$T.failed; echo "$(date) GROOT_FAILED"; fi
# 3) Psi-Zero
if nice -n 5 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force $T > $L/psi0-prepare-$T.log 2>&1 \
   && nice -n 5 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $T > $L/psi0-verify-$T.log 2>&1 \
   && grep -q VERIFY_OK $L/psi0-verify-$T.log; then
  touch $L/psi0-$T.ok; echo "$(date) PSI0_OK"
else touch $L/psi0-$T.failed; echo "$(date) PSI0_FAILED"; fi
# 4) FastWAM
F=$G/fastwam; E=$G/envs/fastwam/bin/python; D=$F/data/$T; TC=$F/text-cache/all
(
  export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
  [ -f $D/meta/hb_fastwam_interface.json ] || $E $F/tools/hb_fastwam_convert.py g1 $SRC $D || exit 1
  python3 - $D <<'PY' || exit 1
import json,sys; d=json.load(open(sys.argv[1]+'/meta/hb_fastwam_interface.json'))
assert d['state_dim']==44 and d['action_dim']==76 and d['profile']=='g1' and int(d['episodes'])==200, d
info=json.load(open(sys.argv[1]+'/meta/info.json')); assert not any('vel' in k for k in info['features']), 'velocity feature'
print('IFACE_OK', d['episodes'], d['frames'])
PY
  cd $F/FastWAM && $E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" || exit 1
  HB_FW_PROFILE=g1 HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-$T $E $F/tools/hb_fastwam_train.py "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" "model.action_dit_pretrained_path=$F/action-init-g1.pt" > $L/fastwam-sample-$T.log 2>&1
  grep -q HBFW_SAMPLE $L/fastwam-sample-$T.log
) > $L/fastwam-prep-$T.log 2>&1 && { touch $L/fastwam-$T.ok; echo "$(date) FASTWAM_OK"; } || { touch $L/fastwam-$T.failed; echo "$(date) FASTWAM_FAILED"; }
# 5) FLASH preflight (CPU; builds the frame cache)
B=$P/Humanoid_benchmark-bai
if (cd $B && CUDA_VISIBLE_DEVICES="" nice -n 5 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py --policy flash --contract g1_sonic_dfx6 --dataset $SRC \
      --out $L/flash-preflight --steps 12000 --batch-size 512 --workers 8 --cache-dir $G/flash-cache/$T --device cpu \
      --inloop-task $T --inloop-code $G/eval-action-mse --preflight-only) > $L/flash-pre-$T.log 2>&1; then touch $L/flash-$T.ok; echo "$(date) FLASH_PRE_OK"
else touch $L/flash-$T.failed; echo "$(date) FLASH_PRE_FAILED"; fi
touch $L/prep.done; echo "$(date) ALL_DONE"
