#!/bin/bash
# 2026-11-20 user: A14 screw-bulb cropped-v3 (HF @79fe08a, trimmed from v2 @8411a6d) for GR00T, Psi-Zero, FastWAM (CPU only).
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/a14cr3-20261120; SRC=$P/a14-screw-bulb-cropped-v3-79fe08a/data
exec >> $L/prep.log 2>&1
echo "$(date) start"
until grep -q -E "DL_DONE|GAVE_UP" $P/a14-screw-bulb-cropped-v3-79fe08a/dl2.log 2>/dev/null; do sleep 30; done
grep -q DL_DONE $P/a14-screw-bulb-cropped-v3-79fe08a/dl2.log || { echo DOWNLOAD_FAILED; exit 1; }
python3 - $SRC <<'PY' || { echo DATA_CHECK_FAILED; exit 1; }
import json,sys,pathlib
s=pathlib.Path(sys.argv[1]); i=json.load(open(s/'meta/info.json'))
f=i['features']
assert i['total_episodes']==100 and i['total_frames']==182007, (i['total_episodes'],i['total_frames'])
assert f['observation.state']['shape']==[75] and f['action.planner']['shape']==[7] and f['action.body_target']['shape']==[31] and f['action.hands']['shape']==[44]
assert not any('vel' in k for k in f if k.startswith('observation.state')) 
pq=len(list(s.glob('data/chunk-*/*.parquet')))
cams={c:len(list(s.glob(f'videos/chunk-*/observation.images.{c}/*.mp4'))) for c in ('head','chest')}
print('DATA_OK parquet',pq,'videos',cams); assert pq==100 and cams=={'head':100,'chest':100}
PY
# GR00T
(E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 10 python prepare_groot_data.py a14cr3 > $L/groot-prepare.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 10 python verify_groot_cpu.py $G/groot-data/a14cr3 > $L/groot-verify.log 2>&1) && python3 - $L/groot-verify.log <<'PY' && { touch $L/groot.ok; echo GROOT_OK; } || echo GROOT_FAILED
import json, sys
d = [json.loads(l.split(' ', 1)[1]) for l in open(sys.argv[1]) if l.startswith('CPU_VERIFY')][0]
a = d['action_dims']
ok = (d['episodes'] == 100 and d['state_total'] == 78 and d['action_total'] == 82 and a.get('action.planner') == 7
      and sorted(d['video']) == ['video.chest', 'video.head'] and d['patched'] and d['proprio_max_abs_deg'] <= 2.75)
print('GROOT_CHECK', ok, d['state_total'], d['action_total'], a, sorted(d['video']), d['proprio_max_abs_deg'])
sys.exit(0 if ok else 1)
PY
# Psi-Zero (same chain as the A14 v2 run)
env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --cams head,chest --force a14cr3 > $L/psi0-prepare.log 2>&1 \
 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task a14cr3 > $L/psi0-verify.log 2>&1 && grep -q VERIFY_OK $L/psi0-verify.log \
 && HB_DELAY_PROB=0.15 $G/envs/psi0/bin/python $G/hb_psi0/hb_args.py args a14cr3 --batch 16 --steps 4000 --save 2000 --warmup 100 --out /tmp/x --timestamp b512 > $L/psi0-args.txt 2>&1 \
 && { touch $L/psi0.ok; echo PSI0_OK; } || echo PSI0_FAILED
# FastWAM (h2p profile, as a14v2)
F=$G/fastwam; E=$G/envs/fastwam/bin/python; D=$F/data/a14cr3; TC=$F/text-cache/all
export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
( [ -f $D/meta/hb_fastwam_interface.json ] || nice -n 15 $E $F/tools/hb_fastwam_convert.py h2p $SRC $D ) > $L/fastwam-convert.log 2>&1 \
 && cat $D/meta/hb_fastwam_interface.json $F/data/a14v2/meta/hb_fastwam_interface.json > $L/fastwam-iface.txt \
 && (cd $F/FastWAM && nice -n 15 $E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC") > $L/fastwam-text.log 2>&1 \
 && (cd $F/FastWAM && HB_FW_PROFILE=h2p HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-a14cr3 nice -n 15 $E $F/tools/hb_fastwam_train.py "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" "model.action_dit_pretrained_path=$F/action-init-h2p.pt") > $L/fastwam-sample.log 2>&1 \
 && grep -q HBFW_SAMPLE $L/fastwam-sample.log && python3 - $D <<'PY' && { touch $L/fastwam.ok; echo FASTWAM_OK; } || echo FASTWAM_FAILED
import json,sys
d=json.load(open(sys.argv[1]+'/meta/hb_fastwam_interface.json'))
r=json.load(open(sys.argv[1].replace('a14cr3','a14v2')+'/meta/hb_fastwam_interface.json'))
ok = d['profile']=='h2p' and d['state_dim']==r['state_dim'] and d['action_dim']==r['action_dim'] and d['cameras']==r['cameras'] and d['episodes']==100
print('FASTWAM_CHECK', ok, {k:d[k] for k in ('state_dim','action_dim','cameras','episodes','frames')}); sys.exit(0 if ok else 1)
PY
echo "$(date) ALL_DONE"
