#!/bin/bash
# 2026-11-24 user: A9 pedal bin lid open (HF a9-pedal-open-expert-v1 @8d432063, 100 ep, G1, 30 Hz) for GR00T, Psi-Zero, FastWAM.
# CPU only. Markers in $L: cache-a9 / groot-a9 / psi0-a9 / fastwam-a9 .ok|.failed
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/a9-20261124; SRC=$P/a9-pedal-open-8d43206/data
exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT $(compgen -e | grep -E '^PET_')
until grep -q '^DONE' $L/step1.txt 2>/dev/null; do sleep 20; done
grep -q 'missing/size-mismatch 0 ' $L/step1.txt || { echo "$(date) DOWNLOAD_INCOMPLETE"; for m in cache groot psi0 fastwam; do touch $L/$m-a9.failed; done; exit 1; }
echo "$(date) DOWNLOAD_OK"
# 1) in-loop MSE cache (needed before any training starts)
( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 15 $G/envs/groot-py312/bin/python build_cache.py a9 train10 --workers 6 > $L/cache-build-a9.log 2>&1 ) \
  && [ -f $G/eval-action-mse/cache/a9/train10/meta.json ] && { touch $L/cache-a9.ok; echo "$(date) CACHE_OK a9"; } || { touch $L/cache-a9.failed; echo "$(date) CACHE_FAILED a9"; }
# 2) GR00T
if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py a9 > $L/groot-prepare-a9.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/a9 > $L/groot-verify-a9.log 2>&1) \
   && python3 $G/a37v3_groot_check.py $L/groot-verify-a9.log 100 > $L/groot-check-a9.log 2>&1; then
  touch $L/groot-a9.ok; echo "$(date) GROOT_OK a9"
else touch $L/groot-a9.failed; echo "$(date) GROOT_FAILED a9"; fi
# 3) Psi-Zero
if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force a9 > $L/psi0-prepare-a9.log 2>&1 \
   && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task a9 > $L/psi0-verify-a9.log 2>&1 \
   && grep -q VERIFY_OK $L/psi0-verify-a9.log; then
  touch $L/psi0-a9.ok; echo "$(date) PSI0_OK a9"
else touch $L/psi0-a9.failed; echo "$(date) PSI0_FAILED a9"; fi
# 4) FastWAM (convert to the benchmark interface, T5 text embedding, one augmented sample)
F=$G/fastwam; E=$G/envs/fastwam/bin/python; D=$F/data/a9; TC=$F/text-cache/all
(
  export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
  [ -f $D/meta/hb_fastwam_interface.json ] || $E $F/tools/hb_fastwam_convert.py g1 $SRC $D || exit 1
  python3 - $D <<'PY' || exit 1
import json,sys; d=json.load(open(sys.argv[1]+'/meta/hb_fastwam_interface.json'))
assert d['state_dim']==44 and d['action_dim']==76 and d['profile']=='g1', d
info=json.load(open(sys.argv[1]+'/meta/info.json')); assert not any('vel' in k for k in info['features']), 'velocity feature'
print('IFACE_OK', d['episodes'], d['frames'])
PY
  cd $F/FastWAM && $E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" || exit 1
  HB_FW_PROFILE=g1 HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-a9 $E $F/tools/hb_fastwam_train.py "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" "model.action_dit_pretrained_path=$F/action-init-g1.pt" > $L/fastwam-sample-a9.log 2>&1
  grep -q HBFW_SAMPLE $L/fastwam-sample-a9.log
) > $L/fastwam-prep-a9.log 2>&1 && { touch $L/fastwam-a9.ok; echo "$(date) FASTWAM_OK a9"; } || { touch $L/fastwam-a9.failed; echo "$(date) FASTWAM_FAILED a9"; }
touch $L/prep.done; echo "$(date) ALL_DONE"
